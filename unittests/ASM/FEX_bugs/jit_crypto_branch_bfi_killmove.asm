%ifdef CONFIG
{
  "RegData": {
    "R8":  "0x0000000000000015",
    "R9":  "0x00000000EDCBA988",
    "R10": "0x00000000EDCBA987",
    "R11": "0x0000000078563412",
    "R12": "0x0000000012345689",
    "R13": "0x0000000012345667",
    "XMM1":  ["0x915D686150BD9E36", "0xB499245E9B33D33D"],
    "XMM3":  ["0xDD432DB3E4EDF359", "0x8ED93C416668FBA6"],
    "XMM4":  ["0x6868C3F3AAED56E0", "0xD7DD078194E6E6DE"],
    "XMM6":  ["0xA76C4F06A12BFCE0", "0x8260941E1E6A060F"],
    "XMM7":  ["0xCA6D19584FE4C3D5", "0xE4B4A5FAD2DC2D93"],
    "XMM8":  ["0x6140CD54631A51C9", "0x3A5AB451EE3BE146"],
    "XMM9":  ["0xCEB27AC9497E4695", "0xF29B0E04322A365E"],
    "XMM10": ["0x01D5913560EEDE4E", "0x33DFE26C0C077D11"]
  },
  "HostFeatures": ["SHA"]
}
%endif

lea rdx, [rel .data]

; 1. SHA256MSG2 (distinct regs and self-alias)
movaps xmm1, [rdx + 16 * 0]
movaps xmm2, [rdx + 16 * 1]
sha256msg2 xmm1, xmm2

movaps xmm3, [rdx + 16 * 0]
sha256msg2 xmm3, xmm3

; 2. SHA1NEXTE (distinct regs and self-alias)
movaps xmm4, [rdx + 16 * 0]
movaps xmm5, [rdx + 16 * 1]
sha1nexte xmm4, xmm5

movaps xmm6, [rdx + 16 * 0]
sha1nexte xmm6, xmm6

; 3. Chained 2-quad SHA256RNDS2 (exercises both 2nd-round peephole and involution bypass)
movaps xmm0, [rdx + 16 * 2]
movaps xmm7, [rdx + 16 * 0]
movaps xmm8, [rdx + 16 * 1]
sha256rnds2 xmm7, xmm8
pshufd xmm0, xmm0, 0x0e
sha256rnds2 xmm8, xmm7
movaps xmm0, [rdx + 16 * 3]
sha256rnds2 xmm7, xmm8
pshufd xmm0, xmm0, 0x0e
sha256rnds2 xmm8, xmm7

; 4. Adversarial SHA256RNDS2 chain: mutate xmm10 between quads (involution must NOT fire)
movaps xmm0, [rdx + 16 * 2]
movaps xmm9, [rdx + 16 * 0]
movaps xmm10, [rdx + 16 * 1]
sha256rnds2 xmm9, xmm10
pshufd xmm0, xmm0, 0x0e
sha256rnds2 xmm10, xmm9
pxor xmm10, [rdx + 16 * 2]
movaps xmm0, [rdx + 16 * 3]
sha256rnds2 xmm9, xmm10
pshufd xmm0, xmm0, 0x0e
sha256rnds2 xmm10, xmm9

; 5. Single-bit shift/mask branch folding (taken & not-taken at bits 7, 31, 63)
xor r8d, r8d

mov eax, 0x80
shr eax, 7
test al, 1
jz .skip1
or r8d, 1
.skip1:

mov eax, 0x7F
shr eax, 7
test al, 1
jz .skip2
or r8d, 2
.skip2:

mov eax, 0x80000000
shr eax, 31
test eax, eax
jz .skip3
or r8d, 4
.skip3:

mov eax, 0x7FFFFFFF
shr eax, 31
test eax, eax
jz .skip4
or r8d, 8
.skip4:

mov rax, 0x8000000000000000
shr rax, 63
test rax, rax
jz .skip5
or r8d, 16
.skip5:

mov rax, 0x7FFFFFFFFFFFFFFF
shr rax, 63
test rax, rax
jz .skip6
or r8d, 32
.skip6:

; 6. 32-bit KillMove with dirty upper 32 bits in rbx
mov rbx, 0xDEADBEEF12345678

mov r9d, ebx
neg r9d

mov r10d, ebx
not r10d

mov r11d, ebx
bswap r11d

stc
mov r12d, ebx
adc r12d, 0x10

stc
mov r13d, ebx
sbb r13d, 0x10

hlt

align 16
.data:
db 0xe0, 0xfc, 0x2b, 0xa1, 0x06, 0x4f, 0x6c, 0xa7, 0x0f, 0x06, 0x6a, 0x1e, 0x7f, 0x76, 0x80, 0x9b
db 0xe0, 0x56, 0xed, 0xaa, 0xf3, 0xc3, 0x68, 0x68, 0xde, 0xe6, 0xe6, 0x94, 0xe2, 0xe9, 0xfc, 0xf0
db 0xc7, 0xcd, 0x73, 0xec, 0x95, 0xd6, 0x6f, 0x6a, 0xbb, 0xae, 0xf2, 0xbb, 0x27, 0xb9, 0xa1, 0xdd
db 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x01
