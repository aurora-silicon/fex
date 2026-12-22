%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "R8": "0",
    "R9": "0",
    "R10": "0",
    "R11": "0",
    "R12": "0",
    "R13": "0",
    "XMM0":  ["0x1111000211110003", "0x2222000122220000", "0x3333000133330000", "0x3333000333330002"],
    "XMM1":  ["0x1111000211110003", "0x2222000322220002", "0x3333000133330000", "0x3333000333330002"],
    "XMM2":  ["0x1111000111110000", "0x2222000022220001", "0x3333000133330000", "0x3333000333330002"],
    "XMM3":  ["0x1111000311110002", "0x2222000022220001", "0x3333000133330000", "0x3333000333330002"],
    "XMM4":  ["0x1111000111110000", "0x2222000222220003", "0x3333000133330000", "0x3333000333330002"],
    "XMM5":  ["0x1111000311110002", "0x2222000222220003", "0x3333000133330000", "0x3333000333330002"],
    "XMM6":  ["0x1111000211110001", "0x2222000122220000", "0x3333000133330000", "0x3333000333330002"],
    "XMM7":  ["0x1111000211110001", "0x2222000322220002", "0x3333000133330000", "0x3333000333330002"],
    "XMM8":  ["0x1111000011110003", "0x2222000122220000", "0x3333000133330000", "0x3333000333330002"],
    "XMM9":  ["0x1111000011110003", "0x2222000322220002", "0x3333000133330000", "0x3333000333330002"],
    "XMM10": ["0x1111000111110000", "0x2222000222220001", "0x3333000133330000", "0x3333000333330002"],
    "XMM11": ["0x1111000311110002", "0x2222000222220001", "0x3333000133330000", "0x3333000333330002"],
    "XMM12": ["0x1111000111110000", "0x2222000022220003", "0x3333000133330000", "0x3333000333330002"],
    "XMM13": ["0x1111000311110002", "0x2222000022220003", "0x3333000133330000", "0x3333000333330002"]
  }
}
%endif

%macro CHECK_YMM_EQ 2
  vpcmpeqd ymm1, %1, [rel %2]
  vpmovmskb eax, ymm1
  xor eax, 0xffffffff
  or r8, rax
%endmacro

%macro CHECK_VSHUFPS_128 2
  ; Poison upper 128 bits, run non-aliasing vshufps xmm0, xmm14, xmm15, imm, verify low 128 + zeroed high 128
  vmovdqa ymm0, [rel .poison]
  vshufps xmm0, xmm14, xmm15, %1
  vmovdqa xmm2, [rel %2]
  vpcmpeqd ymm1, ymm0, ymm2
  vpmovmskb eax, ymm1
  xor eax, 0xffffffff
  or r9, rax

  ; Aliasing: dst == src2 (xmm0 = srcB)
  vmovdqa ymm0, ymm15
  vshufps xmm0, xmm14, xmm0, %1
  vpcmpeqd ymm1, ymm0, ymm2
  vpmovmskb eax, ymm1
  xor eax, 0xffffffff
  or r10, rax

  ; Aliasing: dst == src1 (xmm0 = srcA)
  vmovdqa ymm0, ymm14
  vshufps xmm0, xmm0, xmm15, %1
  vpcmpeqd ymm1, ymm0, ymm2
  vpmovmskb eax, ymm1
  xor eax, 0xffffffff
  or r11, rax
%endmacro

%macro CHECK_VSHUFPS_256 2
  ; Non-aliasing 256-bit vshufps ymm0, ymm14, ymm15, imm
  vshufps ymm0, ymm14, ymm15, %1
  CHECK_YMM_EQ ymm0, %2

  ; Aliasing dst == src2 on 256-bit
  vmovdqa ymm0, ymm15
  vshufps ymm0, ymm14, ymm0, %1
  CHECK_YMM_EQ ymm0, %2
%endmacro

xor r8, r8
xor r9, r9
xor r10, r10
xor r11, r11
xor r12, r12
xor r13, r13

vmovdqa ymm14, [rel .srcA]
vmovdqa ymm15, [rel .srcB]

; 1. Verify all 14 immediates for 256-bit vshufps (non-aliasing + dst==src2)
CHECK_VSHUFPS_256 0x4b, .exp_4b
CHECK_VSHUFPS_256 0xeb, .exp_eb
CHECK_VSHUFPS_256 0x14, .exp_14
CHECK_VSHUFPS_256 0x1e, .exp_1e
CHECK_VSHUFPS_256 0xb4, .exp_b4
CHECK_VSHUFPS_256 0xbe, .exp_be
CHECK_VSHUFPS_256 0x49, .exp_49
CHECK_VSHUFPS_256 0xe9, .exp_e9
CHECK_VSHUFPS_256 0x43, .exp_43
CHECK_VSHUFPS_256 0xe3, .exp_e3
CHECK_VSHUFPS_256 0x94, .exp_94
CHECK_VSHUFPS_256 0x9e, .exp_9e
CHECK_VSHUFPS_256 0x34, .exp_34
CHECK_VSHUFPS_256 0x3e, .exp_3e

; 2. Verify all 14 immediates for 128-bit vshufps (non-aliasing, dst==src2, dst==src1, upper-lane zeroing)
CHECK_VSHUFPS_128 0x4b, .exp_4b
CHECK_VSHUFPS_128 0xeb, .exp_eb
CHECK_VSHUFPS_128 0x14, .exp_14
CHECK_VSHUFPS_128 0x1e, .exp_1e
CHECK_VSHUFPS_128 0xb4, .exp_b4
CHECK_VSHUFPS_128 0xbe, .exp_be
CHECK_VSHUFPS_128 0x49, .exp_49
CHECK_VSHUFPS_128 0xe9, .exp_e9
CHECK_VSHUFPS_128 0x43, .exp_43
CHECK_VSHUFPS_128 0xe3, .exp_e3
CHECK_VSHUFPS_128 0x94, .exp_94
CHECK_VSHUFPS_128 0x9e, .exp_9e
CHECK_VSHUFPS_128 0x34, .exp_34
CHECK_VSHUFPS_128 0x3e, .exp_3e

; 3. Verify SSE shufps with memory source operand (upper 128 bits preserved)
vmovdqa ymm0, ymm14
shufps xmm0, [rel .srcB], 0x4b
vmovdqa ymm2, [rel .exp_4b_sse]
vpcmpeqd ymm1, ymm0, ymm2
vpmovmskb eax, ymm1
xor eax, 0xffffffff
or r12, rax

vmovdqa ymm0, ymm14
shufps xmm0, [rel .srcB], 0xe9
vmovdqa ymm2, [rel .exp_e9_sse]
vpcmpeqd ymm1, ymm0, ymm2
vpmovmskb eax, ymm1
xor eax, 0xffffffff
or r12, rax

; 4. Verify src1 == src2 aliasing (single-source shuffle path)
vmovdqa ymm0, ymm14
shufps xmm0, xmm0, 0x4b
vmovdqa ymm2, [rel .exp_4b_same]
vpcmpeqd ymm1, ymm0, ymm2
vpmovmskb eax, ymm1
xor eax, 0xffffffff
or r13, rax

vshufps xmm0, xmm14, xmm14, 0x34
vmovdqa xmm2, [rel .exp_34_same]
vpcmpeqd ymm1, ymm0, ymm2
vpmovmskb eax, ymm1
xor eax, 0xffffffff
or r13, rax

; 5. Execute all 14 SSE shufps immediates directly into XMM0..XMM13 (checked in RegData)
vmovdqa ymm0,  ymm14
vmovdqa ymm1,  ymm14
vmovdqa ymm2,  ymm14
vmovdqa ymm3,  ymm14
vmovdqa ymm4,  ymm14
vmovdqa ymm5,  ymm14
vmovdqa ymm6,  ymm14
vmovdqa ymm7,  ymm14
vmovdqa ymm8,  ymm14
vmovdqa ymm9,  ymm14
vmovdqa ymm10, ymm14
vmovdqa ymm11, ymm14
vmovdqa ymm12, ymm14
vmovdqa ymm13, ymm14

shufps xmm0,  xmm15, 0x4b
shufps xmm1,  xmm15, 0xeb
shufps xmm2,  xmm15, 0x14
shufps xmm3,  xmm15, 0x1e
shufps xmm4,  xmm15, 0xb4
shufps xmm5,  xmm15, 0xbe
shufps xmm6,  xmm15, 0x49
shufps xmm7,  xmm15, 0xe9
shufps xmm8,  xmm15, 0x43
shufps xmm9,  xmm15, 0xe3
shufps xmm10, xmm15, 0x94
shufps xmm11, xmm15, 0x9e
shufps xmm12, xmm15, 0x34
shufps xmm13, xmm15, 0x3e

hlt

align 32
.srcA:   dd 0x11110000, 0x11110001, 0x11110002, 0x11110003, 0x33330000, 0x33330001, 0x33330002, 0x33330003
.srcB:   dd 0x22220000, 0x22220001, 0x22220002, 0x22220003, 0x44440000, 0x44440001, 0x44440002, 0x44440003
.poison: dd 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef

.exp_4b: dd 0x11110003, 0x11110002, 0x22220000, 0x22220001, 0x33330003, 0x33330002, 0x44440000, 0x44440001
.exp_eb: dd 0x11110003, 0x11110002, 0x22220002, 0x22220003, 0x33330003, 0x33330002, 0x44440002, 0x44440003
.exp_14: dd 0x11110000, 0x11110001, 0x22220001, 0x22220000, 0x33330000, 0x33330001, 0x44440001, 0x44440000
.exp_1e: dd 0x11110002, 0x11110003, 0x22220001, 0x22220000, 0x33330002, 0x33330003, 0x44440001, 0x44440000
.exp_b4: dd 0x11110000, 0x11110001, 0x22220003, 0x22220002, 0x33330000, 0x33330001, 0x44440003, 0x44440002
.exp_be: dd 0x11110002, 0x11110003, 0x22220003, 0x22220002, 0x33330002, 0x33330003, 0x44440003, 0x44440002
.exp_49: dd 0x11110001, 0x11110002, 0x22220000, 0x22220001, 0x33330001, 0x33330002, 0x44440000, 0x44440001
.exp_e9: dd 0x11110001, 0x11110002, 0x22220002, 0x22220003, 0x33330001, 0x33330002, 0x44440002, 0x44440003
.exp_43: dd 0x11110003, 0x11110000, 0x22220000, 0x22220001, 0x33330003, 0x33330000, 0x44440000, 0x44440001
.exp_e3: dd 0x11110003, 0x11110000, 0x22220002, 0x22220003, 0x33330003, 0x33330000, 0x44440002, 0x44440003
.exp_94: dd 0x11110000, 0x11110001, 0x22220001, 0x22220002, 0x33330000, 0x33330001, 0x44440001, 0x44440002
.exp_9e: dd 0x11110002, 0x11110003, 0x22220001, 0x22220002, 0x33330002, 0x33330003, 0x44440001, 0x44440002
.exp_34: dd 0x11110000, 0x11110001, 0x22220003, 0x22220000, 0x33330000, 0x33330001, 0x44440003, 0x44440000
.exp_3e: dd 0x11110002, 0x11110003, 0x22220003, 0x22220000, 0x33330002, 0x33330003, 0x44440003, 0x44440000

.exp_4b_sse:  dd 0x11110003, 0x11110002, 0x22220000, 0x22220001, 0x33330000, 0x33330001, 0x33330002, 0x33330003
.exp_e9_sse:  dd 0x11110001, 0x11110002, 0x22220002, 0x22220003, 0x33330000, 0x33330001, 0x33330002, 0x33330003
.exp_4b_same: dd 0x11110003, 0x11110002, 0x11110000, 0x11110001, 0x33330000, 0x33330001, 0x33330002, 0x33330003
.exp_34_same: dd 0x11110000, 0x11110001, 0x11110003, 0x11110000, 0x00000000, 0x00000000, 0x00000000, 0x00000000
