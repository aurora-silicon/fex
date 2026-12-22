%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Exhaustive verification of:
; 1. Register-only MOVMSKPS / VMOVMSKPS / VMOVMSKPD (128-bit & 256-bit)
;    including all sign-bit combinations, dirty mantissas, NaN/-0.0/+0.0,
;    and upper GPR zero-extension.
; 2. VectorBlendImpl & 128-bit/256-bit VBLENDOpImpl across all 16 32-bit
;    blend masks (SSE blendps, 3-op/aliasing vblendps, vpblendd), all
;    64-bit vblendpd masks, and 16-bit pblendw/vpblendw masks, verifying
;    both SSE upper-128 preservation and VEX 128-bit upper-128 zeroing.
; 3. PShufWLane register-only NEON fast paths (all 26 fast immediates +
;    table fallbacks) across pshuflw, pshufhw, vpshuflw, vpshufhw (128-bit
;    and 256-bit, Dst!=Src and Dst==Src).

mov rsp, 0xe0000800
xor r15, r15 ; error bitmask accumulator (must stay 0)

; =====================================================================
; Section 1: MOVMSKPS / VMOVMSKPS / VMOVMSKPD
; =====================================================================

; 1a. All 16 sign-bit combinations for 128-bit movmskps (eax/rax) and vmovmskps
xor rcx, rcx
.movmsk128_loop:
  xor rdx, rdx
.movmsk128_build:
  mov eax, ecx
  bt eax, edx
  setc al
  movzx eax, al
  shl eax, 31
  test edx, 1
  jnz .movmsk128_odd
  or eax, 0x7fffffff
  jmp .movmsk128_store
.movmsk128_odd:
  or eax, 0x55555555
.movmsk128_store:
  mov [rsp + rdx*4], eax
  inc edx
  cmp edx, 4
  jl .movmsk128_build

  vmovdqu xmm0, [rsp]

  mov rax, 0xdeadbeef12345678
  movmskps eax, xmm0
  cmp rax, rcx
  je .ok_m128_eax
  or r15, (1 << 0)
.ok_m128_eax:

  mov rax, 0xdeadbeef12345678
  movmskps rax, xmm0
  cmp rax, rcx
  je .ok_m128_rax
  or r15, (1 << 1)
.ok_m128_rax:

  mov rax, 0xdeadbeef12345678
  vmovmskps eax, xmm0
  cmp rax, rcx
  je .ok_vm128_eax
  or r15, (1 << 2)
.ok_vm128_eax:

  mov rax, 0xdeadbeef12345678
  vmovmskps rax, xmm0
  cmp rax, rcx
  je .ok_vm128_rax
  or r15, (1 << 3)
.ok_vm128_rax:

  inc rcx
  cmp rcx, 16
  jl .movmsk128_loop

; 1b. IEEE-754 corner cases (+0.0, -0.0, +qNaN, -qNaN -> expected mask 0b1010 = 10)
mov dword [rsp + 0], 0x00000000 ; +0.0 -> 0
mov dword [rsp + 4], 0x80000000 ; -0.0 -> 1
mov dword [rsp + 8], 0x7fc00000 ; +qNaN -> 0
mov dword [rsp + 12], 0xffc00000 ; -qNaN -> 1
mov dword [rsp + 16], 0xffffffff ; all-1s -> 1
mov dword [rsp + 20], 0x7fffffff ; max +NaN -> 0
mov dword [rsp + 24], 0x80000001 ; -subnormal -> 1
mov dword [rsp + 28], 0x00000001 ; +subnormal -> 0
vmovdqu ymm0, [rsp]

mov rax, -1
movmskps rax, xmm0
cmp rax, 0b1010
je .ok_corner_f32_128
or r15, (1 << 4)
.ok_corner_f32_128:

mov rax, -1
vmovmskps rax, ymm0
cmp rax, 0b01011010
je .ok_corner_f32_256
or r15, (1 << 5)
.ok_corner_f32_256:

; 1c. All 256 sign-bit combinations for 256-bit vmovmskps
xor rcx, rcx
.movmsk256_loop:
  xor rdx, rdx
.movmsk256_build:
  mov eax, ecx
  bt eax, edx
  setc al
  movzx eax, al
  shl eax, 31
  test edx, 1
  jnz .movmsk256_odd
  or eax, 0x7fffffff
  jmp .movmsk256_store
.movmsk256_odd:
  or eax, 0x55555555
.movmsk256_store:
  mov [rsp + rdx*4], eax
  inc edx
  cmp edx, 8
  jl .movmsk256_build

  vmovdqu ymm0, [rsp]
  mov rax, 0xdeadbeef12345678
  vmovmskps eax, ymm0
  cmp rax, rcx
  je .ok_m256_eax
  or r15, (1 << 6)
.ok_m256_eax:

  mov rax, 0xdeadbeef12345678
  vmovmskps rax, ymm0
  cmp rax, rcx
  je .ok_m256_rax
  or r15, (1 << 7)
.ok_m256_rax:

  inc rcx
  cmp rcx, 256
  jl .movmsk256_loop

; 1d. All 16 sign-bit combinations for 256-bit vmovmskpd + corner cases
xor rcx, rcx
.movmskpd256_loop:
  xor rdx, rdx
.movmskpd256_build:
  mov rax, 0x7fffffffffffffff
  bt ecx, edx
  jnc .movmskpd256_pos
  mov r8, 0x8000000000000000
  or rax, r8
.movmskpd256_pos:
  mov [rsp + rdx*8], rax
  inc edx
  cmp edx, 4
  jl .movmskpd256_build

  vmovdqu ymm0, [rsp]
  mov rax, 0xdeadbeef12345678
  vmovmskpd rax, ymm0
  cmp rax, rcx
  je .ok_mpd256
  or r15, (1 << 8)
.ok_mpd256:

  inc rcx
  cmp rcx, 16
  jl .movmskpd256_loop

; 1e. 256-bit vmovmskpd IEEE-754 corner cases (+0.0, -0.0, +qNaN, -qNaN)
mov qword [rsp + 0], 0
mov rax, 0x8000000000000000
mov [rsp + 8], rax
mov rax, 0x7ff8000000000000
mov [rsp + 16], rax
mov rax, 0xfff8000000000000
mov [rsp + 24], rax
vmovdqu ymm0, [rsp]
mov rax, -1
vmovmskpd rax, ymm0
cmp rax, 0b1010
je .ok_mpd256_corner
or r15, (1 << 9)
.ok_mpd256_corner:

; =====================================================================
; Section 2: VectorBlendImpl & VBLENDOpImpl
; =====================================================================
; Helper macros: store YMM0 to [rsp+0..31] and verify against scalar reference
; stored at [rsp+32..63]. Sets bit %1 in r15 on any mismatch.

%macro CHECK_YMM0_AGAINST_REF 1
  vmovdqu [rsp + 0], ymm0
  mov rax, [rsp + 0]
  cmp rax, [rsp + 32]
  jne %%fail
  mov rax, [rsp + 8]
  cmp rax, [rsp + 40]
  jne %%fail
  mov rax, [rsp + 16]
  cmp rax, [rsp + 48]
  jne %%fail
  mov rax, [rsp + 24]
  cmp rax, [rsp + 56]
  je %%pass
%%fail:
  bts r15, %1
%%pass:
%endmacro

; Compute reference 128-bit 32-bit blend of vec_a (Src1) and vec_b (Src2)
; with imm %1, and upper 128-bits from %2 (0 = zeroed, 1 = vec_poison_hi).
%macro BUILD_BLEND32_128_REF 2
  lea rsi, [rel vec_a]
  lea rdi, [rel vec_b]
  %assign _lane 0
  %rep 4
    %if ((%1 >> _lane) & 1)
      mov eax, [rdi + _lane*4]
    %else
      mov eax, [rsi + _lane*4]
    %endif
    mov [rsp + 32 + _lane*4], eax
    %assign _lane _lane + 1
  %endrep
  %if %2 == 0
    mov qword [rsp + 48], 0
    mov qword [rsp + 56], 0
  %else
    lea rsi, [rel vec_a]
    mov rax, [rsi + 16]
    mov [rsp + 48], rax
    mov rax, [rsi + 24]
    mov [rsp + 56], rax
  %endif
%endmacro

; Test ALL 16 masks (0..15) for:
; - SSE blendps (preserves upper 128 bits of ymm0)
; - AVX 128-bit vblendps 3-op distinct (zeroes upper 128 bits of ymm0)
; - AVX 128-bit vblendps Dst==Src1 (zeroes upper 128 bits)
; - AVX 128-bit vblendps Dst==Src2 (zeroes upper 128 bits)
; - AVX 128-bit vblendps Src1==Src2 (zeroes upper 128 bits)
; - AVX 128-bit vpblendd 3-op distinct (zeroes upper 128 bits)
%assign _mask 0
%rep 16
  ; SSE blendps xmm0, xmm1, _mask (ymm0 holds vec_a including upper 128 bits)
  vmovdqu ymm0, [rel vec_a]
  vmovdqu ymm1, [rel vec_b]
  blendps xmm0, xmm1, _mask
  BUILD_BLEND32_128_REF _mask, 1
  CHECK_YMM0_AGAINST_REF 10

  ; AVX 128-bit vblendps xmm0, xmm1, xmm2, _mask (poison ymm0 upper 128 first)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vblendps xmm0, xmm1, xmm2, _mask
  BUILD_BLEND32_128_REF _mask, 0
  CHECK_YMM0_AGAINST_REF 11

  ; AVX 128-bit vblendps Dst==Src1 (xmm0, xmm0, xmm1)
  vmovdqu ymm0, [rel vec_a]
  vmovdqu ymm1, [rel vec_b]
  vblendps xmm0, xmm0, xmm1, _mask
  BUILD_BLEND32_128_REF _mask, 0
  CHECK_YMM0_AGAINST_REF 12

  ; AVX 128-bit vblendps Dst==Src2 (xmm0, xmm1, xmm0)
  vmovdqu ymm0, [rel vec_b]
  vmovdqu ymm1, [rel vec_a]
  vblendps xmm0, xmm1, xmm0, _mask
  BUILD_BLEND32_128_REF _mask, 0
  CHECK_YMM0_AGAINST_REF 13

  ; AVX 128-bit vblendps Src1==Src2 (xmm0, xmm1, xmm1 -> always vec_a low, 0 high)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vblendps xmm0, xmm1, xmm1, _mask
  BUILD_BLEND32_128_REF 0, 0
  CHECK_YMM0_AGAINST_REF 14

  ; AVX 128-bit vpblendd xmm0, xmm1, xmm2, _mask
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vpblendd xmm0, xmm1, xmm2, _mask
  BUILD_BLEND32_128_REF _mask, 0
  CHECK_YMM0_AGAINST_REF 15

  %assign _mask _mask + 1
%endrep

; 2b. 256-bit vpblendd across representative masks covering all 3-bit/2-bit/0/F combinations
%macro TEST_VPBLENDD_256 1
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vpblendd ymm0, ymm1, ymm2, %1
  lea rsi, [rel vec_a]
  lea rdi, [rel vec_b]
  %assign _lane 0
  %rep 8
    %if ((%1 >> _lane) & 1)
      mov eax, [rdi + _lane*4]
    %else
      mov eax, [rsi + _lane*4]
    %endif
    mov [rsp + 32 + _lane*4], eax
    %assign _lane _lane + 1
  %endrep
  CHECK_YMM0_AGAINST_REF 16
%endmacro

TEST_VPBLENDD_256 0x00
TEST_VPBLENDD_256 0xFF
TEST_VPBLENDD_256 0x7B
TEST_VPBLENDD_256 0xDE
TEST_VPBLENDD_256 0xE7
TEST_VPBLENDD_256 0xBD
TEST_VPBLENDD_256 0x3C
TEST_VPBLENDD_256 0xC3
TEST_VPBLENDD_256 0x5A
TEST_VPBLENDD_256 0xA5
TEST_VPBLENDD_256 0x69
TEST_VPBLENDD_256 0x96

; 2c. 128-bit and 256-bit vblendpd (all 4 and all 16 masks)
%assign _mask 0
%rep 4
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vblendpd xmm0, xmm1, xmm2, _mask
  lea rsi, [rel vec_a]
  lea rdi, [rel vec_b]
  %assign _lane 0
  %rep 2
    %if ((_mask >> _lane) & 1)
      mov rax, [rdi + _lane*8]
    %else
      mov rax, [rsi + _lane*8]
    %endif
    mov [rsp + 32 + _lane*8], rax
    %assign _lane _lane + 1
  %endrep
  mov qword [rsp + 48], 0
  mov qword [rsp + 56], 0
  CHECK_YMM0_AGAINST_REF 17
  %assign _mask _mask + 1
%endrep

%assign _mask 0
%rep 16
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vblendpd ymm0, ymm1, ymm2, _mask
  lea rsi, [rel vec_a]
  lea rdi, [rel vec_b]
  %assign _lane 0
  %rep 4
    %if ((_mask >> _lane) & 1)
      mov rax, [rdi + _lane*8]
    %else
      mov rax, [rsi + _lane*8]
    %endif
    mov [rsp + 32 + _lane*8], rax
    %assign _lane _lane + 1
  %endrep
  CHECK_YMM0_AGAINST_REF 18
  %assign _mask _mask + 1
%endrep

; 2d. 16-bit pblendw & vpblendw (128-bit and 256-bit) covering all coalesced & fast masks
%macro TEST_BLENDW 1
  ; SSE pblendw (preserves upper 128)
  vmovdqu ymm0, [rel vec_a]
  vmovdqu ymm1, [rel vec_b]
  pblendw xmm0, xmm1, %1
  lea rsi, [rel vec_a]
  lea rdi, [rel vec_b]
  %assign _w 0
  %rep 8
    %if ((%1 >> _w) & 1)
      mov ax, [rdi + _w*2]
    %else
      mov ax, [rsi + _w*2]
    %endif
    mov [rsp + 32 + _w*2], ax
    %assign _w _w + 1
  %endrep
  mov rax, [rsi + 16]
  mov [rsp + 48], rax
  mov rax, [rsi + 24]
  mov [rsp + 56], rax
  CHECK_YMM0_AGAINST_REF 19

  ; AVX 128-bit vpblendw (zeroes upper 128)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vpblendw xmm0, xmm1, xmm2, %1
  mov qword [rsp + 48], 0
  mov qword [rsp + 56], 0
  CHECK_YMM0_AGAINST_REF 20

  ; AVX 256-bit vpblendw (same 8-bit imm applied to both 128-bit lanes)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_a]
  vmovdqu ymm2, [rel vec_b]
  vpblendw ymm0, ymm1, ymm2, %1
  lea rsi, [rel vec_a]
  lea rdi, [rel vec_b]
  %assign _w 0
  %rep 8
    %if ((%1 >> _w) & 1)
      mov ax, [rdi + 16 + _w*2]
    %else
      mov ax, [rsi + 16 + _w*2]
    %endif
    mov [rsp + 48 + _w*2], ax
    %assign _w _w + 1
  %endrep
  CHECK_YMM0_AGAINST_REF 21
%endmacro

TEST_BLENDW 0x00
TEST_BLENDW 0xFF
TEST_BLENDW 0x55
TEST_BLENDW 0xAA
TEST_BLENDW 0x33
TEST_BLENDW 0xCC
TEST_BLENDW 0x0F
TEST_BLENDW 0xF0
TEST_BLENDW 0x03
TEST_BLENDW 0x0C
TEST_BLENDW 0x30
TEST_BLENDW 0xC0
TEST_BLENDW 0xFC
TEST_BLENDW 0xF3
TEST_BLENDW 0xCF
TEST_BLENDW 0x3F
TEST_BLENDW 0x07
TEST_BLENDW 0x1F
TEST_BLENDW 0xE0
TEST_BLENDW 0xF8
TEST_BLENDW 0x73
TEST_BLENDW 0x77
TEST_BLENDW 0xA7
TEST_BLENDW 0x5D

; =====================================================================
; Section 3: PShufWLane (PSHUFLW / PSHUFHW / VPSHUFLW / VPSHUFHW)
; =====================================================================
; Build 128-bit or 256-bit reference for pshuflw (Low=1) / pshufhw (Low=0)
%macro BUILD_PSHUFW_LANE_REF 4
  ; %1 = imm, %2 = Low (1=LW, 0=HW), %3 = byte offset in vec_words (0 or 16), %4 = dst offset in rsp (32 or 48)
  lea rsi, [rel vec_words]
  %assign _i 0
  %rep 8
    %if %2 == 1
      %if _i < 4
        %assign _src ((%1 >> (_i * 2)) & 3)
      %else
        %assign _src _i
      %endif
    %else
      %if _i < 4
        %assign _src _i
      %else
        %assign _src (4 + ((%1 >> ((_i - 4) * 2)) & 3))
      %endif
    %endif
    mov ax, [rsi + %3 + _src*2]
    mov [rsp + %4 + _i*2], ax
    %assign _i _i + 1
  %endrep
%endmacro

%macro TEST_PSHUFW_ALL 1
  ; --- PSHUFLW ---
  ; SSE Dst != Src (upper 128 of ymm0 preserved from vec_poison)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_words]
  pshuflw xmm0, xmm1, %1
  BUILD_PSHUFW_LANE_REF %1, 1, 0, 32
  lea rsi, [rel vec_poison]
  mov rax, [rsi + 16]
  mov [rsp + 48], rax
  mov rax, [rsi + 24]
  mov [rsp + 56], rax
  CHECK_YMM0_AGAINST_REF 22

  ; SSE Dst == Src (in-place, upper 128 of ymm0 preserved from vec_words)
  vmovdqu ymm0, [rel vec_words]
  pshuflw xmm0, xmm0, %1
  BUILD_PSHUFW_LANE_REF %1, 1, 0, 32
  lea rsi, [rel vec_words]
  mov rax, [rsi + 16]
  mov [rsp + 48], rax
  mov rax, [rsi + 24]
  mov [rsp + 56], rax
  CHECK_YMM0_AGAINST_REF 23

  ; AVX 128-bit vpshuflw (Dst != Src, upper 128 zeroed)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_words]
  vpshuflw xmm0, xmm1, %1
  BUILD_PSHUFW_LANE_REF %1, 1, 0, 32
  mov qword [rsp + 48], 0
  mov qword [rsp + 56], 0
  CHECK_YMM0_AGAINST_REF 24

  ; AVX 256-bit vpshuflw (Dst != Src)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_words]
  vpshuflw ymm0, ymm1, %1
  BUILD_PSHUFW_LANE_REF %1, 1, 0, 32
  BUILD_PSHUFW_LANE_REF %1, 1, 16, 48
  CHECK_YMM0_AGAINST_REF 25

  ; AVX 256-bit vpshuflw (Dst == Src, in-place)
  vmovdqu ymm0, [rel vec_words]
  vpshuflw ymm0, ymm0, %1
  CHECK_YMM0_AGAINST_REF 26

  ; --- PSHUFHW ---
  ; SSE Dst != Src (upper 128 of ymm0 preserved from vec_poison)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_words]
  pshufhw xmm0, xmm1, %1
  BUILD_PSHUFW_LANE_REF %1, 0, 0, 32
  lea rsi, [rel vec_poison]
  mov rax, [rsi + 16]
  mov [rsp + 48], rax
  mov rax, [rsi + 24]
  mov [rsp + 56], rax
  CHECK_YMM0_AGAINST_REF 27

  ; SSE Dst == Src (in-place)
  vmovdqu ymm0, [rel vec_words]
  pshufhw xmm0, xmm0, %1
  BUILD_PSHUFW_LANE_REF %1, 0, 0, 32
  lea rsi, [rel vec_words]
  mov rax, [rsi + 16]
  mov [rsp + 48], rax
  mov rax, [rsi + 24]
  mov [rsp + 56], rax
  CHECK_YMM0_AGAINST_REF 28

  ; AVX 128-bit vpshufhw (Dst != Src, upper 128 zeroed)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_words]
  vpshufhw xmm0, xmm1, %1
  BUILD_PSHUFW_LANE_REF %1, 0, 0, 32
  mov qword [rsp + 48], 0
  mov qword [rsp + 56], 0
  CHECK_YMM0_AGAINST_REF 29

  ; AVX 256-bit vpshufhw (Dst != Src)
  vmovdqu ymm0, [rel vec_poison]
  vmovdqu ymm1, [rel vec_words]
  vpshufhw ymm0, ymm1, %1
  BUILD_PSHUFW_LANE_REF %1, 0, 0, 32
  BUILD_PSHUFW_LANE_REF %1, 0, 16, 48
  CHECK_YMM0_AGAINST_REF 30

  ; AVX 256-bit vpshufhw (Dst == Src, in-place)
  vmovdqu ymm0, [rel vec_words]
  vpshufhw ymm0, ymm0, %1
  CHECK_YMM0_AGAINST_REF 31
%endmacro

; Identity & broadcasts
TEST_PSHUFW_ALL 0xE4
TEST_PSHUFW_ALL 0x00
TEST_PSHUFW_ALL 0x55
TEST_PSHUFW_ALL 0xAA
TEST_PSHUFW_ALL 0xFF
; 32-bit pair duplicates
TEST_PSHUFW_ALL 0x44
TEST_PSHUFW_ALL 0xEE
; Reversals & swaps
TEST_PSHUFW_ALL 0xB1
TEST_PSHUFW_ALL 0x1B
TEST_PSHUFW_ALL 0x4E
; Zip / Trn 16-bit pair duplicates
TEST_PSHUFW_ALL 0x50
TEST_PSHUFW_ALL 0xFA
TEST_PSHUFW_ALL 0xA0
TEST_PSHUFW_ALL 0xF5
; All 12 single-element self-inserts
TEST_PSHUFW_ALL 0xE5
TEST_PSHUFW_ALL 0xE6
TEST_PSHUFW_ALL 0xE7
TEST_PSHUFW_ALL 0xE0
TEST_PSHUFW_ALL 0xE8
TEST_PSHUFW_ALL 0xEC
TEST_PSHUFW_ALL 0xC4
TEST_PSHUFW_ALL 0xD4
TEST_PSHUFW_ALL 0xF4
TEST_PSHUFW_ALL 0x24
TEST_PSHUFW_ALL 0x64
TEST_PSHUFW_ALL 0xA4
; Table-lookup fallbacks
TEST_PSHUFW_ALL 0x01
TEST_PSHUFW_ALL 0x39
TEST_PSHUFW_ALL 0x93
TEST_PSHUFW_ALL 0x72

mov rax, r15
hlt

align 32
vec_a:
  dd 0x10110000, 0x10110001, 0x10110002, 0x10110003
  dd 0x10110004, 0x10110005, 0x10110006, 0x10110007

align 32
vec_b:
  dd 0x20220000, 0x20220001, 0x20220002, 0x20220003
  dd 0x20220004, 0x20220005, 0x20220006, 0x20220007

align 32
vec_poison:
  dq 0xdeadbeef00000001, 0xdeadbeef00000002
  dq 0xdeadbeef00000003, 0xdeadbeef00000004

align 32
vec_words:
  dw 0x1100, 0x1101, 0x1102, 0x1103, 0x1104, 0x1105, 0x1106, 0x1107
  dw 0x2208, 0x2209, 0x220a, 0x220b, 0x220c, 0x220d, 0x220e, 0x220f
