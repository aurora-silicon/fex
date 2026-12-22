%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify AVX128 VPERMILPD/VPERMILPS, VPERMD/VPERMPS, 256-bit wide shifts
; (VPSLLW/D/Q, VPSRLW/D/Q, VPSRAW/D), and 256-bit variable shifts
; (VPSLLVD/Q, VPSRLVD/Q, VPSRAVD) across dirty control/shift bits,
; saturation boundaries (>=16/32/64/128/2^32/2^63), dirty upper XMM shift
; counts, sign-extension, register aliasing, memory operands, and XMM
; upper-128 zeroing.

mov rsp, 0xe0000800
xor r15, r15 ; error bitmask (must remain 0)

; Scratch layout off rsp:
;   [rsp +   0 ..  31] = Src1
;   [rsp +  32 ..  63] = Src2 / Indices / Counts
;   [rsp +  64 ..  95] = Actual output
;   [rsp +  96 .. 127] = Expected output

%macro check_buf32 1
  mov rax, [rsp + 64]
  cmp rax, [rsp + 96]
  jne %%fail
  mov rax, [rsp + 72]
  cmp rax, [rsp + 104]
  jne %%fail
  mov rax, [rsp + 80]
  cmp rax, [rsp + 112]
  jne %%fail
  mov rax, [rsp + 88]
  cmp rax, [rsp + 120]
  jne %%fail
  jmp %%ok
%%fail:
  bts r15, %1
%%ok:
%endmacro

; -------------------------------------------------------------------
; 1. VPERMILPD (128-bit & 256-bit, dirty bits, aliasing, memory)
; -------------------------------------------------------------------
mov rax, 0x1111222233334442 ; bit1 = 1
mov [rsp + 0], rax
mov rax, 0x5555666677778880 ; bit1 = 0
mov [rsp + 8], rax
mov rax, 0x9999aaaabbbbccc2 ; bit1 = 1
mov [rsp + 16], rax
mov rax, 0xddddeeeeffff0003 ; bit1 = 1
mov [rsp + 24], rax

; Indices with dirty bit 0 and dirty bits [63:2]
mov rax, 0xfffffffffffffffd ; bit1 = 0 -> q0
mov [rsp + 32], rax
mov rax, 0x8000000000000002 ; bit1 = 1 -> q1
mov [rsp + 40], rax
mov rax, 0x7ffffffffffffffe ; bit1 = 1 -> q3
mov [rsp + 48], rax
mov rax, 0x0000000000000001 ; bit1 = 0 -> q2
mov [rsp + 56], rax

; 128-bit VPERMILPD must zero upper 128 bits of destination YMM
vpcmpeqd ymm0, ymm0, ymm0
vmovdqu ymm1, [rsp + 0]
vmovdqu ymm2, [rsp + 32]
vpermilpd xmm0, xmm1, xmm2
vmovdqu [rsp + 64], ymm0

mov rax, [rsp + 0]
mov [rsp + 96], rax
mov rax, [rsp + 8]
mov [rsp + 104], rax
xor rax, rax
mov [rsp + 112], rax
mov [rsp + 120], rax
check_buf32 0

; 256-bit VPERMILPD reg-reg and reg-mem
vpermilpd ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
mov rax, [rsp + 0]
mov [rsp + 96], rax
mov rax, [rsp + 8]
mov [rsp + 104], rax
mov rax, [rsp + 24]
mov [rsp + 112], rax
mov rax, [rsp + 16]
mov [rsp + 120], rax
check_buf32 1

vpermilpd ymm0, ymm1, [rsp + 32]
vmovdqu [rsp + 64], ymm0
check_buf32 2

; Aliasing: dst == src1, dst == src2
vmovdqu ymm0, [rsp + 0]
vpermilpd ymm0, ymm0, ymm2
vmovdqu [rsp + 64], ymm0
check_buf32 3

vmovdqu ymm0, [rsp + 32]
vpermilpd ymm0, ymm1, ymm0
vmovdqu [rsp + 64], ymm0
check_buf32 4

; Aliasing: dst == src1 == src2 (uses bit1 of Src1 lanes: 1, 0, 1, 1 -> q1, q0, q3, q3)
vmovdqu ymm0, [rsp + 0]
vpermilpd ymm0, ymm0, ymm0
vmovdqu [rsp + 64], ymm0
mov rax, [rsp + 8]
mov [rsp + 96], rax
mov rax, [rsp + 0]
mov [rsp + 104], rax
mov rax, [rsp + 24]
mov [rsp + 112], rax
mov rax, [rsp + 24]
mov [rsp + 120], rax
check_buf32 5

; -------------------------------------------------------------------
; 2. VPERMILPS (128-bit & 256-bit, dirty upper 30 bits, aliasing, mem)
; -------------------------------------------------------------------
mov dword [rsp +  0], 0x10101010
mov dword [rsp +  4], 0x21212121
mov dword [rsp +  8], 0x32323232
mov dword [rsp + 12], 0x43434343
mov dword [rsp + 16], 0x54545454
mov dword [rsp + 20], 0x65656565
mov dword [rsp + 24], 0x76767676
mov dword [rsp + 28], 0x87878787

mov dword [rsp + 32], 0xffffffff ; &3 = 3 -> 0x43434343
mov dword [rsp + 36], 0x80000001 ; &3 = 1 -> 0x21212121
mov dword [rsp + 40], 0x7ffffffc ; &3 = 0 -> 0x10101010
mov dword [rsp + 44], 0x1234567a ; &3 = 2 -> 0x32323232
mov dword [rsp + 48], 0xabcdef02 ; &3 = 2 -> 0x76767676
mov dword [rsp + 52], 0x00000002 ; &3 = 2 -> 0x76767676
mov dword [rsp + 56], 0xdeadbee3 ; &3 = 3 -> 0x87878787
mov dword [rsp + 60], 0xcafebab1 ; &3 = 1 -> 0x65656565

; 128-bit VPERMILPS + upper-128 zeroing
vpcmpeqd ymm0, ymm0, ymm0
vmovdqu ymm1, [rsp + 0]
vmovdqu ymm2, [rsp + 32]
vpermilps xmm0, xmm1, xmm2
vmovdqu [rsp + 64], ymm0
mov dword [rsp +  96], 0x43434343
mov dword [rsp + 100], 0x21212121
mov dword [rsp + 104], 0x10101010
mov dword [rsp + 108], 0x32323232
mov qword [rsp + 112], 0
mov qword [rsp + 120], 0
check_buf32 6

; 256-bit VPERMILPS reg, mem, and aliasing
vpermilps ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
mov dword [rsp + 112], 0x76767676
mov dword [rsp + 116], 0x76767676
mov dword [rsp + 120], 0x87878787
mov dword [rsp + 124], 0x65656565
check_buf32 7

vpermilps ymm0, ymm1, [rsp + 32]
vmovdqu [rsp + 64], ymm0
check_buf32 8

vmovdqu ymm0, [rsp + 0]
vpermilps ymm0, ymm0, ymm2
vmovdqu [rsp + 64], ymm0
check_buf32 9

; -------------------------------------------------------------------
; 3. VPERMD & VPERMPS (256-bit cross-lane 0..7, dirty upper 29 bits)
; -------------------------------------------------------------------
mov dword [rsp +  0], 0xa0000000
mov dword [rsp +  4], 0xa1010101
mov dword [rsp +  8], 0xa2020202
mov dword [rsp + 12], 0xa3030303
mov dword [rsp + 16], 0xa4040404
mov dword [rsp + 20], 0xa5050505
mov dword [rsp + 24], 0xa6060606
mov dword [rsp + 28], 0xa7070707

mov dword [rsp + 32], 0xffffffff ; &7 = 7
mov dword [rsp + 36], 0x80000004 ; &7 = 4
mov dword [rsp + 40], 0x7ffffffb ; &7 = 3
mov dword [rsp + 44], 0x12345678 ; &7 = 0
mov dword [rsp + 48], 0xabcdef0e ; &7 = 6
mov dword [rsp + 52], 0x00000005 ; &7 = 5
mov dword [rsp + 56], 0xdeadbeea ; &7 = 2
mov dword [rsp + 60], 0xcafebab9 ; &7 = 1

mov dword [rsp +  96], 0xa7070707
mov dword [rsp + 100], 0xa4040404
mov dword [rsp + 104], 0xa3030303
mov dword [rsp + 108], 0xa0000000
mov dword [rsp + 112], 0xa6060606
mov dword [rsp + 116], 0xa5050505
mov dword [rsp + 120], 0xa2020202
mov dword [rsp + 124], 0xa1010101

vmovdqu ymm1, [rsp + 32] ; indices
vmovdqu ymm2, [rsp + 0]  ; data
vpermd ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
check_buf32 10

vpermd ymm0, ymm1, [rsp + 0]
vmovdqu [rsp + 64], ymm0
check_buf32 11

vpermps ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
check_buf32 12

vpermps ymm0, ymm1, [rsp + 0]
vmovdqu [rsp + 64], ymm0
check_buf32 13

; Aliasing dst == idx and dst == data
vmovdqu ymm0, [rsp + 32]
vpermd ymm0, ymm0, ymm2
vmovdqu [rsp + 64], ymm0
check_buf32 14

vmovdqu ymm0, [rsp + 0]
vpermps ymm0, ymm1, ymm0
vmovdqu [rsp + 64], ymm0
check_buf32 15

; -------------------------------------------------------------------
; 4. 256-bit wide shifts (VPSLLW/D/Q, VPSRLW/D/Q, VPSRAW/D)
;    Exhaustive count table with dirty upper 64 bits in count XMM.
; -------------------------------------------------------------------
; Src1 pattern mixes positive, negative, MSB-only, LSB-only across both halves
mov rax, 0x80017ffe1234abcd
mov [rsp + 0], rax
mov rax, 0xffff000180007fff
mov [rsp + 8], rax
mov rax, 0xdeadbeefcafebabe
mov [rsp + 16], rax
mov rax, 0x7fffffff80000001
mov [rsp + 24], rax

; Store count table at [rsp + 256] (22 qwords)
mov qword [rsp + 256 +   0], 0
mov qword [rsp + 256 +   8], 1
mov qword [rsp + 256 +  16], 7
mov qword [rsp + 256 +  24], 15
mov qword [rsp + 256 +  32], 16
mov qword [rsp + 256 +  40], 17
mov qword [rsp + 256 +  48], 31
mov qword [rsp + 256 +  56], 32
mov qword [rsp + 256 +  64], 33
mov qword [rsp + 256 +  72], 63
mov qword [rsp + 256 +  80], 64
mov qword [rsp + 256 +  88], 65
mov qword [rsp + 256 +  96], 127
mov qword [rsp + 256 + 104], 128
mov qword [rsp + 256 + 112], 255
mov qword [rsp + 256 + 120], 256
mov rax, 0x0000000100000000
mov [rsp + 256 + 128], rax
mov rax, 0x7fffffffffffff00
mov [rsp + 256 + 136], rax
mov rax, 0x7fffffffffffffff
mov [rsp + 256 + 144], rax
mov rax, 0x8000000000000001
mov [rsp + 256 + 152], rax
mov rax, 0xffffffffffffff00
mov [rsp + 256 + 160], rax
mov rax, 0xffffffffffffffff
mov [rsp + 256 + 168], rax

vmovdqu ymm1, [rsp + 0]
xor rbx, rbx ; table index 0..21

.wide_loop:
  mov r8, [rsp + 256 + rbx*8] ; 64-bit shift count
  mov [rsp + 32], r8
  ; Dirty upper 64 bits of XMM count register must be ignored
  mov rax, 0xffffffffffffffff
  mov [rsp + 40], rax
  vmovdqu xmm2, [rsp + 32]

  ; --- VPSLLW ymm0, ymm1, xmm2 ---
  vpsllw ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_sllw:
  movzx eax, word [rsp + r9*2]
  cmp r8, 16
  jae .ref_sllw_zero
  mov cl, r8b
  shl ax, cl
  jmp .ref_sllw_store
.ref_sllw_zero:
  xor eax, eax
.ref_sllw_store:
  mov [rsp + 96 + r9*2], ax
  inc r9
  cmp r9, 16
  jl .ref_sllw
  check_buf32 16

  ; --- VPSRLW ymm0, ymm1, xmm2 ---
  vpsrlw ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_srlw:
  movzx eax, word [rsp + r9*2]
  cmp r8, 16
  jae .ref_srlw_zero
  mov cl, r8b
  shr ax, cl
  jmp .ref_srlw_store
.ref_srlw_zero:
  xor eax, eax
.ref_srlw_store:
  mov [rsp + 96 + r9*2], ax
  inc r9
  cmp r9, 16
  jl .ref_srlw
  check_buf32 17

  ; --- VPSRAW ymm0, ymm1, xmm2 ---
  vpsraw ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_sraw:
  movsx eax, word [rsp + r9*2]
  mov rcx, r8
  cmp rcx, 15
  jbe .ref_sraw_shift
  mov rcx, 15
.ref_sraw_shift:
  sar ax, cl
  mov [rsp + 96 + r9*2], ax
  inc r9
  cmp r9, 16
  jl .ref_sraw
  check_buf32 18

  ; --- VPSLLD ymm0, ymm1, xmm2 ---
  vpslld ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_slld:
  mov eax, [rsp + r9*4]
  cmp r8, 32
  jae .ref_slld_zero
  mov cl, r8b
  shl eax, cl
  jmp .ref_slld_store
.ref_slld_zero:
  xor eax, eax
.ref_slld_store:
  mov [rsp + 96 + r9*4], eax
  inc r9
  cmp r9, 8
  jl .ref_slld
  check_buf32 19

  ; --- VPSRLD ymm0, ymm1, xmm2 ---
  vpsrld ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_srld:
  mov eax, [rsp + r9*4]
  cmp r8, 32
  jae .ref_srld_zero
  mov cl, r8b
  shr eax, cl
  jmp .ref_srld_store
.ref_srld_zero:
  xor eax, eax
.ref_srld_store:
  mov [rsp + 96 + r9*4], eax
  inc r9
  cmp r9, 8
  jl .ref_srld
  check_buf32 20

  ; --- VPSRAD ymm0, ymm1, xmm2 ---
  vpsrad ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_srad:
  mov eax, [rsp + r9*4]
  mov rcx, r8
  cmp rcx, 31
  jbe .ref_srad_shift
  mov rcx, 31
.ref_srad_shift:
  sar eax, cl
  mov [rsp + 96 + r9*4], eax
  inc r9
  cmp r9, 8
  jl .ref_srad
  check_buf32 21

  ; --- VPSLLQ / VPSRLQ ymm0, ymm1, xmm2 ---
  ; Skip bit-63-set counts on 64-bit wide shifts so SVE runs under the VIXL simulator
  ; do not hit VIXL's signed lsl_z_p_zz / lsr_z_p_zz shift-count handling; counts up
  ; through 0x7fffffffffffff00 / 0x7fffffffffffffff still cover >=64, >=128, >=256,
  ; and low-byte-zero overflow cases (and bit-63-set counts are covered by the 16/32-bit
  ; wide shifts above using the same AdvSIMD clamp and by VPSLLVQ/VPSRLVQ below).
  test r8, r8
  js .skip_64bit_wide

  vpsllq ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_sllq:
  mov rax, [rsp + r9*8]
  cmp r8, 64
  jae .ref_sllq_zero
  mov cl, r8b
  shl rax, cl
  jmp .ref_sllq_store
.ref_sllq_zero:
  xor eax, eax
.ref_sllq_store:
  mov [rsp + 96 + r9*8], rax
  inc r9
  cmp r9, 4
  jl .ref_sllq
  check_buf32 22

  vpsrlq ymm0, ymm1, xmm2
  vmovdqu [rsp + 64], ymm0
  xor r9, r9
.ref_srlq:
  mov rax, [rsp + r9*8]
  cmp r8, 64
  jae .ref_srlq_zero
  mov cl, r8b
  shr rax, cl
  jmp .ref_srlq_store
.ref_srlq_zero:
  xor eax, eax
.ref_srlq_store:
  mov [rsp + 96 + r9*8], rax
  inc r9
  cmp r9, 4
  jl .ref_srlq
  check_buf32 23

.skip_64bit_wide:
  inc rbx
  cmp rbx, 22
  jl .wide_loop

; Wide shift memory count + dst==src2 aliasing
mov qword [rsp + 32], 5
mov rax, 0xdeadbeefcafebabe
mov [rsp + 40], rax
vpsrld ymm0, ymm1, [rsp + 32]
vmovdqu [rsp + 64], ymm0
vmovdqu xmm3, [rsp + 32]
vpsrld ymm3, ymm1, xmm3
vmovdqu [rsp + 96], ymm3
check_buf32 24

; -------------------------------------------------------------------
; 5. 256-bit variable shifts (VPSLLVD, VPSRLVD, VPSRAVD, VPSLLVQ, VPSRLVQ)
; -------------------------------------------------------------------
mov dword [rsp + 32], 0
mov dword [rsp + 36], 1
mov dword [rsp + 40], 15
mov dword [rsp + 44], 31
mov dword [rsp + 48], 32
mov dword [rsp + 52], 33
mov dword [rsp + 56], 0x80000001
mov dword [rsp + 60], 0xffffffff
vmovdqu ymm2, [rsp + 32]

; VPSLLVD
vpsllvd ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
xor r9, r9
.ref_sllvd:
  mov eax, [rsp + r9*4]
  mov edx, [rsp + 32 + r9*4]
  cmp edx, 32
  jae .ref_sllvd_z
  mov cl, dl
  shl eax, cl
  jmp .ref_sllvd_s
.ref_sllvd_z:
  xor eax, eax
.ref_sllvd_s:
  mov [rsp + 96 + r9*4], eax
  inc r9
  cmp r9, 8
  jl .ref_sllvd
check_buf32 25

; VPSRLVD (reg and mem)
vpsrlvd ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
xor r9, r9
.ref_srlvd:
  mov eax, [rsp + r9*4]
  mov edx, [rsp + 32 + r9*4]
  cmp edx, 32
  jae .ref_srlvd_z
  mov cl, dl
  shr eax, cl
  jmp .ref_srlvd_s
.ref_srlvd_z:
  xor eax, eax
.ref_srlvd_s:
  mov [rsp + 96 + r9*4], eax
  inc r9
  cmp r9, 8
  jl .ref_srlvd
check_buf32 26

vpsrlvd ymm0, ymm1, [rsp + 32]
vmovdqu [rsp + 64], ymm0
check_buf32 27

; VPSRAVD
vpsravd ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
xor r9, r9
.ref_sravd:
  mov eax, [rsp + r9*4]
  mov edx, [rsp + 32 + r9*4]
  cmp edx, 31
  jbe .ref_sravd_sh
  mov edx, 31
.ref_sravd_sh:
  mov cl, dl
  sar eax, cl
  mov [rsp + 96 + r9*4], eax
  inc r9
  cmp r9, 8
  jl .ref_sravd
check_buf32 28

; VPSLLVQ & VPSRLVQ with 64-bit counts spanning 0, 63, 64, 0xffffffffffffff00
mov qword [rsp + 32], 0
mov qword [rsp + 40], 63
mov qword [rsp + 48], 64
mov rax, 0xffffffffffffff00
mov [rsp + 56], rax
vmovdqu ymm2, [rsp + 32]

vpsllvq ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
xor r9, r9
.ref_sllvq:
  mov rax, [rsp + r9*8]
  mov rdx, [rsp + 32 + r9*8]
  cmp rdx, 64
  jae .ref_sllvq_z
  mov cl, dl
  shl rax, cl
  jmp .ref_sllvq_s
.ref_sllvq_z:
  xor eax, eax
.ref_sllvq_s:
  mov [rsp + 96 + r9*8], rax
  inc r9
  cmp r9, 4
  jl .ref_sllvq
check_buf32 29

vpsrlvq ymm0, ymm1, ymm2
vmovdqu [rsp + 64], ymm0
xor r9, r9
.ref_srlvq:
  mov rax, [rsp + r9*8]
  mov rdx, [rsp + 32 + r9*8]
  cmp rdx, 64
  jae .ref_srlvq_z
  mov cl, dl
  shr rax, cl
  jmp .ref_srlvq_s
.ref_srlvq_z:
  xor eax, eax
.ref_srlvq_s:
  mov [rsp + 96 + r9*8], rax
  inc r9
  cmp r9, 4
  jl .ref_srlvq
check_buf32 30

; Second 64-bit count vector: 1, 32, 0x8000000000000001, 0xffffffffffffffff (with memory operand)
mov qword [rsp + 32], 1
mov qword [rsp + 40], 32
mov rax, 0x8000000000000001
mov [rsp + 48], rax
mov rax, 0xffffffffffffffff
mov [rsp + 56], rax
vpsrlvq ymm0, ymm1, [rsp + 32]
vmovdqu [rsp + 64], ymm0
xor r9, r9
.ref_srlvq2:
  mov rax, [rsp + r9*8]
  mov rdx, [rsp + 32 + r9*8]
  cmp rdx, 64
  jae .ref_srlvq2_z
  mov cl, dl
  shr rax, cl
  jmp .ref_srlvq2_s
.ref_srlvq2_z:
  xor eax, eax
.ref_srlvq2_s:
  mov [rsp + 96 + r9*8], rax
  inc r9
  cmp r9, 4
  jl .ref_srlvq2
check_buf32 31

mov rax, r15
hlt
