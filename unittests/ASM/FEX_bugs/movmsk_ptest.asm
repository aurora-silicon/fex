%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify constant-load-free MOVMSKPS / VMOVMSKPS / VMOVMSKPD bit-packing
; across all sign-bit patterns with dirty non-sign payloads, and verify
; PTEST / VPTEST self-test fast paths and umaxp reduction including
; bit-63/bit-127/bit-255-set SF=0 edge cases.

mov rsp, 0xe0000800
xor r15, r15 ; error accumulator (must remain 0)

; -------------------------------------------------------------------
; 1. Exhaustive 128-bit MOVMSKPS & VMOVMSKPS (all 16 sign patterns)
; -------------------------------------------------------------------
xor rcx, rcx ; pattern 0..15
.loop_f32_128:
  ; Build 4 floats at [rsp] with sign bits from rcx and dirty lower 31 bits
  xor rdx, rdx
.build_f32_128:
  mov eax, ecx
  bt eax, edx
  setc al
  movzx eax, al
  shl eax, 31
  ; Mix dirty lower 31 bits (all ones on even lanes, 0x55555555 on odd lanes)
  test edx, 1
  jnz .odd_f32_128
  or eax, 0x7fffffff
  jmp .store_f32_128
.odd_f32_128:
  or eax, 0x55555555
.store_f32_128:
  mov [rsp + rdx*4], eax
  inc edx
  cmp edx, 4
  jl .build_f32_128

  movups xmm0, [rsp]
  mov rax, -1
  movmskps eax, xmm0
  cmp rax, rcx
  je .ok_movmskps_32
  or r15, 1
.ok_movmskps_32:

  mov rax, -1
  movmskps rax, xmm0
  cmp rax, rcx
  je .ok_movmskps_64
  or r15, 2
.ok_movmskps_64:

  mov rax, -1
  vmovmskps rax, xmm0
  cmp rax, rcx
  je .ok_vmovmskps_128
  or r15, 4
.ok_vmovmskps_128:

  inc rcx
  cmp rcx, 16
  jl .loop_f32_128

; -------------------------------------------------------------------
; 2. Exhaustive 256-bit VMOVMSKPS (all 256 sign patterns)
; -------------------------------------------------------------------
xor rcx, rcx ; pattern 0..255
.loop_f32_256:
  xor rdx, rdx
.build_f32_256:
  mov eax, ecx
  bt eax, edx
  setc al
  movzx eax, al
  shl eax, 31
  or eax, 0x7fffffff
  mov [rsp + rdx*4], eax
  inc edx
  cmp edx, 8
  jl .build_f32_256

  vmovups ymm0, [rsp]
  mov rax, -1
  vmovmskps rax, ymm0
  cmp rax, rcx
  je .ok_vmovmskps_256
  or r15, 8
.ok_vmovmskps_256:

  inc rcx
  cmp rcx, 256
  jl .loop_f32_256

; -------------------------------------------------------------------
; 3. Exhaustive 256-bit VMOVMSKPD (all 16 sign patterns)
; -------------------------------------------------------------------
xor rcx, rcx ; pattern 0..15
.loop_f64_256:
  xor rdx, rdx
.build_f64_256:
  mov eax, ecx
  bt eax, edx
  setc al
  movzx rax, al
  shl rax, 63
  mov r8, 0x7fffffffffffffff
  or rax, r8
  mov [rsp + rdx*8], rax
  inc edx
  cmp edx, 4
  jl .build_f64_256

  vmovupd ymm0, [rsp]
  mov rax, -1
  vmovmskpd rax, ymm0
  cmp rax, rcx
  je .ok_vmovmskpd_256
  or r15, 16
.ok_vmovmskpd_256:

  inc rcx
  cmp rcx, 16
  jl .loop_f64_256

; -------------------------------------------------------------------
; 4. PTEST / VPTEST self-test & bit-63/127/255 SF=0 checks
;    RFLAGS mask 0x8d5 = OF(11)|SF(7)|ZF(6)|AF(4)|PF(2)|CF(0)
; -------------------------------------------------------------------

; 4a. ptest xmm0, xmm0 with zero -> ZF=1, CF=1, SF=OF=PF=AF=0 (0x041)
vpxor xmm0, xmm0, xmm0
mov rax, 0x8d5
push rax
popfq
ptest xmm0, xmm0
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x041
je .ok_ptest_self_zero
or r15, 32
.ok_ptest_self_zero:

; 4b. ptest xmm0, xmm0 with ONLY bit 63 set -> ZF=0, CF=1, SF=0 (0x001)
mov r8, 0x8000000000000000
mov [rsp], r8
mov qword [rsp + 8], 0
movdqu xmm0, [rsp]
mov rax, 0x8d5
push rax
popfq
ptest xmm0, xmm0
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x001
je .ok_ptest_self_bit63
or r15, 64
.ok_ptest_self_bit63:

; 4c. ptest xmm0, xmm0 with ONLY bit 127 set -> ZF=0, CF=1, SF=0 (0x001)
mov qword [rsp], 0
mov [rsp + 8], r8
movdqu xmm0, [rsp]
mov rax, 0x8d5
push rax
popfq
ptest xmm0, xmm0
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x001
je .ok_ptest_self_bit127
or r15, 128
.ok_ptest_self_bit127:

; 4d. vptest ymm0, ymm0 with zero -> 0x041
vpxor ymm0, ymm0, ymm0
mov rax, 0x8d5
push rax
popfq
vptest ymm0, ymm0
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x041
je .ok_vptest256_self_zero
or r15, 256
.ok_vptest256_self_zero:

; 4e. vptest ymm0, ymm0 with ONLY bit 255 set -> ZF=0, CF=1, SF=0 (0x001)
mov qword [rsp], 0
mov qword [rsp + 8], 0
mov qword [rsp + 16], 0
mov [rsp + 24], r8
vmovdqu ymm0, [rsp]
mov rax, 0x8d5
push rax
popfq
vptest ymm0, ymm0
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x001
je .ok_vptest256_self_bit255
or r15, 512
.ok_vptest256_self_bit255:

; 4f. vptest ymm0, ymm0 with ONLY bit 191 set -> ZF=0, CF=1, SF=0 (0x001)
mov qword [rsp], 0
mov qword [rsp + 8], 0
mov [rsp + 16], r8
mov qword [rsp + 24], 0
vmovdqu ymm0, [rsp]
mov rax, 0x8d5
push rax
popfq
vptest ymm0, ymm0
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x001
je .ok_vptest256_self_bit191
or r15, 1024
.ok_vptest256_self_bit191:

; -------------------------------------------------------------------
; 5. Non-self PTEST / VPTEST (umaxp Test2 path + all 4 (ZF, CF) states)
; -------------------------------------------------------------------

; 5a. Dest=0, Src={0, 0x8000000000000000} -> ZF=1, CF=0, SF=0 (0x040)
vpxor xmm0, xmm0, xmm0
mov qword [rsp], 0
mov [rsp + 8], r8
movdqu xmm1, [rsp]
mov rax, 0x8d5
push rax
popfq
ptest xmm0, xmm1
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x040
je .ok_ptest_diff_zf1_cf0
or r15, 2048
.ok_ptest_diff_zf1_cf0:

; 5b. Dest={0x8000000000000000, 1}, Src={0x8000000000000000, 0} -> ZF=0, CF=1, SF=0 (0x001)
mov [rsp], r8
mov qword [rsp + 8], 1
movdqu xmm0, [rsp]
mov [rsp], r8
mov qword [rsp + 8], 0
movdqu xmm1, [rsp]
mov rax, 0x8d5
push rax
popfq
ptest xmm0, xmm1
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x001
je .ok_ptest_diff_zf0_cf1
or r15, 4096
.ok_ptest_diff_zf0_cf1:

; 5c. 256-bit vptest ymm0, ymm1: overlap in low + extra bit255 in high -> ZF=0, CF=0, SF=0 (0x000)
mov qword [rsp], 1
mov qword [rsp + 8], 0
mov qword [rsp + 16], 0
mov qword [rsp + 24], 0
vmovdqu ymm0, [rsp]
mov qword [rsp], 1
mov qword [rsp + 8], 0
mov qword [rsp + 16], 0
mov [rsp + 24], r8
vmovdqu ymm1, [rsp]
mov rax, 0x8d5
push rax
popfq
vptest ymm0, ymm1
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x000
je .ok_vptest256_diff_zf0_cf0
or r15, 8192
.ok_vptest256_diff_zf0_cf0:

; 5d. Memory operand ptest xmm0, [rax] (base reg 0 matches xmm0 encoding) must NOT alias:
; Dest=0, [rax]={0, 0x8000000000000000} -> ZF=1, CF=0, SF=0 (0x040; self-test would give CF=1 / 0x041)
vpxor xmm0, xmm0, xmm0
mov qword [rsp], 0
mov [rsp + 8], r8
mov rcx, 0x8d5
push rcx
popfq
mov rax, rsp
ptest xmm0, [rax]
pushfq
pop rax
and rax, 0x8d5
cmp rax, 0x040
je .ok_ptest_mem_noalias
or r15, 16384
.ok_ptest_mem_noalias:

mov rax, r15
hlt
