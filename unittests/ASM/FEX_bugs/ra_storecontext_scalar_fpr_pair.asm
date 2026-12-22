%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify scalar 32-bit/64-bit FPR RSP stack ldp/stp pairing (movss, movsd,
; vmovss, vmovsd, movq), exact upper-lane zero-extension of [127:32]/[127:64],
; negative/boundary offsets, aliasing/descending/non-adjacent/non-RSP negative
; cases, and adjacent AVX128 context stores.

section .data
align 32
f32_vals: dd 0x3f800000, 0xc0200000, 0x41280000, 0xbf400000 ; 1.0, -2.5, 10.5, -0.75
f64_vals: dq 0x3ff0000000000001, 0xc004000000000002, 0x4025000000000003, 0xbfe8000000000004
align 32
vec_a:    dd 10, 20, 30, 40, 100, 200, 300, 400
vec_b:    dd  1,  2,  3,  4,  10,  20,  30,  40
vec_c:    dd  5,  6,  7,  8,  50,  60,  70,  80
exp_ab:   dd 11, 22, 33, 44, 110, 220, 330, 440
exp_bc:   dd  6,  8, 10, 12,  60,  80, 100, 120

section .bss
align 32
stack_area: resb 1024
scratch128: resb 64

section .text
xor eax, eax

; Set up an aligned stack region in RSP and a non-RSP base in RBP
lea rsp, [rel stack_area + 256]
lea rbp, [rel stack_area + 512]
lea rdi, [rel scratch128]

; --- Case 0: movss ascending RSP store & reload pair + upper-lane [127:32] zero-extension ---
movss xmm0, dword [rel f32_vals + 0]
movss xmm1, dword [rel f32_vals + 4]
movss xmm2, dword [rel f32_vals + 8]
movss xmm3, dword [rel f32_vals + 12]

movss dword [rsp + 0], xmm0
movss dword [rsp + 4], xmm1
movss dword [rsp + 8], xmm2
movss dword [rsp + 12], xmm3

; Poison xmm4..xmm7 with all-1s before paired reloads
pcmpeqd xmm4, xmm4
pcmpeqd xmm5, xmm5
pcmpeqd xmm6, xmm6
pcmpeqd xmm7, xmm7

movss xmm4, dword [rsp + 0]
movss xmm5, dword [rsp + 4]
movss xmm6, dword [rsp + 8]
movss xmm7, dword [rsp + 12]

movdqa oword [rdi + 0], xmm4
movdqa oword [rdi + 16], xmm5
movdqa oword [rdi + 32], xmm6
movdqa oword [rdi + 48], xmm7

; Check low 32 bits match and upper 96 bits are strictly zero
cmp dword [rdi + 0], 0x3f800000
jne .fail0
cmp dword [rdi + 4], 0
jne .fail0
cmp qword [rdi + 8], 0
jne .fail0
cmp dword [rdi + 16], 0xc0200000
jne .fail0
cmp dword [rdi + 20], 0
jne .fail0
cmp qword [rdi + 24], 0
jne .fail0
cmp dword [rdi + 32], 0x41280000
jne .fail0
cmp dword [rdi + 36], 0
jne .fail0
cmp qword [rdi + 40], 0
jne .fail0
cmp dword [rdi + 48], 0xbf400000
jne .fail0
cmp dword [rdi + 52], 0
jne .fail0
cmp qword [rdi + 56], 0
jne .fail0
jmp .ok0
.fail0:
or eax, (1 << 0)
.ok0:

; --- Case 1: movsd & movq ascending RSP store & reload pair + upper-lane [127:64] zero-extension ---
movsd xmm0, qword [rel f64_vals + 0]
movsd xmm1, qword [rel f64_vals + 8]
movq  xmm2, qword [rel f64_vals + 16]
movq  xmm3, qword [rel f64_vals + 24]

movsd qword [rsp + 32], xmm0
movsd qword [rsp + 40], xmm1
movq  qword [rsp + 48], xmm2
movq  qword [rsp + 56], xmm3

pcmpeqd xmm4, xmm4
pcmpeqd xmm5, xmm5
pcmpeqd xmm6, xmm6
pcmpeqd xmm7, xmm7

movsd xmm4, qword [rsp + 32]
movsd xmm5, qword [rsp + 40]
movsd xmm6, qword [rsp + 48]
movsd xmm7, qword [rsp + 56]

movdqa oword [rdi + 0], xmm4
movdqa oword [rdi + 16], xmm5
movdqa oword [rdi + 32], xmm6
movdqa oword [rdi + 48], xmm7

mov rcx, qword [rel f64_vals + 0]
cmp qword [rdi + 0], rcx
jne .fail1
cmp qword [rdi + 8], 0
jne .fail1
mov rcx, qword [rel f64_vals + 8]
cmp qword [rdi + 16], rcx
jne .fail1
cmp qword [rdi + 24], 0
jne .fail1
mov rcx, qword [rel f64_vals + 16]
cmp qword [rdi + 32], rcx
jne .fail1
cmp qword [rdi + 40], 0
jne .fail1
mov rcx, qword [rel f64_vals + 24]
cmp qword [rdi + 48], rcx
jne .fail1
cmp qword [rdi + 56], 0
jne .fail1
jmp .ok1
.fail1:
or eax, (1 << 1)
.ok1:

; --- Case 2: vmovss / vmovsd 3x RSP ascending stores and reloads ---
vmovss dword [rsp + 64], xmm0
vmovss dword [rsp + 68], xmm1
vmovss dword [rsp + 72], xmm2

pcmpeqd xmm8, xmm8
pcmpeqd xmm9, xmm9
pcmpeqd xmm10, xmm10

vmovss xmm8, dword [rsp + 64]
vmovss xmm9, dword [rsp + 68]
vmovss xmm10, dword [rsp + 72]

vmovdqa oword [rdi + 0], xmm8
vmovdqa oword [rdi + 16], xmm9
vmovdqa oword [rdi + 32], xmm10

mov ecx, dword [rel f64_vals + 0]
cmp dword [rdi + 0], ecx
jne .fail2
cmp dword [rdi + 4], 0
jne .fail2
cmp qword [rdi + 8], 0
jne .fail2
mov ecx, dword [rel f64_vals + 8]
cmp dword [rdi + 16], ecx
jne .fail2
cmp dword [rdi + 20], 0
jne .fail2
cmp qword [rdi + 24], 0
jne .fail2
mov ecx, dword [rel f64_vals + 16]
cmp dword [rdi + 32], ecx
jne .fail2
cmp dword [rdi + 36], 0
jne .fail2
cmp qword [rdi + 40], 0
jne .fail2
jmp .ok2
.fail2:
or eax, (1 << 2)
.ok2:

; --- Case 3: Negative-offset RSP pairing + same-source store pair ---
movss xmm0, dword [rel f32_vals + 0]
movss xmm1, dword [rel f32_vals + 4]
movss dword [rsp - 8], xmm0
movss dword [rsp - 4], xmm1
movss dword [rsp - 16], xmm1
movss dword [rsp - 12], xmm1

pcmpeqd xmm2, xmm2
pcmpeqd xmm3, xmm3
movss xmm2, dword [rsp - 8]
movss xmm3, dword [rsp - 4]
movd ecx, xmm2
cmp ecx, 0x3f800000
jne .fail3
movd ecx, xmm3
cmp ecx, 0xc0200000
jne .fail3
movss xmm2, dword [rsp - 16]
movss xmm3, dword [rsp - 12]
movd ecx, xmm2
cmp ecx, 0xc0200000
jne .fail3
movd ecx, xmm3
cmp ecx, 0xc0200000
jne .fail3
jmp .ok3
.fail3:
or eax, (1 << 3)
.ok3:

; --- Case 4: Negative guards (aliasing dst, descending, non-adjacent, unaligned, non-RSP RBP) ---
; Aliasing dst: second load must win
movss xmm4, dword [rsp + 0]
movss xmm4, dword [rsp + 4]
movd ecx, xmm4
cmp ecx, 0xc0200000
jne .fail4

; Descending RSP loads
movss xmm5, dword [rsp + 4]
movss xmm6, dword [rsp + 0]
movd ecx, xmm5
cmp ecx, 0xc0200000
jne .fail4
movd ecx, xmm6
cmp ecx, 0x3f800000
jne .fail4

; Unaligned offsets [rsp + 2], [rsp + 6]
mov dword [rsp + 2], 0x42280000
mov dword [rsp + 6], 0xc2c80000
movss xmm5, dword [rsp + 2]
movss xmm6, dword [rsp + 6]
movd ecx, xmm5
cmp ecx, 0x42280000
jne .fail4
movd ecx, xmm6
cmp ecx, 0xc2c80000
jne .fail4

; Non-RSP base (RBP)
movsd qword [rbp + 16], xmm0
movsd qword [rbp + 24], xmm1
movsd xmm5, qword [rbp + 16]
movsd xmm6, qword [rbp + 24]
movq rcx, xmm5
movq rdx, xmm0
cmp rcx, rdx
jne .fail4
movq rcx, xmm6
movq rdx, xmm1
cmp rcx, rdx
jne .fail4
jmp .ok4
.fail4:
or eax, (1 << 4)
.ok4:

; --- Case 5: Ascending & descending adjacent AVX128 context stores ---
vmovdqu ymm4, [rel vec_a]
vmovdqu ymm5, [rel vec_b]
vmovdqu ymm6, [rel vec_c]

vpaddd ymm0, ymm4, ymm5
vpaddd ymm1, ymm5, ymm6

vpcmpeqd ymm7, ymm0, [rel exp_ab]
vpmovmskb edx, ymm7
cmp edx, -1
jne .fail5
vpcmpeqd ymm7, ymm1, [rel exp_bc]
vpmovmskb edx, ymm7
cmp edx, -1
jne .fail5

; Descending order (ymm1 then ymm0)
vpaddd ymm1, ymm4, ymm5
vpaddd ymm0, ymm5, ymm6

vpcmpeqd ymm7, ymm1, [rel exp_ab]
vpmovmskb edx, ymm7
cmp edx, -1
jne .fail5
vpcmpeqd ymm7, ymm0, [rel exp_bc]
vpmovmskb edx, ymm7
cmp edx, -1
jne .fail5
jmp .ok5
.fail5:
or eax, (1 << 5)
.ok5:

hlt
