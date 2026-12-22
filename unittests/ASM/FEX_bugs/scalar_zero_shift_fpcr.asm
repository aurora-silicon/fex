%ifdef CONFIG
{
  "MemoryRegions": {
    "0x100000000": "4096"
  },
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify scalar-insert upper-zero elision (movss/movsd/xorps + cvtsi2s*/add/sub/mul/div/sqrt),
; non-zero upper-lane preservation, Add(x,x)->LSL#1 shifted-ALU folding, and ldmxcsr/stmxcsr.

mov r15, 0x100000000

; Store float constants: 3.0f (0x40400000), 4.0f (0x40800000), 5.0f (0x40a00000), 1.0f (0x3f800000)
mov dword [r15 + 0],  0x40400000
mov dword [r15 + 4],  0x40800000
mov dword [r15 + 8],  0x40a00000
mov dword [r15 + 12], 0x3f800000

; 1. Single-precision zero-upper chain: ((3.0f * 4.0f + 5.0f - 1.0f) / 1.0f) -> sqrt = 4.0f
movss xmm0, dword [r15 + 4]
movss xmm2, dword [r15 + 0]
mulss xmm2, xmm0
addss xmm2, dword [r15 + 8]
subss xmm2, dword [r15 + 12]
divss xmm2, dword [r15 + 12]
sqrtss xmm2, xmm2

movd eax, xmm2
cmp eax, 0x40800000
jne fail_1

; Upper 96 bits of xmm2 must be strictly zero.
movq rax, xmm2
shr rax, 32
test rax, rax
jnz fail_2
pextrq rax, xmm2, 1
test rax, rax
jnz fail_3

; 2. Double-precision xorps + cvtsi2sd + divsd + addsd + mulsd chain:
;    ((40.0 / 8.0) + 3.0) * 2.0 = 16.0 (0x4030000000000000)
mov rax, 0x4020000000000000 ; 8.0
movq xmm1, rax
mov rax, 0x4008000000000000 ; 3.0
movq xmm2, rax
mov rax, 0x4000000000000000 ; 2.0
movq xmm3, rax

mov rdi, 40
pcmpeqd xmm0, xmm0
xorps xmm0, xmm0
cvtsi2sd xmm0, rdi
divsd xmm0, xmm1
addsd xmm0, xmm2
mulsd xmm0, xmm3

movq rax, xmm0
mov rbx, 0x4030000000000000
cmp rax, rbx
jne fail_4
pextrq rax, xmm0, 1
test rax, rax
jnz fail_5

; 3. Single-precision xorps + cvtsi2ss + addss + mulss chain:
;    (7.0f + 5.0f) * 3.0f = 36.0f (0x42100000)
mov esi, 7
pcmpeqd xmm4, xmm4
xorps xmm4, xmm4
cvtsi2ss xmm4, esi
addss xmm4, dword [r15 + 8]
mulss xmm4, dword [r15 + 0]

movd eax, xmm4
cmp eax, 0x42100000
jne fail_6
movq rax, xmm4
shr rax, 32
test rax, rax
jnz fail_7
pextrq rax, xmm4, 1
test rax, rax
jnz fail_8

; 4. Negative safety: non-zero upper lanes MUST be preserved by scalar SSE ops.
mov rax, 0x4040000040400000
mov rbx, 0x1122334455667788
movq xmm5, rax
pinsrq xmm5, rbx, 1

addss xmm5, dword [r15 + 12]  ; low32: 3.0f + 1.0f = 4.0f (0x40800000), bits [63:32] still 0x40400000
movq rax, xmm5
mov rcx, 0x4040000040800000
cmp rax, rcx
jne fail_9
pextrq rax, xmm5, 1
cmp rax, rbx
jne fail_10

mov rdi, 10
cvtsi2sd xmm5, rdi            ; low64: 10.0 (0x4024000000000000), upper64 still rbx
movq rax, xmm5
mov rcx, 0x4024000000000000
cmp rax, rcx
jne fail_11
pextrq rax, xmm5, 1
cmp rax, rbx
jne fail_12

mulsd xmm5, xmm3              ; low64: 20.0 (0x4034000000000000), upper64 still rbx
movq rax, xmm5
mov rcx, 0x4034000000000000
cmp rax, rcx
jne fail_13
pextrq rax, xmm5, 1
cmp rax, rbx
jne fail_14

; 5. Add(x, x) -> LSL #1 shifted-ALU folding (32-bit wrap + zero-ext, 64-bit sub, clobber safety).
mov rdx, 0xffffffff60000001
mov eax, edx
add eax, eax
add eax, edx                  ; (0x60000001 * 3) mod 2^32 = 0x20000003, upper 32 bits 0
mov rbx, 0x20000003
cmp rax, rbx
jne fail_15

mov r8, 0x123456789abcdef0
mov r9, 0x5555555555555555
mov rax, r8
add rax, rax
sub r9, rax                   ; r9 - 2*r8 = 0x30eca8641fdb9775
mov rbx, 0x30eca8641fdb9775
cmp r9, rbx
jne fail_16

; Clobbering source register between add eax, eax and add eax, edx must NOT fold incorrectly.
mov edx, 0x100
mov eax, edx
add eax, eax                  ; eax = 0x200
mov edx, 0x7777
add eax, edx                  ; eax = 0x7977 (NOT 2*0x7777 + 0x7777)
cmp eax, 0x7977
jne fail_17

; 6. ldmxcsr / stmxcsr round-trip (SetRoundingMode FTZ + RN path).
stmxcsr dword [r15 + 32]
mov dword [r15 + 36], 0x9f80  ; FTZ=1, RN=00, all exceptions masked
ldmxcsr dword [r15 + 36]
stmxcsr dword [r15 + 40]
mov eax, dword [r15 + 40]
and eax, 0xff80
cmp eax, 0x9f80
jne fail_18

ldmxcsr dword [r15 + 32]
stmxcsr dword [r15 + 44]
mov eax, dword [r15 + 44]
and eax, 0xff80
mov ebx, dword [r15 + 32]
and ebx, 0xff80
cmp eax, ebx
jne fail_19

xor eax, eax
hlt

fail_1:  mov eax, 1
         hlt
fail_2:  mov eax, 2
         hlt
fail_3:  mov eax, 3
         hlt
fail_4:  mov eax, 4
         hlt
fail_5:  mov eax, 5
         hlt
fail_6:  mov eax, 6
         hlt
fail_7:  mov eax, 7
         hlt
fail_8:  mov eax, 8
         hlt
fail_9:  mov eax, 9
         hlt
fail_10: mov eax, 10
         hlt
fail_11: mov eax, 11
         hlt
fail_12: mov eax, 12
         hlt
fail_13: mov eax, 13
         hlt
fail_14: mov eax, 14
         hlt
fail_15: mov eax, 15
         hlt
fail_16: mov eax, 16
         hlt
fail_17: mov eax, 17
         hlt
fail_18: mov eax, 18
         hlt
fail_19: mov eax, 19
         hlt
