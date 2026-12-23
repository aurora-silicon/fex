%ifdef CONFIG
{
  "RegData": {
    "RBX": "0x418eeef70a9f9ce8"
  }
}
%endif

; Floating-point compares with register copies and arithmetic between the compare and its branch.
; Every condition with less, greater, equal, NaN on either side, and zeros of both signs. The expected value comes from an x86 CPU.

lea rdx, [rel .data]
xor ebx, ebx
xor ecx, ecx
.next:
movss xmm0, [rdx + rcx * 8]
movss xmm1, [rdx + rcx * 8 + 4]
cvtss2sd xmm4, xmm0
cvtss2sd xmm5, xmm1
imul rbx, rbx, 0x1003f
ucomiss xmm0, xmm1
movaps xmm2, xmm0
ja .t0
xor rbx, 1
.t0:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
ja .t1
xor rbx, 1
.t1:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
ja .t2
xor rbx, 1
.t2:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jae .t3
xor rbx, 1
.t3:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jae .t4
xor rbx, 1
.t4:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jae .t5
xor rbx, 1
.t5:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jb .t6
xor rbx, 1
.t6:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jb .t7
xor rbx, 1
.t7:
imul rbx, rbx, 0x1003f
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jb .t8
xor rbx, 1
.t8:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jbe .t9
xor rbx, 1
.t9:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jbe .t10
xor rbx, 1
.t10:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jbe .t11
xor rbx, 1
.t11:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
je .t12
xor rbx, 1
.t12:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
je .t13
xor rbx, 1
.t13:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
je .t14
xor rbx, 1
.t14:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jne .t15
xor rbx, 1
.t15:
imul rbx, rbx, 0x1003f
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jne .t16
xor rbx, 1
.t16:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jne .t17
xor rbx, 1
.t17:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jp .t18
xor rbx, 1
.t18:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jp .t19
xor rbx, 1
.t19:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jp .t20
xor rbx, 1
.t20:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jnp .t21
xor rbx, 1
.t21:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jnp .t22
xor rbx, 1
.t22:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jnp .t23
xor rbx, 1
.t23:
imul rbx, rbx, 0x1003f
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jg .t24
xor rbx, 1
.t24:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jg .t25
xor rbx, 1
.t25:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jg .t26
xor rbx, 1
.t26:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jge .t27
xor rbx, 1
.t27:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jge .t28
xor rbx, 1
.t28:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jge .t29
xor rbx, 1
.t29:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jl .t30
xor rbx, 1
.t30:
imul rbx, rbx, 0x1003f
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jl .t31
xor rbx, 1
.t31:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jl .t32
xor rbx, 1
.t32:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm0
jle .t33
xor rbx, 1
.t33:
shl rbx, 1
ucomiss xmm0, xmm1
movaps xmm2, xmm1
addss xmm2, xmm0
mov eax, ebx
jle .t34
xor rbx, 1
.t34:
shl rbx, 1
ucomisd xmm4, xmm5
movapd xmm3, xmm5
mulsd xmm3, xmm4
jle .t35
xor rbx, 1
.t35:
inc ecx
cmp ecx, 6
jne .next
hlt
align 32
.data:
dd 1.0, 2.0, 2.0, 1.0, 3.0, 3.0, 0x7fc00000, 1.0, 1.0, 0x7fc00000, -0.0, 0.0
