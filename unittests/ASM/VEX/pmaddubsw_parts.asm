%ifdef CONFIG
{
  "RegData": {
    "RBX": "0x8a1433ac493c3e8c",
    "RBP": "0xc357e31182397174",
    "R12": "0x48beaa089a744854",
    "R13": "0x7f56be4fbfc89260"
  },
  "HostFeatures": ["AVX"]
}
%endif

; PMADDUBSW keeps the odd and even bytes of a register for the next use in the block. They must follow each change of the register.
; The checksums come from x86 CPUs (Zen 3+ and Zen 5).

; Uses a register as the signed and as the unsigned operand, with random and extreme bytes on the other side.
%macro uses 1
  vpmaddubsw ymm4, ymm0, %1
  sum ymm4
  vpmaddubsw ymm4, ymm1, %1
  sum ymm4
  vpmaddubsw ymm4, %1, ymm3
  sum ymm4
  vpmaddubsw ymm4, %1, %1
  sum ymm4
%endmacro

; Rotates the checksum in ymm15 and adds a register.
%macro sum 1
  vpshufd ymm15, ymm15, 0x39
  vpaddq ymm15, ymm15, %1
%endmacro

; r8 = next random number
%macro random 0
  mov r10, r8
  shl r10, 13
  xor r8, r10
  mov r10, r8
  shr r10, 7
  xor r8, r10
  mov r10, r8
  shl r10, 17
  xor r8, r10
%endmacro

; Uses ymm5 before and after an instruction that changes it, or only its lower or upper half.
%macro changed_by 1+
  vmovdqa ymm5, ymm2
  uses ymm5
  %1
  uses ymm5
%endmacro

%define data rsp
%define area rsp + 512

mov rsp, 0xe0002000
mov r8, 88172645463325252
vpxor ymm15, ymm15, ymm15
mov r9d, 64

.loop:
%assign i 0
%rep 24
  random
  mov [data + i * 8], r8
%assign i i + 1
%endrep

; ymm0 and ymm2: random bytes. ymm1: 0 and 0xff. ymm3: 0x7f and 0x80
vmovdqa ymm0, [data]
vmovdqa ymm2, [data + 32]
vmovdqa ymm4, [data + 64]
vpcmpgtb ymm1, ymm4, [data + 96]
vpcmpgtb ymm3, ymm4, [data + 128]
vpcmpeqb ymm6, ymm6, ymm6
vpsrlw ymm6, ymm6, 9
vpackuswb ymm6, ymm6, ymm6
vpxor ymm3, ymm3, ymm6

; The same register several times without a change
uses ymm2
uses ymm3
uses ymm2
uses ymm1

; Changed by the instruction itself
changed_by vpmaddubsw ymm5, ymm0, ymm5
changed_by vpmaddubsw ymm5, ymm5, ymm0
changed_by vpmaddubsw ymm5, ymm5, ymm5
changed_by vpmaddubsw xmm5, xmm0, xmm5
changed_by pmaddubsw xmm5, xmm0
changed_by pmaddubsw xmm5, xmm5
changed_by pmaddubsw xmm5, [data + 160]
vmovdqa xmm6, xmm0
pmaddubsw xmm6, xmm2
sum ymm6
vmovdqa xmm6, xmm1
pmaddubsw xmm6, xmm3
sum ymm6
vpmaddubsw ymm6, ymm1, [data + 160]
sum ymm6

; Changed by legacy SSE instructions, which keep the upper half
mov rax, [data + 160]
changed_by movdqa xmm5, xmm1
changed_by movdqu xmm5, [data + 168]
changed_by paddb xmm5, xmm0
changed_by pxor xmm5, xmm5
changed_by pinsrw xmm5, eax, 3
changed_by pinsrb xmm5, eax, 14
changed_by movss xmm5, xmm0
changed_by movss xmm5, [data + 160]
changed_by movsd xmm5, xmm0
changed_by movsd xmm5, [data + 160]
changed_by movlps xmm5, [data + 160]
changed_by movhps xmm5, [data + 160]
changed_by movq xmm5, rax
changed_by movd xmm5, eax
changed_by movq xmm5, xmm5
changed_by shufps xmm5, xmm0, 0x1b
changed_by psrldq xmm5, 3
changed_by cvtsi2sd xmm5, rax

; Changed by VEX instructions
changed_by vmovdqa ymm5, ymm3
changed_by vmovdqa xmm5, xmm3
changed_by vmovdqa xmm5, xmm5
changed_by vmovdqu ymm5, [data + 160]
changed_by vpaddb ymm5, ymm5, ymm0
changed_by vpaddb xmm5, xmm5, xmm0
changed_by vpxor xmm5, xmm5, xmm5
changed_by vinserti128 ymm5, ymm5, xmm0, 1
changed_by vinserti128 ymm5, ymm5, xmm0, 0
changed_by vextracti128 xmm5, ymm0, 1
changed_by vextracti128 xmm5, ymm5, 1
changed_by vperm2i128 ymm5, ymm5, ymm5, 1
changed_by vbroadcasti128 ymm5, [data + 160]
changed_by vpbroadcastb ymm5, xmm0
changed_by vmovss xmm5, xmm0, xmm5
changed_by vmovq xmm5, rax
changed_by vpinsrw xmm5, xmm5, eax, 5

; A write to another register, a call and stores in between
vmovdqa ymm5, ymm2
uses ymm5
vmovdqa ymm6, ymm3
vmovdqa [data + 192], ymm6
uses ymm5
call .nothing
uses ymm5

; Changed from memory by FXRSTOR and XRSTOR, together with all others
vmovdqa ymm5, ymm2
uses ymm5
fxsave [area]
mov [area + 160 + 5 * 16 + 4], rax
fxrstor [area]
uses ymm5
%assign i 0
%rep 8
  mov qword [area + 512 + i * 8], 0
%assign i i + 1
%endrep
mov eax, 7
xor edx, edx
xsave [area]
mov rax, [data + 160]
mov [area + 160 + 5 * 16 + 4], rax
mov [area + 576 + 5 * 16 + 4], rax
mov eax, 7
xrstor [area]
uses ymm5

; CPUID leaves the block's code for a while
xor eax, eax
cpuid
uses ymm5

; More values than registers
%assign i 6
%rep 9
  vpaddb ymm %+ i, ymm0, [data + (i - 6) * 8]
%assign i i + 1
%endrep
%assign i 6
%rep 9
  uses ymm %+ i
%assign i i + 1
%endrep
%assign i 6
%rep 9
  uses ymm %+ i
  sum ymm %+ i
%assign i i + 1
%endrep

; Upper halves cleared for all registers at once
vmovdqa ymm5, ymm2
uses ymm5
vmovdqa [data + 192], ymm15
vzeroupper
vpmovsxbw ymm15, xmm15
vpaddq ymm15, ymm15, [data + 192]
uses ymm5
vmovdqa [data + 192], ymm15
vzeroall
vmovdqa ymm15, [data + 192]
uses ymm5

dec r9d
jnz .loop

vmovdqa [data], ymm15
mov rbx, [data]
mov rbp, [data + 8]
mov r12, [data + 16]
mov r13, [data + 24]
hlt

.nothing:
ret
