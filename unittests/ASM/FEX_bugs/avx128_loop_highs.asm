%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "XMM0": ["0x9ace124689bd0133", "0x6554544543312112", "0x3386eb4080d4388f", "0xdaa5815127f2ce9f"],
    "XMM1": ["0x0000018f00000205", "0x000002a40000042f", "0x00000381000005e9", "0x0000034600000573"],
    "XMM2": ["0x0000013100000172", "0x0000022100000352", "0x000002fd0000050a", "0x0000031100000532"],
    "XMM3": ["0x02468ada13579be9", "0xfdb97546eca86441", "0x000000090000000f", "0x0000000c00000015"],
    "XMM4": ["0x5a19c392d9372e44", "0x5a19c1b3d93729c2", "0x5a19c154d9372898", "0x5a19c1f1d9372a7e"],
    "XMM5": ["0x66441112bbbbaaca", "0x1111cceefffefffe", "0xceddad3bb0198174", "0x87169028a32cddf0"],
    "XMM6": ["0x6677776600115545", "0xaabbbbaaccdd1101", "0xe3b6491cb6e31c4a", "0x85d02f7ad0857a10"],
    "XMM7": ["0x1ef80bc357445072", "0x1ef811f057446ee1", "0x89fe3aeaabd11387", "0x564065af47513d6d"],
    "XMM8": ["0x297758ebd8fedad3", "0x2977599ed8fedaa1", "0xccc9994a33373293", "0x55586610666065a5"],
    "XMM9": ["0x52b444a6d4beaf8f", "0x8ba787a7fb46250f", "0x5933b220006c793a", "0x993325c9d005cc78"],
    "XMM10": ["0x9ace124789bd0134", "0x6554544743312115", "0x34aa30ab0a800683", "0xd9823bed9e4700b6"],
    "XMM11": ["0x2217d5567f75399b", "0xafbe5fc1d94ec849", "0x9f7858f39ef573ff", "0x833d0bfd87aff595"],
    "XMM12": ["0x1a2b3c5a5e6f8086", "0xe5d4c3cca1907f97", "0x0000000300000005", "0x0000000400000007"],
    "XMM13": ["0x5d4c3b581907f6bc", "0xa2b3c531e6f809aa", "0x1111222b33334453", "0x555566727777889d"],
    "XMM14": ["0x2ea61dac0c83fb5e", "0xd159e298f37c04d5", "0x0000000000000000", "0x0000000000000000"],
    "XMM15": ["0x9abcf01345679aba", "0xdcbaa98576533213", "0x0000000300000005", "0x0000000400000007"]
  }
}
%endif

; Loops that keep YMM state between iterations. Without 256-bit SVE the upper halves live in the context, and the JIT can keep
; them in host registers while a loop runs. Checks loops of various shapes, and that every way out of them has the right state.

lea r15, [rel .data]
mov r14, 0xe0000000
mov rsp, 0xe0001000
xor r13d, r13d

; A single accumulator.
vpxor xmm0, xmm0, xmm0
xor eax, eax
.sum:
vpaddq ymm0, ymm0, [r15 + rax]
add rax, 32
cmp rax, 32 * 4
jne .sum
vmovdqu [r14 + 32 * 0], ymm0

; The outer loop uses what the inner loop makes, and the other way around.
vmovdqu ymm1, [r15]
vpxor xmm2, xmm2, xmm2
mov ecx, 3
.outer:
mov edx, 5
.inner:
vpaddq ymm2, ymm2, ymm1
dec edx
jnz .inner
vpermq ymm1, ymm1, 0x39
vpaddq ymm1, ymm1, ymm2
dec ecx
jnz .outer
vmovdqu [r14 + 32 * 1], ymm1
vmovdqu [r14 + 32 * 2], ymm2

; One path through the loop clears the upper half, the other one doesn't.
vmovdqu ymm3, [r15 + 32]
mov ecx, 7
.clear_sometimes:
vpaddq ymm3, ymm3, [r15]
cmp ecx, 4
jne .keep_upper
vpaddq xmm3, xmm3, xmm3
.keep_upper:
dec ecx
jnz .clear_sometimes
vmovdqu [r14 + 32 * 3], ymm3

; More registers than the host can hold.
%assign i 0
%rep 14
vpbroadcastq ymm %+ i, [r15 + i * 8]
%assign i i+1
%endrep
mov ecx, 6
.many:
%assign i 0
%rep 13
%assign j i+1
vpaddq ymm %+ i, ymm %+ i, ymm %+ j
%assign i i+1
%endrep
vpermq ymm13, ymm0, 0x93
vpaddq ymm13, ymm13, [r15]
dec ecx
jnz .many
vpxor ymm15, ymm15, ymm15
%assign i 0
%rep 14
vpaddq ymm15, ymm15, ymm15
vpxor ymm15, ymm15, ymm %+ i
%assign i i+1
%endrep
vmovdqu [r14 + 32 * 4], ymm15

; A loop with two entries, taken through each of them.
mov r8d, 2
.two_entries:
vmovdqu ymm4, [r15 + 64]
vmovdqu ymm5, [r15 + 96]
mov ecx, 5
cmp r8d, 1
je .second_entry
.first_entry:
vpaddq ymm4, ymm4, ymm5
.second_entry:
vpsubq ymm5, ymm5, ymm4
dec ecx
jnz .first_entry
vpxor ymm6, ymm4, ymm5
vmovdqu [r14 + 32 * 5 + r13], ymm6
add r13, 32
dec r8d
jnz .two_entries

; Different exits: one needs the upper half, the other one overwrites it.
mov r8d, 2
.exits:
vmovdqu ymm7, [r15]
vmovdqu ymm8, [r15 + 32]
mov ecx, 9
.two_exits:
vpaddq ymm7, ymm7, ymm8
vpaddq ymm8, ymm8, ymm7
dec ecx
jz .exit_overwrite
lea edx, [ecx + r8d * 4]
cmp edx, 9
jne .two_exits
vpaddq ymm8, ymm8, ymm7
jmp .exit_done
.exit_overwrite:
vmovdqu ymm7, [r15 + 64]
vpaddq xmm8, xmm8, xmm7
.exit_done:
vpxor ymm7, ymm7, ymm8
vmovdqu [r14 + 32 * 5 + r13], ymm7
add r13, 32
dec r8d
jnz .exits

; An instruction in the loop that needs the state to be in the context, and a call.
vmovdqu ymm9, [r15]
vmovdqu ymm10, [r15 + 96]
mov r9d, 4
.leaves_jit:
vpaddq ymm9, ymm9, ymm10
xor eax, eax
xor ecx, ecx
cpuid
vpaddq ymm10, ymm10, ymm9
call .function
dec r9d
jnz .leaves_jit
vpxor ymm9, ymm9, ymm10
vmovdqu [r14 + 32 * 9], ymm9

; vzeroupper in the loop: upper halves only live until the end of the iteration.
vmovdqu ymm11, [r15]
vmovdqu ymm12, [r15 + 32]
xor eax, eax
.vzeroupper:
vpaddq ymm11, ymm11, [r15 + rax]
vextracti128 xmm13, ymm11, 1
vpaddq xmm12, xmm12, xmm13
vzeroupper
add rax, 32
cmp rax, 32 * 4
jne .vzeroupper
vinserti128 ymm12, ymm11, xmm12, 1
vmovdqu [r14 + 32 * 10], ymm12

; Values that move between registers on each iteration.
vmovdqu ymm13, [r15]
vmovdqu ymm14, [r15 + 32]
vmovdqu ymm15, [r15 + 64]
mov ecx, 5
.rotate:
vmovdqa ymm0, ymm13
vmovdqa ymm13, ymm14
vmovdqa ymm14, ymm15
vpaddq ymm15, ymm0, ymm14
dec ecx
jnz .rotate
vpaddq ymm13, ymm13, ymm13
vpxor ymm13, ymm13, ymm14
vpaddq ymm13, ymm13, ymm13
vpxor ymm13, ymm13, ymm15
vmovdqu [r14 + 32 * 11], ymm13

; Legacy SSE keeps the upper half, VEX.128 clears it.
vmovdqu ymm1, [r15]
vmovdqu ymm2, [r15 + 32]
mov ecx, 3
.legacy_sse:
paddq xmm1, xmm2
vpaddq xmm3, xmm1, xmm2
vpaddq ymm2, ymm2, ymm3
vpaddq ymm2, ymm2, ymm1
dec ecx
jnz .legacy_sse
vmovdqu [r14 + 32 * 12], ymm1
vmovdqu [r14 + 32 * 13], ymm2
vmovdqu [r14 + 32 * 14], ymm3

; A loop that only ever clears an upper half that was in use before, which it may leave before clearing it.
vmovdqu ymm4, [r15]
vmovdqu ymm5, [r15 + 32]
mov ecx, 1
.clear_only:
vpaddq xmm5, xmm5, [r15 + 64]
dec ecx
jz .clear_only_done
vpaddq xmm4, xmm4, xmm5
jmp .clear_only
.clear_only_done:
vpxor ymm4, ymm4, ymm5
vmovdqu [r14 + 32 * 15], ymm4

%assign i 0
%rep 16
vmovdqu ymm %+ i, [r14 + 32 * i]
%assign i i+1
%endrep
; The rest depends on the host.
xor eax, eax
xor ebx, ebx
xor ecx, ecx
xor edx, edx
hlt

.function:
vpaddq ymm9, ymm9, [r15 + 64]
ret

align 32
.data:
dq 0x0000000100000001, 0x0000000200000003, 0x0000000300000005, 0x0000000400000007
dq 0x0123456789abcdef, 0xfedcba9876543210, 0x1111222233334444, 0x5555666677778888
dq 0x9999aaaabbbbcccc, 0xddddeeeeffff0000, 0x0f1e2d3c4b5a6978, 0x8796a5b4c3d2e1f0
dq 0x0011223344556677, 0x8899aabbccddeeff, 0x13579bdf02468ace, 0xfdb97531eca86420
