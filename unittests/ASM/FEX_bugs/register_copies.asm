%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0b5cc0e6b0a072f4"
  },
  "HostFeatures": ["SSE4.1"]
}
%endif

; Copies between registers that the JIT may drop. Each part mixes its results into r15, and the last value comes from
; running the same code on an x86 CPU.

%macro mix 1
  ; r15 collects everything: r15 = rotl(r15, 7) ^ value
  rol r15, 7
  xor r15, %1
%endmacro
%macro setup 0
  mov rax, 0x1122334455667788
  mov rbx, 0x99aabbccddeeff00
  mov rcx, 0xfedcba9876543210
  mov rdx, 0x0f1e2d3c4b5a6978
  mov rsi, 0x8000000180000001
  mov rdi, 0x123456789abcdef0
%endmacro
%macro all 0
  mix rax
  mix rbx
  mix rcx
  mix rdx
  mix rsi
  mix rdi
%endmacro

xor r15d, r15d

; 1) The copy isn't next to the instruction that overwrites it.
setup
mov rcx, rax
add rbx, 5
not rdx
xor rcx, rdi
all

; 2) Three copies of one register, all overwritten later.
setup
mov rcx, rax
mov rdx, rax
mov rsi, rax
add rdi, 4
ror rcx, 11
and rdx, rbx
ror rsi, 6
xor rcx, rsi
all

; 3) 32-bit copies: a 32-bit use may read the original, a 64-bit use may not.
setup
mov ecx, eax
mov edx, ebx
add rdi, 1
ror ecx, 7
add rdx, rdi
mix rdx
mov esi, eax
lea rdi, [rsi + rsi * 2]
mov esi, 3
all

; 4) The original is written before the copy is read.
setup
mov rcx, rax
add rax, 0x10
sub rcx, 3
mov edx, ebx
shl ebx, 5
shr edx, 27
or ebx, edx
all

; 5) A copy of a copy, with either one overwritten first.
setup
mov rcx, rax
mov rdx, rcx
inc rsi
mov rcx, 77
imul rdi, rdx
mov rdx, rdi
all
setup
mov ecx, eax
mov edx, ecx
inc rsi
xor ecx, 0x55
sub edx, 9
mov edi, edx
shr rdi, 1
all
setup
mov rcx, rax
mov rdx, rcx
mov rcx, rsi
mov rbx, rdx
mov rdx, rcx
mov rcx, rbx
all

; 6) The copied register was a copy that goes away after its reader was moved to it.
setup
mov rbx, rax
mov rcx, rbx
dec rdi
mov rsi, rcx
mov rcx, 1
add rsi, rbx
mov rbx, 2
all

; 7) Rotating values, exchanges and copies back to where they came from.
setup
mov rcx, rax
mov rax, rdx
mov rdx, rcx
mov rcx, rbx
xchg rax, rbx
xchg rcx, rdx
mov rsi, rcx
mov rcx, rsi
mov rsi, rdi
all
setup
mov rcx, rax
mov rax, rcx
xadd rcx, rdx
mov rcx, rax
xadd rax, rbx
all

; 8) Partial writes to a copy, and partial reads of one.
setup
mov ecx, eax
add rdi, 2
mov cl, 0x5a
mov ch, 0xa5
mix rcx
mov rdx, rax
add rdi, 2
mov dl, bh
mix rdx
mov esi, ebx
movzx edi, bh
movsx rsi, si
all

; 9) Flags of an operation on a copy, and of one on the original in between.
setup
mov rcx, rax
mov edx, ebx
sub ecx, 0x55667789
setc bl
lahf
mix rax
sar edx, 9
setc bl
setp bh
setns al
all

; 10) A plain move after the upper half was cleared, and one where it wasn't.
setup
add eax, 1
mov ecx, eax
lea rdx, [rcx + rcx]
mov esi, ebx
and rbx, 0x7fffffff
mov edi, ebx
or rbx, -1
mov ebx, ebx
all
setup
add rax, 1
mov ecx, eax
lea rdx, [rcx + rcx]
sar rsi, 1
mov edi, esi
xor esi, esi
all

; 11) A memory access between the copy and the instruction that overwrites it.
setup
mov rcx, rax
mov [rel test_data], rbx
add rcx, 1
mov edx, eax
add rsi, [rel test_data]
shr edx, 3
all
jmp test_vector

align 4096
test_data:
dq 0, 0
test_one:
dd 1.0, 2.0, 3.0, 4.0
test_two:
dd 5.0, 6.0, 7.0, 8.0
test_mask:
dq 0x00ff00ff00ff00ff, 0x123456789abcdef0

test_vector:
; 12) The same for vector registers.
movaps xmm0, [rel test_one]
movaps xmm1, [rel test_two]
movdqa xmm2, [rel test_mask]
movaps xmm3, xmm0
movdqa xmm4, xmm2
addps xmm1, xmm0
mulps xmm3, xmm1
psrlw xmm4, 3
movaps xmm5, xmm3
movaps xmm6, xmm3
unpcklps xmm5, xmm1
movhlps xmm6, xmm3
pxor xmm4, xmm5
movaps xmm7, xmm6
addss xmm6, xmm0
subsd xmm7, xmm1
movdqa xmm8, xmm2
pslldq xmm2, 3
pshufb xmm8, xmm2
movaps xmm3, xmm8
movaps xmm8, xmm7
movaps xmm9, xmm8
movaps xmm8, xmm4
movaps xmm4, xmm9
%assign i 0
%rep 10
movq rax, xmm %+ i
pshufd xmm10, xmm %+ i, 0xee
movq rbx, xmm10
mix rax
mix rbx
%assign i i+1
%endrep

; 13) A loop that rotates registers through copies.
mov ecx, 100
mov eax, 1
mov ebx, 2
mov edx, 3
mov esi, 4
test_loop:
mov edi, eax
mov r8d, eax
mov r9d, ebx
add r15, 1
rol edi, 5
ror r8d, 3
xor r9d, edx
add edi, r8d
xor edi, r9d
mov r9d, esi
mov esi, edx
mov edx, ebx
mov ebx, eax
lea eax, [rdi + r9 + 7]
dec ecx
jnz test_loop
all
mov rax, r15
hlt
