%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0xF52"
  }
}
%endif

; REP MOVS and REP STOS of many lengths, in both directions, with and without a known count and direction.
; Single MOVS and STOS instructions give the expected memory and registers. RAX collects every difference and RBX counts the cases.
; The distances matter for MOVS: a destination just past the source repeats a pattern, and a vector copy must not break that.

%define BUFFER_SIZE 1024

mov rsp, 0xe0009000
mov r11, 0xe0000000 ; REP
mov r12, 0xe0002000 ; Single instructions
xor r15, r15
xor ebx, ebx
jmp start

; Fills both buffers with the same pattern.
init:
%assign offset 0
%rep BUFFER_SIZE / 16
  movaps xmm0, [r10 + offset]
  movaps [r11 + offset], xmm0
  movaps [r12 + offset], xmm0
%assign offset offset + 16
%endrep
  ret

; Compares both buffers, and the registers of both runs relative to their buffer.
; RCX, RSI and RDI of the REP instruction are in the stack slots, the others in the registers.
check:
  cld
  or r15, [rsp + 8]
  mov rax, [rsp + 16]
  sub rax, r11
  sub rsi, r12
  xor rax, rsi
  or r15, rax
  mov rax, [rsp + 24]
  sub rax, r11
  sub rdi, r12
  xor rax, rdi
  or r15, rax
  xorps xmm1, xmm1
%assign offset 0
%rep BUFFER_SIZE / 16
  movaps xmm0, [r11 + offset]
  xorps xmm0, [r12 + offset]
  orps xmm1, xmm0
%assign offset offset + 16
%endrep
  movq rax, xmm1
  or r15, rax
  movhlps xmm1, xmm1
  movq rax, xmm1
  or r15, rax
  inc rbx
  ret 24

; %1: MOVS instruction, %2: CLD or STD, %3: 1 to hide the direction behind a branch
%macro test_movs 3
  lea r13, [rel distances]
%%distance:
  lea r14, [rel counts]
%%count:
  call init
  movsx rax, word [r13]
  movzx ecx, byte [r14]
  lea rsi, [r11 + BUFFER_SIZE / 2]
  lea rdi, [rsi + rax]
  %2
%if %3
  jmp %%hidden
%%hidden:
%endif
  rep %1
  push rdi
  push rsi
  push rcx

  movsx rax, word [r13]
  movzx ecx, byte [r14]
  lea rsi, [r12 + BUFFER_SIZE / 2]
  lea rdi, [rsi + rax]
  test ecx, ecx
  jz %%done
%%single:
  %1
  dec ecx
  jnz %%single
%%done:
  call check
  inc r14
  cmp byte [r14], 255
  jne %%count
  add r13, 2
  cmp word [r13], 0x7fff
  jne %%distance
%endmacro

; %1: STOS instruction, %2: CLD or STD, %3: 1 to hide the direction behind a branch
%macro test_stos 3
  lea r14, [rel counts]
%%count:
  call init
  movzx ecx, byte [r14]
  mov rax, 0x8182838485868788
  mov rsi, r11
  lea rdi, [r11 + BUFFER_SIZE / 2 + 3]
  %2
%if %3
  jmp %%hidden
%%hidden:
%endif
  rep %1
  push rdi
  push rsi
  push rcx

  movzx ecx, byte [r14]
  mov rax, 0x8182838485868788
  mov rsi, r12
  lea rdi, [r12 + BUFFER_SIZE / 2 + 3]
  test ecx, ecx
  jz %%done
%%single:
  %1
  dec ecx
  jnz %%single
%%done:
  call check
  inc r14
  cmp byte [r14], 255
  jne %%count
%endmacro

; %1: MOVS instruction, %2: count, %3: distance
%macro test_constant_movs 3
  call init ; `check` left the direction forward, but the translator doesn't know
  lea rsi, [r11 + BUFFER_SIZE / 2]
  lea rdi, [rsi + %3]
  mov ecx, %2
  rep %1
  push rdi
  push rsi
  push rcx
  lea rsi, [r12 + BUFFER_SIZE / 2]
  lea rdi, [rsi + %3]
%if %2
  mov ecx, %2
%%single:
  %1
  dec ecx
  jnz %%single
%endif
  call check
%endmacro

; %1: STOS instruction, %2: count, %3: value, %4: CLD or STD
%macro test_constant_stos 4
  call init
  mov rsi, r11
  lea rdi, [r11 + BUFFER_SIZE / 2 + 3]
  %4
  mov rax, %3
  mov ecx, %2
  rep %1
  push rdi
  push rsi
  push rcx
  mov rsi, r12
  lea rdi, [r12 + BUFFER_SIZE / 2 + 3]
%if %2
  mov rax, %3
  mov ecx, %2
%%single:
  %1
  dec ecx
  jnz %%single
%endif
  call check
%endmacro

; %1: suffix, %2: count
%macro test_constant 2
  test_constant_movs movs%1, %2, 64
  test_constant_movs movs%1, %2, 5
  test_constant_movs movs%1, %2, -5
  test_constant_stos stos%1, %2, 0, cld
  test_constant_stos stos%1, %2, 0, std
  test_constant_stos stos%1, %2, 0x8182838485868788, cld
%endmacro

start:
  mov r10, 0xe0004000 ; The pattern
  xor r8d, r8d
  mov r9, 0x9e3779b97f4a7c15
  mov rax, r9
fill_pattern:
  mov [r10 + r8], rax
  imul rax, r9
  add rax, r8
  add r8, 8
  cmp r8, BUFFER_SIZE
  jne fill_pattern

%macro test_direction 3
  test_movs movs%1, %2, %3
  test_stos stos%1, %2, %3
%endmacro

%macro test_size 1
  test_direction %1, cld, 0
  test_direction %1, cld, 1
  test_direction %1, std, 0
  test_direction %1, std, 1
%assign count 0
%rep 35
  test_constant %1, count
%assign count count + 1
%endrep
  test_constant %1, 48
%endmacro

test_size b
test_size w
test_size d
test_size q

%assign count 63
%rep 3
test_constant b, count
%assign count count + 1
%endrep
test_constant b, 127
test_constant b, 200
test_constant b, 255
test_constant b, 256
test_constant b, 257
test_constant w, 127
test_constant w, 128
test_constant w, 129

mov rax, r15
hlt

align 2
distances:
dw -64, -33, -32, -31, -9, -8, -1, 0, 1, 7, 8, 16, 31, 32, 33, 64, 0x7fff
counts:
db 0, 1, 2, 3, 6, 9, 15, 20, 31, 32, 43, 255
