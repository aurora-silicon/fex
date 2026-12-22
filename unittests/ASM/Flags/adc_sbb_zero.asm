%ifdef CONFIG
{
  "RegData": {
    "R8":  "0x79084c2e7412753c",
    "R9":  "0xd5fd0c3239f80a88",
    "R10": "0xece9b1210f9bc4ed",
    "R11": "0xa805fb8972628e7c",
    "R12": "0x4e70da94e725ce2a",
    "R13": "0x2ea692c6ee81b642"
  }
}
%endif

; ADC and SBB with an immediate zero, after instructions that leave the carry
; in either polarity, with and without users of the flags.

%macro HASH 2
  imul %1, %1, 31
  add %1, %2
%endmacro

%macro FLAGS 1
  pushfq
  pop rcx
  and ecx, 0x8D5
  HASH %1, rcx
%endmacro

%macro ALL_CARRIES 2 ; result, instruction mnemonic
  ; After ADD
  mov rax, rsi
  mov rdx, rbx
  add rax, rbp
  %2 rdx, 0
  FLAGS %1
  HASH %1, rdx
  mov eax, esi
  mov edx, ebx
  add eax, ebp
  %2 edx, 0
  FLAGS %1
  HASH %1, rdx

  ; After CMP
  mov rdx, rbx
  cmp rsi, rbp
  %2 rdx, 0
  FLAGS %1
  HASH %1, rdx
  mov edx, ebx
  cmp esi, ebp
  %2 edx, 0
  FLAGS %1
  HASH %1, rdx

  ; Only the result, and only a branch on the new carry
  mov rdx, rbx
  mov rax, rsi
  add rax, rbp
  %2 rdx, 0
  HASH %1, rdx
  mov edx, ebx
  cmp esi, ebp
  %2 edx, 0
  jc %%carry
  HASH %1, rdx
%%carry:
  mov rdx, rbx
  mov rax, rsi
  add rax, rbp
  %2 rdx, 0
  jnc %%nocarry
  HASH %1, rdx
%%nocarry:
  mov rdx, rbx
  cmp rsi, rbp
  %2 rdx, 0
  jnz %%nonzero
  HASH %1, 7
%%nonzero:

  ; Narrow, and in memory
  mov rdx, rbx
  mov rax, rsi
  add al, bpl
  %2 dl, 0
  FLAGS %1
  HASH %1, rdx
  mov rdx, rbx
  cmp si, bp
  %2 dx, 0
  FLAGS %1
  HASH %1, rdx
  mov [rel .mem], rbx
  mov rax, rsi
  add rax, rbp
  %2 qword [rel .mem], 0
  FLAGS %1
  HASH %1, [rel .mem]
  mov [rel .mem], rbx
  cmp rsi, rbp
  lock %2 dword [rel .mem], 0
  FLAGS %1
  HASH %1, [rel .mem]
%endmacro

mov rsp, 0xe0000020
xor r8d, r8d
xor r9d, r9d
xor r10d, r10d
xor r11d, r11d
xor r12d, r12d
xor r13d, r13d

; All pairs of operands, and all values that the carry is added to
lea r15, [rel .values]
mov rdi, 9 * 9 * 9 - 1
.loop:
mov rax, rdi
xor edx, edx
mov ecx, 9
div rcx
mov rsi, [r15 + rdx * 8]
xor edx, edx
div rcx
mov rbp, [r15 + rdx * 8]
mov rbx, [r15 + rax * 8]

ALL_CARRIES r8, adc
ALL_CARRIES r9, sbb

; A chain that ends in an ADC of zero, and one that ends in SBB of zero
mov rax, rsi
mov rdx, rbx
mov r14, rbp
add rax, rbp
adc rdx, rsi
adc r14, 0
HASH r10, rax
HASH r10, rdx
HASH r10, r14
mov rax, rsi
mov rdx, rbx
mov r14, rbp
sub rax, rbp
sbb rdx, rsi
sbb r14, 0
setc cl
movzx ecx, cl
HASH r11, rax
HASH r11, rdx
HASH r11, r14
HASH r11, rcx

; The carry is still needed after a flag-preserving instruction
mov r14, rbp
stc
adc r14, 0
adc r14, 0
FLAGS r12
HASH r12, r14
mov r14, rbp
clc
sbb r14, 0
cmc
sbb r14, 0
FLAGS r13
HASH r13, r14

sub rdi, 1
jnc .loop

hlt

align 4096
.values:
dq 0, 1, -1, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x0F0F7FFF8000FF0F
.mem:
dq 0
