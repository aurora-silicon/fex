%ifdef CONFIG
{
  "RegData": {
    "R8":  "0xe63054c2bb3b7e28",
    "R9":  "0x0a5c2d2403f2f4c0",
    "R10": "0x49148458d561e2a8",
    "R11": "0x950b1bff2c0b7adc",
    "R12": "0x36f7dd718de5c9ff",
    "R13": "0x3c39f728920d7c00"
  }
}
%endif

; Byte and word additions of a constant. Compilers restore a carry with ADD r8, -1.

%macro HASH 2
  imul %1, %1, 31
  add %1, %2
%endmacro

%macro ONE 4 ; result, register, constant, copy of the value
  ; Carry in
  mov rax, %4
  mov rdx, rbx
  add %2, %3
  adc rdx, rsi
  HASH %1, rdx
  mov rax, %4
  mov rdx, rbx
  add %2, %3
  sbb rdx, rsi
  HASH %1, rdx
  ; Branches and selects
  mov rax, %4
  add %2, %3
  jc %%carry
  HASH %1, 1
%%carry:
  mov rax, %4
  add %2, %3
  ja %%above
  HASH %1, 2
%%above:
  mov rax, %4
  add %2, %3
  jz %%zero
  HASH %1, 3
%%zero:
  mov rax, %4
  xor edx, edx
  add %2, %3
  setbe dl
  HASH %1, rdx
  mov rax, %4
  add %2, %3
  js %%sign
  HASH %1, 4
%%sign:
  mov rax, %4
  add %2, %3
  jl %%less
  HASH %1, 5
%%less:
  mov rax, %4
  add %2, %3
  jp %%parity
  HASH %1, 6
%%parity:
  ; All flags and the result
  mov rax, %4
  add %2, %3
  pushfq
  pop rcx
  and ecx, 0x8D5
  HASH %1, rcx
  HASH %1, rax
%endmacro

mov rsp, 0xe0000020
xor r8d, r8d
xor r9d, r9d
xor r10d, r10d
xor r11d, r11d
xor r12d, r12d
xor r13d, r13d
mov rbx, 0x7FFFFFFFFFFFFFFF
mov rsi, 0x8000000000000000

; All bytes, with zero and with other bits above them
mov rdi, 0x3FF
.loop:
imul r14, rdi, 0x5AA5A500
movzx ebp, dil
xor r14, rbp
ONE r8, al, 0xFF, rbp
ONE r8, al, 1, rbp
ONE r9, al, 0x80, r14
ONE r9, al, 0x7F, r14
ONE r9, al, 0xFF, r14
ONE r9, al, 0, r14

movzx r15d, r14w
ONE r10, ax, 0xFFFF, r15
ONE r10, ax, 0x8000, r15
ONE r11, ax, 1, r14
ONE r11, ax, 0x1234, r14
ONE r11, ax, 0xFFFF, r14
ONE r11, ah, 0xFF, r14

; The carry is stored as a byte and restored, as _addcarry_u64 does
mov rax, r14
mov rcx, rdi
add rcx, r14
setc r15b
add rax, rsi
setc dl
add r15b, 0xFF
adc rax, rbx
setc r15b
HASH r12, rax
movzx r15d, r15b
HASH r12, r15
add dl, 0xFF
sbb rcx, rsi
HASH r13, rcx

sub rdi, 1
jnc .loop

hlt
