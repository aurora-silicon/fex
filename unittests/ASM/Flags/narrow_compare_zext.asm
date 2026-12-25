%ifdef CONFIG
{
  "RegData": {
    "R8":  "0x5b7586287f2f3f05",
    "R9":  "0xd5a61a18339cd764",
    "R10": "0x855a4778625651f7",
    "R11": "0x198978d4d3efa0eb",
    "R12": "0xc53385c2d3ae64db",
    "R13": "0x016bf1ab146c8061",
    "R14": "0x68805bc7f0abbc06"
  }
}
%endif

; Compares and tests of a byte or word whose register may or may not be
; zero-extended, in the same block, over several blocks and around loops.

%macro HASH 2
  imul %1, %1, 31
  add %1, %2
%endmacro

%macro JCC 3+ ; result, condition, instruction
  imul %1, %1, 3
  %3
  j%2 %%skip
  lea %1, [%1 + 1]
%%skip:
%endmacro

%macro COMPARES 1 ; result. Value in RAX
  JCC %1, e, cmp al, 0x41
  JCC %1, ne, cmp al, 0x80
  JCC %1, b, cmp al, 0x80
  JCC %1, a, cmp al, 0x7F
  JCC %1, l, cmp al, 0x41
  JCC %1, ge, cmp al, 0
  JCC %1, e, test al, al
  JCC %1, ne, test al, al
  JCC %1, s, test al, al
  JCC %1, le, test al, al
  JCC %1, e, cmp al, bl
  JCC %1, be, cmp al, bl
  JCC %1, g, cmp al, bl
  JCC %1, e, cmp ax, 0x80
  JCC %1, b, cmp ax, 0x100
  JCC %1, a, cmp ax, 0xFF
  JCC %1, l, cmp ax, 0x1000
  JCC %1, ne, test ax, ax
  JCC %1, s, test ax, ax
  JCC %1, e, cmp ax, bx
  JCC %1, ae, cmp bx, ax
  JCC %1, e, test eax, eax
  JCC %1, ne, test rax, rax
  xor ecx, ecx
  cmp al, 0x80
  setb cl
  HASH %1, rcx
  xor ecx, ecx
  test al, al
  sete cl
  HASH %1, rcx
  mov ecx, 5
  cmp al, bl
  cmovbe ecx, edi
  HASH %1, rcx
  cmp al, 0x33
  pushfq
  pop rcx
  and ecx, 0x8D5
  HASH %1, rcx
%endmacro

mov rsp, 0xe0000020
xor r8d, r8d
xor r9d, r9d
xor r10d, r10d
xor r11d, r11d
xor r12d, r12d
xor r13d, r13d
xor r14d, r14d

lea r15, [rel .values]
mov rdi, 11
.loop:
movzx ebx, byte [r15 + rdi * 8 - 7]

; Zero-extended bytes and words
movzx eax, byte [r15 + rdi * 8 - 8]
COMPARES r8
movzx eax, word [r15 + rdi * 8 - 8]
COMPARES r8

; The upper bits are not zero
mov rax, [r15 + rdi * 8 - 8]
COMPARES r9
movsx eax, byte [r15 + rdi * 8 - 8]
COMPARES r9
mov rax, -1
mov al, [r15 + rdi * 8 - 8]
COMPARES r9

; Zero-extended first, then a part is written
movzx eax, byte [r15 + rdi * 8 - 8]
mov ah, bl
COMPARES r10
movzx eax, byte [r15 + rdi * 8 - 8]
mov ax, [r15 + rdi * 8 - 8]
COMPARES r10
movzx eax, byte [r15 + rdi * 8 - 8]
not eax
COMPARES r10
movzx eax, byte [r15 + rdi * 8 - 8]
xadd ah, al
COMPARES r10

; Zero-extended on one path only
movzx eax, byte [r15 + rdi * 8 - 8]
test dil, 1
jz .path
mov rax, [r15 + rdi * 8 - 8]
.path:
COMPARES r11

; Zero-extended on both paths
test dil, 1
jz .path2
movzx eax, byte [r15 + rdi * 8 - 6]
jmp .path3
.path2:
movzx eax, byte [r15 + rdi * 8 - 5]
.path3:
COMPARES r11

; Zero-extended before a loop that makes it dirty
movzx eax, byte [r15 + rdi * 8 - 8]
mov edx, 4
.inner:
test al, al
je .iszero
add r12, 1
.iszero:
cmp al, 0x80
jb .below
lea r12, [r12 * 3]
.below:
lea rax, [rax + rax * 2 + 0x55]
sub edx, 1
jnz .inner
HASH r12, rax

; Zero-extended in every round
mov edx, 8
mov rax, -1
.inner2:
movzx eax, byte [r15 + rdx * 8 - 8]
cmp al, bl
je .equal
add r13, rdx
.equal:
test al, al
jne .inner3
lea r13, [r13 * 3]
.inner3:
sub edx, 1
jnz .inner2

; A function and an exchange write the register
movzx eax, byte [r15 + rdi * 8 - 8]
call .dirty
COMPARES r14
movzx eax, byte [r15 + rdi * 8 - 8]
mov rcx, [r15 + rdi * 8 - 8]
xchg rax, rcx
COMPARES r14
movzx eax, byte [r15 + rdi * 8 - 8]
lea rcx, [rel .values]
lock cmpxchg [rcx + 80], rbx
COMPARES r14

; SETcc and its zero extension over a dirty register
mov rax, -1
cmp bl, [r15 + rdi * 8 - 8]
setb al
movzx eax, al
HASH r14, rax
mov rcx, -1
cmp bl, [r15 + rdi * 8 - 8]
setb cl
HASH r14, rcx
movzx rcx, cl
add r14, rcx
mov rcx, -1
cmp bl, [r15 + rdi * 8 - 8]
setb ch
movzx ecx, cx
HASH r14, rcx

sub rdi, 1
jnz .loop

hlt

.dirty:
not rax
ret

align 4096
.values:
dq 0x4141414141414141, 0xFFFFFFFFFFFFFF00, 0x0000000000000100, 0x80, 0x7F, 0xFF80, 0x8000
dq 0x123456789ABCDEF0, 0x1000000000000, 0xFFFFFFFF00000000, 0x8080
