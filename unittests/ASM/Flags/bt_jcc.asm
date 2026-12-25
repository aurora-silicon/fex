%ifdef CONFIG
{
  "RegData": {
    "R8":  "0x0016565aaaa95555",
    "R9":  "0x0000000019966559",
    "R10": "0xa6556aaa6999a696",
    "R11": "0x0000000cd3cdb4f3",
    "R12": "0x955595a5556a5aaa",
    "R13": "0x00007a0052005a00"
  }
}
%endif

; The carry of BT and of shifts, read by a branch that is its only user, and by
; users that need other flags too. Every case adds one bit to a result.

%macro JCC_CASE 3+ ; result, condition, instruction
  lea %1, [%1 * 2]
  test rsp, rsp
  %3
  j%2 %%skip
  lea %1, [%1 + 1]
%%skip:
%endmacro

%macro BOTH 2+
  JCC_CASE %1, c, %2
  JCC_CASE %1, nc, %2
%endmacro

mov rdi, 3
mov r15, rsp

.loop:
lea rsi, [rel .data]
mov rax, [rsi + rdi * 8 - 8]
mov rbx, [rsi + 32]
mov rbp, [rsi + 40]

; Immediate and register indices
BOTH r8, bt eax, 0
BOTH r8, bt eax, 31
BOTH r8, bt rax, 63
BOTH r8, bt rax, 32
BOTH r8, bt ax, 15
BOTH r8, bt eax, ebx    ; 63 % 32
BOTH r8, bt rax, rbx    ; 63
BOTH r8, bt rax, rbp    ; 64 % 64
BOTH r8, bt ax, bx

; Memory, also outside of the addressed word
BOTH r9, bt dword [rsi], 31
BOTH r9, bt qword [rsi + rdi * 8 - 8], 63
BOTH r9, bt [rsi], rbx
BOTH r9, bt [rsi], rbp
BOTH r9, bt word [rsi + 8], 7

; The value is a shift, an extract, or an inverted value
mov rcx, rax
shr rcx, 5
BOTH r10, bt ecx, 0
BOTH r10, bt rcx, 58
BOTH r10, bt rcx, 59
mov ecx, eax
shr ecx, 7
BOTH r10, bt ecx, 24
BOTH r10, bt ecx, 25
BOTH r10, bt rcx, 32
movzx ecx, ah
BOTH r10, bt ecx, 7
BOTH r10, bt ecx, 8
mov rcx, rax
not rcx
BOTH r10, bt rcx, 63
BOTH r10, bt ecx, 4
mov ecx, eax
xor ecx, 0x10
BOTH r10, bt ecx, 4
BOTH r10, bt ecx, 5

; Modifying forms: the old bit goes to CF
mov rcx, rax
BOTH r11, bts rcx, 63
BOTH r11, btr rcx, 63
BOTH r11, btc rcx, 63
BOTH r11, bts ecx, 3
BOTH r11, btr ecx, ebx
BOTH r11, btc ecx, 31
xor r14, rcx

; Shifts
%macro SHIFT 1+
  mov rcx, rax
  JCC_CASE r12, c, %1
  mov rcx, rax
  JCC_CASE r12, nc, %1
%endmacro
SHIFT shr rcx, 1
SHIFT shr ecx, 5
SHIFT sar rcx, 63
SHIFT sar ecx, 31
SHIFT shl rcx, 1
SHIFT shl ecx, 1
SHIFT shl ecx, 31
SHIFT shr cl, 3
SHIFT shl cl, 3
SHIFT shr cx, 15
SHIFT shl cx, 5
SHIFT sar cl, 7

; Another flag is read too: BT keeps ZF
%macro KEEPZ 2+
  lea r13, [r13 * 2]
  cmp rdi, 2
  %2
  j%1 %%skip
  lea r13, [r13 + 1]
%%skip:
%endmacro
KEEPZ be, bt eax, 0
KEEPZ a, bt eax, 31
KEEPZ be, bt rax, 63
KEEPZ a, bt rax, 32
KEEPZ e, bt rax, 5

; The carry is read again after the branch
lea r13, [r13 * 4]
test rsp, rsp
bt rax, 63
jc .again
lea r13, [r13 + 1]
.again:
adc r13, 0
rol r13, 9

sub rdi, 1
jnz .loop

hlt

align 4096
.data:
dq 0x8000000180008001, 0x7FFFFFFE7FFF7FFE, 0x0123456789ABCDEF, 0
dq 63, 64
