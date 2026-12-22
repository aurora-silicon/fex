%ifdef CONFIG
{
  "RegData": {
    "R15": "0xac4d615575955dd8"
  }
}
%endif

; Switch statements in the forms compilers emit, inside of interpreter loops. The decoder reads the tables to find the cases, which must
; never matter for the result: tables change after translation, hold entries that are no code, and point into the middle of instructions.

%define ABS(x) ((x) - $$ + 0x10000)

mov rsp, 0xe000_8000
mov r15, 0x1234567
call run_all

; Change the tables after everything was translated.
mov qword [rel table_abs + 4 * 8], ABS(run_abs.op4_hidden)
mov qword [rel table_abs + 0 * 8], ABS(run_abs.op3)
mov dword [rel table_rel + 1 * 4], run_rel.op2 - table_rel
mov dword [rel table_rva + 2 * 4], run_rva.op0 - $$
mov qword [rel table_threaded + 1 * 8], ABS(run_threaded.op2)
call run_all

%ifdef WRITE_CODE
; Change the code of cases, which became part of the loop's translation through the table alone.
mov byte [rel run_abs.op1 + 3], 0x55
mov byte [rel run_rel.op0 + 3], 0x66
mov byte [rel run_rva.op1 + 3], 0x11
mov byte [rel run_threaded.op0 + 3], 0x22
call run_all
%endif
hlt

run_all:
mov r14d, 3
.again:
lea rsi, [rel program_abs]
call run_abs
rol r15, 7
xor r15, r8
lea rsi, [rel program_small]
call run_rel
rol r15, 7
add r15, r8
lea rsi, [rel program_small]
call run_rva
rol r15, 7
xor r15, r8
lea rsi, [rel program_threaded]
call run_threaded
rol r15, 7
add r15, r8
dec r14d
jnz .again
ret

align 16
; Pointers, with a bounds check. The cases read the flags of the bounds check.
run_abs:
xor r8d, r8d
.top:
movzx eax, byte [rsi]
inc rsi
cmp al, 8
ja .default
jmp [ABS(table_abs) + rax * 8]
.op0:
add r8, 3
jmp .top
.op1:
adc r8, 0x40
jmp .top
.op2:
lea r8, [r8 * 3 + 1]
; Falls into the next case
.op3:
setp r9b
movzx r9d, r9b
adc r8, r9
rol r8, 5
jmp .top
.op4:
db 0x41, 0xb9 ; mov r9d, imm32
.op4_hidden:
inc r8
nop
adc r8, 2
jmp .top
.op5:
ret
.default:
xor r8, 0x77
jmp .top

align 16
; Distances from the table. The address of the table is loaded outside of the loop.
run_rel:
lea rbx, [rel table_rel]
xor r8d, r8d
.top:
movzx eax, byte [rsi]
inc rsi
cmp eax, 3
ja .default
movsxd rax, dword [rbx + rax * 4]
add rax, rbx
jmp rax
.op0:
add r8, 5
jmp .top
.op1:
imul r8, r8, 77
jmp .top
.op2:
xor r8, 0x3333
jmp .top
.op3:
ret
.default:
not r8
jmp .top

align 16
; Distances from the image base
run_rva:
xor r8d, r8d
.top:
movzx eax, byte [rsi]
inc rsi
cmp eax, 3
ja .default
lea rdx, [rel $$]
mov ecx, dword [rdx + rax * 4 + table_rva - $$]
add rcx, rdx
jmp rcx
.op0:
add r8, 9
jmp .top
.op1:
sub r8, 0x44
jmp .top
.op2:
ror r8, 9
jmp .top
.op3:
ret
.default:
neg r8
jmp .top

align 16
; A dispatch after each case, without a bounds check
run_threaded:
lea rbx, [rel table_threaded]
xor r8d, r8d
movzx eax, byte [rsi]
inc rsi
jmp [rbx + rax * 8]
.op0:
add r8, 0x21
movzx eax, byte [rsi]
inc rsi
jmp [rbx + rax * 8]
.op1:
imul r8, r8, 13
movzx eax, byte [rsi]
inc rsi
mov rcx, [rbx + rax * 8]
jmp rcx
.op2:
xor r8, 0x7171
movzx eax, byte [rsi]
inc rsi
jmp [rbx + rax * 8]
.op3:
ret
.op4:
bswap r8
movzx eax, byte [rsi]
inc rsi
jmp [rbx + rax * 8]

align 8
table_abs:
dq ABS(run_abs.op0), ABS(run_abs.op1), ABS(run_abs.op2), ABS(run_abs.op3), ABS(run_abs.op4), ABS(run_abs.op5)
; Never used: nothing, the middle of an instruction, and garbage
dq 0, ABS(run_abs.op4_hidden), -1
table_threaded:
dq ABS(run_threaded.op0), ABS(run_threaded.op1), ABS(run_threaded.op2), ABS(run_threaded.op3), ABS(run_threaded.op4)
dq 0x123456789, 0, 0
table_rel:
dd run_rel.op0 - table_rel, run_rel.op1 - table_rel, run_rel.op2 - table_rel, run_rel.op3 - table_rel
dd 1, 2, 3, 4
table_rva:
dd run_rva.op0 - $$, run_rva.op1 - $$, run_rva.op2 - $$, run_rva.op3 - $$
dd 1, 2, 3, 4

program_abs:
db 0, 1, 2, 9, 3, 4, 1, 0, 200, 2, 2, 4, 3, 1, 4, 5
program_small:
db 0, 1, 2, 0, 9, 1, 1, 2, 0, 0, 3
program_threaded:
db 0, 1, 2, 4, 0, 1, 1, 4, 2, 0, 3
