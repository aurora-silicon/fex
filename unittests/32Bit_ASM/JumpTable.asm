%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x87363ef8"
  },
  "Mode": "32BIT"
}
%endif

; An interpreter loop with a table of 32-bit pointers, and calls with padding after them. The table and a case change after translation.

%define ABS(x) ((x) - $$ + 0x10000)

mov esp, 0xe000_1000
xor edx, edx
call run_all
mov dword [ABS(table) + 1 * 4], ABS(run.op2)
call run_all
mov byte [ABS(run.op0) + 2], 0x55
call run_all
mov eax, edx
hlt

align 16
run_all:
mov ebp, 3
.again:
mov esi, ABS(program)
call run
nop dword [eax + eax]
rol edx, 3
dec ebp
jnz .again
ret

align 16
run:
movzx eax, byte [esi]
inc esi
cmp eax, 4
ja .default
jmp [ABS(table) + eax * 4]
.op0:
add edx, 3
jmp run
.op1:
adc edx, 0x40
jmp run
.op2:
imul edx, edx, 77
jmp run
.op3:
ret
.default:
xor edx, 0x7777
jmp run

align 4
table:
dd ABS(run.op0), ABS(run.op1), ABS(run.op2), ABS(run.op3), 0

program:
db 0, 1, 2, 9, 1, 0, 0, 2, 200, 1, 3
