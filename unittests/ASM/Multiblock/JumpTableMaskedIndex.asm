%ifdef CONFIG
{
  "RegData": {
    "R8": "0x02020303",
    "R9": "0x02020303",
    "R10": "0x02020303"
  }
}
%endif

; Switch statements without a bounds check, because the index is masked or a byte. Their tables lie directly in front of the tables of
; other functions, as compilers place them. Reading too far must not matter for the result.

%define ABS(x) ((x) - $$ + 0x10000)

mov rsp, 0xe000_8000
call run_masked
call run_byte
call run_distances
hlt

%macro cases 1
.op0:
add %1, 1
jmp .next
.op1:
add %1, 0x100
jmp .next
.op2:
add %1, 0x10000
jmp .next
.op3:
add %1, 0x1000000
.next:
inc esi
cmp esi, 10
jne .top
ret
%endmacro

align 16
run_masked:
xor r8d, r8d
xor esi, esi
.top:
mov eax, esi
and eax, 3
jmp [ABS(table_masked) + rax * 8]
cases r8

align 16
run_byte:
lea rbx, [rel table_byte]
xor r9d, r9d
xor esi, esi
.top:
movzx eax, sil
jmp [rbx + rax * 8]
cases r9

align 16
run_distances:
lea rbx, [rel table_distances]
xor r10d, r10d
xor esi, esi
.top:
mov eax, esi
and eax, 3
movsxd rax, dword [rbx + rax * 4]
add rax, rbx
jmp rax
cases r10

align 16
never_called:
.case0:
ud2
.case1:
int3
.case2:
jmp .case0
.case3:
db 0x0f, 0xff, 0xff

align 8
table_masked:
dq ABS(run_masked.op0), ABS(run_masked.op1), ABS(run_masked.op2), ABS(run_masked.op3)
dq ABS(never_called.case0), ABS(never_called.case1), ABS(never_called.case2), ABS(never_called.case3)
table_byte:
%rep 2
dq ABS(run_byte.op0), ABS(run_byte.op1), ABS(run_byte.op2), ABS(run_byte.op3)
%endrep
dq ABS(run_byte.op0), ABS(run_byte.op1)
dq ABS(never_called.case0), ABS(never_called.case1), ABS(never_called.case2), ABS(never_called.case3)
table_distances:
dd run_distances.op0 - table_distances, run_distances.op1 - table_distances, run_distances.op2 - table_distances, run_distances.op3 - table_distances
dd never_called.case0 - table_distances, never_called.case1 - table_distances, never_called.case2 - table_distances
