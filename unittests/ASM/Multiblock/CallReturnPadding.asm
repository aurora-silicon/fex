%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000f5657ae20",
    "RDX": "0x0"
  }
}
%endif

; Calls that are followed by alignment padding, although they return. The decoder may stop there, because most such calls don't return.

mov rsp, 0xe000_8000
mov rdx, rsp
xor eax, eax
mov ebp, 3
again:
call plain
call padded_direct
call padded_indirect
call skips
mov ecx, 3000
call recursive
dec ebp
jnz again

%ifdef WRITE_CODE
; Change the code after the padding, once from here and once from the function that returns to it.
mov byte [rel padded_direct.after + 3], 0x31
call padded_direct
call padded_direct
lea rbx, [rel patcher]
mov r8b, 0x42
call padded_indirect.with_rbx
mov r8b, 0x17
call padded_indirect.with_rbx
call padded_indirect
%endif
sub rdx, rsp
hlt

align 16
leaf:
lea rax, [rax * 3 + 1]
ret

align 16
patcher:
mov byte [rel padded_indirect.after + 3], r8b
inc rax
ret

align 16
plain:
call leaf
rol rax, 3
ret

align 16
padded_direct:
call leaf
align 16
nop dword [rax + rax]
.after:
add rax, 0x11
mov ecx, 3
.loop:
rol rax, 1
dec ecx
jnz .loop
ret

align 16
padded_indirect:
lea rbx, [rel leaf]
.with_rbx:
call rbx
db 0x66, 0x90 ; nop
.after:
add rax, 0x22
ret

align 16
; The callee returns behind the padding and one instruction further.
skips:
call .callee
nop dword [rax]
.wrong:
not rax
.right:
add rax, 5
ret
align 16
.callee:
add qword [rsp], .right - .wrong + 3
ret

align 16
recursive.end:
ret
align 16
recursive:
sub ecx, 1
jc recursive.end
call recursive
nop word [rax + rax]
add rax, 7
ret
