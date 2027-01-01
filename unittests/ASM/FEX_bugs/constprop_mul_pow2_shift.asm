%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x20",
    "RBX": "0x100",
    "RCX": "0x20",
    "RSI": "0x8000000000000000"
  },
  "Env": { "FEX_HOTCOUNT": "0" }
}
%endif

; A multiplication by a power of two becomes a shift. FEX then merged it with the shift before it, but used the multiplier as the
; second shift amount. The multipliers have to come from another block, and the result of the first shift from memory.
; Without FEX_HOTCOUNT=0, code that runs once is translated block by block.

mov rsp, 0xe0001000

mov rbx, [rel .one]
mov rdi, [rel .zero]
mov eax, 8
mov ecx, 64
mov r8d, 8
mov r9, 0x2000000000000000
test rdi, rdi
jz .join
mov [rel .sink], rdi
.join:

mov [rsp + 8], rbx
shl qword [rsp + 8], 2
mul qword [rsp + 8]
mov r10, rax ; 1 << 5

mov rax, rcx
mov [rsp + 16], rbx
shl qword [rsp + 16], 2
mul qword [rsp + 16]
mov r11, rax ; 1 << 8

mov rax, r8
mov [rsp + 24], rbx
shl qword [rsp + 24], 2
imul qword [rsp + 24]
mov r12, rax ; 1 << 5

mov rax, r9
mov [rsp + 32], rbx
shl qword [rsp + 32], 2
mul qword [rsp + 32]
mov rsi, rax ; 1 << 63

mov rax, r10
mov rbx, r11
mov rcx, r12
hlt

align 8
.one: dq 1
.zero: dq 0
.sink: dq 0
