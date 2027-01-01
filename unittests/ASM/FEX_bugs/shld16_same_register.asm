%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x11223344ffff1234",
    "RBX": "0x11223344ffff2341",
    "RDX": "0x11223344ffff4123",
    "RSI": "0x11223344ffff1234",
    "RDI": "0x11223344ffff1234",
    "R8":  "1",
    "R9":  "1"
  }
}
%endif

; FEX used the same value for both operands of a 16-bit SHLD with one register twice.
; Bits 16 and up of the register then ended in the result, even with a count of zero.

mov rax, 0x11223344ffff1234
mov rbx, rax
mov rdx, rax
mov rsi, rax
mov rdi, rax

; Nothing to shift. CF stays.
mov ecx, 0
stc
shld ax, ax, cl
setc r8b
movzx r8, r8b

mov ecx, 4
shld bx, bx, cl

; Bit 4 of 0x1234 is the last one that leaves it. It is set.
mov ecx, 12
shld dx, dx, cl
setc r9b
movzx r9, r9b

mov ecx, 16
shld si, si, cl

; Only the low five bits of the count are used.
mov ecx, 32
shld di, di, cl

hlt
