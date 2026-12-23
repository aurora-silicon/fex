%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x3",
    "RBX": "0x0",
    "RDX": "0x1",
    "RSI": "0x0000000000000004",
    "RDI": "0x1234567800000000"
  }
}
%endif

; With the address size prefix, LOOP counts with ECX, and that clears the upper half of RCX. FEX left it alone.
xor eax, eax
xor edx, edx

mov rcx, 0x1234567800000003
.test:
inc eax
a32 loop .test
mov rbx, rcx

mov rcx, 0x1234567800000005
.test2:
inc edx
cmp edx, 0
a32 loope .test2
mov rsi, rcx

; JECXZ only looks at ECX
mov rcx, 0x1234567800000000
a32 jecxz .test3
mov edx, 0x42
.test3:
mov rdi, rcx

hlt
