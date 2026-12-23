%ifdef CONFIG
{
  "RegData": {
    "RBX": "0xFFFFFFFFFFFFFF44",
    "RCX": "0xFFFFFFFFFFFFFF44",
    "RDX": "0xFFFFFFFFFFFFFF46",
    "RSI": "0xFFFFFFFFFFFFFF46"
  },
  "MemoryRegions": {
    "0x10000000": "0x2000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; XLAT reads from RBX + AL. With the address size prefix, that is EBX + AL, truncated to 32 bits.
rdfsbase r14
mov eax, 0x10000000
mov byte [rax + 0x20], 0x44
mov byte [rax + 0x1020], 0x46
mov eax, 0x10001000
wrfsbase rax

jmp .test
.test:

mov rbx, 0x10000010
mov rax, 0xFFFFFFFFFFFFFF10
xlatb
mov rdx, rax
mov rbx, 0x1234567810000010
mov rax, 0xFFFFFFFFFFFFFF10
a32 xlatb
mov rcx, rax

mov rbx, 0x1234567800000010
mov rax, 0xFFFFFFFFFFFFFF10
a32 fs xlatb
mov rsi, rax
; 0xffffffa0 + 0x80 is 0x20
mov rbx, 0xffffffa0
mov rax, 0xFFFFFFFFFFFFFF80
a32 fs xlatb

mov rbx, rdx
mov rdx, rax
wrfsbase r14
hlt
