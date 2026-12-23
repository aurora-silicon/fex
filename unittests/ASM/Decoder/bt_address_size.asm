%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000001",
    "RBX": "0x0000000000000002",
    "RCX": "0x0000000000000004",
    "RDX": "0x0000000000000008",
    "RSI": "0x0000000000000010"
  },
  "MemoryRegions": {
    "0x10000000": "0x2000",
    "0xFFFF0000": "0x1000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; BT, BTS, BTR and BTC add the bit offset to the address. With the address size prefix, the sum is truncated to 32 bits.
rdfsbase r14
mov r8d, 0x10000000
mov r9d, 0xFFFF0000
mov eax, 0x10001000
wrfsbase rax
mov dword [r9 + 0x10], 0x4

jmp .test
.test:

mov rax, 0x1234567810000100
mov r10, -0x100 * 8
a32 bts qword [eax], r10
; 0x20000 - 0x30000
mov eax, 0x20000
mov r10, -0x30000 * 8 + 1
a32 bts qword [eax], r10
a32 lock btc qword [eax + 8], r10
mov r10, -0x30000 * 8 + 2
a32 btr qword [eax + 0x10], r10
sbb ecx, ecx
and ecx, 4

; 0x100 - 0x100 + 0x20, and a segment base
mov rax, 0x1234567800000120
mov r10, -0x100 * 8 + 3
a32 bts qword [fs:eax], r10
; 0xffffff30 + 0x100
mov eax, 0xffffff30
mov r10, 0x100 * 8 + 4
a32 bts qword [fs:eax], r10

mov eax, [r8]
mov ebx, [r9]
cmp ebx, [r9 + 8]
mov edx, -1
cmove edx, [r8 + 0x1020]
mov esi, [r8 + 0x1030]
or esi, [r9 + 0x10]
wrfsbase r14
hlt
