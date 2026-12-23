%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0x0",
    "RCX": "0xFFFFFFFFFFFFFFFF"
  },
  "MemoryRegions": {
    "0x10000000": "0x2000"
  },
  "HostFeatures": ["CLZERO", "FSGSBASE"]
}
%endif

; CLZERO clears the cache line at DS:RAX. With the address size prefix, that is EAX, and a segment prefix replaces DS.
rdfsbase r14
mov eax, 0x10001000
wrfsbase rax
mov ebx, 0x10000000
mov qword [rbx + 0x40], -1
mov qword [rbx + 0x80], -1
mov qword [rbx + 0x1080], -1

jmp .test
.test:

mov rax, 0x1234567810000040
a32 clzero
mov eax, 0x80
fs clzero

mov rcx, [rbx + 0x80]
mov rax, [rbx + 0x1080]
mov rbx, [rbx + 0x40]
wrfsbase r14
hlt
