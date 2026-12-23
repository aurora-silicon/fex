%ifdef CONFIG
{
  "RegData": {
    "RBX": "0x44",
    "RCX": "0x0",
    "RDX": "0x46",
    "RDI": "0x47",
    "RBP": "0x46",
    "RSI": "0x20",
    "R8":  "0x48",
    "R9":  "0x18"
  },
  "MemoryRegions": {
    "0x10000000": "0x3000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; LODS reads from DS:RSI, and a segment prefix replaces DS. FEX ignored the prefix.
rdfsbase r14
rdgsbase r15
mov eax, 0x10000000
mov dword [rax + 0x10], 0x44
mov dword [rax + 0x1010], 0x46
mov dword [rax + 0x1018], 0x48
mov dword [rax + 0x2010], 0x47
mov ebp, 0x10001000
wrfsbase rbp
mov ebp, 0x10002000
wrgsbase rbp
cld

jmp .test
.test:

mov esi, 0x10000010
lodsd
mov rbx, rax
mov esi, 0x10
fs lodsd
mov rdx, rax
mov esi, 0x10
gs lodsq
mov rdi, rax
; With the address size prefix, RSI is truncated before the segment base is added.
mov rsi, 0x1234567800000010
a32 fs lodsd
mov rbp, rax

; Repeated
mov esi, 0x10
mov ecx, 2
fs rep lodsq
mov r8, rax
mov r10, rsi

; Backwards
mov esi, 0x20
std
fs lodsq
mov r9, rsi
cld
mov rsi, r10

wrfsbase r14
wrgsbase r15
hlt
