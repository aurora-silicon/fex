%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000044434241",
    "RBX": "0x4847464544434241",
    "RCX": "0x0000000044434241",
    "RDX": "0x4847464544434241",
    "RSI": "0x0000000011223344",
    "RDI": "0x0000000000000042",
    "R8":  "0x0000000000000051",
    "R9":  "0x0000000000000061",
    "R10": "0x00000000FFFFF000",
    "R11": "0xFFFFFFFFFFFFF000",
    "R12": "0x00000000FFFFF000",
    "R14": "0x0000000000000071"
  },
  "MemoryRegions": {
    "0x10000000": "0x3000",
    "0x110000000": "0x1000"
  },
  "HostFeatures": ["FSGSBASE"]
}
%endif

; ModRM.mod = 0 and ModRM.rm = 101 is relative to the end of the instruction. The CPU doesn't look at REX.B for that.
; With the address size prefix, the sum is truncated to 32 bits, and a segment base is added after that.
rdfsbase r15
mov r13, 0x1000
mov eax, 0x10000000
mov dword [rax], 0x51
mov eax, 0x10001000
mov dword [rax], 0x71
mov rax, 0x110000000
mov dword [rax], 0x61
mov eax, 0x10001000
wrfsbase rax

jmp .test
.test:

; mov eax, [rel .data] with REX.B
db 0x41, 0x8b, 0x05
dd .data - ($ + 4)
; mov rbx, [rel .data] with REX.B
db 0x49, 0x8b, 0x1d
dd .data - ($ + 4)
; mov ecx, [rel .data] with an address size prefix and REX.B
db 0x67, 0x41, 0x8b, 0x0d
dd .data - ($ + 4)
; mov rdx, [rel .data] with an address size prefix
db 0x67, 0x48, 0x8b, 0x15
dd .data - ($ + 4)

; The immediate is a part of the instruction
; mov dword [rel .data2], 0x11223344 with REX.B
db 0x41, 0xc7, 0x05
dd .data2 - ($ + 8), 0x11223344
mov esi, [rel .data2]
; add byte [rel .data3], 2 with REX.B
db 0x41, 0x80, 0x05
dd .data3 - ($ + 5)
db 2
movzx edi, byte [rel .data3]

; An address below 0: Truncated to 32 bits, or not
; mov r8d, fs:[-0x1000]
db 0x64, 0x44, 0x8b, 0x05
dd -0x1000 - 0x10000 - (($ + 4) - $$)
; mov r9d, fs:[0xfffff000]
db 0x64, 0x67, 0x44, 0x8b, 0x0d
dd -0x1000 - 0x10000 - (($ + 4) - $$)
; mov r14d, fs:[0]
db 0x64, 0x67, 0x44, 0x8b, 0x35
dd -0x10000 - (($ + 4) - $$)
; lea r10, [rip - x] with an address size prefix
db 0x67, 0x4c, 0x8d, 0x15
dd -0x1000 - 0x10000 - (($ + 4) - $$)
; lea r11, [rip - x]
db 0x4c, 0x8d, 0x1d
dd -0x1000 - 0x10000 - (($ + 4) - $$)
; lea r12d, [rip - x]
db 0x44, 0x8d, 0x25
dd -0x1000 - 0x10000 - (($ + 4) - $$)

wrfsbase r15
hlt

align 16
.data:
dq 0x4847464544434241
.data2:
dq 0
.data3:
dq 0x40
