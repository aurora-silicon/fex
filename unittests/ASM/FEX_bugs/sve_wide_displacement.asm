%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "MemoryRegions": {"0x20000000": "4096"},
  "RegData": {
    "XMM0": ["1", "2", "3", "4"],
    "XMM1": ["5", "6", "7", "8"],
    "XMM2": ["9", "10", "11", "12"],
    "XMM3": ["1", "2", "3", "4"],
    "R8": "5",
    "R9": "4",
    "R10": "0xDEAD",
    "R11": "0xBEEF",
    "R12": "12"
  }
}
%endif

; Give neighbouring vectors distinct data. A load and store using the same
; wrong VL multiplier could otherwise cancel out.
lea rax, [rel .base]
vmovdqu ymm0, [rax + 32]
vmovdqu ymm1, [rax - 32]
vmovdqu ymm2, [rax + 64]
vpcmpeqd ymm4, ymm4, ymm4
vpmaskmovd ymm3, ymm4, [rax + 32]

mov edx, 0x20000400
mov qword [rdx - 64], 0xDEAD
mov qword [rdx + 64], 0xBEEF
vmovdqu [rdx - 32], ymm1
vmovdqu [rdx + 32], ymm0
mov r8, [rdx - 32]
mov r9, [rdx + 56]
mov r10, [rdx - 64]
mov r11, [rdx + 64]

mov ecx, 0x20000800
vpmaskmovq [rcx - 32], ymm4, ymm2
mov r12, [rcx - 8]
hlt

align 32
dq 13, 14, 15, 16
dq 5, 6, 7, 8
.base:
dq 0, 0, 0, 0
dq 1, 2, 3, 4
dq 9, 10, 11, 12
