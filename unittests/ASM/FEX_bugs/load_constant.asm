%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify Arm64Emitter::LoadConstant across all 32-bit and 64-bit materialization
; tiers (movz, shifted movn, orr, movn+movk, orr+movk, movn+2*movk, orr+2*movk,
; and movz+3*movk) against raw memory-loaded reference values on ARM64 execution.

xor r15, r15 ; error bitmask (must stay 0)
lea rbx, [rel ref_table]

; 0: 32-bit shifted movn (FLT_MAX)
mov eax, 0x7f7fffff
cmp rax, qword [rbx + 0*8]
je .ok0
or r15, (1 << 0)
.ok0:

; 1: 32-bit shifted movn (-FLT_MAX)
mov eax, 0xff7fffff
cmp rax, qword [rbx + 1*8]
je .ok1
or r15, (1 << 1)
.ok1:

; 2: 32-bit shifted movn (0x1234ffff)
mov eax, 0x1234ffff
cmp rax, qword [rbx + 2*8]
je .ok2
or r15, (1 << 2)
.ok2:

; 3: 64-bit shifted movn lsl #16
mov rax, 0xffffffff1234ffff
cmp rax, qword [rbx + 3*8]
je .ok3
or r15, (1 << 3)
.ok3:

; 4: 64-bit shifted movn lsl #32
mov rax, 0xffff1234ffffffff
cmp rax, qword [rbx + 4*8]
je .ok4
or r15, (1 << 4)
.ok4:

; 5: 64-bit shifted movn lsl #48 (DBL_MAX)
mov rax, 0x7fefffffffffffff
cmp rax, qword [rbx + 5*8]
je .ok5
or r15, (1 << 5)
.ok5:

; 6: 64-bit shifted movn lsl #48 (-DBL_MAX)
mov rax, 0xffefffffffffffff
cmp rax, qword [rbx + 6*8]
je .ok6
or r15, (1 << 6)
.ok6:

; 7: 64-bit movn + movk split 0xFFFF chunks
mov rax, 0xffff1234ffff5678
cmp rax, qword [rbx + 7*8]
je .ok7
or r15, (1 << 7)
.ok7:

; 8: 64-bit movn + movk low/high 0xFFFF chunks
mov rax, 0x1234ffff5678ffff
cmp rax, qword [rbx + 8*8]
je .ok8
or r15, (1 << 8)
.ok8:

; 9: 64-bit movn + movk mixed zero and two 0xFFFF chunks
mov rax, 0x0000ffffffff1234
cmp rax, qword [rbx + 9*8]
je .ok9
or r15, (1 << 9)
.ok9:

; 10: 64-bit orr + movk contiguous bitmask + 1 chunk
mov rax, 0x7fffffffffff1234
cmp rax, qword [rbx + 10*8]
je .ok10
or r15, (1 << 10)
.ok10:

; 11: 64-bit orr + movk SWAR byte mask + 1 chunk
mov rax, 0x0101010101010100
cmp rax, qword [rbx + 11*8]
je .ok11
or r15, (1 << 11)
.ok11:

; 12: 64-bit orr + movk 3-chunk bitmask + 1 chunk
mov rax, 0x123400007fffffff
cmp rax, qword [rbx + 12*8]
je .ok12
or r15, (1 << 12)
.ok12:

; 13: 64-bit movn + 2*movk single 0xFFFF chunk
mov rax, 0xffff123456789abc
cmp rax, qword [rbx + 13*8]
je .ok13
or r15, (1 << 13)
.ok13:

; 14: 64-bit orr + 2*movk contiguous bitmask + 2 chunks
mov rax, 0x7fffffff12345678
cmp rax, qword [rbx + 14*8]
je .ok14
or r15, (1 << 14)
.ok14:

; 15: 64-bit orr + 2*movk wrapped bitmask + 2 chunks
mov rax, 0xff00123400ff5678
cmp rax, qword [rbx + 15*8]
je .ok15
or r15, (1 << 15)
.ok15:

; 16: 64-bit orr + 2*movk repeated 32-bit SWAR + 2 chunks
mov rax, 0x0101010112345678
cmp rax, qword [rbx + 16*8]
je .ok16
or r15, (1 << 16)
.ok16:

; 17: 64-bit orr + 2*movk repeated 16-bit chunk pair + 2 chunks
mov rax, 0x5555123455559abc
cmp rax, qword [rbx + 17*8]
je .ok17
or r15, (1 << 17)
.ok17:

; 18: 64-bit 4-insn fallback
mov rax, 0x123456789abcdef1
cmp rax, qword [rbx + 18*8]
je .ok18
or r15, (1 << 18)
.ok18:

; 19: boundary values 0 and -1
mov rax, -1
cmp rax, qword [rbx + 19*8]
je .ok19
or r15, (1 << 19)
.ok19:

mov rax, r15
jmp .done

align 8
ref_table:
dq 0x000000007f7fffff ; 0
dq 0x00000000ff7fffff ; 1
dq 0x000000001234ffff ; 2
dq 0xffffffff1234ffff ; 3
dq 0xffff1234ffffffff ; 4
dq 0x7fefffffffffffff ; 5
dq 0xffefffffffffffff ; 6
dq 0xffff1234ffff5678 ; 7
dq 0x1234ffff5678ffff ; 8
dq 0x0000ffffffff1234 ; 9
dq 0x7fffffffffff1234 ; 10
dq 0x0101010101010100 ; 11
dq 0x123400007fffffff ; 12
dq 0xffff123456789abc ; 13
dq 0x7fffffff12345678 ; 14
dq 0xff00123400ff5678 ; 15
dq 0x0101010112345678 ; 16
dq 0x5555123455559abc ; 17
dq 0x123456789abcdef1 ; 18
dq 0xffffffffffffffff ; 19

.done:
hlt
