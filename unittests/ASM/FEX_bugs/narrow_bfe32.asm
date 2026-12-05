%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify Narrow32BitBfe in DeadFlagCalculationEliminination:
; - 32-bit LEA (scaled index, wrap-around, non-zero upper 32 bits in inputs)
; - Address-size-override 32-bit LEA into 64-bit and 16-bit destinations
; - 32-bit address-override memory loads ([ecx +/- disp])
; - 256-bit vpmovmskb (Orlshl narrowed to 32-bit with bit 31 set, zero-extended)
; - Multi-use preservation when a 64-bit producer also has a 64-bit consumer

section .data
align 32
all_ff: times 32 db 0xff
mem_buf: times 64 dq 0x1122334455667788

section .text
xor r15d, r15d

; Case 0: lea eax, [rbx + rcx*1] with garbage upper 32 bits + 32-bit wrap
mov rbx, 0xdeadbeef80000005
mov rcx, 0xcafebabe80000007
lea eax, [rbx + rcx]
mov rdx, 0x000000000000000c
cmp rax, rdx
je .c1
or r15d, (1 << 0)

.c1:
; Case 1: lea eax, [rbx + rcx*4] with wrap + upper-32 zeroing
mov rbx, 0x12345678f0000001
mov rcx, 0x8765432108000003
lea eax, [rbx + rcx*4]
; low32 = (0xf0000001 + 4 * 0x08000003) & 0xffffffff = 0x1000000d
mov rdx, 0x000000001000000d
cmp rax, rdx
je .c2
or r15d, (1 << 1)

.c2:
; Case 2: lea eax, [rbx + rcx*8 - 16] (AddShift + Sub + Bfe32)
mov rbx, 0xaaaa000000000010
mov rcx, 0xbbbb000020000002
lea eax, [rbx + rcx*8 - 16]
; low32 = (0x10 + 8 * 0x20000002 - 16) & 0xffffffff = 0x00000010
mov rdx, 0x0000000000000010
cmp rax, rdx
je .c3
or r15d, (1 << 2)

.c3:
; Case 3: lea rax, [ebx + ecx*4] (addr32 into 64-bit dest must zero upper 32)
mov rbx, 0xffffffff80000002
mov rcx, 0xffffffff20000001
lea rax, [ebx + ecx*4]
; low32 = (0x80000002 + 4 * 0x20000001) & 0xffffffff = 0x00000006
mov rdx, 0x0000000000000006
cmp rax, rdx
je .c4
or r15d, (1 << 3)

.c4:
; Case 4: lea ax, [ebx + ecx*2] must preserve upper 48 bits of rax
mov rax, 0x1122334455660000
mov rbx, 0xffffffff0000fff0
mov rcx, 0xffffffff00000010
lea ax, [ebx + ecx*2]
; low16 = (0xfff0 + 0x20) & 0xffff = 0x0010
mov rdx, 0x1122334455660010
cmp rax, rdx
je .c5
or r15d, (1 << 4)

.c5:
; Case 5: vpmovmskb rax, ymm0 with all-1s (bit 31 set -> 0x00000000ffffffff, NOT sign-extended)
vmovdqa ymm0, [rel all_ff]
vpmovmskb rax, ymm0
mov rdx, 0x00000000ffffffff
cmp rax, rdx
je .c6
or r15d, (1 << 5)

.c6:
; Case 6: Multi-use 64-bit value also truncated to 32-bit must preserve full 64-bit result
mov rbx, 0x0000000180000001
mov rcx, 0x0000000280000002
add rbx, rcx
; rbx = 0x0000000400000003
mov eax, ebx
; eax = 0x0000000000000003, rbx must remain 0x0000000400000003
mov rdx, 0x0000000000000003
cmp rax, rdx
jne .c6_fail
mov rdx, 0x0000000400000003
cmp rbx, rdx
je .c7
.c6_fail:
or r15d, (1 << 6)

.c7:
; Case 7: 32-bit address-override load [ecx + 0x100] with non-zero upper 32 bits in rcx
lea r8, [rel mem_buf]
mov rcx, r8
sub rcx, 0x100
; Note: only test when mem_buf fits in 32-bit address space (FEX TestHarness loads below 4 GiB)
mov r9, r8
shr r9, 32
test r9, r9
jnz .done
mov rax, 0xdeadbeef00000000
or rcx, rax
mov rdx, [ecx + 0x100]
mov rsi, 0x1122334455667788
cmp rdx, rsi
je .done
or r15d, (1 << 7)

.done:
mov rax, r15
hlt
