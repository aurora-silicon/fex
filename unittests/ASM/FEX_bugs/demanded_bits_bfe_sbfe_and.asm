%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x1122334455667797",
    "RBX": "0xaa00bb00cc00ddf0",
    "RCX": "0x112233445566956b",
    "RDX": "0x00000000fffffffe",
    "RSI": "0x0000000080000006",
    "RDI": "0x000000000000d5e6",
    "R8":  "0x0000000000000015",
    "R9":  "0x00000000000000fe",
    "R10": "0x0000000000000077",
    "R11": "0x0000000000000044",
    "R12": "0x0000000000000001",
    "R13": "0x0000000000000040"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Verify demanded-bits Bfe/Sbfe/And/Bfxil/Ror/Extr/StorePF/StoreAF/CondJump
; elimination preserves exact x86-64 values and flags.

mov rsp, 0x100000f00
mov r14, 0x100000000

; 1. rcl al, 2 (CF=1, al=0xa5 -> al=0x97, CF=0, upper 56 bits preserved)
mov rax, 0x11223344556677a5
stc
rcl al, 2
setc r12b
movzx r12, r12b
xor r12, 1

; 2. rcl ax, 2 (CF=1, ax=0xa55a -> ax=0x956b, CF=0, upper 48 bits preserved)
mov rcx, 0x112233445566a55a
stc
rcl cx, 2
jc .fail

; 3. xadd al, bl (al=0xf0, bl=0x25 -> al=0x15, bl=0xf0, CF=1, upper bits preserved)
push rax
mov rax, 0x11223344556677f0
mov rbx, 0xaa00bb00cc00dd25
xadd al, bl
jnc .fail
movzx r8, al
pop rax

; 4. sbb al, 1 (al=0x00, CF=1 -> al=0xfe, CF=1)
push rax
mov rax, 0x123456789abcdef0
mov al, 0
stc
sbb al, 1
jnc .fail
movzx r9, al
pop rax

; 5. shld ax, bx, 15 (ax=0x1235, bx=0xabcd -> ax=0xd5e6, CF=0)
push rax
push rbx
mov rax, 0x0000000000001235
mov rbx, 0x000000000000abcd
shld ax, bx, 15
jc .fail
movzx rdi, ax
pop rbx
pop rax

; 6. imul ebx (eax=0x80000002, ebx=3 -> edx=0xfffffffe, eax=0x80000006)
push rax
push rbx
mov eax, 0x80000002
mov ebx, 3
imul ebx
mov esi, eax
pop rbx
pop rax

; 7. cmpxchg [r14], bl (match -> store new byte; mismatch -> load old byte into al)
mov byte [r14], 0x77
push rax
push rbx
mov al, 0x77
mov bl, 0x44
cmpxchg [r14], bl
jnz .fail
movzx r10, al
mov al, 0x11
mov bl, 0x99
cmpxchg [r14], bl
jz .fail
movzx r11, al
pop rbx
pop rax

; 8. movsx + narrow shift count + constant-mask AND before shift (count masked in HW)
push rcx
mov r13, 1
mov rcx, 0xffffffffffffff86
movsx ecx, cl
and ecx, 0x3f
shl r13, cl
pop rcx

; 9. inc al / inc ax coalescing check (verify flags & upper bits preserved)
push rax
mov rax, 0xdeadbeef123456fe
inc al
inc al
mov r15, 0xdeadbeef12345600
cmp rax, r15
jne .fail
inc ax
mov r15, 0xdeadbeef12345601
cmp rax, r15
jne .fail
pop rax

hlt

.fail:
mov r12, 0xdead
hlt
