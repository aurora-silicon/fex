%ifdef CONFIG
{
  "RegData": {
    "R8":  "0x0000000000000001",
    "R9":  "0x0000000000000003",
    "R10": "0x0000000000000002",
    "R11": "0x0000000000000001",
    "R12": "0x0000000000000033",
    "R13": "0x11223344556677ba",
    "R14": "0x1122334455662ad6",
    "R15": "0x000000000000691d"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Verify ForeachDirection (constant-DF folding and runtime tbnz fallthrough),
; branchless 16-bit SHLD/SHRD (variable CL and immediate), and 8/16-bit RCR
; direct CF extraction across boundary shift counts.

mov rsp, 0x100000f00

; Populate buffers A (0x100000000) and B (0x100000040)
mov rdi, 0x100000000
mov byte [rdi + 0], 0x11
mov byte [rdi + 1], 0x22
mov byte [rdi + 2], 0x33
mov byte [rdi + 3], 0x44
mov byte [rdi + 4], 0x55

mov rdi, 0x100000040
mov byte [rdi + 0], 0x11
mov byte [rdi + 1], 0x22
mov byte [rdi + 2], 0x33
mov byte [rdi + 3], 0x99
mov byte [rdi + 4], 0x55

; 1a. Constant-DF forward repz cmpsb (mismatches at index 3 -> rcx=1, ZF=0, CF=1)
cld
mov rsi, 0x100000000
mov rdi, 0x100000040
mov rcx, 5
repz cmpsb
jz .fail
jnc .fail
mov r8, rcx

; 1b. Constant-DF backward repz cmpsb (mismatches at index 3 -> rcx=3, ZF=0, CF=1)
std
mov rsi, 0x100000004
mov rdi, 0x100000044
mov rcx, 5
repz cmpsb
jz .fail
jnc .fail
mov r9, rcx

; 2a. Constant-DF forward repnz scasb (finds 0x33 at index 2 -> rcx=2, ZF=1)
cld
mov rdi, 0x100000000
mov rcx, 5
mov al, 0x33
repnz scasb
jnz .fail
mov r10, rcx

; 2b. Constant-DF backward repnz scasb (finds 0x22 at index 1 -> rcx=1, ZF=1)
std
mov rdi, 0x100000004
mov rcx, 5
mov al, 0x22
repnz scasb
jnz .fail
mov r11, rcx

; 2c. Constant-DF backward rep lodsb (loads 0x55, 0x44, 0x33 -> al=0x33, rcx=0)
std
mov rsi, 0x100000004
mov rcx, 3
xor eax, eax
rep lodsb
test rcx, rcx
jnz .fail
movzx r12, al

; 3. Runtime (cross-block, non-constant) DF for both DF=0 and DF=1
cld
mov rsi, 0x100000000
mov rdi, 0x100000040
mov rcx, 5
call .runtime_cmpsb
jz .fail
jnc .fail
cmp rcx, 1
jne .fail

std
mov rsi, 0x100000004
mov rdi, 0x100000044
mov rcx, 5
call .runtime_cmpsb
jz .fail
jnc .fail
cmp rcx, 3
jne .fail
cld

; 4a. 16-bit shld ax, bx, cl with cl=0 and cl=32 (no-op, preserves upper bits & CF)
mov rax, 0x1122334455661235
mov rbx, 0x000000000000abcd
mov rcx, 0
stc
shld ax, bx, cl
jnc .fail
mov rdx, 0x1122334455661235
cmp rax, rdx
jne .fail

mov rcx, 32
clc
shld ax, bx, cl
jc .fail
cmp rax, rdx
jne .fail

; 4b. 16-bit shld ax, bx, cl with cl=1 (checks result, CF=1, OF=1)
mov rax, 0x1122334455668001
mov rbx, 0x000000000000abcd
mov rcx, 1
clc
shld ax, bx, cl
jnc .fail
jno .fail
mov rdx, 0x1122334455660003
cmp rax, rdx
jne .fail

; 4c. 16-bit shld ax, bx, cl with cl=15 and cl=16
mov rax, 0x0000000000001235
mov rbx, 0x000000000000abcd
mov rcx, 15
shld ax, bx, cl
jc .fail
cmp ax, 0xd5e6
jne .fail

mov rax, 0x0000000000000001
mov rbx, 0x000000000000bee8
mov rcx, 16
clc
shld ax, bx, cl
jnc .fail
cmp ax, 0xbee8
jne .fail

; 4d. 16-bit shld ax, bx, imm (imm=7)
mov rax, 0x0000000000001235
mov rbx, 0x000000000000abcd
clc
shld ax, bx, 7
jnc .fail
cmp ax, 0x1ad5
jne .fail

; 4e. 16-bit shrd ax, bx, cl with cl=0, cl=1, cl=7, cl=16
mov rax, 0x1122334455668eeb
mov rbx, 0x0000000000001234
mov rcx, 0
stc
shrd ax, bx, cl
jnc .fail
mov rdx, 0x1122334455668eeb
cmp rax, rdx
jne .fail

mov rax, 0x0000000000008001
mov rbx, 0x0000000000000000
mov rcx, 1
clc
shrd ax, bx, cl
jnc .fail
jno .fail
cmp ax, 0x4000
jne .fail

mov rax, 0x0000000000008eeb
mov rbx, 0x0000000000001234
mov rcx, 7
clc
shrd ax, bx, cl
jnc .fail
movzx r15, ax

mov rax, 0x0000000000008eeb
mov rbx, 0x0000000000000001
mov rcx, 16
clc
shrd ax, bx, cl
jnc .fail
cmp ax, 0x0001
jne .fail

; 5a. 8-bit rcr al, cl (cl=1 and cl=31)
mov rax, 0x11223344556677a5
mov rcx, 1
stc
rcr al, cl
jnc .fail
jo .fail
mov rdx, 0x11223344556677d2
cmp rax, rdx
jne .fail

mov rax, 0x11223344556677a5
mov rcx, 31
stc
rcr al, cl
jc .fail
mov r13, rax

; 5b. 16-bit rcr ax, cl (cl=31)
mov rax, 0x112233445566a55a
mov rcx, 31
stc
rcr ax, cl
jnc .fail
mov r14, rax

hlt

.runtime_cmpsb:
repz cmpsb
ret

.fail:
ud2
