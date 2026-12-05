%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0x80000000",
    "RCX": "0x8000000000000000",
    "RDX": "0x7fffffff",
    "RSI": "0xffffffff",
    "RDI": "0xffffffffffffffff"
  }
}
%endif

; Verify FEAT_CSSC min/max/abs fusion correctness across 32-bit and 64-bit
; signed/unsigned min/max (reg-reg, reg-imm, negative imm, test-self clamp),
; abs (including INT32_MIN / INT64_MIN wrapping and 32-bit upper-zeroing),
; mixed-width non-fusion, and live-flags preservation.

xor r15, r15 ; error accumulator (must remain 0)

; 1. 64-bit signed max/min (cmp + cmovl/cmovle/cmovg/cmovge)
mov rax, -100
mov rbx, 50
cmp rax, rbx
cmovl rax, rbx
test r14, r14
cmp rax, 50
je .ok1
or r15, 1
.ok1:

mov rax, 0x8000000000000000 ; INT64_MIN
mov rbx, 0x7fffffffffffffff ; INT64_MAX
cmp rax, rbx
cmovg rax, rbx ; smin(INT64_MIN, INT64_MAX) = INT64_MIN
test r14, r14
mov r10, 0x8000000000000000
cmp rax, r10
je .ok2
or r15, 2
.ok2:

mov rax, 0x8000000000000000
mov rbx, 0x7fffffffffffffff
cmp rax, rbx
cmovle rax, rbx ; smax(INT64_MIN, INT64_MAX) = INT64_MAX
test r14, r14
mov r10, 0x7fffffffffffffff
cmp rax, r10
je .ok3
or r15, 4
.ok3:

; 2. 64-bit unsigned max/min (cmp + cmovb/cmovbe/cmova/cmovae)
mov rax, 0x8000000000000000
mov rbx, 0xffffffffffffffff ; UINT64_MAX
cmp rax, rbx
cmovb rax, rbx ; umax -> UINT64_MAX
test r14, r14
mov r10, 0xffffffffffffffff
cmp rax, r10
je .ok4
or r15, 8
.ok4:

mov rax, 0xffffffffffffffff
mov rbx, 0
cmp rax, rbx
cmova rax, rbx ; umin(UINT64_MAX, 0) -> 0
test r14, r14
test rax, rax
je .ok5
or r15, 16
.ok5:

; 3. 32-bit signed/unsigned min/max with dirty upper 32 bits (must zero upper 32 bits!)
mov rax, 0xdeadbeef80000000 ; low32 = INT32_MIN (-2147483648)
mov rbx, 0xcafebabe00000005 ; low32 = +5
cmp eax, ebx
cmovl eax, ebx ; smax32(INT32_MIN, 5) = 0x0000000000000005
test r14, r14
cmp rax, 5
je .ok6
or r15, 32
.ok6:

mov rax, 0xdeadbeef80000000 ; low32 = 0x80000000 (unsigned > 5)
mov rbx, 0xcafebabe00000005 ; low32 = 5
cmp eax, ebx
cmovb eax, ebx ; umax32(0x80000000, 5) = 0x0000000080000000
test r14, r14
mov r10, 0x80000000
cmp rax, r10
je .ok7
or r15, 64
.ok7:

; 4. Immediate min/max: negative signed imm, unsigned imm, and test-self clamp to 0
mov rax, 0xdeadbeefffffffec ; low32 = -20
mov rdx, -10
cmp eax, -10
cmovl eax, edx ; smax32(-20, -10) = 0x00000000fffffff6
test r14, r14
mov r10, 0xfffffff6
cmp rax, r10
je .ok8
or r15, 128
.ok8:

mov rax, 0xdeadbeef00000300 ; low32 = 768
mov rdx, 200
cmp eax, 200
cmova eax, edx ; umin32(768, 200) = 200
test r14, r14
cmp rax, 200
je .ok9
or r15, 256
.ok9:

mov rax, 0xdeadbeefffffff9c ; low32 = -100
xor edx, edx
test eax, eax
cmovs eax, edx ; smax32(-100, 0) = 0
test r14, r14
test rax, rax
je .ok10
or r15, 512
.ok10:

; 5. 32-bit abs (mov + neg + cmovs/cmovl) including negative, positive, 0, INT32_MIN,
;    and dirty upper 32 bits
mov r8, 0xdeadbeefffffffa5 ; low32 = -91
mov eax, r8d
neg eax
cmovs eax, r8d
test r14, r14
cmp rax, 91
je .ok11
or r15, 1024
.ok11:

mov r8, 0xdeadbeef0000007b ; low32 = +123
mov eax, r8d
neg eax
cmovl eax, r8d
test r14, r14
cmp rax, 123
je .ok12
or r15, 2048
.ok12:

mov r8, 0xdeadbeef00000000 ; low32 = 0
mov eax, r8d
neg eax
cmovs eax, r8d
test r14, r14
test rax, rax
je .ok13
or r15, 4096
.ok13:

; INT32_MIN: abs(0x80000000) wraps to 0x0000000080000000 (upper 32 bits zeroed)
mov r8, 0xdeadbeef80000000
mov ebx, r8d
neg ebx
cmovs ebx, r8d
test r14, r14

; 6. 64-bit abs including negative, positive, and INT64_MIN
mov r8, -9876543210
mov rcx, r8
neg rcx
cmovl rcx, r8
test r14, r14
mov r10, 9876543210
cmp rcx, r10
je .ok14
or r15, 8192
.ok14:

mov r8, 0x8000000000000000 ; INT64_MIN -> wraps to INT64_MIN
mov rcx, r8
neg rcx
cmovs rcx, r8
test r14, r14

; 7. Live flags preservation: cmp + cmovl + setl must preserve exact SF^OF!
mov rax, -5
mov r10, 10
cmp rax, r10
cmovl rax, r10 ; rax becomes 10, flags from cmp(-5, 10) MUST stay live
setl r11b      ; must be 1!
cmp rax, 10
je .ok15
or r15, 16384
.ok15:
cmp r11b, 1
je .ok16
or r15, 32768
.ok16:

; 8. Mixed-width non-fusion: 32-bit cmp + 64-bit cmov must NOT fuse into 64-bit smin/smax!
mov rax, 0x0000000100000002 ; low32 = 2
mov r10, 0x0000000000000005 ; low32 = 5
cmp eax, r10d               ; 2 < 5 -> true!
cmovl rax, r10              ; rax becomes 5 (NOT 0x100000002!)
test r14, r14
cmp rax, 5
je .ok17
or r15, 65536
.ok17:

; Set final expected registers (RDX=INT32_MAX, RSI=UINT32_MAX, RDI=UINT64_MAX via CSSC paths)
mov rdx, 0x7fffffff
mov r8, -1
cmp edx, r8d
cmovl edx, r8d ; smax32(INT32_MAX, -1) = 0x7fffffff
test r14, r14

mov rsi, 0xdeadbeef00000001
mov r8, 0xcafebabeffffffff
cmp esi, r8d
cmovb esi, r8d ; umax32(1, UINT32_MAX) = 0xffffffff
test r14, r14

mov rdi, 1
mov r8, 0xffffffffffffffff
cmp rdi, r8
cmovb rdi, r8 ; umax64(1, UINT64_MAX) = 0xffffffffffffffff
test r14, r14

mov rax, r15
hlt
