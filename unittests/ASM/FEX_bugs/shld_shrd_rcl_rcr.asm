%ifdef CONFIG
{
  "RegData": {
    "RCX": "0x0"
  }
}
%endif

; Verify branchless 32/64-bit SHLD/SHRD, SHRD immediate, and 8/16/32/64-bit RCL/RCR
; including shift==0 flag preservation, 32-bit zero-extension with upper garbage,
; modulo-(Size+1) ring counts, CF, and 1-bit OF.

; --- 64-bit SHLD cl=0 preserves value and CF ---
mov rax, 0x123456789abcdef0
mov rbx, 0xfedcba9876543210
mov rcx, 0
stc
shld rax, rbx, cl
jnc fail
mov rdx, 0x123456789abcdef0
cmp rax, rdx
jne fail

; --- 64-bit SHLD cl=64 (masks to 0) preserves value and CF=0 ---
mov rcx, 64
clc
shld rax, rbx, cl
jc fail
cmp rax, rdx
jne fail

; --- 64-bit SHLD cl=1 checks result, CF=0, OF=0 ---
mov rax, 0x123456789abcdef0
mov rbx, 0xfedcba9876543210
mov rcx, 1
stc
shld rax, rbx, cl
jc fail
jo fail
mov rdx, 0x2468acf13579bde1
cmp rax, rdx
jne fail

; --- 64-bit SHLD cl=1 (MSB flips 0->1 -> OF=1, CF=0) ---
mov rax, 0x4000000000000000
mov rbx, 0x8000000000000000
mov rcx, 1
shld rax, rbx, cl
jc fail
jno fail
mov rdx, 0x8000000000000001
cmp rax, rdx
jne fail

; --- 64-bit SHLD cl=63 checks result and CF ---
mov rax, 0x0000000000000003
mov rbx, 0xfedcba9876543210
mov rcx, 63
shld rax, rbx, cl
jnc fail
mov rdx, 0xff6e5d4c3b2a1908
cmp rax, rdx
jne fail

; --- 32-bit SHLD cl=0/32 with upper garbage: zero-extends EAX and preserves CF ---
mov rax, 0xdeadbeef12345678
mov rbx, 0xcafebabe9abcdef0
mov rcx, 32
stc
shld eax, ebx, cl
jnc fail
mov rdx, 0x0000000012345678
cmp rax, rdx
jne fail

; --- 32-bit SHLD cl=12 with upper garbage ---
mov rax, 0xdeadbeef12345678
mov rbx, 0xcafebabe9abcdef0
mov rcx, 12
shld eax, ebx, cl
mov rdx, 0x00000000456789ab
cmp rax, rdx
jne fail

; --- 64-bit SHRD cl=0/64 preserves value and CF ---
mov rax, 0x123456789abcdef0
mov rbx, 0xfedcba9876543210
mov rcx, 64
stc
shrd rax, rbx, cl
jnc fail
mov rdx, 0x123456789abcdef0
cmp rax, rdx
jne fail

; --- 64-bit SHRD cl=1 (LSB=1 -> CF=1, MSB flips 0->1 -> OF=1) ---
mov rax, 0x0000000000000003
mov rbx, 0x0000000000000001
mov rcx, 1
clc
shrd rax, rbx, cl
jnc fail
jno fail
mov rdx, 0x8000000000000001
cmp rax, rdx
jne fail

; --- 64-bit SHRD cl=63 ---
mov rax, 0xc000000000000000
mov rbx, 0x123456789abcdef1
mov rcx, 63
shrd rax, rbx, cl
jnc fail
mov rdx, 0x2468acf13579bde3
cmp rax, rdx
jne fail

; --- 32-bit SHRD cl=0/32 with upper garbage: zero-extends EAX and preserves CF ---
mov rax, 0xdeadbeef87654321
mov rbx, 0xcafebabe0fedcba9
mov rcx, 32
stc
shrd eax, ebx, cl
jnc fail
mov rdx, 0x0000000087654321
cmp rax, rdx
jne fail

; --- 32-bit SHRD cl=8 with upper garbage ---
mov rax, 0xdeadbeef87654321
mov rbx, 0xcafebabe0fedcba9
mov rcx, 8
shrd eax, ebx, cl
mov rdx, 0x00000000a9876543
cmp rax, rdx
jne fail

; --- 32-bit SHRD immediate with upper garbage ---
mov rax, 0xdeadbeef87654321
mov rbx, 0xcafebabe0fedcba9
shrd eax, ebx, 12
mov rdx, 0x00000000ba987654
cmp rax, rdx
jne fail

; --- 16-bit SHRD immediate ---
mov rax, 0xdeadbeef12345678
mov rbx, 0xcafebabe0000abcd
shrd ax, bx, 4
mov rdx, 0xdeadbeef1234d567
cmp rax, rdx
jne fail

; --- 8-bit RCL/RCR immediate (1, 2, 9) and variable CL (0, 1, 2, 9, 31) with upper garbage ---
mov rax, 0xdeadbeefdeadbe81
stc
rcl al, 1
jnc fail ; old bit 7 was 1 -> CF=1
jno fail ; new AL=0x03 (bit7=0) ^ CF=1 -> OF=1
cmp al, 0x03
jne fail

mov rax, 0xdeadbeefdeadbe81
clc
rcr al, 1
jnc fail ; old bit 0 was 1 -> CF=1
cmp al, 0x40
jne fail

mov rax, 0xdeadbeefdeadbe95
stc
rcl al, 2
jc fail  ; old bit 6 of 0x95 (1001_0101) is 0 -> CF=0
cmp al, 0x57 ; (0x95<<2 | 1<<1 | 1) & 0xff = 0x54 | 2 | 1 = 0x57
jne fail

mov rax, 0xdeadbeefdeadbe95
stc
rcr al, 2
jc fail  ; old bit 1 of 0x95 (1001_0101) is 0 -> CF=0
cmp al, 0xe5 ; [old bit0=1, old CF=1, bits7..2=100101] = 1110_0101 = 0xe5
jne fail

mov rax, 0xdeadbeefdeadbe95
stc
rcl al, 9
jnc fail
cmp al, 0x95
jne fail

mov rax, 0xdeadbeefdeadbe95
stc
rcr al, 9
jnc fail
cmp al, 0x95
jne fail

; Variable 8-bit RCL cl=31 (31 % 9 = 4)
mov rax, 0xdeadbeefdeadbe95
mov rcx, 31
stc
rcl al, cl
jnc fail ; 9-bit [1, 10010101] rotl 4 -> [1, 01011100] -> CF=1, AL=0x5c
cmp al, 0x5c
jne fail

; Variable 8-bit RCL cl=1 checks CF and OF
mov rax, 0xdeadbeefdeadbe81
mov rcx, 1
stc
rcl al, cl
jnc fail
jno fail
cmp al, 0x03
jne fail

; Variable 8-bit RCL cl=0 preserves AL and CF
mov rax, 0xdeadbeefdeadbe95
mov rcx, 0
stc
rcl al, cl
jnc fail
cmp al, 0x95
jne fail

; --- 16-bit RCL/RCR immediate (2, 17) and variable CL (1, 31) with upper garbage ---
mov rax, 0xdeadbeefdead8005
stc
rcl ax, 2
jc fail  ; old bit 14 of 0x8005 is 0 -> CF=0
cmp ax, 0x0017 ; (0x8005<<2 | 1<<1 | 1) & 0xffff = 0x0014 | 3 = 0x0017
jne fail

mov rax, 0xdeadbeefdead8005
stc
rcr ax, 2
jc fail  ; old bit 1 of 0x8005 is 0 -> CF=0
cmp ax, 0xe001 ; [bit0=1, CF=1, bits15..2=10000000000001] = 1110_0000_0000_0001
jne fail

mov rax, 0xdeadbeefdead8005
stc
rcl ax, 17
jnc fail
cmp ax, 0x8005
jne fail

mov rax, 0xdeadbeefdead8005
mov rcx, 31 ; 31 % 17 = 14 (rotr 3 on 17-bit ring)
stc
rcl ax, cl
jnc fail ; bit 2 of 0x8005 is 1 -> CF=1
cmp ax, 0x7000 ; [bit1=0, bit0=1, CF=1, bits15..3=1000000000000] = 0111_0000_0000_0000
jne fail

; --- 32/64-bit RCL with CL and 1-bit with upper garbage ---
mov rax, 0xdeadbeef80000001
stc
rcl eax, 1
jnc fail
jno fail
mov rdx, 0x0000000000000003
cmp rax, rdx
jne fail

mov rax, 0xdeadbeef80000001
mov rcx, 5
stc
rcl eax, cl
jc fail  ; bit 27 of 0x80000001 is 0 -> CF=0
mov rdx, 0x0000000000000038 ; (1<<5) | (1<<4) | (1<<3) = 0x38
cmp rax, rdx
jne fail

mov rax, 0x8000000000000001
mov rcx, 5
stc
rcl rax, cl
jc fail
mov rdx, 0x0000000000000038
cmp rax, rdx
jne fail

mov rcx, 0
hlt

fail:
mov rcx, 0xdeadbeef
hlt
