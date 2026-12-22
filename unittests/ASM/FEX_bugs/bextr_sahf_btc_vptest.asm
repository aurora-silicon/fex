%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000000",
    "RBX": "0x0000000000000000",
    "RCX": "0x0000000000000000"
  },
  "HostFeatures": ["AVX", "BMI1"]
}
%endif

bits 64
default rel

; Verify BEXTR (32/64-bit edge cases), SAHF/LAHF, POPF/PUSHF, memory BTC, and VPTEST (128/256-bit).

xor r12, r12 ; failure bitmask (0 == all passed)

; --- 1. BEXTR 32-bit edge cases ---
mov r8d, 0xA5C3F019

; start=4, len=8 -> (0xA5C3F019 >> 4) & 0xFF = 0x01
mov r9d, 0x0804
bextr eax, r8d, r9d
jc .fail_bextr32_normal
jo .fail_bextr32_normal
setz bl
cmp eax, 0x01
jne .fail_bextr32_normal
test bl, bl
jnz .fail_bextr32_normal
jmp .bextr32_2
.fail_bextr32_normal:
or r12, (1 << 0)

.bextr32_2:
; start=32 (out of range), len=8 -> 0, ZF=1, CF=0, OF=0
mov r9d, 0x0820
bextr eax, r8d, r9d
jnz .fail_bextr32_start_oor
jc .fail_bextr32_start_oor
jo .fail_bextr32_start_oor
test eax, eax
jnz .fail_bextr32_start_oor
jmp .bextr32_3
.fail_bextr32_start_oor:
or r12, (1 << 1)

.bextr32_3:
; start=4, len=0 -> 0, ZF=1
mov r9d, 0x0004
bextr eax, r8d, r9d
jnz .fail_bextr32_len0
test eax, eax
jnz .fail_bextr32_len0
jmp .bextr32_4
.fail_bextr32_len0:
or r12, (1 << 2)

.bextr32_4:
; start=4, len=32 (unmasked), upper garbage in r9d[31:16] -> 0x0A5C3F01
mov r9d, 0xBEEF2004
bextr eax, r8d, r9d
jz .fail_bextr32_len32
cmp eax, 0x0A5C3F01
jne .fail_bextr32_len32
jmp .bextr64_1
.fail_bextr32_len32:
or r12, (1 << 3)

; --- 2. BEXTR 64-bit edge cases ---
.bextr64_1:
mov r8, 0xF123456789ABCDEF

; start=40, len=16 -> (0xF123456789ABCDEF >> 40) & 0xFFFF = 0x2345
mov r9, 0x1028
bextr rax, r8, r9
jz .fail_bextr64_normal
cmp rax, 0x2345
jne .fail_bextr64_normal
jmp .bextr64_2
.fail_bextr64_normal:
or r12, (1 << 4)

.bextr64_2:
; start=64 (out of range), len=16 -> 0, ZF=1
mov r9, 0x1040
bextr rax, r8, r9
jnz .fail_bextr64_start_oor
test rax, rax
jnz .fail_bextr64_start_oor
jmp .bextr64_3
.fail_bextr64_start_oor:
or r12, (1 << 5)

.bextr64_3:
; start=32, len=64 (unmasked), upper garbage in r9[63:16] -> 0x00000000F1234567
mov r9, 0xDEADCAFE00004020
bextr rax, r8, r9
jz .fail_bextr64_len64
mov r10, 0x00000000F1234567
cmp rax, r10
jne .fail_bextr64_len64
jmp .sahf_test
.fail_bextr64_len64:
or r12, (1 << 6)

; --- 3. SAHF / LAHF and POPF (SF/ZF/AF/PF/CF + reserved bits 1/3/5) ---
.sahf_test:
; Set AH = 0xFF (all bits set, including reserved bits 3 & 5 which LAHF must clear)
mov eax, 0xFF00
sahf
; Verify SF=1, ZF=1, CF=1 directly via branches before cmp clobbers flags
jns .fail_sahf_all
jnz .fail_sahf_all
jnc .fail_sahf_all
lahf
; Expected AH: SF(7)|ZF(6)|AF(4)|PF(2)|res1(1)|CF(0) = 0xD7
cmp ah, 0xD7
jne .fail_sahf_all
jmp .sahf_test2
.fail_sahf_all:
or r12, (1 << 7)

.sahf_test2:
; Set AH = 0x80 (SF=1, ZF=0, AF=0, PF=0, CF=0)
mov eax, 0x8000
sahf
jns .fail_sahf_sf
jz .fail_sahf_sf
jc .fail_sahf_sf
lahf
cmp ah, 0x82
jne .fail_sahf_sf
jmp .sahf_test3
.fail_sahf_sf:
or r12, (1 << 8)

.sahf_test3:
; Set AH = 0x41 (SF=0, ZF=1, CF=1)
mov eax, 0x4100
sahf
js .fail_sahf_zf
jnz .fail_sahf_zf
jnc .fail_sahf_zf
lahf
cmp ah, 0x43
jne .fail_sahf_zf
jmp .popf_test
.fail_sahf_zf:
or r12, (1 << 9)

.popf_test:
; Test POPF with SF=1, ZF=0, OF=1, CF=1 (0x0883)
mov rsp, 0xe0000100
pushfq
pop r10
and r10, ~0x08D5
or r10, 0x0883
push r10
popfq
jns .fail_popf
jz .fail_popf
jno .fail_popf
jnc .fail_popf
jmp .btc_test
.fail_popf:
or r12, (1 << 10)

; --- 4. Memory BTC (register & immediate indices, negative offset, CF preserved) ---
.btc_test:
mov r11, 0xe0000200
mov qword [r11], 0x00000000000000A5 ; byte 0 = 0b10100101 (bit 0=1, bit 1=0, bit 7=1)

; btc [r11], rcx (bit 0 = 1 -> CF=1, byte becomes 0xA4)
mov ecx, 0
btc dword [r11], ecx
jnc .fail_btc_mem
cmp byte [r11], 0xA4
jne .fail_btc_mem

; btc [r11], rcx (bit 0 = 0 now -> CF=0, byte becomes 0xA5)
btc dword [r11], ecx
jc .fail_btc_mem
cmp byte [r11], 0xA5
jne .fail_btc_mem

; btc [r11], 7 (imm, bit 7 = 1 -> CF=1, byte becomes 0x25)
btc dword [r11], 7
jnc .fail_btc_mem
cmp byte [r11], 0x25
jne .fail_btc_mem

; btc [r11], 1 (imm, bit 1 = 0 -> CF=0, byte becomes 0x27)
btc dword [r11], 1
jc .fail_btc_mem
cmp byte [r11], 0x27
jne .fail_btc_mem

; Negative bit index: r11+8 with bit index -64 -> byte [r11], bit 0 (=1 -> CF=1, byte becomes 0x26)
lea r10, [r11 + 8]
mov rcx, -64
btc qword [r10], rcx
jnc .fail_btc_mem
cmp byte [r11], 0x26
jne .fail_btc_mem
jmp .vptest_test
.fail_btc_mem:
or r12, (1 << 11)

; --- 5. VPTEST 128-bit and 256-bit (all 4 ZF/CF combinations + SF=OF=PF=AF=0) ---
.vptest_test:
mov r11, 0xe0000300

; Case A: ZF=1, CF=1 (src2 == 0)
vpxor ymm0, ymm0, ymm0
vpxor ymm1, ymm1, ymm1
mov qword [r11], 0xFFFFFFFFFFFFFFFF
vmovq xmm0, [r11]
; vptest xmm0, xmm1: (xmm0 & 0)==0 -> ZF=1, (~xmm0 & 0)==0 -> CF=1
vptest xmm0, xmm1
jnz .fail_vptest_128
jnc .fail_vptest_128
js .fail_vptest_128
jo .fail_vptest_128
jp .fail_vptest_128

; Case B: ZF=1, CF=0 (xmm0 = 0x0F, xmm1 = 0xF0 -> AND=0, ANDN=0xF0)
mov qword [r11], 0x000000000000000F
mov qword [r11 + 8], 0
vmovdqu xmm0, [r11]
mov qword [r11], 0x00000000000000F0
mov qword [r11 + 8], 0
vmovdqu xmm1, [r11]
vptest xmm0, xmm1
jnz .fail_vptest_128
jc .fail_vptest_128
js .fail_vptest_128
jo .fail_vptest_128

; Case C: ZF=0, CF=1 (xmm0 = 0xFF, xmm1 = 0x80000000 -> bit 31 set, AND!=0, ANDN==0)
mov qword [r11], 0xFFFFFFFFFFFFFFFF
mov qword [r11 + 8], 0
vmovdqu xmm0, [r11]
mov rax, 0x0000000080000000
mov [r11], rax
mov qword [r11 + 8], 0
vmovdqu xmm1, [r11]
vptest xmm0, xmm1
jz .fail_vptest_128
jnc .fail_vptest_128
js .fail_vptest_128
jo .fail_vptest_128

; Case D: ZF=0, CF=0 (xmm0 = 0x1, xmm1 = 0x3 -> AND=1, ANDN=2)
mov qword [r11], 1
vmovdqu xmm0, [r11]
mov qword [r11], 3
vmovdqu xmm1, [r11]
vptest xmm0, xmm1
jz .fail_vptest_128
jc .fail_vptest_128
js .fail_vptest_128
jo .fail_vptest_128
jmp .vptest_256
.fail_vptest_128:
or r12, (1 << 12)

.vptest_256:
; 256-bit high-lane-only non-zero tests
; Low 128 bits = 0, High 128 bits: ymm0=0xFF00, ymm1=0x0F00 -> AND!=0 (ZF=0), ANDN==0 (CF=1)
mov qword [r11 + 0], 0
mov qword [r11 + 8], 0
mov qword [r11 + 16], 0x000000000000FF00
mov qword [r11 + 24], 0
vmovdqu ymm0, [r11]
mov qword [r11 + 16], 0x0000000000000F00
vmovdqu ymm1, [r11]
vptest ymm0, ymm1
jz .fail_vptest_256
jnc .fail_vptest_256
js .fail_vptest_256
jo .fail_vptest_256

; Low 128 bits = 0, High 128 bits: ymm0=0x00FF, ymm1=0x0F00 -> AND==0 (ZF=1), ANDN!=0 (CF=0)
mov qword [r11 + 16], 0x00000000000000FF
vmovdqu ymm0, [r11]
mov qword [r11 + 16], 0x0000000000000F00
vmovdqu ymm1, [r11]
vptest ymm0, ymm1
jnz .fail_vptest_256
jc .fail_vptest_256
js .fail_vptest_256
jo .fail_vptest_256

; Mixed low AND non-zero + high ANDN non-zero -> ZF=0, CF=0
mov qword [r11 + 0], 1
mov qword [r11 + 16], 0
vmovdqu ymm0, [r11]
mov qword [r11 + 0], 1
mov rax, 0x8000000000000000
mov [r11 + 16], rax
vmovdqu ymm1, [r11]
vptest ymm0, ymm1
jz .fail_vptest_256
jc .fail_vptest_256
js .fail_vptest_256
jo .fail_vptest_256
jmp .done
.fail_vptest_256:
or r12, (1 << 13)

.done:
mov rax, r12
xor rbx, rbx
xor rcx, rcx
hlt
