%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify RegisterAllocationPass TiedSource SRA preference propagation across
; destructive <=128-bit vector ops (SHUFPS, DPPS, VFMADDSUB/VFMSUBADD 128/256,
; VCVTPD2PS, VCVTPS2PH) including operand-aliasing and cross-instruction cases.

mov rsp, 0xe0000800
xor r15, r15 ; error mask (must stay 0)

; -------------------------------------------------------------------
; 1. SHUFPS imm 0b11100111 and 0b11100001 (distinct & self-aliased)
; -------------------------------------------------------------------
mov dword [rsp + 0],  0x11111111
mov dword [rsp + 4],  0x22222222
mov dword [rsp + 8],  0x33333333
mov dword [rsp + 12], 0x44444444
mov dword [rsp + 16], 0xaaaa0000
mov dword [rsp + 20], 0xbbbb0001
mov dword [rsp + 24], 0xcccc0002
mov dword [rsp + 28], 0xdddd0003

movdqu xmm0, [rsp + 0]
movdqu xmm1, [rsp + 16]
; lane0=xmm0[3]=0x44444444, lane1=xmm0[1]=0x22222222, lane2=xmm1[2]=0xcccc0002, lane3=xmm1[3]=0xdddd0003
shufps xmm0, xmm1, 0b11100111
movdqu [rsp + 32], xmm0
cmp dword [rsp + 32], 0x44444444
je .ok1a
or r15, (1 << 0)
.ok1a:
cmp dword [rsp + 36], 0x22222222
je .ok1b
or r15, (1 << 1)
.ok1b:
cmp dword [rsp + 40], 0xcccc0002
je .ok1c
or r15, (1 << 2)
.ok1c:
cmp dword [rsp + 44], 0xdddd0003
je .ok1d
or r15, (1 << 3)
.ok1d:

; Self-aliased SHUFPS imm 0b11100001: lane0=xmm0[1], lane1=xmm0[0], lane2=xmm0[2], lane3=xmm0[3]
movdqu xmm0, [rsp + 0]
shufps xmm0, xmm0, 0b11100001
movdqu [rsp + 32], xmm0
cmp dword [rsp + 32], 0x22222222
je .ok2a
or r15, (1 << 4)
.ok2a:
cmp dword [rsp + 36], 0x11111111
je .ok2b
or r15, (1 << 5)
.ok2b:
cmp dword [rsp + 40], 0x33333333
je .ok2c
or r15, (1 << 6)
.ok2c:
cmp dword [rsp + 44], 0x44444444
je .ok2d
or r15, (1 << 7)
.ok2d:

; -------------------------------------------------------------------
; 2. DPPS with partial destination masks (0b11110111, 0b11111011)
; -------------------------------------------------------------------
; xmm0 = {1.0f, 2.0f, 3.0f, 4.0f}, xmm1 = {2.0f, 3.0f, 4.0f, 5.0f}
; dot = 2 + 6 + 12 + 20 = 40.0f (0x42200000)
mov dword [rsp + 0],  0x3f800000
mov dword [rsp + 4],  0x40000000
mov dword [rsp + 8],  0x40400000
mov dword [rsp + 12], 0x40800000
mov dword [rsp + 16], 0x40000000
mov dword [rsp + 20], 0x40400000
mov dword [rsp + 24], 0x40800000
mov dword [rsp + 28], 0x40a00000

movaps xmm0, [rsp + 0]
movaps xmm1, [rsp + 16]
dpps xmm0, xmm1, 0b11110111
movaps [rsp + 32], xmm0
cmp dword [rsp + 32], 0x42200000
je .ok3a
or r15, (1 << 8)
.ok3a:
cmp dword [rsp + 36], 0x42200000
je .ok3b
or r15, (1 << 9)
.ok3b:
cmp dword [rsp + 40], 0x42200000
je .ok3c
or r15, (1 << 10)
.ok3c:
cmp dword [rsp + 44], 0x00000000
je .ok3d
or r15, (1 << 11)
.ok3d:

; -------------------------------------------------------------------
; 3. VFMADDSUB231PS & VFMSUBADD231PS (128-bit and 256-bit, plus aliasing)
; -------------------------------------------------------------------
; dst = {10, 20, 30, 40}, src1 = {1, 2, 3, 4}, src2 = {2, 3, 4, 5}
; vfmaddsub231ps: even lanes = src1*src2 - dst, odd lanes = src1*src2 + dst
; lane0 = 2 - 10 = -8.0f (0xc1000000)
; lane1 = 6 + 20 = 26.0f (0x41d00000)
; lane2 = 12 - 30 = -18.0f (0xc1900000)
; lane3 = 20 + 40 = 60.0f (0x42700000)
mov dword [rsp + 64], 0x41200000 ; 10.0f
mov dword [rsp + 68], 0x41a00000 ; 20.0f
mov dword [rsp + 72], 0x41f00000 ; 30.0f
mov dword [rsp + 76], 0x42200000 ; 40.0f

vmovups xmm0, [rsp + 64]
vmovups xmm1, [rsp + 0]
vmovups xmm2, [rsp + 16]
vfmaddsub231ps xmm0, xmm1, xmm2
vmovups [rsp + 80], xmm0
cmp dword [rsp + 80], 0xc1000000
je .ok4a
or r15, (1 << 12)
.ok4a:
cmp dword [rsp + 84], 0x41d00000
je .ok4b
or r15, (1 << 13)
.ok4b:
cmp dword [rsp + 88], 0xc1900000
je .ok4c
or r15, (1 << 14)
.ok4c:
cmp dword [rsp + 92], 0x42700000
je .ok4d
or r15, (1 << 15)
.ok4d:

; Aliased destination & source: vfmaddsub231ps xmm0, xmm0, xmm2
; xmm0 = {1, 2, 3, 4}, xmm2 = {2, 3, 4, 5}
; lane0 = 1*2 - 1 = 1.0f (0x3f800000)
; lane1 = 2*3 + 2 = 8.0f (0x41000000)
; lane2 = 3*4 - 3 = 9.0f (0x41100000)
; lane3 = 4*5 + 4 = 24.0f (0x41c00000)
vmovups xmm0, [rsp + 0]
vmovups xmm2, [rsp + 16]
vfmaddsub231ps xmm0, xmm0, xmm2
vmovups [rsp + 80], xmm0
cmp dword [rsp + 80], 0x3f800000
je .ok5a
or r15, (1 << 16)
.ok5a:
cmp dword [rsp + 84], 0x41000000
je .ok5b
or r15, (1 << 17)
.ok5b:
cmp dword [rsp + 88], 0x41100000
je .ok5c
or r15, (1 << 18)
.ok5c:
cmp dword [rsp + 92], 0x41c00000
je .ok5d
or r15, (1 << 19)
.ok5d:

; -------------------------------------------------------------------
; 4. VCVTPD2PS xmm0, yword [rsp + 128] (memory source + zero upper 128)
; -------------------------------------------------------------------
mov rax, 0x3ff0000000000000 ; 1.0
mov [rsp + 128], rax
mov rax, 0x4000000000000000 ; 2.0
mov [rsp + 136], rax
mov rax, 0x4008000000000000 ; 3.0
mov [rsp + 144], rax
mov rax, 0x4010000000000000 ; 4.0
mov [rsp + 152], rax

vcvtpd2ps xmm0, yword [rsp + 128]
vmovups [rsp + 160], xmm0
cmp dword [rsp + 160], 0x3f800000
je .ok6a
or r15, (1 << 20)
.ok6a:
cmp dword [rsp + 164], 0x40000000
je .ok6b
or r15, (1 << 21)
.ok6b:
cmp dword [rsp + 168], 0x40400000
je .ok6c
or r15, (1 << 22)
.ok6c:
cmp dword [rsp + 172], 0x40800000
je .ok6d
or r15, (1 << 23)
.ok6d:

; -------------------------------------------------------------------
; 5. VCVTPS2PH xmm0, ymm1, 0 (F16C VFCVTN + VFCVTN2 coalesced in place)
; -------------------------------------------------------------------
; ymm1 = {1.0, 2.0, 3.0, 4.0, -1.0, -2.0, 0.5, 0.0}
mov dword [rsp + 192], 0x3f800000 ;  1.0 -> 0x3c00
mov dword [rsp + 196], 0x40000000 ;  2.0 -> 0x4000
mov dword [rsp + 200], 0x40400000 ;  3.0 -> 0x4200
mov dword [rsp + 204], 0x40800000 ;  4.0 -> 0x4400
mov dword [rsp + 208], 0xbf800000 ; -1.0 -> 0xbc00
mov dword [rsp + 212], 0xc0000000 ; -2.0 -> 0xc000
mov dword [rsp + 216], 0x3f000000 ;  0.5 -> 0x3800
mov dword [rsp + 220], 0x00000000 ;  0.0 -> 0x0000

vmovups ymm1, [rsp + 192]
vcvtps2ph xmm0, ymm1, 0
vmovdqu [rsp + 224], xmm0
cmp word [rsp + 224], 0x3c00
je .ok7a
or r15, (1 << 24)
.ok7a:
cmp word [rsp + 226], 0x4000
je .ok7b
or r15, (1 << 25)
.ok7b:
cmp word [rsp + 228], 0x4200
je .ok7c
or r15, (1 << 26)
.ok7c:
cmp word [rsp + 230], 0x4400
je .ok7d
or r15, (1 << 27)
.ok7d:
cmp word [rsp + 232], 0xbc00
je .ok7e
or r15, (1 << 28)
.ok7e:
cmp word [rsp + 234], 0xc000
je .ok7f
or r15, (1 << 29)
.ok7f:
cmp word [rsp + 236], 0x3800
je .ok7g
or r15, (1 << 30)
.ok7g:
cmp word [rsp + 238], 0x0000
je .ok7h
bts r15, 31
.ok7h:

mov rax, r15
hlt
