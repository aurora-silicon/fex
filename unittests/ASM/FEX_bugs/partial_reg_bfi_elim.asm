%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x1122334455667772",
    "RBX": "0x00000000cafebabe",
    "RCX": "0xdeadbeef1234c674",
    "RDX": "0x0123456789ab39ef",
    "RSI": "0x0000000001001101",
    "RDI": "0xaaaabbbbccccfef2",
    "R8": "0x000000000000002f",
    "R9": "0xfedcba98765455aa",
    "R10": "0x111122223333abcd",
    "R11": "0x111122223333ab55",
    "R12": "0x0000000000000085",
    "R13": "0xffffffffffffff85",
    "R14": "0x0000000000000005",
    "R15": "0x01020304050601ff"
  }
}
%endif

; Verify PartialRegisterBfiElimination preserves upper register bits, high-byte
; disjointness, narrowing/widening partial writes, shifted Bfe/Sbfe extracts,
; narrow flag calculations, idiv bl, and bt/bts/btr/btc carry flags.

; 1) Disjoint al/ah writes must not clobber each other -> R9.
mov rdx, 0xfedcba9876543210
mov dl, 0xaa
mov dh, 0x55
mov r9, rdx

; 2) Widening write (dl -> dx) -> R10.
mov rdx, 0x1111222233334444
mov dl, 0x99
mov dx, 0xabcd
mov r10, rdx

; 3) Narrowing write (dx -> dl) must preserve dh -> R11.
mov rdx, 0x1111222233334444
mov dx, 0xabcd
mov dl, 0x55
mov r11, rdx

; 4) High-byte write followed by movzx/movsx and full 32-bit overwrite -> R12, R13.
mov rdx, 0x5555666677778888
mov dh, 0x85
movzx eax, dh
movsx ebx, dh
mov edx, 0x12345678
mov r12d, eax
movsxd r13, ebx

; 5) Narrow sub + dec + flags (SF=1, ZF=0, PF=1 -> R14=5) and upper preservation -> R15.
mov r14, 0
mov rdx, 0x0102030405060101
sub dl, dh
dec dl
mov r15, rdx
sets r14b
setz al
setp bl
shl r14, 1
or r14b, al
shl r14, 1
or r14b, bl

; 6) 8-bit idiv bl (-100 / 7 = -14 rem -2) preserving upper 48 bits of RAX -> RDI.
mov rax, 0xaaaabbbbccccff9c
mov rbx, 0x7777777777777707
idiv bl
mov rdi, rax

; 7) bt / bts / btr / btc carry-flag chain -> RSI.
mov rsi, 0
mov rcx, 0x00000005
bt ecx, 0
adc rsi, 0
shl rsi, 4
bt ecx, 1
adc rsi, 0
shl rsi, 4
bts ecx, 1
adc rsi, 0
shl rsi, 4
btr ecx, 2
adc rsi, 0
shl rsi, 4
btc ecx, 1
adc rsi, 0
shl rsi, 8
or rsi, rcx

; 8) 8-bit chain with dead upper bits ending in full 32-bit overwrite -> R8, RBX.
mov rbx, 0xaabbccddeeff1234
mov bl, 0x07
add bl, bl
xor bl, 0x3a
sub bl, 0x05
movzx r8d, bl
mov ebx, 0xcafebabe

; 9) 16-bit live-out chain preserving upper 48 bits -> RCX.
mov rcx, 0xdeadbeef12345678
mov cx, 0x1234
add cx, 0x0101
xor cx, 0xf00f
shl cx, 1

; 10) High-byte live-out chain preserving [63:16] and [7:0] -> RDX.
mov rdx, 0x0123456789abcdef
mov dh, 0x21
add dh, 0x15
xor dh, 0x0f

; 11) 8-bit live-out chain preserving upper 56 bits -> RAX.
mov rax, 0x1122334455667788
mov al, 0x05
shl al, 2
add al, 0x13
xor al, 0x55
or al, 0x02

hlt
