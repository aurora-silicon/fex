%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000075cd9046",
    "RBX": "0x00000000541d5980",
    "RCX": "0x0000000000020001",
    "RDX": "0x00000000ffffffff",
    "RSI": "0x0000000086cb3650",
    "RDI": "0x0000000000000001",
    "R8":  "0x0000000000000002",
    "R9":  "0x000000008000000f",
    "R11": "0x00000000fffffffe",
    "R12": "0x00000000242d2080",
    "R13": "0x000000000b00ea4e",
    "R14": "0x000000007fffffff",
    "R15": "0x00000000fffffffe"
  },
  "HostFeatures": ["BMI2"]
}
%endif

; Verify 32-bit MULX UMULL lowering:
; - ignores upper-32-bit garbage in both RDX and Src1
; - zero-extends both 32-bit destinations to 64-bit
; - handles register aliasing (Dest == Src0, Dest == RDX, Src0 == RDX, Src0 == Src1)
; - handles memory sources and preserves flags (CF)

; Case 1: distinct registers with upper-32-bit garbage
mov rdx, 0xdeadbeef80000003
mov r10, 0xcafebabe00000005
mov r8,  0x1111222233334444
mov r9,  0x5555666677778888
mulx r8d, r9d, r10d

; Case 2: Dest == Src0 (high half only) with max 32-bit unsigned inputs
mov rdx, 0xfeedfaceffffffff
mov r10, 0x12345678ffffffff
mov r11, 0xaaaaaaaaaaaaaaaa
mulx r11d, r11d, r10d

; Case 3: Dest == RDX aliasing
mov rdx, 0x9999999912345678
mov rcx, 0x888888889abcdef0
mov r12, 0x7777777777777777
mulx edx, r12d, ecx
mov r13, rdx

; Case 4: Src0 == RDX aliasing
mov rdx, 0xaaaaaaaafffffffe
mov rcx, 0xbbbbbbbb80000001
mov rax, 0xcccccccccccccccc
mulx eax, edx, ecx
mov r14, rax
mov r15, rdx

; Case 5: memory source, distinct destinations
mov rdx, 0x1111111176543210
mov rax, 0xdeadbeefdeadbeef
mov rbx, 0xdeadbeefdeadbeef
mulx eax, ebx, [rel .mem_val]

; Case 6: memory source, Dest == Src0
mov rdx, 0x2222222287654321
mov rsi, 0xdeadbeefdeadbeef
mulx esi, esi, [rel .mem_val]

; Case 7: Src0 == Src1 aliasing + preserve CF across MULX
mov rdx, 0x3333333300010001
mov rcx, 0x4444444400010001
mov rdi, 0x5555555555555555
stc
mulx edi, ecx, ecx
sbb edx, edx

hlt

.mem_val:
dd 0xfedcba98
