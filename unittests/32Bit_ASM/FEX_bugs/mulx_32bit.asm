%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000002",
    "RBX": "0x000000008000000f",
    "RDX": "0x000000000b00ea4e",
    "RSI": "0x00000000fffffffe",
    "RBP": "0x00000000242d2080"
  },
  "Mode": "32BIT",
  "HostFeatures": ["BMI2"]
}
%endif

; Verify 32-bit guest mode MULX UMULL lowering (distinct regs, Dest == Src0, Dest == RDX, Src0 == Src1).

mov edx, 0x80000003
mov ecx, 0x00000005
mulx eax, ebx, ecx

mov edx, 0xffffffff
mov edi, 0xffffffff
mulx esi, esi, edi

mov edx, 0x12345678
mov ebp, 0x9abcdef0
mulx edx, ebp, ebp

hlt
