%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x10103",
    "RBX": "0x1020119",
    "RCX": "0x1190001",
    "RDX": "0x1000242",
    "RSI": "0x1470005",
    "RBP": "0x1190001"
  },
  "MemoryRegions": {
    "0x10000000": "4096"
  }
}
%endif

; 32-bit code from MSVC compares floats for equality with ucomiss; lahf; test ah, 0x44; jp.
; FEX makes AH from two host flags there and takes the jump on a bit of the same value.

mov edi, 0x10000000

%macro SAVE 1
  mov [edi], %1
  lea edi, [edi + 1]
%endmacro

; Bits of the operands. Keeps the flags.
%macro OPERANDS 2
  mov eax, %1
  movd xmm0, eax
  mov eax, %2
  movd xmm1, eax
%endmacro

%macro EQUAL 2
  ; As the compiler writes it
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  test ah, 0x44
  mov bl, 1
  jp %%jp
  mov bl, 2
%%jp:
  SAVE ah
  SAVE bl

  ; Other users of PF
  OPERANDS %1, %2
  comiss xmm0, xmm1
  lea ecx, [eax + 1]
  lahf
  lea ecx, [eax + 1]
  test ah, 0x44
  setp bl
  setnp bh
  mov ecx, 5
  mov edx, 9
  cmovp ecx, edx
  jnp %%jnp
  lea ecx, [ecx + 16]
%%jnp:
  SAVE bl
  SAVE bh
  SAVE cl

  ; The jump is in another block
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  jmp %%block
%%block:
  test ah, 0x44
  setp bl
  SAVE bl
%endmacro

EQUAL 0x3f800000, 0x40000000 ; less
EQUAL 0x40000000, 0x3f800000 ; greater
EQUAL 0x3f800000, 0x3f800000 ; equal
EQUAL 0x7fc00000, 0x3f800000 ; unordered

mov edi, 0x10000000
mov eax, [edi]
mov ebx, [edi + 4]
mov ecx, [edi + 8]
mov edx, [edi + 12]
mov esi, [edi + 16]
mov ebp, [edi + 20]

hlt
