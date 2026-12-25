%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x302011900010103",
    "RBX": "0x100010101000203",
    "RCX": "0x102010301034601",
    "RDX": "0x202030301190001",
    "RSI": "0x4601010001010100",
    "RBP": "0x100024201020102",
    "R8": "0x100020243430005",
    "R9": "0x42020100000100",
    "R10": "0x119000101470042",
    "R11": "0x1010002034746",
    "R12": "0x147014706010100"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; 32-bit code from MSVC compares floats for equality with ucomiss; lahf; test ah, 0x44; jp.
; FEX makes AH from two host flags there and takes the jump on a bit of the same value.
; The results have to be the same with other instructions in between.

mov rdi, 0x100000000
mov rsi, 0x100000800

%macro SAVE 1
  mov [rdi], %1
  lea rdi, [rdi + 1]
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
  lea ecx, [rax + 1]
  lahf
  lea ecx, [rax + 1]
  test ah, 0x44
  setp bl
  setnp bh
  mov ecx, 5
  mov edx, 9
  cmovp ecx, edx
  jnp %%jnp
  lea ecx, [rcx + 16]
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

%macro CHANGED_FLAGS 2
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  cmc
  lahf
  SAVE ah
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  stc
  lahf
  SAVE ah
  mov ecx, 7
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  inc ecx
  lahf
  SAVE ah
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  mov ecx, 0x1ff
  cmp cl, 0x80
  lahf
  SAVE ah
%endmacro

%macro CHANGED_AH 2
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  mov ah, 0x40
  test ah, 0x44
  setp bl
  SAVE bl
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  mov ecx, eax
  mov eax, 0x4400
  test ah, 0x44
  setp bl
  test ch, 0x44
  setp cl
  SAVE bl
  SAVE cl
  ; Another mask, another register
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  test ah, 0x04
  setp bl
  SAVE bl
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  mov al, 0x40
  test al, 0x44
  setp bl
  SAVE bl
  ; PF of the TEST is kept or replaced
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  test ah, 0x44
  cmc
  setp bl
  SAVE bl
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  test ah, 0x44
  mov ecx, 1
  sub ecx, 1
  setp bl
  SAVE bl
  ; All flags of the TEST. AF is undefined.
  OPERANDS %1, %2
  ucomiss xmm0, xmm1
  lahf
  test ah, 0x44
  lahf
  and ah, 0xef
  SAVE ah
%endmacro

%macro OTHER_COMPARES 2
  OPERANDS %1, %2
  cvtss2sd xmm0, xmm0
  cvtss2sd xmm1, xmm1
  ucomisd xmm0, xmm1
  lahf
  test ah, 0x44
  setp bl
  SAVE ah
  SAVE bl

  mov eax, %2
  mov [rsi], eax
  fld dword [rsi]
  mov eax, %1
  mov [rsi], eax
  fld dword [rsi]
  fcomi st1
  lahf
  test ah, 0x44
  setp bl
  SAVE ah
  SAVE bl
  fstp st0
  fstp st0
%endmacro

%macro ALL 2
  EQUAL %1, %2
  CHANGED_FLAGS %1, %2
  CHANGED_AH %1, %2
  OTHER_COMPARES %1, %2
%endmacro

ALL 0x3f800000, 0x40000000 ; less
ALL 0x40000000, 0x3f800000 ; greater
ALL 0x3f800000, 0x3f800000 ; equal
ALL 0x7fc00000, 0x3f800000 ; unordered

mov rdi, 0x100000000
mov rax, [rdi]
mov rbx, [rdi + 8]
mov rcx, [rdi + 16]
mov rdx, [rdi + 24]
mov rsi, [rdi + 32]
mov rbp, [rdi + 40]
mov r8, [rdi + 48]
mov r9, [rdi + 56]
mov r10, [rdi + 64]
mov r11, [rdi + 72]
mov r12, [rdi + 80]

hlt
