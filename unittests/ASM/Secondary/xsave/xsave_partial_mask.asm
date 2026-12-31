%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RBX": "0x077f",
    "RBP": "3",
    "RSI": "0x3f80",
    "RDI": "0x5f80",
    "R8":  "0x3f80",
    "R9":  "0x037f",
    "R10": "0x4008000000000000",
    "R11": "0x0205",
    "XMM0": ["0x1111111111111111", "0x1111111111111111", "0x2222222222222222", "0x2222222222222222"],
    "XMM1": ["0x3333333333333333", "0x3333333333333333", "0x2222222222222222", "0x2222222222222222"],
    "XMM2": ["0x1111111111111111", "0x1111111111111111", "0x4444444444444444", "0x4444444444444444"],
    "XMM3": ["0", "0", "0x2222222222222222", "0x2222222222222222"],
    "XMM4": ["0x1111111111111111", "0x1111111111111111", "0", "0"]
  }
}
%endif

; XSAVE and XRSTOR only touch the components that EDX:EAX asks for. FEX restored all of them, and dropped the XSTATE_BV bits of the others.
; The dynamic linker of glibc doesn't ask for x87 when it binds a function, so the first call of each function reset the x87 control word.

%define AREA 0xE0000000
%define RESULTS 0xE0000800

; clear_area <XSTATE_BV>
%macro clear_area 1
  mov rdi, AREA
  mov ecx, 1024 / 8
  xor eax, eax
  cld
  rep stosq
  mov qword [r15 + 512], %1
%endmacro

; restore <mask>
%macro restore 1
  mov eax, %1
  xor edx, edx
  xrstor [r15]
%endmacro

mov r15, AREA
mov r14, RESULTS
mov dword [r14 + 0], 0x5f80
mov dword [r14 + 4], 0x3f80
mov word [r14 + 8], 0x077f

; No component at all, and an area that says that everything is in its initial state.
vmovups ymm0, [rel .old]
ldmxcsr [r14 + 0]
clear_area 0
restore 0
vmovups [r14 + 64], ymm0
stmxcsr [r14 + 12]

; The mask of the dynamic linker: all but x87. The control word and the stack have to stay.
fninit
fldcw [r14 + 8]
fld qword [rel .three]
clear_area 0
mov dword [r15 + 24], 0x1f80
restore 0x800ee
fnstcw [r14 + 16]
fstp qword [r14 + 24]

; x87 only, in its initial state.
fldcw [r14 + 8]
restore 1
fnstcw [r14 + 18]

; SSE without AVX. MXCSR comes from the area even if XSTATE_BV has none of the two.
vmovups ymm0, [rel .old]
clear_area 0
mov dword [r15 + 24], 0x3f80
restore 2
vmovups [r14 + 96], ymm0
stmxcsr [r14 + 32]

clear_area 2
mov dword [r15 + 24], 0x1f80
vmovups ymm0, [rel .saved]
vmovups [r15 + 160], xmm0
vmovups ymm0, [rel .old]
restore 2
vmovups [r14 + 128], ymm0

; AVX without SSE
clear_area 0
mov dword [r15 + 24], 0x3f80
vmovups ymm0, [rel .old]
restore 4
vmovups [r14 + 160], ymm0
stmxcsr [r14 + 36]

clear_area 4
mov dword [r15 + 24], 0x1f80
vmovups ymm0, [rel .saved]
vextractf128 [r15 + 576], ymm0, 1
vmovups ymm0, [rel .old]
restore 4
vmovups [r14 + 192], ymm0

; XSAVE adds its components to the ones that are in the area already. None of them is in its initial state, so processors set all the bits.
clear_area 0
fldcw [r14 + 8]
vmovups ymm0, [rel .old]
mov eax, 1
xsave [r15]
mov eax, 2
xsave [r15]
mov rbp, [r15 + 512]
mov qword [r15 + 512], 0x201
mov eax, 4
xsave [r15]
mov r11, [r15 + 512]

movzx ebx, word [r14 + 16]
movzx r9d, word [r14 + 18]
mov r10, [r14 + 24]
mov edi, [r14 + 12]
mov esi, [r14 + 32]
mov r8d, [r14 + 36]
vmovups ymm0, [r14 + 64]
vmovups ymm1, [r14 + 128]
vmovups ymm2, [r14 + 192]
vmovups ymm3, [r14 + 96]
vmovups ymm4, [r14 + 160]
hlt

align 32
.old:
  times 2 dq 0x1111111111111111
  times 2 dq 0x2222222222222222
.saved:
  times 2 dq 0x3333333333333333
  times 2 dq 0x4444444444444444
.three:
  dq 3.0
