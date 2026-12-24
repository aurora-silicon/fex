%ifdef CONFIG
{
  "RegData": {
    "RAX": "0"
  }
}
%endif

; FPREM and FPREM1 only write the quotient to C0 and C3 if there is one. If the operation is invalid or an operand is NaN, C0 and C3 keep
; their values. C1 and C2 are cleared.
; RAX is the number of the last wrong case, starting with 1.

lea r8, [rel state]
xor eax, eax

; Operation, ST0, ST1, status word (C0 to C3 and IE) if all of C0 to C3 were set before, and if none of them was
%assign CASENUMBER 0
%macro CASE 7
%assign CASENUMBER CASENUMBER + 1
; All set
fninit
fld tword [rel %%st1]
fld tword [rel %%st0]
fnstenv [r8]
or word [r8 + 4], 0x4700
fldenv [r8]
%1
fnstsw [r8]
movzx ecx, word [r8]
and ecx, 0x4701
xor ecx, %6
; Only C3 set by a comparison right before, and then only C0
fninit
fld tword [rel %%st1]
fld tword [rel %%st0]
fld1
fcomp st0
%1
fnstsw [r8]
movzx edx, word [r8]
and edx, 0x4701
xor edx, %7 | (%6 & 0x4000)
or ecx, edx
fninit
fld tword [rel %%st1]
fld tword [rel %%st0]
fldz
fcomp dword [rel one]
%1
fnstsw [r8]
movzx edx, word [r8]
and edx, 0x4701
xor edx, %7 | (%6 & 0x0100)
or ecx, edx
; None set
fninit
fld tword [rel %%st1]
fld tword [rel %%st0]
%1
fnstsw [r8]
movzx edx, word [r8]
and edx, 0x4701
xor edx, %7
or ecx, edx
jz %%done
mov eax, CASENUMBER
jmp %%done
%%st0:
dq %2
dw %3
%%st1:
dq %4
dw %5
%%done:
%endmacro

%macro CASES 1
; Signaling NaN
CASE %1, 0x8000000000000000, 0x3fff, 0x8000000000001234, 0x7fff, 0x4101, 0x0001
CASE %1, 0x8000000000001234, 0xffff, 0x8000000000000000, 0x3fff, 0x4101, 0x0001
; Quiet NaN
CASE %1, 0x8000000000000000, 0x3fff, 0xc000000000001234, 0x7fff, 0x4100, 0x0000
CASE %1, 0xc000000000001234, 0xffff, 0x8000000000000000, 0x3fff, 0x4100, 0x0000
CASE %1, 0xc000000000001234, 0xffff, 0xc000000000004321, 0x7fff, 0x4100, 0x0000
; Infinity divided by a number, a number and zero divided by zero
CASE %1, 0x8000000000000000, 0x7fff, 0x8000000000000000, 0x3fff, 0x4101, 0x0001
CASE %1, 0x8000000000000000, 0x3fff, 0x0000000000000000, 0x0000, 0x4101, 0x0001
CASE %1, 0x0000000000000000, 0x8000, 0x0000000000000000, 0x0000, 0x4101, 0x0001
; Not a number because the highest bit is missing
CASE %1, 0x4000000000000000, 0x3fff, 0x8000000000000000, 0x3fff, 0x4101, 0x0001
CASE %1, 0x8000000000000000, 0x3fff, 0x4000000000000000, 0x3fff, 0x4101, 0x0001
; The result is a number, but there is nothing to divide.
CASE %1, 0x0000000000000000, 0x0000, 0x8000000000000000, 0x3fff, 0x0000, 0x0000
CASE %1, 0x8000000000000000, 0x3fff, 0x8000000000000000, 0x7fff, 0x0000, 0x0000
; 1 / 3, 8 / 1, 7 / 1, 5 / 1
CASE %1, 0x8000000000000000, 0x3fff, 0xc000000000000000, 0x4000, 0x0000, 0x0000
CASE %1, 0x8000000000000000, 0x4002, 0x8000000000000000, 0x3fff, 0x0000, 0x0000
CASE %1, 0xe000000000000000, 0x4001, 0x8000000000000000, 0x3fff, 0x4300, 0x4300
CASE %1, 0xa000000000000000, 0x4001, 0x8000000000000000, 0x3fff, 0x0300, 0x0300
%endmacro

CASES fprem
CASES fprem1

hlt

align 16
one:
dd 1.0
align 16
state:
times 32 db 0
