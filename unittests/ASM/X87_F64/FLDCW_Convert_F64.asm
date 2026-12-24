%ifdef CONFIG
{
  "RegData": {
    "RAX": "0xF1E2F2E3E1D2F2E2",
    "RBX": "0xF1E2F2E3E1D2F2E2",
    "RBP": "0xF1E2F2E3E1D2F2E2",
    "RDX": "0xF1E2F2E3E1D2F2E2",
    "R8": "0x3333",
    "R9": "0xF001F000",
    "R10": "0x0100",
    "R12": "0x0000111100000000"
  },
  "Env": { "FEX_X87REDUCEDPRECISION" : "1" }
}
%endif

; Old compilers change the rounding mode around each conversion to integer, and C libraries around FRNDINT.
; Each conversion has its own two FLDCW, because the JIT treats all code between two of them in the same way.
; Runs the same code with each rounding mode between two FLDCW and checks that
; 1. FISTP with each size and FRNDINT use the mode of the first FLDCW
; 2. FISTP after the second FLDCW uses that one
; 3. arithmetic and a store as float between two FLDCW use the mode of the first
; 4. the flags survive
; The mode outside is up. It is different from the mode inside in three of the four rounds.
;
; Each hex digit of a register is the low four bits of one result. The lowest digits are from the first round. The rounds use the modes
; nearest, down, up and truncate.
; RAX, RBX, RBP, RDX: 1. with a size of 4, 8 and 2 bytes and with FRNDINT, four values in each round
; R8:  2. one value in each round
; R9:  3. 1 + 2^-60 and 1 - 2^-60 in each round
; R10: 3. one store in each round
; R12: 4. ZF of a comparison that is only equal in the third round, four times in each round

; Appends the low four bits of a value to a register that collects them
%macro collect 2
  and %2, 0xf
  shl %2, cl
  or %1, %2
%endmacro

mov r15, 0xe0000000
mov word [r15 + 0x00], 0x0b7f

xor eax, eax
xor ebx, ebx
xor edx, edx
xor r8d, r8d
xor r9d, r9d
xor r10d, r10d
xor r12d, r12d
xor ebp, ebp

xor r11d, r11d
.mode:
  ; Control word with rounding mode r11
  mov esi, r11d
  shl esi, 10
  or esi, 0x37f
  mov [r15 + 0x02], si

  xor r13d, r13d
  .value:
    lea r14, [rel values]
    lea r14, [r14 + r13 * 8]

    ; The flags of this have to survive all conversions.
    cmp r11d, 2

    fldcw [r15 + 0x00]
    fld qword [r14]
    fld st0
    fld st0
    fld st0
    fldcw [r15 + 0x02]
    fistp dword [r15 + 0x10]
    fldcw [r15 + 0x00]
    fldcw [r15 + 0x02]
    fistp qword [r15 + 0x18]
    fldcw [r15 + 0x00]
    fldcw [r15 + 0x02]
    fistp word [r15 + 0x20]
    fldcw [r15 + 0x00]
    fldcw [r15 + 0x02]
    frndint
    fldcw [r15 + 0x00]
    fstp qword [r15 + 0x28]

    sete dil

    ; Position of the result
    lea ecx, [r11 * 4 + r13]
    shl ecx, 2

    movzx esi, dil
    collect r12, rsi
    mov esi, [r15 + 0x10]
    collect rax, rsi
    mov rsi, [r15 + 0x18]
    collect rbx, rsi
    movzx esi, word [r15 + 0x20]
    collect rbp, rsi
    cvttsd2si rsi, [r15 + 0x28]
    collect rdx, rsi

    inc r13d
    cmp r13d, 4
    jne .value

  lea ecx, [r11 * 4]

  ; After the second FLDCW its own mode is used again.
  fld qword [rel values]
  fldcw [r15 + 0x02]
  fldcw [r15 + 0x00]
  fistp dword [r15 + 0x10]
  mov esi, [r15 + 0x10]
  collect r8, rsi

  ; A store as float rounds.
  fld qword [rel above_one]
  fldcw [r15 + 0x02]
  fstp dword [r15 + 0x10]
  fldcw [r15 + 0x00]
  mov esi, [r15 + 0x10]
  collect r10, rsi

  ; So does arithmetic.
  lea ecx, [r11 * 8]
  fld qword [rel tiny]
  fld1
  fldcw [r15 + 0x02]
  fadd st0, st1
  fldcw [r15 + 0x00]
  fstp qword [r15 + 0x10]
  mov rsi, [r15 + 0x10]
  collect r9, rsi

  add ecx, 4
  fld1
  fldcw [r15 + 0x02]
  fsub st0, st1
  fldcw [r15 + 0x00]
  fstp qword [r15 + 0x10]
  mov rsi, [r15 + 0x10]
  collect r9, rsi
  fstp st0

  inc r11d
  cmp r11d, 4
  jne .mode

hlt

align 8
values:
dq 2.5, -2.5, 1.75, -1.25
above_one:
dq 0x3ff0000000400000 ; 1 + 2^-30
tiny:
dq 0x3c30000000000000 ; 2^-60
