%ifdef CONFIG
{
  "RegData": {
    "R8":  "0xc36bbe0e0c38bdf0",
    "R9":  "0x1288ce241aa8d769",
    "R10": "0x09d4555f83e4dace",
    "R11": "0xe742320c4f219872",
    "R12": "0x1925a4416ec66028",
    "R13": "0x47944d552cb53005"
  }
}
%endif

; All flags of compares, read after a branch on one of its edges only. The
; reader is behind an indirect jump, so it is in another unit of code.

%ifndef FLAG_MASK
%define FLAG_MASK 0x8D5
%endif

%define KNOWN 0xFFF

%macro HASH 2
  imul %1, %1, 31
  add %1, %2
%endmacro

; result, condition of the edge that reads the flags, comparison
%macro EDGE 3+
  mov rax, rbp
  lea r14, [rel %%reader]
  %3
  j%2 %%edge
  test rsp, rsp ; the other edge doesn't need them
  HASH %1, 1
  jmp %%done
%%edge:
  mov r15, r14
  jmp r15
  align 16
%%reader:
  pushfq
  pop rcx
  and ecx, FLAG_MASK & KNOWN
  HASH %1, rcx
  HASH %1, rax
%%done:
%endmacro

; The same with the flags read on the edge that falls through
%macro FALL 3+
  mov rax, rbp
  lea r14, [rel %%reader]
  %3
  j%2 %%edge
  jmp r14
%%edge:
  test rsp, rsp
  HASH %1, 1
  jmp %%done
  align 16
%%reader:
  pushfq
  pop rcx
  and ecx, FLAG_MASK & KNOWN
  HASH %1, rcx
  HASH %1, rax
%%done:
%endmacro

%macro BOTH 2+
  EDGE %1, e, %2
  EDGE %1, ne, %2
  FALL %1, e, %2
  FALL %1, ne, %2
%endmacro

%macro THREE 3
  %1
  %2
  %3
%endmacro

; TEST and AND leave AF undefined
%macro LOGIC 3+
  %define KNOWN 0xFEF
  %1 %2, %3
  %define KNOWN 0xFFF
%endmacro

mov rsp, 0xe0000020
xor r8d, r8d
xor r9d, r9d
xor r10d, r10d
xor r11d, r11d
xor r12d, r12d
xor r13d, r13d

mov rdi, 0x1FF
.loop:
imul rbx, rdi, 0x5AA5A500
xor rbx, rdi
mov [rel .mem], rbx
lea rsi, [rel .mem]

; Zero-extended bytes
movzx ebp, dil
BOTH r8, cmp al, 0
BOTH r8, cmp al, 1
BOTH r8, cmp al, 0x41
BOTH r8, cmp al, 0x7F
BOTH r8, cmp al, 0x80
BOTH r8, cmp al, 0xF0
LOGIC BOTH, r8, test al, al
LOGIC BOTH, r8, test al, 0x40
LOGIC BOTH, r8, test al, 0x84
EDGE r8, a, cmp al, 0x41
EDGE r8, l, cmp al, 0x41
EDGE r8, ge, cmp al, 0xC0
EDGE r8, b, cmp al, 0xC0

; Bytes below the sign bit
and ebp, 0x3F
BOTH r9, cmp al, 0
BOTH r9, cmp al, 0x16
BOTH r9, cmp al, 0x7F
BOTH r9, cmp al, 0x80
BOTH r9, cmp al, 0x96
LOGIC BOTH, r9, test al, al
EDGE r9, l, cmp al, 0x16
EDGE r9, a, cmp al, 0x16
LOGIC EDGE, r9, s, test al, al

; Other bits are set above the byte or word
mov rbp, rbx
BOTH r10, cmp al, 0
BOTH r10, cmp al, 0x41
BOTH r10, cmp al, 0x80
BOTH r10, cmp al, bl
BOTH r10, cmp al, dil
BOTH r10, cmp ax, 0
BOTH r10, cmp ax, 0x10
BOTH r10, cmp ax, 0x8000
BOTH r10, cmp ax, 0xA5FF
BOTH r10, cmp ax, di
LOGIC BOTH, r10, test al, al
LOGIC BOTH, r10, test ax, ax
LOGIC BOTH, r10, test ax, 0x7F01

; Memory
BOTH r11, cmp byte [rsi], 0
BOTH r11, cmp byte [rsi], 0x22
BOTH r11, cmp byte [rsi], 0x90
BOTH r11, cmp word [rsi], 0x33
LOGIC BOTH, r11, test byte [rsi], 1
BOTH r11, cmp byte [rsi], al
BOTH r11, cmp al, byte [rsi]

; The value is in one or more guest registers, or not any more, at the branch
%macro REGS 1
BOTH %1, THREE {movzx eax, byte [rsi]}, {cmp al, 0x22}, {mov ecx, 1}
BOTH %1, THREE {movzx eax, byte [rsi]}, {cmp al, 0x22}, {mov eax, ebx}
BOTH %1, THREE {movzx eax, byte [rsi]}, {cmp al, 0x22}, {movzx eax, byte [rsi + 1]}
BOTH %1, THREE {movzx ecx, byte [rsi]}, {cmp cl, 0x9C}, {mov eax, ecx}
BOTH %1, THREE {movzx ecx, byte [rsi]}, {cmp cl, 0x9C}, {mov ecx, eax}
BOTH %1, THREE {movzx eax, byte [rsi]}, {cmp al, 0}, {mov eax, 5}
BOTH %1, THREE {movzx eax, byte [rsi]}, {cmp al, 0}, {mov cl, al}
BOTH %1, THREE {movzx eax, word [rsi]}, {cmp ax, 0x33}, {mov ah, 7}
BOTH %1, THREE {movzx eax, word [rsi]}, {sub ax, 0x33}, {mov ecx, 7}
EDGE %1, a, THREE {movzx eax, byte [rsi]}, {cmp al, 0x22}, {mov ecx, 1}
EDGE %1, be, THREE {movzx eax, byte [rsi]}, {cmp al, 0x92}, {mov ecx, 1}
EDGE %1, b, THREE {movzx eax, byte [rsi]}, {cmp al, 0x92}, {xchg eax, ecx}
FALL %1, ae, THREE {movzx eax, byte [rsi]}, {cmp al, 0x22}, {mov ecx, 1}
FALL %1, ge, THREE {movzx eax, byte [rsi]}, {cmp al, 0x22}, {mov ecx, 1}
%endmacro
REGS r11

; Full registers, and instructions that have a result
BOTH r12, cmp eax, 0
LOGIC BOTH, r12, test eax, eax
LOGIC BOTH, r12, test rax, rax
BOTH r12, cmp rax, 0
LOGIC BOTH, r12, test eax, 0x100
BOTH r12, cmp eax, ebx
BOTH r12, cmp rax, rdi
BOTH r12, sub eax, ebx
BOTH r12, sub al, 0x12
LOGIC BOTH, r12, and eax, 0xF
LOGIC BOTH, r12, and al, 0x8F
BOTH r12, sub rax, rdi
BOTH r12, neg eax

; Adds of a constant, and instructions that keep the carry
BOTH r13, add al, 1
BOTH r13, add al, 0x80
BOTH r13, add al, 0xFF
BOTH r13, add ax, 1
BOTH r13, add ax, 0x8000
BOTH r13, add word [rsi], 0x21
BOTH r13, add byte [rsi], 0x41
stc
BOTH r13, dec al
clc
BOTH r13, inc eax
stc
BOTH r13, dec eax

; A search for a byte: only the end of the loop needs flags
lea rdx, [rel .mem]
mov byte [rdx + 6], 0x3B
.search:
movzx eax, byte [rdx]
add rdx, 1
cmp al, 0x3B
jne .search
lea r14, [rel .found]
jmp r14
align 16
.found:
pushfq
pop rcx
and ecx, FLAG_MASK
HASH r8, rcx

sub rdi, 1
jnz .loop

hlt

align 4096
.mem:
dq 0, 0
