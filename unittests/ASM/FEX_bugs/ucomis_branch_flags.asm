%ifdef CONFIG
{
  "RegData": {
    "RBX": "0xffeb90781b022c5d"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; Floating-point compares whose flags are still needed after a branch on them: on the way that is taken, on the other one, on both, or only
; some of the flags. Each branch with less, greater, equal, and NaN. The expected value comes from an x86 CPU.

; Adds the six flags to the hash.
%macro hash 0
  pushfq
  pop rax
  and eax, 0x8d5
  imul rbx, rbx, 0x1003f
  add rbx, rax
%endmacro

; %1 = 0 to 2 for the compare
%macro compare 1
%if %1 == 0
  comisd xmm0, xmm1
%elif %1 == 1
  ucomiss xmm2, xmm3
%else
  fld qword [rdx + rcx + 8]
  fld qword [rdx + rcx]
  fcomip st0, st1
  fstp st0
%endif
%endmacro

; %1 = compare, %2 = jump
%macro branches 2
  ; Flags of the compare on the way that is taken, those of XOR on the other one
  compare %1
  mov eax, 1
  %2 %%taken
  xor eax, eax
%%taken:
  hash

  ; Only on the way that isn't taken
  compare %1
  %2 %%not_needed
  hash
  jmp %%next
%%not_needed:
  xor eax, eax
  add rbx, 3
%%next:

  ; On both ways
  compare %1
  %2 %%both
  hash
  jmp %%next2
%%both:
  hash
  add rbx, 5
%%next2:

  ; Only ZF and CF, and only PF
  compare %1
  %2 %%some
  setz al
  setc sil
  lea eax, [rax * 2 + rsi]
  movzx eax, al
  lea rbx, [rbx * 4 + rax]
  jmp %%next3
%%some:
  setp al
  movzx eax, al
  lea rbx, [rbx * 2 + rax]
%%next3:

  ; !PF is used before the branch as well
  compare %1
  setnp dil
  %2 %%parity
  hash
%%parity:
  movzx edi, dil
  lea rbx, [rbx * 2 + rdi]
  test eax, eax

  ; At the start of a loop, and where a function ends
  mov r8d, 2
  cmp r8d, 1
%%loop:
  hash
  dec r8d
  js %%done
  compare %1
  %2 %%loop
%%done:
  call %%function
  hash
  jmp %%end
  align 16
%%function:
  compare %1
  mov eax, 1
  %2 %%return
  xor eax, eax
  compare %1
  jnp %%return
  cmp eax, 1
%%return:
  ret
%%end:
%endmacro

%macro all_branches 1
  branches %1, ja
  branches %1, jae
  branches %1, jb
  branches %1, jbe
  branches %1, je
  branches %1, jne
  branches %1, jp
  branches %1, jnp
  branches %1, jg
  branches %1, jge
  branches %1, jl
  branches %1, jle
%endmacro

mov rsp, 0x100001000
lea rdx, [rel .data]
xor ebx, ebx
xor ecx, ecx
xor eax, eax
xor esi, esi
fninit
.next:
movsd xmm0, [rdx + rcx]
movsd xmm1, [rdx + rcx + 8]
cvtsd2ss xmm2, xmm0
cvtsd2ss xmm3, xmm1
all_branches 0
all_branches 1
all_branches 2
add ecx, 16
cmp ecx, 16 * 6
jne .next
hlt

align 16
.data:
dq 1.0, 2.0
dq 2.0, 1.0
dq 3.0, 3.0
dq __float64__(__QNaN__), 1.0
dq 1.0, __float64__(__QNaN__)
dq -0.0, 0.0
