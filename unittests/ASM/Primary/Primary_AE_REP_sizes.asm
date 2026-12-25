%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0",
    "RBX": "0x2300"
  },
  "MemoryRegions": {
    "0xf0000000": "8192",
    "0xf0010000": "8192"
  }
}
%endif

; REPE and REPNE of SCAS and CMPS with many lengths and positions of the element that ends the loop, also around the end of a page.
; Single SCAS and CMPS instructions give the expected registers and flags. RAX collects every difference and RBX counts the cases.

%define FLAGS 0x8d5 ; OF, SF, ZF, AF, PF, CF

mov rsp, 0xe0009000
mov r11, 0xf0000000
mov r12, 0xf0010000
xor r15, r15
xor ebx, ebx
jmp start

; Fills the first region with 0x55 and the second one with the byte in AL.
fill:
  cld
  push rax
  mov al, 0x55
  mov rdi, r11
  mov ecx, 8192
  rep stosb
  pop rax
  mov rdi, r12
  mov ecx, 8192
  rep stosb
  ret

; RAX and RDX: RSI and RDI of the reference, R8: RCX of the reference, R9: its flags
; RSI, RDI, RCX: from the REP instruction, R10: its flags
check:
  xor rax, rsi
  or r15, rax
  xor rdx, rdi
  or r15, rdx
  xor r8, rcx
  or r15, r8
  xor r9, r10
  and r9, FLAGS
  or r15, r9
  inc rbx
  ret

; Runs both versions from the current R13 (offset) and R14 (count).
; %1: instruction, %2: REPE or REPNE, %3: branch that leaves the loop, %4: RAX
%macro run 4
  lea rsi, [r11 + r13]
  lea rdi, [r12 + r13]
%ifidni %4, compare
  add rdi, 3
%else
  mov rdi, rsi
  mov rax, %4
%endif
  push rsi
  push rdi

  mov rcx, r14
  cmp r11, r12
%%single:
  jrcxz %%done
  %1
  lea rcx, [rcx - 1]
  %3 %%done
  jmp %%single
%%done:
  pushfq
  pop r9
  mov r8, rcx
  mov rbp, rdi
  mov rdx, rsi

  pop rdi
  pop rsi
  mov rcx, r14
  cmp r11, r12
  %2 %1
  pushfq
  pop r10
  mov rax, rdx
  mov rdx, rbp
  call check
%endmacro

; %1: suffix, %2: element size, %3: register part of RAX
%macro test_size 3
  ; The first region is all 0x55 apart from one element with 0xAA. The second region equals the first one, or never does.
  mov al, 0x55
  call fill
  lea r8, [rel offsets]
%%offset:
  movzx r13d, word [r8]
  lea r9, [rel hits]
%%hit:
  movzx eax, byte [r9]
  lea rbp, [r13 + rax * %2]
  add rbp, r11
  mov rax, -0x5555555555555556
  mov [rbp], %3
  push r8
  push r9
  push rbp

  lea rax, [rel counts]
%%count:
  push rax
  movzx r14d, byte [rax]
  run scas%1, repe, jne, 0x5555555555555555
  run scas%1, repne, je, 0xaaaaaaaaaaaaaaaa
  run cmps%1, repe, jne, compare
  pop rax
  inc rax
  cmp byte [rax], 255
  jne %%count

  pop rbp
  pop r9
  pop r8
  mov rax, 0x5555555555555555
  mov [rbp], %3
  inc r9
  cmp byte [r9], 255
  jne %%hit
  add r8, 2
  cmp word [r8], 0xffff
  jne %%offset

  ; REPNE CMPS stops at the first equal element.
  mov al, 0xaa
  call fill
  lea r8, [rel offsets]
%%offset2:
  movzx r13d, word [r8]
  lea r9, [rel hits]
%%hit2:
  movzx eax, byte [r9]
  lea rbp, [r13 + rax * %2]
  add rbp, r11
  mov rax, -0x5555555555555556
  mov [rbp], %3
  push r8
  push r9
  push rbp

  lea rax, [rel counts]
%%count2:
  push rax
  movzx r14d, byte [rax]
  run cmps%1, repne, je, compare
  pop rax
  inc rax
  cmp byte [rax], 255
  jne %%count2

  pop rbp
  pop r9
  pop r8
  mov rax, 0x5555555555555555
  mov [rbp], %3
  inc r9
  cmp byte [r9], 255
  jne %%hit2
  add r8, 2
  cmp word [r8], 0xffff
  jne %%offset2

  ; The last element in front of an unmapped page ends the loop. The count claims that there is more.
  mov al, 0x55
  call fill
  mov rax, -0x5555555555555556
  mov [r11 + 8192 - %2], %3
%assign start 1
%rep 40
  mov rax, -0x5555555555555556
  lea rdi, [r11 + 8192 - %2 * start]
  mov rcx, -1
  repne scas%1
  setne al
  movzx eax, al
  or r15, rax
  add rcx, start + 1
  or r15, rcx
  sub rdi, r11
  sub rdi, 8192
  or r15, rdi

  lea rsi, [r11 + 8192 - %2 * start]
  lea rdi, [r12 + 8192 - %2 * start]
  mov rcx, -1
  repe cmps%1
  sete al
  movzx eax, al
  or r15, rax
  add rcx, start + 1
  or r15, rcx
  sub rsi, r11
  sub rsi, 8192
  or r15, rsi
  sub rdi, r12
  sub rdi, 8192
  or r15, rdi
%assign start start + 1
%endrep
%endmacro

start:
test_size b, 1, al
test_size w, 2, ax
test_size d, 4, eax
test_size q, 8, rax

mov rax, r15
hlt

align 2
offsets:
dw 0, 3800, 4048, 4079, 4081, 4090, 4096, 0xffff
hits:
db 0, 1, 7, 15, 16, 17, 32, 60, 255
counts:
db 0, 1, 2, 3, 9, 16, 17, 18, 33, 40, 255
