%ifdef CONFIG
{
  "RegData": {
    "RAX": "138"
  }
}
%endif

; Like CodeBufferOverflow.asm, but with functions of many sizes. FEX compiles each of them a second time once its code doesn't fit in the
; buffer. That has to work wherever the space runs out: in the code of the blocks, in what follows them, and in the table of guest
; addresses at the end. The table is large here because each load has an entry.

mov rsp, 0xe8000000

; Zero, but FEX doesn't know that.
mov rdx, [rel zero]
mov rax, 0

%assign i 8
%rep 138
call function_ %+ i
%assign i i+1
%endrep

hlt

align 8
zero:
dq 0

%assign i 8
%rep 138
function_ %+ i:
  test rdx, rdx
  jz .done

  ; None of these is executed. The copies need much more space than FEX expects, the loads less.
  %rep 200
  mov ebx, [rsi]
  %endrep
  %rep i
  mov rcx, rdx
  rep movsq
  %endrep

  .done:
  add rax, 1
  ret
%assign i i+1
%endrep
