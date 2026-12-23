%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x1111111122222222"
  }
}
%endif

; A retpoline thunk on another page than its caller, also if pages have 16 KB.
; The caller changes the thunk's register and calls it without anything in between that would end its own translation.

mov rsp, 0xe000_8000
lea rsi, [rel thunk.tail]
lea r11, [rel first]
lea r10, [rel second]

mov ebp, 2
xor eax, eax
again:
; The first time around, this stores what is there already.
mov edx, [rsi]
mov ecx, 0x2414894C ; mov [rsp], r10
cmp ebp, 1
cmove edx, ecx

mov [rsi], edx
call thunk
shl rax, 32
or rax, r8

dec ebp
jnz again

hlt

first:
mov r8d, 0x11111111
ret

second:
mov r8d, 0x22222222
ret

align 32768
thunk:
call .tail
.spin:
pause
lfence
jmp .spin
.tail: ; At thunk + 12, so the store is aligned.
mov [rsp], r11 ; 4C 89 1C 24
ret
