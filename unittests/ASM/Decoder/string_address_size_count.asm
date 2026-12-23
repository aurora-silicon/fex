%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x0000000000000002",
    "RBX": "0x0000000010000003",
    "RDX": "0x0000000000000001",
    "RBP": "0x0000000010000003",
    "R8":  "0x0000000010000103",
    "R9":  "0x0000000000000000",
    "R10": "0x0000000010000004",
    "R11": "0x1234567800000000",
    "R12": "0x1234567810000000",
    "R13": "0x1234567810000100"
  },
  "MemoryRegions": {
    "0x10000000": "0x1000"
  }
}
%endif

; With the address size prefix, repeated string instructions count with ECX. Writing it clears the upper half of RCX.
; If ECX is 0, nothing is written at all.
mov ebx, 0x10000000
mov dword [rbx], 0x44414141
mov dword [rbx + 0x100], 0x44424141
cld

jmp .test
.test:

; Stops after the third of 5 characters, because it isn't AL
mov al, 0x41
mov byte [rbx + 2], 0x42
mov rdi, 0x1234567810000000
mov rcx, 0x1234567800000005
a32 repe scasb
mov rsi, rcx
mov rbp, rdi
mov byte [rbx + 2], 0x41

mov r14, rsi
mov rsi, 0x1234567810000000
mov rdi, 0x1234567810000100
mov rcx, 0x1234567800000004
a32 repe cmpsb
mov rdx, rcx
mov r15, rsi
mov r8, rdi

mov rsi, 0x1234567810000000
mov rcx, 0x1234567800000004
a32 rep lodsb
mov r9, rcx
mov r10, rsi

; A count of 0
mov rsi, 0x1234567810000000
mov rdi, 0x1234567810000100
mov rcx, 0x1234567800000000
a32 rep movsb
a32 rep stosb
a32 rep lodsb
a32 repe cmpsb
a32 repne scasb
mov r11, rcx
mov r12, rsi
mov r13, rdi

mov rax, r14
mov rbx, r15
hlt
