%ifdef CONFIG
{
  "RegData": {
    "RAX": "0xfffffffffffff357",
    "RBX": "0x12345678f357def0",
    "R8": "0x1111111111111144"
  },
  "MemoryRegions": {
    "0x100000000": "4096"
  }
}
%endif

; FEX had a bug where it stopped at an assertion while it translated this loop. Only builds with assertions had it. The shift reads a part of
; what was just stored, and the only byte that is inserted into a register comes after it. FEX must not know anything about the values, so
; they come from memory.

mov rdi, 0x100000000
mov rax, 0x123456789abcdef0
mov [rdi + 24], rax
mov rax, 0x1111111111111111
mov [rdi + 16], rax
mov dword [rdi + 12], 0x44444444
mov rdx, [rdi + 24]
mov r8, [rdi + 16]

; Enough for FEX to translate the loop as a whole
mov ecx, 1000

.loop:
mov [rdi + 2], rdx
sar word [rdi + 4], 3
mov r8b, [rdi + 13]
dec ecx
jnz .loop

movsx rax, word [rdi + 4]
mov rbx, [rdi + 2]
hlt
