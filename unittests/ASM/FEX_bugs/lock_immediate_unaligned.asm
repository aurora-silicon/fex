%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x55667788",
    "RBX": "0x55667789",
    "RCX": "0x55667787",
    "RDX": "0x5566778d",
    "RSI": "0x55667783",
    "RDI": "0x5566778c",
    "R8":  "0x55667700",
    "R9":  "0x55667777",
    "R10": "0x1122334455667788",
    "R11": "0x1122334455667789",
    "R12": "0x7789",
    "R13": "0x55667788"
  },
  "Env": { "FEX_HOSTFEATURES": "disableatomics" }
}
%endif

; Without LSE, FEX emulates an unaligned LOCK operation by decoding the LDAXR/STLXR loop that it faulted in.
; It didn't know the loops with an immediate, and stored a stale host register to memory.
; Every address crosses 16 bytes, so that it also faults on hosts with LSE2.

%macro lock_op 5 ; result, offset, size, value, instruction
  mov %3 [r15 + %2], %4
  lock %5
  xor r14d, r14d ; The flags are dead
  mov %1, %3 [r15 + %2]
%endmacro

mov r15, 0xe000_0000

lock_op eax, 14, dword, 0x55667788, {and dword [r15 + 14], -1}
lock_op ebx, 14, dword, 0x55667788, {inc dword [r15 + 14]}
lock_op ecx, 14, dword, 0x55667788, {dec dword [r15 + 14]}
lock_op edx, 14, dword, 0x55667788, {add dword [r15 + 14], 5}
lock_op esi, 14, dword, 0x55667788, {sub dword [r15 + 14], 5}
lock_op edi, 14, dword, 0x55667788, {or dword [r15 + 14], 4}
lock_op r8d, 14, dword, 0x55667788, {and dword [r15 + 14], -256}
lock_op r9d, 14, dword, 0x55667788, {xor dword [r15 + 14], 255}

mov rbp, 0x1122334455667788
lock_op r10, 60, qword, rbp, {and qword [r15 + 60], -1}
lock_op r11, 60, qword, rbp, {inc qword [r15 + 60]}

xor r12d, r12d
lock_op r12w, 15, word, 0x7788, {inc word [r15 + 15]}
lock_op r13d, 14, dword, 0x55667788, {or dword [r15 + 14], 0}

hlt
