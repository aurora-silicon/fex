%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0"
  }
}
%endif

; On some CPUs, a 256-bit load becomes two single loads instead of an ldp q. Those can't reach below -256, so this checks the whole range of
; ldp q, from -1024 to 1008.

%macro CHECK_LOAD 1
  vmovups ymm0, [rbx + %1]
  vmovups [rel result], ymm0
%assign i 0
%rep 4
  mov rcx, [rbx + %1 + i * 8]
  xor rcx, [rel result + i * 8]
  or rax, rcx
%assign i i + 1
%endrep
%endmacro

; Each quadword gets its own value.
lea rdi, [rel data]
mov rax, 0x0101010101010101
mov rdx, 0x0123456789abcdef
mov ecx, (1024 + 1008 + 32) / 8
.fill:
  mov [rdi], rax
  add rax, rdx
  add rdi, 8
  dec ecx
  jnz .fill

lea rbx, [rel data + 1024]
xor eax, eax
CHECK_LOAD -1024
CHECK_LOAD -272
CHECK_LOAD -256
CHECK_LOAD -240
CHECK_LOAD -16
CHECK_LOAD 0
CHECK_LOAD 16
CHECK_LOAD 240
CHECK_LOAD 1008

hlt

align 32
result: times 32 db 0
data: times 1024 + 1008 + 32 db 0
