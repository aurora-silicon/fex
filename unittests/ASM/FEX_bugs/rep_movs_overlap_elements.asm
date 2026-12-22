%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x1312111013121110",
    "R11": "0x0000000000000000",
    "R12": "0x0000000000000000",
    "R13": "0x0000000000000000",
    "R14": "0x0000000000000000",
    "R15": "0x0000000000000000"
  }
}
%endif

; FEX compared the distance of the two buffers in bytes with a count of elements. Overlapping copies of words, dwords and qwords were done
; as if the buffers were apart when the distance was at least the count but less than the size.
; Every copy is compared with a loop of single string instructions.

%macro fill 0
  mov rdx, 0xe000_0000
  cld
  lea rdi, [rdx]
  lea rsi, [rel .init]
  mov ecx, 128 / 8
%%again:
  movsq
  loop %%again
%endmacro

; check <instruction suffix>, <count>, <source offset>, <destination offset>, <cld or std>, <result register>
%macro check 6
  fill
  lea rsi, [rdx + %3]
  lea rdi, [rdx + %4]
  mov ecx, %2
  %5
  rep movs%1
  cld
  ; keep the result
  lea rsi, [rdx]
  lea rdi, [rdx + 128]
  mov ecx, 128 / 8
%%save:
  movsq
  loop %%save
  fill
  lea rsi, [rdx + %3]
  lea rdi, [rdx + %4]
  mov ecx, %2
  %5
%%single:
  movs%1
  loop %%single
  cld
  xor %6, %6
  lea rsi, [rdx]
  lea rdi, [rdx + 128]
  mov ecx, 128 / 8
%%cmp:
  mov rax, [rsi]
  xor rax, [rdi]
  or %6, rax
  add rsi, 8
  add rdi, 8
  loop %%cmp
%endmacro

  ; Forward, the destination is less than one element or a few elements after the source
  check q, 2, 16, 20, cld, r11
  check q, 3, 16, 24, cld, r12
  check d, 4, 16, 21, cld, r13
  check w, 5, 16, 23, cld, r14
  ; Backward
  check q, 2, 40, 44, std, r15
  check q, 3, 40, 48, std, rbx
  or r15, rbx
  check q, 3, 48, 40, std, rbx
  or r15, rbx
  check d, 4, 40, 45, std, rbx
  or r15, rbx
  check w, 5, 40, 33, std, rbx
  or r15, rbx
  check q, 4, 16, 48, cld, rbx
  or r15, rbx
  check q, 6, 16, 48, cld, rbx
  or r15, rbx

  ; One case with the expected bytes
  fill
  lea rsi, [rdx + 16]
  lea rdi, [rdx + 20]
  mov ecx, 2
  rep movsq
  mov rax, [rdx + 16]
  hlt

align 16
.init:
%assign i 0
%rep 128
  db i
%assign i i+1
%endrep
