%ifdef CONFIG
{
  "HostFeatures": ["AVX"],
  "RegData": {
    "RAX": "0x0"
  }
}
%endif

; Verify AVX128 VTESTPS / VTESTPD (128-bit and 256-bit) umaxp/uzp2 reduction
; and self-test fast path across all lanes, dirty non-sign payloads, all 4
; (ZF, CF) combinations, memory sources, and full EFLAGS (OF=SF=AF=PF=0).

mov rsp, 0xe0000800
xor r15, r15 ; error mask (must stay 0)

; Helper macro: pollute OF/SF/ZF/AF/PF/CF (0x8d5), run instr, check masked flags == %1
; Usage: check_flags expected_flags, error_bit, instr...
%macro prep_dirty_flags 0
  pushfq
  or qword [rsp], 0x8d5
  popfq
%endmacro

%macro verify_flags 2
  pushfq
  pop rax
  and rax, 0x8d5
  cmp rax, %1
  je %%ok
  or r15, %2
%%ok:
%endmacro

; -------------------------------------------------------------------
; 1. VTESTPS 128-bit & 256-bit self-test (every lane + dirty 0x7fffffff)
; -------------------------------------------------------------------
; All sign bits clear, dirty lower 31 bits = 0x7fffffff -> ZF=1, CF=1 (0x41)
mov eax, 0x7fffffff
mov rcx, 0
.fill_pos32:
  mov [rsp + rcx*4], eax
  inc rcx
  cmp rcx, 8
  jl .fill_pos32

vmovups xmm0, [rsp]
prep_dirty_flags
vtestps xmm0, xmm0
verify_flags 0x41, (1 << 0)

vmovups ymm0, [rsp]
prep_dirty_flags
vtestps ymm0, ymm0
verify_flags 0x41, (1 << 1)

; Toggle each of the 4 lanes in 128-bit self-test -> ZF=0, CF=1 (0x01)
xor rcx, rcx
.loop_self_ps128:
  mov dword [rsp + rcx*4], 0x80000000
  vmovups xmm0, [rsp]
  prep_dirty_flags
  vtestps xmm0, xmm0
  verify_flags 0x01, (1 << 2)
  mov dword [rsp + rcx*4], 0x7fffffff
  inc rcx
  cmp rcx, 4
  jl .loop_self_ps128

; Toggle each of the 8 lanes in 256-bit self-test -> ZF=0, CF=1 (0x01)
xor rcx, rcx
.loop_self_ps256:
  mov dword [rsp + rcx*4], 0x80000000
  vmovups ymm0, [rsp]
  prep_dirty_flags
  vtestps ymm0, ymm0
  verify_flags 0x01, (1 << 3)
  mov dword [rsp + rcx*4], 0x7fffffff
  inc rcx
  cmp rcx, 8
  jl .loop_self_ps256

; -------------------------------------------------------------------
; 2. VTESTPD 128-bit & 256-bit self-test (every lane + dirty lower 63 bits)
; -------------------------------------------------------------------
mov rax, 0x7fffffffffffffff
mov [rsp + 0], rax
mov [rsp + 8], rax
mov [rsp + 16], rax
mov [rsp + 24], rax

vmovupd xmm0, [rsp]
prep_dirty_flags
vtestpd xmm0, xmm0
verify_flags 0x41, (1 << 4)

vmovupd ymm0, [rsp]
prep_dirty_flags
vtestpd ymm0, ymm0
verify_flags 0x41, (1 << 5)

; Toggle each of the 2 lanes in 128-bit self-test -> ZF=0, CF=1 (0x01)
mov rbx, 0x8000000000000000
xor rcx, rcx
.loop_self_pd128:
  mov [rsp + rcx*8], rbx
  vmovupd xmm0, [rsp]
  prep_dirty_flags
  vtestpd xmm0, xmm0
  verify_flags 0x01, (1 << 6)
  mov [rsp + rcx*8], rax
  inc rcx
  cmp rcx, 2
  jl .loop_self_pd128

; Toggle each of the 4 lanes in 256-bit self-test -> ZF=0, CF=1 (0x01)
xor rcx, rcx
.loop_self_pd256:
  mov [rsp + rcx*8], rbx
  vmovupd ymm0, [rsp]
  prep_dirty_flags
  vtestpd ymm0, ymm0
  verify_flags 0x01, (1 << 7)
  mov [rsp + rcx*8], rax
  inc rcx
  cmp rcx, 4
  jl .loop_self_pd256

; -------------------------------------------------------------------
; 3. VTESTPS 128-bit & 256-bit general (all 4 (ZF, CF) states + per-lane)
; -------------------------------------------------------------------
; Buffer A at [rsp + 0..31], Buffer B at [rsp + 32..63]
mov eax, 0x7fffffff
xor rcx, rcx
.fill_ab_ps:
  mov [rsp + rcx*4], eax
  mov [rsp + 32 + rcx*4], eax
  inc rcx
  cmp rcx, 8
  jl .fill_ab_ps

; State (ZF=1, CF=1): both all positive with dirty bits
vmovups xmm0, [rsp]
vmovups xmm1, [rsp + 32]
prep_dirty_flags
vtestps xmm0, xmm1
verify_flags 0x41, (1 << 8)

vmovups ymm0, [rsp]
vmovups ymm1, [rsp + 32]
prep_dirty_flags
vtestps ymm0, ymm1
verify_flags 0x41, (1 << 9)

; Per-lane check: only Src2[lane] negative -> ZF=1, CF=0 (0x40);
; both Src1[lane] and Src2[lane] negative -> ZF=0, CF=1 (0x01);
; only Src1[lane] negative -> ZF=1, CF=1 (0x41).
xor rcx, rcx
.loop_gen_ps256:
  ; Only Src2[lane] has sign bit -> ZF=1, CF=0 (0x40)
  mov dword [rsp + 32 + rcx*4], 0x80000000
  vmovups ymm0, [rsp]
  vmovups ymm1, [rsp + 32]
  prep_dirty_flags
  vtestps ymm0, ymm1
  verify_flags 0x40, (1 << 10)
  ; Also memory operand
  prep_dirty_flags
  vtestps ymm0, [rsp + 32]
  verify_flags 0x40, (1 << 11)

  ; Both Src1[lane] and Src2[lane] have sign bit -> ZF=0, CF=1 (0x01)
  mov dword [rsp + rcx*4], 0xffffffff
  vmovups ymm0, [rsp]
  prep_dirty_flags
  vtestps ymm0, ymm1
  verify_flags 0x01, (1 << 12)

  ; Only Src1[lane] has sign bit -> ZF=1, CF=1 (0x41)
  mov dword [rsp + 32 + rcx*4], 0x7fffffff
  vmovups ymm1, [rsp + 32]
  prep_dirty_flags
  vtestps ymm0, ymm1
  verify_flags 0x41, (1 << 13)

  ; Restore
  mov dword [rsp + rcx*4], 0x7fffffff
  inc rcx
  cmp rcx, 8
  jl .loop_gen_ps256

; State (ZF=0, CF=0): 128-bit and cross-half 256-bit
; 128-bit: lane 0 both negative (ZF=0), lane 3 only Src2 negative (CF=0)
mov dword [rsp + 0], 0x80000000
mov dword [rsp + 32 + 0], 0x80000000
mov dword [rsp + 32 + 12], 0x80000000
vmovups xmm0, [rsp]
vmovups xmm1, [rsp + 32]
prep_dirty_flags
vtestps xmm0, xmm1
verify_flags 0x00, (1 << 14)
prep_dirty_flags
vtestps xmm0, [rsp + 32]
verify_flags 0x00, (1 << 15)

; 256-bit cross-half: low lane 1 triggers ZF=0, high lane 7 triggers CF=0
mov dword [rsp + 0], 0x7fffffff
mov dword [rsp + 32 + 0], 0x7fffffff
mov dword [rsp + 32 + 12], 0x7fffffff
mov dword [rsp + 4], 0x80000000
mov dword [rsp + 32 + 4], 0x80000000
mov dword [rsp + 32 + 28], 0x80000000
vmovups ymm0, [rsp]
vmovups ymm1, [rsp + 32]
prep_dirty_flags
vtestps ymm0, ymm1
verify_flags 0x00, (1 << 16)

; 256-bit cross-half swapped: high lane 6 triggers ZF=0, low lane 2 triggers CF=0
mov dword [rsp + 4], 0x7fffffff
mov dword [rsp + 32 + 4], 0x7fffffff
mov dword [rsp + 32 + 28], 0x7fffffff
mov dword [rsp + 24], 0x80000000
mov dword [rsp + 32 + 24], 0x80000000
mov dword [rsp + 32 + 8], 0x80000000
vmovups ymm0, [rsp]
vmovups ymm1, [rsp + 32]
prep_dirty_flags
vtestps ymm0, ymm1
verify_flags 0x00, (1 << 17)

; -------------------------------------------------------------------
; 4. VTESTPD 128-bit & 256-bit general (all 4 (ZF, CF) states + per-lane)
; -------------------------------------------------------------------
mov rax, 0x7fffffffffffffff
xor rcx, rcx
.fill_ab_pd:
  mov [rsp + rcx*8], rax
  mov [rsp + 32 + rcx*8], rax
  inc rcx
  cmp rcx, 4
  jl .fill_ab_pd

vmovupd xmm0, [rsp]
vmovupd xmm1, [rsp + 32]
prep_dirty_flags
vtestpd xmm0, xmm1
verify_flags 0x41, (1 << 18)

vmovupd ymm0, [rsp]
vmovupd ymm1, [rsp + 32]
prep_dirty_flags
vtestpd ymm0, ymm1
verify_flags 0x41, (1 << 19)

mov rbx, 0x8000000000000000
xor rcx, rcx
.loop_gen_pd256:
  ; Only Src2[lane] negative -> ZF=1, CF=0 (0x40)
  mov [rsp + 32 + rcx*8], rbx
  vmovupd ymm0, [rsp]
  vmovupd ymm1, [rsp + 32]
  prep_dirty_flags
  vtestpd ymm0, ymm1
  verify_flags 0x40, (1 << 20)
  prep_dirty_flags
  vtestpd ymm0, [rsp + 32]
  verify_flags 0x40, (1 << 21)

  ; Both Src1[lane] and Src2[lane] negative -> ZF=0, CF=1 (0x01)
  mov [rsp + rcx*8], rbx
  vmovupd ymm0, [rsp]
  prep_dirty_flags
  vtestpd ymm0, ymm1
  verify_flags 0x01, (1 << 22)

  ; Only Src1[lane] negative -> ZF=1, CF=1 (0x41)
  mov [rsp + 32 + rcx*8], rax
  vmovupd ymm1, [rsp + 32]
  prep_dirty_flags
  vtestpd ymm0, ymm1
  verify_flags 0x41, (1 << 23)

  mov [rsp + rcx*8], rax
  inc rcx
  cmp rcx, 4
  jl .loop_gen_pd256

; 128-bit VTESTPD (ZF=0, CF=0): lane 0 both negative, lane 1 only Src2 negative
mov [rsp + 0], rbx
mov [rsp + 32 + 0], rbx
mov [rsp + 32 + 8], rbx
vmovupd xmm0, [rsp]
vmovupd xmm1, [rsp + 32]
prep_dirty_flags
vtestpd xmm0, xmm1
verify_flags 0x00, (1 << 24)
prep_dirty_flags
vtestpd xmm0, [rsp + 32]
verify_flags 0x00, (1 << 25)

; 256-bit cross-half VTESTPD (ZF=0, CF=0): high lane 3 -> ZF=0, low lane 0 -> CF=0
mov [rsp + 0], rax
mov [rsp + 32 + 8], rax
mov [rsp + 24], rbx
mov [rsp + 32 + 24], rbx
vmovupd ymm0, [rsp]
vmovupd ymm1, [rsp + 32]
prep_dirty_flags
vtestpd ymm0, ymm1
verify_flags 0x00, (1 << 26)

; -------------------------------------------------------------------
; 5. 128-bit forms ignore negative sign bits in upper 128-bit YMM halves
; -------------------------------------------------------------------
mov eax, 0x7fffffff
mov [rsp + 0], eax
mov [rsp + 4], eax
mov [rsp + 8], eax
mov [rsp + 12], eax
mov dword [rsp + 16], 0x80000000
mov dword [rsp + 20], 0x80000000
mov dword [rsp + 24], 0x80000000
mov dword [rsp + 28], 0x80000000
vmovups ymm0, [rsp]
vmovups ymm1, [rsp]

prep_dirty_flags
vtestps xmm0, xmm0
verify_flags 0x41, (1 << 27)

prep_dirty_flags
vtestps xmm0, xmm1
verify_flags 0x41, (1 << 28)

prep_dirty_flags
vtestpd xmm0, xmm0
verify_flags 0x41, (1 << 29)

prep_dirty_flags
vtestpd xmm0, xmm1
verify_flags 0x41, (1 << 30)

; -------------------------------------------------------------------
; 6. Conditional branch checks directly consuming NZCV (jnz/jc/jbe/ja)
; -------------------------------------------------------------------
mov rax, 0x7fffffffffffffff
mov rbx, 0x8000000000000000
mov [rsp + 0], rax
mov [rsp + 8], rax
vmovupd xmm0, [rsp]
vtestpd xmm0, xmm0 ; ZF=1, CF=1
jnz .bad_branch
jnc .bad_branch

mov [rsp + 8], rbx
vmovupd xmm0, [rsp]
vtestpd xmm0, xmm0 ; ZF=0, CF=1
jz .bad_branch
jnc .bad_branch
jmp .done

.bad_branch:
  bts r15, 31

.done:
mov rax, r15
hlt
