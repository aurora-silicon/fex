%ifdef CONFIG
{
  "RegData": {
    "XMM0": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM1": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM2": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM3": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM4": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM5": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM6": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM7": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM8": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM9": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM10": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM11": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM12": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM13": ["0xffffffff3fc00000", "0xffffffffffffffff"],
    "XMM14": ["0x000000003fc00000", "0x0000000000000000"],
    "XMM15": ["0x0000000000000000", "0x0000000000000000"]
  }
}
%endif

; The JIT drops the insert of a scalar move if the upper bits of the destination are known to be zero. The table for that
; didn't have room for the values that an earlier fold adds, like the comparisons with zero below. What it read for them came from
; the code that was translated before. There is a unit test for the pass that doesn't depend on where those values end up.

lea rdx, [rel .data]
mov rsp, 0xe0001000

; A long loop that leaves "the upper bits are zero" at many places of the table.
mov ecx, 2
.fill:
%rep 40
%assign i 0
%rep 8
movss xmm %+ i, [rdx + 4 * i]
%assign i i+1
%endrep
%endrep
movss xmm0, xmm1
dec ecx
jnz .fill

; Continue in code that is translated on its own.
lea rax, [rel .compare]
push rax
ret

.compare:
movss xmm14, [rdx]
%assign i 0
%rep 14
movss xmm %+ i, [rdx + 4 * i]
%assign i i+1
%endrep
; Nothing may access memory from here to the last comparison, as the fold forgets the zero in XMM15 then.
pxor xmm15, xmm15
%assign i 0
%rep 14
pcmpeqd xmm %+ i, xmm15
%assign i i+1
%endrep
test ecx, ecx
jz .insert
inc ecx
.insert:
%assign i 0
%rep 14
movss xmm %+ i, xmm14
%assign i i+1
%endrep

hlt

align 16
.data:
dd 1.5, 2.25, -3.0, 7.0, 0.5, -1.25, 9.0, 4.0, 2.0, 3.0, 5.0, 6.0, 8.0, 10.0
