%ifdef CONFIG
{
  "RegData": {
    "RAX": "0",
    "RBX": "0"
  }
}
%endif

; FEX-Emu had a bug where a pop to FS or GS only replaced the lower half of the base. The upper half of a base from wrfsbase or arch_prctl
; stayed.

mov rsp, 0xe000_1000

rdfsbase r14
rdgsbase r15

mov rax, 0x0000434445464748
wrfsbase rax
wrgsbase rax

; The data segment of Linux. Its base is zero.
push 0x2b
pop fs
push 0x2b
pop gs

rdfsbase rax
rdgsbase rbx

wrfsbase r14
wrgsbase r15

hlt
