%ifdef CONFIG
{
  "RegData": {
    "RAX": "0x00006786cfd7ce59",
    "RDX": "0x0"
  }
}
%endif

; Changes the code after the padding, once from outside and once from the function that returns to it.
%define WRITE_CODE
%include "../Multiblock/CallReturnPadding.asm"
