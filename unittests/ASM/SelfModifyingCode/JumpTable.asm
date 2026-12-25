%ifdef CONFIG
{
  "RegData": {
    "R15": "0x43a14e81d9a6f4c0"
  }
}
%endif

; Changes the code of cases, which became part of the loop's translation through the table alone.
%define WRITE_CODE
%include "../Multiblock/JumpTable.asm"
