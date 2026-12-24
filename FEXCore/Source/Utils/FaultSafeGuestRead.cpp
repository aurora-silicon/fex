// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FaultSafeGuestRead.h>

#include <cstring>

namespace FEXCore::FaultSafeGuestRead {

#if defined(ARCHITECTURE_arm64)
// COFF has no visibility. Symbols aren't exported there unless they are listed.
#ifdef _WIN32
#define FAULT_LABEL(Name) ".globl " #Name "\n" #Name ":\n"
#else
#define FAULT_LABEL(Name) ".globl " #Name "\n.hidden " #Name "\n" #Name ":\n"
#endif

extern "C" {
extern uint8_t FEX_ReadGuestByte_FaultInst;
extern uint8_t FEX_CopyGuestBytes_Fault8;
extern uint8_t FEX_CopyGuestBytes_ByteLoop;
extern uint8_t FEX_CopyGuestBytes_Fault1;
extern uint8_t FEX_CopyGuestBytes_Done;
}

__attribute__((naked, used)) FEX_DEFAULT_VISIBILITY int32_t ReadGuestByte(const uint8_t* Src) {
  __asm volatile(R"(
    hint #34
  )" FAULT_LABEL(FEX_ReadGuestByte_FaultInst) R"(
    ldrb w0, [x0]
    ret
  )" ::
                   : "memory");
}

__attribute__((naked, used)) FEX_DEFAULT_VISIBILITY size_t CopyGuestBytes(void* Dst, const void* Src, size_t Size) {
  __asm volatile(R"(
    hint #34
    mov x4, #0
    cbz x2, FEX_CopyGuestBytes_Done

  1:
    cmp x2, #8
    b.lo FEX_CopyGuestBytes_ByteLoop
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault8) R"(
    ldr x3, [x1]
    add x1, x1, #8
    str x3, [x0], #8
    add x4, x4, #8
    sub x2, x2, #8
    b 1b

  )" FAULT_LABEL(FEX_CopyGuestBytes_ByteLoop) R"(
    cbz x2, FEX_CopyGuestBytes_Done
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault1) R"(
    ldrb w3, [x1]
    add x1, x1, #1
    strb w3, [x0], #1
    add x4, x4, #1
    sub x2, x2, #1
    cbnz x2, FEX_CopyGuestBytes_ByteLoop

  )" FAULT_LABEL(FEX_CopyGuestBytes_Done) R"(
    mov x0, x4
    ret
  )" ::
                   : "memory");
}

FEX_DEFAULT_VISIBILITY bool TryHandleFault(uint64_t& PC, uint64_t& X0, uint64_t LR) {
  if (PC == reinterpret_cast<uint64_t>(&FEX_ReadGuestByte_FaultInst)) {
    X0 = ~0ULL;
    PC = LR;
    return true;
  }
  if (PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault8)) {
    PC = reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_ByteLoop);
    return true;
  }
  if (PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault1)) {
    PC = reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Done);
    return true;
  }
  return false;
}

#undef FAULT_LABEL
#else

FEX_DEFAULT_VISIBILITY int32_t ReadGuestByte(const uint8_t* Src) {
  return *Src;
}

FEX_DEFAULT_VISIBILITY size_t CopyGuestBytes(void* Dst, const void* Src, size_t Size) {
  if (Size == 0) {
    return 0;
  }
  std::memcpy(Dst, Src, Size);
  return Size;
}

FEX_DEFAULT_VISIBILITY bool TryHandleFault(uint64_t& PC, uint64_t& X0, uint64_t LR) {
  return false;
}

#endif

} // namespace FEXCore::FaultSafeGuestRead
