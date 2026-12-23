// SPDX-License-Identifier: MIT
#include <FEXCore/Utils/FaultSafeGuestRead.h>

#include <cstring>

namespace FEXCore::FaultSafeGuestRead {

#if defined(ARCHITECTURE_arm64) && !defined(_WIN32)
extern "C" {
extern uint8_t FEX_ReadGuestByte_FaultInst;
extern uint8_t FEX_CopyGuestBytes_Fault8;
extern uint8_t FEX_CopyGuestBytes_ByteLoop;
extern uint8_t FEX_CopyGuestBytes_Fault1;
extern uint8_t FEX_CopyGuestBytes_Done;
extern uint8_t FEX_CopyGuest16Bytes_FaultInst;
}

__attribute__((naked, used)) FEX_DEFAULT_VISIBILITY int32_t ReadGuestByte(const uint8_t* Src) {
  __asm volatile(R"(
    hint #34
  .globl FEX_ReadGuestByte_FaultInst
  .hidden FEX_ReadGuestByte_FaultInst
  FEX_ReadGuestByte_FaultInst:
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
  .globl FEX_CopyGuestBytes_Fault8
  .hidden FEX_CopyGuestBytes_Fault8
  FEX_CopyGuestBytes_Fault8:
    ldr x3, [x1]
    add x1, x1, #8
    str x3, [x0], #8
    add x4, x4, #8
    sub x2, x2, #8
    b 1b

  .globl FEX_CopyGuestBytes_ByteLoop
  .hidden FEX_CopyGuestBytes_ByteLoop
  FEX_CopyGuestBytes_ByteLoop:
    cbz x2, FEX_CopyGuestBytes_Done
  .globl FEX_CopyGuestBytes_Fault1
  .hidden FEX_CopyGuestBytes_Fault1
  FEX_CopyGuestBytes_Fault1:
    ldrb w3, [x1]
    add x1, x1, #1
    strb w3, [x0], #1
    add x4, x4, #1
    sub x2, x2, #1
    cbnz x2, FEX_CopyGuestBytes_ByteLoop

  .globl FEX_CopyGuestBytes_Done
  .hidden FEX_CopyGuestBytes_Done
  FEX_CopyGuestBytes_Done:
    mov x0, x4
    ret
  )" ::
                   : "memory");
}

__attribute__((naked, used)) FEX_DEFAULT_VISIBILITY bool CopyGuest16Bytes(void* Dst, const void* Src) {
  __asm volatile(R"(
    hint #34
  .globl FEX_CopyGuest16Bytes_FaultInst
  .hidden FEX_CopyGuest16Bytes_FaultInst
  FEX_CopyGuest16Bytes_FaultInst:
    ldp x2, x3, [x1]
    stp x2, x3, [x0]
    mov w0, #1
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
  if (PC == reinterpret_cast<uint64_t>(&FEX_CopyGuest16Bytes_FaultInst)) {
    X0 = 0;
    PC = LR;
    return true;
  }
  return false;
}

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

FEX_DEFAULT_VISIBILITY bool CopyGuest16Bytes(void* Dst, const void* Src) {
  std::memcpy(Dst, Src, 16);
  return true;
}

FEX_DEFAULT_VISIBILITY bool TryHandleFault(uint64_t& PC, uint64_t& X0, uint64_t LR) {
  return false;
}

#endif

} // namespace FEXCore::FaultSafeGuestRead
