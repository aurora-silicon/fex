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
extern uint8_t FEX_CopyGuestBytes_Fault64_0;
extern uint8_t FEX_CopyGuestBytes_Fault64_1;
extern uint8_t FEX_CopyGuestBytes_Fault32;
extern uint8_t FEX_CopyGuestBytes_Fault16;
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

// Uses only caller-saved registers common to AAPCS64, Windows ARM64, and ARM64EC (x0-x5, q0-q3).
// Wide loads never update Dst/Src/Size before completing, so a fault jumps straight to the byte
// loop with at most two faults total (one wide, one byte) and exact partial-copy accounting.
__attribute__((naked, used)) FEX_DEFAULT_VISIBILITY size_t CopyGuestBytes(void* Dst, const void* Src, size_t Size) {
  __asm volatile(R"(
    hint #34
    mov x5, x2
    cbz x2, FEX_CopyGuestBytes_Done
    cmp x2, #64
    b.lo 2f

  1:
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault64_0) R"(
    ldp q0, q1, [x1]
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault64_1) R"(
    ldp q2, q3, [x1, #32]
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    add x0, x0, #64
    add x1, x1, #64
    sub x2, x2, #64
    cmp x2, #64
    b.hs 1b
    cbz x2, FEX_CopyGuestBytes_Done

  2:
    tbz x2, #5, 3f
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault32) R"(
    ldp q0, q1, [x1]
    stp q0, q1, [x0], #32
    add x1, x1, #32
    sub x2, x2, #32

  3:
    tbz x2, #4, 4f
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault16) R"(
    ldr q0, [x1]
    str q0, [x0], #16
    add x1, x1, #16
    sub x2, x2, #16

  4:
    tbz x2, #3, FEX_CopyGuestBytes_ByteLoop
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault8) R"(
    ldr x3, [x1]
    str x3, [x0], #8
    add x1, x1, #8
    sub x2, x2, #8

  )" FAULT_LABEL(FEX_CopyGuestBytes_ByteLoop) R"(
    cbz x2, FEX_CopyGuestBytes_Done
  )" FAULT_LABEL(FEX_CopyGuestBytes_Fault1) R"(
    ldrb w3, [x1]
    strb w3, [x0], #1
    add x1, x1, #1
    sub x2, x2, #1
    cbnz x2, FEX_CopyGuestBytes_Fault1

  )" FAULT_LABEL(FEX_CopyGuestBytes_Done) R"(
    sub x0, x5, x2
    ret
  )" ::
                   : "memory");
}

FEX_DEFAULT_VISIBILITY bool TryHandleFault(uint64_t& PC, uint64_t& X0, uint64_t LR) {
  if (PC == reinterpret_cast<uint64_t>(&FEX_ReadGuestByte_FaultInst)) [[unlikely]] {
    X0 = ~0ULL;
    PC = LR;
    return true;
  }
  const uint64_t CopyStart = reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault64_0);
  const uint64_t CopyEnd = reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Done);
  if (PC < CopyStart || PC >= CopyEnd) [[likely]] {
    return false;
  }
  if (PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault64_0) || PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault64_1) ||
      PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault32) || PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault16) ||
      PC == reinterpret_cast<uint64_t>(&FEX_CopyGuestBytes_Fault8)) {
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
