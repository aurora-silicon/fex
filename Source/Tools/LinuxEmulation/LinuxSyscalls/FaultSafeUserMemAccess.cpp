// SPDX-License-Identifier: MIT
#include "ArchHelpers/MContext.h"
#include "LinuxSyscalls/Syscalls.h"

#include <cerrno>
#include <cstring>

namespace FEX::HLE::FaultSafeUserMemAccess {
#ifdef ARCHITECTURE_arm64
__attribute__((naked)) size_t CopyFromUser(void* Dest, const void* Src, size_t Size) {
  __asm volatile(R"(
  // Early exit if a memcpy of size zero.
  cbz x2, 2f;

  1:
  .globl CopyFromUser_FaultInst
  .hidden CopyFromUser_FaultInst
  CopyFromUser_FaultInst:
    ldrb w3, [x1], 1; // <- This line can fault.
    strb w3, [x0], 1;
    sub x2, x2, 1;
    cbnz x2, 1b;
2:
    mov x0, 0;
    ret;
  )" ::
                   : "memory");
}

__attribute__((naked)) size_t CopyToUser(void* Dest, const void* Src, size_t Size) {
  __asm volatile(R"(
  // Early exit if a memcpy of size zero.
  cbz x2, 2f;

  1:
    ldrb w3, [x1], 1;
  .globl CopyToUser_FaultInst
  .hidden CopyToUser_FaultInst
  CopyToUser_FaultInst:
    strb w3, [x0], 1; // <- This line can fault.
    sub x2, x2, 1;
    cbnz x2, 1b;
2:
    mov x0, 0;
    ret;
  )" ::
                   : "memory");
}

extern "C" uint64_t CopyFromUser_FaultInst;
void* const CopyFromUser_FaultLocation = &CopyFromUser_FaultInst;

extern "C" uint64_t CopyToUser_FaultInst;
void* const CopyToUser_FaultLocation = &CopyToUser_FaultInst;

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED && defined(ARCHITECTURE_arm64)
__attribute__((naked)) static bool VerifyIsReadableImpl(const void* Src, size_t Size) {
  __asm volatile(R"(
  // Early exit if size is zero.
  cbz x1, 2f;

  1:
  .globl UserReadable_FaultInst
  .hidden UserReadable_FaultInst
  UserReadable_FaultInst:
  ldrb wzr, [x0], 1; // <- This line can fault.
  sub x1, x1, 1;
  cbnz x1, 1b;

  2:
  mov x0, 1;
  ret;
  )" ::
                   : "memory");
}

__attribute__((naked)) static bool VerifyIsOnlyWritable(void* Src, size_t Size) {
  __asm volatile(R"(
  // Early exit if size is zero.
  cbz x1, 2f;

  1:
  ldrb w2, [x0];
  .globl UserWritable_FaultInst
  .hidden UserWritable_FaultInst
  UserWritable_FaultInst:
  strb w2, [x0], 1; // <- This line can fault.

  sub x1, x1, 1;
  cbnz x1, 1b;

  2:
  mov x0, 1;
  ret;
  )" ::
                   : "memory");
}

__attribute__((naked)) static bool VerifyIsStringReadableMaxSizeImpl(const char* Src, size_t MaxSize) {
  __asm volatile(R"(
  1:
  cbz x1, 2f;

  .globl UserStringReadable_FaultInst
  .hidden UserStringReadable_FaultInst
  UserStringReadable_FaultInst:
  ldrb w2, [x0], 1; //< This line can fault.
  sub x1, x1, 1;
  cbnz x2, 1b;

  2:
  mov x0, 1;
  ret;
  )" ::
                   : "memory");
}

void VerifyIsReadable(const void* Src, size_t Size) {
  LOGMAN_THROW_A_FMT(VerifyIsReadableImpl(Src, Size), "EFAULT needs readable!");
}

void VerifyIsStringReadable(const char* Src) {
  LOGMAN_THROW_A_FMT(VerifyIsStringReadableMaxSizeImpl(Src, ~0ULL), "EFAULT needs string readable!");
}

void VerifyIsStringReadableMaxSize(const char* Src, size_t MaxSize) {
  LOGMAN_THROW_A_FMT(VerifyIsStringReadableMaxSizeImpl(Src, MaxSize), "EFAULT needs string readable!");
}

void VerifyIsReadableOrNull(const void* Src, size_t Size) {
  if (Src == nullptr) {
    return;
  }

  LOGMAN_THROW_A_FMT(VerifyIsReadableImpl(Src, Size), "EFAULT needs readable!");
}

void VerifyIsWritable(void* Src, size_t Size) {
  ///< Checking if writable needs to check if readable first.
  VerifyIsReadable(Src, Size);

  LOGMAN_THROW_A_FMT(VerifyIsOnlyWritable(Src, Size), "EFAULT needs writable!");
}

void VerifyIsWritableOrNull(void* Src, size_t Size) {
  if (Src == nullptr) {
    return;
  }

  ///< Checking if writable needs to check if readable first.
  VerifyIsReadable(Src, Size);
  LOGMAN_THROW_A_FMT(VerifyIsOnlyWritable(Src, Size), "EFAULT needs writable!");
}

extern "C" uint64_t UserReadable_FaultInst;
void* const UserReadable_FaultLocation = &UserReadable_FaultInst;

extern "C" uint64_t UserWritable_FaultInst;
void* const UserWritable_FaultLocation = &UserWritable_FaultInst;

extern "C" uint64_t UserStringReadable_FaultInst;
void* const UserStringReadable_FaultLocation = &UserStringReadable_FaultInst;
#endif

FaultKind ClassifyFaultLocation(uint64_t PC) {
  const void* PCPtr = reinterpret_cast<void*>(PC);
  if (PCPtr == CopyFromUser_FaultLocation) {
    return FaultKind::CopyFromUser;
  }
  if (PCPtr == CopyToUser_FaultLocation) {
    return FaultKind::CopyToUser;
  }
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED && defined(ARCHITECTURE_arm64)
  if (PCPtr == UserReadable_FaultLocation || PCPtr == UserStringReadable_FaultLocation) {
    return FaultKind::VerifyRead;
  }
  if (PCPtr == UserWritable_FaultLocation) {
    return FaultKind::VerifyWrite;
  }
#endif
  return FaultKind::None;
}

static bool RedirectFaultToEFAULT(void* UContext, FaultKind Kind) {
  if (Kind == FaultKind::CopyFromUser || Kind == FaultKind::CopyToUser) {
    // Return from the subroutine, returning EFAULT.
    ArchHelpers::Context::SetArmReg(UContext, 0, EFAULT);
    ArchHelpers::Context::SetPc(UContext, ArchHelpers::Context::GetArmReg(UContext, 30));
    return true;
  }
  return false;
}

#elif defined(ARCHITECTURE_x86_64)
__attribute__((naked)) size_t CopyFromUser(void* Dest, const void* Src, size_t Size) {
  __asm volatile(R"(
  test %rdx, %rdx
  jz 2f
  1:
  .globl CopyFromUser_FaultInst
  .hidden CopyFromUser_FaultInst
  CopyFromUser_FaultInst:
    movb (%rsi), %al
    movb %al, (%rdi)
    inc %rsi
    inc %rdi
    dec %rdx
    jnz 1b
  2:
    xor %eax, %eax
  .globl CopyFromUser_FaultRet
  .hidden CopyFromUser_FaultRet
  CopyFromUser_FaultRet:
    ret
  )");
}

__attribute__((naked)) size_t CopyToUser(void* Dest, const void* Src, size_t Size) {
  __asm volatile(R"(
  test %rdx, %rdx
  jz 2f
  1:
    movb (%rsi), %al
  .globl CopyToUser_FaultInst
  .hidden CopyToUser_FaultInst
  CopyToUser_FaultInst:
    movb %al, (%rdi)
    inc %rsi
    inc %rdi
    dec %rdx
    jnz 1b
  2:
    xor %eax, %eax
  .globl CopyToUser_FaultRet
  .hidden CopyToUser_FaultRet
  CopyToUser_FaultRet:
    ret
  )");
}

extern "C" uint8_t CopyFromUser_FaultInst;
extern "C" uint8_t CopyFromUser_FaultRet;
extern "C" uint8_t CopyToUser_FaultInst;
extern "C" uint8_t CopyToUser_FaultRet;

FaultKind ClassifyFaultLocation(uint64_t PC) {
  const void* PCPtr = reinterpret_cast<void*>(PC);
  if (PCPtr == &CopyFromUser_FaultInst) {
    return FaultKind::CopyFromUser;
  }
  if (PCPtr == &CopyToUser_FaultInst) {
    return FaultKind::CopyToUser;
  }
  return FaultKind::None;
}

static bool RedirectFaultToEFAULT(void* UContext, FaultKind Kind) {
  if (Kind == FaultKind::CopyFromUser) {
    ArchHelpers::Context::GetMContext(UContext)->gregs[REG_RAX] = EFAULT;
    ArchHelpers::Context::SetPc(UContext, reinterpret_cast<uint64_t>(&CopyFromUser_FaultRet));
    return true;
  }
  if (Kind == FaultKind::CopyToUser) {
    ArchHelpers::Context::GetMContext(UContext)->gregs[REG_RAX] = EFAULT;
    ArchHelpers::Context::SetPc(UContext, reinterpret_cast<uint64_t>(&CopyToUser_FaultRet));
    return true;
  }
  return false;
}

#else
size_t CopyFromUser(void* Dest, const void* Src, size_t Size) {
  std::memcpy(Dest, Src, Size);
  return 0;
}

size_t CopyToUser(void* Dest, const void* Src, size_t Size) {
  std::memcpy(Dest, Src, Size);
  return 0;
}

FaultKind ClassifyFaultLocation(uint64_t PC) {
  return FaultKind::None;
}

static bool RedirectFaultToEFAULT(void* UContext, FaultKind Kind) {
  return false;
}
#endif

bool TryHandleFault(void* UContext) {
  const auto Kind = ClassifyFaultLocation(ArchHelpers::Context::GetPc(UContext));
  if (Kind == FaultKind::VerifyRead || Kind == FaultKind::VerifyWrite) {
    ERROR_AND_DIE_FMT("Received invalid data to syscall. Crashing now!");
  }
  return RedirectFaultToEFAULT(UContext, Kind);
}
} // namespace FEX::HLE::FaultSafeUserMemAccess
