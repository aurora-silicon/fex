// SPDX-License-Identifier: MIT
#pragma once

#include "UContext.h"

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>

#include <signal.h>
#include <string.h>
#ifndef _WIN32
#include <ucontext.h>
#endif
#include <stdint.h>
#include <type_traits>

namespace FEX::ArchHelpers::Context {
#ifndef _WIN32

enum ContextFlags : uint32_t {
  CONTEXT_FLAG_INJIT = (1U << 0),
  CONTEXT_FLAG_INDISPATCHER = (1U << 1),
  CONTEXT_FLAG_FPR_IN_UCONTEXT = (1U << 2),
  CONTEXT_FLAG_SYSCALL_TRAP = (1U << 3),
  // Interrupted by an asynchronous signal, which JIT code only takes where all guest state is in its registers and the context.
  CONTEXT_FLAG_EXACT_STATE = (1U << 4),
  // The interrupted code was going to leave its block, see ThreadStateObject::SignalInfo::LeaveBlock.
  CONTEXT_FLAG_LEAVE_BLOCK = (1U << 5),
  // ThreadStateObject::SignalInfo::SentFaultsAllowed of the interrupted code.
  CONTEXT_FLAG_SENT_FAULTS_ALLOWED = (1U << 6),
  // Don't go on with the interrupted JIT code, but enter it again.
  CONTEXT_FLAG_ENTER_AGAIN = (1U << 7),
};

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
constexpr uint64_t STACK_COOKIE_MAGIC = 0x4142434445464748ULL;
#endif

struct X86ContextBackup {
  // Host State
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  // During debug builds, insert a cookie on the stack.
  // This is useful for validation that the stack is trying to be restored from the correct location.
  // During stack restore, we ensure this is set to the value we expect.
  // If given an incorrect stack location, or corrupted stack then this cookie will be wrong.
  uint64_t StackCookie;
#endif
  // RIP and RSP is stored in GPRs here
  uint64_t GPRs[23];
  FEXCore::x86_64::_libc_fpstate FPRState;
  uint64_t sa_mask;
  uint64_t GuestSigMask;
  uint32_t InSyscallInfo;
  bool FaultToTopAndGeneratedException;

  // Guest state
  int Signal;
  uint32_t Flags;
  uint64_t OriginalRIP;
  uint32_t OriginalEFLAGS;

  // How far the interrupted JIT code had lowered the stack pointer.
  uint32_t BlockStackSize;
  uint64_t FPStateLocation;
  uint64_t UContextLocation;
  uint64_t SigInfoLocation;
  // CpuStateFrame::SeenCodeDrops when the signal arrived
  uint64_t SeenCodeDrops;
  FEXCore::Core::CPUState GuestState;
  static constexpr int RedZoneSize = 128;
};

struct ArmContextBackup {
  // Host State
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  uint64_t StackCookie;
#endif
  uint64_t GPRs[31];
  uint64_t PrevSP;
  uint64_t PrevPC;
  uint64_t PState;
  uint32_t FPSR;
  uint32_t FPCR;
  __uint128_t FPRs[32];
  uint64_t sa_mask;
  uint64_t GuestSigMask;
  uint32_t InSyscallInfo;
  bool FaultToTopAndGeneratedException;

  // Guest state
  int Signal;
  uint32_t Flags;
  uint64_t OriginalRIP;
  uint32_t OriginalEFLAGS;

  // How far the interrupted JIT code had lowered the stack pointer.
  uint32_t BlockStackSize;
  uint64_t FPStateLocation;
  uint64_t UContextLocation;
  uint64_t SigInfoLocation;
  // CpuStateFrame::SeenCodeDrops when the signal arrived
  uint64_t SeenCodeDrops;
  FEXCore::Core::CPUState GuestState;

  // Arm64 doesn't have a red zone
  static constexpr int RedZoneSize = 0;
};

static inline ucontext_t* GetUContext(void* ucontext) {
  ucontext_t* _context = (ucontext_t*)ucontext;
  return _context;
}

static inline mcontext_t* GetMContext(void* ucontext) {
  ucontext_t* _context = (ucontext_t*)ucontext;
  return &_context->uc_mcontext;
}

// If bit 55 is clear, the CPU ignores the top byte of an address, and the kernel removes it in fault_address.
static inline uint64_t WithoutIgnoredByte(uint64_t Address) {
  return Address & (1ULL << 55) ? Address : Address & ((1ULL << 56) - 1);
}

#ifdef ARCHITECTURE_arm64

constexpr uint32_t FPR_MAGIC = 0x46508001U;
constexpr uint32_t ESR1_MAGIC = 0x45535201U;

struct HostCTXHeader {
  uint32_t Magic;
  uint32_t Size;
};

struct HostFPRState {
  HostCTXHeader Head;
  uint32_t FPSR;
  uint32_t FPCR;
  __uint128_t FPRs[32];
};

struct HostESRState {
  HostCTXHeader Head;
  uint64_t ESR;
};

static inline uint64_t GetSp(void* ucontext) {
  return GetMContext(ucontext)->sp;
}

static inline uint64_t GetPc(void* ucontext) {
  return GetMContext(ucontext)->pc;
}

static inline uint64_t* GetArmPc(void* ucontext) {
  return reinterpret_cast<uint64_t*>(&GetMContext(ucontext)->pc);
}

static inline void SetSp(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->sp = val;
}

static inline void SetPc(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->pc = val;
}

static inline uint64_t GetState(void* ucontext) {
  return GetMContext(ucontext)->regs[28];
}

static inline void SetState(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->regs[28] = val;
}

static inline void SetFillSRASingleInst(void* ucontext, bool SingleInst) {
  GetMContext(ucontext)->regs[1] = SingleInst;
}

static inline uint64_t GetArmReg(void* ucontext, uint32_t id) {
  return GetMContext(ucontext)->regs[id];
}

static inline uint64_t GetArmPState(void* ucontext) {
  return GetMContext(ucontext)->pstate;
}

static inline void SetArmPState(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->pstate = val;
}

static inline uint64_t* GetArmGPRs(void* ucontext) {
  return reinterpret_cast<uint64_t*>(GetMContext(ucontext)->regs);
}

static inline void SetArmReg(void* ucontext, uint32_t id, uint64_t val) {
  GetMContext(ucontext)->regs[id] = val;
}

static inline __uint128_t GetArmFPR(void* ucontext, uint32_t id) {
  auto MContext = GetMContext(ucontext);
  HostFPRState* HostState = reinterpret_cast<HostFPRState*>(&MContext->__reserved[0]);
  LOGMAN_THROW_A_FMT(HostState->Head.Magic == FPR_MAGIC, "Wrong FPR Magic: 0x{:08x}", HostState->Head.Magic);

  return HostState->FPRs[id];
}

static inline __uint128_t* GetArmFPRs(void* ucontext) {
  auto MContext = GetMContext(ucontext);
  HostFPRState* HostState = reinterpret_cast<HostFPRState*>(&MContext->__reserved[0]);
  LOGMAN_THROW_A_FMT(HostState->Head.Magic == FPR_MAGIC, "Wrong FPR Magic: 0x{:08x}", HostState->Head.Magic);

  return &HostState->FPRs[0];
}

static inline void ClearArmAFP(void* ucontext) {
  auto MContext = GetMContext(ucontext);
  HostFPRState* HostState = reinterpret_cast<HostFPRState*>(&MContext->__reserved[0]);
  LOGMAN_THROW_A_FMT(HostState->Head.Magic == FPR_MAGIC, "Wrong FPR Magic: 0x{:08x}", HostState->Head.Magic);

  // Clear FPCR.NEP (bit 2), FPCR.AH (bit 1), and FPCR.FIZ (bit 0) before returning to host C++.
  constexpr uint32_t AFPBits = (1U << 2) | (1U << 1) | (1U << 0);
  HostState->FPCR &= ~AFPBits;
}

// What the JIT does with FPCR for LDMXCSR.
static inline void SetArmFPCRFromMXCSR(void* ucontext, uint32_t MXCSR) {
  auto MContext = GetMContext(ucontext);
  HostFPRState* HostState = reinterpret_cast<HostFPRState*>(&MContext->__reserved[0]);
  LOGMAN_THROW_A_FMT(HostState->Head.Magic == FPR_MAGIC, "Wrong FPR Magic: 0x{:08x}", HostState->Head.Magic);

  constexpr uint32_t FIZ = 1U << 0, NEP = 1U << 2, RModeMinus = 1U << 23, RModePlus = 1U << 22, FZ = 1U << 24;
  uint32_t FPCR = HostState->FPCR & ~(RModeMinus | RModePlus | FZ);
  // Rounding control has the bits for down and up in the other order.
  FPCR |= (MXCSR & (1U << 13)) ? RModeMinus : 0;
  FPCR |= (MXCSR & (1U << 14)) ? RModePlus : 0;
  FPCR |= (MXCSR & (1U << 15)) ? FZ : 0;
  if (FPCR & NEP) {
    // DAZ only while the AFP bits of the JIT are set. Otherwise it gets set together with them.
    FPCR = (FPCR & ~FIZ) | ((MXCSR & (1U << 6)) ? FIZ : 0);
  }
  HostState->FPCR = FPCR;
}

static inline uint64_t* FindArmESR(void* ucontext) {
  auto MContext = GetMContext(ucontext);

  size_t i = 0;
  auto HostState = reinterpret_cast<HostCTXHeader*>(&MContext->__reserved[i]);
  do {
    if (HostState->Magic == ESR1_MAGIC) {
      auto ESR = reinterpret_cast<HostESRState*>(HostState);
      return &ESR->ESR;
    }
    i += HostState->Size;
    HostState = reinterpret_cast<HostCTXHeader*>(&MContext->__reserved[i]);
  } while (HostState->Size != 0);

  return nullptr;
}

static inline uint64_t GetArmESR(void* ucontext) {
  const uint64_t* ESR = FindArmESR(ucontext);
  return ESR ? *ESR : 0;
}

constexpr static uint64_t ESR1_EC = 0b111111U << 26;
constexpr static uint64_t ESR1_EC_DataAbort = 0b100100U << 26;

// Write-Not-Read flag
// When set - Abort is due to a write
constexpr static uint64_t ESR1_WNR = 1 << 6;

// DFSC - Default Status Code
// Translation fault - No page mapped
// Permissions fault - Page mapped but with incorrect permission from access.
// The low two bits are the level of the page table walk that faulted, not an exception level.
constexpr static uint64_t ESR1_DataAbort_DFSC = 0b111111;
constexpr static uint64_t ESR1_DataAbort_PermissionFault = 0b001100;

std::string_view GetESRName(uint64_t ESR);

// Whether the host has raised the signal for a fault at this address. A program can also send itself a signal with the si_code of a fault.
// The kernel keeps the ESR and the address of a thread's last fault, and puts them into the frames of all signals that come after it.
static inline bool IsFaultAt(void* ucontext, uint64_t Address) {
  return GetArmESR(ucontext) != 0 && GetMContext(ucontext)->fault_address == WithoutIgnoredByte(Address);
}

// For a fault that gets reported at another address than the host did. The ESR stays, so the reason for it has to be the same.
static inline void SetFaultAddress(void* ucontext, uint64_t Address) {
  GetMContext(ucontext)->fault_address = WithoutIgnoredByte(Address);
}

// Replaces the fault that the context describes. The context has to come from a fault, so that it has an ESR record to replace.
static inline void SetFault(void* ucontext, uint64_t Address, uint64_t ESR) {
  GetMContext(ucontext)->fault_address = WithoutIgnoredByte(Address);
  uint64_t* const ContextESR = FindArmESR(ucontext);
  LOGMAN_THROW_A_FMT(ContextESR, "The context isn't from a fault");
  *ContextESR = ESR;
}

static inline uint32_t GetProtectFlags(void* ucontext) {
  uint64_t ESR = GetArmESR(ucontext);
  LOGMAN_THROW_A_FMT((ESR & ESR1_EC) == ESR1_EC_DataAbort, "Unknown ESR1 EC type: 0x{:x} != 0x{:x}. Received '{}'", ESR & ESR1_EC,
                     ESR1_EC_DataAbort, GetESRName(ESR));

  // Always a user error for us.
  uint32_t ProtectFlags = FEXCore::X86State::X86_PF_USER;

  if (ESR & ESR1_WNR) {
    // Fault was due to a write
    ProtectFlags |= FEXCore::X86State::X86_PF_WRITE;
  }

  if ((ESR & ESR1_DataAbort_DFSC & ~0b11) == ESR1_DataAbort_PermissionFault) {
    // Fault was due to the permissions of a page that is there
    ProtectFlags |= FEXCore::X86State::X86_PF_PROT;
  }

  return ProtectFlags;
}

using ContextBackup = ArmContextBackup;
template<typename T>
static inline void BackupContext(void* ucontext, T* Backup) {
  if constexpr (std::is_same<T, ArmContextBackup>::value) {
    auto _ucontext = GetUContext(ucontext);
    auto _mcontext = GetMContext(ucontext);

    memcpy(&Backup->GPRs[0], &_mcontext->regs[0], 31 * sizeof(uint64_t));
    Backup->PrevSP = ArchHelpers::Context::GetSp(ucontext);
    Backup->PrevPC = ArchHelpers::Context::GetPc(ucontext);
    Backup->PState = _mcontext->pstate;

    // Host FPR state starts at _mcontext->reserved[0];
    HostFPRState* HostState = reinterpret_cast<HostFPRState*>(&_mcontext->__reserved[0]);
    LOGMAN_THROW_A_FMT(HostState->Head.Magic == FPR_MAGIC, "Wrong FPR Magic: 0x{:08x}", HostState->Head.Magic);
    Backup->FPSR = HostState->FPSR;
    Backup->FPCR = HostState->FPCR;
    memcpy(&Backup->FPRs[0], &HostState->FPRs[0], 32 * sizeof(__uint128_t));

    // Save the signal mask so we can restore it
    memcpy(&Backup->sa_mask, &_ucontext->uc_sigmask, sizeof(uint64_t));

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    Backup->StackCookie = STACK_COOKIE_MAGIC;
#endif
  } else {
    // This must be a runtime error
    ERROR_AND_DIE_FMT("Wrong context type");
  }
}

template<typename T>
static inline void RestoreContext(void* ucontext, T* Backup) {
  if constexpr (std::is_same<T, ArmContextBackup>::value) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_THROW_A_FMT(Backup->StackCookie == STACK_COOKIE_MAGIC, "Stack cookie didn't match! 0x{:x}", Backup->StackCookie);
#endif

    auto _ucontext = GetUContext(ucontext);
    auto _mcontext = GetMContext(ucontext);

    HostFPRState* HostState = reinterpret_cast<HostFPRState*>(&_mcontext->__reserved[0]);
    LOGMAN_THROW_A_FMT(HostState->Head.Magic == FPR_MAGIC, "Wrong FPR Magic: 0x{:08x}", HostState->Head.Magic);
    memcpy(&HostState->FPRs[0], &Backup->FPRs[0], 32 * sizeof(__uint128_t));
    HostState->FPCR = Backup->FPCR;
    HostState->FPSR = Backup->FPSR;

    // Restore GPRs and other state
    _mcontext->pstate = Backup->PState;
    ArchHelpers::Context::SetPc(ucontext, Backup->PrevPC);
    ArchHelpers::Context::SetSp(ucontext, Backup->PrevSP);
    memcpy(&_mcontext->regs[0], &Backup->GPRs[0], 31 * sizeof(uint64_t));

    // Restore the signal mask now
    memcpy(&_ucontext->uc_sigmask, &Backup->sa_mask, sizeof(uint64_t));
  } else {
    // This must be a runtime error
    ERROR_AND_DIE_FMT("Wrong context type");
  }
}

#endif

#ifdef ARCHITECTURE_x86_64

static inline uint64_t GetSp(void* ucontext) {
  return GetMContext(ucontext)->gregs[REG_RSP];
}

static inline uint64_t GetPc(void* ucontext) {
  return GetMContext(ucontext)->gregs[REG_RIP];
}

static inline void SetSp(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->gregs[REG_RSP] = val;
}

static inline void SetPc(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->gregs[REG_RIP] = val;
}

static inline uint64_t GetState(void* ucontext) {
  return GetMContext(ucontext)->gregs[REG_R14];
}

static inline void SetState(void* ucontext, uint64_t val) {
  GetMContext(ucontext)->gregs[REG_R14] = val;
}

static inline void SetFillSRASingleInst(void* ucontext, bool SingleInst) {
  ERROR_AND_DIE_FMT("Not implemented for x86 host");
}

static inline uint64_t GetArmReg(void* ucontext, uint32_t id) {
  ERROR_AND_DIE_FMT("Not impelented for x86 host");
}

static inline void SetArmReg(void* ucontext, uint32_t id, uint64_t val) {
  ERROR_AND_DIE_FMT("Not impelented for x86 host");
}

static inline __uint128_t GetArmFPR(void* ucontext, uint32_t id) {
  ERROR_AND_DIE_FMT("Not implemented for x86 host");
}

static inline uint64_t GetArmPState(void* ucontext) {
  ERROR_AND_DIE_FMT("Not implemented for x86 host");
}

static inline uint64_t* GetArmGPRs(void* ucontext) {
  ERROR_AND_DIE_FMT("Not implemented for x86 host");
}

static inline bool IsFaultAt(void* ucontext, uint64_t Address) {
  return static_cast<uint64_t>(GetMContext(ucontext)->gregs[REG_CR2]) == Address;
}

static inline uint32_t GetProtectFlags(void* ucontext) {
  return GetMContext(ucontext)->gregs[REG_ERR];
}

using ContextBackup = X86ContextBackup;
template<typename T>
static inline void BackupContext(void* ucontext, T* Backup) {
  if constexpr (std::is_same<T, X86ContextBackup>::value) {
    auto _ucontext = GetUContext(ucontext);
    auto _mcontext = GetMContext(ucontext);

    // Copy the GPRs
    memcpy(&Backup->GPRs[0], &_mcontext->gregs[0], sizeof(X86ContextBackup::GPRs));
    // Copy the FPRState
    memcpy(&Backup->FPRState, _mcontext->fpregs, sizeof(X86ContextBackup::FPRState));
    // XXX: Save 256bit and 512bit AVX register state

    // Save the signal mask so we can restore it
    memcpy(&Backup->sa_mask, &_ucontext->uc_sigmask, sizeof(uint64_t));

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    Backup->StackCookie = STACK_COOKIE_MAGIC;
#endif
  } else {
    // This must be a runtime error
    ERROR_AND_DIE_FMT("Wrong context type");
  }
}

template<typename T>
static inline void RestoreContext(void* ucontext, T* Backup) {
  if constexpr (std::is_same<T, X86ContextBackup>::value) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_THROW_A_FMT(Backup->StackCookie == STACK_COOKIE_MAGIC, "Stack cookie didn't match! 0x{:x}", Backup->StackCookie);
#endif

    auto _ucontext = GetUContext(ucontext);
    auto _mcontext = GetMContext(ucontext);

    // Copy the GPRs
    memcpy(&_mcontext->gregs[0], &Backup->GPRs[0], sizeof(X86ContextBackup::GPRs));
    // Copy the FPRState
    memcpy(_mcontext->fpregs, &Backup->FPRState, sizeof(X86ContextBackup::FPRState));

    // Restore the signal mask now
    memcpy(&_ucontext->uc_sigmask, &Backup->sa_mask, sizeof(uint64_t));
  } else {
    // This must be a runtime error
    ERROR_AND_DIE_FMT("Wrong context type");
  }
}

#endif
#else

#endif
} // namespace FEX::ArchHelpers::Context
