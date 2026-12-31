// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|common
desc: Handles host -> host and host -> guest signal routing, emulates procmask & co
$end_info$
*/

#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"

#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXCore/Utils/FPState.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SignalDelegatorHelpers.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <shared_mutex>

namespace FEX::HLE {
constexpr uint32_t X86_SA_RESTORER = 0x04000000;
// Total number of layouts that siginfo supports.
enum class SigInfoLayout {
  LAYOUT_KILL,
  LAYOUT_TIMER,
  LAYOUT_POLL,
  LAYOUT_FAULT,
  LAYOUT_CHLD,
  LAYOUT_RT,
  LAYOUT_SYS,
};

// Calculate the siginfo layout based on Signal and si_code.
static SigInfoLayout CalculateSigInfoLayout(int Signal, int si_code) {
  if (si_code > SI_USER && si_code < SI_KERNEL) {
    // For signals that are not considered RT.
    if (Signal == SIGSEGV || Signal == SIGBUS || Signal == SIGTRAP || Signal == SIGILL || Signal == SIGFPE) {
      return SigInfoLayout::LAYOUT_FAULT;
    } else if (Signal == SIGCHLD) {
      // Child layout
      return SigInfoLayout::LAYOUT_CHLD;
    } else if (Signal == SIGPOLL) {
      // Poll layout
      return SigInfoLayout::LAYOUT_POLL;
    } else if (Signal == SIGSYS) {
      // Sys layout
      return SigInfoLayout::LAYOUT_SYS;
    }
  } else {
    // Negative si_codes are kernel specific things.
    if (si_code == SI_TIMER) {
      return SigInfoLayout::LAYOUT_TIMER;
    } else if (si_code == SI_SIGIO) {
      return SigInfoLayout::LAYOUT_POLL;
    } else if (si_code < 0) {
      return SigInfoLayout::LAYOUT_RT;
    }
  }

  return SigInfoLayout::LAYOUT_KILL;
}

void SignalDelegator::SetFaultFields(FEXCore::Core::InternalThreadState* Thread, const ArchHelpers::Context::ContextBackup* ContextBackup,
                                     int Signal, siginfo_t* SigInfo, void* ucontext) {
  auto& LastFault = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.LastFault;
  uint64_t Address = reinterpret_cast<uint64_t>(SigInfo->si_addr);
  uint32_t ErrorCode {};

  if (ContextBackup->FaultToTopAndGeneratedException) {
    const auto& Fault = Thread->CurrentFrame->SynchronousFaultData;
    SigInfo->si_code = Fault.si_code;

    const bool HasAddress = Fault.si_code != SI_KERNEL;
    if (!HasAddress || Fault.TrapNo != FEXCore::X86State::X86_TRAPNO_PF) {
      SigInfo->si_addr = HasAddress ? reinterpret_cast<void*>(ContextBackup->OriginalRIP) : nullptr;
      LastFault.TrapNo = Fault.TrapNo;
      LastFault.ErrorCode = Fault.err_code;
      return;
    }

    // An instruction fetch from memory that isn't executable, or isn't there.
    Address = Fault.FaultAddress;
    ErrorCode = Fault.err_code;
  } else if (((Signal == SIGSEGV && (SigInfo->si_code == SEGV_MAPERR || SigInfo->si_code == SEGV_ACCERR)) ||
              (Signal == SIGBUS && SigInfo->si_code == BUS_ADRERR)) &&
             ArchHelpers::Context::IsFaultAt(ucontext, Address)) {
    // The SIGBUS is a page fault the kernel could not resolve (a truncated file, userfaultfd write protection that raises SIGBUS). x86
    // reports it as a #PF with its error code, the same as a SIGSEGV.
    ErrorCode = ArchHelpers::Context::GetProtectFlags(ucontext);
  } else {
    // Not a fault, or one that the program has made up. The frame gets the values of the last one, as Linux keeps them in the thread.
    return;
  }

  if (Is64BitMode && static_cast<uint64_t>(static_cast<int64_t>(Address << 16) >> 16) != Address) {
    // Bits 47 to 63 of a canonical address are all the same. An x86 CPU doesn't look for a page at any other address, it raises #GP. That
    // doesn't tell the address, and CR2 keeps its value.
    SigInfo->si_code = SI_KERNEL;
    SigInfo->si_addr = nullptr;
    LastFault.TrapNo = FEXCore::X86State::X86_TRAPNO_GP;
    LastFault.ErrorCode = 0;
    return;
  }

  if (Signal == SIGSEGV && SigInfo->si_code == SEGV_ACCERR) {
    // The host also gives this for memory that FEX has reserved, and an instruction fetch always has it. It takes a mapping of the guest.
    auto& VMATracking = FEX::HLE::_SyscallHandler->VMATracking;
    auto lk = FEXCore::MaskSignalsAndLockMutex<std::shared_lock>(VMATracking.Mutex);
    const auto Entry = VMATracking.FindVMAEntry(Address);
    if (Entry == VMATracking.VMAs.end()) {
      SigInfo->si_code = SEGV_MAPERR;
      ErrorCode &= ~FEXCore::X86State::X86_PF_PROT;
    } else if ((ErrorCode & FEXCore::X86State::X86_PF_INSTR) && Entry->second.Prot.All == 0) {
      // For the CPU, a page with PROT_NONE isn't there. For other accesses, the host has told the same.
      ErrorCode &= ~FEXCore::X86State::X86_PF_PROT;
    }
  }

  // Linux always sets the bit for the addresses of the kernel, so that a process can't find out what is mapped there.
  if (Is64BitMode && Address >= FEXCore::Allocator::X86_64_TASK_SIZE) {
    ErrorCode |= FEXCore::X86State::X86_PF_PROT;
  }

  SigInfo->si_addr = reinterpret_cast<void*>(Address);
  LastFault.TrapNo = FEXCore::X86State::X86_TRAPNO_PF;
  LastFault.ErrorCode = ErrorCode;
  LastFault.CR2 = Address;
}

template<typename T>
static void SetXStateInfo(T* xstate, bool is_avx_enabled) {
  auto* fpstate = &xstate->fpstate;
  memset(xstate, 0, is_avx_enabled ? sizeof(T) : sizeof(*fpstate));

  fpstate->sw_reserved.magic1 = is_avx_enabled ? FEXCore::x86_64::fpx_sw_bytes::FP_XSTATE_MAGIC_1 : 0;
  fpstate->sw_reserved.extended_size = is_avx_enabled ? sizeof(T) : 0;

  fpstate->sw_reserved.xfeatures = FEXCore::x86_64::fpx_sw_bytes::FEATURE_FP | FEXCore::x86_64::fpx_sw_bytes::FEATURE_SSE;
  if (is_avx_enabled) {
    fpstate->sw_reserved.xfeatures |= FEXCore::x86_64::fpx_sw_bytes::FEATURE_YMM;
  }

  fpstate->sw_reserved.xstate_size = fpstate->sw_reserved.extended_size;

  if (is_avx_enabled) {
    // The frame carries every saved component, so an XSAVE reader must not take them for the init state.
    xstate->xstate_hdr.xfeatures = fpstate->sw_reserved.xfeatures;
    xstate->magic2.magic = FEXCore::x86_64::fpx_sw_bytes::FP_XSTATE_MAGIC_2;
  }
}

void SignalDelegator::ResetFPUState(FEXCore::Core::CpuStateFrame* Frame) {
  memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm));
  memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
  Frame->AvxHighDirtyMask = 0;
  memset(Frame->State.mm, 0, sizeof(Frame->State.mm));
  Frame->State.FCW = 0x37F;
  Frame->State.AbridgedFTW = 0;
  for (auto Flag : {FEXCore::X86State::X87FLAG_IE_LOC, FEXCore::X86State::X87FLAG_C0_LOC, FEXCore::X86State::X87FLAG_C1_LOC,
                    FEXCore::X86State::X87FLAG_C2_LOC, FEXCore::X86State::X87FLAG_C3_LOC, FEXCore::X86State::X87FLAG_TOP_LOC}) {
    Frame->State.flags[Flag] = 0;
  }

  constexpr uint32_t DefaultMXCSR = 0x1F80;
  Frame->State.mxcsr = DefaultMXCSR;
}

uint64_t SignalDelegator::RestoreFrame_x64(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* Context,
                                           FEXCore::Core::CpuStateFrame* Frame) {
  auto* guest_uctx = reinterpret_cast<FEXCore::x86_64::ucontext_t*>(Context->UContextLocation);
  [[maybe_unused]] auto* guest_siginfo = reinterpret_cast<siginfo_t*>(Context->SigInfoLocation);

  Frame->State.rip = guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_RIP];

  // Restore segments.
  // Linux writes 0 for FS and GS and ignores what the handler puts there.
  Frame->State.cs_idx = (guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_CSGSFS] >> 0) & 0xffff;
  Frame->State.ss_idx = (guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_CSGSFS] >> 48) & 0xffff;

  Frame->State.cs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.cs_idx));
  Frame->State.ss_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.ss_idx));

  // XXX: Full context setting
  CTX->SetFlagsFromCompactedEFLAGS(Thread, guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_EFL]);

#define COPY_REG(x) Frame->State.gregs[FEXCore::X86State::REG_##x] = guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_##x];
  COPY_REG(R8);
  COPY_REG(R9);
  COPY_REG(R10);
  COPY_REG(R11);
  COPY_REG(R12);
  COPY_REG(R13);
  COPY_REG(R14);
  COPY_REG(R15);
  COPY_REG(RDI);
  COPY_REG(RSI);
  COPY_REG(RBP);
  COPY_REG(RBX);
  COPY_REG(RDX);
  COPY_REG(RAX);
  COPY_REG(RCX);
  COPY_REG(RSP);
#undef COPY_REG
  auto* xstate = reinterpret_cast<FEXCore::x86_64::xstate*>(guest_uctx->uc_mcontext.fpregs);
  if (xstate) {
    auto* fpstate = &xstate->fpstate;
    const bool HasYmm = FEXCore::Utils::SignalDelegatorHelpers::HasValidAvxXState(
      SupportsAVX, fpstate->sw_reserved.magic1, fpstate->sw_reserved.xfeatures,
      FEXCore::x86_64::fpx_sw_bytes::FP_XSTATE_MAGIC_1, FEXCore::x86_64::fpx_sw_bytes::FEATURE_YMM);

    if (HasYmm) {
      CTX->SetXMMRegistersFromState(Thread, fpstate->_xmm, xstate->ymmh.ymmh_space);
    } else {
      CTX->SetXMMRegistersFromState(Thread, fpstate->_xmm, nullptr);
    }

    // Technically if mxcsr contains invalid bits then rt_sigreturn should return -EINVAL.
    // TODO: FEX doesn't support this today.
    Frame->State.mxcsr = fpstate->mxcsr & 0xFFFF;

    // FCW store default
    Frame->State.FCW = fpstate->fcw;
    Frame->State.AbridgedFTW = fpstate->ftw;

    // Deconstruct FSW
    Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = fpstate->fsw & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = (fpstate->fsw >> 8) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = (fpstate->fsw >> 9) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = (fpstate->fsw >> 10) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = (fpstate->fsw >> 14) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = (fpstate->fsw >> 11) & 0b111;

    // Copy float registers
    const uint16_t CurrentOffset = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC];
    for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_MMS; ++i) {
      const auto modulo_i = (i + CurrentOffset) % 8;
      memcpy(&Frame->State.mm[modulo_i], &fpstate->_st[i], sizeof(Frame->State.mm[0]));
    }
  } else {
    // Linux does this if the handler has removed the pointer.
    ResetFPUState(Frame);
  }

  return guest_uctx->uc_sigmask.val[0];
}

uint64_t SignalDelegator::RestoreFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* Context,
                                            FEXCore::Core::CpuStateFrame* Frame) {
  SigFrame_i32* guest_uctx = reinterpret_cast<SigFrame_i32*>(Context->UContextLocation);
  // XXX: Full context setting
  CTX->SetFlagsFromCompactedEFLAGS(Thread, guest_uctx->sc.flags);

  Frame->State.rip = guest_uctx->sc.ip;
  Frame->State.cs_idx = guest_uctx->sc.cs;
  Frame->State.ds_idx = guest_uctx->sc.ds;
  Frame->State.es_idx = guest_uctx->sc.es;
  Frame->State.fs_idx = guest_uctx->sc.fs;
  Frame->State.gs_idx = guest_uctx->sc.gs;
  Frame->State.ss_idx = guest_uctx->sc.ss;

  Frame->State.cs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.cs_idx));
  Frame->State.ds_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.ds_idx));
  Frame->State.es_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.es_idx));
  Frame->State.fs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.fs_idx));
  Frame->State.gs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.gs_idx));
  Frame->State.ss_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.ss_idx));

#define COPY_REG(x, y) Frame->State.gregs[FEXCore::X86State::REG_##x] = guest_uctx->sc.y;
  COPY_REG(RDI, di);
  COPY_REG(RSI, si);
  COPY_REG(RBP, bp);
  COPY_REG(RBX, bx);
  COPY_REG(RDX, dx);
  COPY_REG(RAX, ax);
  COPY_REG(RCX, cx);
  COPY_REG(RSP, sp);
#undef COPY_REG
  auto* xstate = reinterpret_cast<FEXCore::x86::xstate*>(static_cast<uintptr_t>(guest_uctx->sc.fpstate));
  if (xstate) {
    auto* fpstate = &xstate->fpstate;
    const bool HasYmm = FEXCore::Utils::SignalDelegatorHelpers::HasValidAvxXState(
      SupportsAVX, fpstate->sw_reserved.magic1, fpstate->sw_reserved.xfeatures,
      FEXCore::x86_64::fpx_sw_bytes::FP_XSTATE_MAGIC_1, FEXCore::x86_64::fpx_sw_bytes::FEATURE_YMM);

    // Extended XMM state
    if (HasYmm) {
      CTX->SetXMMRegistersFromState(Thread, fpstate->_xmm, xstate->ymmh.ymmh_space);
    } else {
      CTX->SetXMMRegistersFromState(Thread, fpstate->_xmm, nullptr);
    }

    // Invalid bits are silently masked off in 32-bit.
    Frame->State.mxcsr = fpstate->mxcsr & 0xFFFF;

    // FCW store default
    Frame->State.FCW = fpstate->fcw;
    Frame->State.AbridgedFTW = FEXCore::FPState::ConvertToAbridgedFTW(fpstate->ftw);

    // Deconstruct FSW
    Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = fpstate->fsw & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = (fpstate->fsw >> 8) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = (fpstate->fsw >> 9) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = (fpstate->fsw >> 10) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = (fpstate->fsw >> 14) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = (fpstate->fsw >> 11) & 0b111;

    // Copy float registers
    const uint16_t CurrentOffset = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC];
    for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_MMS; ++i) {
      // 32-bit st register size is only 10 bytes. Not padded to 16byte like x86-64
      const auto modulo_i = (i + CurrentOffset) % 8;
      memcpy(&Frame->State.mm[modulo_i], &fpstate->_st[i], 10);
    }
  } else {
    // Linux does this if the handler has removed the pointer.
    ResetFPUState(Frame);
  }

  return (static_cast<uint64_t>(guest_uctx->extramask[0]) << 32) | guest_uctx->sc.oldmask;
}

uint64_t SignalDelegator::RestoreRTFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* Context,
                                              FEXCore::Core::CpuStateFrame* Frame) {
  RTSigFrame_i32* guest_uctx = reinterpret_cast<RTSigFrame_i32*>(Context->UContextLocation);
  // XXX: Full context setting
  CTX->SetFlagsFromCompactedEFLAGS(Thread, guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_EFL]);

  Frame->State.rip = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_EIP];
  Frame->State.cs_idx = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_CS];
  Frame->State.ds_idx = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_DS];
  Frame->State.es_idx = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_ES];
  Frame->State.fs_idx = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_FS];
  Frame->State.gs_idx = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_GS];
  Frame->State.ss_idx = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_SS];

  Frame->State.cs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.cs_idx));
  Frame->State.ds_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.ds_idx));
  Frame->State.es_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.es_idx));
  Frame->State.fs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.fs_idx));
  Frame->State.gs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.gs_idx));
  Frame->State.ss_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.ss_idx));

#define COPY_REG(x) Frame->State.gregs[FEXCore::X86State::REG_##x] = guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_##x];
  COPY_REG(RDI);
  COPY_REG(RSI);
  COPY_REG(RBP);
  COPY_REG(RBX);
  COPY_REG(RDX);
  COPY_REG(RAX);
  COPY_REG(RCX);
  COPY_REG(RSP);
#undef COPY_REG
  auto* xstate = reinterpret_cast<FEXCore::x86::xstate*>(static_cast<uintptr_t>(guest_uctx->uc.uc_mcontext.fpregs));
  if (xstate) {
    auto* fpstate = &xstate->fpstate;
    const bool HasYmm = FEXCore::Utils::SignalDelegatorHelpers::HasValidAvxXState(
      SupportsAVX, fpstate->sw_reserved.magic1, fpstate->sw_reserved.xfeatures,
      FEXCore::x86_64::fpx_sw_bytes::FP_XSTATE_MAGIC_1, FEXCore::x86_64::fpx_sw_bytes::FEATURE_YMM);

    // Extended XMM state
    if (HasYmm) {
      CTX->SetXMMRegistersFromState(Thread, fpstate->_xmm, xstate->ymmh.ymmh_space);
    } else {
      CTX->SetXMMRegistersFromState(Thread, fpstate->_xmm, nullptr);
    }

    // Invalid bits are silently masked off in 32-bit.
    Frame->State.mxcsr = fpstate->mxcsr & 0xFFFF;

    // FCW store default
    Frame->State.FCW = fpstate->fcw;
    Frame->State.AbridgedFTW = FEXCore::FPState::ConvertToAbridgedFTW(fpstate->ftw);

    // Deconstruct FSW
    Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = fpstate->fsw & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = (fpstate->fsw >> 8) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = (fpstate->fsw >> 9) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = (fpstate->fsw >> 10) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = (fpstate->fsw >> 14) & 1;
    Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = (fpstate->fsw >> 11) & 0b111;

    // Copy float registers
    const uint16_t CurrentOffset = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC];
    for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_MMS; ++i) {
      // 32-bit st register size is only 10 bytes. Not padded to 16byte like x86-64
      const auto modulo_i = (i + CurrentOffset) % 8;
      memcpy(&Frame->State.mm[modulo_i], &fpstate->_st[i], 10);
    }
  } else {
    // Linux does this if the handler has removed the pointer.
    ResetFPUState(Frame);
  }

  return guest_uctx->uc.uc_sigmask.val[0];
}

// Checks that a signal frame can be written to this part of the guest's stack. Pages with translated code are write-protected, and are made
// writable by this. Needs SIGSEGV and SIGBUS to be unblocked.
static bool MakeFrameWritable(uint64_t Begin, uint64_t End) {
  // The frame overwrites this memory anyway, so writing back one byte of each page changes nothing.
  for (uint64_t Address = Begin; Address - Begin < End - Begin;
       Address = FEXCore::AlignDown(Address, FEXCore::Utils::FEX_PAGE_SIZE) + FEXCore::Utils::FEX_PAGE_SIZE) {
    if (!FaultSafeUserMemAccess::TryMakeWritable(reinterpret_cast<uint8_t*>(Address))) {
      return false;
    }
  }
  return true;
}

SignalDelegator::FrameLayout SignalDelegator::GetFrameLayout(bool Is64Bit, bool HasAVX, bool SigInfoFrame) {
  // From the stack pointer on, a signal frame has these parts:
  // - 64 bit: the return address, ucontext_t and siginfo_t. 32 bit: SigFrame_i32 or RTSigFrame_i32, which begin with the return address.
  // - The FP state, whose FXSAVE area is aligned to 64 bytes. In 32 bit, a part in the older FSAVE format comes first.
  // - FEX's pointer to the ContextBackup, which Linux doesn't have.
  // On 64-bit the kernel sets up the siginfo_t and ucontext_t regardless of SA_SIGINFO set.
  // This allows the application to /always/ get the siginfo and ucontext even if it didn't set this flag.
  uint64_t Begin {};
  uint64_t FSaveSize {};
  uint64_t FPStateSize {};
  // The ABIs want the stack to be aligned to 16 bytes before a call. A handler starts like after the call, with the return address below that.
  uint64_t Misalignment {};
  if (Is64Bit) {
    Begin = sizeof(uint64_t) + sizeof(FEXCore::x86_64::ucontext_t) + sizeof(siginfo_t);
    FPStateSize = HasAVX ? sizeof(FEXCore::x86_64::xstate) : sizeof(FEXCore::x86_64::_libc_fpstate);
    Misalignment = 16 - sizeof(uint64_t);
  } else {
    Begin = SigInfoFrame ? sizeof(RTSigFrame_i32) : sizeof(SigFrame_i32);
    FSaveSize = sizeof(FEXCore::x86::_libc_fpstate) - sizeof(FEXCore::x86_64::_libc_fpstate);
    FPStateSize = HasAVX ? sizeof(FEXCore::x86::xstate) : sizeof(FEXCore::x86::_libc_fpstate);
    Misalignment = 16 - sizeof(uint32_t);
  }

  FrameLayout Layout {};
  // With this offset, both the FXSAVE area and the stack pointer can have their alignment.
  Layout.FXSave = FEXCore::AlignUp(Begin + FSaveSize + Misalignment, 16) - Misalignment;
  Layout.FPState = Layout.FXSave - FSaveSize;
  Layout.HostStack = FEXCore::AlignUp(Layout.FPState + FPStateSize + Misalignment, sizeof(uint64_t)) - Misalignment;
  Layout.Size = Layout.HostStack + sizeof(uint64_t);
  return Layout;
}

uint64_t SignalDelegator::GetMaxFrameSize(bool Is64Bit, bool HasAVX) {
  // In 32 bit, the frame without siginfo is the larger one. In 64 bit there is only one kind.
  const uint64_t Size = GetFrameLayout(Is64Bit, HasAVX, false).Size;
  // Aligning the FXSAVE area can take up to 63 bytes. Linux also rounds this up to 16.
  return FEXCore::AlignUp(Size + 63, 16);
}

uint64_t SignalDelegator::PlaceFrame(const GuestSigAction& Action, const stack_t& AltStack, uint64_t GuestSP, const FrameLayout& Layout) const {
  using FEXCore::Utils::SignalDelegatorHelpers::IsOnGuestAltStack;

  if (Is64BitMode && !(Action.sa_flags & X86_SA_RESTORER)) {
    // The handler would have no address to return to. In 32-bit programs, the VDSO has one.
    return 0;
  }

  // For Linux, a thread is never on a stack with SS_AUTODISARM, because that is disabled while a handler runs.
  const auto IsOnStack = [&AltStack](uint64_t SP) {
    return !(AltStack.ss_flags & SS_AUTODISARM) && IsOnGuestAltStack(SP, AltStack);
  };

  // A 64-bit function can use 128 bytes below its stack pointer.
  uint64_t Top = Is64BitMode ? GuestSP - 128 : GuestSP;
  bool UsesAltStack = IsOnStack(GuestSP);
  if ((Action.sa_flags & SA_ONSTACK) && !(AltStack.ss_flags & SS_DISABLE) && AltStack.ss_size != 0 && !IsOnStack(Top)) {
    Top = reinterpret_cast<uint64_t>(AltStack.ss_sp) + AltStack.ss_size;
    UsesAltStack = true;
  }

  const uint64_t NewGuestSP = FEXCore::AlignDown(Top - Layout.Size + Layout.FXSave, 64) - Layout.FXSave;
  if (UsesAltStack && !IsOnGuestAltStack(NewGuestSP, AltStack)) {
    // It would overflow the alternate stack. Linux also checks this for a handler without SA_ONSTACK.
    return 0;
  }

  return MakeFrameWritable(NewGuestSP, NewGuestSP + Layout.Size) ? NewGuestSP : 0;
}

void SignalDelegator::SetupFrame_x64(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* ContextBackup,
                                     FEXCore::Core::CpuStateFrame* Frame, int Signal, siginfo_t* HostSigInfo, void* ucontext,
                                     GuestSigAction* GuestAction, stack_t* GuestStack, uint64_t NewGuestSP, const FrameLayout& Layout,
                                     const uint32_t eflags) {
  const uint64_t UContextLocation = NewGuestSP + sizeof(uint64_t);
  const uint64_t SigInfoLocation = UContextLocation + sizeof(FEXCore::x86_64::ucontext_t);
  const uint64_t FPStateLocation = NewGuestSP + Layout.FPState;
  const uint64_t HostStackLocation = NewGuestSP + Layout.HostStack;

  ContextBackup->FPStateLocation = FPStateLocation;
  ContextBackup->UContextLocation = UContextLocation;
  ContextBackup->SigInfoLocation = SigInfoLocation;

  FEXCore::x86_64::ucontext_t* guest_uctx = reinterpret_cast<FEXCore::x86_64::ucontext_t*>(UContextLocation);
  siginfo_t* guest_siginfo = reinterpret_cast<siginfo_t*>(SigInfoLocation);
  // Store where the host context lives in the guest stack.
  *(uint64_t*)HostStackLocation = (uint64_t)ContextBackup;

  // We have extended float information
  guest_uctx->uc_flags = FEXCore::x86_64::UC_FP_XSTATE | FEXCore::x86_64::UC_SIGCONTEXT_SS | FEXCore::x86_64::UC_STRICT_RESTORE_SS;
  guest_uctx->uc_link = nullptr;

  // Pointer to where the fpreg memory is
  guest_uctx->uc_mcontext.fpregs = reinterpret_cast<FEXCore::x86_64::_libc_fpstate*>(FPStateLocation);
  auto* xstate = reinterpret_cast<FEXCore::x86_64::xstate*>(FPStateLocation);
  SetXStateInfo(xstate, SupportsAVX);

  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_RIP] = ContextBackup->OriginalRIP;
  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_EFL] = eflags;
  // This stores the CS/GS/FS selectors. It ALSO stores the SS selector in the top 16 bits...For some reason.
  // Despite the naming, the endianness is swapped from what you'd expect.
  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_CSGSFS] =
    ((uint64_t)Frame->State.ss_idx << 48) | ((uint64_t)Frame->State.fs_idx << 32) | ((uint64_t)Frame->State.gs_idx << 16) |
    ((uint64_t)Frame->State.cs_idx << 0);

  // aarch64 and x86_64 siginfo_t matches. We can just copy this over
  // SI_USER could also potentially have random data in it, needs to be bit perfect
  *guest_siginfo = *HostSigInfo;

  if (ContextBackup->FaultToTopAndGeneratedException) {
    Signal = Frame->SynchronousFaultData.Signal;
  }

  const auto& LastFault = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.LastFault;
  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_TRAPNO] = LastFault.TrapNo;
  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_ERR] = LastFault.ErrorCode;
  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_OLDMASK] = ContextBackup->GuestSigMask;
  guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_CR2] = LastFault.CR2;

#define COPY_REG(x) guest_uctx->uc_mcontext.gregs[FEXCore::x86_64::FEX_REG_##x] = Frame->State.gregs[FEXCore::X86State::REG_##x];
  COPY_REG(R8);
  COPY_REG(R9);
  COPY_REG(R10);
  COPY_REG(R11);
  COPY_REG(R12);
  COPY_REG(R13);
  COPY_REG(R14);
  COPY_REG(R15);
  COPY_REG(RDI);
  COPY_REG(RSI);
  COPY_REG(RBP);
  COPY_REG(RBX);
  COPY_REG(RDX);
  COPY_REG(RAX);
  COPY_REG(RCX);
  COPY_REG(RSP);
#undef COPY_REG

  auto* fpstate = &xstate->fpstate;

  // Copy float registers
  const uint16_t CurrentOffset = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC];
  for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_MMS; ++i) {
    const auto modulo_i = (i + CurrentOffset) % 8;
    memcpy(&fpstate->_st[i], &Frame->State.mm[modulo_i], sizeof(Frame->State.mm[0]));
  }

  if (SupportsAVX) {
    CTX->ReconstructXMMRegisters(Thread, fpstate->_xmm, xstate->ymmh.ymmh_space);
  } else {
    CTX->ReconstructXMMRegisters(Thread, fpstate->_xmm, nullptr);
  }

  // Save mxcsr and the default mask.
  fpstate->mxcsr = Frame->State.mxcsr;
  fpstate->mxcsr_mask = 0xFFFF;

  // FCW store default
  fpstate->fcw = Frame->State.FCW;
  fpstate->ftw = Frame->State.AbridgedFTW;

  // Reconstruct FSW
  fpstate->fsw = (Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] << 11) | (Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] << 8) |
                 (Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] << 9) | (Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] << 10) |
                 (Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] << 14) | Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];

  // Copy over signal stack information
  guest_uctx->uc_stack.ss_flags = GuestStack->ss_flags;
  guest_uctx->uc_stack.ss_sp = GuestStack->ss_sp;
  guest_uctx->uc_stack.ss_size = GuestStack->ss_size;

  // Populate the saved signal mask so handlers can inspect or modify uc_sigmask.
  memset(&guest_uctx->uc_sigmask, 0, sizeof(guest_uctx->uc_sigmask));
  guest_uctx->uc_sigmask.val[0] = ContextBackup->GuestSigMask;

  // Apparently RAX is always set to zero in case of badly misbehaving C applications and variadics.
  Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
  Frame->State.gregs[FEXCore::X86State::REG_RDI] = Signal;
  Frame->State.gregs[FEXCore::X86State::REG_RSI] = SigInfoLocation;
  Frame->State.gregs[FEXCore::X86State::REG_RDX] = UContextLocation;

  *(uint64_t*)NewGuestSP = (uint64_t)GuestAction->restorer;
}

void SignalDelegator::SetupFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* ContextBackup,
                                      FEXCore::Core::CpuStateFrame* Frame, int Signal, siginfo_t* HostSigInfo, void* ucontext,
                                      GuestSigAction* GuestAction, stack_t* GuestStack, uint64_t NewGuestSP, const FrameLayout& Layout,
                                      const uint32_t eflags) {

  const uint64_t SignalReturn = reinterpret_cast<uint64_t>(VDSOPointers.VDSO_kernel_sigreturn);

  const uint64_t SigFrameLocation = NewGuestSP;
  const uint64_t FPStateLocation = NewGuestSP + Layout.FPState;
  const uint64_t HostStackLocation = NewGuestSP + Layout.HostStack;

  ContextBackup->FPStateLocation = FPStateLocation;
  ContextBackup->UContextLocation = SigFrameLocation;
  ContextBackup->SigInfoLocation = 0;

  SigFrame_i32* guest_uctx = reinterpret_cast<SigFrame_i32*>(SigFrameLocation);
  // Store where the host context lives in the guest stack.
  *(uint64_t*)HostStackLocation = (uint64_t)ContextBackup;

  // Pointer to where the fpreg memory is
  guest_uctx->sc.fpstate = static_cast<uint32_t>(FPStateLocation);
  auto* xstate = reinterpret_cast<FEXCore::x86::xstate*>(FPStateLocation);
  SetXStateInfo(xstate, SupportsAVX);

  guest_uctx->sc.cs = Frame->State.cs_idx;
  guest_uctx->sc.ds = Frame->State.ds_idx;
  guest_uctx->sc.es = Frame->State.es_idx;
  guest_uctx->sc.fs = Frame->State.fs_idx;
  guest_uctx->sc.gs = Frame->State.gs_idx;
  guest_uctx->sc.ss = Frame->State.ss_idx;

  if (ContextBackup->FaultToTopAndGeneratedException) {
    Signal = Frame->SynchronousFaultData.Signal;
  }

  const auto& LastFault = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.LastFault;
  guest_uctx->sc.trapno = LastFault.TrapNo;
  guest_uctx->sc.err = LastFault.ErrorCode;
  guest_uctx->sc.cr2 = static_cast<uint32_t>(LastFault.CR2);

  guest_uctx->sc.ip = ContextBackup->OriginalRIP;
  guest_uctx->sc.flags = eflags;
  guest_uctx->sc.sp_at_signal = 0;
  guest_uctx->sc.oldmask = static_cast<uint32_t>(ContextBackup->GuestSigMask);
  guest_uctx->extramask[0] = static_cast<uint32_t>(ContextBackup->GuestSigMask >> 32);

#define COPY_REG(x, y) guest_uctx->sc.x = Frame->State.gregs[FEXCore::X86State::REG_##y];
  COPY_REG(di, RDI);
  COPY_REG(si, RSI);
  COPY_REG(bp, RBP);
  COPY_REG(bx, RBX);
  COPY_REG(dx, RDX);
  COPY_REG(ax, RAX);
  COPY_REG(cx, RCX);
  COPY_REG(sp, RSP);
#undef COPY_REG

  auto* fpstate = &xstate->fpstate;

  // Copy float registers
  const uint16_t CurrentOffset = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC];
  for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_MMS; ++i) {
    const auto modulo_i = (i + CurrentOffset) % 8;
    // 32-bit st register size is only 10 bytes. Not padded to 16byte like x86-64
    memcpy(&fpstate->_st[i], &Frame->State.mm[modulo_i], 10);
  }

  // Extended XMM state
  fpstate->status = FEXCore::x86::fpstate_magic::MAGIC_XFPSTATE;

  if (SupportsAVX) {
    CTX->ReconstructXMMRegisters(Thread, fpstate->_xmm, xstate->ymmh.ymmh_space);
  } else {
    CTX->ReconstructXMMRegisters(Thread, fpstate->_xmm, nullptr);
  }

  fpstate->mxcsr = Frame->State.mxcsr;

  // FCW store default
  fpstate->fcw = Frame->State.FCW;
  // Reconstruct FSW
  fpstate->fsw = (Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] << 11) | (Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] << 8) |
                 (Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] << 9) | (Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] << 10) |
                 (Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] << 14) | Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
  fpstate->ftw = FEXCore::FPState::ConvertFromAbridgedFTW(fpstate->fsw, Frame->State.mm, Frame->State.AbridgedFTW);

  // Curiously non-rt signals don't support altstack. So that state doesn't exist here.

  // Copy over the signal information.
  guest_uctx->Signal = Signal;

  // Retcode needs to be bit-exact for debuggers
  constexpr static uint8_t retcode[] = {
    0x58,                   // pop eax
    0xb8,                   // mov
    0x77, 0x00, 0x00, 0x00, // 32-bit sigreturn
    0xcd, 0x80,             // int 0x80
  };

  memcpy(guest_uctx->retcode, &retcode, sizeof(retcode));

  // 32-bit Guest can provide its own restorer or we need to provide our own.
  // On a real host this restorer will live in VDSO.
  const bool HasRestorer = (GuestAction->sa_flags & X86_SA_RESTORER) == X86_SA_RESTORER;
  if (HasRestorer) {
    guest_uctx->pretcode = (uint32_t)(uint64_t)GuestAction->restorer;
  } else {
    guest_uctx->pretcode = SignalReturn;
    LOGMAN_THROW_A_FMT(SignalReturn < 0x1'0000'0000ULL, "This needs to be below 4GB");
  }

  // Support regparm=3
  Frame->State.gregs[FEXCore::X86State::REG_RAX] = Signal;
  Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
  Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
}

void SignalDelegator::SetupRTFrame_ia32(FEXCore::Core::InternalThreadState* Thread, ArchHelpers::Context::ContextBackup* ContextBackup,
                                        FEXCore::Core::CpuStateFrame* Frame, int Signal, siginfo_t* HostSigInfo, void* ucontext,
                                        GuestSigAction* GuestAction, stack_t* GuestStack, uint64_t NewGuestSP, const FrameLayout& Layout,
                                        const uint32_t eflags) {

  const uint64_t SignalReturn = reinterpret_cast<uint64_t>(VDSOPointers.VDSO_kernel_rt_sigreturn);

  const uint64_t SigFrameLocation = NewGuestSP;
  const uint64_t FPStateLocation = NewGuestSP + Layout.FPState;
  const uint64_t HostStackLocation = NewGuestSP + Layout.HostStack;

  RTSigFrame_i32* guest_uctx = reinterpret_cast<RTSigFrame_i32*>(SigFrameLocation);
  // Store where the host context lives in the guest stack.
  *(uint64_t*)HostStackLocation = (uint64_t)ContextBackup;

  ContextBackup->FPStateLocation = FPStateLocation;
  ContextBackup->UContextLocation = SigFrameLocation;
  ContextBackup->SigInfoLocation = 0; // Part of frame.

  // We have extended float information
  guest_uctx->uc.uc_flags = FEXCore::x86::UC_FP_XSTATE;
  guest_uctx->uc.uc_link = 0;

  // Pointer to where the fpreg memory is
  guest_uctx->uc.uc_mcontext.fpregs = static_cast<uint32_t>(FPStateLocation);
  auto* xstate = reinterpret_cast<FEXCore::x86::xstate*>(FPStateLocation);
  SetXStateInfo(xstate, SupportsAVX);

  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_CS] = Frame->State.cs_idx;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_DS] = Frame->State.ds_idx;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_ES] = Frame->State.es_idx;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_FS] = Frame->State.fs_idx;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_GS] = Frame->State.gs_idx;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_SS] = Frame->State.ss_idx;

  if (ContextBackup->FaultToTopAndGeneratedException) {
    Signal = Frame->SynchronousFaultData.Signal;
  }

  const auto& LastFault = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.LastFault;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_TRAPNO] = LastFault.TrapNo;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_ERR] = LastFault.ErrorCode;
  guest_uctx->uc.uc_mcontext.cr2 = static_cast<uint32_t>(LastFault.CR2);

  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_EIP] = ContextBackup->OriginalRIP;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_EFL] = eflags;
  guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_UESP] = Frame->State.gregs[FEXCore::X86State::REG_RSP];
  guest_uctx->uc.uc_mcontext.oldmask = static_cast<uint32_t>(ContextBackup->GuestSigMask);

#define COPY_REG(x) guest_uctx->uc.uc_mcontext.gregs[FEXCore::x86::FEX_REG_##x] = Frame->State.gregs[FEXCore::X86State::REG_##x];
  COPY_REG(RDI);
  COPY_REG(RSI);
  COPY_REG(RBP);
  COPY_REG(RBX);
  COPY_REG(RDX);
  COPY_REG(RAX);
  COPY_REG(RCX);
  COPY_REG(RSP);
#undef COPY_REG

  auto* fpstate = &xstate->fpstate;

  // Copy float registers
  const uint16_t CurrentOffset = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC];
  for (size_t i = 0; i < FEXCore::Core::CPUState::NUM_MMS; ++i) {
    const auto modulo_i = (i + CurrentOffset) % 8;
    // 32-bit st register size is only 10 bytes. Not padded to 16byte like x86-64
    memcpy(&fpstate->_st[i], &Frame->State.mm[modulo_i], 10);
  }

  // Extended XMM state
  fpstate->status = FEXCore::x86::fpstate_magic::MAGIC_XFPSTATE;

  if (SupportsAVX) {
    CTX->ReconstructXMMRegisters(Thread, fpstate->_xmm, xstate->ymmh.ymmh_space);
  } else {
    CTX->ReconstructXMMRegisters(Thread, fpstate->_xmm, nullptr);
  }

  fpstate->mxcsr = Frame->State.mxcsr;

  // FCW store default
  fpstate->fcw = Frame->State.FCW;
  // Reconstruct FSW
  fpstate->fsw = (Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] << 11) | (Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] << 8) |
                 (Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] << 9) | (Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] << 10) |
                 (Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] << 14) | Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
  fpstate->ftw = FEXCore::FPState::ConvertFromAbridgedFTW(fpstate->fsw, Frame->State.mm, Frame->State.AbridgedFTW);

  // Copy over signal stack information
  guest_uctx->uc.uc_stack.ss_flags = GuestStack->ss_flags;
  guest_uctx->uc.uc_stack.ss_sp = static_cast<uint32_t>(reinterpret_cast<uint64_t>(GuestStack->ss_sp));
  guest_uctx->uc.uc_stack.ss_size = GuestStack->ss_size;

  // Populate the saved signal mask so handlers can inspect or modify uc_sigmask.
  memset(&guest_uctx->uc.uc_sigmask, 0, sizeof(guest_uctx->uc.uc_sigmask));
  guest_uctx->uc.uc_sigmask.val[0] = ContextBackup->GuestSigMask;

  // Setup siginfo
  // These three elements are in every siginfo
  guest_uctx->info.si_signo = HostSigInfo->si_signo;
  guest_uctx->info.si_errno = HostSigInfo->si_errno;
  guest_uctx->info.si_code = HostSigInfo->si_code;

  const SigInfoLayout InfoLayout = CalculateSigInfoLayout(Signal, HostSigInfo->si_code);

  switch (InfoLayout) {
  case SigInfoLayout::LAYOUT_KILL:
    guest_uctx->info._sifields._kill.pid = HostSigInfo->si_pid;
    guest_uctx->info._sifields._kill.uid = HostSigInfo->si_uid;
    break;
  case SigInfoLayout::LAYOUT_TIMER:
    guest_uctx->info._sifields._timer.tid = HostSigInfo->si_timerid;
    guest_uctx->info._sifields._timer.overrun = HostSigInfo->si_overrun;
    guest_uctx->info._sifields._timer.sigval.sival_int = HostSigInfo->si_int;
    break;
  case SigInfoLayout::LAYOUT_POLL:
    guest_uctx->info._sifields._poll.band = HostSigInfo->si_band;
    guest_uctx->info._sifields._poll.fd = HostSigInfo->si_fd;
    break;
  case SigInfoLayout::LAYOUT_FAULT:
    // Macro expansion to get the si_addr
    guest_uctx->info._sifields._sigfault.addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(HostSigInfo->si_addr));
    break;
  case SigInfoLayout::LAYOUT_CHLD:
    guest_uctx->info._sifields._sigchld.pid = HostSigInfo->si_pid;
    guest_uctx->info._sifields._sigchld.uid = HostSigInfo->si_uid;
    guest_uctx->info._sifields._sigchld.status = HostSigInfo->si_status;
    guest_uctx->info._sifields._sigchld.utime = HostSigInfo->si_utime;
    guest_uctx->info._sifields._sigchld.stime = HostSigInfo->si_stime;
    break;
  case SigInfoLayout::LAYOUT_RT:
    guest_uctx->info._sifields._rt.pid = HostSigInfo->si_pid;
    guest_uctx->info._sifields._rt.uid = HostSigInfo->si_uid;
    guest_uctx->info._sifields._rt.sigval.sival_int = HostSigInfo->si_int;
    break;
  case SigInfoLayout::LAYOUT_SYS:
    guest_uctx->info._sifields._sigsys.call_addr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(HostSigInfo->si_call_addr));
    guest_uctx->info._sifields._sigsys.syscall = HostSigInfo->si_syscall;
    // We need to lie about the architecture here.
    // Otherwise we would expose incorrect information to the guest.
    constexpr uint32_t AUDIT_LE = 0x4000'0000U;
    constexpr uint32_t MACHINE_I386 = 3; // This matches the ELF definition.
    guest_uctx->info._sifields._sigsys.arch = AUDIT_LE | MACHINE_I386;
    break;
  }

  // Setup the guest stack context.
  guest_uctx->Signal = Signal;
  guest_uctx->pinfo = (uint32_t)(uint64_t)&guest_uctx->info;
  guest_uctx->puc = (uint32_t)(uint64_t)&guest_uctx->uc;

  // Retcode needs to be bit-exact for debuggers
  constexpr static uint8_t rt_retcode[] = {
    0xb8,                   // mov
    0xad, 0x00, 0x00, 0x00, // 32-bit rt_sigreturn
    0xcd, 0x80,             // int 0x80
    0x0,                    // Pad
  };

  memcpy(guest_uctx->retcode, &rt_retcode, sizeof(rt_retcode));

  // 32-bit Guest can provide its own restorer or we need to provide our own.
  // On a real host this restorer will live in VDSO.
  const bool HasRestorer = (GuestAction->sa_flags & X86_SA_RESTORER) == X86_SA_RESTORER;
  if (HasRestorer) {
    guest_uctx->pretcode = (uint32_t)(uint64_t)GuestAction->restorer;
  } else {
    guest_uctx->pretcode = SignalReturn;
    LOGMAN_THROW_A_FMT(SignalReturn < 0x1'0000'0000ULL, "This needs to be below 4GB");
  }

  // Support regparm=3
  Frame->State.gregs[FEXCore::X86State::REG_RAX] = Signal;
  Frame->State.gregs[FEXCore::X86State::REG_RDX] = guest_uctx->pinfo;
  Frame->State.gregs[FEXCore::X86State::REG_RCX] = guest_uctx->puc;
}

} // namespace FEX::HLE
