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
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/FPState.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SignalDelegatorHelpers.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstring>
#include <functional>
#include <linux/futex.h>
#include <syscall.h>
#include <sys/mman.h>
#include <sys/signalfd.h>
#include <tuple>
#include <unistd.h>
#include <utility>

// For older build environments
#ifndef SS_AUTODISARM
#define SS_AUTODISARM (1U << 31)
#endif

#ifndef SA_EXPOSE_TAGBITS
#define SA_EXPOSE_TAGBITS 0x00000800
#endif

namespace FEX::HLE {
#ifdef ARCHITECTURE_x86_64
__attribute__((naked)) static void sigrestore() {
  __asm volatile("syscall;" ::"a"(0xF) : "memory");
}
#endif

constexpr static uint32_t X86_MINSIGSTKSZ = 2048;

static FEX::HLE::ThreadStateObject* GetThreadFromAltStack(const stack_t& alt_stack) {
  // The thread object lives just before the alt-stack begin.
  FEX::HLE::ThreadStateObject* ThreadObject {};
  memcpy(&ThreadObject, reinterpret_cast<void*>(reinterpret_cast<uint64_t>(alt_stack.ss_sp) - 8), sizeof(void*));
  return ThreadObject;
}

constexpr static uint64_t FaultSignals = (1ULL << (SIGSEGV - 1)) | (1ULL << (SIGBUS - 1));

// Whether the interrupted code runs on the stack for signals. That is one of FEX's handlers, see SentFaultsAllowed for the exception.
static bool IsOnSignalStack(void* UContext) {
  return FEXCore::Utils::SignalDelegatorHelpers::IsOnGuestAltStack(ArchHelpers::Context::GetSp(UContext),
                                                                   ArchHelpers::Context::GetUContext(UContext)->uc_stack);
}

static uint64_t GetBlockedFaults(void* UContext) {
  uint64_t Mask {};
  memcpy(&Mask, &ArchHelpers::Context::GetUContext(UContext)->uc_sigmask, sizeof(Mask));
  return Mask & FaultSignals;
}

// If the guest has sent this SIGSEGV or SIGBUS, and it has interrupted another handler, lets the kernel send it again after that one.
static bool SendAgainAfterHandler(FEX::HLE::ThreadStateObject* ThreadObject, int Signal, siginfo_t* Info, void* UContext) {
  const uint64_t SignalBit = 1ULL << (Signal - 1);
  if ((SignalBit & FaultSignals) == 0 || Info->si_code > SI_USER || ThreadObject->SignalInfo.SentFaultsAllowed || !IsOnSignalStack(UContext)) {
    return false;
  }

  // The kernel has blocked the signal for this handler. The interrupted one goes on with it blocked, and returns to code that hasn't
  // blocked it.
  ::syscall(SYS_rt_tgsigqueueinfo, ::getpid(), FHU::Syscalls::gettid(), Signal, Info);
  ::sigaddset(&ArchHelpers::Context::GetUContext(UContext)->uc_sigmask, Signal);
  ThreadObject->SignalInfo.BlockedFaults.fetch_or(SignalBit, std::memory_order_relaxed);
  return true;
}

void SignalDelegator::BeginFaultingAccess(FEX::HLE::ThreadStateObject* ThreadObject, uint64_t Signals) {
  auto& SignalInfo = ThreadObject->SignalInfo;
  SignalInfo.SentFaultsAllowed = true;
  std::atomic_signal_fence(std::memory_order_seq_cst);
  if (SignalInfo.BlockedFaults.load(std::memory_order_relaxed) & Signals) {
    SignalInfo.BlockedFaults.fetch_and(~Signals, std::memory_order_relaxed);
    ::syscall(SYS_rt_sigprocmask, SIG_UNBLOCK, &Signals, nullptr, sizeof(Signals));
  }
}

void SignalDelegator::EndFaultingAccess(FEX::HLE::ThreadStateObject* ThreadObject) {
  std::atomic_signal_fence(std::memory_order_seq_cst);
  ThreadObject->SignalInfo.SentFaultsAllowed = false;
  std::atomic_signal_fence(std::memory_order_seq_cst);
}

static void SignalHandlerThunk(int Signal, siginfo_t* Info, void* UContext) {
  ucontext_t* _context = (ucontext_t*)UContext;
  auto ThreadObject = GetThreadFromAltStack(_context->uc_stack);
  FEXCORE_PROFILE_ACCUMULATION(ThreadObject->Thread, AccumulatedSignalTime);
  if (SendAgainAfterHandler(ThreadObject, Signal, Info, UContext)) {
    return;
  }

  // This can have interrupted another handler, which needs its own values again.
  auto& SignalInfo = ThreadObject->SignalInfo;
  const bool InterruptedSentFaultsAllowed = SignalInfo.InterruptedSentFaultsAllowed;
  SignalInfo.InterruptedSentFaultsAllowed = SignalInfo.SentFaultsAllowed;
  std::atomic_signal_fence(std::memory_order_seq_cst);
  SignalInfo.SentFaultsAllowed = false;
  std::atomic_signal_fence(std::memory_order_seq_cst);
  // The kernel has blocked the handler's own signal. Only add it, because another handler can have added the other one just now.
  SignalInfo.BlockedFaults.fetch_or((1ULL << (Signal - 1)) & FaultSignals, std::memory_order_relaxed);

  SignalInfo.Delegator->HandleSignal(ThreadObject, Signal, Info, UContext);

  const bool SentFaultsAllowed = SignalInfo.InterruptedSentFaultsAllowed;
  SignalInfo.InterruptedSentFaultsAllowed = InterruptedSentFaultsAllowed;
  SignalInfo.BlockedFaults.store(GetBlockedFaults(UContext), std::memory_order_relaxed);
  std::atomic_signal_fence(std::memory_order_seq_cst);
  SignalInfo.SentFaultsAllowed = SentFaultsAllowed;
}

/**
 * @name Signal frame setup
 * @{ */

void SignalDelegator::HandleSignal(FEX::HLE::ThreadStateObject* Thread, int Signal, void* Info, void* UContext) {
  // Let the host take first stab at handling the signal
  if (!Thread) {
    LogMan::Msg::AFmt("Thread {} has received a signal and hasn't registered itself with the delegate! Programming error!",
                      FHU::Syscalls::gettid());
  } else {
    // With bit 55 clear, the CPU ignores the top byte of an address, and SA_EXPOSE_TAGBITS keeps that byte in si_addr. It only matters to
    // the guest. The host handlers need the address that the CPU has accessed.
    void* HostInfo = Info;
    siginfo_t UntaggedInfo;
    if (Signal == SIGSEGV) {
      const auto SigInfo = static_cast<const siginfo_t*>(Info);
      const auto Address = reinterpret_cast<uint64_t>(SigInfo->si_addr);
      const auto Untagged = ArchHelpers::Context::WithoutIgnoredByte(Address);
      const bool HasAddress = SigInfo->si_code > SI_USER && SigInfo->si_code < SI_KERNEL;
      if (HasAddress && Untagged != Address) {
        UntaggedInfo = *SigInfo;
        UntaggedInfo.si_addr = reinterpret_cast<void*>(Untagged);
        HostInfo = &UntaggedInfo;
      }
    }

    SignalHandler& Handler = HostHandlers[Signal];
    for (auto& HandlerFunc : Handler.Handlers) {
      if (HandlerFunc(Thread->Thread, Signal, HostInfo, UContext)) {
        // If the host handler handled the fault then we can continue now
        return;
      }
    }

    if (Handler.FrontendHandler && Handler.FrontendHandler(Thread->Thread, Signal, HostInfo, UContext)) {
      return;
    }

#ifdef ARCHITECTURE_arm64
    if (Signal == SIGSEGV && EndUnalignedAccess(Thread, static_cast<const siginfo_t*>(Info), UContext)) {
      return;
    }
#endif

    // Now let the frontend handle the signal
    // It's clearly a guest signal and this ends up being an OS specific issue
    HandleGuestSignal(Thread, Signal, Info, UContext);
  }
}

void SignalDelegator::RegisterHostSignalHandler(int Signal, HostSignalDelegatorFunction Func, bool Required) {
  SetHostSignalHandler(Signal, std::move(Func));
  FrontendRegisterHostSignalHandler(Signal, Required);
}

void SignalDelegator::SpillSRAFPRs(FEXCore::Core::InternalThreadState* Thread, void* ucontext) {
#ifdef ARCHITECTURE_arm64
  if (SupportsAVX && SupportsSVE256) {
    // TODO: This doesn't save the upper 128-bits of the 256-bit registers.
    // This needs to be implemented still.
    for (size_t i = 0; i < Config.SRAFPRCount; i++) {
      auto FPR = ArchHelpers::Context::GetArmFPR(ucontext, Config.SRAFPRMapping[i]);
      memcpy(&Thread->CurrentFrame->State.xmm.avx.data[i][0], &FPR, sizeof(__uint128_t));
    }
  } else {
    for (size_t i = 0; i < Config.SRAFPRCount; i++) {
      auto FPR = ArchHelpers::Context::GetArmFPR(ucontext, Config.SRAFPRMapping[i]);
      memcpy(&Thread->CurrentFrame->State.xmm.sse.data[i][0], &FPR, sizeof(__uint128_t));
    }
  }
#endif
}

void SignalDelegator::FillSRAFPRs(FEXCore::Core::InternalThreadState* Thread, void* ucontext) {
#ifdef ARCHITECTURE_arm64
  const auto& State = Thread->CurrentFrame->State;
  // A 32-bit guest frame only has the first eight registers, the frame's copy of the rest predates the spill.
  const size_t GuestRegs = Is64BitMode ? 16 : 8;

  // Like SpillSRAFPRs, this leaves the upper 128-bits of 256-bit registers alone.
  auto* FPRs = ArchHelpers::Context::GetArmFPRs(ucontext);
  for (size_t i = 0; i < std::min<size_t>(Config.SRAFPRCount, GuestRegs); i++) {
    const void* XMM = SupportsAVX && SupportsSVE256 ? &State.xmm.avx.data[i][0] : &State.xmm.sse.data[i][0];
    memcpy(&FPRs[Config.SRAFPRMapping[i]], XMM, sizeof(__uint128_t));
  }
#endif
}

// Translated code loads the bases of FS and GS once and keeps them in registers for the rest of a block. It loads the others each time, but
// can use an address again that it has calculated with one of them.
static bool HandlerChangedSegmentBases(const FEXCore::Core::CPUState& State, const FEXCore::Core::CPUState& Interrupted) {
  return State.fs_cached != Interrupted.fs_cached || State.gs_cached != Interrupted.gs_cached || State.ds_cached != Interrupted.ds_cached ||
         State.es_cached != Interrupted.es_cached || State.ss_cached != Interrupted.ss_cached || State.cs_cached != Interrupted.cs_cached;
}

// Compares the registers from the guest's signal frame with those that the interrupted JIT code had.
bool SignalDelegator::HandlerChangedRegisters(FEXCore::Core::InternalThreadState* Thread,
                                              const ArchHelpers::Context::ContextBackup* Context, void* ucontext) const {
#ifdef ARCHITECTURE_arm64
  const auto& State = Thread->CurrentFrame->State;
  const size_t GuestRegs = Is64BitMode ? 16 : 8;
  const uint64_t GPRMask = Is64BitMode ? ~0ULL : ~0U;
  const bool ConvergedRegisters = SupportsAVX && SupportsSVE256;

  for (size_t i = 0; i < std::min<size_t>(Config.SRAGPRCount, GuestRegs); i++) {
    if ((State.gregs[i] ^ ArchHelpers::Context::GetArmReg(ucontext, Config.SRAGPRMapping[i])) & GPRMask) {
      return true;
    }
  }

  if (!ConvergedRegisters && memcmp(State.avx_high, Context->GuestState.avx_high, sizeof(State.avx_high)) != 0) {
    return true;
  }

  const auto* FPRs = ArchHelpers::Context::GetArmFPRs(ucontext);
  for (size_t i = 0; i < std::min<size_t>(Config.SRAFPRCount, GuestRegs); i++) {
    const void* XMM = ConvergedRegisters ? &State.xmm.avx.data[i][0] : &State.xmm.sse.data[i][0];
    if (memcmp(&FPRs[Config.SRAFPRMapping[i]], XMM, sizeof(__uint128_t)) != 0) {
      return true;
    }
  }
#endif
  return false;
}

void SignalDelegator::SpillSRA(FEXCore::Core::InternalThreadState* Thread, void* ucontext, uint32_t IgnoreMask) {
#ifdef ARCHITECTURE_arm64
  Thread->CurrentFrame->State.rip = CTX->RestoreRIPFromHostPC(Thread, ArchHelpers::Context::GetPc(ucontext));

  for (size_t i = 0; i < Config.SRAGPRCount; i++) {
    const uint8_t SRAIdxMap = Config.SRAGPRMapping[i];
    if (IgnoreMask & (1U << SRAIdxMap)) {
      // Skip this one, it's already spilled
      continue;
    }
    Thread->CurrentFrame->State.gregs[i] = ArchHelpers::Context::GetArmReg(ucontext, SRAIdxMap);
  }

  SpillSRAFPRs(Thread, ucontext);
  CTX->SpillPinnedVectorState(Thread, ArchHelpers::Context::GetPc(ucontext), ArchHelpers::Context::GetArmFPRs(ucontext));

  uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, ArchHelpers::Context::GetPc(ucontext),
                                                    ArchHelpers::Context::GetArmGPRs(ucontext), ArchHelpers::Context::GetArmPState(ucontext));
  CTX->SetFlagsFromCompactedEFLAGS(Thread, EFlags);
#endif
}

void SignalDelegator::RestoreFPCR(FEXCore::Core::InternalThreadState* Thread, void* ucontext) {
#ifdef ARCHITECTURE_arm64
  auto* FPCR = ArchHelpers::Context::GetArmFPCR(ucontext);
  *FPCR = CTX->RestoreFPCRFromHostPC(Thread, ArchHelpers::Context::GetPc(ucontext), *FPCR);
#endif
}

// The inverse of SpillSRA, for resuming the interrupted JIT code with the guest state in the frame.
void SignalDelegator::FillSRA(FEXCore::Core::InternalThreadState* Thread, void* ucontext, uint32_t IgnoreMask, uint32_t ChangedEFLAGS) {
#ifdef ARCHITECTURE_arm64
  const auto& State = Thread->CurrentFrame->State;
  // A 32-bit guest frame only has the first eight registers, the frame's copy of the rest predates the spill.
  const size_t GuestRegs = Is64BitMode ? 16 : 8;

  for (size_t i = 0; i < std::min<size_t>(Config.SRAGPRCount, GuestRegs); i++) {
    const uint8_t SRAIdxMap = Config.SRAGPRMapping[i];
    if (IgnoreMask & (1U << SRAIdxMap)) {
      // Already spilled, the JIT reloads it from the frame
      continue;
    }
    ArchHelpers::Context::SetArmReg(ucontext, SRAIdxMap, State.gregs[i]);
  }

  FillSRAFPRs(Thread, ucontext);
  CTX->FillPinnedVectorState(Thread, ArchHelpers::Context::GetPc(ucontext), ArchHelpers::Context::GetArmFPRs(ucontext));

  ArchHelpers::Context::SetArmPState(
    ucontext, CTX->FlipHostEFLAGS(ChangedEFLAGS, ArchHelpers::Context::GetArmGPRs(ucontext), ArchHelpers::Context::GetArmPState(ucontext)));
#endif
}

void SignalDelegator::LeaveBlock(FEXCore::Core::InternalThreadState* Thread, void* ucontext, bool SingleInst) {
  const uint64_t PC = ArchHelpers::Context::GetPc(ucontext);
  RestoreFPCR(Thread, ucontext);
  SpillSRA(Thread, ucontext, Thread->CurrentFrame->InSyscallInfo & 0xFFFF);

  // The block doesn't reach its exit, which would release its spill slots.
  ArchHelpers::Context::SetSp(ucontext, ArchHelpers::Context::GetSp(ucontext) + CTX->GetBlockStackSize(Thread, PC));
  // The dispatcher loads the static registers from the thread state
  ArchHelpers::Context::SetPc(ucontext, Config.AbsoluteLoopTopAddressFillSRA);
  ArchHelpers::Context::SetFillSRASingleInst(ucontext, SingleInst);
}

void SignalDelegator::LeaveBlockAtNextCheck(FEX::HLE::ThreadStateObject* Thread) {
  Thread->SignalInfo.LeaveBlock = true;
  // Other threads call this, too. They can't look at the deferred signals of this one, and mustn't make its page writable.
  auto& Page = Thread->Thread->InterruptFaultPage;
  mprotect(reinterpret_cast<void*>(&Page), sizeof(Page), PROT_NONE);
}

void SignalDelegator::ResetLeaveBlock(FEX::HLE::ThreadStateObject* Thread) {
  Thread->SignalInfo.LeaveBlock = false;
  // The invalidation has emptied the call-return stack, but the block went on after it. If it ended with a call, its address is on the
  // stack again. The function mustn't return to it, as the block's page isn't protected anymore. Empty all of it, because the stack pointer
  // doesn't show where the address is: leaving a block sets that to an older value.
  FEXCore::Allocator::VirtualDontNeed(Thread->Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  // If another thread has invalidated the block, this one can just have put it back into its L1 cache.
  CTX->SerializeThread(Thread->Thread, Thread->Thread->CurrentFrame->SeenCodeDrops);
}

ArchHelpers::Context::ContextBackup*
SignalDelegator::StoreThreadState(FEXCore::Core::InternalThreadState* Thread, int Signal, void* ucontext, bool IsGuestSignal) {
  // We can end up getting a signal at any point in our host state
  // Jump to a handler that saves all state so we can safely return
  uint64_t OldSP = ArchHelpers::Context::GetSp(ucontext);
  uintptr_t NewSP = OldSP;

  size_t StackOffset = sizeof(ArchHelpers::Context::ContextBackup);

  // We need to back up behind the host's red zone
  // We do this on the guest side as well
  // (does nothing on arm hosts)
  NewSP -= ArchHelpers::Context::ContextBackup::RedZoneSize;

  NewSP -= StackOffset;
  NewSP = FEXCore::AlignDown(NewSP, 16);

  // The signal handler runs with this stack pointer, and so does the code of FEX that it calls. Some of that blocks SIGSEGV, and it can
  // be blocked here as well.
  FEXCore::Allocator::ReserveMainThreadStack(NewSP);

  auto Context = reinterpret_cast<ArchHelpers::Context::ContextBackup*>(NewSP);
  ArchHelpers::Context::BackupContext(ucontext, Context);

  // Retain the action pointer so we can see it when we return
  Context->Signal = Signal;

  // Save guest state
  // We can't guarantee if registers are in context or host GPRs
  // So we need to save everything
  memcpy(&Context->GuestState, &Thread->CurrentFrame->State, sizeof(FEXCore::Core::CPUState));
  // The handler uses the call-return stack, so that it is empty now says nothing about when this gets restored. The interrupted code can
  // also be translated code, which goes on without entering it again.
  Context->GuestState.callret_use = FEXCore::Core::CPUState::CALLRET_IN_USE;

  // Set the new SP
  ArchHelpers::Context::SetSp(ucontext, NewSP);

  Context->Flags = 0;
  Context->FPStateLocation = 0;
  Context->UContextLocation = 0;
  Context->SigInfoLocation = 0;
  Context->BlockStackSize = 0;
  Context->InSyscallInfo = Thread->CurrentFrame->InSyscallInfo;
  Context->SeenCodeDrops = Thread->CurrentFrame->SeenCodeDrops;

  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  if (IsGuestSignal && ThreadObject->SignalInfo.InSigSuspend) {
    // POSIX/Linux sigsuspend: a signal delivered during sigsuspend saves the pre-suspend mask
    // so rt_sigreturn restores it rather than leaking the temporary suspend mask.
    Context->GuestSigMask = ThreadObject->SignalInfo.PreviousSuspendMask.Val;
    ThreadObject->SignalInfo.InSigSuspend = false;
  } else {
    Context->GuestSigMask = ThreadObject->SignalInfo.CurrentSignalMask.Val;
  }

  // The interrupted code still has to leave its block when it goes on. A guest handler can go on with it without telling us, by a jump.
  if (ThreadObject->SignalInfo.LeaveBlock) {
    Context->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_LEAVE_BLOCK;
    ResetLeaveBlock(ThreadObject);
  }

  // The thread goes on with a handler of the guest, or waits in a pause, on the same stack as the interrupted code.
  if (ThreadObject->SignalInfo.InterruptedSentFaultsAllowed) {
    Context->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_SENT_FAULTS_ALLOWED;
  }
  ThreadObject->SignalInfo.InterruptedSentFaultsAllowed = IsOnSignalStack(ucontext);

  // Store fault to top status and then reset it
  Context->FaultToTopAndGeneratedException = Thread->CurrentFrame->SynchronousFaultData.FaultToTopAndGeneratedException;
  Thread->CurrentFrame->SynchronousFaultData.FaultToTopAndGeneratedException = false;

  return Context;
}

void SignalDelegator::RestoreThreadState(FEXCore::Core::InternalThreadState* Thread, void* ucontext, RestoreType Type) {
  uint64_t OldSP {};
  if (Type == RestoreType::TYPE_PAUSE) [[unlikely]] {
    OldSP = ArchHelpers::Context::GetSp(ucontext);
  } else {
    // Some fun introspection here.
    // We store a pointer to our host-stack on the guest stack.
    // We need to inspect the guest state coming in, so we can get our host stack back.
    // The handler's return has already popped the return address. In a 32-bit frame without siginfo, the restorer has popped the signal
    // number too.
    const uint64_t Popped = Is64BitMode || Type == RestoreType::TYPE_NONREALTIME ? 8 : 4;
    const uint64_t FrameSP = Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] - Popped;
    OldSP = *reinterpret_cast<uint64_t*>(FrameSP + GetFrameLayout(Is64BitMode, SupportsAVX, Type == RestoreType::TYPE_REALTIME).HostStack);
  }

  uintptr_t NewSP = OldSP;
  auto Context = reinterpret_cast<ArchHelpers::Context::ContextBackup*>(NewSP);

  // Restore host state
  ArchHelpers::Context::RestoreContext(ucontext, Context);

  // Reset the guest state. A few things in there belong to the thread and not to the interrupted code. The handler can have changed them,
  // so they stay as they are now.
  auto& State = Thread->CurrentFrame->State;
  // The size of the L1 cache, because LookupCache only knows the new one. With the old size, translated code would look for its targets in
  // the wrong place. The dispatcher would also put them there, where invalidating them doesn't find them.
  const auto L1Mask = State.L1Mask;
  // Whether CPUID raises a signal, see ARCH_SET_CPUID. The kernel keeps this in the thread, it isn't in the signal frame.
  const auto CoreFlags = State.CoreFlags;
  // The LDT, because modify_ldt replaces the table and unmaps the old one.
  auto* const LDT = State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT];
  const std::tuple HandlerSegments {State.ds_idx, State.ds_cached, State.es_idx, State.es_cached,
                                    State.fs_idx, State.fs_cached, State.gs_idx, State.gs_cached};
  memcpy(&State, &Context->GuestState, sizeof(State));
  // ResetFPUState cleared AvxHighDirtyMask when entering the signal handler; restoring
  // Context->GuestState may restore non-zero avx_high slots (including when HasYmm is false
  // or UContextLocation == 0), so mark all slots conservatively dirty.
  Thread->CurrentFrame->AvxHighDirtyMask = 0xFFFF;
  State.L1Mask = L1Mask;
  State.CoreFlags = CoreFlags;
  State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = LDT;

  if (Is64BitMode && Type != RestoreType::TYPE_PAUSE) {
    // Of the segments, a 64-bit signal frame only has CS and SS. Linux leaves the others as the handler has set them.
    std::tie(State.ds_idx, State.ds_cached, State.es_idx, State.es_cached, State.fs_idx, State.fs_cached, State.gs_idx, State.gs_cached) =
      HandlerSegments;
  }

  // Also whether the interrupted code was in a syscall. A guest handler returns through rt_sigreturn, a syscall the JIT
  // marks with every register spilled and never unmarks, because this restore resumes the interrupted code instead.
  // Left set, the next signal in the JIT would skip spilling the live registers and build its frame from a stale RSP,
  // over live stack.
  Thread->CurrentFrame->InSyscallInfo = Context->InSyscallInfo;
  if (Type != RestoreType::TYPE_PAUSE && Context->InSyscallInfo != 0) {
    // Uses the arguments of the system call, which the handler can change below.
    FEX::HLE::_SyscallHandler->ResumeSyscallAfterSignal(Thread->CurrentFrame);
  }

  uint64_t RestoredGuestMask = Context->GuestSigMask;
  if (Context->UContextLocation) {
    auto Frame = Thread->CurrentFrame;

    // Like the kernel, take the whole guest state (including uc_sigmask) from the signal frame,
    // so changes the handler made to it take effect.
    if (Is64BitMode) {
      RestoredGuestMask = RestoreFrame_x64(Thread, Context, Frame);
      auto* guest_uctx = reinterpret_cast<FEXCore::x86_64::ucontext_t*>(Context->UContextLocation);
      if ((guest_uctx->uc_stack.ss_flags & SS_AUTODISARM) && !(guest_uctx->uc_stack.ss_flags & SS_DISABLE)) {
        auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
        stack_t RestoreSS {};
        RestoreSS.ss_sp = guest_uctx->uc_stack.ss_sp;
        RestoreSS.ss_size = guest_uctx->uc_stack.ss_size;
        RestoreSS.ss_flags = guest_uctx->uc_stack.ss_flags;
        (void)FEXCore::Utils::SignalDelegatorHelpers::UpdateGuestSigAltStack(
          ThreadObject->SignalInfo.GuestAltStack, Frame->State.gregs[FEXCore::X86State::REG_RSP], &RestoreSS, nullptr, X86_MINSIGSTKSZ);
      }
    } else {
      if (Type == RestoreType::TYPE_NONREALTIME) {
        RestoredGuestMask = RestoreFrame_ia32(Thread, Context, Frame);
      } else {
        RestoredGuestMask = RestoreRTFrame_ia32(Thread, Context, Frame);
        auto* guest_uctx = reinterpret_cast<RTSigFrame_i32*>(Context->UContextLocation);
        if ((guest_uctx->uc.uc_stack.ss_flags & SS_AUTODISARM) && !(guest_uctx->uc.uc_stack.ss_flags & SS_DISABLE)) {
          auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
          stack_t RestoreSS {};
          RestoreSS.ss_sp = reinterpret_cast<void*>(static_cast<uintptr_t>(guest_uctx->uc.uc_stack.ss_sp));
          RestoreSS.ss_size = guest_uctx->uc.uc_stack.ss_size;
          RestoreSS.ss_flags = guest_uctx->uc.uc_stack.ss_flags;
          (void)FEXCore::Utils::SignalDelegatorHelpers::UpdateGuestSigAltStack(
            ThreadObject->SignalInfo.GuestAltStack, Frame->State.gregs[FEXCore::X86State::REG_RSP], &RestoreSS, nullptr, X86_MINSIGSTKSZ);
        }
      }
    }

#ifdef ARCHITECTURE_arm64
    // The host context has rounding and flush-to-zero of the interrupted code, and entering the code again doesn't set them.
    if (Frame->State.mxcsr != Context->GuestState.mxcsr) {
      ArchHelpers::Context::SetArmFPCRFromMXCSR(ucontext, Frame->State.mxcsr);
    }
#endif

    // The return from a signal handler serializes. If code was dropped since the interrupted code last did that, the thread can have been
    // in it. The handler can have serialized meanwhile, so this takes the count from before it.
    const bool CodeDropped = CTX->SerializeThread(Thread, Context->SeenCodeDrops);

    const bool IsSyscallTrap = (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_SYSCALL_TRAP) != 0;
    // JIT code relies on what earlier instructions left in a register, like an upper half that has been zero since before a loop, or a
    // byte that is zero-extended. After a change by the handler it must not go on with that, so enter it again, like after a change of
    // RIP. The same goes if it can be old. After a fault of a memory access in the middle of a block that isn't possible, because x87
    // values and upper halves of YMM registers can still be missing in the context. A division stores them before it raises its error, so
    // that error can enter the code again.
    const bool ExactState = (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_EXACT_STATE) && Context->InSyscallInfo == 0;
    // The dispatcher takes signals between two blocks, when it has already looked up or translated the next one. That can be old, too.
    const bool BetweenBlocks = (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INDISPATCHER) && Context->InSyscallInfo == 0;
    const bool EnterAgain = (ExactState && (CodeDropped || HandlerChangedRegisters(Thread, Context, ucontext))) || (BetweenBlocks && CodeDropped);
    // If the base of a segment has changed, enter it again even after a fault, and lose such values. The rest of the block would use the
    // old base. If the fault came from an access through the base, it would even come again and again.
    const bool ChangedSegmentBases = (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INJIT) &&
                                     Context->InSyscallInfo == 0 && HandlerChangedSegmentBases(State, Context->GuestState);
    const bool LookUpBlock = !IsSyscallTrap && (Context->OriginalRIP != Frame->State.rip || Context->FaultToTopAndGeneratedException ||
                                                EnterAgain || ChangedSegmentBases);
    if (!LookUpBlock) {
      // The thread goes on where it was. That can be dropped code, so it has to notice the drop again the next time it serializes.
      Frame->SeenCodeDrops = Context->SeenCodeDrops;
      if (CodeDropped && (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INJIT) && Context->InSyscallInfo == 0) {
        // A loop would never do that, so leave it.
        Context->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_LEAVE_BLOCK;
      }
    }

    if (LookUpBlock) {
      // Go back to the top of the dispatcher to run from the frame's RIP.
      // The dispatcher will run a different guest instruction, so the interrupted syscall won't clear its spill mask.
      Frame->InSyscallInfo = 0;
      // The interrupted block doesn't reach its exit, which would release its spill slots.
      ArchHelpers::Context::SetSp(ucontext, ArchHelpers::Context::GetSp(ucontext) + Context->BlockStackSize);
      ArchHelpers::Context::SetPc(ucontext, Config.AbsoluteLoopTopAddressFillSRA);
      ArchHelpers::Context::SetFillSRASingleInst(ucontext, false);
      // Set our state register to point to our guest thread data
      ArchHelpers::Context::SetState(ucontext, reinterpret_cast<uint64_t>(Frame));
    } else if (Context->Flags &
               (ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INJIT | ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INDISPATCHER)) {
      // The interrupted code resumes with the static registers it holds in host registers, put the frame's values there.
      // Flags only get the handler's changes: the JIT may hold them in a different form at this point.
      const uint32_t ChangedEFLAGS = Context->OriginalEFLAGS ^ CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);
      FillSRA(Thread, ucontext, Context->InSyscallInfo & 0xFFFF, ChangedEFLAGS);
    } else if (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_FPR_IN_UCONTEXT) {
      // The interrupted NoFP leaf thunk or fast syscall resumes without reloading static FPRs from
      // the frame (and without touching syscall argument/return GPRs in ucontext), so propagate any
      // guest handler XMM modifications back into ucontext's static FPRs.
      FillSRAFPRs(Thread, ucontext);
    }
  }

  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  if (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_LEAVE_BLOCK) {
    LeaveBlockAtNextCheck(ThreadObject);
  }
  ThreadObject->SignalInfo.InterruptedSentFaultsAllowed =
    (Context->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_SENT_FAULTS_ALLOWED) != 0;

  if (Type != RestoreType::TYPE_PAUSE) {
    constexpr uint64_t IgnoredSignalsMask = ~((1ULL << (SIGKILL - 1)) | (1ULL << (SIGSTOP - 1)));
    RestoredGuestMask &= IgnoredSignalsMask;
    ThreadObject->SignalInfo.CurrentSignalMask.Val = RestoredGuestMask;
    // If the interrupted syscall starts again, there is no check before it waits.
    const bool CheckIsNext = State.DeferredSignalRefCount.Load() != 0 || IsSyscallFinished(Thread, ArchHelpers::Context::GetPc(ucontext));
    const uint64_t RestoredHostMask = MaskToHostSigMask(RestoredGuestMask | GetDeferredSignalsMask(ThreadObject, CheckIsNext));
    memcpy(&ArchHelpers::Context::GetUContext(ucontext)->uc_sigmask, &RestoredHostMask, sizeof(uint64_t));
  }
}

static bool IsAsyncSignal(const siginfo_t* Info, int Signal);

bool SignalDelegator::HandleDispatcherGuestSignal(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext,
                                                  GuestSigAction* GuestAction, stack_t* GuestStack) {
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  const bool WasInSigSuspend = ThreadObject->SignalInfo.InSigSuspend;

  // The guest's handler can make the thread go on elsewhere.
  RestoreFPCR(Thread, ucontext);
  auto ContextBackup = StoreThreadState(Thread, Signal, ucontext, true);

  auto Frame = Thread->CurrentFrame;

  // Ref count our faults
  // We use this to track if it is safe to clear cache
  ++Thread->CurrentFrame->SignalHandlerRefCounter;

  uint64_t OldPC = ArchHelpers::Context::GetPc(ucontext);
  const bool WasInJIT = CTX->IsAddressInCodeBuffer(Thread, OldPC);

  // Spill the SRA regardless of signal handler type
  // We are going to be returning to the top of the dispatcher which will fill again
  // Otherwise we might load garbage
  // A thunk call sets IN_THUNK_CALL only once every static register is spilled to the frame, and clears it
  // only once they are filled again. JIT or dispatcher code executing while IN_THUNK_CALL is set (DEF_OP(Thunk),
  // CallbackPtr prologue, CallbackReturn epilogue) may hold clobbered host values in static host registers
  // (notably x8 = guest RSP, which host thunks clobber with Linux syscall numbers). The frame holds the
  // authoritative guest state, so neither spill nor refill SRA here.
  const bool InThunkCall = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) != 0;
  const bool FprsUnspilled = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::SRA_FPR_UNSPILLED) != 0;

  if (WasInJIT && !InThunkCall) {
    uint32_t IgnoreMask {};
#ifdef ARCHITECTURE_arm64
    if (Frame->InSyscallInfo != 0) {
      // We are in a syscall, this means we are in a weird register state
      // We need to spill SRA but only some of it, since some values have already been spilled
      // Lower 16 bits tells us which registers are already spilled to the context
      // So we ignore spilling those ones
      IgnoreMask = Frame->InSyscallInfo & 0xFFFF;
    } else {
      // We must spill everything
      IgnoreMask = 0;
    }
#endif

    // We are in jit, SRA must be spilled
    SpillSRA(Thread, ucontext, IgnoreMask);
#ifdef ARCHITECTURE_arm64
    // SpillSRA wrote pinned upper halves into Frame->State.avx_high; keep ContextBackup in sync
    // so HandlerChangedRegisters compares against the spilled values rather than stale pre-loop state.
    memcpy(ContextBackup->GuestState.avx_high, Frame->State.avx_high, sizeof(Frame->State.avx_high));
#endif

    ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INJIT;
    ContextBackup->BlockStackSize = CTX->GetBlockStackSize(Thread, OldPC);
    if (IgnoreMask == 0 && IsAsyncSignal(static_cast<const siginfo_t*>(info), Signal)) {
      ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_EXACT_STATE;
    }
  } else if (WasInJIT && InThunkCall) {
    // Reconstruct the thunk instruction RIP without touching the already-spilled static GPRs.
    Frame->State.rip = CTX->RestoreRIPFromHostPC(Thread, OldPC);
    if (FprsUnspilled) {
      SpillSRAFPRs(Thread, ucontext);
      ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_FPR_IN_UCONTEXT;
    }
  } else if (IsAddressInDispatcher(OldPC) && !InThunkCall) {
    if (FprsUnspilled) {
      // Interrupted in the dispatcher's NoFP direct-passthrough syscall path (pre-svc check or svc #0):
      // all static GPRs, NZCV, PF/AF, and guest RIP are already in Frame->State, while static FPRs
      // (v16..v31) remain live in ucontext. Spill FPRs to Frame->State and do NOT set
      // CONTEXT_FLAG_INDISPATCHER (which would overwrite syscall GPRs on sigreturn).
      SpillSRAFPRs(Thread, ucontext);
      ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_FPR_IN_UCONTEXT;
    } else {
      // Signals only arrive at points where the dispatcher holds the guest state in both the frame and the static registers.
      ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INDISPATCHER;
    }
  } else if (FprsUnspilled) {
    // Interrupted inside a NoFP leaf thunk (e.g., host kernel vDSO): static GPRs and guest RIP are already
    // in Frame->State (Op_Thunk stores the RIP of the thunk before setting IN_THUNK_CALL |
    // SRA_FPR_UNSPILLED), while static FPRs (v16..v31) remain live in ucontext.
    SpillSRAFPRs(Thread, ucontext);
    ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_FPR_IN_UCONTEXT;
  }

  // The guest handler isn't in a syscall, even when the signal arrived in the syscall handler. StoreThreadState saved the
  // interrupted code's value, and the handler's rt_sigreturn restores it.
  Thread->CurrentFrame->InSyscallInfo = 0;

  if (ThreadObject->SyscallUserDispatch.TrapSignal != 0 && ThreadObject->SyscallUserDispatch.TrapSignal == Signal) {
    ThreadObject->SyscallUserDispatch.TrapSignal = 0;
    ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_SYSCALL_TRAP;
  }

  uint64_t OldGuestSP = Frame->State.gregs[FEXCore::X86State::REG_RSP];
  stack_t FrameAltStack = FEXCore::Utils::SignalDelegatorHelpers::FormatGuestAltStackStatus(*GuestStack, OldGuestSP);

  // siginfo_t
  siginfo_t* HostSigInfo = reinterpret_cast<siginfo_t*>(info);

  ContextBackup->OriginalRIP = Thread->CurrentFrame->State.rip;
  uint32_t eflags = CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0);
  ContextBackup->OriginalEFLAGS = eflags;

  SetFaultFields(Thread, ContextBackup, Signal, HostSigInfo, ucontext);

  // The guest's stack can be on a page with translated code, which is write-protected. Writing the frame then raises SIGSEGV. If the stack
  // is behind the end of a mapped file, it raises SIGBUS. If the guest sends one of these meanwhile, that waits for the next check for
  // signals, because InSyscallInfo is already 0.
  BeginFaultingAccess(ThreadObject, FaultSignals);

  const bool SigInfoFrame = (GuestAction->sa_flags & SA_SIGINFO) == SA_SIGINFO;
  const FrameLayout Layout = GetFrameLayout(Is64BitMode, SupportsAVX, SigInfoFrame);
  const uint64_t NewGuestSP = PlaceFrame(*GuestAction, *GuestStack, OldGuestSP, Layout);
  if (NewGuestSP == 0) {
    // No frame, see below
  } else if (Is64BitMode) {
    SetupFrame_x64(Thread, ContextBackup, Frame, Signal, HostSigInfo, ucontext, GuestAction, &FrameAltStack, NewGuestSP, Layout, eflags);
  } else if (SigInfoFrame) {
    SetupRTFrame_ia32(Thread, ContextBackup, Frame, Signal, HostSigInfo, ucontext, GuestAction, &FrameAltStack, NewGuestSP, Layout, eflags);
  } else {
    SetupFrame_ia32(Thread, ContextBackup, Frame, Signal, HostSigInfo, ucontext, GuestAction, &FrameAltStack, NewGuestSP, Layout, eflags);
  }

  EndFaultingAccess(ThreadObject);

  // Linux does this first, so also if there is no frame.
  const auto GuestHandler = GuestAction->sigaction_handler.sigaction;
  if (GuestAction->sa_flags & SA_RESETHAND) {
    // SIGNAL_FOR_PAUSE is open in SignalHandlerThunk. Mask it, so that it can't stop this thread while it holds the lock.
    auto lk = FEXCore::MaskSignalsAndLockMutex(GuestDelegatorMutex);

    // Another thread can have installed an action without SA_RESETHAND before this one got the lock. That one stays.
    if (GuestAction->sa_flags & SA_RESETHAND) {
      // If SA_RESETHAND is set, then the signal handler is immediately reset to SIG_DFL.
      GuestAction->sigaction_handler.handler = SIG_DFL;

      // If this signal is not required by FEX then the host gets SIG_DFL as well. Not the action from before the guest's first one: that is
      // SIG_IGN if the program was started with the signal ignored.
      if (HostHandlers[Signal].Required.load(std::memory_order_relaxed) != true) {
        UpdateHostThunk(Signal);
      }
    }
  }

  if (NewGuestSP == 0) {
    // Put the thread back to where the signal found it. SyscallUserDispatch.TrapSignal stays 0, as that signal is gone. It would also be 0
    // again once the handler for the SIGSEGV returns, and until then it would change how the thread returns from another SIGSYS.
    ArchHelpers::Context::RestoreContext(ucontext, ContextBackup);
    memcpy(&Frame->State, &ContextBackup->GuestState, sizeof(FEXCore::Core::CPUState));
    Frame->AvxHighDirtyMask = 0xFFFF;
    Frame->InSyscallInfo = ContextBackup->InSyscallInfo;
    Frame->SynchronousFaultData.FaultToTopAndGeneratedException = ContextBackup->FaultToTopAndGeneratedException;
    --Frame->SignalHandlerRefCounter;
    ThreadObject->SignalInfo.InSigSuspend = WasInSigSuspend;
    if (ContextBackup->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_LEAVE_BLOCK) {
      LeaveBlockAtNextCheck(ThreadObject);
    }
    ThreadObject->SignalInfo.InterruptedSentFaultsAllowed =
      (ContextBackup->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_SENT_FAULTS_ALLOWED) != 0;
    return false;
  }

  // Linux does this for each signal with a handler, also if that runs on another stack.
  if (GuestStack->ss_flags & SS_AUTODISARM) {
    FEXCore::Utils::SignalDelegatorHelpers::DisarmGuestAltStack(*GuestStack);
  }

  Frame->State.rip = reinterpret_cast<uint64_t>(GuestHandler);
  Frame->State.gregs[FEXCore::X86State::REG_RSP] = NewGuestSP;

  // Linux clears DF, RF, and TF flags on signal.
  Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] = 1;
  Frame->State.SetPackedMiscFlags(Frame->State.GetPackedMiscFlags() & ~(1U << FEXCore::X86State::RFLAG_RF_LOC));
  Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0;

  // Linux resets the CS and SS registers on signal handler.
  // This way signal handlers always go back to their original operating mode.
  // Doesn't matter for 32-bit processes as they can only be 32-bit, but does
  // matter for 64-bit processes as they could have potentially installed a 32-bit code segment.
  Frame->State.cs_idx = (FEXCore::Core::CPUState::DEFAULT_USER_CS << 3) | 3;
  Frame->State.ss_idx = (5 << 3) | 3;
  Frame->State.cs_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.cs_idx));
  Frame->State.ss_cached = Frame->State.CalculateGDTBase(*Frame->State.GetSegmentFromIndex(Frame->State, Frame->State.ss_idx));
  if (!Is64BitMode) {
    // The handler of a 32-bit process also starts with the flat segment in DS and ES. FS and GS stay as they are.
    Frame->State.ds_idx = Frame->State.es_idx = Frame->State.ss_idx;
    Frame->State.ds_cached = Frame->State.es_cached = Frame->State.ss_cached;
  }

  // The guest starts its signal frame with a zero initialized FPU
  // Set that up now. Little bit costly but it's a requirement
  // This state will be restored on rt_sigreturn
  ResetFPUState(Frame);
#ifdef ARCHITECTURE_arm64
  // The handler starts with the FPCR of the interrupted code. The dispatcher doesn't set rounding and flush-to-zero in it.
  ArchHelpers::Context::SetArmFPCRFromMXCSR(ucontext, Frame->State.mxcsr);
#endif

  // Set the new PC
  ArchHelpers::Context::SetPc(ucontext, Config.AbsoluteLoopTopAddressFillSRA);
  ArchHelpers::Context::SetFillSRASingleInst(ucontext, false);
  // Set our state register to point to our guest thread data
  ArchHelpers::Context::SetState(ucontext, reinterpret_cast<uint64_t>(Frame));

  return true;
}

bool SignalDelegator::HandleSIGILL(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) {
  if (ArchHelpers::Context::GetPc(ucontext) == Config.SignalHandlerReturnAddress ||
      ArchHelpers::Context::GetPc(ucontext) == Config.SignalHandlerReturnAddressRT) {
    auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
    RestoreThreadState(Thread, ucontext,
                       ArchHelpers::Context::GetPc(ucontext) == Config.SignalHandlerReturnAddressRT ? RestoreType::TYPE_REALTIME :
                                                                                                      RestoreType::TYPE_NONREALTIME);

    // Ref count our faults
    // We use this to track if it is safe to clear cache
    --Thread->CurrentFrame->SignalHandlerRefCounter;

    if (ThreadObject->SignalInfo.DeferredSignalFrameCount != 0) {
      // Keep InterruptFaultPage in sync with the restored mask: re-arm to PROT_NONE if any
      // queued deferred signal is now deliverable, or disarm to RW if all remain blocked.
      UpdateInterruptFaultPage(ThreadObject);
    }
    return true;
  }

  if (ArchHelpers::Context::GetPc(ucontext) == Config.PauseReturnInstruction) {
    RestoreThreadState(Thread, ucontext, RestoreType::TYPE_PAUSE);

    // Ref count our faults
    // We use this to track if it is safe to clear cache
    --Thread->CurrentFrame->SignalHandlerRefCounter;
    return true;
  }

  const auto& Fault = Thread->CurrentFrame->SynchronousFaultData;
  if (Fault.FaultToTopAndGeneratedException && Fault.Signal == FEXCore::Core::FAULT_SIGFPE &&
      !IsAsyncSignal(static_cast<const siginfo_t*>(info), Signal)) {
    // The host has no instruction like HLT that always raises SIGFPE, so the JIT uses the one for SIGILL.
    siginfo_t GuestInfo {};
    GuestInfo.si_signo = SIGFPE;
    GuestInfo.si_code = Fault.si_code;
    HandleSignal(FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread), SIGFPE, &GuestInfo, ucontext);
    return true;
  }

  return false;
}

bool SignalDelegator::HandleSignalPause(FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) {
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  SignalEvent SignalReason = ThreadObject->SignalReason.load();
  auto Frame = Thread->CurrentFrame;

  // If this has interrupted the host's handler for another signal, signals that FEX itself needs are blocked. The thread leaves that
  // handler, for good or until it goes on, and then needs them: pausing ends with an instruction that raises SIGILL.
  const auto UnblockRequiredSignals = [&]() {
    auto& SignalMask = ArchHelpers::Context::GetUContext(ucontext)->uc_sigmask;
    uint64_t HostMask {};
    memcpy(&HostMask, &SignalMask, sizeof(HostMask));
    HostMask = MaskToHostSigMask(HostMask);
    memcpy(&SignalMask, &HostMask, sizeof(HostMask));
  };

  if (SignalReason == SignalEvent::Pause) {
    // Store our thread state so we can come back to this. That includes the signal mask.
    StoreThreadState(Thread, Signal, ucontext, false);
    UnblockRequiredSignals();

    const bool InThunkCall = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) != 0;
    const bool FprsUnspilled = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::SRA_FPR_UNSPILLED) != 0;
    if (CTX->IsAddressInCodeBuffer(Thread, ArchHelpers::Context::GetPc(ucontext)) && !InThunkCall) {
      // We are in jit, SRA must be spilled
#ifdef ARCHITECTURE_arm64
      // The pause handler only knows about the static registers.
      CTX->SpillPinnedVectorState(Thread, ArchHelpers::Context::GetPc(ucontext), ArchHelpers::Context::GetArmFPRs(ucontext));
#endif
      ArchHelpers::Context::SetPc(ucontext, Config.ThreadPauseHandlerAddressSpillSRA);
    } else {
      // We are in non-jit, SRA GPRs are already spilled; sync live FPRs if unspilled.
      if (FprsUnspilled) {
        SpillSRAFPRs(Thread, ucontext);
      }
#ifdef ARCHITECTURE_arm64
      // AFP is also still enabled in handlers that only use integers.
      // StoreThreadState already saved the original FPCR in ContextBackup so resume restores it.
      ArchHelpers::Context::ClearArmAFP(ucontext);
#endif
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      LOGMAN_THROW_A_FMT(!IsAddressInDispatcher(ArchHelpers::Context::GetPc(ucontext)) || InThunkCall || FprsUnspilled, "Signals in "
                                                                                                                        "dispatcher have "
                                                                                                                        "unsynchronized "
                                                                                                                        "context");
#endif
      ArchHelpers::Context::SetPc(ucontext, Config.ThreadPauseHandlerAddress);
    }

    // Set our state register to point to our guest thread data
    ArchHelpers::Context::SetState(ucontext, reinterpret_cast<uint64_t>(Frame));

    // Ref count our faults
    // We use this to track if it is safe to clear cache
    ++Thread->CurrentFrame->SignalHandlerRefCounter;

    ThreadObject->SignalReason.store(SignalEvent::Nothing);
    return true;
  }

  if (SignalReason == SignalEvent::Stop) {
    // Our thread is stopping
    // We don't care about anything at this point
    // Set the stack to our starting location when we entered the core and get out safely
    ArchHelpers::Context::SetSp(ucontext, Frame->ReturningStackLocation);
    UnblockRequiredSignals();

    // Our ref counting doesn't matter anymore
    Thread->CurrentFrame->SignalHandlerRefCounter = 0;

    // Set the new PC
    const bool InThunkCall = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) != 0;
    if (CTX->IsAddressInCodeBuffer(Thread, ArchHelpers::Context::GetPc(ucontext)) && !InThunkCall) {
      // We are in jit, SRA must be spilled
      ArchHelpers::Context::SetPc(ucontext, Config.ThreadStopHandlerAddressSpillSRA);
    } else {
      // We are in non-jit, SRA is already spilled; clear AFP before returning to host C++.
#ifdef ARCHITECTURE_arm64
      ArchHelpers::Context::ClearArmAFP(ucontext);
#endif
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      const bool FprsUnspilled = (Frame->InSyscallInfo & FEXCore::Core::CpuStateFrame::SRA_FPR_UNSPILLED) != 0;
      LOGMAN_THROW_A_FMT(!IsAddressInDispatcher(ArchHelpers::Context::GetPc(ucontext)) || InThunkCall || FprsUnspilled, "Signals in "
                                                                                                                        "dispatcher have "
                                                                                                                        "unsynchronized "
                                                                                                                        "context");
#endif
      ArchHelpers::Context::SetPc(ucontext, Config.ThreadStopHandlerAddress);
    }

    // If this thread was already sleeping (ThreadSleeping == true), SleepThread()
    // already decremented the idle counter; HandleThreadDeletion() skips
    // decrementing again so we never touch IdleWait's mutex from signal context.
    ThreadObject->SignalReason.store(SignalEvent::Nothing);
    return true;
  }

  if (SignalReason == SignalEvent::Return || SignalReason == SignalEvent::ReturnRT) {
    RestoreThreadState(Thread, ucontext, SignalReason == SignalEvent::ReturnRT ? RestoreType::TYPE_REALTIME : RestoreType::TYPE_NONREALTIME);

    // Ref count our faults
    // We use this to track if it is safe to clear cache
    --Thread->CurrentFrame->SignalHandlerRefCounter;

    if (ThreadObject->SignalInfo.DeferredSignalFrameCount != 0) {
      UpdateInterruptFaultPage(ThreadObject);
    }

    ThreadObject->SignalReason.store(SignalEvent::Nothing);
    return true;
  }
  return false;
}

void SignalDelegator::SignalThread(FEXCore::Core::InternalThreadState* Thread, SignalEvent Event) {
  auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
  ThreadObject->SignalReason.store(Event);
  FHU::Syscalls::tgkill(ThreadObject->ThreadInfo.PID, ThreadObject->ThreadInfo.TID, SignalDelegator::SIGNAL_FOR_PAUSE);
}

/**  @} */

static bool IsAsyncSignal(const siginfo_t* Info, int Signal) {
  if (Info->si_code <= SI_USER) {
    // If the signal is not from the kernel then it is always async.
    // This is because synchronous signals can be sent through tgkill,sigqueue and other methods.
    // SI_USER == 0 and all negative si_code values come from the user.
    return true;
  } else {
    // If the signal is from the kernel then it is async only if it isn't an explicit synchronous signal.
    switch (Signal) {
    // These are all synchronous signals.
    case SIGBUS:
    case SIGFPE:
    case SIGILL:
    case SIGSEGV:
    case SIGSYS:
    case SIGTRAP: return false;
    default: break;
    }
  }

  // Everything else is async and can be deferred.
  return true;
}

uint64_t SignalDelegator::GetGuestSignalHandlerMask(int Signal, uint64_t ExistingMask) const {
  const SignalHandler& Handler = HostHandlers[Signal];
  // POSIX/Linux signal delivery adds sa_mask (and Signal itself unless SA_NODEFER)
  // to the thread's existing blocked mask rather than replacing it.
  uint64_t NewMask = ExistingMask | Handler.GuestAction.sa_mask.Val;

  // If !SA_NODEFER then the new signal mask includes this signal
  if (!(Handler.GuestAction.sa_flags & SA_NODEFER)) {
    NewMask |= (1ULL << (Signal - 1));
  }

  constexpr uint64_t IgnoredSignalsMask = ~((1ULL << (SIGKILL - 1)) | (1ULL << (SIGSTOP - 1)));
  return NewMask & IgnoredSignalsMask;
}

uint64_t SignalDelegator::MaskToHostSigMask(uint64_t GuestMask) const {
  // Walk our required signals and stop masking them if requested
  for (size_t i = 0; i < MAX_SIGNALS; ++i) {
    if (HostHandlers[i + 1].Required.load(std::memory_order_relaxed)) {
      // Never mask our required signals
      GuestMask &= ~(1ULL << i);
    }
  }

  return GuestMask;
}

static bool HasSignalAllowedBySyscall(const FEX::HLE::ThreadStateObject* ThreadObject);

uint64_t SignalDelegator::GetDeferredSignalsMask(const FEX::HLE::ThreadStateObject* ThreadObject, bool CheckIsNext) const {
  // An instruction can raise these before the next check, like int3. If the host blocks such a signal, the kernel ends the process.
  constexpr uint64_t InstructionSignals = (1ULL << (SIGTRAP - 1)) | (1ULL << (SIGFPE - 1)) | (1ULL << (SIGSYS - 1));

  // The next handler can block any other signal, which then has to be pending in the kernel: sigtimedwait, signalfd, ppoll, other threads
  // and execve only look there. So let no more signals arrive until it starts. Not in a syscall that still has to run, because that can
  // wait for one of them, or go on for long. The same goes for a thunk.
  if (ThreadObject->Thread && ThreadObject->Thread->CurrentFrame && HasDeliverableDeferredSignal(ThreadObject)) {
    const uint64_t InSyscallInfo = ThreadObject->Thread->CurrentFrame->InSyscallInfo;
    const bool InThunkCall = (InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) != 0;
    if (!InThunkCall && (InSyscallInfo == 0 || CheckIsNext || HasSignalAllowedBySyscall(ThreadObject))) {
      return ~InstructionSignals;
    }
  }

  uint64_t Mask {};
  for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
    // A frame that the guest's mask blocks contributes only its own signal bit so it cannot re-deliver while queued;
    // the handler's sa_mask is applied when that handler is actually dispatched.
    Mask |= (1ULL << (ThreadObject->SignalInfo.DeferredSignalFrames[i].Signal - 1));
  }
  return Mask & ~InstructionSignals;
}

static bool IsDeliverable(const FEX::HLE::ThreadStateObject* ThreadObject, const FEX::HLE::ThreadStateObject::DeferredSignalState& Deferred) {
  return Deferred.AllowedBySyscall || (ThreadObject->SignalInfo.CurrentSignalMask.Val & (1ULL << (Deferred.Signal - 1))) == 0;
}

static bool HasSignalAllowedBySyscall(const FEX::HLE::ThreadStateObject* ThreadObject) {
  for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
    if (ThreadObject->SignalInfo.DeferredSignalFrames[i].AllowedBySyscall) {
      return true;
    }
  }
  return false;
}

bool SignalDelegator::HasDeliverableDeferredSignal(const FEX::HLE::ThreadStateObject* ThreadObject) const {
  for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
    if (IsDeliverable(ThreadObject, ThreadObject->SignalInfo.DeferredSignalFrames[i])) {
      return true;
    }
  }
  return false;
}

// If the guest's syscall is done, but its result is still on the way to the guest's registers.
bool SignalDelegator::IsSyscallFinished(const FEXCore::Core::InternalThreadState* Thread, uint64_t PC) const {
#ifdef ARCHITECTURE_arm64
  if (PC > Config.DirectSyscallAddress && PC <= Config.DirectSyscallDeferAddress) {
    return true;
  }

  // LastSyscall sets the flag right before the svc. At the svc, the host hasn't started, or it starts again after the signal (SA_RESTART).
  constexpr uint32_t SVC = 0xD400'0001;
  return (Thread->CurrentFrame->InSyscallInfo & FEXCore::Core::CpuStateFrame::SYSCALL_LAST_STEP) != 0 &&
         *reinterpret_cast<const uint32_t*>(PC) != SVC;
#else
  return false;
#endif
}

void SignalDelegator::UpdateInterruptFaultPage(const FEX::HLE::ThreadStateObject* ThreadObject) const {
  auto& Page = ThreadObject->Thread->InterruptFaultPage;
  const bool Fault = ThreadObject->SignalInfo.LeaveBlock || HasDeliverableDeferredSignal(ThreadObject);
  mprotect(reinterpret_cast<void*>(&Page), sizeof(Page), Fault ? PROT_NONE : (PROT_READ | PROT_WRITE));
  if (!Fault && ThreadObject->SignalInfo.LeaveBlock) {
    // Another thread has just set it, and may have protected the page before this has made it writable.
    mprotect(reinterpret_cast<void*>(&Page), sizeof(Page), PROT_NONE);
  }
}

bool SignalDelegator::HandleFrontendSIGSEGV(FEXCore::Core::InternalThreadState* Thread, int Signal, void* Info, void* UContext) {
  auto SigInfo = *static_cast<siginfo_t*>(Info);

#ifdef ARCHITECTURE_arm64
  if (Signal == SIGSEGV && (SigInfo.si_code == SEGV_MAPERR || SigInfo.si_code == SEGV_ACCERR)) {
    auto* GPRs = ArchHelpers::Context::GetArmGPRs(UContext);
    auto* PC = ArchHelpers::Context::GetArmPc(UContext);
    if (FEXCore::FaultSafeGuestRead::TryHandleFault(*PC, GPRs[0], GPRs[30])) {
      return true;
    }
  }
#endif

  if (Signal == SIGSEGV && (SigInfo.si_code == SEGV_MAPERR || SigInfo.si_code == SEGV_ACCERR)) {
    const auto Kind = FaultSafeUserMemAccess::ClassifyFaultLocation(ArchHelpers::Context::GetPc(UContext));
    if (Kind != FaultSafeUserMemAccess::FaultKind::None && SigInfo.si_code == SEGV_ACCERR) {
      const auto FaultAddr = reinterpret_cast<uintptr_t>(SigInfo.si_addr);
      if (FEXCore::Allocator::TryGrowMainThreadStack(FaultAddr)) {
        return true;
      }
      // Let SMC write-tracking unprotect writable guest pages holding translated code and
      // retry the store before treating the fault as EFAULT or a verification failure.
      if ((Kind == FaultSafeUserMemAccess::FaultKind::CopyToUser || Kind == FaultSafeUserMemAccess::FaultKind::VerifyWrite) &&
          FEX::HLE::_SyscallHandler && FEX::HLE::_SyscallHandler->TryHandleSMCWriteFault(Thread, FaultAddr)) {
        return true;
      }
    }

    if (FaultSafeUserMemAccess::TryHandleFault(UContext)) {
      return true;
    }
  }

#ifdef ARCHITECTURE_arm64
  const auto FaultAddr = reinterpret_cast<uintptr_t>(SigInfo.si_addr);
  const auto GuardSize = FEXCore::Utils::PooledAllocatorVirtualWithGuard::GetGuardPageSize();
  if (Signal == SIGSEGV && SigInfo.si_code == SEGV_ACCERR && Thread->JITGuardPage && FaultAddr >= Thread->JITGuardPage &&
      (FaultAddr - Thread->JITGuardPage) < GuardSize) {
    FEXCore::UncheckedLongJump::ManuallyLoadJumpBuf(Thread->RestartJump, Thread->JITGuardOverflowArgument,
                                                    ArchHelpers::Context::GetArmGPRs(UContext), ArchHelpers::Context::GetArmFPRs(UContext),
                                                    ArchHelpers::Context::GetArmPc(UContext));
    return true;
  }
#endif

  // If this fault is in the main thread stack guard region, we should try to grow the main thread stack.
  if (SigInfo.si_code == SEGV_ACCERR && FEXCore::Allocator::TryGrowMainThreadStack(reinterpret_cast<uintptr_t>(SigInfo.si_addr))) {
    return true;
  }

  return false;
}

// ppoll, pselect6, epoll_pwait and others have a signal mask of their own while they wait. If a signal ends the wait, Linux starts its
// handler before the thread gets back its own mask: the handler's sa_mask is added to the mask of the syscall, and only the frame has the
// mask of the thread. Returns the mask of the syscall if the signal has just ended one of them.
static std::optional<uint64_t> GetMaskOfInterruptedSyscall(int Signal, void* UContext) {
#ifdef ARCHITECTURE_arm64
  // The kernel has only changed the register of the result.
  const auto* GPRs = ArchHelpers::Context::GetArmGPRs(UContext);
  if (GPRs[0] != static_cast<uint64_t>(-EINTR)) {
    return std::nullopt;
  }

  auto Read = [](uint64_t Address, auto* Value) {
    return FaultSafeUserMemAccess::CopyFromUser(Value, reinterpret_cast<const void*>(Address), sizeof(*Value)) != EFAULT;
  };

  constexpr uint32_t SVC = 0xD400'0001;
  uint32_t Instruction {};
  if (!Read(ArchHelpers::Context::GetPc(UContext) - 4, &Instruction) || Instruction != SVC) {
    return std::nullopt;
  }

  uint64_t MaskAddress {};
  switch (GPRs[8]) {
  case SYSCALL_DEF(ppoll): MaskAddress = GPRs[3]; break;
  case SYSCALL_DEF(epoll_pwait):
  case SYSCALL_DEF(epoll_pwait2): MaskAddress = GPRs[4]; break;
  case SYSCALL_DEF(pselect6):
  case SYSCALL_DEF(io_pgetevents):
    // A struct with the address and the size.
    if (GPRs[5] == 0 || !Read(GPRs[5], &MaskAddress)) {
      return std::nullopt;
    }
    break;
  default: return std::nullopt;
  }

  uint64_t Mask {};
  if (MaskAddress == 0 || !Read(MaskAddress, &Mask)) {
    return std::nullopt;
  }

  // A signal that this mask blocks has arrived later, when the thread had its own mask again.
  if (Mask & (1ULL << (Signal - 1))) {
    return std::nullopt;
  }
  return Mask;
#else
  return std::nullopt;
#endif
}

void SignalDelegator::HandleGuestSignal(FEX::HLE::ThreadStateObject* ThreadObject, int Signal, void* Info, void* UContext) {
  auto Thread = ThreadObject->Thread;
  ucontext_t* _context = (ucontext_t*)UContext;
  auto SigInfo = *static_cast<siginfo_t*>(Info);

  auto MustDeferSignal = (Thread->CurrentFrame->State.DeferredSignalRefCount.Load() != 0);

  // Linux runs the handler of a signal that arrives during a syscall at its end: RIP is after the instruction and RAX has the result, like
  // -EINTR. Only if the syscall starts again after the handler, RIP is at the instruction and RAX has the number. pthread_cancel in
  // glibc 2.41 and musl tells from RIP if it can still cancel the thread. So once the syscall is done, wait until the frame shows it.
  MustDeferSignal |= IsSyscallFinished(Thread, ArchHelpers::Context::GetPc(UContext));

  // JIT and dispatcher code is only at a guest instruction boundary at its pending interrupt checks, and between them it
  // can hold guest state the frame can't show, like a register mid-update or an address computed from one. The same goes for
  // the C++ code that it calls for single instructions, like x87 operations: the guest's registers are wherever that code has
  // saved them, and the frame has old values. Wait for the next check, so the guest handler sees and changes exact state.
  // Not while the thread is marked as in a syscall or thunk: that state is exact as well, and a blocking syscall must be
  // interrupted. Nothing else that JIT code calls waits for something that needs a signal.
  const bool BetweenChecks = Thread->CurrentFrame->InSyscallInfo == 0;

  // A signal that only the mask of a syscall allows waits for the end of that syscall. Signals that arrive after it have to wait behind it.
  // If one of their handlers ran first, the waiting signal would interrupt it, even if the handler's sa_mask blocks it. The syscall has
  // ended with EINTR at that point, so it doesn't need a signal anymore. A thunk may go on and wait again.
  const bool BehindAllowedSignal =
    (Thread->CurrentFrame->InSyscallInfo & FEXCore::Core::CpuStateFrame::IN_THUNK_CALL) == 0 && HasSignalAllowedBySyscall(ThreadObject);

  std::optional<uint64_t> SyscallMask;
  if (!BetweenChecks && IsAsyncSignal(&SigInfo, Signal)) {
    SyscallMask = GetMaskOfInterruptedSyscall(Signal, UContext);
  }

  bool FromDeferredFault = false;
  if (Signal == SIGSEGV && SigInfo.si_code == SEGV_ACCERR && SigInfo.si_addr == reinterpret_cast<void*>(&Thread->InterruptFaultPage)) {
#ifdef ARCHITECTURE_arm64
    // C++ code checks as well when it releases a lock, but only the checks in JIT and dispatcher code are at an instruction
    // boundary. Leave the signal to the next one of those.
    const auto PC = ArchHelpers::Context::GetPc(UContext);
    MustDeferSignal |= BetweenChecks && !CTX->IsAddressInCodeBuffer(Thread, PC) && !IsAddressInDispatcher(PC);
#endif

    if (!MustDeferSignal) {
      // We just reached the end of the outermost signal-deferring section and faulted to check for pending signals.
      // Take the oldest deliverable (unblocked) signal from the queue, as Linux would have started its handler first.

      mprotect(reinterpret_cast<void*>(&Thread->InterruptFaultPage), sizeof(Thread->InterruptFaultPage), PROT_READ | PROT_WRITE);

      size_t SelectedIdx = ThreadObject->SignalInfo.DeferredSignalFrameCount;
      for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
        if (IsDeliverable(ThreadObject, ThreadObject->SignalInfo.DeferredSignalFrames[i])) {
          SelectedIdx = i;
          break;
        }
      }

      if (SelectedIdx == ThreadObject->SignalInfo.DeferredSignalFrameCount) {
        // Either no deferred signals remain, or every deferred signal is currently masked by
        // CurrentSignalMask (e.g. inside a synchronous SIGSEGV handler whose sa_mask blocks SIGUSR1).
        // Leave InterruptFaultPage RW and preserve uc_sigmask; rt_sigreturn or rt_sigprocmask will
        // re-arm InterruptFaultPage once a deferred signal becomes unblocked.
        if (ThreadObject->SignalInfo.LeaveBlock) {
          const uint64_t CheckPC = ArchHelpers::Context::GetPc(UContext);
          const bool InJIT = CTX->IsAddressInCodeBuffer(Thread, CheckPC);
          if (InJIT || IsAddressInDispatcher(CheckPC) || ThreadObject->IsInSyscallOrThunk()) {
            ResetLeaveBlock(ThreadObject);
            // A syscall or thunk doesn't go back to the block, so there is nothing left to do, also if this is a check in its C++ code. If
            // the page stayed protected, every later one there would fault for nothing.
            if (Thread->CurrentFrame->InSyscallInfo == 0) {
              if (InJIT) {
                LeaveBlock(Thread, UContext, false);
              } else {
                // The dispatcher has already looked up or translated the next block, and that can be the invalidated one. Look it up again.
                // The guest state is all in the frame.
                ArchHelpers::Context::SetPc(UContext, Config.AbsoluteLoopTopAddressFillSRA);
                ArchHelpers::Context::SetFillSRASingleInst(UContext, false);
              }
            }
          } else {
            // C++ code that the block has called, or that looks up or translates the next block. The thread goes on in a block that can be
            // the invalidated one, so leave this to the next check there. Skip this one.
            UpdateInterruptFaultPage(ThreadObject);
            ArchHelpers::Context::SetPc(UContext, CheckPC + 4);
          }
        }
        return;
      }

      const auto Selected = ThreadObject->SignalInfo.DeferredSignalFrames[SelectedIdx];
      for (size_t i = SelectedIdx; i + 1 < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
        ThreadObject->SignalInfo.DeferredSignalFrames[i] = ThreadObject->SignalInfo.DeferredSignalFrames[i + 1];
      }
      --ThreadObject->SignalInfo.DeferredSignalFrameCount;

      Signal = Selected.Signal;
      SigInfo = Selected.Info;
      SyscallMask = Selected.SyscallMask;
      // Remove only the popped signal's temporary defer mask while preserving CurrentSignalMask
      // (including any enclosing synchronous signal handler's sa_mask) and remaining deferred masks.
      const uint64_t RestoredHostMask =
        MaskToHostSigMask(ThreadObject->SignalInfo.CurrentSignalMask.Val | GetDeferredSignalsMask(ThreadObject, true));
      memcpy(&_context->uc_sigmask, &RestoredHostMask, sizeof(uint64_t));
      FromDeferredFault = true;

      // Until we re-protect the page to PROT_NONE, FEX will now *permanently* defer signals and /not/ check them.
      //
      // In order to return /back/ to a sane state, we wait for the rt_sigreturn to happen.
      // rt_sigreturn will check if there are any more deliverable deferred signals to handle
      // - If there are deliverable deferred signals
      //   - mprotect back to PROT_NONE
      //   - sigreturn will trampoline out to the previous fault address check, SIGSEGV and restart
      // - If there are *no* deliverable deferred signals
      //  - No need to mprotect, it is already RW
      // If this popped signal does NOT invoke a guest handler (SIG_IGN / DEFAULT_IGNORE / OldAction),
      // rt_sigreturn will never run, so we must re-protect InterruptFaultPage before returning if more deliverable frames remain.
    } else {
#ifdef ARCHITECTURE_arm64
      // If RefCount != 0 then that means we hit an access with nested signal-deferring sections, otherwise one in C++ code.
      // Increment the PC past the 4-byte InterruptFaultPage access (`str`/`ldr zr, [...]`) until we reach the outermost section.
      ArchHelpers::Context::SetPc(UContext, ArchHelpers::Context::GetPc(UContext) + 4);
      return;
#else
      // X86 should always be doing a refcount compare and branch since we can't guarantee instruction size.
      // ARM64 just always does the access to reduce branching overhead.
      ERROR_AND_DIE_FMT("X86 shouldn't hit this InterruptFaultPage");
#endif
    }
  } else if (IsAsyncSignal(&SigInfo, Signal) && ((ThreadObject->SignalInfo.CurrentSignalMask.Val & (1ULL << (Signal - 1))) ||
                                                 MustDeferSignal || BetweenChecks || BehindAllowedSignal)) {
    const bool SignalIsMasked = (ThreadObject->SignalInfo.CurrentSignalMask.Val & (1ULL << (Signal - 1))) != 0;

    // ppoll, pselect6, epoll_pwait and others have a mask of their own while they wait. If a signal arrives that only this mask allows,
    // they end with EINTR, and Linux runs the handler before the thread goes on. The host has done the same up to here. Without a mask of
    // a syscall, it doesn't send a signal that the guest has blocked, except the ones that FEX itself needs.
    bool AllowedBySyscall = SignalIsMasked && !BetweenChecks && !HostHandlers[Signal].Required.load(std::memory_order_relaxed);
    const bool SignalIsDeliverable = !SignalIsMasked || AllowedBySyscall;

    // Peek into sigset_t implementation details, extracting the __val member for glibc and __bits for musl
    auto& [sigmask_val] = _context->uc_sigmask;
    static_assert(sizeof(sigmask_val[0]) == sizeof(uint64_t), "Unknown sigset_t layout");

    // If the signal is asynchronous (as determined by si_code) and either currently blocked by the
    // guest signal mask (e.g. a Required host signal like SIGSEGV/SIGILL/SIGBUS raised while masked
    // by sigprocmask or an active handler's sa_mask) or FEX must defer it to a safe boundary, queue
    // it in DeferredSignalFrames so siginfo, RT multiplicity, and rt_sigreturn/sigprocmask/sigsuspend
    // delivery are preserved.
    // Standard (non-realtime) signals (1..31) do not queue on Linux: coalesce duplicates
    // (which can arrive with SA_NODEFER or while masked) instead of consuming additional slots.
    constexpr int LINUX_SIGRTMIN = 32;
    if (Signal < LINUX_SIGRTMIN) {
      for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
        auto& Deferred = ThreadObject->SignalInfo.DeferredSignalFrames[i];
        if (Deferred.Signal == Signal) {
          Deferred.AllowedBySyscall |= AllowedBySyscall;
          if (SyscallMask) {
            Deferred.SyscallMask = SyscallMask;
          }
          if (SignalIsDeliverable) {
            sigmask_val[0] |= MaskToHostSigMask(GetDeferredSignalsMask(ThreadObject, MustDeferSignal));
            mprotect(reinterpret_cast<void*>(&Thread->InterruptFaultPage), sizeof(Thread->InterruptFaultPage), PROT_NONE);
          }
          return;
        }
      }
    } else if (AllowedBySyscall) {
      // Realtime signals with the same number stay in order. If an older one is still blocked, the syscall has allowed that one.
      for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
        auto& Deferred = ThreadObject->SignalInfo.DeferredSignalFrames[i];
        if (Deferred.Signal == Signal && !Deferred.AllowedBySyscall) {
          Deferred.AllowedBySyscall = true;
          Deferred.SyscallMask = SyscallMask;
          AllowedBySyscall = false;
          break;
        }
      }
    }

    // Never allocate inside a signal handler. If the fixed queue is full, record as pending
    // without altering uc_sigmask so the signal mask cannot leak.
    if (ThreadObject->SignalInfo.DeferredSignalFrameCount >= ThreadStateObject::MAX_DEFERRED_SIGNALS) {
      ThreadObject->SignalInfo.PendingSignals |= 1ULL << (Signal - 1);
      return;
    }

    ThreadObject->SignalInfo.DeferredSignalFrames[ThreadObject->SignalInfo.DeferredSignalFrameCount++] = ThreadStateObject::DeferredSignalState {
      .Info = SigInfo,
      .Signal = Signal,
      .AllowedBySyscall = AllowedBySyscall,
      .SyscallMask = SyscallMask,
    };

    // Mask on the host what must not arrive while this is queued (if not Required), while preserving
    // already-blocked signals; the handler's sa_mask applies on dispatch.
    sigmask_val[0] |= MaskToHostSigMask(GetDeferredSignalsMask(ThreadObject, MustDeferSignal));

    // Only arm InterruptFaultPage when this signal is currently deliverable. Signals queued
    // because CurrentSignalMask blocks them will arm InterruptFaultPage once unmasked by
    // rt_sigreturn, GuestSigProcMask, or GuestSigSuspend.
    if (SignalIsDeliverable) {
      mprotect(reinterpret_cast<void*>(&Thread->InterruptFaultPage), sizeof(Thread->InterruptFaultPage), PROT_NONE);
    }

    // Postpone the remainder of signal handling logic until we process the SIGSEGV triggered by accessing InterruptFaultPage.
    return;
  }

  auto RearmDeferredFaultIfNeeded = [&]() {
    if (FromDeferredFault) {
      UpdateInterruptFaultPage(ThreadObject);
    }
  };

  // Let the host take first stab at handling the signal
  SignalHandler& Handler = HostHandlers[Signal];

  // Remove the pending signal
  ThreadObject->SignalInfo.PendingSignals &= ~(1ULL << (Signal - 1));

  // An instruction that raised a signal can't go on. If that signal is blocked or ignored, Linux ends the process and doesn't run a
  // handler. The host doesn't do this for the signals that FEX itself needs, as those are never blocked or ignored there.
  const bool SignalIsBlocked = (ThreadObject->SignalInfo.CurrentSignalMask.Val & (1ULL << (Signal - 1))) != 0;
  const bool SignalIsIgnored = Handler.GuestAction.sigaction_handler.handler == SIG_IGN ||
                               (Handler.GuestAction.sigaction_handler.handler == SIG_DFL && Handler.OldAction.handler == SIG_IGN);
  bool ForceDefault = (SignalIsBlocked || SignalIsIgnored) && !IsAsyncSignal(&SigInfo, Signal);

  // We have an emulation thread pointer, we can now modify its state
  if (ForceDefault || Handler.GuestAction.sigaction_handler.handler == SIG_DFL) {
    if (Handler.DefaultBehaviour == DEFAULT_TERM || Handler.DefaultBehaviour == DEFAULT_COREDUMP) {
      // Let the signal fall through to the unhandled path
      // This way the parent process can know it died correctly
    }
  } else if (Handler.GuestAction.sigaction_handler.handler == SIG_IGN) {
    RearmDeferredFaultIfNeeded();
    return;
  } else {
    // Returns false and changes nothing if the guest's stack can't take the signal frame
    auto EnterGuestHandler = [&](int GuestSignal, siginfo_t* GuestSigInfo) {
      SignalHandler& GuestSignalHandler = HostHandlers[GuestSignal];
      if (!GuestSignalHandler.GuestHandler(Thread, GuestSignal, GuestSigInfo, UContext, &GuestSignalHandler.GuestAction,
                                           &ThreadObject->SignalInfo.GuestAltStack)) {
        return false;
      }

      // POSIX/Linux signal delivery ORs sa_mask (and Signal unless SA_NODEFER) into the existing blocked mask.
      const uint64_t NewGuestMask = GetGuestSignalHandlerMask(GuestSignal, SyscallMask.value_or(ThreadObject->SignalInfo.CurrentSignalMask.Val));
      ThreadObject->SignalInfo.CurrentSignalMask.Val = NewGuestMask;

      // Signals that arrived together with this one interrupt its handler, or run after it.
      for (size_t i = 0; i < ThreadObject->SignalInfo.DeferredSignalFrameCount; ++i) {
        ThreadObject->SignalInfo.DeferredSignalFrames[i].SyscallMask.reset();
      }

      const uint64_t NewHostMask = MaskToHostSigMask(NewGuestMask | GetDeferredSignalsMask(ThreadObject, true));
      memcpy(&_context->uc_sigmask, &NewHostMask, sizeof(uint64_t));

      // Keep InterruptFaultPage in sync with remaining deferred frames under NewGuestMask:
      // re-arm to PROT_NONE if another unblocked deferred signal remains (so a long-running or
      // non-returning handler cannot starve it), or disarm to RW if NewGuestMask blocks them all.
      if (ThreadObject->SignalInfo.DeferredSignalFrameCount != 0) {
        UpdateInterruptFaultPage(ThreadObject);
      }
      return true;
    };

    const bool WasAsync = IsAsyncSignal(&SigInfo, Signal);
    if (EnterGuestHandler(Signal, &SigInfo)) {
      // We handled this signal, continue running
      return;
    }

    // Like Linux, drop a signal that the guest's stack has no place for, and raise a SIGSEGV instead. The guest can handle it on another
    // stack. If it doesn't, or if there is no place for that signal either, it ends the process.
    const SignalHandler& FaultHandler = HostHandlers[SIGSEGV];
    const auto FaultAction = FaultHandler.GuestAction.sigaction_handler.handler;
    const bool FaultIsBlocked = (SyscallMask.value_or(ThreadObject->SignalInfo.CurrentSignalMask.Val) & (1ULL << (SIGSEGV - 1))) != 0;
    if (Signal != SIGSEGV && !FaultIsBlocked && FaultAction != SIG_DFL && FaultAction != SIG_IGN) {
      siginfo_t StackFault {};
      StackFault.si_signo = SIGSEGV;
      StackFault.si_code = SI_KERNEL;
      // The frame gets these instead if the dropped signal was for an exception that FEX has raised itself.
      auto& FaultData = Thread->CurrentFrame->SynchronousFaultData;
      FaultData.Signal = SIGSEGV;
      FaultData.si_code = SI_KERNEL;
      FaultData.FaultAddress = 0;
      if (EnterGuestHandler(SIGSEGV, &StackFault)) {
        // The thread is still where the dropped signal has interrupted it. If that was between two instructions, it can enter its code
        // again after the handler. The SIGSEGV doesn't tell this, because it is like one for a fault.
        auto* ContextBackup = reinterpret_cast<ArchHelpers::Context::ContextBackup*>(ArchHelpers::Context::GetSp(UContext));
        if (WasAsync && (ContextBackup->Flags & ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_INJIT)) {
          ContextBackup->Flags |= ArchHelpers::Context::ContextFlags::CONTEXT_FLAG_EXACT_STATE;
        }
        return;
      }
    }

    Signal = SIGSEGV;
    SigInfo = {};
    ForceDefault = true;
  }

  // Unhandled crash
  // Call back in to the previous handler
  if (!ForceDefault && (Handler.OldAction.sa_flags & SA_SIGINFO)) {
    Handler.OldAction.sigaction(Signal, &SigInfo, UContext);
  } else if (!ForceDefault && (Handler.OldAction.handler == SIG_IGN ||
                               (Handler.OldAction.handler == SIG_DFL && Handler.DefaultBehaviour == DEFAULT_IGNORE))) {
    // Do nothing
  } else if (ForceDefault || (Handler.OldAction.handler == SIG_DFL &&
                              (Handler.DefaultBehaviour == DEFAULT_COREDUMP || Handler.DefaultBehaviour == DEFAULT_TERM))) {
    CTX->FlushAndCloseCodeMap();

#ifndef FEX_DISABLE_TELEMETRY
    // In the case of signals that cause coredump or terminate, save telemetry early.
    // FEX is hard crashing at this point and won't hit regular shutdown routines.
    // Add the signal to the crash mask.
    FEXCORE_TELEMETRY_OR(TYPE_CRASH_MASK, (1ULL << Signal));
    if (Signal == SIGSEGV && reinterpret_cast<uint64_t>(SigInfo.si_addr) >= SyscallHandler::TASK_MAX_64BIT) {
      // Tried accessing invalid non-canonical x86-64 address.
      FEXCORE_TELEMETRY_SET(TYPE_UNHANDLED_NONCANONICAL_ADDRESS, 1);
    }
    SaveTelemetry();
#endif

    FEX::HLE::_SyscallHandler->TM.CleanupForExit();

    // Reassign back to DFL and crash
    signal(Signal, SIG_DFL);
    if (SigInfo.si_code != SI_KERNEL) {
      // If the signal wasn't sent by the kernel then we need to reraise it.
      // This is necessary since returning from this signal handler now might just continue executing.
      // eg: If sent from tgkill then the signal gets dropped and returns.
      // The guest can have blocked it: a division error arrives as SIGILL, so SIGFPE stays blocked on the host. Open it for the code that
      // this handler returns to, so that a core dump shows the state there. In this handler, SIGSEGV can be open.
      const uint64_t SignalMask = 1ULL << (Signal - 1);
      ::syscall(SYS_rt_sigprocmask, SIG_BLOCK, &SignalMask, nullptr, sizeof(SignalMask));
      ::sigdelset(&_context->uc_sigmask, Signal);
      FHU::Syscalls::tgkill(::getpid(), FHU::Syscalls::gettid(), Signal);
    }
  } else {
    Handler.OldAction.handler(Signal);
  }
  RearmDeferredFaultIfNeeded();
}

void SignalDelegator::SaveTelemetry() {
#ifndef FEX_DISABLE_TELEMETRY
  if (!ApplicationName.empty()) {
    FEXCore::Telemetry::Shutdown(ApplicationName);
  }
#endif
}

bool SignalDelegator::InstallHostThunk(int Signal) {
  SignalHandler& SignalHandler = HostHandlers[Signal];
  // If the host thunk is already installed for this, just return
  if (SignalHandler.Installed) {
    return false;
  }

  // Default flags for us
  SignalHandler.HostAction.sa_flags = SA_SIGINFO | SA_ONSTACK;
  if (Signal == SIGSEGV) {
    // The guest gets to know when an address isn't a canonical one because of its top byte. Before Linux 5.11 this does nothing.
    SignalHandler.HostAction.sa_flags |= SA_EXPOSE_TAGBITS;
  }

  bool Result = UpdateHostThunk(Signal);

  SignalHandler.Installed = Result;
  return Result;
}

bool SignalDelegator::UpdateHostThunk(int Signal) {
  SignalHandler& SignalHandler = HostHandlers[Signal];

  // Now install the thunk handler
  SignalHandler.HostAction.sigaction = SignalHandlerThunk;

  auto CheckAndAddFlags = [](uint64_t HostFlags, uint64_t GuestFlags, uint64_t Flags) {
    // If any of the flags don't match then update to the newest set
    if ((HostFlags ^ GuestFlags) & Flags) {
      // Remove all the flags from the host that we are testing for
      HostFlags &= ~Flags;
      // Copy over the guest flags being set
      HostFlags |= GuestFlags & Flags;
    }

    return HostFlags;
  };

  // Don't allow the guest to override flags for
  // SA_SIGINFO : Host always needs SA_SIGINFO
  // SA_ONSTACK : Host always needs the altstack
  // SA_RESETHAND : We don't support one shot handlers
  // SA_NODEFER : Host thunk must not be re-entered asynchronously while mutating signal state;
  //              guest SA_NODEFER is honored when computing uc_sigmask in HandleGuestSignal.
  // SA_RESTORER : We always need our host side restorer on x86-64, Couldn't use guest restorer anyway
  SignalHandler.HostAction.sa_flags =
    CheckAndAddFlags(SignalHandler.HostAction.sa_flags, SignalHandler.GuestAction.sa_flags, SA_NOCLDSTOP | SA_NOCLDWAIT | SA_RESTART);

#ifdef ARCHITECTURE_x86_64
#define SA_RESTORER 0x04000000
  SignalHandler.HostAction.sa_flags |= SA_RESTORER;
  SignalHandler.HostAction.restorer = sigrestore;
#endif

  // Mask all signals while the host SignalHandlerThunk executes so another async
  // signal cannot re-enter SignalHandlerThunk mid-SpillSRA, mid-DeferredSignalFrames mutation,
  // mid-RestoreThreadState, or while holding GuestDelegatorMutex (SA_RESETHAND).
  // This includes SIGILL, which FEX itself needs, as the guest can send that as well.
  // Guest masking (sa_mask and SA_NODEFER) is enforced via ucontext->uc_sigmask on return from the thunk.
  SignalHandler.HostAction.sa_mask = ~0ULL;

  // Not the one that stops threads: the handler for SIGSEGV can wait for a lock that a stopped thread holds.
  SignalHandler.HostAction.sa_mask &= ~(1ULL << (SIGNAL_FOR_PAUSE - 1));
  // And not SIGSEGV and SIGBUS, because the handlers access the guest's memory. Unblocking them only for that would cost each signal a
  // system call. SignalHandlerThunk doesn't let those that the guest sends interrupt a handler.
  // The kernel still blocks them in their own handlers, and BeginFaultingAccess unblocks them there. If they were open from the start, and
  // another process sent them quickly, the kernel would put one frame on the other before a handler could run its first instruction, until
  // the stack for signals is full.
  SignalHandler.HostAction.sa_mask &= ~FaultSignals;

  // Check for SIG_IGN
  if (SignalHandler.GuestAction.sigaction_handler.handler == SIG_IGN && HostHandlers[Signal].Required.load(std::memory_order_relaxed) == false) {
    // We are ignoring this signal on the guest
    // Which means we need to ignore it on the host as well
    SignalHandler.HostAction.handler = SIG_IGN;
  }

  // Check for SIG_DFL
  if (SignalHandler.GuestAction.sigaction_handler.handler == SIG_DFL && HostHandlers[Signal].Required.load(std::memory_order_relaxed) == false) {
    // Default handler on guest and default handler on host
    // With coredump and terminate then expect fireworks, but that is what the guest wants
    SignalHandler.HostAction.handler = SIG_DFL;
  }

  // Only update the old action if we haven't ever been installed
  const int Result =
    ::syscall(SYS_rt_sigaction, Signal, &SignalHandler.HostAction, SignalHandler.Installed ? nullptr : &SignalHandler.OldAction, 8);
  if (Result < 0) {
    // Signal 32 and 33 are consumed by glibc. We don't handle this atm
    LogMan::Msg::AFmt("Failed to install host signal thunk for signal {}: {}", Signal, strerror(errno));
    return false;
  }

  return true;
}

void SignalDelegator::UninstallHostHandler(int Signal) {
  SignalHandler& SignalHandler = HostHandlers[Signal];

  ::syscall(SYS_rt_sigaction, Signal, &SignalHandler.OldAction, nullptr, 8);
}

void SignalDelegator::ForceExitSignal(int Signal) {
  // Match Linux force_exit_sig(): reset disposition to SIG_DFL, unblock Signal,
  // and deliver it so no installed guest handler or mask can catch or ignore it.
  kernel_sigaction DefaultAction {};
  DefaultAction.handler = SIG_DFL;
  ::syscall(SYS_rt_sigaction, Signal, &DefaultAction, nullptr, 8);

  const uint64_t SignalMask = 1ULL << (Signal - 1);
  ::syscall(SYS_rt_sigprocmask, SIG_UNBLOCK, &SignalMask, nullptr, 8);

  FHU::Syscalls::tgkill(::getpid(), ::gettid(), Signal);
}

void SignalDelegator::QueueSignal(pid_t tgid, pid_t tid, int Signal, siginfo_t* info, bool IgnoreMask) {
  bool WasIgnored {};
  bool WasMasked {};
  SignalHandler& SignalHandler = HostHandlers[Signal];
  if (SignalHandler.GuestAction.sigaction_handler.handler == SIG_IGN && IgnoreMask) {
    ::syscall(SYS_rt_sigaction, Signal, &SignalHandler.OldAction, nullptr, 8);
    WasIgnored = true;
  }

  // Get the current host signal mask
  uint64_t OldSignalMask {};
  const uint64_t SignalMask = 1ULL << (Signal - 1);
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, nullptr, &OldSignalMask, 8);
  if (OldSignalMask & SignalMask) {
    WasMasked = true;

    // Signal currently masked, unmask using SIG_SETMASK (not SIG_BLOCK)
    uint64_t Unmasked = OldSignalMask & ~SignalMask;
    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &Unmasked, nullptr, 8);
  }

  ::syscall(SYSCALL_DEF(rt_tgsigqueueinfo), tgid, tid, Signal, info);

  if (WasMasked) {
    // Restore previous mask
    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &OldSignalMask, nullptr, 8);
  }

  if (WasIgnored) {
    // Ignore again
    ::syscall(SYS_rt_sigaction, Signal, &SignalHandler.HostAction, nullptr, 8);
  }
}

SignalDelegator::SignalDelegator(FEXCore::Context::Context* _CTX, const std::string_view ApplicationName, bool SupportsAVX, bool SupportsSVE256)
  : CTX {_CTX}
  , ApplicationName {ApplicationName}
  , SupportsAVX {SupportsAVX}
  , SupportsSVE256 {SupportsSVE256} {
  // Signal zero isn't real
  HostHandlers[0].Installed = true;

  // We can't capture SIGKILL or SIGSTOP
  HostHandlers[SIGKILL].Installed = true;
  HostHandlers[SIGSTOP].Installed = true;

  if (HalfBarrierTSOEnabled()) {
    UnalignedHandlerType = FEXCore::ArchHelpers::Arm64::UnalignedHandlerType::HalfBarrier;
  } else {
    UnalignedHandlerType = FEXCore::ArchHelpers::Arm64::UnalignedHandlerType::NonAtomic;
  }

  // Most signals default to termination
  // These ones are slightly different
  static constexpr std::array<std::pair<int, SignalDelegator::DefaultBehaviourType>, 14> SignalDefaultBehaviours = {{
    {SIGQUIT, DEFAULT_COREDUMP},
    {SIGILL, DEFAULT_COREDUMP},
    {SIGTRAP, DEFAULT_COREDUMP},
    {SIGABRT, DEFAULT_COREDUMP},
    {SIGBUS, DEFAULT_COREDUMP},
    {SIGFPE, DEFAULT_COREDUMP},
    {SIGSEGV, DEFAULT_COREDUMP},
    {SIGCHLD, DEFAULT_IGNORE},
    {SIGCONT, DEFAULT_IGNORE},
    {SIGURG, DEFAULT_IGNORE},
    {SIGXCPU, DEFAULT_COREDUMP},
    {SIGXFSZ, DEFAULT_COREDUMP},
    {SIGSYS, DEFAULT_COREDUMP},
    {SIGWINCH, DEFAULT_IGNORE},
  }};

  for (const auto& [Signal, Behaviour] : SignalDefaultBehaviours) {
    HostHandlers[Signal].DefaultBehaviour = Behaviour;
  }

  // Register frontend SIGILL handler for forced assertion.
  RegisterFrontendHostSignalHandler(
    SIGILL,
    [](FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) -> bool {
      ucontext_t* _context = (ucontext_t*)ucontext;
      auto& mcontext = _context->uc_mcontext;
      uint64_t PC {};
#ifdef ARCHITECTURE_arm64
      PC = mcontext.pc;
#else
      PC = mcontext.gregs[REG_RIP];
#endif
      if (PC == reinterpret_cast<uint64_t>(&FEXCore::Assert::ForcedAssert)) {
        // This is a host side assert. Don't deliver this to the guest
        // We want to actually break here
        FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.Delegator->UninstallHostHandler(Signal);
        return true;
      }
      return false;
    },
    true);

  const auto PauseHandler = [](FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) -> bool {
    return FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.Delegator->HandleSignalPause(Thread, Signal, info, ucontext);
  };

  const auto GuestSignalHandler = [](FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext,
                                     GuestSigAction* GuestAction, stack_t* GuestStack) -> bool {
    return FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.Delegator->HandleDispatcherGuestSignal(
      Thread, Signal, info, ucontext, GuestAction, GuestStack);
  };

  const auto SigillHandler = [](FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) -> bool {
    return FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.Delegator->HandleSIGILL(Thread, Signal, info, ucontext);
  };

  const auto SigsegvHandler = [](FEXCore::Core::InternalThreadState* Thread, int Signal, void* info, void* ucontext) -> bool {
    return FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread)->SignalInfo.Delegator->HandleFrontendSIGSEGV(Thread, Signal,
                                                                                                                         info, ucontext);
  };

  // Register SIGILL signal handler.
  RegisterHostSignalHandler(SIGILL, SigillHandler, true);
  RegisterHostSignalHandler(SIGSEGV, SigsegvHandler, true);

#ifdef ARCHITECTURE_arm64
  // Register SIGBUS signal handler.
  const auto SigbusHandler = [](FEXCore::Core::InternalThreadState* Thread, int Signal, void* _info, void* ucontext) -> bool {
    siginfo_t* info = reinterpret_cast<siginfo_t*>(_info);
    auto* GPRs = ArchHelpers::Context::GetArmGPRs(ucontext);
    auto* PC = ArchHelpers::Context::GetArmPc(ucontext);
    if (info->si_code == BUS_ADRERR || info->si_code == BUS_OBJERR || info->si_code == BUS_ADRALN || info->si_code == BUS_MCEERR_AR) {
      if (FEXCore::FaultSafeGuestRead::TryHandleFault(*PC, GPRs[0], GPRs[30])) {
        return true;
      }
      // For example memory behind the end of a mapped file, or a userfaultfd range with UFFD_FEATURE_SIGBUS. The kernel returns EFAULT.
      if (FaultSafeUserMemAccess::TryHandleFault(ucontext)) {
        return true;
      }
    }
    if (!Thread->CTX->IsAddressInCodeBuffer(Thread, *PC)) {
      // Wasn't a sigbus in JIT code
      return false;
    }

    if (info->si_code != BUS_ADRALN) {
      // This only handles alignment problems
      return false;
    }

    auto ThreadObject = FEX::HLE::ThreadManager::GetStateObjectFromFEXCoreThread(Thread);
    return ThreadObject->SignalInfo.Delegator->HandleUnalignedAccess(ThreadObject, ucontext);
  };

  RegisterHostSignalHandler(SIGBUS, SigbusHandler, true);
#endif
  // Register pause signal handler.
  RegisterHostSignalHandler(SignalDelegator::SIGNAL_FOR_PAUSE, PauseHandler, true);

  // Guest signal handlers.
  for (uint32_t Signal = 0; Signal <= SignalDelegator::MAX_SIGNALS; ++Signal) {
    RegisterHostSignalHandlerForGuest(Signal, GuestSignalHandler);
  }
}

SignalDelegator::~SignalDelegator() {
  for (int i = 0; i < MAX_SIGNALS; ++i) {
    if (i == 0 || i == SIGKILL || i == SIGSTOP || !HostHandlers[i].Installed) {
      continue;
    }
    ::syscall(SYS_rt_sigaction, i, &HostHandlers[i].OldAction, nullptr, 8);
    HostHandlers[i].Installed = false;
  }
}

void SignalDelegator::RegisterTLSState(FEX::HLE::ThreadStateObject* Thread) {
  FEXCore::Allocator::RegisterTLSData(Thread->Thread);

  Thread->SignalInfo.Delegator = this;

  // Set up our signal alternative stack
  // This is per thread rather than per signal
  const auto AltStackLayout =
    FEXCore::Utils::SignalDelegatorHelpers::ComputeHostAltStackLayout(SIGSTKSZ, FEXCore::Allocator::GetHostPageSize());
  Thread->SignalInfo.AltStackPtr =
    FEXCore::Allocator::mmap(nullptr, AltStackLayout.TotalSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  LOGMAN_THROW_A_FMT(FEXCore::Utils::SignalDelegatorHelpers::IsValidMmapPtr(Thread->SignalInfo.AltStackPtr),
                     "Couldn't allocate stack pointer");
  FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(Thread->SignalInfo.AltStackPtr), AltStackLayout.TotalSize);
  stack_t altstack {};
  altstack.ss_sp = reinterpret_cast<void*>(reinterpret_cast<uint64_t>(Thread->SignalInfo.AltStackPtr) + 8);
  altstack.ss_size = AltStackLayout.TotalSize - 8;
  altstack.ss_flags = 0;

  // Copy the thread object to the start of the alt-stack
  memcpy(Thread->SignalInfo.AltStackPtr, &Thread, sizeof(void*));

  // Protect the first host page of the alt-stack for overflow protection.
  mprotect(Thread->SignalInfo.AltStackPtr, AltStackLayout.GuardSize, PROT_READ);

  // Register the alt stack
  const int Result = sigaltstack(&altstack, nullptr);
  if (Result == -1) {
    LogMan::Msg::EFmt("Failed to install alternative signal stack {}", strerror(errno));
  }

  // Get the current host signal mask
  ::syscall(SYS_rt_sigprocmask, 0, nullptr, &Thread->SignalInfo.CurrentSignalMask.Val, 8);

  Thread->SignalInfo.CanHandleFaults = true;
}

void SignalDelegator::UninstallTLSState(FEX::HLE::ThreadStateObject* Thread) {
  stack_t altstack {};
  altstack.ss_flags = SS_DISABLE;

  // Uninstall the alt stack before unmapping its backing memory.
  const int Result = sigaltstack(&altstack, nullptr);
  if (Result == -1) {
    LogMan::Msg::EFmt("Failed to uninstall alternative signal stack {}", strerror(errno));
  }

  // Clear allocator TLS before munmap so the 64-bit allocator's DeferredSignalRefCountGuard
  // cannot touch InterruptFaultPage while SIGSEGV is raw-masked on thread exit.
  FEXCore::Allocator::UninstallTLSData(Thread->Thread);

  if (FEXCore::Utils::SignalDelegatorHelpers::IsValidMmapPtr(Thread->SignalInfo.AltStackPtr)) {
    const auto AltStackLayout =
      FEXCore::Utils::SignalDelegatorHelpers::ComputeHostAltStackLayout(SIGSTKSZ, FEXCore::Allocator::GetHostPageSize());
    FEXCore::Allocator::munmap(Thread->SignalInfo.AltStackPtr, AltStackLayout.TotalSize);
  }

  Thread->SignalInfo.AltStackPtr = nullptr;
}

void SignalDelegator::InstallOrUpdateRequiredHostThunk(int Signal, bool Required) {
  HostHandlers[Signal].Required = Required;
  if (Signal == 0 || Signal == SIGKILL || Signal == SIGSTOP) {
    return;
  }
  if (!InstallHostThunk(Signal) && Required) {
    UpdateHostThunk(Signal);
  }
}

void SignalDelegator::FrontendRegisterHostSignalHandler(int Signal, bool Required) {
  // Linux signal handlers are per-process rather than per thread
  // Multiple threads could be calling in to this
  std::lock_guard lk(HostDelegatorMutex);
  InstallOrUpdateRequiredHostThunk(Signal, Required);
}

void SignalDelegator::FrontendRegisterFrontendHostSignalHandler(int Signal, bool Required) {
  // Linux signal handlers are per-process rather than per thread
  // Multiple threads could be calling in to this
  std::lock_guard lk(HostDelegatorMutex);
  InstallOrUpdateRequiredHostThunk(Signal, Required);
}

void SignalDelegator::RegisterHostSignalHandlerForGuest(int Signal, FEX::HLE::HostSignalDelegatorFunctionForGuest Func) {
  std::lock_guard lk(HostDelegatorMutex);
  HostHandlers[Signal].GuestHandler = std::move(Func);
}

void SignalDelegator::RegisterFrontendHostSignalHandler(int Signal, HostSignalDelegatorFunction Func, bool Required) {
  SetFrontendHostSignalHandler(Signal, std::move(Func));
  FrontendRegisterFrontendHostSignalHandler(Signal, Required);
}

uint64_t SignalDelegator::RegisterGuestSignalHandler(int Signal, const GuestSigAction* Action, GuestSigAction* OldAction) {
  // Invalid signal specified (signal numbers are 1..MAX_SIGNALS)
  if (!FEXCore::Utils::SignalDelegatorHelpers::IsValidGuestSignal(Signal, MAX_SIGNALS)) {
    return -EINVAL;
  }

  // These signal dispositions can't be changed on Linux
  if (Action && (Signal == SIGKILL || Signal == SIGSTOP)) {
    return -EINVAL;
  }

  // Copy Action from guest memory before masking SIGSEGV so any MTRACK write-protection fault
  // or bad guest pointer is handled normally instead of killing the process while SIGSEGV is masked.
  GuestSigAction NewAction {};
  if (Action) {
    NewAction = *Action;
  }

  GuestSigAction SavedOldAction {};
  {
    // Mask signals while holding GuestDelegatorMutex so an async signal cannot suspend this thread
    // (or re-enter via SA_RESETHAND in HandleDispatcherGuestSignal) while holding the lock.
    auto lk = FEXCore::MaskSignalsAndLockMutex(GuestDelegatorMutex);

    if (OldAction) {
      SavedOldAction = HostHandlers[Signal].GuestAction;
    }

    // Now assign the new action
    if (Action) {
      HostHandlers[Signal].GuestAction = NewAction;
      // Only attempt to install a new thunk handler if we were installing a new guest action
      if (!InstallHostThunk(Signal)) {
        UpdateHostThunk(Signal);
      }
    }
  }

  // Write OldAction back to guest memory after unmasking SIGSEGV.
  if (OldAction) {
    *OldAction = SavedOldAction;
  }

  return 0;
}

void SignalDelegator::ResetGuestSignalHandlers() {
  auto lk = FEXCore::MaskSignalsAndLockMutex(GuestDelegatorMutex);
  for (size_t Signal = 1; Signal < HostHandlers.size(); ++Signal) {
    if (Signal == SIGKILL || Signal == SIGSTOP || !HostHandlers[Signal].Installed) {
      // The guest can't or didn't change this one.
      continue;
    }

    auto& Action = HostHandlers[Signal].GuestAction;
    const bool Ignored = Action.sigaction_handler.handler == SIG_IGN;
    Action = {};
    if (Ignored) {
      Action.sigaction_handler.handler = SIG_IGN;
    }
    UpdateHostThunk(Signal);
  }
}

void SignalDelegator::CheckXIDHandler() {
  auto lk = FEXCore::MaskSignalsAndLockMutex(GuestDelegatorMutex);
  std::lock_guard lk2(HostDelegatorMutex);

  constexpr size_t SIGNAL_SETXID = 33;

  kernel_sigaction CurrentAction {};

  // Only update the old action if we haven't ever been installed
  const int Result = ::syscall(SYS_rt_sigaction, SIGNAL_SETXID, nullptr, &CurrentAction, 8);
  if (Result < 0) {
    LogMan::Msg::AFmt("Failed to get status of XID signal");
    return;
  }

  SignalHandler& HostHandler = HostHandlers[SIGNAL_SETXID];
  if (CurrentAction.handler != HostHandler.HostAction.handler) {
    // GLIBC overwrote our XID handler, reinstate our handler
    const int Result = ::syscall(SYS_rt_sigaction, SIGNAL_SETXID, &HostHandler.HostAction, nullptr, 8);
    if (Result < 0) {
      LogMan::Msg::AFmt("Failed to reinstate our XID signal handler {}", strerror(errno));
    }
  }
}

uint64_t SignalDelegator::RegisterGuestSigAltStack(FEX::HLE::ThreadStateObject* Thread, const stack_t* ss, stack_t* old_ss) {
  const uint64_t GuestSP = Thread->Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP];
  return static_cast<uint64_t>(FEXCore::Utils::SignalDelegatorHelpers::UpdateGuestSigAltStack(
    Thread->SignalInfo.GuestAltStack, GuestSP, ss, old_ss, X86_MINSIGSTKSZ));
}

static void CheckForPendingSignals(const FEX::HLE::ThreadStateObject* Thread) {
  // Do we have any pending signals that became unmasked?
  uint64_t PendingSignals = ~Thread->SignalInfo.CurrentSignalMask.Val & Thread->SignalInfo.PendingSignals;
  if (PendingSignals != 0) {
    for (int i = 0; i < 64; ++i) {
      if (PendingSignals & (1ULL << i)) {
        FHU::Syscalls::tgkill(Thread->ThreadInfo.PID, Thread->ThreadInfo.TID, i + 1);
        // We might not even return here which is spooky
      }
    }
  }
}

uint64_t SignalDelegator::GuestSigProcMask(FEX::HLE::ThreadStateObject* Thread, int how, const uint64_t* set, uint64_t* oldset, bool LastStep) {
  // The order in which we handle signal mask setting is important here
  // old and new can point to the same location in memory.
  // Even if the pointers are to same memory location, we must store the original signal mask
  // coming in to the syscall.
  // 1) Store old mask
  // 2) Set mask to new mask if exists
  // 3) Give old mask back
  uint64_t OldSet {};

  if (set) {
    // As in the kernel, a bad pointer comes before a bad how. Programs use that to find out if memory is readable.
    // Also read it before masking SIGSEGV, so that a fault is handled normally rather than crashing with SIGSEGV blocked.
    uint64_t GuestSet {};
    if (!FaultSafeUserMemAccess::TryCopyFromUser(&GuestSet, set, sizeof(GuestSet))) {
      return -EFAULT;
    }

    if (how != SIG_BLOCK && how != SIG_UNBLOCK && how != SIG_SETMASK) {
      return -EINVAL;
    }

    constexpr uint64_t IgnoredSignalsMask = ~((1ULL << (SIGKILL - 1)) | (1ULL << (SIGSTOP - 1)));
    const uint64_t MaskedSet = GuestSet & IgnoredSignalsMask;

    // Unconditionally mask all signals while reading/updating CurrentSignalMask, inspecting
    // DeferredSignalFrames, syncing InterruptFaultPage, and installing HostMask so an async
    // signal cannot race in between and leave HostMask or DeferredSignalFrames inconsistent.
    constexpr uint64_t AllSignals = ~0ULL;
    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &AllSignals, nullptr, 8);

    if (LastStep) {
      // The next signals arrive when the new mask is set, and wait for the result. This must not be set earlier: a signal that arrives
      // before all are masked has to run its handler at once. If it waited, the new mask could block it, and it would stay in
      // DeferredSignalFrames. The host doesn't know about it there, so a ppoll that allows it again would wait for another one.
      Thread->Thread->CurrentFrame->InSyscallInfo |= FEXCore::Core::CpuStateFrame::SYSCALL_LAST_STEP;
    }

    OldSet = Thread->SignalInfo.CurrentSignalMask.Val;
    uint64_t NewMask = OldSet;
    if (how == SIG_BLOCK) {
      NewMask |= MaskedSet;
    } else if (how == SIG_UNBLOCK) {
      NewMask &= ~MaskedSet;
    } else {
      NewMask = MaskedSet;
    }

    Thread->SignalInfo.CurrentSignalMask.Val = NewMask;
    std::atomic_signal_fence(std::memory_order_seq_cst);

    // Now actually set the host mask, keeping any still-deferred signals' masks applied while hiding
    // that required host signals cannot be masked.
    uint64_t HostMask = MaskToHostSigMask(NewMask | GetDeferredSignalsMask(Thread, LastStep));

    if (Thread->Thread && Thread->SignalInfo.DeferredSignalFrameCount != 0) {
      UpdateInterruptFaultPage(Thread);
    }

    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &HostMask, nullptr, 8);
  } else {
    OldSet = Thread->SignalInfo.CurrentSignalMask.Val;
  }

  // The new mask stays if this fails, so the signals that it allows still have to be sent
  const bool Stored = !oldset || FaultSafeUserMemAccess::TryCopyToUser(oldset, &OldSet, sizeof(OldSet));

  CheckForPendingSignals(Thread);

  return Stored ? 0 : -EFAULT;
}

uint64_t SignalDelegator::GuestSigPending(FEX::HLE::ThreadStateObject* Thread, uint64_t* set, size_t sigsetsize) {
  if (sigsetsize > sizeof(uint64_t)) {
    return -EINVAL;
  }

  uint64_t DeferredSignals {};
  for (size_t i = 0; i < Thread->SignalInfo.DeferredSignalFrameCount; ++i) {
    DeferredSignals |= 1ULL << (Thread->SignalInfo.DeferredSignalFrames[i].Signal - 1);
  }
  uint64_t Pending = (Thread->SignalInfo.PendingSignals | DeferredSignals) & Thread->SignalInfo.CurrentSignalMask.Val;

  sigset_t HostSet {};
  if (sigpending(&HostSet) == 0) {
    uint64_t HostSignals {};
    for (size_t i = 0; i < MAX_SIGNALS; ++i) {
      if (sigismember(&HostSet, i + 1)) {
        HostSignals |= (1ULL << i);
      }
    }

    // Merge the real pending signal mask as well
    Pending |= HostSignals;
  }
  if (sigsetsize > 0) {
    memcpy(set, &Pending, sigsetsize);
  }
  return 0;
}

uint64_t SignalDelegator::GuestSigSuspend(FEX::HLE::ThreadStateObject* Thread, uint64_t* set, size_t sigsetsize) {
  if (!FEXCore::Utils::SignalDelegatorHelpers::IsValidGuestSigSetSize(sigsetsize)) {
    return -EINVAL;
  }

  constexpr uint64_t IgnoredSignalsMask = ~((1ULL << (SIGKILL - 1)) | (1ULL << (SIGSTOP - 1)));
  // Read *set from guest memory before masking signals so bad pointers or MTRACK faults
  // still fault cleanly with SIGSEGV unmasked.
  const uint64_t SuspendMask = *set & IgnoredSignalsMask;

  // Mask all signals (including Required) before snapshotting CurrentSignalMask and
  // transitioning PreviousSuspendMask, CurrentSignalMask, and InSigSuspend together, so
  // no async signal can mutate CurrentSignalMask (via uc_sigmask) after the read and no
  // cross-thread Required signal can observe SuspendMask while InSigSuspend is still false.
  constexpr uint64_t AllSignals = ~0ULL;
  const uint64_t BlockAsyncMask = MaskToHostSigMask(~0ULL);
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &AllSignals, nullptr, 8);
  std::atomic_signal_fence(std::memory_order_seq_cst);

  const uint64_t SavedPreSuspendMask = Thread->SignalInfo.CurrentSignalMask.Val;
  Thread->SignalInfo.PreviousSuspendMask.Val = SavedPreSuspendMask;
  Thread->SignalInfo.CurrentSignalMask.Val = SuspendMask;
  Thread->SignalInfo.InSigSuspend = true;
  std::atomic_signal_fence(std::memory_order_seq_cst);

  // Deliver any FEX-queued deferred signals unblocked by SuspendMask before sleeping in host
  // rt_sigsuspend (the kernel does not know about FEX's per-thread deferred queue).
  // Triggering InterruptFaultPage while InSigSuspend is active lets HandleGuestSignal dispatch
  // an unblocked deferred frame (saving SavedPreSuspendMask for rt_sigreturn and clearing
  // InSigSuspend), or drain ignored frames and continue to host rt_sigsuspend.
  while (Thread->SignalInfo.InSigSuspend && Thread->Thread && HasDeliverableDeferredSignal(Thread)) {
    mprotect(reinterpret_cast<void*>(&Thread->Thread->InterruptFaultPage), sizeof(Thread->Thread->InterruptFaultPage), PROT_NONE);
    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &BlockAsyncMask, nullptr, 8);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    auto* FaultPage = reinterpret_cast<FEXCore::Core::NonAtomicRefCounter<uint64_t>*>(&Thread->Thread->InterruptFaultPage);
    FaultPage->Store(0);
    std::atomic_signal_fence(std::memory_order_seq_cst);
    ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &AllSignals, nullptr, 8);
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }

  uint64_t Result = static_cast<uint64_t>(-EINTR);
  if (Thread->SignalInfo.InSigSuspend) {
    // Move any overflow PendingSignals unblocked by SuspendMask into the kernel pending set
    // while AllSignals stays masked, so host rt_sigsuspend atomically unmasks HostSuspendMask
    // and wakes immediately without a lost-wakeup window for cross-thread Required signals.
    const uint64_t DeliverablePending = ~SuspendMask & Thread->SignalInfo.PendingSignals;
    if (DeliverablePending != 0) {
      Thread->SignalInfo.PendingSignals &= ~DeliverablePending;
      for (size_t i = 0; i < MAX_SIGNALS; ++i) {
        if (DeliverablePending & (1ULL << i)) {
          FHU::Syscalls::tgkill(Thread->ThreadInfo.PID, Thread->ThreadInfo.TID, static_cast<int>(i + 1));
        }
      }
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }

    const uint64_t HostSuspendMask = MaskToHostSigMask(SuspendMask | GetDeferredSignalsMask(Thread, false));
    const long SyscallRet = ::syscall(SYS_rt_sigsuspend, &HostSuspendMask, 8);
    Result = SyscallRet == -1 ? static_cast<uint64_t>(-errno) : static_cast<uint64_t>(SyscallRet);
  }

  // Re-mask AllSignals in case a guest signal handler ran and rt_sigreturn changed the host
  // signal mask, then restore the pre-suspend logical mask only if no guest signal handler
  // interrupted sigsuspend (which clears InSigSuspend and lets rt_sigreturn install the guest
  // frame's uc_sigmask, including any edits made by the handler).
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &AllSignals, nullptr, 8);
  std::atomic_signal_fence(std::memory_order_seq_cst);
  if (Thread->SignalInfo.InSigSuspend) {
    Thread->SignalInfo.InSigSuspend = false;
    Thread->SignalInfo.CurrentSignalMask.Val = SavedPreSuspendMask;
  }
  const uint64_t RestoredHostMask = MaskToHostSigMask(Thread->SignalInfo.CurrentSignalMask.Val | GetDeferredSignalsMask(Thread, true));
  if (Thread->Thread) {
    UpdateInterruptFaultPage(Thread);
  }
  ::syscall(SYS_rt_sigprocmask, SIG_SETMASK, &RestoredHostMask, nullptr, 8);

  CheckForPendingSignals(Thread);

  return Result;
}

uint64_t SignalDelegator::GuestSigTimedWait(uint64_t* set, siginfo_t* info, const struct timespec* timeout, size_t sigsetsize) {
  uint64_t Result = ::syscall(SYS_rt_sigtimedwait, set, info, timeout, sigsetsize);

  return Result == -1 ? -errno : Result;
}

uint64_t SignalDelegator::GuestSignalFD(int fd, const uint64_t* set, size_t sigsetsize, int flags) {
  if (!FEXCore::Utils::SignalDelegatorHelpers::IsValidGuestSigSetSize(sigsetsize)) {
    return -EINVAL;
  }

  sigset_t HostSet {};
  sigemptyset(&HostSet);

  for (size_t i = 0; i < MAX_SIGNALS; ++i) {
    if (HostHandlers[i + 1].Required.load(std::memory_order_relaxed)) {
      // For now skip our internal signals
      continue;
    }

    if (*set & (1ULL << i)) {
      sigaddset(&HostSet, i + 1);
    }
  }

  // XXX: This is a barebones implementation just to get applications that listen for SIGCHLD to work
  // In the future we need our own listern thread that forwards the result
  // Thread is necessary to prevent deadlocks for a thread that has signaled on the same thread listening to the FD and blocking is enabled
  uint64_t Result = signalfd(fd, &HostSet, flags);

  return Result == -1 ? -errno : Result;
}

fextl::unique_ptr<FEX::HLE::SignalDelegator>
CreateSignalDelegator(FEXCore::Context::Context* CTX, const std::string_view ApplicationName, bool SupportsAVX, bool SupportsSVE256) {
  return fextl::make_unique<FEX::HLE::SignalDelegator>(CTX, ApplicationName, SupportsAVX, SupportsSVE256);
}
} // namespace FEX::HLE
