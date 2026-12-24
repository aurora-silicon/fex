// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|common
desc: Handles atomic accesses of JIT code at addresses where the CPU can't do them
$end_info$
*/

#ifdef ARCHITECTURE_arm64
#include "ArchHelpers/MContext.h"
#include "LinuxSyscalls/SignalDelegator.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/ThreadManager.h"

#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>
#include <FEXCore/Utils/LongJump.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <sys/mman.h>

namespace FEX::HLE {
// One object, so that the compiler expects changes of AtomicState when SetJump returns for the second time.
struct UnalignedAccess {
  FEXCore::UncheckedLongJump::JumpBuf Jump;
  FEXCore::ArchHelpers::Arm64::EmulatedAtomicState AtomicState;
  // The fault that has ended it
  siginfo_t Fault;
  uint64_t ESR;
};

// Takes back the first store of an atomic that needs two, if the second one faulted because another thread took the write access away.
static void UndoHalfStore(const FEXCore::ArchHelpers::Arm64::HalfStore& Store) {
  if (Store.Size == 0) {
    return;
  }

  const size_t PageSize = FEXCore::Allocator::GetHostPageSize();
  void* const Page = reinterpret_cast<void*>(FEXCore::AlignDown(Store.Address, PageSize));
  // Without the check, a fault would end the process here.
  auto Undo = [&] {
    if (::madvise(Page, PageSize, MADV_POPULATE_WRITE) != 0) {
      return false;
    }
    uint64_t Actual;
    Store.TakeBack(Actual);
    return true;
  };

  // The protection of the memory can't change in between.
  const auto lk = FEXCore::MaskSignalsAndLockMutex(FEX::HLE::_SyscallHandler->VMATracking.Mutex);

  // EINVAL is for a mapping without write access. With other errors, the memory is gone.
  if (Undo() || errno != EINVAL) {
    return;
  }

  // Another thread's write to the open page doesn't fault. That is accepted, because without the undo the value would stay wrong for good.
  FEX::HLE::_SyscallHandler->WithWritablePageLocked(ArchHelpers::Context::WithoutIgnoredByte(Store.Address), Undo);
}

bool SignalDelegator::EndUnalignedAccess(FEX::HLE::ThreadStateObject* ThreadObject, const siginfo_t* Info, void* ucontext) {
  auto Access = ThreadObject->SignalInfo.CurrentUnalignedAccess.load();
  if (!Access || Info->si_code <= SI_USER) {
    return false;
  }

  ThreadObject->SignalInfo.CurrentUnalignedAccess = nullptr;
  Access->Fault = *Info;
  Access->ESR = ArchHelpers::Context::GetArmESR(ucontext);
  FEXCore::UncheckedLongJump::ManuallyLoadJumpBuf(Access->Jump, 1, ArchHelpers::Context::GetArmGPRs(ucontext),
                                                  ArchHelpers::Context::GetArmFPRs(ucontext), ArchHelpers::Context::GetArmPc(ucontext));
  return true;
}

bool SignalDelegator::HandleUnalignedAccess(FEX::HLE::ThreadStateObject* ThreadObject, void* ucontext) {
  auto Thread = ThreadObject->Thread;
  auto* GPRs = ArchHelpers::Context::GetArmGPRs(ucontext);
  const uint64_t PC = ArchHelpers::Context::GetPc(ucontext);
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedSIGBUSCount, 1);

  // SIGBUS stays blocked, as unblocking it would cost each of these accesses a system call, which makes them 18% slower. So one behind the
  // end of a mapped file ends the process.
  BeginFaultingAccess(ThreadObject, 1ULL << (SIGSEGV - 1));
  UnalignedAccess Access {};
  ThreadObject->SignalInfo.CurrentUnalignedAccess = &Access;
  if (FEXCore::UncheckedLongJump::SetJump(Access.Jump) == 0) {
    const auto Result = FEXCore::ArchHelpers::Arm64::HandleUnalignedAccess(Thread, GetUnalignedHandlerType(), PC, GPRs, Access.AtomicState);
    ThreadObject->SignalInfo.CurrentUnalignedAccess = nullptr;
    EndFaultingAccess(ThreadObject);
    ArchHelpers::Context::SetPc(ucontext, PC + Result.value_or(0));
    return Result.has_value();
  }

  EndFaultingAccess(ThreadObject);

  // The guest can't access the memory, so its instruction faults instead. The program must not see half of the result.
  UndoHalfStore(Access.AtomicState.Half);
  Access.AtomicState.Unlock();

  // x86 reports the operand's address if its first page faults, and otherwise the start of the second page. The emulation's access is
  // aligned down, so only the first case needs a correction.
  const uint64_t Address = Access.AtomicState.Address;
  if (FEXCore::AlignDown(reinterpret_cast<uint64_t>(Access.Fault.si_addr), FEXCore::Utils::FEX_PAGE_SIZE) ==
      FEXCore::AlignDown(Address, FEXCore::Utils::FEX_PAGE_SIZE)) {
    Access.Fault.si_addr = reinterpret_cast<void*>(Address);
  }
  ArchHelpers::Context::SetFault(ucontext, reinterpret_cast<uint64_t>(Access.Fault.si_addr), Access.ESR);
  // FEX's own handlers have already looked at it.
  HandleGuestSignal(ThreadObject, SIGSEGV, &Access.Fault, ucontext);
  return true;
}
} // namespace FEX::HLE
#endif
