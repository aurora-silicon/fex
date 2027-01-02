// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-64
$end_info$
*/

#include "LinuxSyscalls/SyscallOutputs.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/Syscalls.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/HLE/SyscallHandler.h>

namespace FEX::HLE::x64 {

x64SyscallHandler::x64SyscallHandler(FEXCore::Context::Context* ctx, FEX::HLE::SignalDelegator* _SignalDelegation, FEX::HLE::ThunkHandler* ThunkHandler)
  : SyscallHandler {ctx, _SignalDelegation, ThunkHandler} {
  RegisterSyscallHandlers();
}

bool x64SyscallHandler::HasStoppableOutputs(int Number) {
  // futex stays direct. It is called often, and needs memory that can be written only for priority inheritance, for FUTEX_WAKE_OP, and if
  // the futex isn't marked as private.
  return Number != SYSCALL_x64_futex && HasSyscallOutputs<true>(Number);
}

void x64SyscallHandler::StopDirectSyscallsWithOutputs() {
  OutputsStopped.store(true);
  for (int Number = 0; Number < SYSCALL_x64_MAX; ++Number) {
    if (HasStoppableOutputs(Number)) {
      const auto Entry = std::atomic_ref(DirectPassthroughTable[Number]);
      if (Number == SYSCALL_x64_futex_wait || Number == SYSCALL_x64_futex_wake) {
        // Preserve unavailable slots and make repeated stops idempotent.
        const auto Host = Entry.load();
        if (Host == Number || Host == DIRECT_PASSTHROUGH_PRIVATE_FUTEX) {
          Entry.store(DIRECT_PASSTHROUGH_PRIVATE_FUTEX);
          continue;
        }
      }
      Entry.store(-1);
    }
  }
}

void x64SyscallHandler::RegisterSyscallHandlers() {
  FEX::HLE::RegisterEpoll(this);
  FEX::HLE::RegisterFD(this);
  FEX::HLE::RegisterFS(this);
  FEX::HLE::RegisterInfo(this);
  FEX::HLE::RegisterIO(this);
  FEX::HLE::RegisterMemory(this);
  FEX::HLE::RegisterSignals(this);
  FEX::HLE::RegisterThread(this);
  FEX::HLE::RegisterTimer(this);
  FEX::HLE::RegisterNotImplemented(this);
  FEX::HLE::RegisterStubs(this);

  // 64bit specific
  FEX::HLE::x64::RegisterEpoll(this);
  FEX::HLE::x64::RegisterFD(this);
  FEX::HLE::x64::RegisterInfo(this);
  FEX::HLE::x64::RegisterMemory(this);
  FEX::HLE::x64::RegisterSemaphore(this);
  FEX::HLE::x64::RegisterSignals(this);
  FEX::HLE::x64::RegisterThread(this);
  FEX::HLE::x64::RegisterTime(this);
  FEX::HLE::x64::RegisterNotImplemented(this);
  FEX::HLE::x64::RegisterPassthrough(this);

  // x86-64 has a gap of syscalls in the range of [335, 424) where there aren't any
  // These are defined that these must return -ENOSYS
  // This allows x86-64 to start using the common syscall numbers
  // Fill the gap to ensure that FEX doesn't assert
  constexpr int SYSCALL_GAP_BEGIN = 335;
  constexpr int SYSCALL_GAP_END = 424;

  const SyscallFunctionDefinition InvalidSyscall {
    .Ptr = reinterpret_cast<void*>(&UnimplementedSyscall),
    .NumArgs = 0,
#ifdef DEBUG_STRACE
    .StraceFmt = "Invalid",
#endif
  };
  std::fill(Definitions.begin() + SYSCALL_GAP_BEGIN, Definitions.begin() + SYSCALL_GAP_END, InvalidSyscall);
  std::fill(DirectPassthroughTable.begin() + SYSCALL_GAP_BEGIN, DirectPassthroughTable.begin() + SYSCALL_GAP_END, int16_t {-1});

#if PRINT_MISSING_SYSCALLS
  for (auto& Syscall : SyscallNames) {
    if (Definitions[Syscall.first].Ptr == reinterpret_cast<void*>(&UnimplementedSyscall)) {
      LogMan::Msg::DFmt("Unimplemented syscall: {}", Syscall.second);
    }
  }
#endif
}

fextl::unique_ptr<FEX::HLE::SyscallHandler>
CreateHandler(FEXCore::Context::Context* ctx, FEX::HLE::SignalDelegator* _SignalDelegation, FEX::HLE::ThunkHandler* ThunkHandler) {
  return fextl::make_unique<x64SyscallHandler>(ctx, _SignalDelegation, ThunkHandler);
}
} // namespace FEX::HLE::x64
