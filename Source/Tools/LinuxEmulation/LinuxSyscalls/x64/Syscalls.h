// SPDX-License-Identifier: MIT
/*
$info$
tags: LinuxSyscalls|syscalls-x86-64
$end_info$
*/

#pragma once

#include "LinuxSyscalls/Arm64/SyscallsEnum.h"
#include "LinuxSyscalls/FileManagement.h"
#include "LinuxSyscalls/Syscalls.h"
#include "LinuxSyscalls/x64/SyscallsEnum.h"

#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <span>

namespace FEX::HLE {
class SignalDelegator;
class SyscallHandler;
class ThunkHandler;
} // namespace FEX::HLE

namespace FEXCore::Core {
struct InternalThreadState;
}

namespace FEX::HLE::x64 {
class x64SyscallHandler final : public FEX::HLE::SyscallHandler {
public:
  x64SyscallHandler(FEXCore::Context::Context* ctx, FEX::HLE::SignalDelegator* _SignalDelegation, FEX::HLE::ThunkHandler* ThunkHandler);

  void* GuestMmap(FEXCore::Core::InternalThreadState* Thread, void* addr, size_t length, int prot, int flags, int fd, off_t offset) override {
    return FEX::HLE::SyscallHandler::GuestMmap(true, Thread, addr, length, prot, flags, fd, offset);
  }
  uint64_t GuestMunmap(FEXCore::Core::InternalThreadState* Thread, void* addr, uint64_t length) override {
    return FEX::HLE::SyscallHandler::GuestMunmap(true, Thread, addr, length);
  }


  std::span<const int16_t> GetDirectPassthroughTable() const override {
#if defined(ARCHITECTURE_arm64) && !defined(DEBUG_STRACE)
    if (Is64BitMode()) {
      return DirectPassthroughTable;
    }
#endif
    return {};
  }

  /// Unconditional accessor to the x86-64 -> ARM64 direct-passthrough table for tests.
  std::span<const int16_t> GetX64DirectPassthroughTable() const {
    return DirectPassthroughTable;
  }

  void RegisterSyscall_64(int SyscallNumber,
#ifdef DEBUG_STRACE
                          const fextl::string& TraceFormatString,
#endif
                          void* SyscallHandler, int ArgumentCount, int16_t DirectHostSyscall = -1) override {
    auto& Def = Definitions.at(SyscallNumber);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_THROW_A_FMT(Def.Ptr == reinterpret_cast<void*>(&UnimplementedSyscall), "Oops overwriting sysall problem, {}", SyscallNumber);
#endif
    Def.Ptr = SyscallHandler;
    Def.NumArgs = ArgumentCount;
#ifdef DEBUG_STRACE
    Def.StraceFmt = TraceFormatString;
#endif
    DirectPassthroughTable.at(SyscallNumber) = DirectHostSyscall;
  }

  void SetProcMapsInterception(bool Enabled) override {
    constexpr std::array<std::pair<int, int16_t>, 7> Slots = {{
      {SYSCALL_x64_read, FEX::HLE::Arm64::SYSCALL_Arm64_read},
      {SYSCALL_x64_readv, FEX::HLE::Arm64::SYSCALL_Arm64_readv},
      {SYSCALL_x64_pread_64, FEX::HLE::Arm64::SYSCALL_Arm64_pread_64},
      {SYSCALL_x64_preadv, FEX::HLE::Arm64::SYSCALL_Arm64_preadv},
      {SYSCALL_x64_preadv2, FEX::HLE::Arm64::SYSCALL_Arm64_preadv2},
      {SYSCALL_x64_lseek, FEX::HLE::Arm64::SYSCALL_Arm64_lseek},
      {SYSCALL_x64_dup, FEX::HLE::Arm64::SYSCALL_Arm64_dup},
    }};
    for (const auto& [X64Nr, Arm64Nr] : Slots) {
      const auto Entry = std::atomic_ref(DirectPassthroughTable[X64Nr]);
      const bool Stoppable = HasStoppableOutputs(X64Nr);
      const bool Direct = !Enabled && !(Stoppable && OutputsStopped.load());
      Entry.store(Direct ? Arm64Nr : int16_t {-1});
      if (Direct && Stoppable && OutputsStopped.load()) {
        // Another thread has stopped them just now, and may have been here first.
        Entry.store(-1);
      }
    }
  }

  void StopDirectSyscallsWithOutputs() override;

private:
  void RegisterSyscallHandlers();

  static bool HasStoppableOutputs(int Number);
  std::atomic<bool> OutputsStopped {};
  std::array<int16_t, SYSCALL_x64_MAX> DirectPassthroughTable = [] {
    std::array<int16_t, SYSCALL_x64_MAX> Table;
    Table.fill(-1);
    return Table;
  }();
};

fextl::unique_ptr<FEX::HLE::SyscallHandler>
CreateHandler(FEXCore::Context::Context* ctx, FEX::HLE::SignalDelegator* _SignalDelegation, FEX::HLE::ThunkHandler* ThunkHandler);

//////
// REGISTER_SYSCALL_IMPL implementation
// Given a syscall name + a lambda, and it will generate an strace string, extract number of arguments
// and register it as a syscall handler
//////

// RegisterSyscall base
// Deduces return, args... from the function passed
// Does not work with lambas, because they are objects with operator (), not functions
template<typename R, typename... Args>
void RegisterSyscall(SyscallHandler* Handler, int SyscallNumber, const char* Name,
                     R (*fn)(FEXCore::Core::CpuStateFrame* Frame, Args...), int16_t DirectHostSyscall = -1) {
#ifdef DEBUG_STRACE
  auto TraceFormatString = fextl::string(Name) + "(" + CollectArgsFmtString<Args...>() + ") = {}";
#endif
  Handler->RegisterSyscall_64(SyscallNumber,
#ifdef DEBUG_STRACE
                              TraceFormatString,
#endif
                              reinterpret_cast<void*>(fn), sizeof...(Args), DirectHostSyscall);
}

// Generic RegisterSyscall for lambdas
// Non-capturing lambdas can be cast to function pointers, but this does not happen on argument matching
// This is some glue logic that will cast a lambda and call the base RegisterSyscall implementation
template<class F>
void RegisterSyscall(SyscallHandler* _Handler, int num, const char* name, F f, int16_t DirectHostSyscall = -1) {
  RegisterSyscall(_Handler, num, name, +f, DirectHostSyscall);
}

void RegisterEpoll(FEX::HLE::SyscallHandler* Handler);
void RegisterFD(FEX::HLE::SyscallHandler* Handler);
void RegisterInfo(FEX::HLE::SyscallHandler* Handler);
void RegisterMemory(FEX::HLE::SyscallHandler* Handler);
void RegisterNotImplemented(FEX::HLE::SyscallHandler* Handler);
void RegisterPassthrough(FEX::HLE::SyscallHandler* Handler);
void RegisterSemaphore(FEX::HLE::SyscallHandler* Handler);
void RegisterSignals(FEX::HLE::SyscallHandler* Handler);
void RegisterThread(FEX::HLE::SyscallHandler* Handler);
void RegisterTime(FEX::HLE::SyscallHandler* Handler);

} // namespace FEX::HLE::x64

// Registers syscall for 64bit only
#define REGISTER_SYSCALL_IMPL_X64(name, lambda)                                        \
  do {                                                                                 \
    FEX::HLE::x64::RegisterSyscall(Handler, x64::SYSCALL_x64_##name, #name, (lambda)); \
  } while (false)
