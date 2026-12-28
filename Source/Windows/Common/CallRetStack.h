// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Core/Context.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/WinSyncAndSHMHelpers.h>
#include <FEXCore/Debug/InternalThreadState.h>

namespace FEX::Windows::CallRetStack {
// 64 KB guard pages match Windows allocation granularity and are a multiple of 4 KB, 16 KB,
// and 64 KB host page sizes so CallRetStackBase is always host-page-aligned for MADV_DONTNEED
// and guard pages are never merged into the committed RW stack mapping on 16 KB/64 KB hosts.
static constexpr size_t CALLRET_STACK_GUARD_SIZE = 64ULL * 1024;

struct CallRetStackInfo {
  uint64_t AllocationBase;
  uint64_t AllocationEnd;
  uint64_t DefaultLocation;
};

inline CallRetStackInfo GetInfoThread(FEXCore::Core::InternalThreadState* Thread) {
  const auto Bounds = FEXCore::Utils::WinSyncSHM::ComputeCallRetStackBounds(
    reinterpret_cast<uint64_t>(Thread->CallRetStackBase), FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, CALLRET_STACK_GUARD_SIZE);
  return {Bounds.AllocationBase, Bounds.AllocationEnd, Bounds.DefaultLocation};
}

inline void InitializeThread(FEXCore::Core::InternalThreadState* Thread) {
  // Allocate the call-ret stack with 64 KB guard pages on both sides
  const size_t TotalAllocSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE + 2 * CALLRET_STACK_GUARD_SIZE;
  void* CallRetStackAlloc = ::VirtualAlloc(nullptr, TotalAllocSize, MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS);
  if (!CallRetStackAlloc) {
    ERROR_AND_DIE_FMT("Failed to reserve call-ret stack ({} bytes)", TotalAllocSize);
  }

  FEXCore::Allocator::VirtualName("FEXMem_CallRetStacks", CallRetStackAlloc, TotalAllocSize);
  FEXCore::Allocator::VirtualTHPControl(CallRetStackAlloc, TotalAllocSize, FEXCore::Allocator::THPControl::Disable);

  void* StackBase = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(CallRetStackAlloc) + CALLRET_STACK_GUARD_SIZE);
  if (!::VirtualAlloc(StackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, MEM_COMMIT, PAGE_READWRITE)) {
    ::VirtualFree(CallRetStackAlloc, 0, MEM_RELEASE);
    ERROR_AND_DIE_FMT("Failed to commit call-ret stack ({} bytes)", FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  }

  Thread->CallRetStackBase = StackBase;
  Thread->CurrentFrame->State.callret_sp = GetInfoThread(Thread).DefaultLocation;
}

// Takes what GetInfoThread returned, as this must run after the DestroyThread of the context: until then, FEXCore can clear the call-ret
// stack of the thread from another one. If the memory was free, that could hit whatever has been allocated there since.
inline void Free(const CallRetStackInfo& Info) {
  if (Info.AllocationBase) {
    ::VirtualFree(reinterpret_cast<void*>(Info.AllocationBase), 0, MEM_RELEASE);
  }
}

inline bool HandleAccessViolation(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, uint64_t& CallRetSPReg) {
  const auto Base = reinterpret_cast<uint64_t>(Thread->CallRetStackBase);
  if (!Base) [[unlikely]] {
    return false;
  }
  const auto Bounds = FEXCore::Utils::WinSyncSHM::ComputeCallRetStackBounds(Base, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                                            CALLRET_STACK_GUARD_SIZE);
  if (Bounds.Valid && (Address - Bounds.AllocationBase) < (Bounds.AllocationEnd - Bounds.AllocationBase)) [[unlikely]] {
    LogMan::Msg::DFmt("Call-ret stack inbalance: {:X}", Address);
    CallRetSPReg = Bounds.DefaultLocation;
    return true;
  }
  return false;
}
} // namespace FEX::Windows::CallRetStack
