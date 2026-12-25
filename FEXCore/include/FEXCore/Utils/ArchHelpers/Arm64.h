// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/SpinWaitLock.h>

#include <stdint.h>
#include <optional>

namespace FEXCore::Core {
struct InternalThreadState;
}

namespace FEXCore::ArchHelpers::Arm64 {
enum class UnalignedHandlerType {
  ///< Backpatch unaligned access to half-barrier based atomic.
  HalfBarrier,
  ///< Backpatch unaligned access to non-atomic.
  NonAtomic,
};

// The first store of an atomic that needs two, as long as the second one is missing.
struct HalfStore {
  uint64_t Address;
  uint64_t Old;
  uint64_t New;
  // The bits of the operand. Other threads can change the bytes beside it at any time.
  uint64_t Mask;
  // 0 if there is none
  size_t Size;

  // Puts the old bytes of the operand back. Returns false if the store has changed the operand and another thread has stored different
  // bytes since, so it can have used the half result. The value that is there in the end goes to Actual.
  FEX_DEFAULT_VISIBILITY bool TakeBack(uint64_t& Actual) const;
};

// How far HandleUnalignedAccess has come with an atomic that it emulates.
struct EmulatedAtomicState {
  // The guest's address of the operand, for an instruction of the JIT. The emulation uses aligned accesses, so it can also fault at another
  // address nearby.
  uint64_t Address {};
  // The lock of StrictInProcessSplitLocks, or null without that option. HandleUnalignedAccess sets it.
  uint32_t* StrictLock {};
  bool IsLocked {};
  HalfStore Half {};

  // A caller that goes on after a fault has to do this. If Half has a store, it takes that back first, or another thread that waits for
  // the lock sees it.
  void Unlock() {
    if (IsLocked) {
      IsLocked = false;
      FEXCore::Utils::SpinWaitLock::unlock(StrictLock);
    }
  }
};

/**
 * @brief On ARM64 handles an unaligned memory access that the JIT has done.
 *
 * This is an OS agnostic handler where the frontend must provide FEXCore with the information necessary to know if this is safe.
 * This does not check if the PC is within a JIT code buffer, the frontend must provide that safety with `CPUBackend::IsAddressInCodeBuffer`.
 *
 * @param HandleType Type of TSO handling to use.
 * @param ProgramCounter The location in memory for the instruction that did the access
 * @param GPRs The array of GPRs from the signal context. This will be modified and the host context needs to be updated on signal return.
 * @param AtomicState What is left to do for a caller that goes on if this faults.
 *
 * @return Returns a value if the unaligned access has been handled with how many bytes to modify the host PC
 * by. FEXCore will return a positive or negative offset depending on internal handling.
 */
[[nodiscard]]
FEX_DEFAULT_VISIBILITY std::optional<int32_t>
HandleUnalignedAccess(FEXCore::Core::InternalThreadState* Thread, UnalignedHandlerType HandleType, uintptr_t ProgramCounter, uint64_t* GPRs,
                      EmulatedAtomicState& AtomicState, bool IsJIT = true);
} // namespace FEXCore::ArchHelpers::Arm64
