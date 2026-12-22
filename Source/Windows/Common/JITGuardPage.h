// SPDX-License-Identifier: MIT
#pragma once
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/Utils/LongJump.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>

namespace FEX::Windows::JITGuardPage {
static constexpr bool IsAddressInJITGuardPage(uintptr_t GuardPage, uintptr_t Address,
                                              size_t GuardSize = FEXCore::Utils::FEX_PAGE_SIZE) {
  return GuardPage != 0 && Address >= GuardPage && (Address - GuardPage) < GuardSize;
}

static_assert(!IsAddressInJITGuardPage(0, 0));
static_assert(IsAddressInJITGuardPage(0x1000, 0x1000));
static_assert(IsAddressInJITGuardPage(0x1000, 0x1fff));
static_assert(!IsAddressInJITGuardPage(0x1000, 0x2000));
static_assert(IsAddressInJITGuardPage(0x10000, 0x10000, 0x10000));
static_assert(IsAddressInJITGuardPage(0x10000, 0x1ffff, 0x10000));
static_assert(!IsAddressInJITGuardPage(0x10000, 0x20000, 0x10000));

static inline bool HandleJITGuardPage(FEXCore::Core::InternalThreadState* Thread, void* Address, uint64_t* GPRs, __uint128_t* FPRs, uint64_t* PC) {
  const auto GuardSize = FEXCore::Utils::PooledAllocatorVirtualWithGuard::GetGuardPageSize();
  if (IsAddressInJITGuardPage(Thread->JITGuardPage, reinterpret_cast<uintptr_t>(Address), GuardSize)) {
    FEXCore::UncheckedLongJump::ManuallyLoadJumpBuf(Thread->RestartJump, Thread->JITGuardOverflowArgument, GPRs, FPRs, PC);
    return true;
  }

  return false;
}

} // namespace FEX::Windows::JITGuardPage
