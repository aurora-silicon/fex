// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/CallRetStackLayout.h>

#include <cerrno>
#include <cstdint>
#include <sys/mman.h>

TEST_CASE("CallRetStackLayout - Host page alignment for 4K, 16K, and 64K") {
  constexpr uint64_t Base = 0x7f0000000000ULL;
  constexpr size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;

  for (size_t HostPageSize : {size_t {4096}, size_t {16384}, size_t {65536}}) {
    const auto Layout = FEXCore::Utils::ComputeCallRetStackLayout(Base, HostPageSize, StackSize);

    CHECK(Layout.GuardSize == HostPageSize);
    CHECK(Layout.StackSize == StackSize);
    CHECK(Layout.TotalAllocSize == FEXCore::Utils::ComputeCallRetStackAllocSize(HostPageSize, StackSize));
    CHECK(Layout.TotalAllocSize == StackSize + 2 * HostPageSize);

    // Every boundary passed to mmap, mprotect, madvise(MADV_DONTNEED), and munmap must be host-page-aligned.
    CHECK((Layout.AllocationBase % HostPageSize) == 0);
    CHECK((Layout.StackBase % HostPageSize) == 0);
    CHECK((Layout.StackSize % HostPageSize) == 0);
    CHECK((Layout.AllocationEnd % HostPageSize) == 0);
    CHECK((Layout.TotalAllocSize % HostPageSize) == 0);

    // Guard pages bracket the usable stack cleanly with zero overlap.
    CHECK(Layout.StackBase - Layout.AllocationBase == HostPageSize);
    CHECK(Layout.AllocationEnd - (Layout.StackBase + Layout.StackSize) == HostPageSize);
    CHECK(Layout.DefaultLocation == Layout.StackBase + StackSize / 4);
    CHECK(Layout.DefaultLocation >= Layout.StackBase);
    CHECK(Layout.DefaultLocation < Layout.StackBase + Layout.StackSize);

    // Reverse calculation from StackBase used by GetCallRetStackInfo() / SIGSEGV handler / munmap.
    const auto FromBase = FEXCore::Utils::ComputeCallRetStackLayoutFromBase(Layout.StackBase, HostPageSize, StackSize);
    CHECK(FromBase.AllocationBase == Layout.AllocationBase);
    CHECK(FromBase.StackBase == Layout.StackBase);
    CHECK(FromBase.AllocationEnd == Layout.AllocationEnd);
    CHECK(FromBase.DefaultLocation == Layout.DefaultLocation);
    CHECK(FromBase.GuardSize == Layout.GuardSize);
    CHECK(FromBase.TotalAllocSize == Layout.TotalAllocSize);
  }

  // HostPageSize below FEX_PAGE_SIZE clamps safely to FEX_PAGE_SIZE.
  CHECK(FEXCore::Utils::ComputeCallRetStackGuardSize(0) == FEXCore::Utils::FEX_PAGE_SIZE);
  CHECK(FEXCore::Utils::ComputeCallRetStackGuardSize(2048) == FEXCore::Utils::FEX_PAGE_SIZE);
}

TEST_CASE("CallRetStackLayout - Unaligned 4 KiB offset fails kernel mprotect and madvise") {
  const size_t HostPageSize = FEXCore::Utils::GetCallRetStackGuardSize();
  const size_t AllocSize = FEXCore::Utils::ComputeCallRetStackAllocSize(HostPageSize);

  void* AllocPtr = ::mmap(nullptr, AllocSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(AllocPtr != MAP_FAILED);

  const auto AllocBase = reinterpret_cast<uint64_t>(AllocPtr);
  const auto Layout = FEXCore::Utils::ComputeCallRetStackLayout(AllocBase, HostPageSize);

  // Sub-host-page offset (equivalent to AllocBase + 4096 on a 16 KiB kernel) fails mprotect and madvise with EINVAL.
  void* UnalignedBase = reinterpret_cast<void*>(AllocBase + HostPageSize / 4);
  errno = 0;
  CHECK(::mprotect(UnalignedBase, Layout.StackSize, PROT_READ | PROT_WRITE) == -1);
  CHECK(errno == EINVAL);

  errno = 0;
  CHECK(::madvise(UnalignedBase, Layout.StackSize, MADV_DONTNEED) == -1);
  CHECK(errno == EINVAL);

  // Host-page-aligned CallRetStackBase succeeds for both mprotect(RW) and madvise(MADV_DONTNEED).
  REQUIRE(::mprotect(reinterpret_cast<void*>(Layout.StackBase), Layout.StackSize, PROT_READ | PROT_WRITE) == 0);

  auto* DefaultSlot = reinterpret_cast<volatile uint64_t*>(Layout.DefaultLocation);
  *DefaultSlot = 0x123456789abcdef0ULL;
  CHECK(*DefaultSlot == 0x123456789abcdef0ULL);

  REQUIRE(::madvise(reinterpret_cast<void*>(Layout.StackBase), Layout.StackSize, MADV_DONTNEED) == 0);
  CHECK(*DefaultSlot == 0ULL);

  const auto FromBase = FEXCore::Utils::ComputeCallRetStackLayoutFromBase(Layout.StackBase, HostPageSize);
  REQUIRE(::munmap(reinterpret_cast<void*>(FromBase.AllocationBase), FromBase.AllocationEnd - FromBase.AllocationBase) == 0);
}
