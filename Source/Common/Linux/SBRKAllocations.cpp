// SPDX-License-Identifier: MIT
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SBRKGuardLayout.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <sys/mman.h>
#include <unistd.h>

namespace FEX::SBRKAllocations {
namespace {
  size_t GetSBRKHostPageSize() {
    // Runs before FEXCore::Allocator::SetupHooks(), so query the host kernel page size directly.
    return FEXCore::Utils::ResolveSBRKHostPageSize(::sysconf(_SC_PAGESIZE));
  }
} // namespace

// This function disables glibc's ability to allocate memory through the `sbrk` interface.
// This is run early in the lifecycle of FEX in order to make sure no 64-bit pointers can make it to the guest 32-bit application.
//
// How this works is that this allocates a single host page at the current sbrk pointer (aligned upward to host page size). This makes it
// so that when the sbrk syscall is used to allocate more memory, it fails with an ENOMEM since it runs in to the allocated guard page.
//
// glibc notices the sbrk failure and falls back to regular mmap based allocations when this occurs. Ensuring that memory can still be allocated.
void* DisableSBRKAllocations() {
  void* INVALID_PTR = reinterpret_cast<void*>(~0ULL);
  // Get the starting sbrk pointer.
  void* StartingSBRK = sbrk(0);
  if (StartingSBRK == INVALID_PTR) {
    // If sbrk is already returning invalid pointers then nothing to do here.
    return INVALID_PTR;
  }

  const size_t HostPageSize = GetSBRKHostPageSize();
  const auto Layout = FEXCore::Utils::ComputeSBRKGuardLayout(reinterpret_cast<uintptr_t>(StartingSBRK), HostPageSize);
  if (!Layout.Valid) {
    return INVALID_PTR;
  }

  // Now allocate the next host page after the sbrk address to ensure it can't grow.
  // Aligning to HostPageSize is required by MAP_FIXED_NOREPLACE on 16 KiB / 64 KiB hosts
  // whenever StartingSBRK is not already host-page-aligned.
  void* AlignedBRK = reinterpret_cast<void*>(Layout.GuardAddress);
  void* AfterBRK =
    ::mmap(AlignedBRK, Layout.GuardSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE | MAP_NORESERVE, -1, 0);
  if (AfterBRK == MAP_FAILED) {
    // Couldn't allocate the page after the aligned brk? This should never happen.
    // FEXCore::LogMan isn't configured yet so we just need to print the message.
    fextl::fmt::print("Couldn't allocate page after SBRK.\n");
    FEX_TRAP_EXECUTION;
    return INVALID_PTR;
  }

  // Now that the page after sbrk is allocated, FEX needs to consume the remaining sbrk space.
  // This will be anywhere from [0, HostPageSize) bytes.
  // Halve from HostPageSize / 2 down to 1 so any host page size drains in O(log2(HostPageSize)) steps.
  for (intptr_t IncrementAmount = Layout.InitialDrainStep; IncrementAmount != 0; IncrementAmount >>= 1) {
    while (sbrk(IncrementAmount) != INVALID_PTR)
      ;
  }
  return AlignedBRK;
}

void ReenableSBRKAllocations(void* Ptr) {
  const void* INVALID_PTR = reinterpret_cast<void*>(~0ULL);
  if (Ptr != INVALID_PTR) {
    munmap(Ptr, GetSBRKHostPageSize());
  }
}
} // namespace FEX::SBRKAllocations
