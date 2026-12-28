// SPDX-License-Identifier: MIT
#pragma once

#include "FlexBitSet.h"
#include "HostAllocator.h"

#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <bit>
#include <bitset>
#include <cstddef>
#include <memory_resource>
#include <utility>
namespace fex_pmr = std::pmr;
#include <sys/user.h>

#include <mutex>

namespace Alloc {
class ForwardOnlyIntrusiveArenaAllocator final : public fex_pmr::memory_resource {
public:
  ForwardOnlyIntrusiveArenaAllocator(void* Ptr, size_t _Size)
    : Begin {reinterpret_cast<uintptr_t>(Ptr)}
    , Size {_Size} {
    LastAllocation = sizeof(ForwardOnlyIntrusiveArenaAllocator);
  }

  ~ForwardOnlyIntrusiveArenaAllocator() = default;

  template<class U, class... Args>
  U* new_construct(Args&&... args) {
    void* Ptr = AllocateInternal(sizeof(U), alignof(U));
    return new (Ptr) U(std::forward<Args>(args)...);
  }

  template<class U, class... Args>
  U* new_construct(U* Class, Args&&... args) {
    void* Ptr = AllocateInternal(sizeof(U), alignof(U));
    return new (Ptr) U(std::forward<Args>(args)...);
  }

  size_t AmountAllocated() const {
    return LastAllocation;
  }

private:
  void* AllocateInternal(std::size_t bytes, std::size_t alignment) {
    if (LastAllocation > Size) [[unlikely]] {
      return nullptr;
    }
    const size_t Remaining = Size - LastAllocation;

    size_t PreviousAligned;
    if (std::has_single_bit(alignment)) [[likely]] {
      const size_t Pad = (0 - LastAllocation) & (alignment - 1);
      if (Pad > Remaining || bytes > Remaining - Pad) [[unlikely]] {
        return nullptr;
      }
      PreviousAligned = LastAllocation + Pad;
    } else {
      PreviousAligned = FEXCore::AlignUp(LastAllocation, alignment);
      if (PreviousAligned < LastAllocation || PreviousAligned > Size || bytes > Size - PreviousAligned) [[unlikely]] {
        return nullptr;
      }
    }

    LastAllocation = PreviousAligned + bytes;

    return reinterpret_cast<void*>(Begin + PreviousAligned);
  }

  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    return AllocateInternal(bytes, alignment);
  }

  void do_deallocate(void*, std::size_t, std::size_t) override {
    // Do nothing
  }

  bool do_is_equal(const fex_pmr::memory_resource& other) const noexcept override {
    // Only if the allocator pointers are the same are they equal
    if (this == &other) {
      return true;
    }
    // We don't share state with another allocator so we can't share anything
    return false;
  }

  uintptr_t Begin;
  size_t Size;
  size_t LastAllocation {};
};

class IntrusiveArenaAllocator final : public fex_pmr::memory_resource {
public:
  IntrusiveArenaAllocator(void* Ptr, size_t _Size)
    : Begin {reinterpret_cast<uintptr_t>(Ptr)}
    , Size {_Size} {
    const size_t TotalPages = _Size / FEXCore::Utils::FEX_PAGE_SIZE;
    const size_t MetadataBytes = sizeof(IntrusiveArenaAllocator) + FEXCore::FlexBitSet<uint64_t>::SizeInBytes(TotalPages);
    const size_t HeaderPages = FEXCore::AlignUp(MetadataBytes, FEXCore::Utils::FEX_PAGE_SIZE) / FEXCore::Utils::FEX_PAGE_SIZE;

    UsedPages.MemClear(TotalPages);
    MinAllocPage = std::min(HeaderPages, TotalPages);
    UsedPages.MemSet(MinAllocPage);
    LastAllocatedPageOffset = MinAllocPage;
    FreePages = TotalPages - MinAllocPage;
  }

  template<class U, class... Args>
  U* new_construct(Args&&... args) {
    void* Ptr = do_allocate(sizeof(U), alignof(U));
    return Ptr ? new (Ptr) U(std::forward<Args>(args)...) : nullptr;
  }

  template<class U, class... Args>
  U* new_construct(U* Class, Args&&... args) {
    void* Ptr = do_allocate(sizeof(U), alignof(U));
    return Ptr ? new (Ptr) U(std::forward<Args>(args)...) : nullptr;
  }

  uintptr_t GetSlabBase() const {
    return Begin;
  }
  uint64_t GetSlabSize() const {
    return Size;
  }
  uint64_t GetFreePages() const {
    return FreePages;
  }

private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    const size_t AlignedBytes = FEXCore::AlignUp(bytes, FEXCore::Utils::FEX_PAGE_SIZE);
    if (AlignedBytes < bytes) [[unlikely]] {
      return nullptr;
    }
    const size_t NumberPages = std::max<size_t>(1, AlignedBytes / FEXCore::Utils::FEX_PAGE_SIZE);
    const size_t TotalPages = Size / FEXCore::Utils::FEX_PAGE_SIZE;

    std::scoped_lock<std::mutex> lk {AllocationMutex};

    if (NumberPages > FreePages || NumberPages > TotalPages) [[unlikely]] {
      return nullptr;
    }

    const size_t StartPage = std::max(LastAllocatedPageOffset, MinAllocPage);
    size_t AllocatedOffset = UsedPages.ForwardScanForRange<true>(StartPage, NumberPages, TotalPages).FoundElement;

    if (AllocatedOffset == ~0ULL && StartPage > MinAllocPage) {
      // Wrap around to the prefix, including enough trailing pages to cover ranges straddling StartPage.
      const size_t WrapEnd = std::min(TotalPages, StartPage + NumberPages - 1);
      AllocatedOffset = UsedPages.ForwardScanForRange<true>(MinAllocPage, NumberPages, WrapEnd).FoundElement;
    }

    if (AllocatedOffset != ~0ULL) [[likely]] {
      UsedPages.SetRange(AllocatedOffset, NumberPages);
      FreePages -= NumberPages;
      LastAllocatedPageOffset = AllocatedOffset + NumberPages;
      return reinterpret_cast<void*>(Begin + AllocatedOffset * FEXCore::Utils::FEX_PAGE_SIZE);
    }

    return nullptr;
  }

  void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
    if (!p) [[unlikely]] {
      return;
    }
    const size_t AlignedBytes = FEXCore::AlignUp(bytes, FEXCore::Utils::FEX_PAGE_SIZE);
    if (AlignedBytes < bytes) [[unlikely]] {
      return;
    }
    const size_t NumPages = std::max<size_t>(1, AlignedBytes / FEXCore::Utils::FEX_PAGE_SIZE);
    const uintptr_t Addr = reinterpret_cast<uintptr_t>(p);
    const size_t TotalPages = Size / FEXCore::Utils::FEX_PAGE_SIZE;

    std::scoped_lock<std::mutex> lk {AllocationMutex};

    if (Addr < Begin) [[unlikely]] {
      return;
    }
    const size_t PageOffset = (Addr - Begin) / FEXCore::Utils::FEX_PAGE_SIZE;
    if (PageOffset < MinAllocPage || PageOffset >= TotalPages || NumPages > TotalPages - PageOffset) [[unlikely]] {
      return;
    }

    const uint64_t FreedPages = UsedPages.ClearRangeAndCountCleared(PageOffset, NumPages);
    FreePages += FreedPages;
    if (FreedPages != 0 && PageOffset < LastAllocatedPageOffset) {
      LastAllocatedPageOffset = PageOffset;
    }
  }

  bool do_is_equal(const fex_pmr::memory_resource& other) const noexcept override {
    // Only if the allocator pointers are the same are they equal
    if (this == &other) {
      return true;
    }
    // We don't share state with another allocator so we can't share anything
    return false;
  }

  uintptr_t Begin;
  size_t Size;
  uint64_t FreePages {};
  size_t MinAllocPage {};
  size_t LastAllocatedPageOffset {};
  std::mutex AllocationMutex {};
  // For up to 64GB regions this will require up to 2MB tracking
  // Needs to be the last element
  FEXCore::FlexBitSet<uint64_t> UsedPages;
};
} // namespace Alloc
