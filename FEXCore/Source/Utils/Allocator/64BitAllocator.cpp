// SPDX-License-Identifier: MIT
#include "Utils/Allocator/FlexBitSet.h"
#include "Utils/Allocator/HostAllocator.h"
#include "Utils/Allocator/IntrusiveArenaAllocator.h"
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/Allocator64Helpers.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXHeaderUtils/Syscalls.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/sstream.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <sys/mman.h>
#include <sys/utsname.h>
#include <sys/user.h>
#include <type_traits>
#include <utility>

namespace Alloc::OSAllocator {

thread_local FEXCore::Core::InternalThreadState* TLSThread {};

static size_t GetHostPageGranularity() {
  return std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
}

class OSAllocator_64Bit final : public Alloc::HostAllocator {
public:
  OSAllocator_64Bit();
  OSAllocator_64Bit(fextl::vector<FEXCore::Allocator::MemoryRegion>& Regions);

  virtual ~OSAllocator_64Bit();
  void* AllocateSlab(size_t Size) override {
    return nullptr;
  }
  void DeallocateSlab(void* Ptr, size_t Size) override {}

  void* Mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) override;
  int Munmap(void* addr, size_t length) override;

  void LockBeforeFork(FEXCore::Core::InternalThreadState* Thread) override {
    AllocationMutex.lock();
  }

  void UnlockAfterFork(FEXCore::Core::InternalThreadState* Thread, bool Child) override {
    if (Child) {
      AllocationMutex.StealAndDropActiveLocks();
    } else {
      AllocationMutex.unlock();
    }
  }

private:
  // Upper bound is the maximum virtual address space of the host processor
  uintptr_t UPPER_BOUND = (1ULL << 57);

  // Lower bound is the starting of the range just past the lower 32bits
  constexpr static uintptr_t LOWER_BOUND = 0x1'0000'0000ULL;

  uintptr_t UPPER_BOUND_PAGE = UPPER_BOUND / FEXCore::Utils::FEX_PAGE_SIZE;
  constexpr static uintptr_t LOWER_BOUND_PAGE = LOWER_BOUND / FEXCore::Utils::FEX_PAGE_SIZE;

  struct ReservedVMARegion {
    uintptr_t Base;
    // Could be number of pages if we want to pack this in to 12 bytes
    uint64_t RegionSize;
  };

  // How much of a reserved region gets active at once, unless a single allocation needs more. The bitmap of a live region is writable
  // as a whole, and the kernel counts all of it against RLIMIT_DATA, touched or not. With 4 KB pages this is 8 MB, but it would be 1.3 GB
  // for the 47 TB between the upper half of the address space and FEX itself.
  constexpr static uint64_t LiveRegionGranularity = 256ULL * 1024 * 1024 * 1024;

  struct LiveVMARegion {
    ReservedVMARegion* SlabInfo;
    uint64_t FreeSpace {};
    uint64_t NumManagedPages {};
    // Every page below this bound is occupied. There can also be used pages above it after fixed mappings or hole reuse.
    uint64_t UsedPrefixPages {};
    uint64_t LastPageAllocation {};
    bool HadMunmap {};

    // Align UsedPages so it pads to the next page.
    // Necessary to take advantage of madvise zero page pooling.
    using FlexBitElementType = uint64_t;
    alignas(FEXCore::Utils::FEX_PAGE_SIZE) FEXCore::FlexBitSet<FlexBitElementType> UsedPages;

    // One bit per host page. The kernel rounds even a single guest page up to a
    // full host page, so the next free bit must also name a valid mmap address.
    static size_t GetAlignedManagedVMARegionSize(size_t Size) {
      const size_t HostPageSize = GetHostPageGranularity();
      const size_t BitmapSize = FEXCore::FlexBitSet<FlexBitElementType>::SizeInBytes(Size / HostPageSize);
      return FEXCore::AlignUp(sizeof(LiveVMARegion) + BitmapSize, HostPageSize);
    }

    static void InitializeVMARegionUsed(LiveVMARegion* Region) {
      const size_t HostPageSize = GetHostPageGranularity();
      const size_t SizeOfLiveRegion = GetAlignedManagedVMARegionSize(Region->SlabInfo->RegionSize);

      Region->FreeSpace = Region->SlabInfo->RegionSize - SizeOfLiveRegion;

      const size_t NumManagedPages = SizeOfLiveRegion / HostPageSize;

      // Zero only the tracking bitmap inside [Region + sizeof(LiveVMARegion), Region + SizeOfLiveRegion),
      // keeping madvise strictly within the slab and aligned to HostPageSize on 16 KiB / 64 KiB hosts.
      auto* RegionBase = reinterpret_cast<uint8_t*>(Region);
      auto* MemoryAsBytes = reinterpret_cast<uint8_t*>(Region->UsedPages.Memory);
      if (HostPageSize > sizeof(LiveVMARegion)) {
        const size_t HeadBytes = std::min(HostPageSize, SizeOfLiveRegion) - sizeof(LiveVMARegion);
        memset(MemoryAsBytes, 0, HeadBytes);
      }
      if (SizeOfLiveRegion > HostPageSize) {
        ::madvise(RegionBase + HostPageSize, SizeOfLiveRegion - HostPageSize, MADV_DONTNEED);
      }

      // Set our reserved pages
      Region->UsedPages.MemSet(NumManagedPages);
      Region->UsedPrefixPages = NumManagedPages;
      Region->LastPageAllocation = NumManagedPages;
      Region->NumManagedPages = NumManagedPages;
    }
  };

  static_assert(sizeof(LiveVMARegion) == FEXCore::Utils::FEX_PAGE_SIZE, "Needs to be the size of a page");

  static_assert(std::is_trivially_copyable<LiveVMARegion>::value, "Needs to be trivially copyable");
  static_assert(offsetof(LiveVMARegion, UsedPages) == sizeof(LiveVMARegion), "FlexBitSet needs to be at the end");

  using ReservedRegionListType = fex_pmr::list<ReservedVMARegion*>;
  using LiveRegionListType = fex_pmr::list<LiveVMARegion*>;
  ReservedRegionListType* ReservedRegions {};
  LiveRegionListType* LiveRegions {};

  Alloc::ForwardOnlyIntrusiveArenaAllocator* ObjectAlloc {};
  FEXCore::ForkableUniqueMutex AllocationMutex;
  void DetermineVASize();

  ReservedVMARegion* NewRegion(uintptr_t Base, uint64_t RegionSize) {
    auto Region = ObjectAlloc->new_construct<ReservedVMARegion>();
    Region->Base = Base;
    Region->RegionSize = RegionSize;
    return Region;
  }

  // Makes the part [Begin, End) of a reserved region active. Returns nullptr if the kernel doesn't give us memory for its bitmap.
  LiveVMARegion* MakeRegionActive(ReservedRegionListType::iterator ReservedIterator, uintptr_t Begin, uintptr_t End) {
    // mprotect the new region we've allocated
    const size_t SizeOfLiveRegion = LiveVMARegion::GetAlignedManagedVMARegionSize(End - Begin);

    if (mprotect(reinterpret_cast<void*>(Begin), SizeOfLiveRegion, PROT_READ | PROT_WRITE) == -1) {
      return nullptr;
    }

    // The rest stays reserved.
    ReservedVMARegion* ReservedRegion = *ReservedIterator;
    const uintptr_t ReservedEnd = ReservedRegion->Base + ReservedRegion->RegionSize;
    if (End != ReservedEnd) {
      ReservedRegions->insert(std::next(ReservedIterator), NewRegion(End, ReservedEnd - End));
    }
    if (Begin != ReservedRegion->Base) {
      ReservedRegion->RegionSize = Begin - ReservedRegion->Base;
      ReservedRegion = NewRegion(Begin, End - Begin);
    } else {
      ReservedRegion->RegionSize = End - Begin;
      ReservedRegions->erase(ReservedIterator);
    }

    FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(ReservedRegion->Base), SizeOfLiveRegion);
    LiveVMARegion* LiveRange = new (reinterpret_cast<void*>(ReservedRegion->Base)) LiveVMARegion();

    // Copy over the reserved data
    LiveRange->SlabInfo = ReservedRegion;

    // Initialize VMA
    LiveVMARegion::InitializeVMARegionUsed(LiveRange);

    // Add to our active tracked ranges
    auto LiveIter = LiveRegions->emplace_back(LiveRange);
    return LiveIter;
  }

  void AllocateMemoryRegions(fextl::vector<FEXCore::Allocator::MemoryRegion>& Ranges);
  LiveVMARegion* FindLiveRegionForAddress(uintptr_t Addr, uintptr_t AddrEnd);
};

void OSAllocator_64Bit::DetermineVASize() {
  size_t Bits = FEXCore::Allocator::GetHostVABits();
  uintptr_t Size = 1ULL << Bits;

  UPPER_BOUND = Size;

#if ARCHITECTURE_x86_64 // Last page cannot be allocated on x86
  UPPER_BOUND -= FEXCore::Utils::FEX_PAGE_SIZE;
#endif

  UPPER_BOUND_PAGE = UPPER_BOUND / FEXCore::Utils::FEX_PAGE_SIZE;
}

OSAllocator_64Bit::LiveVMARegion* OSAllocator_64Bit::FindLiveRegionForAddress(uintptr_t Addr, uintptr_t AddrEnd) {
  LiveVMARegion* LiveRegion {};

  // Check active slabs to see if we can fit this
  for (auto it = LiveRegions->begin(); it != LiveRegions->end(); ++it) {
    uintptr_t RegionBegin = (*it)->SlabInfo->Base;
    uintptr_t RegionEnd = RegionBegin + (*it)->SlabInfo->RegionSize;

    if (Addr >= RegionBegin && AddrEnd <= RegionEnd) {
      LiveRegion = *it;
      // Leave our loop
      break;
    }
  }

  // Couldn't find an active region that fit
  // Check reserved regions
  if (!LiveRegion) {
    // Didn't have a slab that fit this range
    // Check our reserved regions to see if we have one that fits
    for (auto it = ReservedRegions->begin(); it != ReservedRegions->end(); ++it) {
      ReservedVMARegion* ReservedRegion = *it;
      uintptr_t RegionEnd = ReservedRegion->Base + ReservedRegion->RegionSize;
      if (Addr >= ReservedRegion->Base && AddrEnd <= RegionEnd) {
        // Found one, let's make the part around this range active
        uintptr_t Begin = ReservedRegion->Base + FEXCore::AlignDown(Addr - ReservedRegion->Base, LiveRegionGranularity);
        const uintptr_t End =
          std::min<uintptr_t>(ReservedRegion->Base + FEXCore::AlignUp(AddrEnd - ReservedRegion->Base, LiveRegionGranularity), RegionEnd);
        if (Begin != ReservedRegion->Base && Addr - Begin < LiveVMARegion::GetAlignedManagedVMARegionSize(End - Begin)) {
          // The bitmap would be in the way.
          Begin -= LiveRegionGranularity;
        }
        LiveRegion = MakeRegionActive(it, Begin, End);
        break;
      }
    }
  }

  return LiveRegion;
}

void* OSAllocator_64Bit::Mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
  const size_t HostPageSize = GetHostPageGranularity();
  const uint64_t Addr = reinterpret_cast<uint64_t>(addr);
  const bool Fixed = (flags & MAP_FIXED) || (flags & MAP_FIXED_NOREPLACE);

  if (addr != 0 && addr < reinterpret_cast<void*>(LOWER_BOUND)) {
    // Reject fixed mappings that overflow or straddle into the >= 4 GiB 64-bit allocator range.
    if (Fixed) {
      if (!length || (Addr & (HostPageSize - 1))) {
        return reinterpret_cast<void*>(-EINVAL);
      }
      const size_t AlignedLen = FEXCore::AlignUpPowerOf2(length, HostPageSize);
      if (!AlignedLen || Addr + AlignedLen < Addr) {
        return reinterpret_cast<void*>(-EOVERFLOW);
      }
      if (Addr + AlignedLen > LOWER_BOUND) {
        return reinterpret_cast<void*>(-ENOMEM);
      }
    }
    // If we are asked to allocate something outside of the 64-bit space
    // Then we need to just hand this to the OS
    return ::mmap(addr, length, prot, flags, fd, offset);
  }

  if (!length || (Addr & (HostPageSize - 1)) || (fd != -1 && (offset & (HostPageSize - 1)))) {
    return reinterpret_cast<void*>(-EINVAL);
  }

  length = FEXCore::AlignUpPowerOf2(length, HostPageSize);
  if (!length || Addr + length < Addr) {
    return reinterpret_cast<void*>(-EOVERFLOW);
  }

  const uint64_t AddrEnd = Addr + length;
  const size_t NumberOfPages = length / HostPageSize;

  // This needs a mutex to be thread safe
  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(AllocationMutex, TLSThread);

  uint64_t AllocatedOffset {};
  LiveVMARegion* LiveRegion {};

  if (Fixed || Addr != 0) {
    LiveRegion = FindLiveRegionForAddress(Addr, AddrEnd);
  }

again:

  struct RangeResult final {
    LiveVMARegion* RegionInsertedInto;
    void* Ptr;
  };

  auto CheckIfRangeFits = [&](LiveVMARegion* Region, uint64_t StartingPosition = 0) -> RangeResult {
    uint64_t AllocatedPage {~0ULL};

    if (Region->FreeSpace >= length) {
      const size_t RegionNumberOfPages = Region->SlabInfo->RegionSize / HostPageSize;

      if (StartingPosition) {
        // Exact-address check for MAP_FIXED_NOREPLACE and non-fixed address hints:
        // do not scan to or mmap an unrelated address if the requested range is occupied.
        const uint64_t StartPage = (StartingPosition - Region->SlabInfo->Base) / HostPageSize;
        if (StartPage >= Region->NumManagedPages && StartPage <= RegionNumberOfPages &&
            NumberOfPages <= RegionNumberOfPages - StartPage) {
          bool AllFree = true;
          for (size_t i = 0; i < NumberOfPages; ++i) {
            if (Region->UsedPages.Get(StartPage + i)) {
              AllFree = false;
              break;
            }
          }
          if (AllFree) {
            AllocatedPage = StartPage;
          }
        }
      } else {
        const uint64_t LastAllocation = Region->LastPageAllocation;

        if (Region->HadMunmap && RegionNumberOfPages > 0) {
          // Backward scan
          // We need to do a backward scan first to fill any holes
          // Otherwise we will very quickly run out of VMA regions (65k maximum)
          const size_t BackwardStart = std::min<size_t>(LastAllocation, RegionNumberOfPages - 1);
          auto SearchResult = Region->UsedPages.BackwardScanForRange<true>(BackwardStart, NumberOfPages, Region->UsedPrefixPages);

          AllocatedPage = SearchResult.FoundElement;

          // If we didn't even have a one page free in the backward search, then unclaim HadMunmap.
          // Switching over to default forward search.
          if (SearchResult.FoundElement == ~0ULL && !SearchResult.FoundHole) {
            Region->HadMunmap = false;
          }
        }

        // Forward Scan
        if (AllocatedPage == ~0ULL) {
          // A fixed replacement can move the cursor back into the occupied prefix.
          const auto ForwardStart = std::max(LastAllocation, Region->UsedPrefixPages);
          auto SearchResult = Region->UsedPages.ForwardScanForRange<true>(ForwardStart, NumberOfPages, RegionNumberOfPages);
          AllocatedPage = SearchResult.FoundElement;
        }
      }

      if (AllocatedPage != ~0ULL) {
        AllocatedOffset = Region->SlabInfo->Base + AllocatedPage * HostPageSize;

        // We need to setup protections for this
        void* MMapResult = ::mmap(reinterpret_cast<void*>(AllocatedOffset), length, prot, (flags & ~MAP_FIXED_NOREPLACE) | MAP_FIXED, fd, offset);

        if (MMapResult == MAP_FAILED) {
          return RangeResult {nullptr, reinterpret_cast<void*>(-errno)};
        }
        return RangeResult {Region, MMapResult};
      }
    }

    return {};
  };

  if (Fixed) {
    // Found a region let's allocate to it
    if (LiveRegion) {
      // Never allow MAP_FIXED / MAP_FIXED_NOREPLACE to overwrite LiveVMARegion metadata pages.
      if (!FEXCore::Utils::Allocator64::IsRangeWithinUsableSlab(LiveRegion->SlabInfo->Base, LiveRegion->SlabInfo->RegionSize,
                                                                LiveRegion->NumManagedPages, HostPageSize, Addr, AddrEnd)) {
        return reinterpret_cast<void*>((flags & MAP_FIXED_NOREPLACE) ? -EEXIST : -ENOMEM);
      }

      // Found a slab that fits this
      if (flags & MAP_FIXED_NOREPLACE) {
        auto Fits = CheckIfRangeFits(LiveRegion, Addr);
        if (Fits.RegionInsertedInto && Fits.Ptr == reinterpret_cast<void*>(Addr)) {
          // We fit correctly
          AllocatedOffset = Addr;
        } else if (!Fits.RegionInsertedInto && Fits.Ptr) {
          // Preserve real mmap failure errno (e.g. -EACCES, -EBADF, -ENOMEM).
          return Fits.Ptr;
        } else {
          // Intersected with something that already existed
          return reinterpret_cast<void*>(-EEXIST);
        }
      } else {
        // We need to mmap the file to this location
        void* MMapResult = ::mmap(reinterpret_cast<void*>(Addr), length, prot, (flags & ~MAP_FIXED_NOREPLACE) | MAP_FIXED, fd, offset);

        if (MMapResult == MAP_FAILED) {
          return reinterpret_cast<void*>(-errno);
        }

        AllocatedOffset = Addr;
      }
      // Fall through to live region tracking
    }
  } else {
    // Check our active slabs to see if we can fit the allocation
    // Slightly different than fixed since it doesn't need exact placement
    if (LiveRegion && Addr != 0) {
      // We found a LiveRegion that could hold this address. Let's try to place it
      // Check if this area is free
      auto Fits = CheckIfRangeFits(LiveRegion, Addr);
      if (Fits.RegionInsertedInto && Fits.Ptr == reinterpret_cast<void*>(Addr)) {
        // We fit correctly
        AllocatedOffset = Addr;
      } else {
        // Couldn't fit
        // We can continue past this point still
        LiveRegion = nullptr;
      }
    }

    if (!LiveRegion) {
      for (auto it = LiveRegions->begin(); it != LiveRegions->end(); ++it) {
        auto Fits = CheckIfRangeFits(*it);
        if (Fits.RegionInsertedInto && Fits.Ptr == reinterpret_cast<void*>(AllocatedOffset)) {
          // We fit correctly
          LiveRegion = Fits.RegionInsertedInto;
          break;
        }

        // Couldn't fit but mmap gave us an error
        if (!Fits.RegionInsertedInto && Fits.Ptr) {
          return Fits.Ptr;
        }

        // nullptr on both means no error and couldn't fit
      }
    }

    if (!LiveRegion) {
      // Couldn't find a fit in the live regions
      // Allocate a new reserved region
      for (auto it = ReservedRegions->begin(); it != ReservedRegions->end(); ++it) {
        const auto [Base, RegionSize] = **it;
        const auto Fits = [length](uint64_t Size) {
          const size_t ManagedSize = LiveVMARegion::GetAlignedManagedVMARegionSize(Size);
          return Size >= ManagedSize && (Size - ManagedSize) >= length;
        };
        if (Fits(RegionSize)) {
          uint64_t LiveSize = LiveRegionGranularity;
          while (LiveSize < RegionSize && !Fits(LiveSize)) {
            LiveSize *= 2;
          }
          if (!MakeRegionActive(it, Base, Base + std::min(LiveSize, RegionSize))) {
            return reinterpret_cast<void*>(-ENOMEM);
          }
          goto again;
        }
      }
    }
  }

  if (LiveRegion) {
    // Mark the pages as used
    uintptr_t RegionBegin = LiveRegion->SlabInfo->Base;
    uintptr_t MappedBegin = (AllocatedOffset - RegionBegin) / HostPageSize;
    size_t PagesSet {};

    for (size_t i = 0; i < NumberOfPages; ++i) {
      PagesSet += LiveRegion->UsedPages.TestAndSet(MappedBegin + i) == false;
    }

    // Change our last allocation region
    LiveRegion->LastPageAllocation = MappedBegin + NumberOfPages;
    LiveRegion->FreeSpace -= PagesSet * HostPageSize;
    if (MappedBegin <= LiveRegion->UsedPrefixPages) {
      LiveRegion->UsedPrefixPages = std::max(LiveRegion->UsedPrefixPages, LiveRegion->LastPageAllocation);
    }
    LOGMAN_THROW_A_FMT(LiveRegion->FreeSpace <= LiveRegion->SlabInfo->RegionSize,
                       "Corrupt LiveRegion free space! 0x{:x} > 0x{:x}. After allocating 0x{:x} (0x{:x} overlapped)", LiveRegion->FreeSpace,
                       LiveRegion->SlabInfo->RegionSize, length, PagesSet);
  }

  if (!AllocatedOffset) {
    AllocatedOffset = -ENOMEM;
  }
  return reinterpret_cast<void*>(AllocatedOffset);
}

int OSAllocator_64Bit::Munmap(void* addr, size_t length) {
  const size_t HostPageSize = GetHostPageGranularity();
  uintptr_t PtrBegin = reinterpret_cast<uintptr_t>(addr);
  if (!length || (PtrBegin & (HostPageSize - 1))) {
    return -EINVAL;
  }

  length = FEXCore::AlignUpPowerOf2(length, HostPageSize);
  const uintptr_t PtrEnd = PtrBegin + length;
  if (!length || PtrEnd < PtrBegin) {
    return -EOVERFLOW;
  }

  if (PtrBegin < LOWER_BOUND) {
    if (PtrEnd <= LOWER_BOUND) {
      // Completely outside the 64-bit allocator space: hand directly to the OS.
      return ::munmap(addr, length);
    }
    // Range straddles LOWER_BOUND: unmap only the < 4 GiB portion via the OS and
    // continue below to release any overlapping tracked 64-bit allocator pages.
    const int LowRes = ::munmap(addr, LOWER_BOUND - PtrBegin);
    if (LowRes != 0) {
      return LowRes;
    }
    PtrBegin = LOWER_BOUND;
  }

  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(AllocationMutex, TLSThread);

  // Walk all live ranges and free any usable pages intersecting [PtrBegin, PtrEnd).
  // Clamping to [RegionBegin + NumManagedPages * HostPageSize, RegionEnd) ensures we
  // never unmap LiveVMARegion headers/bitmaps and also handles cross-region munmap ranges.
  for (auto it = LiveRegions->begin(); it != LiveRegions->end(); ++it) {
    auto* Region = *it;
    const auto Overlap = FEXCore::Utils::Allocator64::ClampMunmapToUsableSlab(
      Region->SlabInfo->Base, Region->SlabInfo->RegionSize, Region->NumManagedPages, HostPageSize, PtrBegin, PtrEnd);
    if (!Overlap) {
      continue;
    }

    uint64_t FreedPages {};
    for (uint64_t i = 0; i < Overlap->PageCount; ++i) {
      FreedPages += Region->UsedPages.TestAndClear(Overlap->FirstPage + i) ? 1 : 0;
    }

    if (FreedPages != 0) {
      // Give back physical backing and re-reserve with PROT_NONE only for the usable overlap.
      void* OverlapAddr = reinterpret_cast<void*>(Overlap->Begin);
      const size_t OverlapLen = static_cast<size_t>(Overlap->End - Overlap->Begin);
      ::madvise(OverlapAddr, OverlapLen, MADV_DONTNEED);
      ::mmap(OverlapAddr, OverlapLen, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);

      Region->FreeSpace += FreedPages * HostPageSize;

      // Set the last allocated page to the minimum of last page allocation or this slab
      // This will let us more quickly fill holes
      Region->LastPageAllocation = std::min(Region->LastPageAllocation, Overlap->FirstPage);
      Region->UsedPrefixPages = std::min(Region->UsedPrefixPages, Overlap->FirstPage);
      Region->HadMunmap = true;
    }
  }

  return 0;
}

void OSAllocator_64Bit::AllocateMemoryRegions(fextl::vector<FEXCore::Allocator::MemoryRegion>& Ranges) {
  // Need to allocate the ObjectAlloc up front. Find a region that is larger than our minimum size first.
  const size_t ObjectAllocSize = 64 * 1024 * 1024;

  // The lists get one entry for each region and a few more for each one that gets active, so they never come close to using all of it.
  // Make only a part writable, as the kernel counts that against RLIMIT_DATA.
  const size_t ObjectAllocUsableSize = 1024 * 1024;

  for (auto& it : Ranges) {
    if (ObjectAllocSize > it.Size) {
      continue;
    }

    // Allocate up to 64 MiB the first allocation for an intrusive allocator
    if (mprotect(it.Ptr, ObjectAllocUsableSize, PROT_READ | PROT_WRITE) == -1) {
      ERROR_AND_DIE_FMT("Couldn't allocate object allocator: {}", strerror(errno));
    }

    FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(it.Ptr), ObjectAllocUsableSize);

    ObjectAlloc = new (it.Ptr) Alloc::ForwardOnlyIntrusiveArenaAllocator(it.Ptr, ObjectAllocUsableSize);
    ReservedRegions = ObjectAlloc->new_construct(ReservedRegions, ObjectAlloc);
    LiveRegions = ObjectAlloc->new_construct(LiveRegions, ObjectAlloc);

    if (it.Size >= ObjectAllocSize) {
      // Modify region size
      it.Size -= ObjectAllocSize;
      (uint8_t*&)it.Ptr += ObjectAllocSize;
    }

    break;
  }

  if (!ObjectAlloc) {
    ERROR_AND_DIE_FMT("Couldn't allocate object allocator!");
  }

  for (auto [Ptr, AllocationSize] : Ranges) {
    // Skip using any regions that cannot fit tracking metadata plus at least one usable page.
    const size_t ManagedSize = LiveVMARegion::GetAlignedManagedVMARegionSize(AllocationSize);
    if (AllocationSize <= ManagedSize) {
      continue;
    }

    ReservedRegions->emplace_back(NewRegion(reinterpret_cast<uint64_t>(Ptr), AllocationSize));
  }
}


OSAllocator_64Bit::OSAllocator_64Bit() {
  DetermineVASize();

  auto Ranges = FEXCore::Allocator::StealMemoryRegion(LOWER_BOUND, UPPER_BOUND);

  AllocateMemoryRegions(Ranges);
}

OSAllocator_64Bit::OSAllocator_64Bit(fextl::vector<FEXCore::Allocator::MemoryRegion>& Regions) {
  AllocateMemoryRegions(Regions);
}

OSAllocator_64Bit::~OSAllocator_64Bit() {
  // This needs a mutex to be thread safe
  auto lk = FEXCore::GuardSignalDeferringSectionWithFallback(AllocationMutex, TLSThread);

  // Walk the pages and deallocate
  // First walk the live regions
  for (auto it = LiveRegions->begin(); it != LiveRegions->end(); ++it) {
    ::munmap(reinterpret_cast<void*>((*it)->SlabInfo->Base), (*it)->SlabInfo->RegionSize);
  }

  // Now walk the reserved regions
  for (auto it = ReservedRegions->begin(); it != ReservedRegions->end(); ++it) {
    ::munmap(reinterpret_cast<void*>((*it)->Base), (*it)->RegionSize);
  }
}

fextl::unique_ptr<Alloc::HostAllocator> Create64BitAllocator() {
  return fextl::make_unique<OSAllocator_64Bit>();
}

template<class T>
struct alloc_delete : public std::default_delete<T> {
  void operator()(T* ptr) const {
    if (ptr) {
      const auto size = sizeof(T);
      const auto MinPage = FEXCore::AlignUp(size, GetHostPageGranularity());

      std::destroy_at(ptr);
      ::munmap(ptr, MinPage);
    }
  }

  template<typename U>
  requires (std::is_base_of_v<U, T>)
  operator fextl::default_delete<U>() {
    return fextl::default_delete<U>();
  }
};

template<class T, class... Args>
requires (!std::is_array_v<T>)
fextl::unique_ptr<T> make_alloc_unique(FEXCore::Allocator::MemoryRegion& Base, Args&&... args) {
  const auto HostPageSize = GetHostPageGranularity();
  const auto size = sizeof(T);
  const auto MinPage = FEXCore::AlignUp(size, HostPageSize);
  if (Base.Size < MinPage || MinPage != HostPageSize) {
    ERROR_AND_DIE_FMT("Couldn't fit allocator in to page!");
  }

  auto ptr = ::mmap(Base.Ptr, MinPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  if (ptr == MAP_FAILED) {
    ERROR_AND_DIE_FMT("Couldn't allocate memory region");
  }

  FEXCore::Allocator::VirtualName("FEXMem_Misc", reinterpret_cast<void*>(ptr), MinPage);

  // Remove the page from the base region.
  // Could be zero after this.
  Base.Size -= MinPage;
  Base.Ptr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Base.Ptr) + MinPage);

  auto Result = ::new (ptr) T(std::forward<Args>(args)...);
  return fextl::unique_ptr<T, alloc_delete<T>>(Result);
}

fextl::unique_ptr<Alloc::HostAllocator> Create64BitAllocatorWithRegions(fextl::vector<FEXCore::Allocator::MemoryRegion>& Regions) {
  // This is a bit tricky as we can't allocate memory safely except from the Regions provided. Otherwise we might overwrite memory pages we
  // don't own. Scan the memory regions and find the smallest one that can fit the allocator's host page.
  const size_t HostPageSize = GetHostPageGranularity();
  const size_t MinPage = FEXCore::AlignUp(sizeof(OSAllocator_64Bit), HostPageSize);

  const auto BestIndex = FEXCore::Utils::Allocator64::FindSmallestFittingRegionIndex<FEXCore::Allocator::MemoryRegion>(
    Regions, MinPage, [](const FEXCore::Allocator::MemoryRegion& Region) { return Region.Size; });
  if (!BestIndex) {
    ERROR_AND_DIE_FMT("Couldn't find memory region large enough for 64-bit allocator!");
  }

  return make_alloc_unique<OSAllocator_64Bit>(Regions[*BestIndex], Regions);
}

} // namespace Alloc::OSAllocator

namespace FEXCore::Allocator {
void RegisterTLSData(FEXCore::Core::InternalThreadState* Thread) {
  Alloc::OSAllocator::TLSThread = Thread;
}

void UninstallTLSData(FEXCore::Core::InternalThreadState* Thread) {
  Alloc::OSAllocator::TLSThread = nullptr;
}

ScopedDisableAllocatorDeferredSignals::ScopedDisableAllocatorDeferredSignals()
  : SavedThread(Alloc::OSAllocator::TLSThread)
  , Active(true) {
  Alloc::OSAllocator::TLSThread = nullptr;
}

ScopedDisableAllocatorDeferredSignals::ScopedDisableAllocatorDeferredSignals(ScopedDisableAllocatorDeferredSignals&& rhs) noexcept
  : SavedThread(rhs.SavedThread)
  , Active(rhs.Active) {
  rhs.SavedThread = nullptr;
  rhs.Active = false;
}

ScopedDisableAllocatorDeferredSignals::~ScopedDisableAllocatorDeferredSignals() {
  if (Active) {
    Alloc::OSAllocator::TLSThread = SavedThread;
  }
}
} // namespace FEXCore::Allocator
