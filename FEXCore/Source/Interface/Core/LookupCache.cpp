// SPDX-License-Identifier: MIT
/*
$info$
tags: glue|block-database
desc: Stores information about blocks, and provides C++ implementations to lookup the blocks
$end_info$
*/

#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace FEXCore {
GuestToHostMap::GuestToHostMap()
  : BlockLinks_mbr {"FEXMem_BlockLinks"} {
  BlockLinks_pma = fextl::make_unique<std::pmr::polymorphic_allocator<std::byte>>(&BlockLinks_mbr);
  // Setup our PMR map.
  BlockLinks = BlockLinks_pma->new_object<BlockLinksMapType>();
}

LookupCache::LookupCache(FEXCore::Context::ContextImpl* CTX)
  : ctx {CTX} {

  TotalCacheSize = ctx->Config.VirtualMemSize / FEXCore::Utils::FEX_PAGE_SIZE * 8 + CODE_SIZE + MAX_L1_SIZE;

  // Block cache ends up looking like this
  // PageMemoryMap[VirtualMemoryRegion >> 12]
  //       |
  //       v
  // PageMemory[Memory & (VIRTUAL_PAGE_SIZE - 1)]
  //       |
  //       v
  // Pointer to Code
  //
  // Allocate a region of memory that we can use to back our block pointers
  // We need one pointer per page of virtual memory
  // At 64GB of virtual memory this will allocate 128MB of virtual memory space
#ifdef _WIN32
  PagePointer = reinterpret_cast<uintptr_t>(FEXCore::Allocator::VirtualAlloc(TotalCacheSize, false, false));
#else
  // Linux counts everything that is writable against RLIMIT_DATA, touched or not. Chromium allows its processes 4 GB. So all of this is
  // only readable at first, and Commit makes the parts writable that are in use.
  PagePointer = reinterpret_cast<uintptr_t>(FEXCore::Allocator::mmap(nullptr, TotalCacheSize, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
#endif
  LOGMAN_THROW_A_FMT(PagePointer != -1ULL, "Failed to allocate PagePointer");

  // Disable THP on the Lookup cache.
  FEXCore::Allocator::VirtualTHPControl(reinterpret_cast<const void*>(PagePointer), TotalCacheSize, FEXCore::Allocator::THPControl::Disable);

  FEXCore::Allocator::VirtualName("FEXMem_Lookup", reinterpret_cast<void*>(PagePointer),
                                  ctx->Config.VirtualMemSize / FEXCore::Utils::FEX_PAGE_SIZE * 8 + CODE_SIZE);
  CTX->SyscallHandler->MarkOvercommitRange(PagePointer, TotalCacheSize);

  // Allocate our memory backing our pages
  // We need 32KB per guest page (One pointer per byte)
  // XXX: We can drop down to 16KB if we store 4byte offsets from the code base
  // We currently limit to 128MB of real memory for caching for the total cache size.
  // Can end up being inefficient if we compile a small number of blocks per page
  PageMemory = PagePointer + ctx->Config.VirtualMemSize / FEXCore::Utils::FEX_PAGE_SIZE * 8;

  // L1 Cache
  L1Pointer = PageMemory + CODE_SIZE;
  FEXCore::Allocator::VirtualName("FEXMem_Lookup_L1", reinterpret_cast<void*>(L1Pointer), MAX_L1_SIZE);

  VirtualMemSize = ctx->Config.VirtualMemSize;

  if (DynamicL1Cache()) {
    // Start at minimum size when dynamic.
    L1PointerMask = MIN_L1_SETS - 1;
  } else {
    // Start at maximum instead.
    L1PointerMask = MAX_L1_SETS - 1;
  }

  // The first part of the L1 cache and of the page memory in one go, they are next to each other.
  const size_t L1Size = (L1PointerMask + 1) * sizeof(L1Set);
  if (!Commit(L1Pointer - MIN_PAGE_MEMORY_COMMIT, MIN_PAGE_MEMORY_COMMIT + L1Size)) {
    ERROR_AND_DIE_FMT("Couldn't get {} KB of memory for the lookup cache of a thread: {}", (MIN_PAGE_MEMORY_COMMIT + L1Size) / 1024,
                      strerror(errno));
  }
  PageMemoryCommitted = MIN_PAGE_MEMORY_COMMIT;
  L1Committed = L1Size;
  PagePointerCommitted.resize(FEXCore::AlignUp(PageMemory - PagePointer, PAGE_POINTER_COMMIT) / PAGE_POINTER_COMMIT);

#ifdef ARCHITECTURE_arm64
  LastPeriodTicks = ReadSampleCounter();
#else
  LastPeriod = std::chrono::steady_clock::now();
#endif
}

LookupCache::~LookupCache() {
  // Unmark while the range is still ours: once freed, another thread's cache can get it and mark it first.
  ctx->SyscallHandler->UnmarkOvercommitRange(PagePointer, TotalCacheSize);
  FEXCore::Allocator::VirtualFree(reinterpret_cast<void*>(PagePointer), TotalCacheSize);

  // No need to free BlockLinks map.
  // These will get freed when their memory allocators are deallocated.
}

bool LookupCache::Commit(uintptr_t Ptr, size_t Size) {
#ifdef _WIN32
  // OvercommitTracker does this at the first access.
  return true;
#else
  return FEXCore::Allocator::VirtualProtect(reinterpret_cast<void*>(Ptr), Size,
                                            FEXCore::Allocator::ProtectOptions::Read | FEXCore::Allocator::ProtectOptions::Write);
#endif
}

bool LookupCache::CommitPagePointer(size_t Page) {
  const size_t Part = Page * sizeof(uintptr_t) / PAGE_POINTER_COMMIT;
  if (!PagePointerCommitted[Part]) {
    PagePointerCommitted[Part] = Commit(PagePointer + Part * PAGE_POINTER_COMMIT, PAGE_POINTER_COMMIT);
  }
  return PagePointerCommitted[Part];
}

bool LookupCache::CommitPageMemory(size_t Size) {
  while (PageMemoryCommitted < Size) {
    // Doubles, up to 8 MB at once.
    const size_t Step = std::min<size_t>({PageMemoryCommitted, 8 * 1024 * 1024, CODE_SIZE - PageMemoryCommitted});
    if (!Commit(L1Pointer - PageMemoryCommitted - Step, Step)) {
      return false;
    }
    PageMemoryCommitted += Step;
  }
  return true;
}

void LookupCache::ClearL2CacheNoLock() {
  // Clear out the page memory
  // PagePointer and PageMemory are sequential with each other. Clear both at once.
  FEXCore::Allocator::VirtualDontNeed(reinterpret_cast<void*>(PagePointer),
                                      ctx->Config.VirtualMemSize / FEXCore::Utils::FEX_PAGE_SIZE * 8 + CODE_SIZE, false);
  AllocateOffset = 0;
}

void LookupCache::ClearL2Cache(const FEXCore::LookupCacheBaseLockToken&) {
  ClearL2CacheNoLock();
}

void LookupCache::GrowL1Table(L1Set* Sets, size_t NumSets) {
  for (size_t i = 0; i < NumSets; ++i) {
    size_t UpperIdx = 0;
    for (auto& Way : Sets[i].Ways) {
      if (Way.GuestCode && (HashL1Index(Way.GuestCode) & NumSets)) {
        Sets[i + NumSets].Ways[UpperIdx++] = Way;
        Way = {};
      }
    }
    if (!Sets[i].Ways[0].GuestCode && Sets[i].Ways[1].GuestCode) {
      Sets[i].Ways[0] = Sets[i].Ways[1];
      Sets[i].Ways[1] = {};
    }
  }
}

void LookupCache::ShrinkL1Table(L1Set* Sets, size_t NumSets) {
  for (size_t i = 0; i < NumSets; ++i) {
    for (const auto& SrcWay : Sets[i + NumSets].Ways) {
      if (!SrcWay.GuestCode) {
        continue;
      }
      for (auto& DstWay : Sets[i].Ways) {
        if (!DstWay.GuestCode) {
          DstWay = SrcWay;
          break;
        }
      }
    }
  }
}

void LookupCache::ClearL1Table(L1Set* Sets, size_t NumSets) {
  for (size_t i = 0; i < NumSets; ++i) {
    for (auto& Way : Sets[i].Ways) {
      // Most of a large table was never used. Writing to it would allocate its memory.
      if (Way.GuestCode) {
        Way.GuestCode = 0;
      }
    }
  }
}

void LookupCache::ResizeL1(FEXCore::Core::InternalThreadState* Thread, size_t NumSets) {
  auto Sets = reinterpret_cast<L1Set*>(L1Pointer);
  size_t CurrentSets = L1PointerMask + 1;

  if (const size_t Size = NumSets * sizeof(L1Set); Size > L1Committed) {
    if (!Commit(L1Pointer + L1Committed, Size - L1Committed)) {
      // The kernel has no memory for us. The table works as it is, and gets here again if it still needs to grow.
      return;
    }
    L1Committed = Size;
  }

  // Dropping the entries instead would send this thread back for its whole working set, through the lookup locks that every other
  // thread takes too. The part behind the table is empty: shrinking clears it.
  for (; CurrentSets < NumSets; CurrentSets *= 2) {
    GrowL1Table(Sets, CurrentSets);
  }

  if (CurrentSets > NumSets) {
    while (CurrentSets > NumSets) {
      CurrentSets /= 2;
      ShrinkL1Table(Sets, CurrentSets);
    }

    // Madvise the entries that we are dropping. Gives the memory back to the OS.
    // They stay writable: a guest signal handler that returns restores the L1Mask from before it, which can be the larger one.
    FEXCore::Allocator::VirtualDontNeed(Sets + NumSets, (MAX_L1_SETS - NumSets) * sizeof(L1Set), false);
  }

  L1PointerMask = NumSets - 1;

  // Update the thread's L1 pointer mask to change how much cache it uses.
  // Since we're in C-code, this is safe to update here.
  Thread->CurrentFrame->State.L1Mask = GetScaledL1PointerMask();
}

bool LookupCache::GiveBackGrownL1(FEXCore::Core::InternalThreadState* Thread) {
  if (L1Committed <= MIN_L1_SIZE) {
    return true;
  }
#ifdef _WIN32
  return false;
#else
  if (!DynamicL1Cache()) {
    return false;
  }

  // The first sets can stay as they are: the smallest mask looks for their entries in the same places. The entries behind them are lost, and
  // looked up again when they are needed.
  // The kernel doesn't drop locked memory. Its old entries would come back when the table grows again, whatever was invalidated until then.
  const auto Grown = reinterpret_cast<void*>(L1Pointer + MIN_L1_SIZE);
  const size_t Size = L1Committed - MIN_L1_SIZE;
  if (::madvise(Grown, Size, MADV_DONTNEED) != 0 ||
      !FEXCore::Allocator::VirtualProtect(Grown, Size, FEXCore::Allocator::ProtectOptions::Read)) {
    return false;
  }

  L1Committed = MIN_L1_SIZE;
  L1PointerMask = MIN_L1_SETS - 1;
  NumReplaced = 0;
  Thread->CurrentFrame->State.L1Mask = GetScaledL1PointerMask();
  return true;
#endif
}

void LookupCache::UpdateDynamicL1Stats(FEXCore::Core::InternalThreadState* Thread, bool WasReplaced) {
  // The largest table can't grow, so nothing is counted for it.
  if (WasReplaced && L1PointerMask + 1 < MAX_L1_SETS && ++NumReplaced >= L1ReplacedLimit(L1PointerMask + 1)) {
    NumReplaced = 0;
    if (const size_t NumSets = GrownL1Sets(L1PointerMask + 1, NumCachedBlocks(MAX_L1_SETS)); NumSets != L1PointerMask + 1) {
      ResizeL1(Thread, NumSets);
    }
  }

  // If host pointer was found in L2 or L3, then add it to the counter.
  // Keeping track not L1 misses, but specifically L2/L3 hits.
  ++L2L3CacheHits;

  // Only check the clock every SAMPLE_CHECK_STRIDE hits to keep L2/L3 lookups cheap.
  if ((L2L3CacheHits & (SAMPLE_CHECK_STRIDE - 1)) != 0) {
    return;
  }

  double AveragePerSecond {};
#ifdef ARCHITECTURE_arm64
  const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
  if (Freq == 0) [[unlikely]] {
    return;
  }

  const uint64_t CurrentTicks = ReadSampleCounter();
  const uint64_t ElapsedTicks = CurrentTicks - LastPeriodTicks;
  const uint64_t SamplePeriodTicks = Freq * SamplePeriodSeconds;
  if (ElapsedTicks < SamplePeriodTicks) {
    return;
  }

  // Scale in double to avoid 64-bit integer overflow in L2L3CacheHits * Freq.
  // ElapsedTicks >= SamplePeriodTicks >= Freq > 0 guarantees a positive divisor.
  AveragePerSecond = (static_cast<double>(L2L3CacheHits) * static_cast<double>(Freq)) / static_cast<double>(ElapsedTicks);
  LastPeriodTicks = CurrentTicks;
#else
  const auto CurrentTime = std::chrono::steady_clock::now();
  const auto Period = CurrentTime - LastPeriod;
  if (Period < SamplePeriod) {
    return;
  }

  const auto ElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(Period).count();
  AveragePerSecond = static_cast<double>(L2L3CacheHits) / static_cast<double>(ElapsedMs) * 1000.0;
  LastPeriod = CurrentTime;
#endif

  if (AveragePerSecond < DynamicL1CacheDecreaseCountHeuristic()) {
    // So few lookups don't take a noticeable time, whatever their reason.
    NumReplaced = 0;

    // The table only gets smaller if most of the code that it was made for is gone. A table of the right size has few misses too. Making
    // that one smaller would bring them back, and then it would have to grow again. More blocks than a sixteenth of the sets are enough for
    // GrownL1Sets to keep the size, so there is no need to count on from there.
    const size_t CurrentSets = L1PointerMask + 1;
    if (CurrentSets > MIN_L1_SETS && CurrentSets > GrownL1Sets(CurrentSets / 2, NumCachedBlocks(CurrentSets / 16 + 1))) {
      ResizeL1(Thread, CurrentSets / 2);
    }
  }

  L2L3CacheHits = 0;
}

void LookupCache::ClearThreadLocalCaches(const LookupCacheWriteLockToken&) {
  // TODO: Preserve code cache entries?
  // Clear L1 and L2 by clearing the full cache.
  FEXCore::Allocator::VirtualDontNeed(reinterpret_cast<void*>(PagePointer), TotalCacheSize, false);
  AllocateOffset = 0;

  // TODO: Rename this member to avoid confusion with code caching
  CachedCodePages.clear();
  ClearCachedPageBloom();
}

void LookupCache::ClearCache(const LookupCacheWriteLockToken& lk) {
  // Clear L1 and L2 by clearing the full cache.
  ClearThreadLocalCaches(lk);
  Shared->ClearCache(lk);
}

void GuestToHostMap::ClearCache(const LookupCacheWriteLockToken& lk) {
  // Allocate a new pointer from the BlockLinks pma again.
  {
    std::lock_guard LinksLk(BlockLinksLock);
    BlockLinks = BlockLinks_pma->new_object<BlockLinksMapType>();
  }
  // All code is gone, clear the block list
  Carried.store(nullptr, std::memory_order_relaxed);
  CarriedStorage.reset();
  BlockList.clear();
  FunctionStarts.clear();
  Blocks.clear();
  DropReusableBlocks(lk);
}

fextl::vector<GuestToHostMap::RecordedLink> GuestToHostMap::Retire(const LookupCacheWriteLockToken& lk, bool KeepForReuse) {
  fextl::vector<RecordedLink> Links;
  {
    std::lock_guard LinksLk(BlockLinksLock);
    Links.reserve(BlockLinks->size());
    for (auto& [Tag, Delinker] : *BlockLinks) {
      Links.emplace_back(Tag.HostLink, Delinker);
    }

    // The map and all of its nodes live in the monotonic arena. Nothing references them anymore,
    // so the arena can be handed back to the OS right away instead of waiting for the final owner.
    BlockLinks_mbr.release();
    BlockLinks = BlockLinks_pma->new_object<BlockLinksMapType>();
  }

  Carried.store(nullptr, std::memory_order_relaxed);
  CarriedStorage.reset();

  const bool HadPreexistingRetiredPages = !RetiredCodePages.empty();
  RetiredCodePages.reserve(RetiredCodePages.size() + CodePages.size());
  for (const auto& [Page, Entries] : CodePages) {
    RetiredCodePages.push_back(Page);
  }
  if (HadPreexistingRetiredPages) {
    std::ranges::sort(RetiredCodePages);
    const auto Dup = std::ranges::unique(RetiredCodePages);
    RetiredCodePages.erase(Dup.begin(), Dup.end());
  }

  // No block of this generation may be found through L3 anymore. Once delinked, its blocks can still be copied elsewhere.
  if (KeepForReuse) {
    ReuseBlockList = std::move(BlockList);
    ReuseCodePages = std::move(CodePages);
    ReuseBlocks = std::move(Blocks);
    ReuseBlocksLinked = !Links.empty();
  } else {
    DropReusableBlocks(lk);
  }
  BlockList.clear();
  FunctionStarts.clear();
  CodePages.clear();
  Blocks.clear();
  return Links;
}

} // namespace FEXCore
