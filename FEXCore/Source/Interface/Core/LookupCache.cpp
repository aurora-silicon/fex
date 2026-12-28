// SPDX-License-Identifier: MIT
/*
$info$
tags: glue|block-database
desc: Stores information about blocks, and provides C++ implementations to lookup the blocks
$end_info$
*/

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"
#include "Utils/crc32.h"

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace FEXCore {
void HotSMCMutationTracker::RecordMutation(uint64_t EntryRIP) {
  if (!EntryRIP) {
    return;
  }
  std::unique_lock lk {Mutex};
  auto It = Counts.find(EntryRIP);
  if (It == Counts.end()) {
    if (Counts.size() >= MAX_ENTRIES && !Counts.empty()) {
      // Bounded O(1) eviction: probe up to 4 dense slots and prefer evicting a sub-threshold
      // (single-mutation) entry before evicting a graduated hot entry.
      const size_t N = Counts.size();
      const size_t BaseIdx = EvictCursor++;
      size_t VictimOffset = BaseIdx % N;
      for (size_t Probe = 0; Probe < 4 && Probe < N; ++Probe) {
        const size_t CandidateIdx = (BaseIdx + Probe) % N;
        if ((Counts.begin() + static_cast<ptrdiff_t>(CandidateIdx))->second < HOT_THRESHOLD) {
          VictimOffset = CandidateIdx;
          break;
        }
      }
      auto VictimIt = Counts.begin() + static_cast<ptrdiff_t>(VictimOffset);
      const uint64_t VictimRIP = VictimIt->first;
      if (VictimIt->second >= HOT_THRESHOLD && HotCount > 0) {
        --HotCount;
      }
      Counts.erase(VictimIt);
      if (auto PageIt = PageToRIPs.find(VictimRIP >> 12); PageIt != PageToRIPs.end()) {
        auto& Vec = PageIt->second;
        for (size_t i = 0; i < Vec.size(); ++i) {
          if (Vec[i] == VictimRIP) {
            Vec[i] = Vec.back();
            Vec.pop_back();
            break;
          }
        }
        if (Vec.empty()) {
          PageToRIPs.erase(PageIt);
        }
      }
    }
    It = Counts.emplace(EntryRIP, 0).first;
    PageToRIPs[EntryRIP >> 12].push_back(EntryRIP);
    TrackedCount.store(static_cast<uint32_t>(Counts.size()), std::memory_order_release);
  }
  if (It->second < std::numeric_limits<uint16_t>::max()) {
    ++It->second;
  }
  if (It->second == HOT_THRESHOLD) {
    ++HotCount;
    MarkBloomLocked(EntryRIP);
    if (!HasHotRIPs.load(std::memory_order_relaxed)) {
      HasHotRIPs.store(true, std::memory_order_release);
    }
  }
}

void HotSMCMutationTracker::InvalidateRange(uint64_t Start, uint64_t Length) {
  if (Length == 0 || TrackedCount.load(std::memory_order_acquire) == 0) {
    return;
  }

  const uint64_t StartPage = Start >> 12;
  const uint64_t EndAddr =
    (Length - 1 > std::numeric_limits<uint64_t>::max() - Start) ? std::numeric_limits<uint64_t>::max() : Start + Length - 1;
  const uint64_t EndPage = EndAddr >> 12;

  std::unique_lock lk {Mutex};
  auto EraseRIPList = [&](const fextl::vector<uint64_t>& RIPs) {
    for (const uint64_t RIP : RIPs) {
      if (auto It = Counts.find(RIP); It != Counts.end()) {
        if (It->second >= HOT_THRESHOLD && HotCount > 0) {
          --HotCount;
        }
        Counts.erase(It);
      }
    }
  };

  if (StartPage == EndPage) {
    if (auto PageIt = PageToRIPs.find(StartPage); PageIt != PageToRIPs.end()) {
      EraseRIPList(PageIt->second);
      PageToRIPs.erase(PageIt);
    }
  } else {
    auto Lower = PageToRIPs.lower_bound(StartPage);
    auto Upper = PageToRIPs.upper_bound(EndPage);
    for (auto It = Lower; It != Upper; ++It) {
      EraseRIPList(It->second);
    }
    PageToRIPs.erase(Lower, Upper);
  }

  TrackedCount.store(static_cast<uint32_t>(Counts.size()), std::memory_order_release);
  if (HotCount == 0 && HasHotRIPs.load(std::memory_order_relaxed)) {
    HasHotRIPs.store(false, std::memory_order_release);
    ClearBloomLocked();
  }
}

void HotSMCMutationTracker::Clear() {
  if (TrackedCount.load(std::memory_order_acquire) == 0 && !HasHotRIPs.load(std::memory_order_acquire)) {
    return;
  }
  std::unique_lock lk {Mutex};
  Counts.clear();
  PageToRIPs.clear();
  HotCount = 0;
  EvictCursor = 0;
  TrackedCount.store(0, std::memory_order_release);
  HasHotRIPs.store(false, std::memory_order_release);
  ClearBloomLocked();
}

GuestToHostMap::GuestToHostMap(fextl::shared_ptr<HotSMCMutationTracker> SharedHotSMC)
  : HotSMC {SharedHotSMC ? std::move(SharedHotSMC) : fextl::make_shared<HotSMCMutationTracker>()} {
  CreateBlockLinks();
}

void GuestToHostMap::CreateBlockLinks() {
  BlockLinks_mbr = fextl::make_unique<fextl::pmr::named_monotonic_page_buffer_resource>("FEXMem_BlockLinks");
  BlockLinks_pma = fextl::make_unique<std::pmr::polymorphic_allocator<std::byte>>(BlockLinks_mbr.get());
  BlockLinks = BlockLinks_pma->new_object<BlockLinkTable>();
  HasBlockLinks.store(false, std::memory_order_release);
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
  L1Cleared = DisableL2Cache();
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

  // No need to free the BlockLinks table.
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
  // Process one 4 KiB page (128 L1Sets) at a time so untouched zero pages in the lower half
  // never fault/dirty the corresponding upper-half pages.
  constexpr size_t SetsPerChunk = 4096 / sizeof(L1Set);
  static_assert(4096 % sizeof(L1Set) == 0);

  size_t i = 0;
  while (i < NumSets) {
    const size_t ChunkEnd = std::min(i + SetsPerChunk, NumSets);
    uintptr_t AnyGuest = 0;
    for (size_t j = i; j < ChunkEnd; ++j) {
      AnyGuest |= Sets[j].Ways[0].GuestCode | Sets[j].Ways[1].GuestCode;
    }
    if (AnyGuest != 0) {
      for (size_t j = i; j < ChunkEnd; ++j) {
        auto& W0 = Sets[j].Ways[0];
        auto& W1 = Sets[j].Ways[1];
        const uintptr_t G0 = W0.GuestCode;
        const uintptr_t G1 = W1.GuestCode;
        if ((G0 | G1) == 0) {
          continue;
        }
        const bool Move0 = G0 != 0 && (HashL1Index(G0) & NumSets) != 0;
        const bool Move1 = G1 != 0 && (HashL1Index(G1) & NumSets) != 0;
        if (Move0 && Move1) {
          Sets[j + NumSets].Ways[0] = W0;
          Sets[j + NumSets].Ways[1] = W1;
          W0 = {};
          W1 = {};
        } else if (Move0) {
          Sets[j + NumSets].Ways[0] = W0;
          if (G1 != 0) {
            W0 = W1;
            W1 = {};
          } else {
            W0 = {};
          }
        } else if (Move1) {
          Sets[j + NumSets].Ways[0] = W1;
          W1 = {};
        } else if (G0 == 0 && G1 != 0) {
          W0 = W1;
          W1 = {};
        }
      }
    }
    i = ChunkEnd;
  }
}

void LookupCache::ShrinkL1Table(L1Set* Sets, size_t NumSets) {
  // Scan the upper half in 4 KiB chunks so untouched upper pages skip touching the lower half.
  constexpr size_t SetsPerChunk = 4096 / sizeof(L1Set);
  static_assert(4096 % sizeof(L1Set) == 0);

  size_t i = 0;
  while (i < NumSets) {
    const size_t ChunkEnd = std::min(i + SetsPerChunk, NumSets);
    uintptr_t AnyUpper = 0;
    for (size_t j = i; j < ChunkEnd; ++j) {
      AnyUpper |= Sets[j + NumSets].Ways[0].GuestCode | Sets[j + NumSets].Ways[1].GuestCode;
    }
    if (AnyUpper != 0) {
      for (size_t j = i; j < ChunkEnd; ++j) {
        const auto& Src = Sets[j + NumSets];
        auto& Dst = Sets[j];
        if (Src.Ways[0].GuestCode != 0) {
          if (Dst.Ways[0].GuestCode == 0) {
            Dst.Ways[0] = Src.Ways[0];
          } else if (Dst.Ways[1].GuestCode == 0) {
            Dst.Ways[1] = Src.Ways[0];
          }
        }
        if (Src.Ways[1].GuestCode != 0) {
          if (Dst.Ways[0].GuestCode == 0) {
            Dst.Ways[0] = Src.Ways[1];
          } else if (Dst.Ways[1].GuestCode == 0) {
            Dst.Ways[1] = Src.Ways[1];
          }
        }
      }
    }
    i = ChunkEnd;
  }
}

void LookupCache::ClearL1Table(L1Set* Sets, size_t NumSets) {
  // Process one 4 KiB page (128 L1Sets) at a time. Most pages of a large dynamic L1 table were
  // never touched; checking whether any GuestCode in the page is non-zero with a branchless
  // OR-reduction keeps untouched pages read-only (never allocating physical memory) while
  // eliminating per-way branch mispredictions on sparse dirty pages. HostCode stays intact, as
  // in DropCacheEntry, so concurrent lock-free L1 readers never observe a null host pointer.
  constexpr size_t SetsPerChunk = 4096 / sizeof(L1Set);
  static_assert(4096 % sizeof(L1Set) == 0);

  size_t i = 0;
  while (i < NumSets) {
    const size_t ChunkEnd = std::min(i + SetsPerChunk, NumSets);
    uintptr_t AnyGuest = 0;
    for (size_t j = i; j < ChunkEnd; ++j) {
      AnyGuest |= Sets[j].Ways[0].GuestCode | Sets[j].Ways[1].GuestCode;
    }
    if (AnyGuest != 0) {
      for (size_t j = i; j < ChunkEnd; ++j) {
        std::atomic_ref(Sets[j].Ways[0].GuestCode).store(0, std::memory_order_relaxed);
        std::atomic_ref(Sets[j].Ways[1].GuestCode).store(0, std::memory_order_relaxed);
      }
    }
    i = ChunkEnd;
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

    // Madvise only the committed entries that we are dropping. Gives the memory back to the OS
    // without walking page tables over uncommitted PROT_READ tail regions.
    // They stay writable: a guest signal handler that returns restores the L1Mask from before it, which can be the larger one.
    const size_t KeptBytes = NumSets * sizeof(L1Set);
    if (L1Committed > KeptBytes) {
      FEXCore::Allocator::VirtualDontNeed(Sets + NumSets, L1Committed - KeptBytes, false);
    }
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
  // Clear L1 (and L2 when enabled). When DisableL2Cache() is active, PagePointer and PageMemory
  // are never touched, so only the committed L1 region needs VirtualDontNeed.
  if (DisableL2Cache()) {
    FEXCore::Allocator::VirtualDontNeed(reinterpret_cast<void*>(L1Pointer), L1Committed, false);
  } else {
    FEXCore::Allocator::VirtualDontNeed(reinterpret_cast<void*>(PagePointer), TotalCacheSize, false);
  }
  AllocateOffset = 0;

  // TODO: Rename this member to avoid confusion with code caching
  CachedCodePages.clear();
  ClearCachedPageBloom();
  L1Cleared = DisableL2Cache();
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
    BlockLinks = BlockLinks_pma->new_object<BlockLinkTable>();
    HasBlockLinks.store(false, std::memory_order_release);
  }
  // All code is gone, clear the block list
  Carried.store(nullptr, std::memory_order_relaxed);
  CarriedStorage.reset();
  BlockList.clear();
  FunctionStarts.clear();
  HasFunctionStarts.store(false, std::memory_order_release);
  Blocks.clear();
  DropReusableBlocks(lk);
  ClearSMCVariantsLocked(lk);
  if (HotSMC) {
    HotSMC->Clear();
  }
}

bool GuestToHostMap::MatchesLiveGuestBytes(uint64_t UnitEntryRIP, std::span<const ValidateSpan> Spans, bool Is64BitMode,
                                           GuestByteReaderFn CopyGuestBytes) {
  if (!UnitEntryRIP || Spans.empty() || !CopyGuestBytes) {
    return false;
  }

  std::array<uint8_t, 256> StackBuf;
  for (const auto& Span : Spans) {
    if (Span.Length == 0) {
      return false;
    }
    uint64_t Addr = UnitEntryRIP + Span.GuestEntryOffset;
    if (!Is64BitMode) {
      Addr = static_cast<uint32_t>(Addr);
    } else if (Addr < UnitEntryRIP) {
      return false;
    }
    if (Span.Length > std::numeric_limits<uint64_t>::max() - Addr) {
      return false;
    }

    uint32_t RunningCRC = 0;
    uint32_t Remaining = Span.Length;
    while (Remaining != 0) {
      const size_t Chunk = std::min<size_t>(Remaining, StackBuf.size());
      const size_t Copied = CopyGuestBytes(StackBuf.data(), reinterpret_cast<const void*>(Addr), Chunk);
      if (Copied != Chunk) {
        return false;
      }
      RunningCRC = FEXCore::Utils::crc32(StackBuf.data(), Chunk, RunningCRC);
      Addr += Chunk;
      Remaining -= static_cast<uint32_t>(Chunk);
    }
    if (RunningCRC != Span.CRC) {
      return false;
    }
  }
  return true;
}

void GuestToHostMap::FlushDeferredICache(std::span<void* const> Addrs) {
  if (Addrs.empty()) {
    return;
  }
#if (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC) || defined(__arm64ec__)) && (defined(__GNUC__) || defined(__clang__))
  constexpr uint64_t CTR_VALID_BIT = 1ULL << 63;
  constexpr uint64_t CTR_IDC_BIT = 1ULL << 28;
  constexpr uint64_t CTR_DIC_BIT = 1ULL << 29;
  constexpr uint64_t CTR_IDC_DIC_MASK = CTR_IDC_BIT | CTR_DIC_BIT;
  static std::atomic<uint64_t> CachedCTR {0};

  uint64_t CTR = CachedCTR.load(std::memory_order_relaxed);
  if (!CTR) [[unlikely]] {
    __asm__ volatile("mrs %[ctr], ctr_el0" : [ctr] "=r"(CTR));
    CachedCTR.store(CTR | CTR_VALID_BIT, std::memory_order_relaxed);
  }

  // On IDC=1 && DIC=1 CPUs (all Apple Silicon M-series / A-series), one barrier synchronizes
  // the entire batch of delinked branch instructions instead of N separate `dsb ish; isb` flushes.
  if ((CTR & CTR_IDC_DIC_MASK) == CTR_IDC_DIC_MASK) [[likely]] {
    for (void* Addr : Addrs) {
      if (Addr) {
        __asm__ volatile("dsb ish\n\tisb" ::: "memory");
        return;
      }
    }
    return;
  }

  // Batch D-cache cleans and I-cache invalidations across all patched links so we issue at most
  // one `dsb ish` between D/I phases and one trailing `dsb ish; isb`.
  bool AnyFlushed = false;
  if ((CTR & CTR_IDC_BIT) == 0) {
    for (void* Addr : Addrs) {
      if (!Addr) {
        continue;
      }
      AnyFlushed = true;
      const auto Plan = ARMEmitter::Detail::ComputeICacheMaintenancePlan(CTR, reinterpret_cast<uintptr_t>(Addr), 4);
      for (uintptr_t Line = Plan.DStart; Line < Plan.End; Line += Plan.DLineSize) {
        __asm__ volatile("dc cvau, %[addr]" ::[addr] "r"(Line) : "memory");
      }
    }
  }
  if ((CTR & CTR_DIC_BIT) == 0) {
    bool EmittedPreIInvalBarrier = false;
    for (void* Addr : Addrs) {
      if (!Addr) {
        continue;
      }
      if (!EmittedPreIInvalBarrier) {
        __asm__ volatile("dsb ish" ::: "memory");
        EmittedPreIInvalBarrier = true;
      }
      AnyFlushed = true;
      const auto Plan = ARMEmitter::Detail::ComputeICacheMaintenancePlan(CTR, reinterpret_cast<uintptr_t>(Addr), 4);
      for (uintptr_t Line = Plan.IStart; Line < Plan.End; Line += Plan.ILineSize) {
        __asm__ volatile("ic ivau, %[addr]" ::[addr] "r"(Line) : "memory");
      }
    }
  }
  if (AnyFlushed) {
    __asm__ volatile("dsb ish\n\tisb" ::: "memory");
  }
#else
  for (void* Addr : Addrs) {
    if (Addr) {
      ARMEmitter::Emitter::ClearICache(Addr, 4);
    }
  }
#endif
}

void GuestToHostMap::RecordSMCMutationLocked(uint64_t EntryRIP, const LookupCacheWriteLockToken&) {
  if (HotSMC) {
    HotSMC->RecordMutation(EntryRIP);
  }
}

void GuestToHostMap::ParkSMCVariantLocked(uint64_t BlockBegin, BlockRecord& Record, uint64_t HostCode, uint64_t CodePage,
                                          const LookupCacheWriteLockToken&) {
  if (!BlockBegin || !HostCode || !Record.UnitEntryRIP || Record.Origin != BlockOrigin::InlineSMC ||
      Record.ValidateSpans.empty() || Record.ValidateSpans.size() > MAX_SMC_VARIANT_SPANS ||
      CodePage != (Record.UnitEntryRIP & FEXCore::Utils::FEX_PAGE_MASK)) {
    return;
  }

  const uint64_t UnitEntryRIP = Record.UnitEntryRIP;
  if (auto VarIt = SMCVariants.find(UnitEntryRIP); VarIt != SMCVariants.end()) {
    auto& List = VarIt->second;
    for (const auto& Existing : List) {
      if (Existing.BlockBegin == BlockBegin || Existing.ValidateSpans == Record.ValidateSpans) {
        return;
      }
    }
    if (List.size() >= MAX_SMC_VARIANTS_PER_RIP) {
      List.erase(List.begin());
      --TotalSMCVariants;
    }
  }

  // Bounded O(1) eviction before inserting so late threads / RIPs are never permanently locked out.
  if (TotalSMCVariants >= MAX_TOTAL_SMC_VARIANTS && !SMCVariants.empty()) {
    size_t Idx = SMCVariantEvictCursor++ % SMCVariants.size();
    auto VictimIt = SMCVariants.begin() + static_cast<ptrdiff_t>(Idx);
    if (VictimIt->first == UnitEntryRIP && SMCVariants.size() > 1) {
      Idx = (Idx + 1) % SMCVariants.size();
      VictimIt = SMCVariants.begin() + static_cast<ptrdiff_t>(Idx);
    }
    if (!VictimIt->second.empty()) {
      const uint64_t VictimRIP = VictimIt->first;
      const uint64_t VictimPageIdx = VictimIt->second.front().CodePage >> 12;
      VictimIt->second.erase(VictimIt->second.begin());
      --TotalSMCVariants;
      if (VictimIt->second.empty()) {
        SMCVariants.erase(VictimIt);
        if (auto PageIt = SMCVariantCodePages.find(VictimPageIdx); PageIt != SMCVariantCodePages.end()) {
          PageIt->second.erase(VictimRIP);
          if (PageIt->second.empty()) {
            SMCVariantCodePages.erase(PageIt);
          }
        }
      }
    }
  }

  if (TotalSMCVariants >= MAX_TOTAL_SMC_VARIANTS) {
    TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
    return;
  }

  auto& List = SMCVariants[UnitEntryRIP];
  SMCVariantCodePages[CodePage >> 12].insert(UnitEntryRIP);

  List.push_back(SMCVariant {
    .UnitEntryRIP = UnitEntryRIP,
    .BlockBegin = BlockBegin,
    .HostCode = HostCode,
    .Size = Record.Size,
    .CodePage = CodePage,
    .ValidateSpans = std::move(Record.ValidateSpans),
    .HasLiveSMCCandidate = Record.HasLiveSMCCandidate,
  });
  ++TotalSMCVariants;
  MarkSMCVariantBloom(UnitEntryRIP);
  TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
}

void GuestToHostMap::EraseSMCVariantsForRIPLocked(uint64_t UnitEntryRIP, const LookupCacheWriteLockToken&) {
  auto It = SMCVariants.find(UnitEntryRIP);
  if (It == SMCVariants.end()) {
    return;
  }
  const uint64_t PageIdx = !It->second.empty() ? (It->second.front().CodePage >> 12) : (UnitEntryRIP >> 12);
  TotalSMCVariants -= It->second.size();
  SMCVariants.erase(It);
  if (auto PageIt = SMCVariantCodePages.find(PageIdx); PageIt != SMCVariantCodePages.end()) {
    PageIt->second.erase(UnitEntryRIP);
    if (PageIt->second.empty()) {
      SMCVariantCodePages.erase(PageIt);
    }
  }
  TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
  if (TotalSMCVariants == 0) {
    ClearSMCVariantBloom();
  }
}

void GuestToHostMap::EraseSMCVariantsForPagesLocked(uint64_t StartPage, uint64_t EndPage, const LookupCacheWriteLockToken&) {
  auto EraseRIP = [&](uint64_t UnitEntryRIP) {
    if (auto It = SMCVariants.find(UnitEntryRIP); It != SMCVariants.end()) {
      TotalSMCVariants -= It->second.size();
      SMCVariants.erase(It);
    }
  };

  if (StartPage == EndPage) {
    if (auto It = SMCVariantCodePages.find(StartPage); It != SMCVariantCodePages.end()) {
      for (const auto UnitEntryRIP : It->second) {
        EraseRIP(UnitEntryRIP);
      }
      SMCVariantCodePages.erase(It);
    }
  } else {
    auto Lower = SMCVariantCodePages.lower_bound(StartPage);
    auto Upper = SMCVariantCodePages.upper_bound(EndPage);
    for (auto It = Lower; It != Upper; ++It) {
      for (const auto UnitEntryRIP : It->second) {
        EraseRIP(UnitEntryRIP);
      }
    }
    SMCVariantCodePages.erase(Lower, Upper);
  }

  TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
  if (TotalSMCVariants == 0) {
    ClearSMCVariantBloom();
  }
}

void GuestToHostMap::ClearSMCVariantsLocked(const LookupCacheWriteLockToken&) {
  SMCVariants.clear();
  SMCVariantCodePages.clear();
  TotalSMCVariants = 0;
  SMCVariantEvictCursor = 0;
  TotalSMCVariantsAtomic.store(0, std::memory_order_release);
  ClearSMCVariantBloom();
}

bool GuestToHostMap::TryActivateSpecificSMCVariantLocked(uint64_t EntryRIP, uint64_t MatchedBlockBegin, const LookupCacheWriteLockToken& lk,
                                                         uint64_t& OutHostCode, uint64_t& OutCodePage,
                                                         fextl::vector<void*>& DeferredICacheFlushes) {
  auto VarIt = SMCVariants.find(EntryRIP);
  if (VarIt == SMCVariants.end() || VarIt->second.empty()) {
    return false;
  }

  auto& List = VarIt->second;
  size_t MatchIdx = List.size();
  for (size_t i = 0; i < List.size(); ++i) {
    if (List[i].BlockBegin == MatchedBlockBegin) {
      MatchIdx = i;
      break;
    }
  }
  if (MatchIdx == List.size()) {
    return false;
  }

  // Enforce single-entry, single-page invariant on any currently active block at EntryRIP BEFORE
  // popping Matched: if the active block is multi-entry, multi-page, counted, untracked, or not
  // InlineSMC, decline the shared-lock swap so exclusive InvalidateBlock can tear it down cleanly
  // without leaving orphaned Blocks or CodePages.
  bool HasOldSamePage = false;
  uint64_t OldBlockBegin = 0;
  uint64_t OldHostCode = 0;
  uint64_t OldCodePage = 0;
  if (auto ActiveIt = BlockList.find(EntryRIP); ActiveIt != BlockList.end()) {
    OldBlockBegin = ActiveIt->second.BlockBegin;
    if (OldBlockBegin == MatchedBlockBegin) {
      OutHostCode = ActiveIt->second.HostCode;
      const auto Pages = ActiveIt->second.CodePages();
      OutCodePage = Pages.empty() ? (EntryRIP & FEXCore::Utils::FEX_PAGE_MASK) : Pages.front();
      return true;
    }
    if (OldBlockBegin == 0 || ActiveIt->second.Counted) {
      return false;
    }
    auto OldRecIt = Blocks.find(OldBlockBegin);
    if (OldRecIt == Blocks.end() || OldRecIt->second.Origin != BlockOrigin::InlineSMC ||
        OldRecIt->second.Entries.size() != 1 || OldRecIt->second.Entries[0] != EntryRIP) {
      return false;
    }
    const auto OldPages = ActiveIt->second.CodePages();
    if (OldPages.size() != 1) {
      return false;
    }
    OldHostCode = ActiveIt->second.HostCode;
    OldCodePage = OldPages[0] & FEXCore::Utils::FEX_PAGE_MASK;
    HasOldSamePage = (OldCodePage >> 12) == (List[MatchIdx].CodePage >> 12);
  }

  SMCVariant Matched = std::move(List[MatchIdx]);
  List.erase(List.begin() + static_cast<ptrdiff_t>(MatchIdx));
  --TotalSMCVariants;
  if (List.empty()) {
    SMCVariants.erase(VarIt);
    if (auto PageIt = SMCVariantCodePages.find(Matched.CodePage >> 12); PageIt != SMCVariantCodePages.end()) {
      PageIt->second.erase(EntryRIP);
      if (PageIt->second.empty()) {
        SMCVariantCodePages.erase(PageIt);
      }
    }
  }

  if (OldBlockBegin != 0) {
    if (auto OldRecIt = Blocks.find(OldBlockBegin); OldRecIt != Blocks.end()) {
      if (!OldRecIt->second.ValidateSpans.empty() && OldRecIt->second.UnitEntryRIP == EntryRIP &&
          OldCodePage == (EntryRIP & FEXCore::Utils::FEX_PAGE_MASK)) {
        ParkSMCVariantLocked(OldBlockBegin, OldRecIt->second, OldHostCode, OldCodePage, lk);
      }
      Blocks.erase(OldRecIt);
    }
  }

  // Never mutate CarriedStorage here: callers hold CodeInvalidationMutex shared, not exclusive.
  Erase(EntryRIP, lk, DeferredICacheFlushes, false);

  if (!HasOldSamePage) {
    if (OldBlockBegin != 0) {
      if (auto PageIt = CodePages.find(OldCodePage >> 12); PageIt != CodePages.end()) {
        auto& Vec = PageIt->second;
        for (size_t i = 0; i < Vec.size();) {
          if (Vec[i] == EntryRIP) {
            Vec[i] = Vec.back();
            Vec.pop_back();
          } else {
            ++i;
          }
        }
        if (Vec.empty()) {
          CodePages.erase(PageIt);
        }
      }
    }
    auto& PageVec = CodePages[Matched.CodePage >> 12];
    if (std::ranges::find(PageVec, EntryRIP) == PageVec.end()) {
      PageVec.push_back(EntryRIP);
    }
  }

  // Install strictly with BlockOrigin::InlineSMC and never call Entry.MarkUsed().
  const uint64_t PageAddr = Matched.CodePage;
  const uint64_t EntryAddr = EntryRIP;
  AddBlockMapping(EntryRIP, std::span {&PageAddr, 1}, reinterpret_cast<void*>(Matched.HostCode), lk, Matched.BlockBegin);
  AddBlockRecord(Matched.BlockBegin, Matched.Size, std::span {&EntryAddr, 1}, lk, BlockOrigin::InlineSMC, Matched.UnitEntryRIP,
                 std::move(Matched.ValidateSpans), Matched.HasLiveSMCCandidate);

  TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
  if (TotalSMCVariants == 0) {
    ClearSMCVariantBloom();
  }

  OutHostCode = Matched.HostCode;
  OutCodePage = Matched.CodePage;
  return true;
}

GuestToHostMap::SingleInlineSMCInvalidateResult GuestToHostMap::TryInvalidateSingleInlineSMCLocked(
  uint64_t EntryRIP, uint64_t FailingRIP, uint64_t HostBlockBegin, const LookupCacheWriteLockToken& lk, uintptr_t& OutLiveFailingHostCode,
  fextl::vector<void*>& DeferredICacheFlushes) {
  OutLiveFailingHostCode = 0;
  if (HostBlockBegin == 0 || ReuseBlocksLinked || !ReuseBlockList.empty() || !ReuseBlocks.empty()) {
    return SingleInlineSMCInvalidateResult::NeedsExclusive;
  }

  auto ActiveIt = BlockList.find(EntryRIP);
  if (ActiveIt == BlockList.end() || ActiveIt->second.BlockBegin != HostBlockBegin) {
    if (Blocks.contains(HostBlockBegin)) {
      return SingleInlineSMCInvalidateResult::NeedsExclusive;
    }
    if (ActiveIt != BlockList.end() && ActiveIt->second.BlockBegin == 0) {
      return SingleInlineSMCInvalidateResult::NeedsExclusive;
    }
    if (FailingRIP != EntryRIP) {
      if (auto FailIt = BlockList.find(FailingRIP);
          FailIt != BlockList.end() && (FailIt->second.BlockBegin == 0 || FailIt->second.BlockBegin == HostBlockBegin)) {
        return SingleInlineSMCInvalidateResult::NeedsExclusive;
      }
    }
    return SingleInlineSMCInvalidateResult::AlreadyGone;
  }
  if (ActiveIt->second.Counted) {
    return SingleInlineSMCInvalidateResult::NeedsExclusive;
  }

  auto OldRecIt = Blocks.find(HostBlockBegin);
  if (OldRecIt == Blocks.end() || OldRecIt->second.Origin != BlockOrigin::InlineSMC || OldRecIt->second.Entries.size() != 1 ||
      OldRecIt->second.Entries[0] != EntryRIP) {
    return SingleInlineSMCInvalidateResult::NeedsExclusive;
  }

  const auto OldPages = ActiveIt->second.CodePages();
  if (OldPages.size() != 1) {
    return SingleInlineSMCInvalidateResult::NeedsExclusive;
  }
  const uint64_t OldCodePage = OldPages[0] & FEXCore::Utils::FEX_PAGE_MASK;
  if (OldCodePage != (EntryRIP & FEXCore::Utils::FEX_PAGE_MASK) || (FailingRIP & FEXCore::Utils::FEX_PAGE_MASK) != OldCodePage) {
    return SingleInlineSMCInvalidateResult::NeedsExclusive;
  }

  // Never mutate CarriedStorage under shared CodeInvalidationMutex.
  if (CarriedStorage && CarriedStorage->Entries.contains(EntryRIP)) {
    return SingleInlineSMCInvalidateResult::NeedsExclusive;
  }

  if (FailingRIP != EntryRIP) {
    if (auto FailIt = BlockList.find(FailingRIP); FailIt != BlockList.end()) {
      if (FailIt->second.BlockBegin == 0 || FailIt->second.BlockBegin == HostBlockBegin) {
        return SingleInlineSMCInvalidateResult::NeedsExclusive;
      }
      OutLiveFailingHostCode = FailIt->second.HostCode;
    }
  }

  const uint64_t OldHostCode = ActiveIt->second.HostCode;
  const uint64_t MutatedRIP = OldRecIt->second.UnitEntryRIP ? OldRecIt->second.UnitEntryRIP : EntryRIP;
  if (!OldRecIt->second.ValidateSpans.empty() && OldRecIt->second.UnitEntryRIP == EntryRIP) {
    ParkSMCVariantLocked(HostBlockBegin, OldRecIt->second, OldHostCode, OldCodePage, lk);
  }
  RecordSMCMutationLocked(MutatedRIP, lk);

  Blocks.erase(OldRecIt);
  Erase(EntryRIP, lk, DeferredICacheFlushes, false);

  const uint64_t PageIdx = OldCodePage >> 12;
  if (auto PageIt = CodePages.find(PageIdx); PageIt != CodePages.end()) {
    auto& Vec = PageIt->second;
    for (size_t i = 0; i < Vec.size();) {
      if (Vec[i] == EntryRIP) {
        Vec[i] = Vec.back();
        Vec.pop_back();
      } else {
        ++i;
      }
    }
    if (Vec.empty()) {
      CodePages.erase(PageIt);
    }
  }
  // Other threads may still retain EntryRIP in their local L1/L2 or CallRetStack because this
  // path does not walk all threads under exclusive CodeInvalidationMutex. Always record PageIdx
  // in DroppedCodePages (even while sibling units remain in CodePages[PageIdx]), so a subsequent
  // exclusive InvalidateBlock of those siblings cannot empty CodePages[PageIdx] and lose the drop
  // record before a later InvalidateRange (e.g. protection change or unmap).
  DroppedCodePages.emplace(PageIdx);

  return SingleInlineSMCInvalidateResult::Invalidated;
}

GuestToHostMap::RetiredTables GuestToHostMap::Retire(const LookupCacheWriteLockToken& lk) {
  {
    std::lock_guard LinksLk(BlockLinksLock);
    ReuseBlocksLinked = !BlockLinks->Empty();
  }

  // No block of this generation may be found through L3 anymore. Its blocks can still be copied elsewhere.
  ReuseBlockList = std::move(BlockList);
  ReuseBlocks = std::move(Blocks);
  RetiredCodePages = std::move(CodePages);
  BlockList.clear();
  Blocks.clear();
  CodePages.clear();

  Carried.store(nullptr, std::memory_order_relaxed);
  TotalSMCVariants = 0;
  SMCVariantEvictCursor = 0;
  TotalSMCVariantsAtomic.store(0, std::memory_order_release);
  ClearSMCVariantBloom();
  // HotSMC is process-wide and intentionally persists across CodeBuffer turnovers so hot-mutated
  // stubs stay graduated to LiteralLiveSMC/LiveSMCDisp without re-learning after each retirement.
  RetiredTables Tables {std::move(FunctionStarts), std::move(CarriedStorage), std::move(SMCVariants), std::move(SMCVariantCodePages)};
  FunctionStarts.clear();
  HasFunctionStarts.store(false, std::memory_order_release);
  SMCVariants.clear();
  SMCVariantCodePages.clear();
  return Tables;
}

GuestToHostMap::LinkStorage GuestToHostMap::LinksSevered(const LookupCacheWriteLockToken&) {
  std::lock_guard LinksLk(BlockLinksLock);
  // The table and all of its links live in this memory. Nothing references them anymore, so it can be handed back to the OS right away
  // instead of waiting for the final owner.
  LinkStorage Storage {std::move(BlockLinks_mbr), std::move(BlockLinks_pma), std::exchange(LinkedExits, std::nullopt)};
  CreateBlockLinks();
  ReuseBlocksLinked = false;
  return Storage;
}

bool GuestToHostMap::SurvivorSearch::ListExits() {
  std::lock_guard lk(Map.BlockLinksLock);
  if (LinkPosition == 0) {
    Exits.reserve(Map.BlockLinks->Size());
  }
  return Map.BlockLinks->VisitNext(
    LinkPosition, ExitsPerStep, [this](uint64_t GuestDestination, Context::ExitFunctionLinkData* HostLink, Context::BlockDelinkerFunc Delinker) {
      Exits.push_back({reinterpret_cast<uint64_t>(HostLink), GuestDestination, Delinker});
    });
}

void GuestToHostMap::SurvivorSearch::Select(uint64_t Begin) {
  auto Record = Map.Blocks.find(Begin);
  if (Record == Map.Blocks.end() || Record->second.Origin == BlockOrigin::InlineSMC) {
    return;
  }
  const auto Size = FEXCore::AlignUp(Record->second.Size, 16);
  if (Bytes + Size <= MaxBytes && Selected.try_emplace(Begin, Record->second.Size).second) {
    Bytes += Size;
    Pending.push_back(Begin);
  }
}

bool GuestToHostMap::SurvivorSearch::FindUsedBlocks() {
  auto lk = Map.AcquireReadLockAfterWriters();

  // The entries of these tables are in one array. New ones are added at its end, and the last one takes the place of one that is removed.
  const auto LookAtNext = [this](const auto& Table, size_t& NumSeen, auto&& Look) {
    const size_t End = std::min(NumSeen + EntriesPerStep, Table.size());
    while (NumSeen < End) {
      Look(*(Table.begin() + NumSeen));
      if (++NumSeen % EntriesPerCheck == 0 && Map.HasWaitingWriters()) {
        break;
      }
    }
    return NumSeen < Table.size();
  };

  if (LookAtNext(Map.Blocks, NumBlocksSeen, [this](const auto& Block) {
        if (Block.second.Origin == BlockOrigin::Reused) {
          Select(Block.first);
        }
      })) {
    return true;
  }

  if (LookAtNext(Map.BlockList, NumEntriesSeen, [this](const auto& Entry) {
        if (std::atomic_ref(Entry.second.Used).load(std::memory_order_relaxed) && !Entry.second.Counted && Entry.second.BlockBegin) {
          Select(Entry.second.BlockBegin);
        }
      })) {
    return true;
  }

  const auto* Snap = Map.GetCarriedSnapshot();
  if (!Snap) {
    return false;
  }
  if (LookAtNext(Snap->Entries, NumCarriedSeen, [this](const auto& Entry) {
        if (std::atomic_ref(Entry.second.Used).load(std::memory_order_relaxed)) {
          if (auto It = Map.BlockList.find(Entry.first); It != Map.BlockList.end() && !It->second.Counted && It->second.BlockBegin) {
            Select(It->second.BlockBegin);
          }
        }
      })) {
    return true;
  }
  return LookAtNext(Snap->PageEntries, NumCarriedPageSeen, [this](const auto& Entry) {
    if (Entry.HostCode != 0 && std::atomic_ref(Entry.Used).load(std::memory_order_relaxed)) {
      if (auto It = Map.BlockList.find(Entry.Address); It != Map.BlockList.end() && !It->second.Counted && It->second.BlockBegin) {
        Select(It->second.BlockBegin);
      }
    }
  });
}

bool GuestToHostMap::SurvivorSearch::FollowExits() {
  auto lk = Map.AcquireReadLockAfterWriters();
  for (size_t i = 0; i < BlocksPerStep && !Pending.empty(); ++i) {
    if (i && Map.HasWaitingWriters()) {
      break;
    }
    const auto From = Pending.back();
    Pending.pop_back();
    for (const auto& Exit : Map.LinkedExitsWithin(From, Selected.at(From))) {
      if (auto Target = Map.BlockList.find(Exit.Target); Target != Map.BlockList.end() && !Target->second.Counted && Target->second.BlockBegin) {
        Select(Target->second.BlockBegin);
      }
    }
  }
  return !Pending.empty();
}

GuestToHostMap::SurvivingBlocks GuestToHostMap::SurvivorSearch::Take(size_t Count, size_t MaxSize) {
  auto lk = Map.AcquireReadLockAfterWriters();
  SurvivingBlocks Survivors;
  size_t TotalSize = 0;
  for (; Count && HasMore(); --Count) {
    const auto [Begin, Size] = Found[NumTaken];
    if (TotalSize && (TotalSize + Size > MaxSize || Map.HasWaitingWriters())) {
      break;
    }
    ++NumTaken;
    const auto Record = Map.Blocks.find(Begin);
    if (Record == Map.Blocks.end()) {
      continue;
    }

    ReusableBlock Block {Begin, Size, {}, {}};
    for (auto Entry : Record->second.Entries) {
      auto It = Map.BlockList.find(Entry);
      if (It != Map.BlockList.end() && It->second.BlockBegin == Begin) {
        if (Block.Entries.empty()) {
          const auto Pages = It->second.CodePages();
          Block.CodePages.assign(Pages.begin(), Pages.end());
        }
        Block.Entries.emplace_back(Entry, It->second.HostCode);
      }
    }
    if (Block.Entries.empty()) {
      continue;
    }
    for (const auto& Exit : Map.LinkedExitsWithin(Begin, Size)) {
      Survivors.Links.push_back({reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(Exit.Address), Survivors.Blocks.size(), Exit.Delinker});
    }
    Survivors.Blocks.emplace_back(std::move(Block));
    TotalSize += Size;
  }
  return Survivors;
}

} // namespace FEXCore
