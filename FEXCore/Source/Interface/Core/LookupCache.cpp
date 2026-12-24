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
#include <climits>
#include <cstring>
#ifndef _WIN32
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <synchapi.h>
#endif

namespace FEXCore {
GuestToHostMap::GuestToHostMap()
  : BlockLinks_mbr {"FEXMem_BlockLinks"} {
  BlockLinks_pma = fextl::make_unique<std::pmr::polymorphic_allocator<std::byte>>(&BlockLinks_mbr);
  // Setup our PMR map.
  BlockLinks = BlockLinks_pma->new_object<BlockLinksMapType>();
  // Pre-reserve primary tables to eliminate repeated hash-table rehashes under WriteLock during warm-up.
  BlockList.reserve(4096);
  Blocks.reserve(4096);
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

void GuestToHostMap::ClearCarryPending() {
  if (CarryPending.exchange(0, std::memory_order_release) != 0) {
#ifndef _WIN32
    ::syscall(SYS_futex, &CarryPending, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, INT_MAX);
#else
    WakeByAddressAll(&CarryPending);
#endif
  }
}

void GuestToHostMap::WaitForCarryDone(uint32_t TimeoutMs) {
  uint32_t Expected = 1;
  if (CarryPending.load(std::memory_order_acquire) == 0) {
    return;
  }
#ifndef _WIN32
  struct timespec Ts {};
  Ts.tv_sec = TimeoutMs / 1000;
  Ts.tv_nsec = static_cast<long>(TimeoutMs % 1000) * 1'000'000L;
  ::syscall(SYS_futex, &CarryPending, FUTEX_WAIT | FUTEX_PRIVATE_FLAG, Expected, &Ts);
#else
  WaitOnAddress(&CarryPending, &Expected, sizeof(Expected), TimeoutMs);
#endif
}

bool GuestToHostMap::MatchesLiveGuestBytes(uint64_t UnitEntryRIP, std::span<const ValidateSpan> Spans, bool Is64BitMode) {
  if (Spans.empty()) {
    return false;
  }
  for (const auto& Span : Spans) {
    uint64_t Addr = UnitEntryRIP + Span.GuestOffset;
    if (!Is64BitMode) {
      Addr &= 0xFFFF'FFFFULL;
    }
    if (FEXCore::Utils::crc32(reinterpret_cast<const uint8_t*>(Addr), Span.Length) != Span.CRC) {
      return false;
    }
  }
  return true;
}

void GuestToHostMap::FlushDeferredICache(std::span<void* const> Addrs) {
  for (void* Addr : Addrs) {
    if (Addr) {
      ARMEmitter::Emitter::ClearICache(Addr, 4);
    }
  }
}

void GuestToHostMap::RecordSMCMutationLocked(uint64_t EntryRIP, const LookupCacheWriteLockToken&) {
  if (!EntryRIP) {
    return;
  }
  auto It = SMCMutationCounts.find(EntryRIP);
  if (It == SMCMutationCounts.end()) {
    if (SMCMutationCounts.size() >= MAX_TOTAL_SMC_VARIANTS) {
      return;
    }
    SMCMutationCounts.emplace(EntryRIP, uint16_t {1});
    return;
  }
  if (It->second < std::numeric_limits<uint16_t>::max()) {
    ++It->second;
  }
  if (It->second >= HOT_MUTATED_SMC_THRESHOLD) {
    MarkHotMutatedSMCBloom(EntryRIP);
    if (!HasHotMutatedSMCRIPs.load(std::memory_order_relaxed)) {
      HasHotMutatedSMCRIPs.store(true, std::memory_order_release);
    }
  }
}

void GuestToHostMap::ParkSMCVariantLocked(uint64_t BlockBegin, BlockRecord& Record,
                                          fextl::vector<std::pair<uint64_t, uint64_t>>&& LiveEntries,
                                          fextl::vector<uint64_t>&& FullPages, const LookupCacheWriteLockToken&) {
  if (!BlockBegin || !Record.UnitEntryRIP || Record.ValidateSpans.empty() || Record.ValidateSpans.size() > MAX_SMC_VARIANT_SPANS ||
      LiveEntries.empty() || LiveEntries.size() > MAX_SMC_VARIANT_ENTRIES) {
    return;
  }

  const uint64_t UnitEntryRIP = Record.UnitEntryRIP;
  auto& List = SMCVariants[UnitEntryRIP];
  for (const auto& Existing : List) {
    if (Existing.BlockBegin == BlockBegin || Existing.ValidateSpans == Record.ValidateSpans) {
      return;
    }
  }

  if (List.size() >= MAX_SMC_VARIANTS_PER_RIP) {
    List.erase(List.begin());
    --TotalSMCVariants;
  }
  if (TotalSMCVariants >= MAX_TOTAL_SMC_VARIANTS) {
    TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
    return;
  }

  for (const auto PageAddr : FullPages) {
    SMCVariantCodePages[PageAddr >> 12].insert(UnitEntryRIP);
  }

  List.push_back(SMCVariant {
    .UnitEntryRIP = UnitEntryRIP,
    .BlockBegin = BlockBegin,
    .Size = Record.Size,
    .Entries = std::move(LiveEntries),
    .CodePages = std::move(FullPages),
    .ValidateSpans = std::move(Record.ValidateSpans),
    .HasLiveSMCCandidate = Record.HasLiveSMCCandidate,
  });
  ++TotalSMCVariants;
  MarkSMCVariantBloom(UnitEntryRIP);
  TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
}

void GuestToHostMap::EraseSMCVariantsForPagesLocked(uint64_t StartPage, uint64_t EndPage, const LookupCacheWriteLockToken&) {
  auto EraseRIP = [&](uint64_t UnitEntryRIP) {
    if (auto VarIt = SMCVariants.find(UnitEntryRIP); VarIt != SMCVariants.end()) {
      TotalSMCVariants -= VarIt->second.size();
      SMCVariants.erase(VarIt);
    }
    SMCMutationCounts.erase(UnitEntryRIP);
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
  if (SMCMutationCounts.empty()) {
    HasHotMutatedSMCRIPs.store(false, std::memory_order_release);
    ClearHotMutatedSMCBloom();
  }
}

bool GuestToHostMap::TryActivateSpecificSMCVariantLocked(uint64_t EntryRIP, uint64_t RequiredRIP, uint64_t MatchedBlockBegin,
                                                         const LookupCacheWriteLockToken& lk,
                                                         fextl::vector<std::pair<uint64_t, uint64_t>>& OutEntries,
                                                         fextl::vector<uint64_t>& OutPages,
                                                         fextl::vector<void*>* DeferredICacheFlushes) {
  auto VarIt = SMCVariants.find(EntryRIP);
  if (VarIt == SMCVariants.end() || VarIt->second.empty()) {
    return false;
  }

  auto& List = VarIt->second;
  size_t MatchIdx = List.size();
  for (size_t i = 0; i < List.size(); ++i) {
    const auto& Candidate = List[i];
    if (Candidate.BlockBegin != MatchedBlockBegin) {
      continue;
    }
    const bool HasRequired =
      std::ranges::any_of(Candidate.Entries, [RequiredRIP](const auto& Pair) { return Pair.first == RequiredRIP; });
    if (HasRequired) {
      MatchIdx = i;
      break;
    }
  }

  if (MatchIdx == List.size()) {
    return false;
  }

  SMCVariant Matched = std::move(List[MatchIdx]);
  List.erase(List.begin() + static_cast<std::ptrdiff_t>(MatchIdx));
  --TotalSMCVariants;
  if (List.empty()) {
    SMCVariants.erase(VarIt);
  }

  auto PruneFromPage = [](fextl::vector<uint64_t>& Vec, std::span<const uint64_t> Dropped) {
    size_t i = 0;
    while (i < Vec.size()) {
      if (std::ranges::find(Dropped, Vec[i]) != Dropped.end()) {
        Vec[i] = Vec.back();
        Vec.pop_back();
      } else {
        ++i;
      }
    }
  };

  // Stack-backed small list avoids heap allocations under WriteLock for normal SMC variants (<= 8 entries/pages).
  struct SmallU64List {
    std::array<uint64_t, 8> Inline {};
    size_t InlineCount = 0;
    fextl::vector<uint64_t> Overflow;

    void clear() {
      InlineCount = 0;
      Overflow.clear();
    }
    bool empty() const {
      return InlineCount == 0 && Overflow.empty();
    }
    std::span<const uint64_t> span() const {
      return Overflow.empty() ? std::span<const uint64_t> {Inline.data(), InlineCount} : std::span<const uint64_t> {Overflow};
    }
    bool contains(uint64_t V) const {
      const auto S = span();
      return std::ranges::find(S, V) != S.end();
    }
    void push_back(uint64_t V) {
      if (Overflow.empty() && InlineCount < Inline.size()) {
        Inline[InlineCount++] = V;
        return;
      }
      if (Overflow.empty()) {
        Overflow.reserve(16);
        Overflow.insert(Overflow.end(), Inline.begin(), Inline.begin() + InlineCount);
      }
      Overflow.push_back(V);
    }
    void push_unique(uint64_t V) {
      if (!contains(V)) {
        push_back(V);
      }
    }
  };

  SmallU64List OldEntryRIPs;
  SmallU64List OldPageIdxs;

  // Deactivate and park the currently active block at EntryRIP (if any) before installing Matched.
  // Never mutate CarriedStorage here because callers hold CodeInvalidationMutex shared, not exclusive.
  if (auto ActiveIt = BlockList.find(EntryRIP); ActiveIt != BlockList.end()) {
    const uint64_t OldBlockBegin = ActiveIt->second.BlockBegin;
    if (OldBlockBegin != 0 && OldBlockBegin != Matched.BlockBegin) {
      if (auto OldRecIt = Blocks.find(OldBlockBegin); OldRecIt != Blocks.end()) {
        const bool CanParkOld = !OldRecIt->second.ValidateSpans.empty() && OldRecIt->second.UnitEntryRIP != 0 &&
                                OldRecIt->second.Entries.size() <= MAX_SMC_VARIANT_ENTRIES;
        fextl::vector<std::pair<uint64_t, uint64_t>> OldEntryPairs;
        fextl::vector<uint64_t> OldFullPages;
        if (CanParkOld) {
          OldEntryPairs.reserve(OldRecIt->second.Entries.size());
        }
        for (const auto Entry : OldRecIt->second.Entries) {
          if (auto EIt = BlockList.find(Entry); EIt != BlockList.end() && EIt->second.BlockBegin == OldBlockBegin) {
            OldEntryRIPs.push_back(Entry);
            if (CanParkOld) {
              OldEntryPairs.emplace_back(Entry, EIt->second.HostCode);
            }
            const auto Pages = EIt->second.CodePages();
            if (Pages.empty()) {
              const uint64_t P = Entry & FEXCore::Utils::FEX_PAGE_MASK;
              OldPageIdxs.push_unique(P >> 12);
              if (CanParkOld && std::ranges::find(OldFullPages, P) == OldFullPages.end()) {
                OldFullPages.push_back(P);
              }
            } else {
              for (const auto P : Pages) {
                const uint64_t Aligned = P & FEXCore::Utils::FEX_PAGE_MASK;
                OldPageIdxs.push_unique(Aligned >> 12);
                if (CanParkOld && std::ranges::find(OldFullPages, Aligned) == OldFullPages.end()) {
                  OldFullPages.push_back(Aligned);
                }
              }
            }
          }
        }
        if (CanParkOld && !OldEntryPairs.empty()) {
          ParkSMCVariantLocked(OldBlockBegin, OldRecIt->second, std::move(OldEntryPairs), std::move(OldFullPages), lk);
        }
        Blocks.erase(OldRecIt);
      }
    }
  }

  fextl::vector<uint64_t> MatchedEntryRIPs;
  MatchedEntryRIPs.reserve(Matched.Entries.size());
  for (const auto& [GuestAddr, HostAddr] : Matched.Entries) {
    MatchedEntryRIPs.push_back(GuestAddr);
  }

  // Sever incoming links to Old and Matched entries in a single deduplicated pass (zero double-Erase,
  // and deferring ClearICache outside BlockLinksLock and GuestToHostMap::WriteLock when requested).
  for (const auto Entry : OldEntryRIPs.span()) {
    Erase(Entry, lk, false, DeferredICacheFlushes);
  }
  for (const auto GuestAddr : MatchedEntryRIPs) {
    if (!OldEntryRIPs.contains(GuestAddr)) {
      Erase(GuestAddr, lk, false, DeferredICacheFlushes);
    }
  }

  // Diff-only CodePages update: in the common same-page, same-entry case, Old already listed
  // the exact (Page, Entry) pairs that Matched needs, avoiding O(|CodePages[Page]|) scans and
  // vector churn under WriteLock.
  SmallU64List MatchedPageIdxs;
  for (const auto PageAddr : Matched.CodePages) {
    MatchedPageIdxs.push_unique(PageAddr >> 12);
  }

  bool SameEntriesAndPages = !OldEntryRIPs.empty() && OldEntryRIPs.span().size() == MatchedEntryRIPs.size() &&
                             OldPageIdxs.span().size() == MatchedPageIdxs.span().size();
  if (SameEntriesAndPages) {
    for (const auto Entry : MatchedEntryRIPs) {
      if (!OldEntryRIPs.contains(Entry)) {
        SameEntriesAndPages = false;
        break;
      }
    }
  }
  if (SameEntriesAndPages) {
    for (const auto PageIdx : MatchedPageIdxs.span()) {
      if (!OldPageIdxs.contains(PageIdx)) {
        SameEntriesAndPages = false;
        break;
      }
    }
  }

  if (!SameEntriesAndPages) {
    if (!OldEntryRIPs.empty()) {
      SmallU64List ToPrune;
      for (const auto PageIdx : OldPageIdxs.span()) {
        const bool PageKept = MatchedPageIdxs.contains(PageIdx);
        ToPrune.clear();
        for (const auto Entry : OldEntryRIPs.span()) {
          if (!PageKept || std::ranges::find(MatchedEntryRIPs, Entry) == MatchedEntryRIPs.end()) {
            ToPrune.push_back(Entry);
          }
        }
        if (!ToPrune.empty()) {
          if (auto PageIt = CodePages.find(PageIdx); PageIt != CodePages.end()) {
            PruneFromPage(PageIt->second, ToPrune.span());
            if (PageIt->second.empty()) {
              CodePages.erase(PageIt);
            }
          }
        }
      }
    }

    SmallU64List ToAdd;
    for (const auto PageAddr : Matched.CodePages) {
      const uint64_t PageIdx = PageAddr >> 12;
      const bool OldHadPage = OldPageIdxs.contains(PageIdx);
      ToAdd.clear();
      for (const auto Entry : MatchedEntryRIPs) {
        if (!OldHadPage || !OldEntryRIPs.contains(Entry)) {
          ToAdd.push_back(Entry);
        }
      }
      if (!ToAdd.empty()) {
        AddBlockExecutableRange(ToAdd.span(), PageAddr, FEXCore::Utils::FEX_PAGE_SIZE, lk);
      }
    }
  }

  for (const auto& [GuestAddr, HostAddr] : Matched.Entries) {
    const auto& Entry = AddBlockMapping(GuestAddr, Matched.CodePages, reinterpret_cast<void*>(HostAddr), lk, Matched.BlockBegin);
    Entry.MarkUsed();
  }
  AddBlockRecord(Matched.BlockBegin, Matched.Size, std::move(MatchedEntryRIPs), lk, BlockOrigin::Reused, Matched.UnitEntryRIP,
                 std::move(Matched.ValidateSpans), Matched.HasLiveSMCCandidate);

  TotalSMCVariantsAtomic.store(static_cast<uint32_t>(TotalSMCVariants), std::memory_order_release);
  OutEntries = std::move(Matched.Entries);
  OutPages = std::move(Matched.CodePages);
  return true;
}

bool GuestToHostMap::TryActivateSMCVariantLocked(uint64_t EntryRIP, uint64_t RequiredRIP, uint64_t ExcludeBlockBegin, bool Is64BitMode,
                                                 const LookupCacheWriteLockToken& lk,
                                                 fextl::vector<std::pair<uint64_t, uint64_t>>& OutEntries,
                                                 fextl::vector<uint64_t>& OutPages,
                                                 fextl::vector<void*>* DeferredICacheFlushes) {
  auto VarIt = SMCVariants.find(EntryRIP);
  if (VarIt == SMCVariants.end() || VarIt->second.empty()) {
    return false;
  }

  uint64_t MatchedBlockBegin = 0;
  for (const auto& Candidate : VarIt->second) {
    if (Candidate.BlockBegin == ExcludeBlockBegin) {
      continue;
    }
    const bool HasRequired =
      std::ranges::any_of(Candidate.Entries, [RequiredRIP](const auto& Pair) { return Pair.first == RequiredRIP; });
    if (!HasRequired) {
      continue;
    }
    if (MatchesLiveGuestBytes(Candidate.UnitEntryRIP, Candidate.ValidateSpans, Is64BitMode)) {
      MatchedBlockBegin = Candidate.BlockBegin;
      break;
    }
  }

  if (MatchedBlockBegin == 0) {
    return false;
  }

  return TryActivateSpecificSMCVariantLocked(EntryRIP, RequiredRIP, MatchedBlockBegin, lk, OutEntries, OutPages, DeferredICacheFlushes);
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
  SMCVariants.clear();
  SMCVariantCodePages.clear();
  SMCMutationCounts.clear();
  TotalSMCVariants = 0;
  TotalSMCVariantsAtomic.store(0, std::memory_order_release);
  ClearSMCVariantBloom();
  HasHotMutatedSMCRIPs.store(false, std::memory_order_release);
  ClearHotMutatedSMCBloom();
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
  SMCVariants.clear();
  SMCVariantCodePages.clear();
  SMCMutationCounts.clear();
  TotalSMCVariants = 0;
  TotalSMCVariantsAtomic.store(0, std::memory_order_release);
  ClearSMCVariantBloom();
  HasHotMutatedSMCRIPs.store(false, std::memory_order_release);
  ClearHotMutatedSMCBloom();
  return Links;
}

} // namespace FEXCore
