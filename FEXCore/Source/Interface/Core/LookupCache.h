// SPDX-License-Identifier: MIT
#pragma once
#include "Interface/Context/Context.h"
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/WritePriorityMutex.h>

#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory_resource.h>
#include <FEXCore/fextl/robin_map.h>
#include <FEXCore/fextl/robin_set.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/fextl/memory_resource.h>

#include <chrono>
#include <cstdint>
#include <span>
#include <stddef.h>
#include <utility>
#include <mutex>
#include <optional>

namespace FEXCore {
struct LookupCacheBaseLockToken {
protected:
  // Protected constructor - only derived classes can construct
  LookupCacheBaseLockToken() = default;
};

struct LookupCacheWriteLockToken : public LookupCacheBaseLockToken {
private:
  // Only constructible by GuestToHostMap
  friend struct GuestToHostMap;
  LookupCacheWriteLockToken(FEXCore::Utils::WritePriorityMutex::Mutex& Mutex)
    : Lock {Mutex} {}
  std::lock_guard<FEXCore::Utils::WritePriorityMutex::Mutex> Lock;
};

struct LookupCacheReadLockToken : public LookupCacheBaseLockToken {
private:
  // Only constructible by GuestToHostMap
  friend struct GuestToHostMap;
  LookupCacheReadLockToken(FEXCore::Utils::WritePriorityMutex::Mutex& Mutex)
    : Lock {Mutex} {}
  std::shared_lock<FEXCore::Utils::WritePriorityMutex::Mutex> Lock;
};

struct GuestToHostMap {
  // Isolate Lock on its own 128-byte cache line (Apple Silicon / ARM64) to avoid
  // false sharing with BlockLinks_mbr and lookup tables.
  alignas(128) FEXCore::Utils::WritePriorityMutex::Mutex Lock {};

  // Dedicated mutex for BlockLinks so ExitFunctionLink only needs a shared read lock
  // on Lock (never blocking concurrent L3 lookup readers).
  // Lock ordering: always acquire Lock before BlockLinksLock when both are held.
  alignas(128) std::mutex BlockLinksLock {};

  [[nodiscard]]
  LookupCacheWriteLockToken AcquireWriteLock() {
    return LookupCacheWriteLockToken {Lock};
  }

  [[nodiscard]]
  LookupCacheReadLockToken AcquireReadLock() {
    return LookupCacheReadLockToken {Lock};
  }

  struct BlockLinkTag {
    uint64_t GuestDestination;
    FEXCore::Context::ExitFunctionLinkData* HostLink;

    bool operator<(const BlockLinkTag& other) const {
      if (GuestDestination < other.GuestDestination) {
        return true;
      } else if (GuestDestination == other.GuestDestination) {
        return HostLink < other.HostLink;
      } else {
        return false;
      }
    }
  };

  // Use a monotonic buffer resource to allocate both the std::pmr::map and its members.
  // This allows us to quickly clear the block link map by clearing the monotonic allocator.
  // If we had allocated the block link map without the MBR, then clearing the map would require slowly
  // walking each block member and destructing objects.
  //
  // This makes `BlockLinks` look like a raw pointer that could memory leak, but since it is backed by the MBR, it won't.
  alignas(128) fextl::pmr::named_monotonic_page_buffer_resource BlockLinks_mbr;
  using BlockLinksMapType = std::pmr::map<BlockLinkTag, FEXCore::Context::BlockDelinkerFunc>;
  fextl::unique_ptr<std::pmr::polymorphic_allocator<std::byte>> BlockLinks_pma;
  BlockLinksMapType* BlockLinks;

  struct BlockEntry {
    uint64_t HostCode;
    fextl::vector<uint64_t> CodePages;
    // Start of the compiled block this entry is in, 0 if that block can't be reused.
    uint64_t BlockBegin {};
  };

  // A compiled block: its host code [Begin, Begin + Size) and every guest entry point into it.
  struct BlockRecord {
    uint64_t Size;
    fextl::vector<uint64_t> Entries;
  };

  fextl::robin_map<uint64_t, BlockEntry> BlockList;

  fextl::map<uint64_t, fextl::vector<uint64_t>> CodePages;

  // Keyed by the block's host start
  fextl::robin_map<uint64_t, BlockRecord> Blocks;

  // The blocks of a retired generation that can be copied into the current one instead of being compiled again
  // (see ContextImpl::ReuseRetiredBlock). Lookups never see them; invalidation removes them like live blocks.
  fextl::robin_map<uint64_t, BlockEntry> ReuseBlockList;
  fextl::map<uint64_t, fextl::vector<uint64_t>> ReuseCodePages;
  fextl::robin_map<uint64_t, BlockRecord> ReuseBlocks;

  struct ReusableBlock {
    uint64_t Begin;
    uint64_t Size;
    // Guest entry point and its host code in the retired generation
    fextl::vector<std::pair<uint64_t, uint64_t>> Entries;
    fextl::vector<uint64_t> CodePages;
  };

  GuestToHostMap();

  // Adds to Guest -> Host code mapping
  const BlockEntry& AddBlockMapping(uint64_t Address, std::span<const uint64_t> CodePages, void* HostCode, const LookupCacheWriteLockToken&,
                                    uint64_t BlockBegin = 0) {
    // This may replace an existing mapping
    // NOTE: Generally no previous entry should exist, however there is one exception:
    //       If the backend updates the active thread's CodeBuffer, the new associated LookupCache
    //       may already contain the block address. Since is comparatively rare, we'll just leak
    //       one of the two blocks in this case.
    return BlockList
      .insert_or_assign(Address, BlockEntry {(uintptr_t)HostCode, fextl::vector<uint64_t>(CodePages.begin(), CodePages.end()), BlockBegin})
      .first->second;
  }

  bool HasCodePage(uint64_t Address, const LookupCacheReadLockToken&) const {
    auto It = CodePages.find(Address >> 12);
    return It != CodePages.end() && !It->second.empty();
  }

  const BlockEntry* FindBlock(uint64_t Address, const LookupCacheReadLockToken&) {
    auto HostCode = BlockList.find(Address);
    if (HostCode == BlockList.end()) {
      return nullptr;
    }
    return &HostCode->second;
  }

  bool Erase(uint64_t Address, const LookupCacheWriteLockToken&) {
    // Sever any links to this block
    {
      std::lock_guard LinksLk(BlockLinksLock);
      auto lower = BlockLinks->lower_bound({Address, nullptr});
      auto upper = BlockLinks->upper_bound({Address, reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(UINTPTR_MAX)});
      for (auto it = lower; it != upper; it = BlockLinks->erase(it)) {
        it->second(it->first.HostLink);
      }
    }

    // Remove from BlockList
    return BlockList.erase(Address) != 0;
  }

  bool InvalidateRange(uint64_t Start, uint64_t Length) {
    auto lk = AcquireWriteLock();

    auto lower = CodePages.lower_bound(Start >> 12);
    auto upper = CodePages.upper_bound((Start + Length - 1) >> 12);
    const bool HadEntries = lower != upper;

    for (auto it = lower; it != upper; it++) {
      for (const auto& Entry : it->second) {
        Erase(Entry, lk);
      }
    }
    CodePages.erase(lower, upper);

    // Retired blocks of these pages must not be reused either.
    lower = ReuseCodePages.lower_bound(Start >> 12);
    upper = ReuseCodePages.upper_bound((Start + Length - 1) >> 12);
    for (auto it = lower; it != upper; it++) {
      for (const auto& Entry : it->second) {
        ReuseBlockList.erase(Entry);
      }
    }
    ReuseCodePages.erase(lower, upper);
    return HadEntries;
  }

  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries, const LookupCacheWriteLockToken&) {
    Blocks.insert_or_assign(Begin, BlockRecord {Size, fextl::vector<uint64_t>(Entries.begin(), Entries.end())});
  }

  void AddBlockRecord(uint64_t Begin, uint64_t Size, fextl::vector<uint64_t>&& Entries, const LookupCacheWriteLockToken&) {
    Blocks.insert_or_assign(Begin, BlockRecord {Size, std::move(Entries)});
  }

  // Removes the retired block containing the entry point Address from the reuse tables and returns it, if it is still valid.
  std::optional<ReusableBlock> TakeReusableBlock(uint64_t Address, const LookupCacheWriteLockToken&) {
    auto It = ReuseBlockList.find(Address);
    if (It == ReuseBlockList.end() || !It->second.BlockBegin) {
      return std::nullopt;
    }
    auto Record = ReuseBlocks.find(It->second.BlockBegin);
    if (Record == ReuseBlocks.end()) {
      return std::nullopt;
    }

    ReusableBlock Block {It->second.BlockBegin, Record->second.Size, {}, It->second.CodePages};
    // Invalidation removes every entry of a block at once, as each of its pages lists all of them.
    for (auto Entry : Record->second.Entries) {
      auto EntryIt = ReuseBlockList.find(Entry);
      if (EntryIt != ReuseBlockList.end() && EntryIt->second.BlockBegin == Block.Begin) {
        Block.Entries.emplace_back(Entry, EntryIt->second.HostCode);
        ReuseBlockList.erase(EntryIt);
      }
    }
    ReuseBlocks.erase(Record);
    return Block;
  }

  void DropReusableBlocks(const LookupCacheWriteLockToken&) {
    ReuseBlockList.clear();
    ReuseCodePages.clear();
    ReuseBlocks.clear();
  }

  void AddBlockLinkLocked(uint64_t GuestDestination, FEXCore::Context::ExitFunctionLinkData* HostLink,
                          const FEXCore::Context::BlockDelinkerFunc& delinker) {
    BlockLinks->insert({{GuestDestination, HostLink}, delinker});
  }

  void AddBlockLink(uint64_t GuestDestination, FEXCore::Context::ExitFunctionLinkData* HostLink,
                    const FEXCore::Context::BlockDelinkerFunc& delinker, const LookupCacheBaseLockToken&) {
    std::lock_guard LinksLk(BlockLinksLock);
    AddBlockLinkLocked(GuestDestination, HostLink, delinker);
  }

  bool AddBlockExecutableRange(const std::ranges::input_range auto& Addresses, uint64_t Start, uint64_t Length, const LookupCacheWriteLockToken&) {
    bool rv = false;

    for (auto CurrentPage = Start >> 12, EndPage = (Start + Length - 1) >> 12; CurrentPage <= EndPage; CurrentPage++) {
      auto& CodePage = CodePages[CurrentPage];
      rv |= CodePage.empty();
      CodePage.insert(CodePage.end(), Addresses.begin(), Addresses.end());
    }

    return rv;
  }

  void ClearCache(const LookupCacheWriteLockToken&);

  // Drops every block mapping, code-page record and block link of this (superseded) generation.
  // Every recorded link is severed first so that no block of this generation can reach another one
  // without going through the dispatcher. Requires the CodeInvalidationMutex to be held exclusively.
  // KeepForReuse moves the generation's blocks to the reuse tables instead of dropping them.
  void Retire(const LookupCacheWriteLockToken&, bool KeepForReuse);
};

class LookupCache {
public:
  struct LookupCacheEntry {
    uintptr_t HostCode;
    uintptr_t GuestCode;
  };

  static constexpr size_t L1_WAYS = 2;
  struct L1Set {
    LookupCacheEntry Ways[L1_WAYS];
  };
  static_assert(sizeof(L1Set) == L1_WAYS * sizeof(LookupCacheEntry));
  static_assert(sizeof(L1Set) == 32);

  static constexpr uint32_t L1_HASH_SHIFT = 4;

  // Mix bits [k+3:4] into [k-1:0] so 16-byte-aligned x86-64 function entrypoints
  // utilize all L1 sets instead of only every 16th set, while remaining collision-free
  // within any naturally aligned 2^k-byte window and mask-independent for DynamicL1Cache.
  static constexpr uint64_t HashL1Index(uint64_t Address) {
    return Address ^ (Address >> L1_HASH_SHIFT);
  }

  LookupCache(FEXCore::Context::ContextImpl* CTX);
  ~LookupCache();

  // Swaps out the underlying GuestToHostMap and clears all associated caches.
  // This interface requires the previous CodeBuffer to be provided despite not using it. This ensures the shared write lock is still valid.
  void ChangeGuestToHostMapping([[maybe_unused]] CPU::CodeBuffer& Prev, GuestToHostMap& NewMap, const LookupCacheWriteLockToken& lk) {
    ClearThreadLocalCaches(lk);
    Shared = &NewMap;
  }

  uintptr_t FindBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) {
    // Try 2-way L1, no lock needed
    auto& L1Bucket = reinterpret_cast<L1Set*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    if (L1Bucket.Ways[0].GuestCode == Address) {
      return L1Bucket.Ways[0].HostCode;
    }
    if (L1Bucket.Ways[1].GuestCode == Address) {
      return L1Bucket.Ways[1].HostCode;
    }

    // L2 and L3 need to be locked
    uintptr_t HostPtr {};
    {
      std::optional<FEXCore::SHMStats::AccumulationBlock<uint64_t>> LockTime(
        Thread->ThreadStats ? &Thread->ThreadStats->AccumulatedCacheReadLockTime : nullptr);
      auto lk = Shared->AcquireReadLock();
      LockTime.reset();

      if (!DisableL2Cache()) {
        // Try L2
        const auto PageIndex = (Address & (VirtualMemSize - 1)) >> 12;
        const auto PageOffset = Address & (0x0FFF);

        const auto Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
        auto LocalPagePointer = Pointers[PageIndex];

        // Do we a page pointer for this address?
        if (LocalPagePointer) {
          // Find there pointer for the address in the blocks
          auto BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);

          if (BlockPointers[PageOffset].GuestCode == Address) {
            HostPtr = BlockPointers[PageOffset].HostCode;
            AddL1Entry(Address, HostPtr);
          }
        }
      }

      if (!HostPtr) {
        // Try L3
        auto Entry = Shared->FindBlock(Address, lk);
        if (Entry) {
          CacheBlockMapping(Address, *Entry, false, lk);
          HostPtr = Entry->HostCode;
        }
      }
    }

    if (HostPtr && DynamicL1Cache()) {
      UpdateDynamicL1Stats(Thread, Address, HostPtr);
    }

    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedCacheMissCount, 1);

    return HostPtr;
  }

  // Fast, non-blocking, zero-allocation L1/L2/L3 lookup for NoFP/NoSIMD dispatcher paths.
  // Returns 0 whenever slow-path handling is required (lock contention, cache miss, first-time
  // CachedCodePages/L2-page allocation, or DynamicL1Cache 1-second resize tick).
  // Marked always_inline + flatten so template helpers (e.g. BlockList.find) cannot resolve
  // via COMDAT/LTO to a +fp,+neon instantiation from another translation unit.
#if defined(__clang__) || defined(__GNUC__)
  __attribute__((always_inline, flatten))
#endif
  uintptr_t TryFindBlockNoFP(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, bool* OutWakeSharedLock = nullptr) {
    // Try 2-way L1, no lock needed (rare here since NoBlock is entered after an L1 miss).
    auto& L1Bucket = reinterpret_cast<L1Set*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    if (L1Bucket.Ways[0].GuestCode == Address && L1Bucket.Ways[0].HostCode) [[unlikely]] {
      return L1Bucket.Ways[0].HostCode;
    }
    if (L1Bucket.Ways[1].GuestCode == Address && L1Bucket.Ways[1].HostCode) [[unlikely]] {
      return L1Bucket.Ways[1].HostCode;
    }

    if (!Shared->Lock.TryLockSharedNoFP()) [[unlikely]] {
      return 0;
    }

#define FEX_UNLOCK_SHARED_NOFP()                                        do {                                                                    if (OutWakeSharedLock) {                                                *OutWakeSharedLock = Shared->Lock.UnlockSharedNoFPNeedsWake();      } else {                                                                Shared->Lock.UnlockSharedNoFP();                                    }                                                                   } while (0)

    uintptr_t HostPtr {};
    bool FromL3 = false;
    const bool L2Enabled = !DisableL2Cache();
    LookupCacheEntry* L2Slot = nullptr;
    if (L2Enabled) [[unlikely]] {
      const auto PageIndex = (Address & (VirtualMemSize - 1)) >> 12;
      const auto PageOffset = Address & 0x0FFFU;
      const auto Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      const auto LocalPagePointer = Pointers[PageIndex];
      if (LocalPagePointer) {
        auto* BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);
        L2Slot = &BlockPointers[PageOffset];
        if (L2Slot->GuestCode == Address) {
          HostPtr = L2Slot->HostCode;
        }
      }
    }

    if (!HostPtr) [[likely]] {
      // Try L3 (shared GuestToHostMap::BlockList)
      auto It = Shared->BlockList.find(Address);
      if (It == Shared->BlockList.end()) {
        FEX_UNLOCK_SHARED_NOFP();
        return 0;
      }

      const auto& Entry = It->second;
      // Require an existing L2 page backing when L2 is enabled; otherwise fall back once
      // so CacheBlockMapping can allocate or clear L2 cleanly.
      if (!Entry.HostCode || (L2Enabled && !L2Slot)) {
        FEX_UNLOCK_SHARED_NOFP();
        return 0;
      }

      // Require every guest code page of this block to already be tracked in this thread's
      // CachedCodePages so this path performs zero heap allocations. First-time blocks fall
      // back once to CompileBlock -> FindBlock -> CacheBlockMapping.
      for (const auto CodePage : Entry.CodePages) {
        auto PageIt = CachedCodePages.find(CodePage >> 12);
        if (PageIt == CachedCodePages.end() || !PageIt->second.contains(Address)) {
          FEX_UNLOCK_SHARED_NOFP();
          return 0;
        }
      }

      HostPtr = Entry.HostCode;
      FromL3 = true;
    }

    // Check the 1-second DynamicL1Cache resize tick BEFORE mutating L1/L2/L2L3CacheHits so
    // the full FP heuristic and VirtualDontNeed resize run once per second via CompileBlock.
    const bool TrackDynamicL1 = DynamicL1Cache();
    uint64_t NextHits = 0;
    if (TrackDynamicL1) {
      NextHits = L2L3CacheHits + 1;
      if ((NextHits & (SAMPLE_CHECK_STRIDE - 1)) == 0) {
#ifdef ARCHITECTURE_arm64
        const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
        if (Freq != 0 && (ReadSampleCounter() - LastPeriodTicks) >= (Freq * SamplePeriodSeconds)) {
          FEX_UNLOCK_SHARED_NOFP();
          return 0;
        }
#else
        FEX_UNLOCK_SHARED_NOFP();
        return 0;
#endif
      }
    }

    if (FromL3 && L2Slot) {
      L2Slot->GuestCode = Address;
      L2Slot->HostCode = HostPtr;
    }

    AddL1Entry(Address, HostPtr);
    if (TrackDynamicL1) {
      L2L3CacheHits = NextHits;
    }
    FEX_UNLOCK_SHARED_NOFP();
#undef FEX_UNLOCK_SHARED_NOFP

    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedCacheMissCount, 1);
    return HostPtr;
  }

  void UpdateDynamicL1Stats(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestAddress, uint64_t HostCode);

  GuestToHostMap* Shared = nullptr;

  // Whether a block was compiled from the guest page containing Address
  bool HasCodePage(uint64_t Address) {
    auto lk = Shared->AcquireReadLock();
    return Shared->HasCodePage(Address, lk);
  }

  // Acquires GuestToHostMap::Lock exclusively while recording lock-wait telemetry.
  [[nodiscard]]
  LookupCacheWriteLockToken AcquireWriteLock(FEXCore::Core::InternalThreadState* Thread) {
    std::optional<FEXCore::SHMStats::AccumulationBlock<uint64_t>> LockTime(
      Thread->ThreadStats ? &Thread->ThreadStats->AccumulatedCacheWriteLockTime : nullptr);
    return Shared->AcquireWriteLock();
  }

  // Appends a list of Block {Address} to CodePages [Start, Start + Length) with the write lock held.
  // Returns true if new pages are marked as containing code.
  bool AddBlockExecutableRange(auto& Addresses, uint64_t Start, uint64_t Length, const LookupCacheWriteLockToken& lk) {
    return Shared->AddBlockExecutableRange(Addresses, Start, Length, lk);
  }

  // Appends a list of Block {Address} to CodePages [Start, Start + Length)
  // Returns true if new pages are marked as containing code
  bool AddBlockExecutableRange(FEXCore::Core::InternalThreadState* Thread, auto& Addresses, uint64_t Start, uint64_t Length) {
    auto lk = AcquireWriteLock(Thread);
    return AddBlockExecutableRange(Addresses, Start, Length, lk);
  }

  // Adds to Guest -> Host code mapping with the write lock held.
  void AddBlockMapping(uint64_t Address, std::span<const uint64_t> CodePages, void* HostCode, const LookupCacheWriteLockToken& lk,
                       uint64_t BlockBegin = 0) {
    const auto& Entry = Shared->AddBlockMapping(Address, CodePages, HostCode, lk, BlockBegin);

    // There is no need to update L1 or L2, they will get updated on first lookup
    // However, adding to L1 here increases performance
    CacheBlockMapping(Address, Entry, true, lk);
  }

  // Adds to Guest -> Host code mapping
  void AddBlockMapping(FEXCore::Core::InternalThreadState* Thread, uint64_t Address, std::span<const uint64_t> CodePages, void* HostCode,
                       uint64_t BlockBegin = 0) {
    auto lk = AcquireWriteLock(Thread);
    AddBlockMapping(Address, CodePages, HostCode, lk, BlockBegin);
  }

  // Records a compiled block with the write lock held.
  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries, const LookupCacheWriteLockToken& lk) {
    Shared->AddBlockRecord(Begin, Size, Entries, lk);
  }

  void AddBlockRecord(uint64_t Begin, uint64_t Size, fextl::vector<uint64_t>&& Entries, const LookupCacheWriteLockToken& lk) {
    Shared->AddBlockRecord(Begin, Size, std::move(Entries), lk);
  }

  // Records a compiled block, so that it can be copied into the next generation instead of being compiled again
  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries) {
    auto lk = Shared->AcquireWriteLock();
    AddBlockRecord(Begin, Size, Entries, lk);
  }

  // Invalidates L1/L2 for a given guest block
  void InvalidateCache(uint64_t Address, const LookupCacheWriteLockToken& lk) {
    // Do 2-way L1
    auto& L1Bucket = reinterpret_cast<L1Set*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    for (auto& Way : L1Bucket.Ways) {
      if (Way.GuestCode == Address) {
        Way.GuestCode = 0;
        // Leave Way.HostCode as is, so that concurrent lookups won't read a null pointer
        // This is a soft guarantee for cross thread invalidation, as atomics are not used
        // and it hasn't been thoroughly tested
      }
    }

    if (!DisableL2Cache()) {
      // Do full map
      Address = Address & (VirtualMemSize - 1);
      uint64_t PageOffset = Address & (0x0FFF);
      Address >>= 12;

      uintptr_t* Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      uint64_t LocalPagePointer = Pointers[Address];
      if (!LocalPagePointer) {
        // Page for this code didn't even exist, nothing to do
        return;
      }

      // Page exists, just set the offset to zero
      auto BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);
      BlockPointers[PageOffset].GuestCode = 0;
      BlockPointers[PageOffset].HostCode = 0;
    }
  }

  // Invalidates all L1/L2 entries for all guest block that intersect the given range
  bool InvalidateCacheRange(uint64_t Start, uint64_t Length) {
    auto lk = Shared->AcquireWriteLock();

    auto lower = CachedCodePages.lower_bound(Start >> 12);
    auto upper = CachedCodePages.upper_bound((Start + Length - 1) >> 12);

    for (auto it = lower; it != upper; it++) {
      for (const auto& Entry : it->second) {
        InvalidateCache(Entry, lk);
      }
    }
    bool ret = upper != lower;
    CachedCodePages.erase(lower, upper);
    return ret;
  }

  void AddBlockLink(uint64_t GuestDestination, FEXCore::Context::ExitFunctionLinkData* HostLink,
                    const FEXCore::Context::BlockDelinkerFunc& delinker, const LookupCacheBaseLockToken& lk) {
    Shared->AddBlockLink(GuestDestination, HostLink, delinker, lk);
  }

  // Invalidates every L1/L2 entry this thread has ever fetched, entry by entry.
  // Safe to call from another thread (cross-thread invalidation rules of ::InvalidateCache apply):
  // the owning thread may be executing JIT code concurrently and only ever observes a cleared guest
  // address, never a dangling host pointer. Requires the CodeInvalidationMutex to be held exclusively.
  void InvalidateAllCachedCode() {
    auto lk = Shared->AcquireWriteLock();
    for (auto& [Page, Entries] : CachedCodePages) {
      for (const auto& Entry : Entries) {
        InvalidateCache(Entry, lk);
      }
    }
    CachedCodePages.clear();
  }

  void ClearCache(const LookupCacheWriteLockToken&);
  void ClearL2Cache(const LookupCacheBaseLockToken&);
  void ClearThreadLocalCaches(const LookupCacheWriteLockToken&);

  uintptr_t GetL1Pointer() const {
    return L1Pointer;
  }
  uintptr_t GetScaledL1PointerMask() const {
    return L1PointerMask << FEXCore::ilog2(sizeof(LookupCache::L1Set));
  }
  uintptr_t GetPagePointer() const {
    return PagePointer;
  }
  uintptr_t GetVirtualMemorySize() const {
    return VirtualMemSize;
  }

  // This needs to be taken before reads or writes to L2, L3, CodePages,
  // and before writes to L1. Concurrent access from a thread that this LookupCache doesn't belong to
  // may only happen during cross thread invalidation (::Erase).
  // All other operations must be done from the owning thread.
  // Some care is taken so that L1 lookups can be done without locks, and even tearing is unlikely to lead to a crash.
  // This approach has not been fully vetted yet.
  // Also note that L1 lookups might be inlined in the JIT Dispatcher and/or block ends.
  auto AcquireWriteLock() {
    return Shared->AcquireWriteLock();
  }

private:
  void AddL1Entry(uint64_t GuestAddress, uint64_t HostCode) {
    auto& L1Bucket = reinterpret_cast<L1Set*>(L1Pointer)[HashL1Index(GuestAddress) & L1PointerMask];
    if (L1Bucket.Ways[0].GuestCode == GuestAddress) {
      L1Bucket.Ways[0].HostCode = HostCode;
      return;
    }
    if (L1Bucket.Ways[0].GuestCode != 0) {
      // Demote previous MRU entry to Way 1 (whether replacing Way 1 or promoting a Way 1 hit).
      L1Bucket.Ways[1] = L1Bucket.Ways[0];
    } else if (L1Bucket.Ways[1].GuestCode == GuestAddress) {
      // Avoid duplicate entries if Way 0 was previously invalidated.
      L1Bucket.Ways[1].GuestCode = 0;
    }
    L1Bucket.Ways[0].HostCode = HostCode;
    L1Bucket.Ways[0].GuestCode = GuestAddress;
  }

  void CacheBlockMapping(uint64_t Address, const GuestToHostMap::BlockEntry& Entry, bool L1Only, const LookupCacheBaseLockToken& lk) {
    for (const auto& CodePage : Entry.CodePages) {
      CachedCodePages[CodePage >> 12].insert(Address);
    }

    // Do L1
    AddL1Entry(Address, Entry.HostCode);

    if (!DisableL2Cache() && !L1Only) {
      // Do ful map
      auto FullAddress = Address;
      Address = Address & (VirtualMemSize - 1);

      uint64_t PageOffset = Address & (0x0FFF);
      Address >>= 12;

      uintptr_t* Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      uint64_t LocalPagePointer = Pointers[Address];
      if (!LocalPagePointer) {
        // We don't have a page pointer for this address
        // Allocate one now if we can
        uintptr_t NewPageBacking = AllocateBackingForPage();
        if (!NewPageBacking) {
          // Couldn't allocate, clear L2 and retry
          ClearL2Cache(lk);
          CacheBlockMapping(FullAddress, Entry, false, lk);
          return;
        }
        Pointers[Address] = NewPageBacking;
        LocalPagePointer = NewPageBacking;
      }

      // Add the new pointer to the page block
      auto BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);

      // This silently replaces existing mappings
      BlockPointers[PageOffset].GuestCode = FullAddress;
      BlockPointers[PageOffset].HostCode = Entry.HostCode;
    }
  }

  uintptr_t AllocateBackingForPage() {
    uintptr_t NewBase = AllocateOffset;
    uintptr_t NewEnd = AllocateOffset + SIZE_PER_PAGE;

    if (NewEnd >= CODE_SIZE) {
      // We ran out of block backing space. Need to clear the block cache and tell the JIT cores to clear their caches as well
      // Tell whatever is calling this that it needs to do it.
      return 0;
    }

    AllocateOffset = NewEnd;
    return PageMemory + NewBase;
  }

  // Maps from a page index to all blocks in the page that have at some point been fetched into L1/L2
  fextl::map<uint64_t, fextl::robin_set<uint64_t>> CachedCodePages;

  uintptr_t PagePointer;
  uintptr_t PageMemory;
  uintptr_t L1Pointer;
  uintptr_t L1PointerMask;

  size_t TotalCacheSize;

  // Start with 8k entries (4k 2-way sets) in L1 to give 128KB of L1 cache to each thread.
  // Max out at 1 million entries (512k 2-way sets) to give each thread 16MB of L1 cache maximum.
  constexpr static size_t MIN_L1_ENTRIES = 8 * 1024;        // Must be a power of 2
  constexpr static size_t MAX_L1_ENTRIES = 1 * 1024 * 1024; // Must be a power of 2
  constexpr static size_t MIN_L1_SETS = MIN_L1_ENTRIES / L1_WAYS;
  constexpr static size_t MAX_L1_SETS = MAX_L1_ENTRIES / L1_WAYS;

  constexpr static size_t CODE_SIZE = 128 * 1024 * 1024;
  constexpr static size_t SIZE_PER_PAGE = FEXCore::Utils::FEX_PAGE_SIZE * sizeof(LookupCacheEntry);
  constexpr static size_t MAX_L1_SIZE = MAX_L1_ENTRIES * sizeof(LookupCacheEntry);

  size_t AllocateOffset {};

  FEXCore::Context::ContextImpl* ctx;
  uint64_t VirtualMemSize {};

  size_t CurrentL1Entries = MIN_L1_ENTRIES;
  uint64_t L2L3CacheHits {};
  constexpr static uint64_t SAMPLE_CHECK_STRIDE = 32; // Must be a power of 2
  static_assert((SAMPLE_CHECK_STRIDE & (SAMPLE_CHECK_STRIDE - 1)) == 0, "SAMPLE_CHECK_STRIDE must be a power of 2");
#ifdef ARCHITECTURE_arm64
  static inline uint64_t ReadSampleCounter() {
    uint64_t Result {};
    // An unsynchronized CNTVCT_EL0 read avoids an ISB pipeline flush; a few cycles of
    // reordering jitter is negligible over a 1-second sampling window.
    __asm volatile("mrs %[Res], CNTVCT_EL0;" : [Res] "=r"(Result));
    return Result;
  }

  uint64_t LastPeriodTicks {};
  constexpr static uint64_t SamplePeriodSeconds {1};
#else
  std::chrono::steady_clock::time_point LastPeriod {};
  constexpr static std::chrono::seconds SamplePeriod {1};
#endif
  FEX_CONFIG_OPT(DynamicL1CacheIncreaseCountHeuristic, DYNAMICL1CACHEINCREASECOUNTHEURISTIC);
  FEX_CONFIG_OPT(DynamicL1CacheDecreaseCountHeuristic, DYNAMICL1CACHEDECREASECOUNTHEURISTIC);

  FEX_CONFIG_OPT(DynamicL1Cache, DYNAMICL1CACHE);
  FEX_CONFIG_OPT(DisableL2Cache, DISABLEL2CACHE);
};
} // namespace FEXCore
