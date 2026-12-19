// SPDX-License-Identifier: MIT
#pragma once
#include "Interface/Context/Context.h"
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/WritePriorityMutex.h>

#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory_resource.h>
#include <FEXCore/fextl/robin_map.h>
#include <FEXCore/fextl/robin_set.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/fextl/memory_resource.h>

#include <algorithm>
#include <atomic>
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

  // Linked exits in address order: the exits of a block are the ones within its host code. Requires BlockLinksLock.
  struct LinkedExit {
    uint64_t Address;
    uint64_t Target;
    FEXCore::Context::BlockDelinkerFunc Delinker;
  };
  fextl::vector<LinkedExit> SortedExits() const {
    fextl::vector<LinkedExit> Exits;
    Exits.reserve(BlockLinks->size());
    for (const auto& [Tag, Delinker] : *BlockLinks) {
      Exits.push_back({reinterpret_cast<uint64_t>(Tag.HostLink), Tag.GuestDestination, Delinker});
    }
    std::ranges::sort(Exits, {}, &LinkedExit::Address);
    return Exits;
  }
  static auto ExitsWithin(const fextl::vector<LinkedExit>& Exits, uint64_t Begin, uint64_t Size) {
    return std::ranges::subrange(std::ranges::lower_bound(Exits, Begin, {}, &LinkedExit::Address),
                                 std::ranges::lower_bound(Exits, Begin + Size, {}, &LinkedExit::Address));
  }

  struct BlockEntry {
    uint64_t HostCode;
    fextl::vector<uint64_t> CodePages;
    // Start of the compiled block this entry is in, 0 if that block can't be reused.
    uint64_t BlockBegin {};
    // Set by the first L3 lookup that finds this entry, see MarkUsed.
    mutable uint8_t Used {};

    // A thread found this entry in L3: it runs code that a cache miss brought back, so it is likely to run again. Readers set it
    // concurrently.
    void MarkUsed() const {
      if (std::atomic_ref Flag(Used); !Flag.load(std::memory_order_relaxed)) {
        Flag.store(1, std::memory_order_relaxed);
      }
    }
  };

  // How a block got into this generation
  enum class BlockOrigin : uint8_t {
    // Compiled or loaded from the disk cache: it ran once, which says little about whether it will run again.
    New,
    // Copied from the previous generation on demand: it ran again after a code buffer turnover.
    Reused,
    // Copied from the previous generation by ContextImpl::CarrySurvivingBlocks, before anything asked for it.
    Carried,
  };

  // A compiled block: its host code [Begin, Begin + Size) and every guest entry point into it.
  struct BlockRecord {
    uint64_t Size;
    fextl::vector<uint64_t> Entries;
    BlockOrigin Origin {};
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
  // Set while the exits of the reuse blocks are still linked (see Retire): a copy would branch to a stale relative target.
  bool ReuseBlocksLinked {};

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

  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries, const LookupCacheWriteLockToken&,
                      BlockOrigin Origin = BlockOrigin::New) {
    Blocks.insert_or_assign(Begin, BlockRecord {Size, fextl::vector<uint64_t>(Entries.begin(), Entries.end()), Origin});
  }

  void AddBlockRecord(uint64_t Begin, uint64_t Size, fextl::vector<uint64_t>&& Entries, const LookupCacheWriteLockToken&,
                      BlockOrigin Origin = BlockOrigin::New) {
    Blocks.insert_or_assign(Begin, BlockRecord {Size, std::move(Entries), Origin});
  }

  // Removes the retired block containing the entry point Address from the reuse tables and returns it, if it is still valid.
  std::optional<ReusableBlock> TakeReusableBlock(uint64_t Address, const LookupCacheWriteLockToken&) {
    if (ReuseBlocksLinked) {
      return std::nullopt;
    }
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

  struct ReuseTables {
    fextl::robin_map<uint64_t, BlockEntry> BlockList;
    fextl::map<uint64_t, fextl::vector<uint64_t>> CodePages;
    fextl::robin_map<uint64_t, BlockRecord> Blocks;
  };

  // Like DropReusableBlocks, but hands the tables to the caller, which frees them without holding any lock
  ReuseTables TakeReuseTables(const LookupCacheWriteLockToken& lk) {
    ReuseTables Tables {std::move(ReuseBlockList), std::move(ReuseCodePages), std::move(ReuseBlocks)};
    DropReusableBlocks(lk);
    return Tables;
  }

  struct SurvivingBlocks {
    fextl::vector<ReusableBlock> Blocks;
    // The linked exits of these blocks, with the index of the block each is in and how to undo the link
    struct Link {
      FEXCore::Context::ExitFunctionLinkData* Record;
      size_t Block;
      FEXCore::Context::BlockDelinkerFunc Delinker;
    };
    fextl::vector<Link> Links;
  };

  // Finds the blocks of this generation that are likely to run again, up to MaxBytes of host code in total, in address order. Those
  // are the blocks that ran more than once (copied into this generation on demand after a code buffer turnover, or found by a lookup
  // here), and the blocks their exits are linked to, recursively: linked code never gets looked up. Blocks that ran only once are left
  // to be copied on demand. With the links frozen, the links found are all the links these blocks will have.
  SurvivingBlocks FindSurvivingBlocks(size_t MaxBytes, const LookupCacheReadLockToken&, const std::lock_guard<std::mutex>&) const {
    const auto Exits = SortedExits();

    // Block start -> size
    fextl::robin_map<uint64_t, uint64_t> Selected;
    fextl::vector<uint64_t> Pending;
    size_t Bytes = 0;
    const auto Select = [&](uint64_t Begin) {
      auto Record = Blocks.find(Begin);
      if (Record == Blocks.end()) {
        return;
      }
      const auto Size = FEXCore::AlignUp(Record->second.Size, 16);
      if (Bytes + Size <= MaxBytes && Selected.try_emplace(Begin, Record->second.Size).second) {
        Bytes += Size;
        Pending.push_back(Begin);
      }
    };
    for (const auto& [Begin, Record] : Blocks) {
      if (Record.Origin == BlockOrigin::Reused) {
        Select(Begin);
      }
    }
    for (const auto& [Entry, Block] : BlockList) {
      if (std::atomic_ref(Block.Used).load(std::memory_order_relaxed) && Block.BlockBegin) {
        Select(Block.BlockBegin);
      }
    }
    while (!Pending.empty()) {
      const auto From = Pending.back();
      Pending.pop_back();
      for (const auto& Exit : ExitsWithin(Exits, From, Selected.at(From))) {
        if (auto Target = BlockList.find(Exit.Target); Target != BlockList.end() && Target->second.BlockBegin) {
          Select(Target->second.BlockBegin);
        }
      }
    }

    // In address order, which keeps the copies in the order the code was compiled in
    fextl::vector<std::pair<uint64_t, uint64_t>> Ordered(Selected.begin(), Selected.end());
    std::ranges::sort(Ordered);
    SurvivingBlocks Survivors;
    Survivors.Blocks.reserve(Ordered.size());
    for (auto [Begin, Size] : Ordered) {
      ReusableBlock Block {Begin, Size, {}, {}};
      for (auto Entry : Blocks.find(Begin)->second.Entries) {
        auto It = BlockList.find(Entry);
        if (It != BlockList.end() && It->second.BlockBegin == Begin) {
          if (Block.Entries.empty()) {
            Block.CodePages = It->second.CodePages;
          }
          Block.Entries.emplace_back(Entry, It->second.HostCode);
        }
      }
      if (Block.Entries.empty()) {
        continue;
      }
      for (const auto& Exit : ExitsWithin(Exits, Begin, Size)) {
        Survivors.Links.push_back(
          {reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(Exit.Address), Survivors.Blocks.size(), Exit.Delinker});
      }
      Survivors.Blocks.emplace_back(std::move(Block));
    }
    return Survivors;
  }

  // Set once the blocks of this generation are about to be copied into the next one: no link is recorded after that, so that the
  // copies can be linked as the originals are (see ContextImpl::CarrySurvivingBlocks). Guarded by BlockLinksLock.
  bool LinksFrozen {};

  // Set from when this generation replaces another one until the blocks carried over from that one are in place: a thread that moves
  // here meanwhile doesn't find its working set yet (see LookupCache::MoveToGuestToHostMap).
  std::atomic<bool> CarryPending {};

  // Adds a block copied to NewBegin, see FindSurvivingBlocks. Entry points this generation already has keep their code.
  void AddCarriedBlock(const ReusableBlock& Block, uint64_t NewBegin, const LookupCacheWriteLockToken& lk) {
    fextl::vector<uint64_t> Entries;
    Entries.reserve(Block.Entries.size());
    for (auto [Entry, OldHost] : Block.Entries) {
      if (!BlockList.contains(Entry)) {
        Entries.push_back(Entry);
        AddBlockMapping(Entry, Block.CodePages, reinterpret_cast<void*>(NewBegin + (OldHost - Block.Begin)), lk, NewBegin);
      }
    }
    for (auto CodePage : Block.CodePages) {
      AddBlockExecutableRange(Entries, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, lk);
    }
    AddBlockRecord(NewBegin, Block.Size, std::move(Entries), lk, BlockOrigin::Carried);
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

  // A recorded block link: the exit and how to undo its link
  using RecordedLink = std::pair<FEXCore::Context::ExitFunctionLinkData*, FEXCore::Context::BlockDelinkerFunc>;

  // Drops every block mapping, code-page record and block link of this (superseded) generation, and returns the links. The caller
  // severs them, so that no block of this generation can reach another one without going through the dispatcher, and then calls
  // LinksSevered. Requires the CodeInvalidationMutex to be held exclusively, and the generation to be retired already: no link of
  // it is recorded anymore. KeepForReuse moves the generation's blocks to the reuse tables instead of dropping them; none of them
  // can be taken before LinksSevered.
  fextl::vector<RecordedLink> Retire(const LookupCacheWriteLockToken&, bool KeepForReuse);

  void LinksSevered(const LookupCacheWriteLockToken&) {
    ReuseBlocksLinked = false;
  }
};

class LookupCache {
public:
  struct LookupCacheEntry {
    uintptr_t HostCode;
    uintptr_t GuestCode;
  };

  static constexpr uint32_t L1_HASH_SHIFT = 4;

  // Mix bits [k+3:4] into [k-1:0] so 16-byte-aligned x86-64 function entrypoints
  // utilize all L1 slots instead of only every 16th slot, while remaining collision-free
  // within any naturally aligned 2^k-byte window and mask-independent for DynamicL1Cache.
  static constexpr uint64_t HashL1Index(uint64_t Address) {
    return Address ^ (Address >> L1_HASH_SHIFT);
  }

  // Keep the entries of an L1 table across a resize of the dynamic L1 cache.
  // GrowL1Table moves the entries of a table of Size entries that belong in the upper half of one twice as large there, where lookups
  // and InvalidateCache look for them under the new mask. The Size entries after the table must be empty.
  static void GrowL1Table(LookupCacheEntry* Entries, size_t Size);
  // ShrinkL1Table moves the entries of the upper half of a table of 2 * Size entries into the free slots of the lower half.
  static void ShrinkL1Table(LookupCacheEntry* Entries, size_t Size);

  LookupCache(FEXCore::Context::ContextImpl* CTX);
  ~LookupCache();

  // Swaps out the underlying GuestToHostMap and clears all associated caches.
  // This interface requires the previous CodeBuffer to be provided despite not using it. This ensures the shared write lock is still valid.
  void ChangeGuestToHostMapping([[maybe_unused]] CPU::CodeBuffer& Prev, GuestToHostMap& NewMap, const LookupCacheWriteLockToken& lk) {
    ClearThreadLocalCaches(lk);
    Shared = &NewMap;
  }

  uintptr_t FindBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t Address) {
    // Try L1, no lock needed
    auto& L1Entry = reinterpret_cast<LookupCacheEntry*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    if (L1Entry.GuestCode == Address) {
      return L1Entry.HostCode;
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
            L1Entry.GuestCode = Address;
            L1Entry.HostCode = BlockPointers[PageOffset].HostCode;
            HostPtr = L1Entry.HostCode;
          }
        }
      }

      if (!HostPtr) {
        // Try L3
        auto Entry = Shared->FindBlock(Address, lk);
        if (Entry) {
          Entry->MarkUsed();
          CacheBlockMapping(Address, *Entry, false, lk);
          HostPtr = Entry->HostCode;
        }
      }
    }

    if (HostPtr && DynamicL1Cache()) {
      UpdateDynamicL1Stats(Thread);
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
    // Try L1, no lock needed (rare here since NoBlock is entered after an L1 miss).
    auto& L1Entry = reinterpret_cast<LookupCacheEntry*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    if (L1Entry.GuestCode == Address && L1Entry.HostCode) [[unlikely]] {
      return L1Entry.HostCode;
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

      Entry.MarkUsed();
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

  void UpdateDynamicL1Stats(FEXCore::Core::InternalThreadState* Thread);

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

  void AddBlockRecord(uint64_t Begin, uint64_t Size, fextl::vector<uint64_t>&& Entries, const LookupCacheWriteLockToken& lk,
                      GuestToHostMap::BlockOrigin Origin = GuestToHostMap::BlockOrigin::New) {
    Shared->AddBlockRecord(Begin, Size, std::move(Entries), lk, Origin);
  }

  // Records a compiled block, so that it can be copied into the next generation instead of being compiled again
  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries) {
    auto lk = Shared->AcquireWriteLock();
    AddBlockRecord(Begin, Size, Entries, lk);
  }

  // Invalidates L1/L2 for a given guest block
  void InvalidateCache(uint64_t Address, const LookupCacheWriteLockToken&) {
    DropCacheEntry(Address);
  }

  // Moves this thread to NewMap, like ChangeGuestToHostMapping, but keeps the L1/L2 entries that NewMap has code for, pointed at
  // that code. After a code buffer turnover, most of a thread's working set is in the newest generation already (carried over by
  // RetireOldCodeBuffers); finding it again one cache miss at a time would cost a lock round trip per entry, with every other thread
  // doing the same. Requires CodeInvalidationMutex to be held, which keeps other threads away from this thread's caches.
  //
  // If NewMap is still waiting for those blocks, the entries it doesn't have yet stay listed, and the thread looks them up again once
  // the blocks are there (see RetargetCarriedCode).
  void MoveToGuestToHostMap(GuestToHostMap& NewMap) {
    Shared = &NewMap;
    RetargetPending = NewMap.CarryPending.load(std::memory_order_acquire);
    // Taken again every so often: a thread waiting to add a block holds up every other lookup until this lets go.
    std::optional<LookupCacheReadLockToken> lk;
    size_t SinceLock = 0;
    for (auto PageIt = CachedCodePages.begin(); PageIt != CachedCodePages.end();) {
      if (!lk || SinceLock >= 256) {
        lk.reset();
        lk.emplace(NewMap.AcquireReadLock());
        SinceLock = 0;
      }
      const auto Page = PageIt->first;
      auto& Entries = PageIt->second;
      SinceLock += Entries.size();
      // Most pages have nothing in NewMap, such as those of code that ran once
      const bool PageInNewMap = NewMap.HasCodePage(Page << 12, *lk);
      for (auto It = Entries.begin(); It != Entries.end();) {
        const auto Address = *It;
        auto Entry = PageInNewMap ? NewMap.FindBlock(Address, *lk) : nullptr;
        if (!Entry) {
          DropCacheEntry(Address);
          It = RetargetPending ? std::next(It) : Entries.erase(It);
          continue;
        }
        // This thread ran it, see FindBlock
        Entry->MarkUsed();
        // Listed on this page already. Its other pages, if any, may be listing it under other host code: list it there as well.
        for (const auto CodePage : Entry->CodePages) {
          if ((CodePage >> 12) != Page) {
            CachedCodePages[CodePage >> 12].insert(Address);
          }
        }
        CacheHostCode(Address, Entry->HostCode, false, *lk);
        ++It;
      }
      PageIt = Entries.empty() ? CachedCodePages.erase(PageIt) : std::next(PageIt);
    }
  }

  // Looks up the entries MoveToGuestToHostMap couldn't find, once the blocks carried into this thread's generation are in place.
  // Requires CodeInvalidationMutex to be held.
  void RetargetCarriedCode() {
    if (RetargetPending && !Shared->CarryPending.load(std::memory_order_acquire)) {
      MoveToGuestToHostMap(*Shared);
    }
  }

private:
  void DropCacheEntry(uint64_t Address) {
    // Do L1
    auto& L1Entry = reinterpret_cast<LookupCacheEntry*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    if (L1Entry.GuestCode == Address) {
      L1Entry.GuestCode = 0;
      // Leave L1Entry.HostCode as is, so that concurrent lookups won't read a null pointer
      // This is a soft guarantee for cross thread invalidation, as atomics are not used
      // and it hasn't been thoroughly tested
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

public:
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
  // The entries stay listed, for MoveToGuestToHostMap to get them back from the generation the thread moves to.
  void InvalidateAllCachedCode() {
    auto lk = Shared->AcquireWriteLock();
    for (auto& [Page, Entries] : CachedCodePages) {
      for (const auto& Entry : Entries) {
        InvalidateCache(Entry, lk);
      }
    }
  }

  void ClearCache(const LookupCacheWriteLockToken&);
  void ClearL2Cache(const LookupCacheBaseLockToken&);
  void ClearThreadLocalCaches(const LookupCacheWriteLockToken&);

  uintptr_t GetL1Pointer() const {
    return L1Pointer;
  }
  uintptr_t GetScaledL1PointerMask() const {
    return L1PointerMask << FEXCore::ilog2(sizeof(LookupCache::LookupCacheEntry));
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
    auto& L1Entry = reinterpret_cast<LookupCacheEntry*>(L1Pointer)[HashL1Index(GuestAddress) & L1PointerMask];
    L1Entry.GuestCode = GuestAddress;
    L1Entry.HostCode = HostCode;
  }

  void CacheBlockMapping(uint64_t Address, const GuestToHostMap::BlockEntry& Entry, bool L1Only, const LookupCacheBaseLockToken& lk) {
    for (const auto& CodePage : Entry.CodePages) {
      CachedCodePages[CodePage >> 12].insert(Address);
    }
    CacheHostCode(Address, Entry.HostCode, L1Only, lk);
  }

  // The L1/L2 part of CacheBlockMapping
  void CacheHostCode(uint64_t Address, uint64_t HostCode, bool L1Only, const LookupCacheBaseLockToken& lk) {
    // Do L1
    AddL1Entry(Address, HostCode);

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
          CacheHostCode(FullAddress, HostCode, false, lk);
          return;
        }
        Pointers[Address] = NewPageBacking;
        LocalPagePointer = NewPageBacking;
      }

      // Add the new pointer to the page block
      auto BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);

      // This silently replaces existing mappings
      BlockPointers[PageOffset].GuestCode = FullAddress;
      BlockPointers[PageOffset].HostCode = HostCode;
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
  // Some of CachedCodePages are only listed, to be looked up by RetargetCarriedCode
  bool RetargetPending {};

  uintptr_t PagePointer;
  uintptr_t PageMemory;
  uintptr_t L1Pointer;
  uintptr_t L1PointerMask;

  size_t TotalCacheSize;

  // Start with 8k entries in L1 to give 128KB of L1 cache to each thread.
  // Max out at 1 million entries to give each thread 16MB of L1 cache maximum.
  constexpr static size_t MIN_L1_ENTRIES = 8 * 1024;        // Must be a power of 2
  constexpr static size_t MAX_L1_ENTRIES = 1 * 1024 * 1024; // Must be a power of 2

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
