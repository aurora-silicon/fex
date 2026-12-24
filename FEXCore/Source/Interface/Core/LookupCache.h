// SPDX-License-Identifier: MIT
#pragma once
#include "Interface/Context/Context.h"
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/WritePriorityMutex.h>

#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/memory_resource.h>
#include <FEXCore/fextl/robin_map.h>
#include <FEXCore/fextl/robin_set.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/fextl/memory_resource.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <limits>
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

  private:
    // The common one-page mapping needs no page allocation under the map lock.
    struct FreePages {
      void operator()(uint64_t* Pages) const {
        FEXCore::Allocator::aligned_free(Pages);
      }
    };
    uint64_t InlinePage {};
    fextl::unique_ptr<uint64_t[], FreePages> OtherPages;
    size_t PageCount {};

  public:
    // Start of the compiled block this entry is in, 0 if that block can't be reused.
    uint64_t BlockBegin {};
    // Set by the first L3 lookup that finds this entry, see MarkUsed.
    mutable uint8_t Used {};
    // The code counts how often it is entered, see Frontend::Decoder::UnitKind. No exit gets linked to it, as it is soon replaced or
    // never entered again, and it is never reused, so BlockBegin is 0.
    bool Counted {};

    BlockEntry(uint64_t Host, std::span<const uint64_t> Pages, uint64_t Begin, bool Counted = false)
      : HostCode {Host}
      , PageCount {Pages.size()}
      , BlockBegin {Begin}
      , Counted {Counted} {
      if (PageCount == 1) {
        InlinePage = Pages.front();
      } else if (PageCount > 1) {
        OtherPages.reset(static_cast<uint64_t*>(FEXCore::Allocator::aligned_alloc(alignof(uint64_t), Pages.size_bytes())));
        std::copy(Pages.begin(), Pages.end(), OtherPages.get());
      }
    }

    // Build the view on demand. Inserting or erasing another mapping can move the inline value.
    std::span<const uint64_t> CodePages() const {
      return {PageCount <= 1 ? &InlinePage : OtherPages.get(), PageCount};
    }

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

  // Snapshot of one ValidateCode check emitted for an inline-SMC unit.
  using ValidateSpan = FEXCore::Context::ContextImpl::ValidateSpan;

  // A previously compiled host variant of a self-modifying inline-SMC unit retained in the
  // current CodeBuffer generation. When guest bytes cycle back to a previously compiled state,
  // the variant is reactivated without recompiling, leaking CodeBuffer bytes, or taking exclusive
  // CodeInvalidationMutex.
  struct SMCVariant {
    uint64_t UnitEntryRIP {};
    uint64_t BlockBegin {};
    uint64_t Size {};
    fextl::vector<std::pair<uint64_t, uint64_t>> Entries;
    fextl::vector<uint64_t> CodePages;
    fextl::vector<ValidateSpan> ValidateSpans;
    bool HasLiveSMCCandidate {};
  };

  static constexpr size_t MAX_SMC_VARIANTS_PER_RIP = 8;
  static constexpr size_t MAX_TOTAL_SMC_VARIANTS = 65536;
  static constexpr size_t MAX_SMC_VARIANT_SPANS = 8;
  static constexpr size_t MAX_SMC_VARIANT_ENTRIES = 4;
  static constexpr uint16_t HOT_MUTATED_SMC_THRESHOLD = 2;
  static constexpr size_t SMC_VARIANT_BLOOM_WORDS = 32; // 2048 bits
  static constexpr size_t HOT_MUTATED_BLOOM_WORDS = 16; // 1024 bits

  // A compiled block: its host code [Begin, Begin + Size) and every guest entry point into it.
  struct BlockRecord {
    uint64_t Size;
    fextl::vector<uint64_t> Entries;
    BlockOrigin Origin {};
    uint64_t UnitEntryRIP {};
    fextl::vector<ValidateSpan> ValidateSpans;
    bool HasLiveSMCCandidate {};
  };

  fextl::robin_map<uint64_t, BlockEntry> BlockList;

  fextl::map<uint64_t, fextl::vector<uint64_t>> CodePages;

  // Previously-compiled host variants for mutated inline-SMC units, keyed by UnitEntryRIP.
  fextl::robin_map<uint64_t, fextl::vector<SMCVariant>> SMCVariants;
  // Page index (Page >> 12) -> UnitEntryRIPs with parked variants referencing that page,
  // so InvalidateRange purges every variant touching a modified/unmapped page in O(1) per insert.
  fextl::map<uint64_t, fextl::robin_set<uint64_t>> SMCVariantCodePages;
  size_t TotalSMCVariants {};

  // Lock-free atomic pre-filters avoiding GuestToHostMap::Lock acquisitions on non-SMC RIPs.
  std::atomic<uint32_t> TotalSMCVariantsAtomic {0};
  alignas(64) std::array<std::atomic<uint64_t>, SMC_VARIANT_BLOOM_WORDS> SMCVariantBloom {};

  // Per-EntryRIP inline-SMC mutation count within this CodeBuffer generation.
  fextl::robin_map<uint64_t, uint16_t> SMCMutationCounts;
  std::atomic<bool> HasHotMutatedSMCRIPs {false};
  alignas(64) std::array<std::atomic<uint64_t>, HOT_MUTATED_BLOOM_WORDS> HotMutatedSMCBloom {};

  static constexpr uint64_t MixRIPHash(uint64_t RIP) {
    return (RIP ^ (RIP >> 16)) * 0x9E3779B97F4A7C15ULL;
  }

  void MarkSMCVariantBloom(uint64_t RIP) {
    const uint64_t H = MixRIPHash(RIP);
    constexpr uint64_t Mask = SMC_VARIANT_BLOOM_WORDS * 64 - 1;
    const uint64_t B1 = (H >> 53) & Mask;
    const uint64_t B2 = (H >> 42) & Mask;
    SMCVariantBloom[B1 >> 6].fetch_or(1ULL << (B1 & 63), std::memory_order_release);
    SMCVariantBloom[B2 >> 6].fetch_or(1ULL << (B2 & 63), std::memory_order_release);
  }

  void ClearSMCVariantBloom() {
    for (auto& W : SMCVariantBloom) {
      W.store(0, std::memory_order_relaxed);
    }
  }

  bool MayHaveSMCVariant(uint64_t RIP) const {
    if (TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 0) {
      return false;
    }
    const uint64_t H = MixRIPHash(RIP);
    constexpr uint64_t Mask = SMC_VARIANT_BLOOM_WORDS * 64 - 1;
    const uint64_t B1 = (H >> 53) & Mask;
    const uint64_t B2 = (H >> 42) & Mask;
    return ((SMCVariantBloom[B1 >> 6].load(std::memory_order_acquire) >> (B1 & 63)) & 1ULL) != 0 &&
           ((SMCVariantBloom[B2 >> 6].load(std::memory_order_acquire) >> (B2 & 63)) & 1ULL) != 0;
  }

  void MarkHotMutatedSMCBloom(uint64_t RIP) {
    const uint64_t H = MixRIPHash(RIP);
    constexpr uint64_t Mask = HOT_MUTATED_BLOOM_WORDS * 64 - 1;
    const uint64_t B1 = (H >> 54) & Mask;
    const uint64_t B2 = (H >> 44) & Mask;
    HotMutatedSMCBloom[B1 >> 6].fetch_or(1ULL << (B1 & 63), std::memory_order_release);
    HotMutatedSMCBloom[B2 >> 6].fetch_or(1ULL << (B2 & 63), std::memory_order_release);
  }

  void ClearHotMutatedSMCBloom() {
    for (auto& W : HotMutatedSMCBloom) {
      W.store(0, std::memory_order_relaxed);
    }
  }

  bool MayBeHotMutatedSMCRIP(uint64_t RIP) const {
    if (!HasHotMutatedSMCRIPs.load(std::memory_order_acquire)) {
      return false;
    }
    const uint64_t H = MixRIPHash(RIP);
    constexpr uint64_t Mask = HOT_MUTATED_BLOOM_WORDS * 64 - 1;
    const uint64_t B1 = (H >> 54) & Mask;
    const uint64_t B2 = (H >> 44) & Mask;
    return ((HotMutatedSMCBloom[B1 >> 6].load(std::memory_order_acquire) >> (B1 & 63)) & 1ULL) != 0 &&
           ((HotMutatedSMCBloom[B2 >> 6].load(std::memory_order_acquire) >> (B2 & 63)) & 1ULL) != 0;
  }

  static bool MatchesLiveGuestBytes(uint64_t UnitEntryRIP, std::span<const ValidateSpan> Spans, bool Is64BitMode);
  static void FlushDeferredICache(std::span<void* const> Addrs);

  bool IsHotMutatedSMCRIP(uint64_t EntryRIP) {
    if (!MayBeHotMutatedSMCRIP(EntryRIP)) {
      return false;
    }
    auto lk = AcquireReadLock();
    auto It = SMCMutationCounts.find(EntryRIP);
    return It != SMCMutationCounts.end() && It->second >= HOT_MUTATED_SMC_THRESHOLD;
  }

  void RecordSMCMutationLocked(uint64_t EntryRIP, const LookupCacheWriteLockToken&);
  void ParkSMCVariantLocked(uint64_t BlockBegin, BlockRecord& Record,
                            fextl::vector<std::pair<uint64_t, uint64_t>>&& LiveEntries,
                            fextl::vector<uint64_t>&& FullPages, const LookupCacheWriteLockToken&);
  void EraseSMCVariantsForPagesLocked(uint64_t StartPage, uint64_t EndPage, const LookupCacheWriteLockToken&);
  bool TryActivateSpecificSMCVariantLocked(uint64_t EntryRIP, uint64_t RequiredRIP, uint64_t MatchedBlockBegin,
                                           const LookupCacheWriteLockToken&, fextl::vector<std::pair<uint64_t, uint64_t>>& OutEntries,
                                           fextl::vector<uint64_t>& OutPages, fextl::vector<void*>* DeferredICacheFlushes = nullptr);
  bool TryActivateSMCVariantLocked(uint64_t EntryRIP, uint64_t RequiredRIP, uint64_t ExcludeBlockBegin, bool Is64BitMode,
                                   const LookupCacheWriteLockToken&, fextl::vector<std::pair<uint64_t, uint64_t>>& OutEntries,
                                   fextl::vector<uint64_t>& OutPages, fextl::vector<void*>* DeferredICacheFlushes = nullptr);

  // Where the function starts that a block belongs to, for blocks that a counted unit goes on to. Only a hint: if the code has changed
  // meanwhile, then the second step translates more than it needs to.
  fextl::robin_map<uint64_t, uint64_t> FunctionStarts;

  uint64_t FunctionStartOf(uint64_t Address) const {
    const auto It = FunctionStarts.find(Address);
    return It == FunctionStarts.end() ? Address : It->second;
  }

  // Keyed by the block's host start
  fextl::robin_map<uint64_t, BlockRecord> Blocks;

  // The blocks of a retired generation that can be copied into the current one instead of being compiled again
  // (see ContextImpl::ReuseRetiredBlock). Lookups never see them; invalidation removes them like live blocks.
  fextl::robin_map<uint64_t, BlockEntry> ReuseBlockList;
  fextl::map<uint64_t, fextl::vector<uint64_t>> ReuseCodePages;
  fextl::robin_map<uint64_t, BlockRecord> ReuseBlocks;
  // Set while the exits of the reuse blocks are still linked (see Retire): a copy would branch to a stale relative target.
  bool ReuseBlocksLinked {};

  // The pages of all code that this generation had when it was retired, plus all pages of multi-page units dropped via InvalidateBlock,
  // in ascending order. A thread can still be in that code or hold a return address into an unchecked page on its call-return stack, and
  // nothing else here knows it any more.
  fextl::vector<uint64_t> RetiredCodePages;

  struct ReusableBlock {
    uint64_t Begin;
    uint64_t Size;
    // Guest entry point and its host code in the retired generation
    fextl::vector<std::pair<uint64_t, uint64_t>> Entries;
    fextl::vector<uint64_t> CodePages;
    uint64_t UnitEntryRIP {};
    fextl::vector<ValidateSpan> ValidateSpans;
    bool HasLiveSMCCandidate {};
  };

  GuestToHostMap();

  // Adds to Guest -> Host code mapping
  const BlockEntry& AddBlockMapping(uint64_t Address, std::span<const uint64_t> CodePages, void* HostCode, const LookupCacheWriteLockToken&,
                                    uint64_t BlockBegin = 0, bool Counted = false) {
    // This may replace an existing mapping
    // NOTE: Code that counts how often it is entered gets replaced by the code that is made when the count is used up.
    //       Otherwise no previous entry should exist generally, however there is one exception:
    //       If the backend updates the active thread's CodeBuffer, the new associated LookupCache
    //       may already contain the block address. Since is comparatively rare, we'll just leak
    //       one of the two blocks in this case.
    if (Counted) {
      // Another thread may have been faster, with the second step of a unit that has this address as one of its entries.
      return BlockList.try_emplace(Address, (uintptr_t)HostCode, CodePages, BlockBegin, Counted).first->second;
    }
    return BlockList.insert_or_assign(Address, BlockEntry {(uintptr_t)HostCode, CodePages, BlockBegin}).first->second;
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

  bool Erase(uint64_t Address, const LookupCacheWriteLockToken&, bool UpdateCarriedStorage = true,
             fextl::vector<void*>* DeferredICacheFlushes = nullptr) {
    // Sever any links to this block
    {
      std::lock_guard LinksLk(BlockLinksLock);
      if (!BlockLinks->empty()) {
        const bool FlushNow = DeferredICacheFlushes == nullptr;
        for (auto it = BlockLinks->lower_bound({Address, nullptr});
             it != BlockLinks->end() && it->first.GuestDestination == Address;
             it = BlockLinks->erase(it)) {
          if (void* Patched = it->second(it->first.HostLink, FlushNow); !FlushNow && Patched) {
            DeferredICacheFlushes->push_back(Patched);
          }
        }
      }
    }

    // Remove from CarriedSnapshot if present (only under exclusive CodeInvalidationMutex).
    if (UpdateCarriedStorage && CarriedStorage) {
      CarriedStorage->Entries.erase(Address);
    }

    if (!FunctionStarts.empty()) {
      FunctionStarts.erase(Address);
    }

    // Remove from BlockList
    return BlockList.erase(Address) != 0;
  }

  // Returns whether there was code from this range. A thread can still run it, also if this generation is retired.
  bool InvalidateRange(uint64_t Start, uint64_t Length) {
    if (Length == 0) {
      return false;
    }

    const uint64_t StartPage = Start >> 12;
    const uint64_t EndAddr = (Length - 1 > std::numeric_limits<uint64_t>::max() - Start)
                               ? std::numeric_limits<uint64_t>::max()
                               : Start + Length - 1;
    const uint64_t EndPage = EndAddr >> 12;

    fextl::vector<void*> DeferredICacheFlushes;
    bool HadEntries = false;
    {
      auto lk = AcquireWriteLock();
      auto* Snap = CarriedStorage.get();

      if (StartPage == EndPage) {
        if (auto it = CodePages.find(StartPage); it != CodePages.end()) {
          HadEntries = true;
          if (Snap) {
            Snap->Pages.erase(StartPage);
          }
          for (const auto& Entry : it->second) {
            Erase(Entry, lk, true, &DeferredICacheFlushes);
          }
          CodePages.erase(it);
        }

        if (!ReuseCodePages.empty()) {
          if (auto it = ReuseCodePages.find(StartPage); it != ReuseCodePages.end()) {
            for (const auto& Entry : it->second) {
              ReuseBlockList.erase(Entry);
            }
            ReuseCodePages.erase(it);
          }
        }

        if (!RetiredCodePages.empty()) {
          const auto RetiredIt = std::ranges::lower_bound(RetiredCodePages, StartPage);
          if (RetiredIt != RetiredCodePages.end() && *RetiredIt == StartPage) {
            HadEntries = true;
            RetiredCodePages.erase(RetiredIt);
          }
        }
        if (!SMCVariantCodePages.empty()) {
          EraseSMCVariantsForPagesLocked(StartPage, EndPage, lk);
        }
      } else {
        auto lower = CodePages.lower_bound(StartPage);
        auto upper = CodePages.upper_bound(EndPage);
        HadEntries = lower != upper;

        for (auto it = lower; it != upper; it++) {
          if (Snap) {
            Snap->Pages.erase(it->first);
          }
          for (const auto& Entry : it->second) {
            Erase(Entry, lk, true, &DeferredICacheFlushes);
          }
        }
        CodePages.erase(lower, upper);

        // Retired blocks of these pages must not be reused either.
        if (!ReuseCodePages.empty()) {
          lower = ReuseCodePages.lower_bound(StartPage);
          upper = ReuseCodePages.upper_bound(EndPage);
          for (auto it = lower; it != upper; it++) {
            for (const auto& Entry : it->second) {
              ReuseBlockList.erase(Entry);
            }
          }
          ReuseCodePages.erase(lower, upper);
        }

        if (!RetiredCodePages.empty()) {
          const auto RetiredBegin = std::ranges::lower_bound(RetiredCodePages, StartPage);
          const auto RetiredEnd = std::ranges::upper_bound(RetiredBegin, RetiredCodePages.end(), EndPage);
          HadEntries |= RetiredBegin != RetiredEnd;
          RetiredCodePages.erase(RetiredBegin, RetiredEnd);
        }
        if (!SMCVariantCodePages.empty()) {
          EraseSMCVariantsForPagesLocked(StartPage, EndPage, lk);
        }
      }
    }
    if (!DeferredICacheFlushes.empty()) {
      FlushDeferredICache(DeferredICacheFlushes);
    }
    return HadEntries;
  }

  // Invalidates only the compiled unit(s) matching EntryRIP / FailingRIP (and HostBlockBegin if known),
  // leaving unrelated sibling blocks on the same 4 KiB page intact.
  // Appends every invalidated guest entry RIP to OutEntries and every affected page index (addr >> 12)
  // to OutPages. Returns true if any live or reusable block entry was dropped.
  bool InvalidateBlock(uint64_t EntryRIP, uint64_t FailingRIP, fextl::vector<uint64_t>& OutEntries, fextl::vector<uint64_t>& OutPages,
                       uint64_t HostBlockBegin = 0) {
    fextl::vector<void*> DeferredICacheFlushes;
    bool Invalidated = false;
    {
      auto lk = AcquireWriteLock();
      auto* Snap = CarriedStorage.get();

      auto AppendUnique = [](fextl::vector<uint64_t>& Vec, uint64_t Val) {
        if (std::ranges::find(Vec, Val) == Vec.end()) {
          Vec.push_back(Val);
        }
      };

      auto PruneFromVector = [](fextl::vector<uint64_t>& Vec, const fextl::vector<uint64_t>& Dropped) {
        if (Dropped.size() <= 8) {
          size_t i = 0;
          while (i < Vec.size()) {
            if (std::ranges::find(Dropped, Vec[i]) != Dropped.end()) {
              Vec[i] = Vec.back();
              Vec.pop_back();
            } else {
              ++i;
            }
          }
        } else {
          fextl::robin_set<uint64_t> DroppedSet(Dropped.begin(), Dropped.end());
          size_t i = 0;
          while (i < Vec.size()) {
            if (DroppedSet.contains(Vec[i])) {
              Vec[i] = Vec.back();
              Vec.pop_back();
            } else {
              ++i;
            }
          }
        }
      };

      auto CollectPages = [&](uint64_t Addr, std::span<const uint64_t> Pages, fextl::vector<uint64_t>& LocalPages) {
        if (Pages.empty()) {
          AppendUnique(LocalPages, Addr >> 12);
        } else {
          for (const auto CodePage : Pages) {
            AppendUnique(LocalPages, CodePage >> 12);
          }
        }
      };

      auto RecordRetiredPage = [&](uint64_t PageIdx) {
        const auto Pos = std::ranges::lower_bound(RetiredCodePages, PageIdx);
        if (Pos == RetiredCodePages.end() || *Pos != PageIdx) {
          RetiredCodePages.insert(Pos, PageIdx);
        }
      };

      auto CollectFullPages = [&](uint64_t Addr, std::span<const uint64_t> Pages, fextl::vector<uint64_t>& FullPages) {
        if (Pages.empty()) {
          AppendUnique(FullPages, Addr & FEXCore::Utils::FEX_PAGE_MASK);
        } else {
          for (const auto CodePage : Pages) {
            AppendUnique(FullPages, CodePage & FEXCore::Utils::FEX_PAGE_MASK);
          }
        }
      };

      auto InvalidateTable = [&](auto& EntryMap, auto& RecordMap, auto& PageMap, bool IsLive) {
        auto DropEntries = [&](const fextl::vector<uint64_t>& LocalEntries, const fextl::vector<uint64_t>& LocalPages) {
          if (LocalEntries.empty()) {
            return;
          }
          Invalidated = true;
          for (const auto Entry : LocalEntries) {
            if (IsLive) {
              Erase(Entry, lk, true, &DeferredICacheFlushes);
            } else {
              EntryMap.erase(Entry);
            }
            OutEntries.push_back(Entry);
          }
          // If a dropped unit spanned multiple pages, any of its pages (including FailingRIP's page when a
          // basic block starts on a write-trapped page and runs into an inline-checked page) may be write-trapped.
          // Record all pages of a multi-page unit in RetiredCodePages so a subsequent write to any of them still
          // counts as a code drop and clears threads' call-return stacks even if no live entries remain on that page.
          const bool MultiPage = LocalPages.size() > 1;
          for (const auto PageIdx : LocalPages) {
            if (auto PageIt = PageMap.find(PageIdx); PageIt != PageMap.end()) {
              PruneFromVector(PageIt->second, LocalEntries);
              if (PageIt->second.empty()) {
                if (IsLive && Snap) {
                  Snap->Pages.erase(PageIdx);
                }
                PageMap.erase(PageIt);
              }
            }
            if (MultiPage) {
              RecordRetiredPage(PageIdx);
            }
            OutPages.push_back(PageIdx);
          }
        };

        auto DropRecord = [&](auto RecordIt, uint64_t BlockBegin, uint64_t ExtraRIP = 0, std::span<const uint64_t> ExtraPages = {},
                              uint64_t ExtraHostCode = 0) {
          fextl::vector<uint64_t> LocalEntries;
          fextl::vector<uint64_t> LocalPages;
          fextl::vector<std::pair<uint64_t, uint64_t>> LiveEntryPairs;
          fextl::vector<uint64_t> FullPages;
          const bool CanPark = IsLive && !RecordIt->second.ValidateSpans.empty() && RecordIt->second.UnitEntryRIP != 0 &&
                               RecordIt->second.Entries.size() <= MAX_SMC_VARIANT_ENTRIES;
          LocalEntries.reserve(RecordIt->second.Entries.size() + (ExtraRIP != 0 ? 1 : 0));
          for (const auto Entry : RecordIt->second.Entries) {
            if (auto EntryIt = EntryMap.find(Entry); EntryIt != EntryMap.end() && EntryIt->second.BlockBegin == BlockBegin) {
              LocalEntries.push_back(Entry);
              CollectPages(Entry, EntryIt->second.CodePages(), LocalPages);
              if (CanPark) {
                LiveEntryPairs.emplace_back(Entry, EntryIt->second.HostCode);
                CollectFullPages(Entry, EntryIt->second.CodePages(), FullPages);
              }
            }
          }
          if (ExtraRIP != 0 && std::ranges::find(LocalEntries, ExtraRIP) == LocalEntries.end()) {
            LocalEntries.push_back(ExtraRIP);
            CollectPages(ExtraRIP, ExtraPages, LocalPages);
            if (CanPark && ExtraHostCode != 0) {
              LiveEntryPairs.emplace_back(ExtraRIP, ExtraHostCode);
              CollectFullPages(ExtraRIP, ExtraPages, FullPages);
            }
          }
          if (IsLive) {
            const uint64_t MutatedRIP = RecordIt->second.UnitEntryRIP ? RecordIt->second.UnitEntryRIP : (ExtraRIP ? ExtraRIP : EntryRIP);
            if (CanPark && !LiveEntryPairs.empty() && LiveEntryPairs.size() <= MAX_SMC_VARIANT_ENTRIES) {
              ParkSMCVariantLocked(BlockBegin, RecordIt->second, std::move(LiveEntryPairs), std::move(FullPages), lk);
            }
            if (!LocalEntries.empty()) {
              RecordSMCMutationLocked(MutatedRIP, lk);
            }
          }
          RecordMap.erase(RecordIt);
          DropEntries(LocalEntries, LocalPages);
        };

        auto DropByRIP = [&](uint64_t TargetRIP) {
          auto It = EntryMap.find(TargetRIP);
          if (It == EntryMap.end()) {
            if (IsLive && HostBlockBegin == 0 && !FunctionStarts.empty()) {
              FunctionStarts.erase(TargetRIP);
            }
            return;
          }

          const uint64_t BlockBegin = It->second.BlockBegin;
          // When the caller identified a specific stale host block (HostBlockBegin != 0),
          // never destroy a newer block another thread already compiled for TargetRIP.
          if (HostBlockBegin != 0 && BlockBegin != 0 && BlockBegin != HostBlockBegin) {
            return;
          }

          if (BlockBegin != 0) {
            if (auto RecordIt = RecordMap.find(BlockBegin); RecordIt != RecordMap.end()) {
              DropRecord(RecordIt, BlockBegin, TargetRIP, It->second.CodePages(), It->second.HostCode);
              return;
            }
          }

          fextl::vector<uint64_t> LocalEntries {TargetRIP};
          fextl::vector<uint64_t> LocalPages;
          CollectPages(TargetRIP, It->second.CodePages(), LocalPages);
          if (IsLive) {
            RecordSMCMutationLocked(TargetRIP, lk);
          }
          DropEntries(LocalEntries, LocalPages);
        };

        if (HostBlockBegin != 0) {
          if (auto RecordIt = RecordMap.find(HostBlockBegin); RecordIt != RecordMap.end()) {
            DropRecord(RecordIt, HostBlockBegin);
          }
        }
        DropByRIP(EntryRIP);
        if (FailingRIP != EntryRIP) {
          DropByRIP(FailingRIP);
        }
      };

      InvalidateTable(BlockList, Blocks, CodePages, true);
      if (!ReuseBlockList.empty() || !ReuseBlocks.empty()) {
        InvalidateTable(ReuseBlockList, ReuseBlocks, ReuseCodePages, false);
      }
    }

    if (!DeferredICacheFlushes.empty()) {
      FlushDeferredICache(DeferredICacheFlushes);
    }
    return Invalidated;
  }

  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries, const LookupCacheWriteLockToken&,
                      BlockOrigin Origin = BlockOrigin::New, uint64_t UnitEntryRIP = 0,
                      fextl::vector<ValidateSpan>&& ValidateSpans = {}, bool HasLiveSMCCandidate = false) {
    Blocks.insert_or_assign(Begin, BlockRecord {Size, fextl::vector<uint64_t>(Entries.begin(), Entries.end()), Origin, UnitEntryRIP,
                                                std::move(ValidateSpans), HasLiveSMCCandidate});
  }

  void AddBlockRecord(uint64_t Begin, uint64_t Size, fextl::vector<uint64_t>&& Entries, const LookupCacheWriteLockToken&,
                      BlockOrigin Origin = BlockOrigin::New, uint64_t UnitEntryRIP = 0,
                      fextl::vector<ValidateSpan>&& ValidateSpans = {}, bool HasLiveSMCCandidate = false) {
    Blocks.insert_or_assign(Begin, BlockRecord {Size, std::move(Entries), Origin, UnitEntryRIP, std::move(ValidateSpans), HasLiveSMCCandidate});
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

    const auto Pages = It->second.CodePages();
    ReusableBlock Block {It->second.BlockBegin, Record->second.Size, {}, {Pages.begin(), Pages.end()},
                         Record->second.UnitEntryRIP, std::move(Record->second.ValidateSpans), Record->second.HasLiveSMCCandidate};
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
    if (const auto* Snap = Carried.load(std::memory_order_acquire)) {
      for (const auto& [Entry, CE] : Snap->Entries) {
        if (std::atomic_ref(CE.Used).load(std::memory_order_relaxed)) {
          if (auto It = BlockList.find(Entry); It != BlockList.end() && It->second.BlockBegin) {
            Select(It->second.BlockBegin);
          }
        }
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
      const auto& Record = Blocks.find(Begin)->second;
      ReusableBlock Block {Begin, Size, {}, {}, Record.UnitEntryRIP, Record.ValidateSpans, Record.HasLiveSMCCandidate};
      for (auto Entry : Record.Entries) {
        auto It = BlockList.find(Entry);
        if (It != BlockList.end() && It->second.BlockBegin == Begin) {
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

  // Set (1) from when this generation replaces another one until the blocks carried over from that one are in place (0):
  // a thread that moves here meanwhile doesn't find its working set yet (see LookupCache::MoveToGuestToHostMap).
  // Uses uint32_t so threads waiting in CompileBlockLocked can sleep directly on futex / WaitOnAddress.
  std::atomic<uint32_t> CarryPending {};

  void ClearCarryPending();
  void WaitForCarryDone(uint32_t TimeoutMs = 250);

  // Immutable snapshot of blocks carried into this generation by ContextImpl::CarrySurvivingBlocks.
  // Published once before CarryPending is cleared and only mutated or destroyed under exclusive
  // CodeInvalidationMutex (InvalidateRange, ClearCache, Retire, or destruction).
  // Allows threads moving into this generation to repopulate their thread-local L1/L2 caches in
  // parallel without acquiring GuestToHostMap::Lock.
  struct CarriedEntry {
    uint64_t HostCode;
    uint32_t CodePagesOffset;
    uint32_t CodePagesCount;
    // Set concurrently by threads whose CachedCodePages hit this carried entry, so the next
    // turnover's FindSurvivingBlocks carries it forward.
    mutable uint8_t Used {};

    void MarkUsed() const {
      if (std::atomic_ref Flag(Used); !Flag.load(std::memory_order_relaxed)) {
        Flag.store(1, std::memory_order_relaxed);
      }
    }
  };

  struct CarriedSnapshot {
    fextl::robin_set<uint64_t> Pages;
    fextl::robin_map<uint64_t, CarriedEntry> Entries;
    fextl::vector<uint64_t> CodePagesPool;

    std::span<const uint64_t> CodePagesOf(const CarriedEntry& E) const {
      return {CodePagesPool.data() + E.CodePagesOffset, E.CodePagesCount};
    }
  };

  fextl::unique_ptr<CarriedSnapshot> CarriedStorage;
  std::atomic<const CarriedSnapshot*> Carried {};

  const CarriedSnapshot* GetCarriedSnapshot() const {
    return Carried.load(std::memory_order_acquire);
  }

  void PublishCarriedSnapshot(fextl::unique_ptr<CarriedSnapshot> Snapshot, const LookupCacheWriteLockToken&) {
    if (!CarriedStorage && Snapshot && !Snapshot->Entries.empty()) {
      CarriedStorage = std::move(Snapshot);
      Carried.store(CarriedStorage.get(), std::memory_order_release);
    }
  }

  // Adds a block copied to NewBegin, see FindSurvivingBlocks. Entry points this generation already has keep their code, unless that
  // counts its entries: the copy is what the second step would make once more. They are
  // still recorded and listed on all pages of the copy, as carried exits are linked to it: whatever drops the copy has to sever those
  // links too, also if the other block doesn't have code from the same pages.
  void AddCarriedBlockImpl(const ReusableBlock& Block, fextl::vector<ValidateSpan>&& Spans, uint64_t NewBegin,
                           const LookupCacheWriteLockToken& lk, CarriedSnapshot* Snapshot) {
    fextl::vector<uint64_t> Entries;
    Entries.reserve(Block.Entries.size());
    uint32_t CodePagesOffset = 0;
    uint32_t CodePagesCount = 0;
    if (Snapshot && !Block.CodePages.empty()) {
      CodePagesOffset = static_cast<uint32_t>(Snapshot->CodePagesPool.size());
      CodePagesCount = static_cast<uint32_t>(Block.CodePages.size());
      Snapshot->CodePagesPool.insert(Snapshot->CodePagesPool.end(), Block.CodePages.begin(), Block.CodePages.end());
      for (auto CodePage : Block.CodePages) {
        Snapshot->Pages.insert(CodePage >> 12);
      }
    }
    for (auto [Entry, OldHost] : Block.Entries) {
      Entries.push_back(Entry);
      if (auto Existing = BlockList.find(Entry); Existing == BlockList.end() || Existing->second.Counted) {
        const uint64_t NewHost = NewBegin + (OldHost - Block.Begin);
        AddBlockMapping(Entry, Block.CodePages, reinterpret_cast<void*>(NewHost), lk, NewBegin);
        if (Snapshot) {
          Snapshot->Entries.emplace(Entry, CarriedEntry {NewHost, CodePagesOffset, CodePagesCount});
        }
      } else if (Snapshot) {
        const auto& ExistingEntry = Existing->second;
        const auto Pages = ExistingEntry.CodePages();
        const uint32_t ExistingOffset = static_cast<uint32_t>(Snapshot->CodePagesPool.size());
        const uint32_t ExistingCount = static_cast<uint32_t>(Pages.size());
        Snapshot->CodePagesPool.insert(Snapshot->CodePagesPool.end(), Pages.begin(), Pages.end());
        for (auto CodePage : Pages) {
          Snapshot->Pages.insert(CodePage >> 12);
        }
        Snapshot->Entries.emplace(Entry, CarriedEntry {ExistingEntry.HostCode, ExistingOffset, ExistingCount});
      }
    }
    for (auto CodePage : Block.CodePages) {
      AddBlockExecutableRange(Entries, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, lk);
    }
    AddBlockRecord(NewBegin, Block.Size, std::move(Entries), lk, BlockOrigin::Carried, Block.UnitEntryRIP, std::move(Spans),
                   Block.HasLiveSMCCandidate);
  }

  void AddCarriedBlock(const ReusableBlock& Block, uint64_t NewBegin, const LookupCacheWriteLockToken& lk, CarriedSnapshot* Snapshot = nullptr) {
    auto SpansCopy = Block.ValidateSpans;
    AddCarriedBlockImpl(Block, std::move(SpansCopy), NewBegin, lk, Snapshot);
  }

  void AddCarriedBlock(ReusableBlock&& Block, uint64_t NewBegin, const LookupCacheWriteLockToken& lk, CarriedSnapshot* Snapshot = nullptr) {
    AddCarriedBlockImpl(Block, std::move(Block.ValidateSpans), NewBegin, lk, Snapshot);
  }

  // Publishes a batch of carried blocks into this generation in short WriteLock windows while
  // pre-building entry vectors and populating CarriedSnapshot entirely outside GuestToHostMap::Lock.
  void PublishCarriedBlocks(std::span<ReusableBlock> CarriedBlocks, std::span<const uint64_t> NewBegins, size_t TotalEntryHint) {
    if (CarriedBlocks.empty()) {
      return;
    }

    auto Snapshot = fextl::make_unique<CarriedSnapshot>();
    Snapshot->Entries.reserve(TotalEntryHint);
    Snapshot->CodePagesPool.reserve(CarriedBlocks.size());

    struct ResolvedEntry {
      uint64_t Entry;
      uint64_t HostCode;
      uint32_t BlockOffset;
      uint32_t CustomPagesOffset;
      uint32_t CustomPagesCount;
      bool UseCustomPages;
    };

    constexpr size_t PublishBatch = 64;
    fextl::vector<fextl::vector<uint64_t>> BatchEntries(PublishBatch);
    fextl::vector<ResolvedEntry> BatchResolved;
    BatchResolved.reserve(PublishBatch * 2);
    fextl::vector<uint64_t> CustomPages;

    for (size_t Batch = 0; Batch < CarriedBlocks.size(); Batch += PublishBatch) {
      const size_t BatchEnd = std::min(Batch + PublishBatch, CarriedBlocks.size());
      const size_t Count = BatchEnd - Batch;

      for (size_t k = 0; k < Count; ++k) {
        const auto& Block = CarriedBlocks[Batch + k];
        auto& Entries = BatchEntries[k];
        Entries.clear();
        Entries.reserve(Block.Entries.size());
        for (const auto& [Entry, OldHost] : Block.Entries) {
          Entries.push_back(Entry);
        }
      }

      BatchResolved.clear();
      CustomPages.clear();

      {
        auto lk = AcquireWriteLock();
        for (size_t k = 0; k < Count; ++k) {
          auto& Block = CarriedBlocks[Batch + k];
          const uint64_t NewBegin = NewBegins[Batch + k];
          auto& Entries = BatchEntries[k];

          for (const auto& [Entry, OldHost] : Block.Entries) {
            if (auto Existing = BlockList.find(Entry); Existing == BlockList.end() || Existing->second.Counted) {
              const uint64_t NewHost = NewBegin + (OldHost - Block.Begin);
              AddBlockMapping(Entry, Block.CodePages, reinterpret_cast<void*>(NewHost), lk, NewBegin);
              BatchResolved.push_back({Entry, NewHost, static_cast<uint32_t>(k), 0, 0, false});
            } else {
              const auto& ExistingEntry = Existing->second;
              const auto Pages = ExistingEntry.CodePages();
              const uint32_t CustomOffset = static_cast<uint32_t>(CustomPages.size());
              const uint32_t CustomCount = static_cast<uint32_t>(Pages.size());
              CustomPages.insert(CustomPages.end(), Pages.begin(), Pages.end());
              BatchResolved.push_back({Entry, ExistingEntry.HostCode, static_cast<uint32_t>(k), CustomOffset, CustomCount, true});
            }
          }
          for (const auto CodePage : Block.CodePages) {
            AddBlockExecutableRange(Entries, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, lk);
          }
          AddBlockRecord(NewBegin, Block.Size, std::move(Entries), lk, BlockOrigin::Carried, Block.UnitEntryRIP,
                         std::move(Block.ValidateSpans), Block.HasLiveSMCCandidate);
        }
      }

      std::array<std::pair<uint32_t, uint32_t>, PublishBatch> BlockPageRanges {};
      for (size_t k = 0; k < Count; ++k) {
        const auto& Block = CarriedBlocks[Batch + k];
        if (!Block.CodePages.empty()) {
          const uint32_t Offset = static_cast<uint32_t>(Snapshot->CodePagesPool.size());
          const uint32_t PagesCount = static_cast<uint32_t>(Block.CodePages.size());
          Snapshot->CodePagesPool.insert(Snapshot->CodePagesPool.end(), Block.CodePages.begin(), Block.CodePages.end());
          for (const auto CodePage : Block.CodePages) {
            Snapshot->Pages.insert(CodePage >> 12);
          }
          BlockPageRanges[k] = {Offset, PagesCount};
        }
      }

      for (const auto& Res : BatchResolved) {
        if (!Res.UseCustomPages) {
          const auto [Offset, PagesCount] = BlockPageRanges[Res.BlockOffset];
          Snapshot->Entries.emplace(Res.Entry, CarriedEntry {Res.HostCode, Offset, PagesCount});
        } else {
          const uint32_t ExistingOffset = static_cast<uint32_t>(Snapshot->CodePagesPool.size());
          const auto BeginIt = CustomPages.begin() + Res.CustomPagesOffset;
          const auto EndIt = BeginIt + Res.CustomPagesCount;
          Snapshot->CodePagesPool.insert(Snapshot->CodePagesPool.end(), BeginIt, EndIt);
          for (auto It = BeginIt; It != EndIt; ++It) {
            Snapshot->Pages.insert(*It >> 12);
          }
          Snapshot->Entries.emplace(Res.Entry, CarriedEntry {Res.HostCode, ExistingOffset, Res.CustomPagesCount});
        }
      }
    }

    {
      auto lk = AcquireWriteLock();
      PublishCarriedSnapshot(std::move(Snapshot), lk);
    }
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
      const bool Empty = CodePage.empty();
      rv |= Empty;
      if (Empty) {
        size_t ReserveCount = 8;
        if constexpr (std::ranges::sized_range<decltype(Addresses)>) {
          ReserveCount = std::max<size_t>(ReserveCount, std::ranges::size(Addresses));
        }
        CodePage.reserve(ReserveCount);
      }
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

  static constexpr size_t L1_WAYS = 2;
  struct L1Set {
    LookupCacheEntry Ways[L1_WAYS];
  };
  static_assert(sizeof(L1Set) == L1_WAYS * sizeof(LookupCacheEntry));
  static_assert(sizeof(L1Set) == 32);

  // Start with 8k entries (4k 2-way sets) in L1 to give 128KB of L1 cache to each thread.
  // Max out at 1 million entries (512k 2-way sets) to give each thread 16MB of L1 cache maximum.
  static constexpr size_t MIN_L1_SETS = 4 * 1024;   // Must be a power of 2
  static constexpr size_t MAX_L1_SETS = 512 * 1024; // Must be a power of 2

  static constexpr uint32_t L1_HASH_SHIFT = 4;

  // Mix bits [k+3:4] into [k-1:0] so 16-byte-aligned x86-64 function entrypoints
  // utilize all L1 sets instead of only every 16th set, while remaining collision-free
  // within any naturally aligned 2^k-byte window and mask-independent for DynamicL1Cache.
  static constexpr uint64_t HashL1Index(uint64_t Address) {
    return Address ^ (Address >> L1_HASH_SHIFT);
  }

  // How often blocks must have been missing in L1 again, because others took their place, until it grows. A lookup in L3 takes some hundred
  // cycles, and this many of them take about as long as moving to a table of twice the size, with the page faults for its new part. So a
  // thread never loses much more than it would have with the right size from the start, and one that ends early doesn't pay for a larger
  // table that it doesn't need.
  static constexpr size_t L1ReplacedLimit(size_t NumSets) {
    return NumSets / 8;
  }

  // The number of sets for a table that has NumSets sets when that limit is reached. NumBlocks is how many blocks the thread has looked up
  // so far.
  static constexpr size_t GrownL1Sets(size_t NumSets, size_t NumBlocks) {
    // With a set for each block, nine of ten blocks have a way. Going there at once saves the steps in between.
    const size_t Fitting = std::clamp(std::bit_ceil(NumBlocks), MIN_L1_SETS, MAX_L1_SETS);
    if (NumSets < Fitting) {
      return Fitting;
    }
    // Some blocks that run often share a set. Each step separates two of any three in three of four cases, unless they are so close to
    // each other that the size makes no difference. So this ends after three steps.
    return std::max(NumSets, std::min({NumSets * 2, Fitting * 8, MAX_L1_SETS}));
  }

  // Keep the entries of an L1 table across a resize of the dynamic L1 cache.
  // GrowL1Table moves the entries of a table of NumSets sets that belong in the upper half of one twice as large there, where lookups
  // and InvalidateCache look for them under the new mask. The NumSets sets after the table must be empty.
  static void GrowL1Table(L1Set* Sets, size_t NumSets);
  // ShrinkL1Table moves the entries of the upper half of a table of 2 * NumSets sets into the free ways of the lower half.
  static void ShrinkL1Table(L1Set* Sets, size_t NumSets);
  // Removes all entries. HostCode stays, as in DropCacheEntry.
  static void ClearL1Table(L1Set* Sets, size_t NumSets);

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
    const bool HasNoWay = IsFull(L1Bucket);

    // L2 and L3 need to be locked
    uintptr_t HostPtr {};
    bool FromL3 = false;
    bool IsNew = false;
    uint64_t InlineCodePages[4];
    size_t InlineCodePageCount = 0;
    fextl::vector<uint64_t> OverflowCodePages;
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
          Entry->MarkUsed();
          HostPtr = Entry->HostCode;
          FromL3 = true;
          const auto Pages = Entry->CodePages();
          if (Pages.size() <= std::size(InlineCodePages)) {
            InlineCodePageCount = Pages.size();
            std::copy(Pages.begin(), Pages.end(), InlineCodePages);
          } else {
            OverflowCodePages.assign(Pages.begin(), Pages.end());
          }
        }
      }
    }

    // Update thread-local CachedCodePages and L1/L2 outside GuestToHostMap::Lock so
    // red-black tree / hash-set mutations and L2 allocations never extend read-lock holds.
    if (FromL3) {
      const std::span<const uint64_t> Pages = OverflowCodePages.empty() ? std::span<const uint64_t>(InlineCodePages, InlineCodePageCount) :
                                                                          std::span<const uint64_t>(OverflowCodePages);
      IsNew = CacheBlockMappingNoLock(Address, Pages, HostPtr, false);
    }

    if (HostPtr && DynamicL1Cache()) {
      UpdateDynamicL1Stats(Thread, HasNoWay && !IsNew);
    }

    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedCacheMissCount, 1);

    return HostPtr;
  }

  struct SharedBlock {
    uintptr_t HostCode;
    bool Counted;
  };
  // Looks for a block without this thread's caches, which may still have counted code that another thread has replaced or removed. That
  // isn't wrong: the code is still right, or checks that itself, and once its count is used up each entry gets here. The caches get the
  // new code then. If there is none, they lose the old one, as it would only get here again.
  SharedBlock FindSharedBlock(uint64_t Address) {
    uintptr_t HostCode {};
    fextl::vector<uint64_t> CodePages;
    {
      auto lk = Shared->AcquireReadLock();
      const auto* Entry = Shared->FindBlock(Address, lk);
      if (!Entry) {
        DropCacheEntry(Address);
        return {0, false};
      }
      if (Entry->Counted) {
        return {Entry->HostCode, true};
      }
      HostCode = Entry->HostCode;
      const auto Pages = Entry->CodePages();
      CodePages.assign(Pages.begin(), Pages.end());
    }
    CacheBlockMappingNoLock(Address, CodePages, HostCode, false);
    return {HostCode, false};
  }

  // Whether there is code for the address that doesn't count its entries
  bool HasFinalBlock(uint64_t Address) {
    auto lk = Shared->AcquireReadLock();
    const auto* Entry = Shared->FindBlock(Address, lk);
    return Entry && !Entry->Counted;
  }

  // Where the function starts that has the code at Address. This is Address itself if that isn't known, or if there is code already that
  // starts there and doesn't count its entries.
  uint64_t FindFunctionStart(uint64_t Address) {
    auto lk = Shared->AcquireReadLock();
    const auto Start = Shared->FunctionStartOf(Address);
    if (Start == Address) {
      return Address;
    }
    const auto* Entry = Shared->FindBlock(Start, lk);
    return Entry && Entry->Counted ? Start : Address;
  }

  // Fast, non-blocking, zero-allocation L1/L2/L3 lookup for NoFP/NoSIMD dispatcher paths.
  // Returns 0 whenever slow-path handling is required (lock contention, cache miss, first-time
  // CachedCodePages/L2-page allocation, or if DynamicL1Cache may have to change the size of L1).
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

    auto& Map = *Shared;
    if (!Map.Lock.TryLockSharedNoFP()) [[unlikely]] {
      return 0;
    }

    auto Unlock = [&]() {
      if (OutWakeSharedLock) {
        *OutWakeSharedLock = Map.Lock.UnlockSharedNoFPNeedsWake();
      } else {
        Map.Lock.UnlockSharedNoFP();
      }
    };

    uintptr_t HostPtr {};
    LookupCacheEntry* L2Fill = nullptr;
    if (!DisableL2Cache()) [[unlikely]] {
      const auto PageIndex = (Address & (VirtualMemSize - 1)) >> 12;
      const auto Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      const auto LocalPagePointer = Pointers[PageIndex];
      if (!LocalPagePointer) {
        // Only the slow path can allocate an L2 page, even if L3 has the block.
        Unlock();
        return 0;
      }

      auto& Slot = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer)[Address & 0x0FFFU];
      if (Slot.GuestCode == Address && Slot.HostCode) [[likely]] {
        HostPtr = Slot.HostCode;
      } else {
        // Defer the fill until L3 validation and the dynamic L1 resize check both succeed.
        L2Fill = &Slot;
      }
    }

    if (!HostPtr) [[likely]] {
      // Try L3 (shared GuestToHostMap::BlockList)
      auto It = Map.BlockList.find(Address);
      if (It == Map.BlockList.end()) {
        Unlock();
        return 0;
      }

      const auto& Entry = It->second;
      if (!Entry.HostCode) {
        Unlock();
        return 0;
      }

      // Require every guest code page of this block to already be tracked in this thread's
      // CachedCodePages so this path performs zero heap allocations. First-time blocks fall
      // back once to CompileBlock -> FindBlock -> CacheBlockMapping.
      for (const auto CodePage : PagesToList(Address, Entry.CodePages())) {
        const uint64_t Page = CodePage >> 12;
        if (!MayHaveCachedPage(Page)) {
          Unlock();
          return 0;
        }
        auto PageIt = CachedCodePages.find(Page);
        if (PageIt == CachedCodePages.end() || !PageIt->second.contains(Address)) {
          Unlock();
          return 0;
        }
      }

      Entry.MarkUsed();
      HostPtr = Entry.HostCode;
    }

    // Check whether DynamicL1Cache has to resize BEFORE mutating L1/L2/L2L3CacheHits, so that
    // UpdateDynamicL1Stats does it via CompileBlock. It checks the time once per second.
    const bool TrackDynamicL1 = DynamicL1Cache();
    uint64_t NextHits = 0;
    size_t NextReplaced = 0;
    if (TrackDynamicL1) {
      NextHits = L2L3CacheHits + 1;
      // The thread has looked up this block before, see above. The largest table can't grow, so nothing is counted for it.
      const size_t NumSets = L1PointerMask + 1;
      NextReplaced = NumReplaced + (NumSets < MAX_L1_SETS && IsFull(L1Bucket));
      if (NextReplaced >= L1ReplacedLimit(NumSets)) {
        Unlock();
        return 0;
      }
      if ((NextHits & (SAMPLE_CHECK_STRIDE - 1)) == 0) {
#ifdef ARCHITECTURE_arm64
        const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
        if (Freq != 0 && (ReadSampleCounter() - LastPeriodTicks) >= (Freq * SamplePeriodSeconds)) {
          Unlock();
          return 0;
        }
#else
        Unlock();
        return 0;
#endif
      }
    }

    if (L2Fill) {
      L2Fill->GuestCode = Address;
      L2Fill->HostCode = HostPtr;
    }

    AddL1Entry(Address, HostPtr);
    if (TrackDynamicL1) {
      L2L3CacheHits = NextHits;
      NumReplaced = NextReplaced;
    }
    Unlock();

    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedCacheMissCount, 1);
    return HostPtr;
  }

  // For each block that wasn't in L1, but in L2 or L3. WasReplaced: it was in L1 before, and now other blocks have both ways of its set.
  void UpdateDynamicL1Stats(FEXCore::Core::InternalThreadState* Thread, bool WasReplaced);

  // Changes the size of the L1 cache to NumSets sets. Only for the thread that this cache belongs to.
  void ResizeL1(FEXCore::Core::InternalThreadState* Thread, size_t NumSets);

  // Gives all memory back that L1 has grown by, for a thread that ended. Requires CodeInvalidationMutex to be held. Returns false if that
  // isn't possible. The cache still works then, but isn't worth keeping for another thread.
  bool GiveBackGrownL1(FEXCore::Core::InternalThreadState* Thread);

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

  // Adds to Guest -> Host code mapping with the write lock held. Returns the code that is mapped now. That isn't HostCode if this is a
  // counted unit and another thread was faster, see GuestToHostMap::AddBlockMapping.
  uintptr_t AddBlockMapping(uint64_t Address, std::span<const uint64_t> CodePages, void* HostCode, const LookupCacheWriteLockToken& lk,
                            uint64_t BlockBegin = 0, bool Counted = false) {
    const auto& Entry = Shared->AddBlockMapping(Address, CodePages, HostCode, lk, BlockBegin, Counted);

    // There is no need to update L1 or L2, they will get updated on first lookup
    // However, adding to L1 here increases performance
    CacheBlockMapping(Address, Entry, true, lk);
    return Entry.HostCode;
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
                      GuestToHostMap::BlockOrigin Origin = GuestToHostMap::BlockOrigin::New, uint64_t UnitEntryRIP = 0,
                      fextl::vector<GuestToHostMap::ValidateSpan>&& ValidateSpans = {}, bool HasLiveSMCCandidate = false) {
    Shared->AddBlockRecord(Begin, Size, std::move(Entries), lk, Origin, UnitEntryRIP, std::move(ValidateSpans), HasLiveSMCCandidate);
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

  // Updates thread-local CachedCodePages and L1/L2 caches for a mapping already published
  // to Shared. Requires CodeInvalidationMutex to be held (shared or exclusive), which prevents
  // concurrent cross-thread invalidation of this thread's caches.
  // Returns whether this is new to the thread, or was invalidated since it had it.
  bool CacheBlockMappingNoLock(uint64_t Address, std::span<const uint64_t> CodePages, uintptr_t HostCode, bool L1Only) {
    bool IsNew = false;
    for (const auto CodePage : PagesToList(Address, CodePages)) {
      IsNew |= InsertCachedCodePage(CodePage >> 12, Address);
    }
    CacheHostCodeNoLock(Address, HostCode, L1Only);
    return IsNew;
  }

  // Moves this thread to NewMap, like ChangeGuestToHostMapping, but keeps the L1/L2 entries that NewMap has code for, pointed at
  // that code. After a code buffer turnover, most of a thread's working set is in the newest generation already (carried over by
  // RetireOldCodeBuffers); finding it again one cache miss at a time would cost a lock round trip per entry, with every other thread
  // doing the same. Requires CodeInvalidationMutex to be held, which keeps other threads away from this thread's caches.
  //
  // Once CarrySurvivingBlocks has published its immutable CarriedSnapshot, every thread repopulates directly from that snapshot
  // without touching NewMap.Lock, avoiding a multi-thread WritePriorityMutex read/write convoy.
  //
  // If NewMap is still waiting for those blocks, the entries it doesn't have yet stay listed, and the thread looks them up again once
  // the blocks are there (see RetargetCarriedCode).
  void MoveToGuestToHostMap(GuestToHostMap& NewMap) {
    Shared = &NewMap;
    RetargetPending = NewMap.CarryPending.load(std::memory_order_acquire) != 0;

    // While CarrySurvivingBlocks is still populating NewMap, do not scan NewMap page-by-page under
    // NewMap.AcquireReadLock() — doing so creates a multi-thread read/write lock convoy directly against
    // CarrySurvivingBlocks's WriteLock batches. Simply drop L1/L2 entries now and keep CachedCodePages
    // intact so RetargetCarriedCode() repopulates everything lock-free via CarriedSnapshot once CarryPending == 0.
    if (RetargetPending) {
      for (auto& [Page, Entries] : CachedCodePages) {
        for (const auto Address : Entries) {
          DropCacheEntry(Address);
        }
      }
      return;
    }

    if (const auto* Snap = NewMap.GetCarriedSnapshot()) {
        fextl::vector<std::pair<uint64_t, uint64_t>> ExtraPageEntries;
        fextl::vector<std::pair<uint64_t, uint64_t>> AllResolved;
        bool AnyErased = false;
        for (auto PageIt = CachedCodePages.begin(); PageIt != CachedCodePages.end();) {
          const auto Page = PageIt->first;
          auto& Entries = PageIt->second;
          if (!Snap->Pages.contains(Page)) {
            for (const auto Address : Entries) {
              DropCacheEntry(Address);
            }
            PageIt = CachedCodePages.erase(PageIt);
            AnyErased = true;
            continue;
          }
          for (auto It = Entries.begin(); It != Entries.end();) {
            const auto Address = *It;
            const auto Found = Snap->Entries.find(Address);
            if (Found == Snap->Entries.end()) {
              DropCacheEntry(Address);
              It = Entries.erase(It);
              continue;
            }
            const auto& CE = Found->second;
            // This thread ran it, see FindBlock
            CE.MarkUsed();
            // Listed on this page already. Its other pages, if any, may be listing it under other host code: list it there as well.
            // Defer insertion and L1/L2 repopulation so robin_map rehashing cannot invalidate PageIt/Entries and
            // dropping an obsolete page of a multi-page block cannot clobber a surviving entry's new host code.
            for (const auto CodePage : Snap->CodePagesOf(CE)) {
              if ((CodePage >> 12) != Page) {
                ExtraPageEntries.emplace_back(CodePage >> 12, Address);
              }
            }
            AllResolved.emplace_back(Address, CE.HostCode);
            ++It;
          }
          if (Entries.empty()) {
            PageIt = CachedCodePages.erase(PageIt);
            AnyErased = true;
          } else {
            ++PageIt;
          }
        }
        for (const auto& [OtherPage, Address] : ExtraPageEntries) {
          InsertCachedCodePage(OtherPage, Address);
        }
        for (const auto& [Address, HostCode] : AllResolved) {
          CacheHostCodeNoLock(Address, HostCode, false);
        }
      if (AnyErased) {
        RebuildCachedPageBloom();
      }
      return;
    }

    // Fallback when no CarriedSnapshot was built (e.g. JIT symbol naming or direct map tests).
    // Short-circuit immediately when NewMap has no code yet, and otherwise batch read-only lookups under NewMap.Lock so
    // thread-local CachedCodePages / L1 / L2 mutations never hold GuestToHostMap::Lock.
    bool NewMapEmpty = false;
    {
      auto lk = NewMap.AcquireReadLock();
      NewMapEmpty = NewMap.CodePages.empty();
    }
    if (NewMapEmpty) {
      for (auto& [Page, Entries] : CachedCodePages) {
        for (const auto Address : Entries) {
          DropCacheEntry(Address);
        }
      }
      if (!RetargetPending) {
        CachedCodePages.clear();
        ClearCachedPageBloom();
      }
      return;
    }

    struct ResolvedEntry {
      uint64_t Address;
      uint64_t HostCode;
      fextl::vector<uint64_t> CodePages;
    };
    fextl::vector<ResolvedEntry> BatchResolved;
    fextl::vector<uint64_t> BatchMissing;
    fextl::vector<std::pair<uint64_t, uint64_t>> ExtraPageEntries;
    fextl::vector<std::pair<uint64_t, uint64_t>> AllResolved;
    BatchResolved.reserve(256);
    BatchMissing.reserve(256);
    bool AnyErased = false;

    for (auto PageIt = CachedCodePages.begin(); PageIt != CachedCodePages.end();) {
      const auto Page = PageIt->first;
      auto& Entries = PageIt->second;
      BatchResolved.clear();
      BatchMissing.clear();
      bool PageInNewMap = false;

      auto It = Entries.begin();
      while (It != Entries.end()) {
        auto lk = NewMap.AcquireReadLock();
        PageInNewMap = NewMap.HasCodePage(Page << 12, lk);
        if (!PageInNewMap) {
          break;
        }
        for (size_t Count = 0; It != Entries.end() && Count < 256; ++It, ++Count) {
          const auto Address = *It;
          if (auto Entry = NewMap.FindBlock(Address, lk)) {
            Entry->MarkUsed();
            const auto Pages = Entry->CodePages();
            BatchResolved.push_back({Address, Entry->HostCode, {Pages.begin(), Pages.end()}});
          } else {
            BatchMissing.push_back(Address);
          }
        }
      }

      if (!PageInNewMap) {
        for (const auto Address : Entries) {
          DropCacheEntry(Address);
        }
        if (RetargetPending) {
          ++PageIt;
        } else {
          PageIt = CachedCodePages.erase(PageIt);
          AnyErased = true;
        }
        continue;
      }

      for (const auto Address : BatchMissing) {
        DropCacheEntry(Address);
        if (!RetargetPending) {
          Entries.erase(Address);
        }
      }
      for (const auto& Resolved : BatchResolved) {
        for (const auto CodePage : Resolved.CodePages) {
          if ((CodePage >> 12) != Page) {
            ExtraPageEntries.emplace_back(CodePage >> 12, Resolved.Address);
          }
        }
        AllResolved.emplace_back(Resolved.Address, Resolved.HostCode);
      }
      if (Entries.empty()) {
        PageIt = CachedCodePages.erase(PageIt);
        AnyErased = true;
      } else {
        ++PageIt;
      }
    }
    for (const auto& [OtherPage, Address] : ExtraPageEntries) {
      InsertCachedCodePage(OtherPage, Address);
    }
    for (const auto& [Address, HostCode] : AllResolved) {
      CacheHostCodeNoLock(Address, HostCode, false);
    }
    if (AnyErased) {
      RebuildCachedPageBloom();
    }
  }

  // Looks up the entries MoveToGuestToHostMap couldn't find, once the blocks carried into this thread's generation are in place.
  // Requires CodeInvalidationMutex to be held.
  void RetargetCarriedCode() {
    if (RetargetPending && Shared->CarryPending.load(std::memory_order_acquire) == 0) {
      MoveToGuestToHostMap(*Shared);
    }
  }

private:
  // The pages that CachedCodePages lists a block on. Code for a thunk isn't made from guest code, so it has none. It's listed on the page
  // of its own address then: L1 must not have an entry that isn't listed, as it would stay there when its code buffer is freed.
  static std::span<const uint64_t> PagesToList(const uint64_t& Address, std::span<const uint64_t> CodePages) {
    return CodePages.empty() ? std::span {&Address, 1} : CodePages;
  }

  void DropCacheEntry(uint64_t Address) {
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

public:
  // Drops a single stale entry from this thread's L1 and L2 caches only (caller is the owning thread).
  void DropLocalCacheEntry(uint64_t Address) {
    DropCacheEntry(Address);
  }

  // Invalidates all L1/L2 entries for all guest blocks that intersect the given range.
  // Requires CodeInvalidationMutex to be held exclusively, which keeps other threads away from
  // this thread's CachedCodePages and L1/L2 writes without acquiring GuestToHostMap::Lock.
  bool InvalidateCacheRange(uint64_t Start, uint64_t Length) {
    if (Length == 0 || CachedCodePages.empty()) {
      return false;
    }

    const uint64_t StartPage = Start >> 12;
    const uint64_t EndAddr = (Length - 1 > std::numeric_limits<uint64_t>::max() - Start)
                               ? std::numeric_limits<uint64_t>::max()
                               : Start + Length - 1;
    const uint64_t EndPage = EndAddr >> 12;

    if (StartPage == EndPage) {
      if (!MayHaveCachedPage(StartPage)) {
        return false;
      }
      auto It = CachedCodePages.find(StartPage);
      if (It == CachedCodePages.end()) {
        return false;
      }
      for (const auto Entry : It->second) {
        DropCacheEntry(Entry);
      }
      CachedCodePages.erase(It);
      NoteCachedPageErased(1);
      return true;
    }

    if (StartPage == 0 && EndPage >= (std::numeric_limits<uint64_t>::max() >> 12)) {
      for (const auto& [Page, Entries] : CachedCodePages) {
        for (const auto Entry : Entries) {
          DropCacheEntry(Entry);
        }
      }
      CachedCodePages.clear();
      ClearCachedPageBloom();
      return true;
    }

    const uint64_t PageCount = (EndPage - StartPage) + 1;
    if (PageCount <= 16 && PageCount < CachedCodePages.size()) {
      size_t Erased = 0;
      for (uint64_t Page = StartPage; Page <= EndPage; ++Page) {
        if (!MayHaveCachedPage(Page)) {
          continue;
        }
        auto It = CachedCodePages.find(Page);
        if (It == CachedCodePages.end()) {
          continue;
        }
        for (const auto Entry : It->second) {
          DropCacheEntry(Entry);
        }
        CachedCodePages.erase(It);
        ++Erased;
      }
      if (Erased != 0) {
        NoteCachedPageErased(Erased);
        return true;
      }
      return false;
    }

    size_t Erased = 0;
    for (auto It = CachedCodePages.begin(); It != CachedCodePages.end();) {
      if (It->first >= StartPage && It->first <= EndPage) {
        for (const auto Entry : It->second) {
          DropCacheEntry(Entry);
        }
        It = CachedCodePages.erase(It);
        ++Erased;
      } else {
        ++It;
      }
    }
    if (Erased != 0) {
      NoteCachedPageErased(Erased);
      return true;
    }
    return false;
  }

  // Invalidates only the specified guest block entries on the specified pages from L1, L2, and CachedCodePages,
  // leaving unrelated sibling blocks on the same pages intact.
  // Requires CodeInvalidationMutex to be held exclusively (no GuestToHostMap::Lock needed).
  bool InvalidateCacheEntries(std::span<const uint64_t> Entries, std::span<const uint64_t> Pages, bool ForceDropL1L2 = false) {
    if (Entries.empty()) {
      return false;
    }

    bool Dropped = false;
    if (!CachedCodePages.empty()) {
      size_t ErasedPages = 0;
      for (const auto Page : Pages) {
        if (!MayHaveCachedPage(Page)) {
          continue;
        }
        auto It = CachedCodePages.find(Page);
        if (It == CachedCodePages.end()) {
          continue;
        }
        auto& PageEntries = It->second;
        for (const auto Entry : Entries) {
          if (PageEntries.erase(Entry) != 0) {
            DropCacheEntry(Entry);
            Dropped = true;
          }
        }
        if (PageEntries.empty()) {
          CachedCodePages.erase(It);
          ++ErasedPages;
        }
      }
      if (ErasedPages != 0) {
        NoteCachedPageErased(ErasedPages);
      }
    }

    if (ForceDropL1L2) {
      for (const auto Entry : Entries) {
        DropCacheEntry(Entry);
      }
    }
    return Dropped;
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
    for (auto& [Page, Entries] : CachedCodePages) {
      for (const auto Entry : Entries) {
        DropCacheEntry(Entry);
      }
    }
  }

  void ClearCache(const LookupCacheWriteLockToken&);
  void ClearL2Cache(const LookupCacheBaseLockToken&);
  void ClearThreadLocalCaches(const LookupCacheWriteLockToken&);

  // Clears L1 if there is an L2 cache. The dispatcher copies entries from there to L1 without a lock. So it can have read one right before
  // another thread invalidated it, and have written it to L1 right after that. Everything else that adds entries to L1 holds a lock that
  // keeps invalidation away.
  // Only for the thread that this belongs to. Needs no lock, as other threads only remove entries.
  void DropUnlockedL1Entries() {
    if (!DisableL2Cache()) {
      ClearL1Table(reinterpret_cast<L1Set*>(L1Pointer), L1PointerMask + 1);
    }
  }

  // Whether this uses so little memory that keeping it for another thread is worth it (see Context::ParkThread), apart from what L1 has
  // grown by. GiveBackGrownL1 is for that.
  bool IsSmall() const {
    constexpr size_t MaxL2Size = 1024 * 1024;
    constexpr size_t MaxCodePages = 1024;
    return PageMemoryCommitted <= MaxL2Size && CachedCodePages.size() <= MaxCodePages;
  }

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
  // Whether both ways of the set have a block
  static bool IsFull(const L1Set& Set) {
    return Set.Ways[0].GuestCode && Set.Ways[1].GuestCode;
  }

  // How many blocks the thread has looked up since they were last invalidated. One with code from several pages counts for each of them.
  // Doesn't count on once there are Enough: with code from many pages, that can take as long as a part of a frame.
  size_t NumCachedBlocks(size_t Enough) const {
    size_t Sum = 0;
    for (const auto& [Page, Entries] : CachedCodePages) {
      Sum += Entries.size();
      if (Sum >= Enough) {
        break;
      }
    }
    return Sum;
  }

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

  void ClearL2CacheNoLock();

  void CacheBlockMapping(uint64_t Address, const GuestToHostMap::BlockEntry& Entry, bool L1Only, const LookupCacheBaseLockToken&) {
    CacheBlockMappingNoLock(Address, Entry.CodePages(), Entry.HostCode, L1Only);
  }

  // The L1/L2 part of CacheBlockMapping (thread-local; protected against cross-thread invalidation by CodeInvalidationMutex).
  // With L1Only, nothing is added to L2. But if it has code for this address already, for example from the first step, that is replaced.
  void CacheHostCodeNoLock(uint64_t Address, uint64_t HostCode, bool L1Only) {
    // Do L1
    AddL1Entry(Address, HostCode);

    if (!DisableL2Cache()) {
      // Do ful map
      auto FullAddress = Address;
      Address = Address & (VirtualMemSize - 1);

      uint64_t PageOffset = Address & (0x0FFF);
      Address >>= 12;

      uintptr_t* Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      uint64_t LocalPagePointer = Pointers[Address];
      if (!LocalPagePointer) {
        if (L1Only) {
          return;
        }
        // We don't have a page pointer for this address
        if (!CommitPagePointer(Address)) [[unlikely]] {
          // The kernel has no memory for us. L1 and L3 have the block, that is enough.
          return;
        }

        // Allocate one now if we can
        uintptr_t NewPageBacking = AllocateBackingForPage();
        if (!NewPageBacking) {
          // Couldn't allocate, clear L2 and retry
          ClearL2CacheNoLock();
          CacheHostCodeNoLock(FullAddress, HostCode, false);
          return;
        }
        Pointers[Address] = NewPageBacking;
        LocalPagePointer = NewPageBacking;
      }

      // Add the new pointer to the page block
      auto BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);
      if (L1Only && BlockPointers[PageOffset].GuestCode != FullAddress) {
        return;
      }

      // This silently replaces existing mappings
      BlockPointers[PageOffset].GuestCode = FullAddress;
      BlockPointers[PageOffset].HostCode = HostCode;
    }
  }

  uintptr_t AllocateBackingForPage() {
    uintptr_t NewEnd = AllocateOffset + SIZE_PER_PAGE;

    if (NewEnd >= CODE_SIZE || !CommitPageMemory(NewEnd)) {
      // We ran out of block backing space. Need to clear the block cache and tell the JIT cores to clear their caches as well
      // Tell whatever is calling this that it needs to do it.
      return 0;
    }

    AllocateOffset = NewEnd;
    // From the end to the front, so that the used part is next to L1.
    return L1Pointer - NewEnd;
  }

  // Makes a part of the cache writable.
  static bool Commit(uintptr_t Ptr, size_t Size);
  // Makes the part of PagePointer writable that has the entry for this page.
  bool CommitPagePointer(size_t Page);
  // Makes the last Size bytes of PageMemory writable.
  bool CommitPageMemory(size_t Size);

  static constexpr size_t BLOOM_WORDS = 8; // 512 bits (64 bytes, shares one 128-byte cache line with CachedCodePages header)
  static constexpr size_t BLOOM_REBUILD_ERASE_THRESHOLD = 64;
  static constexpr size_t BLOOM_REBUILD_MAX_PAGES = 256;

  static constexpr uint64_t HashCachedPage(uint64_t Page) {
    Page ^= Page >> 30;
    Page *= 0xbf58476d1ce4e5b9ULL;
    Page ^= Page >> 27;
    return Page;
  }

  void MarkCachedPageBloom(uint64_t Page) {
    const uint64_t H = HashCachedPage(Page);
    CachedPageBloom[(H >> 6) & (BLOOM_WORDS - 1)] |= 1ULL << (H & 63);
    CachedPageBloom[(H >> 15) & (BLOOM_WORDS - 1)] |= 1ULL << ((H >> 9) & 63);
  }

  bool MayHaveCachedPage(uint64_t Page) const {
    const uint64_t H = HashCachedPage(Page);
    return ((CachedPageBloom[(H >> 6) & (BLOOM_WORDS - 1)] & (1ULL << (H & 63))) != 0) &&
           ((CachedPageBloom[(H >> 15) & (BLOOM_WORDS - 1)] & (1ULL << ((H >> 9) & 63))) != 0);
  }

  void ClearCachedPageBloom() {
    CachedPageBloom.fill(0);
    CachedPageBloomErases = 0;
  }

  void RebuildCachedPageBloom() {
    ClearCachedPageBloom();
    for (const auto& [Page, Entries] : CachedCodePages) {
      MarkCachedPageBloom(Page);
    }
  }

  void NoteCachedPageErased(size_t Count) {
    if (CachedCodePages.empty()) {
      ClearCachedPageBloom();
      return;
    }
    CachedPageBloomErases += Count;
    if (CachedPageBloomErases >= BLOOM_REBUILD_ERASE_THRESHOLD && CachedCodePages.size() <= BLOOM_REBUILD_MAX_PAGES) {
      RebuildCachedPageBloom();
    }
  }

  bool InsertCachedCodePage(uint64_t Page, uint64_t Address) {
    auto [It, Inserted] = CachedCodePages.try_emplace(Page);
    if (Inserted) {
      MarkCachedPageBloom(Page);
    }
    return It->second.insert(Address).second;
  }

  // Maps from a page index to all blocks in the page that have at some point been fetched into L1/L2.
  // Kept adjacent to CachedPageBloom on a 128-byte boundary so single-page invalidation misses check
  // both empty() and the 512-bit Bloom filter within one cache line without touching heap buckets.
  alignas(128) fextl::robin_map<uint64_t, fextl::robin_set<uint64_t>> CachedCodePages;
  std::array<uint64_t, BLOOM_WORDS> CachedPageBloom {};
  size_t CachedPageBloomErases {};
  // Some of CachedCodePages are only listed, to be looked up by RetargetCarriedCode
  bool RetargetPending {};

  uintptr_t PagePointer;
  uintptr_t PageMemory;
  uintptr_t L1Pointer;
  uintptr_t L1PointerMask;

  size_t TotalCacheSize;

  constexpr static size_t CODE_SIZE = 128 * 1024 * 1024;
  constexpr static size_t SIZE_PER_PAGE = FEXCore::Utils::FEX_PAGE_SIZE * sizeof(LookupCacheEntry);
  constexpr static size_t MIN_L1_SIZE = MIN_L1_SETS * sizeof(L1Set);
  constexpr static size_t MAX_L1_SIZE = MAX_L1_SETS * sizeof(L1Set);

  size_t AllocateOffset {};

  // What is writable of PagePointer and of PageMemory. One part of PagePointer is for 512 MB of guest memory, so most threads use two or
  // three. The first MIN_PAGE_MEMORY_COMMIT bytes of PageMemory are for eight guest pages with code.
  constexpr static size_t PAGE_POINTER_COMMIT = 1024 * 1024;
  constexpr static size_t MIN_PAGE_MEMORY_COMMIT = 8 * SIZE_PER_PAGE;
  fextl::vector<bool> PagePointerCommitted;
  size_t PageMemoryCommitted {};
  // What is writable of the L1. This doesn't get smaller when the L1 shrinks.
  size_t L1Committed {};

  FEXCore::Context::ContextImpl* ctx;
  uint64_t VirtualMemSize {};

  uint64_t L2L3CacheHits {};
  // Lookups since the last change of the size where the block was missing because others took its place in L1
  size_t NumReplaced {};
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
  FEX_CONFIG_OPT(DynamicL1CacheDecreaseCountHeuristic, DYNAMICL1CACHEDECREASECOUNTHEURISTIC);

  FEX_CONFIG_OPT(DynamicL1Cache, DYNAMICL1CACHE);
  FEX_CONFIG_OPT(DisableL2Cache, DISABLEL2CACHE);
};
} // namespace FEXCore
