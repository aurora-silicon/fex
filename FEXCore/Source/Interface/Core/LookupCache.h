// SPDX-License-Identifier: MIT
#pragma once
#include "Interface/Context/Context.h"
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/SpinWaitLock.h>
#include <FEXCore/Utils/WritePriorityMutex.h>

#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/memory_resource.h>
#include <FEXCore/fextl/robin_map.h>
#include <FEXCore/fextl/robin_set.h>
#include <FEXCore/fextl/set.h>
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
  // Only constructible by GuestToHostMap, which has locked Mutex already
  friend struct GuestToHostMap;
  LookupCacheWriteLockToken(FEXCore::Utils::WritePriorityMutex::Mutex& Mutex)
    : Lock {Mutex, std::adopt_lock} {}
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

// Process-wide tracker for guest RIPs that repeatedly trigger inline-SMC invalidation.
// Owned by SharedCodeBufferManager and shared across all CodeBuffer generations so hot-mutated
// stubs remain graduated to LiteralLiveSMC/LiveSMCDisp across CodeBuffer turnovers, while still
// being purged on range invalidation (munmap/mprotect/VirtualProtect/FlushInstructionCache) or
// full code-cache clears.
struct HotSMCMutationTracker {
  static constexpr uint16_t HOT_THRESHOLD = 2;
  static constexpr size_t MAX_ENTRIES = 1'048'576;
  static constexpr size_t BLOOM_WORDS = 32768; // 256 KiB = 2,097,152 bits (2^15 words x 64 bits)
  static_assert((BLOOM_WORDS & (BLOOM_WORDS - 1)) == 0, "BLOOM_WORDS must be a power of two");

  static constexpr uint64_t HashRIP(uint64_t RIP) {
    RIP ^= RIP >> 30;
    RIP *= 0xbf58476d1ce4e5b9ULL;
    RIP ^= RIP >> 27;
    RIP *= 0x94d049bb133111ebULL;
    RIP ^= RIP >> 31;
    return RIP;
  }

  // Lock ordering: always acquire after CodeInvalidationMutex and GuestToHostMap::Lock (or after
  // SharedCodeBufferManager::LatestMutex in LockBeforeFork). Never acquire any other lock inside.
  mutable FEXCore::ForkableSharedMutex Mutex {};

  // Bloom backing array is lazily allocated once on the first hot RIP and never freed until
  // destruction (only zeroed in-place under unique Mutex), so lock-free MayBeHot() readers can
  // safely dereference the acquire-loaded pointer without holding Mutex.
  using BloomArray = std::array<std::atomic<uint64_t>, BLOOM_WORDS>;
  fextl::unique_ptr<BloomArray> BloomStorage;
  std::atomic<const std::atomic<uint64_t>*> BloomPtr {nullptr};
  std::atomic<bool> HasHotRIPs {false};
  std::atomic<uint32_t> TrackedCount {0};

  fextl::robin_map<uint64_t, uint16_t> Counts;
  fextl::map<uint64_t, fextl::vector<uint64_t>> PageToRIPs;
  size_t HotCount {};
  size_t EvictCursor {};

  void EnsureBloomAllocatedLocked() {
    if (!BloomStorage) {
      auto Storage = fextl::make_unique<BloomArray>();
      for (auto& Word : *Storage) {
        Word.store(0, std::memory_order_relaxed);
      }
      BloomStorage = std::move(Storage);
      BloomPtr.store(BloomStorage->data(), std::memory_order_release);
    }
  }

  void MarkBloomLocked(uint64_t RIP) {
    EnsureBloomAllocatedLocked();
    const uint64_t H = HashRIP(RIP);
    (*BloomStorage)[(H >> 6) & (BLOOM_WORDS - 1)].fetch_or(1ULL << (H & 63), std::memory_order_release);
    (*BloomStorage)[(H >> 27) & (BLOOM_WORDS - 1)].fetch_or(1ULL << ((H >> 21) & 63), std::memory_order_release);
  }

  void ClearBloomLocked() {
    if (BloomStorage) {
      for (auto& Word : *BloomStorage) {
        Word.store(0, std::memory_order_release);
      }
    }
  }

  bool MayBeHot(uint64_t RIP) const {
    if (!HasHotRIPs.load(std::memory_order_acquire)) {
      return false;
    }
    const auto* Bloom = BloomPtr.load(std::memory_order_acquire);
    if (!Bloom) {
      return false;
    }
    const uint64_t H = HashRIP(RIP);
    return ((Bloom[(H >> 6) & (BLOOM_WORDS - 1)].load(std::memory_order_acquire) & (1ULL << (H & 63))) != 0) &&
           ((Bloom[(H >> 27) & (BLOOM_WORDS - 1)].load(std::memory_order_acquire) & (1ULL << ((H >> 21) & 63))) != 0);
  }

  bool IsHot(uint64_t RIP) const {
    if (!MayBeHot(RIP)) {
      return false;
    }
    std::shared_lock lk {Mutex};
    auto It = Counts.find(RIP);
    return It != Counts.end() && It->second >= HOT_THRESHOLD;
  }

  uint16_t GetMutationCount(uint64_t RIP) const {
    if (TrackedCount.load(std::memory_order_acquire) == 0) {
      return 0;
    }
    std::shared_lock lk {Mutex};
    auto It = Counts.find(RIP);
    return It != Counts.end() ? It->second : 0;
  }

  void RecordMutation(uint64_t EntryRIP);
  void InvalidateRange(uint64_t Start, uint64_t Length);
  void Clear();

#ifndef _WIN32
  void LockBeforeFork() {
    Mutex.lock();
  }
  void UnlockAfterFork(bool Child) {
    if (Child) {
      Mutex.StealAndDropActiveLocks();
    } else {
      Mutex.unlock();
    }
  }
#endif
};

struct DeferredLookupCacheCleanup {
  fextl::vector<fextl::robin_map<uint64_t, fextl::robin_set<uint64_t>>> OldMaps;
  fextl::vector<fextl::robin_set<uint64_t>> OldSets;
};

struct GuestToHostMap {
  // Isolate Lock on its own 128-byte cache line (Apple Silicon / ARM64) to avoid
  // false sharing with BlockLinks_mbr and lookup tables.
  alignas(128) FEXCore::Utils::WritePriorityMutex::Mutex Lock {};

  // How many threads are waiting to change the tables. Lock itself doesn't tell as long as they only spin. On a cache line of its own, as
  // SurvivorSearch reads this after each block.
  alignas(128) uint32_t WaitingWriters {};

  // Dedicated mutex for BlockLinks so ExitFunctionLink only needs a shared read lock
  // on Lock (never blocking concurrent L3 lookup readers).
  // Lock ordering: always acquire Lock before BlockLinksLock when both are held.
  alignas(128) std::mutex BlockLinksLock {};

  [[nodiscard]]
  LookupCacheWriteLockToken AcquireWriteLock() {
    if (!Lock.try_lock()) {
      std::atomic_ref Waiting(WaitingWriters);
      Waiting.fetch_add(1, std::memory_order_relaxed);
      Lock.lock();
      Waiting.fetch_sub(1, std::memory_order_relaxed);
    }
    return LookupCacheWriteLockToken {Lock};
  }

  [[nodiscard]]
  LookupCacheReadLockToken AcquireReadLock() {
    return LookupCacheReadLockToken {Lock};
  }

  // For reading the tables for longer than it takes to look something up. While a thread waits to change them, others can't look up blocks
  // either. After some microseconds it goes to sleep, and then the others also have to wait until it runs again. If that happens in each
  // step of a long search, threads that look up blocks hardly get on until the search is over. So such a step should end as soon as
  // HasWaitingWriters says so, and the next one lets these threads go first. That is only for a short time, as there may always be one.
  bool HasWaitingWriters() {
    return std::atomic_ref(WaitingWriters).load(std::memory_order_relaxed) != 0;
  }

  [[nodiscard]]
  LookupCacheReadLockToken AcquireReadLockAfterWriters() {
    FEXCore::Utils::SpinWaitLock::Wait(&WaitingWriters, 0U, std::chrono::microseconds {20});
    return AcquireReadLock();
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
  alignas(128) fextl::unique_ptr<fextl::pmr::named_monotonic_page_buffer_resource> BlockLinks_mbr;
  using BlockLinksMapType = std::pmr::map<BlockLinkTag, FEXCore::Context::BlockDelinkerFunc>;
  fextl::unique_ptr<std::pmr::polymorphic_allocator<std::byte>> BlockLinks_pma;
  BlockLinksMapType* BlockLinks;
  std::atomic<bool> HasBlockLinks {false};

  // Calls Work for the next links, Count at most, and returns whether there are more. Last is the last one so far. BlockLinks can change
  // from one call to the next, so its place is looked up again.
  bool ForNextLinks(std::optional<BlockLinkTag>& Last, size_t Count, auto&& Work) {
    std::lock_guard lk(BlockLinksLock);
    auto It = Last ? BlockLinks->upper_bound(*Last) : BlockLinks->begin();
    for (; Count && It != BlockLinks->end(); --Count, ++It) {
      Last = It->first;
      Work(It->first, It->second);
    }
    return It != BlockLinks->end();
  }

  struct BlockEntry {
    uint64_t HostCode;

  private:
    // The common one-page mapping needs no page allocation under the map lock.
    // Sharing InlinePage and OtherPages in a union keeps BlockEntry at 32 bytes
    // (down from 48 bytes), improving L3 BlockList cache-line density.
    union {
      uint64_t InlinePage;
      uint64_t* OtherPages;
    };

  public:
    // Start of the compiled block this entry is in (0 if untracked, e.g. thunks).
    uint64_t BlockBegin {};

  private:
    uint32_t PageCount {};

  public:
    // Set by the first L3 lookup that finds this entry, see MarkUsed.
    mutable uint8_t Used {};
    // The code counts how often it is entered, see Frontend::Decoder::UnitKind. No exit gets linked to it, as it is soon replaced or
    // never entered again, and it is never reused (no BlockRecord is added in Blocks).
    bool Counted {};

    BlockEntry(uint64_t Host, std::span<const uint64_t> Pages, uint64_t Begin, bool Counted = false)
      : HostCode {Host}
      , InlinePage {0}
      , BlockBegin {Begin}
      , PageCount {static_cast<uint32_t>(Pages.size())}
      , Counted {Counted} {
      LOGMAN_THROW_A_FMT(Pages.size() <= std::numeric_limits<uint32_t>::max(), "Too many code pages for BlockEntry");
      if (PageCount == 1) {
        InlinePage = Pages.front();
      } else if (PageCount > 1) {
        OtherPages = static_cast<uint64_t*>(FEXCore::Allocator::aligned_alloc(alignof(uint64_t), Pages.size_bytes()));
        std::copy(Pages.begin(), Pages.end(), OtherPages);
      }
    }

    ~BlockEntry() {
      if (PageCount > 1) {
        FEXCore::Allocator::aligned_free(OtherPages);
      }
    }

    BlockEntry(const BlockEntry&) = delete;
    BlockEntry& operator=(const BlockEntry&) = delete;

    BlockEntry(BlockEntry&& Other) noexcept
      : HostCode {Other.HostCode}
      , BlockBegin {Other.BlockBegin}
      , PageCount {Other.PageCount}
      , Used {Other.Used}
      , Counted {Other.Counted} {
      if (PageCount > 1) {
        OtherPages = Other.OtherPages;
        Other.OtherPages = nullptr;
        Other.PageCount = 0;
      } else {
        InlinePage = Other.InlinePage;
      }
    }

    BlockEntry& operator=(BlockEntry&& Other) noexcept {
      if (this == &Other) {
        return *this;
      }
      if (PageCount > 1) {
        FEXCore::Allocator::aligned_free(OtherPages);
      }
      HostCode = Other.HostCode;
      BlockBegin = Other.BlockBegin;
      PageCount = Other.PageCount;
      Used = Other.Used;
      Counted = Other.Counted;
      if (PageCount > 1) {
        OtherPages = Other.OtherPages;
        Other.OtherPages = nullptr;
        Other.PageCount = 0;
      } else {
        InlinePage = Other.InlinePage;
      }
      return *this;
    }

    // Build the view on demand. Inserting or erasing another mapping can move the inline value.
    std::span<const uint64_t> CodePages() const {
      return {PageCount <= 1 ? &InlinePage : OtherPages, PageCount};
    }

    // A thread found this entry in L3: it runs code that a cache miss brought back, so it is likely to run again. Readers set it
    // concurrently.
    void MarkUsed() const {
      if (std::atomic_ref Flag(Used); !Flag.load(std::memory_order_relaxed)) {
        Flag.store(1, std::memory_order_relaxed);
      }
    }
  };
  static_assert(sizeof(BlockEntry) == 32);

  // How a block got into this generation
  enum class BlockOrigin : uint8_t {
    // Compiled or loaded from the disk cache: it ran once, which says little about whether it will run again.
    New,
    // Copied from the previous generation on demand: it ran again after a code buffer turnover.
    Reused,
    // Copied from the previous generation by ContextImpl::CarrySurvivingBlocks, before anything asked for it.
    Carried,
    // Compiled from an inline-SMC checked range. Preserved across single-block invalidations within a generation
    // and lazily reusable after retirement, but excluded from eager CarrySurvivingBlocks so surviving sibling
    // blocks on inline-SMC pages cannot fill the next generation's carry budget and accelerate turnovers.
    InlineSMC,
  };

  using ValidateSpan = FEXCore::Context::ValidateSpan;
  using GuestByteReaderFn = size_t (*)(void* Dst, const void* Src, size_t Size);

  static constexpr size_t MAX_SMC_VARIANTS_PER_RIP = 4;
  static constexpr size_t MAX_TOTAL_SMC_VARIANTS = 131'072;
  static constexpr size_t MAX_SMC_VARIANT_SPANS = 8;
  static constexpr uint16_t HOT_MUTATED_SMC_THRESHOLD = HotSMCMutationTracker::HOT_THRESHOLD;
  static constexpr size_t MAX_SMC_MUTATION_ENTRIES = HotSMCMutationTracker::MAX_ENTRIES;
  static constexpr size_t SMC_VARIANT_BLOOM_WORDS = 8192; // 64 KiB = 524,288 bits (2^13 words x 64 bits)
  static_assert((SMC_VARIANT_BLOOM_WORDS & (SMC_VARIANT_BLOOM_WORDS - 1)) == 0, "SMC_VARIANT_BLOOM_WORDS must be a power of two");

  // A compiled block: its host code [Begin, Begin + Size) and every guest entry point into it.
  struct BlockRecord {
    uint64_t Size;
    fextl::vector<uint64_t> Entries;
    BlockOrigin Origin {};
    uint64_t UnitEntryRIP {};
    fextl::vector<ValidateSpan> ValidateSpans {};
    bool HasLiveSMCCandidate {};
  };

  // Parked single-entry, single-page inline-SMC variant kept for fast reactivation when guest code toggles back.
  struct SMCVariant {
    uint64_t UnitEntryRIP {};
    uint64_t BlockBegin {};
    uint64_t HostCode {};
    uint64_t Size {};
    uint64_t CodePage {};
    fextl::vector<ValidateSpan> ValidateSpans {};
    bool HasLiveSMCCandidate {};
  };

  static constexpr uint64_t HashSMCRIP(uint64_t RIP) {
    RIP ^= RIP >> 30;
    RIP *= 0xbf58476d1ce4e5b9ULL;
    RIP ^= RIP >> 27;
    RIP *= 0x94d049bb133111ebULL;
    RIP ^= RIP >> 31;
    return RIP;
  }

  fextl::robin_map<uint64_t, fextl::vector<SMCVariant>> SMCVariants;
  fextl::map<uint64_t, fextl::robin_set<uint64_t>> SMCVariantCodePages;
  size_t TotalSMCVariants {};
  size_t SMCVariantEvictCursor {};
  std::atomic<uint32_t> TotalSMCVariantsAtomic {};
  // Lazily allocated once on first parked variant and never freed until ~GuestToHostMap()
  // (zeroed in-place by ClearSMCVariantBloom) so lock-free MayHaveSMCVariant() readers are UAF-free.
  using SMCVariantBloomArray = std::array<std::atomic<uint64_t>, SMC_VARIANT_BLOOM_WORDS>;
  fextl::unique_ptr<SMCVariantBloomArray> SMCVariantBloomStorage;
  std::atomic<const std::atomic<uint64_t>*> SMCVariantBloomPtr {nullptr};

  // Process-wide hot-mutated inline-SMC tracker (shared across CodeBuffer generations when created
  // by SharedCodeBufferManager, or private to this map in standalone tests).
  fextl::shared_ptr<HotSMCMutationTracker> HotSMC;

  void EnsureSMCVariantBloomAllocated() {
    if (!SMCVariantBloomStorage) {
      auto Storage = fextl::make_unique<SMCVariantBloomArray>();
      for (auto& Word : *Storage) {
        Word.store(0, std::memory_order_relaxed);
      }
      SMCVariantBloomStorage = std::move(Storage);
      SMCVariantBloomPtr.store(SMCVariantBloomStorage->data(), std::memory_order_release);
    }
  }

  void MarkSMCVariantBloom(uint64_t RIP) {
    EnsureSMCVariantBloomAllocated();
    const uint64_t H = HashSMCRIP(RIP);
    (*SMCVariantBloomStorage)[(H >> 6) & (SMC_VARIANT_BLOOM_WORDS - 1)].fetch_or(1ULL << (H & 63), std::memory_order_release);
    (*SMCVariantBloomStorage)[(H >> 25) & (SMC_VARIANT_BLOOM_WORDS - 1)].fetch_or(1ULL << ((H >> 19) & 63), std::memory_order_release);
  }

  void ClearSMCVariantBloom() {
    if (SMCVariantBloomStorage) {
      for (auto& Word : *SMCVariantBloomStorage) {
        Word.store(0, std::memory_order_release);
      }
    }
  }

  bool MayHaveSMCVariant(uint64_t RIP) const {
    if (TotalSMCVariantsAtomic.load(std::memory_order_acquire) == 0) {
      return false;
    }
    const auto* Bloom = SMCVariantBloomPtr.load(std::memory_order_acquire);
    if (!Bloom) {
      return false;
    }
    const uint64_t H = HashSMCRIP(RIP);
    return ((Bloom[(H >> 6) & (SMC_VARIANT_BLOOM_WORDS - 1)].load(std::memory_order_acquire) & (1ULL << (H & 63))) != 0) &&
           ((Bloom[(H >> 25) & (SMC_VARIANT_BLOOM_WORDS - 1)].load(std::memory_order_acquire) & (1ULL << ((H >> 19) & 63))) != 0);
  }

  bool MayHaveHotMutatedSMCRIP(uint64_t RIP) const {
    return HotSMC && HotSMC->MayBeHot(RIP);
  }

  bool IsHotMutatedSMCRIP(uint64_t RIP) const {
    return HotSMC && HotSMC->IsHot(RIP);
  }

  uint16_t GetSMCMutationCount(uint64_t RIP) const {
    return HotSMC ? HotSMC->GetMutationCount(RIP) : 0;
  }

  static bool MatchesLiveGuestBytes(uint64_t UnitEntryRIP, std::span<const ValidateSpan> Spans, bool Is64BitMode,
                                    GuestByteReaderFn CopyGuestBytes = &FEXCore::FaultSafeGuestRead::CopyGuestBytes);
  static void FlushDeferredICache(std::span<void* const> Addrs);

  void RecordSMCMutationLocked(uint64_t EntryRIP, const LookupCacheWriteLockToken&);
  void ParkSMCVariantLocked(uint64_t BlockBegin, BlockRecord& Record, uint64_t HostCode, uint64_t CodePage,
                            const LookupCacheWriteLockToken&);
  void EraseSMCVariantsForRIPLocked(uint64_t UnitEntryRIP, const LookupCacheWriteLockToken&);
  void EraseSMCVariantsForPagesLocked(uint64_t StartPage, uint64_t EndPage, const LookupCacheWriteLockToken&);
  void ClearSMCVariantsLocked(const LookupCacheWriteLockToken&);
  bool TryActivateSpecificSMCVariantLocked(uint64_t EntryRIP, uint64_t MatchedBlockBegin, const LookupCacheWriteLockToken& lk,
                                           uint64_t& OutHostCode, uint64_t& OutCodePage,
                                           fextl::vector<void*>* DeferredICacheFlushes = nullptr);

  enum class SingleInlineSMCInvalidateResult : uint8_t {
    Invalidated,
    AlreadyGone,
    NeedsExclusive,
  };

  SingleInlineSMCInvalidateResult TryInvalidateSingleInlineSMCLocked(uint64_t EntryRIP, uint64_t FailingRIP, uint64_t HostBlockBegin,
                                                                     const LookupCacheWriteLockToken& lk, uintptr_t& OutLiveFailingHostCode,
                                                                     fextl::vector<void*>* DeferredICacheFlushes = nullptr);

  fextl::robin_map<uint64_t, BlockEntry> BlockList;

  fextl::map<uint64_t, fextl::vector<uint64_t>> CodePages;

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
  fextl::robin_map<uint64_t, BlockRecord> ReuseBlocks;
  // Set while the exits of the reuse blocks can still be linked (see Retire). These branches are relative, so they would lead a copy to the
  // wrong place. LinkedExits tells which ones to undo in it. Without that, no block can be reused yet.
  bool ReuseBlocksLinked {};

  struct LinkedExit {
    uint64_t Address;
    uint64_t Target;
    FEXCore::Context::BlockDelinkerFunc Delinker;
  };
  // The linked exits in address order: the exits of a block are the ones within its host code. SurvivorSearch lists them, and with the
  // links frozen, no other exit of this generation is linked after that. Some may be severed already, but doing that twice is harmless.
  // It stays until LinksSevered. Protected by Lock.
  std::optional<fextl::vector<LinkedExit>> LinkedExits;

  auto LinkedExitsWithin(uint64_t Begin, uint64_t Size) const {
    return std::ranges::subrange(std::ranges::lower_bound(*LinkedExits, Begin, {}, &LinkedExit::Address),
                                 std::ranges::lower_bound(*LinkedExits, Begin + Size, {}, &LinkedExit::Address));
  }

  // CodePages when this generation was retired. A thread can be in a loop in that code for as long as this generation exists,
  // and its links stay until they are severed.
  fextl::map<uint64_t, fextl::vector<uint64_t>> RetiredCodePages;

  // A thread can still return to an unchecked page of a multi-page unit dropped by InvalidateBlock. Keep those pages across
  // retirement, separately from the entry lists so Retire can move the whole CodePages tree under the exclusive lock.
  fextl::set<uint64_t> DroppedCodePages;

  struct ReusableBlock {
    uint64_t Begin;
    uint64_t Size;
    // Guest entry point and its host code in the retired generation
    fextl::vector<std::pair<uint64_t, uint64_t>> Entries;
    fextl::vector<uint64_t> CodePages;
    // From TakeReusableBlock: the links to undo in the copy
    fextl::vector<LinkedExit> Links {};
    BlockOrigin Origin {};
    uint64_t UnitEntryRIP {};
    fextl::vector<ValidateSpan> ValidateSpans {};
    bool HasLiveSMCCandidate {};
  };

  explicit GuestToHostMap(fextl::shared_ptr<HotSMCMutationTracker> SharedHotSMC = nullptr);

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

  void SeverLinksTo(uint64_t Address, fextl::vector<void*>* DeferredICacheFlushes = nullptr) {
    if (!HasBlockLinks.load(std::memory_order_acquire)) {
      return;
    }
    std::lock_guard LinksLk(BlockLinksLock);
    if (!BlockLinks->empty()) {
      for (auto it = BlockLinks->lower_bound({Address, nullptr});
           it != BlockLinks->end() && it->first.GuestDestination == Address;
           it = BlockLinks->erase(it)) {
        if (DeferredICacheFlushes) {
          if (void* Patched = it->second(it->first.HostLink, false)) {
            DeferredICacheFlushes->push_back(Patched);
          }
        } else {
          it->second(it->first.HostLink, true);
        }
      }
      if (BlockLinks->empty()) {
        HasBlockLinks.store(false, std::memory_order_release);
      }
    }
  }

  bool Erase(uint64_t Address, const LookupCacheWriteLockToken&, bool UpdateCarriedStorage = true,
             fextl::vector<void*>* DeferredICacheFlushes = nullptr) {
    // Sever any links to this block
    SeverLinksTo(Address, DeferredICacheFlushes);

    // Remove from CarriedSnapshot if present (only under exclusive CodeInvalidationMutex).
    if (UpdateCarriedStorage && CarriedStorage) {
      if (auto It = CarriedStorage->Entries.find(Address); It != CarriedStorage->Entries.end()) {
        CarriedStorage->TombstoneEntry(Address, It->second);
        CarriedStorage->Entries.erase(It);
        ++CarriedStorage->MutationGen;
      }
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

      // A page can have both a dropped unit and live or reusable entries. Consume all of them on the same write.
      if (!DroppedCodePages.empty()) {
        auto It = DroppedCodePages.lower_bound(StartPage);
        while (It != DroppedCodePages.end() && *It <= EndPage) {
          HadEntries = true;
          It = DroppedCodePages.erase(It);
        }
      }

      if (StartPage == EndPage) {
        if (auto it = CodePages.find(StartPage); it != CodePages.end()) {
          HadEntries = true;
          if (Snap) {
            Snap->ErasePage(StartPage);
          }
          for (const auto& Entry : it->second) {
            Erase(Entry, lk, true, &DeferredICacheFlushes);
          }
          CodePages.erase(it);
        }

        if (!RetiredCodePages.empty()) {
          if (auto it = RetiredCodePages.find(StartPage); it != RetiredCodePages.end()) {
            HadEntries = true;
            for (const auto& Entry : it->second) {
              SeverLinksTo(Entry);
              ReuseBlockList.erase(Entry);
            }
            RetiredCodePages.erase(it);
          }
        }
      } else {
        auto lower = CodePages.lower_bound(StartPage);
        auto upper = CodePages.upper_bound(EndPage);
        HadEntries |= lower != upper;

        for (auto it = lower; it != upper; it++) {
          if (Snap) {
            Snap->ErasePage(it->first);
          }
          for (const auto& Entry : it->second) {
            Erase(Entry, lk, true, &DeferredICacheFlushes);
          }
        }
        CodePages.erase(lower, upper);

        // Retired blocks of these pages must not be reused or linked to either.
        if (!RetiredCodePages.empty()) {
          lower = RetiredCodePages.lower_bound(StartPage);
          upper = RetiredCodePages.upper_bound(EndPage);
          HadEntries |= lower != upper;
          for (auto it = lower; it != upper; it++) {
            for (const auto& Entry : it->second) {
              SeverLinksTo(Entry);
              ReuseBlockList.erase(Entry);
            }
          }
          RetiredCodePages.erase(lower, upper);
        }
      }

      if (!SMCVariantCodePages.empty()) {
        EraseSMCVariantsForPagesLocked(StartPage, EndPage, lk);
      }
    }

    if (!DeferredICacheFlushes.empty()) {
      FlushDeferredICache(DeferredICacheFlushes);
    }

    if (HotSMC) {
      HotSMC->InvalidateRange(Start, Length);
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
              SeverLinksTo(Entry, &DeferredICacheFlushes);
              EntryMap.erase(Entry);
            }
            OutEntries.push_back(Entry);
          }
          // If a dropped unit spanned multiple pages, any of its pages (including FailingRIP's page when a
          // basic block starts on a write-trapped page and runs into an inline-checked page) may be write-trapped.
          // Record all pages of a multi-page unit so a subsequent write to any of them still
          // counts as a code drop and clears threads' call-return stacks even if no live entries remain on that page.
          const bool MultiPage = LocalPages.size() > 1;
          for (const auto PageIdx : LocalPages) {
            if (auto PageIt = PageMap.find(PageIdx); PageIt != PageMap.end()) {
              PruneFromVector(PageIt->second, LocalEntries);
              if (IsLive && PageIt->second.empty()) {
                if (Snap) {
                  Snap->ErasePage(PageIdx);
                }
                PageMap.erase(PageIt);
              }
            }
            if (MultiPage) {
              DroppedCodePages.emplace(PageIdx);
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
          const bool CanPark = IsLive && RecordIt->second.Origin == BlockOrigin::InlineSMC &&
                               !RecordIt->second.ValidateSpans.empty() && RecordIt->second.UnitEntryRIP != 0 &&
                               RecordIt->second.Entries.size() == 1;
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
          if (IsLive && !LocalEntries.empty()) {
            const uint64_t MutatedRIP = RecordIt->second.UnitEntryRIP ? RecordIt->second.UnitEntryRIP : (ExtraRIP ? ExtraRIP : EntryRIP);
            if (CanPark && LocalEntries.size() == 1 && LocalPages.size() == 1 && LiveEntryPairs.size() == 1 &&
                LiveEntryPairs[0].first == RecordIt->second.UnitEntryRIP && FullPages.size() == 1 &&
                FullPages[0] == (RecordIt->second.UnitEntryRIP & FEXCore::Utils::FEX_PAGE_MASK)) {
              ParkSMCVariantLocked(BlockBegin, RecordIt->second, LiveEntryPairs[0].second, FullPages[0], lk);
            }
            RecordSMCMutationLocked(MutatedRIP, lk);
          }
          RecordMap.erase(RecordIt);
          DropEntries(LocalEntries, LocalPages);
        };

        auto DropByRIP = [&](uint64_t TargetRIP) {
          auto It = EntryMap.find(TargetRIP);
          if (It == EntryMap.end()) {
            if (IsLive && !FunctionStarts.empty()) {
              FunctionStarts.erase(TargetRIP);
            }
            return;
          }

          const uint64_t BlockBegin = It->second.BlockBegin;
          // When HostBlockBegin is known and the live mapping already points at a different compiled
          // unit (e.g. another thread already invalidated HostBlockBegin and recompiled the updated
          // guest code), preserve the newer replacement unit. Stale ReuseBlockList entries from older
          // generations are still dropped.
          if (IsLive && HostBlockBegin != 0 && BlockBegin != 0 && BlockBegin != HostBlockBegin) {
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
        InvalidateTable(ReuseBlockList, ReuseBlocks, RetiredCodePages, false);
      }
      if (ReuseBlocksLinked) {
        SeverLinksTo(EntryRIP, &DeferredICacheFlushes);
        if (FailingRIP != EntryRIP) {
          SeverLinksTo(FailingRIP, &DeferredICacheFlushes);
        }
      }
    }

    if (!DeferredICacheFlushes.empty()) {
      FlushDeferredICache(DeferredICacheFlushes);
    }
    return Invalidated;
  }

  void SeverUnseveredLinksTo(std::span<const uint64_t> Entries) {
    fextl::vector<void*> DeferredICacheFlushes;
    {
      auto lk = AcquireWriteLock();
      if (!ReuseBlocksLinked) {
        return;
      }
      for (const auto Entry : Entries) {
        SeverLinksTo(Entry, &DeferredICacheFlushes);
      }
    }
    if (!DeferredICacheFlushes.empty()) {
      FlushDeferredICache(DeferredICacheFlushes);
    }
  }

  static bool HasValidatableInlineSMCSpans(const BlockRecord& Record) {
    return Record.Origin == BlockOrigin::InlineSMC && Record.UnitEntryRIP != 0 && !Record.ValidateSpans.empty() &&
           Record.ValidateSpans.size() <= MAX_SMC_VARIANT_SPANS;
  }

  // Returns true if HostBlockBegin (or a matching/untracked live or reusable entry for EntryRIP / FailingRIP)
  // is still present in this generation's tables and requires exclusive InvalidateBlock().
  bool IsBlockPresent(uint64_t EntryRIP, uint64_t FailingRIP, uint64_t HostBlockBegin, const LookupCacheReadLockToken&) const {
    if (ReuseBlocksLinked) {
      return true;
    }
    if (HostBlockBegin != 0 && (Blocks.contains(HostBlockBegin) || ReuseBlocks.contains(HostBlockBegin))) {
      return true;
    }

    auto LiveMatches = [&](uint64_t TargetRIP) {
      auto It = BlockList.find(TargetRIP);
      if (It == BlockList.end()) {
        return false;
      }
      const uint64_t BlockBegin = It->second.BlockBegin;
      return HostBlockBegin == 0 || BlockBegin == 0 || BlockBegin == HostBlockBegin;
    };

    if (LiveMatches(EntryRIP) || (FailingRIP != EntryRIP && LiveMatches(FailingRIP))) {
      return true;
    }

    if (!ReuseBlockList.empty()) {
      auto ReuseMatches = [&](uint64_t TargetRIP) {
        auto It = ReuseBlockList.find(TargetRIP);
        if (It == ReuseBlockList.end()) {
          return false;
        }
        const uint64_t BlockBegin = It->second.BlockBegin;
        if (HostBlockBegin == 0 || BlockBegin == 0 || BlockBegin == HostBlockBegin) {
          return true;
        }
        // Retired InlineSMC blocks with validatable spans are checked against live guest bytes
        // before reuse in ReuseRetiredBlock(), so an older generation's block with a different
        // HostBlockBegin cannot resurrect stale code after a newer generation's block mutates.
        // Span-less InlineSMC blocks (e.g. multi-block units or SMCChecks=full) are reused
        // without pre-validation, so keep them visible here to be cleaned by InvalidateBlock().
        auto RecIt = ReuseBlocks.find(BlockBegin);
        return RecIt == ReuseBlocks.end() || !HasValidatableInlineSMCSpans(RecIt->second);
      };
      if (ReuseMatches(EntryRIP) || (FailingRIP != EntryRIP && ReuseMatches(FailingRIP))) {
        return true;
      }
    }

    return false;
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
    Blocks.insert_or_assign(Begin, BlockRecord {Size, std::move(Entries), Origin, UnitEntryRIP, std::move(ValidateSpans),
                                                HasLiveSMCCandidate});
  }

  enum class ReusableBlockPeekKind : uint8_t {
    Absent,
    ReadyToTake,
    ValidateInlineSMC,
  };

  struct ReusableBlockPeek {
    ReusableBlockPeekKind Kind {ReusableBlockPeekKind::Absent};
    uint64_t BlockBegin {};
    uint64_t UnitEntryRIP {};
    std::array<ValidateSpan, MAX_SMC_VARIANT_SPANS> Spans {};
    uint8_t SpanCount {};
    bool HasLiveSMCCandidate {};

    std::span<const ValidateSpan> View() const {
      return {Spans.data(), SpanCount};
    }
  };

  // Peeks whether Address has a reusable retired block under ReadLock so misses and stale
  // spanned InlineSMC blocks avoid taking ReuseSource's WriteLock or allocating in the new
  // CodeBuffer. Span-less InlineSMC units (e.g. multi-block functions or SMCChecks=full) return
  // ReadyToTake and rely on their own inline ValidateCode on execution.
  ReusableBlockPeek PeekReusableBlock(uint64_t Address, const LookupCacheReadLockToken&) const {
    if (ReuseBlocksLinked && !LinkedExits) {
      return {};
    }
    auto It = ReuseBlockList.find(Address);
    if (It == ReuseBlockList.end() || It->second.Counted || !It->second.BlockBegin) {
      return {};
    }
    auto Record = ReuseBlocks.find(It->second.BlockBegin);
    if (Record == ReuseBlocks.end()) {
      return {};
    }
    if (!HasValidatableInlineSMCSpans(Record->second)) {
      return {
        .Kind = ReusableBlockPeekKind::ReadyToTake,
        .BlockBegin = It->second.BlockBegin,
      };
    }
    ReusableBlockPeek Peek {
      .Kind = ReusableBlockPeekKind::ValidateInlineSMC,
      .BlockBegin = It->second.BlockBegin,
      .UnitEntryRIP = Record->second.UnitEntryRIP,
      .SpanCount = static_cast<uint8_t>(Record->second.ValidateSpans.size()),
      .HasLiveSMCCandidate = Record->second.HasLiveSMCCandidate,
    };
    std::copy(Record->second.ValidateSpans.begin(), Record->second.ValidateSpans.end(), Peek.Spans.begin());
    return Peek;
  }

  // Removes the retired block containing the entry point Address from the reuse tables and returns it, if it is still valid.
  std::optional<ReusableBlock> TakeReusableBlock(uint64_t Address, const LookupCacheWriteLockToken&, uint64_t ExpectedBlockBegin = 0) {
    if (ReuseBlocksLinked && !LinkedExits) {
      return std::nullopt;
    }
    auto It = ReuseBlockList.find(Address);
    if (It == ReuseBlockList.end() || It->second.Counted || !It->second.BlockBegin) {
      return std::nullopt;
    }
    if (ExpectedBlockBegin != 0 && It->second.BlockBegin != ExpectedBlockBegin) {
      return std::nullopt;
    }
    auto Record = ReuseBlocks.find(It->second.BlockBegin);
    if (Record == ReuseBlocks.end()) {
      return std::nullopt;
    }

    const auto Pages = It->second.CodePages();
    ReusableBlock Block {It->second.BlockBegin, Record->second.Size, {}, {Pages.begin(), Pages.end()}, {}, Record->second.Origin,
                         Record->second.UnitEntryRIP, std::move(Record->second.ValidateSpans), Record->second.HasLiveSMCCandidate};
    // Invalidation removes every entry of a block at once, as each of its pages lists all of them.
    for (auto Entry : Record->second.Entries) {
      auto EntryIt = ReuseBlockList.find(Entry);
      if (EntryIt != ReuseBlockList.end() && EntryIt->second.BlockBegin == Block.Begin) {
        Block.Entries.emplace_back(Entry, EntryIt->second.HostCode);
        ReuseBlockList.erase(EntryIt);
      }
    }
    if (ReuseBlocksLinked) {
      const auto Links = LinkedExitsWithin(Block.Begin, Block.Size);
      Block.Links.assign(Links.begin(), Links.end());
    }
    ReuseBlocks.erase(Record);
    return Block;
  }

  void DropReusableBlocks(const LookupCacheWriteLockToken&) {
    ReuseBlockList.clear();
    ReuseBlocks.clear();
  }

  struct ReuseTables {
    fextl::robin_map<uint64_t, BlockEntry> BlockList;
    fextl::robin_map<uint64_t, BlockRecord> Blocks;
  };

  // Like DropReusableBlocks, but hands the tables to the caller, which frees them without holding any lock
  [[nodiscard]]
  ReuseTables TakeReuseTables(const LookupCacheWriteLockToken& lk) {
    ReuseTables Tables {std::move(ReuseBlockList), std::move(ReuseBlocks)};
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

  // Finds the blocks of a generation that are likely to run again, up to MaxBytes of host code in total. Those are the blocks that ran
  // more than once (copied into this generation on demand after a code buffer turnover, or found by a lookup here), and the blocks their
  // exits are linked to, recursively: linked code never gets looked up. Blocks that ran only once are left to be copied on demand. With
  // the links frozen, the links found are all the links these blocks will have.
  //
  // This goes through all blocks and links of the generation. No thread should have to wait for that long, so it is done in steps, and
  // nothing has to be locked between them. A step ends early if a thread waits to change the tables. Blocks that are added meanwhile can be
  // missed. Take leaves out what was dropped.
  class SurvivorSearch final {
  public:
    SurvivorSearch(GuestToHostMap& Map, size_t MaxBytes)
      : Map {Map}
      , MaxBytes {MaxBytes} { }

    // Finds the blocks. RunStep(Step) must return what Step returns, and hold CodeInvalidationMutex during the call. That keeps other
    // threads from dropping code meanwhile.
    void Run(auto&& RunStep) {
      while (RunStep([this] { return ListExits(); })) { }
      std::ranges::sort(Exits, {}, &LinkedExit::Address);
      size_t NumBlocks = 0;
      RunStep([&] {
        auto lk = Map.AcquireWriteLock();
        Map.LinkedExits = std::move(Exits);
        NumBlocks = Map.Blocks.size();
        return false;
      });
      // Growing these takes a while, so don't do it during a step.
      Selected.reserve(NumBlocks);
      Pending.reserve(NumBlocks);
      while (RunStep([this] { return FindUsedBlocks(); })) { }
      while (RunStep([this] { return FollowExits(); })) { }
      // In address order, which keeps the copies in the order the code was compiled in
      Found.assign(Selected.begin(), Selected.end());
      std::ranges::sort(Found);
    }

    // How many blocks Run has found, and how much host code that is
    size_t NumFound() const {
      return Found.size();
    }
    size_t FoundBytes() const {
      return Bytes;
    }

    // Returns the next of the found blocks that are still there, out of Count at most. If they have more than MaxSize bytes of host code
    // together, or if a thread waits to change the tables, it returns fewer of them, but at least one. Requires CodeInvalidationMutex to be
    // held until they are copied. HasMore tells whether there are any left.
    SurvivingBlocks Take(size_t Count, size_t MaxSize);
    bool HasMore() const {
      return NumTaken < Found.size();
    }

  private:
    // Small enough to take well below a millisecond, also if nothing of it is in the CPU's caches
    static constexpr size_t ExitsPerStep = 1024;
    static constexpr size_t EntriesPerStep = 2048;
    static constexpr size_t BlocksPerStep = 64;
    // How many entries to look at before checking for waiting threads again
    static constexpr size_t EntriesPerCheck = 16;

    // These return whether there is more to do.
    bool ListExits();
    bool FindUsedBlocks();
    bool FollowExits();

    void Select(uint64_t Begin);

    GuestToHostMap& Map;
    const size_t MaxBytes;

    // Becomes LinkedExits once it's complete
    fextl::vector<LinkedExit> Exits;
    std::optional<BlockLinkTag> LastExit;

    // How many entries of Blocks, BlockList and the carried blocks FindUsedBlocks has seen
    size_t NumBlocksSeen {}, NumEntriesSeen {}, NumCarriedSeen {}, NumCarriedPageSeen {};

    // Block start -> size, and the ones whose exits weren't followed yet
    fextl::robin_map<uint64_t, uint64_t> Selected;
    fextl::vector<uint64_t> Pending;
    size_t Bytes {};

    fextl::vector<std::pair<uint64_t, uint64_t>> Found;
    size_t NumTaken {};
  };

  // Set once the blocks of this generation are about to be copied into the next one: no link is recorded after that, so that the
  // copies can be linked as the originals are (see ContextImpl::CarrySurvivingBlocks). Set with Lock held exclusively. Whoever wants to
  // record a link holds it shared from before checking this until the link is recorded.
  std::atomic<bool> LinksFrozen {};

  // Set from when this generation replaces another one until the blocks carried over from that one are in place: a thread that moves
  // here meanwhile doesn't find its working set yet (see LookupCache::MoveToGuestToHostMap).
  std::atomic<bool> CarryPending {};

  // Snapshot of the blocks carried into this generation by ContextImpl::CarrySurvivingBlocks, which adds to it until it publishes it.
  // Published once before CarryPending is cleared and only mutated or destroyed under exclusive
  // CodeInvalidationMutex after that (InvalidateRange, ClearCache, Retire, or destruction).
  // Allows threads moving into this generation to repopulate their thread-local L1/L2 caches in
  // parallel without acquiring GuestToHostMap::Lock.
  struct CarriedEntry {
    uint64_t HostCode;
    uint32_t CodePagesOffset;
    uint32_t CodePagesCount;
    // Set concurrently by threads whose CachedCodePages hit this carried entry, so the next
    // turnover's SurvivorSearch carries it forward.
    mutable uint8_t Used {};

    void MarkUsed() const {
      if (std::atomic_ref Flag(Used); !Flag.load(std::memory_order_relaxed)) {
        Flag.store(1, std::memory_order_relaxed);
      }
    }
  };

  struct CarriedPageEntry {
    uint64_t Address;
    uint64_t HostCode;
    uint32_t CodePagesOffset;
    uint16_t CodePagesCount;
    // Set concurrently by threads whose CachedCodePages hit this carried entry via the
    // page-contiguous index, so the next turnover's SurvivorSearch carries it forward.
    mutable uint8_t Used {};
    uint8_t Pad {};

    void MarkUsed() const {
      if (std::atomic_ref Flag(Used); !Flag.load(std::memory_order_relaxed)) {
        Flag.store(1, std::memory_order_relaxed);
      }
    }
  };
  static_assert(sizeof(CarriedPageEntry) == 24);

  struct CarriedPageRange {
    uint32_t Offset;
    uint32_t Count;
  };

  struct CarriedPageBuildItem {
    uint64_t Page;
    CarriedPageEntry Entry;
  };

  struct BuiltPageIndex {
    fextl::robin_map<uint64_t, CarriedPageRange> PageIndex;
    fextl::vector<CarriedPageEntry> PageEntries;
  };

  struct CarriedSnapshot {
    fextl::robin_set<uint64_t> Pages;
    fextl::robin_map<uint64_t, CarriedEntry> Entries;
    fextl::vector<uint64_t> CodePagesPool;

    // Page-contiguous flat CSR index built off-lock before PublishCarriedSnapshot.
    // PageIndex maps a 4 KiB guest page index (addr >> 12) to its contiguous slice of
    // CarriedPageEntry in PageEntries. HostCode == 0 marks an invalidated tombstone.
    fextl::robin_map<uint64_t, CarriedPageRange> PageIndex;
    fextl::vector<CarriedPageEntry> PageEntries;
    // Incremented on any Erase / InvalidateRange / InvalidateBlock mutation to this snapshot.
    uint64_t MutationGen {};
    bool PageIndexBuilt {};

    std::span<const uint64_t> CodePagesOf(const CarriedEntry& E) const {
      return {CodePagesPool.data() + E.CodePagesOffset, E.CodePagesCount};
    }

    std::span<const uint64_t> CodePagesOf(const CarriedPageEntry& E) const {
      return {CodePagesPool.data() + E.CodePagesOffset, E.CodePagesCount};
    }

    std::span<const CarriedPageEntry> EntriesForPage(const CarriedPageRange& Range) const {
      return {PageEntries.data() + Range.Offset, Range.Count};
    }

    static BuiltPageIndex BuildPageIndexFromItems(fextl::vector<CarriedPageBuildItem> Items) {
      BuiltPageIndex Built;
      if (Items.empty()) {
        return Built;
      }

      std::ranges::sort(Items, [](const CarriedPageBuildItem& A, const CarriedPageBuildItem& B) {
        if (A.Page != B.Page) {
          return A.Page < B.Page;
        }
        return A.Entry.Address < B.Entry.Address;
      });

      // Deduplicate (Page, Address) pairs (keep first, matching try_emplace semantics)
      // and count distinct pages so PageIndex can be reserved once without rehashing.
      size_t WriteIdx = 0;
      size_t NumPages = 0;
      uint64_t PrevPage = 0;
      for (size_t i = 0; i < Items.size(); ++i) {
        if (WriteIdx != 0 && Items[i].Page == Items[WriteIdx - 1].Page && Items[i].Entry.Address == Items[WriteIdx - 1].Entry.Address) {
          continue;
        }
        if (WriteIdx == 0 || Items[i].Page != PrevPage) {
          PrevPage = Items[i].Page;
          ++NumPages;
        }
        if (WriteIdx != i) {
          Items[WriteIdx] = Items[i];
        }
        ++WriteIdx;
      }
      Items.resize(WriteIdx);

      Built.PageEntries.reserve(Items.size());
      Built.PageIndex.reserve(NumPages);

      size_t i = 0;
      while (i < Items.size()) {
        const uint64_t Page = Items[i].Page;
        const uint32_t Offset = static_cast<uint32_t>(Built.PageEntries.size());
        while (i < Items.size() && Items[i].Page == Page) {
          Built.PageEntries.push_back(Items[i].Entry);
          ++i;
        }
        const uint32_t Count = static_cast<uint32_t>(Built.PageEntries.size()) - Offset;
        Built.PageIndex.emplace(Page, CarriedPageRange {Offset, Count});
      }
      return Built;
    }

    BuiltPageIndex BuildPageIndexFromEntries() const {
      fextl::vector<CarriedPageBuildItem> Items;
      Items.reserve(Entries.size() + Entries.size() / 8);
      for (const auto& [Address, CE] : Entries) {
        const uint16_t PageCount16 = static_cast<uint16_t>(std::min<uint32_t>(CE.CodePagesCount, std::numeric_limits<uint16_t>::max()));
        for (const auto CodePage : CodePagesOf(CE)) {
          const uint64_t Page = CodePage >> 12;
          if (!Pages.contains(Page)) {
            continue;
          }
          Items.push_back(CarriedPageBuildItem {
            .Page = Page,
            .Entry =
              CarriedPageEntry {
                .Address = Address,
                .HostCode = CE.HostCode,
                .CodePagesOffset = CE.CodePagesOffset,
                .CodePagesCount = PageCount16,
              },
          });
        }
      }
      return BuildPageIndexFromItems(std::move(Items));
    }

    void AttachBuiltPageIndex(BuiltPageIndex&& Built) {
      PageIndex = std::move(Built.PageIndex);
      PageEntries = std::move(Built.PageEntries);
      if (MutationGen != 0) {
        // An invalidation modified Pages or Entries while the page index was being built off-lock.
        // Drop removed pages and tombstone removed or replaced entries.
        for (auto It = PageIndex.begin(); It != PageIndex.end();) {
          if (!Pages.contains(It->first)) {
            const auto Range = It->second;
            for (uint32_t i = 0; i < Range.Count; ++i) {
              PageEntries[Range.Offset + i].HostCode = 0;
            }
            It = PageIndex.erase(It);
            continue;
          }
          const auto Range = It->second;
          bool AnyAlive = false;
          for (uint32_t i = 0; i < Range.Count; ++i) {
            auto& PE = PageEntries[Range.Offset + i];
            const auto EntryIt = Entries.find(PE.Address);
            if (EntryIt == Entries.end() || EntryIt->second.HostCode != PE.HostCode || EntryIt->second.CodePagesOffset != PE.CodePagesOffset) {
              PE.HostCode = 0;
            } else {
              AnyAlive = true;
            }
          }
          if (!AnyAlive) {
            It = PageIndex.erase(It);
          } else {
            ++It;
          }
        }
      }
      PageIndexBuilt = true;
    }

    void TombstoneEntry(uint64_t Address, const CarriedEntry& CE) {
      if (!PageIndexBuilt) {
        return;
      }
      for (const auto CodePage : CodePagesOf(CE)) {
        const uint64_t Page = CodePage >> 12;
        const auto PageIt = PageIndex.find(Page);
        if (PageIt == PageIndex.end()) {
          continue;
        }
        const auto Range = PageIt->second;
        for (uint32_t i = 0; i < Range.Count; ++i) {
          auto& PE = PageEntries[Range.Offset + i];
          if (PE.Address == Address) {
            PE.HostCode = 0;
            break;
          }
        }
      }
    }

    void ErasePage(uint64_t Page) {
      Pages.erase(Page);
      if (PageIndexBuilt) {
        if (auto PageIt = PageIndex.find(Page); PageIt != PageIndex.end()) {
          const auto Range = PageIt->second;
          for (uint32_t i = 0; i < Range.Count; ++i) {
            PageEntries[Range.Offset + i].HostCode = 0;
          }
          PageIndex.erase(PageIt);
        }
      }
      ++MutationGen;
    }
  };

  // Invalidation drops blocks from this also before it is published.
  fextl::unique_ptr<CarriedSnapshot> CarriedStorage;
  std::atomic<const CarriedSnapshot*> Carried {};

  const CarriedSnapshot* GetCarriedSnapshot() const {
    return Carried.load(std::memory_order_acquire);
  }

  void PublishCarriedSnapshot(const LookupCacheWriteLockToken&, std::optional<BuiltPageIndex>&& Prebuilt = std::nullopt) {
    if (CarriedStorage && !CarriedStorage->Entries.empty()) {
      if (Prebuilt.has_value()) {
        CarriedStorage->AttachBuiltPageIndex(std::move(*Prebuilt));
      } else {
        CarriedStorage->AttachBuiltPageIndex(CarriedStorage->BuildPageIndexFromEntries());
      }
      Carried.store(CarriedStorage.get(), std::memory_order_release);
    }
  }

  // The blocks carried now are only part of what the next generation will compile or reuse. Growing either dense table later
  // would move all its values or rebuild its buckets while every other lookup waits for the writer.
  void PrepareForCarry(GuestToHostMap& Source, size_t NumFound, auto&& RunStep) {
    auto Snapshot = fextl::make_unique<CarriedSnapshot>();
    Snapshot->Entries.reserve(NumFound);
    Snapshot->CodePagesPool.reserve(NumFound + NumFound / 4);
    Snapshot->Pages.reserve(std::max<size_t>(NumFound / 8, 64));

    // StartLargerCodeBuffer can make this generation current before the move is complete. Avoid preparing a second set of
    // tables if a compiler has already added code.
    const bool Empty = RunStep([&] {
      auto lk = AcquireReadLock();
      return BlockList.empty() && Blocks.empty();
    });

    decltype(BlockList) Entries;
    decltype(Blocks) Records;
    if (Empty) {
      size_t NumEntries {}, NumRecords {};
      RunStep([&] {
        auto lk = Source.AcquireReadLock();
        // RequestNextIfNearlyFull starts the move at 7/8 full. Allow for the last eighth at the same density. Use live
        // sizes so the estimate shrinks again when a generation needs fewer mappings.
        NumEntries = Source.BlockList.size();
        NumRecords = Source.Blocks.size();
        return false;
      });
      // Allocating and clearing the buckets can itself take milliseconds. Hold neither the map nor the invalidation lock.
      Entries.reserve(std::max(NumEntries + NumEntries / 7, NumFound));
      Records.reserve(std::max(NumRecords + NumRecords / 7, NumFound));
    }

    RunStep([&] {
      auto lk = AcquireWriteLock();
      if (Empty && BlockList.empty() && Blocks.empty()) {
        BlockList.swap(Entries);
        Blocks.swap(Records);
      } else {
        // A compiler won the race. Keep its work and reserve only for the copies, as for an already active generation.
        BlockList.reserve(BlockList.size() + NumFound);
        Blocks.reserve(Blocks.size() + NumFound);
      }
      CarriedStorage = std::move(Snapshot);
      return false;
    });
  }

  // Adds a block copied to NewBegin, see SurvivorSearch. Entry points this generation already has keep their code, unless that
  // counts its entries: the copy is what the second step would make once more. They are
  // still recorded and listed on all pages of the copy, as carried exits are linked to it: whatever drops the copy has to sever those
  // links too, also if the other block doesn't have code from the same pages.
  void AddCarriedBlock(const ReusableBlock& Block, uint64_t NewBegin, const LookupCacheWriteLockToken& lk,
                       CarriedSnapshot* Snapshot = nullptr, fextl::vector<CarriedPageBuildItem>* PendingPageEntries = nullptr) {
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
    const uint16_t BlockPageCount16 = static_cast<uint16_t>(std::min<uint32_t>(CodePagesCount, std::numeric_limits<uint16_t>::max()));
    for (auto [Entry, OldHost] : Block.Entries) {
      Entries.push_back(Entry);
      if (auto Existing = BlockList.find(Entry); Existing == BlockList.end() || Existing->second.Counted) {
        const uint64_t NewHost = NewBegin + (OldHost - Block.Begin);
        AddBlockMapping(Entry, Block.CodePages, reinterpret_cast<void*>(NewHost), lk, NewBegin);
        if (Snapshot) {
          if (Snapshot->Entries.try_emplace(Entry, CarriedEntry {NewHost, CodePagesOffset, CodePagesCount}).second && PendingPageEntries) {
            for (auto CodePage : Block.CodePages) {
              PendingPageEntries->push_back(CarriedPageBuildItem {
                .Page = CodePage >> 12,
                .Entry = CarriedPageEntry {Entry, NewHost, CodePagesOffset, BlockPageCount16},
              });
            }
          }
        }
      } else if (Snapshot) {
        const auto& ExistingEntry = Existing->second;
        const auto Pages = ExistingEntry.CodePages();
        const uint32_t ExistingOffset = static_cast<uint32_t>(Snapshot->CodePagesPool.size());
        const uint32_t ExistingCount = static_cast<uint32_t>(Pages.size());
        if (Snapshot->Entries.try_emplace(Entry, CarriedEntry {ExistingEntry.HostCode, ExistingOffset, ExistingCount}).second) {
          Snapshot->CodePagesPool.insert(Snapshot->CodePagesPool.end(), Pages.begin(), Pages.end());
          const uint16_t ExistingPageCount16 = static_cast<uint16_t>(std::min<uint32_t>(ExistingCount, std::numeric_limits<uint16_t>::max()));
          for (auto CodePage : Pages) {
            const uint64_t Page = CodePage >> 12;
            Snapshot->Pages.insert(Page);
            if (PendingPageEntries) {
              PendingPageEntries->push_back(CarriedPageBuildItem {
                .Page = Page,
                .Entry = CarriedPageEntry {Entry, ExistingEntry.HostCode, ExistingOffset, ExistingPageCount16},
              });
            }
          }
        }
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
    if (!HasBlockLinks.load(std::memory_order_relaxed)) {
      HasBlockLinks.store(true, std::memory_order_release);
    }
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

  // What a retired generation doesn't need any more. The caller frees it without holding any lock.
  struct RetiredTables {
    fextl::robin_map<uint64_t, uint64_t> FunctionStarts;
    fextl::unique_ptr<CarriedSnapshot> Carried;
    fextl::robin_map<uint64_t, fextl::vector<SMCVariant>> SMCVariants;
    fextl::map<uint64_t, fextl::robin_set<uint64_t>> SMCVariantCodePages;
  };

  // Drops every block mapping and code-page record of this (superseded) generation, so that no lookup finds its blocks any more. They
  // stay in the reuse tables. The caller then severs the links with SeverLinks, so that no block of this generation can reach another
  // one without going through the dispatcher, and calls LinksSevered. Before that, blocks can only be reused if LinkedExits is there.
  // Requires the CodeInvalidationMutex to be held exclusively, and the generation to be retired already: no link of it is recorded
  // anymore.
  [[nodiscard]]
  RetiredTables Retire(const LookupCacheWriteLockToken&);

  // Severs the next few links of a retired generation, and returns whether there are more. The caller clears the instruction cache, with
  // the address that Patched gets for each of them. Requires CodeInvalidationMutex to be held.
  bool SeverLinks(std::optional<BlockLinkTag>& Last, auto&& Patched) {
    constexpr size_t LinksPerStep = 1024;
    return ForNextLinks(Last, LinksPerStep, [&](const BlockLinkTag& Tag, const FEXCore::Context::BlockDelinkerFunc& Delinker) {
      if (void* Address = Delinker(Tag.HostLink, false)) {
        Patched(Address);
      }
    });
  }

  // The memory that BlockLinks and LinkedExits are in
  struct LinkStorage {
    fextl::unique_ptr<fextl::pmr::named_monotonic_page_buffer_resource> Resource;
    fextl::unique_ptr<std::pmr::polymorphic_allocator<std::byte>> Allocator;
    std::optional<fextl::vector<LinkedExit>> Exits;
  };

  // Returns the memory of the links, for the caller to free it without holding any lock. Requires CodeInvalidationMutex to be held.
  [[nodiscard]]
  LinkStorage LinksSevered(const LookupCacheWriteLockToken&);

private:
  void CreateBlockLinks();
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

  uintptr_t LookupL1(uint64_t Address) const {
    const auto& L1Bucket = reinterpret_cast<const L1Set*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    if (L1Bucket.Ways[0].GuestCode == Address) {
      return L1Bucket.Ways[0].HostCode;
    }
    if (L1Bucket.Ways[1].GuestCode == Address) {
      return L1Bucket.Ways[1].HostCode;
    }
    return 0;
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

    // Try thread-local L2 before acquiring Shared->Lock (CodeInvalidationMutex is held shared,
    // preventing cross-thread invalidation of this thread's L1/L2 caches).
    uintptr_t HostPtr {};
    bool FromL3 = false;
    bool IsNew = false;
    uint64_t InlineCodePages[4];
    size_t InlineCodePageCount = 0;
    fextl::vector<uint64_t> OverflowCodePages;

    if (!DisableL2Cache()) {
      const auto PageIndex = (Address & (VirtualMemSize - 1)) >> 12;
      const auto PageOffset = Address & (0x0FFF);

      const auto Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      auto LocalPagePointer = Pointers[PageIndex];

      if (LocalPagePointer) {
        auto BlockPointers = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer);

        if (BlockPointers[PageOffset].GuestCode == Address && BlockPointers[PageOffset].HostCode) {
          HostPtr = BlockPointers[PageOffset].HostCode;
          AddL1EntryToBucket(L1Bucket, Address, HostPtr);
        }
      }
    }

    if (!HostPtr) {
      std::optional<FEXCore::SHMStats::AccumulationBlock<uint64_t>> LockTime(
        Thread->ThreadStats ? &Thread->ThreadStats->AccumulatedCacheReadLockTime : nullptr);
      auto lk = Shared->AcquireReadLock();
      LockTime.reset();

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
    if (OutWakeSharedLock) {
      *OutWakeSharedLock = false;
    }

    // Try 2-way L1, no lock needed (rare here since NoBlock is entered after an L1 miss).
    // Capture L1Mask, L1Bucket, and initial Way tags once so the L1 refill below avoids
    // reloading L1Pointer/L1PointerMask and re-hashing Address across atomic lock barriers.
    const size_t L1Mask = L1PointerMask;
    auto& L1Bucket = reinterpret_cast<L1Set*>(L1Pointer)[HashL1Index(Address) & L1Mask];
    const uintptr_t Way0Guest = L1Bucket.Ways[0].GuestCode;
    if (Way0Guest == Address && L1Bucket.Ways[0].HostCode) [[unlikely]] {
      return L1Bucket.Ways[0].HostCode;
    }
    const uintptr_t Way1Guest = L1Bucket.Ways[1].GuestCode;
    if (Way1Guest == Address && L1Bucket.Ways[1].HostCode) [[unlikely]] {
      return L1Bucket.Ways[1].HostCode;
    }
    const bool BucketFull = Way0Guest != 0 && Way1Guest != 0;

    uintptr_t HostPtr {};
    LookupCacheEntry* L2Fill = nullptr;
    bool FromL3 = false;

    // Probe thread-local L2 before acquiring GuestToHostMap::Lock (CodeInvalidationMutex is held
    // shared by LookupBlockNoFP, preventing cross-thread invalidation of this thread's L1/L2).
    // This eliminates shared-lock atomic RMWs on both L2 hits and cold-page L2 misses.
    if (!DisableL2Cache()) [[unlikely]] {
      const auto PageIndex = (Address & (VirtualMemSize - 1)) >> 12;
      const auto Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      const auto LocalPagePointer = Pointers[PageIndex];
      if (!LocalPagePointer) {
        // Only the slow path can allocate an L2 page, even if L3 has the block.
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

    auto& Map = *Shared;
    auto Unlock = [&]() {
      if (OutWakeSharedLock) {
        *OutWakeSharedLock = Map.Lock.UnlockSharedNoFPNeedsWake();
      } else {
        Map.Lock.UnlockSharedNoFP();
      }
    };

    bool LockHeld = false;
    uint64_t InlinePage0 {};
    uint64_t InlinePage1 {};
    uint64_t InlinePage2 {};
    uint64_t InlinePage3 {};
    size_t InlinePageCount = 0;
    std::span<const uint64_t> OverflowPages {};

    if (!HostPtr) [[likely]] {
      if (!Map.Lock.TryLockSharedNoFP(OutWakeSharedLock)) [[unlikely]] {
        return 0;
      }
      LockHeld = true;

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

      Entry.MarkUsed();
      HostPtr = Entry.HostCode;
      FromL3 = true;

      // Copy up to 4 guest page addresses into scalar locals (avoiding stack arrays /
      // stack-protector calls and libc memcpy in NoFP code) and release GuestToHostMap::Lock
      // immediately so thread-local CachedCodePages walks and L1/DynamicL1 updates never
      // extend shared read-lock holds.
      const auto Pages = Entry.CodePages();
      const size_t NumPages = Pages.size();
      if (NumPages == 0) {
        InlinePage0 = Address;
        InlinePageCount = 1;
        Unlock();
        LockHeld = false;
      } else if (NumPages <= 4) [[likely]] {
        InlinePage0 = Pages[0];
        if (NumPages >= 2) {
          InlinePage1 = Pages[1];
        }
        if (NumPages >= 3) {
          InlinePage2 = Pages[2];
        }
        if (NumPages >= 4) {
          InlinePage3 = Pages[3];
        }
        InlinePageCount = NumPages;
        Unlock();
        LockHeld = false;
      } else {
        OverflowPages = Pages;
      }
    }

    // Require every guest code page of this block to already be tracked in this thread's
    // CachedCodePages so this path performs zero heap allocations. First-time blocks fall
    // back once to CompileBlock -> FindBlock -> CacheBlockMapping.
    if (FromL3) {
      const auto CheckCachedPage = [&](uint64_t CodePage, bool UpdateHint) -> bool {
        const uint64_t Page = CodePage >> 12;
        const auto& PageVals = CachedCodePages.values();
        const size_t NumCachedPages = PageVals.size();

        // Check 4-way inline MRU dense-index cache before touching Bloom filter or hash buckets.
        // Slot indices are always bounds- and key-validated so rehashes/erases never dangle.
        if (RecentCachedPages[0] == Page) [[likely]] {
          const uint32_t Idx = RecentCachedPageIdx[0];
          if (Idx < NumCachedPages && PageVals[Idx].first == Page) [[likely]] {
            return PageVals[Idx].second.contains(Address);
          }
        } else if (RecentCachedPages[1] == Page) {
          const uint32_t Idx = RecentCachedPageIdx[1];
          if (Idx < NumCachedPages && PageVals[Idx].first == Page) {
            const bool Found = PageVals[Idx].second.contains(Address);
            if (Found && UpdateHint) {
              RecentCachedPages[1] = RecentCachedPages[0];
              RecentCachedPageIdx[1] = RecentCachedPageIdx[0];
              RecentCachedPages[0] = Page;
              RecentCachedPageIdx[0] = Idx;
            }
            return Found;
          }
        } else if (RecentCachedPages[2] == Page) {
          const uint32_t Idx = RecentCachedPageIdx[2];
          if (Idx < NumCachedPages && PageVals[Idx].first == Page) {
            const bool Found = PageVals[Idx].second.contains(Address);
            if (Found && UpdateHint) {
              RecentCachedPages[2] = RecentCachedPages[1];
              RecentCachedPageIdx[2] = RecentCachedPageIdx[1];
              RecentCachedPages[1] = RecentCachedPages[0];
              RecentCachedPageIdx[1] = RecentCachedPageIdx[0];
              RecentCachedPages[0] = Page;
              RecentCachedPageIdx[0] = Idx;
            }
            return Found;
          }
        } else if (RecentCachedPages[3] == Page) {
          const uint32_t Idx = RecentCachedPageIdx[3];
          if (Idx < NumCachedPages && PageVals[Idx].first == Page) {
            const bool Found = PageVals[Idx].second.contains(Address);
            if (Found && UpdateHint) {
              RecentCachedPages[3] = RecentCachedPages[2];
              RecentCachedPageIdx[3] = RecentCachedPageIdx[2];
              RecentCachedPages[2] = RecentCachedPages[1];
              RecentCachedPageIdx[2] = RecentCachedPageIdx[1];
              RecentCachedPages[1] = RecentCachedPages[0];
              RecentCachedPageIdx[1] = RecentCachedPageIdx[0];
              RecentCachedPages[0] = Page;
              RecentCachedPageIdx[0] = Idx;
            }
            return Found;
          }
        }

        if (!MayHaveCachedPage(Page)) {
          return false;
        }
        auto PageIt = CachedCodePages.find(Page);
        if (PageIt == CachedCodePages.end() || !PageIt->second.contains(Address)) {
          return false;
        }
        if (UpdateHint) {
          RecordRecentCachedPage(Page, static_cast<uint32_t>(PageIt - CachedCodePages.begin()));
        }
        return true;
      };

      if (!LockHeld && InlinePageCount == 1) [[likely]] {
        const bool SamePage = (InlinePage0 >> 12) == (Address >> 12);
        const bool Confirmed = SamePage && Address != 0 && ConfirmedSinglePageAddrs[HashConfirmedAddrSlot(Address)] == Address;
        if (!Confirmed) {
          if (!CheckCachedPage(InlinePage0, true)) {
            return 0;
          }
          if (SamePage && Address != 0) [[likely]] {
            RecordConfirmedSinglePageAddr(Address);
          }
        }
      } else {
        const size_t TotalPages = LockHeld ? OverflowPages.size() : InlinePageCount;
        for (size_t i = 0; i < TotalPages; ++i) {
          uint64_t CodePage;
          if (LockHeld) [[unlikely]] {
            CodePage = OverflowPages[i];
          } else {
            switch (i) {
            case 0: CodePage = InlinePage0; break;
            case 1: CodePage = InlinePage1; break;
            case 2: CodePage = InlinePage2; break;
            default: CodePage = InlinePage3; break;
            }
          }
          if (!CheckCachedPage(CodePage, i == 0)) {
            if (LockHeld) [[unlikely]] {
              Unlock();
            }
            return 0;
          }
        }
      }
    }

    if (LockHeld) [[unlikely]] {
      Unlock();
    }

    // Check whether DynamicL1Cache has to resize BEFORE mutating L1/L2/L2L3CacheHits, so that
    // UpdateDynamicL1Stats does it via CompileBlock. It checks the time once per second.
    const bool TrackDynamicL1 = DynamicL1Cache();
    uint64_t NextHits = 0;
    size_t NextReplaced = 0;
    if (TrackDynamicL1) {
      NextHits = L2L3CacheHits + 1;
      // The thread has looked up this block before, see above. The largest table can't grow, so nothing is counted for it.
      const size_t NumSets = L1Mask + 1;
      NextReplaced = NumReplaced + (NumSets < MAX_L1_SETS && BucketFull);
      if (NextReplaced >= L1ReplacedLimit(NumSets)) {
        return 0;
      }
      if ((NextHits & (SAMPLE_CHECK_STRIDE - 1)) == 0) {
#ifdef ARCHITECTURE_arm64
        const uint64_t Freq = FEXCore::Utils::SpinWaitLock::CycleCounterFrequency;
        if (Freq != 0 && (ReadSampleCounter() - LastPeriodTicks) >= (Freq * SamplePeriodSeconds)) {
          return 0;
        }
#else
        return 0;
#endif
      }
    }

    if (L2Fill) {
      L2Fill->GuestCode = Address;
      L2Fill->HostCode = HostPtr;
    }

    // Refill the already-located L1Bucket directly (CodeInvalidationMutex is held shared, so
    // neither L1Pointer/L1Mask nor this thread's L1Bucket can be invalidated concurrently).
    L1Cleared = false;
    if (Way0Guest != 0 && Way0Guest != Address) {
      L1Bucket.Ways[1] = L1Bucket.Ways[0];
    } else if (Way1Guest == Address) {
      L1Bucket.Ways[1].GuestCode = 0;
    }
    L1Bucket.Ways[0].HostCode = HostPtr;
    L1Bucket.Ways[0].GuestCode = Address;

    if (TrackDynamicL1) {
      L2L3CacheHits = NextHits;
      NumReplaced = NextReplaced;
    }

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

  // Hot lookup state packed into the first 128-byte cache line (Apple Silicon / ARM64)
  // so TryFindBlockNoFP / FindBlock / LookupL1 touch a single cache line for pointers,
  // DynamicL1 counters, config flags, and the 4-way MRU page hint before touching CachedCodePages.
  GuestToHostMap* Shared = nullptr;

private:
  static constexpr size_t RECENT_CACHED_PAGES = 4;

  uintptr_t L1Pointer {};
  uintptr_t L1PointerMask {};
  uintptr_t PagePointer {};
  uint64_t VirtualMemSize {};
  uint64_t L2L3CacheHits {};
  // Lookups since the last change of the size where the block was missing because others took its place in L1
  size_t NumReplaced {};
#ifdef ARCHITECTURE_arm64
  uint64_t LastPeriodTicks {};
#else
  std::chrono::steady_clock::time_point LastPeriod {};
#endif
  // 4-way MRU dense-vector index hints into CachedCodePages for hot indirect-branch / vtable
  // dispatch spanning multiple code pages. Always bounds- and key-validated before use.
  std::array<uint64_t, RECENT_CACHED_PAGES> RecentCachedPages {~0ULL, ~0ULL, ~0ULL, ~0ULL};
  std::array<uint32_t, RECENT_CACHED_PAGES> RecentCachedPageIdx {~0U, ~0U, ~0U, ~0U};
  // True only when DisableL2Cache() is enabled and every GuestCode tag in L1 is known to be 0.
  // Synchronized by CodeInvalidationMutex (shared for owning thread, exclusive for cross-thread).
  bool L1Cleared {};
  // Some of CachedCodePages are only listed, to be looked up by RetargetCarriedCode
  bool RetargetPending {};
  FEX_CONFIG_OPT(DynamicL1Cache, DYNAMICL1CACHE);
  FEX_CONFIG_OPT(DisableL2Cache, DISABLEL2CACHE);

public:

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
  void AddBlockRecord(uint64_t Begin, uint64_t Size, std::span<const uint64_t> Entries, const LookupCacheWriteLockToken& lk,
                      GuestToHostMap::BlockOrigin Origin = GuestToHostMap::BlockOrigin::New, uint64_t UnitEntryRIP = 0,
                      fextl::vector<GuestToHostMap::ValidateSpan>&& ValidateSpans = {}, bool HasLiveSMCCandidate = false) {
    Shared->AddBlockRecord(Begin, Size, Entries, lk, Origin, UnitEntryRIP, std::move(ValidateSpans), HasLiveSMCCandidate);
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

  using DeferredCacheCleanup = DeferredLookupCacheCleanup;

  // Attaches a stack-allocated DeferredCacheCleanup to this thread's LookupCache for the duration
  // of a CodeInvalidationMutex shared section. Declare DeferredCacheCleanup BEFORE the lock so
  // displaced CachedCodePages hash maps/sets are destroyed outside CodeInvalidationMutex.
  class DeferredCleanupGuard {
  public:
    DeferredCleanupGuard(LookupCache& Cache, DeferredCacheCleanup& Cleanup)
      : Cache {Cache}
      , Prev {std::exchange(Cache.ActiveCleanup, &Cleanup)} { }
    ~DeferredCleanupGuard() {
      Cache.ActiveCleanup = Prev;
    }
    DeferredCleanupGuard(const DeferredCleanupGuard&) = delete;
    DeferredCleanupGuard& operator=(const DeferredCleanupGuard&) = delete;

  private:
    LookupCache& Cache;
    DeferredCacheCleanup* Prev;
  };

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
  void MoveToGuestToHostMap(GuestToHostMap& NewMap, DeferredCacheCleanup* Cleanup = nullptr) {
    ClearConfirmedSinglePageAddrs();
    if (!Cleanup) {
      Cleanup = ActiveCleanup;
    }
    Shared = &NewMap;
    RetargetPending = NewMap.CarryPending.load(std::memory_order_acquire);

    if (!RetargetPending) {
      if (const auto* Snap = NewMap.GetCarriedSnapshot()) {
        // A thread can also move before retirement, with live entries still in its L1. Once all tags have been cleared
        // (or were already cleared by InvalidateAllCachedCode), only the addresses we resolve below need to be put back.
        const bool Cleared = L1Cleared || ClearDenseL1();
        if (Cleared && DisableL2Cache()) {
          L1Cleared = true;
        }

        if (Snap->PageIndex.empty()) {
          if (!Cleared) {
            for (auto& [Page, Entries] : CachedCodePages) {
              for (const auto Address : Entries) {
                DropCacheEntry(Address);
              }
            }
            if (DisableL2Cache()) {
              L1Cleared = true;
            }
          }
          if (Cleanup && !CachedCodePages.empty()) {
            Cleanup->OldMaps.emplace_back(std::move(CachedCodePages));
            CachedCodePages = {};
          } else {
            CachedCodePages.clear();
          }
          ClearCachedPageBloom();
          return;
        }

        const auto L1Sets = reinterpret_cast<L1Set*>(L1Pointer);
        const size_t L1Mask = L1PointerMask;
        fextl::vector<std::pair<uint64_t, uint64_t>> ExtraPageEntries;
        fextl::vector<std::pair<uint64_t, uint64_t>> PageResolved;

        // Resolves surviving entries on Page into PageResolved, choosing the smaller of the
        // snapshot's contiguous page slice and the thread's per-page set.
        const auto ResolvePage = [&](uint64_t Page, const GuestToHostMap::CarriedPageRange& Range, const fextl::robin_set<uint64_t>& Entries) {
          PageResolved.clear();
          if (Range.Count <= Entries.size()) {
            const auto Slice = Snap->EntriesForPage(Range);
            for (const auto& PE : Slice) {
              if (PE.HostCode == 0 || !Entries.contains(PE.Address)) {
                continue;
              }
              PE.MarkUsed();
              if (PE.CodePagesCount > 1) {
                for (const auto CodePage : Snap->CodePagesOf(PE)) {
                  if ((CodePage >> 12) != Page) {
                    ExtraPageEntries.emplace_back(CodePage >> 12, PE.Address);
                  }
                }
              }
              PageResolved.emplace_back(PE.Address, PE.HostCode);
            }
          } else {
            for (const auto Address : Entries) {
              const auto Found = Snap->Entries.find(Address);
              if (Found == Snap->Entries.end()) {
                continue;
              }
              const auto& CE = Found->second;
              CE.MarkUsed();
              for (const auto CodePage : Snap->CodePagesOf(CE)) {
                if ((CodePage >> 12) != Page) {
                  ExtraPageEntries.emplace_back(CodePage >> 12, Address);
                }
              }
              PageResolved.emplace_back(Address, CE.HostCode);
            }
          }
        };

        if (Cleared && Snap->PageIndex.size() < CachedCodePages.size()) {
          // Case A (heavy thread: |Snap->PageIndex| < |CachedCodePages|):
          // Iterate the smaller snapshot page index, filter through the 512-bit Bloom filter,
          // build a compact replacement CachedCodePages, and move the old oversized map out
          // of the lock via DeferredCacheCleanup. Start at a per-thread phase offset so
          // concurrent threads don't lock-step contend on CarriedPageEntry::Used cache lines.
          fextl::robin_map<uint64_t, fextl::robin_set<uint64_t>> NewCachedCodePages;
          NewCachedCodePages.reserve(Snap->PageIndex.size());
          std::array<uint64_t, BLOOM_WORDS> NewBloom {};

          const auto& SnapPages = Snap->PageIndex.values();
          const size_t NumSnapPages = SnapPages.size();
          const size_t StartIdx = (reinterpret_cast<uintptr_t>(this) >> 6) % NumSnapPages;
          constexpr size_t PrefetchDist = 8;

          for (size_t Step = 0; Step < NumSnapPages; ++Step) {
            const size_t Idx = (StartIdx + Step < NumSnapPages) ? (StartIdx + Step) : (StartIdx + Step - NumSnapPages);
            const auto& [Page, Range] = SnapPages[Idx];
            if (!MayHaveCachedPage(Page)) {
              continue;
            }
            auto PageIt = CachedCodePages.find(Page);
            if (PageIt == CachedCodePages.end()) {
              continue;
            }

            auto& Entries = PageIt->second;
            ResolvePage(Page, Range, Entries);
            if (PageResolved.empty()) {
              continue;
            }

            const size_t Count = PageResolved.size();
            const size_t InitialPrefetch = std::min(Count, PrefetchDist);
            for (size_t i = 0; i < InitialPrefetch; ++i) {
              __builtin_prefetch(&L1Sets[HashL1Index(PageResolved[i].first) & L1Mask], 1, 0);
            }

            if (Count == Entries.size()) {
              NewCachedCodePages.emplace(Page, std::move(Entries));
            } else if (Entries.bucket_count() <= std::max<size_t>(Count * 8, 256)) {
              Entries.clear();
              for (const auto& [Address, HostCode] : PageResolved) {
                Entries.insert(Address);
              }
              NewCachedCodePages.emplace(Page, std::move(Entries));
            } else {
              // Build a right-sized set; the old oversized set stays in CachedCodePages and is freed off-lock.
              fextl::robin_set<uint64_t> Compact;
              Compact.reserve(Count);
              for (const auto& [Address, HostCode] : PageResolved) {
                Compact.insert(Address);
              }
              NewCachedCodePages.emplace(Page, std::move(Compact));
            }

            const uint64_t H = HashCachedPage(Page);
            NewBloom[(H >> 6) & (BLOOM_WORDS - 1)] |= 1ULL << (H & 63);
            NewBloom[(H >> 15) & (BLOOM_WORDS - 1)] |= 1ULL << ((H >> 9) & 63);

            L1Cleared = false;
            for (size_t i = 0; i < Count; ++i) {
              if (i + PrefetchDist < Count) {
                __builtin_prefetch(&L1Sets[HashL1Index(PageResolved[i + PrefetchDist].first) & L1Mask], 1, 0);
              }
              AddL1EntryToTable(L1Sets, L1Mask, PageResolved[i].first, PageResolved[i].second);
            }
          }

          CachedCodePages.swap(NewCachedCodePages);
          ResetRecentCachedPages();
          if (Cleanup) {
            Cleanup->OldMaps.emplace_back(std::move(NewCachedCodePages));
          }
          CachedPageBloom = NewBloom;
          CachedPageBloomErases = 0;

          for (const auto& [OtherPage, Address] : ExtraPageEntries) {
            InsertCachedCodePage(OtherPage, Address);
          }
          return;
        }

        if (Cleared) {
          // Case B (light thread with cleared L1: |CachedCodePages| <= |Snap->PageIndex|):
          // Iterate this thread's pages and probe Snap->PageIndex, deferring deallocation of
          // dead or oversized per-page sets via DeferredCacheCleanup.
          constexpr size_t PrefetchDist = 8;
          bool AnyErased = false;
          for (auto PageIt = CachedCodePages.begin(); PageIt != CachedCodePages.end();) {
            const auto Page = PageIt->first;
            auto& Entries = PageIt->second;
            const auto RangeIt = Snap->PageIndex.find(Page);
            if (RangeIt == Snap->PageIndex.end()) {
              if (Cleanup) {
                Cleanup->OldSets.emplace_back(std::move(Entries));
              }
              PageIt = CachedCodePages.erase(PageIt);
              AnyErased = true;
              continue;
            }

            ResolvePage(Page, RangeIt->second, Entries);
            if (PageResolved.empty()) {
              if (Cleanup) {
                Cleanup->OldSets.emplace_back(std::move(Entries));
              }
              PageIt = CachedCodePages.erase(PageIt);
              AnyErased = true;
              continue;
            }

            const size_t Count = PageResolved.size();
            const size_t InitialPrefetch = std::min(Count, PrefetchDist);
            for (size_t i = 0; i < InitialPrefetch; ++i) {
              __builtin_prefetch(&L1Sets[HashL1Index(PageResolved[i].first) & L1Mask], 1, 0);
            }

            if (Count != Entries.size()) {
              if (Entries.bucket_count() <= std::max<size_t>(Count * 8, 256)) {
                Entries.clear();
                for (const auto& [Address, HostCode] : PageResolved) {
                  Entries.insert(Address);
                }
              } else {
                fextl::robin_set<uint64_t> Compact;
                Compact.reserve(Count);
                for (const auto& [Address, HostCode] : PageResolved) {
                  Compact.insert(Address);
                }
                if (Cleanup) {
                  Cleanup->OldSets.emplace_back(std::move(Entries));
                }
                Entries = std::move(Compact);
              }
            }

            L1Cleared = false;
            for (size_t i = 0; i < Count; ++i) {
              if (i + PrefetchDist < Count) {
                __builtin_prefetch(&L1Sets[HashL1Index(PageResolved[i + PrefetchDist].first) & L1Mask], 1, 0);
              }
              AddL1EntryToTable(L1Sets, L1Mask, PageResolved[i].first, PageResolved[i].second);
            }
            ++PageIt;
          }

          for (const auto& [OtherPage, Address] : ExtraPageEntries) {
            InsertCachedCodePage(OtherPage, Address);
          }
          if (AnyErased) {
            RebuildCachedPageBloom();
          }
          return;
        }

        // Case C (!Cleared: L2 enabled or sparse L1):
        // Defer L1/L2 repopulation until after all drops so dropping an obsolete page of a
        // multi-page block cannot clobber a surviving entry's new host code.
        fextl::vector<std::pair<uint64_t, uint64_t>> AllResolved;
        bool AnyErased = false;
        for (auto PageIt = CachedCodePages.begin(); PageIt != CachedCodePages.end();) {
          const auto Page = PageIt->first;
          auto& Entries = PageIt->second;
          if (!Snap->PageIndex.contains(Page)) {
            for (const auto Address : Entries) {
              DropCacheEntry(Address);
            }
            if (Cleanup) {
              Cleanup->OldSets.emplace_back(std::move(Entries));
            }
            PageIt = CachedCodePages.erase(PageIt);
            AnyErased = true;
            continue;
          }
          const auto First = AllResolved.size();
          for (auto It = Entries.begin(); It != Entries.end();) {
            const auto Address = *It;
            const auto Found = Snap->Entries.find(Address);
            if (Found == Snap->Entries.end()) {
              DropCacheEntry(Address);
              It = Entries.erase(It);
              continue;
            }
            const auto& CE = Found->second;
            CE.MarkUsed();
            for (const auto CodePage : Snap->CodePagesOf(CE)) {
              if ((CodePage >> 12) != Page) {
                ExtraPageEntries.emplace_back(CodePage >> 12, Address);
              }
            }
            AllResolved.emplace_back(Address, CE.HostCode);
            ++It;
          }
          if (AllResolved.size() == First) {
            if (Cleanup) {
              Cleanup->OldSets.emplace_back(std::move(Entries));
            }
            PageIt = CachedCodePages.erase(PageIt);
            AnyErased = true;
          } else {
            ++PageIt;
          }
        }
        if (AllResolved.empty() && DisableL2Cache()) {
          L1Cleared = true;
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
    }

    // Fallback when CarryPending is still set or no CarriedSnapshot was built (e.g. JIT symbol naming or direct map tests).
    // Short-circuit immediately when NewMap has no code yet, and otherwise batch read-only lookups under NewMap.Lock so
    // thread-local CachedCodePages / L1 / L2 mutations never hold GuestToHostMap::Lock.
    bool NewMapEmpty = false;
    {
      auto lk = NewMap.AcquireReadLock();
      NewMapEmpty = NewMap.CodePages.empty();
    }
    if (NewMapEmpty) {
      if (!L1Cleared) {
        if (!ClearDenseL1()) {
          for (auto& [Page, Entries] : CachedCodePages) {
            for (const auto Address : Entries) {
              DropCacheEntry(Address);
            }
          }
        }
        if (DisableL2Cache()) {
          L1Cleared = true;
        }
      }
      if (!RetargetPending) {
        if (Cleanup && !CachedCodePages.empty()) {
          Cleanup->OldMaps.emplace_back(std::move(CachedCodePages));
          CachedCodePages = {};
        } else {
          CachedCodePages.clear();
        }
        ClearCachedPageBloom();
      }
      return;
    }

    const bool Cleared = L1Cleared || ClearDenseL1();
    if (Cleared && DisableL2Cache()) {
      L1Cleared = true;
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
        if (!Cleared) {
          for (const auto Address : Entries) {
            DropCacheEntry(Address);
          }
        }
        if (RetargetPending) {
          ++PageIt;
        } else {
          if (Cleanup) {
            Cleanup->OldSets.emplace_back(std::move(Entries));
          }
          PageIt = CachedCodePages.erase(PageIt);
          AnyErased = true;
        }
        continue;
      }

      for (const auto Address : BatchMissing) {
        if (!Cleared) {
          DropCacheEntry(Address);
        }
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
        if (Cleanup) {
          Cleanup->OldSets.emplace_back(std::move(Entries));
        }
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

  // Switches Shared to NewMap and drops all L1/L2 entries without repopulating them now.
  // Used for parked threads during exclusive RetireOldCodeBuffers so repopulation runs on the
  // unparked thread's shared lock via RetargetCarriedCode().
  void DeferMoveToGuestToHostMap(GuestToHostMap& NewMap) {
    ClearConfirmedSinglePageAddrs();
    InvalidateAllCachedCode();
    Shared = &NewMap;
    RetargetPending = true;
  }

  // Looks up the entries MoveToGuestToHostMap couldn't find, once the blocks carried into this thread's generation are in place.
  // Requires CodeInvalidationMutex to be held.
  void RetargetCarriedCode(DeferredCacheCleanup* Cleanup = nullptr) {
    if (RetargetPending && !Shared->CarryPending.load(std::memory_order_acquire)) {
      MoveToGuestToHostMap(*Shared, Cleanup);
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
      if (!L1Cleared) {
        for (const auto Entry : It->second) {
          DropCacheEntry(Entry);
        }
      }
      if (HasConfirmedSinglePageAddrs) {
        if (It->second.size() <= 64) {
          for (const auto Entry : It->second) {
            ClearConfirmedSinglePageAddr(Entry);
          }
        } else {
          ClearConfirmedSinglePageAddrs();
        }
      }
      CachedCodePages.erase(It);
      NoteCachedPageErased(1);
      return true;
    }

    if (StartPage == 0 && EndPage >= (std::numeric_limits<uint64_t>::max() >> 12)) {
      if (!L1Cleared) {
        if (!ClearDenseL1()) {
          for (const auto& [Page, Entries] : CachedCodePages) {
            for (const auto Entry : Entries) {
              DropCacheEntry(Entry);
            }
          }
        }
        if (DisableL2Cache()) {
          L1Cleared = true;
        }
      }
      CachedCodePages.clear();
      ClearCachedPageBloom();
      return true;
    }

    const uint64_t PageCount = (EndPage - StartPage) + 1;
    if (PageCount <= 256 && (PageCount <= 16 ? PageCount < CachedCodePages.size() : PageCount * 4 < CachedCodePages.size())) {
      size_t Erased = 0;
      for (uint64_t Page = StartPage; Page <= EndPage; ++Page) {
        if (!MayHaveCachedPage(Page)) {
          continue;
        }
        auto It = CachedCodePages.find(Page);
        if (It == CachedCodePages.end()) {
          continue;
        }
        if (!L1Cleared) {
          for (const auto Entry : It->second) {
            DropCacheEntry(Entry);
          }
        }
        CachedCodePages.erase(It);
        ++Erased;
      }
      if (Erased != 0) {
        ClearConfirmedSinglePageAddrs();
        NoteCachedPageErased(Erased);
        return true;
      }
      return false;
    }

    size_t Erased = 0;
    for (auto It = CachedCodePages.begin(); It != CachedCodePages.end();) {
      if (It->first >= StartPage && It->first <= EndPage) {
        if (!L1Cleared) {
          for (const auto Entry : It->second) {
            DropCacheEntry(Entry);
          }
        }
        It = CachedCodePages.erase(It);
        ++Erased;
      } else {
        ++It;
      }
    }
    if (Erased != 0) {
      ClearConfirmedSinglePageAddrs();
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
            ClearConfirmedSinglePageAddr(Entry);
            if (!L1Cleared) {
              DropCacheEntry(Entry);
            }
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

  // Drops Address from this thread's own L1/L2 (and CachedCodePages if LiveHostCode == 0) only where
  // the cached HostCode does not already match LiveHostCode. Must be called by the owning thread with
  // CodeInvalidationMutex held (shared or exclusive).
  void DropStaleCacheEntry(uint64_t Address, uintptr_t LiveHostCode) {
    auto& L1Bucket = reinterpret_cast<L1Set*>(L1Pointer)[HashL1Index(Address) & L1PointerMask];
    for (auto& Way : L1Bucket.Ways) {
      if (Way.GuestCode == Address && Way.HostCode != LiveHostCode) {
        Way.GuestCode = 0;
      }
    }

    if (!DisableL2Cache()) {
      const uint64_t Masked = Address & (VirtualMemSize - 1);
      const uint64_t PageOffset = Masked & 0x0FFFULL;
      const uint64_t PageIndex = Masked >> 12;
      uintptr_t* Pointers = reinterpret_cast<uintptr_t*>(PagePointer);
      if (const uint64_t LocalPagePointer = Pointers[PageIndex]) {
        auto& Slot = reinterpret_cast<LookupCacheEntry*>(LocalPagePointer)[PageOffset];
        if (Slot.GuestCode == Address && Slot.HostCode != LiveHostCode) {
          Slot.GuestCode = 0;
          Slot.HostCode = 0;
        }
      }
    }

    if (LiveHostCode == 0 && !CachedCodePages.empty()) {
      const uint64_t Page = Address >> 12;
      if (MayHaveCachedPage(Page)) {
        if (auto It = CachedCodePages.find(Page); It != CachedCodePages.end()) {
          if (It->second.erase(Address) != 0) {
            ClearConfirmedSinglePageAddr(Address);
            if (It->second.empty()) {
              CachedCodePages.erase(It);
              NoteCachedPageErased(1);
            }
          }
        }
      }
    }
  }

  void AddBlockLink(uint64_t GuestDestination, FEXCore::Context::ExitFunctionLinkData* HostLink,
                    const FEXCore::Context::BlockDelinkerFunc& delinker, const LookupCacheBaseLockToken& lk) {
    Shared->AddBlockLink(GuestDestination, HostLink, delinker, lk);
  }

  // Invalidates every L1/L2 entry this thread has ever fetched.
  // Safe to call from another thread (cross-thread invalidation rules of ::InvalidateCache apply):
  // the owning thread may be executing JIT code concurrently and only ever observes a cleared guest
  // address, never a dangling host pointer. Requires the CodeInvalidationMutex to be held exclusively.
  // The entries stay listed, for MoveToGuestToHostMap to get them back from the generation the thread moves to.
  void InvalidateAllCachedCode() {
    if (L1Cleared) {
      return;
    }
    if (!ClearDenseL1()) {
      for (auto& [Page, Entries] : CachedCodePages) {
        for (const auto Entry : Entries) {
          DropCacheEntry(Entry);
        }
      }
    }
    if (DisableL2Cache()) {
      L1Cleared = true;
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

  // With enough listed entries relative to L1 sets, walk L1 sequentially in 4 KiB page chunks
  // instead of probing both ways randomly for every address, including evicted entries and entries
  // listed on several pages. Keep the page lists for the move. A sparse L1 is cheaper to invalidate
  // by address, as is required anyway when an address can also be cached in L2.
  bool ClearDenseL1() {
    const size_t NumSets = L1PointerMask + 1;
    const size_t Threshold = NumSets / 8;
    if (!DisableL2Cache() || NumCachedBlocks(Threshold) < Threshold) {
      return false;
    }
    ClearL1Table(reinterpret_cast<L1Set*>(L1Pointer), NumSets);
    return true;
  }

  static void AddL1EntryToSet(L1Set& L1Bucket, uint64_t GuestAddress, uint64_t HostCode) {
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

  static void AddL1EntryToTable(L1Set* L1Sets, size_t L1Mask, uint64_t GuestAddress, uint64_t HostCode) {
    AddL1EntryToSet(L1Sets[HashL1Index(GuestAddress) & L1Mask], GuestAddress, HostCode);
  }

  void AddL1EntryToBucket(L1Set& L1Bucket, uint64_t GuestAddress, uint64_t HostCode) {
    L1Cleared = false;
    AddL1EntryToSet(L1Bucket, GuestAddress, HostCode);
  }

  void AddL1Entry(uint64_t GuestAddress, uint64_t HostCode) {
    L1Cleared = false;
    AddL1EntryToTable(reinterpret_cast<L1Set*>(L1Pointer), L1PointerMask, GuestAddress, HostCode);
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

  static constexpr size_t CONFIRMED_SINGLE_PAGE_SLOTS = 256;
  static_assert((CONFIRMED_SINGLE_PAGE_SLOTS & (CONFIRMED_SINGLE_PAGE_SLOTS - 1)) == 0);

  static constexpr size_t HashConfirmedAddrSlot(uint64_t Address) {
    return static_cast<size_t>((Address ^ (Address >> 4) ^ (Address >> 12)) & (CONFIRMED_SINGLE_PAGE_SLOTS - 1));
  }

  void RecordConfirmedSinglePageAddr(uint64_t Address) {
    if (Address != 0) [[likely]] {
      ConfirmedSinglePageAddrs[HashConfirmedAddrSlot(Address)] = Address;
      HasConfirmedSinglePageAddrs = true;
    }
  }

  void ClearConfirmedSinglePageAddr(uint64_t Address) {
    if (HasConfirmedSinglePageAddrs && Address != 0) {
      auto& Slot = ConfirmedSinglePageAddrs[HashConfirmedAddrSlot(Address)];
      if (Slot == Address) {
        Slot = 0;
      }
    }
  }

  void ClearConfirmedSinglePageAddrs() {
    if (HasConfirmedSinglePageAddrs) {
      ConfirmedSinglePageAddrs.fill(0);
      HasConfirmedSinglePageAddrs = false;
    }
  }

  void ResetRecentCachedPages() {
    RecentCachedPages = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
    RecentCachedPageIdx = {~0U, ~0U, ~0U, ~0U};
    ClearConfirmedSinglePageAddrs();
  }

  void RecordRecentCachedPage(uint64_t Page, uint32_t Idx) {
    if (RecentCachedPages[0] == Page) {
      RecentCachedPageIdx[0] = Idx;
      return;
    }
    if (RecentCachedPages[1] == Page) {
      RecentCachedPages[1] = RecentCachedPages[0];
      RecentCachedPageIdx[1] = RecentCachedPageIdx[0];
    } else if (RecentCachedPages[2] == Page) {
      RecentCachedPages[2] = RecentCachedPages[1];
      RecentCachedPageIdx[2] = RecentCachedPageIdx[1];
      RecentCachedPages[1] = RecentCachedPages[0];
      RecentCachedPageIdx[1] = RecentCachedPageIdx[0];
    } else {
      RecentCachedPages[3] = RecentCachedPages[2];
      RecentCachedPageIdx[3] = RecentCachedPageIdx[2];
      RecentCachedPages[2] = RecentCachedPages[1];
      RecentCachedPageIdx[2] = RecentCachedPageIdx[1];
      RecentCachedPages[1] = RecentCachedPages[0];
      RecentCachedPageIdx[1] = RecentCachedPageIdx[0];
    }
    RecentCachedPages[0] = Page;
    RecentCachedPageIdx[0] = Idx;
  }

  void ClearCachedPageBloom() {
    CachedPageBloom.fill(0);
    CachedPageBloomErases = 0;
    ResetRecentCachedPages();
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
    const size_t NumCachedPages = CachedCodePages.size();
    for (size_t Slot = 0; Slot < RECENT_CACHED_PAGES; ++Slot) {
      if (RecentCachedPages[Slot] == Page) {
        const uint32_t Idx = RecentCachedPageIdx[Slot];
        if (Idx < NumCachedPages) {
          auto HintIt = CachedCodePages.begin() + static_cast<ptrdiff_t>(Idx);
          if (HintIt->first == Page) [[likely]] {
            if (Slot != 0) {
              RecordRecentCachedPage(Page, Idx);
            }
            const bool Added = HintIt->second.insert(Address).second;
            if (Page == (Address >> 12)) {
              RecordConfirmedSinglePageAddr(Address);
            }
            return Added;
          }
        }
        break;
      }
    }
    auto [It, Inserted] = CachedCodePages.try_emplace(Page);
    if (Inserted) {
      MarkCachedPageBloom(Page);
    }
    RecordRecentCachedPage(Page, static_cast<uint32_t>(It - CachedCodePages.begin()));
    const bool Added = It->second.insert(Address).second;
    if (Page == (Address >> 12)) {
      RecordConfirmedSinglePageAddr(Address);
    }
    return Added;
  }

  // Maps from a page index to all blocks in the page that have at some point been fetched into L1/L2.
  // Kept adjacent to CachedPageBloom on a 128-byte boundary so single-page invalidation misses check
  // both empty() and the 512-bit Bloom filter within one cache line without touching heap buckets.
  alignas(128) fextl::robin_map<uint64_t, fextl::robin_set<uint64_t>> CachedCodePages;
  std::array<uint64_t, BLOOM_WORDS> CachedPageBloom {};
  size_t CachedPageBloomErases {};
  // Optional off-lock cleanup sink attached by DeferredCleanupGuard while holding CodeInvalidationMutex.
  DeferredCacheCleanup* ActiveCleanup {};
  bool HasConfirmedSinglePageAddrs {};
  // Direct-mapped thread-local filter of guest addresses confirmed present in CachedCodePages[Address >> 12].
  // Lets TryFindBlockNoFP validate single-page L3 hits in one scalar load without touching robin_set buckets.
  alignas(128) std::array<uint64_t, CONFIRMED_SINGLE_PAGE_SLOTS> ConfirmedSinglePageAddrs {};

  uintptr_t PageMemory {};
  size_t TotalCacheSize {};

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

  constexpr static uint64_t SamplePeriodSeconds {1};
#else
  constexpr static std::chrono::seconds SamplePeriod {1};
#endif
  FEX_CONFIG_OPT(DynamicL1CacheDecreaseCountHeuristic, DYNAMICL1CACHEDECREASECOUNTHEURISTIC);
};
} // namespace FEXCore
