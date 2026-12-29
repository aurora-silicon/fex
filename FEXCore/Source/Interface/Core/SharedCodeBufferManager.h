// SPDX-License-Identifier: MIT
/*
$info$
category: code buffer ~ Thread shared code buffer management
tags: backend|shared
$end_info$
*/
#pragma once

#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>

namespace FEXCore {
struct GuestToHostMap;
struct HotSMCMutationTracker;
}

namespace FEXCore::CPU {
struct CodeBuffer {
  // Lock-free, async-signal-safe bitmap recording 16-byte-aligned JITCodeHeader starts
  // inside [Base, Base + UsableSize). One bit per 16 bytes (~0.78% memory overhead).
  struct BlockStartBitmap {
    static constexpr size_t Granularity = 16;
    static constexpr size_t GranularityShift = 4;

    BlockStartBitmap() = default;
    ~BlockStartBitmap();

    BlockStartBitmap(const BlockStartBitmap&) = delete;
    BlockStartBitmap& operator=(const BlockStartBitmap&) = delete;
    BlockStartBitmap(BlockStartBitmap&&) = delete;
    BlockStartBitmap& operator=(BlockStartBitmap&&) = delete;

    // Returns false if there isn't enough memory.
    [[nodiscard]]
    bool Init(uintptr_t BaseAddr, size_t UsableSizeBytes);
    void Destroy();
    void Reset(size_t UsedBytes);

    void MarkOffset(size_t Offset) {
      LOGMAN_THROW_A_FMT((Offset & (Granularity - 1)) == 0, "Block start offset must be 16-byte aligned");
      const size_t Slot = Offset >> GranularityShift;
      const size_t WordIdx = Slot >> 6;
      LOGMAN_THROW_A_FMT(WordIdx < WordCount, "Block start offset out of bitmap range");
      std::atomic_ref<uint64_t>(Words[WordIdx]).fetch_or(1ULL << (Slot & 63), std::memory_order_release);
    }

    void MarkAddress(const void* BlockBegin) {
      const auto Addr = reinterpret_cast<uintptr_t>(BlockBegin);
      LOGMAN_THROW_A_FMT(Addr >= Base && Addr < Base + UsableSize, "Block start address out of CodeBuffer range");
      MarkOffset(Addr - Base);
    }

    [[nodiscard]]
    uintptr_t FindBlockStart(uintptr_t HostPC) const {
      if (!Words || HostPC < Base || HostPC >= Base + UsableSize) {
        return 0;
      }
      const size_t Slot = (HostPC - Base) >> GranularityShift;
      size_t WordIdx = Slot >> 6;
      const size_t BitIdx = Slot & 63;
      const uint64_t Mask = ~0ULL >> (63 - BitIdx);
      uint64_t Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_relaxed) & Mask;
      while (Word == 0) {
        if (WordIdx == 0) {
          return 0;
        }
        --WordIdx;
        Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_relaxed);
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      const size_t FoundBit = 63 - std::countl_zero(Word);
      const size_t FoundSlot = (WordIdx << 6) | FoundBit;
      return Base + (FoundSlot << GranularityShift);
    }

    void CollectOffsets(size_t UsedBytes, fextl::vector<uint32_t>& Out) const {
      Out.clear();
      if (!Words || UsedBytes == 0) {
        return;
      }
      const size_t ClampedUsed = std::min(UsedBytes, UsableSize);
      const size_t MaxSlots = (ClampedUsed + Granularity - 1) >> GranularityShift;
      const size_t MaxWords = std::min(WordCount, (MaxSlots + 63) >> 6);
      if (MaxWords == 0) {
        return;
      }
      const size_t LastWordValidBits = MaxSlots - ((MaxWords - 1) << 6);
      const uint64_t LastWordMask = LastWordValidBits >= 64 ? ~0ULL : ((1ULL << LastWordValidBits) - 1ULL);

      size_t TotalBits = 0;
      for (size_t WordIdx = 0; WordIdx < MaxWords; ++WordIdx) {
        uint64_t Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_relaxed);
        if (WordIdx + 1 == MaxWords) {
          Word &= LastWordMask;
        }
        TotalBits += static_cast<size_t>(std::popcount(Word));
      }
      if (TotalBits == 0) {
        return;
      }
      Out.reserve(TotalBits);
      for (size_t WordIdx = 0; WordIdx < MaxWords; ++WordIdx) {
        uint64_t Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_relaxed);
        if (WordIdx + 1 == MaxWords) {
          Word &= LastWordMask;
        }
        while (Word != 0) {
          const size_t Bit = std::countr_zero(Word);
          const size_t Slot = (WordIdx << 6) | Bit;
          const size_t Offset = Slot << GranularityShift;
          if (Offset < ClampedUsed) {
            Out.push_back(static_cast<uint32_t>(Offset));
          }
          Word &= Word - 1;
        }
      }
      std::atomic_thread_fence(std::memory_order_acquire);
    }

    [[nodiscard]]
    size_t GetWordCount() const {
      return WordCount;
    }

  private:
    uintptr_t Base {};
    size_t UsableSize {};
    size_t WordCount {};
    size_t AllocSize {};
    uint64_t* Words {};
  };

  fextl::unique_ptr<GuestToHostMap> LookupCache;

  // Set once this generation has been superseded by a newer one and its lookup data was dropped
  // (see ContextImpl::RetireOldCodeBuffers). The memory stays valid while any thread still references it.
  bool Retired {false};

  // Set once the move to the next generation has been asked for, see SharedCodeBufferManager::RequestNextIfNearlyFull.
  std::atomic<bool> NearlyFull {};

  // UsableSize() is less than Size if the system doesn't provide that much memory.
  CodeBuffer(size_t Size, bool ShouldBeNamed, fextl::shared_ptr<HotSMCMutationTracker> HotSMC = nullptr);
  CodeBuffer(const CodeBuffer&) = delete;
  CodeBuffer& operator=(const CodeBuffer&) = delete;
  CodeBuffer(CodeBuffer&& oth) = delete;
  CodeBuffer& operator=(CodeBuffer&&) = delete;

  ~CodeBuffer();

  // Atomically allocate a fixed size buffer out of the current allocated codebuffer.
  // Lockless because it's just a linear allocator.
  struct CodeBufferAllocation {
    const uint8_t* BufferBase;
    uint8_t* BufferAllocationOffset;
  };

  CodeBufferAllocation AtomicAllocateBuffer(size_t Size) {
    Size = FEXCore::AlignUp(Size, 16);

    auto ExpectedOffset = CodeBufferOffset.load(std::memory_order_relaxed);
    LOGMAN_THROW_A_FMT(reinterpret_cast<uintptr_t>(ExpectedOffset) % 16 == 0, "Buffer needs to always be 16B aligned!");

    while (true) {
      if (static_cast<size_t>(CodeBufferEnd - ExpectedOffset) < Size) {
        // Couldn't fit.
        return {};
      }

      if (CodeBufferOffset.compare_exchange_weak(ExpectedOffset, ExpectedOffset + Size, std::memory_order_release, std::memory_order_relaxed)) {
        // Managed to fit.
        return {
          .BufferBase = Ptr,
          .BufferAllocationOffset = ExpectedOffset,
        };
      }
    }
  }

  // Has the kernel provide the memory for the next Size bytes of code. Other threads may be writing code there already.
  void TouchNext(size_t Size) {
    uint8_t* const Begin = CodeBufferOffset.load(std::memory_order_relaxed);
    uint8_t* const End = Begin + std::min<size_t>(Size, CodeBufferEnd - Begin);
    if (Begin >= End) {
      return;
    }
    std::atomic_ref<uint8_t>(*Begin).fetch_or(0, std::memory_order_relaxed);
    const size_t NextPageOffset = FEXCore::AlignDown(static_cast<size_t>(Begin - Ptr), HostPageStep) + HostPageStep;
    for (auto Byte = Ptr + NextPageOffset; Byte < End; Byte += HostPageStep) {
      std::atomic_ref<uint8_t>(*Byte).fetch_or(0, std::memory_order_relaxed);
    }
  }

  // Returns the total number of bytes available for storing code
  size_t UsableSize() const {
    return UsableBytes;
  }

  // Returns the num of bytes currently allocated from the allocator.
  size_t AllocatedSpaceUsed() const {
    return CodeBufferOffset.load(std::memory_order_acquire) - Ptr;
  }

  // Advisory relaxed snapshot for hot threshold checks (e.g. RequestNextIfNearlyFull).
  size_t AllocatedSpaceUsedRelaxed() const {
    return CodeBufferOffset.load(std::memory_order_relaxed) - Ptr;
  }

  // Returns the number of immutable bytes reserved at offset 0 (e.g. ARM64EC trampoline island).
  size_t ReservedHeaderSize() const {
    return ReservedHeaderBytes;
  }

  // Trivially reset the allocator (preserving any immutable offset-0 trampoline island).
  void Reset() {
    BlockStarts.Reset(AllocatedSpaceUsed());
    CodeBufferOffset.store(Ptr + ReservedHeaderBytes, std::memory_order_release);
  }

  // Returns the base of the buffer.
  uint8_t* GetBufferBase() const {
    return Ptr;
  }

  void MarkBlockStart(const void* BlockBegin) {
    BlockStarts.MarkAddress(BlockBegin);
  }

  [[nodiscard]]
  uintptr_t FindBlockStart(uintptr_t HostPC) const {
    return BlockStarts.FindBlockStart(HostPC);
  }

  void CollectBlockStartOffsets(fextl::vector<uint32_t>& Out) const {
    BlockStarts.CollectOffsets(AllocatedSpaceUsed(), Out);
  }

  [[nodiscard]]
  const BlockStartBitmap& GetBlockStartBitmap() const {
    return BlockStarts;
  }

private:
  // Allocates the memory for Size bytes of code. Returns false if the system doesn't provide it.
  bool TryAllocate(size_t Size);

  uint8_t* Ptr;
  uint8_t* CodeBufferEnd;
  std::span<uint8_t> Reservation; // All of the memory, with the guards around the code
  size_t UsableBytes;
  size_t ReservedHeaderBytes {};
  size_t HostPageStep {FEXCore::Utils::FEX_PAGE_SIZE};

  // Code buffer allocation information.
  std::atomic<uint8_t*> CodeBufferOffset {};

  BlockStartBitmap BlockStarts;
};

/**
 * A manager that coordinates access to the CodeBuffer used for compiling new code across threads.
 *
 * The CodeBuffer is managed as a partially persistent data structure:
 * - Exactly one CodeBuffer is now designated as "active", which means data can be appended to it
 * - Lossy modifications to the active CodeBuffer will not invalidate any data in use by other threads (which is what enables save CodeBuffer sharing across threads)
 * - Instead, such lossy modifications trigger a new "version" of the data in the modifying thread. Old versions of the CodeBuffer persist as read-only data for use by the other threads.
 * - The other threads can update their version of the CodeBuffer. This will decrease the reference count and eventually trigger deallocation of the old version
 */
class SharedCodeBufferManager {
public:
  struct CodeBufferSizeLimits {
    size_t InitialSize;
    size_t MaxSize;
  };

  static CodeBufferSizeLimits ResolveCodeBufferSizes(uint64_t ConfiguredInitial, uint64_t ConfiguredMax);

  SharedCodeBufferManager();
  virtual ~SharedCodeBufferManager();

  HotSMCMutationTracker* GetHotSMCTracker() const {
    return HotSMCTracker.get();
  }

  size_t GetInitialCodeBufferSize() const {
    return InitialCodeSize;
  }

  size_t GetMaxCodeBufferSize() const {
    return MaxCodeSize;
  }

  // Get the CodeBuffer that was most recently allocated.
  // This is the only CodeBuffer that data may be written to.
  fextl::shared_ptr<CodeBuffer> GetLatest();

  // Allocate a new CodeBuffer with geometric growth up to an internal maximum. It's smaller if the system is short of memory.
  // If another thread already replaced ExpectedCurrent, returns that newer buffer instead of allocating another one.
  fextl::shared_ptr<CodeBuffer> StartLargerCodeBuffer(const fextl::shared_ptr<CodeBuffer>& ExpectedCurrent);

  // Asks for the move to the next generation if Buffer, the latest one, is nearly full. All threads can go on in Buffer while the next one
  // gets their blocks. Without that, the first one that finds no space left would have to compile everything it runs meanwhile.
  void RequestNextIfNearlyFull(CodeBuffer& Buffer) {
    if (Buffer.AllocatedSpaceUsedRelaxed() >= Buffer.UsableSize() / 8 * 7 && !Buffer.NearlyFull.load(std::memory_order_relaxed) &&
        !Buffer.NearlyFull.exchange(true, std::memory_order_relaxed)) {
      RetirePending.store(true, std::memory_order_release);
    }
  }

  // Allocates the generation after ExpectedCurrent, which stays the latest one until SwitchToNextCodeBuffer, or until there is no space
  // left in it. If another thread already replaced ExpectedCurrent, returns that newer buffer instead.
  fextl::shared_ptr<CodeBuffer> PrepareNextCodeBuffer(const fextl::shared_ptr<CodeBuffer>& ExpectedCurrent);
  // Makes the generation from PrepareNextCodeBuffer the latest one, if there is one and it isn't yet
  void SwitchToNextCodeBuffer();

  // Allocate a new CodeBuffer with maximum internal size, or a smaller one if the system is short of memory.
  // Subsequent calls to GetLatest will point to the returned buffer.
  fextl::shared_ptr<CodeBuffer> StartMaximalCodeBuffer();

  virtual void OnCodeBufferAllocated(const std::shared_ptr<CodeBuffer>&) {};

  // Take ownership of all generations replaced since the last RetireOldCodeBuffers call.
  fextl::vector<fextl::shared_ptr<CodeBuffer>> TakeReplaced();

  // Set whenever a new generation replaces an existing one. Consumed by ContextImpl::CompileBlock, which has
  // ContextImpl::RetireOldCodeBuffers run on an internal thread.
  std::atomic<bool> RetirePending {false};

  // Returns the latest CodeBuffer without allocating one. May be nullptr before the first allocation.
  CodeBuffer* GetLatestIfAllocated() const {
    return LatestRaw.load(std::memory_order_acquire);
  }

#ifndef _WIN32
  void LockBeforeFork();
  void UnlockAfterFork(bool Child);
#endif

private:
  // Process-wide hot-mutated inline-SMC tracker shared across all CodeBuffer generations so
  // graduated RIPs persist across CodeBuffer turnovers. Declared before Latest/Next/Replaced so
  // it outlives every generation's GuestToHostMap.
  fextl::shared_ptr<HotSMCMutationTracker> HotSMCTracker;

  mutable FEXCore::ForkableUniqueMutex LatestMutex;
  fextl::shared_ptr<CodeBuffer> Latest;
  std::atomic<CodeBuffer*> LatestRaw {nullptr};
  // See PrepareNextCodeBuffer
  fextl::shared_ptr<CodeBuffer> Next;
  fextl::vector<fextl::shared_ptr<CodeBuffer>> Replaced;

  fextl::shared_ptr<CodeBuffer> CreateCodeBuffer(size_t Size);
  fextl::shared_ptr<CodeBuffer> AllocateNewLocked(size_t Size, std::unique_lock<FEXCore::ForkableUniqueMutex>& lk);

  size_t SizeOfNext() const {
    return std::min<size_t>(Latest->UsableSize() * 2, MaxCodeSize);
  }

  size_t InitialCodeSize {};
  size_t MaxCodeSize {};
  bool NameJITBuffers {true};
};
} // namespace FEXCore::CPU
