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

namespace FEXCore {
struct GuestToHostMap;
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

    void Init(uintptr_t BaseAddr, size_t UsableSizeBytes);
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
      uint64_t Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_acquire) & Mask;
      while (Word == 0) {
        if (WordIdx == 0) {
          return 0;
        }
        --WordIdx;
        Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_acquire);
      }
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
      for (size_t WordIdx = 0; WordIdx < MaxWords; ++WordIdx) {
        uint64_t Word = std::atomic_ref<uint64_t>(Words[WordIdx]).load(std::memory_order_acquire);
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

  CodeBuffer(size_t Size, bool ShouldBeNamed);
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
    LOGMAN_THROW_A_FMT(reinterpret_cast<uintptr_t>(CodeBufferOffset.load()) % 16 == 0, "Buffer needs to always be 16B aligned!");

    auto ExpectedOffset = CodeBufferOffset.load(std::memory_order_relaxed);
    auto DesiredOffset = ExpectedOffset + Size;

    if (DesiredOffset > CodeBufferEnd) {
      // Couldn't fit.
      return {};
    }

    while (!CodeBufferOffset.compare_exchange_strong(ExpectedOffset, DesiredOffset)) {
      DesiredOffset = ExpectedOffset + Size;

      if (DesiredOffset > CodeBufferEnd) {
        // Couldn't fit.
        return {};
      }
    }

    // Managed to fit.
    return {
      .BufferBase = Ptr,
      .BufferAllocationOffset = ExpectedOffset,
    };
  }

  // Returns the total number of bytes available for storing code
  size_t UsableSize() const {
    return UsableBytes;
  }

  // Returns the full size of the buffer, including the trailing guard page(s).
  size_t TotalAllocationSize() const {
    return AllocatedSize;
  }

  // Returns the num of bytes currently allocated from the allocator.
  size_t AllocatedSpaceUsed() const {
    return CodeBufferOffset - Ptr;
  }

  // Returns the number of immutable bytes reserved at offset 0 (e.g. ARM64EC trampoline island).
  size_t ReservedHeaderSize() const {
    return ReservedHeaderBytes;
  }

  // Trivially reset the allocator (preserving any immutable offset-0 trampoline island).
  void Reset() {
    BlockStarts.Reset(AllocatedSpaceUsed());
    CodeBufferOffset = Ptr + ReservedHeaderBytes;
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
  uint8_t* Ptr;
  uint8_t* CodeBufferEnd;
  size_t UsableBytes;
  size_t AllocatedSize; // UsableBytes + trailing guard region; see UsableSize()
  size_t ReservedHeaderBytes {};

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

  static CodeBufferSizeLimits ResolveCodeBufferSizes(uint64_t ConfiguredInitial, uint64_t ConfiguredMax, size_t DefaultInitial, size_t GuardSize);

  SharedCodeBufferManager();
  virtual ~SharedCodeBufferManager() = default;

  size_t GetInitialCodeBufferSize() const {
    return InitialCodeSize;
  }

  size_t GetMaxCodeBufferSize() const {
    return MaxCodeSize;
  }

  // Get the CodeBuffer that was most recently allocated.
  // This is the only CodeBuffer that data may be written to.
  fextl::shared_ptr<CodeBuffer> GetLatest();

  // Allocate a new CodeBuffer with geometric growth up to an internal maximum.
  // If another thread already replaced ExpectedCurrent, returns that newer buffer instead of allocating another one.
  fextl::shared_ptr<CodeBuffer> StartLargerCodeBuffer(const fextl::shared_ptr<CodeBuffer>& ExpectedCurrent);

  // Allocate a new CodeBuffer with maximum internal size.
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
    std::scoped_lock lk {LatestMutex};
    return Latest.get();
  }

  // Lifetime-safe shared_ptr variant for callers without exclusive CodeInvalidationMutex.
  fextl::shared_ptr<CodeBuffer> GetLatestSharedIfAllocated() const {
    std::scoped_lock lk {LatestMutex};
    return Latest;
  }

  // Lock-free pointer identity snapshot for fast equality checks against a thread's CurrentCodeBuffer.
  // Never dereference the returned pointer; call GetLatestSharedIfAllocated() if it differs.
  const CodeBuffer* GetLatestRawPtr() const {
    return LatestRawPtr.load(std::memory_order_acquire);
  }

#ifndef _WIN32
  void LockBeforeFork();
  void UnlockAfterFork(bool Child);
#endif

private:
  mutable FEXCore::ForkableUniqueMutex LatestMutex;
  fextl::shared_ptr<CodeBuffer> Latest;
  std::atomic<const CodeBuffer*> LatestRawPtr {nullptr};
  fextl::vector<fextl::shared_ptr<CodeBuffer>> Replaced;

  fextl::shared_ptr<CodeBuffer> AllocateNewLocked(size_t Size, std::unique_lock<FEXCore::ForkableUniqueMutex>& lk);

  size_t InitialCodeSize {};
  size_t MaxCodeSize {};
  bool NameJITBuffers {true};
};
} // namespace FEXCore::CPU
