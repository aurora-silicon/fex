// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/SharedCodeBufferManager.h"

#include <FEXCore/fextl/memory.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>

#ifndef _WIN32
#include <FEXCore/Utils/PrctlUtils.h>
#endif

namespace FEXCore::CPU {
static constexpr size_t INITIAL_CODE_SIZE = 1024 * 1024 * 16;
// We don't want to move above 128MB atm because that means we will have to encode longer jumps
static constexpr size_t MAX_CODE_SIZE = 1024 * 1024 * 128;

CodeBuffer::BlockStartBitmap::~BlockStartBitmap() {
  Destroy();
}

void CodeBuffer::BlockStartBitmap::Init(uintptr_t BaseAddr, size_t UsableSizeBytes) {
  Destroy();
  Base = BaseAddr;
  UsableSize = UsableSizeBytes;
  const size_t NumSlots = (UsableSize + Granularity - 1) >> GranularityShift;
  WordCount = (NumSlots + 63) >> 6;
  if (WordCount == 0) {
    return;
  }
  AllocSize = FEXCore::AlignUp(WordCount * sizeof(uint64_t), FEXCore::Utils::FEX_PAGE_SIZE);
  Words = static_cast<uint64_t*>(FEXCore::Allocator::VirtualAlloc(AllocSize, false));
  LOGMAN_THROW_A_FMT(!!Words, "Couldn't allocate BlockStartBitmap");
}

void CodeBuffer::BlockStartBitmap::Destroy() {
  if (Words) {
    FEXCore::Allocator::VirtualFree(Words, AllocSize);
    Words = nullptr;
    AllocSize = 0;
    WordCount = 0;
    Base = 0;
    UsableSize = 0;
  }
}

void CodeBuffer::BlockStartBitmap::Reset(size_t UsedBytes) {
  if (!Words || UsedBytes == 0) {
    return;
  }
  const size_t ClampedUsed = std::min(UsedBytes, UsableSize);
  const size_t MaxSlots = (ClampedUsed + Granularity - 1) >> GranularityShift;
  const size_t MaxWords = std::min(WordCount, (MaxSlots + 63) >> 6);
  for (size_t i = 0; i < MaxWords; ++i) {
    std::atomic_ref<uint64_t>(Words[i]).store(0, std::memory_order_relaxed);
  }
}

CodeBuffer::CodeBuffer(size_t Size, bool ShouldBeNamed)
  : AllocatedSize(Size) {
  Ptr = static_cast<uint8_t*>(FEXCore::Allocator::VirtualAlloc(Size, true));
  LOGMAN_THROW_A_FMT(!!Ptr, "Couldn't allocate code buffer");

  // Protect the last page of the allocated buffer to trigger SIGSEGV on write access
  uintptr_t LastPageAddr = AlignDown(reinterpret_cast<uintptr_t>(Ptr) + Size - 1, FEXCore::Utils::FEX_PAGE_SIZE);
  if (!FEXCore::Allocator::VirtualProtect(reinterpret_cast<void*>(LastPageAddr), FEXCore::Utils::FEX_PAGE_SIZE,
                                          FEXCore::Allocator::ProtectOptions::None)) {
    LogMan::Msg::EFmt("Failed to mprotect last page of code buffer.");
  }

  if (ShouldBeNamed) {
    FEXCore::Allocator::VirtualName("FEXMemJIT", Ptr, Size);
  }

  // Huge-pages reduce the amount of iTLB misses dramatically when it works.
  FEXCore::Allocator::VirtualTHPControl(Ptr, Size, FEXCore::Allocator::THPControl::Enable);

  LookupCache = fextl::make_unique<GuestToHostMap>();

  CodeBufferEnd = Ptr + UsableSize();
  CodeBufferOffset = Ptr;
  BlockStarts.Init(reinterpret_cast<uintptr_t>(Ptr), UsableSize());
}

CodeBuffer::~CodeBuffer() {
  FEXCore::Allocator::VirtualFree(Ptr, AllocatedSize);
}

SharedCodeBufferManager::SharedCodeBufferManager() {
  FEX_CONFIG_OPT(GlobalJITNaming, GLOBALJITNAMING);
  FEX_CONFIG_OPT(LibraryJITNaming, LIBRARYJITNAMING);
  FEX_CONFIG_OPT(BlockJITNaming, BLOCKJITNAMING);

  // Only name the JIT buffers if perf JIT naming is disabled.
  // `perf top` prefers VMA names over the JIT symbols file for some reason.
  // Breaks memory tracking when naming is enabled, but it's a debug feature so it isn't expected to be enabled by default.
  NameJITBuffers = !(GlobalJITNaming || LibraryJITNaming || BlockJITNaming);
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::AllocateNewLocked(size_t Size, std::unique_lock<std::mutex>& lk) {
#ifndef _WIN32
  // MDWE (Memory-Deny-Write-Execute) is a new Linux 6.3 feature.
  // It's equivalent to systemd's `MemoryDenyWriteExecute` but implemented entirely in the kernel.
  //
  // MDWE prevents applications from creating RWX memory mappings.
  // This prevents FEX from doing anything JIT related, as FEX uses RWX for JIT memory mappings.
  //
  // A potential workaround to make FEX work with MDWE is to call mprotect every time we need to write or modify code.
  // Alternatively, FEX could use a memory mirror where one half is mapped as RW and the other is RX.
  //
  // Once MDWE is enabled with the prctl, the feature is sealed and it can /NOT/ be turned off.
  //
  // Status of MDWE is queried through prctl using `PR_GET_MDWE`:
  // -1: The kernel doesn't support MDWE
  // 0: MDWE is supported but disabled
  // >0: MDWE is enabled, hence prohibiting RWX mappings
  int MDWE = ::prctl(PR_GET_MDWE, 0, 0, 0, 0);
  if (MDWE != -1 && MDWE != 0) {
    LogMan::Msg::EFmt("MDWE was set to 0x{:x} which means FEX can't allocate executable memory", MDWE);
  }
#endif

  auto Buffer = fextl::make_shared<CodeBuffer>(Size, NameJITBuffers);

  // Replacing an existing generation: ask for the older generations to be retired at the next safe point.
  const bool Replacing = !!Latest;
  if (Replacing) {
    Replaced.push_back(std::move(Latest));
  }

  Latest = Buffer;

  if (Replacing) {
    RetirePending.store(true, std::memory_order_release);
  }

  lk.unlock();
  OnCodeBufferAllocated(Buffer);

  return Buffer;
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::GetLatest() {
  std::unique_lock lk {LatestMutex};
  if (!Latest) {
    return AllocateNewLocked(INITIAL_CODE_SIZE, lk);
  }
  return Latest;
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::StartLargerCodeBuffer(const fextl::shared_ptr<CodeBuffer>& ExpectedCurrent) {
  std::unique_lock lk {LatestMutex};
  if (!Latest) {
    return AllocateNewLocked(INITIAL_CODE_SIZE, lk);
  }
  if (Latest != ExpectedCurrent) {
    return Latest;
  }

  auto NewCodeBufferSize = Latest->TotalAllocationSize();
  NewCodeBufferSize = std::min<size_t>(NewCodeBufferSize * 2, MAX_CODE_SIZE);
  return AllocateNewLocked(NewCodeBufferSize, lk);
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::StartMaximalCodeBuffer() {
  std::unique_lock lk {LatestMutex};
  return AllocateNewLocked(MAX_CODE_SIZE, lk);
}

fextl::vector<fextl::shared_ptr<CodeBuffer>> SharedCodeBufferManager::TakeReplaced() {
  std::scoped_lock lk {LatestMutex};
  fextl::vector<fextl::shared_ptr<CodeBuffer>> Out;
  Out.swap(Replaced);
  return Out;
}
} // namespace FEXCore::CPU
