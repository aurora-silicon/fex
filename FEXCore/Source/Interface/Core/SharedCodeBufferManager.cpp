// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/SharedCodeBufferManager.h"
#ifdef ARCHITECTURE_arm64ec
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"
#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Debug/InternalThreadState.h>
#endif

#include <FEXCore/fextl/memory.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>

#ifndef _WIN32
#include <FEXCore/Utils/PrctlUtils.h>
#include <cerrno>
#include <sys/mman.h>
#endif

namespace FEXCore::CPU {
static constexpr size_t PMD_SIZE_4K = 1024ULL * 1024 * 2;
static constexpr size_t PMD_SIZE_16K = 1024ULL * 1024 * 32;
static constexpr size_t MIN_CODE_SIZE = 1024ULL * 1024 * 16;
#ifdef _WIN32
// The whole buffer is committed at once here, and nobody has measured a larger one.
static constexpr size_t DEFAULT_INITIAL_CODE_SIZE = 1024ULL * 1024 * 32;
#else
// Large programs that start with a small buffer fill several in a row, and each time their live blocks get copied and linked again.
// The kernel only backs the pages that code gets written to, so small programs don't use more memory. The whole buffer still counts with
// vm.overcommit_memory=2 and after mlockall, so don't go higher without a good reason.
static constexpr size_t DEFAULT_INITIAL_CODE_SIZE = 1024ULL * 1024 * 128;
#endif
// ExitFunctionLink checks IsInt26(BranchOffset) and falls back to the indirect jump thunk +
// IndirectBlockDelinker for inter-block links beyond +-128 MiB on all platforms (including
// ARM64EC, where direct EC calls load targets from CpuStateFrame::Pointers and any future
// PC-relative caller of the offset-0 trampoline island must likewise check IsInt26). Scaling up
// to 512 MiB avoids repeated full-generation retirements in large workloads.
static constexpr size_t DEFAULT_MAX_CODE_SIZE = 1024ULL * 1024 * 512;
// Cap configurable max below UINT32_MAX so CodeCacheHeader::CodeBufferSize and
// BlockStartBitmap::CollectOffsets (uint32_t) cannot overflow.
static constexpr size_t HARD_MAX_CODE_SIZE = 1024ULL * 1024 * 2048;

static size_t GetCodeBufferPMDSize() {
#ifdef _WIN32
  // Windows/Wine GetSystemInfo() always reports 4 KB pages even on 16 KB ARM64 Linux hosts.
  // Aligning to 32 MB satisfies both 16 KB ARM64 HPAGE_PMD_SIZE (32 MB) and 4 KB PMD (2 MB).
  return PMD_SIZE_16K;
#else
  return FEXCore::Allocator::GetHostPageSize() >= 16384 ? PMD_SIZE_16K : PMD_SIZE_4K;
#endif
}

static size_t GetCodeBufferGuardSize() {
#ifdef _WIN32
  // 64 KB matches Windows allocation granularity and is a multiple of 4 KB, 16 KB, and 64 KB host pages,
  // ensuring the trailing PROT_NONE guard never splits the preceding PMD-aligned RWX VMA.
  return 64ULL * 1024;
#else
  return std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
#endif
}

struct CodeMemory {
  std::span<uint8_t> Reservation; // What to free. Has a guard behind the code, and on Linux also one in front of it.
  uint8_t* Code;
};

static CodeMemory AllocateCodeMemory(size_t Size, size_t GuardSize) {
  const size_t PMDSize = GetCodeBufferPMDSize();
  const size_t Alignment = Size >= PMDSize ? PMDSize : (Size >= PMD_SIZE_4K ? PMD_SIZE_4K : FEXCore::Utils::FEX_PAGE_SIZE);
#ifdef _WIN32
  const size_t ReservedSize = Size + GuardSize;
  auto* const Code = static_cast<uint8_t*>(FEXCore::Allocator::VirtualAllocAligned(ReservedSize, Alignment, true));
  LOGMAN_THROW_A_FMT(!!Code, "Couldn't allocate code buffer");

  // Protect the trailing guard region after the PMD-aligned RWX body to trigger SIGSEGV on overflow
  // without shrinking or splitting the executable huge-page VMA.
  if (!FEXCore::Allocator::VirtualProtect(Code + Size, GuardSize, FEXCore::Allocator::ProtectOptions::None)) {
    LogMan::Msg::EFmt("Failed to mprotect guard page of code buffer.");
  }
  return {{Code, ReservedSize}, Code};
#else
  const size_t ReservedSize = GuardSize + Size + GuardSize + Alignment;
  void* const Reserved = FEXCore::Allocator::mmap(nullptr, ReservedSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (Reserved == MAP_FAILED) {
    ERROR_AND_DIE_FMT("Couldn't reserve {} MiB for a code buffer: {}", ReservedSize / 1024 / 1024, errno);
  }

  auto* const Code = reinterpret_cast<uint8_t*>(FEXCore::AlignUp(reinterpret_cast<uintptr_t>(Reserved) + GuardSize, Alignment));
  // With MAP_GROWSDOWN the kernel counts the code as stack instead of against RLIMIT_DATA, where it would count in full. It can't grow, as
  // at least GuardSize in front of it stays reserved. This is within FEX's own reservation, so its allocator doesn't have to know.
  if (::mmap(Code, Size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_GROWSDOWN, -1, 0) == MAP_FAILED) {
    ERROR_AND_DIE_FMT("Couldn't map a code buffer of {} MiB: {}", Size / 1024 / 1024, errno);
  }
  return {{static_cast<uint8_t*>(Reserved), ReservedSize}, Code};
#endif
}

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

CodeBuffer::CodeBuffer(size_t Size, bool ShouldBeNamed, fextl::shared_ptr<HotSMCMutationTracker> HotSMC) {
#ifndef _WIN32
  HostPageStep = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
#else
  HostPageStep = FEXCore::Utils::FEX_PAGE_SIZE;
#endif

  const size_t GuardSize = GetCodeBufferGuardSize();
  UsableBytes = FEXCore::AlignUp(Size, GuardSize);
  const auto Memory = AllocateCodeMemory(UsableBytes, GuardSize);
  Reservation = Memory.Reservation;
  Ptr = Memory.Code;

  if (ShouldBeNamed) {
    FEXCore::Allocator::VirtualName("FEXMemJIT", Ptr, UsableBytes);
  }

  // Huge-pages reduce the amount of iTLB misses dramatically when it works.
  FEXCore::Allocator::VirtualTHPControl(Ptr, UsableBytes, FEXCore::Allocator::THPControl::Enable);

  LookupCache = fextl::make_unique<GuestToHostMap>(std::move(HotSMC));

  CodeBufferEnd = Ptr + UsableSize();
  BlockStarts.Init(reinterpret_cast<uintptr_t>(Ptr), UsableSize());

#ifdef ARCHITECTURE_arm64ec
  {
    const Arm64ECTrampolineIslandOffsets Offsets {
      .CallRetSP = offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp),
      .ExitFunctionEC = offsetof(FEXCore::Core::CpuStateFrame, Pointers.ExitFunctionEC),
      .DirectCallECLeaf0Arg = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DirectCallECLeaf0Arg),
      .DirectCallECLeaf1Arg = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DirectCallECLeaf1Arg),
      .DirectCallECLeafSafe =
        offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafSafe) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .DirectCallECLeafWriteX0 =
        offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX0) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .DirectCallECLeafWriteX1 =
        offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX1) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafQPC = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafQPC),
      .FastLeafEnterCS = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafEnterCS),
      .FastLeafLeaveCS = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafLeaveCS),
      .FastLeafAcquireSRWEx = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafAcquireSRWEx),
      .FastLeafAcquireSRWSh = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafAcquireSRWSh),
      .FastLeafReleaseSRWSh = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafReleaseSRWSh),
      .FastLeafReleaseSRWEx = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafReleaseSRWEx),
      .FastLeafTlsSetValue =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafTlsSetValue) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafTlsGetValue =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafTlsGetValue) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafGetCurrentThreadId = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentThreadId) -
                                    offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafGetCurrentProcessId = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentProcessId) -
                                     offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafGetLastError =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafGetLastError) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafSetLastError =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafSetLastError) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafGetCurrentThread =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentThread) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafGetCurrentProcess = offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentProcess) -
                                   offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafGetProcessHeap =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafGetProcessHeap) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafMemMove =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafMemMove) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafMemSet =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafMemSet) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
    };
    ARMEmitter::Emitter Emit(Ptr, Arm64ECTrampolineLayout::TotalAlignedSize);
    ReservedHeaderBytes = EmitArm64ECTrampolineIsland(Emit, Offsets);
    LOGMAN_THROW_A_FMT(ReservedHeaderBytes == Arm64ECTrampolineLayout::TotalAlignedSize,
                       "ARM64EC trampoline island size mismatch");
    ARMEmitter::Emitter::ClearICache(Ptr, ReservedHeaderBytes);
  }
#endif
  CodeBufferOffset = Ptr + ReservedHeaderBytes;
}

CodeBuffer::~CodeBuffer() {
  FEXCore::Allocator::VirtualFree(Reservation.data(), Reservation.size());
}

SharedCodeBufferManager::CodeBufferSizeLimits
SharedCodeBufferManager::ResolveCodeBufferSizes(uint64_t ConfiguredInitial, uint64_t ConfiguredMax, size_t DefaultInitial, size_t GuardSize) {
  const size_t DefaultMax = DEFAULT_MAX_CODE_SIZE;
  const size_t HardMax = HARD_MAX_CODE_SIZE;
  const size_t Align = std::max<size_t>(GuardSize, FEXCore::Utils::FEX_PAGE_SIZE);

  const size_t RawMax = ConfiguredMax != 0 ? static_cast<size_t>(std::min<uint64_t>(ConfiguredMax, HardMax)) : DefaultMax;
  const size_t MaxSize = std::min(FEXCore::AlignUp(std::clamp<size_t>(RawMax, MIN_CODE_SIZE, HardMax), Align), HardMax);

  const size_t RawInitial =
    ConfiguredInitial != 0 ? static_cast<size_t>(std::min<uint64_t>(ConfiguredInitial, MaxSize)) : DefaultInitial;
  const size_t InitialSize = std::min(FEXCore::AlignUp(std::clamp<size_t>(RawInitial, MIN_CODE_SIZE, MaxSize), Align), MaxSize);

  return {
    .InitialSize = InitialSize,
    .MaxSize = MaxSize,
  };
}

SharedCodeBufferManager::SharedCodeBufferManager()
  : HotSMCTracker {fextl::make_shared<HotSMCMutationTracker>()} {
  FEX_CONFIG_OPT(GlobalJITNaming, GLOBALJITNAMING);
  FEX_CONFIG_OPT(LibraryJITNaming, LIBRARYJITNAMING);
  FEX_CONFIG_OPT(BlockJITNaming, BLOCKJITNAMING);
  FEX_CONFIG_OPT(ConfiguredInitialCodeBufferSize, INITIALCODEBUFFERSIZE);
  FEX_CONFIG_OPT(ConfiguredMaxCodeBufferSize, MAXCODEBUFFERSIZE);

  // Only name the JIT buffers if perf JIT naming is disabled.
  // `perf top` prefers VMA names over the JIT symbols file for some reason.
  // Breaks memory tracking when naming is enabled, but it's a debug feature so it isn't expected to be enabled by default.
  NameJITBuffers = !(GlobalJITNaming || LibraryJITNaming || BlockJITNaming);

  const auto Limits = ResolveCodeBufferSizes(ConfiguredInitialCodeBufferSize(), ConfiguredMaxCodeBufferSize(), DEFAULT_INITIAL_CODE_SIZE,
                                             GetCodeBufferGuardSize());
  InitialCodeSize = Limits.InitialSize;
  MaxCodeSize = Limits.MaxSize;
}

SharedCodeBufferManager::~SharedCodeBufferManager() = default;

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::CreateCodeBuffer(size_t Size) {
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

  return fextl::make_shared<CodeBuffer>(Size, NameJITBuffers, HotSMCTracker);
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::AllocateNewLocked(size_t Size, std::unique_lock<FEXCore::ForkableUniqueMutex>& lk) {
  auto Buffer = CreateCodeBuffer(Size);

  // Replacing an existing generation: ask for the older generations to be retired at the next safe point.
  const bool Replacing = !!Latest;
  if (Replacing) {
    Replaced.push_back(std::move(Latest));
    // Until RetireOldCodeBuffers has carried the blocks that keep running into it
    Buffer->LookupCache->CarryPending.store(true, std::memory_order_relaxed);
  }

  Latest = Buffer;
  LatestRaw.store(Latest.get(), std::memory_order_release);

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
    return AllocateNewLocked(InitialCodeSize, lk);
  }
  return Latest;
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::StartLargerCodeBuffer(const fextl::shared_ptr<CodeBuffer>& ExpectedCurrent) {
  std::unique_lock lk {LatestMutex};
  if (!Latest) {
    return AllocateNewLocked(InitialCodeSize, lk);
  }
  if (Latest != ExpectedCurrent) {
    return Latest;
  }

  if (Next) {
    // RetireOldCodeBuffers is still copying blocks into it. It goes on with that, and then retires the current one.
    Replaced.push_back(std::exchange(Latest, std::exchange(Next, nullptr)));
    LatestRaw.store(Latest.get(), std::memory_order_release);
    return Latest;
  }

  return AllocateNewLocked(SizeOfNext(), lk);
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::PrepareNextCodeBuffer(const fextl::shared_ptr<CodeBuffer>& ExpectedCurrent) {
  size_t NextSize = 0;
  {
    std::scoped_lock lk {LatestMutex};
    if (Latest != ExpectedCurrent) {
      return Latest;
    }
    if (Next) {
      return Next;
    }
    NextSize = SizeOfNext();
  }

  // Perform VMA/guard/THP/trampoline allocation outside LatestMutex so concurrent GetLatest()
  // callers and compilers on other threads are never blocked behind kernel allocation.
  auto Buffer = CreateCodeBuffer(NextSize);
  Buffer->LookupCache->CarryPending.store(true, std::memory_order_relaxed);

  bool Published = false;
  fextl::shared_ptr<CodeBuffer> Result;
  {
    std::scoped_lock lk {LatestMutex};
    if (Latest != ExpectedCurrent) {
      Result = Latest;
    } else if (Next) {
      Result = Next;
    } else {
      Next = Buffer;
      Result = Buffer;
      Published = true;
    }
  }
  if (Published) {
    OnCodeBufferAllocated(Buffer);
  }
  return Result;
}

void SharedCodeBufferManager::SwitchToNextCodeBuffer() {
  std::scoped_lock lk {LatestMutex};
  if (Next) {
    Replaced.push_back(std::exchange(Latest, std::exchange(Next, nullptr)));
    LatestRaw.store(Latest.get(), std::memory_order_release);
  }
}

fextl::shared_ptr<CodeBuffer> SharedCodeBufferManager::StartMaximalCodeBuffer() {
  std::unique_lock lk {LatestMutex};
  return AllocateNewLocked(MaxCodeSize, lk);
}

fextl::vector<fextl::shared_ptr<CodeBuffer>> SharedCodeBufferManager::TakeReplaced() {
  std::scoped_lock lk {LatestMutex};
  fextl::vector<fextl::shared_ptr<CodeBuffer>> Out;
  Out.swap(Replaced);
  return Out;
}

#ifndef _WIN32
void SharedCodeBufferManager::LockBeforeFork() {
  LatestMutex.lock();
  if (HotSMCTracker) {
    HotSMCTracker->LockBeforeFork();
  }
}

void SharedCodeBufferManager::UnlockAfterFork(bool Child) {
  if (HotSMCTracker) {
    HotSMCTracker->UnlockAfterFork(Child);
  }
  if (!Child) {
    LatestMutex.unlock();
    return;
  }

  LatestMutex.StealAndDropActiveLocks();
  // The thread that was about to fill the next one, or was at it, only exists in the parent. The child starts again when it compiles
  // something.
  if (Next) {
    // That thread's own reference keeps it alive in the child. Don't take it for one that has blocks to carry.
    Next->Retired = true;
    Next.reset();
    Latest->LookupCache->LinksFrozen.store(false, std::memory_order_relaxed);
    // It wouldn't have the links that the child adds now.
    Latest->LookupCache->LinkedExits.reset();
  }
  if (Latest) {
    Latest->NearlyFull.store(false, std::memory_order_relaxed);
  }
  if (!Replaced.empty()) {
    // The thread that was about to retire these only exists in the parent
    RetirePending.store(true, std::memory_order_relaxed);
  }
}
#endif
} // namespace FEXCore::CPU
