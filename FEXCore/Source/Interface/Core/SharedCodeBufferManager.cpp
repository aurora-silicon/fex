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

// Nothing can access the guards around the code, so running out of the buffer crashes. 64 KB matches Windows allocation granularity and is
// a multiple of all host page sizes. With less, what the kernel places next to the buffer would often not be aligned to 16 KB, and take up
// more memory where the kernel uses larger pages than the process.
static constexpr size_t CODE_GUARD_SIZE = 64ULL * 1024;

static size_t GetCodeBufferPMDSize() {
#ifdef _WIN32
  // Windows/Wine GetSystemInfo() always reports 4 KB pages even on 16 KB ARM64 Linux hosts.
  // Aligning to 32 MB satisfies both 16 KB ARM64 HPAGE_PMD_SIZE (32 MB) and 4 KB PMD (2 MB).
  return PMD_SIZE_16K;
#else
  return FEXCore::Allocator::GetHostPageSize() >= 16384 ? PMD_SIZE_16K : PMD_SIZE_4K;
#endif
}

static uint32_t LastError() {
#ifdef _WIN32
  return ::GetLastError();
#else
  return errno;
#endif
}

struct CodeMemory {
  std::span<uint8_t> Reservation; // What to free. Has a guard behind the code, and on Linux also one in front of it.
  uint8_t* Code;                  // nullptr if the system doesn't provide that much, for the reason in Error
  uint32_t Error;
};

static CodeMemory AllocateCodeMemory(size_t Size) {
  using FEXCore::Allocator::ProtectOptions;
  const size_t PMDSize = GetCodeBufferPMDSize();
  const size_t Alignment = Size >= PMDSize ? PMDSize : (Size >= PMD_SIZE_4K ? PMD_SIZE_4K : FEXCore::Utils::FEX_PAGE_SIZE);
#ifdef _WIN32
  const size_t ReservedSize = Size + CODE_GUARD_SIZE;
  auto* const Code = static_cast<uint8_t*>(FEXCore::Allocator::VirtualAllocAligned(ReservedSize, Alignment, true));
  if (!Code) {
    return {.Error = LastError()};
  }

  // Protect the trailing guard region after the PMD-aligned RWX body to trigger SIGSEGV on overflow
  // without shrinking or splitting the executable huge-page VMA.
  if (!FEXCore::Allocator::VirtualProtect(Code + Size, CODE_GUARD_SIZE, ProtectOptions::None)) {
    LogMan::Msg::EFmt("Failed to mprotect guard page of code buffer.");
  }
  return {.Reservation = {Code, ReservedSize}, .Code = Code};
#else
  constexpr int Flags = MAP_PRIVATE | MAP_ANONYMOUS;
  const size_t ReservedSize = CODE_GUARD_SIZE + Size + CODE_GUARD_SIZE;
  const size_t OverSize = ReservedSize + Alignment;
  // With MAP_GROWSDOWN the kernel counts the code as stack instead of against RLIMIT_DATA, where it would count in full.
  void* const Raw = FEXCore::Allocator::mmap(nullptr, OverSize, PROT_NONE, Flags | MAP_GROWSDOWN, -1, 0);
  if (!Raw || Raw == MAP_FAILED) {
    return {.Error = LastError()};
  }

  // Only keep the aligned code and its guards.
  auto* const Begin = static_cast<uint8_t*>(Raw);
  auto* const Code = reinterpret_cast<uint8_t*>(FEXCore::AlignUp(reinterpret_cast<uintptr_t>(Begin) + CODE_GUARD_SIZE, Alignment));
  auto* const Reserved = Code - CODE_GUARD_SIZE;
  auto* const End = Reserved + ReservedSize;
  if (Reserved != Begin) {
    FEXCore::Allocator::munmap(Begin, Reserved - Begin);
  }
  FEXCore::Allocator::munmap(End, Begin + OverSize - End);

  // The guard in front of the code replaces the part that could grow. If the system refuses to provide the memory for the code, the
  // reservation stays as it is, so nothing else can get in between before it's freed.
  if (FEXCore::Allocator::mmap(Reserved, CODE_GUARD_SIZE, PROT_NONE, Flags | MAP_FIXED, -1, 0) != Reserved ||
      !FEXCore::Allocator::VirtualProtect(Code, Size, ProtectOptions::Read | ProtectOptions::Write | ProtectOptions::Exec)) {
    const uint32_t Error = LastError();
    FEXCore::Allocator::munmap(Reserved, ReservedSize);
    return {.Error = Error};
  }
  return {.Reservation = {Reserved, ReservedSize}, .Code = Code};
#endif
}

CodeBuffer::BlockStartBitmap::~BlockStartBitmap() {
  Destroy();
}

bool CodeBuffer::BlockStartBitmap::Init(uintptr_t BaseAddr, size_t UsableSizeBytes) {
  Destroy();
  const size_t NumSlots = (UsableSizeBytes + Granularity - 1) >> GranularityShift;
  const size_t NumWords = (NumSlots + 63) >> 6;
  if (NumWords == 0) {
    return true;
  }
  const size_t NumBytes = FEXCore::AlignUp(NumWords * sizeof(uint64_t), FEXCore::Utils::FEX_PAGE_SIZE);
  Words = static_cast<uint64_t*>(FEXCore::Allocator::VirtualAlloc(NumBytes, false));
  if (!Words) {
    return false;
  }
  Base = BaseAddr;
  UsableSize = UsableSizeBytes;
  WordCount = NumWords;
  AllocSize = NumBytes;
  return true;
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

  Size = FEXCore::AlignUp(Size, CODE_GUARD_SIZE);
  // A smaller buffer only gets full sooner, so make do with that if the system is short of memory.
  while (!TryAllocate(Size)) {
    if (Size <= MIN_CODE_SIZE) {
      ERROR_AND_DIE_FMT("Couldn't allocate even the smallest code buffer, see the errors above");
    }
    Size = FEXCore::AlignUp(std::max(Size / 2, MIN_CODE_SIZE), CODE_GUARD_SIZE);
  }

  if (ShouldBeNamed) {
    FEXCore::Allocator::VirtualName("FEXMemJIT", Ptr, UsableBytes);
  }

  // Huge-pages reduce the amount of iTLB misses dramatically when it works.
  FEXCore::Allocator::VirtualTHPControl(Ptr, UsableBytes, FEXCore::Allocator::THPControl::Enable);

  LookupCache = fextl::make_unique<GuestToHostMap>(std::move(HotSMC));

  CodeBufferEnd = Ptr + UsableSize();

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
      .FastLeafFmodF =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafFmodF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafExp2F =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafExp2F) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafExpF =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafExpF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafSinF =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafSinF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafCosF =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafCosF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafLog2F =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafLog2F) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
      .FastLeafAtan2F =
        offsetof(FEXCore::Core::InternalThreadState, FastLeafAtan2F) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState),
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

bool CodeBuffer::TryAllocate(size_t Size) {
  const auto Memory = AllocateCodeMemory(Size);
  if (!Memory.Code) {
    LogMan::Msg::EFmt("Couldn't allocate a code buffer of {} MiB: error {}", Size / 1024 / 1024, Memory.Error);
    return false;
  }
  if (!BlockStarts.Init(reinterpret_cast<uintptr_t>(Memory.Code), Size)) {
    LogMan::Msg::EFmt("Couldn't allocate the block starts for a code buffer of {} MiB: error {}", Size / 1024 / 1024, LastError());
    FEXCore::Allocator::VirtualFree(Memory.Reservation.data(), Memory.Reservation.size());
    return false;
  }
  Reservation = Memory.Reservation;
  Ptr = Memory.Code;
  UsableBytes = Size;
  return true;
}

CodeBuffer::~CodeBuffer() {
  FEXCore::Allocator::VirtualFree(Reservation.data(), Reservation.size());
}

SharedCodeBufferManager::CodeBufferSizeLimits SharedCodeBufferManager::ResolveCodeBufferSizes(uint64_t ConfiguredInitial, uint64_t ConfiguredMax) {
  const size_t DefaultMax = DEFAULT_MAX_CODE_SIZE;
  const size_t HardMax = HARD_MAX_CODE_SIZE;

  const size_t RawMax = ConfiguredMax != 0 ? static_cast<size_t>(std::min<uint64_t>(ConfiguredMax, HardMax)) : DefaultMax;
  const size_t MaxSize = std::min(FEXCore::AlignUp(std::clamp<size_t>(RawMax, MIN_CODE_SIZE, HardMax), CODE_GUARD_SIZE), HardMax);

  const size_t RawInitial = ConfiguredInitial != 0 ? static_cast<size_t>(std::min<uint64_t>(ConfiguredInitial, MaxSize)) : DEFAULT_INITIAL_CODE_SIZE;
  const size_t InitialSize = std::min(FEXCore::AlignUp(std::clamp<size_t>(RawInitial, MIN_CODE_SIZE, MaxSize), CODE_GUARD_SIZE), MaxSize);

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

  const auto Limits = ResolveCodeBufferSizes(ConfiguredInitialCodeBufferSize(), ConfiguredMaxCodeBufferSize());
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
