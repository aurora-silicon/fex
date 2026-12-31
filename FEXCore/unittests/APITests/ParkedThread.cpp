// SPDX-License-Identifier: MIT
// A thread that ended can be parked, and a new one then runs with its state. The new thread must get nothing else from the old one, and no
// code that was invalidated in between.
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

namespace {
class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {};
  }
};

struct ParkedThreadEnv {
  static constexpr size_t CallRetStackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};
  uint64_t* CallRetStack {};

  explicit ParkedThreadEnv(bool EnableL2 = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, EnableL2 ? "0" : "1");

    CTX = FEXCore::Context::Context::CreateNewContext(FEXCore::HostFeatures {});
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    auto Ptr = mmap(nullptr, CallRetStackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    CallRetStack = static_cast<uint64_t*>(Ptr);
    Thread->CallRetStackBase = Ptr;
  }

  ~ParkedThreadEnv() {
    CTX->DestroyThread(Thread);
    munmap(CallRetStack, CallRetStackSize);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  // Makes the thread know a block at Address, as if it had run it
  void AddBlock(uint64_t Address, uint64_t HostCode) {
    const std::array<uint64_t, 1> Entries {Address};
    const std::array<uint64_t, 1> Pages {Address & ~0xFFFULL};
    Thread->LookupCache->AddBlockExecutableRange(Thread, Entries, Pages[0], 0x1000);
    Thread->LookupCache->AddBlockMapping(Thread, Address, Pages, reinterpret_cast<void*>(HostCode));
  }

  // Makes the thread have a return address on its call-return stack, as if it had run code with a call
  void Push(uint64_t Address) {
    CallRetStack[0] = Address;
    Thread->CurrentFrame->State.callret_use = FEXCore::Core::CPUState::CALLRET_LEFT;
  }

  auto& L1SetOf(uint64_t Address) {
    using L1Set = FEXCore::LookupCache::L1Set;
    const auto Mask = Thread->LookupCache->GetScaledL1PointerMask() / sizeof(L1Set);
    return reinterpret_cast<L1Set*>(Thread->LookupCache->GetL1Pointer())[FEXCore::LookupCache::HashL1Index(Address) & Mask];
  }

  // As a frontend does it
  void Invalidate(uint64_t Start, uint64_t Length) {
    std::lock_guard lk(CTX->GetCodeInvalidationMutex());
    const bool Dropped = CTX->InvalidateCodeBuffersCodeRange(Start, Length);
    CTX->InvalidateThreadCachedCodeRange(Thread, Start, Length, Dropped);
    if (Dropped) {
      CTX->CountCodeDrop();
    }
  }
};
} // namespace

TEST_CASE("ParkedThread - invalidated code is gone, other code stays") {
  ParkedThreadEnv Env;
  Env.AddBlock(0x10010, 0x5000'0000);
  Env.AddBlock(0x20020, 0x5000'1000);
  Env.Push(0x10010);

  REQUIRE(Env.CTX->ParkThread(Env.Thread));

  SECTION("before a new thread takes it") {
    Env.Invalidate(0x10000, 0x1000);
    Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
  }
  SECTION("after a new thread took it") {
    Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
    Env.Invalidate(0x10000, 0x1000);
  }
  Env.CTX->UnparkThread(Env.Thread);

  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, 0x10010) == 0);
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, 0x20020) == 0x5000'1000);
  // Return addresses into the code that is gone must be gone, too.
  CHECK(Env.CallRetStack[0] == 0);

  // It is a normal thread again.
  Env.Push(0x20020);
  Env.Invalidate(0x20000, 0x1000);
  CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, 0x20020) == 0);
  CHECK(Env.CallRetStack[0] == 0);
}

TEST_CASE("ParkedThread - return addresses into invalidated code are gone from locked memory, too") {
  ParkedThreadEnv Env;
  // mlockall locks all of it. One page is enough for MADV_DONTNEED to fail, and every user may lock that.
  if (mlock(Env.CallRetStack, sysconf(_SC_PAGESIZE)) != 0) {
    SKIP("Not allowed to lock memory");
  }
  auto& NotLocked = Env.CallRetStack[Env.CallRetStackSize / 2 / sizeof(uint64_t)];

  Env.AddBlock(0x10010, 0x5000'0000);
  Env.CallRetStack[0] = 0x10010;
  NotLocked = 0x10010;
  Env.Invalidate(0x10000, 0x1000);
  CHECK(Env.CallRetStack[0] == 0);
  CHECK(NotLocked == 0);
}

TEST_CASE("ParkedThread - code that the old thread was still in when it was dropped is gone, too") {
  ParkedThreadEnv Env {true};
  auto& Cache = *Env.Thread->LookupCache;
  Env.AddBlock(0x10010, 0x5000'0000);
  REQUIRE(Cache.FindBlock(Env.Thread, 0x10010) == 0x5000'0000);

  auto& Set = Env.L1SetOf(0x10010);
  const auto Before = Set;
  Env.Invalidate(0x10000, 0x1000);
  REQUIRE(Cache.FindBlock(Env.Thread, 0x10010) == 0);

  // The dispatcher had already read the entry from L2 and now writes it to L1. The dropped code then makes a call.
  Set = Before;
  Env.Push(0x10010);
  REQUIRE(Cache.FindBlock(Env.Thread, 0x10010) == 0x5000'0000);

  REQUIRE(Env.CTX->ParkThread(Env.Thread));
  Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
  Env.CTX->UnparkThread(Env.Thread);

  CHECK(Cache.FindBlock(Env.Thread, 0x10010) == 0);
  CHECK(Env.CallRetStack[0] == 0);
}

TEST_CASE("ParkedThread - nothing leads to a code buffer that the old thread kept for a signal handler") {
  ParkedThreadEnv Env {true};
  auto& Cache = *Env.Thread->LookupCache;
  Env.AddBlock(0x10010, 0x5000'0000);
  REQUIRE(Cache.FindBlock(Env.Thread, 0x10010) == 0x5000'0000);
  auto& Set = Env.L1SetOf(0x10010);
  const auto Before = Set;

  // The handler compiles code after the buffer was replaced.
  Env.Thread->CurrentFrame->SignalHandlerRefCounter = 1;
  (void)Env.Impl()->StartLargerCodeBuffer(Env.Impl()->GetLatest());
  {
    std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
    Env.Thread->CPUBackend->UpdateCodeBuffer();
  }
  Env.Thread->CurrentFrame->SignalHandlerRefCounter = 0;
  REQUIRE(Cache.FindBlock(Env.Thread, 0x10010) == 0);

  // The signal had interrupted the dispatcher, which had read the entry from L2 and now writes it to L1. The old code then makes a call.
  Set = Before;
  Env.Push(0x10010);

  REQUIRE(Env.CTX->ParkThread(Env.Thread));
  Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
  Env.CTX->UnparkThread(Env.Thread);

  CHECK(Cache.FindBlock(Env.Thread, 0x10010) == 0);
  CHECK(Env.CallRetStack[0] == 0);
}

TEST_CASE("ParkedThread - code of the first step that gets replaced") {
  ParkedThreadEnv Env {GENERATE(false, true)};
  auto& Cache = *Env.Thread->LookupCache;
  const std::array<uint64_t, 1> Entries {0x10010};
  const std::array<uint64_t, 1> Pages {0x10000};
  const std::array<uint64_t, 2> FunctionPages {0x10000, 0x11000};

  // The old thread has run code that counts its entries.
  {
    auto lk = Cache.AcquireWriteLock();
    Cache.AddBlockExecutableRange(Entries, Pages[0], 0x1000, lk);
    REQUIRE(Cache.AddBlockMapping(Entries[0], Pages, reinterpret_cast<void*>(0x5000'0000), lk, 0, true) == 0x5000'0000);
  }
  REQUIRE(Cache.FindSharedBlock(0x10010).Counted);
  REQUIRE(Env.CTX->ParkThread(Env.Thread));

  // Meanwhile another thread has used up the count and made the second step, which has code from one more page.
  {
    auto lk = Cache.AcquireWriteLock();
    for (const auto Page : FunctionPages) {
      Cache.Shared->AddBlockExecutableRange(Entries, Page, 0x1000, lk);
    }
    Cache.Shared->AddBlockMapping(Entries[0], FunctionPages, reinterpret_cast<void*>(0x5000'1000), lk, 0x5000'1000);
  }

  const auto StartNewThread = [&] {
    Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
    Env.CTX->UnparkThread(Env.Thread);
  };
  const auto CheckIsGone = [&] {
    CHECK(Cache.FindBlock(Env.Thread, 0x10010) == 0);
    CHECK(Cache.FindSharedBlock(0x10010).HostCode == 0);
  };

  SECTION("a new thread gets the second step") {
    StartNewThread();
    // It can still enter the old code. That goes here once its count is used up.
    const auto Block = Cache.FindSharedBlock(0x10010);
    CHECK(Block.HostCode == 0x5000'1000);
    CHECK(!Block.Counted);
    CHECK(Cache.FindBlock(Env.Thread, 0x10010) == 0x5000'1000);

    // The cache must know both pages of the new code.
    Env.Invalidate(0x11000, 0x1000);
    CheckIsGone();
  }
  SECTION("the code changes") {
    Env.Invalidate(0x10000, 0x1000);
    StartNewThread();
    CheckIsGone();
  }
  SECTION("only code that the first step didn't have changes") {
    Env.Invalidate(0x11000, 0x1000);
    StartNewThread();
    // The old code is still right. Once its count is used up, nothing leads to it anymore.
    CHECK(Cache.FindSharedBlock(0x10010).HostCode == 0);
    CheckIsGone();
  }
  SECTION("first other code changes, then this one") {
    Env.Invalidate(0x11000, 0x1000);
    Env.Push(0x10010);
    Env.Invalidate(0x10000, 0x1000);
    StartNewThread();
    CheckIsGone();
    CHECK(Env.CallRetStack[0] == 0);
  }
}

TEST_CASE("ParkedThread - only keeps a small call-return stack") {
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  for (const size_t Depth : {100, 4000, 5000, 65536}) {
    CAPTURE(Depth);
    ParkedThreadEnv Env;
    // As the frontend does it
    madvise(Env.CallRetStack, Env.CallRetStackSize, MADV_NOHUGEPAGE);
    const auto ResidentSize = [&] {
      std::vector<unsigned char> Pages(Env.CallRetStackSize / PageSize);
      REQUIRE(mincore(Env.CallRetStack, Env.CallRetStackSize, Pages.data()) == 0);
      return std::count_if(Pages.begin(), Pages.end(), [](auto Page) { return Page & 1; }) * PageSize;
    };

    // The stack starts at a quarter of its size and grows down. Some calls push zeros.
    const auto Top = Env.CallRetStack + Env.CallRetStackSize / 4 / sizeof(uint64_t);
    for (size_t i = 1; i <= Depth; ++i) {
      Top[-2 * static_cast<ptrdiff_t>(i)] = i % 3 ? 0x10010 : 0;
      Top[-2 * static_cast<ptrdiff_t>(i) + 1] = i % 3 ? 0x5000'0000 : 0;
    }
    REQUIRE(ResidentSize() >= Depth * 16);

    REQUIRE(Env.CTX->ParkThread(Env.Thread));
    // The page that tells how deep the stack was can count, too.
    CHECK(ResidentSize() <= 64 * 1024 + PageSize);

    Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
    Env.CTX->UnparkThread(Env.Thread);
    // A new thread finds what a normal one leaves.
    CHECK(Top[-2] == (Depth > 4096 ? 0 : 0x10010));
  }
}

TEST_CASE("ParkedThread - gives back the memory that its L1 cache has grown by") {
  using FEXCore::LookupCache;
  constexpr size_t MinSize = LookupCache::MIN_L1_SETS * sizeof(LookupCache::L1Set);
  constexpr size_t GrownSize = MinSize * 4;
  const size_t PageSize = sysconf(_SC_PAGESIZE);
  ParkedThreadEnv Env;
  auto& Cache = *Env.Thread->LookupCache;
  const auto SmallMask = Cache.GetScaledL1PointerMask();
  const auto Grown = reinterpret_cast<uint8_t*>(Cache.GetL1Pointer() + MinSize);
  const auto ResidentPages = [&] {
    std::vector<unsigned char> Pages((GrownSize - MinSize) / PageSize);
    REQUIRE(mincore(Grown, GrownSize - MinSize, Pages.data()) == 0);
    return std::count_if(Pages.begin(), Pages.end(), [](auto Page) { return Page & 1; });
  };

  // One block in the part that stays, and one behind it
  constexpr uint64_t Kept = 0x40040;
  constexpr uint64_t Lost = 0x10010;
  Cache.ResizeL1(Env.Thread, LookupCache::MIN_L1_SETS * 4);
  Env.AddBlock(Kept, 0x5000'0000);
  Env.AddBlock(Lost, 0x5000'1000);
  REQUIRE(reinterpret_cast<uint8_t*>(&Env.L1SetOf(Kept)) < Grown);
  REQUIRE(reinterpret_cast<uint8_t*>(&Env.L1SetOf(Lost)) >= Grown);
  REQUIRE(ResidentPages() > 0);

  REQUIRE(Env.CTX->ParkThread(Env.Thread));
  CHECK(Cache.GetScaledL1PointerMask() == SmallMask);
  CHECK(ResidentPages() == 0);
  // Writable memory counts against RLIMIT_DATA. The kernel can't write there anymore. This has to be the system call: the function from glibc
  // can write there itself, and would crash.
  CHECK(::syscall(SYS_getrandom, Grown, 1, 0) == -1);

  SECTION("a new thread finds both blocks") {
    Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
    CHECK(Env.Thread->CurrentFrame->State.L1Mask == SmallMask);
    Env.CTX->UnparkThread(Env.Thread);
    CHECK(Env.L1SetOf(Kept).Ways[0].GuestCode == Kept);
    CHECK(Cache.FindBlock(Env.Thread, Kept) == 0x5000'0000);
    CHECK(Cache.FindBlock(Env.Thread, Lost) == 0x5000'1000);
  }
  SECTION("a block that was invalidated doesn't come back when the cache grows again") {
    Env.Invalidate(0x10000, 0x1000);
    Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
    Env.CTX->UnparkThread(Env.Thread);
    Cache.ResizeL1(Env.Thread, LookupCache::MIN_L1_SETS * 4);
    CHECK(Cache.FindBlock(Env.Thread, Kept) == 0x5000'0000);
    CHECK(Cache.FindBlock(Env.Thread, Lost) == 0);
  }
}

TEST_CASE("ParkedThread - gets the same state as a new thread") {
  ParkedThreadEnv Env;
  FEXCore::Core::CPUState State {};
  State.rip = 0x1234;
  for (size_t i = 0; i < State.NUM_GPRS; ++i) {
    State.gregs[i] = 0x100 + i;
  }
  State.mxcsr = 0x7F80;
  State.FCW = 0xF7F;
  State.fs_cached = 0x7000;
  State.DeferredSignalRefCount.Store(3);

  REQUIRE(Env.CTX->ParkThread(Env.Thread));

  auto Frame = Env.Thread->CurrentFrame;
  memset(static_cast<void*>(&Frame->State), 0xAB, sizeof(Frame->State));
  Frame->ReturningStackLocation = 1;
  Frame->InSyscallInfo = 1;
  Frame->SynchronousFaultData.FaultToTopAndGeneratedException = true;
  Frame->SignalHandlerRefCounter = 1;
  Frame->HasSeccompFilter = 1;
  Frame->AFPActive = 1;
  Frame->SUDMode = 1;
  Frame->AvxHighDirtyMask = 0;
  Frame->SUDOffset = 1;
  Frame->SUDLength = 1;
  Frame->L1VictimOffset = 16;
  Frame->SeenCodeDrops = 1;
  Env.Thread->ExclusiveStore = {.Addr = 1, .Store = 1, .Size = 1};

  Env.CTX->ResetParkedThread(Env.Thread, State);
  Env.CTX->UnparkThread(Env.Thread);

  auto New = Env.CTX->CreateThread(&State);
  auto NewFrame = New->CurrentFrame;

  // If this doesn't compile, CpuStateFrame has a new member. See if ResetParkedThread has to reset it, and check it here.
  const auto& [NewState, ReturningStackLocation, InSyscallInfo, SynchronousFaultData, SignalHandlerRefCounter, HasSeccompFilter, NewThread,
               Pointers, AFPActive, SUDMode, AvxHighDirtyMask, SUDOffset, SUDLength, L1VictimOffset, SeenCodeDrops, CodeDropsPointer,
               DispatcherSerialize, CompileHotBlock, UnlinkedExit] = *NewFrame;

  CHECK(NewThread == New);
  CHECK(Frame->Thread == Env.Thread);
  CHECK(Frame->State.L1Pointer == Env.Thread->LookupCache->GetL1Pointer());
  CHECK(Frame->State.L1Mask == Env.Thread->LookupCache->GetScaledL1PointerMask());
  CHECK(Frame->Pointers.L2Pointer == Env.Thread->LookupCache->GetPagePointer());
  CHECK(Frame->Pointers.DispatcherLoopTop == Pointers.DispatcherLoopTop);
  CHECK(Frame->Pointers.ExitFunctionLinker == Pointers.ExitFunctionLinker);

  // Every thread has its own L1 cache. All else is the same.
  Frame->State.L1Pointer = NewState.L1Pointer;
  CHECK(memcmp(&Frame->State, &NewState, sizeof(Frame->State)) == 0);

  CHECK(Frame->ReturningStackLocation == ReturningStackLocation);
  CHECK(Frame->InSyscallInfo == InSyscallInfo);
  CHECK(Frame->SynchronousFaultData.FaultToTopAndGeneratedException == SynchronousFaultData.FaultToTopAndGeneratedException);
  CHECK(Frame->SignalHandlerRefCounter == SignalHandlerRefCounter);
  CHECK(Frame->HasSeccompFilter == HasSeccompFilter);
  CHECK(Frame->AFPActive == AFPActive);
  CHECK(Frame->SUDMode == SUDMode);
  CHECK(Frame->AvxHighDirtyMask == AvxHighDirtyMask);
  CHECK(Frame->SUDOffset == SUDOffset);
  CHECK(Frame->SUDLength == SUDLength);
  CHECK(Frame->L1VictimOffset == L1VictimOffset);
  CHECK(Frame->SeenCodeDrops == SeenCodeDrops);
  CHECK(Frame->CodeDropsPointer == CodeDropsPointer);
  CHECK(Frame->DispatcherSerialize == DispatcherSerialize);
  CHECK(Frame->CompileHotBlock == CompileHotBlock);
  CHECK(Frame->UnlinkedExit == UnlinkedExit);
  CHECK(Env.Thread->ExclusiveStore.Size == New->ExclusiveStore.Size);

  Env.CTX->DestroyThread(New);
}

TEST_CASE("ParkedThread - the call-return stack isn't taken for empty because the one of the creator is") {
  using FEXCore::Core::CPUState;
  ParkedThreadEnv Env;
  Env.Push(0x10010);
  CPUState Creator {};
  Creator.callret_use = CPUState::CALLRET_EMPTY;

  REQUIRE(Env.CTX->ParkThread(Env.Thread));
  Env.CTX->ResetParkedThread(Env.Thread, Creator);
  Env.CTX->UnparkThread(Env.Thread);
  CHECK(Env.Thread->CurrentFrame->State.callret_use == CPUState::CALLRET_LEFT);

  // No code was dropped, so the new thread has what the old one left.
  REQUIRE(Env.CallRetStack[0] == 0x10010);
  Env.AddBlock(0x10010, 0x5000'0000);
  Env.Invalidate(0x10000, 0x1000);
  CHECK(Env.CallRetStack[0] == 0);

  auto New = Env.CTX->CreateThread(&Creator);
  CHECK(New->CurrentFrame->State.callret_use == CPUState::CALLRET_LEFT);
  Env.CTX->DestroyThread(New);
}

TEST_CASE("ParkedThread - follows to a new code buffer") {
  ParkedThreadEnv Env;
  auto Old = Env.Impl()->GetLatest();
  REQUIRE(Env.Thread->LookupCache->Shared == Old->LookupCache.get());

  SECTION("that comes while it is parked") {
    REQUIRE(Env.CTX->ParkThread(Env.Thread));
    (void)Env.Impl()->StartLargerCodeBuffer(Old);
    Env.Impl()->RetireOldCodeBuffers();
  }
  SECTION("that came before") {
    (void)Env.Impl()->StartLargerCodeBuffer(Old);
    Env.Impl()->RetireOldCodeBuffers();
    REQUIRE(Env.CTX->ParkThread(Env.Thread));
  }

  // Otherwise it would keep the old one's memory.
  CHECK(Env.Impl()->GetLatest() != Old);
  CHECK(Env.Thread->LookupCache->Shared == Env.Impl()->GetLatest()->LookupCache.get());
}

TEST_CASE("ParkedThread - a thread that ended in a signal handler isn't kept") {
  ParkedThreadEnv Env;
  Env.Thread->CurrentFrame->SignalHandlerRefCounter = 1;
  CHECK(!Env.CTX->ParkThread(Env.Thread));
  CHECK(!Env.Thread->Parked);
}

TEST_CASE("ParkedThread - defers cache repopulation across turnovers and respects invalidation while parked") {
  ParkedThreadEnv Env;
  auto& Cache = *Env.Thread->LookupCache;
  constexpr uint64_t PageA = 0x20000;
  constexpr uint64_t PageB = 0x21000;
  constexpr uint64_t GuestA = PageA + 0x10;
  constexpr uint64_t GuestB = PageB + 0x10;

  Env.AddBlock(GuestA, 0x5000'0000);
  Env.AddBlock(GuestB, 0x5000'1000);
  REQUIRE(Cache.LookupL1(GuestA) == 0x5000'0000);
  REQUIRE(Cache.LookupL1(GuestB) == 0x5000'1000);

  auto Gen0 = Env.Impl()->GetLatest();
  std::weak_ptr<FEXCore::CPU::CodeBuffer> WeakGen0 = Gen0;

  REQUIRE(Env.CTX->ParkThread(Env.Thread));

  // Turnover 1 while parked: Gen0 -> Gen1. Publish carried entries backed by real headers in Gen1
  // so Turnover 2's CarrySurvivingBlocks can lock and copy GuestA into Gen2.
  auto Gen1 = Env.Impl()->StartLargerCodeBuffer(Gen0);
  const auto AllocDummyBlock = [](FEXCore::CPU::CodeBuffer& Buf, uint64_t GuestRIP) -> uint64_t {
    using HeaderT = FEXCore::CPU::CPUBackend::JITCodeHeader;
    using TailT = FEXCore::CPU::CPUBackend::JITCodeTail;
    const size_t BlockSize = FEXCore::AlignUp(sizeof(HeaderT) + sizeof(TailT), 16);
    auto Alloc = Buf.AtomicAllocateBuffer(BlockSize);
    REQUIRE(Alloc.BufferAllocationOffset != nullptr);
    memset(Alloc.BufferAllocationOffset, 0, BlockSize);
    auto* Header = reinterpret_cast<HeaderT*>(Alloc.BufferAllocationOffset);
    Header->OffsetToBlockTail = sizeof(HeaderT);
    auto* Tail = reinterpret_cast<TailT*>(Alloc.BufferAllocationOffset + sizeof(HeaderT));
    Tail->Size = BlockSize;
    Tail->RIP = GuestRIP;
    return reinterpret_cast<uint64_t>(Alloc.BufferAllocationOffset);
  };
  const size_t DummySize = FEXCore::AlignUp(sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader) + sizeof(FEXCore::CPU::CPUBackend::JITCodeTail), 16);
  const uint64_t Gen1HostA = AllocDummyBlock(*Gen1, GuestA);
  const uint64_t Gen1HostB = AllocDummyBlock(*Gen1, GuestB);
  {
    auto& NewMap = *Gen1->LookupCache;
    auto lk = NewMap.AcquireWriteLock();
    NewMap.CarriedStorage = fextl::make_unique<FEXCore::GuestToHostMap::CarriedSnapshot>();
    NewMap.AddCarriedBlock({0x1000, DummySize, {{GuestA, 0x1000}}, {PageA}}, Gen1HostA, lk, NewMap.CarriedStorage.get());
    NewMap.AddCarriedBlock({0x2000, DummySize, {{GuestB, 0x2000}}, {PageB}}, Gen1HostB, lk, NewMap.CarriedStorage.get());
    NewMap.PublishCarriedSnapshot(lk);
  }
  Gen0.reset();
  Env.Impl()->RetireOldCodeBuffers();

  // Parked thread released Gen0 and switched Shared to Gen1, but deferred L1 repopulation.
  CHECK(Cache.Shared == Gen1->LookupCache.get());
  CHECK(Cache.LookupL1(GuestA) == 0);
  CHECK(Cache.LookupL1(GuestB) == 0);

  // Invalidate GuestB while still parked.
  Env.Invalidate(PageB, 0x1000);

  // Unpark and run RetargetCarriedCode under shared CodeInvalidationMutex (as CompileBlockLocked does).
  Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
  Env.CTX->UnparkThread(Env.Thread);
  {
    FEXCore::LookupCache::DeferredCacheCleanup Cleanup;
    std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
    Cache.RetargetCarriedCode(&Cleanup);
  }
  CHECK(Cache.LookupL1(GuestA) == Gen1HostA);
  CHECK(Cache.LookupL1(GuestB) == 0);

  // A second turnover while parked drops WeakGen0 (Gen0 is no longer ReuseSource either)
  // and carries GuestA into Gen2 because RetargetCarriedCode marked it used in Gen1's snapshot.
  REQUIRE(Env.CTX->ParkThread(Env.Thread));
  auto Gen2 = Env.Impl()->StartLargerCodeBuffer(Gen1);
  Gen1.reset();
  Env.Impl()->RetireOldCodeBuffers();
  CHECK(Cache.Shared == Gen2->LookupCache.get());
  CHECK(WeakGen0.expired());
  Env.CTX->ResetParkedThread(Env.Thread, FEXCore::Core::CPUState {});
  Env.CTX->UnparkThread(Env.Thread);
  {
    FEXCore::LookupCache::DeferredCacheCleanup Cleanup;
    std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
    Cache.RetargetCarriedCode(&Cleanup);
  }
  const uint64_t Gen2HostA = Cache.LookupL1(GuestA);
  CHECK(Gen2HostA != 0);
  CHECK(Gen2HostA != Gen1HostA);
  CHECK(Cache.LookupL1(GuestB) == 0);
}
