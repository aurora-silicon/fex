// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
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
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>

using FEXCore::GuestToHostMap;

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

// A thread whose caches move between generations made of fake host code, which never runs.
struct MoveEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  GuestToHostMap* OrigShared {};
  static constexpr uint64_t Page = 0x10000;
  static constexpr uint64_t A = Page, B = Page + 0x10;

  explicit MoveEnv(bool EnableL2 = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    if (EnableL2) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, "0");
    }
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    OrigShared = Thread->LookupCache->Shared;
  }

  ~MoveEnv() {
    Thread->LookupCache->Shared = OrigShared;
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  static void Add(GuestToHostMap& Map, uint64_t Guest, uint64_t Host, uint64_t CodePage = Page) {
    auto lk = Map.AcquireWriteLock();
    const std::array Pages {CodePage};
    const std::array Entries {Guest};
    Map.AddBlockMapping(Guest, Pages, reinterpret_cast<void*>(Host), lk);
    Map.AddBlockExecutableRange(Entries, CodePage, 0x1000, lk);
  }

  auto SharedLock() {
    return FEXCore::GuardSignalDeferringSection<std::shared_lock>(CTX->GetCodeInvalidationMutex(), Thread);
  }

  // Runs Guest from Map once, which caches it in the thread's L1
  void Run(GuestToHostMap& Map, uint64_t Guest) {
    Thread->LookupCache->Shared = &Map;
    auto lk = SharedLock();
    REQUIRE(Thread->LookupCache->FindBlock(Thread, Guest));
  }

  void Move(GuestToHostMap& Map) {
    auto lk = SharedLock();
    Thread->LookupCache->MoveToGuestToHostMap(Map);
  }

  // What the thread's L1 holds for Guest: the lookup finds nothing past it
  uint64_t Cached(uint64_t Guest) {
    GuestToHostMap Empty;
    auto* Prev = std::exchange(Thread->LookupCache->Shared, &Empty);
    uint64_t Host;
    {
      auto lk = SharedLock();
      Host = Thread->LookupCache->FindBlock(Thread, Guest);
    }
    Thread->LookupCache->Shared = Prev;
    return Host;
  }
};
} // namespace

TEST_CASE("CodeBufferMove - mappings own their pages across growth, replacement and retirement") {
  GuestToHostMap Map;
  constexpr std::array<uint64_t, 5> Pages {0, 0x2000, 0x5000, 0x9000, 0x1'0000'0000};
  constexpr uint64_t Guest = 0x20;
  auto Lock = Map.AcquireWriteLock();
  const std::array Entries {Guest};
  Map.AddBlockRecord(0x1000, 64, Entries, Lock);

  size_t Capacity = 16;
  for (auto Count : {0U, 1U, 5U, 1U, 2U}) {
    auto Input = Pages;
    Map.AddBlockMapping(Guest, std::span {Input}.first(Count), reinterpret_cast<void*>(0x1000), Lock, 0x1000);
    Input.fill(0xDEAD);
    // Reallocation can move the entry. Read it back after dropping the input.
    Map.BlockList.reserve(Capacity);
    Capacity *= 2;
    const auto& Entry = Map.BlockList.at(Guest);
    CHECK(std::ranges::equal(Entry.CodePages(), std::span {Pages}.first(Count)));
  }

  (void)Map.Retire(Lock);
  const auto Block = Map.TakeReusableBlock(Guest, Lock);
  REQUIRE(Block);
  CHECK(std::ranges::equal(Block->CodePages, std::span {Pages}.first(2)));
}

TEST_CASE("CodeBufferMove - code for a thunk moves like any other") {
  // It isn't made from guest code, so it has no pages.
  MoveEnv Env;
  auto& Cache = *Env.Thread->LookupCache;
  GuestToHostMap Old, New;
  const auto AddThunk = [](GuestToHostMap& Map, uint64_t Host) {
    Map.AddBlockMapping(MoveEnv::A, {}, reinterpret_cast<void*>(Host), Map.AcquireWriteLock());
  };
  AddThunk(Old, 0x1000);
  constexpr uint64_t OtherPage = MoveEnv::Page + 0x5000;
  // As CarrySurvivingBlocks does
  const auto Carry = [&New](uint64_t Guest, uint64_t Host, fextl::vector<uint64_t> Pages) {
    const GuestToHostMap::ReusableBlock Block {0x1000, 64, {{Guest, 0x1000}}, std::move(Pages)};
    auto lk = New.AcquireWriteLock();
    New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
    New.AddCarriedBlock(Block, Host, lk, New.CarriedStorage.get());
    New.PublishCarriedSnapshot(lk);
  };

  SECTION("a fast lookup only finds what the thread has listed") {
    Cache.Shared = &Old;
    auto lk = Env.SharedLock();
    CHECK(Cache.TryFindBlockNoFP(Env.Thread, MoveEnv::A) == 0);
    REQUIRE(Cache.FindBlock(Env.Thread, MoveEnv::A) == 0x1000);
    Cache.InvalidateCache(MoveEnv::A, Old.AcquireWriteLock());
    CHECK(Cache.TryFindBlockNoFP(Env.Thread, MoveEnv::A) == 0x1000);
  }
  SECTION("another thread retires the old buffer") {
    Env.Run(Old, MoveEnv::A);
    {
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      Cache.InvalidateAllCachedCode();
    }
    CHECK(Env.Cached(MoveEnv::A) == 0);
  }
  SECTION("the thread moves") {
    Env.Run(Old, MoveEnv::A);
    SECTION("the new buffer is empty") {}
    SECTION("the new buffer has code from another page") {
      MoveEnv::Add(New, OtherPage, 0x3000, OtherPage);
    }
    SECTION("the new buffer has code from the same page") {
      MoveEnv::Add(New, MoveEnv::B, 0x3000);
    }
    SECTION("code from another page was carried over") {
      Carry(OtherPage, 0x3000, {OtherPage});
    }
    SECTION("code from the same page was carried over") {
      Carry(MoveEnv::B, 0x3000, {MoveEnv::Page});
    }
    Env.Move(New);
    CHECK(Env.Cached(MoveEnv::A) == 0);
  }
  SECTION("the thread moves to a buffer that has it") {
    Env.Run(Old, MoveEnv::A);
    SECTION("and nothing else") {
      AddThunk(New, 0x2000);
    }
    SECTION("and code from the same page") {
      AddThunk(New, 0x2000);
      MoveEnv::Add(New, MoveEnv::B, 0x3000);
    }
    SECTION("because it was carried over") {
      Carry(MoveEnv::A, 0x2000, {});
    }
    Env.Move(New);
    auto lk = Env.SharedLock();
    CHECK(Cache.FindBlock(Env.Thread, MoveEnv::A) == 0x2000);
  }
}

TEST_CASE("CodeBufferMove - a thunk isn't looked up in a buffer that was freed") {
  MoveEnv Env;
  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(Env.CTX.get());
  auto* Frame = Env.Thread->CurrentFrame;
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
  Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
  Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;

  // Calls to this host function go to the guest function at B.
  static const uint8_t HostFunction[16] {};
  const auto Address = reinterpret_cast<uint64_t>(HostFunction);
  Env.CTX->AddThunkTrampolineIRHandler(Address, MoveEnv::B);

  const auto IsInNewest = [&](uint64_t Host) {
    const auto Newest = Impl->GetLatest();
    const auto Base = reinterpret_cast<uint64_t>(Newest->GetBufferBase());
    return Host >= Base && Host < Base + Newest->UsableSize();
  };
  REQUIRE(IsInNewest(Impl->CompileBlock(Frame, Address)));

  const std::weak_ptr First = Impl->GetLatest();
  // The buffer before the newest one is kept, as blocks are copied from there.
  for (int i = 0; i < 2; ++i) {
    (void)Impl->StartLargerCodeBuffer(Impl->GetLatest());
    // Otherwise the next compile starts a thread for what the next line does.
    Impl->RetirePending = false;
    Impl->RetireOldCodeBuffers();
    auto lk = Env.SharedLock();
    Env.Thread->CPUBackend->LeaveRetiredCodeBuffer();
  }
  Env.OrigShared = Env.Thread->LookupCache->Shared;
  REQUIRE(First.expired());
  CHECK(IsInNewest(Impl->CompileBlock(Frame, Address)));
}

TEST_CASE("CodeBufferMove - a lookup tracks every page before a fast hit") {
  MoveEnv Env;
  GuestToHostMap Map;
  constexpr std::array<uint64_t, 5> Pages {MoveEnv::Page, 0x20000, 0x30000, 0x40000, 0x50000};
  auto& Cache = *Env.Thread->LookupCache;
  Cache.Shared = &Map;
  for (auto Count : {1U, 5U}) {
    {
      auto Guard = Env.SharedLock();
      auto Lock = Map.AcquireWriteLock();
      Map.AddBlockMapping(MoveEnv::A, std::span {Pages}.first(Count), reinterpret_cast<void*>(0x1000), Lock);
    }
    Env.Run(Map, MoveEnv::A);
    {
      auto Guard = Env.SharedLock();
      Cache.InvalidateCache(MoveEnv::A, Map.AcquireWriteLock());
      REQUIRE(Cache.TryFindBlockNoFP(Env.Thread, MoveEnv::A) == 0x1000);
    }
    {
      auto Guard = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      REQUIRE(Cache.InvalidateCacheRange(Pages[Count - 1], 4096));
    }
    {
      auto Guard = Env.SharedLock();
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, MoveEnv::A) == 0);
    }
    CHECK(Env.Cached(MoveEnv::A) == 0);
  }
}

TEST_CASE("CodeBufferMove - a fast lookup needs L2 backing and refills L1 on a hit") {
  MoveEnv Env {true};
  GuestToHostMap Map;
  auto& Cache = *Env.Thread->LookupCache;
  Cache.Shared = &Map;
  auto Guard = Env.SharedLock();
  constexpr std::array Pages {MoveEnv::Page};
  constexpr auto Guest = MoveEnv::A;
  {
    auto Lock = Map.AcquireWriteLock();
    Cache.AddBlockMapping(Guest, Pages, reinterpret_cast<void*>(0x1000), Lock);
    Cache.InvalidateCache(Guest, Lock);
  }

  // The page is tracked in L3, but only a slow lookup can allocate the L2 page.
  bool WakeShared = true;
  REQUIRE(Cache.TryFindBlockNoFP(Env.Thread, Guest, &WakeShared) == 0);
  CHECK_FALSE(WakeShared);
  REQUIRE(Cache.FindBlock(Env.Thread, Guest) == 0x1000);
  Cache.InvalidateCache(Guest, Map.AcquireWriteLock());
  REQUIRE(Cache.TryFindBlockNoFP(Env.Thread, Guest) == 0x1000);

  // Leave a colliding block in L1. Only the refilled L2 slot can supply Guest.
  using L1Set = FEXCore::LookupCache::L1Set;
  const auto Mask = Cache.GetScaledL1PointerMask() / sizeof(L1Set);
  auto& Set = reinterpret_cast<L1Set*>(Cache.GetL1Pointer())[FEXCore::LookupCache::HashL1Index(Guest) & Mask];
  REQUIRE(Set.Ways[0].GuestCode == Guest);
  const auto Other = Guest + ((Mask + 1) << FEXCore::LookupCache::L1_HASH_SHIFT);
  const std::array<uint64_t, 1> OtherPages {Other & ~0xFFFULL};
  {
    auto Lock = Map.AcquireWriteLock();
    Set = {};
    Cache.AddBlockMapping(Other, OtherPages, reinterpret_cast<void*>(0x2000), Lock);
    Map.BlockList.clear();
  }
  REQUIRE(Set.Ways[0].GuestCode == Other);
  REQUIRE(Set.Ways[1].GuestCode == 0);
  WakeShared = true;
  CHECK(Cache.TryFindBlockNoFP(Env.Thread, Guest, &WakeShared) == 0x1000);
  CHECK_FALSE(WakeShared);
  CHECK(Set.Ways[0].GuestCode == Guest);
  CHECK(Set.Ways[0].HostCode == 0x1000);
  CHECK(Set.Ways[1].GuestCode == Other);
  CHECK(Set.Ways[1].HostCode == 0x2000);
  CHECK(Cache.TryFindBlockNoFP(Env.Thread, Other) == 0x2000);
  Cache.InvalidateCache(Guest, Map.AcquireWriteLock());
  CHECK(Cache.TryFindBlockNoFP(Env.Thread, Guest) == 0);
}

TEST_CASE("CodeBufferMove - a thread that serializes after a drop forgets entries that came back to L1") {
  MoveEnv Env {true};
  auto* Thread = Env.Thread;
  auto& Cache = *Thread->LookupCache;
  constexpr auto StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
  auto* Stack = FEXCore::Allocator::mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Stack != MAP_FAILED);
  Thread->CallRetStackBase = Stack;
  auto* ReturnAddress = static_cast<uint64_t*>(Stack);
  *ReturnAddress = 0x1000;

  GuestToHostMap Map;
  MoveEnv::Add(Map, MoveEnv::A, 0x1000);
  Env.Run(Map, MoveEnv::A);

  // Nothing was dropped, so everything stays.
  CHECK_FALSE(Env.CTX->SerializeThread(Thread, Thread->CurrentFrame->SeenCodeDrops));
  CHECK(Env.Cached(MoveEnv::A) == 0x1000);
  CHECK(*ReturnAddress == 0x1000);

  using L1Set = FEXCore::LookupCache::L1Set;
  const auto Mask = Cache.GetScaledL1PointerMask() / sizeof(L1Set);
  auto& Set = reinterpret_cast<L1Set*>(Cache.GetL1Pointer())[FEXCore::LookupCache::HashL1Index(MoveEnv::A) & Mask];
  const auto Before = Set;
  {
    auto Guard = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Thread);
    REQUIRE(Map.InvalidateRange(MoveEnv::Page, 0x1000));
    REQUIRE(Cache.InvalidateCacheRange(MoveEnv::Page, 0x1000));
    REQUIRE(Set.Ways[0].GuestCode == 0);
    // What the dispatcher does if it has read the entry from L2 right before that
    Set = Before;
    Env.CTX->CountCodeDrop();
  }
  REQUIRE(Env.Cached(MoveEnv::A) == 0x1000);

  CHECK(Env.CTX->SerializeThread(Thread, Thread->CurrentFrame->SeenCodeDrops));
  CHECK(Env.Cached(MoveEnv::A) == 0);
  CHECK(*ReturnAddress == 0);
  CHECK_FALSE(Env.CTX->SerializeThread(Thread, Thread->CurrentFrame->SeenCodeDrops));

  Thread->CallRetStackBase = nullptr;
  FEXCore::Allocator::munmap(Stack, StackSize);
}

TEST_CASE("CodeBufferMove - moving keeps the entries the new generation has, pointed at its code") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  MoveEnv::Add(Old, MoveEnv::B, 0x2000);
  MoveEnv::Add(New, MoveEnv::A, 0x5000);
  Env.Run(Old, MoveEnv::A);
  Env.Run(Old, MoveEnv::B);
  CHECK(Env.Cached(MoveEnv::A) == 0x1000);

  Env.Move(New);
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
  CHECK(Env.Cached(MoveEnv::B) == 0);
  // The thread ran A, so the next turnover carries it on
  CHECK(New.FindBlock(MoveEnv::A, New.AcquireReadLock())->Used);
}

TEST_CASE("CodeBufferMove - entries of a retired generation come back from the new one") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  MoveEnv::Add(New, MoveEnv::A, 0x5000);
  Env.Run(Old, MoveEnv::A);
  {
    // As RetireOldCodeBuffers does
    auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    Env.Thread->LookupCache->InvalidateAllCachedCode();
  }
  CHECK(Env.Cached(MoveEnv::A) == 0);

  Env.Move(New);
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
}

TEST_CASE("CodeBufferMove - retiring a full L1 clears both ways and keeps the entries for the move") {
  bool EnableL2 = false;
  SECTION("L1 only") { }
  SECTION("L1 and L2") {
    EnableL2 = true;
  }
  MoveEnv Env {EnableL2};
  auto& Cache = *Env.Thread->LookupCache;
  constexpr size_t Sets = FEXCore::LookupCache::MIN_L1_SETS;
  constexpr size_t Count = Sets * FEXCore::LookupCache::L1_WAYS;
  const auto Guest = [](size_t i) {
    return MoveEnv::Page + i * 16;
  };
  {
    auto lk = Env.SharedLock();
    Cache.ResizeL1(Env.Thread, Sets);
    for (size_t i = 0; i < Count; ++i) {
      const std::array Pages {Guest(i) & ~uint64_t {0xfff}};
      Cache.CacheBlockMappingNoLock(Guest(i), Pages, 0x100000 + i * 16, false);
    }
  }
  const auto* Table = reinterpret_cast<const FEXCore::LookupCache::L1Set*>(Cache.GetL1Pointer());
  for (size_t i = 0; i < Count; ++i) {
    REQUIRE(Cache.LookupL1(Guest(i)) == 0x100000 + i * 16);
  }
  {
    auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    Cache.InvalidateAllCachedCode();
  }
  for (size_t i = 0; i < Sets; ++i) {
    for (const auto& Way : Table[i].Ways) {
      CHECK(Way.GuestCode == 0);
      // The dispatcher can already have read the old guest address on another thread.
      CHECK(Way.HostCode != 0);
    }
  }
  CHECK(Env.Cached(Guest(0)) == 0);
  CHECK(Env.Cached(Guest(Count - 1)) == 0);

  GuestToHostMap New;
  MoveEnv::Add(New, Guest(0), 0x5000);
  MoveEnv::Add(New, Guest(Count - 1), 0x6000, Guest(Count - 1) & ~uint64_t {0xfff});
  Env.Move(New);
  CHECK(Cache.LookupL1(Guest(0)) == 0x5000);
  CHECK(Cache.LookupL1(Guest(Count - 1)) == 0x6000);
  CHECK(Cache.LookupL1(Guest(1)) == 0);
}

TEST_CASE("CodeBufferMove - entries waiting for carried blocks come back once they are there") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  MoveEnv::Add(Old, MoveEnv::B, 0x2000);
  MoveEnv::Add(New, MoveEnv::A, 0x5000);
  New.CarryPending = true;
  Env.Run(Old, MoveEnv::A);
  Env.Run(Old, MoveEnv::B);

  Env.Move(New);
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
  CHECK(Env.Cached(MoveEnv::B) == 0);

  MoveEnv::Add(New, MoveEnv::B, 0x6000);
  {
    auto lk = Env.SharedLock();
    Env.Thread->LookupCache->RetargetCarriedCode();
  }
  CHECK(Env.Cached(MoveEnv::B) == 0);

  New.CarryPending = false;
  {
    auto lk = Env.SharedLock();
    Env.Thread->LookupCache->RetargetCarriedCode();
  }
  CHECK(Env.Cached(MoveEnv::B) == 0x6000);
}

TEST_CASE("CodeBufferMove - CarriedSnapshot repopulates lock-free while write lock is held and respects invalidation") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  constexpr uint64_t Page2 = MoveEnv::Page + 0x1000;
  constexpr uint64_t B2 = Page2 + 0x10;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  {
    auto lk = Old.AcquireWriteLock();
    const std::array Pages {Page2};
    const std::array Entries {B2};
    Old.AddBlockMapping(B2, Pages, reinterpret_cast<void*>(0x2000), lk);
    Old.AddBlockExecutableRange(Entries, Page2, 0x1000, lk);
  }
  Env.Run(Old, MoveEnv::A);
  Env.Run(Old, B2);

  // Publish carried blocks into New with a CarriedSnapshot, as CarrySurvivingBlocks does.
  {
    GuestToHostMap::ReusableBlock BlockA {0x1000, 64, {{MoveEnv::A, 0x1000}}, {MoveEnv::Page}};
    GuestToHostMap::ReusableBlock BlockB {0x2000, 64, {{B2, 0x2000}}, {Page2}};
    auto lk = New.AcquireWriteLock();
    New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
    New.AddCarriedBlock(BlockA, 0x5000, lk, New.CarriedStorage.get());
    New.AddCarriedBlock(BlockB, 0x6000, lk, New.CarriedStorage.get());
    New.PublishCarriedSnapshot(lk);
  }

  // Holding New's exclusive write lock proves MoveToGuestToHostMap never touches New.Lock.
  {
    auto WriterHold = New.AcquireWriteLock();
    Env.Move(New);
  }
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
  CHECK(Env.Cached(B2) == 0x6000);

  // CarriedEntry::Used was marked lock-free, so SurvivorSearch carries both forward.
  {
    GuestToHostMap::SurvivorSearch Search {New, 1024};
    Search.Run([](auto&& Step) { return Step(); });
    CHECK(Search.NumFound() == 2);
  }

  // InvalidateRange drops invalidated pages/entries from CarriedSnapshot too.
  CHECK(New.InvalidateRange(MoveEnv::Page, 0x1000));
  Env.Run(Old, MoveEnv::A);
  Env.Run(Old, B2);
  {
    auto WriterHold = New.AcquireWriteLock();
    Env.Move(New);
  }
  CHECK(Env.Cached(MoveEnv::A) == 0);
  CHECK(Env.Cached(B2) == 0x6000);
}

TEST_CASE("CodeBufferMove - a dense L1 moves from a live generation with partially surviving pages") {
  MoveEnv Env;
  auto& Cache = *Env.Thread->LookupCache;
  constexpr uint64_t Page = MoveEnv::Page;
  constexpr uint64_t NextPage = Page + 0x1000;
  constexpr uint64_t ExtraPage = Page + 0x20000;
  constexpr size_t Count = FEXCore::LookupCache::MIN_L1_SETS;
  {
    auto lk = Env.SharedLock();
    Cache.ResizeL1(Env.Thread, Count);
    for (size_t i = 0; i < Count; ++i) {
      const auto Address = Page + i * 16;
      const std::array Pages {Address & ~uint64_t {0xfff}};
      Cache.CacheBlockMappingNoLock(Address, Pages, 0x100000 + i * 16, false);
    }
  }
  REQUIRE(Cache.LookupL1(Page) != 0);
  REQUIRE(Cache.LookupL1(NextPage) != 0);

  GuestToHostMap New;
  {
    auto lk = New.AcquireWriteLock();
    New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
    const GuestToHostMap::ReusableBlock A {0x1000, 64, {{Page, 0x1000}}, {Page, ExtraPage}};
    const GuestToHostMap::ReusableBlock B {0x2000, 64, {{Page + 32, 0x2000}}, {Page}};
    New.AddCarriedBlock(A, 0x5000, lk, New.CarriedStorage.get());
    New.AddCarriedBlock(B, 0x6000, lk, New.CarriedStorage.get());
    New.PublishCarriedSnapshot(lk);
    Env.Move(New);
  }

  CHECK(Cache.LookupL1(Page) == 0x5000);
  CHECK(Cache.LookupL1(Page + 32) == 0x6000);
  for (size_t i = 0; i < Count; ++i) {
    if (i != 0 && i != 2) {
      REQUIRE(Cache.LookupL1(Page + i * 16) == 0);
    }
  }
  {
    auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    CHECK_FALSE(Cache.InvalidateCacheRange(NextPage, 1));
    CHECK(Cache.InvalidateCacheRange(ExtraPage, 1));
    CHECK(Cache.LookupL1(Page) == 0);
    CHECK(Cache.LookupL1(Page + 32) == 0x6000);
    CHECK(Cache.InvalidateCacheRange(Page, 1));
    CHECK(Cache.LookupL1(Page + 32) == 0);
  }
}

// The size of the L1 cache with lookups like those of translated code. The blocks are Distance bytes apart, so that some share a set.
struct GrowEnv : MoveEnv {
  using LookupCache = FEXCore::LookupCache;
  static constexpr size_t Min = LookupCache::MIN_L1_SETS, Max = LookupCache::MAX_L1_SETS;
  // The sets of the smallest table start again after this many bytes, those of the largest one after 128 times as many.
  static constexpr uint64_t Span = Min << LookupCache::L1_HASH_SHIFT;
  GuestToHostMap Map;
  LookupCache& Cache = *Thread->LookupCache;
  uint64_t Distance;

  explicit GrowEnv(size_t NumBlocks, uint64_t Distance = Span)
    : Distance {Distance} {
    Cache.Shared = &Map;
    for (size_t i = 0; i < NumBlocks; ++i) {
      Add(Map, Guest(i), Host(i));
    }
  }

  uint64_t Guest(size_t i) const {
    return 0x40'1230 + i * Distance;
  }
  uint64_t Host(size_t i) const {
    return Guest(i) + (1ULL << 40);
  }
  size_t NumSets() const {
    return Thread->CurrentFrame->State.L1Mask / sizeof(LookupCache::L1Set) + 1;
  }

  uint64_t Lookup(size_t i) {
    auto lk = SharedLock();
    const auto Host = Cache.TryFindBlockNoFP(Thread, Guest(i));
    return Host ? Host : Cache.FindBlock(Thread, Guest(i));
  }
  // Looks up the first NumBlocks blocks in turn, until the size changes. Returns the number of lookups, without the last one.
  size_t LookupsUntilResize(size_t NumBlocks, size_t MaxLookups) {
    const auto Before = NumSets();
    size_t Wrong = 0, Count = 0;
    for (; Count < MaxLookups; ++Count) {
      Wrong += Lookup(Count % NumBlocks) != Host(Count % NumBlocks);
      if (NumSets() != Before) {
        break;
      }
    }
    CHECK(Wrong == 0);
    return Count;
  }
  void Invalidate(uint64_t Page) {
    auto lk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    Map.InvalidateRange(Page, 0x1000);
    Cache.InvalidateCacheRange(Page, 0x1000);
  }
};

TEST_CASE("CodeBufferMove - the L1 cache grows as soon as enough blocks were missing again") {
  // They share a set in the smallest table. In one twice as large, there are two in each of two sets.
  constexpr size_t NumBlocks = 4;
  GrowEnv Env {NumBlocks};
  REQUIRE(Env.NumSets() == Env.Min);

  // The first time, no block was in the table before. From then on, each lookup finds two others in the set.
  CHECK(Env.LookupsUntilResize(NumBlocks, 100'000) == NumBlocks + Env.Min / 8 - 1);
  CHECK(Env.NumSets() == Env.Min * 2);

  // The set had the last two of them, which moved to the larger table.
  for (size_t i = 0; i < NumBlocks; ++i) {
    CHECK(Env.Cached(Env.Guest(i)) == (i < NumBlocks - 2 ? 0 : Env.Host(i)));
  }

  // All have a way now, and keep it.
  CHECK(Env.LookupsUntilResize(NumBlocks, 10'000) == 10'000);
  for (size_t i = 0; i < NumBlocks; ++i) {
    CHECK(Env.Cached(Env.Guest(i)) == Env.Host(i));
  }

  // The code changes: no entry stays behind, neither in a set of the old size nor in one of the new size.
  Env.Invalidate(MoveEnv::Page);
  for (const auto NumSets : {Env.Min * 2, Env.Min}) {
    {
      auto lk = Env.SharedLock();
      Env.Cache.ResizeL1(Env.Thread, NumSets);
    }
    for (size_t i = 0; i < NumBlocks; ++i) {
      CHECK(Env.Cached(Env.Guest(i)) == 0);
      CHECK(Env.Lookup(i) == 0);
    }
  }
}

TEST_CASE("CodeBufferMove - the L1 cache doesn't grow for blocks that a larger one wouldn't have either") {
  constexpr size_t NumBlocks = 2000;
  GrowEnv Env {NumBlocks};

  // New blocks, although they all share a set
  CHECK(Env.LookupsUntilResize(NumBlocks, NumBlocks) == NumBlocks);

  // A block that is invalidated again and again. It leaves a free way.
  size_t Wrong = 0;
  for (size_t i = 0; i < Env.Min; ++i) {
    {
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      Env.Cache.InvalidateCache(Env.Guest(NumBlocks - 1), Env.Map.AcquireWriteLock());
    }
    Wrong += Env.Lookup(NumBlocks - 1) != Env.Host(NumBlocks - 1);
  }
  CHECK(Wrong == 0);
  CHECK(Env.NumSets() == Env.Min);

  // But for old ones that share a set
  CHECK(Env.LookupsUntilResize(NumBlocks, NumBlocks) < NumBlocks);
  CHECK(Env.NumSets() == Env.Min * 2);
}

TEST_CASE("CodeBufferMove - the L1 cache stops to grow when that doesn't help") {
  // These share a set in a table of any size.
  constexpr size_t NumBlocks = 3;
  GrowEnv Env {NumBlocks, GrowEnv::Span * (GrowEnv::Max / GrowEnv::Min)};
  for (const auto Factor : {2, 4, 8}) {
    CHECK(Env.LookupsUntilResize(NumBlocks, 100'000) < 100'000);
    CHECK(Env.NumSets() == Env.Min * Factor);
  }
  CHECK(Env.LookupsUntilResize(NumBlocks, 100'000) == 100'000);
}

TEST_CASE("CodeBufferMove - the L1 cache gets the size for all blocks at once, and only gets smaller when they are gone") {
  // 16 for each set of the smallest table
  constexpr size_t NumBlocks = 16 * GrowEnv::Min;
  constexpr size_t NumLookups = 2'000'000;
  GrowEnv Env {NumBlocks, 0x20};
  CHECK(Env.LookupsUntilResize(NumBlocks, NumLookups) == NumBlocks + Env.Min / 8 - 1);
  CHECK(Env.NumSets() == NumBlocks);

  // In any order, all have a way now.
  CHECK(Env.LookupsUntilResize(NumBlocks, NumBlocks * 4) == NumBlocks * 4);

  // Three more that share a set in a table of any size
  std::array<uint64_t, 3> Unlucky {};
  for (size_t i = 0; i < Unlucky.size(); ++i) {
    Unlucky[i] = Env.Guest(NumBlocks - 1) + (((i + 1) * Env.Max) << FEXCore::LookupCache::L1_HASH_SHIFT);
  }
  constexpr uint64_t OtherPage = MoveEnv::Page + 0x1000;
  {
    auto Lock = Env.Map.AcquireWriteLock();
    const std::array Pages {OtherPage};
    for (const auto Guest : Unlucky) {
      Env.Map.AddBlockMapping(Guest, Pages, reinterpret_cast<void*>(Guest + (1ULL << 40)), Lock);
    }
  }
  const auto LookupUnlucky = [&](size_t Count) {
    size_t Wrong = 0;
    for (size_t i = 0; i < Count; ++i) {
      auto lk = Env.SharedLock();
      const auto Guest = Unlucky[i % Unlucky.size()];
      auto Host = Env.Cache.TryFindBlockNoFP(Env.Thread, Guest);
      if (!Host) {
        Host = Env.Cache.FindBlock(Env.Thread, Guest);
      }
      Wrong += Host != Guest + (1ULL << 40);
    }
    CHECK(Wrong == 0);
  };
  LookupUnlucky(Env.Max);
  CHECK(Env.NumSets() == Env.Max);
  LookupUnlucky(Env.Max);
  CHECK(Env.NumSets() == Env.Max);

  // One or two blocks have lost their place to them.
  const auto NumCached = [&]() {
    GuestToHostMap Empty;
    auto lk = Env.SharedLock();
    auto* Prev = std::exchange(Env.Cache.Shared, &Empty);
    size_t Count = 0;
    for (size_t i = 0; i < NumBlocks; ++i) {
      Count += Env.Cache.FindBlock(Env.Thread, Env.Guest(i)) == Env.Host(i);
    }
    Env.Cache.Shared = Prev;
    return Count;
  };
  CHECK(NumCached() >= NumBlocks - 2);

  // A period with many lookups, and one with less than 50 per second
  const auto QuietPeriods = [&]() {
    for (size_t i = 0; i < 2; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1100));
      LookupUnlucky(32);
    }
  };
  QuietPeriods();
  CHECK(Env.NumSets() == Env.Max);
  CHECK(NumCached() >= NumBlocks - 2);

  Env.Invalidate(MoveEnv::Page);
  QuietPeriods();
  CHECK(Env.NumSets() < Env.Max);
  CHECK(NumCached() == 0);
}

TEST_CASE("CodeBufferMove - the L1 cache grows in a forked child on its own") {
  constexpr size_t NumBlocks = 4;
  GrowEnv Env {NumBlocks};
  // Halfway
  CHECK(Env.LookupsUntilResize(NumBlocks, Env.Min / 16) == Env.Min / 16);

  const auto Grows = [&]() {
    bool Good = Env.LookupsUntilResize(NumBlocks, 100'000) == NumBlocks + Env.Min / 16 - 1 && Env.NumSets() == Env.Min * 2;
    // Now all have a way.
    for (size_t i = 0; i < NumBlocks; ++i) {
      Good &= Env.Lookup(i) == Env.Host(i);
    }
    for (size_t i = 0; i < NumBlocks; ++i) {
      Good &= Env.Cached(Env.Guest(i)) == Env.Host(i);
    }
    Env.Invalidate(MoveEnv::Page);
    for (size_t i = 0; i < NumBlocks; ++i) {
      Good &= Env.Lookup(i) == 0;
    }
    return Good;
  };
  const auto Child = ::fork();
  REQUIRE(Child != -1);
  if (Child == 0) {
    ::_exit(Grows() ? 0 : 1);
  }
  int Status {};
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  CHECK(WIFEXITED(Status));
  CHECK(WEXITSTATUS(Status) == 0);

  CHECK(Env.NumSets() == Env.Min);
  CHECK(Grows());
}

TEST_CASE("CodeBufferMove - heavy and light CSR moves with DeferredCacheCleanup and SurvivorSearch") {
  MoveEnv Env;
  auto& Cache = *Env.Thread->LookupCache;
  constexpr uint64_t Base = 0x3000'0000ULL;
  constexpr uint64_t ExtraPage = 0x4000'0000ULL;

  SECTION("heavy move (|Snap->PageIndex| < |CachedCodePages|) defers old map cleanup and expands cross-page blocks") {
    constexpr size_t ThreadPages = 48;
    constexpr size_t CarriedPages = 12;
    {
      auto lk = Env.SharedLock();
      Cache.ResizeL1(Env.Thread, FEXCore::LookupCache::MIN_L1_SETS);
      for (size_t p = 0; p < ThreadPages; ++p) {
        const uint64_t PageAddr = Base + (p << 12);
        const std::array<uint64_t, 1> Pages {PageAddr};
        // Populate 80 blocks on page 0 (bloated partial survival), 4 on page 1 (full survival), 32 elsewhere.
        const size_t Count = (p == 0) ? 80 : (p == 1 ? 4 : 32);
        for (size_t e = 0; e < Count; ++e) {
          const uint64_t Guest = PageAddr + (((p * 97 + e * 43) & 0xFFU) << 4);
          Cache.CacheBlockMappingNoLock(Guest, Pages, 0x1000'0000ULL + (p << 12) + e * 16, false);
        }
      }
      Cache.InvalidateAllCachedCode();
    }

    GuestToHostMap New;
    fextl::vector<GuestToHostMap::CarriedPageBuildItem> Pending;
    {
      auto lk = New.AcquireWriteLock();
      New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
      for (size_t p = 0; p < CarriedPages; ++p) {
        const uint64_t PageAddr = Base + (p << 12);
        // Page 0: only 2 of 80 survive (shrinks bloated set); Page 1: all 4 survive (full move); others: 4 survive.
        const size_t Keep = (p == 0) ? 2 : 4;
        for (size_t e = 0; e < Keep; ++e) {
          const uint64_t Guest = PageAddr + (((p * 97 + e * 43) & 0xFFU) << 4);
          const uint64_t NewHost = 0x6000'0000ULL + (p << 12) + e * 64;
          fextl::vector<uint64_t> Pages = (p == 0 && e == 0) ? fextl::vector<uint64_t> {PageAddr, ExtraPage} : fextl::vector<uint64_t> {PageAddr};
          GuestToHostMap::ReusableBlock Block {NewHost, 64, {{Guest, NewHost}}, std::move(Pages)};
          New.AddCarriedBlock(Block, NewHost, lk, New.CarriedStorage.get(), &Pending);
        }
      }
      auto Built = GuestToHostMap::CarriedSnapshot::BuildPageIndexFromItems(std::move(Pending));
      New.PublishCarriedSnapshot(lk, std::move(Built));
    }

    FEXCore::LookupCache::DeferredCacheCleanup Cleanup;
    {
      auto WriterHold = New.AcquireWriteLock();
      auto lk = Env.SharedLock();
      Cache.MoveToGuestToHostMap(New, &Cleanup);
    }

    CHECK(Cleanup.OldMaps.size() == 1);
    CHECK(Cache.LookupL1(Base + (((0 * 97 + 0 * 43) & 0xFFU) << 4)) == 0x6000'0000ULL);
    CHECK(Cache.LookupL1(Base + (1ULL << 12) + (((1 * 97 + 3 * 43) & 0xFFU) << 4)) == 0x6000'1000ULL + 3 * 64);
    // Dead entry on page 0 and dead page 20 must remain absent.
    CHECK(Cache.LookupL1(Base + (((0 * 97 + 50 * 43) & 0xFFU) << 4)) == 0);
    CHECK(Cache.LookupL1(Base + (20ULL << 12) + (((20 * 97 + 0 * 43) & 0xFFU) << 4)) == 0);

    // ExtraPage expansion updated CachedCodePages + Bloom.
    {
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      CHECK_FALSE(Cache.InvalidateCacheRange(Base + (20ULL << 12), 1));
      CHECK(Cache.InvalidateCacheRange(ExtraPage, 1));
      CHECK(Cache.LookupL1(Base + (((0 * 97 + 0 * 43) & 0xFFU) << 4)) == 0);
    }

    // CarriedPageEntry::Used was marked lock-free so SurvivorSearch carries them forward.
    GuestToHostMap::SurvivorSearch Search {New, 1024 * 1024};
    Search.Run([](auto&& Step) { return Step(); });
    CHECK(Search.NumFound() == 2 + (CarriedPages - 1) * 4);
  }

  SECTION("light move (|CachedCodePages| <= |Snap->PageIndex|) defers dead and bloated set cleanup") {
    constexpr size_t ThreadPages = 6;
    constexpr size_t CarriedPages = 24;
    {
      auto lk = Env.SharedLock();
      Cache.ResizeL1(Env.Thread, FEXCore::LookupCache::MIN_L1_SETS);
      // Populate 220 entries on page 0 (bucket_count=512 > 256, bloated partial survival), 4 on page 1 (full), 100 on dead pages 100..103.
      for (size_t e = 0; e < 220; ++e) {
        const uint64_t Guest = Base + (((e * 43) & 0xFFU) << 4);
        Cache.CacheBlockMappingNoLock(Guest, std::array {Base}, 0x1000'0000ULL + e * 16, false);
      }
      for (size_t e = 0; e < 4; ++e) {
        const uint64_t PageAddr = Base + (1ULL << 12);
        const uint64_t Guest = PageAddr + (((97 + e * 43) & 0xFFU) << 4);
        Cache.CacheBlockMappingNoLock(Guest, std::array {PageAddr}, 0x1001'0000ULL + e * 16, false);
      }
      for (size_t p = 100; p < 100 + ThreadPages - 2; ++p) {
        const uint64_t PageAddr = Base + (p << 12);
        for (size_t e = 0; e < 100; ++e) {
          const uint64_t Guest = PageAddr + (((p * 97 + e * 43) & 0xFFU) << 4);
          Cache.CacheBlockMappingNoLock(Guest, std::array {PageAddr}, 0x1002'0000ULL + (p << 8) + e * 16, false);
        }
      }
      Cache.InvalidateAllCachedCode();
    }

    GuestToHostMap New;
    {
      auto lk = New.AcquireWriteLock();
      New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
      for (size_t p = 0; p < CarriedPages; ++p) {
        const uint64_t PageAddr = Base + (p << 12);
        const size_t Keep = (p == 0) ? 2 : 4;
        for (size_t e = 0; e < Keep; ++e) {
          const uint64_t Guest = PageAddr + (((p * 97 + e * 43) & 0xFFU) << 4);
          const uint64_t NewHost = 0x7000'0000ULL + (p << 12) + e * 64;
          GuestToHostMap::ReusableBlock Block {NewHost, 64, {{Guest, NewHost}}, {PageAddr}};
          New.AddCarriedBlock(Block, NewHost, lk, New.CarriedStorage.get());
        }
      }
      New.PublishCarriedSnapshot(lk);
    }

    FEXCore::LookupCache::DeferredCacheCleanup Cleanup;
    {
      auto WriterHold = New.AcquireWriteLock();
      auto lk = Env.SharedLock();
      Cache.MoveToGuestToHostMap(New, &Cleanup);
    }

    // The old map owns the oversized page and all four dead sets until cleanup runs off-lock.
    REQUIRE(Cleanup.OldMaps.size() == 1);
    const auto& Deferred = Cleanup.OldMaps.front();
    CHECK(Deferred.at(Base >> 12).size() == 220);
    for (size_t p = 100; p < 100 + ThreadPages - 2; ++p) {
      CHECK(Deferred.at((Base >> 12) + p).size() == 100);
    }
    CHECK(Cache.LookupL1(Base + (((0 * 43) & 0xFFU) << 4)) == 0x7000'0000ULL);
    CHECK(Cache.LookupL1(Base + (((1 * 43) & 0xFFU) << 4)) == 0x7000'0040ULL);
    CHECK(Cache.LookupL1(Base + (((50 * 43) & 0xFFU) << 4)) == 0);
    CHECK(Cache.LookupL1(Base + (1ULL << 12) + (((97 + 3 * 43) & 0xFFU) << 4)) == 0x7000'1000ULL + 3 * 64);
    CHECK(Cache.LookupL1(Base + (100ULL << 12) + (((100 * 97) & 0xFFU) << 4)) == 0);

    GuestToHostMap::SurvivorSearch Search {New, 1024 * 1024};
    Search.Run([](auto&& Step) { return Step(); });
    CHECK(Search.NumFound() == 6);
  }
}

TEST_CASE("CodeBufferMove - CarriedSnapshot tombstones and pre-publish invalidation never resurrect dropped blocks") {
  MoveEnv Env;
  auto& Cache = *Env.Thread->LookupCache;
  constexpr uint64_t Page1 = 0x3100'0000ULL;
  constexpr uint64_t Page2 = 0x3100'1000ULL;
  constexpr uint64_t Page3 = 0x3100'2000ULL;
  constexpr uint64_t DropSib = Page1 + 0x10;
  constexpr uint64_t KeepSib = Page1 + 0x40;
  constexpr uint64_t MultiPage = Page2 + 0x10;
  constexpr uint64_t KeepOnPage3 = Page3 + 0x40;

  SECTION("post-publish InvalidateBlock and multi-page InvalidateRange tombstone CSR slices") {
    GuestToHostMap New;
    fextl::vector<GuestToHostMap::CarriedPageBuildItem> Pending;
    {
      auto lk = New.AcquireWriteLock();
      New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
      New.AddCarriedBlock({0x1000, 64, {{DropSib, 0x1000}}, {Page1}}, 0x5000, lk, New.CarriedStorage.get(), &Pending);
      New.AddCarriedBlock({0x2000, 64, {{KeepSib, 0x2000}}, {Page1}}, 0x6000, lk, New.CarriedStorage.get(), &Pending);
      New.AddCarriedBlock({0x3000, 64, {{MultiPage, 0x3000}}, {Page2, Page3}}, 0x7000, lk, New.CarriedStorage.get(), &Pending);
      New.AddCarriedBlock({0x4000, 64, {{KeepOnPage3, 0x4000}}, {Page3}}, 0x8000, lk, New.CarriedStorage.get(), &Pending);
      New.PublishCarriedSnapshot(lk, GuestToHostMap::CarriedSnapshot::BuildPageIndexFromItems(std::move(Pending)));
    }

    // Invalidate DropSib on Page1 (KeepSib stays on Page1) and Page2 (MultiPage spans Page2+Page3, KeepOnPage3 stays on Page3).
    fextl::vector<uint64_t> DroppedEntries, DroppedPages;
    REQUIRE(New.InvalidateBlock(DropSib, DropSib, DroppedEntries, DroppedPages, 0x5000));
    REQUIRE(New.InvalidateRange(Page2, 1));

    // Seed thread with all four entries across extra dead pages so Case A (heavy) runs.
    {
      auto lk = Env.SharedLock();
      Cache.CacheBlockMappingNoLock(DropSib, std::array {Page1}, 0x1000, false);
      Cache.CacheBlockMappingNoLock(KeepSib, std::array {Page1}, 0x2000, false);
      Cache.CacheBlockMappingNoLock(MultiPage, std::array {Page2, Page3}, 0x3000, false);
      Cache.CacheBlockMappingNoLock(KeepOnPage3, std::array {Page3}, 0x4000, false);
      for (size_t i = 0; i < 8; ++i) {
        const uint64_t DeadPage = 0x3200'0000ULL + (i << 12);
        Cache.CacheBlockMappingNoLock(DeadPage + 0x10, std::array {DeadPage}, 0x9000 + i * 16, false);
      }
      Cache.InvalidateAllCachedCode();
    }

    {
      auto WriterHold = New.AcquireWriteLock();
      auto lk = Env.SharedLock();
      Cache.MoveToGuestToHostMap(New);
    }

    CHECK(Cache.LookupL1(DropSib) == 0);
    CHECK(Cache.LookupL1(KeepSib) == 0x6000);
    CHECK(Cache.LookupL1(MultiPage) == 0);
    CHECK(Cache.LookupL1(KeepOnPage3) == 0x8000);

    GuestToHostMap::SurvivorSearch Search {New, 1024 * 1024};
    Search.Run([](auto&& Step) { return Step(); });
    CHECK(Search.NumFound() == 2);
  }

  SECTION("pre-publish invalidation reconciles off-lock BuiltPageIndex via MutationGen") {
    GuestToHostMap New;
    fextl::vector<GuestToHostMap::CarriedPageBuildItem> Pending;
    {
      auto lk = New.AcquireWriteLock();
      New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
      New.AddCarriedBlock({0x1000, 64, {{DropSib, 0x1000}}, {Page1}}, 0x5000, lk, New.CarriedStorage.get(), &Pending);
      New.AddCarriedBlock({0x2000, 64, {{KeepSib, 0x2000}}, {Page1}}, 0x6000, lk, New.CarriedStorage.get(), &Pending);
      New.AddCarriedBlock({0x3000, 64, {{MultiPage, 0x3000}}, {Page2}}, 0x7000, lk, New.CarriedStorage.get(), &Pending);
    }

    // Build index off-lock, then invalidate DropSib and Page2 BEFORE PublishCarriedSnapshot.
    auto Built = GuestToHostMap::CarriedSnapshot::BuildPageIndexFromItems(std::move(Pending));
    fextl::vector<uint64_t> DroppedEntries, DroppedPages;
    REQUIRE(New.InvalidateBlock(DropSib, DropSib, DroppedEntries, DroppedPages, 0x5000));
    REQUIRE(New.InvalidateRange(Page2, 1));
    New.PublishCarriedSnapshot(New.AcquireWriteLock(), std::move(Built));

    {
      auto lk = Env.SharedLock();
      Cache.CacheBlockMappingNoLock(DropSib, std::array {Page1}, 0x1000, false);
      Cache.CacheBlockMappingNoLock(KeepSib, std::array {Page1}, 0x2000, false);
      Cache.CacheBlockMappingNoLock(MultiPage, std::array {Page2}, 0x3000, false);
      Cache.InvalidateAllCachedCode();
      Cache.MoveToGuestToHostMap(New);
    }

    CHECK(Cache.LookupL1(DropSib) == 0);
    CHECK(Cache.LookupL1(KeepSib) == 0x6000);
    CHECK(Cache.LookupL1(MultiPage) == 0);
  }
}

TEST_CASE("CodeBufferMove - concurrent multi-thread CSR moves with waiting writer") {
  MoveEnv Env;
  constexpr uint64_t Base = 0x3300'0000ULL;
  constexpr size_t CarriedPages = 32;
  constexpr size_t EntriesPerPage = 16;

  GuestToHostMap New;
  fextl::vector<GuestToHostMap::CarriedPageBuildItem> Pending;
  {
    auto lk = New.AcquireWriteLock();
    New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
    for (size_t p = 0; p < CarriedPages; ++p) {
      const uint64_t PageAddr = Base + (p << 12);
      for (size_t e = 0; e < EntriesPerPage; ++e) {
        const uint64_t Guest = PageAddr + (((p * 97 + e * 43) & 0xFFU) << 4);
        const uint64_t Host = 0x8000'0000ULL + (p << 12) + e * 64;
        New.AddCarriedBlock({Host, 64, {{Guest, Host}}, {PageAddr}}, Host, lk, New.CarriedStorage.get(), &Pending);
      }
    }
    New.PublishCarriedSnapshot(lk, GuestToHostMap::CarriedSnapshot::BuildPageIndexFromItems(std::move(Pending)));
  }

  constexpr size_t NumThreads = 4;
  std::array<FEXCore::Core::InternalThreadState*, NumThreads> Threads {};
  std::array<GuestToHostMap*, NumThreads> OrigShared {};
  for (size_t t = 0; t < NumThreads; ++t) {
    Threads[t] = Env.CTX->CreateThread();
    OrigShared[t] = Threads[t]->LookupCache->Shared;
    auto& Cache = *Threads[t]->LookupCache;
    for (size_t p = 0; p < CarriedPages * 2; ++p) {
      const uint64_t PageAddr = Base + (p << 12);
      for (size_t e = 0; e < EntriesPerPage; ++e) {
        const uint64_t Guest = PageAddr + (((p * 97 + e * 43) & 0xFFU) << 4);
        Cache.CacheBlockMappingNoLock(Guest, std::array {PageAddr}, 0x2000'0000ULL + (p << 12) + e * 16, false);
      }
    }
    Cache.InvalidateAllCachedCode();
  }

  // Hold New.AcquireWriteLock() across all concurrent moves to prove zero lock contention on New.Lock.
  std::atomic<size_t> Mismatches {0};
  {
    auto WriterHold = New.AcquireWriteLock();
    std::vector<std::thread> Workers;
    Workers.reserve(NumThreads);
    for (size_t t = 0; t < NumThreads; ++t) {
      Workers.emplace_back([&, t] {
        FEXCore::LookupCache::DeferredCacheCleanup Cleanup;
        {
          auto lk = FEXCore::GuardSignalDeferringSection<std::shared_lock>(Env.CTX->GetCodeInvalidationMutex(), Threads[t]);
          Threads[t]->LookupCache->MoveToGuestToHostMap(New, &Cleanup);
        }
        for (size_t p = 0; p < CarriedPages; ++p) {
          const uint64_t PageAddr = Base + (p << 12);
          const uint64_t Guest = PageAddr + (((p * 97) & 0xFFU) << 4);
          const uint64_t Expected = 0x8000'0000ULL + (p << 12);
          if (Threads[t]->LookupCache->LookupL1(Guest) != Expected) {
            Mismatches.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (auto& W : Workers) {
      W.join();
    }
  }

  CHECK(Mismatches.load() == 0);

  GuestToHostMap::SurvivorSearch Search {New, 4 * 1024 * 1024};
  Search.Run([](auto&& Step) { return Step(); });
  CHECK(Search.NumFound() == CarriedPages * EntriesPerPage);

  for (size_t t = 0; t < NumThreads; ++t) {
    Threads[t]->LookupCache->Shared = OrigShared[t];
    Env.CTX->DestroyThread(Threads[t]);
  }
}

TEST_CASE("CodeBufferMove - lock-free L2 hits under held writer lock, 4-way MRU page cache, and Bloom invalidation") {
  SECTION("TryFindBlockNoFP and FindBlock serve L2 hits without acquiring Map.Lock") {
    MoveEnv Env {true};
    GuestToHostMap Map;
    auto& Cache = *Env.Thread->LookupCache;
    Cache.Shared = &Map;
    auto Guard = Env.SharedLock();

    constexpr uint64_t Page = 0x4400'0000ULL;
    constexpr uint64_t GuestA = Page + 0x20;
    constexpr uint64_t GuestB = Page + 0x80;
    const std::array<uint64_t, 1> Pages {Page};
    {
      auto WLk = Map.AcquireWriteLock();
      Cache.AddBlockMapping(GuestA, Pages, reinterpret_cast<void*>(0x1000), WLk);
      Cache.AddBlockMapping(GuestB, Pages, reinterpret_cast<void*>(0x2000), WLk);
      // Drop L1-only entries so FindBlock below misses L1, allocates the L2 page, and populates L2.
      Cache.InvalidateCache(GuestA, WLk);
      Cache.InvalidateCache(GuestB, WLk);
    }

    // Populate L2 for GuestA and GuestB via slow-path FindBlock.
    REQUIRE(Cache.FindBlock(Env.Thread, GuestA) == 0x1000);
    REQUIRE(Cache.FindBlock(Env.Thread, GuestB) == 0x2000);

    // Clear ONLY L1 sets for GuestA/GuestB while leaving L2 slots intact.
    using L1Set = FEXCore::LookupCache::L1Set;
    const auto Mask = Cache.GetScaledL1PointerMask() / sizeof(L1Set);
    auto* L1 = reinterpret_cast<L1Set*>(Cache.GetL1Pointer());
    L1[FEXCore::LookupCache::HashL1Index(GuestA) & Mask] = {};
    L1[FEXCore::LookupCache::HashL1Index(GuestB) & Mask] = {};

    // Hold Map.Lock exclusively on this same thread: any attempt by TryFindBlockNoFP or FindBlock
    // to acquire Map.Lock would either fail (NoFP) or deadlock (FindBlock). Both must hit L2 cleanly.
    {
      auto WriterHold = Map.AcquireWriteLock();
      bool WakeShared = true;
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, GuestA, &WakeShared) == 0x1000);
      CHECK_FALSE(WakeShared);
      CHECK(Cache.LookupL1(GuestA) == 0x1000);

      CHECK(Cache.FindBlock(Env.Thread, GuestB) == 0x2000);
      CHECK(Cache.LookupL1(GuestB) == 0x2000);

      // Cold-page L2 miss under held writer lock must also return 0 without touching Map.Lock or leaving WakeShared dirty.
      WakeShared = true;
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, Page + 0x40000ULL, &WakeShared) == 0);
      CHECK_FALSE(WakeShared);
    }
  }

  SECTION("4-way MRU CachedCodePages hint accelerates rotating 4-page NoFP L3 lookups and stays safe across rehash/erase") {
    MoveEnv Env {false}; // L2 disabled so L1 misses go straight to L3 + CachedCodePages
    GuestToHostMap Map;
    auto& Cache = *Env.Thread->LookupCache;
    Cache.Shared = &Map;

    constexpr uint64_t BasePage = 0x4500'0000ULL;
    constexpr size_t HotPages = 4;
    std::array<uint64_t, HotPages> HotGuests {};
    std::array<uint64_t, HotPages> HotHosts {};

    {
      auto Guard = Env.SharedLock();
      auto WLk = Map.AcquireWriteLock();
      for (size_t i = 0; i < HotPages; ++i) {
        const uint64_t Page = BasePage + (i << 12);
        HotGuests[i] = Page + 0x40;
        HotHosts[i] = 0x9000'0000ULL + (i << 8);
        Cache.AddBlockMapping(HotGuests[i], std::array {Page}, reinterpret_cast<void*>(HotHosts[i]), WLk);
      }
      // Insert 128 additional pages to force CachedCodePages rehashes.
      for (size_t i = HotPages; i < 132; ++i) {
        const uint64_t Page = BasePage + (i << 12);
        Cache.AddBlockMapping(Page + 0x10, std::array {Page}, reinterpret_cast<void*>(0x9100'0000ULL + (i << 6)), WLk);
      }
    }

    using L1Set = FEXCore::LookupCache::L1Set;
    {
      auto Guard = Env.SharedLock();
      const auto Mask = Cache.GetScaledL1PointerMask() / sizeof(L1Set);
      auto* L1 = reinterpret_cast<L1Set*>(Cache.GetL1Pointer());

      // Repeatedly evict L1 and rotate across all 4 hot pages via TryFindBlockNoFP
      // (stay under SAMPLE_CHECK_STRIDE=32 on x86-64 where steady_clock sampling returns 0).
      for (int Round = 0; Round < 6; ++Round) {
        for (size_t i = 0; i < HotPages; ++i) {
          L1[FEXCore::LookupCache::HashL1Index(HotGuests[i]) & Mask] = {};
          bool WakeShared = true;
          REQUIRE(Cache.TryFindBlockNoFP(Env.Thread, HotGuests[i], &WakeShared) == HotHosts[i]);
          CHECK_FALSE(WakeShared);
        }
      }
    }

    // Invalidate pages 1 and 2 (forcing CachedCodePages erases that shift dense indices), then verify safety.
    {
      auto Guard = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      REQUIRE(Cache.InvalidateCacheRange(BasePage + 0x1000ULL, 0x2000ULL));
    }
    {
      auto Guard = Env.SharedLock();
      const auto Mask = Cache.GetScaledL1PointerMask() / sizeof(L1Set);
      auto* L1 = reinterpret_cast<L1Set*>(Cache.GetL1Pointer());
      for (size_t i = 0; i < HotPages; ++i) {
        L1[FEXCore::LookupCache::HashL1Index(HotGuests[i]) & Mask] = {};
      }
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, HotGuests[0]) == HotHosts[0]);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, HotGuests[1]) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, HotGuests[2]) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, HotGuests[3]) == HotHosts[3]);
    }
  }

  SECTION("Bloom-filtered 64-page range invalidation, L1Cleared skip, ResizeL1 shrink, and ClearThreadLocalCaches") {
    MoveEnv Env {false};
    GuestToHostMap Map;
    auto& Cache = *Env.Thread->LookupCache;
    Cache.Shared = &Map;

    constexpr uint64_t BasePage = 0x4600'0000ULL;
    constexpr size_t TotalPages = 600;
    {
      auto Guard = Env.SharedLock();
      auto WLk = Map.AcquireWriteLock();
      for (size_t p = 0; p < TotalPages; ++p) {
        const uint64_t Page = BasePage + (p << 12);
        Cache.AddBlockMapping(Page + 0x20, std::array {Page}, reinterpret_cast<void*>(0xA000'0000ULL + (p << 6)), WLk);
      }
    }

    // Invalidate 64 pages in the middle: 64 <= 256 && 64*4 < 600 -> Bloom-filtered probe loop.
    {
      auto Guard = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      REQUIRE(Cache.InvalidateCacheRange(BasePage + (200ULL << 12), 64ULL << 12));
      // Uncached range of 64 pages returns false via Bloom filter.
      CHECK_FALSE(Cache.InvalidateCacheRange(BasePage + (1000ULL << 12), 64ULL << 12));
    }

    {
      auto Guard = Env.SharedLock();
      // Neighbor pages 199 and 264 remain cached in CachedCodePages; invalidated pages 200..263 return 0.
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (199ULL << 12) + 0x20) == 0xA000'0000ULL + (199ULL << 6));
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (200ULL << 12) + 0x20) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (263ULL << 12) + 0x20) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (264ULL << 12) + 0x20) == 0xA000'0000ULL + (264ULL << 6));
    }

    // L1Cleared skip path: InvalidateAllCachedCode sets L1Cleared; subsequent range/entry invalidations stay coherent.
    {
      auto Guard = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      Cache.InvalidateAllCachedCode();
      REQUIRE(Cache.InvalidateCacheRange(BasePage + (10ULL << 12), 4ULL << 12));
      const std::array<uint64_t, 1> DropEntry {BasePage + (20ULL << 12) + 0x20};
      const std::array<uint64_t, 1> DropPage {(BasePage + (20ULL << 12)) >> 12};
      REQUIRE(Cache.InvalidateCacheEntries(DropEntry, DropPage));
    }
    {
      auto Guard = Env.SharedLock();
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (10ULL << 12) + 0x20) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (20ULL << 12) + 0x20) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (21ULL << 12) + 0x20) == 0xA000'0000ULL + (21ULL << 6));
    }

    // ResizeL1 grow + shrink (VirtualDontNeed bounded by L1Committed) + ClearThreadLocalCaches with L2 disabled.
    {
      auto Guard = Env.SharedLock();
      Cache.ResizeL1(Env.Thread, FEXCore::LookupCache::MIN_L1_SETS * 4);
      CHECK(Cache.LookupL1(BasePage + (21ULL << 12) + 0x20) == 0xA000'0000ULL + (21ULL << 6));

      Cache.ResizeL1(Env.Thread, FEXCore::LookupCache::MIN_L1_SETS);
      CHECK(Cache.LookupL1(BasePage + (21ULL << 12) + 0x20) == 0xA000'0000ULL + (21ULL << 6));
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (21ULL << 12) + 0x20) == 0xA000'0000ULL + (21ULL << 6));
    }
    {
      auto Guard = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      Cache.ClearThreadLocalCaches(Map.AcquireWriteLock());
    }
    {
      auto Guard = Env.SharedLock();
      CHECK(Cache.LookupL1(BasePage + (21ULL << 12) + 0x20) == 0);
      CHECK(Cache.TryFindBlockNoFP(Env.Thread, BasePage + (21ULL << 12) + 0x20) == 0);
      // Slow-path FindBlock still re-populates cleanly after ClearThreadLocalCaches.
      CHECK(Cache.FindBlock(Env.Thread, BasePage + (21ULL << 12) + 0x20) == 0xA000'0000ULL + (21ULL << 6));
    }
  }
}

TEST_CASE("CodeBufferMove - hub-page multi-page CSR move, yield invalidation, and CSR scatter dedup") {
  SECTION("hub-page multi-page move preserves all pages, expands missing pages, and survives yield invalidation") {
    MoveEnv Env;
    auto& Cache = *Env.Thread->LookupCache;

    constexpr uint64_t TextBase = 0x5000'0000ULL;
    constexpr uint64_t HubPage1 = 0x6000'0000ULL;
    constexpr uint64_t HubPage2 = 0x6001'0000ULL;
    constexpr uint64_t ExpandedHub = 0x6002'0000ULL;
    constexpr size_t NumTextPages = 80; // >= 64 to exercise MultiSeen fast path
    constexpr size_t EntriesPerPage = 4;

    GuestToHostMap New;
    fextl::vector<GuestToHostMap::CarriedPageBuildItem> Pending;
    {
      auto lk = New.AcquireWriteLock();
      New.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
      for (size_t p = 0; p < NumTextPages; ++p) {
        const uint64_t TextPage = TextBase + (p << 12);
        for (size_t e = 0; e < EntriesPerPage; ++e) {
          const uint64_t Guest = TextPage + 0x20 + e * 0x40;
          const uint64_t Host = 0x7000'0000ULL + (p << 12) + e * 0x40;
          fextl::vector<uint64_t> Pages;
          if (e == 0) {
            Pages = {TextPage};
          } else if (e == 1) {
            Pages = {TextPage, HubPage1};
          } else if (e == 2) {
            Pages = {TextPage, HubPage1, HubPage2};
          } else {
            Pages = {TextPage, HubPage1, ExpandedHub};
          }
          New.AddCarriedBlock({Host, 64, {{Guest, Host}}, std::move(Pages)}, Host, lk, New.CarriedStorage.get(), &Pending);
        }
      }
      // Inject duplicate items to verify BuildPageIndexFromItems CSR scatter deduplication.
      REQUIRE(Pending.size() > 16);
      Pending.push_back(Pending[0]);
      Pending.push_back(Pending[7]);
      Pending.push_back(Pending[15]);
      auto Built = GuestToHostMap::CarriedSnapshot::BuildPageIndexFromItems(std::move(Pending));
      CHECK(Built.PageIndex.at(HubPage1 >> 12).Count == NumTextPages * 3);
      New.PublishCarriedSnapshot(lk, std::move(Built));
    }

    // Seed thread with all blocks:
    // - e == 0,1,2: all pages present (typical carried case)
    // - e == 3 on p == 0: missing ExpandedHub (cross-page expansion)
    // - e == 2 on p == 1: missing PrimaryPage TextPage (fallback owner)
    // - plus 1 dead block per text page (exercises selective in-place erase)
    {
      auto lk = Env.SharedLock();
      Cache.ResizeL1(Env.Thread, FEXCore::LookupCache::MAX_L1_SETS);
      for (size_t p = 0; p < NumTextPages; ++p) {
        const uint64_t TextPage = TextBase + (p << 12);
        for (size_t e = 0; e < EntriesPerPage; ++e) {
          const uint64_t Guest = TextPage + 0x20 + e * 0x40;
          const uint64_t OldHost = 0x1000'0000ULL + (p << 12) + e * 0x40;
          if (e == 0) {
            Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage}, OldHost, false);
          } else if (e == 1) {
            Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage, HubPage1}, OldHost, false);
          } else if (e == 2) {
            if (p == 1) {
              Cache.CacheBlockMappingNoLock(Guest, std::array {HubPage1, HubPage2}, OldHost, false);
            } else {
              Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage, HubPage1, HubPage2}, OldHost, false);
            }
          } else {
            if (p == 0) {
              Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage, HubPage1}, OldHost, false);
            } else {
              Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage, HubPage1, ExpandedHub}, OldHost, false);
            }
          }
        }
        Cache.CacheBlockMappingNoLock(TextPage + 0xF00, std::array {TextPage}, 0x2000'0000ULL + (p << 8), false);
      }
      Cache.InvalidateAllCachedCode();
    }

    // First test: no yield, verify all entries migrated, expanded page tracked, dead entries dropped, and Used marked.
    FEXCore::LookupCache::DeferredCacheCleanup Cleanup;
    {
      auto WriterHold = New.AcquireWriteLock();
      auto lk = Env.SharedLock();
      Cache.MoveToGuestToHostMap(New, &Cleanup);
    }

    for (size_t p = 0; p < NumTextPages; ++p) {
      const uint64_t TextPage = TextBase + (p << 12);
      for (size_t e = 0; e < EntriesPerPage; ++e) {
        const uint64_t Guest = TextPage + 0x20 + e * 0x40;
        const uint64_t ExpectedHost = 0x7000'0000ULL + (p << 12) + e * 0x40;
        REQUIRE(Cache.LookupL1(Guest) == ExpectedHost);
      }
      REQUIRE(Cache.LookupL1(TextPage + 0xF00) == 0);
    }

    // Invalidating ExpandedHub must drop p == 0, e == 3 (which expanded onto ExpandedHub).
    {
      auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
      CHECK(Cache.InvalidateCacheRange(ExpandedHub, 0x1000));
      CHECK(Cache.LookupL1(TextBase + 0x20 + 3 * 0x40) == 0);
      // Invalidating p == 1's TextPage must drop p == 1, e == 2 (which was missing PrimaryPage before move).
      CHECK(Cache.InvalidateCacheRange(TextBase + (1ULL << 12), 0x1000));
      CHECK(Cache.LookupL1(TextBase + (1ULL << 12) + 0x20 + 2 * 0x40) == 0);
    }

    // SurvivorSearch carries all 320 blocks forward via CarriedPageEntry::Used.
    GuestToHostMap::SurvivorSearch Search {New, 16 * 1024 * 1024};
    Search.Run([](auto&& Step) { return Step(); });
    CHECK(Search.NumFound() == NumTextPages * EntriesPerPage);

    // Second test: cooperative yield mid-migration with concurrent hub-page InvalidateRange (MutationGen change).
    {
      auto lk = Env.SharedLock();
      for (size_t p = 0; p < NumTextPages; ++p) {
        const uint64_t TextPage = TextBase + (p << 12);
        for (size_t e = 0; e < EntriesPerPage; ++e) {
          const uint64_t Guest = TextPage + 0x20 + e * 0x40;
          const uint64_t OldHost = 0x1000'0000ULL + (p << 12) + e * 0x40;
          if (e == 0) {
            Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage}, OldHost, false);
          } else {
            Cache.CacheBlockMappingNoLock(Guest, std::array {TextPage, HubPage1}, OldHost, false);
          }
        }
      }
      Cache.InvalidateAllCachedCode();
    }

    size_t YieldCount = 0;
    {
      std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
      const bool Completed = Cache.MoveToGuestToHostMapWithYield(
        New, &Cleanup,
        [&]() { return YieldCount == 0; },
        [&]() {
          ++YieldCount;
          lk.unlock();
          {
            auto Excl = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
            REQUIRE(New.InvalidateRange(HubPage1, 0x1000));
            Cache.InvalidateCacheRange(HubPage1, 0x1000);
          }
          lk.lock();
          return true;
        });
      CHECK(Completed);
    }
    CHECK(YieldCount == 1);

    // Single-page entries (e == 0) survive; every multi-page entry referencing invalidated HubPage1 must NOT be in L1.
    for (size_t p = 0; p < NumTextPages; ++p) {
      const uint64_t TextPage = TextBase + (p << 12);
      REQUIRE(Cache.LookupL1(TextPage + 0x20) == 0x7000'0000ULL + (p << 12));
      for (size_t e = 1; e < EntriesPerPage; ++e) {
        REQUIRE(Cache.LookupL1(TextPage + 0x20 + e * 0x40) == 0);
      }
    }
  }
}
