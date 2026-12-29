// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/JIT/JITClass.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

using FEXCore::GuestToHostMap;
using FEXCore::Context::ExitFunctionLinkData;

namespace {
void* Delinker(ExitFunctionLinkData*) {
  return nullptr;
}

// Blocks of 64 bytes of fake host code, one guest entry point each, on one guest page. SurvivorSearch only reads tables.
struct CarryEnv {
  GuestToHostMap Map;
  alignas(16) std::array<uint8_t, 64 * 8> Code {};
  static constexpr uint64_t Page = 0x10000;

  uint64_t Host(size_t Block) const {
    return reinterpret_cast<uint64_t>(Code.data()) + Block * 64;
  }
  static uint64_t Guest(size_t Block) {
    return Page + Block * 0x10;
  }

  void AddBlock(size_t Block, GuestToHostMap::BlockOrigin Origin = GuestToHostMap::BlockOrigin::New) {
    auto lk = Map.AcquireWriteLock();
    const std::array Pages {Page};
    const std::array Entries {Guest(Block)};
    Map.AddBlockMapping(Guest(Block), Pages, reinterpret_cast<void*>(Host(Block)), lk, Host(Block));
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, lk);
    Map.AddBlockRecord(Host(Block), 64, Entries, lk, Origin);
  }

  // Links the exit at offset 32 of From to To
  void Link(size_t From, size_t To) {
    std::lock_guard lk(Map.BlockLinksLock);
    Map.AddBlockLinkLocked(Guest(To), reinterpret_cast<ExitFunctionLinkData*>(Host(From) + 32), Delinker);
  }

  void Use(size_t Block) {
    auto lk = Map.AcquireReadLock();
    Map.FindBlock(Guest(Block), lk)->MarkUsed();
  }

  GuestToHostMap::SurvivingBlocks Find(size_t MaxBytes) {
    GuestToHostMap::SurvivorSearch Search {Map, MaxBytes};
    Search.Run([](auto&& Step) { return Step(); });
    auto Survivors = Search.Take(SIZE_MAX, SIZE_MAX);
    CHECK_FALSE(Search.HasMore());
    return Survivors;
  }

  // Severs all links of a retired generation and returns how many there were
  size_t SeverLinks() {
    size_t Count = 0;
    size_t Position = 0;
    while (Map.SeverLinks(Position, [](void*) {})) {}
    {
      std::lock_guard lk(Map.BlockLinksLock);
      Count = Map.BlockLinks->Size();
    }
    (void)Map.LinksSevered(Map.AcquireWriteLock());
    return Count;
  }
};
} // namespace

TEST_CASE("CodeBufferCarry - prepare both lookup tables for the next generation") {
  GuestToHostMap Source, Dest;
  // Several entry points per block, few of the blocks chosen to carry.
  constexpr size_t Records = 399;
  constexpr size_t Entries = Records * 2;
  constexpr size_t Carried = 16;
  const auto Add = [](GuestToHostMap& Map, size_t i) {
    const uint64_t Host = 0x100000 + i * 64;
    const std::array<uint64_t, 2> Guests {0x4000 + i * 32, 0x4010 + i * 32};
    const std::array Pages {Guests[0] & ~uint64_t {0xfff}};
    auto lk = Map.AcquireWriteLock();
    for (const auto Guest : Guests) {
      Map.AddBlockMapping(Guest, Pages, reinterpret_cast<void*>(Host + (Guest & 16)), lk, Host);
    }
    Map.AddBlockExecutableRange(Guests, Pages[0], 0x1000, lk);
    Map.AddBlockRecord(Host, 64, Guests, lk);
  };
  for (size_t i = 0; i < Records; ++i) {
    Add(Source, i);
  }

  SECTION("the rest of a full generation fits without reallocation or rehash") {
    Dest.PrepareForCarry(Source, Carried, [](auto&& Step) { return Step(); });
    REQUIRE(Dest.CarriedStorage);
    REQUIRE(Dest.BlockList.empty());
    REQUIRE(Dest.Blocks.empty());
    const auto EntryCapacity = Dest.BlockList.values().capacity();
    const auto RecordCapacity = Dest.Blocks.values().capacity();
    const auto EntryBuckets = Dest.BlockList.bucket_count();
    const auto RecordBuckets = Dest.Blocks.bucket_count();
    CHECK(EntryCapacity >= Entries + Entries / 7);
    CHECK(RecordCapacity >= Records + Records / 7);
    for (size_t i = 0; i < Records + Records / 7; ++i) {
      Add(Dest, i);
    }
    CHECK(Dest.BlockList.values().capacity() == EntryCapacity);
    CHECK(Dest.Blocks.values().capacity() == RecordCapacity);
    CHECK(Dest.BlockList.bucket_count() == EntryBuckets);
    CHECK(Dest.Blocks.bucket_count() == RecordBuckets);
  }

  SECTION("a small working set does not inherit last generation's spare capacity") {
    Source.BlockList.reserve(Entries * 8);
    Source.Blocks.reserve(Records * 8);
    Dest.PrepareForCarry(Source, Carried, [](auto&& Step) { return Step(); });
    CHECK(Dest.BlockList.bucket_count() < Source.BlockList.bucket_count());
    CHECK(Dest.Blocks.bucket_count() < Source.Blocks.bucket_count());
  }

  SECTION("a compiler can publish before or during preparation") {
    const bool Before = GENERATE(false, true);
    bool Published = false;
    const auto Publish = [&] {
      Add(Dest, 0);
      Published = true;
    };
    if (Before) {
      Publish();
    }
    Dest.PrepareForCarry(Source, Carried, [&](auto&& Step) {
      const bool Result = Step();
      if (!Published) {
        Publish();
      }
      return Result;
    });
    REQUIRE(Published);
    REQUIRE(Dest.CarriedStorage);
    REQUIRE(Dest.BlockList.size() == 2);
    REQUIRE(Dest.Blocks.size() == 1);
    CHECK(Dest.BlockList.at(0x4010).HostCode == 0x100010);
    CHECK(Dest.Blocks.at(0x100000).Entries.size() == 2);
    CHECK(Dest.InvalidateRange(0x4000, 0x1000));
    CHECK(Dest.BlockList.empty());
    CHECK_FALSE(Dest.InvalidateRange(0x4000, 0x1000));
  }
}

TEST_CASE("CodeBufferCarry - blocks that ran again and the blocks they link to survive, in address order") {
  CarryEnv Env;
  for (size_t i = 0; i < 6; ++i) {
    Env.AddBlock(i, i == 4 ? GuestToHostMap::BlockOrigin::Reused : GuestToHostMap::BlockOrigin::New);
  }
  // 2 ran again and links to 1, which links to 0. 3 ran once. 4 was reused on demand, 5 is linked to by 3 only.
  Env.Use(2);
  Env.Link(2, 1);
  Env.Link(1, 0);
  Env.Link(3, 5);

  const auto Survivors = Env.Find(64 * 8);
  REQUIRE(Survivors.Blocks.size() == 4);
  CHECK(Survivors.Blocks[0].Begin == Env.Host(0));
  CHECK(Survivors.Blocks[1].Begin == Env.Host(1));
  CHECK(Survivors.Blocks[2].Begin == Env.Host(2));
  CHECK(Survivors.Blocks[3].Begin == Env.Host(4));
  for (const auto& Block : Survivors.Blocks) {
    REQUIRE(Block.Entries.size() == 1);
    CHECK(Block.Entries[0].second == Block.Begin);
    CHECK(Block.CodePages.size() == 1);
  }
  CHECK(Survivors.Blocks[2].Entries[0].first == CarryEnv::Guest(2));

  // Every link of a surviving block, with the block it is in
  REQUIRE(Survivors.Links.size() == 2);
  for (const auto& Link : Survivors.Links) {
    const auto& Block = Survivors.Blocks[Link.Block];
    CHECK(reinterpret_cast<uint64_t>(Link.Record) == Block.Begin + 32);
    CHECK(Link.Delinker == &Delinker);
  }
}

TEST_CASE("CodeBufferCarry - the budget bounds what survives") {
  CarryEnv Env;
  for (size_t i = 0; i < 4; ++i) {
    Env.AddBlock(i);
  }
  Env.Use(3);
  Env.Link(3, 2);
  Env.Link(2, 1);
  Env.Link(1, 0);

  CHECK(Env.Find(0).Blocks.empty());
  const auto Survivors = Env.Find(64 * 2);
  REQUIRE(Survivors.Blocks.size() == 2);
  CHECK(Survivors.Blocks[0].Begin == Env.Host(2));
  CHECK(Survivors.Blocks[1].Begin == Env.Host(3));
  // The link of block 2 is kept even though its target didn't fit: the carry undoes it
  CHECK(Survivors.Links.size() == 2);
}

TEST_CASE("CodeBufferCarry - entries a block no longer owns are left out") {
  CarryEnv Env;
  Env.AddBlock(0);
  Env.AddBlock(1, GuestToHostMap::BlockOrigin::Reused);
  Env.Use(0);
  {
    // Block 1's entry point now maps to other code, as after a recompile
    auto lk = Env.Map.AcquireWriteLock();
    const uint64_t Pages[] = {CarryEnv::Page};
    Env.Map.AddBlockMapping(CarryEnv::Guest(1), Pages, reinterpret_cast<void*>(Env.Host(7)), lk, 0);
  }

  const auto Survivors = Env.Find(64 * 8);
  REQUIRE(Survivors.Blocks.size() == 1);
  CHECK(Survivors.Blocks[0].Begin == Env.Host(0));
}

TEST_CASE("CodeBufferCarry - code that is dropped during the search isn't carried") {
  // Whatever step of the search a thread changes the code after, the block it drops must not be copied.
  size_t NumSteps = 0;
  for (size_t DropAfter = 0; DropAfter <= NumSteps; ++DropAfter) {
    CAPTURE(DropAfter);
    CarryEnv Env;
    constexpr uint64_t OtherPage = CarryEnv::Page + 0x4000;
    constexpr uint64_t OtherGuest = OtherPage + 0x10;
    Env.AddBlock(0);
    Env.AddBlock(1);
    {
      auto lk = Env.Map.AcquireWriteLock();
      const std::array Pages {OtherPage};
      const std::array Entries {OtherGuest};
      Env.Map.AddBlockMapping(OtherGuest, Pages, reinterpret_cast<void*>(Env.Host(2)), lk, Env.Host(2));
      Env.Map.AddBlockExecutableRange(Entries, OtherPage, 0x1000, lk);
      Env.Map.AddBlockRecord(Env.Host(2), 64, Entries, lk, GuestToHostMap::BlockOrigin::Reused);
    }
    Env.Use(1);
    Env.Link(1, 0);
    {
      std::lock_guard lk(Env.Map.BlockLinksLock);
      Env.Map.AddBlockLinkLocked(OtherGuest, reinterpret_cast<ExitFunctionLinkData*>(Env.Host(1) + 48), Delinker);
    }

    GuestToHostMap::SurvivorSearch Search {Env.Map, 64 * 8};
    size_t Steps = 0;
    const auto DropIfDue = [&] {
      if (Steps == DropAfter) {
        CHECK(Env.Map.InvalidateRange(OtherPage, 1));
      }
    };
    DropIfDue();
    Search.Run([&](auto&& Step) {
      const bool More = Step();
      ++Steps;
      DropIfDue();
      return More;
    });
    NumSteps = Steps;

    // One at a time, as large generations are copied in several steps too
    size_t NumTaken = 0;
    while (Search.HasMore()) {
      for (const auto& Block : Search.Take(1, SIZE_MAX).Blocks) {
        CHECK(Block.Begin == Env.Host(NumTaken));
        ++NumTaken;
      }
    }
    CHECK(NumTaken == 2);
  }
  CHECK(NumSteps >= 3);
}

namespace {
// Each block links to the one before it, and the last one ran again and brings all of them.
struct LargeGeneration {
  GuestToHostMap Map;

  static uint64_t HostOf(size_t Block) {
    return 0x1000'0000 + Block * 64;
  }
  static uint64_t GuestOf(size_t Block) {
    return 0x40'0000 + Block * 64;
  }

  explicit LargeGeneration(size_t NumBlocks) {
    {
      auto lk = Map.AcquireWriteLock();
      for (size_t i = 0; i < NumBlocks; ++i) {
        const std::array<uint64_t, 1> Pages {GuestOf(i) & ~0xFFFULL};
        const std::array Entries {GuestOf(i)};
        Map.AddBlockMapping(Entries[0], Pages, reinterpret_cast<void*>(HostOf(i)), lk, HostOf(i));
        Map.AddBlockExecutableRange(Entries, Pages[0], 0x1000, lk);
        Map.AddBlockRecord(HostOf(i), 64, Entries, lk);
        if (i) {
          Map.AddBlockLink(GuestOf(i - 1), reinterpret_cast<ExitFunctionLinkData*>(HostOf(i) + 32), Delinker, lk);
        }
      }
    }
    Map.FindBlock(GuestOf(NumBlocks - 1), Map.AcquireReadLock())->MarkUsed();
  }
};

// Finds and takes all blocks of a LargeGeneration, and returns how many steps that took
size_t CountSteps(GuestToHostMap& Map, size_t NumBlocks) {
  GuestToHostMap::SurvivorSearch Search {Map, SIZE_MAX};
  size_t Steps = 0;
  Search.Run([&](auto&& Step) {
    ++Steps;
    return Step();
  });

  size_t Next = 0;
  bool Complete = true;
  while (Search.HasMore()) {
    ++Steps;
    const auto Survivors = Search.Take(64, SIZE_MAX);
    Complete &= Survivors.Links.size() + (Next == 0) == Survivors.Blocks.size();
    for (const auto& Block : Survivors.Blocks) {
      Complete &= Block.Begin == LargeGeneration::HostOf(Next);
      ++Next;
    }
  }
  CHECK(Complete);
  CHECK(Next == NumBlocks);
  return Steps;
}
} // namespace

TEST_CASE("CodeBufferCarry - the search goes through a large generation in small steps") {
  constexpr size_t NumBlocks = 10000;
  LargeGeneration Env {NumBlocks};
  auto& Map = Env.Map;
  constexpr auto HostOf = LargeGeneration::HostOf;

  GuestToHostMap::SurvivorSearch Search {Map, SIZE_MAX};
  size_t Steps = 0;
  Search.Run([&](auto&& Step) {
    ++Steps;
    return Step();
  });
  CHECK(Steps > NumBlocks / 1024);
  CHECK(Search.NumFound() == NumBlocks);
  CHECK(Search.FoundBytes() == NumBlocks * 64);

  size_t Next = 0;
  while (Search.HasMore()) {
    const auto Survivors = Search.Take(64, SIZE_MAX);
    CHECK(Survivors.Blocks.size() <= 64);
    CHECK(Survivors.Links.size() == Survivors.Blocks.size() - (Next == 0));
    for (const auto& Block : Survivors.Blocks) {
      CHECK(Block.Begin == HostOf(Next));
      ++Next;
    }
  }
  CHECK(Next == NumBlocks);
}

TEST_CASE("CodeBufferCarry - a step ends early if a thread waits to add a block") {
  constexpr size_t NumBlocks = 10000;
  LargeGeneration Env {NumBlocks};
  // Without other threads, this is always the same.
  const size_t Undisturbed = CountSteps(Env.Map, NumBlocks);
  REQUIRE(CountSteps(Env.Map, NumBlocks) == Undisturbed);

  // The search has the lock nearly all the time, so the other thread soon waits for it. On a busy machine, that may need some more tries.
  std::atomic<bool> Stop {};
  std::thread Writer([&] {
    while (!Stop.load(std::memory_order_relaxed)) {
      (void)Env.Map.AcquireWriteLock();
    }
  });
  size_t Steps = 0;
  for (size_t Try = 0; Try < 200 && Steps <= Undisturbed; ++Try) {
    Steps = CountSteps(Env.Map, NumBlocks);
  }
  Stop.store(true, std::memory_order_relaxed);
  Writer.join();
  CHECK(Steps > Undisturbed);
  CHECK_FALSE(Env.Map.HasWaitingWriters());
  CHECK(CountSteps(Env.Map, NumBlocks) == Undisturbed);
}

TEST_CASE("CodeBufferCarry - the search gets on while threads always wait to add blocks") {
  constexpr size_t NumBlocks = 500;
  LargeGeneration Env {NumBlocks};
  Env.Map.WaitingWriters = 1;

  // Each step looks at one block at least.
  const size_t Steps = CountSteps(Env.Map, NumBlocks);
  CHECK(Steps > NumBlocks * 2);
  CHECK(Steps < NumBlocks * 3);
}

TEST_CASE("CodeBufferCarry - a thread that waits to add a block is counted until it has the lock") {
  GuestToHostMap Map;
  bool CountedWithLock = true;
  std::thread Writer;
  {
    auto lk = Map.AcquireReadLock();
    CHECK_FALSE(Map.HasWaitingWriters());
    Writer = std::thread([&] {
      auto lk = Map.AcquireWriteLock();
      CountedWithLock = Map.HasWaitingWriters();
    });
    while (!Map.HasWaitingWriters()) {
      std::this_thread::yield();
    }
  }
  Writer.join();
  CHECK_FALSE(CountedWithLock);
  CHECK_FALSE(Map.HasWaitingWriters());
}

TEST_CASE("CodeBufferCarry - a step takes fewer blocks if they are large") {
  CarryEnv Env;
  for (size_t i = 0; i < 8; ++i) {
    Env.AddBlock(i);
    Env.Use(i);
  }
  GuestToHostMap::SurvivorSearch Search {Env.Map, 64 * 8};
  Search.Run([](auto&& Step) { return Step(); });
  REQUIRE(Search.NumFound() == 8);

  CHECK(Search.Take(8, 64 * 4 - 1).Blocks.size() == 3);
  CHECK(Search.Take(2, 64 * 4).Blocks.size() == 2);
  // One that is too large alone still gets its turn.
  CHECK(Search.Take(8, 1).Blocks.size() == 1);
  CHECK(Search.HasMore());
  const auto Rest = Search.Take(8, SIZE_MAX);
  REQUIRE(Rest.Blocks.size() == 2);
  CHECK(Rest.Blocks[0].Begin == Env.Host(6));
  CHECK(Rest.Blocks[1].Begin == Env.Host(7));
  CHECK_FALSE(Search.HasMore());
}

TEST_CASE("CodeBufferCarry - a retired generation can be reused once its links are severed") {
  static std::vector<uint64_t> Severed;
  Severed.clear();
  CarryEnv Env;
  Env.AddBlock(0);
  Env.AddBlock(1);
  {
    std::lock_guard lk(Env.Map.BlockLinksLock);
    Env.Map.AddBlockLinkLocked(CarryEnv::Guest(0), reinterpret_cast<ExitFunctionLinkData*>(Env.Host(1) + 32),
                               [](ExitFunctionLinkData* Record) -> void* {
                                 Severed.push_back(reinterpret_cast<uint64_t>(Record));
                                 return Record;
                               });
  }

  (void)Env.Map.Retire(Env.Map.AcquireWriteLock());
  CHECK(Severed.empty());
  CHECK(Env.Map.FindBlock(CarryEnv::Guest(0), Env.Map.AcquireReadLock()) == nullptr);
  // A copy of block 1 would still branch to block 0 in the retired generation, and nothing has listed which links to undo.
  CHECK(!Env.Map.TakeReusableBlock(CarryEnv::Guest(1), Env.Map.AcquireWriteLock()));

  size_t Position = 0;
  CHECK_FALSE(Env.Map.SeverLinks(Position, [&](void* Address) { CHECK(reinterpret_cast<uint64_t>(Address) == Env.Host(1) + 32); }));
  REQUIRE(Severed.size() == 1);
  CHECK(Severed[0] == Env.Host(1) + 32);
  CHECK(!Env.Map.TakeReusableBlock(CarryEnv::Guest(1), Env.Map.AcquireWriteLock()));

  auto lk = Env.Map.AcquireWriteLock();
  (void)Env.Map.LinksSevered(lk);
  CHECK(Env.Map.BlockLinks->Empty());
  const auto Block = Env.Map.TakeReusableBlock(CarryEnv::Guest(1), lk);
  REQUIRE(Block);
  CHECK(Block->Begin == Env.Host(1));
}

TEST_CASE("CodeBufferCarry - with a list of its links, a retired generation can be reused before they are severed") {
  CarryEnv Env;
  for (size_t i = 0; i < 4; ++i) {
    Env.AddBlock(i);
  }
  Env.Link(0, 1);
  Env.Link(1, 2);
  Env.Link(2, 0);
  {
    std::lock_guard lk(Env.Map.BlockLinksLock);
    Env.Map.AddBlockLinkLocked(CarryEnv::Guest(3), reinterpret_cast<ExitFunctionLinkData*>(Env.Host(1) + 48), Delinker);
  }
  // Also if the search finds nothing to carry
  CHECK(Env.Find(64 * 4).Blocks.empty());
  (void)Env.Map.Retire(Env.Map.AcquireWriteLock());

  {
    auto lk = Env.Map.AcquireWriteLock();
    const auto Block = Env.Map.TakeReusableBlock(CarryEnv::Guest(1), lk);
    REQUIRE(Block);
    REQUIRE(Block->Links.size() == 2);
    CHECK(Block->Links[0].Address == Env.Host(1) + 32);
    CHECK(Block->Links[1].Address == Env.Host(1) + 48);
    CHECK(Block->Links[0].Delinker == &Delinker);
    const auto Unlinked = Env.Map.TakeReusableBlock(CarryEnv::Guest(3), lk);
    REQUIRE(Unlinked);
    CHECK(Unlinked->Links.empty());
  }

  CHECK(Env.SeverLinks() == 4);
  CHECK_FALSE(Env.Map.LinkedExits);
  const auto Block = Env.Map.TakeReusableBlock(CarryEnv::Guest(0), Env.Map.AcquireWriteLock());
  REQUIRE(Block);
  CHECK(Block->Links.empty());
}

TEST_CASE("CodeBufferCarry - a retired generation without links can be reused right away") {
  CarryEnv Env;
  Env.AddBlock(0);

  auto lk = Env.Map.AcquireWriteLock();
  (void)Env.Map.Retire(lk);
  CHECK(Env.Map.TakeReusableBlock(CarryEnv::Guest(0), lk));
}

TEST_CASE("CodeBufferCarry - a write to code of a retired generation severs the links to it") {
  // The write can come before all of the links are severed. Then no thread may get to the old code through one anymore.
  static uint32_t Severed;
  Severed = 0;
  const auto Count = [](ExitFunctionLinkData*) -> void* {
    ++Severed;
    return nullptr;
  };
  constexpr uint64_t OtherPage = CarryEnv::Page + 0x4000;
  constexpr uint64_t OtherGuest = OtherPage + 0x10;
  CarryEnv Env;
  Env.AddBlock(0);
  {
    auto lk = Env.Map.AcquireWriteLock();
    const std::array Pages {OtherPage};
    const std::array Entries {OtherGuest};
    Env.Map.AddBlockMapping(OtherGuest, Pages, reinterpret_cast<void*>(Env.Host(1)), lk, Env.Host(1));
    Env.Map.AddBlockExecutableRange(Entries, OtherPage, 0x1000, lk);
    Env.Map.AddBlockRecord(Env.Host(1), 64, Entries, lk);
    Env.Map.AddBlockLink(CarryEnv::Guest(0), reinterpret_cast<ExitFunctionLinkData*>(Env.Host(1) + 32), Count, lk);
    Env.Map.AddBlockLink(OtherGuest, reinterpret_cast<ExitFunctionLinkData*>(Env.Host(0) + 32), Count, lk);
    Env.Map.AddBlockLink(OtherGuest, reinterpret_cast<ExitFunctionLinkData*>(Env.Host(1) + 48), Count, lk);
    (void)Env.Map.Retire(lk);
  }

  CHECK(Env.Map.InvalidateRange(OtherPage, 1));
  CHECK(Severed == 2);
  CHECK(Env.SeverLinks() == 1);
  CHECK(Severed == 3);
  auto lk = Env.Map.AcquireWriteLock();
  CHECK(!Env.Map.TakeReusableBlock(OtherGuest, lk));
  CHECK(Env.Map.TakeReusableBlock(CarryEnv::Guest(0), lk));
}

TEST_CASE("CodeBufferCarry - retiring after a multi-page code drop keeps the page index and pending writes") {
  const bool Range = GENERATE(false, true);
  const bool DropReuse = GENERATE(false, true);
  CAPTURE(Range, DropReuse);

  CarryEnv Env;
  auto& Map = Env.Map;
  constexpr uint64_t Page = CarryEnv::Page;
  constexpr uint64_t Next = Page + 0x1000;
  constexpr uint64_t Guest = Next - 4;
  // One page of the dropped block still has a live entry. The other will only have a pending write.
  Env.AddBlock(0);
  {
    auto lk = Map.AcquireWriteLock();
    const std::array Pages {Page, Next};
    const std::array Entries {Guest};
    Map.AddBlockMapping(Guest, Pages, reinterpret_cast<void*>(Env.Host(1)), lk, Env.Host(1));
    Map.AddBlockExecutableRange(Entries, Page, 0x2000, lk);
    Map.AddBlockRecord(Env.Host(1), 64, Entries, lk);
  }
  fextl::vector<uint64_t> Dropped, Pages;
  REQUIRE(Map.InvalidateBlock(Guest, Guest, Dropped, Pages, Env.Host(1)));
  REQUIRE(Pages.size() == 2);

  {
    auto lk = Map.AcquireWriteLock();
    // Moving the tree leaves its nodes in place. Rebuilding it under the code invalidation lock does not.
    const auto Node = reinterpret_cast<uintptr_t>(&Map.CodePages.at(Page >> 12));
    (void)Map.Retire(lk);
    CHECK(Map.CodePages.empty());
    CHECK(reinterpret_cast<uintptr_t>(&Map.RetiredCodePages.at(Page >> 12)) == Node);
    if (DropReuse) {
      (void)Map.TakeReuseTables(lk);
    }
  }

  if (Range) {
    CHECK(Map.InvalidateRange(Next, 0x2000));
    CHECK_FALSE(Map.InvalidateRange(Next, 0x2000));
    CHECK(Map.InvalidateRange(Page - 1, 2));
  } else {
    CHECK(Map.InvalidateRange(Next, 1));
    CHECK_FALSE(Map.InvalidateRange(Next, 1));
    CHECK(Map.InvalidateRange(Page, 1));
  }
  CHECK_FALSE(Map.InvalidateRange(Page, 0x2000));
  auto lk = Map.AcquireWriteLock();
  CHECK_FALSE(Map.TakeReusableBlock(CarryEnv::Guest(0), lk));
}

TEST_CASE("CodeBufferCarry - a write to code of a retired generation is reported") {
  // A thread can still be in a loop there, and only leaves it if it knows of the write.
  const bool StillReusable = GENERATE(false, true);
  CAPTURE(StillReusable);

  constexpr uint64_t NumPages = 4;
  const auto PageAt = [](uint64_t Index) {
    return CarryEnv::Page + Index * 0x2000;
  };
  GuestToHostMap Map;
  {
    auto lk = Map.AcquireWriteLock();
    for (uint64_t i = 0; i < NumPages; ++i) {
      const std::array Pages {PageAt(i)};
      const std::array Entries {PageAt(i) + 0x100};
      Map.AddBlockMapping(Entries[0], Pages, reinterpret_cast<void*>(0x9000 + i * 64), lk, 0x9000 + i * 64);
      Map.AddBlockExecutableRange(Entries, PageAt(i), 0x1000, lk);
      Map.AddBlockRecord(0x9000 + i * 64, 64, Entries, lk);
    }
  }
  CHECK(Map.InvalidateRange(PageAt(0), 1));
  {
    auto lk = Map.AcquireWriteLock();
    (void)Map.Retire(lk);
    if (!StillReusable) {
      // What happens when the next generation is retired
      (void)Map.TakeReuseTables(lk);
    }
  }

  // There is no code any more on the first page, and none between two of the others.
  CHECK_FALSE(Map.InvalidateRange(PageAt(0), 0x2000));
  CHECK_FALSE(Map.InvalidateRange(PageAt(1) + 0x1000, 0x1000));
  CHECK(Map.InvalidateRange(PageAt(1) + 0xFFF, 1));
  // Only once
  CHECK_FALSE(Map.InvalidateRange(PageAt(1), 0x2000));
  CHECK(Map.InvalidateRange(PageAt(1), (NumPages - 1) * 0x2000));
  CHECK_FALSE(Map.InvalidateRange(0, ~0ULL));
}

TEST_CASE("CodeBufferCarry - code that is dropped before the CarriedSnapshot is published isn't in it") {
  constexpr uint64_t OtherPage = CarryEnv::Page + 0x4000;
  GuestToHostMap Map;
  {
    auto lk = Map.AcquireWriteLock();
    Map.CarriedStorage = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
    GuestToHostMap::ReusableBlock Block {0x1000, 64, {{CarryEnv::Guest(0), 0x1000}}, {CarryEnv::Page}};
    Map.AddCarriedBlock(Block, 0x5000, lk, Map.CarriedStorage.get());
    GuestToHostMap::ReusableBlock Other {0x2000, 64, {{OtherPage, 0x2000}}, {OtherPage}};
    Map.AddCarriedBlock(Other, 0x6000, lk, Map.CarriedStorage.get());
  }
  CHECK(Map.GetCarriedSnapshot() == nullptr);
  CHECK(Map.InvalidateRange(OtherPage, 1));
  Map.PublishCarriedSnapshot(Map.AcquireWriteLock());

  const auto* Snap = Map.GetCarriedSnapshot();
  REQUIRE(Snap != nullptr);
  CHECK(Snap->Entries.contains(CarryEnv::Guest(0)));
  CHECK_FALSE(Snap->Entries.contains(OtherPage));
  CHECK_FALSE(Snap->Pages.contains(OtherPage >> 12));

  (void)Map.Retire(Map.AcquireWriteLock());
  CHECK(Map.GetCarriedSnapshot() == nullptr);
}

TEST_CASE("CodeBufferCarry - a write to any page of a carried block severs the links to it") {
  static uint32_t Severed;
  Severed = 0;
  constexpr uint64_t FirstPage = 0x10000;
  constexpr uint64_t SecondPage = 0x11000;
  constexpr uint64_t First = FirstPage + 0x100;
  constexpr uint64_t Second = SecondPage + 0x100;

  GuestToHostMap Map;
  {
    auto lk = Map.AcquireWriteLock();
    // Second was compiled again before the copy arrived. That block has no code from the first page, the copy does.
    const std::array Pages {SecondPage};
    const std::array Entries {Second};
    Map.AddBlockMapping(Second, Pages, reinterpret_cast<void*>(0x9000), lk, 0x9000);
    Map.AddBlockExecutableRange(Entries, SecondPage, 0x1000, lk);
    Map.AddBlockRecord(0x9000, 64, Entries, lk);

    GuestToHostMap::ReusableBlock Block {0x1000, 64, {{First, 0x1000}, {Second, 0x1020}}, {FirstPage, SecondPage}};
    Map.AddCarriedBlock(Block, 0x5000, lk);
  }
  {
    // What CarrySurvivingBlocks records for a carried exit to Second, which it linked to the copy
    std::lock_guard lk(Map.BlockLinksLock);
    Map.AddBlockLinkLocked(Second, reinterpret_cast<ExitFunctionLinkData*>(0x7020), [](ExitFunctionLinkData*) -> void* {
      ++Severed;
      return nullptr;
    });
  }
  CHECK(Map.FindBlock(First, Map.AcquireReadLock())->HostCode == 0x5000);
  CHECK(Map.FindBlock(Second, Map.AcquireReadLock())->HostCode == 0x9000);

  CHECK(Map.InvalidateRange(FirstPage, 1));
  CHECK(Severed == 1);
  CHECK(Map.FindBlock(First, Map.AcquireReadLock()) == nullptr);
}

TEST_CASE("CodeBufferCarry - a carried block replaces code that counts its entries") {
  constexpr uint64_t Address = CarryEnv::Page + 0x100;
  GuestToHostMap Map;
  auto Snap = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
  auto lk = Map.AcquireWriteLock();
  const std::array Pages {CarryEnv::Page};
  const std::array Entries {Address};
  Map.AddBlockMapping(Address, Pages, reinterpret_cast<void*>(0x9000), lk, 0, true);
  Map.AddBlockExecutableRange(Entries, CarryEnv::Page, 0x1000, lk);
  REQUIRE(Map.BlockList.find(Address)->second.Counted);

  GuestToHostMap::ReusableBlock Block {0x1000, 64, {{Address, 0x1020}}, {CarryEnv::Page}};
  Map.AddCarriedBlock(Block, 0x5000, lk, Snap.get());
  const auto& Entry = Map.BlockList.find(Address)->second;
  CHECK(Entry.HostCode == 0x5020);
  CHECK(Entry.BlockBegin == 0x5000);
  CHECK_FALSE(Entry.Counted);
  REQUIRE(Snap->Entries.contains(Address));
  CHECK(Snap->Entries.find(Address)->second.HostCode == 0x5020);
}

TEST_CASE("CodeBufferCarry - an exit in a copied block is linked once, and again after that is undone") {
  using FEXCore::CPU::Arm64JITCore;
  constexpr uint64_t Target = 0x1000;
  for (const bool Call : {false, true}) {
    for (const bool Far : {false, true}) {
      CAPTURE(Call, Far);
      struct alignas(8) {
        uint32_t Caller;
        uint32_t Padding;
        uint32_t Thunk[4];
        ExitFunctionLinkData Record;
      } Code {};
      // Not linked: the callsite branches to the jump thunk, and that to the linker.
      const uint32_t Opcode = Call ? 0x94000000U : 0x14000000U;
      Code.Caller = Opcode | 2;
      Code.Thunk[0] = 0x14000002U;
      Code.Record.GuestRIP = Target;
      Code.Record.CallerOffset = -8;
      const auto HostCode = reinterpret_cast<uintptr_t>(&Code.Caller) + (Far ? 128ULL << 20 : 64);

      GuestToHostMap Map;
      for (int Round = 0; Round < 2; ++Round) {
        std::lock_guard lk(Map.BlockLinksLock);
        REQUIRE(Arm64JITCore::LinkCarriedExit(Map, &Code.Record, Delinker, HostCode));
        const auto CheckLinked = [&] {
          CHECK(Map.BlockLinks->Size() == 1);
          CHECK(Map.BlockLinks->Contains(Target, &Code.Record));
          CHECK(Code.Caller == (Opcode | (Far ? 2 : 16)));
          CHECK((Code.Thunk[0] != 0x14000002U) == Far);
          CHECK((static_cast<uint64_t>(Code.Record.HostCode) == HostCode) == Far);
        };
        CheckLinked();
        CHECK_FALSE(Arm64JITCore::LinkCarriedExit(Map, &Code.Record, Delinker, HostCode));
        CheckLinked();

        Map.BlockLinks->Remove(Target, [&](ExitFunctionLinkData* Record, FEXCore::Context::BlockDelinkerFunc Undo) {
          CHECK(Record == &Code.Record);
          CHECK(Undo(Record) == (Far ? &Code.Thunk[0] : &Code.Caller));
        });
        CHECK(Map.BlockLinks->Empty());
        CHECK(Code.Caller == (Opcode | 2));
        CHECK(Code.Thunk[0] == 0x14000002U);
      }
    }
  }
}
