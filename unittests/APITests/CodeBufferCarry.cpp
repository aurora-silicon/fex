// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/JIT/JITClass.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <cstdint>
#include <mutex>

using FEXCore::GuestToHostMap;
using FEXCore::Context::ExitFunctionLinkData;

namespace {
void* Delinker(ExitFunctionLinkData*, bool) {
  return nullptr;
}

// Blocks of 64 bytes of fake host code, one guest entry point each, on one guest page. FindSurvivingBlocks only reads tables.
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
    auto lk = Map.AcquireReadLock();
    std::lock_guard LinksLk(Map.BlockLinksLock);
    return Map.FindSurvivingBlocks(MaxBytes, lk, LinksLk);
  }
};
} // namespace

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

TEST_CASE("CodeBufferCarry - retiring hands back the links, and reuse waits until they are severed") {
  CarryEnv Env;
  Env.AddBlock(0);
  Env.AddBlock(1);
  Env.Link(1, 0);

  const auto Links = [&] {
    auto lk = Env.Map.AcquireWriteLock();
    return Env.Map.Retire(lk, true);
  }();
  REQUIRE(Links.size() == 1);
  CHECK(reinterpret_cast<uint64_t>(Links[0].first) == Env.Host(1) + 32);
  CHECK(Links[0].second == &Delinker);
  CHECK(Env.Map.FindBlock(CarryEnv::Guest(0), Env.Map.AcquireReadLock()) == nullptr);

  auto lk = Env.Map.AcquireWriteLock();
  // A copy of block 1 would still branch to block 0 in the retired generation
  CHECK(!Env.Map.TakeReusableBlock(CarryEnv::Guest(1), lk));
  Env.Map.LinksSevered(lk);
  const auto Block = Env.Map.TakeReusableBlock(CarryEnv::Guest(1), lk);
  REQUIRE(Block);
  CHECK(Block->Begin == Env.Host(1));
}

TEST_CASE("CodeBufferCarry - a retired generation without links can be reused right away") {
  CarryEnv Env;
  Env.AddBlock(0);

  auto lk = Env.Map.AcquireWriteLock();
  CHECK(Env.Map.Retire(lk, true).empty());
  CHECK(Env.Map.TakeReusableBlock(CarryEnv::Guest(0), lk));
}

TEST_CASE("CodeBufferCarry - a write to code of a retired generation is reported") {
  // A thread can still be in a loop there, and only leaves it if it knows of the write.
  const bool KeepForReuse = GENERATE(false, true);
  const bool StillReusable = GENERATE(false, true);
  CAPTURE(KeepForReuse, StillReusable);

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
    (void)Map.Retire(lk, KeepForReuse);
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

TEST_CASE("CodeBufferCarry - Retire drops CarriedSnapshot") {
  GuestToHostMap Map;
  {
    auto Snap = fextl::make_unique<GuestToHostMap::CarriedSnapshot>();
    GuestToHostMap::ReusableBlock Block {0x1000, 64, {{CarryEnv::Guest(0), 0x1000}}, {CarryEnv::Page}};
    auto lk = Map.AcquireWriteLock();
    Map.AddCarriedBlock(Block, 0x5000, lk, Snap.get());
    Map.PublishCarriedSnapshot(std::move(Snap), lk);
  }
  REQUIRE(Map.GetCarriedSnapshot() != nullptr);

  {
    auto lk = Map.AcquireWriteLock();
    (void)Map.Retire(lk, false);
  }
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
    Map.AddBlockLinkLocked(Second, reinterpret_cast<ExitFunctionLinkData*>(0x7020), [](ExitFunctionLinkData*, bool) -> void* {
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

TEST_CASE("CodeBufferCarry - a copied direct exit reaches its local thunk when the target moves out of range") {
  using FEXCore::CPU::Arm64JITCore;
  for (bool Call : {false, true}) {
    struct alignas(8) {
      uint32_t Marker;
      uint32_t Padding;
      uint32_t Caller;
      uint32_t Return;
      uint32_t Thunk[4];
      ExitFunctionLinkData Record;
    } Source {};
    Source.Record.CallerOffset = -8;
    if (Call) {
      ARMEmitter::Emitter Emit(reinterpret_cast<uint8_t*>(&Source.Marker), sizeof(Source.Marker));
      Emit.adr(FEXCore::CPU::TMP1, 0xC);
    }

    // Start with a direct B/BL to an instruction other than the local thunk.
    const uint32_t Opcode = Call ? 0x94000000U : 0x14000000U;
    Arm64JITCore::LinkBlockExit(&Source.Record, reinterpret_cast<uintptr_t>(&Source.Caller) + 64);
    REQUIRE(Source.Caller == (Opcode | 16));

    auto Copy = Source;
    const auto FarTarget = reinterpret_cast<uintptr_t>(&Copy.Caller) + (128ULL << 20);
    auto Undo = Arm64JITCore::LinkBlockExit(&Copy.Record, FarTarget);
    CHECK(Copy.Caller == (Opcode | 2));
    CHECK(static_cast<uint64_t>(Copy.Record.HostCode) == FarTarget);
    CHECK(Undo(&Copy.Record, false) == &Copy.Thunk[0]);
    CHECK(Copy.Thunk[0] == 0x14000002U);
    CHECK(Copy.Caller == (Opcode | 2));
  }
}
