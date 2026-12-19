// SPDX-License-Identifier: MIT
#include "Interface/Core/LookupCache.h"

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <mutex>

using FEXCore::GuestToHostMap;
using FEXCore::Context::ExitFunctionLinkData;

namespace {
void Delinker(ExitFunctionLinkData*) {}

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
