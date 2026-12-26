// SPDX-License-Identifier: MIT
#include "Heap.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {
bool IsFilledWith(const void* Block, size_t Size, uint8_t Value) {
  const auto* Bytes = static_cast<const uint8_t*>(Block);
  return std::all_of(Bytes, Bytes + Size, [Value](uint8_t Byte) { return Byte == Value; });
}

// Runs this in a new thread, as each thread has its own heap. It's a new one, because blocks and pages that other tests left would change
// the result.
template<typename F>
void InNewThread(bool KeepPages, F&& Func) {
  std::thread([&] {
    HeapUseNew();
    HeapKeepPages(KeepPages);
    Func();
    HeapReleaseThread();
  }).join();
}

void UseBlock(size_t Size) {
  auto* Block = rpmalloc(Size);
  memset(Block, 0xFF, Size);
  rpfree(Block);
}
} // namespace

TEST_CASE("Kept pages - a block for a moment needs no calls into the system") {
  const size_t Size = GENERATE(300, 3'000, 10'000, 25'000);
  CAPTURE(Size);
  constexpr uint32_t Rounds = 1000;
  const auto CountCalls = [&](bool KeepPages) {
    uint64_t Calls {};
    InNewThread(KeepPages, [&] {
      UseBlock(Size);
      Calls = HeapCalls();
      for (uint32_t i = 0; i < Rounds; ++i) {
        UseBlock(Size);
      }
      Calls = HeapCalls() - Calls;
    });
    return Calls;
  };
  // What rpmalloc does by itself. It uses each small block of a memory page once before the page gets free, so with those it's less often.
  const auto Without = CountCalls(false);
  if (Size >= 10'000) {
    CHECK(Without == 2 * Rounds);
  } else {
    CHECK(Without > 0);
  }
  CHECK(CountCalls(true) == 0);
}

TEST_CASE("Kept pages - are clear when they are used again") {
  constexpr std::pair<size_t, size_t> Sizes[] {{25'000, 5'000}, {5'000, 25'000}, {10'000, 10'000}, {3'500, 2'500}, {200, 300}};
  uint32_t Failed = 0;
  uint64_t Calls {};
  InNewThread(true, [&] {
    for (const auto& [First, Second] : Sizes) {
      UseBlock(First);
      Calls = HeapCalls();
      UseBlock(First);
      // More than what was used before
      std::vector<void*> Blocks;
      for (size_t Total = 0; Total < 40'000; Total += Second) {
        // Small blocks are linked with each other, so only calloc has to return clear ones.
        auto* Block = Second < 4'096 ? rpcalloc(1, Second) : rpmalloc(Second);
        Failed += !IsFilledWith(Block, Second, 0);
        memset(Block, 0xFF, Second);
        Blocks.push_back(Block);
      }
      // The page of a small block isn't free after each use.
      Failed += First > 4'096 && HeapCalls() != Calls;
      for (auto* Block : Blocks) {
        rpfree(Block);
      }
    }
  });
  CHECK(Failed == 0);
}

TEST_CASE("Kept pages - only a few, and only if little of them was used") {
  uint32_t KeptMedium {}, KeptSmall {}, KeptLarge {};
  uint64_t Calls {};
  InNewThread(true, [&] {
    // Each size has a page of its own.
    std::vector<void*> Blocks;
    for (const size_t Size : {5'000, 6'000, 7'000, 8'000, 10'000, 12'000, 14'000, 16'000}) {
      Blocks.push_back(rpmalloc(Size));
    }
    Calls = HeapCalls();
    for (auto* Block : Blocks) {
      rpfree(Block);
    }
    Calls = HeapCalls() - Calls;
    KeptMedium = HeapKeptPages();
  });
  CHECK(KeptMedium == 2);
  CHECK(Calls == 8 - 2);

  InNewThread(true, [&] {
    std::vector<void*> Blocks;
    for (const size_t Size : {2'000, 2'500, 3'000, 3'500, 4'000}) {
      Blocks.push_back(rpmalloc(Size));
    }
    for (auto* Block : Blocks) {
      rpfree(Block);
    }
    KeptSmall = HeapKeptPages();
  });
  // With large memory pages, not all of these pages are free now.
  CHECK(KeptSmall <= 2);

  InNewThread(true, [&] {
    std::vector<void*> Blocks;
    for (uint32_t i = 0; i < 10; ++i) {
      Blocks.push_back(rpmalloc(10'000));
    }
    for (auto* Block : Blocks) {
      rpfree(Block);
    }
    UseBlock(100'000);
    UseBlock(1'000'000);
    KeptLarge = HeapKeptPages();
  });
  CHECK(KeptLarge == 0);
}

TEST_CASE("Kept pages - a thread that ends gives them back") {
  uint32_t Before {}, After {};
  uint64_t Calls {};
  std::thread([&] {
    HeapUseNew();
    HeapKeepPages(true);
    UseBlock(3'000);
    UseBlock(10'000);
    Before = HeapKeptPages();
    Calls = HeapCalls();
    HeapReleaseThread();
    Calls = HeapCalls() - Calls;
  }).join();
  CHECK(Before > 0);
  CHECK(Calls == Before);
  // The next thread gets the same heap.
  std::thread([&] {
    HeapKeepPages(true);
    After = HeapKeptPages();
    HeapReleaseThread();
  }).join();
  CHECK(After == 0);
}

TEST_CASE("Kept pages - blocks that another thread frees") {
  // A few blocks in one page, and more than one page full of them
  const uint32_t Count = GENERATE(1, 3, 1'000);
  CAPTURE(Count);
  uint32_t Failed = 0;
  InNewThread(true, [&] {
    for (uint32_t Round = 0; Round < 5; ++Round) {
      std::vector<uint8_t*> Blocks;
      for (uint32_t i = 0; i < Count; ++i) {
        auto* Block = Blocks.emplace_back(static_cast<uint8_t*>(rpcalloc(1, 10'000)));
        Failed += !IsFilledWith(Block, 10'000, 0);
        memset(Block, i % 255 + 1, 10'000);
      }
      std::thread([&] {
        for (uint32_t i = 0; i < Count; ++i) {
          Failed += !IsFilledWith(Blocks[i], 10'000, i % 255 + 1);
          rpfree(Blocks[i]);
        }
        HeapReleaseThread();
      }).join();
    }
  });
  CHECK(Failed == 0);
}

TEST_CASE("Kept pages - many blocks of all sizes") {
  uint32_t Failed = 0;
  InNewThread(true, [&] {
    struct Block {
      void* Ptr;
      size_t Size;
      uint8_t Value;
    };
    std::vector<Block> Blocks;
    std::minstd_rand Random {1};
    for (uint32_t i = 0; i < 30'000; ++i) {
      if (!Blocks.empty() && Random() % 2) {
        const size_t Index = Random() % Blocks.size();
        Failed += !IsFilledWith(Blocks[Index].Ptr, Blocks[Index].Size, Blocks[Index].Value);
        rpfree(Blocks[Index].Ptr);
        Blocks[Index] = Blocks.back();
        Blocks.pop_back();
        continue;
      }
      const size_t Size = 1 + Random() % (size_t {16} << Random() % 12);
      const uint8_t Value = 1 + i % 255;
      void* Ptr;
      if (i % 2) {
        Ptr = rpcalloc(1, Size);
        Failed += !IsFilledWith(Ptr, Size, 0);
      } else {
        Ptr = rpmalloc(Size);
      }
      memset(Ptr, Value, Size);
      Blocks.push_back({Ptr, Size, Value});
    }
    for (const auto& Block : Blocks) {
      Failed += !IsFilledWith(Block.Ptr, Block.Size, Block.Value);
      rpfree(Block.Ptr);
    }
  });
  CHECK(Failed == 0);
}
