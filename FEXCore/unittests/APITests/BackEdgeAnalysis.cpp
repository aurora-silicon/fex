// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/Core/JIT/BackEdgeAnalysis.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <random>

using namespace FEXCore::IR;
using FEXCore::CPU::AnalyzeBackEdges;
using FEXCore::CPU::BackEdgeAnalysis;

namespace {
struct BlockSpec {
  int Taken; ///< Target of a conditional jump, or -1
  int Next;  ///< Where it continues, or -1 to leave the multiblock
};

// Creates blocks with the IDs 0 to Specs.size() - 1, puts them in the given order, and returns for each ID if a jump goes back to it.
fextl::vector<uint8_t> Analyze(const fextl::vector<BlockSpec>& Specs, const fextl::vector<uint32_t>& Order, BackEdgeAnalysis& Out) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  Emit.ReownOrClaimBuffer();
  auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
  fextl::vector<Ref> Blocks;
  for (size_t i = 0; i < Specs.size(); ++i) {
    Blocks.push_back(Emit.CreateCodeNode());
  }
  for (size_t i = 1; i < Order.size(); ++i) {
    Emit.LinkCodeBlocks(Blocks[Order[i - 1]], Blocks[Order[i]]);
  }
  Header.first->Blocks = Emit.WrapNode(Blocks[Order[0]]);

  for (size_t i = 0; i < Specs.size(); ++i) {
    Emit.SetCurrentCodeBlock(Blocks[i]);
    if (Specs[i].Taken >= 0) {
      Ref Value = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._CondJump(Value, Emit._InlineConstant(0), Blocks[Specs[i].Taken], Blocks[Specs[i].Next], CondClass::NEQ, OpSize::i64Bit);
    } else if (Specs[i].Next >= 0) {
      Emit._Jump(Blocks[Specs[i].Next]);
    } else {
      Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    }
  }

  AnalyzeBackEdges(Emit.ViewIR(), Out);
  fextl::vector<uint8_t> Result;
  for (uint32_t ID = 0; ID < Specs.size(); ++ID) {
    Result.push_back(Out.IsTarget(ID));
  }
  return Result;
}

fextl::vector<uint8_t> Analyze(const fextl::vector<BlockSpec>& Specs, const fextl::vector<uint32_t>& Order) {
  BackEdgeAnalysis Out;
  return Analyze(Specs, Order, Out);
}
using Result = fextl::vector<uint8_t>;
} // namespace

TEST_CASE("BackEdges - one block") {
  CHECK(Analyze({{-1, -1}}, {0}) == Result {0});
  CHECK(Analyze({{-1, 0}}, {0}) == Result {1});
  CHECK(Analyze({{0, 0}}, {0}) == Result {1});
}

TEST_CASE("BackEdges - the order of the blocks counts, not their IDs") {
  // 0 -> 1 -> 2, which jumps to 1 or leaves through 3.
  const fextl::vector<BlockSpec> Specs {{-1, 1}, {-1, 2}, {1, 3}, {-1, -1}};
  CHECK(Analyze(Specs, {0, 1, 2, 3}) == Result {0, 1, 0, 0});
  CHECK(Analyze(Specs, {0, 2, 1, 3}) == Result {0, 0, 1, 0});
  CHECK(Analyze(Specs, {0, 3, 1, 2}) == Result {0, 1, 0, 1});
}

TEST_CASE("BackEdges - only jumps count") {
  // Only one of the two ways goes back.
  CHECK(Analyze({{-1, 1}, {2, 0}, {-1, -1}}, {0, 1, 2}) == Result {1, 0, 0});
  CHECK(Analyze({{-1, 1}, {0, 2}, {-1, -1}}, {0, 1, 2}) == Result {1, 0, 0});
  // Blocks that leave the multiblock behind blocks that jump.
  CHECK(Analyze({{2, 1}, {-1, -1}, {-1, -1}}, {0, 1, 2}) == Result {0, 0, 0});
}

TEST_CASE("BackEdges - same as comparing the places of all jumps and targets") {
  std::mt19937 Rng(0x5EED);
  // Used again for all, as in the JIT.
  BackEdgeAnalysis Out;
  for (int Iter = 0; Iter < 500; ++Iter) {
    const int Count = 1 + Rng() % 12;
    fextl::vector<BlockSpec> Specs;
    fextl::vector<uint32_t> Order;
    for (int i = 0; i < Count; ++i) {
      const int Kind = Rng() % 3;
      Specs.push_back({Kind == 0 ? int(Rng() % Count) : -1, Kind != 1 ? int(Rng() % Count) : -1});
      Order.push_back(i);
    }
    std::shuffle(Order.begin(), Order.end(), Rng);

    fextl::vector<int> Place(Count);
    for (int i = 0; i < Count; ++i) {
      Place[Order[i]] = i;
    }
    Result Expected(Count);
    for (int i = 0; i < Count; ++i) {
      for (int Target : {Specs[i].Taken, Specs[i].Next}) {
        if (Target >= 0 && Place[Target] <= Place[i]) {
          Expected[Target] = 1;
        }
      }
    }
    CHECK(Analyze(Specs, Order, Out) == Expected);
  }
}
