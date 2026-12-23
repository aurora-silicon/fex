// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Core/JIT/LoopHeaderAnalysis.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace {
struct Graph {
  std::vector<std::vector<uint32_t>> Successors;
  std::vector<uint32_t> Entries;
  std::vector<bool> UncheckedEntry; // By block. Entered from outside, but only through the call-return stack.

  explicit Graph(uint32_t BlockCount)
    : Successors(BlockCount)
    , UncheckedEntry(BlockCount) { }

  bool IsAlwaysChecked(uint32_t ID) const {
    return !UncheckedEntry[ID] && std::find(Entries.begin(), Entries.end(), ID) != Entries.end();
  }

  void Analyze(FEXCore::CPU::LoopHeaderAnalysis& Analysis) const {
    struct View {
      using Block = const std::vector<uint32_t>*;
      const Graph* G;

      uint32_t ID(Block Node) const {
        return Node - G->Successors.data();
      }
      bool IsAlwaysChecked(Block Node) const {
        return G->IsAlwaysChecked(ID(Node));
      }
      std::pair<Block, Block> Successors(Block Node) const {
        const auto Target = [&](size_t i) {
          return i < Node->size() ? &G->Successors[(*Node)[i]] : nullptr;
        };
        return {Target(0), Target(1)};
      }
    };

    Analysis.Reset(Successors.size());
    for (auto Entry : Entries) {
      Analysis.Walk(View {this}, &Successors[Entry]);
    }
  }

  // Whether a path from an entry can go on forever without reaching a check.
  bool HasUncheckedLoop(const FEXCore::CPU::LoopHeaderAnalysis& Analysis) const {
    auto IsChecked = [&](uint32_t ID) {
      return IsAlwaysChecked(ID) || Analysis.IsLoopHeader(ID);
    };

    std::vector<bool> Reachable(Successors.size());
    std::vector<uint32_t> Work = Entries;
    while (!Work.empty()) {
      const auto ID = Work.back();
      Work.pop_back();
      if (!Reachable[ID]) {
        Reachable[ID] = true;
        Work.insert(Work.end(), Successors[ID].begin(), Successors[ID].end());
      }
    }

    // Take away blocks that only lead to checks or out of the multiblock, until nothing changes. What is left is a loop.
    std::vector<bool> Ends(Successors.size());
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (uint32_t i = 0; i < Successors.size(); ++i) {
        bool AllEnd = true;
        for (auto To : Successors[i]) {
          AllEnd &= IsChecked(To) || Ends[To];
        }
        if (AllEnd && !Ends[i]) {
          Ends[i] = Changed = true;
        }
      }
    }
    for (uint32_t i = 0; i < Successors.size(); ++i) {
      if (Reachable[i] && !Ends[i]) {
        return true;
      }
    }
    return false;
  }
};
} // namespace

TEST_CASE("LoopHeaderAnalysis - only the header of a loop with an out-of-line path") {
  // 0 -> 1 -> 2 -> 3 -> 1 | 4, and 1 -> 5 -> 3 out of line. Block 3 is the target of a backwards jump, but not a loop header.
  Graph G {6};
  G.Successors = {{1}, {2, 5}, {3}, {1, 4}, {}, {3}};
  G.Entries = {0};

  FEXCore::CPU::LoopHeaderAnalysis Analysis;
  G.Analyze(Analysis);
  CHECK(Analysis.IsLoopHeader(1));
  for (uint32_t i : {0, 2, 3, 4, 5}) {
    CHECK_FALSE(Analysis.IsLoopHeader(i));
  }
  CHECK_FALSE(G.HasUncheckedLoop(Analysis));
}

TEST_CASE("LoopHeaderAnalysis - self-loop, nested loops and a loop with two entries") {
  FEXCore::CPU::LoopHeaderAnalysis Analysis;

  Graph Self {2};
  Self.Successors = {{1}, {1}};
  Self.Entries = {0};
  Self.Analyze(Analysis);
  CHECK(Analysis.IsLoopHeader(1));

  Graph Nested {5};
  Nested.Successors = {{1}, {2}, {2, 3}, {1, 4}, {}};
  Nested.Entries = {0};
  Nested.Analyze(Analysis);
  CHECK(Analysis.IsLoopHeader(1));
  CHECK(Analysis.IsLoopHeader(2));
  CHECK_FALSE(Analysis.IsLoopHeader(3));

  Graph TwoEntries {4};
  TwoEntries.Successors = {{1, 2}, {2, 3}, {1, 3}, {}};
  TwoEntries.Entries = {0};
  TwoEntries.Analyze(Analysis);
  CHECK(Analysis.IsLoopHeader(1) != Analysis.IsLoopHeader(2));
}

TEST_CASE("LoopHeaderAnalysis - a loop through an entry point needs a check only if the entry point has none") {
  // Block 2 follows a call in block 1 and starts the rest of the loop.
  Graph G {4};
  G.Successors = {{1}, {}, {3}, {2}};
  G.Entries = {0, 2};

  FEXCore::CPU::LoopHeaderAnalysis Analysis;
  G.Analyze(Analysis);
  CHECK(G.IsAlwaysChecked(2));
  CHECK_FALSE(Analysis.IsLoopHeader(2));
  CHECK_FALSE(Analysis.IsLoopHeader(3));

  G.UncheckedEntry[2] = true;
  G.Analyze(Analysis);
  CHECK_FALSE(G.IsAlwaysChecked(2));
  CHECK(Analysis.IsLoopHeader(2));
  CHECK_FALSE(Analysis.IsLoopHeader(3));
}

TEST_CASE("LoopHeaderAnalysis - every loop of random graphs is checked") {
  std::mt19937 Random {0x4655584a};
  auto Below = [&](uint32_t Limit) {
    return static_cast<uint32_t>(Random() % Limit);
  };

  FEXCore::CPU::LoopHeaderAnalysis Analysis;
  uint32_t Failed = 0;
  for (uint32_t Round = 0; Round < 20000; ++Round) {
    const uint32_t BlockCount = 1 + Below(Round % 16 ? 12 : 200);
    Graph G {BlockCount};
    G.Entries = {0};
    for (uint32_t i = 0; i < BlockCount; ++i) {
      for (uint32_t Edges = Below(3); Edges; --Edges) {
        G.Successors[i].push_back(Below(BlockCount));
      }
      if (i != 0 && Below(5) == 0) {
        G.Entries.push_back(i);
        G.UncheckedEntry[i] = Below(2);
      }
    }

    G.Analyze(Analysis);
    Failed += G.HasUncheckedLoop(Analysis);
  }
  CHECK(Failed == 0);
}
