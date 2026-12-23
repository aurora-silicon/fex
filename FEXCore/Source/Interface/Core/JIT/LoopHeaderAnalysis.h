// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/vector.h>

#include <cstdint>
#include <utility>

namespace FEXCore::CPU {

/**
 * Finds blocks of a multiblock such that every loop goes through one of them, so that each loop looks for pending signals.
 *
 * Every cycle has an edge that goes back to a block of the current depth-first path, whichever order the walk takes, and the target of
 * that edge is what this reports. For ordinary loops it is the loop header. Going by the order of the blocks in memory instead would
 * also report the block after each out-of-line path that jumps back, although no loop goes through it.
 *
 * Cycles through a block that is checked anyway need no other check, so edges into such blocks are left out.
 *
 * The walk asks for the edges of a block when it gets there, so nobody has to collect them first. Its Graph has:
 * - Block: A pointer type
 * - uint32_t ID(Block): Below the BlockCount that Reset got
 * - bool IsAlwaysChecked(Block)
 * - std::pair<Block, Block> Successors(Block): nullptr if there are fewer than two
 *
 * The storage is reused between compiles.
 */
class LoopHeaderAnalysis final {
public:
  void Reset(uint32_t BlockCount) {
    States.assign(BlockCount, 0);
    if (Path.size() < BlockCount) {
      Path.resize(BlockCount);
    }
  }

  // Needs a call for each block that can be entered from outside.
  // Start with the one that is entered first, otherwise a loop may be entered in its middle and the check ends up there.
  template<typename Graph>
  void Walk(const Graph& G, typename Graph::Block Start) {
    using Block = typename Graph::Block;
    auto* const State = States.data();
    if (State[G.ID(Start)] & VISITED) {
      return;
    }

    // Looks at the target of an edge, and returns true if the walk has to go on there.
    const auto IsNew = [&](Block To) {
      auto& ToState = State[G.ID(To)];
      if (!(ToState & VISITED)) {
        return !G.IsAlwaysChecked(To);
      }
      if ((ToState & ON_PATH) && !G.IsAlwaysChecked(To)) {
        ToState |= LOOP_HEADER;
      }
      return false;
    };

    PathEntry* const PathBegin = Path.data();
    PathEntry* PathEnd = PathBegin;
    Block Current = Start;
    while (true) {
      const uint32_t ID = G.ID(Current);
      auto [Next, Other] = G.Successors(Current);
      State[ID] |= VISITED | ON_PATH;
      *PathEnd++ = {Other, ID};

      while (!Next || !IsNew(Next)) {
        auto& Last = PathEnd[-1];
        Next = static_cast<Block>(std::exchange(Last.Other, nullptr));
        if (!Next) {
          State[Last.ID] &= ~ON_PATH;
          if (--PathEnd == PathBegin) {
            return;
          }
        }
      }
      Current = Next;
    }
  }

  [[nodiscard]]
  bool IsLoopHeader(uint32_t ID) const {
    return States[ID] & LOOP_HEADER;
  }

private:
  static constexpr uint8_t VISITED = 1U << 0;
  // The walk is in this block or in one that it leads to.
  static constexpr uint8_t ON_PATH = 1U << 1;
  static constexpr uint8_t LOOP_HEADER = 1U << 2;

  struct PathEntry {
    // The successor that the walk hasn't looked at yet.
    const void* Other;
    uint32_t ID;
  };

  fextl::vector<uint8_t> States;
  // No block is in it twice.
  fextl::vector<PathEntry> Path;
};

} // namespace FEXCore::CPU
