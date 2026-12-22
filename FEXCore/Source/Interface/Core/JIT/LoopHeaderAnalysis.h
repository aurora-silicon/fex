// SPDX-License-Identifier: MIT
#pragma once

#include <FEXCore/fextl/vector.h>

#include <cstdint>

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
 * The storage is reused between compiles.
 */
class LoopHeaderAnalysis final {
public:
  void Reset(uint32_t BlockCount) {
    Blocks.assign(BlockCount, Block {});
    HasBackwardEdge = false;
  }

  void AddEdge(uint32_t From, uint32_t To) {
    auto& Source = Blocks[From];
    Source.Successors[Source.NumSuccessors++] = To;
    HasBackwardEdge |= To <= From;
  }

  void SetAlwaysChecked(uint32_t ID, bool AlwaysChecked) {
    Blocks[ID].AlwaysChecked = AlwaysChecked;
  }

  [[nodiscard]]
  bool IsAlwaysChecked(uint32_t ID) const {
    return Blocks[ID].AlwaysChecked;
  }

  // Needs a call for each block that can be entered from outside, after all edges are known.
  // Start with the one that is entered first, otherwise a loop may be entered in its middle and the check ends up there.
  void Walk(uint32_t Start) {
    // Every cycle has an edge to a block with the same or a lower ID. Without one there is nothing to find.
    if (!HasBackwardEdge || Blocks[Start].State != WalkState::New) {
      return;
    }

    Path.clear();
    Path.push_back(Start);
    Blocks[Start].State = WalkState::OnPath;

    while (!Path.empty()) {
      auto& Current = Blocks[Path.back()];
      if (Current.NextSuccessor == Current.NumSuccessors) {
        Current.State = WalkState::Done;
        Path.pop_back();
        continue;
      }

      const uint32_t NextID = Current.Successors[Current.NextSuccessor++];
      auto& Next = Blocks[NextID];
      if (Next.AlwaysChecked) {
        continue;
      }

      if (Next.State == WalkState::OnPath) {
        Next.LoopHeader = true;
      } else if (Next.State == WalkState::New) {
        Next.State = WalkState::OnPath;
        Path.push_back(NextID);
      }
    }
  }

  [[nodiscard]]
  bool IsLoopHeader(uint32_t ID) const {
    return Blocks[ID].LoopHeader;
  }

private:
  enum class WalkState : uint8_t {
    New,
    OnPath,
    Done,
  };

  struct Block {
    uint32_t Successors[2] {};
    uint8_t NumSuccessors {};
    uint8_t NextSuccessor {};
    WalkState State {WalkState::New};
    bool AlwaysChecked {};
    bool LoopHeader {};
  };

  fextl::vector<Block> Blocks;
  fextl::vector<uint32_t> Path;
  bool HasBackwardEdge {};
};

} // namespace FEXCore::CPU
