// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <array>

namespace {
using namespace FEXCore::IR;

struct SuspendGraph {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit {Alloc, false};
  FEXCore::CPU::MultiblockSuspendAnalysis Result;
  fextl::vector<uint32_t> Order;
  Ref Last {};

  SuspendGraph() {
    Emit.ReownOrClaimBuffer();
    Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
  }

  ~SuspendGraph() {
    Emit.DelayedDisownBuffer();
  }

  Ref Block(uint32_t Offset, bool Entry = false) {
    auto Node = Emit.CreateCodeNode(Entry, Offset);
    if (Last) {
      Emit.LinkCodeBlocks(Last, Node);
    } else {
      Emit.ViewIR().GetHeader()->Blocks = Emit.WrapNode(Node);
    }
    Last = Node;
    return Node;
  }

  void Analyze() {
    auto IR = Emit.ViewIR();
    FEXCore::CPU::AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, [](uint64_t) { return false; }, Order, Result);
  }
};
} // namespace

TEST_CASE("SuspendAnalysis - a later path through a call still protects an unbounded loop") {
  SuspendGraph G;
  auto& E = G.Emit;
  auto Header = G.Block(0, true);
  auto Call = G.Block(16);
  auto Join = G.Block(32, true);
  auto Latch = G.Block(48);
  auto Exit = G.Block(64);

  // The shorter path reaches Join and Latch first, before the path through Call.
  E.SetCurrentCodeBlock(Header);
  E._CondJump(E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit), Join, Call);
  E.SetCurrentCodeBlock(Call);
  E._ExitFunction(OpSize::i64Bit, E._InlineConstant(0x20000), BranchHint::Call, E._InlineEntrypointOffset(OpSize::i64Bit, 32), Join);
  E.SetCurrentCodeBlock(Join);
  E._Jump(Latch);
  E.SetCurrentCodeBlock(Latch);
  SECTION("Unconditional back-edge") {
    E._Jump(Header);
  }
  SECTION("An even counter incremented by two cannot reach three, including across wraparound") {
    auto Value = E._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
    auto Next = E._Add(OpSize::i32Bit, Value, E._InlineConstant(2));
    Ref Store = E._StoreRegister(Next, OpSize::i32Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    E._CondJump(Next, E._InlineConstant(3), Header, Exit, CondClass::NEQ, OpSize::i32Bit);
  }
  E.SetCurrentCodeBlock(Exit);
  E._ExitFunction(OpSize::i64Bit, E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit), BranchHint::Return, E.Invalid(), E.Invalid());

  G.Analyze();
  CHECK_FALSE(G.Result.IsPureLeafRetDAG);
  CHECK(G.Result.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {1, 0, 0, 0, 0});
  CHECK(G.Result.IsCallReturnBlock == fextl::vector<uint8_t> {0, 0, 1, 0, 0});
}

TEST_CASE("SuspendAnalysis - only edges internal to a call component mark switch targets") {
  SuspendGraph G;
  auto& E = G.Emit;
  auto Exit = G.Block(0, true);
  auto Header = G.Block(16, true);
  auto Body = G.Block(32);
  auto Latch = G.Block(48);
  auto OtherEntry = G.Block(64, true);

  // Numeric IDs need not be in IR order. The backward edge from OtherEntry
  // to Body must still be identified, even though its source ID is lower.
  auto View = E.ViewIR();
  Body->Op(View.GetData())->CW<IROp_CodeBlock>()->ID = 4;
  OtherEntry->Op(View.GetData())->CW<IROp_CodeBlock>()->ID = 2;
  E.SetCurrentCodeBlock(Exit);
  E._ExitFunction(OpSize::i64Bit, E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BranchHint::Return, E.Invalid(), E.Invalid());
  E.SetCurrentCodeBlock(Header);
  E._Jump(Body);
  E.SetCurrentCodeBlock(Body);
  E.MarkCurrentBlockHasInlinedCall();
  E._Jump(Latch);
  E.SetCurrentCodeBlock(Latch);
  std::array Targets {E.WrapNode(Header), E.WrapNode(Header), E.WrapNode(Latch)};
  const auto Table = E.AllocateSwitchJumpTable(Targets);
  E._SwitchJump(OpSize::i64Bit, E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Exit, Table, Targets.size());
  E.SetCurrentCodeBlock(OtherEntry);
  E._Jump(Body);

  G.Analyze();
  CHECK_FALSE(G.Result.IsPureLeafRetDAG);
  CHECK(G.Order == fextl::vector<uint32_t> {0, 1, 4, 3, 2});
  CHECK(G.Result.IsBackEdgeTarget == fextl::vector<uint8_t> {1, 1, 0, 1, 1});
  CHECK(G.Result.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, 1, 0, 1, 0});
}

TEST_CASE("SuspendAnalysis - two backward CALL returns can share a path to different callers") {
  SuspendGraph G;
  auto& E = G.Emit;
  auto A = G.Block(16, true);
  auto B = G.Block(32, true);
  auto Shared = G.Block(48);
  auto CallA = G.Block(64);
  auto CallB = G.Block(80);
  E.SetCurrentCodeBlock(A);
  E._Jump(Shared);
  E.SetCurrentCodeBlock(B);
  E._Jump(Shared);
  E.SetCurrentCodeBlock(Shared);
  E._CondJump(E._LoadRegister(0, RegClass::GPR, OpSize::i32Bit), CallA, CallB);
  E.SetCurrentCodeBlock(CallA);
  E._ExitFunction(OpSize::i64Bit, E._InlineConstant(0x20000), BranchHint::Call, E._InlineEntrypointOffset(OpSize::i64Bit, 16), A);
  E.SetCurrentCodeBlock(CallB);
  E._ExitFunction(OpSize::i64Bit, E._InlineConstant(0x30000), BranchHint::Call, E._InlineEntrypointOffset(OpSize::i64Bit, 32), B);

  G.Analyze();
  CHECK(G.Result.IsBackEdgeTarget == fextl::vector<uint8_t> {0, 0, 0, 0, 0});
  CHECK(G.Result.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {1, 1, 0, 0, 0});
}
