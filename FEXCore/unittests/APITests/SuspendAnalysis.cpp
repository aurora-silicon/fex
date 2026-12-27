// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/IR/IREmitter.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <cstdint>

namespace {
using namespace FEXCore::IR;
using FEXCore::CPU::AnalyzeMultiblockSuspend;
using FEXCore::CPU::MultiblockSuspendAnalysis;

struct BlockSpec {
  bool EntryPoint {};
  uint64_t GuestEntryOffset {};
};

fextl::vector<Ref> CreateBlocks(IREmitter& Emit, uint64_t Entry, const fextl::vector<BlockSpec>& Specs) {
  Emit.ReownOrClaimBuffer();
  auto Header = Emit._IRHeader(Emit.Invalid(), Entry, 0, static_cast<uint32_t>(Specs.size()) * 2, 0, 0);
  fextl::vector<Ref> Blocks;
  Blocks.reserve(Specs.size());
  Ref Prev {};
  for (uint32_t i = 0; i < Specs.size(); ++i) {
    auto B = Emit.CreateCodeNode(Specs[i].EntryPoint, Specs[i].GuestEntryOffset);
    B.first->ID = i;
    if (Prev) {
      Emit.LinkCodeBlocks(Prev, B);
    }
    Prev = B;
    Blocks.push_back(B);
  }
  if (!Blocks.empty()) {
    Header.first->Blocks = Emit.WrapNode(Blocks[0]);
  }
  return Blocks;
}

void EmitIndirectReturn(IREmitter& Emit) {
  auto RetTarget = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Emit._ExitFunction(OpSize::i64Bit, RetTarget, BranchHint::Return, Emit.Invalid(), Emit.Invalid());
}

void EmitCall(IREmitter& Emit, uint64_t CallTargetAddr, uint64_t RetOffset, Ref CallReturnBlock) {
  auto Target = Emit._InlineConstant(CallTargetAddr);
  auto RetAddr = Emit._InlineEntrypointOffset(OpSize::i64Bit, RetOffset);
  Emit._ExitFunction(OpSize::i64Bit, Target, BranchHint::Call, RetAddr, CallReturnBlock);
}

void EmitCondJump(IREmitter& Emit, Ref TrueBlock, Ref FalseBlock) {
  auto Cond = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  auto Zero = Emit._InlineConstant(0);
  Emit._CondJump(Cond, Zero, TrueBlock, FalseBlock, CondClass::NEQ, OpSize::i64Bit);
}
} // namespace

TEST_CASE("SuspendAnalysis - single-block leaf-RET DAG and guard flags") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}});
  Emit.SetCurrentCodeBlock(Blocks[0]);
  EmitIndirectReturn(Emit);

  auto IR = Emit.ViewIR();
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto NoNative = [](uint64_t) { return false; };

  AnalyzeMultiblockSuspend(&IR, 0x10000, /*SingleInst=*/false, /*CheckTF=*/false, /*BlockDebugging=*/false, NoNative, BlockOrder, Out);
  CHECK(Out.IsPureLeafRetDAG);
  CHECK(BlockOrder == fextl::vector<uint32_t> {0});
  CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {0});
  CHECK(Out.IsCallReturnBlock == fextl::vector<uint8_t> {0});
  CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0});

  // SingleInst, CheckTF, and BlockDebugging each disable IsPureLeafRetDAG.
  AnalyzeMultiblockSuspend(&IR, 0x10000, true, false, false, NoNative, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);
  AnalyzeMultiblockSuspend(&IR, 0x10000, false, true, false, NoNative, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);
  AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, true, NoNative, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);

  Emit.DelayedDisownBuffer();

  // Single-block constant-folded direct RET is NOT a leaf-RET DAG.
  auto DirectBlocks = CreateBlocks(Emit, 0x10000, {{true, 0}});
  Emit.SetCurrentCodeBlock(DirectBlocks[0]);
  Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x20000), BranchHint::Return, Emit.Invalid(), Emit.Invalid());
  auto DirectIR = Emit.ViewIR();
  AnalyzeMultiblockSuspend(&DirectIR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);
  Emit.DelayedDisownBuffer();
}

TEST_CASE("SuspendAnalysis - single-block self-loops and CALL loop") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto NoNative = [](uint64_t) { return false; };

  // 1-block unconditional self-loop (OP_JUMP -> self, no CALL).
  {
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[0]);
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(BlockOrder == fextl::vector<uint32_t> {0});
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {1});
    CHECK(Out.IsCallReturnBlock == fextl::vector<uint8_t> {0});
    CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0});
    Emit.DelayedDisownBuffer();
  }

  // 1-block conditional self-loop (OP_CONDJUMP -> self, self).
  {
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitCondJump(Emit, Blocks[0], Blocks[0]);
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {1});
    CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0});
    Emit.DelayedDisownBuffer();
  }

  // 1-block CALL with self CallReturnBlock (CheckBackEdge=false, so IsBackEdgeTarget=0, IsCallReturnBlock=1).
  {
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0x10}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitCall(Emit, 0x20000, 0x10, Blocks[0]);
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {0});
    CHECK(Out.IsCallReturnBlock == fextl::vector<uint8_t> {1});
    CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0});
    Emit.DelayedDisownBuffer();
  }

  // Minimal 2-block CALL loop: B0 calls returning to B1, B1 jumps back to B0.
  {
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}, {true, 0x10}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitCall(Emit, 0x20000, 0x10, Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    Emit._Jump(Blocks[0]);
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {1, 0});
    CHECK(Out.IsCallReturnBlock == fextl::vector<uint8_t> {0, 1});
    CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {1, 0});
    Emit.DelayedDisownBuffer();
  }
}

TEST_CASE("SuspendAnalysis - multi-block diamond leaf-RET DAG with native EC exit") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}});

  // B0 -> B1 / B2; B1 -> B3 (indirect RET); B2 -> direct exit to 0x50000 (native EC only if pred says true).
  Emit.SetCurrentCodeBlock(Blocks[0]);
  EmitCondJump(Emit, Blocks[1], Blocks[2]);
  Emit.SetCurrentCodeBlock(Blocks[1]);
  Emit._Jump(Blocks[3]);
  Emit.SetCurrentCodeBlock(Blocks[2]);
  Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x50000), BranchHint::None, Emit.Invalid(), Emit.Invalid());
  Emit.SetCurrentCodeBlock(Blocks[3]);
  EmitIndirectReturn(Emit);

  auto IR = Emit.ViewIR();
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;

  AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, [](uint64_t RIP) { return RIP == 0x50000; }, BlockOrder, Out);
  CHECK(Out.IsPureLeafRetDAG);

  AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, [](uint64_t) { return false; }, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);

  Emit.DelayedDisownBuffer();
}

TEST_CASE("SuspendAnalysis - nested call loops, non-call loop isolation, and scratch reuse") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);

  // Graph with 3 loops across 8 blocks:
  //   Loop 1 (non-call loop): B0 -> B1 -> back to B0 or forward to B2.
  //   Loop 2 (outer call loop): B2 -> B3 (CALL returning to B4) -> B5 (inner call loop) -> back to B2 or exit B7.
  //   Loop 3 (inner call loop): B4 -> B5 (CALL returning to B6) -> back to B4 or forward to B2/B7.
  auto Blocks = CreateBlocks(Emit, 0x10000,
                             {
                               {true, 0x00},  // B0: non-call loop header
                               {false, 0x10}, // B1: non-call loop latch -> B0 / B2
                               {false, 0x20}, // B2: outer call-loop header
                               {false, 0x30}, // B3: CALL -> return B4
                               {true, 0x40},  // B4: inner call-loop header (also CallReturnBlock)
                               {false, 0x50}, // B5: CALL -> return B6
                               {true, 0x60},  // B6: inner latch -> B4 / B2 (2 back-edges!)
                               {false, 0x70}, // B7: unreachable/exit
                             });

  Emit.SetCurrentCodeBlock(Blocks[0]);
  Emit._Jump(Blocks[1]);
  Emit.SetCurrentCodeBlock(Blocks[1]);
  EmitCondJump(Emit, Blocks[0], Blocks[2]);
  Emit.SetCurrentCodeBlock(Blocks[2]);
  Emit._Jump(Blocks[3]);
  Emit.SetCurrentCodeBlock(Blocks[3]);
  EmitCall(Emit, 0x30000, 0x40, Blocks[4]);
  Emit.SetCurrentCodeBlock(Blocks[4]);
  Emit._Jump(Blocks[5]);
  Emit.SetCurrentCodeBlock(Blocks[5]);
  EmitCall(Emit, 0x30040, 0x60, Blocks[6]);
  Emit.SetCurrentCodeBlock(Blocks[6]);
  EmitCondJump(Emit, Blocks[4], Blocks[2]);
  Emit.SetCurrentCodeBlock(Blocks[7]);
  EmitIndirectReturn(Emit);

  auto IR = Emit.ViewIR();
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto NoNative = [](uint64_t) { return false; };

  // First reuse the same IDs for a non-call loop with an outgoing edge
  // to a CALL. The CALL cannot reach the loop, so it must not mark B0.
  {
    IREmitter PrimeEmit(Alloc, false);
    auto PrimeBlocks = CreateBlocks(PrimeEmit, 0x10000,
                                    {
                                      {true, 0x00},
                                      {false, 0x10},
                                      {false, 0x20},
                                      {false, 0x30},
                                      {false, 0x40},
                                      {false, 0x50},
                                      {false, 0x60},
                                      {false, 0x70},
                                    });
    for (uint32_t i = 0; i < 6; ++i) {
      PrimeEmit.SetCurrentCodeBlock(PrimeBlocks[i]);
      PrimeEmit._Jump(PrimeBlocks[i + 1]);
    }
    PrimeEmit.SetCurrentCodeBlock(PrimeBlocks[6]);
    EmitCondJump(PrimeEmit, PrimeBlocks[0], PrimeBlocks[7]);
    PrimeEmit.SetCurrentCodeBlock(PrimeBlocks[7]);
    EmitCall(PrimeEmit, 0x30080, 0x80, PrimeEmit.Invalid());

    auto PrimeIR = PrimeEmit.ViewIR();
    AnalyzeMultiblockSuspend(&PrimeIR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, 0, 0, 0, 0, 0, 0, 0});
    PrimeEmit.DelayedDisownBuffer();
  }

  AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);
  // Back-edge targets: B0 (non-call), B2 (outer call loop), B4 (inner call loop).
  CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {1, 0, 1, 0, 1, 0, 0, 0});
  CHECK(Out.IsCallReturnBlock == fextl::vector<uint8_t> {0, 0, 0, 0, 1, 0, 1, 0});
  // Only B2 and B4 lie on cycles containing a CALL; B0 must remain 0!
  CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, 0, 1, 0, 1, 0, 0, 0});

  Emit.DelayedDisownBuffer();

  // Reverse the connection between the loop and the CALL across compiles.
  // Neither direction puts the CALL in the loop's component.
  {
    MultiblockSuspendAnalysis FwdOut;

    IREmitter PrimeFwd(Alloc, false);
    auto PBlocks = CreateBlocks(PrimeFwd, 0x10000, {{true, 0x00}, {false, 0x10}, {false, 0x20}, {false, 0x30}});
    PrimeFwd.SetCurrentCodeBlock(PBlocks[0]);
    PrimeFwd._Jump(PBlocks[1]);
    PrimeFwd.SetCurrentCodeBlock(PBlocks[1]);
    PrimeFwd._Jump(PBlocks[2]);
    PrimeFwd.SetCurrentCodeBlock(PBlocks[2]);
    EmitCondJump(PrimeFwd, PBlocks[1], PBlocks[3]);
    PrimeFwd.SetCurrentCodeBlock(PBlocks[3]);
    EmitCall(PrimeFwd, 0x30100, 0x40, PrimeFwd.Invalid());
    auto PrimeFwdIR = PrimeFwd.ViewIR();
    AnalyzeMultiblockSuspend(&PrimeFwdIR, 0x10000, false, false, false, NoNative, BlockOrder, FwdOut);
    CHECK(FwdOut.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, 0, 0, 0});
    PrimeFwd.DelayedDisownBuffer();

    IREmitter RollFwd(Alloc, false);
    auto RBlocks = CreateBlocks(RollFwd, 0x10000,
                                {{true, 0x00}, {true, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}});
    RollFwd.SetCurrentCodeBlock(RBlocks[0]);
    RollFwd._Jump(RBlocks[3]);
    RollFwd.SetCurrentCodeBlock(RBlocks[1]);
    RollFwd._Jump(RBlocks[2]);
    RollFwd.SetCurrentCodeBlock(RBlocks[2]);
    EmitCondJump(RollFwd, RBlocks[1], RBlocks[4]);
    RollFwd.SetCurrentCodeBlock(RBlocks[3]);
    EmitCall(RollFwd, 0x30200, 0x10, RBlocks[1]);
    RollFwd.SetCurrentCodeBlock(RBlocks[4]);
    EmitIndirectReturn(RollFwd);
    auto RollFwdIR = RollFwd.ViewIR();

    AnalyzeMultiblockSuspend(&RollFwdIR, 0x10000, false, false, false, NoNative, BlockOrder, FwdOut);
    CHECK(FwdOut.IsBackEdgeTarget == fextl::vector<uint8_t> {0, 1, 0, 0, 0});
    CHECK(FwdOut.IsCallReturnBlock == fextl::vector<uint8_t> {0, 1, 0, 0, 0});
    CHECK(FwdOut.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, 0, 0, 0, 0});
    RollFwd.DelayedDisownBuffer();
  }
}

TEST_CASE("SuspendAnalysis - missing GuestEntryOffset fallback clears IsCallReturnBlock") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);

  // B0 (EntryPoint=true, Offset=0) -> B1 (EntryPoint=false, Offset=0: NO guest offset!) -> B2 (CALL -> B3) -> back to B1.
  auto Blocks = CreateBlocks(Emit, 0x10000,
                             {
                               {true, 0x00},  // B0
                               {false, 0x00}, // B1: synthetic block with EntryPoint=false && GuestEntryOffset==0
                               {false, 0x20}, // B2: CALL -> return B3
                               {true, 0x30},  // B3: CallReturnBlock, jumps back to B1
                             });

  Emit.SetCurrentCodeBlock(Blocks[0]);
  Emit._Jump(Blocks[1]);
  Emit.SetCurrentCodeBlock(Blocks[1]);
  Emit._Jump(Blocks[2]);
  Emit.SetCurrentCodeBlock(Blocks[2]);
  EmitCall(Emit, 0x40000, 0x30, Blocks[3]);
  Emit.SetCurrentCodeBlock(Blocks[3]);
  Emit._Jump(Blocks[1]);

  auto IR = Emit.ViewIR();
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto NoNative = [](uint64_t) { return false; };

  AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
  CHECK_FALSE(Out.IsPureLeafRetDAG);
  CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {0, 1, 0, 0});
  // Fallback must clear all IsCallReturnBlock entries and leave IsCallLoopBackEdgeTarget clear.
  CHECK(Out.IsCallReturnBlock == fextl::vector<uint8_t> {0, 0, 0, 0});
  CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0, 0, 0, 0});

  Emit.DelayedDisownBuffer();
}

TEST_CASE("SuspendAnalysis - persistent scratch reuse across alternating large and small CFGs") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto NoNative = [](uint64_t) { return false; };

  auto RunCallLoopGraph = [&](uint32_t NumBlocks) {
    IREmitter Emit(Alloc, false);
    fextl::vector<BlockSpec> Specs;
    Specs.reserve(NumBlocks);
    for (uint32_t i = 0; i < NumBlocks; ++i) {
      Specs.push_back({i == 0 || (i % 4 == 2), i * 16});
    }
    auto Blocks = CreateBlocks(Emit, 0x10000, Specs);
    for (uint32_t i = 0; i < NumBlocks; ++i) {
      Emit.SetCurrentCodeBlock(Blocks[i]);
      if (i + 1 == NumBlocks) {
        EmitIndirectReturn(Emit);
      } else if (i % 4 == 1) {
        EmitCall(Emit, 0x20000 + i * 16, (i + 1) * 16, Blocks[i + 1]);
      } else if (i % 4 == 3) {
        EmitCondJump(Emit, Blocks[i - 3], Blocks[i + 1]);
      } else {
        Emit._Jump(Blocks[i + 1]);
      }
    }
    auto IR = Emit.ViewIR();
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);

    REQUIRE(Out.IsBackEdgeTarget.size() == NumBlocks);
    REQUIRE(Out.IsCallReturnBlock.size() == NumBlocks);
    REQUIRE(Out.IsCallLoopBackEdgeTarget.size() == NumBlocks);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    for (uint32_t i = 0; i < NumBlocks; ++i) {
      const bool IsLoopHeader = (i % 4 == 0) && (i + 3 < NumBlocks - 1);
      CHECK(Out.IsBackEdgeTarget[i] == (IsLoopHeader ? 1 : 0));
      CHECK(Out.IsCallLoopBackEdgeTarget[i] == (IsLoopHeader ? 1 : 0));
      const bool IsCallRet = (i % 4 == 2) && (i < NumBlocks);
      CHECK(Out.IsCallReturnBlock[i] == (IsCallRet ? 1 : 0));
    }
    Emit.DelayedDisownBuffer();
  };

  auto RunSingleLeaf = [&]() {
    IREmitter Emit(Alloc, false);
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitIndirectReturn(Emit);
    auto IR = Emit.ViewIR();
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {0});
    CHECK(Out.IsCallLoopBackEdgeTarget == fextl::vector<uint8_t> {0});
    Emit.DelayedDisownBuffer();
  };

  // Alternate 64 -> 1 -> 16 -> 1 -> 64 to verify zero stale state across persistent scratch reuse.
  RunCallLoopGraph(64);
  RunSingleLeaf();
  RunCallLoopGraph(16);
  RunSingleLeaf();
  RunCallLoopGraph(64);
}

TEST_CASE("SuspendAnalysis - single-block and multi-block native ARM64EC exit DAGs elide duplicate SuspendDoorbell") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto IsEC = [](uint64_t RIP) {
    return RIP == 0x50000 || RIP == 0x50010;
  };
  auto NoEC = [](uint64_t) {
    return false;
  };

  // 1. Single-block direct tail-JMP to native EC (e.g. elided .hexpthk FFS without multiblock jump block).
  {
    IREmitter Emit(Alloc, false);
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0x40000), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, IsEC, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);

    // Non-native direct exit must NOT elide SuspendDoorbell.
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);

    // SingleInst / CheckTF / BlockDebugging still force SuspendDoorbell.
    AnalyzeMultiblockSuspend(&IR, 0x10000, true, false, false, IsEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, true, false, IsEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, true, IsEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    Emit.DelayedDisownBuffer();
  }

  // 2. Two-block multiblock JUMPOp shape (B0 -> OP_JUMP B1 -> OP_EXITFUNCTION native EC, as emitted by JUMPOp).
  {
    IREmitter Emit(Alloc, false);
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}, {false, 0x0E}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x50000), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, IsEC, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    Emit.DelayedDisownBuffer();
  }

  // 3. Multi-block diamond where EVERY exit is a native ARM64EC tail exit (no indirect RET needed).
  {
    IREmitter Emit(Alloc, false);
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitCondJump(Emit, Blocks[1], Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x50000), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x50010), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, IsEC, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);

    // If either branch targets non-EC code, must stay false.
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, [](uint64_t RIP) { return RIP == 0x50000; }, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    Emit.DelayedDisownBuffer();
  }

  // 4. Loop with a native EC exit MUST NOT elide SuspendDoorbell (HasAnyBackEdge == true).
  {
    IREmitter Emit(Alloc, false);
    auto Blocks = CreateBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitCondJump(Emit, Blocks[0], Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x50000), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto IR = Emit.ViewIR();

    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, IsEC, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(Out.IsBackEdgeTarget == fextl::vector<uint8_t> {1, 0});
    Emit.DelayedDisownBuffer();
  }
}
