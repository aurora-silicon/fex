// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>

#include <cstdint>
#include <limits>
#include <vector>

namespace FEXCore::IR {
void SetRegisterAllocationPassGenerationForTest(RegisterAllocationPass* Pass, uint32_t SpillSlotsGenVal);
}

namespace {
using namespace FEXCore::IR;

constexpr uint32_t TestGPRFixed = 18; // 16 GPRs + PF + AF
constexpr uint32_t TestFPRFixed = 16;

void ConfigureRA(RegisterAllocationPass* Pass, uint32_t NumGPR, uint32_t NumFPR, uint32_t PairRegs = 4) {
  Pass->AddRegisters(RegClass::GPR, NumGPR);
  Pass->AddRegisters(RegClass::GPRFixed, TestGPRFixed);
  Pass->AddRegisters(RegClass::FPR, NumFPR);
  Pass->AddRegisters(RegClass::FPRFixed, TestFPRFixed);
  Pass->SetNumPairRegs(PairRegs);
}

struct ArgSnapshot {
  bool IsImmediate {};
  bool IsInvalid {};
  bool HasKill {};
  uint32_t Immediate {};
  IROps NonImmOp {OP_DUMMY};
  uint64_t InlineConst {};

  bool operator==(const ArgSnapshot&) const = default;
};

struct OpSnapshot {
  IROps Op {OP_DUMMY};
  OpSize Size {OpSize::iInvalid};
  OpSize ElementSize {OpSize::iInvalid};
  uint8_t Reg {};
  uint32_t SpillOrFillSlot {};
  std::vector<ArgSnapshot> Args;

  bool operator==(const OpSnapshot&) const = default;
};

struct BlockSnapshot {
  uint32_t BlockID {};
  std::vector<OpSnapshot> Ops;

  bool operator==(const BlockSnapshot&) const = default;
};

struct IRSnapshot {
  bool PostRA {};
  uint32_t SpillSlots {};
  uint32_t SpillOpCount {};
  uint32_t FillOpCount {};
  std::vector<BlockSnapshot> Blocks;

  bool operator==(const IRSnapshot&) const = default;
};

IRSnapshot CaptureSnapshot(const IRListView& IR) {
  IRSnapshot Out {};
  const auto* Header = IR.GetHeader();
  Out.PostRA = Header->PostRA;
  Out.SpillSlots = Header->SpillSlots;

  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    BlockSnapshot BS {};
    BS.BlockID = BlockHeader->C<IROp_CodeBlock>()->ID;
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      OpSnapshot OS {};
      OS.Op = IROp->Op;
      OS.Size = IROp->Size;
      OS.ElementSize = IROp->ElementSize;
      OS.Reg = CodeNode->Reg;
      if (IROp->Op == OP_SPILLREGISTER) {
        OS.SpillOrFillSlot = IROp->C<IROp_SpillRegister>()->Slot;
        ++Out.SpillOpCount;
      } else if (IROp->Op == OP_FILLREGISTER) {
        OS.SpillOrFillSlot = IROp->C<IROp_FillRegister>()->Slot;
        ++Out.FillOpCount;
      }

      const int NumArgs = GetRAArgs(IROp->Op);
      OS.Args.reserve(static_cast<size_t>(NumArgs));
      for (int s = 0; s < NumArgs; ++s) {
        const auto Arg = IROp->Args[s];
        ArgSnapshot AS {};
        AS.IsImmediate = Arg.IsImmediate();
        AS.IsInvalid = Arg.IsInvalid();
        AS.HasKill = Arg.HasKill();
        if (Arg.IsImmediate()) {
          AS.Immediate = Arg.GetImmediate();
        } else if (!Arg.IsInvalid()) {
          const auto* ArgOp = IR.GetOp<IROp_Header>(Arg);
          AS.NonImmOp = ArgOp->Op;
          if (ArgOp->Op == OP_INLINECONSTANT) {
            AS.InlineConst = ArgOp->C<IROp_InlineConstant>()->Constant;
          }
        }
        OS.Args.push_back(AS);
      }
      BS.Ops.push_back(std::move(OS));
    }
    Out.Blocks.push_back(std::move(BS));
  }
  return Out;
}

template<typename BuildFn>
IRSnapshot RunAndCompareFresh(RegisterAllocationPass* ReusedPass, uint32_t NumGPR, uint32_t NumFPR, uint32_t PairRegs, BuildFn&& Build) {
  FEXCore::Utils::PooledAllocatorMalloc ReusedAlloc;
  IREmitter ReusedEmit(ReusedAlloc, false);
  Build(ReusedEmit);
  ReusedPass->Run(&ReusedEmit);
  auto ReusedSnap = CaptureSnapshot(ReusedEmit.ViewIR());

  FEXCore::Utils::PooledAllocatorMalloc FreshAlloc;
  IREmitter FreshEmit(FreshAlloc, false);
  Build(FreshEmit);
  auto FreshPassOwner = CreateRegisterAllocationPass(nullptr);
  auto* FreshPass = static_cast<RegisterAllocationPass*>(FreshPassOwner.get());
  ConfigureRA(FreshPass, NumGPR, NumFPR, PairRegs);
  FreshPass->Run(&FreshEmit);
  auto FreshSnap = CaptureSnapshot(FreshEmit.ViewIR());

  CHECK(ReusedSnap.PostRA);
  CHECK(ReusedSnap == FreshSnap);
  return ReusedSnap;
}

void BuildHighPressureSpillMultiBlock(IREmitter& IREmit, uint32_t NumBlocks, uint32_t LiveGPRs, uint32_t LiveFPRs,
                                      OpSize GPRSize = OpSize::i64Bit) {
  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, NumBlocks, 0, 0);
  std::vector<OrderedNode*> Blocks;
  Blocks.reserve(NumBlocks);
  for (uint32_t b = 0; b < NumBlocks; ++b) {
    Blocks.push_back(IREmit.CreateCodeNode(b == 0, b * 64));
  }
  Header.first->Blocks = IREmit.WrapNode(Blocks[0]);
  for (uint32_t b = 0; b + 1 < NumBlocks; ++b) {
    IREmit.LinkCodeBlocks(Blocks[b], Blocks[b + 1]);
  }

  for (uint32_t b = 0; b < NumBlocks; ++b) {
    IREmit.SetCurrentCodeBlock(Blocks[b]);
    Ref Base = IREmit._LoadRegister(0, RegClass::GPR, GPRSize);
    std::vector<Ref> GPRVals;
    GPRVals.reserve(LiveGPRs);
    for (uint32_t i = 0; i < LiveGPRs; ++i) {
      if ((i % 5) == 0) {
        GPRVals.push_back(IREmit._Constant(0x10000ULL + b * 100 + i));
      } else {
        Ref Inc = IREmit._InlineConstant(i + 1);
        GPRVals.push_back(IREmit._Add(GPRSize, Base, Inc));
      }
    }

    // Consume all GPR values in two passes to exercise spills, fills, remat, and spill-slot reuse.
    Ref Acc = GPRVals[0];
    for (uint32_t i = 1; i < LiveGPRs; ++i) {
      Acc = IREmit._Xor(GPRSize, Acc, GPRVals[i]);
    }
    for (uint32_t i = LiveGPRs; i-- > 0;) {
      Acc = IREmit._Add(GPRSize, Acc, GPRVals[i]);
    }
    Ref StGPR = IREmit._StoreRegister(Acc, GPRSize);
    StGPR->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

    if (LiveFPRs > 0) {
      Ref VBase = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref VZero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
      std::vector<Ref> FPRVals;
      FPRVals.reserve(LiveFPRs);
      for (uint32_t i = 0; i < LiveFPRs; ++i) {
        FPRVals.push_back(IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, VBase, VZero));
      }
      Ref VAcc = FPRVals[0];
      for (uint32_t i = 1; i < LiveFPRs; ++i) {
        VAcc = IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, VAcc, FPRVals[i]);
      }
      Ref StFPR = IREmit._StoreRegister(VAcc, OpSize::i128Bit);
      StFPR->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
    }

    if (b + 1 < NumBlocks) {
      IREmit._Jump(Blocks[b + 1]);
    } else {
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    }
  }
}

void BuildSmallSRAAndInlineConstBlock(IREmitter& IREmit) {
  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x20000, 0, 1, 0, 0);
  OrderedNode* Block = IREmit.CreateCodeNode(true, 0);
  Header.first->Blocks = IREmit.WrapNode(Block);
  IREmit.SetCurrentCodeBlock(Block);

  // SRA load + coalescable store + non-coalescable intervening load/store + SRA eviction copy.
  Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref R2 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
  Ref C1 = IREmit._InlineConstant(42);
  Ref Sum = IREmit._Add(OpSize::i64Bit, R0, C1);

  // Intervening load of GPRFixed(2) forces eviction copy of R2 and blocks coalescing.
  Ref R2Reload = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
  Ref Comb = IREmit._Xor(OpSize::i64Bit, Sum, R2);
  Ref Comb2 = IREmit._Add(OpSize::i64Bit, Comb, R2Reload);

  // Coalescable store to GPRFixed(3).
  Ref Res = IREmit._Sub(OpSize::i64Bit, Comb2, IREmit._InlineConstant(9));
  Ref St3 = IREmit._StoreRegister(Res, OpSize::i64Bit);
  St3->Reg = PhysicalRegister(RegClass::GPRFixed, 3).Raw;

  // Coalescable PF/AF handling.
  Ref PF = IREmit._LoadPF(OpSize::i32Bit);
  Ref PFNext = IREmit._Xor(OpSize::i32Bit, PF, IREmit._InlineConstant(1));
  IREmit._StorePF(PFNext, OpSize::i32Bit);

  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());
}

void BuildRematOnlySpillBlock(IREmitter& IREmit, uint32_t ConstCount) {
  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x30000, 0, 1, 0, 0);
  OrderedNode* Block = IREmit.CreateCodeNode(true, 0);
  Header.first->Blocks = IREmit.WrapNode(Block);
  IREmit.SetCurrentCodeBlock(Block);

  std::vector<Ref> Consts;
  Consts.reserve(ConstCount);
  for (uint32_t i = 0; i < ConstCount; ++i) {
    Consts.push_back(IREmit._Constant(0x5000ULL + i));
  }
  Ref Acc = Consts[0];
  for (uint32_t i = 1; i < ConstCount; ++i) {
    Acc = IREmit._Add(OpSize::i64Bit, Acc, Consts[i]);
  }
  for (uint32_t i = 0; i < ConstCount; ++i) {
    Acc = IREmit._Xor(OpSize::i64Bit, Acc, Consts[i]);
  }
  Ref St = IREmit._StoreRegister(Acc, OpSize::i64Bit);
  St->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());
}
} // namespace

TEST_CASE("ConstrainedRAPass - multi-compile reuse matches fresh pass across spills, small blocks, SRA, and inline constants") {
  constexpr uint32_t NumGPR = 6;
  constexpr uint32_t NumFPR = 6;
  constexpr uint32_t PairRegs = 4;

  auto ReusedOwner = CreateRegisterAllocationPass(nullptr);
  auto* ReusedPass = static_cast<RegisterAllocationPass*>(ReusedOwner.get());
  ConfigureRA(ReusedPass, NumGPR, NumFPR, PairRegs);

  // 1. Large high-pressure spilling multi-block compile (forces >= MinSpillSlotsBeforeReuse and slot reuse).
  const auto LargeSpill = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    BuildHighPressureSpillMultiBlock(E, /*NumBlocks=*/3, /*LiveGPRs=*/22, /*LiveFPRs=*/10);
  });
  CHECK(LargeSpill.SpillSlots >= 8U);
  CHECK(LargeSpill.SpillOpCount > LargeSpill.SpillSlots);
  CHECK(LargeSpill.FillOpCount > 0U);

  // 2. Small non-spilling block with SRA coalescing, SRA eviction copies, and InlineConstant args.
  const auto SmallSnap = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    BuildSmallSRAAndInlineConstBlock(E);
  });
  CHECK(SmallSnap.SpillSlots == 0U);
  CHECK(SmallSnap.SpillOpCount == 0U);

  // 3. Rematerialization-only spilling block (CalculateNextUses runs, HasSpillSlots stays false).
  const auto RematSnap = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    BuildRematOnlySpillBlock(E, /*ConstCount=*/12);
  });
  CHECK(RematSnap.SpillSlots == 0U);
  CHECK(RematSnap.SpillOpCount == 0U);

  // 4. Different operand size spilling multi-block compile (i32Bit GPRs + i128Bit FPRs).
  const auto Size32Spill = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    BuildHighPressureSpillMultiBlock(E, /*NumBlocks=*/2, /*LiveGPRs=*/18, /*LiveFPRs=*/8, OpSize::i32Bit);
  });
  CHECK(Size32Spill.SpillSlots > 0U);

  // 5. Return to small block to verify SpillSlotPool / FreeSpillSlots / SpillSlotInUse were cleanly reset.
  const auto FinalSmall = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    BuildSmallSRAAndInlineConstBlock(E);
  });
  CHECK(FinalSmall == SmallSnap);
}

TEST_CASE("ConstrainedRAPass - a reused pass finds every last use") {
  // Use a tight 2-GPR budget so any missed kill flag immediately causes a spurious spill.
  constexpr uint32_t NumGPR = 2;
  constexpr uint32_t NumFPR = 4;
  constexpr uint32_t PairRegs = 2;

  auto ReusedOwner = CreateRegisterAllocationPass(nullptr);
  auto* ReusedPass = static_cast<RegisterAllocationPass*>(ReusedOwner.get());
  ConfigureRA(ReusedPass, NumGPR, NumFPR, PairRegs);

  // Run #1: Uses at the same node IDs as in run #2.
  {
    FEXCore::Utils::PooledAllocatorMalloc PrimeAlloc;
    IREmitter PrimeEmit(PrimeAlloc, false);
    PrimeEmit.ReownOrClaimBuffer();
    auto Header = PrimeEmit._IRHeader(PrimeEmit.Invalid(), 0x40000, 0, 1, 0, 0);
    OrderedNode* Block = PrimeEmit.CreateCodeNode(true, 0);
    Header.first->Blocks = PrimeEmit.WrapNode(Block);
    PrimeEmit.SetCurrentCodeBlock(Block);

    Ref L0 = PrimeEmit._LoadRegister(5, RegClass::GPR, OpSize::i64Bit);
    Ref L1 = PrimeEmit._LoadRegister(6, RegClass::GPR, OpSize::i64Bit);
    Ref L2 = PrimeEmit._LoadRegister(7, RegClass::GPR, OpSize::i64Bit);
    Ref L3 = PrimeEmit._LoadRegister(8, RegClass::GPR, OpSize::i64Bit);
    Ref L4 = PrimeEmit._LoadRegister(9, RegClass::GPR, OpSize::i64Bit);
    Ref L5 = PrimeEmit._LoadRegister(10, RegClass::GPR, OpSize::i64Bit);
    Ref L6 = PrimeEmit._LoadRegister(11, RegClass::GPR, OpSize::i64Bit);
    Ref A0 = PrimeEmit._Add(OpSize::i64Bit, L0, L1);
    Ref A1 = PrimeEmit._Add(OpSize::i64Bit, A0, L2);
    Ref A2 = PrimeEmit._Add(OpSize::i64Bit, A1, L3);
    Ref A3 = PrimeEmit._Add(OpSize::i64Bit, A2, L4);
    Ref A4 = PrimeEmit._Add(OpSize::i64Bit, A3, L5);
    Ref A5 = PrimeEmit._Xor(OpSize::i64Bit, A4, L6);
    Ref St = PrimeEmit._StoreRegister(A5, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 4).Raw;
    PrimeEmit._ExitFunction(OpSize::i64Bit, PrimeEmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None,
                            PrimeEmit.Invalid(), PrimeEmit.Invalid());

    ReusedPass->Run(&PrimeEmit);
    CHECK(PrimeEmit.ViewIR().GetHeader()->PostRA);
  }

  // Run #2:
  // Sequential 2-live-value chain with InlineConstant operands requires Kill flags to free GPRs
  // after each step. Anything left over from run #1 would suppress SetKill and force spurious
  // spills under NumGPR == 2.
  const auto ReusedSnap = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x41000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref IC0 = E._InlineConstant(11);
    Ref IC1 = E._InlineConstant(22);
    Ref IC2 = E._InlineConstant(33);
    Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref T0 = E._Add(OpSize::i64Bit, Base, IC0);
    Ref T1 = E._Add(OpSize::i64Bit, T0, IC1); // Kills T0 (must free its GPR!)
    Ref T2 = E._Add(OpSize::i64Bit, T1, IC2); // Kills T1 (must free its GPR!)
    Ref T3 = E._Xor(OpSize::i64Bit, T2, E._InlineConstant(44));
    Ref St = E._StoreRegister(T3, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
  });
  CHECK(ReusedSnap.SpillSlots == 0U);
  CHECK(ReusedSnap.SpillOpCount == 0U);
}

TEST_CASE("ConstrainedRAPass - missing arguments stay invalid, and a value used twice by an op is freed once") {
  constexpr uint32_t NumGPR = 2;
  constexpr uint32_t NumFPR = 4;
  constexpr uint32_t PairRegs = 2;

  auto PassOwner = CreateRegisterAllocationPass(nullptr);
  auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
  ConfigureRA(Pass, NumGPR, NumFPR, PairRegs);

  const auto Snap = RunAndCompareFresh(Pass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x42000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref Value = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    for (uint32_t i = 0; i < 4; ++i) {
      // The offset isn't there.
      Ref Loaded = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Value, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Value = E._Add(OpSize::i64Bit, Loaded, Loaded);
    }
    Ref St = E._StoreRegister(Value, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
  });
  CHECK(Snap.SpillSlots == 0U);
  CHECK(Snap.SpillOpCount == 0U);

  uint32_t Loads = 0;
  for (const auto& Op : Snap.Blocks.at(0).Ops) {
    if (Op.Op == OP_LOADMEM) {
      ++Loads;
      REQUIRE(Op.Args.size() == 2U);
      CHECK(Op.Args[0].IsImmediate);
      CHECK(Op.Args[1].IsInvalid);
    } else if (Op.Op == OP_ADD) {
      REQUIRE(Op.Args.size() == 2U);
      CHECK(Op.Args[0].IsImmediate);
      CHECK(Op.Args[0] == Op.Args[1]);
    }
  }
  CHECK(Loads == 4U);
}

TEST_CASE("ConstrainedRAPass - self-restoring NextUses and 12-bit SpillSlotsGen rollover") {
  constexpr uint32_t NumGPR = 4;
  constexpr uint32_t NumFPR = 4;
  constexpr uint32_t PairRegs = 2;

  // Part A: Verify self-restoring NextUses leaves zero stale next-use distances across
  // consecutive spilling compiles with completely inverted liveness (high near-use IPs in
  // Run #1 vs dead V[0] with NextUse == 0 in Run #2).
  {
    auto PassOwner = CreateRegisterAllocationPass(nullptr);
    auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
    ConfigureRA(Pass, NumGPR, NumFPR, PairRegs);

    {
      FEXCore::Utils::PooledAllocatorMalloc PrimeAlloc;
      IREmitter E(PrimeAlloc, false);
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x50000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> V;
      for (uint32_t i = 0; i < 8; ++i) {
        V.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1)));
      }
      Ref Acc = V[0];
      for (uint32_t i = 1; i < 8; ++i) {
        Acc = E._Xor(OpSize::i64Bit, Acc, V[i]);
      }
      for (uint32_t i = 0; i < 8; ++i) {
        Acc = E._Add(OpSize::i64Bit, Acc, V[i]);
      }
      Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

      Pass->Run(&E);
      CHECK(E.ViewIR().GetHeader()->SpillSlots >= 4U);
    }

    const auto NextUsesSnap = RunAndCompareFresh(Pass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x51000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> V;
      for (uint32_t i = 0; i < 6; ++i) {
        V.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1)));
      }
      // Deliberately leave V[0] unused (dead, NextUse == 0), while using V[1..5] in reverse order.
      Ref Acc = V[5];
      for (uint32_t i = 4; i >= 1; --i) {
        Acc = E._Add(OpSize::i64Bit, Acc, V[i]);
      }
      Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    });
    CHECK(NextUsesSnap.SpillSlots > 0U);
  }

  // Part B: Isolate 12-bit SpillSlotsGen rollover (0x0FFFu -> 1).
  // Prime gen-1 SpillSlots with dead (never-killed) spilled values so their SpillSlots entries
  // retain Gen == 1 and SlotPlusOne > 0 after Run() finishes (live values clear their slot on
  // Kill). Then roll over SpillSlotsGen so live values at those same SSA IDs collide with the
  // primed gen-1 entries once HasSpillSlots becomes true. Without clearing SpillSlotsGen on
  // rollover, SpillReg would treat them as already spilled and omit OP_SPILLREGISTER.
  {
    auto PassOwner = CreateRegisterAllocationPass(nullptr);
    auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
    ConfigureRA(Pass, NumGPR, NumFPR, PairRegs);

    // Prime gen 1: emit 6 dead defs followed by 6 live defs under NumGPR == 4 so the dead defs
    // are spilled (NextUse == 0) and never cleared by Kill.
    {
      FEXCore::Utils::PooledAllocatorMalloc PrimeAlloc;
      IREmitter E(PrimeAlloc, false);
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x52000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      for (uint32_t i = 0; i < 6; ++i) {
        // Dead defs: never used, so spilled with NextUse == 0 and never killed.
        (void)E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1));
      }
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < 6; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(100 + i)));
      }
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < Live.size(); ++i) {
        Acc = E._Xor(OpSize::i64Bit, Acc, Live[i]);
      }
      Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

      Pass->Run(&E);
      CHECK(E.ViewIR().GetHeader()->SpillSlots >= 6U);
    }

    // Isolate SpillSlotsGen rollover (SpillSlotsGen=0x0FFFu -> wraps to 1).
    SetRegisterAllocationPassGenerationForTest(Pass, 0x0FFFu);

    const auto SpillRolloverSnap = RunAndCompareFresh(Pass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x53000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < 12; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1)));
      }
      // Consume in forward then reverse order so multiple values at the same SSA IDs as the
      // primed dead defs are spilled and later filled after HasSpillSlots becomes true.
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < Live.size(); ++i) {
        Acc = E._Xor(OpSize::i64Bit, Acc, Live[i]);
      }
      for (uint32_t i = Live.size(); i-- > 0;) {
        Acc = E._Add(OpSize::i64Bit, Acc, Live[i]);
      }
      Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    });
    CHECK(SpillRolloverSnap.SpillSlots >= 6U);
    CHECK(SpillRolloverSnap.SpillOpCount >= 6U);
    CHECK(SpillRolloverSnap.FillOpCount >= 6U);
  }
}
