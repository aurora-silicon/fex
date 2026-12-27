// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <fmt/format.h>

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
      } else if (IROp->Op == OP_SPILLREGISTERPAIR) {
        OS.SpillOrFillSlot = IROp->C<IROp_SpillRegisterPair>()->Slot;
        Out.SpillOpCount += 2;
      } else if (IROp->Op == OP_FILLREGISTER) {
        OS.SpillOrFillSlot = IROp->C<IROp_FillRegister>()->Slot;
        ++Out.FillOpCount;
      } else if (IROp->Op == OP_FILLREGISTERPAIR) {
        OS.SpillOrFillSlot = IROp->C<IROp_FillRegisterPair>()->Slot;
        Out.FillOpCount += 2;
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

TEST_CASE("ConstrainedRAPass - inline constants leave the list, and what is on both sides of them merges") {
  constexpr uint32_t NumGPR = 4;
  constexpr uint32_t NumFPR = 4;
  constexpr uint32_t PairRegs = 2;

  auto PassOwner = CreateRegisterAllocationPass(nullptr);
  auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
  ConfigureRA(Pass, NumGPR, NumFPR, PairRegs);

  const auto Snap = RunAndCompareFresh(Pass, NumGPR, NumFPR, PairRegs, [](IREmitter& E) {
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x43000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Offset0 = E._InlineConstant(16);
    Ref Loaded0 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Offset0, OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Offset1 = E._InlineConstant(24);
    Ref Loaded1 = E._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Offset1, OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Sum = E._Add(OpSize::i64Bit, Loaded0, Loaded1);
    Ref Result = E._Add(OpSize::i64Bit, Sum, E._InlineConstant(5));
    Ref St = E._StoreRegister(Result, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
  });

  const auto& Ops = Snap.Blocks.at(0).Ops;
  const auto Count = [&Ops](IROps Op) {
    return std::ranges::count_if(Ops, [Op](const OpSnapshot& Snapshot) { return Snapshot.Op == Op; });
  };
  CHECK(Count(OP_INLINECONSTANT) == 0);
  CHECK(Count(OP_LOADMEM) == 0);
  CHECK(Count(OP_LOADMEMPAIR) == 1);

  // The op that uses one still finds it.
  const auto Add = std::ranges::find_if(Ops, [](const OpSnapshot& Op) { return Op.Op == OP_ADD && !Op.Args.at(1).IsImmediate; });
  REQUIRE(Add != Ops.end());
  CHECK(Add->Args[1].NonImmOp == OP_INLINECONSTANT);
  CHECK(Add->Args[1].InlineConst == 5U);
  CHECK(Add->Reg == PhysicalRegister(RegClass::GPRFixed, 1).Raw);
}

TEST_CASE("ConstrainedRAPass - two loads of vectors merge unless the CPU is slow with pairs") {
  const auto CountOps = [](bool SlowVectorPairLoads, IROps Op) {
    auto PassOwner = CreateRegisterAllocationPass(nullptr, SlowVectorPairLoads);
    auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
    ConfigureRA(Pass, /*NumGPR=*/4, /*NumFPR=*/4, /*PairRegs=*/2);

    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter E(Alloc, false);
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x45000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Loaded0 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(16), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Loaded1 = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, E._InlineConstant(32), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref St = E._StoreRegister(E._VAdd(OpSize::i128Bit, OpSize::i64Bit, Loaded0, Loaded1), OpSize::i128Bit);
    St->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    Pass->Run(&E);
    const auto Snap = CaptureSnapshot(E.ViewIR());
    return std::ranges::count(Snap.Blocks.at(0).Ops, Op, &OpSnapshot::Op);
  };

  CHECK(CountOps(false, OP_LOADMEM) == 0);
  CHECK(CountOps(false, OP_LOADMEMPAIR) == 1);
  // Each load keeps its own guest instruction if it faults.
  CHECK(CountOps(true, OP_LOADMEM) == 2);
  CHECK(CountOps(true, OP_LOADMEMPAIR) == 0);
}

TEST_CASE("ConstrainedRAPass - the op after a compare of two inline constants stays the same") {
  constexpr uint32_t NumGPR = 4;
  constexpr uint32_t NumFPR = 4;
  constexpr uint32_t PairRegs = 2;

  auto PassOwner = CreateRegisterAllocationPass(nullptr);
  auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
  ConfigureRA(Pass, NumGPR, NumFPR, PairRegs);

  // The JIT writes a zero that directly follows with the compare. LoadBetween gets removed.
  const auto OpAfterCompare = [&](bool LoadBetween, bool ConstantBetween) {
    const auto Snap = RunAndCompareFresh(Pass, NumGPR, NumFPR, PairRegs, [&](IREmitter& E) {
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x44000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref Value = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Zero = E._InlineConstant(0);
      E._SubNZCV(OpSize::i64Bit, Zero, Zero);
      if (LoadBetween) {
        Value = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      }
      Ref Five = ConstantBetween ? E._InlineConstant(5) : nullptr;
      Ref Result = E._Constant(0);
      Result = E._Add(OpSize::i64Bit, Result, Value);
      Result = E._Add(OpSize::i64Bit, Result, Five ? Five : E._InlineConstant(6));
      Ref St = E._StoreRegister(Result, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    });

    const auto& Ops = Snap.Blocks.at(0).Ops;
    const auto Compare = std::ranges::find(Ops, OP_SUBNZCV, &OpSnapshot::Op);
    REQUIRE(Compare != Ops.end());
    return (Compare + 1)->Op;
  };

  CHECK(OpAfterCompare(false, false) == OP_CONSTANT);
  CHECK(OpAfterCompare(true, false) == OP_CONSTANT);
  CHECK(OpAfterCompare(false, true) == OP_INLINECONSTANT);
  CHECK(OpAfterCompare(true, true) == OP_INLINECONSTANT);
}

TEST_CASE("ConstrainedRAPass - every register of a register file can be in use") {
  struct Counts {
    uint32_t GPR, GPRFixed, FPR, FPRFixed;
  };

  // 64-bit guest, 32-bit guest, and as many as fit.
  for (const auto& Num : {Counts {7, 18, 14, 16}, Counts {14, 10, 22, 8}, Counts {14, 18, 16, 16}}) {
    CAPTURE(Num.GPR, Num.GPRFixed, Num.FPR, Num.FPRFixed);

    // Holds all statically allocated registers and more values on top.
    const auto Run = [&Num](uint32_t NumGPRValues, uint32_t NumFPRValues) {
      FEXCore::Utils::PooledAllocatorMalloc Alloc;
      IREmitter E(Alloc, false);
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x45000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      std::vector<Ref> GPRs;
      for (uint32_t i = 0; i < Num.GPRFixed - 2; ++i) {
        GPRs.push_back(E._LoadRegister(i, RegClass::GPR, OpSize::i64Bit));
      }
      GPRs.push_back(E._LoadPF(OpSize::i64Bit));
      GPRs.push_back(E._LoadAF(OpSize::i64Bit));
      for (uint32_t i = 0; i < NumGPRValues; ++i) {
        GPRs.push_back(E._Add(OpSize::i64Bit, GPRs[0], GPRs[1]));
      }

      std::vector<Ref> FPRs;
      for (uint32_t i = 0; i < Num.FPRFixed; ++i) {
        FPRs.push_back(E._LoadRegister(i, RegClass::FPR, OpSize::i128Bit));
      }
      for (uint32_t i = 0; i < NumFPRValues; ++i) {
        FPRs.push_back(E._VAdd(OpSize::i128Bit, OpSize::i32Bit, FPRs[0], FPRs[1]));
      }

      Ref GPRResult = GPRs.back();
      for (size_t i = GPRs.size() - 1; i-- > 0;) {
        GPRResult = E._Xor(OpSize::i64Bit, GPRResult, GPRs[i]);
      }
      Ref FPRResult = FPRs.back();
      for (size_t i = FPRs.size() - 1; i-- > 0;) {
        FPRResult = E._VXor(OpSize::i128Bit, FPRResult, FPRs[i]);
      }
      Ref GPRStore = E._StoreRegister(GPRResult, OpSize::i64Bit);
      GPRStore->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
      Ref FPRStore = E._StoreRegister(FPRResult, OpSize::i128Bit);
      FPRStore->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

      auto PassOwner = CreateRegisterAllocationPass(nullptr);
      auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
      Pass->AddRegisters(RegClass::GPR, Num.GPR);
      Pass->AddRegisters(RegClass::GPRFixed, Num.GPRFixed);
      Pass->AddRegisters(RegClass::FPR, Num.FPR);
      Pass->AddRegisters(RegClass::FPRFixed, Num.FPRFixed);
      Pass->SetNumPairRegs(4);
      Pass->Run(&E);
      return CaptureSnapshot(E.ViewIR());
    };

    const auto Full = Run(Num.GPR, Num.FPR);
    CHECK(Full.SpillOpCount == 0U);
    std::vector<uint8_t> GPRs, FPRs;
    for (const auto& Op : Full.Blocks.at(0).Ops) {
      CHECK(Op.Op != OP_COPY);
      CHECK(Op.Op != OP_VMOV);
      if (Op.Op == OP_ADD) {
        GPRs.push_back(Op.Reg);
      } else if (Op.Op == OP_VADD) {
        FPRs.push_back(Op.Reg);
      }
    }
    // The lowest free register comes first.
    REQUIRE(GPRs.size() == Num.GPR);
    for (uint32_t i = 0; i < Num.GPR; ++i) {
      CHECK(GPRs[i] == PhysicalRegister(RegClass::GPR, i).Raw);
    }
    REQUIRE(FPRs.size() == Num.FPR);
    for (uint32_t i = 0; i < Num.FPR; ++i) {
      CHECK(FPRs[i] == PhysicalRegister(RegClass::FPR, i).Raw);
    }

    CHECK(Run(Num.GPR + 1, Num.FPR).SpillOpCount == 1U);
    CHECK(Run(Num.GPR, Num.FPR + 1).SpillOpCount == 1U);
  }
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
      Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> V;
      for (uint32_t i = 0; i < 8; ++i) {
        V.push_back(E._Add(OpSize::i64Bit, Base, i == 0 ? Base2 : V.back()));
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
      Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> V;
      for (uint32_t i = 0; i < 6; ++i) {
        V.push_back(E._Add(OpSize::i64Bit, Base, i == 0 ? Base2 : V.back()));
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
      Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      for (uint32_t i = 0; i < 6; ++i) {
        // Dead defs: never used, so spilled with NextUse == 0 and never killed.
        (void)E._Add(OpSize::i64Bit, Base, Base2);
      }
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < 6; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, i == 0 ? Base2 : Live.back()));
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
      Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < 12; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, i == 0 ? Base2 : Live.back()));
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

namespace {
// The registers that the JIT gives the pass.
struct RegisterCounts {
  uint32_t GPR, GPRFixed, FPR, FPRFixed, Pairs;
};
constexpr RegisterCounts Guest64Bit {7, 18, 14, 16, 4};
constexpr RegisterCounts Guest32Bit {14, 10, 22, 8, 10};
constexpr RegisterCounts ARM64EC {6, 18, 14, 16, 4};
constexpr RegisterCounts ARM64ECWithAPFLG {8, 18, 14, 16, 4};

fextl::unique_ptr<Pass> CreatePass(const RegisterCounts& Num) {
  auto PassOwner = CreateRegisterAllocationPass(nullptr);
  auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
  Pass->AddRegisters(RegClass::GPR, Num.GPR);
  Pass->AddRegisters(RegClass::GPRFixed, Num.GPRFixed);
  Pass->AddRegisters(RegClass::FPR, Num.FPR);
  Pass->AddRegisters(RegClass::FPRFixed, Num.FPRFixed);
  Pass->SetNumPairRegs(Num.Pairs);
  return PassOwner;
}

// One line for each op, with the registers that it got. Those of the guest are R and V, the others r and v.
std::string Print(const IRListView& IR) {
  const auto Name = [](PhysicalRegister Reg) {
    constexpr std::array<char, 5> Classes {'?', 'r', 'R', 'v', 'V'};
    return fmt::format("{}{}", Classes.at(Reg.Class), uint32_t(Reg.Reg));
  };

  std::string Out;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      const IROps Op = IROp->Op;
      if (Op == OP_BEGINBLOCK || Op == OP_ENDBLOCK || Op == OP_JUMP || Op == OP_EXITFUNCTION || Op == OP_INLINEENTRYPOINTOFFSET ||
          Op == OP_INLINECONSTANT) {
        continue;
      }

      Out += '\n';
      if (const PhysicalRegister Reg(CodeNode); !Reg.IsInvalid()) {
        Out += Name(Reg) + " = ";
      }
      Out += fmt::format("{} i{}", GetName(Op), OpSizeAsBits(IROp->Size));

      const int NumArgs = GetRAArgs(Op);
      for (int i = 0; i < NumArgs; ++i) {
        const OrderedNodeWrapper Arg = IROp->Args[i];
        if (Arg.IsImmediate()) {
          Out += " " + Name(PhysicalRegister(Arg));
        } else {
          Out += fmt::format(" #{}", uint64_t(IR.GetOp<IROp_InlineConstant>(Arg)->Constant));
        }
      }

      if (Op == OP_CONSTANT) {
        Out += fmt::format(" #{}", uint64_t(IROp->C<IROp_Constant>()->Constant));
      } else if (Op == OP_SPILLREGISTER) {
        Out += fmt::format(" [{}]", uint32_t(IROp->C<IROp_SpillRegister>()->Slot));
      } else if (Op == OP_SPILLREGISTERPAIR) {
        Out += fmt::format(" [{}, {}]", uint32_t(IROp->C<IROp_SpillRegisterPair>()->Slot), uint32_t(IROp->C<IROp_SpillRegisterPair>()->Slot) + 1);
      } else if (Op == OP_FILLREGISTER) {
        Out += fmt::format(" [{}]", uint32_t(IROp->C<IROp_FillRegister>()->Slot));
      } else if (Op == OP_FILLREGISTERPAIR) {
        Out += fmt::format(" [{}, {}]", uint32_t(IROp->C<IROp_FillRegisterPair>()->Slot), uint32_t(IROp->C<IROp_FillRegisterPair>()->Slot) + 1);
      }
    }
  }
  return Out;
}

// Runs all blocks one after the other, before or after register allocation. The result of an op is a hash of its arguments, whatever the op
// does. So what this returns, a hash of everything that the guest sees, changes with every value that gets lost or mixed up.
uint64_t Interpret(const IRListView& IR, const RegisterCounts& Num) {
  // By the raw value of PhysicalRegister. All of them start with something else.
  std::array<uint64_t, 256> Registers;
  std::iota(Registers.begin(), Registers.end(), 1);
  // Values are in their nodes until they get registers.
  std::vector<uint64_t> Nodes(IR.GetSSACount());
  std::vector<uint64_t> Slots(IR.SpillSlots());
  uint64_t Memory = 0;

  const auto Mix = [](uint64_t Hash, uint64_t Value) {
    return (std::rotl(Hash, 5) ^ Value) * 0x9E37'79B9'7F4A'7C15ULL;
  };
  const auto GuestRegister = [&](RegClass Class, uint32_t Reg) -> uint64_t& {
    return Registers[PhysicalRegister(Class, Reg).Raw];
  };
  const auto MixGuestRegisters = [&](uint64_t Hash, uint32_t NumGPRs) {
    for (uint32_t i = 0; i < NumGPRs; ++i) {
      Hash = Mix(Hash, GuestRegister(RegClass::GPRFixed, i));
    }
    for (uint32_t i = 0; i < Num.FPRFixed; ++i) {
      Hash = Mix(Hash, GuestRegister(RegClass::FPRFixed, i));
    }
    return Hash;
  };
  const auto Argument = [&](OrderedNodeWrapper Arg) -> uint64_t& {
    if (Arg.IsImmediate()) {
      return Registers[Arg.GetImmediate()];
    }
    uint64_t& Value = Nodes[Arg.ID().Value];
    if (IR.GetOp<IROp_Header>(Arg)->Op == OP_INLINECONSTANT) {
      Value = IR.GetOp<IROp_InlineConstant>(Arg)->Constant;
    }
    return Value;
  };
  const uint32_t PF = Num.GPRFixed - 2;
  const uint32_t AF = Num.GPRFixed - 1;

  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      uint64_t& Result = IR.PostRA() ? Registers[CodeNode->Reg] : Nodes[IR.GetID(CodeNode).Value];
      const int NumArgs = GetRAArgs(IROp->Op);

      switch (IROp->Op) {
      case OP_BEGINBLOCK:
      case OP_ENDBLOCK:
      case OP_JUMP:
      case OP_EXITFUNCTION:
      case OP_INLINEENTRYPOINTOFFSET:
      case OP_INLINECONSTANT:
      case OP_ALLOCATEGPR:
      case OP_ALLOCATEGPRAFTER: break;
      case OP_LOADREGISTER: {
        const auto* Op = IROp->C<IROp_LoadRegister>();
        Result = GuestRegister(Op->Class == RegClass::FPR ? RegClass::FPRFixed : RegClass::GPRFixed, Op->Reg);
        break;
      }
      case OP_LOADPF: Result = GuestRegister(RegClass::GPRFixed, PF); break;
      case OP_STOREREGISTER: Registers[CodeNode->Reg] = Argument(IROp->Args[0]); break;
      case OP_STOREAF: GuestRegister(RegClass::GPRFixed, AF) = Argument(IROp->Args[0]); break;
      case OP_COPY:
      case OP_VMOV: Result = Argument(IROp->Args[0]); break;
      case OP_SPILLREGISTER: Slots.at(IROp->C<IROp_SpillRegister>()->Slot) = Argument(IROp->Args[0]); break;
      case OP_SPILLREGISTERPAIR: {
        const auto* Op = IROp->C<IROp_SpillRegisterPair>();
        Slots.at(Op->Slot) = Argument(Op->Value1);
        Slots.at(Op->Slot + 1) = Argument(Op->Value2);
        break;
      }
      case OP_FILLREGISTER: Result = Slots.at(IROp->C<IROp_FillRegister>()->Slot); break;
      case OP_FILLREGISTERPAIR: {
        const auto* Op = IROp->C<IROp_FillRegisterPair>();
        Argument(Op->OutValue1) = Slots.at(Op->Slot);
        Argument(Op->OutValue2) = Slots.at(Op->Slot + 1);
        break;
      }
      case OP_CONSTANT: Result = IROp->C<IROp_Constant>()->Constant; break;
      case OP_DIV:
      case OP_CASPAIR: {
        // These write their last two arguments.
        uint64_t Hash = IROp->Op;
        for (int i = 0; i < NumArgs - 2; ++i) {
          Hash = Mix(Hash, Argument(IROp->Args[i]));
        }
        if (IROp->Op == OP_CASPAIR) {
          // If this faults, a signal handler sees the registers. PF and AF may already have changed then.
          Memory = Mix(Memory, MixGuestRegisters(Hash, PF));
        }
        Argument(IROp->Args[NumArgs - 2]) = Mix(Hash, 1);
        Argument(IROp->Args[NumArgs - 1]) = Mix(Hash, 2);
        break;
      }
      default: {
        uint64_t Hash = Mix(IROp->Op, OpSizeAsBits(IROp->Size));
        for (int i = 0; i < NumArgs; ++i) {
          Hash = Mix(Hash, Argument(IROp->Args[i]));
        }
        Result = Hash;
        break;
      }
      }
    }
  }
  return MixGuestRegisters(Memory, Num.GPRFixed);
}

Ref LoadGuest(IREmitter& E, RegClass Class, uint32_t Reg, OpSize Size = OpSize::i64Bit) {
  return E._LoadRegister(Reg, Class, Size);
}

void StoreGuest(IREmitter& E, RegClass Class, uint32_t Reg, Ref Value, OpSize Size = OpSize::i64Bit) {
  Ref Store = E._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(Class, Reg).Raw;
}

// Builds a function of blocks with the ops that Fill adds. Each block jumps to the next one.
template<typename FillFn>
void BuildBlocks(IREmitter& E, uint32_t Count, FillFn&& Fill) {
  E.ReownOrClaimBuffer();
  auto Header = E._IRHeader(E.Invalid(), 0x60000, 0, 1, 0, 0);
  std::vector<Ref> Blocks;
  for (uint32_t i = 0; i < Count; ++i) {
    Blocks.push_back(E.CreateCodeNode(i == 0, i * 16));
  }
  for (uint32_t i = 1; i < Count; ++i) {
    E.LinkCodeBlocks(Blocks[i - 1], Blocks[i]);
  }
  Header.first->Blocks = E.WrapNode(Blocks[0]);

  for (uint32_t i = 0; i < Count; ++i) {
    E.SetCurrentCodeBlock(Blocks[i]);
    Fill(E);
    if (i + 1 < Count) {
      E._Jump(Blocks[i + 1]);
    } else {
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    }
  }
}

// Ops with two results, which should get a pair of registers, while more values are alive than there are registers.
void FillWithPairs(IREmitter& E) {
  Ref Base = LoadGuest(E, RegClass::GPR, 0);
  Ref Old = LoadGuest(E, RegClass::GPR, 3);
  std::vector<Ref> Values;
  for (uint32_t i = 0; i < 5; ++i) {
    Values.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1)));
  }
  Ref Fourth = Values[3];
  Ref Divisor = E._Constant(1000001);
  Ref Quotient = E._AllocateGPR(true);
  Ref Remainder = E._AllocateGPR(true);
  E._Div(OpSize::i64Bit, Values[0], Values[1], Divisor, Quotient, Remainder);
  // Old has to leave the register.
  StoreGuest(E, RegClass::GPRFixed, 3, Quotient);

  Ref ExpectedLo = LoadGuest(E, RegClass::GPR, 0);
  Ref ExpectedHi = LoadGuest(E, RegClass::GPR, 2);
  Ref DesiredLo = LoadGuest(E, RegClass::GPR, 3);
  Ref DesiredHi = LoadGuest(E, RegClass::GPR, 1);
  Ref Address = LoadGuest(E, RegClass::GPR, 4);
  Ref Lo = E._AllocateGPR(true);
  Ref Hi = E._AllocateGPRAfter(Lo);
  E._CASPair(OpSize::i64Bit, ExpectedLo, ExpectedHi, DesiredLo, DesiredHi, Address, Lo, Hi);
  StoreGuest(E, RegClass::GPRFixed, 0, Lo);

  Values.insert(Values.end(), {Divisor, Quotient, Remainder, Old});
  Ref Result = Hi;
  for (Ref Value : Values) {
    Result = E._Xor(OpSize::i64Bit, Result, Value);
  }
  Result = E._Bfi(OpSize::i64Bit, 8, 8, Result, Fourth);
  StoreGuest(E, RegClass::GPRFixed, 2, Result);
}

// More vectors of 256 and 128 bits than there are registers.
void FillWithVectors(IREmitter& E) {
  constexpr auto Wide = OpSize::i256Bit;
  constexpr auto Narrow = OpSize::i128Bit;
  constexpr auto Element = OpSize::i32Bit;
  Ref First = LoadGuest(E, RegClass::FPR, 0, Wide);
  Ref Second = LoadGuest(E, RegClass::FPR, 1, Wide);
  Ref Zero = E._LoadNamedVectorConstant(Wide, NamedVectorConstant::NAMED_VECTOR_ZERO);
  std::vector<Ref> NarrowValues, WideValues;
  for (uint32_t i = 0; i < 5; ++i) {
    NarrowValues.push_back(E._VAdd(Narrow, Element, First, Zero));
  }
  for (uint32_t i = 0; i < 10; ++i) {
    WideValues.push_back(E._VAdd(Wide, Element, First, Second));
  }
  // Second has to leave the register.
  StoreGuest(E, RegClass::FPRFixed, 1, NarrowValues[0], Narrow);

  Ref Result = NarrowValues[0];
  for (uint32_t i = 1; i < 5; ++i) {
    Result = E._VInsElement(Narrow, Element, 1, 0, Result, NarrowValues[i]);
  }
  StoreGuest(E, RegClass::FPRFixed, 2, Result, Narrow);

  Result = Second;
  for (Ref Value : WideValues) {
    Result = E._VAdd(Wide, Element, Result, Value);
  }
  Result = E._VAdd(Wide, Element, Result, Zero);
  StoreGuest(E, RegClass::FPRFixed, 0, Result, Wide);
}

// Every value can be used until the end.
void FillRandomly(IREmitter& E, const RegisterCounts& Num, std::mt19937& Rng) {
  constexpr auto Size = OpSize::i64Bit;
  constexpr auto Element = OpSize::i32Bit;
  const uint32_t NumGuestGPRs = Num.GPRFixed - 2;
  std::vector<Ref> GPRs {LoadGuest(E, RegClass::GPR, 0)};
  std::vector<Ref> FPRs {LoadGuest(E, RegClass::FPR, 0, OpSize::i256Bit)};
  const auto AnyGPR = [&] {
    return GPRs[Rng() % GPRs.size()];
  };
  const auto AnyFPR = [&] {
    return FPRs[Rng() % FPRs.size()];
  };

  for (uint32_t i = 1; i <= 300; ++i) {
    const uint32_t Kind = Rng() % 16;
    const auto VectorSize = Rng() % 2 ? OpSize::i256Bit : OpSize::i128Bit;
    if (Kind == 0) {
      GPRs.push_back(LoadGuest(E, RegClass::GPR, Rng() % NumGuestGPRs));
    } else if (Kind == 1) {
      FPRs.push_back(LoadGuest(E, RegClass::FPR, Rng() % Num.FPRFixed, VectorSize));
    } else if (Kind == 2) {
      Ref Value = AnyGPR();
      StoreGuest(E, RegClass::GPRFixed, Rng() % NumGuestGPRs, Value);
    } else if (Kind == 3) {
      Ref Value = AnyFPR();
      StoreGuest(E, RegClass::FPRFixed, Rng() % Num.FPRFixed, Value, VectorSize);
    } else if (Kind == 4) {
      GPRs.push_back(E._LoadPF(Size));
    } else if (Kind == 5) {
      E._StoreAF(AnyGPR(), Size);
    } else if (Kind == 6) {
      // Too large for an inline constant
      GPRs.push_back(E._Constant(0x10001 * i));
    } else if (Kind == 7) {
      FPRs.push_back(E._LoadNamedVectorConstant(VectorSize, NamedVectorConstant::NAMED_VECTOR_ZERO));
    } else if (Kind == 8) {
      Ref Value = AnyGPR();
      GPRs.push_back(E._Add(Size, Value, E._InlineConstant(i)));
    } else if (Kind == 9) {
      Ref Dest = AnyGPR();
      Ref Src = AnyGPR();
      GPRs.push_back(E._Bfi(Size, 8, 8, Dest, Src));
    } else if (Kind == 10) {
      Ref Dest = AnyFPR();
      Ref Src = AnyFPR();
      FPRs.push_back(E._VInsElement(VectorSize, Element, 1, 0, Dest, Src));
    } else if (Kind <= 12) {
      Ref Src1 = AnyFPR();
      Ref Src2 = AnyFPR();
      FPRs.push_back(E._VAdd(VectorSize, Element, Src1, Src2));
    } else if (Kind == 13) {
      Ref Src1 = AnyGPR();
      Ref Src2 = AnyGPR();
      GPRs.push_back(E._Xor(Size, Src1, Src2));
    } else if (Kind == 14) {
      Ref Lower = AnyGPR();
      Ref Upper = AnyGPR();
      Ref Divisor = AnyGPR();
      Ref Quotient = E._AllocateGPR(true);
      Ref Remainder = E._AllocateGPR(true);
      E._Div(Size, Lower, Upper, Divisor, Quotient, Remainder);
      GPRs.insert(GPRs.end(), {Quotient, Remainder});
    } else {
      // This one has seven arguments. Only the results need registers.
      Ref ExpectedLo = LoadGuest(E, RegClass::GPR, 0);
      Ref ExpectedHi = LoadGuest(E, RegClass::GPR, 2);
      Ref DesiredLo = LoadGuest(E, RegClass::GPR, 3);
      Ref DesiredHi = LoadGuest(E, RegClass::GPR, 1);
      Ref Address = LoadGuest(E, RegClass::GPR, 4);
      Ref Lo = E._AllocateGPR(true);
      Ref Hi = E._AllocateGPRAfter(Lo);
      E._CASPair(Size, ExpectedLo, ExpectedHi, DesiredLo, DesiredHi, Address, Lo, Hi);
      GPRs.insert(GPRs.end(), {Lo, Hi});
    }
  }

  for (uint32_t i = 0; i < 4; ++i) {
    StoreGuest(E, RegClass::GPRFixed, i, AnyGPR());
    StoreGuest(E, RegClass::FPRFixed, i, AnyFPR(), OpSize::i256Bit);
  }
}
} // namespace

// This fails for every other choice of registers and of values to spill. If you change that on purpose, copy the new result from the
// output, and look through it before.
TEST_CASE("ConstrainedRAPass - more values than registers, with the expected result written down") {
  const auto Allocate = [](const RegisterCounts& Num, void (*Fill)(IREmitter&)) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    BuildBlocks(IREmit, 1, Fill);
    CreatePass(Num)->Run(&IREmit);
    return Print(IREmit.ViewIR());
  };

  CHECK(Allocate(Guest64Bit, FillWithPairs) == R"(
r0 = Add i64 R0 #1
r1 = Add i64 R0 #2
r2 = Add i64 R0 #3
r3 = Add i64 R0 #4
r4 = Add i64 R0 #5
r5 = Constant i64 #1000001
SpillRegister i64 r4 [0]
r4 = Constant i64 #1000001
Div i64 r0 r1 r4 r6 r5
r4 = Copy i64 R3
R3 = StoreRegister i64 r6
SpillRegister i64 r4 [1]
SpillRegister i64 r5 [2]
CASPair i64 R0 R2 R3 R1 R4 r4 r5
R0 = StoreRegister i64 r4
r0 = Xor i64 r5 r0
r0 = Xor i64 r0 r1
r0 = Xor i64 r0 r2
r0 = Xor i64 r0 r3
r1 = FillRegister i64 [0]
r0 = Xor i64 r0 r1
r1 = Constant i64 #1000001
r0 = Xor i64 r0 r1
r0 = Xor i64 r0 r6
r1 = FillRegister i64 [2]
r0 = Xor i64 r0 r1
r1 = FillRegister i64 [1]
R2 = Xor i64 r0 r1
R2 = Bfi i64 R2 r3)");

  CHECK(Allocate(ARM64EC, FillWithPairs) == R"(
r0 = Add i64 R0 #1
r1 = Add i64 R0 #2
r2 = Add i64 R0 #3
r3 = Add i64 R0 #4
r4 = Add i64 R0 #5
r5 = Constant i64 #1000001
SpillRegister i64 r4 [0]
SpillRegister i64 r3 [1]
r3 = Constant i64 #1000001
Div i64 r0 r1 r3 r5 r4
r3 = Copy i64 R3
R3 = StoreRegister i64 r5
SpillRegister i64 r3 [2]
SpillRegister i64 r4 [3]
CASPair i64 R0 R2 R3 R1 R4 r3 r4
R0 = StoreRegister i64 r3
r0 = Xor i64 r4 r0
r0 = Xor i64 r0 r1
r0 = Xor i64 r0 r2
r1 = FillRegister i64 [1]
r0 = Xor i64 r0 r1
r2 = FillRegister i64 [0]
r0 = Xor i64 r0 r2
r2 = Constant i64 #1000001
r0 = Xor i64 r0 r2
r0 = Xor i64 r0 r5
r2 = FillRegister i64 [3]
r0 = Xor i64 r0 r2
r2 = FillRegister i64 [2]
R2 = Xor i64 r0 r2
R2 = Bfi i64 R2 r1)");

  CHECK(Allocate(Guest64Bit, FillWithVectors) == R"(
v0 = LoadNamedVectorConstant i256
v1 = VAdd i128 V0 v0
v2 = VAdd i128 V0 v0
v3 = VAdd i128 V0 v0
v4 = VAdd i128 V0 v0
v5 = VAdd i128 V0 v0
v6 = VAdd i256 V0 V1
v7 = VAdd i256 V0 V1
v8 = VAdd i256 V0 V1
v9 = VAdd i256 V0 V1
v10 = VAdd i256 V0 V1
v11 = VAdd i256 V0 V1
v12 = VAdd i256 V0 V1
v13 = VAdd i256 V0 V1
v0 = VAdd i256 V0 V1
SpillRegister i256 v0 [0]
v0 = VAdd i256 V0 V1
SpillRegister i256 v0 [1]
v0 = VMov i256 V1
V1 = StoreRegister i128 v1
V2 = VInsElement i128 v1 v2
V2 = VInsElement i128 V2 v3
V2 = VInsElement i128 V2 v4
V2 = VInsElement i128 V2 v5
v0 = VAdd i256 v0 v6
v0 = VAdd i256 v0 v7
v0 = VAdd i256 v0 v8
v0 = VAdd i256 v0 v9
v0 = VAdd i256 v0 v10
v0 = VAdd i256 v0 v11
v0 = VAdd i256 v0 v12
v0 = VAdd i256 v0 v13
v1 = FillRegister i256 [0]
v0 = VAdd i256 v0 v1
v1 = FillRegister i256 [1]
v0 = VAdd i256 v0 v1
v1 = LoadNamedVectorConstant i256
V0 = VAdd i256 v0 v1)");
}

TEST_CASE("ConstrainedRAPass - every op still gets the values that it uses") {
  for (const auto& Num : {Guest64Bit, Guest32Bit, ARM64EC, ARM64ECWithAPFLG}) {
    CAPTURE(Num.GPR, Num.GPRFixed, Num.FPR, Num.FPRFixed);

    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    // Used again for all functions, as in the JIT.
    auto Pass = CreatePass(Num);
    std::mt19937 Rng(0x4EA);
    size_t Wrong = 0;
    size_t Spills = 0;
    size_t Fills = 0;
    size_t Fingerprint = 0;

    for (uint32_t Iter = 0; Iter < 100; ++Iter) {
      // The pass takes some of its state from one block to the next, like the free spill slots.
      const uint32_t BlockCount = 1 + Rng() % 4;
      BuildBlocks(IREmit, BlockCount, [&](IREmitter& E) { FillRandomly(E, Num, Rng); });
      const uint64_t Expected = Interpret(IREmit.ViewIR(), Num);
      Pass->Run(&IREmit);
      Wrong += Interpret(IREmit.ViewIR(), Num) != Expected;

      const auto Snap = CaptureSnapshot(IREmit.ViewIR());
      Spills += Snap.SpillOpCount;
      Fills += Snap.FillOpCount;
      Fingerprint = std::rotl(Fingerprint, 1) ^ std::hash<std::string> {}(Print(IREmit.ViewIR()));
    }

    // To compare two versions of the pass, run them with -s.
    CAPTURE(Fingerprint);
    CHECK(Wrong == 0U);
    CHECK(Spills > 5000U);
    CHECK(Fills > 5000U);
  }
}

TEST_CASE("ConstrainedRAPass - nothing changes a guest register before a check of the guest code that is ahead of its store") {
  // The check can leave the block, and then changed code goes on with these registers. That goes for PF and AF as well, which an op that
  // can fault doesn't keep.
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x6B000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Ref A = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Sum = IREmit._Add(OpSize::i64Bit, A, IREmit._InlineConstant(1));
  Ref One = IREmit._Constant(0x10001);
  Ref Two = IREmit._Constant(0x20002);
  IREmit._ValidateCode(4, 4, 0x12345678, IREmit.Invalid());
  IREmit._StorePF(One, OpSize::i32Bit);
  IREmit._StoreAF(Two, OpSize::i32Bit);
  Ref Store = IREmit._StoreRegister(Sum, OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  auto PassOwner = CreateRegisterAllocationPass(nullptr);
  auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
  ConfigureRA(Pass, 7, 14);
  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool IsAhead = true;
  uint32_t Values = 0;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (IROp->Op == OP_VALIDATECODE) {
      IsAhead = false;
    } else if (IsAhead && (IROp->Op == OP_ADD || IROp->Op == OP_CONSTANT)) {
      ++Values;
      CHECK(PhysicalRegister(CodeNode).AsRegClass() == RegClass::GPR);
    }
  }
  CHECK_FALSE(IsAhead);
  CHECK(Values == 3);
}

TEST_CASE("ConstrainedRAPass - destructive tied-source non-aliasing avoids scratch copy") {
  auto RunSingleBlock = [](auto&& Build, auto&& Verify) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    BuildBlocks(IREmit, 1, Build);
    auto Pass = CreatePass(Guest64Bit);
    Pass->Run(&IREmit);
    Verify(IREmit.ViewIR());
  };

  // Vector VFMLA is destructive on Args[2] (Addend). When PreferredReg (V0) aliases Mul1
  // and non-fixed Addend dies at VFMLA, RA should pick Addend's register instead of V0.
  RunSingleBlock(
    [](IREmitter& E) {
      Ref V0 = LoadGuest(E, RegClass::FPR, 0, OpSize::i128Bit);
      Ref V1 = LoadGuest(E, RegClass::FPR, 1, OpSize::i128Bit);
      Ref V2 = LoadGuest(E, RegClass::FPR, 2, OpSize::i128Bit);
      Ref Addend = E._VXor(OpSize::i128Bit, V1, V2);
      Ref Fma = E._VFMLA(OpSize::i128Bit, OpSize::i32Bit, V0, V2, Addend);
      StoreGuest(E, RegClass::FPRFixed, 0, Fma, OpSize::i128Bit);
    },
    [](const IRListView& IR) {
      bool Found = false;
      for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
        for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
          if (IROp->Op == OP_VFMLA) {
            Found = true;
            const PhysicalRegister FmaDst(CodeNode);
            const PhysicalRegister Mul1Reg(IROp->Args[0]);
            const PhysicalRegister AddendReg(IROp->Args[2]);
            CHECK(FmaDst == AddendReg);
            CHECK(FmaDst != Mul1Reg);
            CHECK(FmaDst.AsRegClass() == RegClass::FPR);
          }
        }
      }
      REQUIRE(Found);
    });

  // Scalar VFMLA (ElementSize == Size) lowers to 4-operand fmadd and must keep PreferredReg (V0).
  RunSingleBlock(
    [](IREmitter& E) {
      Ref V0 = LoadGuest(E, RegClass::FPR, 0, OpSize::i128Bit);
      Ref V1 = LoadGuest(E, RegClass::FPR, 1, OpSize::i128Bit);
      Ref V2 = LoadGuest(E, RegClass::FPR, 2, OpSize::i128Bit);
      Ref Addend = E._VAdd(OpSize::i32Bit, OpSize::i32Bit, V1, V2);
      Ref Fma = E._VFMLA(OpSize::i32Bit, OpSize::i32Bit, V0, V2, Addend);
      StoreGuest(E, RegClass::FPRFixed, 0, Fma, OpSize::i128Bit);
    },
    [](const IRListView& IR) {
      bool Found = false;
      for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
        for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
          if (IROp->Op == OP_VFMLA) {
            Found = true;
            CHECK(PhysicalRegister(CodeNode) == PhysicalRegister(RegClass::FPRFixed, 0));
          }
        }
      }
      REQUIRE(Found);
    });

  // Never redirect onto a fixed architectural tied source (V2).
  RunSingleBlock(
    [](IREmitter& E) {
      Ref V0 = LoadGuest(E, RegClass::FPR, 0, OpSize::i128Bit);
      Ref V1 = LoadGuest(E, RegClass::FPR, 1, OpSize::i128Bit);
      Ref V2 = LoadGuest(E, RegClass::FPR, 2, OpSize::i128Bit);
      Ref Fma = E._VFMLA(OpSize::i128Bit, OpSize::i32Bit, V0, V1, V2);
      StoreGuest(E, RegClass::FPRFixed, 0, Fma, OpSize::i128Bit);
    },
    [](const IRListView& IR) {
      bool Found = false;
      for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
        for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
          if (IROp->Op == OP_VFMLA) {
            Found = true;
            CHECK(PhysicalRegister(CodeNode) == PhysicalRegister(RegClass::FPRFixed, 0));
          }
        }
      }
      REQUIRE(Found);
    });

  // GPR Bfi is destructive on Args[0]. When PreferredReg (R0) aliases Args[1] and non-fixed
  // Args[0] dies at Bfi, RA should assign Dst = Args[0].
  RunSingleBlock(
    [](IREmitter& E) {
      Ref R0 = LoadGuest(E, RegClass::GPR, 0);
      Ref R1 = LoadGuest(E, RegClass::GPR, 1);
      Ref Dest = E._Add(OpSize::i64Bit, R1, E._InlineConstant(7));
      Ref Ins = E._Bfi(OpSize::i64Bit, 8, 8, Dest, R0);
      StoreGuest(E, RegClass::GPRFixed, 0, Ins);
    },
    [](const IRListView& IR) {
      bool Found = false;
      for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
        for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
          if (IROp->Op == OP_BFI) {
            Found = true;
            const PhysicalRegister BfiDst(CodeNode);
            const PhysicalRegister TiedReg(IROp->Args[0]);
            const PhysicalRegister SrcReg(IROp->Args[1]);
            CHECK(BfiDst == TiedReg);
            CHECK(BfiDst != SrcReg);
            CHECK(BfiDst.AsRegClass() == RegClass::GPR);
          }
        }
      }
      REQUIRE(Found);
    });
}

TEST_CASE("ConstrainedRAPass - rematerializes EntrypointOffset under tight GPR pressure") {
  for (const uint32_t NumGPR : {6U, 7U}) {
    CAPTURE(NumGPR);
    constexpr uint32_t NumFPR = 6;
    constexpr uint32_t PairRegs = 4;

    auto ReusedOwner = CreateRegisterAllocationPass(nullptr);
    auto* ReusedPass = static_cast<RegisterAllocationPass*>(ReusedOwner.get());
    ConfigureRA(ReusedPass, NumGPR, NumFPR, PairRegs);

    const auto Snap = RunAndCompareFresh(ReusedPass, NumGPR, NumFPR, PairRegs, [&](IREmitter& E) {
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x50000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref EP64 = E._EntrypointOffset(OpSize::i64Bit, 0x1234);
      Ref EP32 = E._EntrypointOffset(OpSize::i32Bit, 0x5678);

      // Force eviction of both EntrypointOffset values with NumGPR live non-remat GPRs.
      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> Live;
      Live.reserve(NumGPR);
      for (uint32_t i = 0; i < NumGPR; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1)));
      }
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < NumGPR; ++i) {
        Acc = E._Xor(OpSize::i64Bit, Acc, Live[i]);
      }

      // Consume both rematerialized EntrypointOffset values.
      Ref Comb64 = E._Add(OpSize::i64Bit, Acc, EP64);
      Ref Comb32 = E._Add(OpSize::i32Bit, Comb64, EP32);
      Ref St = E._StoreRegister(Comb32, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    });

    CHECK(Snap.SpillSlots == 0U);
    CHECK(Snap.SpillOpCount == 0U);
    CHECK(Snap.FillOpCount == 0U);

    // Also run IRValidation and verify preserved sizes and offsets on rematerialized ops.
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter E(Alloc, false);
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x50000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref EP64 = E._EntrypointOffset(OpSize::i64Bit, 0x1234);
    Ref EP32 = E._EntrypointOffset(OpSize::i32Bit, 0x5678);
    Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    std::vector<Ref> Live;
    for (uint32_t i = 0; i < NumGPR; ++i) {
      Live.push_back(E._Add(OpSize::i64Bit, Base, E._InlineConstant(i + 1)));
    }
    Ref Acc = Live[0];
    for (uint32_t i = 1; i < NumGPR; ++i) {
      Acc = E._Xor(OpSize::i64Bit, Acc, Live[i]);
    }
    Ref Comb64 = E._Add(OpSize::i64Bit, Acc, EP64);
    Ref Comb32 = E._Add(OpSize::i32Bit, Comb64, EP32);
    Ref St = E._StoreRegister(Comb32, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    ReusedPass->Run(&E);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&E);
#endif
    uint32_t Found64 {}, Found32 {};
    auto View = E.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_ENTRYPOINTOFFSET) {
          const auto* Op = IROp->C<IROp_EntrypointOffset>();
          if (IROp->Size == OpSize::i64Bit && Op->Offset == 0x1234) {
            ++Found64;
          } else if (IROp->Size == OpSize::i32Bit && Op->Offset == 0x5678) {
            ++Found32;
          }
        }
      }
    }
    CHECK(Found64 == 2U);
    CHECK(Found32 == 2U);
  }
}

TEST_CASE("ConstrainedRAPass - rematerializes invariant fs_cached and gs_cached LoadContext") {
  constexpr uint32_t FSOff = offsetof(FEXCore::Core::CPUState, fs_cached);
  constexpr uint32_t GSOff = offsetof(FEXCore::Core::CPUState, gs_cached);
  constexpr uint32_t NonSegOff = offsetof(FEXCore::Core::CPUState, rip);

  for (const uint32_t NumGPR : {6U, 7U}) {
    CAPTURE(NumGPR);
    auto PassOwner = CreateRegisterAllocationPass(nullptr);
    auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
    ConfigureRA(Pass, NumGPR, 6, 4);

    // 1. Invariant fs_cached and gs_cached rematerialize with zero spills.
    const auto Snap = RunAndCompareFresh(Pass, NumGPR, 6, 4, [&](IREmitter& E) {
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x51000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref FS = E._LoadContext(OpSize::i64Bit, RegClass::GPR, FSOff);
      Ref GS = E._LoadContext(OpSize::i32Bit, RegClass::GPR, GSOff);
      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < NumGPR; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, i == 0 ? Base2 : Live.back()));
      }
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < NumGPR; ++i) {
        Acc = E._Xor(OpSize::i64Bit, Acc, Live[i]);
      }
      Acc = E._Add(OpSize::i64Bit, Acc, FS);
      Acc = E._Add(OpSize::i32Bit, Acc, GS);
      Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    });
    CHECK(Snap.SpillSlots == 0U);
    CHECK(Snap.SpillOpCount == 0U);
    CHECK(Snap.FillOpCount == 0U);

    // 2. Non-segment LoadContext (e.g., rip) must still spill rather than rematerializing.
    const auto NonSegSnap = RunAndCompareFresh(Pass, NumGPR, 6, 4, [&](IREmitter& E) {
      E.ReownOrClaimBuffer();
      auto Header = E._IRHeader(E.Invalid(), 0x52000, 0, 1, 0, 0);
      OrderedNode* Block = E.CreateCodeNode(true, 0);
      Header.first->Blocks = E.WrapNode(Block);
      E.SetCurrentCodeBlock(Block);

      Ref RipVal = E._LoadContext(OpSize::i64Bit, RegClass::GPR, NonSegOff);
      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      std::vector<Ref> Live;
      for (uint32_t i = 0; i < NumGPR; ++i) {
        Live.push_back(E._Add(OpSize::i64Bit, Base, i == 0 ? Base2 : Live.back()));
      }
      Ref Acc = Live[0];
      for (uint32_t i = 1; i < NumGPR; ++i) {
        Acc = E._Xor(OpSize::i64Bit, Acc, Live[i]);
      }
      Acc = E._Add(OpSize::i64Bit, Acc, RipVal);
      Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());
    });
    CHECK(NonSegSnap.SpillSlots >= 1U);
    CHECK(NonSegSnap.SpillOpCount >= 1U);
    CHECK(NonSegSnap.FillOpCount >= 1U);
  }
}

TEST_CASE("ConstrainedRAPass - clobbered fs_cached or gs_cached spills instead of rematerializing") {
  constexpr uint32_t FSOff = offsetof(FEXCore::Core::CPUState, fs_cached);
  constexpr uint32_t GSOff = offsetof(FEXCore::Core::CPUState, gs_cached);
  constexpr uint32_t NumGPR = 3;

  auto RunWithClobber = [&](auto&& EmitClobber, bool ExpectFSSpill, bool ExpectGSSpill) {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter E(Alloc, false);
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x53000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref FS = E._LoadContext(OpSize::i64Bit, RegClass::GPR, FSOff);
    Ref GS = E._LoadContext(OpSize::i64Bit, RegClass::GPR, GSOff);
    Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Base2 = E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    Ref L0 = E._Add(OpSize::i64Bit, Base, Base2);
    Ref L1 = E._Add(OpSize::i64Bit, L0, Base);
    Ref L2 = E._Add(OpSize::i64Bit, L1, Base);
    Ref Acc = E._Xor(OpSize::i64Bit, L0, L1);
    Acc = E._Xor(OpSize::i64Bit, Acc, L2);

    EmitClobber(E, Acc);

    Acc = E._Add(OpSize::i64Bit, Acc, FS);
    Acc = E._Add(OpSize::i64Bit, Acc, GS);
    Ref St = E._StoreRegister(Acc, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    auto PassOwner = CreateRegisterAllocationPass(nullptr);
    auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
    ConfigureRA(Pass, NumGPR, 4, 2);
    Pass->Run(&E);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&E);
#endif

    auto View = E.ViewIR();
    uint32_t FSLoads {}, GSLoads {}, Spills {}, Fills {};
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_LOADCONTEXT) {
          const auto* Op = IROp->C<IROp_LoadContext>();
          if (Op->Offset == FSOff) {
            ++FSLoads;
          } else if (Op->Offset == GSOff) {
            ++GSLoads;
          }
        } else if (IROp->Op == OP_SPILLREGISTER) {
          ++Spills;
        } else if (IROp->Op == OP_SPILLREGISTERPAIR) {
          Spills += 2;
        } else if (IROp->Op == OP_FILLREGISTER) {
          ++Fills;
        } else if (IROp->Op == OP_FILLREGISTERPAIR) {
          Fills += 2;
        }
      }
    }
    if (ExpectFSSpill) {
      CHECK(FSLoads == 1U);
    } else {
      CHECK(FSLoads >= 2U);
    }
    if (ExpectGSSpill) {
      CHECK(GSLoads == 1U);
    } else {
      CHECK(GSLoads >= 2U);
    }
    CHECK((Spills > 0U) == (ExpectFSSpill || ExpectGSSpill));
    CHECK((Fills > 0U) == (ExpectFSSpill || ExpectGSSpill));
  };

  SECTION("StoreContext to fs_cached blocks fs remat while gs still rematerializes") {
    RunWithClobber([&](IREmitter& E, Ref Val) { E._StoreContext(OpSize::i64Bit, RegClass::GPR, Val, FSOff); }, true, false);
  }

  SECTION("StoreContext to gs_cached blocks gs remat while fs still rematerializes") {
    RunWithClobber([&](IREmitter& E, Ref Val) { E._StoreContext(OpSize::i64Bit, RegClass::GPR, Val, GSOff); }, false, true);
  }

  SECTION("StoreContextPair overlapping fs_cached and gs_cached blocks both") {
    constexpr uint32_t MinOff = std::min(FSOff, GSOff);
    static_assert(std::max(FSOff, GSOff) - MinOff == sizeof(uint64_t), "fs_cached and gs_cached are adjacent");
    RunWithClobber([&](IREmitter& E, Ref Val) { E._StoreContextPair(OpSize::i64Bit, RegClass::GPR, Val, Val, MinOff); }, true, true);
  }

  SECTION("ContextClear overlapping fs_cached and gs_cached blocks both") {
    // OP_CONTEXTCLEAR requires 64-byte aligned offset and size.
    constexpr uint32_t AlignedOff = std::min(FSOff, GSOff) & ~63U;
    static_assert(AlignedOff <= FSOff && FSOff + sizeof(uint64_t) <= AlignedOff + 64);
    static_assert(AlignedOff <= GSOff && GSOff + sizeof(uint64_t) <= AlignedOff + 64);
    RunWithClobber([&](IREmitter& E, Ref) { E._ContextClear(AlignedOff, 64); }, true, true);
  }

  SECTION("StoreMem ToContext blocks both fs and gs remat") {
    RunWithClobber(
      [&](IREmitter& E, Ref Val) {
        E._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Val, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1, /*ToContext=*/true);
      },
      true, true);
  }

  SECTION("Syscall blocks both fs and gs remat") {
    RunWithClobber([&](IREmitter& E, Ref) { E._Syscall(); }, true, true);
  }

  SECTION("ValidateCode blocks both fs and gs remat") {
    RunWithClobber([&](IREmitter& E, Ref Val) { E._ValidateCode(0, 16, 0x1234, Val); }, true, true);
  }

  SECTION("Thunk blocks both fs and gs remat") {
    RunWithClobber([&](IREmitter& E, Ref Val) { E._Thunk(Val, FEXCore::IR::SHA256Sum {}); }, true, true);
  }
}

TEST_CASE("RegisterAllocationPass: tied coalescing chain safety and multi-candidate preference", "[RegisterAllocationPass]") {
  const auto RunSingleBlock = [](auto&& Build) -> IRSnapshot {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter E(Alloc, false);
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x10000, 0, 1, 0, 0);
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);
    Build(E);
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    auto PassOwner = CreateRegisterAllocationPass(nullptr);
    auto* Pass = static_cast<RegisterAllocationPass*>(PassOwner.get());
    ConfigureRA(Pass, 8, 8, 4);
    Pass->Run(&E);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&E);
#endif
    return CaptureSnapshot(E.ViewIR());
  };

  SECTION("InlineConstant does not break ChainedPreferences across tied ops") {
    const auto FixedDst = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    const auto Snap = RunSingleBlock([&](IREmitter& E) {
      Ref A = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref B = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Prod = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, A, B);
      Ref Base = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Val = E._Add(OpSize::i64Bit, Base, E._InlineConstant(4));
      Ref Ins = E._VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 1, Prod, Val);
      Ref St = E._StoreRegister(Ins, OpSize::i128Bit);
      St->Reg = FixedDst;
    });

    bool FoundVFAdd = false;
    bool FoundVIns = false;
    for (const auto& Op : Snap.Blocks[0].Ops) {
      if (Op.Op == OP_VFADD) {
        FoundVFAdd = true;
        CHECK(Op.Reg == FixedDst);
      } else if (Op.Op == OP_VINSGPR) {
        FoundVIns = true;
        CHECK(Op.Reg == FixedDst);
      }
    }
    CHECK(FoundVFAdd);
    CHECK(FoundVIns);
  }

  SECTION("Single LoadMem coalesces with chained guest dest without hoisting earlier ops across it") {
    const auto FixedDst = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    const auto Snap = RunSingleBlock([&](IREmitter& E) {
      Ref Addr = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Early = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref Mem = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Addr, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Res = E._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, 0, Mem, Early);
      Ref St = E._StoreRegister(Res, OpSize::i128Bit);
      St->Reg = FixedDst;
    });

    bool FoundLoadMem = false;
    for (const auto& Op : Snap.Blocks[0].Ops) {
      if (Op.Op == OP_LOADMEM) {
        FoundLoadMem = true;
        CHECK(Op.Reg == FixedDst);
      }
    }
    CHECK(FoundLoadMem);
  }

  SECTION("Earlier op before faulting LoadMem does not coalesce into guest dest") {
    const auto FixedDst = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    const auto Snap = RunSingleBlock([&](IREmitter& E) {
      Ref Addr = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref A = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref B = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Early = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, A, B);
      Ref Mem = E._LoadMem(RegClass::FPR, OpSize::i128Bit, Addr, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Res = E._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 1, 0, Early, Mem);
      Ref St = E._StoreRegister(Res, OpSize::i128Bit);
      St->Reg = FixedDst;
    });

    bool FoundVFAdd = false;
    bool FoundVIns = false;
    for (const auto& Op : Snap.Blocks[0].Ops) {
      if (Op.Op == OP_VFADD) {
        FoundVFAdd = true;
        // Must NOT clobber FixedDst before the potentially faulting LoadMem.
        CHECK(Op.Reg != FixedDst);
      } else if (Op.Op == OP_VINSELEMENT) {
        FoundVIns = true;
        CHECK(Op.Reg == FixedDst);
      }
    }
    CHECK(FoundVFAdd);
    CHECK(FoundVIns);
  }

  SECTION("VBSL multi-candidate coalescing prefers latest producer among operands") {
    const auto FixedDst = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    const auto Snap = RunSingleBlock([&](IREmitter& E) {
      Ref A = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref B = E._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Mask = E._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);
      Ref ProdFalse = E._VFAdd(OpSize::i128Bit, OpSize::i32Bit, A, B);
      Ref Bsl = E._VBSL(OpSize::i128Bit, Mask, B, ProdFalse);
      Ref St = E._StoreRegister(Bsl, OpSize::i128Bit);
      St->Reg = FixedDst;
    });

    bool FoundVFAdd = false;
    bool FoundVBSL = false;
    for (const auto& Op : Snap.Blocks[0].Ops) {
      if (Op.Op == OP_VFADD) {
        FoundVFAdd = true;
        CHECK(Op.Reg == FixedDst);
      } else if (Op.Op == OP_VBSL) {
        FoundVBSL = true;
        CHECK(Op.Reg == FixedDst);
      }
    }
    CHECK(FoundVFAdd);
    CHECK(FoundVBSL);
  }
}
