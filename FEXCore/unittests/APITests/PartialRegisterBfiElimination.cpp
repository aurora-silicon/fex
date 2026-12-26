// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {
using namespace FEXCore::IR;

// Not an immediate of any ALU instruction, so that it stays an op of its own.
constexpr uint64_t LargeConstant = 0x1234'5678'9abcULL;

struct PassResult {
  fextl::vector<IROps> Before;
  fextl::vector<IROps> After;

  size_t Count(IROps Op) const {
    return std::count(After.begin(), After.end(), Op);
  }
};

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Value) {
  Ref Store = IREmit._StoreRegister(Value, OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, OpSize::i64Bit);
}

// Runs the pass on one block with the ops that Build makes.
template<typename Fn>
PassResult RunPass(Fn&& Build) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Build(IREmit);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  auto GetOps = [&] {
    fextl::vector<IROps> Ops;
    auto IR = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      Ops.push_back(IROp->Op);
    }
    return Ops;
  };

  PassResult Result;
  Result.Before = GetOps();
  CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);
  Result.After = GetOps();
  return Result;
}
} // namespace

TEST_CASE("PartialRegisterBfi - an extension stays if its upper bits are needed") {
  const auto Result = RunPass([](IREmitter& IREmit) {
    Ref Value = LoadGPR(IREmit, 0);
    StoreGPR(IREmit, 1, IREmit._Bfe(OpSize::i64Bit, 8, 0, Value));
  });

  CHECK(Result.Before == Result.After);
  CHECK(Result.Count(OP_BFE) == 1);
}

TEST_CASE("PartialRegisterBfi - an extension goes away if only its lower bits are needed") {
  const auto Result = RunPass([](IREmitter& IREmit) {
    Ref Address = LoadGPR(IREmit, 0);
    Ref Value = LoadGPR(IREmit, 1);
    IREmit._StoreMemGPR(OpSize::i8Bit, Address, IREmit._Bfe(OpSize::i64Bit, 8, 0, Value));
  });

  CHECK(Result.Count(OP_BFE) == 0);
  CHECK(Result.Count(OP_STOREMEM) == 1);
  CHECK(Result.After.size() + 1 == Result.Before.size());
}

TEST_CASE("PartialRegisterBfi - dead code goes away together with what only it used") {
  const auto BuildDeadCode = [](IREmitter& IREmit, Ref Value) {
    Ref Sum = IREmit._Add(OpSize::i64Bit, Value, IREmit._Constant(LargeConstant));
    IREmit._Not(OpSize::i64Bit, Sum);
  };

  SECTION("Behind the first extension") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      Ref Value = LoadGPR(IREmit, 0);
      Ref Extended = IREmit._Bfe(OpSize::i64Bit, 8, 0, Value);
      BuildDeadCode(IREmit, Value);
      StoreGPR(IREmit, 1, Extended);
    });

    CHECK(Result.Count(OP_CONSTANT) == 0);
    CHECK(Result.Count(OP_ADD) == 0);
    CHECK(Result.Count(OP_NOT) == 0);
    CHECK(Result.Count(OP_BFE) == 1);
    CHECK(Result.After.size() + 3 == Result.Before.size());
  }

  SECTION("Before the first extension") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      Ref Value = LoadGPR(IREmit, 0);
      BuildDeadCode(IREmit, Value);
      StoreGPR(IREmit, 1, IREmit._Bfe(OpSize::i64Bit, 8, 0, Value));
    });

    CHECK(Result.Count(OP_CONSTANT) == 0);
    CHECK(Result.Count(OP_ADD) == 0);
    CHECK(Result.Count(OP_NOT) == 0);
    CHECK(Result.Count(OP_BFE) == 1);
    CHECK(Result.After.size() + 3 == Result.Before.size());
  }

  SECTION("Not in a block without extensions, masks or insertions") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      Ref Value = LoadGPR(IREmit, 0);
      BuildDeadCode(IREmit, Value);
      StoreGPR(IREmit, 1, Value);
    });

    CHECK(Result.Before == Result.After);
  }
}

// Such an operation can set the invalid flag of the x87 status word.
TEST_CASE("PartialRegisterBfi - an x87 operation stays if nothing uses its result") {
  SECTION("Next to dead code") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      Ref Value = LoadGPR(IREmit, 0);
      Ref Extended = IREmit._Bfe(OpSize::i64Bit, 8, 0, Value);
      Ref Operand = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      IREmit._F80Div(Operand, Operand);
      IREmit._Not(OpSize::i64Bit, Value);
      StoreGPR(IREmit, 1, Extended);
    });

    CHECK(Result.Count(OP_F80DIV) == 1);
    CHECK(Result.Count(OP_LOADREGISTER) == 2);
    CHECK(Result.Count(OP_NOT) == 0);
    CHECK(Result.After.size() + 1 == Result.Before.size());
  }

  SECTION("With all bits of its operands") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      Ref Extended = IREmit._Bfe(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0));
      Ref Operand = IREmit._VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, Extended);
      IREmit._F80Div(Operand, Operand);
    });

    CHECK(Result.Before == Result.After);
    CHECK(Result.Count(OP_BFE) == 1);
  }
}

TEST_CASE("PartialRegisterBfi - a byte that is written twice is only inserted once") {
  const auto BuildInsert = [](IREmitter& IREmit, uint8_t Source) {
    Ref Old = LoadGPR(IREmit, 0);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, Old, LoadGPR(IREmit, Source)));
  };

  SECTION("In one region") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildInsert(IREmit, 1);
      BuildInsert(IREmit, 2);
    });

    CHECK(Result.Count(OP_BFI) == 1);
    CHECK(Result.Count(OP_STOREREGISTER) == 1);
    CHECK(Result.Count(OP_LOADREGISTER) == 2);
  }

  SECTION("Not across an op that can fault") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      Ref Address = LoadGPR(IREmit, 3);
      BuildInsert(IREmit, 1);
      IREmit._StoreMemGPR(OpSize::i64Bit, Address, Address);
      BuildInsert(IREmit, 2);
    });

    CHECK(Result.Before == Result.After);
    CHECK(Result.Count(OP_BFI) == 2);
  }
}

namespace {
struct MultiBlockResult {
  fextl::vector<fextl::vector<IROps>> Before;
  fextl::vector<fextl::vector<IROps>> After;

  size_t CountBlock(size_t BlockIdx, IROps Op) const {
    return std::count(After[BlockIdx].begin(), After[BlockIdx].end(), Op);
  }

  size_t CountAll(IROps Op) const {
    size_t Total = 0;
    for (const auto& B : After) {
      Total += std::count(B.begin(), B.end(), Op);
    }
    return Total;
  }
};

void EmitExit(IREmitter& IREmit) {
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());
}

template<typename Fn>
MultiBlockResult RunMultiBlockPass(uint32_t NumBlocks, Fn&& Build) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, NumBlocks, 0, 0);
  fextl::vector<OrderedNode*> Blocks;
  Blocks.reserve(NumBlocks);
  for (uint32_t i = 0; i < NumBlocks; ++i) {
    Blocks.push_back(IREmit.CreateCodeNode(i == 0, i * 16));
    if (i > 0) {
      IREmit.LinkCodeBlocks(Blocks[i - 1], Blocks[i]);
    }
  }
  Header.first->Blocks = IREmit.WrapNode(Blocks[0]);

  Build(IREmit, Blocks);

  auto Snapshot = [&] {
    fextl::vector<fextl::vector<IROps>> Out;
    Out.reserve(NumBlocks);
    auto IR = IREmit.ViewIR();
    for (OrderedNode* B : Blocks) {
      fextl::vector<IROps> Ops;
      for (auto [CodeNode, IROp] : IR.GetCode(B)) {
        Ops.push_back(IROp->Op);
      }
      Out.push_back(std::move(Ops));
    }
    return Out;
  };

  MultiBlockResult Result;
  Result.Before = Snapshot();
  CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);
  Result.After = Snapshot();
  return Result;
}
} // namespace

TEST_CASE("PartialRegisterBfi - cross-block demanded-bits eliminates Bfi across diamond") {
  // B0 -> {B1, B2} -> B3
  // B1: R0 = Bfi(64, 8, 0, R0, R1); Jump B3
  // B2: R0 = Bfi(64, 8, 0, R0, R2); Jump B3
  // B3: TestNZ i8Bit R0, R0; R0 = Constant(0); Exit
  const auto Result = RunMultiBlockPass(4, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
    IREmit.SetCurrentCodeBlock(B[0]);
    Ref Cond = LoadGPR(IREmit, 3);
    IREmit._CondJump(Cond, IREmit._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(B[1]);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 1)));
    IREmit._Jump(B[3]);

    IREmit.SetCurrentCodeBlock(B[2]);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 2)));
    IREmit._Jump(B[3]);

    IREmit.SetCurrentCodeBlock(B[3]);
    Ref Val = LoadGPR(IREmit, 0);
    IREmit._TestNZ(OpSize::i8Bit, Val, Val);
    StoreGPR(IREmit, 0, IREmit._Constant(0));
    EmitExit(IREmit);
  });

  CHECK(Result.CountBlock(1, OP_BFI) == 0);
  CHECK(Result.CountBlock(2, OP_BFI) == 0);
  CHECK(Result.CountAll(OP_BFI) == 0);
}

TEST_CASE("PartialRegisterBfi - cross-block fault barrier preserves Bfi when upper bits unknown") {
  // B0: R0 = Bfi(64, 8, 0, R0, R1); Jump B1
  // B1: StoreMem [R3], R2 (fault barrier!); R0 = Constant(0); Exit
  const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
    IREmit.SetCurrentCodeBlock(B[0]);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 1)));
    IREmit._Jump(B[1]);

    IREmit.SetCurrentCodeBlock(B[1]);
    IREmit._StoreMemGPR(OpSize::i64Bit, LoadGPR(IREmit, 2), LoadGPR(IREmit, 3));
    StoreGPR(IREmit, 0, IREmit._Constant(0));
    EmitExit(IREmit);
  });

  CHECK(Result.CountBlock(0, OP_BFI) == 1);
}

TEST_CASE("PartialRegisterBfi - GuestOpcode LeaveAtOnce vs normal metadata across blocks") {
  SECTION("Normal GuestOpcode does not block cross-block demanded-bits") {
    const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
      IREmit.SetCurrentCodeBlock(B[0]);
      IREmit._GuestOpcode(0, true, false, false, false);
      StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 1)));
      IREmit._Jump(B[1]);

      IREmit.SetCurrentCodeBlock(B[1]);
      IREmit._GuestOpcode(4, true, false, false, false);
      Ref Val = LoadGPR(IREmit, 0);
      IREmit._TestNZ(OpSize::i8Bit, Val, Val);
      StoreGPR(IREmit, 0, IREmit._Constant(0));
      EmitExit(IREmit);
    });

    CHECK(Result.CountBlock(0, OP_BFI) == 0);
  }

  SECTION("LeaveAtOnce GuestOpcode blocks cross-block demanded-bits") {
    const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
      IREmit.SetCurrentCodeBlock(B[0]);
      StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 1)));
      IREmit._Jump(B[1]);

      IREmit.SetCurrentCodeBlock(B[1]);
      IREmit._GuestOpcode(4, true, false, true, false);
      StoreGPR(IREmit, 0, IREmit._Constant(0));
      EmitExit(IREmit);
    });

    CHECK(Result.CountBlock(0, OP_BFI) == 1);
  }
}

TEST_CASE("PartialRegisterBfi - cross-block Known-Zero loop fixed-point") {
  SECTION("Zeroed preheader eliminates loop Bfi from byte LoadMem") {
    // B0 (preheader): R0 = 0; Jump B1
    // B1 (loop): %b = LoadMem i8Bit [R3]; R0 = Bfi(64, 8, 0, R0, %b); R4 = Add R4, R0; CondJump B1/B2
    // B2 (exit): Exit
    const auto Result = RunMultiBlockPass(3, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
      IREmit.SetCurrentCodeBlock(B[0]);
      StoreGPR(IREmit, 0, IREmit._Constant(0));
      IREmit._Jump(B[1]);

      IREmit.SetCurrentCodeBlock(B[1]);
      Ref Byte = IREmit._LoadMem(RegClass::GPR, OpSize::i8Bit, LoadGPR(IREmit, 3), IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Merged = IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), Byte);
      StoreGPR(IREmit, 0, Merged);
      StoreGPR(IREmit, 4, IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 4), Merged));
      Ref Cnt = IREmit._Sub(OpSize::i64Bit, LoadGPR(IREmit, 1), IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, Cnt);
      IREmit._CondJump(Cnt, IREmit._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(B[2]);
      EmitExit(IREmit);
    });

    CHECK(Result.CountBlock(1, OP_BFI) == 0);
  }

  SECTION("Dirty upper bits in preheader preserve loop Bfi") {
    const auto Result = RunMultiBlockPass(3, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
      IREmit.SetCurrentCodeBlock(B[0]);
      StoreGPR(IREmit, 0, IREmit._Constant(0xDEAD'BEEF'0000'0000ULL));
      IREmit._Jump(B[1]);

      IREmit.SetCurrentCodeBlock(B[1]);
      Ref Byte = IREmit._LoadMem(RegClass::GPR, OpSize::i8Bit, LoadGPR(IREmit, 3), IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Merged = IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), Byte);
      StoreGPR(IREmit, 0, Merged);
      Ref Cnt = IREmit._Sub(OpSize::i64Bit, LoadGPR(IREmit, 1), IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, Cnt);
      IREmit._CondJump(Cnt, IREmit._InlineConstant(0), B[1], B[2], CondClass::NEQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(B[2]);
      EmitExit(IREmit);
    });

    CHECK(Result.CountBlock(1, OP_BFI) == 1);
  }
}

TEST_CASE("PartialRegisterBfi - cross-block Known-Zero eliminates redundant Bfe, Sbfe, and And") {
  SECTION("And with 0x7f clears upper bits and bit 7, eliminating Bfe, Sbfe, and And") {
    const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
      IREmit.SetCurrentCodeBlock(B[0]);
      StoreGPR(IREmit, 0, IREmit._And(OpSize::i64Bit, LoadGPR(IREmit, 1), IREmit._InlineConstant(0x7F)));
      IREmit._Jump(B[1]);

      IREmit.SetCurrentCodeBlock(B[1]);
      Ref V = LoadGPR(IREmit, 0);
      StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, V));
      StoreGPR(IREmit, 3, IREmit._Sbfe(OpSize::i64Bit, 8, 0, V));
      StoreGPR(IREmit, 4, IREmit._And(OpSize::i64Bit, V, IREmit._InlineConstant(0xFF)));
      EmitExit(IREmit);
    });

    CHECK(Result.CountBlock(1, OP_BFE) == 0);
    CHECK(Result.CountBlock(1, OP_SBFE) == 0);
    CHECK(Result.CountBlock(1, OP_AND) == 0);
  }

  SECTION("And with 0xff eliminates Bfe but preserves Sbfe since sign bit 7 is unknown") {
    const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
      IREmit.SetCurrentCodeBlock(B[0]);
      StoreGPR(IREmit, 0, IREmit._And(OpSize::i64Bit, LoadGPR(IREmit, 1), IREmit._InlineConstant(0xFF)));
      IREmit._Jump(B[1]);

      IREmit.SetCurrentCodeBlock(B[1]);
      Ref V = LoadGPR(IREmit, 0);
      StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, V));
      StoreGPR(IREmit, 3, IREmit._Sbfe(OpSize::i64Bit, 8, 0, V));
      EmitExit(IREmit);
    });

    CHECK(Result.CountBlock(1, OP_BFE) == 0);
    CHECK(Result.CountBlock(1, OP_SBFE) == 1);
  }
}

TEST_CASE("PartialRegisterBfi - cross-block dead StoreRegister of Bfi is eliminated") {
  // B0: R0 = Bfi(64, 8, 0, R0, R1); Jump B1
  // B1: R0 = LoadGPR(2); Exit
  const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
    IREmit.SetCurrentCodeBlock(B[0]);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 1)));
    IREmit._Jump(B[1]);

    IREmit.SetCurrentCodeBlock(B[1]);
    StoreGPR(IREmit, 0, LoadGPR(IREmit, 2));
    EmitExit(IREmit);
  });

  CHECK(Result.CountBlock(0, OP_BFI) == 0);
  CHECK(Result.CountBlock(0, OP_STOREREGISTER) == 0);
}

TEST_CASE("PartialRegisterBfi - two-phase separation prevents eliminating both producer Bfi and consumer Bfe") {
  // B0: R0 = Bfi(64, 8, 0, R0, R1); Jump B1 (R0 upper bits are NOT known zero!)
  // B1: R2 = Bfe(64, 8, 0, R0); R0 = Constant(0); Exit (R2 is live-out!)
  // Pass A cannot eliminate Bfe(R0) because R0's upper bits are not known zero.
  // Pass B sees Bfe only demands low 8 bits of R0 and R0 is overwritten by Constant(0),
  // so Pass B eliminates Bfi in B0 while preserving Bfe in B1 (R2 still gets zero-extended low 8 bits of R1).
  const auto Result = RunMultiBlockPass(2, [](IREmitter& IREmit, const fextl::vector<OrderedNode*>& B) {
    IREmit.SetCurrentCodeBlock(B[0]);
    StoreGPR(IREmit, 0, IREmit._Bfi(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0), LoadGPR(IREmit, 1)));
    IREmit._Jump(B[1]);

    IREmit.SetCurrentCodeBlock(B[1]);
    StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0)));
    StoreGPR(IREmit, 0, IREmit._Constant(0));
    EmitExit(IREmit);
  });

  CHECK(Result.CountBlock(0, OP_BFI) == 0);
  CHECK(Result.CountBlock(1, OP_BFE) == 1);
}
