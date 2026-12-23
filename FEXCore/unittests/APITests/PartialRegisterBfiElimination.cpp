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

  SECTION("Not in a block without extensions, masks, insertions or overwritten copies") {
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

TEST_CASE("PartialRegisterBfi - a copy goes away if the same region overwrites it") {
  SECTION("In one region") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Count(OP_STOREREGISTER) == 1);
    CHECK(Result.Count(OP_LOADREGISTER) == 1);
    CHECK(Result.Count(OP_NOT) == 1);
  }

  SECTION("Not if nothing overwrites it") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 2, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Before == Result.After);
  }

  SECTION("Not across an op that can fault") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      Ref Address = LoadGPR(IREmit, 3);
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      IREmit._StoreMemGPR(OpSize::i64Bit, Address, Address);
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Before == Result.After);
  }

  SECTION("In each region on its own") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      Ref Address = LoadGPR(IREmit, 3);
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
      IREmit._StoreMemGPR(OpSize::i64Bit, Address, Address);
      StoreGPR(IREmit, 2, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 2, IREmit._Neg(OpSize::i64Bit, LoadGPR(IREmit, 2)));
    });

    CHECK(Result.Count(OP_STOREREGISTER) == 2);
    CHECK(Result.Count(OP_LOADREGISTER) == 3);
    CHECK(Result.Count(OP_NOT) == 1);
    CHECK(Result.Count(OP_NEG) == 1);
  }

  SECTION("Not if the original is overwritten before the last use") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 0, IREmit._Neg(OpSize::i64Bit, LoadGPR(IREmit, 2)));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Before == Result.After);
  }

  SECTION("Not if the value is still used after that") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      Ref Address = LoadGPR(IREmit, 3);
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      Ref Value = LoadGPR(IREmit, 1);
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, Value));
      IREmit._StoreMemGPR(OpSize::i64Bit, Address, Value);
    });

    CHECK(Result.Before == Result.After);
  }

  SECTION("A copy of a copy") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 2, LoadGPR(IREmit, 1));
      StoreGPR(IREmit, 2, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 2)));
      StoreGPR(IREmit, 1, IREmit._Neg(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Count(OP_STOREREGISTER) == 2);
    CHECK(Result.Count(OP_LOADREGISTER) == 2);
  }

  SECTION("Next to a load of the original") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      Ref Original = LoadGPR(IREmit, 0);
      StoreGPR(IREmit, 1, IREmit._Mul(OpSize::i64Bit, Original, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Count(OP_STOREREGISTER) == 1);
    CHECK(Result.Count(OP_LOADREGISTER) == 1);
  }

  SECTION("In front of an extension that stays") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      Ref Address = LoadGPR(IREmit, 3);
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
      IREmit._StoreMemGPR(OpSize::i64Bit, Address, Address);
      StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 4)));
    });

    CHECK(Result.Count(OP_STOREREGISTER) == 2);
    CHECK(Result.Count(OP_LOADREGISTER) == 3);
    CHECK(Result.Count(OP_BFE) == 1);
  }

  SECTION("With an extension that stays in between") {
    const auto Result = RunPass([](IREmitter& IREmit) {
      StoreGPR(IREmit, 1, LoadGPR(IREmit, 0));
      StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 4)));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Count(OP_STOREREGISTER) == 2);
    CHECK(Result.Count(OP_LOADREGISTER) == 2);
    CHECK(Result.Count(OP_BFE) == 1);
  }
}

TEST_CASE("PartialRegisterBfi - an extension goes away if the stored value is that narrow already") {
  const auto Result = RunPass([](IREmitter& IREmit) {
    StoreGPR(IREmit, 1, IREmit._Lshr(OpSize::i32Bit, LoadGPR(IREmit, 0), IREmit._InlineConstant(24)));
    StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 1)));
  });

  CHECK(Result.Count(OP_BFE) == 0);
  CHECK(Result.Count(OP_LSHR) == 1);
  CHECK(Result.Count(OP_STOREREGISTER) == 2);
}

TEST_CASE("PartialRegisterBfi - a 32-bit copy only goes away if nothing reads its upper half") {
  const auto BuildCopy = [](IREmitter& IREmit) {
    StoreGPR(IREmit, 1, IREmit._Bfe(OpSize::i64Bit, 32, 0, LoadGPR(IREmit, 0)));
  };

  SECTION("32-bit reader") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildCopy(IREmit);
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i32Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Count(OP_BFE) == 0);
    CHECK(Result.Count(OP_STOREREGISTER) == 1);
    CHECK(Result.Count(OP_LOADREGISTER) == 1);
  }

  SECTION("64-bit reader") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildCopy(IREmit);
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Before == Result.After);
  }
}

TEST_CASE("PartialRegisterBfi - a store goes away if nothing reads it before the next one") {
  // The extension has to stay. It is only here because the pass skips blocks without one.
  const auto BuildExtension = [](IREmitter& IREmit) {
    StoreGPR(IREmit, 2, IREmit._Bfe(OpSize::i64Bit, 8, 0, LoadGPR(IREmit, 0)));
  };

  SECTION("No reader") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildExtension(IREmit);
      StoreGPR(IREmit, 1, IREmit._Constant(LargeConstant));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 0)));
    });

    CHECK(Result.Count(OP_CONSTANT) == 0);
    CHECK(Result.Count(OP_STOREREGISTER) == 2);
    CHECK(Result.Count(OP_BFE) == 1);
  }

  SECTION("The only reader is dead code") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildExtension(IREmit);
      StoreGPR(IREmit, 1, IREmit._Constant(LargeConstant));
      IREmit._Neg(OpSize::i64Bit, LoadGPR(IREmit, 1));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 0)));
    });

    CHECK(Result.Count(OP_NEG) == 0);
    CHECK(Result.Count(OP_CONSTANT) == 0);
    CHECK(Result.Count(OP_STOREREGISTER) == 2);
    CHECK(Result.Count(OP_BFE) == 1);
  }

  SECTION("Not with a reader") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildExtension(IREmit);
      StoreGPR(IREmit, 1, IREmit._Constant(LargeConstant));
      StoreGPR(IREmit, 1, IREmit._Not(OpSize::i64Bit, LoadGPR(IREmit, 1)));
    });

    CHECK(Result.Before == Result.After);
  }
}

TEST_CASE("PartialRegisterBfi - a zero extension goes away if the register has a narrow value") {
  const auto BuildNarrow = [](IREmitter& IREmit, uint8_t Reg) {
    StoreGPR(IREmit, Reg, IREmit._Add(OpSize::i32Bit, LoadGPR(IREmit, 0), LoadGPR(IREmit, 2)));
  };
  const auto BuildExtension = [](IREmitter& IREmit, uint8_t Source) {
    StoreGPR(IREmit, 3, IREmit._Bfe(OpSize::i64Bit, 32, 0, LoadGPR(IREmit, Source)));
  };

  SECTION("Straight from the register") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildNarrow(IREmit, 1);
      BuildExtension(IREmit, 1);
    });

    CHECK(Result.Count(OP_BFE) == 0);
    CHECK(Result.After.size() + 1 == Result.Before.size());
  }

  SECTION("Through another register") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      BuildNarrow(IREmit, 1);
      StoreGPR(IREmit, 4, LoadGPR(IREmit, 1));
      BuildExtension(IREmit, 4);
    });

    CHECK(Result.Count(OP_BFE) == 0);
    CHECK(Result.After.size() + 1 == Result.Before.size());
  }

  SECTION("Not across an op that can fault") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      Ref Address = LoadGPR(IREmit, 5);
      BuildNarrow(IREmit, 1);
      IREmit._StoreMemGPR(OpSize::i64Bit, Address, Address);
      BuildExtension(IREmit, 1);
    });

    CHECK(Result.Before == Result.After);
  }

  SECTION("Not if the register was read before that") {
    const auto Result = RunPass([&](IREmitter& IREmit) {
      Ref Old = LoadGPR(IREmit, 1);
      BuildNarrow(IREmit, 1);
      StoreGPR(IREmit, 3, IREmit._Bfe(OpSize::i64Bit, 32, 0, Old));
    });

    CHECK(Result.Before == Result.After);
  }
}
