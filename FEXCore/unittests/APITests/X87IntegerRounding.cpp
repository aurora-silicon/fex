// SPDX-License-Identifier: MIT
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"

#include <catch2/catch_test_macros.hpp>

namespace {
using namespace FEXCore::IR;

struct RoundingBlock {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter Emit {Allocator, false};
  Ref Block;
  Ref Addr;

  RoundingBlock() {
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 1, 0);
    Header.first->HasX87 = true;
    Block = Emit.CreateCodeNode();
    Emit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = Emit.WrapNode(Block);
    Addr = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  }

  Ref Round(Ref Input) {
    return Emit._Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, Input, RoundMode::Host);
  }

  void Run() {
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    CreateX87RoundingModeEliminationPass()->Run(&Emit);
  }

  size_t Count(IROps Op) {
    size_t Count = 0;
    auto IR = Emit.ViewIR();
    for (auto [Node, Header] : IR.GetCode(Block)) {
      Count += Header->Op == Op;
    }
    return Count;
  }
};

TEST_CASE("x87 FILD round trips preserve the width, address and ordering of aliased stores") {
  for (auto Width : {OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit}) {
    for (auto StoreWidth : {OpSize::i16Bit, OpSize::i32Bit}) {
      RoundingBlock B;
      auto& E = B.Emit;
      Ref Input = E._LoadMemGPR(Width, B.Addr);
      if (Width == OpSize::i16Bit) {
        Input = E._Sbfe(OpSize::i64Bit, 16, 0, Input);
      }
      Ref FP = E._Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i32Bit ? Width : OpSize::i64Bit, Input);
      auto Integer = E._Float_ToGPR_ZS(StoreWidth == OpSize::i32Bit ? StoreWidth : OpSize::i64Bit, OpSize::i64Bit, B.Round(FP));
      auto Store = E._StoreMemTSO(RegClass::GPR, StoreWidth, Integer, B.Addr, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      B.Run();

      CHECK(B.Count(OP_VECTOR_FTOI) == 0);
      CHECK(B.Count(OP_STOREMEMTSO) == 1);
      CHECK(Store.first->Header.Size == StoreWidth);
      CHECK(Store.first->Addr == E.WrapNode(B.Addr));
      // A qword can lose precision or overflow the FCVTZS destination.
      CHECK(Store.first->Value == E.WrapNode(Width == OpSize::i64Bit ? Integer.Node : Input));
      CHECK(Integer.first->Scalar == E.WrapNode(FP));
    }
  }
}

TEST_CASE("x87 integer to float rounds at the narrowing site and keeps live doubles") {
  for (bool KeepDouble : {false, true}) {
    RoundingBlock B;
    auto& E = B.Emit;
    Ref Input = E._LoadMemGPR(OpSize::i32Bit, B.Addr);
    Ref FP = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i32Bit, Input);
    Ref Mode = E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
    Ref Change = E._SetRoundingMode(Mode, false, Mode);
    Ref Narrow = E._Float_FToF(OpSize::i32Bit, OpSize::i64Bit, FP);
    auto Store = E._StoreMemFPR(OpSize::i32Bit, B.Addr, Narrow);
    if (KeepDouble) {
      E._StoreMemFPR(OpSize::i64Bit, B.Addr, FP);
    }
    E._SetRoundingMode(Input, false, Input);
    B.Run();

    CHECK(B.Count(OP_SETROUNDINGMODE) == 2);
    if (KeepDouble) {
      CHECK(Store.first->Value == E.WrapNode(Narrow));
    } else {
      auto IR = E.ViewIR();
      const auto* Converted = IR.GetOp<IROp_Header>(Store.first->Value);
      REQUIRE(Converted->Op == OP_FLOAT_FROMGPR_S);
      CHECK(Converted->Size == OpSize::i32Bit);
      CHECK(Converted->C<IROp_Float_FromGPR_S>()->Src == E.WrapNode(Input));
      CHECK(IR.GetNode(Store.first->Value)->Header.Previous == E.WrapNode(Change));
    }
  }
}

TEST_CASE("x87 FRNDINT and FIST share one dynamic rounding only for the same input and mode") {
  RoundingBlock B;
  auto& E = B.Emit;
  Ref FP = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
  Ref Other = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
  Ref First = E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
  Ref Second = E._LoadRegister(2, RegClass::GPR, OpSize::i32Bit);
  E._SetRoundingMode(First, false, First);
  auto Boundary = E._GuestOpcode(1);
  auto A = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(B.Round(FP)));
  auto Same = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(FP));
  auto Different = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(Other));
  E._SetRoundingMode(Second, false, Second);
  auto Next = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(FP));
  E._SetRoundingMode(First, false, First);
  B.Run();

  CHECK(Boundary.first->RoundingInFCW);
  CHECK(B.Count(OP_SETROUNDINGMODE) == 1);
  CHECK(B.Count(OP_FLOAT_F64TOIWITHMODE) == 3);
  CHECK(A.first->Scalar == Same.first->Scalar);
  CHECK(A.first->Scalar != Different.first->Scalar);
  CHECK(A.first->Scalar != Next.first->Scalar);
  auto IR = E.ViewIR();
  CHECK(IR.GetOp<IROp_Float_F64ToIWithMode>(A.first->Scalar)->RoundMode == E.WrapNode(First));
  CHECK(IR.GetOp<IROp_Float_F64ToIWithMode>(Next.first->Scalar)->RoundMode == E.WrapNode(Second));
}
} // namespace
