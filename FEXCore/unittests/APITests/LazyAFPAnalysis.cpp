// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <cstdint>

using namespace FEXCore::IR;
using FEXCore::CPU::AnalyzeLazyAFP;
using FEXCore::CPU::ClassifyLazyAFP;
using FEXCore::CPU::LazyAFPAnalysis;

namespace {
struct BlockSpec {
  bool EntryPoint;
  const char* Ops; ///< f: floating point, d: disables AFP, 8: F80 fallback, w: F80CVTTo, W: F80CVTToInt, p: PCMPSTR fallback, i: other work
  int Taken;       ///< Target of a conditional jump, or -1
  int Next;        ///< Where it continues, or -1 to leave the multiblock
};

fextl::vector<uint8_t> Analyze(const fextl::vector<BlockSpec>& Specs, uint32_t NotAssumable = ~0U) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  Emit.ReownOrClaimBuffer();
  auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
  fextl::vector<Ref> Blocks;
  for (const auto& Spec : Specs) {
    auto Block = Emit.CreateCodeNode(Spec.EntryPoint);
    if (!Blocks.empty()) {
      Emit.LinkCodeBlocks(Blocks.back(), Block);
    }
    Blocks.push_back(Block);
  }
  Header.first->Blocks = Emit.WrapNode(Blocks[0]);

  for (size_t i = 0; i < Specs.size(); ++i) {
    Emit.SetCurrentCodeBlock(Blocks[i]);
    for (const char* Op = Specs[i].Ops; *Op; ++Op) {
      if (*Op == 'f') {
        Ref Value = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Value, Value);
      } else if (*Op == 'd') {
        Emit._ProcessorID();
      } else if (*Op == '8') {
        Ref Value = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Emit._F80Add(Value, Value);
      } else if (*Op == 'w') {
        Ref Value = Emit._LoadRegister(0, RegClass::FPR, OpSize::i32Bit);
        Emit._F80CVTTo(Value, OpSize::i32Bit);
      } else if (*Op == 'W') {
        Ref Value = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
        Emit._F80CVTToInt(Value, OpSize::i32Bit);
      } else if (*Op == 'p') {
        Ref Value = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Emit._VPCMPISTRX(Value, Value, 0);
      } else {
        Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      }
    }
    if (Specs[i].Taken >= 0) {
      Ref Value = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._CondJump(Value, Emit._InlineConstant(0), Blocks[Specs[i].Taken], Blocks[Specs[i].Next], CondClass::NEQ, OpSize::i64Bit);
    } else if (Specs[i].Next >= 0) {
      Emit._Jump(Blocks[Specs[i].Next]);
    } else {
      Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    }
  }

  LazyAFPAnalysis Out;
  AnalyzeLazyAFP(Emit.ViewIR(), [&](uint32_t ID) { return ID != NotAssumable; }, Out);
  return Out.EnsuredAtEntry;
}
using Result = fextl::vector<uint8_t>;
} // namespace

TEST_CASE("LazyAFP - the check moves out of a loop") {
  CHECK(Analyze({{true, "i", -1, 1}, {false, "f", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 1});
  // Behind a jump around the loop.
  CHECK(Analyze({{true, "i", 2, 1}, {false, "if", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 0});
  // Two loops in each other, and a block without floating point at the end of the outer loop.
  CHECK(Analyze({{true, "i", -1, 1}, {false, "i", -1, 2}, {false, "f", 2, 3}, {false, "i", 1, 4}, {false, "", -1, -1}}) == Result {0, 1, 1, 1, 1});
}

TEST_CASE("LazyAFP - no path gets another check") {
  // Floating point on only one of the paths through the loop.
  CHECK(Analyze({{true, "i", -1, 1}, {false, "i", 3, 2}, {false, "f", -1, 3}, {false, "i", 1, 4}, {false, "", -1, -1}}) == Result {0, 0, 1, 0, 0});
  // The taken path leads to the loop, and the other one doesn't need it.
  CHECK(Analyze({{true, "i", 1, 2}, {false, "f", 1, 2}, {false, "i", -1, -1}}) == Result {0, 0, 0});
}

TEST_CASE("LazyAFP - blocks that can start with AFP disabled") {
  // The loop ends with a call out of the JIT, and leaving the loop doesn't need AFP.
  CHECK(Analyze({{true, "i", -1, 1}, {false, "fd", 1, 2}, {false, "i", -1, -1}}) == Result {0, 0, 0});
  // A call before the first use.
  CHECK(Analyze({{true, "f", -1, 1}, {false, "df", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 1});
  // The loop is entered from outside, for example as the return target of a call.
  CHECK(Analyze({{true, "f", -1, 1}, {true, "f", 1, 2}, {false, "f", -1, -1}}) == Result {0, 0, 1});
  // The caller rules a block out.
  CHECK(Analyze({{true, "f", -1, 1}, {false, "f", 1, 2}, {false, "f", -1, -1}}, 1) == Result {0, 0, 1});
  // F80 and PCMPSTR fallbacks call out via ABIHandlers, disabling AFP.
  CHECK(Analyze({{true, "i", -1, 1}, {false, "f8", 1, 2}, {false, "i", -1, -1}}) == Result {0, 0, 0});
  CHECK(Analyze({{true, "i", -1, 1}, {false, "fp", 1, 2}, {false, "i", -1, -1}}) == Result {0, 0, 0});
  // Floating-point op after an F80/PCMPSTR fallback re-enables AFP for successors.
  CHECK(Analyze({{true, "f", -1, 1}, {false, "8f", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 1});
  CHECK(Analyze({{true, "f", -1, 1}, {false, "pf", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 1});
  // Inline extF80 widening helpers preserve AFP across loop entries and backedges.
  CHECK(Analyze({{true, "i", 2, 1}, {false, "wf", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 0});
  CHECK(Analyze({{true, "i", 2, 1}, {false, "Wf", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 0});
  CHECK(Analyze({{true, "i", -1, 1}, {false, "fw", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 1});
  CHECK(Analyze({{true, "i", -1, 1}, {false, "fW", 1, 2}, {false, "i", -1, -1}}) == Result {0, 1, 1});
}

TEST_CASE("LazyAFP - ClassifyLazyAFP covers fallback and AFP-requiring ops") {
  using Effect = LazyAFPAnalysis::Effect;

  for (IROps Op :
       {OP_F80ADD,     OP_F80ATAN,    OP_F80BCDLOAD, OP_F80BCDSTORE,    OP_F80CMP,       OP_F80COS,     OP_F80CVT,        OP_F80CVTINT,
        OP_F80DIV,     OP_F80F2XM1,   OP_F80FPREM,   OP_F80FPREM1,      OP_F80FYL2X,     OP_F80FYL2XP1, OP_F80MUL,        OP_F80ROUND,
        OP_F80SCALE,   OP_F80SIN,     OP_F80SINCOS,  OP_F80SQRT,        OP_F80SUB,       OP_F80TAN,     OP_F80XTRACT_EXP, OP_F80XTRACT_SIG,
        OP_VPCMPESTRX, OP_VPCMPISTRX, OP_SYSCALL,    OP_CALLBACKRETURN, OP_EXITFUNCTION, OP_BREAK}) {
    CHECK(ClassifyLazyAFP(Op) == Effect::Disables);
  }

  for (IROps Op : {OP_F80CVTTO, OP_F80CVTTOINT}) {
    CHECK(ClassifyLazyAFP(Op) == Effect::None);
  }

  for (IROps Op : {OP_PUSHROUNDINGMODE, OP_VBFCVTN, OP_VBFCVTN2, OP_VFABS, OP_VFNEG, OP_VFRECPPRECISION, OP_VFRSQRTPRECISION,
                   OP_FLOAT_FROMGPR_S, OP_VECTOR_STOF, OP_FCMP}) {
    CHECK(ClassifyLazyAFP(Op) == Effect::Needs);
  }

  for (IROps Op : {OP_FLOAT_TOGPR_ZS, OP_VECTOR_FTOZS}) {
    CHECK(ClassifyLazyAFP(Op) == Effect::None);
  }
}

TEST_CASE("LazyAFP - Vector_FToZS only requires AFP for scalar-in-vector and 256-bit forms") {
  auto RunWithFToZS = [](OpSize VecSize, OpSize ElemSize) -> Result {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto B0 = Emit.CreateCodeNode(true);
    auto B1 = Emit.CreateCodeNode(false);
    auto B2 = Emit.CreateCodeNode(false);
    Emit.LinkCodeBlocks(B0, B1);
    Emit.LinkCodeBlocks(B1, B2);
    Header.first->Blocks = Emit.WrapNode(B0);

    Emit.SetCurrentCodeBlock(B0);
    Emit._Jump(B1);

    Emit.SetCurrentCodeBlock(B1);
    Ref Value = Emit._LoadRegister(0, RegClass::FPR, VecSize);
    Emit._Vector_FToZS(VecSize, ElemSize, Value);
    Emit._Jump(B2);

    Emit.SetCurrentCodeBlock(B2);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    LazyAFPAnalysis Out;
    AnalyzeLazyAFP(Emit.ViewIR(), [](uint32_t) { return true; }, Out);
    return Out.EnsuredAtEntry;
  };

  // Packed 64/128-bit NEON forms do not require AFP, so B2 does not assume AFP enabled.
  CHECK(RunWithFToZS(OpSize::i128Bit, OpSize::i32Bit) == Result {0, 0, 0});
  CHECK(RunWithFToZS(OpSize::i128Bit, OpSize::i64Bit) == Result {0, 0, 0});
  CHECK(RunWithFToZS(OpSize::i64Bit, OpSize::i32Bit) == Result {0, 0, 0});
  // Scalar-in-vector (FPCR.NEP=1) and unverified SVE256 forms retain Effect::Needs,
  // hoisting the check out of B1 into the unconditional predecessor B0.
  CHECK(RunWithFToZS(OpSize::i128Bit, OpSize::i32Bit) != RunWithFToZS(OpSize::i32Bit, OpSize::i32Bit));
  CHECK(RunWithFToZS(OpSize::i32Bit, OpSize::i32Bit) == Result {0, 1, 1});
  CHECK(RunWithFToZS(OpSize::i64Bit, OpSize::i64Bit) == Result {0, 1, 1});
  CHECK(RunWithFToZS(OpSize::i256Bit, OpSize::i32Bit) == Result {0, 1, 1});
}
