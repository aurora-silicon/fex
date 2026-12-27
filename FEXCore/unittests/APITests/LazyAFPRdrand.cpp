// SPDX-License-Identifier: MIT
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include "Interface/IR/IREmitter.h"

#include <catch2/catch_test_macros.hpp>

using namespace FEXCore::IR;
using namespace FEXCore::CPU;

TEST_CASE("LazyAFP can move the first FP guard past RDRAND and RDSEED to the loop preheader") {
  using Effect = LazyAFPAnalysis::Effect;
  CHECK(ClassifyLazyAFP(OP_RDRAND) == Effect::None);
  CHECK(LazyAFPOps[OP_RDRAND].Effect == Effect::None);

  for (bool Reseed : {false, true}) {
    for (bool Clobber : {false, true}) {
      CAPTURE(Reseed, Clobber);
      FEXCore::Utils::PooledAllocatorMalloc Alloc;
      IREmitter Emit(Alloc, false);
      Emit.ReownOrClaimBuffer();
      auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Entry = Emit.CreateCodeNode(true);
      auto Loop = Emit.CreateCodeNode(false);
      auto Exit = Emit.CreateCodeNode(false);
      Emit.LinkCodeBlocks(Entry, Loop);
      Emit.LinkCodeBlocks(Loop, Exit);
      Header.first->Blocks = Emit.WrapNode(Entry);

      Emit.SetCurrentCodeBlock(Entry);
      Emit._Jump(Loop);
      Emit.SetCurrentCodeBlock(Loop);
      Emit._RDRAND(Reseed);
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      if (Clobber) {
        Emit._ProcessorID();
      }
      Ref Condition = Emit._RDRAND(Reseed);
      Emit._CondJump(Condition, Emit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);
      Emit.SetCurrentCodeBlock(Exit);
      Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

      LazyAFPAnalysis Out;
      AnalyzeLazyAFP(Emit.ViewIR(), [](uint32_t) { return true; }, Out);
      CHECK(Out.EnsuredAtEntry[1] == !Clobber);
      CHECK(Out.EnsuredAtEntry[2] == !Clobber);
      AnalyzeLazyAFP(Emit.ViewIR(), [](uint32_t ID) { return ID != 1; }, Out);
      CHECK_FALSE(Out.EnsuredAtEntry[1]);
    }
  }
}
