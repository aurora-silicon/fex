// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using namespace FEXCore::IR;

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Value, OpSize Size = OpSize::i64Bit) {
  Ref Store = IREmit._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg, OpSize Size = OpSize::i64Bit) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, Size);
}

struct LoopTestResult {
  uint32_t BlocksBefore = 0;
  uint32_t BlocksAfter = 0;
  fextl::vector<IROps> GuardOps;
  fextl::vector<IROps> UnrolledOps;
  fextl::vector<IROps> EpilogueOps;
  bool CondSubHasInlineConst = false;
  bool CondSubHasMaterializedConst = false;
  uint64_t GuardCondSubConst = 0;
  bool HasGuardCondSubConst = false;
  uint64_t GuardSubOrAddConst = 0;
  bool HasGuardSubOrAddConst = false;
  uint64_t EpilogueIVStep = 0;
  uint64_t UnrolledFoldedIVStep = 0;

  bool WasUnrolled() const {
    return BlocksAfter == BlocksBefore + 2;
  }

  uint32_t UnrollFactor() const {
    if (!WasUnrolled()) {
      return 1;
    }
    const size_t EpiStores = Count(EpilogueOps, OP_STOREREGISTER);
    const size_t UnrStores = Count(UnrolledOps, OP_STOREREGISTER);
    if (EpiStores > 0 && UnrStores > EpiStores && (UnrStores % EpiStores) == 0) {
      return static_cast<uint32_t>(UnrStores / EpiStores);
    }
    // Fault-free linear IV folding collapses K StoreRegister updates into 1 final update of K*Step.
    if (EpilogueIVStep > 0 && UnrolledFoldedIVStep > 0 && (UnrolledFoldedIVStep % EpilogueIVStep) == 0) {
      return static_cast<uint32_t>(UnrolledFoldedIVStep / EpilogueIVStep);
    }
    return 0;
  }

  static size_t Count(const fextl::vector<IROps>& Ops, IROps Op) {
    return static_cast<size_t>(std::count(Ops.begin(), Ops.end(), Op));
  }
};

struct LoopRunOptions {
  bool APFLG = false;
  bool RunRFCE = false;
  uint32_t LoopGuestOffset = 0x10;
  bool KillAllFlagsInExit = false;
  bool KillCFInExit = false;
  bool ExitViaJumpHop = false;
  bool SharedExit = false;
};

void EmitLiveDecFixup(IREmitter& IREmit, uint8_t IVReg = 1, OpSize Size = OpSize::i64Bit) {
  Ref Acc = LoadGPR(IREmit, 0, Size);
  Ref One = IREmit._InlineConstant(1);
  Ref NewAcc = IREmit._AddWithFlags(Size, Acc, One);
  IREmit._StorePF(NewAcc, Size);
  IREmit._StoreAF(NewAcc, Size);
  StoreGPR(IREmit, 0, NewAcc, Size);

  Ref OldNZCV = IREmit._LoadNZCV();
  Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
  Ref IV = LoadGPR(IREmit, IVReg, Size);
  Ref NewIV = IREmit._SubWithFlags(Size, IV, One);
  IREmit._StorePF(NewIV, Size);
  IREmit._StoreAF(NewIV, Size);
  IREmit._RmifNZCV(SavedCF, 0, 0b0010);
  StoreGPR(IREmit, IVReg, NewIV, Size);
}

void EmitMediumPadding(IREmitter& IREmit, uint32_t ExtraOps = 18, OpSize Size = OpSize::i64Bit) {
  Ref Acc = LoadGPR(IREmit, 0, Size);
  for (uint32_t i = 0; i < ExtraOps; ++i) {
    Acc = IREmit._Add(Size, Acc, IREmit._InlineConstant(1));
  }
  StoreGPR(IREmit, 0, Acc, Size);
}

template<typename BuildBodyFn>
LoopTestResult RunOnLoop(BuildBodyFn&& BuildLoopBody, LoopRunOptions Opts = {}) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
  auto Preheader = IREmit.CreateCodeNode(/*EntryPoint=*/true, 0);
  auto Loop = IREmit.CreateCodeNode(/*EntryPoint=*/false, Opts.LoopGuestOffset);
  auto Exit = IREmit.CreateCodeNode(/*EntryPoint=*/false, 0x80);

  Header.first->Blocks = IREmit.WrapNode(Preheader);
  IREmit.LinkCodeBlocks(Preheader, Loop);
  IREmit.LinkCodeBlocks(Loop, Exit);

  IREmit.SetCurrentCodeBlock(Preheader);
  IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Preheader.first->Begin));
  if (Opts.SharedExit) {
    Ref IV = LoadGPR(IREmit, 1);
    IREmit._CondJump(IV, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);
  } else {
    IREmit._Jump(Loop);
  }

  IREmit.SetCurrentCodeBlock(Loop);
  IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Loop.first->Begin));
  BuildLoopBody(IREmit, Loop.Node, Exit.Node);

  auto PopulateExit = [&](Ref ExitNode) {
    IREmit.SetCurrentCodeBlock(ExitNode);
    IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(IREmit.ViewIR().GetOp<IROp_CodeBlock>(ExitNode)->Begin));
    if (Opts.KillAllFlagsInExit) {
      Ref A = LoadGPR(IREmit, 0);
      Ref B = LoadGPR(IREmit, 2);
      Ref Sum = IREmit._AddWithFlags(OpSize::i64Bit, A, B);
      IREmit._StorePF(Sum, OpSize::i64Bit);
      IREmit._StoreAF(Sum, OpSize::i64Bit);
      StoreGPR(IREmit, 0, Sum);
    } else if (Opts.KillCFInExit) {
      IREmit._RmifNZCV(IREmit._InlineConstant(0), 0, 0b0010);
    }
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x80), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());
  };

  if (Opts.ExitViaJumpHop) {
    auto Exit2 = IREmit.CreateCodeNode(/*EntryPoint=*/false, 0x90);
    IREmit.LinkCodeBlocks(Exit, Exit2);
    IREmit.SetCurrentCodeBlock(Exit);
    IREmit.SetWriteCursor(IREmit.ViewIR().GetNode(Exit.first->Begin));
    IREmit._Jump(Exit2);
    PopulateExit(Exit2.Node);
  } else {
    PopulateExit(Exit.Node);
  }

  LoopTestResult Res {};
  Res.BlocksBefore = IREmit.ViewIR().GetHeader()->BlockCount;

  CreateLoopUnrollPass(Opts.APFLG)->Run(&IREmit);
  if (Opts.RunRFCE) {
    CreateDeadFlagCalculationEliminination(Opts.APFLG)->Run(&IREmit);
  }

  // Always verify full IR validity (use counts, block-local SSA, valid jump targets).
  Validation::CreateIRValidation()->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  Res.BlocksAfter = IR.GetHeader()->BlockCount;

  fextl::vector<Ref> Blocks;
  for (auto [BlockNode, _] : IR.GetBlocks()) {
    Blocks.push_back(BlockNode);
  }

  auto ExtractStepConst = [&](Ref ValNode) -> uint64_t {
    const auto* H = IR.GetOp<IROp_Header>(ValNode);
    if (H->Op == OP_BFE) {
      H = IR.GetOp<IROp_Header>(H->Args[0]);
    }
    if (H->Op != OP_ADD && H->Op != OP_SUB && H->Op != OP_ADDWITHFLAGS && H->Op != OP_SUBWITHFLAGS) {
      return 0;
    }
    const auto* RHS = IR.GetOp<IROp_Header>(H->Args[1]);
    if (RHS->Op == OP_INLINECONSTANT) {
      return RHS->C<IROp_InlineConstant>()->Constant;
    }
    if (RHS->Op == OP_CONSTANT) {
      const uint64_t C = RHS->C<IROp_Constant>()->Constant;
      return (C == UINT64_MAX) ? 1ULL : C;
    }
    return 0;
  };

  auto CollectOps = [&](Ref BlockNode, fextl::vector<IROps>& Out, bool IsGuard, bool IsUnrolled, bool IsEpilogue) {
    for (auto [Node, IROp] : IR.GetCode(BlockNode)) {
      Out.push_back(IROp->Op);
      if (IROp->Op == OP_CONDSUBNZCV) {
        const auto* CS = IROp->C<IROp_CondSubNZCV>();
        const auto* Src2Hdr = IR.GetOp<IROp_Header>(CS->Src2);
        if (Src2Hdr->Op == OP_INLINECONSTANT) {
          Res.CondSubHasInlineConst = true;
          if (IsGuard) {
            Res.GuardCondSubConst = Src2Hdr->C<IROp_InlineConstant>()->Constant;
            Res.HasGuardCondSubConst = true;
          }
        } else if (Src2Hdr->Op == OP_CONSTANT) {
          Res.CondSubHasMaterializedConst = true;
          if (IsGuard) {
            Res.GuardCondSubConst = Src2Hdr->C<IROp_Constant>()->Constant;
            Res.HasGuardCondSubConst = true;
          }
        }
      }
      if (IROp->Op == OP_STOREREGISTER) {
        const PhysicalRegister PR(Node);
        if (PR.Class == static_cast<uint8_t>(RegClass::GPRFixed) && PR.Reg == 1) {
          const uint64_t Step = ExtractStepConst(IR.GetNode(IROp->Args[0]));
          if (IsEpilogue && Step > 0) {
            Res.EpilogueIVStep = Step;
          } else if (IsUnrolled && Step > 0) {
            Res.UnrolledFoldedIVStep = Step;
          }
        }
      }
      if (IsGuard && (IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV || IROp->Op == OP_SUBWITHFLAGS || IROp->Op == OP_ADDWITHFLAGS)) {
        const auto* Src2Hdr = IR.GetOp<IROp_Header>(IROp->Args[1]);
        if (Src2Hdr->Op == OP_INLINECONSTANT) {
          Res.GuardSubOrAddConst = Src2Hdr->C<IROp_InlineConstant>()->Constant;
          Res.HasGuardSubOrAddConst = true;
        } else if (Src2Hdr->Op == OP_CONSTANT) {
          Res.GuardSubOrAddConst = Src2Hdr->C<IROp_Constant>()->Constant;
          Res.HasGuardSubOrAddConst = true;
        }
      }
    }
  };

  if (Res.WasUnrolled() && Blocks.size() >= 5) {
    // Preheader -> Guard -> Unrolled -> Epilogue -> Exit...
    CollectOps(Blocks[1], Res.GuardOps, /*IsGuard=*/true, /*IsUnrolled=*/false, /*IsEpilogue=*/false);
    CollectOps(Blocks[2], Res.UnrolledOps, /*IsGuard=*/false, /*IsUnrolled=*/true, /*IsEpilogue=*/false);
    CollectOps(Blocks[3], Res.EpilogueOps, /*IsGuard=*/false, /*IsUnrolled=*/false, /*IsEpilogue=*/true);
  } else if (Blocks.size() >= 3) {
    CollectOps(Blocks[1], Res.EpilogueOps, /*IsGuard=*/false, /*IsUnrolled=*/false, /*IsEpilogue=*/true);
  }

  return Res;
}
} // namespace

TEST_CASE("LoopUnroll IR - tiny loops unroll 4x and strip dead flag fixups") {
  SECTION("countdown dec rcx; jnz unrolls 4x with StepN=4 and strips RmifNZCV/PF/AF") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        IREmit._GuestOpcode(0x10);
        EmitLiveDecFixup(IREmit);
        IREmit._GuestOpcode(0x17);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.RunRFCE = true});

    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(LoopTestResult::Count(Res.GuardOps, OP_SUBNZCV) == 1);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_SUBNZCV) == 1);
    CHECK(Res.HasGuardSubOrAddConst);
    CHECK(Res.GuardSubOrAddConst == 4);
    // RFCE strips dead flag writes and RmifNZCV across all 4 unrolled copies.
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_RMIFNZCV) == 0);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_STOREPF) == 0);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_STOREAF) == 0);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADDWITHFLAGS) == 0);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_SUBWITHFLAGS) == 0);
  }

  SECTION("count-up inc/add rcx; jnz unrolls 4x with AddNZCV(4)") {
    for (bool SharedExit : {false, true}) {
      const auto Res = RunOnLoop(
        [](IREmitter& IREmit, Ref Loop, Ref Exit) {
          Ref Acc = LoadGPR(IREmit, 0);
          StoreGPR(IREmit, 0, IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(3)));
          Ref IV = LoadGPR(IREmit, 1);
          Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
          StoreGPR(IREmit, 1, NewIV);
          IREmit._CarryInvert();
          IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
        },
        {.RunRFCE = true, .SharedExit = SharedExit});

      REQUIRE(Res.UnrollFactor() == 4);
      CHECK(LoopTestResult::Count(Res.GuardOps, OP_ADDNZCV) == 1);
      CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADDNZCV) == 1);
      CHECK(Res.HasGuardSubOrAddConst);
      CHECK(Res.GuardSubOrAddConst == 4);
      CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_CARRYINVERT) == 0);
    }
  }

  SECTION("APFLG mode tiny dec rcx; jnz unrolls 4x") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref Acc = LoadGPR(IREmit, 0);
        StoreGPR(IREmit, 0, IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(1)));
        Ref OldNZCV = IREmit._LoadNZCV();
        Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        IREmit._RmifNZCV(SavedCF, 0, 0b0010);
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.APFLG = true, .RunRFCE = true});

    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(LoopTestResult::Count(Res.GuardOps, OP_SUBNZCV) == 1);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_RMIFNZCV) == 0);
  }

  SECTION("tiny relational and sub/jnz loops without flag fixups unroll 4x") {
    // Constant bound cmp+jb
    const auto ConstJB = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(0x800));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(ConstJB.UnrollFactor() == 4);
    CHECK(ConstJB.HasGuardSubOrAddConst);
    CHECK(ConstJB.GuardSubOrAddConst == 0x800 - 4);

    // Non-AddSub immediate ConstLimit (0x4000 - 32 = 0x3FE0) succeeds on tiny 4x via OP_CONSTANT
    const auto NonAddSubConst = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(8));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(0x4000));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(NonAddSubConst.UnrollFactor() == 4);
    CHECK(NonAddSubConst.GuardSubOrAddConst == 0x4000 - 32);

    // Register bound cmp+jb
    const auto RegJB = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(2));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(RegJB.UnrollFactor() == 4);
    CHECK(RegJB.CondSubHasInlineConst);

    // sub rcx, 1; jnz
    const auto Sub1 = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    REQUIRE(Sub1.UnrollFactor() == 4);
    CHECK(Sub1.GuardSubOrAddConst == 4);
  }
}

TEST_CASE("LoopUnroll IR - 4x ccmp immediate limits, negative const bounds, and 4x->2x fallback") {
  SECTION("Step=4 -> 4*Step=16 <= 31 uses InlineConstant for ccmp") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref Bound = LoadGPR(IREmit, 2);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(4));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
        IREmit._APFLGFromCompare(NewIV, Bound, false);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
      },
      {.APFLG = true});
    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(Res.CondSubHasInlineConst);
    CHECK_FALSE(Res.CondSubHasMaterializedConst);
  }

  SECTION("Step=8 -> 4*Step=32 uses subs immediate and register ccmp") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref Bound = LoadGPR(IREmit, 2);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(8));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
        IREmit._APFLGFromCompare(NewIV, Bound, false);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
      },
      {.APFLG = true});
    REQUIRE(Res.UnrollFactor() == 4);
    CHECK_FALSE(Res.CondSubHasInlineConst);
    CHECK_FALSE(Res.CondSubHasMaterializedConst);
    CHECK(Res.GuardSubOrAddConst == 32);
    CHECK(Res.Count(Res.GuardOps, OP_CONDSUBNZCV) == 1);
  }

  SECTION("Negative signed constant bound uses AddNZCV with -(Bound - 4*Step)") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i32Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._AddWithFlags(OpSize::i32Bit, NewIV, IREmit._InlineConstant(10));
        IREmit._APFLGFromCompare(NewIV, IREmit._InlineConstant(10), true);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SLT, OpSize::i32Bit, true);
      },
      {.APFLG = true});
    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(LoopTestResult::Count(Res.GuardOps, OP_ADDNZCV) == 1);
    CHECK(Res.HasGuardSubOrAddConst);
    CHECK(Res.GuardSubOrAddConst == 14);
  }

  SECTION("Tiny constant bound too small for 4*Step falls back cleanly to 2x") {
    // Unsigned Bound=3, Step=1, ULT: 3 <= 4 (fails 4x), 3 > 2 (succeeds 2x with ConstLimit=1).
    const auto Fall3 = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(3));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Fall3.UnrollFactor() == 2);
    CHECK(Fall3.GuardSubOrAddConst == 1);

    // Unsigned Bound=4, Step=1, ULT: strict 4 <= 4 (fails 4x), falls back to 2x (ConstLimit=2).
    const auto Fall4 = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(4));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Fall4.UnrollFactor() == 2);
    CHECK(Fall4.GuardSubOrAddConst == 2);

    // Unsigned Bound=4, Step=1, ULE: non-strict 4 >= 4 succeeds 4x (ConstLimit=0).
    const auto Full4ULE = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(4));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULE, OpSize::i64Bit, true);
    });
    REQUIRE(Full4ULE.UnrollFactor() == 4);
    CHECK(Full4ULE.GuardSubOrAddConst == 0);
  }
}

TEST_CASE("LoopUnroll IR - medium loops (17..40 ops) keep 2x with live fixups and skip without") {
  SECTION("Medium body (20 effective ops) with live dec fixup unrolls 2x") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        EmitMediumPadding(IREmit, 18);
        EmitLiveDecFixup(IREmit);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.RunRFCE = true});
    REQUIRE(Res.UnrollFactor() == 2);
    CHECK(Res.GuardSubOrAddConst == 2);
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_RMIFNZCV) == 0);
  }

  SECTION("Medium body with flag-killing ExitBlock is skipped") {
    auto BuildMediumDec = [](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 18);
      EmitLiveDecFixup(IREmit);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    };

    CHECK_FALSE(RunOnLoop(BuildMediumDec, {.APFLG = false, .KillAllFlagsInExit = true}).WasUnrolled());
    CHECK_FALSE(RunOnLoop(BuildMediumDec, {.APFLG = true, .KillAllFlagsInExit = true}).WasUnrolled());
    CHECK_FALSE(RunOnLoop(BuildMediumDec, {.APFLG = true, .KillAllFlagsInExit = true, .ExitViaJumpHop = true}).WasUnrolled());
    CHECK_FALSE(RunOnLoop(BuildMediumDec, {.APFLG = true, .KillCFInExit = true}).WasUnrolled());
  }

  SECTION("Medium body with SinkCarryInvert-sinkable add+jnz stays 1x; shared exit unrolls 2x") {
    auto BuildMediumAdd = [](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 18);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CarryInvert();
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    };

    CHECK_FALSE(RunOnLoop(BuildMediumAdd, {.SharedExit = false}).WasUnrolled());
    CHECK(RunOnLoop(BuildMediumAdd, {.SharedExit = true}).UnrollFactor() == 2);
  }

  SECTION("Medium body without live flag fixups is skipped") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 18);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Medium body with non-AddSub immediate ConstLimit (0x4000 - 16) is skipped") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        EmitMediumPadding(IREmit, 18);
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(8));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(0x4000));
        IREmit._APFLGFromCompare(NewIV, IREmit._InlineConstant(0x4000), false);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
      },
      {.APFLG = true});
    CHECK_FALSE(Res.WasUnrolled());
  }
}

TEST_CASE("LoopUnroll IR - expanded idioms (sub+ja/jae/jg/jge/jns, lea32, step>1 NEQ, AVX pairs)") {
  SECTION("sub iv, +imm; ja/jae/jg/jge/jns unroll 4x") {
    for (CondClass Cond : {CondClass::UGT, CondClass::UGE, CondClass::SGT, CondClass::SGE, CondClass::PL}) {
      const auto Res = RunOnLoop([&](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(3));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, Cond, OpSize::i64Bit, true);
      });
      REQUIRE(Res.UnrollFactor() == 4);
      CHECK(Res.GuardSubOrAddConst == 12);
    }
  }

  SECTION("add iv, +imm; jl/jle/js unroll 4x") {
    for (CondClass Cond : {CondClass::SLT, CondClass::SLE, CondClass::MI}) {
      const auto Res = RunOnLoop([&](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(2));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, Cond, OpSize::i64Bit, true);
      });
      REQUIRE(Res.UnrollFactor() == 4);
      CHECK(LoopTestResult::Count(Res.GuardOps, OP_ADDNZCV) == 1);
      CHECK(Res.GuardSubOrAddConst == 8);
    }
  }

  SECTION("add iv, -1; jnz/jg/jge/jns unroll 4x (APFLG raw negative add)") {
    for (CondClass Cond : {CondClass::NEQ, CondClass::SGT, CondClass::SGE, CondClass::PL}) {
      const auto Res = RunOnLoop(
        [&](IREmitter& IREmit, Ref Loop, Ref Exit) {
          Ref IV = LoadGPR(IREmit, 1);
          Ref NegOne = IREmit._Constant(UINT64_MAX);
          Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, NegOne);
          StoreGPR(IREmit, 1, NewIV);
          IREmit._CarryInvert();
          IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, Cond, OpSize::i64Bit, true);
        },
        {.APFLG = true});
      REQUIRE(Res.UnrollFactor() == 4);
      CHECK(Res.GuardSubOrAddConst == 4);
    }
  }

  SECTION("dec iv; ja/jae and add iv, -1; ja/jae are rejected (CF polarity/preservation)") {
    for (CondClass Cond : {CondClass::UGT, CondClass::UGE}) {
      // dec preserves CF via RmifNZCV(FLAG_C)
      const auto DecRes = RunOnLoop([&](IREmitter& IREmit, Ref Loop, Ref Exit) {
        EmitLiveDecFixup(IREmit);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, Cond, OpSize::i64Bit, true);
      });
      CHECK_FALSE(DecRes.WasUnrolled());

      // add iv, -1 sets CarryInvert before block end
      const auto AddNegRes = RunOnLoop([&](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CarryInvert();
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, Cond, OpSize::i64Bit, true);
      });
      CHECK_FALSE(AddNegRes.WasUnrolled());
    }
  }

  SECTION("cmp iv, 0 and test iv, iv with jns/js unroll 4x") {
    const auto CmpJns = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._Sub(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(0));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::PL, OpSize::i64Bit, true);
    });
    REQUIRE(CmpJns.UnrollFactor() == 4);
    CHECK(CmpJns.GuardSubOrAddConst == 4);

    const auto TestJs = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._AndWithFlags(OpSize::i64Bit, NewIV, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::MI, OpSize::i64Bit, true);
    });
    REQUIRE(TestJs.UnrollFactor() == 4);
    CHECK(TestJs.GuardSubOrAddConst == 4);
  }

  SECTION("32-bit lea eax, [rax + 1] lowered as Bfe(32, 0, Add64) + 32-bit cmp unrolls 4x") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1, OpSize::i64Bit);
      Ref Bound = LoadGPR(IREmit, 2, OpSize::i64Bit);
      Ref Add64 = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      Ref NewIV = IREmit._Bfe(OpSize::i64Bit, 32, 0, Add64);
      StoreGPR(IREmit, 1, NewIV, OpSize::i64Bit);
      IREmit._SubWithFlags(OpSize::i32Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i32Bit, true);
    });
    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(Res.CondSubHasInlineConst);
  }

  SECTION("Step > 1 with NEQ (pointer stride add rsi, 16; cmp rsi, rdi; jne) unrolls 4x") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(16));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(Res.GuardSubOrAddConst == 64);
  }

  SECTION("A direct SSA user keeps the intermediate register store in a split IV") {
    const auto Res = RunOnLoop([](IREmitter& E, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(E, 1);
      Ref Mid = E._Add(OpSize::i64Bit, IV, E._InlineConstant(3));
      Ref Write = E._StoreRegister(Mid, OpSize::i64Bit);
      Write->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
      StoreGPR(E, 3, Write);
      Ref Next = E._Add(OpSize::i64Bit, LoadGPR(E, 1), E._InlineConstant(5));
      StoreGPR(E, 1, Next);
      E._SubWithFlags(OpSize::i64Bit, Next, LoadGPR(E, 2));
      E._CondJump(E.Invalid(), E.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    CHECK(Res.Count(Res.UnrolledOps, OP_STOREREGISTER) == 12);
  }

  SECTION("256-bit AVX pair ops (AllocateFPR, LoadMemPair, StoreContextPair to avx_high) unroll 4x") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref Lo = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
      Ref Hi = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
      IREmit._LoadMemPair(RegClass::FPR, OpSize::i128Bit, IV, 0, Lo, Hi);
      Ref Zero = IREmit._Constant(0);
      IREmit._StoreContextPair(OpSize::i64Bit, RegClass::GPR, Zero, Zero, offsetof(FEXCore::Core::CPUState, avx_high));
      Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(32));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.UnrollFactor() == 4);
  }

  SECTION("StoreContextPair targeting gregs is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref Zero = IREmit._Constant(0);
      auto Store = IREmit._StoreContextPair(OpSize::i64Bit, RegClass::GPR, Zero, Zero, offsetof(FEXCore::Core::CPUState, avx_high));
      Store.first->Offset = offsetof(FEXCore::Core::CPUState, gregs);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }
}

TEST_CASE("LoopUnroll IR - negative safety filters") {
  SECTION("GuestEntryOffset == 0 (internal/entry loop) is rejected") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        EmitLiveDecFixup(IREmit);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.LoopGuestOffset = 0});
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("dec rcx; jnz preserving incoming CF (no prior flag kill) is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      IREmit._GuestOpcode(0x10);
      Ref OldNZCV = IREmit._LoadNZCV();
      Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      IREmit._RmifNZCV(SavedCF, 0, 0b0010);
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Loop-carried adc chain is rejected; internal adc keeps CarryInvert intact") {
    const auto CarriedRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref A = LoadGPR(IREmit, 0);
      Ref B = LoadGPR(IREmit, 2);
      IREmit._CarryInvert();
      Ref WithCarry = IREmit._AdcWithFlags(OpSize::i64Bit, A, B);
      StoreGPR(IREmit, 0, WithCarry);
      Ref OldNZCV = IREmit._LoadNZCV();
      Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      IREmit._RmifNZCV(SavedCF, 0, 0b0010);
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(CarriedRes.WasUnrolled());

    // Medium loop with internal CarryInvert consumed by adc: not dead, so no fixup reduction -> rejected.
    const auto MedRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 18);
      Ref A = LoadGPR(IREmit, 0);
      Ref B = LoadGPR(IREmit, 2);
      Ref Sum = IREmit._AddWithFlags(OpSize::i64Bit, A, IREmit._InlineConstant(1));
      IREmit._CarryInvert();
      Ref WithCarry = IREmit._AdcWithFlags(OpSize::i64Bit, Sum, B);
      StoreGPR(IREmit, 0, WithCarry);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(MedRes.WasUnrolled());

    // Tiny loop with internal CarryInvert consumed by adc: FlagLiveIn == 0 so 4x unroll is safe,
    // and all 4 CarryInvert ops must stay live inside Unrolled.
    const auto TinyRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref A = LoadGPR(IREmit, 0);
      Ref B = LoadGPR(IREmit, 2);
      Ref Sum = IREmit._AddWithFlags(OpSize::i64Bit, A, IREmit._InlineConstant(1));
      IREmit._CarryInvert();
      Ref WithCarry = IREmit._AdcWithFlags(OpSize::i64Bit, Sum, B);
      StoreGPR(IREmit, 0, WithCarry);
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    REQUIRE(TinyRes.UnrollFactor() == 4);
    CHECK(LoopTestResult::Count(TinyRes.UnrolledOps, OP_CARRYINVERT) == 4);
  }

  SECTION("Modified Bound register is rejected") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref Bound = LoadGPR(IREmit, 2);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        StoreGPR(IREmit, 2, IREmit._Sub(OpSize::i64Bit, Bound, IREmit._InlineConstant(1)));
        IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
        IREmit._APFLGFromCompare(NewIV, Bound, false);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
      },
      {.APFLG = true});
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Atomic, Fence, ValidateCode, x87 ops in body are rejected") {
    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref Addr = LoadGPR(IREmit, 0);
                  IREmit._AtomicFetchAdd(OpSize::i64Bit, IREmit._InlineConstant(1), Addr);
                  EmitLiveDecFixup(IREmit);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  IREmit._Fence(FenceType::LoadStore);
                  EmitLiveDecFixup(IREmit);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  IREmit._ValidateCode(0x10, 4, 0x12345678, IREmit.Invalid());
                  EmitLiveDecFixup(IREmit);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref V = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
                  IREmit._F80Add(V, V);
                  EmitLiveDecFixup(IREmit);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
                }).WasUnrolled());
  }

  SECTION("Large body (> 40 effective IR ops or > 16 guest opcodes) is rejected") {
    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  EmitMediumPadding(IREmit, 42);
                  EmitLiveDecFixup(IREmit);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  for (uint64_t i = 0; i < 17; ++i) {
                    IREmit._GuestOpcode(0x10 + i * 2);
                  }
                  EmitLiveDecFixup(IREmit);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
                }).WasUnrolled());
  }

  SECTION("Compare using pre-update IV before IV update unrolls 4x with (K-1)*Step guard") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref Bound = LoadGPR(IREmit, 2);
        IREmit._SubWithFlags(OpSize::i64Bit, IV, Bound);
        IREmit._APFLGFromCompare(IV, Bound, false);
        Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
      },
      {.APFLG = true});
    REQUIRE(Res.UnrollFactor() == 4);
    CHECK(Res.HasGuardCondSubConst);
    CHECK(Res.GuardCondSubConst == 3);
  }

  SECTION("Mismatched IV update width (32-bit) vs compare width (64-bit) is rejected") {
    const auto Res = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref Bound = LoadGPR(IREmit, 2);
        Ref NewIV = IREmit._AddWithFlags(OpSize::i32Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
        IREmit._APFLGFromCompare(NewIV, Bound, false);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
      },
      {.APFLG = true});
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Counting away from bound is rejected") {
    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref IV = LoadGPR(IREmit, 1);
                  Ref Bound = LoadGPR(IREmit, 2);
                  Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
                  StoreGPR(IREmit, 1, NewIV);
                  IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::UGT, OpSize::i64Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref IV = LoadGPR(IREmit, 1);
                  Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
                  StoreGPR(IREmit, 1, NewIV);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SLT, OpSize::i64Bit, true);
                }).WasUnrolled());
  }

  SECTION("IV written twice is rejected") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Acc = LoadGPR(IREmit, 0);
      StoreGPR(IREmit, 0, IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(1)));
      Ref IV = LoadGPR(IREmit, 1);
      Ref Mid = IREmit._Sub(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, Mid);
      Ref OldNZCV = IREmit._LoadNZCV();
      Ref SavedCF = IREmit._Bfe(OpSize::i64Bit, 1, 29, OldNZCV);
      Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, Mid, IREmit._InlineConstant(1));
      IREmit._RmifNZCV(SavedCF, 0, 0b0010);
      StoreGPR(IREmit, 1, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    CHECK_FALSE(Res.WasUnrolled());
  }

  SECTION("Constant bound too small even for 2*Step or signed MIN/MAX overflow is rejected") {
    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref IV = LoadGPR(IREmit, 1);
                  Ref NewIV = IREmit._AddWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
                  StoreGPR(IREmit, 1, NewIV);
                  IREmit._SubWithFlags(OpSize::i64Bit, NewIV, IREmit._InlineConstant(2));
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref IV = LoadGPR(IREmit, 1);
                  Ref NewIV = IREmit._AddWithFlags(OpSize::i32Bit, IV, IREmit._InlineConstant(1));
                  StoreGPR(IREmit, 1, NewIV);
                  Ref MinVal = IREmit._Constant(static_cast<uint32_t>(std::numeric_limits<int32_t>::min()));
                  IREmit._SubWithFlags(OpSize::i32Bit, NewIV, MinVal);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SLT, OpSize::i32Bit, true);
                }).WasUnrolled());

    CHECK_FALSE(RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
                  Ref IV = LoadGPR(IREmit, 1);
                  Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
                  StoreGPR(IREmit, 1, NewIV);
                  Ref MaxVal = IREmit._Constant(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
                  IREmit._SubWithFlags(OpSize::i64Bit, NewIV, MaxVal);
                  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::SGT, OpSize::i64Bit, true);
                }).WasUnrolled());
  }
}

TEST_CASE("LoopUnroll IR - coalesced multi-step IV folding, self-zero avx_high budget, and masked vector memory ops") {
  SECTION("Fault-free coalesced single-write multi-step IV chain folds into one K*TotalStep update") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Acc = LoadGPR(IREmit, 0);
      Ref Inc = LoadGPR(IREmit, 3);
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, Acc, Inc));

      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref Mid = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(16));
      Ref NewIV = IREmit._Add(OpSize::i64Bit, Mid, IREmit._InlineConstant(16));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    // 4x unrolled with TotalStep = 32 -> single folded Add(IV, 128) in Unrolled.
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADD) == 1);
    CHECK(Res.UnrolledFoldedIVStep == 128);
  }

  SECTION("Negative guard: observed intermediate multi-step IV value is NOT folded away") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Acc = LoadGPR(IREmit, 0);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref Mid = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(16));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, Acc, Mid));
      Ref NewIV = IREmit._Add(OpSize::i64Bit, Mid, IREmit._InlineConstant(16));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    // All 8 per-iteration adds (2 per iter * 4 iters) must remain because Mid is observed.
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADD) == 8);
  }

  SECTION("Negative guard: faulting body with coalesced multi-step IV does NOT fold IV across fault points") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref Acc = LoadGPR(IREmit, 0);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref Val = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, IV, OpSize::i64Bit);
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, Acc, Val));
      Ref Mid = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(16));
      Ref NewIV = IREmit._Add(OpSize::i64Bit, Mid, IREmit._InlineConstant(16));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADD) >= 8);
  }

  SECTION("Self-zero VXor(v,v) and VSub(v,v) avx_high stores do not consume ActiveAvxHighSlotsMask budget") {
    constexpr uint32_t HighBase = offsetof(FEXCore::Core::CPUState, avx_high);
    constexpr uint32_t HighStep = sizeof(FEXCore::Core::CPUState::avx_high[0]);

    // 10 distinct zeroed avx_high stores (5 VXor(v,v) + 5 VSub(v,v)) in a medium loop -> still unrolls 2x.
    const auto ZeroStoresRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 18);
      Ref V = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref ZeroXor = IREmit._VXor(OpSize::i128Bit, V, V);
      Ref ZeroSub = IREmit._VSub(OpSize::i128Bit, OpSize::i32Bit, V, V);
      for (uint32_t s = 0; s < 5; ++s) {
        IREmit._StoreContextFPR(OpSize::i128Bit, ZeroXor, HighBase + s * HighStep);
        IREmit._StoreContextFPR(OpSize::i128Bit, ZeroSub, HighBase + (s + 5) * HighStep);
      }
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK(ZeroStoresRes.UnrollFactor() == 2);

    // Negative guard: 10 distinct non-zero avx_high stores exceed MaxPinnedFPRs (8) -> NOT unrolled.
    const auto NonZeroStoresRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 18);
      Ref V = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref NonZero = IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      for (uint32_t s = 0; s < 10; ++s) {
        IREmit._StoreContextFPR(OpSize::i128Bit, NonZero, HighBase + s * HighStep);
      }
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    CHECK_FALSE(NonZeroStoresRes.WasUnrolled());
  }

  SECTION("Masked vector memory pair op unrolls 2x in medium tier and prevents fault-unsafe IV folding") {
    const auto Res = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 16);
      Ref Mask = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref Data = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      IREmit._VStoreVectorMaskedPair(OpSize::i128Bit, OpSize::i32Bit, Mask, Mask, Data, Data, IV);
      Ref Mid = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(16));
      Ref NewIV = IREmit._Add(OpSize::i64Bit, Mid, IREmit._InlineConstant(16));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(Res.WasUnrolled());
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_VSTOREVECTORMASKEDPAIR) == 2);
    // Masked store can fault -> IV updates stay unfolded per iteration.
    CHECK(LoopTestResult::Count(Res.UnrolledOps, OP_ADD) >= 4);
  }
}

TEST_CASE("LoopUnroll IR - lazy-flag tiny 4x, non-temporal/extend vector Tier 2, and Pattern B4 TESTZ/all-ones") {
  SECTION("Tiny flag-heavy loop (EffectiveOpCount <= 8, NonAvxRawOpCount > 44) unrolls 4x while larger body stays 2x") {
    // 6 effective ops, but > 44 raw ops due to dead lazy StorePF/StoreAF ops -> MediumRawOpCount <= 44 -> 4x unroll!
    const auto TinyFlagHeavy = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref Acc = LoadGPR(IREmit, 0);
        for (int i = 0; i < 4; ++i) {
          Acc = IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(1));
          for (int j = 0; j < 5; ++j) {
            IREmit._StorePF(Acc, OpSize::i64Bit);
            IREmit._StoreAF(Acc, OpSize::i64Bit);
          }
        }
        StoreGPR(IREmit, 0, Acc);
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.RunRFCE = true});
    REQUIRE(TinyFlagHeavy.UnrollFactor() == 4);

    // Larger body (12 effective ops > 8, NonAvxRawOpCount > 44 via lazy flags, with memory op) stays at 2x (no code bloat!).
    const auto MediumFlagHeavy = RunOnLoop(
      [](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref Val = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, IV, OpSize::i64Bit);
        Ref Acc = LoadGPR(IREmit, 0);
        Acc = IREmit._Xor(OpSize::i64Bit, Acc, Val);
        for (int i = 0; i < 9; ++i) {
          Acc = IREmit._AddWithFlags(OpSize::i64Bit, Acc, IREmit._InlineConstant(1));
          for (int j = 0; j < 3; ++j) {
            IREmit._StorePF(Acc, OpSize::i64Bit);
            IREmit._StoreAF(Acc, OpSize::i64Bit);
          }
        }
        StoreGPR(IREmit, 0, Acc);
        Ref NewIV = IREmit._SubWithFlags(OpSize::i64Bit, IV, IREmit._InlineConstant(8));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      },
      {.RunRFCE = true});
    REQUIRE(MediumFlagHeavy.UnrollFactor() == 2);
  }

  SECTION("VLoadVectorExtend, VLoadNonTemporal, VStoreNonTemporal, and VStoreNonTemporalPair qualify as Tier 2 memory ops") {
    const auto LoadExtRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 16);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref Vec = IREmit._VLoadVectorExtend(OpSize::i128Bit, OpSize::i16Bit, OpSize::i32Bit, false, IV, IREmit.Invalid(), MemOffsetType::SXTX, 1);
      Ref St = IREmit._StoreRegister(Vec, OpSize::i128Bit);
      St->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(8));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(LoadExtRes.UnrollFactor() == 2);
    CHECK(LoopTestResult::Count(LoadExtRes.UnrolledOps, OP_VLOADVECTOREXTEND) == 2);

    const auto NtLoadStoreRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 16);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref V = IREmit._VLoadNonTemporal(OpSize::i128Bit, IV, 0);
      IREmit._VStoreNonTemporal(OpSize::i128Bit, V, IV, 16);
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(32));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(NtLoadStoreRes.UnrollFactor() == 2);
    CHECK(LoopTestResult::Count(NtLoadStoreRes.UnrolledOps, OP_VLOADNONTEMPORAL) == 2);
    CHECK(LoopTestResult::Count(NtLoadStoreRes.UnrolledOps, OP_VSTORENONTEMPORAL) == 2);

    const auto NtStorePairRes = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      EmitMediumPadding(IREmit, 16);
      Ref IV = LoadGPR(IREmit, 1);
      Ref Bound = LoadGPR(IREmit, 2);
      Ref V0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref V1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      IREmit._VStoreNonTemporalPair(OpSize::i128Bit, V0, V1, IV, 0);
      Ref NewIV = IREmit._Add(OpSize::i64Bit, IV, IREmit._InlineConstant(32));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._SubWithFlags(OpSize::i64Bit, NewIV, Bound);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::ULT, OpSize::i64Bit, true);
    });
    REQUIRE(NtStorePairRes.UnrollFactor() == 2);
    CHECK(LoopTestResult::Count(NtStorePairRes.UnrolledOps, OP_VSTORENONTEMPORALPAIR) == 2);
  }

  SECTION("Pattern B4 accepts OP_TESTZ (NEQ only) and test iv, -1 (AllOnes on either side)") {
    const auto TestZNeq = RunOnLoop([](IREmitter& IREmit, Ref Loop, Ref Exit) {
      Ref IV = LoadGPR(IREmit, 1);
      Ref NewIV = IREmit._Sub(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 1, NewIV);
      IREmit._TestZ(OpSize::i64Bit, NewIV, NewIV);
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
    });
    REQUIRE(TestZNeq.UnrollFactor() == 4);
    CHECK(TestZNeq.GuardSubOrAddConst == 4);

    // Negative guard: OP_TESTZ with SGT/PL must NOT unroll (TestZ only guarantees Z flag equivalence).
    for (CondClass BadCond : {CondClass::SGT, CondClass::PL}) {
      const auto TestZBad = RunOnLoop([&](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._Sub(OpSize::i64Bit, IV, IREmit._InlineConstant(1));
        StoreGPR(IREmit, 1, NewIV);
        IREmit._TestZ(OpSize::i64Bit, NewIV, NewIV);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, BadCond, OpSize::i64Bit, true);
      });
      CHECK_FALSE(TestZBad.WasUnrolled());
    }

    // test iv, -1 and test -1, iv with both 64-bit and 32-bit AllOnes masks.
    for (bool SwapArgs : {false, true}) {
      const auto AllOnes64 = RunOnLoop([&](IREmitter& IREmit, Ref Loop, Ref Exit) {
        Ref IV = LoadGPR(IREmit, 1);
        Ref NewIV = IREmit._Sub(OpSize::i64Bit, IV, IREmit._InlineConstant(2));
        StoreGPR(IREmit, 1, NewIV);
        Ref AllOnes = IREmit._Constant(UINT64_MAX);
        IREmit._AndWithFlags(OpSize::i64Bit, SwapArgs ? AllOnes : NewIV, SwapArgs ? NewIV : AllOnes);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Loop, Exit, CondClass::NEQ, OpSize::i64Bit, true);
      });
      REQUIRE(AllOnes64.UnrollFactor() == 4);
      CHECK(AllOnes64.GuardSubOrAddConst == 8);
    }
  }
}
