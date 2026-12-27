// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <cstdint>
#include <utility>

namespace {
using namespace FEXCore::IR;

// Compute hardware x86/APFLG AF (bit 4 of lhs ^ rhs ^ result) for a 32-bit
// SUB or ADD compare against an immediate or constant operand.
uint32_t ComputeAF32(IROps Op, uint32_t Lhs, uint32_t Rhs) {
  const uint32_t Res = (Op == OP_ADDNZCV) ? (Lhs + Rhs) : (Lhs - Rhs);
  return ((Lhs ^ Rhs ^ Res) >> 4) & 1U;
}

uint32_t ComputeX86AFNarrow(bool IsAdd, uint32_t Lhs, uint32_t Rhs, uint32_t Mask) {
  const uint32_t A = Lhs & Mask;
  const uint32_t B = Rhs & Mask;
  const uint32_t Res = (IsAdd ? (A + B) : (A - B)) & Mask;
  return ((A ^ B ^ Res) >> 4) & 1U;
}

struct CompareResult {
  IROps Op = OP_DUMMY;
  OpSize Size = OpSize::iInvalid;
  bool Src2IsInline = false;
  uint64_t Src2Const = 0;
  bool HasAPFLGFromCompare = false;
};

CompareResult RunAPFLGComparePass(OpSize CmpSize, bool IsAdd, uint64_t ConstVal, uint8_t LiveBitLo, uint8_t LiveBitWidth,
                                  bool InsertDeadBetween = false) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Ref Src1 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Src2 = IREmit._Constant(ConstVal);
  if (IsAdd) {
    IREmit._AddNZCV(CmpSize, Src1, Src2);
  } else {
    IREmit._SubNZCV(CmpSize, Src1, Src2);
  }
  if (InsertDeadBetween) {
    // Pure dead op that DCE removes during backward iteration before reaching
    // the compare, ensuring paired APFLG liveness still transfers cleanly.
    IREmit._Xor(OpSize::i32Bit, Src1, Src1);
  }
  IREmit._APFLGFromCompare(Src1, Src2, IsAdd);

  Ref NZCV = IREmit._LoadNZCV();
  Ref Extracted = IREmit._Bfe(OpSize::i32Bit, LiveBitWidth, LiveBitLo, NZCV);
  Ref Store = IREmit._StoreRegister(Extracted, OpSize::i32Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;

  // Kill all flags before exit so only the BFE-extracted APFLG bit(s) are live
  // after the compare + APFLGFromCompare pair.
  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/true);
  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  CompareResult Out {};
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (IROp->Op == OP_APFLGFROMCOMPARE) {
      Out.HasAPFLGFromCompare = true;
    } else if (IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV) {
      Out.Op = IROp->Op;
      Out.Size = IROp->Size;
      const auto* Arg1 = IR.GetOp<IROp_Header>(IROp->Args[1]);
      if (Arg1->Op == OP_INLINECONSTANT) {
        Out.Src2IsInline = true;
        Out.Src2Const = Arg1->C<IROp_InlineConstant>()->Constant;
      } else if (Arg1->Op == OP_CONSTANT) {
        Out.Src2IsInline = false;
        Out.Src2Const = Arg1->C<IROp_Constant>()->Constant;
      }
    }
  }
  return Out;
}
} // namespace

TEST_CASE("RFCE APFLG - narrow 16-bit compare against 0xffffffff with AF live does not fold to CMN #1") {
  const auto Res = RunAPFLGComparePass(OpSize::i16Bit, /*IsAdd=*/false, 0xffffffffULL, /*LiveBitLo=*/27, /*LiveBitWidth=*/1);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_SUBNZCV);
  CHECK_FALSE(Res.Src2IsInline);
  CHECK(Res.Src2Const == 0xffffffffULL);

  // At left operand 0, x86 16-bit cmp(0, 0xffff) sets AF=1 whereas CMN #1 (0 + 1) clears AF=0.
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == ComputeX86AFNarrow(false, 0, 0xffffffffU, 0xffffU));
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == 1U);
}

TEST_CASE("RFCE APFLG - narrow 16-bit compare against 0xfffff001 with AF live does not fold to CMN #0xfff") {
  const auto Res = RunAPFLGComparePass(OpSize::i16Bit, /*IsAdd=*/false, 0xfffff001ULL, /*LiveBitLo=*/27, /*LiveBitWidth=*/1);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_SUBNZCV);
  CHECK_FALSE(Res.Src2IsInline);
  CHECK(Res.Src2Const == 0xfffff001ULL);
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == ComputeX86AFNarrow(false, 0, 0xfffff001U, 0xffffU));
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == 1U);
}

TEST_CASE("RFCE APFLG - narrow 16-bit add against 0xffffffff with AF live does not fold to CMP #1") {
  const auto Res = RunAPFLGComparePass(OpSize::i16Bit, /*IsAdd=*/true, 0xffffffffULL, /*LiveBitLo=*/27, /*LiveBitWidth=*/1);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_ADDNZCV);
  CHECK_FALSE(Res.Src2IsInline);
  CHECK(Res.Src2Const == 0xffffffffULL);

  // At left operand 1, x86 16-bit add(1, 0xffff) sets AF=1 whereas CMP #1 (1 - 1) clears AF=0.
  CHECK(ComputeAF32(Res.Op, 1, static_cast<uint32_t>(Res.Src2Const)) == ComputeX86AFNarrow(true, 1, 0xffffffffU, 0xffffU));
  CHECK(ComputeAF32(Res.Op, 1, static_cast<uint32_t>(Res.Src2Const)) == 1U);
}

TEST_CASE("RFCE APFLG - narrow 16-bit compare against 0xffffffff with PF+AF live and intervening dead op preserves AF") {
  const auto Res =
    RunAPFLGComparePass(OpSize::i16Bit, /*IsAdd=*/false, 0xffffffffULL, /*LiveBitLo=*/26, /*LiveBitWidth=*/2, /*InsertDeadBetween=*/true);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_SUBNZCV);
  CHECK_FALSE(Res.Src2IsInline);
  CHECK(Res.Src2Const == 0xffffffffULL);
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == 1U);
}

TEST_CASE("RFCE APFLG - narrow 16-bit compare against 0xffffffff with only PF live may fold to CMN #1") {
  const auto Res = RunAPFLGComparePass(OpSize::i16Bit, /*IsAdd=*/false, 0xffffffffULL, /*LiveBitLo=*/26, /*LiveBitWidth=*/1);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_ADDNZCV);
  CHECK(Res.Src2IsInline);
  CHECK(Res.Src2Const == 1ULL);
}

TEST_CASE("RFCE APFLG - narrow 16-bit compare against 0xfffffff0 with AF live may fold to CMN #16") {
  const auto Res = RunAPFLGComparePass(OpSize::i16Bit, /*IsAdd=*/false, 0xfffffff0ULL, /*LiveBitLo=*/27, /*LiveBitWidth=*/1);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_ADDNZCV);
  CHECK(Res.Src2IsInline);
  CHECK(Res.Src2Const == 0x10ULL);
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == ComputeX86AFNarrow(false, 0, 0xfffffff0U, 0xffffU));
}

TEST_CASE("RFCE APFLG - narrow 8-bit compare against 0xffffffff with AF live uses masked inline 0xff") {
  const auto Res = RunAPFLGComparePass(OpSize::i8Bit, /*IsAdd=*/false, 0xffffffffULL, /*LiveBitLo=*/27, /*LiveBitWidth=*/1);

  CHECK_FALSE(Res.HasAPFLGFromCompare);
  CHECK(Res.Size == OpSize::i32Bit);
  CHECK(Res.Op == OP_SUBNZCV);
  CHECK(Res.Src2IsInline);
  CHECK(Res.Src2Const == 0xffULL);
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == ComputeX86AFNarrow(false, 0, 0xffffffffU, 0xffU));
  CHECK(ComputeAF32(Res.Op, 0, static_cast<uint32_t>(Res.Src2Const)) == 1U);
}

TEST_CASE("RFCE - single-block fast path eliminates dead flags and fuses Bfe + Sbfe(LoadMem)") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  // AddWithFlags followed by InvalidateFlags should become plain Add, then narrow to i32Bit
  // via Bfe(32, 0), and feed LoadMem -> Sbfe which folds to LoadMemSigned using the narrowed Add.
  Ref Addr64 = IREmit._AddWithFlags(OpSize::i64Bit, R0, R1);
  Ref Addr32 = IREmit._Bfe(OpSize::i64Bit, 32, 0, Addr64);
  Ref Load = IREmit._LoadMem(RegClass::GPR, OpSize::i8Bit, Addr32, OpSize::i8Bit);
  Ref Sbfe = IREmit._Sbfe(OpSize::i32Bit, 8, 0, Load);
  Ref Store = IREmit._StoreRegister(Sbfe, OpSize::i32Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;

  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/true, /*CSSC=*/true, /*SHA3=*/true);
  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  REQUIRE(IR.GetHeader()->BlockCount == 1);

  bool FoundAdd32 = false;
  bool FoundAddWithFlags = false;
  bool FoundBfe = false;
  bool FoundSbfe = false;
  bool FoundLoadMem = false;
  bool FoundLoadMemSigned = false;
  Ref AddNode = nullptr;
  Ref LoadSignedAddr = nullptr;

  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (IROp->Op == OP_ADD && IROp->Size == OpSize::i32Bit) {
      FoundAdd32 = true;
      AddNode = CodeNode;
    } else if (IROp->Op == OP_ADDWITHFLAGS) {
      FoundAddWithFlags = true;
    } else if (IROp->Op == OP_BFE) {
      FoundBfe = true;
    } else if (IROp->Op == OP_SBFE) {
      FoundSbfe = true;
    } else if (IROp->Op == OP_LOADMEM) {
      FoundLoadMem = true;
    } else if (IROp->Op == OP_LOADMEMSIGNED) {
      FoundLoadMemSigned = true;
      LoadSignedAddr = IR.GetNode(IROp->C<IROp_LoadMemSigned>()->Addr);
    }
  }

  CHECK(FoundAdd32);
  CHECK_FALSE(FoundAddWithFlags);
  CHECK_FALSE(FoundBfe);
  CHECK_FALSE(FoundSbfe);
  CHECK_FALSE(FoundLoadMem);
  CHECK(FoundLoadMemSigned);
  CHECK(AddNode != nullptr);
  CHECK(LoadSignedAddr == AddNode);
}

TEST_CASE("RFCE - single-block self-loop preserves loop-carried flags and eliminates dead writes") {
  for (bool UseCondJump : {false, true}) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    // Reads carry from previous iteration of the self-loop.
    Ref WithCarry = IREmit._Adc(OpSize::i64Bit, R0, R1);
    // Dead flag write: overwritten by LiveFlags before the loop edge.
    Ref DeadFlags = IREmit._AddWithFlags(OpSize::i64Bit, WithCarry, IREmit._InlineConstant(1));
    // Live flag write: carries CF across the self-edge back to Adc.
    Ref LiveFlags = IREmit._AddWithFlags(OpSize::i64Bit, DeadFlags, IREmit._InlineConstant(2));
    Ref Store = IREmit._StoreRegister(LiveFlags, OpSize::i64Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;

    if (UseCondJump) {
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Block, Block, CondClass::EQ, OpSize::i64Bit, true);
    } else {
      IREmit._Jump(Block);
    }

    auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/true, /*SHA3=*/false);
    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    REQUIRE(IR.GetHeader()->BlockCount == 1);

    uint32_t AddCount = 0;
    uint32_t AddWithFlagsCount = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      if (IROp->Op == OP_ADD) {
        ++AddCount;
      } else if (IROp->Op == OP_ADDWITHFLAGS) {
        ++AddWithFlagsCount;
      }
    }

    CHECK(AddCount == 1);
    CHECK(AddWithFlagsCount == 1);
  }
}

TEST_CASE("RFCE - persistent CFG and ring worklist reuse across large multi-block, APFLG loop, and single-block runs") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/true, /*CSSC=*/true, /*SHA3=*/true);

  auto RunLargeMultiBlock = [&](uint32_t NumBlocks) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x20000, 0, 0, 0, 0);
    fextl::vector<OrderedNode*> Blocks(NumBlocks);
    for (uint32_t i = 0; i < NumBlocks; ++i) {
      Blocks[i] = IREmit.CreateCodeNode(i == 0, i * 16);
    }
    Header.first->Blocks = IREmit.WrapNode(Blocks[0]);
    for (uint32_t i = 1; i < NumBlocks; ++i) {
      IREmit.LinkCodeBlocks(Blocks[i - 1], Blocks[i]);
    }

    for (uint32_t i = 0; i < NumBlocks; ++i) {
      IREmit.SetCurrentCodeBlock(Blocks[i]);
      Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref DeadAdd = IREmit._AddWithFlags(OpSize::i64Bit, R0, R1);
      Ref FinalVal = IREmit._AddWithFlags(OpSize::i64Bit, DeadAdd, IREmit._InlineConstant(1));
      Ref Store = IREmit._StoreRegister(FinalVal, OpSize::i64Bit);
      Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;

      if (i + 1 < NumBlocks) {
        OrderedNode* Next = Blocks[i + 1];
        // Add backedges to force repeated worklist PushFront wrap-around and growth.
        OrderedNode* Alt = (i >= 2 && (i % 3 == 0)) ? Blocks[i - 2] : Blocks[NumBlocks - 1];
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Next, Alt, CondClass::NEQ, OpSize::i64Bit, true);
      } else {
        IREmit._InvalidateFlags(~0U);
        IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                             IREmit.Invalid());
      }
    }

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    REQUIRE(IR.GetHeader()->BlockCount == NumBlocks);
    uint32_t PlainAdds = 0;
    uint32_t FlagAdds = 0;
    for (auto [BlockNode, _] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == OP_ADD) {
          ++PlainAdds;
        } else if (IROp->Op == OP_ADDWITHFLAGS) {
          ++FlagAdds;
        }
      }
    }
    // Every block's first AddWithFlags is killed by the second; the exit block's second
    // AddWithFlags is also killed by InvalidateFlags.
    CHECK(PlainAdds == NumBlocks + 1);
    CHECK(FlagAdds == NumBlocks - 1);
  };

  auto RunAPFLGLoopSolve = [&]() {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x30000, 0, 0, 0, 0);
    OrderedNode* B0 = IREmit.CreateCodeNode(true, 0);
    OrderedNode* B1 = IREmit.CreateCodeNode(false, 16);
    Header.first->Blocks = IREmit.WrapNode(B0);
    IREmit.LinkCodeBlocks(B0, B1);

    // B0: loop body writing back PF/AF read from LoadNZCV (dead around loop once solved from nothing live).
    IREmit.SetCurrentCodeBlock(B0);
    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref NZCV = IREmit._LoadNZCV();
    Ref PF = IREmit._Bfe(OpSize::i32Bit, 1, 26, NZCV);
    Ref AF = IREmit._Bfe(OpSize::i32Bit, 1, 27, NZCV);
    Ref Inc = IREmit._AddWithFlags(OpSize::i64Bit, R0, IREmit._InlineConstant(1));
    Ref St = IREmit._StoreRegister(Inc, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    IREmit._StoreAPFLG(PF, AF, 3);
    IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), B0, B1, CondClass::NEQ, OpSize::i64Bit, true);

    // B1: exit block killing all flags.
    IREmit.SetCurrentCodeBlock(B1);
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasStoreAPFLG = false;
    for (auto [CodeNode, IROp] : IR.GetCode(B0)) {
      if (IROp->Op == OP_STOREAPFLG) {
        HasStoreAPFLG = true;
      }
    }
    CHECK_FALSE(HasStoreAPFLG);
  };

  auto RunSingleBlockExit = [&]() {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x40000, 0, 0, 0, 0);
    OrderedNode* B0 = IREmit.CreateCodeNode(true, 0);
    Header.first->Blocks = IREmit.WrapNode(B0);
    IREmit.SetCurrentCodeBlock(B0);
    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Dead = IREmit._AddWithFlags(OpSize::i64Bit, R0, IREmit._InlineConstant(7));
    Ref St = IREmit._StoreRegister(Dead, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool FoundAdd = false;
    bool FoundAddWithFlags = false;
    for (auto [CodeNode, IROp] : IR.GetCode(B0)) {
      FoundAdd |= (IROp->Op == OP_ADD);
      FoundAddWithFlags |= (IROp->Op == OP_ADDWITHFLAGS);
    }
    CHECK(FoundAdd);
    CHECK_FALSE(FoundAddWithFlags);
  };

  // Alternate across shapes on the exact same Pass instance to verify no stale CFG/Worklist/scratch state leaks.
  RunSingleBlockExit();
  RunLargeMultiBlock(40);
  RunSingleBlockExit();
  RunAPFLGLoopSolve();
  RunLargeMultiBlock(20);
  RunSingleBlockExit();
}

TEST_CASE("RFCE - OptimizeParity handles single-block fast path and multi-block predecessor propagation") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false);

  // 2-block CFG: B0 writes 1-bit PF via NZCVSelect(0, 1) and jumps to B1;
  // B1 reads Parity and should eliminate OP_PARITY because its sole predecessor B0 leaves partial PF.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x50000, 0, 0, 0, 0);
    Header.first->ReadsParity = true;
    OrderedNode* B0 = IREmit.CreateCodeNode(true, 0);
    OrderedNode* B1 = IREmit.CreateCodeNode(false, 16);
    Header.first->Blocks = IREmit.WrapNode(B0);
    IREmit.LinkCodeBlocks(B0, B1);

    IREmit.SetCurrentCodeBlock(B0);
    Ref PFBit = IREmit._NZCVSelect(OpSize::i32Bit, CondClass::EQ, IREmit._InlineConstant(1), IREmit._InlineConstant(0));
    IREmit._StorePF(PFBit, OpSize::i32Bit);
    IREmit._Jump(B1);

    IREmit.SetCurrentCodeBlock(B1);
    Ref RawPF = IREmit._LoadPF(OpSize::i32Bit);
    Ref Parity = IREmit._Parity(RawPF, false, false);
    Ref St = IREmit._StoreRegister(Parity, OpSize::i32Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasParity = false;
    for (auto [CodeNode, IROp] : IR.GetCode(B1)) {
      if (IROp->Op == OP_PARITY) {
        HasParity = true;
      }
    }
    CHECK_FALSE(HasParity);
  }

  // Single-block fast path with ReadsParity = true: EntryPoint block has 0 predecessors,
  // so OptimizeParity conservatively preserves OP_PARITY before any StorePF.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x51000, 0, 0, 0, 0);
    Header.first->ReadsParity = true;
    OrderedNode* B0 = IREmit.CreateCodeNode(true, 0);
    Header.first->Blocks = IREmit.WrapNode(B0);

    IREmit.SetCurrentCodeBlock(B0);
    Ref RawPF = IREmit._LoadPF(OpSize::i32Bit);
    Ref Parity = IREmit._Parity(RawPF, false, false);
    Ref St = IREmit._StoreRegister(Parity, OpSize::i32Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasParity = false;
    for (auto [CodeNode, IROp] : IR.GetCode(B0)) {
      if (IROp->Op == OP_PARITY) {
        HasParity = true;
      }
    }
    CHECK(HasParity);
  }
}

TEST_CASE("RFCE - FoldScalarZeroInsert does not delete live VZero store when earlier non-zero load is elided") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x60000, 0, 0, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  // Build the 6-step sequence on FPR 0:
  //   S1(non-zero zero-upper scalar) -> L1 -> S2(VZero) -> L2 -> VInsElement(L1, src) -> S3
  // Eliding L1 in VInsElement(L1, src) must NOT decrement S2's read count, so S2
  // (still read by L2) must remain in the IR after S3 overwrites FPR 0.
  Ref GPR0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
  Ref NonZeroScalar = IREmit._Float_FromGPR_S(OpSize::i32Bit, OpSize::i32Bit, GPR0);
  Ref S1 = IREmit._StoreRegister(NonZeroScalar, OpSize::i128Bit);
  S1->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;

  Ref L1 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);

  Ref VZero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
  Ref S2 = IREmit._StoreRegister(VZero, OpSize::i128Bit);
  S2->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;

  Ref L2 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);

  Ref GPR1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
  Ref SrcScalar = IREmit._Float_FromGPR_S(OpSize::i32Bit, OpSize::i32Bit, GPR1);
  Ref Ins = IREmit._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 0, L1, SrcScalar);

  // S3 overwrites FPR 0 with Ins; L2 is kept live by storing it to FPR 1.
  Ref S3 = IREmit._StoreRegister(Ins, OpSize::i128Bit);
  S3->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;

  Ref KeepL2 = IREmit._StoreRegister(L2, OpSize::i128Bit);
  KeepL2->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;

  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/false, /*SVE256=*/false);
  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool FoundS2 = false;
  bool FoundVInsElement = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (CodeNode == S2) {
      FoundS2 = true;
    }
    if (IROp->Op == OP_VINSELEMENT) {
      FoundVInsElement = true;
    }
  }

  // VInsElement(L1, SrcScalar) was elided, and S2 (live via L2) MUST NOT be deleted.
  CHECK_FALSE(FoundVInsElement);
  CHECK(FoundS2);
}

TEST_CASE("RFCE - FoldShiftedALU does not fold Add(L1, L2) across intervening StoreRegister to same GPR") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x61000, 0, 0, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  // L1 reads GPR 0, then GPR 0 is overwritten with GPR 1, then L2 reads GPR 0 again.
  // Add(L1, L2) is NOT 2 * L1 and must NOT be folded into AddShift(..., LSL #1).
  Ref L1 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  Ref OverwriteR0 = IREmit._StoreRegister(R1, OpSize::i64Bit);
  OverwriteR0->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
  Ref L2 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);

  Ref Sum = IREmit._Add(OpSize::i64Bit, L1, L2);
  Ref R2 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
  Ref Final = IREmit._Add(OpSize::i64Bit, R2, Sum);
  Ref Out = IREmit._StoreRegister(Final, OpSize::i64Bit);
  Out->Reg = PhysicalRegister(RegClass::GPRFixed, 3).Raw;

  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/false, /*SVE256=*/false);
  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool FoundAddShift = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (IROp->Op == OP_ADDSHIFT) {
      FoundAddShift = true;
    }
  }
  CHECK_FALSE(FoundAddShift);
}

TEST_CASE("RFCE - FoldScalarZeroInsert respects FEAT_AFP (FPCR.NEP) for 1-input scalar ops") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto PassAFP = CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/true, /*SVE256=*/false);

  // 1. OP_VSTOFGPRINSERT must NOT be rewritten to OP_FLOAT_FROMGPR_S under AFP, and VZero store must stay.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x62000, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref VZero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref S0 = IREmit._StoreRegister(VZero, OpSize::i128Bit);
    S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    Ref L0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref G0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Cvt = IREmit._VSToFGPRInsert(OpSize::i128Bit, OpSize::i64Bit, OpSize::i64Bit, L0, G0, false);
    Ref S1 = IREmit._StoreRegister(Cvt, OpSize::i128Bit);
    S1->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    PassAFP->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasInsert = false;
    bool HasBareFromGPR = false;
    bool HasZeroStore = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasInsert |= (IROp->Op == OP_VSTOFGPRINSERT);
      HasBareFromGPR |= (IROp->Op == OP_FLOAT_FROMGPR_S);
      HasZeroStore |= (CodeNode == S0);
    }
    CHECK(HasInsert);
    CHECK_FALSE(HasBareFromGPR);
    CHECK(HasZeroStore);
  }

  // 2. OP_VSTOFVECTORINSERT must NOT be rewritten to OP_VECTOR_STOF under AFP even if Vector2 is zero-upper.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x62100, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref VZero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref S0 = IREmit._StoreRegister(VZero, OpSize::i128Bit);
    S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    Ref L0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref G0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
    Ref ZeroUpperSrc = IREmit._VCastFromGPR(OpSize::i32Bit, OpSize::i32Bit, G0);
    Ref Cvt = IREmit._VSToFVectorInsert(OpSize::i128Bit, OpSize::i32Bit, OpSize::i32Bit, L0, ZeroUpperSrc, false, false);
    Ref S1 = IREmit._StoreRegister(Cvt, OpSize::i128Bit);
    S1->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    PassAFP->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasInsert = false;
    bool HasBareSToF = false;
    bool HasZeroStore = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasInsert |= (IROp->Op == OP_VSTOFVECTORINSERT);
      HasBareSToF |= (IROp->Op == OP_VECTOR_STOF);
      HasZeroStore |= (CodeNode == S0);
    }
    CHECK(HasInsert);
    CHECK_FALSE(HasBareSToF);
    CHECK(HasZeroStore);
  }

  // 3. OP_FLOAT_FROMGPR_S, scalar OP_VECTOR_STOF, OP_FLOAT_FTOF, and scalar OP_VFSQRT must NOT
  //    be marked zero-upper under AFP (so VInsElement(VZero, op) must NOT be elided).
  for (int Kind = 0; Kind < 4; ++Kind) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x62200 + Kind * 0x100, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref VZero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref G0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
    Ref ZeroUpperVec = IREmit._VCastFromGPR(OpSize::i32Bit, OpSize::i32Bit, G0);
    Ref Producer = nullptr;
    if (Kind == 0) {
      Producer = IREmit._Float_FromGPR_S(OpSize::i32Bit, OpSize::i32Bit, G0);
    } else if (Kind == 1) {
      Producer = IREmit._Vector_SToF(OpSize::i32Bit, OpSize::i32Bit, ZeroUpperVec);
    } else if (Kind == 2) {
      Producer = IREmit._Float_FToF(OpSize::i32Bit, OpSize::i64Bit, ZeroUpperVec);
    } else {
      Producer = IREmit._VFSqrt(OpSize::i32Bit, OpSize::i32Bit, ZeroUpperVec);
    }
    Ref Ins = IREmit._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 0, VZero, Producer);
    Ref S1 = IREmit._StoreRegister(Ins, OpSize::i128Bit);
    S1->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    PassAFP->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasVInsElement = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasVInsElement |= (IROp->Op == OP_VINSELEMENT);
    }
    CHECK(HasVInsElement);
  }

  // 4. Positive control under AFP: OP_VCASTFROMGPR and scalar FPR OP_LOADMEM always zero [127:esize],
  //    so VInsElement(VZero, ...) still folds cleanly.
  for (int Kind = 0; Kind < 2; ++Kind) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x62800 + Kind * 0x100, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref VZero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref G0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Producer = Kind == 0
                     ? Ref(IREmit._VCastFromGPR(OpSize::i32Bit, OpSize::i32Bit, G0))
                     : Ref(IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, G0, OpSize::i32Bit));
    Ref Ins = IREmit._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 0, VZero, Producer);
    Ref S1 = IREmit._StoreRegister(Ins, OpSize::i128Bit);
    S1->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    PassAFP->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasVInsElement = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasVInsElement |= (IROp->Op == OP_VINSELEMENT);
    }
    CHECK_FALSE(HasVInsElement);
  }
}

TEST_CASE("RFCE - narrow compare with zero keeps all live flags") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);

  struct Result {
    OpSize CmpSize = OpSize::iInvalid;
    bool InlineZero = false;
    bool HasAPFLGFromCompare = false;
    bool HasBfe = false;
    uint32_t NumRmif = 0;
    uint8_t Rotate = 0;
    uint8_t Mask = 0;
  };

  auto Run = [&](bool APFLG, OpSize Size, bool FromMemory, uint64_t Imm) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x70000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Src = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    if (FromMemory) {
      Src = IREmit._LoadMem(RegClass::GPR, Size, Src, OpSize::i8Bit);
    }
    Ref Const = IREmit._Constant(Imm);
    IREmit._SubNZCV(Size, Src, Const);
    if (APFLG) {
      IREmit._APFLGFromCompare(Src, Const, false);
    }
    // Every flag is live out of the block.
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(APFLG)->Run(&IREmit);

    Result Out {};
    auto IR = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      if (IROp->Op == OP_SUBNZCV) {
        const auto* Src2 = IR.GetOp<IROp_Header>(IROp->Args[1]);
        Out.CmpSize = IROp->Size;
        Out.InlineZero = Src2->Op == OP_INLINECONSTANT && Src2->C<IROp_InlineConstant>()->Constant == 0;
      } else if (IROp->Op == OP_RMIFNZCV) {
        const auto* Rmif = IROp->C<IROp_RmifNZCV>();
        ++Out.NumRmif;
        Out.Rotate = Rmif->Rotate;
        Out.Mask = Rmif->Mask;
      }
      Out.HasAPFLGFromCompare |= IROp->Op == OP_APFLGFROMCOMPARE;
      Out.HasBfe |= IROp->Op == OP_BFE;
    }
    return Out;
  };

  for (OpSize Size : {OpSize::i8Bit, OpSize::i16Bit}) {
    for (bool FromMemory : {false, true}) {
      // One 32-bit compare for Z, C, V, PF and AF, and N from the top bit of the narrow value.
      const auto Host = Run(true, Size, FromMemory, 0);
      CHECK(Host.CmpSize == OpSize::i32Bit);
      CHECK(Host.InlineZero);
      CHECK_FALSE(Host.HasAPFLGFromCompare);
      CHECK(Host.HasBfe == !FromMemory);
      CHECK(Host.NumRmif == 1);
      CHECK(Host.Rotate == OpSizeAsBits(Size) - 4);
      CHECK(Host.Mask == 0x8);

      // Without PF/AF in NZCV the shifted compare has every flag.
      const auto NoAPFLG = Run(false, Size, FromMemory, 0);
      CHECK(NoAPFLG.CmpSize == Size);
      CHECK(NoAPFLG.InlineZero);
      CHECK(NoAPFLG.NumRmif == 0);

      // N and V of a compare with anything else need the narrow compare.
      const auto NonZero = Run(true, Size, FromMemory, 1);
      CHECK(NonZero.CmpSize == Size);
      CHECK(NonZero.HasAPFLGFromCompare);
      CHECK(NonZero.NumRmif == 0);
    }
  }
}

TEST_CASE("RFCE FoldVectorBitwise - deferred dead-load cleanup preserves canonical LoadRegister for later VBSL") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false);

  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x63000, 0, 0, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  // Mirrors:
  //   vpcmpeqd xmm2, xmm1, xmm1  (%L1 canonical for xmm1)
  //   vpxor    xmm0, xmm0, xmm2  (Pattern 2c removes VCMPEQ; %L1 temporarily hits 0 uses)
  //   vpand    xmm3, xmm3, xmm1  (%L4 -> CanonOf[%L4] == %L1)
  //   vpandn   xmm4, xmm1, xmm4  (%L5 -> CanonOf[%L5] == %L1)
  //   vpor     xmm3, xmm3, xmm4  (Pattern 1 emits VBSL(%L1, ...), reviving %L1)
  Ref L1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
  Ref Eq = IREmit._VCMPEQ(OpSize::i128Bit, OpSize::i32Bit, L1, L1);
  Ref X0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
  Ref Xor = IREmit._VXor(OpSize::i128Bit, X0, Eq);
  Ref S0 = IREmit._StoreRegister(Xor, OpSize::i128Bit);
  S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;

  Ref X3 = IREmit._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);
  Ref L4 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
  Ref And = IREmit._VAnd(OpSize::i128Bit, X3, L4);
  Ref L5 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
  Ref X4 = IREmit._LoadRegister(4, RegClass::FPR, OpSize::i128Bit);
  Ref Andn = IREmit._VAndn(OpSize::i128Bit, X4, L5);
  Ref Or = IREmit._VOr(OpSize::i128Bit, And, Andn);
  Ref S3 = IREmit._StoreRegister(Or, OpSize::i128Bit);
  S3->Reg = PhysicalRegister(RegClass::FPRFixed, 3).Raw;

  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool SawL1InBlock = false;
  bool SawVNot = false;
  Ref BSLMask = nullptr;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (CodeNode == L1) {
      SawL1InBlock = true;
    }
    if (IROp->Op == OP_VNOT) {
      SawVNot = true;
    }
    if (IROp->Op == OP_VBSL) {
      BSLMask = IR.GetNode(IROp->Args[0]);
    }
  }
  CHECK(SawVNot);
  CHECK(BSLMask == L1);
  CHECK(SawL1InBlock);
  CHECK(L1->GetUses() >= 1);
}

TEST_CASE("RFCE FoldVectorBitwise - VNot(VNot(Orig)) preserves 128-bit upper-lane zeroing when Orig is 256-bit") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false);

  // 1. Direct VNot(i128Bit, VNot(i128Bit, LoadRegister(i256Bit))) must NOT elide to the 256-bit load.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x63100, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Orig256 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i256Bit);
    Ref N1 = IREmit._VNot(OpSize::i128Bit, Orig256);
    Ref N2 = IREmit._VNot(OpSize::i128Bit, N1);
    Ref S0 = IREmit._StoreRegister(N2, OpSize::i256Bit);
    S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    Ref StoredVal = IR.GetNode(IR.GetOp<IROp_Header>(S0)->Args[0]);
    CHECK(StoredVal != Orig256);
    CHECK(IR.GetOp<IROp_Header>(StoredVal)->Op == OP_VNOT);
    CHECK(IR.GetOp<IROp_Header>(StoredVal)->Size == OpSize::i128Bit);
  }

  // 2. Pattern 2c VXor(i128Bit, VNot(i128Bit, LoadRegister(i256Bit)), VCMPEQ(X, X)) must NOT elide to Orig256.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x63200, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Orig256 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i256Bit);
    Ref N1 = IREmit._VNot(OpSize::i128Bit, Orig256);
    Ref X2 = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
    Ref Eq = IREmit._VCMPEQ(OpSize::i128Bit, OpSize::i32Bit, X2, X2);
    Ref Xor = IREmit._VXor(OpSize::i128Bit, N1, Eq);
    Ref S0 = IREmit._StoreRegister(Xor, OpSize::i256Bit);
    S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    Ref StoredVal = IR.GetNode(IR.GetOp<IROp_Header>(S0)->Args[0]);
    CHECK(StoredVal != Orig256);
    CHECK(IR.GetOp<IROp_Header>(StoredVal)->Op == OP_VNOT);
    CHECK(IR.GetOp<IROp_Header>(StoredVal)->Size == OpSize::i128Bit);
  }

  // 3. Positive control: matching 128-bit Orig still elides VNot(i128Bit, VNot(i128Bit, Orig128)) -> Orig128.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x63300, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Orig128 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref N1 = IREmit._VNot(OpSize::i128Bit, Orig128);
    Ref N2 = IREmit._VNot(OpSize::i128Bit, N1);
    Ref S0 = IREmit._StoreRegister(N2, OpSize::i128Bit);
    S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    Ref StoredVal = IR.GetNode(IR.GetOp<IROp_Header>(S0)->Args[0]);
    CHECK(StoredVal == Orig128);
  }
}

TEST_CASE("RFCE FoldVectorBitwise - DeferredDeadLoads does not double-unlink load already removed by RemoveInner") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false);

  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x63400, 0, 0, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  // Produce a zero vector stored into FPR 1 (killed below with StoreReads == 1) and loaded by L1.
  Ref Zero = IREmit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0);
  Ref S1 = IREmit._StoreRegister(Zero, OpSize::i128Bit);
  S1->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
  Ref L1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);

  // Pattern 2c folds VXor(X0, VCMPEQ(L1, L1)) -> VNot(X0), dropping L1's uses from 3 to 1 and
  // queuing L1 in DeferredDeadLoads.
  Ref Eq = IREmit._VCMPEQ(OpSize::i128Bit, OpSize::i32Bit, L1, L1);
  Ref X0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
  Ref Xor = IREmit._VXor(OpSize::i128Bit, X0, Eq);
  Ref S0 = IREmit._StoreRegister(Xor, OpSize::i128Bit);
  S0->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;

  // Zero-compare fold VCMPEQ(X2, L1) -> VCMPEQZ(X2) then sees L1 with 1 use, Zero with 1 use,
  // and killed S1 with 1 read, so RemoveInner unlinks L1, S1, and Zero mid-block.
  // DeferredDeadLoads at block end must not unlink L1 a second time.
  Ref X2 = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
  Ref Cmp = IREmit._VCMPEQ(OpSize::i128Bit, OpSize::i32Bit, X2, L1);
  Ref S1Kill = IREmit._StoreRegister(Cmp, OpSize::i128Bit);
  S1Kill->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;

  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  const auto* BlockOp = IR.GetOp<IROp_CodeBlock>(Block);

  fextl::vector<Ref> ForwardNodes;
  bool SawVNot = false;
  bool SawVCMPEQZ = false;
  for (auto It = IR.at(BlockOp->Begin), End = IR.at(BlockOp->Last); It != End; ++It) {
    auto [CodeNode, IROp] = It();
    ForwardNodes.push_back(CodeNode);
    SawVNot |= (IROp->Op == OP_VNOT);
    SawVCMPEQZ |= (IROp->Op == OP_VCMPEQZ);
  }

  fextl::vector<Ref> BackwardNodes;
  auto BackIt = IR.at(BlockOp->Last);
  const auto BeginIt = IR.at(BlockOp->Begin);
  while (BackIt != BeginIt && BackwardNodes.size() <= ForwardNodes.size() + 16) {
    --BackIt;
    auto [CodeNode, IROp] = BackIt();
    BackwardNodes.push_back(CodeNode);
  }

  CHECK(SawVNot);
  CHECK(SawVCMPEQZ);
  REQUIRE(BackIt == BeginIt);
  REQUIRE(ForwardNodes.size() == BackwardNodes.size());
  for (size_t i = 0; i < ForwardNodes.size(); ++i) {
    CHECK(ForwardNodes[i] == BackwardNodes[ForwardNodes.size() - 1 - i]);
  }
  for (Ref Removed : {Zero, S1, L1, Eq, Xor, Cmp}) {
    for (Ref N : ForwardNodes) {
      CHECK(N != Removed);
    }
    for (Ref N : BackwardNodes) {
      CHECK(N != Removed);
    }
  }
}

TEST_CASE("RFCE FoldVectorBitwise - a deferred dead load that is also a dead select mask is removed once") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false);

  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x63400, 0, 0, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  auto Store = [&](Ref Value, uint8_t Reg) {
    Ref S = IREmit._StoreRegister(Value, OpSize::i128Bit);
    S->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
  };

  Ref A = IREmit._LoadRegister(5, RegClass::FPR, OpSize::i128Bit);
  Ref Canonical = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
  Store(Canonical, 6);
  // Mask loses its last use in the compare fold, and again as the mask of the select. Not is its neighbour in the list.
  Ref Mask = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
  Ref Not = IREmit._VNot(OpSize::i128Bit, A);
  Ref Ones = IREmit._VCMPEQ(OpSize::i128Bit, OpSize::i32Bit, Mask, Mask);
  Store(IREmit._VXor(OpSize::i128Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Ones), 0);
  Ref And = IREmit._VAnd(OpSize::i128Bit, IREmit._LoadRegister(3, RegClass::FPR, OpSize::i128Bit), Mask);
  Ref Andn = IREmit._VAndn(OpSize::i128Bit, IREmit._LoadRegister(4, RegClass::FPR, OpSize::i128Bit), Mask);
  Store(IREmit._VOr(OpSize::i128Bit, And, Andn), 3);
  // Removes Not after Mask is gone. A second removal of Mask would link Not back in.
  Store(IREmit._VNot(OpSize::i128Bit, Not), 7);
  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  Pass->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  fextl::vector<Ref> Forward, Backward;
  bool HasSelect = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    Forward.push_back(CodeNode);
    HasSelect |= IROp->Op == OP_VBSL;
    CHECK(CodeNode != Mask);
    CHECK(CodeNode != Not);
  }
  CHECK(HasSelect);

  auto BlockOp = IR.GetOp<IROp_CodeBlock>(Block);
  const auto Begin = IR.at(BlockOp->Begin);
  for (auto It = IR.at(BlockOp->Last);; --It) {
    auto [CodeNode, IROp] = It();
    // GetCode doesn't return the markers at both ends of the block.
    if (IROp->Op != OP_BEGINBLOCK && IROp->Op != OP_ENDBLOCK) {
      Backward.push_back(CodeNode);
    }
    if (It == Begin || Backward.size() > 100) {
      break;
    }
  }
  std::reverse(Backward.begin(), Backward.end());
  std::erase_if(Forward, [&](Ref Node) {
    const auto Op = IR.GetOp<IROp_Header>(Node)->Op;
    return Op == OP_BEGINBLOCK || Op == OP_ENDBLOCK;
  });
  CHECK(Forward == Backward);
}

TEST_CASE("RFCE - FoldShiftedALU finds an addition that only gets there by dropping dead flags") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x64000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Ref X = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Y = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  // The block has no shift. This becomes an Add once its flags are known to be dead, and x + x is x << 1.
  Ref Twice = IREmit._AddWithFlags(OpSize::i64Bit, X, X);
  Ref Store = IREmit._StoreRegister(IREmit._Xor(OpSize::i64Bit, Y, Twice), OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool HasXorShift = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    CHECK(IROp->Op != OP_ADDWITHFLAGS);
    CHECK(IROp->Op != OP_ADD);
    if (IROp->Op == OP_XORSHIFT) {
      HasXorShift = true;
      const auto* Op = IROp->C<IROp_XorShift>();
      CHECK(Op->Shift == ShiftType::LSL);
      CHECK(Op->ShiftAmount == 1);
    }
  }
  CHECK(HasXorShift);
}

TEST_CASE("RFCE - FoldCSSC finds a selection in a block after one without") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x65000, 0, 1, 0, 0);
  auto First = IREmit.CreateCodeNode();
  auto Second = IREmit.CreateCodeNode();
  Header.first->Blocks = IREmit.WrapNode(First);
  IREmit.LinkCodeBlocks(First, Second);

  IREmit.SetCurrentCodeBlock(First);
  Ref Copied = IREmit._StoreRegister(IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit), OpSize::i64Bit);
  Copied->Reg = PhysicalRegister(RegClass::GPRFixed, 4).Raw;
  IREmit._Jump(Second);

  IREmit.SetCurrentCodeBlock(Second);
  Ref X = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Y = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  IREmit._SubNZCV(OpSize::i64Bit, X, Y);
  Ref Min = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::SLT, X, Y);
  Ref Store = IREmit._StoreRegister(Min, OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/true)->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool HasMin = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Second)) {
    CHECK(IROp->Op != OP_NZCVSELECT);
    CHECK(IROp->Op != OP_SUBNZCV);
    HasMin |= IROp->Op == OP_SMIN;
  }
  CHECK(HasMin);
}

TEST_CASE("RFCE - AtomicConstantFoldPass learns whether there are atomic operations") {
  for (bool HasAtomic : {false, true}) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x66000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    // Without the other pass, AtomicConstantFoldPass has to look for itself.
    CHECK(IREmit.ViewIR().GetHeader()->HasAtomicFetch);

    Ref Value = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    if (HasAtomic) {
      Value = IREmit._AtomicFetchSub(OpSize::i32Bit, IREmit._Constant(1), Value);
    }
    Ref Store = IREmit._StoreRegister(Value, OpSize::i64Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);
    CHECK(IREmit.ViewIR().GetHeader()->HasAtomicFetch == HasAtomic);

    CreateAtomicConstantFoldPass()->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasFetchAdd = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      // Subtracting a constant is adding the negative one, which saves a neg.
      CHECK(IROp->Op != OP_ATOMICFETCHSUB);
      HasFetchAdd |= IROp->Op == OP_ATOMICFETCHADD;
    }
    CHECK(HasFetchAdd == HasAtomic);
  }
}

TEST_CASE("RFCE - SinkCarryInvert moves an inversion on through a block that only jumps") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x67000, 0, 1, 0, 0);
  auto Compare = IREmit.CreateCodeNode(true);
  auto Between = IREmit.CreateCodeNode();
  auto UsesCarry = IREmit.CreateCodeNode();
  auto Other1 = IREmit.CreateCodeNode();
  auto Other2 = IREmit.CreateCodeNode();
  Header.first->Blocks = IREmit.WrapNode(Compare);
  IREmit.LinkCodeBlocks(Compare, Between);
  IREmit.LinkCodeBlocks(Between, UsesCarry);
  IREmit.LinkCodeBlocks(UsesCarry, Other1);
  IREmit.LinkCodeBlocks(Other1, Other2);

  auto Exit = [&] {
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());
  };

  IREmit.SetCurrentCodeBlock(Compare);
  Ref X = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Ref Y = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  IREmit._AddNZCV(OpSize::i64Bit, X, Y);
  IREmit._CarryInvert();
  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Between, Other1, CondClass::NEQ, OpSize::i64Bit, true);

  // ProcessBlock sees no inversion here. SinkCarryInvert puts one here first.
  IREmit.SetCurrentCodeBlock(Between);
  IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), UsesCarry, Other2, CondClass::MI, OpSize::i64Bit, true);

  IREmit.SetCurrentCodeBlock(UsesCarry);
  Ref A = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
  Ref B = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
  Ref Store = IREmit._StoreRegister(IREmit._NZCVSelect(OpSize::i64Bit, CondClass::ULT, A, B), OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
  Exit();

  IREmit.SetCurrentCodeBlock(Other1);
  Exit();
  IREmit.SetCurrentCodeBlock(Other2);
  Exit();

  CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  auto Count = [&](Ref Block) {
    uint32_t Inversions = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      Inversions += IROp->Op == OP_CARRYINVERT;
    }
    return Inversions;
  };
  CHECK(Count(Compare) == 0);
  CHECK(Count(Between) == 0);
  CHECK(Count(UsesCarry) == 1);
  CHECK(Count(Other1) == 0);
  CHECK(Count(Other2) == 0);
}

TEST_CASE("RFCE - FoldBitwiseExtrAndBitfield joins two shifts in either order") {
  for (bool LeftFirst : {false, true}) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x68000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Upper = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Lower = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref Left {};
    if (LeftFirst) {
      Left = IREmit._Lshl(OpSize::i64Bit, Upper, IREmit._InlineConstant(40));
    }
    Ref Right = IREmit._Lshr(OpSize::i64Bit, Lower, IREmit._InlineConstant(24));
    if (!LeftFirst) {
      Left = IREmit._Lshl(OpSize::i64Bit, Upper, IREmit._InlineConstant(40));
    }
    Ref Store = IREmit._StoreRegister(IREmit._Or(OpSize::i64Bit, Left, Right), OpSize::i64Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasExtr = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      CHECK(IROp->Op != OP_LSHL);
      CHECK(IROp->Op != OP_LSHR);
      CHECK(IROp->Op != OP_OR);
      HasExtr |= IROp->Op == OP_EXTR;
    }
    CHECK(HasExtr);
  }
}

TEST_CASE("RFCE - FoldVectorBitwise finds a widening multiply of the upper halves alone") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x69000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Ref X = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
  Ref Y = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
  Ref Low = IREmit._VMul(OpSize::i128Bit, OpSize::i16Bit, X, Y);
  Ref High = IREmit._VSMulH(OpSize::i128Bit, OpSize::i16Bit, X, Y);
  // PUNPCKHWD. There is no PUNPCKLWD in the block.
  Ref Store = IREmit._StoreRegister(IREmit._VZip2(OpSize::i128Bit, OpSize::i16Bit, Low, High), OpSize::i128Bit);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, 2).Raw;
  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                       IREmit.Invalid());

  CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool HasProduct = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    CHECK(IROp->Op != OP_VZIP2);
    CHECK(IROp->Op != OP_VMUL);
    CHECK(IROp->Op != OP_VSMULH);
    HasProduct |= IROp->Op == OP_VSMULL2;
  }
  CHECK(HasProduct);
}

TEST_CASE("RFCE - FoldScalarZeroInsert knows nothing about a value that FoldVectorBitwise adds") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  // One pass for all functions, as in a guest thread. Its table of known upper bits keeps its memory between them.
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/false, /*SVE256=*/false);

  auto BeginFunction = [&](uint64_t RIP) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), RIP, 0, 0, 0, 0);
    OrderedNode* First = IREmit.CreateCodeNode(true, 0);
    OrderedNode* Second = IREmit.CreateCodeNode(false, 16);
    Header.first->Blocks = IREmit.WrapNode(First);
    IREmit.LinkCodeBlocks(First, Second);
    return std::pair<OrderedNode*, OrderedNode*> {First, Second};
  };
  auto StoreXMM1 = [&](Ref Value) {
    Ref Store = IREmit._StoreRegister(Value, OpSize::i128Bit);
    Store->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
  };
  auto Exit = [&] {
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());
  };

  // A row of 32-bit loads, so that the table says "zero above bit 32" for all IDs from FirstLoad to LastLoad.
  uint32_t FirstLoad = 0;
  uint32_t LastLoad = 0;
  auto RunLoads = [&] {
    auto [First, Second] = BeginFunction(0x70000);
    IREmit.SetCurrentCodeBlock(First);
    Ref Addr = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    for (uint32_t i = 0; i < 256; ++i) {
      Ref Load = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Addr, OpSize::i32Bit);
      LastLoad = IREmit.ViewIR().GetID(Load).Value;
      if (i == 0) {
        FirstLoad = LastLoad;
      }
    }
    REQUIRE(LastLoad == FirstLoad + 255);

    // Without an insert the table isn't used.
    Ref Dest = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref Src = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
    StoreXMM1(IREmit._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 0, Dest, Src));
    IREmit._Jump(Second);

    IREmit.SetCurrentCodeBlock(Second);
    Exit();
    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    uint32_t Loads = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(First)) {
      Loads += IROp->Op == OP_LOADMEM;
    }
    REQUIRE(Loads == 256);
  };

  // XMM1 is written in the first block, and the second block inserts a scalar into it. Returns if the insert is still there.
  auto RunInsert = [&](bool Compare) {
    auto [First, Second] = BeginFunction(0x71000);
    IREmit.SetCurrentCodeBlock(First);
    if (Compare) {
      // PXOR and PCMPEQD. FoldVectorBitwise replaces the comparison with a new VCMPEQZ, which can have ones in every bit.
      Ref Vector = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref Zero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
      StoreXMM1(IREmit._VCMPEQ(OpSize::i128Bit, OpSize::i32Bit, Vector, Zero));
    } else {
      Ref Addr = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      StoreXMM1(IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Addr, OpSize::i32Bit));
    }
    IREmit._Jump(Second);

    IREmit.SetCurrentCodeBlock(Second);
    Ref Scalar = IREmit._VCastFromGPR(OpSize::i32Bit, OpSize::i32Bit, IREmit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit));
    Ref Dest = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    StoreXMM1(IREmit._VInsElement(OpSize::i128Bit, OpSize::i32Bit, 0, 0, Dest, Scalar));
    Exit();

    const uint32_t CountBefore = IREmit.ViewIR().GetSSACount();
    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    if (Compare) {
      uint32_t CompareID = 0;
      for (auto [CodeNode, IROp] : IR.GetCode(First)) {
        if (IROp->Op == OP_VCMPEQZ) {
          CompareID = IR.GetID(CodeNode).Value;
        }
      }
      // Otherwise this doesn't test anything: the fold has to add a value, and the function before has to have a load with the same ID.
      REQUIRE(CompareID >= CountBefore);
      REQUIRE(CompareID >= FirstLoad);
      REQUIRE(CompareID <= LastLoad);
    }

    uint32_t Inserts = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(Second)) {
      Inserts += IROp->Op == OP_VINSELEMENT;
    }
    return Inserts == 1;
  };

  // The load has zeroes above bit 32, so the insert does nothing.
  CHECK_FALSE(RunInsert(false));

  RunLoads();
  CHECK(RunInsert(true));
}

TEST_CASE("RFCE - a check of the guest code reads all flags") {
  // The check can leave the block, and then the code after it needs the flags of the first compare.
  for (const bool HasCheck : {false, true}) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x6A000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref A = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref B = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    IREmit._SubNZCV(OpSize::i32Bit, A, B);
    IREmit._StorePF(A, OpSize::i32Bit);
    IREmit._StoreAF(A, OpSize::i32Bit);
    if (HasCheck) {
      IREmit._ValidateCode(4, 4, 0x12345678, IREmit.Invalid());
    }
    IREmit._SubNZCV(OpSize::i32Bit, B, A);
    IREmit._StorePF(B, OpSize::i32Bit);
    IREmit._StoreAF(B, OpSize::i32Bit);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    uint32_t Compares = 0, PF = 0, AF = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      Compares += IROp->Op == OP_SUBNZCV;
      PF += IROp->Op == OP_STOREPF;
      AF += IROp->Op == OP_STOREAF;
    }
    const uint32_t Expected = HasCheck ? 2 : 1;
    CHECK(Compares == Expected);
    CHECK(PF == Expected);
    CHECK(AF == Expected);
  }
}

TEST_CASE("RFCE - CmpPairZ dead elimination and PreserveMask tightening (FlagM and APFLG)") {
  enum class LiveAfterKind {
    None,      // All flags dead after CmpPairZ
    OnlyZ,     // Only ZF live (e.g. sete/je followed by flag overwrite)
    ZAndC,     // ZF and CF live (e.g. jbe or setc) -> bit 0 only (RMIF fast path even under APFLG)
    ZAndN,     // ZF and SF/N live -> bit 0 only
    ZAndV,     // ZF and OF/V live -> bit 0 only
    ZAndPF,    // ZF and PF live -> bit 1 under APFLG, 0 under non-APFLG
    ZAndAF,    // ZF and AF live -> bit 1 under APFLG, 0 under non-APFLG
    ZAndCAndP, // ZF, CF, and PF live -> bits 0|1 under APFLG, bit 0 under non-APFLG
    BlockEnd,  // ExitFunction reads all flags -> bits 0|1 under APFLG, bit 0 under non-APFLG
  };

  auto RunCase = [](bool APFLG, LiveAfterKind Kind) -> std::pair<bool, uint8_t> {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x70000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref R2 = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    Ref R3 = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
    IREmit._CmpPairZ(OpSize::i64Bit, R0, R1, R2, R3, 0x3);

    auto EmitKeepGPR = [&](Ref Val) {
      Ref Store = IREmit._StoreRegister(Val, OpSize::i64Bit);
      Store->Reg = PhysicalRegister(RegClass::GPRFixed, 4).Raw;
    };

    if (Kind != LiveAfterKind::None && Kind != LiveAfterKind::BlockEnd) {
      EmitKeepGPR(IREmit._NZCVSelect(OpSize::i64Bit, CondClass::EQ, R0, R1));
    }

    switch (Kind) {
    case LiveAfterKind::None:
    case LiveAfterKind::OnlyZ: break;
    case LiveAfterKind::ZAndC: EmitKeepGPR(IREmit._NZCVSelect(OpSize::i64Bit, CondClass::ULT, R0, R1)); break;
    case LiveAfterKind::ZAndN: EmitKeepGPR(IREmit._NZCVSelect(OpSize::i64Bit, CondClass::MI, R0, R1)); break;
    case LiveAfterKind::ZAndV: EmitKeepGPR(IREmit._NZCVSelect(OpSize::i64Bit, CondClass::VS, R0, R1)); break;
    case LiveAfterKind::ZAndPF: {
      if (APFLG) {
        Ref NZCV = IREmit._LoadNZCV();
        EmitKeepGPR(IREmit._Bfe(OpSize::i32Bit, 1, 26, NZCV));
      } else {
        EmitKeepGPR(IREmit._LoadPF(OpSize::i64Bit));
      }
      break;
    }
    case LiveAfterKind::ZAndAF: {
      if (APFLG) {
        Ref NZCV = IREmit._LoadNZCV();
        EmitKeepGPR(IREmit._Bfe(OpSize::i32Bit, 1, 27, NZCV));
      } else {
        EmitKeepGPR(IREmit._LoadAF(OpSize::i64Bit));
      }
      break;
    }
    case LiveAfterKind::ZAndCAndP: {
      EmitKeepGPR(IREmit._NZCVSelect(OpSize::i64Bit, CondClass::ULT, R0, R1));
      if (APFLG) {
        Ref NZCV = IREmit._LoadNZCV();
        EmitKeepGPR(IREmit._Bfe(OpSize::i32Bit, 1, 26, NZCV));
      } else {
        EmitKeepGPR(IREmit._LoadPF(OpSize::i64Bit));
      }
      break;
    }
    case LiveAfterKind::BlockEnd: break;
    }

    if (Kind != LiveAfterKind::BlockEnd) {
      IREmit._InvalidateFlags(~0U);
    }
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                         IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(APFLG)->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasCmpPairZ = false;
    uint8_t PreserveMask = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      if (IROp->Op == OP_CMPPAIRZ) {
        HasCmpPairZ = true;
        PreserveMask = IROp->C<IROp_CmpPairZ>()->PreserveMask;
      }
    }
    return {HasCmpPairZ, PreserveMask};
  };

  for (const bool APFLG : {false, true}) {
    // All flags dead -> CmpPairZ eliminated completely.
    CHECK(RunCase(APFLG, LiveAfterKind::None) == std::pair<bool, uint8_t> {false, 0x0});

    // Only Z live -> CmpPairZ kept, PreserveMask == 0 (cmp+ccmp only, no mrs/rmif/msr).
    CHECK(RunCase(APFLG, LiveAfterKind::OnlyZ) == std::pair<bool, uint8_t> {true, 0x0});

    // Any of C/N/V live with PF/AF dead -> bit 0 only (RMIF fast path under both FlagM and APFLG).
    CHECK(RunCase(APFLG, LiveAfterKind::ZAndC) == std::pair<bool, uint8_t> {true, 0x1});
    CHECK(RunCase(APFLG, LiveAfterKind::ZAndN) == std::pair<bool, uint8_t> {true, 0x1});
    CHECK(RunCase(APFLG, LiveAfterKind::ZAndV) == std::pair<bool, uint8_t> {true, 0x1});

    // PF/AF live alone: bit 1 under APFLG (MSR path), 0 under non-APFLG (PF/AF live in GPRs).
    CHECK(RunCase(APFLG, LiveAfterKind::ZAndPF) == std::pair<bool, uint8_t> {true, APFLG ? 0x2 : 0x0});
    CHECK(RunCase(APFLG, LiveAfterKind::ZAndAF) == std::pair<bool, uint8_t> {true, APFLG ? 0x2 : 0x0});

    // Both N/C/V and PF/AF live (or block exit): 0x3 under APFLG, 0x1 under non-APFLG.
    CHECK(RunCase(APFLG, LiveAfterKind::ZAndCAndP) == std::pair<bool, uint8_t> {true, APFLG ? 0x3 : 0x1});
    CHECK(RunCase(APFLG, LiveAfterKind::BlockEnd) == std::pair<bool, uint8_t> {true, APFLG ? 0x3 : 0x1});
  }
}

TEST_CASE("RFCE - ShiftFlags and RotateFlags live-flag narrowing and elimination") {
  for (const bool APFLG : {false, true}) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    auto Pass = CreateDeadFlagCalculationEliminination(APFLG);

    // 1. ShiftFlags with only ZF live narrows LiveFlags to FLAG_Z (4) and frees Src1 & PFInput.
    {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71000, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref Dst = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Src = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref OldPF = IREmit._LoadPF(OpSize::i64Bit);
      Ref Res = IREmit._Lshl(OpSize::i64Bit, Dst, Src);
      Ref SF = IREmit._ShiftFlags(OpSize::i64Bit, Res, Dst, ShiftType::LSL, Src, OldPF, true);
      if (!APFLG) {
        IREmit._StorePF(SF, OpSize::i64Bit);
      }
      Ref Sel = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::EQ, Res, Src);
      Ref St = IREmit._StoreRegister(Sel, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      Pass->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool FoundSF = false;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        if (IROp->Op == OP_SHIFTFLAGS) {
          FoundSF = true;
          const auto* Op = IROp->C<IROp_ShiftFlags>();
          CHECK(Op->LiveFlags == (1U << 2));
          CHECK(Op->NeedMask);
          CHECK(Op->Src1 == Op->Result);
          if (!APFLG) {
            CHECK(Op->PFInput == Op->Result);
          }
        }
      }
      CHECK(FoundSF);
    }

    // 1b. ShiftFlags clears NeedMask when Src2 is already masked within ShiftMask.
    {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71080, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref Dst = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Src = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref MaskedSrc = IREmit._And(OpSize::i64Bit, Src, IREmit._InlineConstant(0x1F));
      Ref Res = IREmit._Lshl(OpSize::i32Bit, Dst, MaskedSrc);
      IREmit._ShiftFlags(OpSize::i16Bit, Res, Dst, ShiftType::LSL, MaskedSrc, Res, true);
      Ref Sel = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::EQ, Res, Src);
      Ref St = IREmit._StoreRegister(Sel, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      Pass->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool FoundSF = false;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        if (IROp->Op == OP_SHIFTFLAGS) {
          FoundSF = true;
          const auto* Op = IROp->C<IROp_ShiftFlags>();
          CHECK(Op->LiveFlags == (1U << 2));
          CHECK_FALSE(Op->NeedMask);
        }
      }
      CHECK(FoundSF);
    }

    // 2. ShiftFlags eliminated completely even when only APFLG AF is live (AF is undefined for shifts).
    {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71100, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref Dst = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Src = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref Res = IREmit._Lshl(OpSize::i64Bit, Dst, Src);
      IREmit._ShiftFlags(OpSize::i64Bit, Res, Dst, ShiftType::LSL, Src, Res, true);
      if (APFLG) {
        Ref NZCV = IREmit._LoadNZCV();
        Ref AFBit = IREmit._Bfe(OpSize::i32Bit, 1, 27, NZCV);
        Ref St = IREmit._StoreRegister(AFBit, OpSize::i32Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
      } else {
        Ref AF = IREmit._LoadAF(OpSize::i64Bit);
        Ref St = IREmit._StoreRegister(AF, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
      }
      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      Pass->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool FoundSF = false;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        FoundSF |= IROp->Op == OP_SHIFTFLAGS;
      }
      CHECK_FALSE(FoundSF);
    }

    // 3. RotateFlags narrows LiveFlags to C-only and clears PreserveOtherFlags when non-CV flags are dead.
    {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71200, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref Val = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Sh = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref Rot = IREmit._Ror(OpSize::i64Bit, Val, Sh);
      IREmit._RotateFlags(OpSize::i64Bit, Rot, Sh, false);
      Ref Sel = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::ULT, Rot, Val);
      Ref St = IREmit._StoreRegister(Sel, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      Pass->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool FoundRF = false;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        if (IROp->Op == OP_ROTATEFLAGS) {
          FoundRF = true;
          const auto* Op = IROp->C<IROp_RotateFlags>();
          CHECK(Op->LiveFlags == (1U << 1));
          CHECK_FALSE(Op->PreserveOtherFlags);
        }
      }
      CHECK(FoundRF);
    }
  }
}

TEST_CASE("RFCE - RmifNZCV mask narrowing, single-bit LoadNZCV cset, dead-CF ADCX, dead-OF ADOX, and APFLG TestNZ narrowing") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  auto Pass = CreateDeadFlagCalculationEliminination(/*APFLG=*/false);

  // 1. RmifNZCV narrowed to single live bit replaces sole-user LoadNZCV with NZCVSelect(cset) and updates Rotate.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x72000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref OldNZCV = IREmit._LoadNZCV();
    Ref Sum = IREmit._AdcWithFlags(OpSize::i64Bit, R0, R1);
    IREmit._RmifNZCV(OldNZCV, 28, 0xD); // N, Z, V preserved; C from ADCX
    Ref StSum = IREmit._StoreRegister(Sum, OpSize::i64Bit);
    StSum->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    // Only C and V are live (N and Z are dead) -> RmifNZCV narrows to V only -> LoadNZCV becomes cset vs!
    Ref KeepC = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::UGE, R0, R1);
    Ref KeepV = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::VS, R0, R1);
    Ref StC = IREmit._StoreRegister(KeepC, OpSize::i64Bit);
    StC->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
    Ref StV = IREmit._StoreRegister(KeepV, OpSize::i64Bit);
    StV->Reg = PhysicalRegister(RegClass::GPRFixed, 3).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasLoadNZCV = false;
    bool FoundRmif = false;
    uint8_t RmifMask = 0;
    uint8_t RmifRotate = 0;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasLoadNZCV |= (IROp->Op == OP_LOADNZCV || IROp->Op == OP_LOADNZCVONLY);
      if (IROp->Op == OP_RMIFNZCV) {
        FoundRmif = true;
        RmifMask = IROp->C<IROp_RmifNZCV>()->Mask;
        RmifRotate = IROp->C<IROp_RmifNZCV>()->Rotate;
      }
    }
    CHECK_FALSE(HasLoadNZCV);
    CHECK(FoundRmif);
    CHECK(RmifMask == 0x1);
    CHECK(RmifRotate == 0);
  }

  // 2. Dead-CF ADCX with live V/Z downgrades AdcWithFlags -> Adc and drops LoadNZCV + RmifNZCV.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x72100, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref OldNZCV = IREmit._LoadNZCV();
    Ref Sum = IREmit._AdcWithFlags(OpSize::i64Bit, R0, R1);
    IREmit._RmifNZCV(OldNZCV, 28, 0xD);
    Ref StSum = IREmit._StoreRegister(Sum, OpSize::i64Bit);
    StSum->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    Ref KeepZ = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::EQ, R0, R1);
    Ref KeepV = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::VS, R0, R1);
    Ref StZ = IREmit._StoreRegister(KeepZ, OpSize::i64Bit);
    StZ->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
    Ref StV = IREmit._StoreRegister(KeepV, OpSize::i64Bit);
    StV->Reg = PhysicalRegister(RegClass::GPRFixed, 3).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasLoadNZCV = false, HasRmif = false, HasAdcWithFlags = false, HasAdc = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasLoadNZCV |= (IROp->Op == OP_LOADNZCV || IROp->Op == OP_LOADNZCVONLY);
      HasRmif |= (IROp->Op == OP_RMIFNZCV);
      HasAdcWithFlags |= (IROp->Op == OP_ADCWITHFLAGS);
      HasAdc |= (IROp->Op == OP_ADC);
    }
    CHECK_FALSE(HasLoadNZCV);
    CHECK_FALSE(HasRmif);
    CHECK_FALSE(HasAdcWithFlags);
    CHECK(HasAdc);
  }

  // 3. Dead-OF ADOX with live C/Z rewrites to NZCVSelectIncrement(FNU) + Add and drops LoadNZCV/CondSubNZCV/RmifNZCV.
  {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x72200, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref Zero = IREmit._Constant(0);
    Ref OldNZCV = IREmit._LoadNZCV();
    IREmit._CondSubNZCV(OpSize::i32Bit, Zero, Zero, CondClass::FU, 0x0);
    Ref Sum = IREmit._AdcWithFlags(OpSize::i64Bit, R0, R1);
    IREmit._CondSubNZCV(OpSize::i32Bit, Zero, Zero, CondClass::ULT, 0x1);
    IREmit._RmifNZCV(OldNZCV, 28, 0xE);
    Ref StSum = IREmit._StoreRegister(Sum, OpSize::i64Bit);
    StSum->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    Ref KeepC = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::UGE, R0, R1);
    Ref KeepZ = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::EQ, R0, R1);
    Ref StC = IREmit._StoreRegister(KeepC, OpSize::i64Bit);
    StC->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
    Ref StZ = IREmit._StoreRegister(KeepZ, OpSize::i64Bit);
    StZ->Reg = PhysicalRegister(RegClass::GPRFixed, 3).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    Pass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasLoadNZCV = false, HasRmif = false, HasCondSub = false, HasInc = false, HasAdd = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasLoadNZCV |= (IROp->Op == OP_LOADNZCV || IROp->Op == OP_LOADNZCVONLY);
      HasRmif |= (IROp->Op == OP_RMIFNZCV);
      HasCondSub |= (IROp->Op == OP_CONDSUBNZCV);
      HasInc |= (IROp->Op == OP_NZCVSELECTINCREMENT);
      HasAdd |= (IROp->Op == OP_ADD);
    }
    CHECK_FALSE(HasLoadNZCV);
    CHECK_FALSE(HasRmif);
    CHECK_FALSE(HasCondSub);
    CHECK(HasInc);
    CHECK(HasAdd);
  }

  // 4. APFLG: sole-user TestNZ(LoadNZCV, 1 << 26) narrows LoadNZCV to read only FLAG_P,
  //    allowing a preceding dead-NZCV producer (like RmifNZCV on NZCV only) to be eliminated.
  {
    auto APFLGPass = CreateDeadFlagCalculationEliminination(/*APFLG=*/true);
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x72300, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref R1 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref Sum = IREmit._AddWithFlags(OpSize::i64Bit, R0, R1);
    IREmit._RmifNZCV(R0, 0, 0xF); // writes NZCV only, preserves APFLG PF/AF
    Ref NZCV = IREmit._LoadNZCV();
    IREmit._TestNZ(OpSize::i32Bit, NZCV, IREmit._InlineConstant(1ULL << 26));
    Ref Sel = IREmit._NZCVSelect(OpSize::i64Bit, CondClass::NEQ, Sum, R1);
    Ref St = IREmit._StoreRegister(Sel, OpSize::i64Bit);
    St->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    APFLGPass->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool HasRmif = false, HasTestNZ = false, HasSelect = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      HasRmif |= (IROp->Op == OP_RMIFNZCV);
      HasTestNZ |= (IROp->Op == OP_TESTNZ);
      HasSelect |= (IROp->Op == OP_NZCVSELECT);
    }
    CHECK_FALSE(HasRmif);
    CHECK(HasTestNZ);
    CHECK(HasSelect);
  }
}

TEST_CASE("RFCE - SubExtNZCV and SubShiftNZCV dead elimination") {
  auto RunCompare = [](bool UseExt, bool LiveFlags, bool APFLG) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref A = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref B = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref Prod = IREmit._SMull(A, B);
    Ref Low = IREmit._Mul(OpSize::i32Bit, A, B);
    Ref Store = IREmit._StoreRegister(Low, OpSize::i64Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;

    if (UseExt) {
      IREmit._SubExtNZCV(OpSize::i64Bit, Prod, Prod, OpSize::i32Bit, true);
    } else {
      IREmit._SubShiftNZCV(OpSize::i64Bit, Prod, Low, ShiftType::ASR, 63);
    }
    Ref Zero = IREmit._InlineConstant(0);
    IREmit._CondSubNZCV(OpSize::i64Bit, Zero, Zero, CondClass::EQ, 0x1);

    if (!LiveFlags) {
      IREmit._InvalidateFlags(~0U);
    }
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(APFLG)->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    struct Result {
      bool HasSubExt {};
      bool HasSubShift {};
      bool HasCondSub {};
      uint32_t ProdUses {};
    } Res;

    Res.ProdUses = Prod->GetUses();
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      Res.HasSubExt |= IROp->Op == OP_SUBEXTNZCV;
      Res.HasSubShift |= IROp->Op == OP_SUBSHIFTNZCV;
      Res.HasCondSub |= IROp->Op == OP_CONDSUBNZCV;
    }
    return Res;
  };

  for (const bool APFLG : {false, true}) {
    // Dead flags: SubExtNZCV/SubShiftNZCV + CondSubNZCV removed, leaving Prod unused for RA DCE.
    const auto DeadExt = RunCompare(/*UseExt=*/true, /*LiveFlags=*/false, APFLG);
    CHECK_FALSE(DeadExt.HasSubExt);
    CHECK_FALSE(DeadExt.HasCondSub);
    CHECK(DeadExt.ProdUses == 0);

    const auto DeadShift = RunCompare(/*UseExt=*/false, /*LiveFlags=*/false, APFLG);
    CHECK_FALSE(DeadShift.HasSubShift);
    CHECK_FALSE(DeadShift.HasCondSub);
    CHECK(DeadShift.ProdUses == 0);

    // Live flags: keep SubExtNZCV/SubShiftNZCV and CondSubNZCV.
    const auto LiveExt = RunCompare(/*UseExt=*/true, /*LiveFlags=*/true, APFLG);
    CHECK(LiveExt.HasSubExt);
    CHECK(LiveExt.HasCondSub);
    CHECK(LiveExt.ProdUses == 2);

    const auto LiveShift = RunCompare(/*UseExt=*/false, /*LiveFlags=*/true, APFLG);
    CHECK(LiveShift.HasSubShift);
    CHECK(LiveShift.HasCondSub);
    CHECK(LiveShift.ProdUses == 1);
  }
}

TEST_CASE("RFCE - ScalarFPUpperElim pure-SSA dead upper on !AFP, FEAT_AFP, and SVE256") {
  struct Config {
    bool AFP;
    bool SVE256;
  };
  for (const auto Cfg : {Config {false, false}, Config {true, false}, Config {true, true}}) {
    CAPTURE(Cfg.AFP, Cfg.SVE256);
    const OpSize FullSize = Cfg.SVE256 ? OpSize::i256Bit : OpSize::i128Bit;
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Addr = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref SrcGPR = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
    Ref Upper = IREmit._LoadRegister(1, RegClass::FPR, FullSize);
    Ref X2 = IREmit._LoadRegister(2, RegClass::FPR, FullSize);
    Ref X3 = IREmit._LoadRegister(3, RegClass::FPR, FullSize);

    // Pure-SSA scalar inserts whose only consumers read bits [31:0] via 32-bit StoreMem.
    Ref Cvt = IREmit._VSToFGPRInsert(FullSize, OpSize::i32Bit, OpSize::i32Bit, Upper, SrcGPR, Cfg.SVE256);
    Ref Sqrt = IREmit._VFSqrtScalarInsert(FullSize, OpSize::i32Bit, Upper, Cvt, Cfg.SVE256);
    Ref Fma = Cfg.SVE256 ? Sqrt : IREmit._VFMLAScalarInsert(FullSize, OpSize::i32Bit, Upper, Sqrt, X2, X3);
    IREmit._StoreMem(RegClass::FPR, OpSize::i32Bit, Fma, Addr, IREmit.Invalid(), OpSize::i32Bit, MemOffsetType::SXTX, 1);

    IREmit._InvalidateFlags(~0U);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, Cfg.AFP, Cfg.SVE256)->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    bool SawFloatFromGPR = false;
    bool SawNarrowSqrt = false;
    bool SawNarrowFMA = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      CHECK(IROp->Op != OP_VSTOFGPRINSERT);
      CHECK(IROp->Op != OP_VINSELEMENT);
      CHECK(CodeNode != Upper);
      if (IROp->Op == OP_FLOAT_FROMGPR_S) {
        SawFloatFromGPR = true;
      } else if (IROp->Op == OP_VFSQRTSCALARINSERT) {
        SawNarrowSqrt = (IROp->Size == OpSize::i32Bit);
        CHECK_FALSE(IROp->C<IROp_VFSqrtScalarInsert>()->ZeroUpperBits);
      } else if (IROp->Op == OP_VFMLASCALARINSERT) {
        SawNarrowFMA = (IROp->Size == OpSize::i32Bit);
      }
    }
    CHECK(SawFloatFromGPR);
    CHECK(SawNarrowSqrt);
    CHECK(SawNarrowFMA == !Cfg.SVE256);
  }
}

TEST_CASE("RFCE - ScalarFPUpperElim backward TrulyDead, AFP vfmadd231 protection, mixed-width, and fault-safety") {
  auto StoreFPR = [](IREmitter& E, Ref Val, uint8_t Reg) {
    Ref S = E._StoreRegister(Val, OpSize::i128Bit);
    S->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
    return S;
  };

  SECTION("Backward TrulyDead across non-own-upper AVX chain on !AFP and FEAT_AFP") {
    for (const bool AFP : {false, true}) {
      CAPTURE(AFP);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71100, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref Upper1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref SrcGPR = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      Ref Cvt = IREmit._VSToFGPRInsert(OpSize::i128Bit, OpSize::i32Bit, OpSize::i32Bit, Upper1, SrcGPR, false);
      StoreFPR(IREmit, Cvt, 0);

      Ref L0a = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref X2 = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Mul = IREmit._VFMulScalarInsert(OpSize::i128Bit, OpSize::i32Bit, L0a, X2, false);
      StoreFPR(IREmit, Mul, 0);

      Ref L0b = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref X3 = IREmit._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);
      StoreFPR(IREmit, IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, X3, L0b, false), 3);

      // Non-faulting full overwrite kills XMM0 upper bits.
      StoreFPR(IREmit, IREmit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0), 0);
      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, AFP, /*SVE256=*/false)->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool SawFloatFromGPR = false;
      bool SawNarrowMul = false;
      uint32_t Xmm0Stores = 0;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        CHECK(IROp->Op != OP_VSTOFGPRINSERT);
        CHECK(CodeNode != Upper1);
        if (IROp->Op == OP_FLOAT_FROMGPR_S) {
          SawFloatFromGPR = true;
        } else if (IROp->Op == OP_VFMULSCALARINSERT) {
          SawNarrowMul = (IROp->Size == OpSize::i32Bit);
        } else if (IROp->Op == OP_STOREREGISTER && PhysicalRegister(CodeNode).Reg == 0) {
          ++Xmm0Stores;
        }
      }
      CHECK(SawFloatFromGPR);
      CHECK(SawNarrowMul);
      CHECK(Xmm0Stores == 1); // Only the final zeroing overwrite remains.
    }
  }

  SECTION("Live AFP vfmadd231 (Upper == Addend) is not broken, while TrulyDead vfmadd231 narrows") {
    for (const bool KillXmm0 : {false, true}) {
      CAPTURE(KillXmm0);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71200, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref X0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref X1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref X2 = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      // vfmadd213ss xmm0, xmm1, xmm2 -> Store XMM0
      Ref Fma1 = IREmit._VFMLAScalarInsert(OpSize::i128Bit, OpSize::i32Bit, X0, X0, X1, X2);
      StoreFPR(IREmit, Fma1, 0);

      // vfmadd231ss xmm0, xmm1, xmm2 (Upper == Addend == XMM0) -> Store XMM0
      Ref L0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref Fma2 = IREmit._VFMLAScalarInsert(OpSize::i128Bit, OpSize::i32Bit, L0, X1, X2, L0);
      StoreFPR(IREmit, Fma2, 0);

      if (KillXmm0) {
        Ref L0b = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Ref X3 = IREmit._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);
        StoreFPR(IREmit, IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, X3, L0b, false), 3);
        StoreFPR(IREmit, IREmit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0), 0);
      }

      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/true, /*SVE256=*/false)->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      const auto* Fma1Op = IR.GetOp<IROp_Header>(Fma1);
      const auto* Fma2Op = IR.GetOp<IROp_Header>(Fma2);
      if (KillXmm0) {
        CHECK(Fma1Op->Size == OpSize::i32Bit);
        CHECK(Fma2Op->Size == OpSize::i32Bit);
      } else {
        // Live vfmadd231 MUST keep Upper == Addend (Args[0] == Args[3]) and full producer Fma1.
        CHECK(Fma1Op->Size == OpSize::i128Bit);
        CHECK(Fma2Op->Size == OpSize::i128Bit);
        CHECK(Fma2Op->Args[0] == Fma2Op->Args[3]);
      }
    }
  }

  SECTION("Mixed-width 64-bit -> 32-bit live chain and faulting StoreMem preserve full 128-bit insert") {
    for (const bool FaultingMem : {false, true}) {
      CAPTURE(FaultingMem);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71300, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref X0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Ref X1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref X2 = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref Fma64 = IREmit._VFMLAScalarInsert(OpSize::i128Bit, OpSize::i64Bit, X0, X0, X1, X2);
      Ref Store0 = StoreFPR(IREmit, Fma64, 0);

      if (FaultingMem) {
        Ref Addr = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
        Ref L0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        IREmit._StoreMem(RegClass::FPR, OpSize::i32Bit, L0, Addr, IREmit.Invalid(), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, IREmit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0), 0);
      } else {
        Ref L0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Ref Fma32 = IREmit._VFMLAScalarInsert(OpSize::i128Bit, OpSize::i32Bit, L0, L0, X1, X2);
        StoreFPR(IREmit, Fma32, 0);
      }

      IREmit._InvalidateFlags(~0U);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/true, /*SVE256=*/false)->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool SawStore0 = false;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        SawStore0 |= (CodeNode == Store0);
      }
      CHECK(SawStore0);
      const auto* StoredOp = IR.GetOp<IROp_Header>(IR.GetOp<IROp_Header>(Store0)->Args[0]);
      // Store0 MUST still write a full 128-bit value to XMM0 (either unsplit Fma64 or VInsElement(i128Bit, i64Bit)).
      CHECK(StoredOp->Size == OpSize::i128Bit);
      if (StoredOp->Op == OP_VINSELEMENT) {
        CHECK(StoredOp->ElementSize == OpSize::i64Bit);
      } else {
        CHECK(StoredOp == IR.GetOp<IROp_Header>(Fma64));
      }
    }
  }
}

TEST_CASE("RFCE - FoldScalarZeroInsert propagates LoadContext, VInsGPR, and VAndN zero upper bits") {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x71400, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Ref Ctx32 = IREmit._LoadContext(OpSize::i32Bit, RegClass::FPR, 16);
  Ref Gpr = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
  Ref InsGpr = IREmit._VInsGPR(OpSize::i128Bit, OpSize::i32Bit, 0, Ctx32, Gpr);
  Ref Unknown = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
  Ref Masked = IREmit._VAndn(OpSize::i128Bit, InsGpr, Unknown);
  Ref Add = IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, Masked, Unknown, false);
  Ref Store = IREmit._StoreRegister(Add, OpSize::i128Bit);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;

  IREmit._InvalidateFlags(~0U);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 8), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  CreateDeadFlagCalculationEliminination(/*APFLG=*/false, /*CSSC=*/false, /*SHA3=*/false, /*AFP=*/false, /*SVE256=*/false)->Run(&IREmit);

  auto IR = IREmit.ViewIR();
  bool SawVFAdd = false;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    CHECK(IROp->Op != OP_VFADDSCALARINSERT);
    if (IROp->Op == OP_VFADD && IROp->Size == OpSize::i32Bit) {
      SawVFAdd = true;
    }
  }
  CHECK(SawVFAdd);
}

TEST_CASE("RFCE - single-bit SETNE requires dead host flags and preserves the mask width") {
  for (bool APFLG : {false, true}) {
    // One live bit at a time, in RFCE order (V, C, Z, N, P, A).
    for (unsigned Live : {0U, 1U, 2U, 4U, 8U, 16U, 32U}) {
      for (bool Mask : {false, true}) {
        CAPTURE(APFLG, Live, Mask);
        FEXCore::Utils::PooledAllocatorMalloc Allocator;
        IREmitter IREmit(Allocator, false);
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
        auto Block = IREmit.CreateCodeNode();
        IREmit.SetCurrentCodeBlock(Block);
        Header.first->Blocks = IREmit.WrapNode(Block);

        Ref Src = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
        IREmit._TestNZ(OpSize::i64Bit, Src, IREmit._InlineConstant(1ULL << 47));
        Ref Sel =
          IREmit._NZCVSelect(OpSize::i32Bit, CondClass::NEQ, IREmit._InlineConstant(Mask ? 0xFFFF'FFFFULL : 1), IREmit._InlineConstant(0));
        Ref Store = IREmit._StoreRegister(Sel, OpSize::i32Bit);
        Store->Reg = PhysicalRegister(RegClass::GPRFixed, 1).Raw;
        IREmit._RmifNZCV(Src, 0, 0xF & ~Live);
        IREmit._InvalidateFlags(
          ((Live & 16) ? 0 : 1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) | ((Live & 32) ? 0 : 1U << FEXCore::X86State::RFLAG_AF_RAW_LOC));
        IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                             IREmit.Invalid());
        CreateDeadFlagCalculationEliminination(APFLG)->Run(&IREmit);

        // Bit 47 can be extracted with UBFX X. SBFX X would incorrectly set
        // bits 63:32 of a 32-bit mask, so retain that select.
        const bool SeparatePA = !APFLG && (Live == 16 || Live == 32);
        const bool Fold = !Mask && (Live == 0 || SeparatePA);
        auto IR = IREmit.ViewIR();
        const auto* Value = IR.GetOp<IROp_Header>(IR.GetOp<IROp_StoreRegister>(Store)->Value);
        if (Fold) {
          REQUIRE(Value->Op == OP_BFE);
          CHECK(Value->Size == OpSize::i64Bit);
          CHECK(Value->C<IROp_Bfe>()->lsb == 47);
          CHECK(Value->C<IROp_Bfe>()->Width == 1);
        } else {
          CHECK(Value->Op == OP_NZCVSELECT);
        }
      }
    }
  }
}
