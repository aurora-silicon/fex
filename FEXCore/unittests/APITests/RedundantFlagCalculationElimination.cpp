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
