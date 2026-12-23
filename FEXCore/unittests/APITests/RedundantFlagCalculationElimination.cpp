// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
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

TEST_CASE("RFCE - PartialRegisterBfiElimination learns which blocks have bitfield ops") {
  struct Case {
    const char* Name;
    // What the block has after the pass, or OP_LAST if it has none of the ops that matter
    IROps Op;
    Ref (*Build)(IREmitter& IREmit, Ref X, Ref Y);
  };
  constexpr auto Size = OpSize::i64Bit;
  const std::array Cases {
    Case {"addition", OP_LAST, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._Add(Size, X, Y); }},
    Case {"insert", OP_BFI, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._Bfi(Size, 8, 0, X, Y); }},
    Case {"low insert", OP_BFXIL, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._Bfxil(Size, 8, 8, X, Y); }},
    Case {"extract", OP_BFE, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._Add(Size, IREmit._Bfe(Size, 8, 0, X), Y); }},
    Case {"signed", OP_SBFE, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._Add(Size, IREmit._Sbfe(Size, 8, 0, X), Y); }},
    Case {"and", OP_AND, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._And(Size, X, Y); }},
    // These ops only come up in the pass: because the flags are dead, for a compare of the lower bits, and from two shifts.
    Case {"and with dead flags", OP_AND, [](IREmitter& IREmit, Ref X, Ref Y) -> Ref { return IREmit._AndWithFlags(Size, X, Y); }},
    Case {"narrow compare", OP_BFE,
          [](IREmitter& IREmit, Ref X, Ref Y) -> Ref {
            IREmit._SubNZCV(OpSize::i8Bit, X, IREmit._Constant(5));
            return IREmit._NZCVSelect(Size, CondClass::EQ, X, Y);
          }},
    Case {"two shifts", OP_BFE,
          [](IREmitter& IREmit, Ref X, Ref Y) -> Ref {
            Ref Left = IREmit._Lshl(Size, X, IREmit._InlineConstant(8));
            return IREmit._Add(Size, IREmit._Lshr(Size, Left, IREmit._InlineConstant(8)), Y);
          }},
  };

  for (const auto& Test : Cases) {
    // The other block only has a copy.
    for (bool CaseFirst : {false, true}) {
      CAPTURE(Test.Name, CaseFirst);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x67000, 0, 1, 0, 0);
      auto First = IREmit.CreateCodeNode();
      auto Second = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(First);
      IREmit.LinkCodeBlocks(First, Second);

      const auto Fill = [&](bool WithCase) {
        Ref Value = IREmit._LoadRegister(0, RegClass::GPR, Size);
        if (WithCase) {
          Value = Test.Build(IREmit, Value, IREmit._LoadRegister(1, RegClass::GPR, Size));
        }
        Ref Store = IREmit._StoreRegister(Value, Size);
        Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
        IREmit._InvalidateFlags(~0U);
      };

      IREmit.SetCurrentCodeBlock(First);
      Fill(CaseFirst);
      IREmit._Jump(Second);
      IREmit.SetCurrentCodeBlock(Second);
      Fill(!CaseFirst);
      IREmit._ExitFunction(Size, IREmit._InlineEntrypointOffset(Size, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

      // Without the pass, PartialRegisterBfiElimination has to look for itself.
      CHECK(IREmit.ViewIR().GetOp<IROp_CodeBlock>(Ref(First))->HasBitfieldOps);
      CHECK(IREmit.ViewIR().GetOp<IROp_CodeBlock>(Ref(Second))->HasBitfieldOps);

      CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      for (Ref Block : {Ref(First), Ref(Second)}) {
        IROps Found = OP_LAST;
        for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
          for (IROps Op : {OP_BFI, OP_BFXIL, OP_BFE, OP_SBFE, OP_AND}) {
            Found = IROp->Op == Op ? Op : Found;
          }
        }
        const bool WithCase = (Block == Ref(First)) == CaseFirst;
        CHECK(Found == (WithCase ? Test.Op : OP_LAST));
        CHECK(IR.GetOp<IROp_CodeBlock>(Block)->HasBitfieldOps == (Found != OP_LAST));
      }
    }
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

TEST_CASE("RFCE - keeps the flags that something reads, whatever the blocks look like") {
  enum class Exit { Leave, Jump, CompareFlags, CompareRegister };
  struct BlockSpec {
    fextl::vector<bool> Writes; ///< Each op writes all flags, or reads them
    Exit End;
    uint32_t Taken;
    uint32_t Next;
  };

  std::mt19937 Rng(0xF1A65);
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);

  for (const bool APFLG : {false, true}) {
    // Used again for all, as in the JIT.
    auto Pass = CreateDeadFlagCalculationEliminination(APFLG);
    size_t Wrong = 0;
    size_t Folded = 0;
    size_t Removed = 0;

    for (int Iter = 0; Iter < 500; ++Iter) {
      const uint32_t Count = 1 + Rng() % 12;
      fextl::vector<BlockSpec> Specs(Count);
      fextl::vector<uint32_t> Order(Count);
      for (uint32_t i = 0; i < Count; ++i) {
        Order[i] = i;
        Specs[i].Writes.resize(Rng() % 4);
        for (size_t Op = 0; Op < Specs[i].Writes.size(); ++Op) {
          Specs[i].Writes[Op] = Rng() % 2 != 0;
        }
        Specs[i].End = static_cast<Exit>(Rng() % 4);
        Specs[i].Taken = Rng() % Count;
        Specs[i].Next = Rng() % Count;
      }
      // The multiblock starts with the first block, the others can come in any order.
      std::shuffle(Order.begin() + 1, Order.end(), Rng);

      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      fextl::vector<Ref> Blocks;
      for (uint32_t i = 0; i < Count; ++i) {
        Blocks.push_back(IREmit.CreateCodeNode(i == 0, i * 16));
      }
      for (uint32_t i = 1; i < Count; ++i) {
        IREmit.LinkCodeBlocks(Blocks[Order[i - 1]], Blocks[Order[i]]);
      }
      Header.first->Blocks = IREmit.WrapNode(Blocks[0]);

      for (uint32_t i = 0; i < Count; ++i) {
        const auto& Spec = Specs[i];
        IREmit.SetCurrentCodeBlock(Blocks[i]);
        for (const bool Write : Spec.Writes) {
          if (Write) {
            Ref Src1 = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
            Ref Src2 = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
            IREmit._AddNZCV(OpSize::i64Bit, Src1, Src2);
          } else {
            Ref Store = IREmit._StoreRegister(IREmit._LoadNZCV(), OpSize::i32Bit);
            Store->Reg = PhysicalRegister(RegClass::GPRFixed, 2).Raw;
          }
        }

        if (Spec.End == Exit::Leave) {
          IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                               IREmit.Invalid());
        } else if (Spec.End == Exit::Jump) {
          IREmit._Jump(Blocks[Spec.Next]);
        } else {
          Ref Value = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
          Ref Zero = IREmit._InlineConstant(0);
          if (Spec.End == Exit::CompareFlags) {
            IREmit._SubNZCV(OpSize::i64Bit, Value, Zero);
            IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Blocks[Spec.Taken], Blocks[Spec.Next], CondClass::EQ, OpSize::i64Bit, true);
          } else {
            IREmit._CondJump(Value, Zero, Blocks[Spec.Taken], Blocks[Spec.Next], CondClass::EQ, OpSize::i64Bit, false);
          }
        }
      }

      // Starts with flags that are read everywhere, and goes through all blocks until nothing changes.
      fextl::vector<uint8_t> LiveIn(Count, 1);
      fextl::vector<uint8_t> LiveOut(Count, 1);
      fextl::vector<size_t> KeptWrites(Count, 0);
      for (bool Changed = true; Changed;) {
        Changed = false;
        for (uint32_t i = 0; i < Count; ++i) {
          const auto& Spec = Specs[i];
          LiveOut[i] = Spec.End == Exit::Leave ? 1 : Spec.End == Exit::Jump ? LiveIn[Spec.Next] : LiveIn[Spec.Taken] | LiveIn[Spec.Next];
          bool Live = LiveOut[i] && Spec.End != Exit::CompareFlags;
          KeptWrites[i] = 0;
          for (size_t Op = Spec.Writes.size(); Op-- > 0;) {
            KeptWrites[i] += Spec.Writes[Op] && Live;
            Live = !Spec.Writes[Op];
          }
          Changed |= LiveIn[i] != Live;
          LiveIn[i] = Live;
        }
      }

      Pass->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      for (uint32_t i = 0; i < Count; ++i) {
        const auto& Spec = Specs[i];
        size_t Writes = 0;
        size_t Compares = 0;
        size_t Jumps = 0;
        bool FromNZCV = false;
        for (auto [CodeNode, IROp] : IR.GetCode(Blocks[i])) {
          Writes += IROp->Op == OP_ADDNZCV;
          Compares += IROp->Op == OP_SUBNZCV;
          if (IROp->Op == OP_CONDJUMP) {
            ++Jumps;
            FromNZCV = IROp->C<IROp_CondJump>()->FromNZCV;
          }
        }

        // A compare with zero becomes a part of the jump if nothing else needs its flags.
        const bool KeepsCompare = Spec.End == Exit::CompareFlags && LiveOut[i];
        Wrong += Writes != KeptWrites[i] || Compares != KeepsCompare || FromNZCV != KeepsCompare ||
                 Jumps != (Spec.End == Exit::CompareFlags || Spec.End == Exit::CompareRegister);
        Folded += Spec.End == Exit::CompareFlags && !KeepsCompare;
        Removed += std::count(Spec.Writes.begin(), Spec.Writes.end(), true) - KeptWrites[i];
      }
    }

    CHECK(Wrong == 0);
    CHECK(Folded > 100);
    CHECK(Removed > 100);
  }
}

// What each op does to the flags is written down here once more, next to what the pass has in its tables. If you change it for an op on
// purpose, check that against the code that the JIT emits for it.
TEST_CASE("RFCE - knows which flags every op reads and writes") {
  // The first four are the bits of RmifNZCV's mask.
  constexpr uint32_t V = 1, C = 2, Z = 4, N = 8, PF = 16, AF = 32;
  constexpr uint32_t NZCV = N | Z | C | V;
  constexpr uint32_t AllFlags = NZCV | PF | AF;
  constexpr auto Size = OpSize::i64Bit;

  // What changes with APFLG, where PF and AF are a part of NZCV.
  enum class PFAF {
    Same,
    Read,
    Written,
    MayBeWritten, ///< Or they stay as they are. So the op reads them, but only if something needs them later.
  };
  enum class Result { None, GPR, FPR };
  struct Sources {
    Ref A, B, VectorA, VectorB;
  };
  struct FlagOp {
    const char* Name;
    uint32_t Reads;
    uint32_t Writes;
    PFAF WithAPFLG;
    Result Type; ///< What to store in a register. Then the op stays, even if nothing needs its flags.
    Ref (*Build)(IREmitter& E, const Sources& Src);
  };

  const FlagOp Ops[] = {
    {"AndWithFlags", 0, NZCV, PFAF::Written, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._AndWithFlags(Size, Src.A, Src.B); }},
    {"AddWithFlags", 0, NZCV, PFAF::Written, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._AddWithFlags(Size, Src.A, Src.B); }},
    {"SubWithFlags", 0, NZCV, PFAF::Written, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._SubWithFlags(Size, Src.A, Src.B); }},
    {"AdcWithFlags", C, NZCV, PFAF::Written, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._AdcWithFlags(Size, Src.A, Src.B); }},
    {"AdcZeroWithFlags", C, NZCV, PFAF::Written, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._AdcZeroWithFlags(Size, Src.A); }},
    {"SbbWithFlags", C, NZCV, PFAF::Written, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._SbbWithFlags(Size, Src.A, Src.B); }},
    {"RDRAND", 0, NZCV, PFAF::Written, Result::GPR, [](IREmitter& E, const Sources&) -> Ref { return E._RDRAND(false); }},
    {"AddNZCV", 0, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._AddNZCV(Size, Src.A, Src.B); }},
    {"SubNZCV", 0, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._SubNZCV(Size, Src.A, Src.B); }},
    {"AdcNZCV", C, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._AdcNZCV(Size, Src.A, Src.B); }},
    {"SbbNZCV", C, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._SbbNZCV(Size, Src.A, Src.B); }},
    {"TestNZ", 0, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._TestNZ(Size, Src.A, Src.B); }},
    {"FCmp", 0, NZCV, PFAF::Written, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._FCmp(Size, Src.VectorA, Src.VectorB); }},
    {"StoreNZCV", 0, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._StoreNZCV(Src.A); }},
    {"AXFlag", Z | C | V, NZCV, PFAF::Written, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._AXFlag(Src.A); }},
    {"SetSmallNZV", 0, N | Z | V, PFAF::Written, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._SetSmallNZV(OpSize::i8Bit, Src.A); }},
    {"InvalidateFlags CF", 0, C, PFAF::Written, Result::None,
     [](IREmitter& E, const Sources&) -> Ref { return E._InvalidateFlags(1U << FEXCore::X86State::RFLAG_CF_RAW_LOC); }},
    {"InvalidateFlags PF", 0, PF, PFAF::Same, Result::None,
     [](IREmitter& E, const Sources&) -> Ref { return E._InvalidateFlags(1U << FEXCore::X86State::RFLAG_PF_RAW_LOC); }},

    {"ShiftFlags", NZCV | PF, NZCV | PF, PFAF::MayBeWritten, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._ShiftFlags(Size, Src.A, Src.A, ShiftType::LSL, Src.B, Src.B, false); }},
    {"CondAddNZCV", N | Z | V, NZCV, PFAF::MayBeWritten, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._CondAddNZCV(Size, Src.A, Src.B, CondClass::SGT, 0); }},
    {"CondSubNZCV", Z | C, NZCV, PFAF::MayBeWritten, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._CondSubNZCV(Size, Src.A, Src.B, CondClass::UGT, 0); }},

    {"RotateFlags", C | V, C | V, PFAF::Same, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._RotateFlags(Size, Src.A, Src.B, true); }},
    {"CarryInvert", C, C, PFAF::Same, Result::None, [](IREmitter& E, const Sources&) -> Ref { return E._CarryInvert(); }},
    {"CmpPairZ", 0, Z, PFAF::Same, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._CmpPairZ(Size, Src.A, Src.B, Src.B, Src.A); }},
    {"RmifNZCV", 0, N | C, PFAF::Same, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._RmifNZCV(Src.A, 0, N | C); }},
    {"StorePF", 0, PF, PFAF::Same, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._StorePF(Src.A, Size); }},
    {"StoreAF", 0, AF, PFAF::Same, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._StoreAF(Src.A, Size); }},
    {"StoreAPFLG PF", 0, PF, PFAF::Same, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._StoreAPFLG(Src.A, Src.B, 1); }},
    {"StoreAPFLG AF", 0, AF, PFAF::Same, Result::None, [](IREmitter& E, const Sources& Src) -> Ref { return E._StoreAPFLG(Src.A, Src.B, 2); }},
    {"APFLGFromCompare", 0, PF | AF, PFAF::Same, Result::None,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._APFLGFromCompare(Src.A, Src.B, false); }},

    {"LoadNZCV", NZCV, 0, PFAF::Read, Result::GPR, [](IREmitter& E, const Sources&) -> Ref { return E._LoadNZCV(); }},
    {"LoadNZCVOnly", NZCV, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources&) -> Ref { return E._LoadNZCVOnly(); }},
    {"LoadPF", PF, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources&) -> Ref { return E._LoadPF(Size); }},
    {"LoadAF", AF, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources&) -> Ref { return E._LoadAF(Size); }},
    {"Adc", C, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources& Src) -> Ref { return E._Adc(Size, Src.A, Src.B); }},
    {"AdcZero", C, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources& Src) -> Ref { return E._AdcZero(Size, Src.A); }},
    {"Sbb", C, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources& Src) -> Ref { return E._Sbb(Size, Src.A, Src.B); }},
    {"Neg", N | V, 0, PFAF::Same, Result::GPR, [](IREmitter& E, const Sources& Src) -> Ref { return E._Neg(Size, Src.A, CondClass::SLT); }},
    {"NZCVSelect", Z | C, 0, PFAF::Same, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._NZCVSelect(Size, CondClass::ULE, Src.A, Src.B); }},
    {"NZCVSelectIncrement", N, 0, PFAF::Same, Result::GPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._NZCVSelectIncrement(Size, CondClass::PL, Src.A, Src.B); }},
    {"NZCVSelectV", V, 0, PFAF::Same, Result::FPR,
     [](IREmitter& E, const Sources& Src) -> Ref { return E._NZCVSelectV(OpSize::i128Bit, CondClass::VC, Src.VectorA, Src.VectorB); }},
  };

  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  const auto StoreGPR = [&](Ref Value, uint32_t Reg) {
    Ref Store = IREmit._StoreRegister(Value, Size);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
  };

  for (const bool APFLG : {false, true}) {
    auto Pass = CreateDeadFlagCalculationEliminination(APFLG);

    for (const auto& Op : Ops) {
      for (uint32_t LiveAfter = 0; LiveAfter <= AllFlags; ++LiveAfter) {
        // One op for each flag, which writes only that. Then the op to test, and reads of the flags in LiveAfter.
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
        Ref Block = IREmit.CreateCodeNode(true, 0);
        Header.first->Blocks = IREmit.WrapNode(Block);
        IREmit.SetCurrentCodeBlock(Block);

        Sources Src {};
        Src.A = IREmit._LoadRegister(0, RegClass::GPR, Size);
        Src.B = IREmit._LoadRegister(1, RegClass::GPR, Size);
        Src.VectorA = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Src.VectorB = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);

        fextl::vector<Ref> Writers;
        for (const uint32_t Flag : {V, C, Z, N}) {
          Writers.push_back(IREmit._RmifNZCV(Src.A, 0, static_cast<uint8_t>(Flag)));
        }
        Writers.push_back(IREmit._StorePF(Src.A, Size));
        Writers.push_back(IREmit._StoreAF(Src.A, Size));

        Ref Tested = Op.Build(IREmit, Src);
        if (Op.Type == Result::GPR) {
          StoreGPR(Tested, 2);
        } else if (Op.Type == Result::FPR) {
          Ref Store = IREmit._StoreRegister(Tested, OpSize::i128Bit);
          Store->Reg = PhysicalRegister(RegClass::FPRFixed, 2).Raw;
        }

        constexpr std::array<CondClass, 4> ReadsOne {CondClass::VS, CondClass::UGE, CondClass::EQ, CondClass::MI};
        for (uint32_t i = 0; i < ReadsOne.size(); ++i) {
          if (LiveAfter & (1U << i)) {
            StoreGPR(IREmit._NZCVSelect(Size, ReadsOne[i], Src.A, Src.B), 3 + i);
          }
        }
        if (LiveAfter & PF) {
          StoreGPR(IREmit._LoadPF(Size), 7);
        }
        if (LiveAfter & AF) {
          StoreGPR(IREmit._LoadAF(Size), 8);
        }
        // The exit would read all flags.
        IREmit._InvalidateFlags(~0U);
        IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                             IREmit.Invalid());

        uint32_t Reads = Op.Reads;
        uint32_t Writes = Op.Writes;
        if (APFLG && Op.WithAPFLG == PFAF::Read) {
          Reads |= PF | AF;
        } else if (APFLG && Op.WithAPFLG == PFAF::Written) {
          Writes |= PF | AF;
        } else if (APFLG && Op.WithAPFLG == PFAF::MayBeWritten) {
          Writes |= PF | AF;
          Reads = (Reads & NZCV) | ((LiveAfter & (PF | AF)) ? PF | AF : 0);
        }
        const bool Stays = Op.Type != Result::None || (Writes & LiveAfter) != 0;
        const uint32_t LiveBefore = Stays ? (LiveAfter & ~Writes) | Reads : LiveAfter;

        Pass->Run(&IREmit);

        bool Stayed = false;
        uint32_t Written = 0;
        auto IR = IREmit.ViewIR();
        for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
          Stayed |= CodeNode == Tested;
          for (size_t i = 0; i < Writers.size(); ++i) {
            Written |= CodeNode == Writers[i] ? 1U << i : 0;
          }
        }

        CAPTURE(APFLG, Op.Name, LiveAfter);
        CHECK(Stayed == Stays);
        CHECK(Written == LiveBefore);
      }
    }
  }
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
