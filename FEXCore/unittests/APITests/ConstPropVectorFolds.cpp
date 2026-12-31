// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>

#include <array>
#include <cstdint>
#include <cstring>

using namespace FEXCore::IR;

namespace {
struct ConstPropVectorFixture {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter IREmit {Alloc, false};
  fextl::unique_ptr<Pass> ConstPropPass {CreateConstPropAndDeadStorePass(false)};

  void BeginSingleBlock() {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);
  }

  void EndBlock() {
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineConstant(0x1000), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());
  }

  void RunPass() {
    ConstPropPass->Run(&IREmit);
  }

  uint32_t CountOp(IROps TargetOp) {
    auto IR = IREmit.ViewIR();
    uint32_t Count = 0;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == TargetOp) {
          ++Count;
        }
      }
    }
    return Count;
  }

  const IROp_Header* FindFirstOp(IROps TargetOp) {
    auto IR = IREmit.ViewIR();
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == TargetOp) {
          return IROp;
        }
      }
    }
    return nullptr;
  }
};

uint64_t ReadLane(const std::array<uint8_t, 16>& Vec, OpSize Size, uint8_t Index) {
  const uint32_t Bytes = OpSizeToSize(Size);
  uint64_t Val = 0;
  std::memcpy(&Val, Vec.data() + static_cast<size_t>(Index) * Bytes, Bytes);
  return Val;
}

std::array<uint8_t, 16>
EvalVExtr(const std::array<uint8_t, 16>& LowerHigh, const std::array<uint8_t, 16>& UpperLow, OpSize RegSize, uint8_t ByteShift) {
  const uint32_t RegBytes = OpSizeToSize(RegSize);
  std::array<uint8_t, 32> Concat {};
  std::memcpy(Concat.data(), UpperLow.data(), RegBytes);
  std::memcpy(Concat.data() + RegBytes, LowerHigh.data(), RegBytes);
  std::array<uint8_t, 16> Out {};
  std::memcpy(Out.data(), Concat.data() + ByteShift, RegBytes);
  return Out;
}
} // namespace

TEST_CASE("ConstProp: VDupElement(VCastFromGPR(gpr), 0) folds to VDupFromGPR across element sizes", "[ConstProp][Vector]") {
  for (OpSize DupSize : {OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit}) {
    for (OpSize CastSize : {OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit}) {
      CAPTURE(OpSizeToSize(DupSize), OpSizeToSize(CastSize));
      ConstPropVectorFixture F;
      F.BeginSingleBlock();
      auto& E = F.IREmit;

      Ref GPR = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Ref Cast = E._VCastFromGPR(OpSize::i128Bit, CastSize, GPR);
      // Emit raw OP_VDUPELEMENT via IREmitterBase to test ConstProp's post-forwarding fold directly.
      Ref Dup = E.IREmitterBase::_VDupElement(OpSize::i128Bit, DupSize, Cast, 0);
      Ref Store = E._StoreRegister(Dup, OpSize::i128Bit);
      Store->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
      F.EndBlock();

      REQUIRE(F.CountOp(OP_VDUPELEMENT) == 1);
      F.RunPass();

      if (CastSize >= DupSize) {
        CHECK(F.CountOp(OP_VDUPELEMENT) == 0);
        CHECK(F.CountOp(OP_VCASTFROMGPR) == 0);
        CHECK(F.CountOp(OP_VDUPFROMGPR) == 1);
        const auto* H = F.FindFirstOp(OP_VDUPFROMGPR);
        REQUIRE(H != nullptr);
        CHECK(H->Size == OpSize::i128Bit);
        CHECK(H->ElementSize == DupSize);
        CHECK(F.IREmit.ViewIR().GetNode(H->C<IROp_VDupFromGPR>()->Src) == GPR);
      } else {
        // CastSize < DupSize zero-extends the upper bits of element 0, so folding would read unmasked GPR bits.
        CHECK(F.CountOp(OP_VDUPELEMENT) == 1);
        CHECK(F.CountOp(OP_VCASTFROMGPR) == 1);
        CHECK(F.CountOp(OP_VDUPFROMGPR) == 0);
      }
    }
  }
}

TEST_CASE("ConstProp: VDupElement(VCastFromGPR) respects non-zero index and clobbered LoadRegister", "[ConstProp][Vector]") {
  SECTION("Non-zero index does not fold") {
    ConstPropVectorFixture F;
    F.BeginSingleBlock();
    auto& E = F.IREmit;

    Ref GPR = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Cast = E._VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, GPR);
    Ref Dup = E.IREmitterBase::_VDupElement(OpSize::i128Bit, OpSize::i32Bit, Cast, 1);
    Ref Store = E._StoreRegister(Dup, OpSize::i128Bit);
    Store->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    F.EndBlock();

    REQUIRE(F.CountOp(OP_VDUPELEMENT) == 1);
    F.RunPass();
    CHECK(F.CountOp(OP_VDUPELEMENT) == 1);
    CHECK(F.CountOp(OP_VDUPFROMGPR) == 0);
  }

  SECTION("Clobbered static GPR LoadRegister does not fold") {
    ConstPropVectorFixture F;
    F.BeginSingleBlock();
    auto& E = F.IREmit;

    Ref GPR = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Ref Cast = E._VCastFromGPR(OpSize::i128Bit, OpSize::i64Bit, GPR);
    Ref NewVal = E._Constant(0x12345678ULL);
    Ref Clobber = E._StoreRegister(NewVal, OpSize::i64Bit);
    Clobber->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    Ref Dup = E.IREmitterBase::_VDupElement(OpSize::i128Bit, OpSize::i64Bit, Cast, 0);
    Ref Store = E._StoreRegister(Dup, OpSize::i128Bit);
    Store->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    F.EndBlock();

    REQUIRE(F.CountOp(OP_VDUPELEMENT) == 1);
    F.RunPass();
    CHECK(F.CountOp(OP_VDUPELEMENT) == 1);
    CHECK(F.CountOp(OP_VDUPFROMGPR) == 0);
  }
}

TEST_CASE("ConstProp: VExtractToGPR folds through single and chained VExtr ops accurately", "[ConstProp][Vector]") {
  const std::array<uint8_t, 16> VecA = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F};
  const std::array<uint8_t, 16> VecB = {0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F};

  SECTION("Single 128-bit VExtr across both VectorUpper and VectorLower") {
    for (OpSize ExtSize : {OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit}) {
      const uint32_t ElemBytes = OpSizeToSize(ExtSize);
      for (uint8_t Shift = 0; Shift < 16; ++Shift) {
        for (uint8_t Idx = 0; Idx < 16 / ElemBytes; ++Idx) {
          CAPTURE(ElemBytes, unsigned(Shift), unsigned(Idx));
          ConstPropVectorFixture F;
          F.BeginSingleBlock();
          auto& E = F.IREmit;

          Ref LowHigh = E._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);  // VectorLower = VecB (high half)
          Ref UpperLow = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit); // VectorUpper = VecA (low half)
          Ref Extr = E._VExtr(OpSize::i128Bit, OpSize::i8Bit, LowHigh, UpperLow, Shift);
          Ref Ext = E._VExtractToGPR(OpSize::i128Bit, ExtSize, Extr, Idx);
          Ref Store = E._StoreRegister(Ext, OpSize::i64Bit);
          Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
          F.EndBlock();

          F.RunPass();

          const uint32_t NextByteOff = static_cast<uint32_t>(Shift) + static_cast<uint32_t>(Idx) * ElemBytes;
          const bool InUpper = (NextByteOff + ElemBytes <= 16U);
          const bool InLower = (NextByteOff >= 16U && NextByteOff + ElemBytes <= 32U);
          const bool Aligned = (NextByteOff % ElemBytes == 0);
          const bool ExpectFold = (InUpper || InLower) && Aligned;

          const auto ExpectedVec = EvalVExtr(VecB, VecA, OpSize::i128Bit, Shift);
          const uint64_t ExpectedVal = ReadLane(ExpectedVec, ExtSize, Idx);

          const auto* H = F.FindFirstOp(OP_VEXTRACTTOGPR);
          REQUIRE(H != nullptr);
          const auto* ResExt = H->C<IROp_VExtractToGPR>();

          if (ExpectFold) {
            CHECK(F.CountOp(OP_VEXTR) == 0);
            Ref SrcNode = F.IREmit.ViewIR().GetNode(ResExt->Vector);
            const auto& SrcVec = (SrcNode == UpperLow) ? VecA : VecB;
            CHECK((SrcNode == UpperLow || SrcNode == LowHigh));
            CHECK(ReadLane(SrcVec, ExtSize, ResExt->Index) == ExpectedVal);
          } else {
            CHECK(F.CountOp(OP_VEXTR) == 1);
            CHECK(F.IREmit.ViewIR().GetNode(ResExt->Vector) == Extr);
          }
        }
      }
    }
  }

  SECTION("Chained 2-deep VExtr folds through both hops") {
    ConstPropVectorFixture F;
    F.BeginSingleBlock();
    auto& E = F.IREmit;

    Ref Zero = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref Src = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref Extr1 = E._VExtr(OpSize::i128Bit, OpSize::i8Bit, Zero, Src, 4);
    Ref Extr2 = E._VExtr(OpSize::i128Bit, OpSize::i8Bit, Zero, Extr1, 4);
    Ref Ext = E._VExtractToGPR(OpSize::i128Bit, OpSize::i32Bit, Extr2, 1); // byte 4 + 4 + 4 = byte 12 = lane 3 of Src
    Ref Store = E._StoreRegister(Ext, OpSize::i64Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    F.EndBlock();

    F.RunPass();
    CHECK(F.CountOp(OP_VEXTR) == 0);
    const auto* H = F.FindFirstOp(OP_VEXTRACTTOGPR);
    REQUIRE(H != nullptr);
    const auto* ResExt = H->C<IROp_VExtractToGPR>();
    CHECK(F.IREmit.ViewIR().GetNode(ResExt->Vector) == Src);
    CHECK(ResExt->Index == 3);
  }

  SECTION("Clobbered FPR LoadRegister blocks VExtr fold") {
    ConstPropVectorFixture F;
    F.BeginSingleBlock();
    auto& E = F.IREmit;

    Ref Zero = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref Src = E._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref Extr = E._VExtr(OpSize::i128Bit, OpSize::i8Bit, Zero, Src, 8);
    Ref Clobber = E._StoreRegister(Zero, OpSize::i128Bit);
    Clobber->Reg = PhysicalRegister(RegClass::FPRFixed, 1).Raw;
    Ref Ext = E._VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Extr, 0);
    Ref Store = E._StoreRegister(Ext, OpSize::i64Bit);
    Store->Reg = PhysicalRegister(RegClass::GPRFixed, 0).Raw;
    F.EndBlock();

    F.RunPass();
    CHECK(F.CountOp(OP_VEXTR) == 1);
  }
}
