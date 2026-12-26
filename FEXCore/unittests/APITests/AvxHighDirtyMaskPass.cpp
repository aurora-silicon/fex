// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>

#include <cstdint>
#include <vector>

namespace {
using namespace FEXCore::IR;

constexpr uint32_t HighBegin = offsetof(FEXCore::Core::CPUState, avx_high);
constexpr uint32_t HighSize = sizeof(FEXCore::Core::CPUState::avx_high[0]);

constexpr uint32_t SlotOffset(uint32_t Slot) {
  return HighBegin + Slot * HighSize;
}

std::vector<OrderedNode*> CreateBlocks(IREmitter& E, uint32_t Count) {
  E.ReownOrClaimBuffer();
  auto Header = E._IRHeader(E.Invalid(), 0x60000, 0, Count, 0, 0);
  Header.first->HasAVXHigh = true;
  std::vector<OrderedNode*> Blocks;
  Blocks.reserve(Count);
  for (uint32_t i = 0; i < Count; ++i) {
    Blocks.push_back(E.CreateCodeNode(i == 0, i * 32));
  }
  Header.first->Blocks = E.WrapNode(Blocks[0]);
  for (uint32_t i = 0; i + 1 < Count; ++i) {
    E.LinkCodeBlocks(Blocks[i], Blocks[i + 1]);
  }
  return Blocks;
}

void VerifyBlockDoublyLinkedList(const IRListView& View, const std::vector<Ref>& MustNotContain) {
  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    const Ref BeginNode = View.GetNode(BlockOp->Begin);
    const Ref LastNode = View.GetNode(BlockOp->Last);
    REQUIRE(BeginNode != nullptr);
    REQUIRE(LastNode != nullptr);

    std::vector<Ref> Forward;
    Ref Cur = BeginNode;
    for (size_t Steps = 0; Steps < 1024; ++Steps) {
      Forward.push_back(Cur);
      for (Ref Removed : MustNotContain) {
        CHECK(Cur != Removed);
      }
      if (Cur == LastNode) {
        break;
      }
      REQUIRE(!Cur->Header.Next.IsInvalid());
      Ref Next = View.GetNode(Cur->Header.Next);
      REQUIRE(Next != nullptr);
      REQUIRE(!Next->Header.Previous.IsInvalid());
      CHECK(View.GetNode(Next->Header.Previous) == Cur);
      Cur = Next;
    }
    REQUIRE(Forward.back() == LastNode);

    std::vector<Ref> Backward;
    Cur = LastNode;
    for (size_t Steps = 0; Steps < 1024; ++Steps) {
      Backward.push_back(Cur);
      if (Cur == BeginNode) {
        break;
      }
      REQUIRE(!Cur->Header.Previous.IsInvalid());
      Ref Prev = View.GetNode(Cur->Header.Previous);
      REQUIRE(Prev != nullptr);
      REQUIRE(!Prev->Header.Next.IsInvalid());
      CHECK(View.GetNode(Prev->Header.Next) == Cur);
      Cur = Prev;
    }
    REQUIRE(Backward.back() == BeginNode);
    REQUIRE(Forward.size() == Backward.size());
    for (size_t i = 0; i < Forward.size(); ++i) {
      CHECK(Forward[i] == Backward[Backward.size() - 1 - i]);
    }
  }
}

void RunRAAndValidate(IREmitter& E) {
  auto RA = CreateRegisterAllocationPass(nullptr);
  auto* RAPass = static_cast<RegisterAllocationPass*>(RA.get());
  RAPass->AddRegisters(RegClass::GPR, 7);
  RAPass->AddRegisters(RegClass::GPRFixed, 18);
  RAPass->AddRegisters(RegClass::FPR, 14);
  RAPass->AddRegisters(RegClass::FPRFixed, 16);
  RAPass->SetNumPairRegs(4);
  RA->Run(&E);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  auto Validator = Validation::CreateIRValidation();
  Validator->Run(&E);
#endif
}
} // namespace

TEST_CASE("AvxHighDirtyMaskPass - deduplicates shared adjacent zero producers without corrupting IR list") {
  SECTION("Shared adjacent LoadNamedVectorConstant zero producers in StoreContext ([Z1, Z2, Z1])") {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter E(Alloc, false);
    auto B = CreateBlocks(E, 1);
    E.SetCurrentCodeBlock(B[0]);

    Ref Z1 = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref Z2 = E._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    E._StoreContextFPR(OpSize::i128Bit, Z1, SlotOffset(0));
    E._StoreContextFPR(OpSize::i128Bit, Z2, SlotOffset(1));
    E._StoreContextFPR(OpSize::i128Bit, Z1, SlotOffset(2));
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    auto Pass = CreateAvxHighDirtyMaskPass();
    Pass->Run(&E);

    const auto View = E.ViewIR();
    VerifyBlockDoublyLinkedList(View, {Z1, Z2});

    uint32_t ClearCount = 0;
    uint16_t ClearMask = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_CLEARAVXHIGH) {
          ++ClearCount;
          ClearMask |= IROp->C<IROp_ClearAvxHigh>()->Mask;
        }
      }
    }
    CHECK(ClearCount == 1);
    CHECK(ClearMask == 0x0007U);

    RunRAAndValidate(E);
  }

  SECTION("Shared adjacent Constant(0) GPR producers in StoreContextPair ([C1, C2, C1])") {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter E(Alloc, false);
    auto B = CreateBlocks(E, 1);
    E.SetCurrentCodeBlock(B[0]);

    Ref C1 = E._Constant(0);
    Ref C2 = E._Constant(0);
    E._StoreContextPair(OpSize::i64Bit, RegClass::GPR, C1, C1, SlotOffset(0));
    E._StoreContextPair(OpSize::i64Bit, RegClass::GPR, C2, C2, SlotOffset(1));
    E._StoreContextPair(OpSize::i64Bit, RegClass::GPR, C1, C2, SlotOffset(2));
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    auto Pass = CreateAvxHighDirtyMaskPass();
    Pass->Run(&E);

    const auto View = E.ViewIR();
    VerifyBlockDoublyLinkedList(View, {C1, C2});

    uint32_t ClearCount = 0;
    uint16_t ClearMask = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_CLEARAVXHIGH) {
          ++ClearCount;
          ClearMask |= IROp->C<IROp_ClearAvxHigh>()->Mask;
        }
      }
    }
    CHECK(ClearCount == 1);
    CHECK(ClearMask == 0x0007U);

    RunRAAndValidate(E);
  }
}
