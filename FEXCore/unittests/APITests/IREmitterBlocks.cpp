// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"

#include <FEXCore/fextl/vector.h>

namespace {
using namespace FEXCore::IR;

struct TestEmitter final : public IREmitter {
  using IREmitter::IREmitter;

  Ref Next(Ref Block) const {
    Ref Node = Block->Header.Next.GetNode(DualListData.ListBegin());
    return Node == InvalidNode ? nullptr : Node;
  }
  Ref Previous(Ref Block) const {
    Ref Node = Block->Header.Previous.GetNode(DualListData.ListBegin());
    return Node == InvalidNode ? nullptr : Node;
  }
  void CutAfter(Ref Block) {
    Block->Header.Next = InvalidNode->Wrapped(DualListData.ListBegin());
  }
  fextl::vector<Ref> ListFrom(Ref First) const {
    fextl::vector<Ref> List;
    for (Ref Block = First; Block; Block = Next(Block)) {
      List.push_back(Block);
    }
    return List;
  }
};
} // namespace

TEST_CASE("IREmitterBlocks - a block at the end comes after all others") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  TestEmitter Emit(Alloc, false);

  // The second round has to start over.
  for (int Round = 0; Round < 2; ++Round) {
    Emit.ReownOrClaimBuffer();
    Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);

    Ref First = Emit.CreateCodeNode(true, 0);
    Emit.SetCurrentCodeBlock(First);

    // Only one block, which isn't linked to anything
    Ref End1 = Emit.CreateNewCodeBlockAtEnd();
    CHECK(Emit.ListFrom(First) == fextl::vector<Ref> {First, End1});

    // In the middle
    Ref Middle = Emit.CreateNewCodeBlockAfter(First);
    Ref End2 = Emit.CreateNewCodeBlockAtEnd();
    CHECK(Emit.ListFrom(First) == fextl::vector<Ref> {First, Middle, End1, End2});

    // After the last one, from the middle
    Emit.SetCurrentCodeBlock(Middle);
    Ref AfterEnd2 = Emit.CreateNewCodeBlockAfter(End2);
    Ref End3 = Emit.CreateNewCodeBlockAtEnd();
    CHECK(Emit.ListFrom(First) == fextl::vector<Ref> {First, Middle, End1, End2, AfterEnd2, End3});
  }
}

TEST_CASE("IREmitterBlocks - a block at the end doesn't walk through the others") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  TestEmitter Emit(Alloc, false);
  Emit.ReownOrClaimBuffer();
  Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);

  Ref First = Emit.CreateCodeNode(true, 0);
  Ref Second = Emit.CreateCodeNode();
  Ref Third = Emit.CreateCodeNode();
  Emit.LinkCodeBlocks(First, Second);
  Emit.LinkCodeBlocks(Second, Third);
  Emit.SetCurrentCodeBlock(First);

  // A walk from the current block would end right there.
  Emit.CutAfter(First);
  Ref End = Emit.CreateNewCodeBlockAtEnd();
  CHECK(Emit.Previous(End) == Third);
  CHECK(Emit.Next(Third) == End);
  CHECK(Emit.Next(First) == nullptr);
}
