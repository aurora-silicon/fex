// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/map.h>

#include <array>
#include <cstdint>
#include <cstring>

namespace {
using namespace FEXCore::IR;
using Vec = std::array<uint8_t, 16>;

Vec EvalU32x4(const Vec& A, const Vec& B, auto&& Fn) {
  Vec Out {};
  for (size_t i = 0; i < 4; ++i) {
    uint32_t va {}, vb {};
    std::memcpy(&va, A.data() + i * 4, 4);
    std::memcpy(&vb, B.data() + i * 4, 4);
    const uint32_t vr = Fn(i, va, vb);
    std::memcpy(Out.data() + i * 4, &vr, 4);
  }
  return Out;
}

Vec EvalU64x2(const Vec& A, const Vec& B, auto&& Fn) {
  Vec Out {};
  for (size_t i = 0; i < 2; ++i) {
    uint64_t va {}, vb {};
    std::memcpy(&va, A.data() + i * 8, 8);
    std::memcpy(&vb, B.data() + i * 8, 8);
    const uint64_t vr = Fn(i, va, vb);
    std::memcpy(Out.data() + i * 8, &vr, 8);
  }
  return Out;
}

Vec EvalNode(const IRListView& IR, Ref Target, const fextl::map<uint32_t, Vec>& Inputs) {
  fextl::map<uint32_t, Vec> Values = Inputs;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [Node, Op] : IR.GetCode(BlockNode)) {
      const uint32_t ID = IR.GetID(Node).Value;
      if (Values.contains(ID)) {
        continue;
      }
      auto Get = [&](OrderedNodeWrapper W) -> const Vec& {
        return Values.at(W.ID().Value);
      };
      switch (Op->Op) {
      case OP_LOADREGISTER:
      case OP_STOREREGISTER:
      case OP_INLINEENTRYPOINTOFFSET:
      case OP_JUMP:
      case OP_EXITFUNCTION:
      case OP_BEGINBLOCK:
      case OP_ENDBLOCK: break;
      case OP_VDUPFROMGPR: break;
      case OP_VDUPELEMENT: {
        const auto* E = Op->C<IROp_VDupElement>();
        const auto& S = Get(E->Vector);
        Vec Out {};
        const size_t Elem = FEXCore::IR::OpSizeToSize(Op->ElementSize);
        for (size_t i = 0; i < 16; i += Elem) {
          std::memcpy(Out.data() + i, S.data() + E->Index * Elem, Elem);
        }
        Values[ID] = Out;
        break;
      }
      case OP_VINSELEMENT: {
        const auto* E = Op->C<IROp_VInsElement>();
        Vec Out = Get(E->DestVector);
        const auto& S = Get(E->SrcVector);
        const size_t Elem = FEXCore::IR::OpSizeToSize(Op->ElementSize);
        std::memcpy(Out.data() + E->DestIdx * Elem, S.data() + E->SrcIdx * Elem, Elem);
        Values[ID] = Out;
        break;
      }
      case OP_VZIP: {
        const auto& L = Get(Op->Args[0]);
        const auto& H = Get(Op->Args[1]);
        Values[ID] = Op->ElementSize == OpSize::i32Bit ? EvalU32x4(L, H,
                                                                   [&](size_t i, uint32_t, uint32_t) {
                                                                     uint32_t v {};
                                                                     std::memcpy(&v, (i & 1 ? H : L).data() + (i / 2) * 4, 4);
                                                                     return v;
                                                                   }) :
                                                         EvalU64x2(L, H, [&](size_t i, uint64_t, uint64_t) {
                                                           uint64_t v {};
                                                           std::memcpy(&v, (i == 0 ? L : H).data(), 8);
                                                           return v;
                                                         });
        break;
      }
      case OP_VZIP2: {
        const auto& L = Get(Op->Args[0]);
        const auto& H = Get(Op->Args[1]);
        Values[ID] = Op->ElementSize == OpSize::i32Bit ? EvalU32x4(L, H,
                                                                   [&](size_t i, uint32_t, uint32_t) {
                                                                     uint32_t v {};
                                                                     std::memcpy(&v, (i & 1 ? H : L).data() + (2 + i / 2) * 4, 4);
                                                                     return v;
                                                                   }) :
                                                         EvalU64x2(L, H, [&](size_t i, uint64_t, uint64_t) {
                                                           uint64_t v {};
                                                           std::memcpy(&v, (i == 0 ? L : H).data() + 8, 8);
                                                           return v;
                                                         });
        break;
      }
      case OP_VUNZIP: {
        const auto& L = Get(Op->Args[0]);
        const auto& H = Get(Op->Args[1]);
        Values[ID] = EvalU32x4(L, H, [&](size_t i, uint32_t, uint32_t) {
          const Vec& Src = i < 2 ? L : H;
          uint32_t v {};
          std::memcpy(&v, Src.data() + ((i & 1) * 2) * 4, 4);
          return v;
        });
        break;
      }
      case OP_VUNZIP2: {
        const auto& L = Get(Op->Args[0]);
        const auto& H = Get(Op->Args[1]);
        Values[ID] = EvalU32x4(L, H, [&](size_t i, uint32_t, uint32_t) {
          const Vec& Src = i < 2 ? L : H;
          uint32_t v {};
          std::memcpy(&v, Src.data() + ((i & 1) * 2 + 1) * 4, 4);
          return v;
        });
        break;
      }
      case OP_VTRN: {
        const auto& L = Get(Op->Args[0]);
        const auto& H = Get(Op->Args[1]);
        Values[ID] = EvalU32x4(L, H, [&](size_t i, uint32_t, uint32_t) {
          const Vec& Src = (i & 1) ? H : L;
          uint32_t v {};
          std::memcpy(&v, Src.data() + (i & ~1U) * 4, 4);
          return v;
        });
        break;
      }
      case OP_VTRN2: {
        const auto& L = Get(Op->Args[0]);
        const auto& H = Get(Op->Args[1]);
        Values[ID] = EvalU32x4(L, H, [&](size_t i, uint32_t, uint32_t) {
          const Vec& Src = (i & 1) ? H : L;
          uint32_t v {};
          std::memcpy(&v, Src.data() + ((i & ~1U) + 1) * 4, 4);
          return v;
        });
        break;
      }
      case OP_VREV64: {
        const auto& L = Get(Op->Args[0]);
        Vec Out {};
        for (size_t i = 0; i < 4; ++i) {
          std::memcpy(Out.data() + i * 4, L.data() + (i ^ 1U) * 4, 4);
        }
        Values[ID] = Out;
        break;
      }
      case OP_VEXTR: {
        const auto* E = Op->C<IROp_VExtr>();
        // DEF_OP(VExtr) treats VectorLower as the high 128-bit half and VectorUpper as the low 128-bit half.
        const auto& Upper = Get(E->VectorLower);
        const auto& Lower = Get(E->VectorUpper);
        const size_t ByteOff = E->Index * FEXCore::IR::OpSizeToSize(Op->ElementSize);
        std::array<uint8_t, 32> Cat {};
        std::memcpy(Cat.data(), Lower.data(), 16);
        std::memcpy(Cat.data() + 16, Upper.data(), 16);
        Vec Out {};
        std::memcpy(Out.data(), Cat.data() + ByteOff, 16);
        Values[ID] = Out;
        break;
      }
      case OP_LOADNAMEDVECTORINDEXEDCONSTANT: {
        const auto* NV = Op->C<IROp_LoadNamedVectorIndexedConstant>();
        REQUIRE(NV->Constant == IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD);
        REQUIRE((NV->Index & 15U) == 0);
        const uint8_t Imm = static_cast<uint8_t>(NV->Index / 16U);
        Vec Idx {};
        for (size_t lane = 0; lane < 4; ++lane) {
          const uint8_t src_lane = static_cast<uint8_t>((Imm >> (lane * 2)) & 3U);
          for (size_t b = 0; b < 4; ++b) {
            Idx[lane * 4 + b] = static_cast<uint8_t>(src_lane * 4 + b);
          }
        }
        Values[ID] = Idx;
        break;
      }
      case OP_VTBL1: {
        const auto& Tbl = Get(Op->Args[0]);
        const auto& Idx = Get(Op->Args[1]);
        Vec Out {};
        for (size_t i = 0; i < 16; ++i) {
          Out[i] = Idx[i] < 16 ? Tbl[Idx[i]] : 0;
        }
        Values[ID] = Out;
        break;
      }
      default: FAIL("Unexpected op " << static_cast<int>(Op->Op));
      }
    }
  }
  return Values.at(IR.GetID(Target).Value);
}

Vec ExpectedShufpsSelf(const Vec& X, uint8_t Imm) {
  Vec Out {};
  for (size_t lane = 0; lane < 4; ++lane) {
    const uint8_t src_lane = static_cast<uint8_t>((Imm >> (lane * 2)) & 3U);
    std::memcpy(Out.data() + lane * 4, X.data() + src_lane * 4, 4);
  }
  return Out;
}

void InitSingleBlock(IREmitter& Emit, Ref& OutBlock) {
  Emit.ReownOrClaimBuffer();
  auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
  OutBlock = Emit.CreateCodeNode(true);
  Header.first->Blocks = Emit.WrapNode(OutBlock);
  Emit.SetCurrentCodeBlock(OutBlock);
}
} // namespace

TEST_CASE("ConstPropAndDeadStorePass - folds all 256 same-source VTBL2 SHUFPS lookups", "[VectorShuffleFold]") {
  const Vec Input = {0x10, 0x11, 0x12, 0x13, 0x20, 0x21, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33, 0x40, 0x41, 0x42, 0x43};
  for (uint32_t Imm = 0; Imm < 256; ++Imm) {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Ref Block {};
    InitSingleBlock(Emit, Block);
    Ref X = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Idx = Emit._LoadNamedVectorIndexedConstant(OpSize::i128Bit, IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_SHUFPS, Imm * 16U);
    Ref Tbl = Emit._VTBL2(OpSize::i128Bit, X, X, Idx);
    Ref Store = Emit._StoreRegister(Tbl, OpSize::i128Bit);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    auto Pass = CreateConstPropAndDeadStorePass(false);
    Pass->Run(&Emit);

    auto View = Emit.ViewIR();
    uint32_t VTBL2Count = 0;
    uint32_t ShufpsConstCount = 0;
    for (auto [BN, BH] : View.GetBlocks()) {
      for (auto [Node, Op] : View.GetCode(BN)) {
        if (Op->Op == OP_VTBL2) {
          ++VTBL2Count;
        }
        if (Op->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT &&
            Op->C<IROp_LoadNamedVectorIndexedConstant>()->Constant == IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_SHUFPS) {
          ++ShufpsConstCount;
        }
      }
    }
    CAPTURE(Imm);
    CHECK(VTBL2Count == 0);
    CHECK(ShufpsConstCount == 0);

    const auto* StoreOp = View.GetOp<IROp_StoreRegister>(Store);
    Ref ResultNode = View.GetNode(StoreOp->Value);
    fextl::map<uint32_t, Vec> Inputs;
    Inputs[View.GetID(X).Value] = Input;
    CHECK(EvalNode(View, ResultNode, Inputs) == ExpectedShufpsSelf(Input, static_cast<uint8_t>(Imm)));
  }
}

TEST_CASE("ConstPropAndDeadStorePass - leaves distinct-source or non-SHUFPS VTBL2 untouched", "[VectorShuffleFold]") {
  // Distinct sources
  {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Ref Block {};
    InitSingleBlock(Emit, Block);
    Ref X = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Y = Emit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref Idx = Emit._LoadNamedVectorIndexedConstant(OpSize::i128Bit, IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_SHUFPS, 0xFE * 16U);
    Ref Tbl = Emit._VTBL2(OpSize::i128Bit, X, Y, Idx);
    Emit._StoreRegister(Tbl, OpSize::i128Bit);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    auto Pass = CreateConstPropAndDeadStorePass(false);
    Pass->Run(&Emit);
    auto View = Emit.ViewIR();
    uint32_t VTBL2Count = 0;
    for (auto [BN, BH] : View.GetBlocks()) {
      for (auto [Node, Op] : View.GetCode(BN)) {
        VTBL2Count += Op->Op == OP_VTBL2;
      }
    }
    CHECK(VTBL2Count == 1);
  }

  // Non-16-byte-aligned index
  {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Ref Block {};
    InitSingleBlock(Emit, Block);
    Ref X = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Idx = Emit._LoadNamedVectorIndexedConstant(OpSize::i128Bit, IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_SHUFPS, 8U);
    Ref Tbl = Emit._VTBL2(OpSize::i128Bit, X, X, Idx);
    Emit._StoreRegister(Tbl, OpSize::i128Bit);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    auto Pass = CreateConstPropAndDeadStorePass(false);
    Pass->Run(&Emit);
    auto View = Emit.ViewIR();
    uint32_t VTBL2Count = 0;
    for (auto [BN, BH] : View.GetBlocks()) {
      for (auto [Node, Op] : View.GetCode(BN)) {
        VTBL2Count += Op->Op == OP_VTBL2;
      }
    }
    CHECK(VTBL2Count == 1);
  }
}
