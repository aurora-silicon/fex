// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/Context/Context.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <vector>

namespace {
using namespace FEXCore::IR;

constexpr uint32_t TestGPRFixed = 18; // 16 GPRs + PF + AF
constexpr uint32_t TestFPRFixed = 16;

void ConfigureRA(RegisterAllocationPass* Pass, uint32_t NumGPR, uint32_t NumFPR, uint32_t PairRegs = 4) {
  Pass->AddRegisters(RegClass::GPR, NumGPR);
  Pass->AddRegisters(RegClass::GPRFixed, TestGPRFixed);
  Pass->AddRegisters(RegClass::FPR, NumFPR);
  Pass->AddRegisters(RegClass::FPRFixed, TestFPRFixed);
  Pass->SetNumPairRegs(PairRegs);
}

struct BlockStats {
  uint32_t ID {};
  uint8_t NumPinnedFPRs {};
  uint64_t PinnedFPRSlots {};
  uint32_t CountOp(IROps Op) const {
    uint32_t N = 0;
    for (IROps O : Ops) {
      if (O == Op) {
        ++N;
      }
    }
    return N;
  }
  std::vector<IROps> Ops;
  std::vector<PhysicalRegister> DestRegs;
};

struct RunResult {
  uint32_t BlockCount {};
  uint32_t SpillSlots {};
  uint32_t SpillOps {};
  uint32_t FillOps {};
  std::vector<BlockStats> Blocks;

  const BlockStats* FindBlock(uint32_t ID) const {
    for (const auto& B : Blocks) {
      if (B.ID == ID) {
        return &B;
      }
    }
    return nullptr;
  }

  uint32_t TotalOpCount(IROps Op) const {
    uint32_t N = 0;
    for (const auto& B : Blocks) {
      N += B.CountOp(Op);
    }
    return N;
  }
};

RunResult CollectStats(const IRListView& View) {
  RunResult R {};
  R.BlockCount = View.GetHeader()->BlockCount;
  R.SpillSlots = View.GetHeader()->SpillSlots;
  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    BlockStats BS {};
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    BS.ID = BlockOp->ID;
    BS.NumPinnedFPRs = BlockOp->NumPinnedFPRs;
    BS.PinnedFPRSlots = BlockOp->PinnedFPRSlots;
    for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
      BS.Ops.push_back(IROp->Op);
      if (GetHasDest(IROp->Op)) {
        BS.DestRegs.push_back(PhysicalRegister(CodeNode));
      }
      if (IROp->Op == OP_SPILLREGISTER) {
        ++R.SpillOps;
      } else if (IROp->Op == OP_FILLREGISTER) {
        ++R.FillOps;
      }
    }
    R.Blocks.push_back(std::move(BS));
  }
  return R;
}

struct EmptyConfigLayer final : public FEXCore::Config::Layer {
  EmptyConfigLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

struct ConfigScope {
  ConfigScope() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyConfigLayer>());
    FEXCore::Config::ReloadMetaLayer();
  }
  ~ConfigScope() {
    FEXCore::Config::Shutdown();
  }
};

template<typename BuildFn>
RunResult RunRAAndValidate(BuildFn&& Build, uint32_t NumGPR = 10, uint32_t NumFPR = 14, uint32_t PairRegs = 4, bool EnableLICM = true,
                           bool Quick = false, const LoopInvariantReadOnlyQuery* ROQuery = nullptr) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter IREmit(Alloc, false);
  Build(IREmit);

  if (Quick) {
    ConfigScope Cfg;
    FEXCore::HostFeatures Features {};
    Features.ProcessFeatures.Is64BitMode = true;
    auto CTX = FEXCore::Context::Context::CreateNewContext(Features);
    auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    PassManager PM(Impl);
    auto* RAPass = PM.GetPass<RegisterAllocationPass>("RA");
    REQUIRE(RAPass != nullptr);
    ConfigureRA(RAPass, NumGPR, NumFPR, PairRegs);
    PM.Run(&IREmit, true, ROQuery);
  } else {
    auto RAPassOwner = CreateRegisterAllocationPass(nullptr, false, EnableLICM);
    auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassOwner.get());
    ConfigureRA(RAPass, NumGPR, NumFPR, PairRegs);
    RAPass->SetReadOnlyMemoryQuery(ROQuery);
    RAPass->Run(&IREmit);
    RAPass->SetReadOnlyMemoryQuery(nullptr);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    auto Validator = Validation::CreateIRValidation();
    Validator->Run(&IREmit);
#endif
  }

  auto View = IREmit.ViewIR();
  CHECK(View.GetHeader()->PostRA);
  return CollectStats(View);
}

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Val, OpSize Size = OpSize::i64Bit) {
  Ref St = IREmit._StoreRegister(Val, Size);
  St->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

void StoreFPR(IREmitter& IREmit, uint8_t Reg, Ref Val, OpSize Size = OpSize::i128Bit) {
  Ref St = IREmit._StoreRegister(Val, Size);
  St->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
}

void EmitExit(IREmitter& IREmit) {
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());
}

// Helper to create a 3-block (Entry -> Loop -> Exit) IR skeleton.
struct SimpleLoopBlocks {
  OrderedNode* Entry {};
  OrderedNode* Loop {};
  OrderedNode* Exit {};
};

SimpleLoopBlocks CreateSimpleLoopSkeleton(IREmitter& IREmit) {
  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 3, 0, 0);
  OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
  OrderedNode* Loop = IREmit.CreateCodeNode(false, 16);
  OrderedNode* Exit = IREmit.CreateCodeNode(false, 64);
  Header.first->Blocks = IREmit.WrapNode(Entry);
  IREmit.LinkCodeBlocks(Entry, Loop);
  IREmit.LinkCodeBlocks(Loop, Exit);
  return {Entry, Loop, Exit};
}

void EmitSimpleLoopLatch(IREmitter& IREmit, OrderedNode* Loop, OrderedNode* Exit) {
  Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
  Ref NextIdx = IREmit._Add(OpSize::i64Bit, Idx, IREmit._InlineConstant(1));
  StoreGPR(IREmit, 1, NextIdx);
  Ref Limit = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
  IREmit._CondJump(NextIdx, Limit, Loop, Exit, CondClass::NEQ, OpSize::i64Bit);
}

} // namespace

TEST_CASE("LICM: EntrypointOffset hoisting and diamond deduplication", "[LICM]") {
  auto Res = RunRAAndValidate([](IREmitter& IREmit) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 6, 0, 0);
    OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
    OrderedNode* Loop = IREmit.CreateCodeNode(false, 16);
    OrderedNode* ThenB = IREmit.CreateCodeNode(false, 32);
    OrderedNode* ElseB = IREmit.CreateCodeNode(false, 48);
    OrderedNode* JoinB = IREmit.CreateCodeNode(false, 64);
    OrderedNode* Exit = IREmit.CreateCodeNode(false, 80);
    Header.first->Blocks = IREmit.WrapNode(Entry);
    IREmit.LinkCodeBlocks(Entry, Loop);
    IREmit.LinkCodeBlocks(Loop, ThenB);
    IREmit.LinkCodeBlocks(ThenB, ElseB);
    IREmit.LinkCodeBlocks(ElseB, JoinB);
    IREmit.LinkCodeBlocks(JoinB, Exit);

    IREmit.SetCurrentCodeBlock(Entry);
    StoreGPR(IREmit, 1, IREmit._Constant(0));
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    Ref Bit = IREmit._And(OpSize::i64Bit, Idx, IREmit._InlineConstant(1));
    IREmit._CondJump(Bit, IREmit._InlineConstant(0), ThenB, ElseB, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(ThenB);
    Ref Rip1 = IREmit._EntrypointOffset(OpSize::i64Bit, 0x200);
    Ref Acc1 = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Rip1);
    StoreGPR(IREmit, 0, Acc1);
    IREmit._Jump(JoinB);

    IREmit.SetCurrentCodeBlock(ElseB);
    Ref Rip2 = IREmit._EntrypointOffset(OpSize::i64Bit, 0x200);
    Ref Acc2 = IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Rip2);
    StoreGPR(IREmit, 0, Acc2);
    IREmit._Jump(JoinB);

    IREmit.SetCurrentCodeBlock(JoinB);
    EmitSimpleLoopLatch(IREmit, Loop, Exit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(Res.SpillOps == 0);
  REQUIRE(Res.FindBlock(0)->CountOp(OP_ENTRYPOINTOFFSET) == 1);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  REQUIRE(Res.FindBlock(2)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  REQUIRE(Res.FindBlock(3)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  REQUIRE(Res.FindBlock(4)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
}

TEST_CASE("LICM: Multi-insn constants hoisted, 1-insn and padded constants stay in loop", "[LICM]") {
  auto Res = RunRAAndValidate([](IREmitter& IREmit) {
    auto B = CreateSimpleLoopSkeleton(IREmit);
    IREmit.SetCurrentCodeBlock(B.Entry);
    StoreGPR(IREmit, 1, IREmit._Constant(0));
    IREmit._Jump(B.Loop);

    IREmit.SetCurrentCodeBlock(B.Loop);
    Ref Acc = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    // Multi-insn 64-bit constant (4 mov/movk insns) -> MUST hoist.
    Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
    // 1-insn constants (zero, movz imm, movn imm, logical imm) -> MUST NOT hoist.
    Ref SmallC = IREmit._Constant(0x1234);
    Ref InvC = IREmit._Constant(static_cast<int64_t>(~0x1234ULL));
    Ref LogC = IREmit._Constant(static_cast<int64_t>(0x5555555555555555ULL));
    // Padded constant (ConstPad::AutoPad) -> MUST NOT hoist.
    Ref PadC = IREmit._Constant(static_cast<int64_t>(0xbf58476d1ce4e5b9ULL), ConstPad::AutoPad);

    Acc = IREmit._Xor(OpSize::i64Bit, Acc, BigC);
    Acc = IREmit._Add(OpSize::i64Bit, Acc, SmallC);
    Acc = IREmit._Xor(OpSize::i64Bit, Acc, InvC);
    Acc = IREmit._And(OpSize::i64Bit, Acc, LogC);
    Acc = IREmit._Xor(OpSize::i64Bit, Acc, PadC);
    StoreGPR(IREmit, 0, Acc);
    EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

    IREmit.SetCurrentCodeBlock(B.Exit);
    EmitExit(IREmit);
  });

  REQUIRE(Res.SpillOps == 0);
  // Entry (block 0) had its initial Constant(0) + the 1 hoisted BigC = 2 constants.
  REQUIRE(Res.FindBlock(0)->CountOp(OP_CONSTANT) == 2);
  // Loop (block 1) keeps SmallC, InvC, LogC, PadC = 4 constants (BigC removed).
  REQUIRE(Res.FindBlock(1)->CountOp(OP_CONSTANT) == 4);
}

TEST_CASE("LICM: Named vector constants hoisted, NAMED_VECTOR_ZERO skipped", "[LICM]") {
  auto Res = RunRAAndValidate([](IREmitter& IREmit) {
    auto B = CreateSimpleLoopSkeleton(IREmit);
    IREmit.SetCurrentCodeBlock(B.Entry);
    StoreGPR(IREmit, 1, IREmit._Constant(0));
    IREmit._Jump(B.Loop);

    IREmit.SetCurrentCodeBlock(B.Loop);
    Ref V0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Mask = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_MOVMASKB);
    Ref Shuf = IREmit._LoadNamedVectorIndexedConstant(OpSize::i128Bit, IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD, 0x27);
    Ref Zero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);

    V0 = IREmit._VAnd(OpSize::i128Bit, V0, Mask);
    V0 = IREmit._VOr(OpSize::i128Bit, V0, Shuf);
    V0 = IREmit._VXor(OpSize::i128Bit, V0, Zero);
    StoreFPR(IREmit, 0, V0);
    EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

    IREmit.SetCurrentCodeBlock(B.Exit);
    EmitExit(IREmit);
  });

  REQUIRE(Res.SpillOps == 0);
  // Preheader has Mask and Shuf; Loop only retains NAMED_VECTOR_ZERO.
  REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
  REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADNAMEDVECTORINDEXEDCONSTANT) == 1);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORINDEXEDCONSTANT) == 0);
}

TEST_CASE("LICM: Read-only context fields hoisted, avx_high and written context excluded", "[LICM]") {
  using CPUState = FEXCore::Core::CPUState;

  SECTION("Read-only fs_cached hoisted while avx_high is never hoisted") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref FS = IREmit._LoadContext(OpSize::i64Bit, RegClass::GPR, offsetof(CPUState, fs_cached));
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), FS);
      StoreGPR(IREmit, 0, Acc);

      Ref AvxHi = IREmit._LoadContext(OpSize::i128Bit, RegClass::FPR, offsetof(CPUState, avx_high));
      Ref V0 = IREmit._VXor(OpSize::i128Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), AvxHi);
      StoreFPR(IREmit, 0, V0);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    // fs_cached hoisted into block 0; avx_high stays in block 1.
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADCONTEXT) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADCONTEXT) == 1);
  }

  SECTION("Written fs_cached stays inside loop") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref FS = IREmit._LoadContext(OpSize::i64Bit, RegClass::GPR, offsetof(CPUState, fs_cached));
      Ref NextFS = IREmit._Add(OpSize::i64Bit, FS, IREmit._InlineConstant(8));
      IREmit._StoreContext(OpSize::i64Bit, RegClass::GPR, NextFS, offsetof(CPUState, fs_cached));
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADCONTEXT) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADCONTEXT) == 1);
  }

  SECTION("ContextClear blocks all LoadContext hoisting") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref FS = IREmit._LoadContext(OpSize::i64Bit, RegClass::GPR, offsetof(CPUState, fs_cached));
      StoreGPR(IREmit, 0, IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), FS));
      IREmit._ContextClear(offsetof(CPUState, avx_high), 64);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADCONTEXT) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADCONTEXT) == 1);
  }
}

TEST_CASE("LICM: Pure ALU and vector bitwise chains hoisted, conditional Neg and 32-bit SRA Bfe excluded", "[LICM]") {
  SECTION("Hoists AddShift + Add chain and VXor(SRA, NamedVectorConst) chain") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      // Invariant GPRs 4 and 5: AddShift + Add chain.
      Ref Base = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref Off = IREmit._LoadRegister(5, RegClass::GPR, OpSize::i64Bit);
      Ref Addr = IREmit._AddShift(OpSize::i64Bit, Base, Off, ShiftType::LSL, 2);
      Ref Addr2 = IREmit._Add(OpSize::i64Bit, Addr, IREmit._InlineConstant(64));
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Addr2);
      StoreGPR(IREmit, 0, Acc);

      // Invariant FPR 3 + NamedVectorConstant -> VXor chain.
      Ref InvV = IREmit._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);
      Ref InvMask = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_PADDSUBPS_INVERT);
      Ref Flipped = IREmit._VXor(OpSize::i128Bit, InvV, InvMask);
      Ref V0 = IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Flipped);
      StoreFPR(IREmit, 0, V0);

      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_ADDSHIFT) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_ADDSHIFT) == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_VXOR) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_VXOR) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 0);
  }

  SECTION("Conditional Neg and standalone 32-bit zero-extending Bfe(SRA) are not hoisted") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref Inv = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      IREmit._SubNZCV(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), IREmit._InlineConstant(0));
      Ref CondNeg = IREmit._Neg(OpSize::i64Bit, Inv, CondClass::NEQ);
      Ref Low32 = IREmit._Bfe(OpSize::i64Bit, 32, 0, Inv);
      Ref Sum = IREmit._Add(OpSize::i64Bit, CondNeg, Low32);
      StoreGPR(IREmit, 0, Sum);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.FindBlock(0)->CountOp(OP_NEG) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_NEG) == 1);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_BFE) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_BFE) == 1);
  }
}

TEST_CASE("LICM: Guest memory loads are never hoisted while RIP anchors still hoist", "[LICM]") {
  SECTION("Store-free RIP-relative LoadMem stays in loop while EntrypointOffset hoists") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      IREmit._GuestOpcode(16, true, false, false, false);
      Ref Ptr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref Elem = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Ptr, Idx, OpSize::i128Bit, MemOffsetType::SXTX, 16);
      Ref Rip = IREmit._EntrypointOffset(OpSize::i64Bit, 0x100);
      Ref Scale = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Rip, IREmit._InlineConstant(16), OpSize::i128Bit, MemOffsetType::SXTX, 1);
      Ref Prod = IREmit._VFMul(OpSize::i128Bit, OpSize::i32Bit, Elem, Scale);
      StoreFPR(IREmit, 0, Prod, OpSize::i128Bit);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_ENTRYPOINTOFFSET) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 2);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  }

  SECTION("First-op invariant-base LoadMem and LoadMemSigned stay in loop for hardware-TSO visibility") {
    auto ResLoadMem = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      IREmit._GuestOpcode(16, true, false, false, false);
      Ref Ptr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref Val = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Ptr, OpSize::i64Bit);
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Val);
      StoreGPR(IREmit, 0, Acc);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(ResLoadMem.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(ResLoadMem.FindBlock(1)->CountOp(OP_LOADMEM) == 1);

    auto ResSigned = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      IREmit._GuestOpcode(16, true, false, false, false);
      Ref Ptr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref Val = IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i32Bit, Ptr, IREmit.Invalid(), OpSize::i32Bit, MemOffsetType::SXTX, 1);
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Val);
      StoreGPR(IREmit, 0, Acc);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(ResSigned.FindBlock(0)->CountOp(OP_LOADMEMSIGNED) == 0);
    REQUIRE(ResSigned.FindBlock(1)->CountOp(OP_LOADMEMSIGNED) == 1);
  }

  SECTION("StoreMem, AtomicFetchAdd, Fence, Yield, ValidateCode, CycleCounter, LoadMemTSO block LoadMem hoisting") {
    enum class Blocker { StoreMem, Atomic, Fence, Yield, ValidateCode, CycleCounter, LoadMemTSO };
    for (Blocker Kind : {Blocker::StoreMem, Blocker::Atomic, Blocker::Fence, Blocker::Yield, Blocker::ValidateCode, Blocker::CycleCounter,
                         Blocker::LoadMemTSO}) {
      auto Res = RunRAAndValidate([Kind](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Ptr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
        Ref Val = (Kind == Blocker::LoadMemTSO) ?
                    IREmit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, Ptr, IREmit.Invalid(), OpSize::i64Bit, MemOffsetType::SXTX, 1) :
                    IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Ptr, OpSize::i64Bit);
        Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Val);
        StoreGPR(IREmit, 0, Acc);

        Ref Dst = IREmit._LoadRegister(5, RegClass::GPR, OpSize::i64Bit);
        switch (Kind) {
        case Blocker::StoreMem: IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Dst, Acc, OpSize::i64Bit); break;
        case Blocker::Atomic: (void)IREmit._AtomicFetchAdd(OpSize::i64Bit, IREmit._Constant(1), Dst); break;
        case Blocker::Fence: IREmit._Fence(FenceType::LoadStore); break;
        case Blocker::Yield: IREmit._Yield(); break;
        case Blocker::ValidateCode: (void)IREmit._ValidateCode(0, 16, 0x1234, IREmit.Invalid()); break;
        case Blocker::CycleCounter: StoreGPR(IREmit, 6, IREmit._CycleCounter(false)); break;
        case Blocker::LoadMemTSO: break;
        }
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      });

      REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
      REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEMTSO) == 0);
    }
  }

  SECTION("Direct and cross-SRA spinlocks never hoist LoadMem") {
    // Direct spinlock: LoadMem -> SubNZCV -> CondJump
    auto ResDirect = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref Ptr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref Flag = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Ptr, OpSize::i32Bit);
      IREmit._SubNZCV(OpSize::i32Bit, Flag, IREmit._InlineConstant(0));
      IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), B.Loop, B.Exit, CondClass::NEQ, OpSize::i32Bit, true);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResDirect.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(ResDirect.FindBlock(1)->CountOp(OP_LOADMEM) == 1);

    // Indirect cross-SRA spinlock: Block1 loads into SRA RAX; Block2 reads SRA RAX -> CondJump
    auto ResCrossSRA = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 4, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Loop1 = IREmit.CreateCodeNode(false, 16);
      OrderedNode* Loop2 = IREmit.CreateCodeNode(false, 32);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 48);
      Header.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, Loop1);
      IREmit.LinkCodeBlocks(Loop1, Loop2);
      IREmit.LinkCodeBlocks(Loop2, Exit);

      IREmit.SetCurrentCodeBlock(Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(Loop1);

      IREmit.SetCurrentCodeBlock(Loop1);
      Ref Ptr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref Flag = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Ptr, OpSize::i32Bit);
      StoreGPR(IREmit, 0, Flag, OpSize::i32Bit);
      IREmit._Jump(Loop2);

      IREmit.SetCurrentCodeBlock(Loop2);
      Ref Loaded = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      IREmit._CondJump(Loaded, IREmit._InlineConstant(0), Loop1, Exit, CondClass::NEQ, OpSize::i32Bit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResCrossSRA.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(ResCrossSRA.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
  }
}

TEST_CASE("LICM: Zero-spill safety under tight ARM64EC 6-GPR budget and PairRegs", "[LICM]") {
  SECTION("High GPR pressure pins 0 GPRs and 0 spills while still hoisting FPR invariants") {
    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Base = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
        // 5 simultaneously live dynamic GPRs on a 6-GPR ARM64EC budget -> PeakGPR = 5, FreeSlotsGPR = 0.
        Ref T0 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(1));
        Ref T1 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(2));
        Ref T2 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(3));
        Ref T3 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(4));
        Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
        Ref Sum = IREmit._Xor(OpSize::i64Bit, T0, T1);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, T2);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, T3);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, BigC);
        StoreGPR(IREmit, 0, Sum);

        // Meanwhile FPR pressure is low -> NamedVectorConstant MUST still hoist into FPR!
        Ref Mask = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_MOVMASKB);
        Ref V0 = IREmit._VAnd(OpSize::i128Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Mask);
        StoreFPR(IREmit, 0, V0);

        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      /*NumGPR=*/6, /*NumFPR=*/14, /*PairRegs=*/4);

    REQUIRE(Res.SpillOps == 0);
    // BigC not hoisted (GPR budget full), Mask IS hoisted (FPR budget free).
    REQUIRE(Res.FindBlock(1)->CountOp(OP_CONSTANT) == 1);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 0);
  }

  SECTION("OP_ALLOCATEGPR(ForPair) preserves aligned pair registers and causes zero spills") {
    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Pair0 = IREmit._AllocateGPR(true);
        Ref Pair1 = IREmit._AllocateGPR(true);
        Ref BigC1 = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
        Ref BigC2 = IREmit._Constant(static_cast<int64_t>(0xbf58476d1ce4e5b9ULL));
        Ref BigC3 = IREmit._Constant(static_cast<int64_t>(0x94d049bb133111ebULL));
        Ref Sum = IREmit._Xor(OpSize::i64Bit, Pair0, Pair1);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, BigC1);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, BigC2);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, BigC3);
        StoreGPR(IREmit, 0, Sum);
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      /*NumGPR=*/6, /*NumFPR=*/14, /*PairRegs=*/4);

    REQUIRE(Res.SpillOps == 0);
  }

  SECTION("Shared non-admitted helper op in preheader never collides with pre-pinned defs") {
    // Two admitted GPR expressions sharing one non-admitted EntrypointOffset child under tight 6-GPR budget.
    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Rip = IREmit._EntrypointOffset(OpSize::i64Bit, 0x400);
        Ref A1 = IREmit._Add(OpSize::i64Bit, Rip, IREmit._InlineConstant(16));
        Ref A2 = IREmit._Add(OpSize::i64Bit, Rip, IREmit._InlineConstant(32));
        Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), A1);
        Acc = IREmit._Xor(OpSize::i64Bit, Acc, A2);
        StoreGPR(IREmit, 0, Acc);
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      /*NumGPR=*/6, /*NumFPR=*/14, /*PairRegs=*/4);

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  }
}

TEST_CASE("LICM: Preheader edge splitting, nested loops, CFG exclusions, and pass toggles", "[LICM]") {
  SECTION("CondJump fallthrough and multi-predecessor entry synthesize dedicated preheader") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 3, 0, 0);
      OrderedNode* Guard = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Loop = IREmit.CreateCodeNode(false, 16);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 64);
      Header.first->Blocks = IREmit.WrapNode(Guard);
      IREmit.LinkCodeBlocks(Guard, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Guard);
      Ref Limit = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      // FalseBlock == Loop immediately follows Guard in layout -> preheader inserted between Guard and Loop.
      IREmit._CondJump(Limit, IREmit._InlineConstant(0), Exit, Loop, CondClass::EQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Loop);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      EmitSimpleLoopLatch(IREmit, Loop, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.BlockCount == 4);
    // Block order: Guard(0) -> Preheader(3) -> Loop(1) -> Exit(2)
    REQUIRE(Res.Blocks.size() == 4);
    REQUIRE(Res.Blocks[0].ID == 0);
    REQUIRE(Res.Blocks[1].ID == 3);
    REQUIRE(Res.Blocks[2].ID == 1);
    REQUIRE(Res.Blocks[1].CountOp(OP_CONSTANT) == 1);
    REQUIRE(Res.Blocks[2].CountOp(OP_CONSTANT) == 0);
  }

  SECTION("Nested inner and outer loops receive disjoint pinned dynamic registers") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 5, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Outer = IREmit.CreateCodeNode(false, 16);
      OrderedNode* Inner = IREmit.CreateCodeNode(false, 32);
      OrderedNode* OuterLatch = IREmit.CreateCodeNode(false, 64);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 80);
      Header.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, Outer);
      IREmit.LinkCodeBlocks(Outer, Inner);
      IREmit.LinkCodeBlocks(Inner, OuterLatch);
      IREmit.LinkCodeBlocks(OuterLatch, Exit);

      IREmit.SetCurrentCodeBlock(Entry);
      StoreGPR(IREmit, 3, IREmit._Constant(0));
      IREmit._Jump(Outer);

      IREmit.SetCurrentCodeBlock(Outer);
      Ref OuterC = IREmit._Constant(static_cast<int64_t>(0xbf58476d1ce4e5b9ULL));
      StoreGPR(IREmit, 0, IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), OuterC));
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(Inner);

      IREmit.SetCurrentCodeBlock(Inner);
      Ref InnerC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), InnerC));
      EmitSimpleLoopLatch(IREmit, Inner, OuterLatch);

      IREmit.SetCurrentCodeBlock(OuterLatch);
      Ref OuterIdx = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit), IREmit._InlineConstant(1));
      StoreGPR(IREmit, 3, OuterIdx);
      IREmit._CondJump(OuterIdx, IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit), Outer, Exit, CondClass::NEQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    // InnerC hoisted out of Inner(2); OuterC hoisted out of Outer(1).
    REQUIRE(Res.FindBlock(2)->CountOp(OP_CONSTANT) == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_CONSTANT) >= 2);
  }

  SECTION("Header == 0, irreducible 2-entry loop, and host-call clobber op are skipped") {
    // 1. Header == 0 (entry block self-loop)
    auto ResEntryLoop = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      OrderedNode* Loop = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 32);
      Header.first->Blocks = IREmit.WrapNode(Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Loop);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      EmitSimpleLoopLatch(IREmit, Loop, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResEntryLoop.BlockCount == 2);
    REQUIRE(ResEntryLoop.FindBlock(0)->CountOp(OP_CONSTANT) == 1);

    // 2. Irreducible 2-entry loop (Entry branches to both LoopA and LoopB; LoopA <-> LoopB cycle)
    auto ResIrreducible = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 4, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* LoopA = IREmit.CreateCodeNode(false, 16);
      OrderedNode* LoopB = IREmit.CreateCodeNode(false, 32);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 48);
      Header.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, LoopA);
      IREmit.LinkCodeBlocks(LoopA, LoopB);
      IREmit.LinkCodeBlocks(LoopB, Exit);

      IREmit.SetCurrentCodeBlock(Entry);
      IREmit._CondJump(IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit), IREmit._InlineConstant(0), LoopA, LoopB, CondClass::NEQ,
                       OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(LoopA);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      IREmit._Jump(LoopB);

      IREmit.SetCurrentCodeBlock(LoopB);
      EmitSimpleLoopLatch(IREmit, LoopA, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResIrreducible.BlockCount == 4);
    REQUIRE(ResIrreducible.FindBlock(1)->CountOp(OP_CONSTANT) == 1);

    // 3. Host-call clobber op (OP_F64SIN) disqualifies loop
    auto ResClobber = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      Ref Sin = IREmit._F64SIN(IREmit._LoadRegister(0, RegClass::FPR, OpSize::i64Bit));
      StoreFPR(IREmit, 0, Sin, OpSize::i64Bit);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResClobber.FindBlock(1)->CountOp(OP_CONSTANT) == 1);
  }

  SECTION("EnableLICM=false and Quick=true skip LICM") {
    auto BuildLoop = [](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    };

    auto ResDisabled = RunRAAndValidate(BuildLoop, 10, 14, 4, /*EnableLICM=*/false, /*Quick=*/false);
    REQUIRE(ResDisabled.FindBlock(1)->CountOp(OP_CONSTANT) == 1);

    auto ResQuick = RunRAAndValidate(BuildLoop, 10, 14, 4, /*EnableLICM=*/true, /*Quick=*/true);
    REQUIRE(ResQuick.FindBlock(1)->CountOp(OP_CONSTANT) == 1);
  }
}

TEST_CASE("LICM: Reused ConstrainedRAPass produces identical output across alternating compiles", "[LICM]") {
  auto ReusedOwner = CreateRegisterAllocationPass(nullptr, false, true);
  auto* ReusedPass = static_cast<RegisterAllocationPass*>(ReusedOwner.get());
  ConfigureRA(ReusedPass, 10, 14, 4);

  auto BuildLoop = [](IREmitter& IREmit, uint64_t ConstVal) {
    auto B = CreateSimpleLoopSkeleton(IREmit);
    IREmit.SetCurrentCodeBlock(B.Entry);
    StoreGPR(IREmit, 1, IREmit._Constant(0));
    IREmit._Jump(B.Loop);

    IREmit.SetCurrentCodeBlock(B.Loop);
    Ref C = IREmit._Constant(static_cast<int64_t>(ConstVal));
    StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), C));
    EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

    IREmit.SetCurrentCodeBlock(B.Exit);
    EmitExit(IREmit);
  };

  auto BuildSingleBlock = [](IREmitter& IREmit) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x20000, 0, 1, 0, 0);
    OrderedNode* B0 = IREmit.CreateCodeNode(true, 0);
    Header.first->Blocks = IREmit.WrapNode(B0);
    IREmit.SetCurrentCodeBlock(B0);
    Ref C = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
    StoreGPR(IREmit, 0, IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), C));
    EmitExit(IREmit);
  };

  auto CompareWithFresh = [&](auto&& Build) {
    FEXCore::Utils::PooledAllocatorMalloc A1;
    IREmitter E1(A1, false);
    Build(E1);
    ReusedPass->Run(&E1);
    auto R1 = CollectStats(E1.ViewIR());

    FEXCore::Utils::PooledAllocatorMalloc A2;
    IREmitter E2(A2, false);
    Build(E2);
    auto FreshOwner = CreateRegisterAllocationPass(nullptr, false, true);
    auto* FreshPass = static_cast<RegisterAllocationPass*>(FreshOwner.get());
    ConfigureRA(FreshPass, 10, 14, 4);
    FreshPass->Run(&E2);
    auto R2 = CollectStats(E2.ViewIR());

    REQUIRE(R1.BlockCount == R2.BlockCount);
    REQUIRE(R1.SpillSlots == R2.SpillSlots);
    REQUIRE(R1.SpillOps == R2.SpillOps);
    REQUIRE(R1.Blocks.size() == R2.Blocks.size());
    for (size_t i = 0; i < R1.Blocks.size(); ++i) {
      REQUIRE(R1.Blocks[i].ID == R2.Blocks[i].ID);
      REQUIRE(R1.Blocks[i].Ops == R2.Blocks[i].Ops);
      REQUIRE(R1.Blocks[i].DestRegs == R2.Blocks[i].DestRegs);
    }
  };

  CompareWithFresh([&](IREmitter& E) { BuildLoop(E, 0x9e3779b97f4a7c15ULL); });
  CompareWithFresh(BuildSingleBlock);
  CompareWithFresh([&](IREmitter& E) { BuildLoop(E, 0xbf58476d1ce4e5b9ULL); });
  CompareWithFresh(BuildSingleBlock);
}

TEST_CASE("LICM: Respects AVXHighPromotion NumPinnedFPRs and preserves preheader metadata", "[LICM]") {
  constexpr uint64_t TestSlots = 0x04030201ULL;

  SECTION("Reused entry preheader and hoisted FPR stay below NumDynamicFPRs - NumPinnedFPRs") {
    auto Res = RunRAAndValidate([&](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      auto View = IREmit.ViewIR();
      View.GetOp<IROp_CodeBlock>(B.Entry)->NumPinnedFPRs = 4;
      View.GetOp<IROp_CodeBlock>(B.Entry)->PinnedFPRSlots = 0;
      View.GetOp<IROp_CodeBlock>(B.Loop)->NumPinnedFPRs = 4;
      View.GetOp<IROp_CodeBlock>(B.Loop)->PinnedFPRSlots = TestSlots;

      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref VecC = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_F80_SIGN_MASK);
      Ref PinnedHigh = IREmit._LoadRegister(GetPinnedFPRBase(true), RegClass::FPR, OpSize::i128Bit);
      Ref Combined = IREmit._VXor(OpSize::i128Bit, PinnedHigh, VecC);
      StoreFPR(IREmit, 0, Combined, OpSize::i128Bit);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.BlockCount == 3);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
    for (const auto& B : Res.Blocks) {
      for (const PhysicalRegister Reg : B.DestRegs) {
        if (Reg.AsRegClass() == RegClass::FPR) {
          REQUIRE(Reg.Reg < 10); // 14 dynamic FPRs - 4 pinned by AVXHighPromotion
        }
      }
    }
  }

  SECTION("Synthesized preheader inherits NumPinnedFPRs and PinnedFPRSlots; mismatched pred is not reused") {
    auto ResSynth = RunRAAndValidate([&](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 3, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Loop = IREmit.CreateCodeNode(false, 0x10);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 0x30);
      Header.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      auto View = IREmit.ViewIR();
      View.GetOp<IROp_CodeBlock>(Entry)->NumPinnedFPRs = 4;
      View.GetOp<IROp_CodeBlock>(Entry)->PinnedFPRSlots = TestSlots;
      View.GetOp<IROp_CodeBlock>(Loop)->NumPinnedFPRs = 4;
      View.GetOp<IROp_CodeBlock>(Loop)->PinnedFPRSlots = TestSlots;

      IREmit.SetCurrentCodeBlock(Entry);
      Ref Cond = IREmit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
      IREmit._CondJump(Cond, IREmit._InlineConstant(0), Exit, Loop, CondClass::EQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Loop);
      Ref VecC = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_F80_SIGN_MASK);
      StoreFPR(IREmit, 0, IREmit._VXor(OpSize::i128Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), VecC), OpSize::i128Bit);
      EmitSimpleLoopLatch(IREmit, Loop, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });

    REQUIRE(ResSynth.BlockCount == 4);
    const auto* Preheader = ResSynth.FindBlock(3);
    REQUIRE(Preheader != nullptr);
    REQUIRE(Preheader->NumPinnedFPRs == 4);
    REQUIRE(Preheader->PinnedFPRSlots == TestSlots);
    REQUIRE(Preheader->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
    REQUIRE(ResSynth.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 0);
    for (const PhysicalRegister Reg : Preheader->DestRegs) {
      if (Reg.AsRegClass() == RegClass::FPR) {
        REQUIRE(Reg.Reg < 10);
      }
    }

    // Pred with NumPinnedFPRs=4 jumping into an unpromoted loop (NumPinnedFPRs=0) must synthesize a fresh preheader.
    auto ResMismatch = RunRAAndValidate([&](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      auto View = IREmit.ViewIR();
      View.GetOp<IROp_CodeBlock>(B.Entry)->NumPinnedFPRs = 4;
      View.GetOp<IROp_CodeBlock>(B.Entry)->PinnedFPRSlots = TestSlots;

      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref VecC = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_F80_SIGN_MASK);
      StoreFPR(IREmit, 0, IREmit._VXor(OpSize::i128Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), VecC), OpSize::i128Bit);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(ResMismatch.BlockCount == 4);
    const auto* FreshPreheader = ResMismatch.FindBlock(3);
    REQUIRE(FreshPreheader != nullptr);
    REQUIRE(FreshPreheader->NumPinnedFPRs == 0);
    REQUIRE(FreshPreheader->PinnedFPRSlots == 0);
    REQUIRE(FreshPreheader->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
    REQUIRE(ResMismatch.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 0);
  }
}

namespace {
struct MockROPage {
  uint64_t PageBase {};
  bool SameImage {true};
};

struct MockROContext {
  std::vector<MockROPage> ROPages;
  uint32_t CallCount {};
  std::vector<uint64_t> QueriedAddrs;
  fextl::vector<uint64_t> OutROCodePages;
  bool OutHasCrossImageROPage {false};

  static bool Callback(void* UserData, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) {
    auto* Self = static_cast<MockROContext*>(UserData);
    ++Self->CallCount;
    Self->QueriedAddrs.push_back(Address);
    if (SameImageSection) {
      *SameImageSection = false;
    }
    if (Size == 0 || Address + Size < Address) {
      return false;
    }
    // Every 4 KiB page covered by [Address, Address + Size) must be present in ROPages.
    bool AllSame = true;
    const uint64_t First = Address & ~0xFFFULL;
    const uint64_t Last = (Address + Size - 1ULL) & ~0xFFFULL;
    for (uint64_t P = First;; P += 0x1000ULL) {
      auto It = std::find_if(Self->ROPages.begin(), Self->ROPages.end(), [P](const MockROPage& E) { return E.PageBase == P; });
      if (It == Self->ROPages.end()) {
        return false;
      }
      AllSame &= It->SameImage;
      if (P == Last) {
        break;
      }
    }
    if (SameImageSection) {
      *SameImageSection = AllSame;
    }
    return true;
  }

  LoopInvariantReadOnlyQuery MakeQuery(uint64_t GuestEntry = 0x10000ULL) {
    return LoopInvariantReadOnlyQuery {
      .IsRangeReadOnly = &MockROContext::Callback,
      .UserData = this,
      .GuestEntry = GuestEntry,
      .OutROCodePages = &OutROCodePages,
      .OutHasCrossImageROPage = &OutHasCrossImageROPage,
    };
  }
};
} // namespace

TEST_CASE("LICM: Proven read-only .rdata loads hoist across storing loops, non-header blocks, and abs32", "[LICM]") {
  SECTION("Storing loop hoists RIP-relative FP/SIMD .rdata loads and tracks SameImageSection") {
    for (bool SameImage : {true, false}) {
      MockROContext Mock;
      // GuestEntry = 0x10000, EntrypointOffset(0x10000) -> 0x20000.
      Mock.ROPages.push_back({0x20000ULL, SameImage});
      auto Query = Mock.MakeQuery(0x10000ULL);

      auto Res = RunRAAndValidate(
        [](IREmitter& IREmit) {
          auto B = CreateSimpleLoopSkeleton(IREmit);
          IREmit.SetCurrentCodeBlock(B.Entry);
          StoreGPR(IREmit, 1, IREmit._Constant(0));
          IREmit._Jump(B.Loop);

          IREmit.SetCurrentCodeBlock(B.Loop);
          Ref InPtr = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
          Ref OutPtr = IREmit._LoadRegister(5, RegClass::GPR, OpSize::i64Bit);
          Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
          Ref Elem = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, InPtr, Idx, OpSize::i128Bit, MemOffsetType::SXTX, 16);

          Ref Anchor = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000);
          Ref Scale =
            IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Anchor, IREmit._InlineConstant(0x00), OpSize::i128Bit, MemOffsetType::SXTX, 1);
          Ref Bias =
            IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Anchor, IREmit._InlineConstant(0x10), OpSize::i128Bit, MemOffsetType::SXTX, 1);
          Ref Prod = IREmit._VFMul(OpSize::i128Bit, OpSize::i32Bit, Elem, Scale);
          Ref Sum = IREmit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Prod, Bias);
          // Store inside loop must NOT block proven-RO .rdata hoisting.
          IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Sum, OutPtr, Idx, OpSize::i128Bit, MemOffsetType::SXTX, 16);
          EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

          IREmit.SetCurrentCodeBlock(B.Exit);
          EmitExit(IREmit);
        },
        10, 14, 4, true, false, &Query);

      REQUIRE(Res.SpillOps == 0);
      REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 2);
      REQUIRE(Res.FindBlock(0)->CountOp(OP_ENTRYPOINTOFFSET) == 1);
      // Loop retains only the array element load; both .rdata loads and RIP anchor are gone.
      REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
      REQUIRE(Res.FindBlock(1)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
      // Per-4KiB-page memoization: 2 loads in 0x20000 call IsRangeReadOnly only ONCE.
      REQUIRE(Mock.CallCount == 1);
      REQUIRE(Mock.OutROCodePages.size() == 1);
      REQUIRE(Mock.OutROCodePages[0] == 0x20000ULL);
      REQUIRE(Mock.OutHasCrossImageROPage == !SameImage);
    }
  }

  SECTION("Non-header block .rdata branch threshold load hoists into preheader") {
    MockROContext Mock;
    Mock.ROPages.push_back({0x20000ULL, true});
    auto Query = Mock.MakeQuery(0x10000ULL);

    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 5, 0, 0);
        OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
        OrderedNode* Loop = IREmit.CreateCodeNode(false, 16);
        OrderedNode* ThenB = IREmit.CreateCodeNode(false, 32);
        OrderedNode* JoinB = IREmit.CreateCodeNode(false, 64);
        OrderedNode* Exit = IREmit.CreateCodeNode(false, 96);
        Header.first->Blocks = IREmit.WrapNode(Entry);
        IREmit.LinkCodeBlocks(Entry, Loop);
        IREmit.LinkCodeBlocks(Loop, ThenB);
        IREmit.LinkCodeBlocks(ThenB, JoinB);
        IREmit.LinkCodeBlocks(JoinB, Exit);

        IREmit.SetCurrentCodeBlock(Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(Loop);

        IREmit.SetCurrentCodeBlock(Loop);
        Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
        Ref Bit = IREmit._And(OpSize::i64Bit, Idx, IREmit._InlineConstant(1));
        IREmit._CondJump(Bit, IREmit._InlineConstant(0), ThenB, JoinB, CondClass::NEQ, OpSize::i64Bit);

        IREmit.SetCurrentCodeBlock(ThenB);
        Ref Anchor = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000);
        Ref Eps = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Anchor, IREmit._InlineConstant(0x20), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        Ref Cur = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        IREmit._FCmp(OpSize::i32Bit, Cur, Eps);
        IREmit._CondJump(IREmit.Invalid(), IREmit.Invalid(), Exit, JoinB, CondClass::UGT, OpSize::iInvalid, true);

        IREmit.SetCurrentCodeBlock(JoinB);
        EmitSimpleLoopLatch(IREmit, Loop, Exit);

        IREmit.SetCurrentCodeBlock(Exit);
        EmitExit(IREmit);
      },
      10, 14, 4, true, false, &Query);

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 1);
    REQUIRE(Res.FindBlock(2)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Res.FindBlock(2)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
    REQUIRE(Mock.CallCount == 1);
    REQUIRE(Mock.OutROCodePages.size() == 1);
    REQUIRE(Mock.OutROCodePages[0] == 0x20000ULL);
  }

  SECTION("32-bit/WOW64 absolute [abs32] .rdata load and LoadMemSigned hoist into preheader") {
    MockROContext Mock;
    Mock.ROPages.push_back({0x00480000ULL, true});
    auto Query = Mock.MakeQuery(0x00401000ULL);

    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        // 1-insn hi-anchor Constant(0x00480000) + InlineConstant(0x20) -> 0x00480020.
        Ref HiBase = IREmit._Constant(0x00480000);
        Ref Scale = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, HiBase, IREmit._InlineConstant(0x20), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        Ref AccF =
          IREmit._VFMulScalarInsert(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Scale, false);
        StoreFPR(IREmit, 0, AccF, OpSize::i128Bit);

        // Exact abs32 constant + Invalid offset for LoadMemSigned.
        Ref ExactAddr = IREmit._Constant(0x00480040);
        Ref SignedC = IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i32Bit, ExactAddr, IREmit.Invalid(), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        Ref AccG = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), SignedC);
        StoreGPR(IREmit, 0, AccG);
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      10, 14, 4, true, false, &Query);

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 1);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEMSIGNED) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEMSIGNED) == 0);
    REQUIRE(Mock.CallCount == 1);
    REQUIRE(Mock.OutROCodePages.size() == 1);
    REQUIRE(Mock.OutROCodePages[0] == 0x00480000ULL);
  }

  SECTION("Writable loads and LoadMemTSO are never hoisted") {
    MockROContext Mock;
    // 0x20000 is RO (used by LoadMemTSO), 0x30000 is NOT in ROPages (writable).
    Mock.ROPages.push_back({0x20000ULL, true});
    auto Query = Mock.MakeQuery(0x10000ULL);

    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref RWAnchor = IREmit._EntrypointOffset(OpSize::i64Bit, 0x20000); // 0x30000 (writable)
        Ref RWVal =
          IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, RWAnchor, IREmit._InlineConstant(0x10), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 0,
                 IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), RWVal, false),
                 OpSize::i128Bit);

        Ref ROAnchor = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000); // 0x20000 (RO, but LoadMemTSO)
        Ref TSOVal = IREmit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, ROAnchor, IREmit.Invalid(), OpSize::i64Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 0, IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), TSOVal));
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      10, 14, 4, true, false, &Query);

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEMTSO) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEMTSO) == 1);
    REQUIRE(Mock.OutROCodePages.empty());
  }

  SECTION("Page-straddling loads require both pages RO and record both pages") {
    // Subcase A: 0x20000 is RO, 0x21000 is RW -> straddling 16-byte load at 0x20FF8 MUST NOT hoist.
    {
      MockROContext Mock;
      Mock.ROPages.push_back({0x20000ULL, true});
      auto Query = Mock.MakeQuery(0x10000ULL);

      auto Res = RunRAAndValidate(
        [](IREmitter& IREmit) {
          auto B = CreateSimpleLoopSkeleton(IREmit);
          IREmit.SetCurrentCodeBlock(B.Entry);
          StoreGPR(IREmit, 1, IREmit._Constant(0));
          IREmit._Jump(B.Loop);

          IREmit.SetCurrentCodeBlock(B.Loop);
          Ref Anchor = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10FF8); // 0x20FF8
          Ref Straddle = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Anchor, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
          StoreFPR(IREmit, 0, IREmit._VFMul(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Straddle),
                   OpSize::i128Bit);
          EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

          IREmit.SetCurrentCodeBlock(B.Exit);
          EmitExit(IREmit);
        },
        10, 14, 4, true, false, &Query);

      REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 0);
      REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
      REQUIRE(Mock.CallCount == 2); // Checked 0x20000 (true), then 0x21000 (false).
      REQUIRE(Mock.OutROCodePages.empty());
    }

    // Subcase B: Both 0x20000 (same image) and 0x21000 (cross image) are RO -> hoists and records BOTH pages + cross-image flag.
    {
      MockROContext Mock;
      Mock.ROPages.push_back({0x20000ULL, true});
      Mock.ROPages.push_back({0x21000ULL, false});
      auto Query = Mock.MakeQuery(0x10000ULL);

      auto Res = RunRAAndValidate(
        [](IREmitter& IREmit) {
          auto B = CreateSimpleLoopSkeleton(IREmit);
          IREmit.SetCurrentCodeBlock(B.Entry);
          StoreGPR(IREmit, 1, IREmit._Constant(0));
          IREmit._Jump(B.Loop);

          IREmit.SetCurrentCodeBlock(B.Loop);
          Ref Anchor = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10FF8); // 0x20FF8
          Ref Straddle = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Anchor, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
          StoreFPR(IREmit, 0, IREmit._VFMul(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Straddle),
                   OpSize::i128Bit);
          EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

          IREmit.SetCurrentCodeBlock(B.Exit);
          EmitExit(IREmit);
        },
        10, 14, 4, true, false, &Query);

      REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 1);
      REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 0);
      REQUIRE(Mock.CallCount == 2);
      REQUIRE(Mock.OutROCodePages.size() == 2);
      REQUIRE(std::find(Mock.OutROCodePages.begin(), Mock.OutROCodePages.end(), 0x20000ULL) != Mock.OutROCodePages.end());
      REQUIRE(std::find(Mock.OutROCodePages.begin(), Mock.OutROCodePages.end(), 0x21000ULL) != Mock.OutROCodePages.end());
      REQUIRE(Mock.OutHasCrossImageROPage == true);
    }
  }

  SECTION("Per-4KiB-page memoization queries each page once across 6 loads and records PureOp-wrapped RO pages") {
    MockROContext Mock;
    Mock.ROPages.push_back({0x20000ULL, true});
    Mock.ROPages.push_back({0x21000ULL, false});
    auto Query = Mock.MakeQuery(0x10000ULL);

    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Anchor0 = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000); // 0x20000
        Ref Acc = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        for (int i = 0; i < 4; ++i) {
          Ref C =
            IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Anchor0, IREmit._InlineConstant(i * 16), OpSize::i128Bit, MemOffsetType::SXTX, 1);
          Acc = IREmit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Acc, C);
        }
        // Two loads in 0x21000, one wrapped in a PureOp (VDupElement) so the LoadMem is emitted as a child dependency.
        Ref Anchor1 = IREmit._EntrypointOffset(OpSize::i64Bit, 0x11000); // 0x21000
        Ref Scalar =
          IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Anchor1, IREmit._InlineConstant(0x00), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        Ref Dup = IREmit._VDupElement(OpSize::i128Bit, OpSize::i32Bit, Scalar, 0);
        Ref Vec = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Anchor1, IREmit._InlineConstant(0x10), OpSize::i128Bit, MemOffsetType::SXTX, 1);
        Acc = IREmit._VFMul(OpSize::i128Bit, OpSize::i32Bit, Acc, Dup);
        Acc = IREmit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Acc, Vec);
        StoreFPR(IREmit, 0, Acc, OpSize::i128Bit);
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      10, 14, 4, true, false, &Query);

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 6);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_VDUPELEMENT) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_VDUPELEMENT) == 0);
    // 6 loads across 2 pages -> exactly 2 calls to IsRangeReadOnly!
    REQUIRE(Mock.CallCount == 2);
    REQUIRE(Mock.OutROCodePages.size() == 2);
    REQUIRE(Mock.OutHasCrossImageROPage == true);
  }
}

TEST_CASE("LICM: OP_SWITCHJUMP CFG edges, preheader redirection, and irreducible rejection", "[LICM]") {
  SECTION("SwitchJump inside loop body discovers natural loop and hoists RO load") {
    MockROContext Mock;
    Mock.ROPages.push_back({0x20000ULL, true});
    auto Query = Mock.MakeQuery(0x10000ULL);

    auto Res = RunRAAndValidate(
      [](IREmitter& IREmit) {
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 6, 0, 0);
        OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
        OrderedNode* Loop = IREmit.CreateCodeNode(false, 16);
        OrderedNode* Case0 = IREmit.CreateCodeNode(false, 32);
        OrderedNode* Case1 = IREmit.CreateCodeNode(false, 48);
        OrderedNode* Latch = IREmit.CreateCodeNode(false, 64);
        OrderedNode* Exit = IREmit.CreateCodeNode(false, 80);
        Header.first->Blocks = IREmit.WrapNode(Entry);
        IREmit.LinkCodeBlocks(Entry, Loop);
        IREmit.LinkCodeBlocks(Loop, Case0);
        IREmit.LinkCodeBlocks(Case0, Case1);
        IREmit.LinkCodeBlocks(Case1, Latch);
        IREmit.LinkCodeBlocks(Latch, Exit);

        IREmit.SetCurrentCodeBlock(Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(Loop);

        IREmit.SetCurrentCodeBlock(Loop);
        Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
        Ref Sel = IREmit._And(OpSize::i64Bit, Idx, IREmit._InlineConstant(1));
        const std::array<OrderedNodeWrapper, 2> Targets {IREmit.ViewIR().WrapNode(Case0), IREmit.ViewIR().WrapNode(Case1)};
        const uint32_t TableOff = IREmit.AllocateSwitchJumpTable(Targets);
        IREmit._SwitchJump(OpSize::i64Bit, Sel, Exit, TableOff, 2);

        IREmit.SetCurrentCodeBlock(Case0);
        Ref Anchor0 = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000);
        Ref C0 = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Anchor0, IREmit._InlineConstant(0x00), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 0,
                 IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), C0, false),
                 OpSize::i128Bit);
        IREmit._Jump(Latch);

        IREmit.SetCurrentCodeBlock(Case1);
        Ref Anchor1 = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000);
        Ref C1 = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Anchor1, IREmit._InlineConstant(0x04), OpSize::i32Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 0,
                 IREmit._VFMulScalarInsert(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), C1, false),
                 OpSize::i128Bit);
        IREmit._Jump(Latch);

        IREmit.SetCurrentCodeBlock(Latch);
        EmitSimpleLoopLatch(IREmit, Loop, Exit);

        IREmit.SetCurrentCodeBlock(Exit);
        EmitExit(IREmit);
      },
      10, 14, 4, true, false, &Query);

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 2);
    REQUIRE(Res.FindBlock(2)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Res.FindBlock(3)->CountOp(OP_LOADMEM) == 0);
    REQUIRE(Mock.CallCount == 1);
  }

  SECTION("Outside SwitchJump entering loop header redirects both case targets and fallback to synthesized preheader") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 3, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Loop = IREmit.CreateCodeNode(false, 16);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 48);
      Header.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, Loop);
      IREmit.LinkCodeBlocks(Loop, Exit);

      IREmit.SetCurrentCodeBlock(Entry);
      Ref Sel = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      const std::array<OrderedNodeWrapper, 3> Targets {
        IREmit.ViewIR().WrapNode(Loop),
        IREmit.ViewIR().WrapNode(Exit),
        IREmit.ViewIR().WrapNode(Loop),
      };
      const uint32_t TableOff = IREmit.AllocateSwitchJumpTable(Targets);
      IREmit._SwitchJump(OpSize::i64Bit, Sel, Loop, TableOff, 3);

      IREmit.SetCurrentCodeBlock(Loop);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      EmitSimpleLoopLatch(IREmit, Loop, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    REQUIRE(Res.BlockCount == 4); // Synthesized preheader (ID 3)
    REQUIRE(Res.FindBlock(3)->CountOp(OP_CONSTANT) == 1);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_CONSTANT) == 0);
  }

  SECTION("Outside SwitchJump jumping into non-header loop body rejects irreducible loop") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 4, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* LoopA = IREmit.CreateCodeNode(false, 16);
      OrderedNode* LoopB = IREmit.CreateCodeNode(false, 32);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 48);
      Header.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, LoopA);
      IREmit.LinkCodeBlocks(LoopA, LoopB);
      IREmit.LinkCodeBlocks(LoopB, Exit);

      IREmit.SetCurrentCodeBlock(Entry);
      Ref Sel = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      const std::array<OrderedNodeWrapper, 2> Targets {IREmit.ViewIR().WrapNode(LoopA), IREmit.ViewIR().WrapNode(LoopB)};
      const uint32_t TableOff = IREmit.AllocateSwitchJumpTable(Targets);
      IREmit._SwitchJump(OpSize::i64Bit, Sel, Exit, TableOff, 2);

      IREmit.SetCurrentCodeBlock(LoopA);
      Ref BigC = IREmit._Constant(static_cast<int64_t>(0x9e3779b97f4a7c15ULL));
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BigC));
      IREmit._Jump(LoopB);

      IREmit.SetCurrentCodeBlock(LoopB);
      EmitSimpleLoopLatch(IREmit, LoopA, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.BlockCount == 4);
    REQUIRE(Res.FindBlock(1)->CountOp(OP_CONSTANT) == 1);
  }
}

TEST_CASE("LICM: Preserves shared EntrypointOffset anchor when RO loads exceed GPR pin budget", "[LICM]") {
  MockROContext Mock;
  Mock.ROPages.push_back({0x20000ULL, true});
  auto Query = Mock.MakeQuery(0x10000ULL);

  // 4 distinct RO GPR loads in Header + 2 in Body arm, all sharing EntrypointOffset(0x10000).
  // With NumGPR = 10 (MaxPinnedGPRsPerLoop = 4), LICM must hoist 3 loads + preserve the shared
  // EntrypointOffset in the 4th GPR pin slot so remaining unhoisted loads in Header and Body do not
  // re-materialize it.
  auto Res = RunRAAndValidate(
    [](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto IRHdr = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 5, 0, 0);
      OrderedNode* Entry = IREmit.CreateCodeNode(true, 0);
      OrderedNode* Header = IREmit.CreateCodeNode(false, 16);
      OrderedNode* Arm = IREmit.CreateCodeNode(false, 64);
      OrderedNode* Latch = IREmit.CreateCodeNode(false, 96);
      OrderedNode* Exit = IREmit.CreateCodeNode(false, 128);
      IRHdr.first->Blocks = IREmit.WrapNode(Entry);
      IREmit.LinkCodeBlocks(Entry, Header);
      IREmit.LinkCodeBlocks(Header, Arm);
      IREmit.LinkCodeBlocks(Arm, Latch);
      IREmit.LinkCodeBlocks(Latch, Exit);

      IREmit.SetCurrentCodeBlock(Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      StoreGPR(IREmit, 2, IREmit._Constant(100));
      StoreGPR(IREmit, 3, IREmit._Constant(0));
      IREmit._Jump(Header);

      IREmit.SetCurrentCodeBlock(Header);
      Ref Idx = IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Ref Acc = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      Ref BaseH = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000);
      Ref L0 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseH, IREmit._InlineConstant(0), OpSize::i64Bit, MemOffsetType::SXTX, 1);
      Ref L1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseH, IREmit._InlineConstant(8), OpSize::i64Bit, MemOffsetType::SXTX, 1);
      Ref L2 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseH, IREmit._InlineConstant(16), OpSize::i64Bit, MemOffsetType::SXTX, 1);
      Ref L3 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseH, IREmit._InlineConstant(24), OpSize::i64Bit, MemOffsetType::SXTX, 1);
      Ref S0 = IREmit._Add(OpSize::i64Bit, Acc, L0);
      Ref S1 = IREmit._Add(OpSize::i64Bit, S0, L1);
      Ref S2 = IREmit._Add(OpSize::i64Bit, S1, L2);
      Ref S3 = IREmit._Add(OpSize::i64Bit, S2, L3);
      StoreGPR(IREmit, 3, S3);
      IREmit._CondJump(Idx, IREmit._InlineConstant(1), Arm, Latch, CondClass::TSTNZ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Arm);
      Ref AccA = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      Ref BaseA = IREmit._EntrypointOffset(OpSize::i64Bit, 0x10000);
      Ref L4 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseA, IREmit._InlineConstant(32), OpSize::i64Bit, MemOffsetType::SXTX, 1);
      Ref L5 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseA, IREmit._InlineConstant(40), OpSize::i64Bit, MemOffsetType::SXTX, 1);
      Ref SA = IREmit._Add(OpSize::i64Bit, IREmit._Add(OpSize::i64Bit, AccA, L4), L5);
      StoreGPR(IREmit, 3, SA);
      IREmit._Jump(Latch);

      IREmit.SetCurrentCodeBlock(Latch);
      EmitSimpleLoopLatch(IREmit, Header, Exit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    },
    10, 14, 4, true, false, &Query);

  REQUIRE(Res.SpillOps == 0);
  // Shared EntrypointOffset is hoisted to preheader (Entry) and eliminated from Header and Arm.
  REQUIRE(Res.FindBlock(0)->CountOp(OP_ENTRYPOINTOFFSET) == 1);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  REQUIRE(Res.FindBlock(2)->CountOp(OP_ENTRYPOINTOFFSET) == 0);
  // 3 of the 4 Header RO loads hoisted (leaving 1 in Header + 2 in Arm, which fuse into OP_LOADMEMPAIR via TryPostRAMerge),
  // while the 4th GPR pin holds EntrypointOffset.
  REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADMEM) == 3);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
  REQUIRE(Res.FindBlock(2)->CountOp(OP_LOADMEM) + 2 * Res.FindBlock(2)->CountOp(OP_LOADMEMPAIR) == 2);
}

TEST_CASE("LICM: LoadDF, multi-use 1-insn GPR constants, AdvSIMD ops, and expanded const-addr/mask/commutativity", "[LICM]") {
  SECTION("OP_LOADDF hoists when DF is unmodified and stays in loop when DF is written") {
    auto ResHoist = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref DF = IREmit._LoadDF();
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), DF);
      StoreGPR(IREmit, 0, Acc);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResHoist.SpillOps == 0);
    CHECK(ResHoist.FindBlock(0)->CountOp(OP_LOADDF) == 1);
    CHECK(ResHoist.FindBlock(1)->CountOp(OP_LOADDF) == 0);

    // Negative guard: StoreContext writing RFLAG_DF_RAW_LOC inside the loop blocks OP_LOADDF hoisting.
    auto ResBlocked = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref DF = IREmit._LoadDF();
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), DF);
      StoreGPR(IREmit, 0, Acc);
      IREmit._StoreContext(OpSize::i8Bit, RegClass::GPR, IREmit._Constant(1),
                           offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::RFLAG_DF_RAW_LOC);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResBlocked.SpillOps == 0);
    CHECK(ResBlocked.FindBlock(0)->CountOp(OP_LOADDF) == 0);
    CHECK(ResBlocked.FindBlock(1)->CountOp(OP_LOADDF) == 1);
  }

  SECTION("Multi-use 1-insn GPR constants hoist when free slots exist and respect zero-spill GPR cap") {
    // Two separate definitions of 1-insn constant 0x1234 with 2 non-StoreReg uses -> hoists once to preheader.
    auto ResMulti = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref C1 = IREmit._Constant(0x1234);
      Ref C2 = IREmit._Constant(0x1234);
      Ref A0 = IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), C1);
      Ref A3 = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit), C2);
      StoreGPR(IREmit, 0, A0);
      StoreGPR(IREmit, 3, A3);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResMulti.SpillOps == 0);
    CHECK(ResMulti.FindBlock(0)->CountOp(OP_CONSTANT) >= 2); // init 0 + hoisted 0x1234
    CHECK(ResMulti.FindBlock(1)->CountOp(OP_CONSTANT) == 0);

    // Single-def 1-insn GPR constant stays in loop (no unnecessary register pinning).
    auto ResSingle = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref C1 = IREmit._Constant(0x1234);
      Ref A0 = IREmit._Xor(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), C1);
      StoreGPR(IREmit, 0, A0);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResSingle.SpillOps == 0);
    CHECK(ResSingle.FindBlock(1)->CountOp(OP_CONSTANT) == 1);

    // Zero-spill safety under tight 6-GPR ARM64EC budget: multi-use 1-insn GPR const MUST NOT cause spills.
    auto ResTight = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Base = IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
        Ref T0 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(1));
        Ref T1 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(2));
        Ref T2 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(3));
        Ref T3 = IREmit._Add(OpSize::i64Bit, Base, IREmit._InlineConstant(4));
        Ref C1 = IREmit._Constant(0x1234);
        Ref C2 = IREmit._Constant(0x1234);
        Ref Sum = IREmit._Xor(OpSize::i64Bit, T0, T1);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, T2);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, T3);
        Sum = IREmit._Xor(OpSize::i64Bit, Sum, C1);
        Sum = IREmit._Add(OpSize::i64Bit, Sum, C2);
        StoreGPR(IREmit, 0, Sum);
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      /*NumGPR=*/6, /*NumFPR=*/14, /*PairRegs=*/4);
    REQUIRE(ResTight.SpillOps == 0);
  }

  SECTION("Pure AdvSIMD wide shifts, VPopcount, VUMaxP, VMulElement, VSMLAL, and VSMLAL2 hoist out of loops") {
    auto Res = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref V1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      Ref V2 = IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit);
      Ref V3 = IREmit._LoadRegister(3, RegClass::FPR, OpSize::i128Bit);

      Ref ShU = IREmit._VUShrSWide(OpSize::i128Bit, OpSize::i32Bit, V1, V2);
      Ref ShS = IREmit._VSShrSWide(OpSize::i128Bit, OpSize::i32Bit, ShU, V2);
      Ref ShL = IREmit._VUShlSWide(OpSize::i128Bit, OpSize::i32Bit, ShS, V2);
      Ref Pop = IREmit._VPopcount(OpSize::i128Bit, OpSize::i8Bit, ShL);
      Ref MaxP = IREmit._VUMaxP(OpSize::i128Bit, OpSize::i32Bit, Pop, V2);
      Ref MulEl = IREmit._VMulElement(MaxP, V2, 1);
      Ref Sml1 = IREmit._VSMLAL(OpSize::i32Bit, MulEl, V2, V3);
      Ref Sml2 = IREmit._VSMLAL2(OpSize::i32Bit, Sml1, V2, V3);

      Ref Acc = IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit), Sml2);
      StoreFPR(IREmit, 0, Acc, OpSize::i128Bit);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });

    REQUIRE(Res.SpillOps == 0);
    CHECK(Res.FindBlock(0)->CountOp(OP_VUSHRSWIDE) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VSSHRSWIDE) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VUSHLSWIDE) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VPOPCOUNT) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VUMAXP) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VMULELEMENT) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VSMLAL) == 1);
    CHECK(Res.FindBlock(0)->CountOp(OP_VSMLAL2) == 1);
    CHECK(Res.FindBlock(1)->CountOp(OP_VUSHRSWIDE) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VSSHRSWIDE) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VUSHLSWIDE) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VPOPCOUNT) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VUMAXP) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VMULELEMENT) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VSMLAL) == 0);
    CHECK(Res.FindBlock(1)->CountOp(OP_VSMLAL2) == 0);
  }

  SECTION("Commutative MulAdd CSEs and TryEvalConstAddr proves Mul/Orlshl RO loads; Andn masks invariant fields") {
    // 1. Commutative MulAdd(A, B, C) and MulAdd(B, A, C) hoist as ONE op.
    auto ResComm = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref A = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      Ref BVal = IREmit._LoadRegister(4, RegClass::GPR, OpSize::i64Bit);
      Ref C = IREmit._LoadRegister(5, RegClass::GPR, OpSize::i64Bit);
      Ref M1 = IREmit._MulAdd(OpSize::i64Bit, A, BVal, C);
      Ref M2 = IREmit._MulAdd(OpSize::i64Bit, BVal, A, C);
      Ref Acc = IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), IREmit._Xor(OpSize::i64Bit, M1, M2));
      StoreGPR(IREmit, 0, Acc);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResComm.SpillOps == 0);
    CHECK(ResComm.FindBlock(0)->CountOp(OP_MULADD) == 1);
    CHECK(ResComm.FindBlock(1)->CountOp(OP_MULADD) == 0);

    // 2. TryEvalConstAddr with OP_MUL + OP_ORLSHL proves constant .rdata address 0x20040 for RO load hoisting.
    MockROContext Mock;
    Mock.ROPages.push_back({0x20000ULL, true});
    auto Query = Mock.MakeQuery(0x10000ULL);
    auto ResAddr = RunRAAndValidate(
      [](IREmitter& IREmit) {
        auto B = CreateSimpleLoopSkeleton(IREmit);
        IREmit.SetCurrentCodeBlock(B.Entry);
        StoreGPR(IREmit, 1, IREmit._Constant(0));
        IREmit._Jump(B.Loop);

        IREmit.SetCurrentCodeBlock(B.Loop);
        Ref Base = IREmit._Constant(0x20000ULL);
        Ref Off = IREmit._Mul(OpSize::i64Bit, IREmit._Constant(8), IREmit._Constant(8)); // 0x40
        Ref Addr = IREmit._Orlshl(OpSize::i64Bit, Base, Off, 0);                         // 0x20040
        Ref Val = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Addr, IREmit.Invalid(), OpSize::i64Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 0, IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), Val));
        EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

        IREmit.SetCurrentCodeBlock(B.Exit);
        EmitExit(IREmit);
      },
      10, 14, 4, true, false, &Query);
    REQUIRE(ResAddr.SpillOps == 0);
    CHECK(ResAddr.FindBlock(0)->CountOp(OP_LOADMEM) == 1);
    CHECK(ResAddr.FindBlock(1)->CountOp(OP_LOADMEM) == 0);

    // 3. GPRReadMask handles OP_ANDN: loop only modifies low 8 bits of R3 (via Bfi), while Andn(R3, 0x10FF)
    //    uses a non-logical-immediate mask (stays OP_ANDN, not rewritten to OP_AND) that clears all low 8 bits.
    auto ResAndn = RunRAAndValidate([](IREmitter& IREmit) {
      auto B = CreateSimpleLoopSkeleton(IREmit);
      IREmit.SetCurrentCodeBlock(B.Entry);
      StoreGPR(IREmit, 1, IREmit._Constant(0));
      IREmit._Jump(B.Loop);

      IREmit.SetCurrentCodeBlock(B.Loop);
      Ref R3 = IREmit._LoadRegister(3, RegClass::GPR, OpSize::i64Bit);
      Ref Upper = IREmit._Andn(OpSize::i64Bit, R3, IREmit._Constant(0x10FF));
      Ref UpperShifted = IREmit._Lshr(OpSize::i64Bit, Upper, IREmit._InlineConstant(8));
      StoreGPR(IREmit, 0, IREmit._Add(OpSize::i64Bit, IREmit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), UpperShifted));
      Ref LowUpdate = IREmit._Bfi(OpSize::i64Bit, 8, 0, R3, IREmit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit));
      StoreGPR(IREmit, 3, LowUpdate);
      EmitSimpleLoopLatch(IREmit, B.Loop, B.Exit);

      IREmit.SetCurrentCodeBlock(B.Exit);
      EmitExit(IREmit);
    });
    REQUIRE(ResAndn.SpillOps == 0);
    CHECK(ResAndn.FindBlock(0)->CountOp(OP_ANDN) == 1);
    CHECK(ResAndn.FindBlock(1)->CountOp(OP_ANDN) == 0);
  }
}
