// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {
using namespace FEXCore::IR;

struct PassResult {
  fextl::vector<IROps> Before;
  fextl::vector<IROps> After;
  uint32_t SpillSlots {0};

  size_t Count(IROps Op) const {
    return std::count(After.begin(), After.end(), Op);
  }
};

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Value) {
  Ref Store = IREmit._StoreRegister(Value, OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

void StoreFPR(IREmitter& IREmit, uint8_t Reg, Ref Value, OpSize Size = OpSize::i128Bit) {
  Ref Store = IREmit._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, OpSize::i64Bit);
}

Ref LoadFPR(IREmitter& IREmit, uint8_t Reg, OpSize Size = OpSize::i128Bit) {
  return IREmit._LoadRegister(Reg, RegClass::FPR, Size);
}

template<typename Fn>
PassResult RunPassSingleBlock(Fn&& Build, bool SupportsSVE256 = false, bool SupportsAFP = false, bool RunRA = false,
                              uint32_t DynamicGPRs = 6, uint32_t DynamicFPRs = 14) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Build(IREmit);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  auto GetOps = [&] {
    fextl::vector<IROps> Ops;
    auto IR = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      Ops.push_back(IROp->Op);
    }
    return Ops;
  };

  PassResult Result;
  Result.Before = GetOps();
  CreateLocalMemoryForwardingPass(SupportsSVE256, SupportsAFP)->Run(&IREmit);
  Validation::CreateIRValidation()->Run(&IREmit);
  Result.After = GetOps();

  if (RunRA) {
    auto RAPassPtr = CreateRegisterAllocationPass(nullptr);
    auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassPtr.get());
    RAPass->AddRegisters(RegClass::GPR, DynamicGPRs);
    RAPass->AddRegisters(RegClass::GPRFixed, 16);
    RAPass->AddRegisters(RegClass::FPR, DynamicFPRs);
    RAPass->AddRegisters(RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(0);
    RAPass->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);
    Result.SpillSlots = IREmit.ViewIR().GetHeader()->SpillSlots;
  }

  return Result;
}

template<typename Fn>
uint32_t MeasureSpillsWithoutForwarding(Fn&& Build, uint32_t DynamicGPRs = 6, uint32_t DynamicFPRs = 14) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Build(IREmit);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  auto RAPassPtr = CreateRegisterAllocationPass(nullptr);
  auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassPtr.get());
  RAPass->AddRegisters(RegClass::GPR, DynamicGPRs);
  RAPass->AddRegisters(RegClass::GPRFixed, 16);
  RAPass->AddRegisters(RegClass::FPR, DynamicFPRs);
  RAPass->AddRegisters(RegClass::FPRFixed, 16);
  RAPass->SetNumPairRegs(0);
  RAPass->Run(&IREmit);
  Validation::CreateIRValidation()->Run(&IREmit);
  return IREmit.ViewIR().GetHeader()->SpillSlots;
}
} // namespace

TEST_CASE("LocalMemoryForwarding - GPR store-to-load widths, upper-bit masking, and sub-field extraction") {
  SECTION("Exact 64-bit store-to-load forwards directly with no Bfe") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x20);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Loaded = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Loaded);
    });

    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_BFE) == 0);
  }

  SECTION("8/16/32-bit store of potentially dirty GPR emits Bfe on reload") {
    for (OpSize Size : {OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit}) {
      CAPTURE(Size);
      const auto Res = RunPassSingleBlock([Size](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4);
        Ref Val = LoadGPR(IREmit, 0); // 64-bit SRA register may have dirty upper bits
        Ref Off = IREmit._InlineConstant(0x10);
        IREmit._StoreMem(RegClass::GPR, Size, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Loaded = IREmit._LoadMem(RegClass::GPR, Size, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 1, Loaded);
      });

      CHECK(Res.Count(OP_STOREMEM) == 1);
      CHECK(Res.Count(OP_LOADMEM) == 0);
      CHECK(Res.Count(OP_BFE) == 1);
    }
  }

  SECTION("32-bit zero-extended ALU result forwards directly to 32-bit load without Bfe") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref A = LoadGPR(IREmit, 0);
      Ref B = LoadGPR(IREmit, 1);
      Ref Sum32 = IREmit._Add(OpSize::i32Bit, A, B);
      Ref Off = IREmit._InlineConstant(0x18);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Sum32, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Loaded = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 2, Loaded);
    });

    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_BFE) == 0);
  }

  SECTION("Narrow 8-bit load at non-zero offset inside 64-bit store emits Bfe") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Val = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref ByteLoad = IREmit._LoadMem(RegClass::GPR, OpSize::i8Bit, Base, IREmit._InlineConstant(0x23), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, ByteLoad);
    });

    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_BFE) == 1);
  }

  SECTION("InlineConstant zero store forwards as materialized Constant") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Off = IREmit._InlineConstant(0x20);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, IREmit._InlineConstant(0), Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Loaded = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Loaded);
    });

    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_CONSTANT) == 1);
  }

  SECTION("LoadMemSigned forwards via Sbfe from stored GPR or directly from identical LoadMemSigned") {
    const auto ResStore = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x10);
      IREmit._StoreMem(RegClass::GPR, OpSize::i16Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref SExt = IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i16Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, SExt);
    });
    CHECK(ResStore.Count(OP_LOADMEMSIGNED) == 0);
    CHECK(ResStore.Count(OP_SBFE) == 1);

    const auto ResRLE = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Off = IREmit._InlineConstant(0x10);
      Ref First = IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i16Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Second = IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i16Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, IREmit._Add(OpSize::i64Bit, First, Second));
    });
    CHECK(ResRLE.Count(OP_LOADMEMSIGNED) == 1);
    CHECK(ResRLE.Count(OP_SBFE) == 0);
  }
}

TEST_CASE("LocalMemoryForwarding - FPR upper-lane safety with and without FEAT_AFP") {
  SECTION("128-bit store-to-load forwards directly") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Vec = LoadFPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x20);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 1, Reload);
    });

    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_VMOV) == 0);
  }

  SECTION("32-bit FPR store of dirty XMM consumed by full-128-bit StoreRegister is NOT forwarded raw") {
    for (bool AFP : {false, true}) {
      CAPTURE(AFP);
      const auto Res = RunPassSingleBlock(
        [](IREmitter& IREmit) {
          Ref Base = LoadGPR(IREmit, 4);
          Ref DirtyVec = LoadFPR(IREmit, 0);
          Ref Off = IREmit._InlineConstant(0x10);
          IREmit._StoreMem(RegClass::FPR, OpSize::i32Bit, DirtyVec, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
          // LoadMem i32Bit zeroes upper lanes; StoreRegister observes all 128 bits.
          Ref Reload = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
          StoreFPR(IREmit, 1, Reload);
        },
        /*SupportsSVE256=*/false, AFP);

      // Sub-64-bit VMov is multi-insn so the load stays to guarantee zeroed upper lanes.
      CHECK(Res.Count(OP_LOADMEM) == 1);
    }
  }

  SECTION("32-bit FPR store of dirty XMM consumed ONLY by lane-0 scalar op forwards directly under AFP and non-AFP") {
    for (bool AFP : {false, true}) {
      CAPTURE(AFP);
      const auto Res = RunPassSingleBlock(
        [](IREmitter& IREmit) {
          Ref Base = LoadGPR(IREmit, 4);
          Ref DirtyVec = LoadFPR(IREmit, 0);
          Ref Acc = LoadFPR(IREmit, 1);
          Ref Off = IREmit._InlineConstant(0x10);
          IREmit._StoreMem(RegClass::FPR, OpSize::i32Bit, DirtyVec, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
          Ref Reload = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
          // Arg 1 of VFAddScalarInsert only reads lane 0 even under FEAT_AFP.
          Ref Sum = IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, Acc, Reload, true);
          StoreFPR(IREmit, 1, Sum);
        },
        /*SupportsSVE256=*/false, AFP);

      CHECK(Res.Count(OP_LOADMEM) == 0);
      CHECK(Res.Count(OP_VMOV) == 0);
    }
  }

  SECTION("64-bit FPR store of dirty XMM consumed by full-128-bit StoreRegister forwards via single-insn VMov") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref DirtyVec = LoadFPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x10);
      IREmit._StoreMem(RegClass::FPR, OpSize::i64Bit, DirtyVec, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::FPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 1, Reload);
    });

    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_VMOV) == 1);
  }
}

TEST_CASE("LocalMemoryForwarding - StoreMemPair, LoadMemPair, and AllocateGPR cleanup") {
  SECTION("StoreMemPair with negative signed offset forwards both halves of LoadMemPair and removes dead AllocateGPRs") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 1);
      const uint32_t NegOff = static_cast<uint32_t>(static_cast<int32_t>(-32));
      IREmit._StoreMemPair(RegClass::GPR, OpSize::i64Bit, V1, V2, Base, NegOff);
      Ref Out1 = IREmit._AllocateGPR(false);
      Ref Out2 = IREmit._AllocateGPR(false);
      IREmit._LoadMemPair(RegClass::GPR, OpSize::i64Bit, Base, NegOff, Out1, Out2);
      StoreGPR(IREmit, 2, Out1);
      StoreGPR(IREmit, 3, Out2);
    });

    CHECK(Res.Count(OP_STOREMEMPAIR) == 1);
    CHECK(Res.Count(OP_LOADMEMPAIR) == 0);
    CHECK(Res.Count(OP_ALLOCATEGPR) == 0);
  }

  SECTION("Surviving LoadMemPair invalidates prior cache and never caches either half") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x40), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Out1 = IREmit._AllocateGPR(false);
      Ref Out2 = IREmit._AllocateGPR(false);
      // Misses cache -> must execute ldp and clear cache.
      IREmit._LoadMemPair(RegClass::GPR, OpSize::i64Bit, Base, 0x10, Out1, Out2);
      // Reloading either half of ldp or prior [base+0x40] must NOT be forwarded.
      Ref ReloadHalf = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref ReloadPrior = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x40), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, IREmit._Add(OpSize::i64Bit, Out1, Out2));
      StoreGPR(IREmit, 2, IREmit._Add(OpSize::i64Bit, ReloadHalf, ReloadPrior));
    });

    CHECK(Res.Count(OP_LOADMEMPAIR) == 1);
    CHECK(Res.Count(OP_LOADMEM) == 2);
  }
}

TEST_CASE("LocalMemoryForwarding - TSO ordering, aliasing, and context safety invariants") {
  SECTION("Disjoint adjacent stores on same base survive; overlapping partial store invalidates") {
    const auto ResDisjoint = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref L1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref L2 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 2, L1);
      StoreGPR(IREmit, 3, L2);
    });
    CHECK(ResDisjoint.Count(OP_LOADMEM) == 0);

    const auto ResOverlap = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      // Partial byte write inside [base+0x20 .. +0x27] must kill the 64-bit entry.
      IREmit._StoreMem(RegClass::GPR, OpSize::i8Bit, V2, Base, IREmit._InlineConstant(0x21), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref L1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 2, L1);
    });
    CHECK(ResOverlap.Count(OP_LOADMEM) == 1);
  }

  SECTION("Unknown-base aliasing store kills cached entry") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref BaseA = LoadGPR(IREmit, 6);
      Ref BaseB = LoadGPR(IREmit, 7);
      Ref Val = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, BaseA, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, BaseB, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, BaseA, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Reload);
    });
    CHECK(Res.Count(OP_LOADMEM) == 1);
  }

  SECTION("Intervening non-matching load invalidates prior load cache (seqlock / x86-TSO CoRR)") {
    const auto Res = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Seq1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Payload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Seq2 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 0, IREmit._Xor(OpSize::i64Bit, Seq1, Seq2));
      StoreGPR(IREmit, 1, Payload);
    });
    CHECK(Res.Count(OP_LOADMEM) == 3);
  }

  SECTION("NonTSO StoreMem does not satisfy LoadMemTSO, while StoreMemTSO does") {
    const auto ResBlocked = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref ReloadTSO = IREmit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, ReloadTSO);
    });
    CHECK(ResBlocked.Count(OP_LOADMEMTSO) == 1);

    const auto ResAllowed = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0);
      IREmit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref ReloadTSO = IREmit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, ReloadTSO);
    });
    CHECK(ResAllowed.Count(OP_LOADMEMTSO) == 0);
  }

  SECTION("Fence and AtomicFetchAdd invalidate cache") {
    const auto ResFence = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x10);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._Fence(FenceType::Load);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Reload);
    });
    CHECK(ResFence.Count(OP_LOADMEM) == 1);

    const auto ResAtomic = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x10);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref AtomicVal = IREmit._AtomicFetchAdd(OpSize::i64Bit, Base, IREmit._Constant(1));
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, IREmit._Add(OpSize::i64Bit, AtomicVal, Reload));
    });
    CHECK(ResAtomic.Count(OP_LOADMEM) == 1);
  }

  SECTION("ToContext StoreMem and FormContextAddress are never forwarded") {
    const auto ResToCtx = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4);
      Ref Val = LoadGPR(IREmit, 0);
      Ref Off = IREmit._InlineConstant(0x10);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1, /*ToContext=*/true);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Reload);
    });
    CHECK(ResToCtx.Count(OP_LOADMEM) == 1);

    const auto ResFormCtx = RunPassSingleBlock([](IREmitter& IREmit) {
      Ref CtxAddr = IREmit._FormContextAddress(OpSize::i64Bit, LoadGPR(IREmit, 2), 16);
      Ref Val = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, CtxAddr, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, CtxAddr, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Reload);
    });
    CHECK(ResFormCtx.Count(OP_LOADMEM) == 1);
  }

  SECTION("Cross-block forwarding rejects dynamic non-SRA SSA values and forwards live SRA values") {
    {
      // Dynamic non-SRA value (not in any live SRA register) must never create cross-block SSA uses.
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      auto Block0 = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(Block0);
      IREmit.SetCurrentCodeBlock(Block0);
      auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

      IREmit.SetCurrentCodeBlock(Block0);
      Ref Base0 = LoadGPR(IREmit, 4);
      Ref DynVal0 = IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 0), IREmit._Constant(7));
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, DynVal0, Base0, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._Jump(Block1);

      IREmit.SetCurrentCodeBlock(Block1);
      Ref Base1 = LoadGPR(IREmit, 4);
      Ref Reload1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Reload1);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CreateLocalMemoryForwardingPass(false, false)->Run(&IREmit);
      Validation::CreateIRValidation()->Run(&IREmit);

      size_t Block1Loads = 0;
      auto IR = IREmit.ViewIR();
      for (auto [CodeNode, IROp] : IR.GetCode(Block1)) {
        if (IROp->Op == OP_LOADMEM) {
          ++Block1Loads;
        }
      }
      CHECK(Block1Loads == 1);
    }

    {
      // Live SRA-backed value forwards across single-predecessor Jump via local LoadRegister.
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      auto Block0 = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(Block0);
      IREmit.SetCurrentCodeBlock(Block0);
      auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

      IREmit.SetCurrentCodeBlock(Block0);
      Ref Base0 = LoadGPR(IREmit, 4);
      Ref Val0 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val0, Base0, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._Jump(Block1);

      IREmit.SetCurrentCodeBlock(Block1);
      Ref Base1 = LoadGPR(IREmit, 4);
      Ref Reload1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, Reload1);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CreateLocalMemoryForwardingPass(false, false)->Run(&IREmit);
      Validation::CreateIRValidation()->Run(&IREmit);

      size_t Block1Loads = 0;
      auto IR = IREmit.ViewIR();
      for (auto [CodeNode, IROp] : IR.GetCode(Block1)) {
        if (IROp->Op == OP_LOADMEM) {
          ++Block1Loads;
        }
      }
      CHECK(Block1Loads == 0);

      auto RAPassPtr = CreateRegisterAllocationPass(nullptr);
      auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassPtr.get());
      RAPass->AddRegisters(RegClass::GPR, 6);
      RAPass->AddRegisters(RegClass::GPRFixed, 16);
      RAPass->AddRegisters(RegClass::FPR, 14);
      RAPass->AddRegisters(RegClass::FPRFixed, 16);
      RAPass->SetNumPairRegs(0);
      RAPass->Run(&IREmit);
      Validation::CreateIRValidation()->Run(&IREmit);
      CHECK(IREmit.ViewIR().GetHeader()->SpillSlots == 0);
    }
  }
}

TEST_CASE("LocalMemoryForwarding - Dynamic register-pressure guard prevents new RA spills") {
  auto BuildHighPressureGPRBlock = [](IREmitter& IREmit) {
    Ref Base = LoadGPR(IREmit, 4);
    // Produce a dynamic GPR value and store it to [Base + 0x0].
    Ref StoredVal = IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 0), IREmit._Constant(0x123456789ULL));
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, StoredVal, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    // Create 6 simultaneously live dynamic GPRs (saturates ARM64 x64 dynamic pool).
    std::array<Ref, 6> Live {};
    for (size_t i = 0; i < Live.size(); ++i) {
      Live[i] = IREmit._LoadContext(OpSize::i64Bit, RegClass::GPR, static_cast<uint32_t>(0x100 + i * 8));
    }
    Ref Acc = Live[0];
    for (size_t i = 1; i < Live.size(); ++i) {
      Acc = IREmit._Xor(OpSize::i64Bit, Acc, Live[i]);
    }
    StoreGPR(IREmit, 1, Acc);

    // Reload [Base + 0x0] after the high-pressure region: extending StoredVal across it would spill.
    Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 2, Reload);
  };

  const uint32_t BaselineSpills = MeasureSpillsWithoutForwarding(BuildHighPressureGPRBlock, /*DynamicGPRs=*/6, /*DynamicFPRs=*/14);
  const auto Res = RunPassSingleBlock(BuildHighPressureGPRBlock, false, false, /*RunRA=*/true, /*DynamicGPRs=*/6, /*DynamicFPRs=*/14);

  CHECK(Res.Count(OP_LOADMEM) == 1);
  CHECK(Res.SpillSlots == BaselineSpills);
  CHECK(Res.SpillSlots == 0);
}

TEST_CASE("LocalMemoryForwarding - Updates DFE partial-register candidate flags when emitting Bfe/Sbfe") {
  auto RunWithDFEAndPartialReg = [](auto&& Build, bool& OutHasHeaderCand, uint8_t& OutBlockFlags) {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Build(IREmit);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);
    REQUIRE_FALSE(IREmit.ViewIR().GetHeader()->HasPartialRegCandidate);
    REQUIRE(IREmit.ViewIR().GetOp<IROp_CodeBlock>(Block)->PartialRegFlags == 0x80U);

    CreateLocalMemoryForwardingPass(false, false)->Run(&IREmit);
    OutHasHeaderCand = IREmit.ViewIR().GetHeader()->HasPartialRegCandidate;
    OutBlockFlags = IREmit.ViewIR().GetOp<IROp_CodeBlock>(Block)->PartialRegFlags;

    CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);

    fextl::vector<IROps> Ops;
    auto IR = IREmit.ViewIR();
    for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
      Ops.push_back(IROp->Op);
    }
    return Ops;
  };

  SECTION("Emitted lsb=0 Bfe marks block/header and allows PartialRegisterBfiElimination to fold it") {
    bool HasHeaderCand = false;
    uint8_t BlockFlags = 0;
    const auto Ops = RunWithDFEAndPartialReg(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4);
        Ref Val = LoadGPR(IREmit, 0);
        Ref Off = IREmit._InlineConstant(-16);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Base, IREmit._InlineConstant(-16), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Reload, Base, IREmit._InlineConstant(-8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      HasHeaderCand, BlockFlags);

    CHECK(HasHeaderCand);
    CHECK((BlockFlags & 0x01U) != 0U);
    CHECK(std::count(Ops.begin(), Ops.end(), OP_LOADMEM) == 0);
    CHECK(std::count(Ops.begin(), Ops.end(), OP_BFE) == 0);
  }

  SECTION("Emitted lsb=0 Sbfe marks block/header and allows PartialRegisterBfiElimination to fold it") {
    bool HasHeaderCand = false;
    uint8_t BlockFlags = 0;
    const auto Ops = RunWithDFEAndPartialReg(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4);
        Ref Val = LoadGPR(IREmit, 0);
        Ref Off = IREmit._InlineConstant(0x10);
        IREmit._StoreMem(RegClass::GPR, OpSize::i16Bit, Val, Base, Off, OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Reload =
          IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i16Bit, Base, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i16Bit, Reload, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      HasHeaderCand, BlockFlags);

    CHECK(HasHeaderCand);
    CHECK((BlockFlags & 0x01U) != 0U);
    CHECK(std::count(Ops.begin(), Ops.end(), OP_LOADMEMSIGNED) == 0);
    CHECK(std::count(Ops.begin(), Ops.end(), OP_SBFE) == 0);
  }

  SECTION("LoadMemPair forwarding emitting lsb=0 Bfe marks block/header") {
    bool HasHeaderCand = false;
    uint8_t BlockFlags = 0;
    const auto Ops = RunWithDFEAndPartialReg(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4);
        Ref Val0 = LoadGPR(IREmit, 0);
        Ref Val1 = LoadGPR(IREmit, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Val0, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Val1, Base, IREmit._InlineConstant(4), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Out0 = IREmit._AllocateGPR(true);
        Ref Out1 = IREmit._AllocateGPR(true);
        IREmit._LoadMemPair(RegClass::GPR, OpSize::i32Bit, Base, 0, Out0, Out1);
        StoreGPR(IREmit, 2, Out0);
        StoreGPR(IREmit, 3, Out1);
      },
      HasHeaderCand, BlockFlags);

    CHECK(HasHeaderCand);
    CHECK((BlockFlags & 0x01U) != 0U);
    CHECK(std::count(Ops.begin(), Ops.end(), OP_LOADMEMPAIR) == 0);
  }
}

namespace {
size_t CountOpInBlock(const IRListView& IR, Ref Block, IROps TargetOp) {
  size_t Count = 0;
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    if (IROp->Op == TargetOp) {
      ++Count;
    }
  }
  return Count;
}

uint32_t RunForwardingAndRA(IREmitter& IREmit, bool SupportsSVE256 = false, bool SupportsAFP = false) {
  CreateLocalMemoryForwardingPass(SupportsSVE256, SupportsAFP)->Run(&IREmit);
  Validation::CreateIRValidation()->Run(&IREmit);

  auto RAPassPtr = CreateRegisterAllocationPass(nullptr);
  auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassPtr.get());
  RAPass->AddRegisters(RegClass::GPR, 6);
  RAPass->AddRegisters(RegClass::GPRFixed, 16);
  RAPass->AddRegisters(RegClass::FPR, 14);
  RAPass->AddRegisters(RegClass::FPRFixed, 16);
  RAPass->SetNumPairRegs(0);
  RAPass->Run(&IREmit);
  Validation::CreateIRValidation()->Run(&IREmit);
  return IREmit.ViewIR().GetHeader()->SpillSlots;
}
} // namespace

TEST_CASE("LocalMemoryForwarding - Intra-block SRA fallback under high dynamic register pressure") {
  auto BuildSRAFallbackBlock = [](IREmitter& IREmit) {
    Ref Base = LoadGPR(IREmit, 4);
    // Produce a dynamic GPR value, flush it to SRA GPR 14, and store it to [Base + 0x0].
    Ref StoredVal = IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 0), IREmit._Constant(0x123456789ULL));
    StoreGPR(IREmit, 14, StoredVal);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, StoredVal, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    // Saturate ARM64 x64 dynamic GPR pool (6 live dynamic GPRs).
    std::array<Ref, 6> Live {};
    for (size_t i = 0; i < Live.size(); ++i) {
      Live[i] = IREmit._LoadContext(OpSize::i64Bit, RegClass::GPR, static_cast<uint32_t>(0x100 + i * 8));
    }
    Ref Acc = Live[0];
    for (size_t i = 1; i < Live.size(); ++i) {
      Acc = IREmit._Xor(OpSize::i64Bit, Acc, Live[i]);
    }
    StoreGPR(IREmit, 1, Acc);

    // Reload [Base + 0x0]: forwards via live SRA GPR 14 with zero dynamic register pressure and zero spills.
    Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 2, Reload);
  };

  const auto Res = RunPassSingleBlock(BuildSRAFallbackBlock, false, false, /*RunRA=*/true, /*DynamicGPRs=*/6, /*DynamicFPRs=*/14);
  CHECK(Res.Count(OP_LOADMEM) == 0);
  CHECK(Res.SpillSlots == 0);
}

TEST_CASE("LocalMemoryForwarding - Cross-block single-predecessor forwarding (STLF, RLE, constants, rebasing)") {
  SECTION("GPR and FPR STLF and RLE forward across CondJump to both successors") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 3, 0, 0);
    auto Block0 = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(Block0);
    IREmit.SetCurrentCodeBlock(Block0);
    auto BlockTrue = IREmit.CreateNewCodeBlockAtEnd();
    auto BlockFalse = IREmit.CreateNewCodeBlockAtEnd();

    // Block0: store GPR 14, store FPR 6, load+store-register RLE into GPR 3, then CondJump.
    IREmit.SetCurrentCodeBlock(Block0);
    Ref Base0 = LoadGPR(IREmit, 4);
    Ref Val0 = LoadGPR(IREmit, 14);
    Ref Vec0 = LoadFPR(IREmit, 6);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val0, Base0, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec0, Base0, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref LoadedRle =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 7), IREmit._InlineConstant(0x08), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 3, LoadedRle);
    IREmit._CondJump(LoadedRle, IREmit._Constant(0), BlockTrue, BlockFalse, CondClass::NEQ, OpSize::i64Bit);

    // BlockTrue: reload RLE slot ([RDI+0x08]).
    IREmit.SetCurrentCodeBlock(BlockTrue);
    Ref ReloadTrue =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 7), IREmit._InlineConstant(0x08), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 0, ReloadTrue);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    // BlockFalse: reload RLE slot ([RDI+0x08]).
    IREmit.SetCurrentCodeBlock(BlockFalse);
    Ref ReloadFalse =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 7), IREmit._InlineConstant(0x08), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 1, ReloadFalse);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    // Note: LoadedRle in Block0 cleared prior stores under x86-TSO, so RLE entry survives into both successors.
    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    auto IR = IREmit.ViewIR();
    CHECK(CountOpInBlock(IR, Block0, OP_LOADMEM) == 1);
    CHECK(CountOpInBlock(IR, BlockTrue, OP_LOADMEM) == 0);
    CHECK(CountOpInBlock(IR, BlockFalse, OP_LOADMEM) == 0);
  }

  SECTION("Cross-block constant forwarding forwards single-insn constants and skips multi-insn constants") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
    auto Block0 = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(Block0);
    IREmit.SetCurrentCodeBlock(Block0);
    auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

    IREmit.SetCurrentCodeBlock(Block0);
    Ref Base0 = LoadGPR(IREmit, 4);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, IREmit._Constant(42), Base0, IREmit._InlineConstant(0x10), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, IREmit._Constant(0x123456789ABCDEF0ULL), Base0, IREmit._InlineConstant(0x20),
                     OpSize::i8Bit, MemOffsetType::SXTX, 1);
    IREmit._Jump(Block1);

    IREmit.SetCurrentCodeBlock(Block1);
    Ref Base1 = LoadGPR(IREmit, 4);
    Ref ReloadSmall = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base1, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref ReloadNarrow = IREmit._LoadMem(RegClass::GPR, OpSize::i16Bit, Base1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref ReloadWide = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 0, ReloadSmall);
    StoreGPR(IREmit, 1, ReloadNarrow);
    StoreGPR(IREmit, 2, ReloadWide);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    auto IR = IREmit.ViewIR();
    // 42 and narrow 0xDEF0 both forward as single-insn constants; wide 0x123456789ABCDEF0 stays a load.
    CHECK(CountOpInBlock(IR, Block1, OP_LOADMEM) == 1);
  }

  SECTION("Base rebasing across sub rsp, push, and flushed SSA pointer across blocks") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
    auto Block0 = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(Block0);
    IREmit.SetCurrentCodeBlock(Block0);
    auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

    IREmit.SetCurrentCodeBlock(Block0);
    Ref Rsp0 = LoadGPR(IREmit, 4);
    Ref Val0 = LoadGPR(IREmit, 14);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val0, Rsp0, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    // sub rsp, 0x20 -> entry [orig_rsp+0x10] rebases to [new_rsp+0x30].
    Ref RspSub = IREmit._Sub(OpSize::i64Bit, Rsp0, IREmit._Constant(0x20));
    StoreGPR(IREmit, 4, RspSub);
    // push r15 -> stores at [new_rsp-8], updates rsp to new_rsp-8, rebases [orig_rsp+0x10] to [exit_rsp+0x38] and pushed r15 to [exit_rsp+0].
    Ref RspPush = IREmit._Push(OpSize::i64Bit, OpSize::i64Bit, LoadGPR(IREmit, 15), RspSub);
    StoreGPR(IREmit, 4, RspPush);
    IREmit._Jump(Block1);

    IREmit.SetCurrentCodeBlock(Block1);
    Ref Rsp1 = LoadGPR(IREmit, 4);
    Ref ReloadOrig = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp1, IREmit._InlineConstant(0x38), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref ReloadPushed = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp1, IREmit._InlineConstant(0x00), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 0, ReloadOrig);
    StoreGPR(IREmit, 1, ReloadPushed);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    CHECK(CountOpInBlock(IREmit.ViewIR(), Block1, OP_LOADMEM) == 0);
  }
}

TEST_CASE("LocalMemoryForwarding - Acyclic diamond merges and x86-TSO invalidation") {
  enum class MergePerturbation {
    None,
    AliasingStore,
    InterveningLoad,
    OverwriteSRA,
    Fence,
  };

  for (auto Kind : {MergePerturbation::None, MergePerturbation::AliasingStore, MergePerturbation::InterveningLoad,
                    MergePerturbation::OverwriteSRA, MergePerturbation::Fence}) {
    CAPTURE(static_cast<int>(Kind));

    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 4, 0, 0);
    auto BlockA = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(BlockA);
    IREmit.SetCurrentCodeBlock(BlockA);
    auto BlockB = IREmit.CreateNewCodeBlockAtEnd();
    auto BlockC = IREmit.CreateNewCodeBlockAtEnd();
    auto BlockD = IREmit.CreateNewCodeBlockAtEnd();

    // BlockA: store R14 to [RSP+0x20], CondJump(B, C).
    IREmit.SetCurrentCodeBlock(BlockA);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 14), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x20), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._CondJump(LoadGPR(IREmit, 2), IREmit._Constant(0), BlockB, BlockC, CondClass::NEQ, OpSize::i64Bit);

    // BlockB: benign work (disjoint store to [RSP+0x40]).
    IREmit.SetCurrentCodeBlock(BlockB);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, IREmit._Constant(1), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x40), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._Jump(BlockD);

    // BlockC: apply perturbation on one arm of the diamond.
    IREmit.SetCurrentCodeBlock(BlockC);
    switch (Kind) {
    case MergePerturbation::None: StoreGPR(IREmit, 3, IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 3), IREmit._Constant(1))); break;
    case MergePerturbation::AliasingStore:
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 5), LoadGPR(IREmit, 6), IREmit._InlineConstant(0x20), OpSize::i8Bit,
                       MemOffsetType::SXTX, 1);
      break;
    case MergePerturbation::InterveningLoad:
      StoreGPR(IREmit, 3,
               IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x30), OpSize::i8Bit,
                               MemOffsetType::SXTX, 1));
      break;
    case MergePerturbation::OverwriteSRA: StoreGPR(IREmit, 14, IREmit._Constant(99)); break;
    case MergePerturbation::Fence: IREmit._Fence(FenceType::Load); break;
    }
    IREmit._Jump(BlockD);

    // BlockD: merge block reloads [RSP+0x20].
    IREmit.SetCurrentCodeBlock(BlockD);
    Ref ReloadD =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 0, ReloadD);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    const size_t ExpectedDLoads = (Kind == MergePerturbation::None) ? 0U : 1U;
    CHECK(CountOpInBlock(IREmit.ViewIR(), BlockD, OP_LOADMEM) == ExpectedDLoads);
  }
}

TEST_CASE("LocalMemoryForwarding - Loops, SwitchJump, CallReturnBlock, and EntryPoint safety") {
  SECTION("Loop header never inherits preheader cache, while loop body forwards from header") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 4, 0, 0);
    auto Preheader = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(Preheader);
    IREmit.SetCurrentCodeBlock(Preheader);
    auto LoopHeader = IREmit.CreateNewCodeBlockAtEnd();
    auto LoopBody = IREmit.CreateNewCodeBlockAtEnd();
    auto ExitBlock = IREmit.CreateNewCodeBlockAtEnd();

    // Preheader stores [RSP+0x10] = R14 and jumps to LoopHeader.
    IREmit.SetCurrentCodeBlock(Preheader);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 14), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._Jump(LoopHeader);

    // LoopHeader reloads [RSP+0x10] (must NOT forward from Preheader!), stores [RSP+0x20] = R15, branches to LoopBody or ExitBlock.
    IREmit.SetCurrentCodeBlock(LoopHeader);
    Ref HeaderLoad =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 0, HeaderLoad);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 15), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x20), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._CondJump(HeaderLoad, IREmit._Constant(0), LoopBody, ExitBlock, CondClass::NEQ, OpSize::i64Bit);

    // LoopBody (sole pred = LoopHeader) reloads [RSP+0x20] (CAN forward!) and writes unknown alias [RSI+0x10], then back-edges to LoopHeader.
    IREmit.SetCurrentCodeBlock(LoopBody);
    Ref BodyLoad =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 1, BodyLoad);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 1), LoadGPR(IREmit, 6), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._Jump(LoopHeader);

    IREmit.SetCurrentCodeBlock(ExitBlock);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    auto IR = IREmit.ViewIR();
    CHECK(CountOpInBlock(IR, LoopHeader, OP_LOADMEM) == 1);
    CHECK(CountOpInBlock(IR, LoopBody, OP_LOADMEM) == 0);
  }

  SECTION("SwitchJump targets account for all switch and non-switch predecessors") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 4, 0, 0);
    auto SwitchBlock = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(SwitchBlock);
    IREmit.SetCurrentCodeBlock(SwitchBlock);
    auto Case0 = IREmit.CreateNewCodeBlockAtEnd();
    auto Case1 = IREmit.CreateNewCodeBlockAtEnd();
    auto Fallback = IREmit.CreateNewCodeBlockAtEnd();

    // SwitchBlock stores R14 -> [RSP+0x10], dispatches to {Case0, Case1} or Fallback.
    // Case0 clobbers [RSI+0x10] and jumps to Case1 -> Case1 has TWO predecessors (SwitchBlock & Case0) so must NOT forward!
    // Case0 itself has sole pred SwitchBlock -> CAN forward!
    IREmit.SetCurrentCodeBlock(SwitchBlock);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 14), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    std::array<OrderedNodeWrapper, 2> Targets {IREmit.WrapNode(Case0), IREmit.WrapNode(Case1)};
    const uint32_t TableOff = IREmit.AllocateSwitchJumpTable(Targets);
    IREmit._SwitchJump(OpSize::i64Bit, LoadGPR(IREmit, 2), Fallback, TableOff, 2);

    IREmit.SetCurrentCodeBlock(Case0);
    Ref Case0Load =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 0, Case0Load);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 5), LoadGPR(IREmit, 6), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._Jump(Case1);

    IREmit.SetCurrentCodeBlock(Case1);
    Ref Case1Load =
      IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    StoreGPR(IREmit, 1, Case1Load);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    IREmit.SetCurrentCodeBlock(Fallback);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    auto IR = IREmit.ViewIR();
    CHECK(CountOpInBlock(IR, Case0, OP_LOADMEM) == 0);
    CHECK(CountOpInBlock(IR, Case1, OP_LOADMEM) == 1);
  }

  SECTION("Folded CondJump never unlinks a SwitchJump case target while still unlinking truly dead terminal blocks") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 8, 0, 0);
    auto SwitchBlock = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(SwitchBlock);
    IREmit.SetCurrentCodeBlock(SwitchBlock);
    auto Case0 = IREmit.CreateNewCodeBlockAtEnd();
    auto Case1 = IREmit.CreateNewCodeBlockAtEnd();
    auto Cont0 = IREmit.CreateNewCodeBlockAtEnd();
    auto Cont1 = IREmit.CreateNewCodeBlockAtEnd();
    auto DeadCold = IREmit.CreateNewCodeBlockAtEnd();
    auto Fallback = IREmit.CreateNewCodeBlockAtEnd();
    auto Case2 = IREmit.CreateNewCodeBlockAtEnd();

    // SwitchBlock dispatches to {Case0, Case1, Case2} or Fallback.
    // Case2 is a terminal block whose only remaining predecessor after Case0's CondJump folds
    // is the out-of-line SwitchJump table (which does not increment Case2's IR use count).
    IREmit.SetCurrentCodeBlock(SwitchBlock);
    std::array<OrderedNodeWrapper, 3> Targets {IREmit.WrapNode(Case0), IREmit.WrapNode(Case1), IREmit.WrapNode(Case2)};
    const uint32_t TableOff = IREmit.AllocateSwitchJumpTable(Targets);
    auto SwitchOp = IREmit._SwitchJump(OpSize::i64Bit, LoadGPR(IREmit, 2), Fallback, TableOff, 3);

    // Case0: [RDI] = 1; val = [RDI]; diff = val - 1; CondJump(diff != 0 ? Case2 : Cont0) -> folds to Jump(Cont0).
    IREmit.SetCurrentCodeBlock(Case0);
    Ref Base0 = LoadGPR(IREmit, 7);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, IREmit._Constant(1), Base0, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Val0 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base0, IREmit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Diff0 = IREmit._Sub(OpSize::i64Bit, Val0, IREmit._Constant(1));
    IREmit._CondJump(Diff0, IREmit._Constant(0), Case2, Cont0, CondClass::NEQ, OpSize::i64Bit);

    // Case1: [RDI+8] = 7; val = [RDI+8]; diff = val - 7; CondJump(diff != 0 ? DeadCold : Cont1) -> folds and unlinks DeadCold.
    IREmit.SetCurrentCodeBlock(Case1);
    Ref Base1 = LoadGPR(IREmit, 7);
    IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, IREmit._Constant(7), Base1, IREmit._InlineConstant(8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Val1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base1, IREmit._InlineConstant(8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref Diff1 = IREmit._Sub(OpSize::i64Bit, Val1, IREmit._Constant(7));
    IREmit._CondJump(Diff1, IREmit._Constant(0), DeadCold, Cont1, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Cont0);
    StoreGPR(IREmit, 0, IREmit._Constant(0x100));
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    IREmit.SetCurrentCodeBlock(Cont1);
    StoreGPR(IREmit, 0, IREmit._Constant(0x111));
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    IREmit.SetCurrentCodeBlock(DeadCold);
    StoreGPR(IREmit, 0, IREmit._Constant(0xDEAD));
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    IREmit.SetCurrentCodeBlock(Fallback);
    StoreGPR(IREmit, 0, IREmit._Constant(0x999));
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    IREmit.SetCurrentCodeBlock(Case2);
    StoreGPR(IREmit, 0, IREmit._Constant(0x222));
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    const uint32_t Spills = RunForwardingAndRA(IREmit);
    CHECK(Spills == 0);
    auto IR = IREmit.ViewIR();

    // Both CondJumps folded to unconditional Jumps.
    CHECK(CountOpInBlock(IR, Case0, OP_CONDJUMP) == 0);
    CHECK(CountOpInBlock(IR, Case0, OP_JUMP) == 1);
    CHECK(CountOpInBlock(IR, Case1, OP_CONDJUMP) == 0);
    CHECK(CountOpInBlock(IR, Case1, OP_JUMP) == 1);

    // DeadCold (not targeted by SwitchJump) was unlinked, while Case2 survived with a valid compacted ID.
    bool FoundCase2 = false;
    bool FoundDeadCold = false;
    uint32_t LiveBlocks = 0;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      ++LiveBlocks;
      if (BlockNode == Case2.Node) {
        FoundCase2 = true;
      }
      if (BlockNode == DeadCold.Node) {
        FoundDeadCold = true;
      }
    }
    CHECK(LiveBlocks == 7);
    CHECK(IR.GetHeader()->BlockCount == 7);
    CHECK(FoundCase2);
    CHECK(!FoundDeadCold);
    bool FoundCase2Payload = false;
    for (auto [CodeNode, IROp] : IR.GetCode(Case2)) {
      if (IROp->Op == OP_CONSTANT && IROp->C<IROp_Constant>()->Constant == 0x222) {
        FoundCase2Payload = true;
      }
    }
    CHECK(FoundCase2Payload);
    CHECK(CountOpInBlock(IR, Case2, OP_EXITFUNCTION) == 1);

    const auto LiveTargets = IR.GetSwitchJumpTargets(SwitchOp.first);
    REQUIRE(LiveTargets.size() == 3);
    const auto* Target2Block = IR.GetOp<IROp_CodeBlock>(LiveTargets[2]);
    CHECK(IR.GetNode(LiveTargets[2]) == Case2.Node);
    CHECK(Target2Block->ID < IR.GetHeader()->BlockCount);
  }

  SECTION("CallReturnBlock and secondary EntryPoint blocks never inherit predecessor cache") {
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      auto Block0 = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(Block0);
      IREmit.SetCurrentCodeBlock(Block0);
      auto CallRet = IREmit.CreateNewCodeBlockAtEnd();

      IREmit.SetCurrentCodeBlock(Block0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 14), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                       MemOffsetType::SXTX, 1);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x100), BranchHint::Call,
                           IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0x10), CallRet);

      IREmit.SetCurrentCodeBlock(CallRet);
      Ref Reload =
        IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 0, Reload);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CHECK(RunForwardingAndRA(IREmit) == 0);
      CHECK(CountOpInBlock(IREmit.ViewIR(), CallRet, OP_LOADMEM) == 1);
    }

    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      auto Block0 = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(Block0);
      IREmit.SetCurrentCodeBlock(Block0);
      auto SecondaryEntry = IREmit.CreateNewCodeBlockAtEnd();
      IREmit.ViewIR().GetOp<IROp_CodeBlock>(SecondaryEntry)->EntryPoint = 0x10040;

      IREmit.SetCurrentCodeBlock(Block0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 14), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                       MemOffsetType::SXTX, 1);
      IREmit._Jump(SecondaryEntry);

      IREmit.SetCurrentCodeBlock(SecondaryEntry);
      Ref Reload =
        IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 0, Reload);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CHECK(RunForwardingAndRA(IREmit) == 0);
      CHECK(CountOpInBlock(IREmit.ViewIR(), SecondaryEntry, OP_LOADMEM) == 1);
    }
  }
}

TEST_CASE("LocalMemoryForwarding - Cross-block partial-width DFE flags and AFP-safe scalar FPR forwarding") {
  SECTION("Cross-block narrow forwarding sets DFE PartialRegFlags and folds in PartialRegisterBfiElimination") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
    auto Block0 = IREmit.CreateCodeNode();
    Header.first->Blocks = IREmit.WrapNode(Block0);
    IREmit.SetCurrentCodeBlock(Block0);
    auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

    IREmit.SetCurrentCodeBlock(Block0);
    IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, LoadGPR(IREmit, 14), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x10), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._StoreMem(RegClass::GPR, OpSize::i16Bit, LoadGPR(IREmit, 15), LoadGPR(IREmit, 4), IREmit._InlineConstant(0x18), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    IREmit._Jump(Block1);

    IREmit.SetCurrentCodeBlock(Block1);
    Ref Base1 = LoadGPR(IREmit, 4);
    Ref Reload32 = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Base1, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Reload32, Base1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref ReloadS16 =
      IREmit._LoadMemSigned(OpSize::i64Bit, OpSize::i16Bit, Base1, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    IREmit._StoreMem(RegClass::GPR, OpSize::i16Bit, ReloadS16, Base1, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateDeadFlagCalculationEliminination(/*APFLG=*/false)->Run(&IREmit);
    REQUIRE_FALSE(IREmit.ViewIR().GetHeader()->HasPartialRegCandidate);
    REQUIRE(IREmit.ViewIR().GetOp<IROp_CodeBlock>(Block1)->PartialRegFlags == 0x80U);

    CreateLocalMemoryForwardingPass(false, false)->Run(&IREmit);
    CHECK(IREmit.ViewIR().GetHeader()->HasPartialRegCandidate);
    CHECK((IREmit.ViewIR().GetOp<IROp_CodeBlock>(Block1)->PartialRegFlags & 0x01U) != 0U);

    CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);

    auto IR = IREmit.ViewIR();
    CHECK(CountOpInBlock(IR, Block1, OP_LOADMEM) == 0);
    CHECK(CountOpInBlock(IR, Block1, OP_LOADMEMSIGNED) == 0);
    CHECK(CountOpInBlock(IR, Block1, OP_BFE) == 0);
    CHECK(CountOpInBlock(IR, Block1, OP_SBFE) == 0);
  }

  SECTION("Cross-block AFP-safe scalar FPR forwarding preserves dirty upper-lane invariants") {
    for (bool SupportsAFP : {false, true}) {
      CAPTURE(SupportsAFP);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      auto Block0 = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(Block0);
      IREmit.SetCurrentCodeBlock(Block0);
      auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

      // Block0:
      // - [RSP+0x10] = 32-bit store of dirty XMM0
      // - [RSP+0x20] = 64-bit store of dirty XMM1
      // - [RSP+0x30] = 128-bit store of XMM2
      IREmit.SetCurrentCodeBlock(Block0);
      Ref Base0 = LoadGPR(IREmit, 4);
      IREmit._StoreMem(RegClass::FPR, OpSize::i32Bit, LoadFPR(IREmit, 0), Base0, IREmit._InlineConstant(0x10), OpSize::i8Bit,
                       MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::FPR, OpSize::i64Bit, LoadFPR(IREmit, 1), Base0, IREmit._InlineConstant(0x20), OpSize::i8Bit,
                       MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, LoadFPR(IREmit, 2), Base0, IREmit._InlineConstant(0x30), OpSize::i8Bit,
                       MemOffsetType::SXTX, 1);
      IREmit._Jump(Block1);

      // Block1:
      // 1) 128-bit reload of [RSP+0x30] -> forwards directly.
      // 2) 64-bit reload of [RSP+0x20] into StoreFPR -> forwards via VMov (zeroes upper 64 bits).
      // 3) 32-bit reload of [RSP+0x10] into VFAddScalarInsert arg1 -> forwards directly (lane-0 consumer).
      // 4) 32-bit reload of [RSP+0x10] into StoreFPR -> MUST NOT forward (upper 96 bits dirty!).
      IREmit.SetCurrentCodeBlock(Block1);
      Ref Base1 = LoadGPR(IREmit, 4);
      Ref Reload128 = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Base1, IREmit._InlineConstant(0x30), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 3, Reload128);
      Ref Reload64 = IREmit._LoadMem(RegClass::FPR, OpSize::i64Bit, Base1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 4, Reload64);
      Ref Reload32Add =
        IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base1, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Added = IREmit._VFAddScalarInsert(OpSize::i128Bit, OpSize::i32Bit, LoadFPR(IREmit, 5), Reload32Add, false);
      StoreFPR(IREmit, 5, Added);
      Ref Reload32Dirty =
        IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base1, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 6, Reload32Dirty);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      const uint32_t Spills = RunForwardingAndRA(IREmit, /*SupportsSVE256=*/false, SupportsAFP);
      CHECK(Spills == 0);
      auto IR = IREmit.ViewIR();
      CHECK(CountOpInBlock(IR, Block1, OP_LOADMEM) == 1);
      CHECK(CountOpInBlock(IR, Block1, OP_VMOV) == 1);
    }

    // Clean upper-lane 32-bit RLE (LoadMem i32Bit -> StoreRegister XMM0) forwards directly across blocks.
    for (bool SupportsAFP : {false, true}) {
      CAPTURE(SupportsAFP);
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
      auto Block0 = IREmit.CreateCodeNode();
      Header.first->Blocks = IREmit.WrapNode(Block0);
      IREmit.SetCurrentCodeBlock(Block0);
      auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

      IREmit.SetCurrentCodeBlock(Block0);
      Ref Base0 = LoadGPR(IREmit, 4);
      Ref FirstLoad = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base0, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 0, FirstLoad);
      IREmit._Jump(Block1);

      IREmit.SetCurrentCodeBlock(Block1);
      Ref Base1 = LoadGPR(IREmit, 4);
      Ref SecondLoad = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base1, IREmit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 1, SecondLoad);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      const uint32_t Spills = RunForwardingAndRA(IREmit, /*SupportsSVE256=*/false, SupportsAFP);
      CHECK(Spills == 0);
      auto IR = IREmit.ViewIR();
      CHECK(CountOpInBlock(IR, Block0, OP_LOADMEM) == 1);
      CHECK(CountOpInBlock(IR, Block1, OP_LOADMEM) == 0);
      CHECK(CountOpInBlock(IR, Block1, OP_VMOV) == 0);
    }
  }
}
