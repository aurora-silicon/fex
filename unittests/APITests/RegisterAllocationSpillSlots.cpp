// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <utility>

namespace {
class TestPooledAllocator final : public FEXCore::Utils::IntrusivePooledAllocator {
public:
  ~TestPooledAllocator() {
    FreeAllBuffers();
  }
  void* Alloc(size_t Size) override {
    return std::aligned_alloc(4096, (Size + 4095) & ~size_t(4095));
  }
  void Free(void* Ptr, size_t) override {
    std::free(Ptr);
  }
};

struct RAHarness {
  TestPooledAllocator Allocator;
  FEXCore::IR::IREmitter Emit;
  FEXCore::IR::IROp_IRHeader* Header {};
  FEXCore::IR::Ref FirstBlock {};

  RAHarness()
    : Emit(Allocator, true) {
    Emit.ReownOrClaimBuffer();
    auto HeaderPair = Emit._IRHeader(Emit.Invalid(), 0x1000, 0, 1, 0, 0);
    Header = HeaderPair.first;
    FirstBlock = Emit.CreateCodeNode(true, 0);
    HeaderPair.first->Blocks = Emit.WrapNode(FirstBlock);
    Emit.SetCurrentCodeBlock(FirstBlock);
  }

  ~RAHarness() {
    Emit.DelayedDisownBuffer();
  }

  FEXCore::IR::Ref AppendBlock() {
    auto Block = Emit.CreateNewCodeBlockAtEnd();
    Emit.SetCurrentCodeBlock(Block);
    return Block;
  }

  // Emit `LiveCount` values in the given class+size that exceed the available
  // physical registers, then consume them in FIFO order so earlier values spill
  // and later get filled and killed.
  void EmitPressureWave(FEXCore::IR::RegClass Class, FEXCore::IR::OpSize Size, size_t LiveCount, uint32_t BaseOffset = 0x2000) {
    fextl::vector<FEXCore::IR::Ref> Vals;
    Vals.reserve(LiveCount);
    for (size_t i = 0; i < LiveCount; ++i) {
      Vals.push_back(Emit._LoadContext(Size, Class, BaseOffset + static_cast<uint32_t>(i * 32)));
    }
    for (size_t i = 0; i < LiveCount; ++i) {
      Emit._StoreContext(Size, Class, Vals[i], BaseOffset + static_cast<uint32_t>(i * 32));
    }
  }

  void RunRA(uint32_t GPRs = 2, uint32_t FPRs = 2) {
    auto Pass = FEXCore::IR::CreateRegisterAllocationPass(nullptr);
    auto* RAPass = static_cast<FEXCore::IR::RegisterAllocationPass*>(Pass.get());
    RAPass->AddRegisters(FEXCore::IR::RegClass::GPR, GPRs);
    RAPass->AddRegisters(FEXCore::IR::RegClass::GPRFixed, 16);
    RAPass->AddRegisters(FEXCore::IR::RegClass::FPR, FPRs);
    RAPass->AddRegisters(FEXCore::IR::RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(0);
    RAPass->Run(&Emit);
  }
};
} // namespace

TEST_CASE("RegisterAllocationPass - Small frames avoid spill slot reuse") {
  RAHarness H;
  // 2 GPR regs available, 5 live values -> 3 spills in block 0.
  H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, 5);
  H.AppendBlock();
  // 3 more spills in block 1 -> total 6 < MinSpillSlotsBeforeReuse (8).
  H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, 5);

  H.RunRA(2, 2);

  auto IR = H.Emit.ViewIR();
  REQUIRE(IR.GetHeader()->SpillSlots == 6);
}

TEST_CASE("RegisterAllocationPass - Spill slots are partitioned by RegClass and OpSize") {
  RAHarness H;
  // Exceed MinSpillSlotsBeforeReuse (8) and exercise mixed classes and widths
  // across multiple blocks.
  for (int b = 0; b < 4; ++b) {
    if (b > 0) {
      H.AppendBlock();
    }
    H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i32Bit, 4);
    H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, 4);
    H.EmitPressureWave(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i64Bit, 4);
    H.EmitPressureWave(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit, 4);
  }

  H.RunRA(2, 2);

  auto IR = H.Emit.ViewIR();
  // 4 blocks * 4 types * 2 spills = 32 spills total; pooling keeps frame bounded.
  REQUIRE(IR.GetHeader()->SpillSlots < 32);
  REQUIRE(IR.GetHeader()->SpillSlots >= 8);

  fextl::map<uint32_t, std::pair<FEXCore::IR::RegClass, FEXCore::IR::OpSize>> SlotType;
  size_t SpillCount = 0;
  size_t FillCount = 0;

  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
        const auto* Op = IROp->C<FEXCore::IR::IROp_SpillRegister>();
        const auto Key = std::make_pair(Op->Class, IROp->Size);
        auto [It, Inserted] = SlotType.emplace(Op->Slot, Key);
        REQUIRE((Inserted || It->second == Key));
        ++SpillCount;
      } else if (IROp->Op == FEXCore::IR::OP_SPILLREGISTERPAIR) {
        const auto* Op = IROp->C<FEXCore::IR::IROp_SpillRegisterPair>();
        const auto Key = std::make_pair(Op->Class, IROp->Size);
        for (uint32_t Off = 0; Off < 2; ++Off) {
          auto [It, Inserted] = SlotType.emplace(Op->Slot + Off, Key);
          REQUIRE((Inserted || It->second == Key));
        }
        SpillCount += 2;
      } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER) {
        const auto* Op = IROp->C<FEXCore::IR::IROp_FillRegister>();
        const auto Key = std::make_pair(Op->Class, IROp->Size);
        auto It = SlotType.find(Op->Slot);
        REQUIRE(It != SlotType.end());
        REQUIRE(It->second == Key);
        ++FillCount;
      } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTERPAIR) {
        const auto* Op = IROp->C<FEXCore::IR::IROp_FillRegisterPair>();
        const auto Key = std::make_pair(Op->Class, IROp->Size);
        for (uint32_t Off = 0; Off < 2; ++Off) {
          auto It = SlotType.find(Op->Slot + Off);
          REQUIRE(It != SlotType.end());
          REQUIRE(It->second == Key);
        }
        FillCount += 2;
      }
    }
  }

  REQUIRE(SpillCount == 32);
  REQUIRE(FillCount == 32);
}

TEST_CASE("RegisterAllocationPass - FIFO reuse caps large multiblock frames without live collisions") {
  RAHarness H;
  // 20 blocks each spilling 3 GPR i64Bit values = 60 spills total.
  for (int b = 0; b < 20; ++b) {
    if (b > 0) {
      H.AppendBlock();
    }
    H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, 5);
  }

  H.RunRA(2, 2);

  auto IR = H.Emit.ViewIR();
  // Threshold is 8 slots; once 8 slots exist and >= 2 are queued, spills cycle
  // through slots 0..7 in strict FIFO order without allocating more.
  REQUIRE(IR.GetHeader()->SpillSlots == 8);

  fextl::vector<uint32_t> SpillOrder;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
        SpillOrder.push_back(IROp->C<FEXCore::IR::IROp_SpillRegister>()->Slot);
      }
    }
  }

  REQUIRE(SpillOrder.size() == 60);
  for (size_t i = 0; i < SpillOrder.size(); ++i) {
    REQUIRE(SpillOrder[i] == (i % 8));
  }
}

TEST_CASE("RegisterAllocationPass - Dead defs, >64 threshold, and repeated runs stay isolated") {
  RAHarness H;
  // Block 0: 65 FPR i64Bit values where 63 are dead defs (never filled/killed
  // in Block 0), exercising end-of-block release of Slots 0..62.
  fextl::vector<FEXCore::IR::Ref> DeadVals;
  for (int i = 0; i < 65; ++i) {
    DeadVals.push_back(H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::FPR, 0x2000 + i * 32));
  }
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::FPR, DeadVals[63], 0x3000);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::FPR, DeadVals[64], 0x3020);

  // Block 1: 1 GPR i32Bit spill allocates Slot 63 (TotalSlots reaches 64),
  // then kills it so FreeSpillSlots[GPR, i32Bit] holds exactly 1 free slot.
  auto Block1 = H.AppendBlock();
  H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i32Bit, 3);

  // Block 2: 1 GPR i32Bit spill at TotalSlots == 64 with only 1 compatible free
  // slot must reuse Slot 63 (would allocate Slot 64 under the >= 2 rule alone).
  auto Block2 = H.AppendBlock();
  H.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i32Bit, 3);

  // Block 3: subsequent FPR i64Bit spills reuse the dead-def slots released at
  // the end of Block 0 without growing the frame.
  H.AppendBlock();
  H.EmitPressureWave(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i64Bit, 10);

  auto Pass = FEXCore::IR::CreateRegisterAllocationPass(nullptr);
  auto* RAPass = static_cast<FEXCore::IR::RegisterAllocationPass*>(Pass.get());
  RAPass->AddRegisters(FEXCore::IR::RegClass::GPR, 2);
  RAPass->AddRegisters(FEXCore::IR::RegClass::GPRFixed, 16);
  RAPass->AddRegisters(FEXCore::IR::RegClass::FPR, 2);
  RAPass->AddRegisters(FEXCore::IR::RegClass::FPRFixed, 16);
  RAPass->SetNumPairRegs(0);
  RAPass->Run(&H.Emit);

  auto IR = H.Emit.ViewIR();
  REQUIRE(IR.GetHeader()->SpillSlots == 64);

  auto FindSingleSpillSlot = [&](FEXCore::IR::Ref BlockNode) {
    fextl::vector<uint32_t> Slots;
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
        Slots.push_back(IROp->C<FEXCore::IR::IROp_SpillRegister>()->Slot);
      }
    }
    REQUIRE(Slots.size() == 1);
    return Slots[0];
  };
  REQUIRE(FindSingleSpillSlot(Block1) == 63);
  REQUIRE(FindSingleSpillSlot(Block2) == 63);

  // Reuse the exact same pass instance on a fresh IR to ensure no state leaks across Run().
  RAHarness H2;
  H2.EmitPressureWave(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, 5);
  RAPass->Run(&H2.Emit);
  REQUIRE(H2.Emit.ViewIR().GetHeader()->SpillSlots == 3);
}

TEST_CASE("RegisterAllocationPass - NAMED_VECTOR_ZERO rematerializes with zero spill slots") {
  RAHarness H;

  // With 2 FPRs available: define ZeroVec first, then 2 live FPR loads to force eviction of ZeroVec
  // (prioritized for remat over spilling non-rematerializable values). Consume the 2 live loads,
  // then consume ZeroVec twice so it must be rematerialized rather than spilled/filled.
  auto ZeroVec = H.Emit._LoadNamedVectorConstant(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  auto V1 = H.Emit._LoadContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, 0x2000);
  auto V2 = H.Emit._LoadContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, 0x2020);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, V1, 0x3000);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, V2, 0x3020);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, ZeroVec, 0x3040);

  // Force a second eviction + rematerialization of the same ZeroVec SSA node.
  auto V3 = H.Emit._LoadContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, 0x2040);
  auto V4 = H.Emit._LoadContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, 0x2060);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, V3, 0x3060);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, V4, 0x3080);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, ZeroVec, 0x30A0);

  H.RunRA(2, 2);

  auto IR = H.Emit.ViewIR();
  REQUIRE(IR.GetHeader()->SpillSlots == 0);

  size_t SpillOps = 0;
  size_t FillOps = 0;
  size_t ZeroConstOps = 0;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
        ++SpillOps;
      } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER) {
        ++FillOps;
      } else if (IROp->Op == FEXCore::IR::OP_LOADNAMEDVECTORCONSTANT) {
        const auto* Op = IROp->C<FEXCore::IR::IROp_LoadNamedVectorConstant>();
        REQUIRE(Op->Constant == FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
        REQUIRE(IROp->Size == FEXCore::IR::OpSize::i128Bit);
        ++ZeroConstOps;
      }
    }
  }

  REQUIRE(SpillOps == 0);
  REQUIRE(FillOps == 0);
  // Original def + 2 rematerializations before the two ZeroVec stores.
  REQUIRE(ZeroConstOps == 3);
}

TEST_CASE("RegisterAllocationPass - Direct-STATE 128-bit named vector constants rematerialize while 256-bit still spills") {
  SECTION("128-bit NAMED_VECTOR_X87_ONE rematerializes directly from STATE with zero spill slots") {
    RAHarness H;

    auto TableVec = H.Emit._LoadNamedVectorConstant(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_X87_ONE);
    auto V1 = H.Emit._LoadContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, 0x2020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, V1, 0x3000);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i128Bit, FEXCore::IR::RegClass::FPR, TableVec, 0x3040);

    H.RunRA(2, 2);

    auto IR = H.Emit.ViewIR();
    REQUIRE(IR.GetHeader()->SpillSlots == 0);

    size_t SpillOps = 0;
    size_t FillOps = 0;
    size_t TableConstOps = 0;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER || IROp->Op == FEXCore::IR::OP_SPILLREGISTERPAIR) {
          ++SpillOps;
        } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER || IROp->Op == FEXCore::IR::OP_FILLREGISTERPAIR) {
          ++FillOps;
        } else if (IROp->Op == FEXCore::IR::OP_LOADNAMEDVECTORCONSTANT) {
          ++TableConstOps;
        }
      }
    }

    REQUIRE(SpillOps == 0);
    REQUIRE(FillOps == 0);
    REQUIRE(TableConstOps == 2);
  }

  SECTION("256-bit NAMED_VECTOR_X87_ONE still spills instead of rematerializing") {
    RAHarness H;

    auto TableVec = H.Emit._LoadNamedVectorConstant(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_X87_ONE);
    auto V1 = H.Emit._LoadContext(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::RegClass::FPR, 0x2000);
    auto V2 = H.Emit._LoadContext(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::RegClass::FPR, 0x2020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::RegClass::FPR, V1, 0x3000);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::RegClass::FPR, V2, 0x3020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i256Bit, FEXCore::IR::RegClass::FPR, TableVec, 0x3040);

    H.RunRA(2, 2);

    auto IR = H.Emit.ViewIR();
    REQUIRE(IR.GetHeader()->SpillSlots == 1);

    size_t SpillOps = 0;
    size_t FillOps = 0;
    size_t TableConstOps = 0;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
          ++SpillOps;
        } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER) {
          ++FillOps;
        } else if (IROp->Op == FEXCore::IR::OP_LOADNAMEDVECTORCONSTANT) {
          ++TableConstOps;
        }
      }
    }

    REQUIRE(SpillOps == 1);
    REQUIRE(FillOps == 1);
    REQUIRE(TableConstOps == 1);
  }
}

TEST_CASE("RegisterAllocationPass - EntrypointOffset and invariant fs_cached/gs_cached rematerialize with zero spill slots") {
  constexpr uint32_t FSOff = offsetof(FEXCore::Core::CPUState, fs_cached);
  constexpr uint32_t GSOff = offsetof(FEXCore::Core::CPUState, gs_cached);
  RAHarness H;

  auto EP = H.Emit._EntrypointOffset(FEXCore::IR::OpSize::i64Bit, 0x240);
  auto FS = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, FSOff);
  auto GS = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, GSOff);

  // Exceed 2-GPR budget with non-rematerializable loads so EP, FS, and GS are all evicted.
  auto G1 = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, 0x2000);
  auto G2 = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, 0x2020);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G1, 0x3000);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G2, 0x3020);

  // Consume all three after eviction so each must be rematerialized rather than spilled.
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, EP, 0x3040);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, FS, 0x3060);
  H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, GS, 0x3080);

  H.RunRA(2, 2);

  auto IR = H.Emit.ViewIR();
  REQUIRE(IR.GetHeader()->SpillSlots == 0);

  size_t SpillOps = 0;
  size_t FillOps = 0;
  size_t EPOps = 0;
  size_t FSLoads = 0;
  size_t GSLoads = 0;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
        ++SpillOps;
      } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER) {
        ++FillOps;
      } else if (IROp->Op == FEXCore::IR::OP_ENTRYPOINTOFFSET) {
        REQUIRE(IROp->C<FEXCore::IR::IROp_EntrypointOffset>()->Offset == 0x240);
        ++EPOps;
      } else if (IROp->Op == FEXCore::IR::OP_LOADCONTEXT) {
        const auto* Op = IROp->C<FEXCore::IR::IROp_LoadContext>();
        if (Op->Offset == FSOff) {
          ++FSLoads;
        } else if (Op->Offset == GSOff) {
          ++GSLoads;
        }
      }
    }
  }

  REQUIRE(SpillOps == 0);
  REQUIRE(FillOps == 0);
  REQUIRE(EPOps == 2);
  REQUIRE(FSLoads == 2);
  REQUIRE(GSLoads == 2);
}

TEST_CASE("RegisterAllocationPass - interval-exact StoreContext to fs_cached allows post-use tail clobber and blocks intervening clobber") {
  constexpr uint32_t FSOff = offsetof(FEXCore::Core::CPUState, fs_cached);

  SECTION("Tail StoreContext strictly after FS last use allows rematerialization") {
    RAHarness H;

    auto FS = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, FSOff);
    auto G1 = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, 0x2000);
    auto G2 = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, 0x2020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G1, 0x3000);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G2, 0x3020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, FS, 0x3040);
    // Clobber fs_cached strictly after FS's last use (BlockIROp->Last).
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G2, FSOff);

    H.RunRA(2, 2);

    auto IR = H.Emit.ViewIR();
    REQUIRE(IR.GetHeader()->SpillSlots == 0);

    size_t SpillOps = 0;
    size_t FillOps = 0;
    size_t FSLoads = 0;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
          ++SpillOps;
        } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER) {
          ++FillOps;
        } else if (IROp->Op == FEXCore::IR::OP_LOADCONTEXT && IROp->C<FEXCore::IR::IROp_LoadContext>()->Offset == FSOff) {
          ++FSLoads;
        }
      }
    }

    REQUIRE(SpillOps == 0);
    REQUIRE(FillOps == 0);
    REQUIRE(FSLoads == 2);
  }

  SECTION("StoreContext before FS last use blocks rematerialization and spills") {
    RAHarness H;

    auto FS = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, FSOff);
    auto G1 = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, 0x2000);
    auto G2 = H.Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, 0x2020);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G1, 0x3000);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G2, 0x3020);
    // Clobber fs_cached before FS's last use at BlockIROp->Last.
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, G2, FSOff);
    H.Emit._StoreContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, FS, 0x3040);

    H.RunRA(2, 2);

    auto IR = H.Emit.ViewIR();
    REQUIRE(IR.GetHeader()->SpillSlots == 1);

    size_t SpillOps = 0;
    size_t FillOps = 0;
    size_t FSLoads = 0;
    for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        if (IROp->Op == FEXCore::IR::OP_SPILLREGISTER) {
          ++SpillOps;
        } else if (IROp->Op == FEXCore::IR::OP_FILLREGISTER) {
          ++FillOps;
        } else if (IROp->Op == FEXCore::IR::OP_LOADCONTEXT && IROp->C<FEXCore::IR::IROp_LoadContext>()->Offset == FSOff) {
          ++FSLoads;
        }
      }
    }

    REQUIRE(SpillOps == 1);
    REQUIRE(FillOps == 1);
    REQUIRE(FSLoads == 1);
  }
}

TEST_CASE("RegisterAllocationPass - high GPR pressure RIP anchors and fs/gs execute without stack spills") {
  class EmptyLayer final : public FEXCore::Config::Layer {
  public:
    EmptyLayer()
      : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
    void Load() override { }
  };
  class DummySignalDelegator final : public FEXCore::SignalDelegator { };
  class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, UINT64_MAX, true};
    }
  };

  static constexpr size_t TotalMemSize = 0x80000;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

  auto HostFeatures = FEX::FetchHostFeatures(true);
  auto CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  CTX->SetSignalDelegator(&SignalDelegation);
  CTX->SetSyscallHandler(&SyscallHandler);
  REQUIRE(CTX->InitCore());
  auto* Thread = CTX->CreateThread();
  REQUIRE(Thread != nullptr);

  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  auto& State = Thread->CurrentFrame->State;
  State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
  State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
  State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  auto* CS = FEXCore::Core::CPUState::GetSegmentFromIndex(State, State.cs_idx);
  FEXCore::Core::CPUState::SetGDTBase(CS, 0);
  FEXCore::Core::CPUState::SetGDTLimit(CS, 0xF'FFFFU);
  CS->L = 1;
  CS->D = 0;
  State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CS);

  void* OwnedCallRetStack = nullptr;
  if (!Thread->CallRetStackBase) {
    OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(OwnedCallRetStack != MAP_FAILED);
    Thread->CallRetStackBase = OwnedCallRetStack;
  }
  State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  const auto SigCfg = Impl->Dispatcher->MakeSignalDelegatorConfig();
  Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

  auto* Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(Mem != MAP_FAILED);
  std::memset(Mem, 0, TotalMemSize);

  // High-GPR-pressure x86-64 block: fs_cached + gs_cached + 2 RIP anchors + 4 SIB + 2 page anchors (>7 live dynamic GPRs).
  static constexpr std::array<uint8_t, 129> Bytes = {
    0x64, 0x48, 0x8b, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00, 0x65, 0x48, 0x03, 0x04, 0x25, 0x20, 0x00, 0x00, 0x00, 0x48, 0x03, 0x05, 0xe7,
    0xff, 0x01, 0x00, 0x48, 0x03, 0x05, 0xe0, 0xff, 0x02, 0x00, 0x48, 0x03, 0x04, 0xb7, 0x48, 0x03, 0x04, 0x8a, 0x4b, 0x03, 0x04, 0x88,
    0x4b, 0x03, 0x04, 0x9a, 0x48, 0x03, 0x85, 0x00, 0xdb, 0xff, 0xff, 0x48, 0x03, 0x83, 0x40, 0x23, 0x01, 0x00, 0x48, 0x03, 0x05, 0xc3,
    0xff, 0x01, 0x00, 0x48, 0x03, 0x05, 0xbc, 0xff, 0x02, 0x00, 0x48, 0x03, 0x44, 0xb7, 0x08, 0x48, 0x03, 0x44, 0x8a, 0x08, 0x4b, 0x03,
    0x44, 0x88, 0x08, 0x4b, 0x03, 0x44, 0x9a, 0x08, 0x48, 0x03, 0x85, 0xf8, 0xda, 0xff, 0xff, 0x48, 0x03, 0x83, 0x48, 0x23, 0x01, 0x00,
    0x64, 0x48, 0x03, 0x04, 0x25, 0x18, 0x00, 0x00, 0x00, 0x65, 0x48, 0x03, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, 0xc3,
  };
  std::memcpy(Mem, Bytes.data(), Bytes.size());
  const uint64_t CodeRIP = reinterpret_cast<uint64_t>(Mem);

  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP, 256, false, false);
  const auto Compiled = Impl->CompileCode(Thread, CodeRIP, 256);
  size_t StackFrameAdjusts = 0;
  size_t StackSpillStores = 0;
  size_t StackFillLoads = 0;
  for (const uint32_t W : InstructionsUntilExit(Compiled.CompiledCode, CodeRIP)) {
    if ((W & 0xFF8003FFU) == 0xD10003FFU) {
      ++StackFrameAdjusts; // sub sp, sp, #imm
    } else if ((W & 0xFFC003E0U) == 0xF90003E0U) {
      ++StackSpillStores; // str xRt, [sp, #uimm]
    } else if ((W & 0xFFC003E0U) == 0xF94003E0U) {
      ++StackFillLoads; // ldr xRt, [sp, #uimm]
    }
  }
  CHECK(StackFrameAdjusts == 0U);
  CHECK(StackSpillStores == 0U);
  CHECK(StackFillLoads == 0U);

  auto WriteU64 = [&](size_t Off, uint64_t Val) {
    std::memcpy(Mem + Off, &Val, sizeof(Val));
    return Val;
  };
  uint64_t Expected = 0;
  Expected += WriteU64(0x10010, 0x0000'0001'0000'0001ULL); // [fs:0x10]
  Expected += WriteU64(0x10018, 0x0000'0002'0000'0003ULL); // [fs:0x18]
  Expected += WriteU64(0x11020, 0x0000'0004'0000'0005ULL); // [gs:0x20]
  Expected += WriteU64(0x11028, 0x0000'0008'0000'0007ULL); // [gs:0x28]
  Expected += WriteU64(0x20000, 0x0000'0010'0000'000BULL); // [rel .base + 0x20000]
  Expected += WriteU64(0x20008, 0x0000'0020'0000'000DULL); // [rel .base + 0x20008]
  Expected += WriteU64(0x30000, 0x0000'0040'0000'0011ULL); // [rel .base + 0x30000]
  Expected += WriteU64(0x30008, 0x0000'0080'0000'0013ULL); // [rel .base + 0x30008]
  Expected += WriteU64(0x12010, 0x0000'0100'0000'0017ULL); // [rdi + rsi*4]
  Expected += WriteU64(0x12018, 0x0000'0200'0000'001DULL); // [rdi + rsi*4 + 8]
  Expected += WriteU64(0x12110, 0x0000'0400'0000'001FULL); // [rdx + rcx*4]
  Expected += WriteU64(0x12118, 0x0000'0800'0000'0025ULL); // [rdx + rcx*4 + 8]
  Expected += WriteU64(0x12210, 0x0000'1000'0000'0029ULL); // [r8 + r9*4]
  Expected += WriteU64(0x12218, 0x0000'2000'0000'002BULL); // [r8 + r9*4 + 8]
  Expected += WriteU64(0x12310, 0x0000'4000'0000'002FULL); // [r10 + r11*4]
  Expected += WriteU64(0x12318, 0x0000'8000'0000'0035ULL); // [r10 + r11*4 + 8]
  Expected += WriteU64(0x15B00, 0x0001'0000'0000'003BULL); // [rbp - 0x2500]
  Expected += WriteU64(0x15AF8, 0x0002'0000'0000'003DULL); // [rbp - 0x2508]
  Expected += WriteU64(0x52340, 0x0004'0000'0000'0043ULL); // [rbx + 0x12340]
  Expected += WriteU64(0x52348, 0x0008'0000'0000'0047ULL); // [rbx + 0x12348]
  WriteU64(0x70000, SentinelStopRIP);

  State.fs_cached = CodeRIP + 0x10000;
  State.gs_cached = CodeRIP + 0x11000;
  State.gregs[FEXCore::X86State::REG_RDI] = CodeRIP + 0x12000;
  State.gregs[FEXCore::X86State::REG_RSI] = 4;
  State.gregs[FEXCore::X86State::REG_RDX] = CodeRIP + 0x12100;
  State.gregs[FEXCore::X86State::REG_RCX] = 4;
  State.gregs[FEXCore::X86State::REG_R8] = CodeRIP + 0x12200;
  State.gregs[FEXCore::X86State::REG_R9] = 4;
  State.gregs[FEXCore::X86State::REG_R10] = CodeRIP + 0x12300;
  State.gregs[FEXCore::X86State::REG_R11] = 4;
  State.gregs[FEXCore::X86State::REG_RBP] = CodeRIP + 0x18000;
  State.gregs[FEXCore::X86State::REG_RBX] = CodeRIP + 0x40000;
  State.gregs[FEXCore::X86State::REG_RSP] = CodeRIP + 0x70000;
  State.gregs[FEXCore::X86State::REG_RAX] = 0;
  State.rip = CodeRIP;

  CTX->ExecuteThread(Thread);
  CHECK(State.gregs[FEXCore::X86State::REG_RAX] == Expected);

  FEXCore::Allocator::munmap(Mem, TotalMemSize);
  CTX->DestroyThread(Thread);
  if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
    FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  }
  CTX.reset();
  FEXCore::Config::Shutdown();
}
