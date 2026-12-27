// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <sys/mman.h>

namespace {
using namespace FEXCore::IR;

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

struct DirectIRHarness {
  FEXCore::Utils::PooledAllocatorMalloc Pool;
  IREmitter Emit;
  IROp_IRHeader* Header {};

  DirectIRHarness()
    : Emit(Pool, false) {
    Emit.ReownOrClaimBuffer();
    Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0).first;
  }

  OrderedNode* AddBlock(bool IsEntry = false, uint32_t Offset = 0) {
    OrderedNode* B = Emit.CreateCodeNode(IsEntry, Offset);
    if (Header->Blocks.IsInvalid()) {
      Header->Blocks = Emit.WrapNode(B);
    }
    return B;
  }

  Ref StoreReg(Ref Val, uint8_t RegIdx, RegClass Class, OpSize Size) {
    Ref St = Emit._StoreRegister(Val, Size);
    St->Reg = PhysicalRegister(Class, RegIdx).Raw;
    return St;
  }

  void Exit(uint64_t Rip) {
    Emit._ExitFunction(OpSize::i64Bit, Emit._Constant(Rip), BranchHint::None, Emit.Invalid(), Emit.Invalid());
  }

  void RunPass(bool APFLG = false) {
    auto Pass = CreateConstPropAndDeadStorePass(APFLG);
    Pass->Run(&Emit);
  }

  size_t CountOp(IROps TargetOp) {
    size_t Count = 0;
    auto View = Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == TargetOp) {
          ++Count;
        }
      }
    }
    return Count;
  }

  size_t CountBlocks() {
    size_t Count = 0;
    auto View = Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      (void)BlockNode;
      (void)BlockHeader;
      ++Count;
    }
    return Count;
  }

  bool HasConstantVal(uint64_t Val) {
    auto View = Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_CONSTANT && IROp->C<IROp_Constant>()->Constant == Val) {
          return true;
        }
      }
    }
    return false;
  }

  bool HasInlineConstantVal(uint64_t Val) {
    auto View = Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        if (IROp->Op == OP_INLINECONSTANT && IROp->C<IROp_InlineConstant>()->Constant == Val) {
          return true;
        }
      }
    }
    return false;
  }
};

struct ExecSnapshot {
  std::array<uint64_t, 16> GPRs {};
  std::array<std::array<uint64_t, 2>, 16> XMMs {};
  uint32_t EFlags {};
  std::array<uint8_t, 256> ScratchMem {};
};

struct ExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  static constexpr size_t PageSize = 4096;
  static constexpr size_t CodeMemSize = PageSize * 32;
  static constexpr size_t DataMemSize = PageSize * 4;
  uint64_t SentinelStopRIP {0x0000'7FFF'DEAD'0000ULL};

  explicit ExecEnv(bool DisableOpts) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpts ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = false;
    HostFeatures.SupportsRPRES = false;
    HostFeatures.SupportsRCPC = true;
    HostFeatures.SupportsTSOImm9 = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(true);

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    CodeMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeMemSize);
    std::memset(DataMem, 0, DataMemSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~ExecEnv() {
    if (CodeMem && CodeMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeMem, CodeMemSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataMem, DataMemSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t* ScratchBase() const {
    return DataMem + PageSize;
  }

  uint64_t StackPtr() const {
    return reinterpret_cast<uint64_t>(DataMem + PageSize * 3);
  }

  uint64_t CodeSlotRIP(size_t Slot) const {
    return reinterpret_cast<uint64_t>(CodeMem) + Slot * 256;
  }

  size_t CompileInsnCount(const fextl::vector<uint8_t>& Bytes, size_t Slot = 0) {
    uint8_t* Dst = CodeMem + Slot * 256;
    std::memset(Dst, 0xCC, 256);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    const uint64_t RIP = CodeSlotRIP(Slot);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Res = Impl()->CompileCode(Thread, RIP, 256);
    return InstructionsUntilExit(Res.CompiledCode, RIP).size();
  }

  ExecSnapshot Run(const fextl::vector<uint8_t>& Bytes, const std::array<uint64_t, 16>& InitGPRs,
                   const std::array<std::array<uint64_t, 2>, 16>& InitXMMs, const std::array<uint8_t, 256>& InitScratch, size_t Slot = 0) {
    uint8_t* Dst = CodeMem + Slot * 256;
    std::memset(Dst, 0xCC, 256);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    std::memcpy(ScratchBase(), InitScratch.data(), InitScratch.size());

    const uint64_t SP = StackPtr();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;

    auto* Frame = Thread->CurrentFrame;
    for (size_t i = 0; i < 16; ++i) {
      Frame->State.gregs[i] = InitGPRs[i];
      Frame->State.xmm.sse.data[i][0] = InitXMMs[i][0];
      Frame->State.xmm.sse.data[i][1] = InitXMMs[i][1];
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(ScratchBase());
    Frame->State.rip = CodeSlotRIP(Slot);
    CTX->SetFlagsFromCompactedEFLAGS(Thread, 0x0202U);
    Frame->State.FCW = 0x037F;
    Frame->State.AbridgedFTW = 0x00;
    Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 0;

    CTX->ExecuteThread(Thread);

    ExecSnapshot Snap {};
    for (size_t i = 0; i < 16; ++i) {
      Snap.GPRs[i] = Frame->State.gregs[i];
      Snap.XMMs[i][0] = Frame->State.xmm.sse.data[i][0];
      Snap.XMMs[i][1] = Frame->State.xmm.sse.data[i][1];
    }
    // Mask architectural status flags (CF, PF, AF, ZF, SF, OF).
    Snap.EFlags = CTX->ReconstructCompactedEFLAGS(Thread, false, nullptr, 0) & 0x08D5U;
    std::memcpy(Snap.ScratchMem.data(), ScratchBase(), Snap.ScratchMem.size());
    return Snap;
  }
};

constexpr uint32_t kFlagsAll6 = 0x08D5U;
constexpr uint32_t kFlagsNoAF = 0x08C5U;
constexpr uint32_t kFlagsNoAFOF = 0x00C5U;

void CheckSnapshotsEqual(const ExecSnapshot& A, const ExecSnapshot& B, uint64_t StackBaseA, uint64_t StackBaseB, uint64_t ScratchBaseA,
                         uint64_t ScratchBaseB, uint32_t FlagMask = kFlagsAll6) {
  for (size_t i = 0; i < 16; ++i) {
    if (i == FEXCore::X86State::REG_RSP) {
      CHECK((A.GPRs[i] - StackBaseA) == (B.GPRs[i] - StackBaseB));
    } else if (i == FEXCore::X86State::REG_RDI) {
      CHECK((A.GPRs[i] - ScratchBaseA) == (B.GPRs[i] - ScratchBaseB));
    } else {
      CHECK(A.GPRs[i] == B.GPRs[i]);
    }
  }
  for (size_t i = 0; i < 16; ++i) {
    CHECK(A.XMMs[i][0] == B.XMMs[i][0]);
    CHECK(A.XMMs[i][1] == B.XMMs[i][1]);
  }
  CHECK((A.EFlags & FlagMask) == (B.EFlags & FlagMask));
  CHECK(std::memcmp(A.ScratchMem.data(), B.ScratchMem.data(), A.ScratchMem.size()) == 0);
}

void EmitPushBytes(fextl::vector<uint8_t>& Out, std::initializer_list<uint8_t> Bytes) {
  Out.insert(Out.end(), Bytes.begin(), Bytes.end());
}

} // namespace

TEST_CASE("ConstPropAndDeadStore - Constant propagation, algebraic folding, and branch pruning") {
  SECTION("Intra-block and cross-block diamond SRA GPR const propagation with unequal guard") {
    // Equal constants on both arms of a diamond propagate into merge block and fold CondJump.
    DirectIRHarness H;
    auto* Entry = H.AddBlock(true, 0);
    auto* Left = H.AddBlock(false, 64);
    auto* Right = H.AddBlock(false, 128);
    auto* Merge = H.AddBlock(false, 192);
    auto* Taken = H.AddBlock(false, 256);
    auto* NotTaken = H.AddBlock(false, 320);
    H.Emit.LinkCodeBlocks(Entry, Left);
    H.Emit.LinkCodeBlocks(Left, Right);
    H.Emit.LinkCodeBlocks(Right, Merge);
    H.Emit.LinkCodeBlocks(Merge, Taken);
    H.Emit.LinkCodeBlocks(Taken, NotTaken);

    H.Emit.SetCurrentCodeBlock(Entry);
    auto CondVal = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto ZeroImm = H.Emit._InlineConstant(0);
    H.Emit._CondJump(CondVal, ZeroImm, Left, Right, CondClass::EQ, OpSize::i64Bit);

    H.Emit.SetCurrentCodeBlock(Left);
    auto C7A = H.Emit._Constant(7);
    H.StoreReg(C7A, 1, RegClass::GPRFixed, OpSize::i64Bit);
    auto C10 = H.Emit._Constant(10);
    H.StoreReg(C10, 2, RegClass::GPRFixed, OpSize::i64Bit);
    H.Emit._Jump(Merge);

    H.Emit.SetCurrentCodeBlock(Right);
    auto C7B = H.Emit._Constant(7);
    H.StoreReg(C7B, 1, RegClass::GPRFixed, OpSize::i64Bit);
    auto C20 = H.Emit._Constant(20);
    H.StoreReg(C20, 2, RegClass::GPRFixed, OpSize::i64Bit);
    H.Emit._Jump(Merge);

    H.Emit.SetCurrentCodeBlock(Merge);
    // R1 == 7 on both predecessors -> SubNZCV(7, 7) sets Z=1 -> CondJump(FromNZCV, EQ) folds to Jump(Taken)!
    auto R1 = H.Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    auto C7M = H.Emit._Constant(7);
    H.Emit._SubNZCV(OpSize::i64Bit, R1, C7M);
    // R2 differs (10 vs 20) -> must NOT fold!
    auto R2 = H.Emit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    auto AddR2 = H.Emit._Add(OpSize::i64Bit, R2, H.Emit._InlineConstant(1));
    H.StoreReg(AddR2, 3, RegClass::GPRFixed, OpSize::i64Bit);
    H.Emit._CondJump(H.Emit.Invalid(), H.Emit.Invalid(), Taken, NotTaken, CondClass::EQ, OpSize::i64Bit, true);

    H.Emit.SetCurrentCodeBlock(Taken);
    H.Exit(0x1000);

    H.Emit.SetCurrentCodeBlock(NotTaken);
    H.Exit(0x2000);

    H.RunPass();

    // Only Entry's CondJump remains; Merge's CondJump folded and NotTaken was pruned.
    CHECK(H.CountOp(OP_CONDJUMP) == 1);
    CHECK(H.CountBlocks() == 5);
    // R2 + 1 must remain because Left(10) != Right(20).
    CHECK(H.CountOp(OP_ADD) == 1);
  }

  SECTION("SwitchJump constant folding and unreachable case pruning") {
    DirectIRHarness H;
    auto* Entry = H.AddBlock(true, 0);
    auto* Case0 = H.AddBlock(false, 64);
    auto* Case1 = H.AddBlock(false, 128);
    auto* Fallback = H.AddBlock(false, 192);
    H.Emit.LinkCodeBlocks(Entry, Case0);
    H.Emit.LinkCodeBlocks(Case0, Case1);
    H.Emit.LinkCodeBlocks(Case1, Fallback);

    H.Emit.SetCurrentCodeBlock(Entry);
    auto Idx = H.Emit._Constant(1);
    std::array<OrderedNodeWrapper, 2> Targets {H.Emit.WrapNode(Case0), H.Emit.WrapNode(Case1)};
    const uint32_t TableOff = H.Emit.AllocateSwitchJumpTable(Targets);
    H.Emit._SwitchJump(OpSize::i32Bit, Idx, Fallback, TableOff, 2);

    H.Emit.SetCurrentCodeBlock(Case0);
    H.Exit(0x100);
    H.Emit.SetCurrentCodeBlock(Case1);
    H.Exit(0x200);
    H.Emit.SetCurrentCodeBlock(Fallback);
    H.Exit(0x300);

    H.RunPass();

    CHECK(H.CountOp(OP_SWITCHJUMP) == 0);
    CHECK(H.CountBlocks() == 2);
    CHECK(H.HasInlineConstantVal(0x200));
    CHECK(!H.HasInlineConstantVal(0x100));
    CHECK(!H.HasInlineConstantVal(0x300));
  }

  SECTION("Algebraic identities, reassociation, bitfields, Select/NZCVSelect, and safety guards") {
    DirectIRHarness H;
    auto* Block = H.AddBlock(true, 0);
    H.Emit.SetCurrentCodeBlock(Block);

    auto X = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Z = H.Emit._Constant(0);
    auto One = H.Emit._Constant(1);
    auto Eight = H.Emit._Constant(8);

    // Mul(x, 8) -> Lshl(x, 3), Add(x, 0) -> x, Sub(x, x) -> 0
    auto Mul8 = H.Emit._Mul(OpSize::i64Bit, X, Eight);
    auto Add0 = H.Emit._Add(OpSize::i64Bit, Mul8, Z);
    H.StoreReg(Add0, 1, RegClass::GPRFixed, OpSize::i64Bit);

    // Reassociation: Add(Add(x, 4), 8) -> Add(x, 12)
    auto A1 = H.Emit._Add(OpSize::i64Bit, X, H.Emit._InlineConstant(4));
    auto A2 = H.Emit._Add(OpSize::i64Bit, A1, H.Emit._InlineConstant(8));
    H.StoreReg(A2, 2, RegClass::GPRFixed, OpSize::i64Bit);

    // Bfe(Lshr(x, 4), 0, 8) -> Bfe(x, 4, 8)
    auto Sh4 = H.Emit._Lshr(OpSize::i64Bit, X, H.Emit._InlineConstant(4));
    auto B = H.Emit._Bfe(OpSize::i64Bit, 8, 0, Sh4);
    H.StoreReg(B, 3, RegClass::GPRFixed, OpSize::i64Bit);

    // Negative guard 1: i32Bit Add(unknown64, 0) MUST NOT fold to unknown64 (upper 32 bits must be zeroed!).
    auto Add32Dirty = H.Emit._Add(OpSize::i32Bit, X, H.Emit._InlineConstant(0));
    H.StoreReg(Add32Dirty, 4, RegClass::GPRFixed, OpSize::i64Bit);

    // Negative guard 2: full-width Bfe(i64Bit, 64, 0, LoadRegister) SRA copy idiom MUST be preserved.
    auto CopyIdiom = H.Emit._Bfe(OpSize::i64Bit, 64, 0, X);
    H.StoreReg(CopyIdiom, 5, RegClass::GPRFixed, OpSize::i64Bit);

    // Negative guard 3: padded Constant (Pad != NoPad) MUST NOT be folded or removed.
    auto PaddedC = H.Emit._Constant(0x1234, ConstPad::DoPad, 0);
    auto AddPad = H.Emit._Add(OpSize::i64Bit, PaddedC, One);
    H.StoreReg(AddPad, 6, RegClass::GPRFixed, OpSize::i64Bit);

    // Negative guard 4: non-single-insn constant folding from live SRA GPR must NOT expand to mov+movk.
    auto Neg280 = H.Emit._Constant(static_cast<int64_t>(0xFFFF'FFFF'FFFF'FEE8ULL));
    H.StoreReg(Neg280, 7, RegClass::GPRFixed, OpSize::i64Bit);
    auto R7 = H.Emit._LoadRegister(7, RegClass::GPR, OpSize::i64Bit);
    auto OffsetAdd = H.Emit._Add(OpSize::i64Bit, R7, H.Emit._InlineConstant(0x210000));
    H.StoreReg(OffsetAdd, 8, RegClass::GPRFixed, OpSize::i64Bit);

    // NZCVSelect {0, 1} inline canonicalization.
    auto Sel = H.Emit._NZCVSelect(OpSize::i64Bit, CondClass::EQ, One, Z);
    H.StoreReg(Sel, 9, RegClass::GPRFixed, OpSize::i64Bit);

    H.Exit(0x3000);

    H.RunPass();

    CHECK(H.CountOp(OP_MUL) == 0);
    CHECK(H.CountOp(OP_LSHL) == 1);
    CHECK(H.HasInlineConstantVal(3));
    CHECK(H.HasInlineConstantVal(12));
    // Lshr folded into Bfe -> 0 Lshr remaining, 2 Bfe remaining (composed Bfe + preserved CopyIdiom).
    CHECK(H.CountOp(OP_LSHR) == 0);
    CHECK(H.CountOp(OP_BFE) == 2);
    // Padded constant preserved.
    CHECK(H.HasConstantVal(0x1234));
    // 0x20FEE8 is a 2-insn ARM64 constant -> must NOT be materialized as OP_CONSTANT.
    CHECK(!H.HasConstantVal(0x20FEE8));
    // Add32Dirty + Add(x, 12) + AddPad + OffsetAdd = 4 Adds (Add0 was eliminated).
    CHECK(H.CountOp(OP_ADD) == 4);
  }
}

TEST_CASE("ConstPropAndDeadStore - Preserve operand widths, branch effects, and register constraints") {
  SECTION("Vector identities preserve the result width, including zero operands") {
    for (const auto Size : {OpSize::i64Bit, OpSize::i128Bit}) {
      const auto Wide = Size == OpSize::i64Bit ? OpSize::i128Bit : OpSize::i256Bit;
      DirectIRHarness H;
      H.Emit.SetCurrentCodeBlock(H.AddBlock(true));
      auto X = H.Emit._LoadRegister(0, RegClass::FPR, Wide);
      auto WideZero = H.Emit._LoadNamedVectorConstant(Wide, NamedVectorConstant::NAMED_VECTOR_ZERO);
      Ref Y = H.Emit._LoadRegister(1, RegClass::FPR, Size);
      auto Zero = H.Emit._VectorImm(Size, OpSize::i8Bit, 0);
      const std::array<Ref, 12> Ops {
        H.Emit._VAnd(Size, X, X),    H.Emit._VAnd(Size, WideZero, Y), H.Emit._VAnd(Size, Y, WideZero), H.Emit._VOr(Size, X, X),
        H.Emit._VOr(Size, Zero, X),  H.Emit._VOr(Size, X, Zero),      H.Emit._VXor(Size, X, X),        H.Emit._VXor(Size, Zero, X),
        H.Emit._VXor(Size, X, Zero), H.Emit._VAndn(Size, X, X),       H.Emit._VAndn(Size, X, Zero),    H.Emit._VAndn(Size, WideZero, Y),
      };
      std::array<Ref, Ops.size()> Stores {};
      for (size_t I = 0; I < Ops.size(); ++I) {
        Stores[I] = H.StoreReg(Ops[I], I + 2, RegClass::FPRFixed, Wide);
      }
      auto SameSize = H.StoreReg(H.Emit._VAnd(Size, Y, Y), 14, RegClass::FPRFixed, Size);
      H.Exit(0x1000);

      H.RunPass();

      auto View = H.Emit.ViewIR();
      for (size_t I = 0; I < Stores.size(); ++I) {
        CAPTURE(Size, I);
        auto Value = View.GetOp<IROp_StoreRegister>(Stores[I])->Value;
        CHECK(View.GetOp<IROp_Header>(Value)->Size == Size);
      }
      CHECK(View.GetNode(View.GetOp<IROp_StoreRegister>(SameSize)->Value) == Y);
    }
  }

  SECTION("A known NZCV condition retains deferred float flags on either edge") {
    for (bool Taken : {false, true}) {
      DirectIRHarness H;
      auto* Entry = H.AddBlock(true);
      auto* Left = H.AddBlock(false, 64);
      auto* Right = H.AddBlock(false, 128);
      H.Emit.LinkCodeBlocks(Entry, Left);
      H.Emit.LinkCodeBlocks(Left, Right);
      H.Emit.SetCurrentCodeBlock(Entry);
      // Use a condition the pass can prove so only the edge flags prevent folding.
      H.Emit._SubNZCV(OpSize::i64Bit, H.Emit._Constant(7), H.Emit._InlineConstant(Taken ? 7 : 8));
      H.Emit._CondJump(H.Emit.Invalid(), H.Emit.Invalid(), Left, Right, CondClass::EQ, OpSize::i64Bit, true, Taken ? 1 : 0, Taken ? 0 : 2);
      H.Emit.SetCurrentCodeBlock(Left);
      H.Exit(0x1000);
      H.Emit.SetCurrentCodeBlock(Right);
      H.Exit(0x2000);

      H.RunPass();

      CHECK(H.CountOp(OP_CONDJUMP) == 1);
      CHECK(H.CountOp(OP_JUMP) == 0);
      CHECK(H.CountBlocks() == 3);
    }
  }

  SECTION("Bfe never consumes the inline zero accepted by a register shift") {
    DirectIRHarness H;
    H.Emit.SetCurrentCodeBlock(H.AddBlock(true));
    auto Zero = H.Emit._InlineConstant(0);
    auto Count = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    // Bypass the emitter's zero fold to exercise the pass with an inline Src1.
    auto Extract = [&](Ref Amount) {
      auto Shift = H.Emit.IREmitterBase::_Lshr(OpSize::i64Bit, Zero, Amount);
      return H.Emit.IREmitterBase::_Bfe(OpSize::i64Bit, 8, 1, Shift);
    };
    auto Variable = H.StoreReg(Extract(Count), 1, RegClass::GPRFixed, OpSize::i64Bit);
    H.StoreReg(H.Emit._Constant(4), 2, RegClass::GPRFixed, OpSize::i64Bit);
    auto FixedCount = H.Emit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    auto Fixed = H.StoreReg(Extract(FixedCount), 3, RegClass::GPRFixed, OpSize::i64Bit);
    H.Exit(0x1000);

    H.RunPass();

    auto View = H.Emit.ViewIR();
    auto Result = View.GetOp<IROp_StoreRegister>(Variable)->Value;
    REQUIRE(View.GetOp<IROp_Header>(Result)->Op == OP_BFE);
    auto* Bfe = View.GetOp<IROp_Bfe>(Result);
    CHECK(View.GetOp<IROp_Header>(Bfe->Src)->Op == OP_LSHR);
    // A known count lets the earlier binary fold evaluate the entire expression.
    auto Value = View.GetOp<IROp_StoreRegister>(Fixed)->Value;
    REQUIRE(View.GetOp<IROp_Header>(Value)->Op == OP_CONSTANT);
    CHECK(View.GetOp<IROp_Constant>(Value)->Constant == 0);
    Validation::CreateIRValidation()->Run(&H.Emit);
  }

  SECTION("TSO GPR stores accept inline zero and narrow loads zero-extend") {
    DirectIRHarness H;
    H.Emit.SetCurrentCodeBlock(H.AddBlock(true));
    auto Addr = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Zero = H.Emit.IREmitterBase::_Sub(OpSize::i64Bit, Addr, Addr);
    auto Store = H.Emit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, Zero, Addr, H.Emit.Invalid(), OpSize::i64Bit, MemOffsetType::SXTX, 1);
    auto Load = H.Emit._LoadMemTSO(RegClass::GPR, OpSize::i8Bit, Addr, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.StoreReg(H.Emit.IREmitterBase::_Bfe(OpSize::i64Bit, 8, 0, Load), 1, RegClass::GPRFixed, OpSize::i64Bit);
    H.Exit(0x1000);

    H.RunPass();

    CHECK(H.Emit.ViewIR().GetOp<IROp_Header>(Store.first->Value)->Op == OP_INLINECONSTANT);
    CHECK(H.CountOp(OP_BFE) == 0);
  }
}

TEST_CASE("ConstPropAndDeadStore - Context forwarding, DCSE, and fault/aliasing guards") {
  SECTION("Exact GPR/FPR forwarding, narrow zext guard, and ContextClear zero forwarding") {
    DirectIRHarness H;
    auto* Block = H.AddBlock(true, 0);
    H.Emit.SetCurrentCodeBlock(Block);

    auto X = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    // Exact i64 StoreContext -> LoadContext forwards cleanly.
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, X, 1000);
    auto L64 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 1000);
    H.StoreReg(L64, 1, RegClass::GPRFixed, OpSize::i64Bit);

    // Narrow i8 with known-zero upper bits forwards cleanly.
    auto LowByte = H.Emit._And(OpSize::i64Bit, X, H.Emit._InlineConstant(0xFF));
    H.Emit._StoreContext(OpSize::i8Bit, RegClass::GPR, LowByte, 1040);
    auto L8Clean = H.Emit._LoadContext(OpSize::i8Bit, RegClass::GPR, 1040);
    H.StoreReg(L8Clean, 2, RegClass::GPRFixed, OpSize::i64Bit);

    // Negative guard: narrow i8 with dirty upper bits MUST NOT forward directly.
    H.Emit._StoreContext(OpSize::i8Bit, RegClass::GPR, X, 1041);
    auto L8Dirty = H.Emit._LoadContext(OpSize::i8Bit, RegClass::GPR, 1041);
    H.StoreReg(L8Dirty, 3, RegClass::GPRFixed, OpSize::i64Bit);

    // ContextClear -> LoadContext(FPR, 128-bit) forwards to NAMED_VECTOR_ZERO (ContextClear size must be 64-byte multiple).
    H.Emit._ContextClear(192, 64);
    auto LZ = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, 192);
    H.StoreReg(LZ, 0, RegClass::FPRFixed, OpSize::i128Bit);

    H.Exit(0x4000);

    H.RunPass();

    // Only L8Dirty remains; L64, L8Clean, and LZ were forwarded and removed.
    CHECK(H.CountOp(OP_LOADCONTEXT) == 1);
    CHECK(H.CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
  }

  SECTION("Cross-block DCSE eliminates overwritten stores and narrows StoreContextPair, preserving faulted stores") {
    DirectIRHarness H;
    auto* Entry = H.AddBlock(true, 0);
    auto* Post = H.AddBlock(false, 64);
    H.Emit.LinkCodeBlocks(Entry, Post);

    H.Emit.SetCurrentCodeBlock(Entry);
    auto X = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Y = H.Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    // Dead StoreContext overwritten in Post without intervening fault/read.
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, X, 1000);
    // StoreContextPair where low half (1016) is overwritten in Post, high half (1024) is live-out.
    H.Emit._StoreContextPair(OpSize::i64Bit, RegClass::GPR, X, Y, 1016);
    // StoreContext BEFORE a faulting LoadMem MUST be preserved even though overwritten in Post!
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, X, 1032);
    auto Loaded = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, X, OpSize::i64Bit);
    H.StoreReg(Loaded, 2, RegClass::GPRFixed, OpSize::i64Bit);
    H.Emit._Jump(Post);

    H.Emit.SetCurrentCodeBlock(Post);
    auto Z = H.Emit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Z, 1000);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Z, 1016);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Z, 1032);
    H.Exit(0x5000);

    H.RunPass();

    // Because LoadMem can fault, ALL three stores before LoadMem must be preserved!
    CHECK(H.CountOp(OP_STORECONTEXTPAIR) == 1);
    CHECK(H.CountOp(OP_STORECONTEXT) == 5);
  }

  SECTION("Cross-block DCSE without intervening fault eliminates overwritten StoreContext and narrows StoreContextPair") {
    DirectIRHarness H;
    auto* Entry = H.AddBlock(true, 0);
    auto* Post = H.AddBlock(false, 64);
    H.Emit.LinkCodeBlocks(Entry, Post);

    H.Emit.SetCurrentCodeBlock(Entry);
    auto X = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Y = H.Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, X, 1000);
    H.Emit._StoreContextPair(OpSize::i64Bit, RegClass::GPR, X, Y, 1016);
    H.Emit._Jump(Post);

    H.Emit.SetCurrentCodeBlock(Post);
    auto Z = H.Emit._LoadRegister(2, RegClass::GPR, OpSize::i64Bit);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Z, 1000);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Z, 1016);
    H.Exit(0x5000);

    H.RunPass();

    // Entry's StoreContext(1000) eliminated; StoreContextPair(1016, 1024) narrowed to StoreContext(1024).
    CHECK(H.CountOp(OP_STORECONTEXTPAIR) == 0);
    CHECK(H.CountOp(OP_STORECONTEXT) == 3);
  }
}

TEST_CASE("ConstPropAndDeadStore - Dead flags, dead StoreRegister, cascading DCE, and vector/scalar CSE") {
  SECTION("Dead flags downgrade, cascading DCE + DCSE, and fault-safe StoreRegister guard") {
    DirectIRHarness H;
    auto* Block = H.AddBlock(true, 0);
    H.Emit.SetCurrentCodeBlock(Block);

    auto X = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Y = H.Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);

    // Dead StoreContext whose only reader is a dead SubNZCV/StorePF/StoreAF -> cascades through Phase 4 -> re-DCSE!
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, X, 1000);
    auto DeadCtxVal = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, 1000);
    H.Emit._SubNZCV(OpSize::i64Bit, DeadCtxVal, Y);
    H.Emit._StorePF(DeadCtxVal, OpSize::i64Bit);
    H.Emit._StoreAF(DeadCtxVal, OpSize::i64Bit);
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Y, 1000);

    // Dead AddWithFlags(x, 0) followed by non-faulting flag clobber -> downgraded to Add(x, 0) -> simplified to x!
    auto DeadFlagAdd = H.Emit._AddWithFlags(OpSize::i64Bit, X, H.Emit._InlineConstant(0));
    H.StoreReg(DeadFlagAdd, 2, RegClass::GPRFixed, OpSize::i64Bit);

    // Non-faulting overwrite of NZCV/PF/AF kills the earlier dead flags BEFORE the faulting LoadMem!
    H.Emit._SubNZCV(OpSize::i64Bit, X, Y);
    H.Emit._StorePF(Y, OpSize::i64Bit);
    H.Emit._StoreAF(Y, OpSize::i64Bit);

    // Dead StoreRegister(GPR[3]) before non-faulting overwrite -> removed!
    auto DeadSum = H.Emit._Add(OpSize::i64Bit, X, Y);
    H.StoreReg(DeadSum, 3, RegClass::GPRFixed, OpSize::i64Bit);
    H.StoreReg(Y, 3, RegClass::GPRFixed, OpSize::i64Bit);

    // Live StoreRegister(GPR[4]) + live flags before faulting LoadMem -> MUST be preserved!
    H.StoreReg(X, 4, RegClass::GPRFixed, OpSize::i64Bit);
    auto M = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, Y, OpSize::i64Bit);
    H.StoreReg(M, 4, RegClass::GPRFixed, OpSize::i64Bit);

    // Final live flags before exit.
    H.Emit._SubNZCV(OpSize::i64Bit, M, Y);
    H.Emit._StorePF(M, OpSize::i64Bit);
    H.Emit._StoreAF(M, OpSize::i64Bit);
    H.Exit(0x6000);

    H.RunPass();

    // Earlier dead StorePF/StoreAF/SubNZCV removed; pre-fault and post-fault live ones preserved (2 each).
    CHECK(H.CountOp(OP_STOREPF) == 2);
    CHECK(H.CountOp(OP_STOREAF) == 2);
    CHECK(H.CountOp(OP_ADDWITHFLAGS) == 0);
    CHECK(H.CountOp(OP_SUBNZCV) == 2);
    CHECK(H.CountOp(OP_LOADCONTEXT) == 0);
    // Only the final StoreContext(1000, Y) survives (earlier StoreContext(1000, X) cascaded out!).
    CHECK(H.CountOp(OP_STORECONTEXT) == 1);
    // DeadSum + its StoreRegister removed; GPR[4]'s pre-fault StoreRegister preserved (total 4 StoreRegisters: R2, R3, R4 pre-fault, R4 post-fault).
    CHECK(H.CountOp(OP_STOREREGISTER) == 4);
    CHECK(H.CountOp(OP_ADD) == 0);
  }

  SECTION("Bounded vector VAnd CSE and exact 64-bit constant VNKey separation") {
    DirectIRHarness H;
    auto* Block = H.AddBlock(true, 0);
    H.Emit.SetCurrentCodeBlock(Block);

    auto V0A = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    auto M1 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x8F);
    auto A1 = H.Emit._VAnd(OpSize::i128Bit, V0A, M1);
    H.StoreReg(A1, 1, RegClass::FPRFixed, OpSize::i128Bit);

    auto V0B = H.Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    auto M2 = H.Emit._VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0x8F);
    auto A2 = H.Emit._VAnd(OpSize::i128Bit, V0B, M2);
    H.StoreReg(A2, 2, RegClass::FPRFixed, OpSize::i128Bit);

    // Distinct 64-bit constants in VNKey must NEVER collide.
    auto X = H.Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    auto Big1 = H.Emit._Constant(static_cast<int64_t>(0x1234'5678'9ABC'DEF0ULL));
    auto Big2 = H.Emit._Constant(static_cast<int64_t>(0x1234'5678'9ABC'DEF1ULL));
    auto X1 = H.Emit._Xor(OpSize::i64Bit, X, Big1);
    auto X2 = H.Emit._Xor(OpSize::i64Bit, X, Big2);
    H.StoreReg(X1, 3, RegClass::GPRFixed, OpSize::i64Bit);
    H.StoreReg(X2, 4, RegClass::GPRFixed, OpSize::i64Bit);

    H.Exit(0x7000);

    H.RunPass();

    CHECK(H.CountOp(OP_VAND) == 1);
    CHECK(H.CountOp(OP_VECTORIMM) == 1);
    CHECK(H.CountOp(OP_XOR) == 2);
  }
}

TEST_CASE("ConstPropAndDeadStore - End-to-end x86-64 codegen and O0 vs Opt VIXL differential execution") {
  ExecEnv EnvO0(true);
  ExecEnv EnvOpt(false);

  std::array<uint64_t, 16> BaseGPRs {};
  std::array<std::array<uint64_t, 2>, 16> BaseXMMs {};
  std::array<uint8_t, 256> BaseScratch {};
  for (size_t i = 0; i < 16; ++i) {
    BaseGPRs[i] = 0x1000'0000'0000'0001ULL * (i + 1) ^ (0x9E37'79B9'7F4A'7C15ULL * i);
    BaseXMMs[i][0] = 0x0123'4567'89AB'CDEFULL + i * 0x1111'1111'1111'1111ULL;
    BaseXMMs[i][1] = 0xFEDC'BA98'7654'3210ULL - i * 0x0101'0101'0101'0101ULL;
  }
  for (size_t i = 0; i < BaseScratch.size(); ++i) {
    BaseScratch[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
  }

  // Case 1: CMOV (0,1), (1,0), (0,-1) + dead SRA setup + csel xzr
  {
    fextl::vector<uint8_t> Code;
    // xor eax, eax; mov esi, 1; cmp ecx, edx; cmove eax, esi; xor esi, esi
    EmitPushBytes(Code, {0x31, 0xC0, 0xBE, 0x01, 0x00, 0x00, 0x00, 0x39, 0xD1, 0x0F, 0x44, 0xC6, 0x31, 0xF6});
    // mov r8d, 1; xor ebx, ebx; cmp ecx, edx; cmove r8d, ebx; mov ebx, 2
    EmitPushBytes(Code, {0x41, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x31, 0xDB, 0x39, 0xD1, 0x44, 0x0F, 0x44, 0xC3, 0xBB, 0x02, 0x00, 0x00, 0x00});
    // xor r9d, r9d; mov r10, -1; cmp ecx, edx; cmovl r9, r10; xor r10d, r10d
    EmitPushBytes(Code, {0x45, 0x31, 0xC9, 0x49, 0xC7, 0xC2, 0xFF, 0xFF, 0xFF, 0xFF, 0x39, 0xD1, 0x4D, 0x0F, 0x4C, 0xCA, 0x45, 0x31, 0xD2});
    // ret
    EmitPushBytes(Code, {0xC3});

    auto SnapO0 = EnvO0.Run(Code, BaseGPRs, BaseXMMs, BaseScratch, 0);
    auto SnapOpt = EnvOpt.Run(Code, BaseGPRs, BaseXMMs, BaseScratch, 0);
    // Case 1 ends with `xor r10d, r10d` which leaves AF architecturally undefined on x86.
    CheckSnapshotsEqual(SnapO0, SnapOpt, EnvO0.StackPtr(), EnvOpt.StackPtr(), reinterpret_cast<uint64_t>(EnvO0.ScratchBase()),
                        reinterpret_cast<uint64_t>(EnvOpt.ScratchBase()), kFlagsNoAF);
    CHECK(EnvOpt.CompileInsnCount(Code, 1) < EnvO0.CompileInsnCount(Code, 1));
  }

  // Case 2: Repeated pshufb (4x identical VAnd 0x8f CSE) + dead vector writebacks
  {
    fextl::vector<uint8_t> Code;
    // pshufb xmm1, xmm0; pshufb xmm2, xmm0; pshufb xmm3, xmm0; pshufb xmm4, xmm0
    EmitPushBytes(Code, {0x66, 0x0F, 0x38, 0x00, 0xC8});
    EmitPushBytes(Code, {0x66, 0x0F, 0x38, 0x00, 0xD0});
    EmitPushBytes(Code, {0x66, 0x0F, 0x38, 0x00, 0xD8});
    EmitPushBytes(Code, {0x66, 0x0F, 0x38, 0x00, 0xE0});
    // Dead intermediate xmm5: movdqa xmm5, xmm1; paddd xmm5, xmm2; movdqa xmm5, xmm3; paddd xmm5, xmm4
    EmitPushBytes(Code, {0x66, 0x0F, 0x6F, 0xE9, 0x66, 0x0F, 0xFE, 0xEA, 0x66, 0x0F, 0x6F, 0xEB, 0x66, 0x0F, 0xFE, 0xEC});
    // ret
    EmitPushBytes(Code, {0xC3});

    auto SnapO0 = EnvO0.Run(Code, BaseGPRs, BaseXMMs, BaseScratch, 2);
    auto SnapOpt = EnvOpt.Run(Code, BaseGPRs, BaseXMMs, BaseScratch, 2);
    CheckSnapshotsEqual(SnapO0, SnapOpt, EnvO0.StackPtr(), EnvOpt.StackPtr(), reinterpret_cast<uint64_t>(EnvO0.ScratchBase()),
                        reinterpret_cast<uint64_t>(EnvOpt.ScratchBase()), kFlagsAll6);
    CHECK(EnvOpt.CompileInsnCount(Code, 3) < EnvO0.CompileInsnCount(Code, 3));
  }

  // Case 3: x87 fld / ftst / fnstsw ax / fstp st0 context store->load forwarding (architectural exact check)
  // Note: O0 skips X87StackOptimizationPass (needed to lower OP_PUSHSTACK), so verify Opt against exact x87 semantics.
  {
    struct X87Case {
      float Val;
      uint16_t ExpectedCC; // C3(bit14), C2(bit10), C0(bit8)
    };
    const std::array<X87Case, 4> Cases {{
      {-3.5f, 0x0100U},                                   // ST0 < 0.0 -> C0=1
      {0.0f, 0x4000U},                                    // ST0 == 0.0 -> C3=1
      {2.5f, 0x0000U},                                    // ST0 > 0.0 -> all 0
      {std::numeric_limits<float>::quiet_NaN(), 0x4500U}, // unordered -> C3=C2=C0=1
    }};
    fextl::vector<uint8_t> Code;
    // fld dword [rdi]; ftst; fnstsw ax; fstp st0; ret
    EmitPushBytes(Code, {0xD9, 0x07, 0xD9, 0xE4, 0xDF, 0xE0, 0xDD, 0xD8, 0xC3});

    for (size_t i = 0; i < Cases.size(); ++i) {
      auto Scratch = BaseScratch;
      std::memcpy(Scratch.data(), &Cases[i].Val, sizeof(float));
      auto SnapOpt = EnvOpt.Run(Code, BaseGPRs, BaseXMMs, Scratch, 4);
      CHECK((SnapOpt.GPRs[FEXCore::X86State::REG_RAX] & 0x4500ULL) == Cases[i].ExpectedCC);
    }
  }

  // Case 4: Duplicate address arithmetic CSE + loop preheader constant branch
  {
    fextl::vector<uint8_t> Code;
    // mov rax, rdi; mov rdx, rax; add rax, 0x40; add rdx, 0x40; mov ecx, [rdx]; mov [rax+4], ecx
    EmitPushBytes(Code, {0x48, 0x89, 0xF8, 0x48, 0x89, 0xC2, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x83, 0xC2, 0x40, 0x8B, 0x0A, 0x89, 0x48, 0x04});
    // mov ecx, 42; cmp ecx, 42; je +3; add eax, 99; sub rax, rdi; sub rdx, rdi; ret
    EmitPushBytes(Code,
                  {0xB9, 0x2A, 0x00, 0x00, 0x00, 0x83, 0xF9, 0x2A, 0x74, 0x03, 0x83, 0xC0, 0x63, 0x48, 0x29, 0xF8, 0x48, 0x29, 0xFA, 0xC3});

    auto SnapO0 = EnvO0.Run(Code, BaseGPRs, BaseXMMs, BaseScratch, 5);
    auto SnapOpt = EnvOpt.Run(Code, BaseGPRs, BaseXMMs, BaseScratch, 5);
    CheckSnapshotsEqual(SnapO0, SnapOpt, EnvO0.StackPtr(), EnvOpt.StackPtr(), reinterpret_cast<uint64_t>(EnvO0.ScratchBase()),
                        reinterpret_cast<uint64_t>(EnvOpt.ScratchBase()));
  }

  // Case 5: Randomized 120-case differential execution fuzzer (O0 vs Opt)
  {
    uint64_t Rng = 0xC0DE'108F'EEDC'AFEBULL;
    auto NextU64 = [&]() -> uint64_t {
      Rng ^= Rng >> 12;
      Rng ^= Rng << 25;
      Rng ^= Rng >> 27;
      return Rng * 0x2545'F491'4F6C'DD1DULL;
    };

    for (size_t Case = 0; Case < 120; ++Case) {
      std::array<uint64_t, 16> G {};
      std::array<std::array<uint64_t, 2>, 16> X {};
      std::array<uint8_t, 256> S {};
      for (size_t i = 0; i < 16; ++i) {
        G[i] = NextU64();
        X[i][0] = NextU64();
        X[i][1] = NextU64();
      }
      for (size_t i = 0; i < S.size(); ++i) {
        S[i] = static_cast<uint8_t>(NextU64());
      }

      fextl::vector<uint8_t> Code;
      const size_t NumOps = 12 + (NextU64() % 16);
      // Working regs: rax(0), rcx(1), rdx(2), rbx(3), rsi(6)
      static constexpr uint8_t Regs[5] = {0, 1, 2, 3, 6};

      for (size_t k = 0; k < NumOps; ++k) {
        const uint8_t Dst = Regs[NextU64() % 5];
        const uint8_t Src = Regs[NextU64() % 5];
        const uint8_t Kind = static_cast<uint8_t>(NextU64() % 11);
        const uint8_t Imm8 = static_cast<uint8_t>(NextU64() & 0x7FU);

        switch (Kind) {
        case 0: // mov r32, imm32 (small / zero / 1 / -1)
        {
          static constexpr uint32_t Smalls[5] = {0U, 1U, 0xFFFF'FFFFU, 7U, 0x0021'0000U};
          const uint32_t V = Smalls[NextU64() % 5];
          EmitPushBytes(Code, {static_cast<uint8_t>(0xB8 + Dst), static_cast<uint8_t>(V), static_cast<uint8_t>(V >> 8),
                               static_cast<uint8_t>(V >> 16), static_cast<uint8_t>(V >> 24)});
          break;
        }
        case 1: // add r64, imm8
          EmitPushBytes(Code, {0x48, 0x83, static_cast<uint8_t>(0xC0 + Dst), Imm8});
          break;
        case 2: // sub r64, r64
          EmitPushBytes(Code, {0x48, 0x29, static_cast<uint8_t>(0xC0 | (Src << 3) | Dst)});
          break;
        case 3: // and r32, imm8
          EmitPushBytes(Code, {0x83, static_cast<uint8_t>(0xE0 + Dst), Imm8});
          break;
        case 4: // xor r64, r64
          EmitPushBytes(Code, {0x48, 0x31, static_cast<uint8_t>(0xC0 | (Src << 3) | Dst)});
          break;
        case 5: // or r64, r64
          EmitPushBytes(Code, {0x48, 0x09, static_cast<uint8_t>(0xC0 | (Src << 3) | Dst)});
          break;
        case 6: // shr r64, imm8
          EmitPushBytes(Code, {0x48, 0xC1, static_cast<uint8_t>(0xE8 + Dst), static_cast<uint8_t>(Imm8 & 31U)});
          break;
        case 7: // cmp r32, r32; cmovcc r64, r64
        {
          static constexpr uint8_t CCs[4] = {0x44, 0x45, 0x4C, 0x42}; // e, ne, l, b
          EmitPushBytes(Code, {0x39, static_cast<uint8_t>(0xC0 | (Src << 3) | Dst), 0x48, 0x0F, CCs[NextU64() % 4],
                               static_cast<uint8_t>(0xC0 | (Dst << 3) | Src)});
          break;
        }
        case 8: // store/load scratch [rdi + off]
        {
          const uint8_t Off = static_cast<uint8_t>((NextU64() % 24) * 8);
          EmitPushBytes(Code, {0x48, 0x89, static_cast<uint8_t>(0x47 | (Src << 3)), Off});
          EmitPushBytes(Code, {0x48, 0x8B, static_cast<uint8_t>(0x47 | (Dst << 3)), Off});
          break;
        }
        case 9: // short forward diamond branch: test r32, 1; jz +4; add r64, 5
          EmitPushBytes(Code, {0xF7, static_cast<uint8_t>(0xC0 + Src), 0x01, 0x00, 0x00, 0x00, 0x74, 0x04, 0x48, 0x83,
                               static_cast<uint8_t>(0xC0 + Dst), 0x05});
          break;
        case 10: // vector pshufb / paddd / pxor
        {
          const uint8_t VD = static_cast<uint8_t>(1 + (NextU64() % 4));
          const uint8_t VS = static_cast<uint8_t>(NextU64() % 5);
          EmitPushBytes(Code, {0x66, 0x0F, 0x38, 0x00, static_cast<uint8_t>(0xC0 | (VD << 3) | VS)});
          EmitPushBytes(Code, {0x66, 0x0F, 0xFE, static_cast<uint8_t>(0xC0 | (VD << 3) | ((VD + 1) & 3))});
          break;
        }
        }
      }
      // On even cases, finish with `add rax, rcx` so all 6 status flags are architecturally defined;
      // on odd cases, preserve raw flags from the random tail (masking x86-undefined AF/shift-OF).
      const uint32_t Mask = ((Case & 1U) == 0) ? kFlagsAll6 : kFlagsNoAFOF;
      if ((Case & 1U) == 0) {
        EmitPushBytes(Code, {0x48, 0x01, 0xC8}); // add rax, rcx
      }
      // ret
      EmitPushBytes(Code, {0xC3});

      const size_t Slot = 8 + Case;
      auto SnapO0 = EnvO0.Run(Code, G, X, S, Slot);
      auto SnapOpt = EnvOpt.Run(Code, G, X, S, Slot);
      CheckSnapshotsEqual(SnapO0, SnapOpt, EnvO0.StackPtr(), EnvOpt.StackPtr(), reinterpret_cast<uint64_t>(EnvO0.ScratchBase()),
                          reinterpret_cast<uint64_t>(EnvOpt.ScratchBase()), Mask);
    }
  }
}
