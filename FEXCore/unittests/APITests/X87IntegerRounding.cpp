// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <aarch64/disasm-aarch64.h>
#ifdef VIXL_SIMULATOR
#include <aarch64/simulator-aarch64.h>
#endif
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace {
using namespace FEXCore::IR;
namespace X86 = FEXCore::X86State;

struct EmptyLayer final : FEXCore::Config::Layer {
  EmptyLayer()
    : Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

struct TestSignals final : FEXCore::SignalDelegator { };

struct TestSyscalls final : FEXCore::HLE::SyscallHandler {
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct RoundingBlock {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter Emit {Allocator, false};
  Ref Block;
  Ref Addr;

  RoundingBlock() {
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 1, 0);
    Header.first->HasX87 = true;
    Block = Emit.CreateCodeNode();
    Emit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = Emit.WrapNode(Block);
    Addr = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  }

  Ref Round(Ref Input) {
    return Emit._Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, Input, RoundMode::Host);
  }

  void Run() {
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    CreateX87RoundingModeEliminationPass()->Run(&Emit);
  }

  size_t Count(IROps Op) {
    size_t Count = 0;
    auto IR = Emit.ViewIR();
    for (auto [Node, Header] : IR.GetCode(Block)) {
      Count += Header->Op == Op;
    }
    return Count;
  }
};

struct JITFixture {
  TestSignals SignalHandler;
  TestSyscalls SyscallHandler;
  fextl::unique_ptr<FEXCore::Context::Context> Context;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  alignas(4096) std::array<uint8_t, 4096> Code {};
  size_t Cursor {};
  vixl::aarch64::Decoder Decoder;
  vixl::aarch64::Disassembler Disasm;
#ifdef VIXL_SIMULATOR
  vixl::aarch64::Decoder SimDecoder;
  vixl::aarch64::Simulator Sim {&SimDecoder, stdout, vixl::aarch64::SimStack(64 * 1024).Allocate()};
#endif

  explicit JITFixture(bool ReducedPrecision, bool SupportsCSSC = false, std::initializer_list<uint64_t> MIDRs = {}) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HIDEHYBRID, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");

    FEXCore::HostFeatures Features {};
    Features.IsInstCountCI = true;
    Features.SupportsCSSC = SupportsCSSC;
    Features.ProcessFeatures.SupportsAVX = true;
    if (MIDRs.size() != 0) {
      Features.CPUMIDRs.assign(MIDRs.begin(), MIDRs.end());
    }
    Context = FEXCore::Context::Context::CreateNewContext(Features);
    Context->SetSignalDelegator(&SignalHandler);
    Context->SetSyscallHandler(&SyscallHandler);
    REQUIRE(Context->InitCore());
    Thread = Context->CreateThread();
    REQUIRE(Thread);
    GDT[FEXCore::Core::CPUState::DEFAULT_USER_CS].L = 1;
    Thread->CurrentFrame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Thread->CurrentFrame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    Decoder.AppendVisitor(&Disasm);
  }

  ~JITFixture() {
    Context->DestroyThread(Thread);
    Context.reset();
    FEXCore::Config::Shutdown();
  }

  std::span<const uint32_t> Compile(std::span<const uint8_t> GuestBytes, unsigned GuestCount) {
    REQUIRE(Cursor + GuestBytes.size() + 16 <= Code.size());
    uint8_t* Guest = Code.data() + Cursor;
    Cursor = (Cursor + GuestBytes.size() + 16 + 15) & ~size_t {15};
    std::memcpy(Guest, GuestBytes.data(), GuestBytes.size());
    Guest[GuestBytes.size()] = 0xCC; // int3 sentinel
    const auto RIP = reinterpret_cast<uint64_t>(Guest);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, GuestCount, false, false);
    auto Block = static_cast<FEXCore::Context::ContextImpl*>(Context.get())->CompileCode(Thread, RIP, GuestCount);
    const auto& Compiled = Block.CompiledCode;
    REQUIRE(Compiled.EntryPoints.contains(RIP));
    const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Compiled.BlockBegin);
    const auto* Entry = Compiled.EntryPoints.at(RIP);
    const auto* End = Compiled.BlockBegin + Header->OffsetToBlockTail;
    REQUIRE(End > Entry);
    const std::span<const uint32_t> Words {reinterpret_cast<const uint32_t*>(Entry), static_cast<size_t>(End - Entry) / 4};
    const auto Exit = std::ranges::find(Words, 0x420FU);
    REQUIRE(Exit != Words.end());
    return Words.first(Exit - Words.begin());
  }

  std::string Disassemble(std::span<const uint32_t> Words) {
    std::string Listing;
    for (const auto& Word : Words) {
      Decoder.Decode(reinterpret_cast<const vixl::aarch64::Instruction*>(&Word));
      Listing += Disasm.GetOutput();
      Listing += '\n';
    }
    return Listing;
  }

#ifdef VIXL_SIMULATOR
  void Execute(std::span<const uint32_t> Words, uint64_t RAX, unsigned Flags, size_t MaxSteps = 1024) {
    const auto Mapping = static_cast<FEXCore::Context::ContextImpl*>(Context.get())->Dispatcher->MakeSignalDelegatorConfig().SRAGPRMapping;
    Sim.WriteXRegister(28, reinterpret_cast<uintptr_t>(Thread->CurrentFrame));
    Sim.WriteXRegister(Mapping[X86::REG_RAX], RAX);
    Sim.ReadNzcv().SetFlags(Flags);
    const auto* StartPC = reinterpret_cast<const vixl::aarch64::Instruction*>(Words.data());
    const auto* StopPC = reinterpret_cast<const vixl::aarch64::Instruction*>(Words.data() + Words.size());
    Sim.WritePc(StartPC);
    size_t Steps = 0;
    while (Sim.ReadPc() != StopPC && Steps < MaxSteps) {
      Sim.ExecuteInstruction();
      ++Steps;
    }
    REQUIRE(Sim.ReadPc() == StopPC);
  }

  uint64_t ReadGuestGPR(unsigned Reg) {
    const auto Mapping = static_cast<FEXCore::Context::ContextImpl*>(Context.get())->Dispatcher->MakeSignalDelegatorConfig().SRAGPRMapping;
    return static_cast<uint64_t>(Sim.ReadXRegister(Mapping[Reg]));
  }
#endif
};

TEST_CASE("x87 FILD round trips preserve the width, address and ordering of aliased stores") {
  for (auto Width : {OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit}) {
    for (auto StoreWidth : {OpSize::i16Bit, OpSize::i32Bit}) {
      RoundingBlock B;
      auto& E = B.Emit;
      Ref Input = E._LoadMemGPR(Width, B.Addr);
      if (Width == OpSize::i16Bit) {
        Input = E._Sbfe(OpSize::i64Bit, 16, 0, Input);
      }
      Ref FP = E._Float_FromGPR_S(OpSize::i64Bit, Width == OpSize::i32Bit ? Width : OpSize::i64Bit, Input);
      auto Integer = E._Float_ToGPR_ZS(StoreWidth == OpSize::i32Bit ? StoreWidth : OpSize::i64Bit, OpSize::i64Bit, B.Round(FP));
      auto Store = E._StoreMemTSO(RegClass::GPR, StoreWidth, Integer, B.Addr, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      B.Run();

      CHECK(B.Count(OP_VECTOR_FTOI) == 0);
      CHECK(B.Count(OP_STOREMEMTSO) == 1);
      CHECK(Store.first->Header.Size == StoreWidth);
      CHECK(Store.first->Addr == E.WrapNode(B.Addr));
      // A qword can lose precision or overflow the FCVTZS destination.
      CHECK(Store.first->Value == E.WrapNode(Width == OpSize::i64Bit ? Integer.Node : Input));
      CHECK(Integer.first->Scalar == E.WrapNode(FP));
    }
  }
}

TEST_CASE("x87 integer to float rounds at the narrowing site and keeps live doubles") {
  for (bool KeepDouble : {false, true}) {
    RoundingBlock B;
    auto& E = B.Emit;
    Ref Input = E._LoadMemGPR(OpSize::i32Bit, B.Addr);
    Ref FP = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i32Bit, Input);
    Ref Mode = E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
    Ref Change = E._SetRoundingMode(Mode, false, Mode);
    Ref Narrow = E._Float_FToF(OpSize::i32Bit, OpSize::i64Bit, FP);
    auto Store = E._StoreMemFPR(OpSize::i32Bit, B.Addr, Narrow);
    if (KeepDouble) {
      E._StoreMemFPR(OpSize::i64Bit, B.Addr, FP);
    }
    E._SetRoundingMode(Input, false, Input);
    B.Run();

    CHECK(B.Count(OP_SETROUNDINGMODE) == 2);
    if (KeepDouble) {
      CHECK(Store.first->Value == E.WrapNode(Narrow));
    } else {
      auto IR = E.ViewIR();
      const auto* Converted = IR.GetOp<IROp_Header>(Store.first->Value);
      REQUIRE(Converted->Op == OP_FLOAT_FROMGPR_S);
      CHECK(Converted->Size == OpSize::i32Bit);
      CHECK(Converted->C<IROp_Float_FromGPR_S>()->Src == E.WrapNode(Input));
      CHECK(IR.GetNode(Store.first->Value)->Header.Previous == E.WrapNode(Change));
    }
  }
}

TEST_CASE("x87 FRNDINT and FIST share one dynamic rounding only for the same input and mode") {
  RoundingBlock B;
  auto& E = B.Emit;
  Ref FP = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
  Ref Other = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
  Ref First = E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
  Ref Second = E._LoadRegister(2, RegClass::GPR, OpSize::i32Bit);
  E._SetRoundingMode(First, false, First);
  auto Boundary = E._GuestOpcode(1);
  auto A = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(B.Round(FP)));
  auto Same = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(FP));
  auto Different = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(Other));
  E._SetRoundingMode(Second, false, Second);
  auto Next = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, B.Round(FP));
  E._SetRoundingMode(First, false, First);
  B.Run();

  CHECK(Boundary.first->RoundingInFCW);
  CHECK(B.Count(OP_SETROUNDINGMODE) == 1);
  CHECK(B.Count(OP_FLOAT_F64TOIWITHMODE) == 3);
  CHECK(A.first->Scalar == Same.first->Scalar);
  CHECK(A.first->Scalar != Different.first->Scalar);
  CHECK(A.first->Scalar != Next.first->Scalar);
  auto IR = E.ViewIR();
  CHECK(IR.GetOp<IROp_Float_F64ToIWithMode>(A.first->Scalar)->RoundMode == E.WrapNode(First));
  CHECK(IR.GetOp<IROp_Float_F64ToIWithMode>(Next.first->Scalar)->RoundMode == E.WrapNode(Second));
}

TEST_CASE("x87 rounding elimination resolves all four known-bits RC modes and restores pre-bracket mode") {
  constexpr std::array<std::pair<uint32_t, RoundMode>, 4> Modes {{
    {0U, RoundMode::Nearest},
    {1U, RoundMode::NegInfinity},
    {2U, RoundMode::PosInfinity},
    {3U, RoundMode::TowardsZero},
  }};

  for (const auto& [RC, ExpectedMode] : Modes) {
    CAPTURE(RC);
    RoundingBlock B;
    auto& E = B.Emit;
    Ref SavedFCW = E._LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    Ref Cleared = E._And(OpSize::i32Bit, SavedFCW, E._Constant(~0x0C00ULL));
    Ref NewFCW = E._Or(OpSize::i32Bit, Cleared, E._Constant(static_cast<uint64_t>(RC) << 10));
    Ref ModeBits = E._Bfe(OpSize::i32Bit, 2, 10, NewFCW);
    E._SetRoundingMode(ModeBits, false, ModeBits);

    Ref FP = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
    auto Rounded = B.Round(FP);
    E._StoreMemFPR(OpSize::i64Bit, B.Addr, Rounded);

    Ref RestoreBits = E._Bfe(OpSize::i32Bit, 2, 10, SavedFCW);
    E._SetRoundingMode(RestoreBits, false, RestoreBits);
    B.Run();

    CHECK(B.Count(OP_SETROUNDINGMODE) == 0);
    CHECK(B.Count(OP_FLOAT_F64TOIWITHMODE) == 0);
    CHECK(B.Count(OP_VECTOR_FTOI) == 1);
    auto IR = E.ViewIR();
    CHECK(IR.GetOp<IROp_Vector_FToI>(Rounded)->Round == ExpectedMode);
  }
}

TEST_CASE("x87 rounding elimination drops redundant FToI under known RC=3 for truncating uses") {
  RoundingBlock B;
  auto& E = B.Emit;
  Ref SavedFCW = E._LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
  Ref TruncFCW = E._Or(OpSize::i32Bit, SavedFCW, E._Constant(0x0C00ULL));
  Ref TruncMode = E._Bfe(OpSize::i32Bit, 2, 10, TruncFCW);
  E._SetRoundingMode(TruncMode, false, TruncMode);

  Ref FP = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
  Ref Rounded = B.Round(FP);
  auto ToGPR = E._Float_ToGPR_ZS(OpSize::i32Bit, OpSize::i64Bit, Rounded);
  E._StoreMemGPR(OpSize::i32Bit, ToGPR, B.Addr);

  Ref RestoreMode = E._Bfe(OpSize::i32Bit, 2, 10, SavedFCW);
  E._SetRoundingMode(RestoreMode, false, RestoreMode);
  B.Run();

  CHECK(B.Count(OP_SETROUNDINGMODE) == 0);
  CHECK(B.Count(OP_VECTOR_FTOI) == 0);
  CHECK(ToGPR.first->Scalar == E.WrapNode(FP));
}

TEST_CASE("x87 rounding elimination drops redundant SetRoundingMode and normalizes inline constant RC") {
  RoundingBlock B;
  auto& E = B.Emit;
  Ref SavedFCW = E._LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
  Ref TruncFCW = E._Or(OpSize::i32Bit, SavedFCW, E._Constant(0x0C00ULL));
  Ref TruncMode1 = E._Bfe(OpSize::i32Bit, 2, 10, TruncFCW);
  auto First = E._SetRoundingMode(TruncMode1, false, TruncMode1);
  // Floating-point multiply needs host rounding, so the first SetRoundingMode must survive.
  Ref FP = E._LoadMemFPR(OpSize::i64Bit, B.Addr);
  Ref Prod = E._VFMul(OpSize::i64Bit, OpSize::i64Bit, FP, FP);
  E._StoreMemFPR(OpSize::i64Bit, B.Addr, Prod);
  // Setting the exact same known RC again is redundant and should be removed.
  Ref TruncMode2 = E._Bfe(OpSize::i32Bit, 2, 10, TruncFCW);
  E._SetRoundingMode(TruncMode2, false, TruncMode2);
  B.Run();

  CHECK(B.Count(OP_SETROUNDINGMODE) == 1);
  auto IR = E.ViewIR();
  const auto* ArgH = IR.GetOp<IROp_Header>(First.first->RoundMode);
  REQUIRE(ArgH->Op == OP_INLINECONSTANT);
  CHECK(ArgH->C<IROp_InlineConstant>()->Constant == 3U);
}

TEST_CASE("x87 integer store folding handles Vector_FToZS for StoreMem and unindexed StoreMemTSO") {
  for (auto StoreWidth : {OpSize::i16Bit, OpSize::i32Bit}) {
    SECTION("StoreMem switches from FPR to GPR") {
      RoundingBlock B;
      auto& E = B.Emit;
      Ref Input = E._LoadMemGPR(OpSize::i16Bit, B.Addr);
      Ref Signed = E._Sbfe(OpSize::i64Bit, 16, 0, Input);
      Ref FP = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i64Bit, Signed);
      Ref Rounded = B.Round(FP);
      Ref TruncVec = E._Vector_FToZS(OpSize::i64Bit, OpSize::i64Bit, Rounded);
      auto Store = E._StoreMemFPR(StoreWidth, B.Addr, TruncVec);
      B.Run();

      CHECK(B.Count(OP_VECTOR_FTOI) == 0);
      CHECK(B.Count(OP_VECTOR_FTOZS) == 0);
      CHECK(Store.first->Class == RegClass::GPR);
      CHECK(Store.first->Value == E.WrapNode(Signed));
    }

    SECTION("StoreMemTSO folds without index offset and stays FPR with index offset") {
      for (bool HasOffset : {false, true}) {
        CAPTURE(StoreWidth, HasOffset);
        RoundingBlock B;
        auto& E = B.Emit;
        Ref Input = E._LoadMemGPR(OpSize::i16Bit, B.Addr);
        Ref Signed = E._Sbfe(OpSize::i64Bit, 16, 0, Input);
        Ref FP = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i64Bit, Signed);
        Ref Rounded = B.Round(FP);
        Ref TruncVec = E._Vector_FToZS(OpSize::i64Bit, OpSize::i64Bit, Rounded);
        Ref Offset = HasOffset ? E._LoadRegister(2, RegClass::GPR, OpSize::i64Bit) : E.Invalid();
        auto Store = E._StoreMemTSO(RegClass::FPR, StoreWidth, TruncVec, B.Addr, Offset, OpSize::i8Bit, MemOffsetType::SXTX, 1);
        B.Run();

        CHECK(B.Count(OP_VECTOR_FTOI) == 0);
        if (HasOffset) {
          CHECK(Store.first->Class == RegClass::FPR);
          CHECK(B.Count(OP_VECTOR_FTOZS) == 1);
        } else {
          CHECK(Store.first->Class == RegClass::GPR);
          CHECK(B.Count(OP_VECTOR_FTOZS) == 0);
          CHECK(Store.first->Value == E.WrapNode(Signed));
        }
      }
    }
  }
}

TEST_CASE("x87 IsIntegralF64 and IgnoresRounding fold integral vectors and bitwise ops in brackets") {
  SECTION("Integral F64 sources elide Vector_FToI") {
    RoundingBlock B;
    auto& E = B.Emit;
    Ref Zero = E._LoadNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_ZERO);
    Ref NegZero = E._VFNeg(OpSize::i64Bit, OpSize::i64Bit, Zero);
    Ref ConstInt = E._VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, E._Constant(std::bit_cast<uint64_t>(42.0)));
    Ref AbsInt = E._VFAbs(OpSize::i64Bit, OpSize::i64Bit, ConstInt);
    Ref ConstFrac = E._VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, E._Constant(std::bit_cast<uint64_t>(42.5)));
    Ref IntVec = E._Vector_SToF(OpSize::i64Bit, OpSize::i64Bit, E._LoadMemFPR(OpSize::i64Bit, B.Addr));

    auto Store0 = E._StoreMemFPR(OpSize::i64Bit, B.Addr, B.Round(NegZero));
    auto Store1 = E._StoreMemFPR(OpSize::i64Bit, B.Addr, B.Round(AbsInt));
    auto Store2 = E._StoreMemFPR(OpSize::i64Bit, B.Addr, B.Round(IntVec));
    auto StoreFrac = E._StoreMemFPR(OpSize::i64Bit, B.Addr, B.Round(ConstFrac));
    B.Run();

    CHECK(Store0.first->Value == E.WrapNode(NegZero));
    CHECK(Store1.first->Value == E.WrapNode(AbsInt));
    CHECK(Store2.first->Value == E.WrapNode(IntVec));
    CHECK(B.Count(OP_VECTOR_FTOI) == 1);
    CHECK(StoreFrac.first->Value != E.WrapNode(ConstFrac));
  }

  SECTION("Vector bitwise/integer ops inside a rounding bracket do not block folding") {
    RoundingBlock B;
    auto& E = B.Emit;
    Ref SavedFCW = E._LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, FCW));
    Ref Mode = E._LoadRegister(1, RegClass::GPR, OpSize::i32Bit);
    E._SetRoundingMode(Mode, false, Mode);

    Ref V1 = E._LoadMemFPR(OpSize::i128Bit, B.Addr);
    Ref V2 = E._LoadMemFPR(OpSize::i128Bit, B.Addr);
    Ref Cmp = E._VCMPEQ(OpSize::i128Bit, OpSize::i64Bit, V1, V2);
    Ref Sum = E._VAdd(OpSize::i128Bit, OpSize::i64Bit, V1, V2);
    Ref Sel = E._VBSL(OpSize::i128Bit, Cmp, Sum, V2);
    Ref Rounded = B.Round(Sel);
    E._StoreMemFPR(OpSize::i64Bit, B.Addr, Rounded);

    Ref Restore = E._Bfe(OpSize::i32Bit, 2, 10, SavedFCW);
    E._SetRoundingMode(Restore, false, Restore);
    B.Run();

    CHECK(B.Count(OP_SETROUNDINGMODE) == 0);
    CHECK(B.Count(OP_FLOAT_F64TOIWITHMODE) == 1);
  }
}

TEST_CASE("x87StackOptimizationPass emits full-coverage FTW without context load and narrows F32 FXAM") {
  SECTION("Full-coverage EmitFTWUpdate avoids AbridgedFTW context load") {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, "1");

    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter E {Allocator, false};
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), 0x10000, 0, 1, 0);
    Header.first->HasX87 = true;
    auto Block = E.CreateCodeNode();
    E.SetCurrentCodeBlock(Block);
    Header.first->Blocks = E.WrapNode(Block);

    // Push 8 values (marks all 8 slots valid relative to unknown entry TOP) and force slow-path sync.
    Ref Val = E._LoadNamedVectorConstant(OpSize::i128Bit, NAMED_VECTOR_ZERO);
    for (int i = 0; i < 8; ++i) {
      E._PushStack(Val, E.Invalid(), OpSize::iInvalid);
    }
    E._SyncStackToSlow();
    E._ExitFunction(OpSize::i64Bit, E._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, E.Invalid(), E.Invalid());

    FEXCore::HostFeatures Features {};
    CreateX87StackOptimizationPass(Features, OpSize::i64Bit)->Run(&E);

    size_t FTWLoads = 0;
    size_t FTWStores = 0;
    auto IR = E.ViewIR();
    for (auto [Node, Op] : IR.GetCode(Block)) {
      if (Op->Op == OP_LOADCONTEXT && Op->C<IROp_LoadContext>()->Offset == offsetof(FEXCore::Core::CPUState, AbridgedFTW)) {
        ++FTWLoads;
      }
      if (Op->Op == OP_STORECONTEXT && Op->C<IROp_StoreContext>()->Offset == offsetof(FEXCore::Core::CPUState, AbridgedFTW)) {
        ++FTWStores;
      }
    }
    CHECK(FTWLoads == 0);
    CHECK(FTWStores == 1);
    FEXCore::Config::Shutdown();
  }

  SECTION("F64 FXAM on F32 source narrows to i32Bit and eliminates Float_FToF") {
    JITFixture Fix(/*ReducedPrecision=*/true);
    // fld dword [rax]; fxam; fnstsw ax; fstp st0
    constexpr std::array<uint8_t, 8> Guest {0xD9, 0x00, 0xD9, 0xE5, 0xDF, 0xE0, 0xDD, 0xD8};
    const auto Words = Fix.Compile(Guest, 4);
    const auto Listing = Fix.Disassemble(Words);
    INFO(Listing);
    CHECK(Listing.find("fcvt d") == std::string::npos);

#ifdef VIXL_SIMULATOR
    struct Case {
      uint32_t Bits;
      uint16_t ExpectedC3C2C1C0; // Bitmask in FSW bits {C3=14, C2=10, C1=9, C0=8}
    };
    constexpr uint16_t C0 = 1U << 8;
    constexpr uint16_t C1 = 1U << 9;
    constexpr uint16_t C2 = 1U << 10;
    constexpr uint16_t C3 = 1U << 14;
    constexpr uint16_t Mask = C0 | C1 | C2 | C3;
    constexpr std::array<Case, 12> Cases {{
      {0x0000'0000U, C3},           // +0.0f
      {0x8000'0000U, C3 | C1},      // -0.0f
      {0x0000'0001U, C2},           // +subnormal (widened F64 treats as normal)
      {0x8000'0001U, C2 | C1},      // -subnormal
      {0x3F80'0000U, C2},           // +1.0f
      {0xBF80'0000U, C2 | C1},      // -1.0f
      {0x7F80'0000U, C2 | C0},      // +Inf
      {0xFF80'0000U, C2 | C1 | C0}, // -Inf
      {0x7FC0'0000U, C0},           // +QNaN
      {0xFFC0'0000U, C1 | C0},      // -QNaN
      {0x7F80'0001U, C0},           // +SNaN
      {0xFF80'0001U, C1 | C0},      // -SNaN
    }};

    for (const auto& C : Cases) {
      CAPTURE(C.Bits);
      alignas(16) uint32_t Input = C.Bits;
      Fix.Thread->CurrentFrame->State.flags[X86::X87FLAG_TOP_LOC] = 0;
      Fix.Thread->CurrentFrame->State.AbridgedFTW = 0;
      Fix.Execute(Words, reinterpret_cast<uintptr_t>(&Input), 0xA);
      const uint16_t AX = static_cast<uint16_t>(Fix.ReadGuestGPR(X86::REG_RAX));
      CHECK((AX & Mask) == C.ExpectedC3C2C1C0);
    }
#endif
  }
}

TEST_CASE("X87 FSW reconstruction, FNINIT/FLDCW inline rounding, and FNSAVE/FRSTOR round-trip") {
  for (bool ReducedPrecision : {false, true}) {
    CAPTURE(ReducedPrecision);
    JITFixture Fix(ReducedPrecision);

    constexpr std::array<uint8_t, 2> FnstswMem {0xDD, 0x38}; // fnstsw [rax]
    constexpr std::array<uint8_t, 2> Fnstenv {0xD9, 0x30};   // fnstenv [rax]
    constexpr std::array<uint8_t, 2> Fnsave {0xDD, 0x30};    // fnsave [rax]
    constexpr std::array<uint8_t, 2> Frstor {0xDD, 0x20};    // frstor [rax]
    constexpr std::array<uint8_t, 2> Fninit {0xDB, 0xE3};    // fninit

    const auto WordsFnstsw = Fix.Compile(FnstswMem, 1);
    const auto WordsFnstenv = Fix.Compile(Fnstenv, 1);
    const auto WordsFnsave = Fix.Compile(Fnsave, 1);
    const auto WordsFrstor = Fix.Compile(Frstor, 1);
    const auto WordsFninit = Fix.Compile(Fninit, 1);

    CHECK(!WordsFnstsw.empty());
    CHECK(!WordsFnstenv.empty());
    CHECK(!WordsFnsave.empty());
    CHECK(!WordsFrstor.empty());
    CHECK(!WordsFninit.empty());

#ifdef VIXL_SIMULATOR
    auto& State = Fix.Thread->CurrentFrame->State;
    for (uint8_t Top : {0U, 3U, 7U}) {
      for (uint8_t Mask : {0x00U, 0x05U, 0x0AU, 0x0FU}) {
        for (uint8_t IE : {0U, 1U}) {
          const uint8_t C0 = (Mask >> 0) & 1U;
          const uint8_t C1 = (Mask >> 1) & 1U;
          const uint8_t C2 = (Mask >> 2) & 1U;
          const uint8_t C3 = (Mask >> 3) & 1U;
          const uint16_t ExpectedFSW = static_cast<uint16_t>(IE | (C0 << 8) | (C1 << 9) | (C2 << 10) | (Top << 11) | (C3 << 14));

          std::memset(State.flags, 0, sizeof(State.flags));
          State.flags[X86::X87FLAG_IE_LOC] = IE;
          State.flags[X86::X87FLAG_C0_LOC] = C0;
          State.flags[X86::X87FLAG_C1_LOC] = C1;
          State.flags[X86::X87FLAG_C2_LOC] = C2;
          State.flags[X86::X87FLAG_TOP_LOC] = Top;
          State.flags[X86::X87FLAG_C3_LOC] = C3;
          State.FCW = 0x037F;
          State.AbridgedFTW = 0x55;

          alignas(16) uint16_t OutFSW = 0xFFFF;
          Fix.Execute(WordsFnstsw, reinterpret_cast<uintptr_t>(&OutFSW), 0x3);
          CHECK(OutFSW == ExpectedFSW);

          alignas(16) std::array<uint32_t, 7> Env {};
          Fix.Execute(WordsFnstenv, reinterpret_cast<uintptr_t>(Env.data()), 0x3);
          CHECK(static_cast<uint16_t>(Env[0]) == 0x037F);
          CHECK(static_cast<uint16_t>(Env[1]) == ExpectedFSW);
        }
      }
    }

    if (!ReducedPrecision) {
      // Full FNSAVE + FRSTOR round-trip in F80 mode (inline ARM64, zero runtime calls).
      std::memset(State.flags, 0, sizeof(State.flags));
      State.FCW = 0x0F7F;
      State.flags[X86::X87FLAG_IE_LOC] = 1;
      State.flags[X86::X87FLAG_C0_LOC] = 1;
      State.flags[X86::X87FLAG_C1_LOC] = 0;
      State.flags[X86::X87FLAG_C2_LOC] = 1;
      State.flags[X86::X87FLAG_TOP_LOC] = 5;
      State.flags[X86::X87FLAG_C3_LOC] = 1;
      State.AbridgedFTW = 0xA3;
      for (size_t i = 0; i < 8; ++i) {
        State.mm[i][0] = 0x8000'0000'0000'0000ULL | (i * 0x0102'0304'0506'0708ULL);
        State.mm[i][1] = 0x3FFFULL + i;
      }
      uint64_t SavedMM[8][2] {};
      std::memcpy(SavedMM, State.mm, sizeof(SavedMM));

      alignas(16) std::array<uint8_t, 128> SaveBuf {};
      Fix.Execute(WordsFnsave, reinterpret_cast<uintptr_t>(SaveBuf.data()), 0);

      // FNSAVE resets FPU state like FNINIT.
      CHECK(State.FCW == 0x037F);
      CHECK(State.flags[X86::X87FLAG_TOP_LOC] == 0);
      CHECK(State.AbridgedFTW == 0);

      // Clobber mm[] and restore via FRSTOR.
      std::memset(State.mm, 0xCC, sizeof(State.mm));
      Fix.Execute(WordsFrstor, reinterpret_cast<uintptr_t>(SaveBuf.data()), 0);

      CHECK(State.FCW == 0x0F7F);
      CHECK(State.flags[X86::X87FLAG_IE_LOC] == 1);
      CHECK(State.flags[X86::X87FLAG_C0_LOC] == 1);
      CHECK(State.flags[X86::X87FLAG_C1_LOC] == 0);
      CHECK(State.flags[X86::X87FLAG_C2_LOC] == 1);
      CHECK(State.flags[X86::X87FLAG_TOP_LOC] == 5);
      CHECK(State.flags[X86::X87FLAG_C3_LOC] == 1);
      CHECK(State.AbridgedFTW == 0xA3);
      for (size_t i = 0; i < 8; ++i) {
        CHECK(State.mm[i][0] == SavedMM[i][0]);
        CHECK(State.mm[i][1] == SavedMM[i][1]);
      }
    }
#endif
  }
}

TEST_CASE("CPUID cache topology tables, hybrid leaf clamping, and TakeRelocations empty fast path") {
  JITFixture Fix(/*ReducedPrecision=*/false);

  // Leaf 0x04: deterministic cache parameters (L1D, L1I, L2, L3, terminator).
  for (uint32_t Subleaf = 0; Subleaf < 4; ++Subleaf) {
    const auto Res = Fix.Context->RunCPUIDFunction(0x04U, Subleaf);
    CHECK((Res.eax & 0x1FU) == (Subleaf == 0 ? 1U : Subleaf == 1 ? 2U : 3U));
    CHECK(((Res.eax >> 5) & 0x7U) == (Subleaf <= 1 ? 1U : Subleaf == 2 ? 2U : 3U));
    CHECK(Res.ebx == (63U | (7U << 22)));
    CHECK(Res.ecx == (Subleaf <= 1 ? 63U : Subleaf == 2 ? 0x3FFU : 0x4000U));
    CHECK(Res.edx == (Subleaf == 3 ? (1U << 2) : 0U));
  }
  const auto End04 = Fix.Context->RunCPUIDFunction(0x04U, 4U);
  CHECK(End04.eax == 0);
  CHECK(End04.ebx == 0);
  CHECK(End04.ecx == 0);
  CHECK(End04.edx == 0);

  // Leaf 0x8000001D: AMD cache topology properties (reserved/zero on default Intel vendor).
  for (uint32_t Subleaf = 0; Subleaf < 4; ++Subleaf) {
    const auto Res = Fix.Context->RunCPUIDFunction(0x8000'001DU, Subleaf);
#ifdef CPUID_AMD
    CHECK((Res.eax & 0x1FU) == (Subleaf == 0 ? 1U : Subleaf == 1 ? 2U : 3U));
    CHECK(((Res.eax >> 5) & 0x7U) == (Subleaf <= 1 ? 1U : Subleaf == 2 ? 2U : 3U));
    CHECK(Res.ebx == (63U | (7U << 22)));
    CHECK(Res.ecx == (Subleaf <= 1 ? 63U : Subleaf == 2 ? 0x3FFU : 0x4000U));
    CHECK(Res.edx == 0U);
#else
    CHECK(Res.eax == 0U);
    CHECK(Res.ebx == 0U);
    CHECK(Res.ecx == 0U);
    CHECK(Res.edx == 0U);
#endif
  }
  const auto End1D = Fix.Context->RunCPUIDFunction(0x8000'001DU, 4U);
  CHECK(End1D.eax == 0);
  CHECK(End1D.ebx == 0);
  CHECK(End1D.ecx == 0);
  CHECK(End1D.edx == 0);

  // Arm64Relocations: TakeRelocations empty fast path returns cleanly when relocations are disabled.
  CHECK(Fix.Thread->CPUBackend->TakeRelocations(0).empty());
  CHECK(Fix.Thread->CPUBackend->TakeRelocations(0x10000).empty());
}

#ifdef ARCHITECTURE_arm64
TEST_CASE("CPUID hybrid demotion classifies Apple M4 and M5 P+E clusters in either core order") {
  // Apple Donan (M4): DonanE = 0x610f0520, DonanP = 0x610f0530
  // Apple Sotra (M5): SotraE = 0x610f0640, SotraP = 0x610f0650
  for (const auto& [LittleMIDR, BigMIDR] : std::array<std::pair<uint64_t, uint64_t>, 2> {
         {{0x610f0520ULL, 0x610f0530ULL}, {0x610f0640ULL, 0x610f0650ULL}},
       }) {
    for (bool LittleFirst : {true, false}) {
      CAPTURE(LittleMIDR, BigMIDR, LittleFirst);
      JITFixture Fix(/*ReducedPrecision=*/false, false,
                     LittleFirst ? std::initializer_list<uint64_t> {LittleMIDR, LittleMIDR, BigMIDR, BigMIDR} :
                                   std::initializer_list<uint64_t> {BigMIDR, BigMIDR, LittleMIDR, LittleMIDR});
      const auto Leaf1A = Fix.Context->RunCPUIDFunction(0x1AU, 0U);
      const uint32_t CoreType = Leaf1A.eax >> 24;
      CHECK((CoreType == 0x20U || CoreType == 0x40U));
      const auto Leaf7 = Fix.Context->RunCPUIDFunction(0x07U, 0U);
      CHECK((Leaf7.edx & (1U << 15)) != 0);
    }
  }
}
#endif
} // namespace
