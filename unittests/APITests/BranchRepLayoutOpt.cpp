// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/BlockLayout.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <sys/mman.h>

namespace {
using namespace FEXCore::IR;
using FEXCore::CPU::AnalyzeMultiblockSuspend;
using FEXCore::CPU::BlockLayoutState;
using FEXCore::CPU::ComputeBlockLayoutOrder;
using FEXCore::CPU::MultiblockSuspendAnalysis;
using FEXCore::CPU::PlanSwitchJumpDirect;
using FEXCore::CPU::SwitchJumpDirectPlan;

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ReadOnlyBase {};
  uint64_t ReadOnlySize {};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (ReadOnlySize && Address >= ReadOnlyBase && Address < ReadOnlyBase + ReadOnlySize) {
      return {ReadOnlyBase, ReadOnlySize, false, false};
    }
    return {0, UINT64_MAX, true};
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    if (!ReadOnlySize || Size == 0 || Address + Size < Address) {
      return false;
    }
    if (Address >= ReadOnlyBase && Address + Size <= ReadOnlyBase + ReadOnlySize) {
      if (SameImageSection) {
        *SameImageSection = true;
      }
      return true;
    }
    return false;
  }
};

struct OptEnvConfig {
  bool Is64Bit {true};
  bool SupportsAFP {false};
  bool SupportsFlagM2 {true};
  bool SupportsAPFLG {false};
  bool SupportsCSSC {true};
  bool X87ReducedPrecision {false};
};

struct OptEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  bool Is64Bit {true};

  static constexpr size_t PageSize = 4096;
  static constexpr size_t CodePages = 2;
  static constexpr size_t TablePage = 2;
  static constexpr size_t TotalMemSize = PageSize * 4;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;
  static constexpr uint32_t SentinelStopRIP32 = 0x7FFF'DEADU;

  explicit OptEnv(OptEnvConfig Cfg = {})
    : Is64Bit(Cfg.Is64Bit) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Cfg.Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHEVALIDATION, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, Cfg.X87ReducedPrecision ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = Cfg.SupportsAFP;
    HostFeatures.SupportsRPRES = Cfg.SupportsAFP;
    HostFeatures.SupportsFlagM = true;
    HostFeatures.SupportsFlagM2 = Cfg.SupportsFlagM2;
    HostFeatures.SupportsAPFLG = Cfg.SupportsAPFLG;
    HostFeatures.SupportsCSSC = Cfg.SupportsCSSC;
    HostFeatures.HasSlowVectorPairLoads = false;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Cfg.Is64Bit ? 1 : 0;
    CSGDT->D = Cfg.Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    if (Cfg.Is64Bit) {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    } else {
#ifdef MAP_32BIT
      constexpr int Flags32 = MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT;
#else
      constexpr int Flags32 = MAP_PRIVATE | MAP_ANONYMOUS;
#endif
      Mem = static_cast<uint8_t*>(
        FEXCore::Allocator::mmap(reinterpret_cast<void*>(0x1000'0000ULL), TotalMemSize, PROT_READ | PROT_WRITE, Flags32, -1, 0));
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize * CodePages);
    std::memset(Mem + PageSize * CodePages, 0, PageSize * 2);
    SyscallHandler.ReadOnlyBase = reinterpret_cast<uint64_t>(Mem);
    SyscallHandler.ReadOnlySize = PageSize * (CodePages + 1);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~OptEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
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

  uint64_t StopRIP() const {
    return Is64Bit ? SentinelStopRIP : SentinelStopRIP32;
  }

  uint64_t CodeAddr(size_t Offset = 0) const {
    return reinterpret_cast<uint64_t>(Mem + Offset);
  }

  uint8_t* TablePtr(size_t Offset = 0) const {
    return Mem + PageSize * TablePage + Offset;
  }

  uint64_t TableAddr(size_t Offset = 0) const {
    return reinterpret_cast<uint64_t>(TablePtr(Offset));
  }

  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(Mem + TotalMemSize - 64);
  }

  void ClearCode() {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeAddr(0), PageSize * CodePages);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeAddr(0), PageSize * CodePages);
    std::memset(Mem, 0xCC, PageSize * CodePages);
    std::memset(TablePtr(0), 0, PageSize);
  }

  void WriteCode(size_t Offset, const std::vector<uint8_t>& Bytes) {
    REQUIRE(Offset + Bytes.size() <= PageSize * CodePages);
    std::memcpy(Mem + Offset, Bytes.data(), Bytes.size());
  }

  fextl::vector<fextl::string> CompileDisasm(size_t EntryOffset = 0) {
    Capture.Compile(*CTX, Thread, CodeAddr(EntryOffset));
    return Capture.Lines;
  }

  fextl::vector<fextl::string> CompileDisasmBytes(const std::vector<uint8_t>& Bytes) {
    ClearCode();
    WriteCode(0, Bytes);
    return CompileDisasm(0);
  }

  void Run(size_t EntryOffset = 0) {
    auto* Frame = Thread->CurrentFrame;
    const uint64_t RSP = StackTop();
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(RSP) = StopRIP();
    } else {
      *reinterpret_cast<uint32_t*>(RSP) = static_cast<uint32_t>(StopRIP());
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = RSP;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeAddr(EntryOffset);
    CTX->ExecuteThread(Thread);
  }

  void SetXMMU32(size_t Idx, std::array<uint32_t, 4> Lanes) {
    const uint64_t Lo = static_cast<uint64_t>(Lanes[0]) | (static_cast<uint64_t>(Lanes[1]) << 32);
    const uint64_t Hi = static_cast<uint64_t>(Lanes[2]) | (static_cast<uint64_t>(Lanes[3]) << 32);
    auto& State = Thread->CurrentFrame->State;
    if (Impl()->HostFeatures.SupportsAVX() && Impl()->HostFeatures.SupportsSVE256()) {
      State.xmm.avx.data[Idx][0] = Lo;
      State.xmm.avx.data[Idx][1] = Hi;
      State.xmm.avx.data[Idx][2] = 0;
      State.xmm.avx.data[Idx][3] = 0;
    } else {
      State.xmm.sse.data[Idx][0] = Lo;
      State.xmm.sse.data[Idx][1] = Hi;
    }
  }

  std::array<uint32_t, 4> GetXMMU32(size_t Idx) const {
    const auto& State = Thread->CurrentFrame->State;
    const bool UseSVE256 = Impl()->HostFeatures.SupportsAVX() && Impl()->HostFeatures.SupportsSVE256();
    const uint64_t Lo = UseSVE256 ? State.xmm.avx.data[Idx][0] : State.xmm.sse.data[Idx][0];
    const uint64_t Hi = UseSVE256 ? State.xmm.avx.data[Idx][1] : State.xmm.sse.data[Idx][1];
    return {
      static_cast<uint32_t>(Lo),
      static_cast<uint32_t>(Lo >> 32),
      static_cast<uint32_t>(Hi),
      static_cast<uint32_t>(Hi >> 32),
    };
  }
};

void EmitU32(std::vector<uint8_t>& Out, uint32_t Val) {
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>(Val >> (i * 8)));
  }
}

void EmitI32(std::vector<uint8_t>& Out, int32_t Val) {
  EmitU32(Out, static_cast<uint32_t>(Val));
}

void EmitRel32At(uint8_t* Buf, size_t DispOff, size_t NextOff, size_t TargetOff) {
  const int32_t Rel = static_cast<int32_t>(TargetOff) - static_cast<int32_t>(NextOff);
  std::memcpy(Buf + DispOff, &Rel, 4);
}

} // namespace

// ============================================================================
// 1. PlanSwitchJumpDirect + BlockLayout sync + 4-case & aligned-half lowering
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - PlanSwitchJumpDirect covers BitPeel4, HalfPlane4, Xor4, SingleBitPow2, and aligned-half DirectGroups") {
  auto RunPlanner = [](std::initializer_list<uint32_t> CaseIDs, uint32_t FallbackID = 8) {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x10000, 0, 0, 0, 0);
    fextl::vector<Ref> Blocks;
    for (uint32_t i = 0; i <= 9; ++i) {
      auto B = Emit.CreateCodeNode(i == 0, i * 0x10);
      B.first->ID = i;
      if (!Blocks.empty()) {
        Emit.LinkCodeBlocks(Blocks.back(), B);
      }
      Blocks.push_back(B);
    }
    Header.first->Blocks = Emit.WrapNode(Blocks[0]);
    Emit.SetCurrentCodeBlock(Blocks[0]);
    fextl::vector<OrderedNodeWrapper> Targets;
    for (const auto ID : CaseIDs) {
      Targets.push_back(Emit.WrapNode(Blocks[ID]));
    }
    Ref Index = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    const auto Offset = Emit.AllocateSwitchJumpTable(Targets);
    auto Sw = Emit._SwitchJump(OpSize::i64Bit, Index, Blocks[FallbackID], Offset, Targets.size());
    for (uint32_t i = 1; i <= 8; ++i) {
      Emit.SetCurrentCodeBlock(Blocks[i]);
      Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._Jump(Blocks[9]);
    }
    Emit.SetCurrentCodeBlock(Blocks[9]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BranchHint::Return, Emit.Invalid(), Emit.Invalid());

    const auto View = Emit.ViewIR();
    const auto Plan = PlanSwitchJumpDirect(View, Sw.first);
    BlockLayoutState Layout;
    ComputeBlockLayoutOrder(View, Layout);
    const uint32_t SecondBlockID = Layout.OrderedBlocks[1].BlockOp->ID;
    uint32_t FallthroughID = UINT32_MAX;
    if (!Plan.FallthroughTarget.IsInvalid()) {
      FallthroughID = View.GetOp<IROp_CodeBlock>(Plan.FallthroughTarget)->ID;
    }
    return std::tuple {Plan, SecondBlockID, FallthroughID};
  };

  // General 4-distinct [1, 2, 3, 4]: BitPeel4 (cost 5, fallthrough = slot 3 = block 4)
  {
    const auto [Plan, SecondID, FallthroughID] = RunPlanner({1, 2, 3, 4});
    CHECK(Plan.PlanKind == SwitchJumpDirectPlan::Kind::BitPeel4);
    CHECK(Plan.Cost == 5);
    CHECK(FallthroughID == 4);
    CHECK(SecondID == 4);
  }

  // Diagonal [1, 2, 2, 1]: Xor4 (cost 4, BranchTarget0 = 2, FallthroughTarget = 1)
  {
    const auto [Plan, SecondID, FallthroughID] = RunPlanner({1, 2, 2, 1});
    CHECK(Plan.PlanKind == SwitchJumpDirectPlan::Kind::Xor4);
    CHECK(Plan.Cost == 4);
    CHECK(FallthroughID == 1);
    CHECK(SecondID == 1);
  }

  // HalfPlane4: all 4 orientations
  {
    const auto [P0, S0, F0] = RunPlanner({1, 1, 2, 3});
    CHECK(P0.PlanKind == SwitchJumpDirectPlan::Kind::HalfPlane4);
    CHECK(P0.Cost == 4);
    CHECK(F0 == 3);
    CHECK(S0 == 3);

    const auto [P1, S1, F1] = RunPlanner({2, 3, 1, 1});
    CHECK(P1.PlanKind == SwitchJumpDirectPlan::Kind::HalfPlane4);
    CHECK(P1.Cost == 4);
    CHECK(F1 == 3);
    CHECK(S1 == 3);

    const auto [P2, S2, F2] = RunPlanner({1, 2, 1, 3});
    CHECK(P2.PlanKind == SwitchJumpDirectPlan::Kind::HalfPlane4);
    CHECK(P2.Cost == 4);
    CHECK(F2 == 3);
    CHECK(S2 == 3);

    const auto [P3, S3, F3] = RunPlanner({2, 1, 3, 1});
    CHECK(P3.PlanKind == SwitchJumpDirectPlan::Kind::HalfPlane4);
    CHECK(P3.Cost == 4);
    CHECK(F3 == 3);
    CHECK(S3 == 3);
  }

  // SingleBitPow2 sync across 4-entry [1, 2, 1, 2] and 8-entry [1, 1, 1, 1, 2, 2, 2, 2]
  {
    const auto [P4, S4, F4] = RunPlanner({1, 2, 1, 2});
    CHECK(P4.PlanKind == SwitchJumpDirectPlan::Kind::SingleBitPow2);
    CHECK(P4.Bit0 == 0);
    CHECK(F4 == 2);
    CHECK(S4 == 2);

    const auto [P8, S8, F8] = RunPlanner({1, 1, 1, 1, 2, 2, 2, 2});
    CHECK(P8.PlanKind == SwitchJumpDirectPlan::Kind::SingleBitPow2);
    CHECK(P8.Bit0 == 2);
    CHECK(F8 == 2);
    CHECK(S8 == 2);
  }

  // 8-entry non-majority guest default with aligned-half tbz/tbnz: [1, 2, 2, 2, 3, 3, 3, 3]
  // Default=2 (count 3) yields 2 groups: slot 0 -> 1 (cost 1: cbz) and slots 4..7 -> 3 (cost 1: tbnz #2) + bounds (cost 2) = total 4!
  {
    const auto [P, S, F] = RunPlanner({1, 2, 2, 2, 3, 3, 3, 3});
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::DirectGroups);
    CHECK(P.Cost == 4);
    CHECK(P.NumGroups == 2);
    CHECK(F == 2);
    CHECK(S == 2);
  }
}

TEST_CASE("BranchRepLayoutOpt - End-to-end SwitchJump BitPeel4, HalfPlane4, Xor4, and aligned-half execution and disassembly") {
  auto TestTable64 = [](const std::vector<uint32_t>& CaseVals, uint32_t DefaultVal, bool ExpectZeroIndirectBr, std::string_view ExpectedDisasmToken) {
    OptEnv Env;
    const size_t N = CaseVals.size();
    REQUIRE((N == 4 || N == 8));

    // Create distinct code blocks per unique return value.
    std::vector<uint32_t> UniqueVals;
    for (uint32_t V : CaseVals) {
      if (std::find(UniqueVals.begin(), UniqueVals.end(), V) == UniqueVals.end()) {
        UniqueVals.push_back(V);
      }
    }
    constexpr size_t CaseBaseOff = 0x100;
    constexpr size_t CaseStride = 0x20;
    constexpr size_t DefaultOff = 0x300;

    for (size_t i = 0; i < UniqueVals.size(); ++i) {
      std::vector<uint8_t> Block {0xB8};
      EmitU32(Block, UniqueVals[i]);
      Block.push_back(0xC3); // ret
      Env.WriteCode(CaseBaseOff + i * CaseStride, Block);
    }
    {
      std::vector<uint8_t> Def {0xB8};
      EmitU32(Def, DefaultVal);
      Def.push_back(0xC3);
      Env.WriteCode(DefaultOff, Def);
    }

    for (size_t i = 0; i < N; ++i) {
      const auto It = std::find(UniqueVals.begin(), UniqueVals.end(), CaseVals[i]);
      const size_t UniqueIdx = static_cast<size_t>(It - UniqueVals.begin());
      const uint64_t TargetAddr = Env.CodeAddr(CaseBaseOff + UniqueIdx * CaseStride);
      std::memcpy(Env.TablePtr(i * 8), &TargetAddr, 8);
    }

    // cmp rdi, N-1; ja DefaultOff; lea rdx, [rip + TableOff]; jmp qword ptr [rdx + rdi*8]
    std::vector<uint8_t> Entry {0x48, 0x83, 0xFF, static_cast<uint8_t>(N - 1), 0x0F, 0x87};
    const size_t JaDisp = Entry.size();
    EmitI32(Entry, 0);
    const size_t AfterJa = Entry.size();
    Entry.insert(Entry.end(), {0x48, 0x8D, 0x15}); // lea rdx, [rip + disp32]
    const size_t LeaDisp = Entry.size();
    EmitI32(Entry, 0);
    const size_t AfterLea = Entry.size();
    Entry.insert(Entry.end(), {0xFF, 0x24, 0xFA}); // jmp qword ptr [rdx + rdi*8]

    Env.WriteCode(0, Entry);
    EmitRel32At(Env.Mem, JaDisp, AfterJa, DefaultOff);
    const int64_t LeaDelta = static_cast<int64_t>(Env.TableAddr(0)) - static_cast<int64_t>(Env.CodeAddr(AfterLea));
    const int32_t LeaDelta32 = static_cast<int32_t>(LeaDelta);
    std::memcpy(Env.Mem + LeaDisp, &LeaDelta32, 4);

    const auto Lines = Env.CompileDisasm(0);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    if (ExpectZeroIndirectBr) {
      CHECK(CountContaining(Lines, "br x0") == 0);
    }
    if (!ExpectedDisasmToken.empty()) {
      CHECK(CountContaining(Lines, ExpectedDisasmToken) >= 1);
    }
#else
    (void)Lines;
    (void)ExpectZeroIndirectBr;
    (void)ExpectedDisasmToken;
#endif

#ifdef VIXL_SIMULATOR
    auto RunIdx = [&](uint64_t Idx) {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = Idx;
      Env.Run(0);
      return Frame->State.gregs[FEXCore::X86State::REG_RAX];
    };
    for (size_t i = 0; i < N; ++i) {
      CHECK(RunIdx(i) == CaseVals[i]);
    }
    CHECK(RunIdx(N) == DefaultVal);
    CHECK(RunIdx(N + 17) == DefaultVal);
    CHECK(RunIdx(0xFFFF'FFFF'FFFF'FFFFULL) == DefaultVal);
    CHECK(RunIdx(0x1'0000'0000ULL) == DefaultVal);
#endif
  };

  // BitPeel4 (4 distinct)
  TestTable64({0x101, 0x202, 0x303, 0x404}, 0x999, true, "tbz w");
  // Xor4 [A, B, B, A]
  TestTable64({0x111, 0x222, 0x222, 0x111}, 0x999, true, "tbnz w0, #0");
  // HalfPlane4 (all 4 orientations)
  TestTable64({0x111, 0x111, 0x222, 0x333}, 0x999, true, "tbz w");
  TestTable64({0x222, 0x333, 0x111, 0x111}, 0x999, true, "tbnz w");
  TestTable64({0x111, 0x222, 0x111, 0x333}, 0x999, true, "tbz w");
  TestTable64({0x222, 0x111, 0x333, 0x111}, 0x999, true, "tbnz w");
  // 8-entry DirectGroups with aligned-half tbnz #2
  TestTable64({0x100, 0x200, 0x200, 0x200, 0x300, 0x300, 0x300, 0x300}, 0x999, true, "#2,");
}

// ============================================================================
// 2. BranchOps NeedsEmitFloatFlags (FGT/FGE AXFLAG elision)
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - FGT/FGE Flags==1 elides inline and cold-stub axflag while preserving exact NZCV") {
  OptEnv Env({.SupportsFlagM2 = true, .SupportsAPFLG = false});

  struct FloatBranchSpec {
    uint8_t JccOpcode;
    bool ExpectNoAxflagOnFallthrough;
    bool (*Takes)(float A, float B);
  };
  // Taken kills flags (TrueFlags == 0); fallthrough reads ZF/CF (FalseFlags == 1).
  // For jb (FLU) and jbe (FLEU), the fallthrough condition is FGE / FGT — both AXFLAG fixed points!
  const std::array<FloatBranchSpec, 4> Specs {{
    {0x77, false, [](float A, float B) { return A > B; }},    // ja  (FGT -> fallthrough FLEU: needs axflag)
    {0x73, false, [](float A, float B) { return A >= B; }},   // jae (FGE -> fallthrough FLU:  needs axflag)
    {0x72, true, [](float A, float B) { return !(A >= B); }}, // jb  (FLU -> fallthrough FGE:  zero axflag!)
    {0x76, true, [](float A, float B) { return !(A > B); }},  // jbe (FLEU -> fallthrough FGT: zero axflag!)
  }};

  const float QNaN = std::numeric_limits<float>::quiet_NaN();
  const float Inf = std::numeric_limits<float>::infinity();
  [[maybe_unused]] const std::array<std::pair<float, float>, 7> Pairs {{
    {3.5f, 1.25f},
    {1.25f, 3.5f},
    {2.0f, 2.0f},
    {-0.0f, +0.0f},
    {Inf, -Inf},
    {QNaN, 1.0f},
    {1.0f, QNaN},
  }};

  for (const auto& S : Specs) {
    // ucomiss xmm0, xmm1 (0F 2E C1)
    // jcc +taken
    // Fallthrough (reads ZF and CF via sete cl; setae dl, then kills remaining flags -> FalseFloatFlags==1):
    //   mov eax, 0; sete cl; setae dl; xor ebx, ebx; ret
    // Taken (kills all EFLAGS -> TrueFloatFlags==0):
    //   xor eax, eax; inc eax; ret
    std::vector<uint8_t> Code {
      0x0F,
      0x2E,
      0xC1, // ucomiss xmm0, xmm1
      S.JccOpcode,
      0x0E, // jcc +14 -> taken
      0xB8,
      0x00,
      0x00,
      0x00,
      0x00, // mov eax, 0
      0x0F,
      0x94,
      0xC1, // sete cl
      0x0F,
      0x93,
      0xC2, // setae dl
      0x31,
      0xDB, // xor ebx, ebx
      0xC3, // ret
      // taken:
      0x31,
      0xC0, // xor eax, eax (clobbers all EFLAGS)
      0xFF,
      0xC0, // inc eax (-> 1)
      0xC3, // ret
    };

    const auto Lines = Env.CompileDisasmBytes(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(Lines, "fcmp s") >= 1);
    if (S.ExpectNoAxflagOnFallthrough) {
      // Fallthrough is FGE/FGT (AXFLAG fixed point) and taken kills flags -> ZERO axflag!
      CHECK(CountContaining(Lines, "axflag") == 0);
    } else {
      CHECK(CountContaining(Lines, "axflag") >= 1);
    }
#else
    (void)Lines;
#endif

#ifdef VIXL_SIMULATOR
    for (const auto [A, B] : Pairs) {
      auto* Frame = Env.Thread->CurrentFrame;
      std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
      Env.SetXMMU32(0, {std::bit_cast<uint32_t>(A), 0, 0, 0});
      Env.SetXMMU32(1, {std::bit_cast<uint32_t>(B), 0, 0, 0});
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x55;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0x55;
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x55;

      Env.Run(0);

      const bool Taken = S.Takes(A, B);
      const bool Unordered = std::isnan(A) || std::isnan(B);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == (Taken ? 1ULL : 0ULL));
      if (!Taken) {
        const uint8_t ExpZF = (Unordered || A == B) ? 1 : 0;
        const uint8_t ExpCF = (Unordered || A < B) ? 1 : 0;
        CHECK((Frame->State.gregs[FEXCore::X86State::REG_RCX] & 0xFF) == ExpZF);
        CHECK((Frame->State.gregs[FEXCore::X86State::REG_RDX] & 0xFF) == (ExpCF == 0 ? 1U : 0U));
      }
    }
#endif
  }
}

// ============================================================================
// 3. BranchOps XGetBV dynamic-register spill pruning & FPCR skip
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - XGetBV prunes dead dynamic-reg spills and skips FPCR while preserving live state") {
  OptEnv Env({.SupportsAFP = true});

  SECTION("Dead caller-saved dynamic regs around XGetBV emit zero dynamic push/pop and zero FPCR save/restore") {
    // xor ecx, ecx; xgetbv; ret
    const std::vector<uint8_t> Code {0x31, 0xC9, 0x0F, 0x01, 0xD0, 0xC3};
    const auto Lines = Env.CompileDisasmBytes(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(Lines, "fpcr") == 0);
    // Caller-saved dynamic GPRs x19/x20/x21/x22 should not be pushed/popped when dead.
    CHECK(CountContaining(Lines, "stp x19,") == 0);
    CHECK(CountContaining(Lines, "stp x20,") == 0);
    CHECK(CountContaining(Lines, "ldp x19,") == 0);
    CHECK(CountContaining(Lines, "ldp x20,") == 0);
#else
    (void)Lines;
#endif

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1111'2222'3333'4444ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x5555'6666'7777'8888ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0xAAAA'BBBB'CCCC'DDDDULL;
    Env.Run(0);
    // XCR0 bit 0 (x87) and bit 1 (SSE) must always be set; upper 32 bits zero-extended.
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x3ULL) == 0x3ULL);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] >> 32) == 0ULL);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 32) == 0ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0xAAAA'BBBB'CCCC'DDDDULL);
#endif
  }

  SECTION("Live dynamic FPRs and NZCV across XGetBV are preserved identically") {
    // paddd xmm0, xmm1 (66 0F FE C1)
    // movaps xmm8, xmm0 (44 0F 28 C0)
    // cmp rdi, rsi (48 39 F7) -- sets NZCV before xgetbv
    // xor ecx, ecx -- wait: don't clobber flags! Use mov ecx, 0 (B9 00 00 00 00)
    // xgetbv (0F 01 D0)
    // seta bl (0F 97 C3) -- consumes NZCV preserved across xgetbv
    // paddd xmm8, xmm2 (66 44 0F FE C2)
    // movaps xmm0, xmm8 (41 0F 28 C0)
    // ret (C3)
    const std::vector<uint8_t> Code {
      0x66, 0x0F, 0xFE, 0xC1,       // paddd xmm0, xmm1
      0x44, 0x0F, 0x28, 0xC0,       // movaps xmm8, xmm0
      0x48, 0x39, 0xF7,             // cmp rdi, rsi
      0xB9, 0x00, 0x00, 0x00, 0x00, // mov ecx, 0
      0x0F, 0x01, 0xD0,             // xgetbv
      0x0F, 0x97, 0xC3,             // seta bl
      0x66, 0x44, 0x0F, 0xFE, 0xC2, // paddd xmm8, xmm2
      0x41, 0x0F, 0x28, 0xC0,       // movaps xmm0, xmm8
      0xC3,                         // ret
    };
    const auto Lines = Env.CompileDisasmBytes(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(Lines, "fpcr") == 0);
#else
    (void)Lines;
#endif

#ifdef VIXL_SIMULATOR
    auto* Frame = Env.Thread->CurrentFrame;
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    Env.SetXMMU32(0, {10, 20, 30, 40});
    Env.SetXMMU32(1, {1, 2, 3, 4});
    Env.SetXMMU32(2, {100, 200, 300, 400});
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = 42;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 17;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    Env.Run(0);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x3ULL) == 0x3ULL);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFF) == 1);
    const auto Out = Env.GetXMMU32(0);
    CHECK(Out == std::array<uint32_t, 4> {111, 222, 333, 444});
#endif
  }
}

// ============================================================================
// 4. RepScanOps liveness-based 64B unlock + Try8 (8..15B & N*16+8..15B tails)
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - RepScanOps liveness unlocks 64B/iter in multiblock SSE and preserves live XMM") {
  OptEnv Env;

  SECTION("Dead SSE block before repne scasb still unlocks 64B/iter unrolled loop") {
    // Block 0: test esi, esi; jnz +scan
    // Block 1 (cold SSE work using xmm0..xmm7, then returns):
    //   paddd xmm0, xmm1; paddd xmm2, xmm3; paddd xmm4, xmm5; paddd xmm6, xmm7; ret
    // Block 2 (scan): cld; mov rcx, -1; xor eax, eax; repne scasb; ret
    std::vector<uint8_t> Code {
      0x85,
      0xF6, // test esi, esi
      0x75,
      0x11, // jnz +17 -> scan
      0x66,
      0x0F,
      0xFE,
      0xC1,
      0x66,
      0x0F,
      0xFE,
      0xD3,
      0x66,
      0x0F,
      0xFE,
      0xE5,
      0x66,
      0x0F,
      0xFE,
      0xF7,
      0xC3, // ret
      // scan:
      0xFC, // cld
      0x48,
      0xC7,
      0xC1,
      0xFF,
      0xFF,
      0xFF,
      0xFF, // mov rcx, -1
      0x31,
      0xC0, // xor eax, eax
      0xF2,
      0xAE, // repne scasb
      0xC3, // ret
    };
    const auto Lines = Env.CompileDisasmBytes(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(Lines, "#0x40 (64)") >= 1);
    CHECK(CountContaining(Lines, "ldp q0, q1, [x") >= 1);
#else
    (void)Lines;
#endif

#ifdef VIXL_SIMULATOR
    std::array<uint8_t, 128> Buf {};
    Buf.fill('A');
    Buf[93] = 0;
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf.data());
    Env.Run(0);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(Buf.data() + 94));
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == static_cast<uint64_t>(-95LL));
#endif
  }

  SECTION("Live XMM values across repne scasb in multiblock SSE function are preserved bit-for-bit") {
    // paddd xmm8, xmm9; paddd xmm10, xmm11; test esi, esi; jz +done
    // cld; mov rcx, -1; xor eax, eax; repne scasb
    // done: paddd xmm8, xmm10; movaps xmm0, xmm8; ret
    std::vector<uint8_t> Code {
      0x66,
      0x45,
      0x0F,
      0xFE,
      0xC1, // paddd xmm8, xmm9
      0x66,
      0x45,
      0x0F,
      0xFE,
      0xD3, // paddd xmm10, xmm11
      0x85,
      0xF6, // test esi, esi
      0x74,
      0x0C, // jz +12 -> done
      0xFC,
      0x48,
      0xC7,
      0xC1,
      0xFF,
      0xFF,
      0xFF,
      0xFF,
      0x31,
      0xC0,
      0xF2,
      0xAE,
      // done:
      0x66,
      0x45,
      0x0F,
      0xFE,
      0xC2, // paddd xmm8, xmm10
      0x41,
      0x0F,
      0x28,
      0xC0, // movaps xmm0, xmm8
      0xC3,
    };
    Env.CompileDisasmBytes(Code);
#ifdef VIXL_SIMULATOR
    std::array<uint8_t, 160> Buf {};
    Buf.fill('Z');
    Buf[117] = 0;
    auto* Frame = Env.Thread->CurrentFrame;
    std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
    Env.SetXMMU32(8, {1, 2, 3, 4});
    Env.SetXMMU32(9, {10, 20, 30, 40});
    Env.SetXMMU32(10, {100, 200, 300, 400});
    Env.SetXMMU32(11, {1000, 2000, 3000, 4000});
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf.data());
    Env.Run(0);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(Buf.data() + 118));
    CHECK(Env.GetXMMU32(0) == std::array<uint32_t, 4> {1111, 2222, 3333, 4444});
#endif
  }
}

TEST_CASE("BranchRepLayoutOpt - RepScanOps Try8 exhaustive 8..15B, N*16+8..15B tails, and 4 KiB guard-page safety") {
#ifdef VIXL_SIMULATOR
  OptEnv Env;

  // Allocate 2 adjacent pages: page 0 RW, page 1 PROT_NONE guard page.
  uint8_t* GuardBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(GuardBuf != MAP_FAILED);
  REQUIRE(mprotect(GuardBuf + 4096, 4096, PROT_NONE) == 0);

  uint8_t* GuardBuf2 =
    static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(GuardBuf2 != MAP_FAILED);
  REQUIRE(mprotect(GuardBuf2 + 4096, 4096, PROT_NONE) == 0);

  // Test SCASB (REPNE & REPE, zero & non-zero) across 8..15B & 24..31B & guard-page edges 0xFF8 / 0xFF9.
  for (const bool REPE : {false, true}) {
    // cld; rep(e/ne) scasb; pushfq; pop rdx; ret
    const std::vector<uint8_t> Code {0xFC, static_cast<uint8_t>(REPE ? 0xF3 : 0xF2), 0xAE, 0x9C, 0x5A, 0xC3};
    Env.CompileDisasmBytes(Code);

    for (const uint8_t Needle : {uint8_t {0}, uint8_t {0x5A}}) {
      const uint8_t Fill = REPE ? Needle : static_cast<uint8_t>(Needle ^ 0x3C);
      const uint8_t Stop = REPE ? static_cast<uint8_t>(Needle ^ 0x3C) : Needle;

      for (const size_t Len : {size_t {8}, size_t {9}, size_t {12}, size_t {15}, size_t {24}, size_t {27}, size_t {31}, size_t {75}}) {
        for (size_t StopPos = 0; StopPos <= Len; ++StopPos) {
          std::memset(GuardBuf, Fill, Len);
          if (StopPos < Len) {
            GuardBuf[StopPos] = Stop;
          }
          auto* Frame = Env.Thread->CurrentFrame;
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'0000'0000ULL | Needle;
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(GuardBuf);
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = Len;
          Env.Run(0);

          const size_t Consumed = (StopPos < Len) ? (StopPos + 1) : Len;
          const uint8_t LastVal = (StopPos < Len) ? Stop : Fill;
          const bool ExpZF = (Needle == LastVal);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(GuardBuf + Consumed));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Len - Consumed);
          CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 6) & 1ULL) == (ExpZF ? 1ULL : 0ULL));
        }
      }

      // Guard page edges: offset 0xFF8 (exact 8B inside page -> Try8 safe) and 0xFF9 (7B inside page -> MUST NOT fault!)
      for (const size_t StartOff : {size_t {4096 - 8}, size_t {4096 - 7}}) {
        const size_t SafeLen = 4096 - StartOff;
        std::memset(GuardBuf + StartOff, Fill, SafeLen);
        GuardBuf[StartOff + SafeLen - 1] = Stop;
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = Needle;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(GuardBuf + StartOff);
        Frame->State.gregs[FEXCore::X86State::REG_RCX] = 12; // > SafeLen, stops on last valid byte before PROT_NONE!
        Env.Run(0);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(GuardBuf + 4096));
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 12 - SafeLen);
      }
    }
  }

  // Test CMPSB (REPE & REPNE) across 8..15B, 24..31B, and guard-page edges on BOTH RDI and RSI.
  for (const bool REPE : {false, true}) {
    // cld; rep(e/ne) cmpsb; pushfq; pop rdx; ret
    const std::vector<uint8_t> Code {0xFC, static_cast<uint8_t>(REPE ? 0xF3 : 0xF2), 0xA6, 0x9C, 0x5A, 0xC3};
    Env.CompileDisasmBytes(Code);

    for (const size_t Len : {size_t {8}, size_t {11}, size_t {15}, size_t {24}, size_t {31}}) {
      for (size_t StopPos = 0; StopPos <= Len; ++StopPos) {
        for (size_t i = 0; i < Len; ++i) {
          GuardBuf[i] = static_cast<uint8_t>(0x20 + i);
          GuardBuf2[i] = REPE ? GuardBuf[i] : static_cast<uint8_t>(GuardBuf[i] ^ 0xFF);
        }
        if (StopPos < Len) {
          GuardBuf2[StopPos] = REPE ? static_cast<uint8_t>(GuardBuf[StopPos] ^ 0x11) : GuardBuf[StopPos];
        }
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(GuardBuf);
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(GuardBuf2);
        Frame->State.gregs[FEXCore::X86State::REG_RCX] = Len;
        Env.Run(0);

        const size_t Consumed = (StopPos < Len) ? (StopPos + 1) : Len;
        const bool ExpZF = (GuardBuf[Consumed - 1] == GuardBuf2[Consumed - 1]);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == reinterpret_cast<uint64_t>(GuardBuf + Consumed));
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(GuardBuf2 + Consumed));
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Len - Consumed);
        CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 6) & 1ULL) == (ExpZF ? 1ULL : 0ULL));
      }
    }

    // Guard-page edge with RSI at 0xFF9 and RDI at 0x000, and vice versa!
    for (const bool FlipNearGuard : {false, true}) {
      const size_t OffA = FlipNearGuard ? 0 : (4096 - 7);
      const size_t OffB = FlipNearGuard ? (4096 - 7) : 0;
      for (size_t i = 0; i < 7; ++i) {
        GuardBuf[OffA + i] = 0x41;
        GuardBuf2[OffB + i] = REPE ? 0x41 : 0x42;
      }
      GuardBuf2[OffB + 6] = REPE ? 0x99 : 0x41;
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(GuardBuf + OffA);
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(GuardBuf2 + OffB);
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 12;
      Env.Run(0);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 5);
    }
  }

  FEXCore::Allocator::munmap(GuardBuf, 8192);
  FEXCore::Allocator::munmap(GuardBuf2, 8192);
#endif
}

// ============================================================================
// 5. SuspendAnalysis (CPUID / BranchHint::Serialize) + JIT F80 VTMP1 reuse
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - SuspendAnalysis elides entry check on pure DAGs ending in CPUID or Serialize") {
  auto AnalyzeTerminator = [](bool UseCPUID, bool AddLoop) {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x20000, 0, 0, 0, 0);
    auto B0 = Emit.CreateCodeNode(true, 0);
    B0.first->ID = 0;
    auto B1 = Emit.CreateCodeNode(false, 0x10);
    B1.first->ID = 1;
    auto B2 = Emit.CreateCodeNode(false, 0x20);
    B2.first->ID = 2;
    Emit.LinkCodeBlocks(B0, B1);
    Emit.LinkCodeBlocks(B1, B2);
    Header.first->Blocks = Emit.WrapNode(B0);

    Emit.SetCurrentCodeBlock(B0);
    Ref Reg = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Emit._CondJump(Reg, Emit._InlineConstant(0), B1, B2, CondClass::NEQ, OpSize::i64Bit);

    // Hot path: indirect RET (makes this a leaf-RET DAG unless the cold path or a cycle disqualifies it).
    Emit.SetCurrentCodeBlock(B1);
    if (AddLoop) {
      Ref Cond = Emit._LoadRegister(1, RegClass::GPR, OpSize::i64Bit);
      Emit._CondJump(Cond, Emit._InlineConstant(0), B0, B2, CondClass::NEQ, OpSize::i64Bit);
    } else {
      Ref RetTarget = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._ExitFunction(OpSize::i64Bit, RetTarget, BranchHint::Return, Emit.Invalid(), Emit.Invalid());
    }

    // Cold path: terminates cleanly in OP_CPUID or BranchHint::Serialize.
    Emit.SetCurrentCodeBlock(B2);
    if (UseCPUID) {
      Emit._CPUID(2);
    } else {
      Emit._ExitFunction(OpSize::i64Bit, Emit._InlineConstant(0x20030), BranchHint::Serialize, Emit.Invalid(), Emit.Invalid());
    }

    const auto View = Emit.ViewIR();
    fextl::vector<uint32_t> Order;
    MultiblockSuspendAnalysis Result;
    AnalyzeMultiblockSuspend(
      &View, 0x20000, /*SingleInst=*/false, /*CheckTF=*/false, /*BlockDebugging=*/false, [](uint64_t) { return false; }, Order, Result);
    return Result;
  };

  CHECK(AnalyzeTerminator(/*UseCPUID=*/true, /*AddLoop=*/false).IsPureLeafRetDAG);
  CHECK(AnalyzeTerminator(/*UseCPUID=*/false, /*AddLoop=*/false).IsPureLeafRetDAG);
  CHECK_FALSE(AnalyzeTerminator(/*UseCPUID=*/true, /*AddLoop=*/true).IsPureLeafRetDAG);
  CHECK_FALSE(AnalyzeTerminator(/*UseCPUID=*/false, /*AddLoop=*/true).IsPureLeafRetDAG);
}

TEST_CASE("BranchRepLayoutOpt - Commutative F80ADD/F80MUL and PreservesFallbackVTMP1Op produce bit-exact results with fewer moves") {
  OptEnv Env({.Is64Bit = false, .X87ReducedPrecision = false});

  // 32-bit x87 sequence exercising:
  //   - commutative F80MUL & F80ADD with Src2 in VTMP1 (fld st0; fmulp; faddp)
  //   - intervening fldz (OP_LOADNAMEDVECTORCONSTANT) preserving VTMP1 across F80MUL -> F80ADD
  //   - intervening fxch (OP_CONSTANT C1=0) preserving VTMP1 across F80SUB -> F80CVT
  // Inputs at [eax+0], [eax+4], [eax+8]; output written to [eax+12].
  //   fld dword [eax]      (D9 00)          -> st0 = a
  //   fld st0              (D9 C0)          -> st0 = a, st1 = a
  //   fmulp                (DE C9)          -> st0 = a*a
  //   fldz                 (D9 EE)          -> st0 = 0, st1 = a*a (OP_LOADNAMEDVECTORCONSTANT!)
  //   faddp                (DE C1)          -> st0 = a*a + 0
  //   fld dword [eax + 4]  (D9 40 04)       -> st0 = b, st1 = a*a
  //   fld st0              (D9 C0)          -> st0 = b, st1 = b, st2 = a*a
  //   fmulp                (DE C9)          -> st0 = b*b, st1 = a*a
  //   faddp                (DE C1)          -> st0 = a*a + b*b (commutative Src2 in VTMP1!)
  //   fld dword [eax + 8]  (D9 40 08)       -> st0 = c, st1 = a*a + b*b
  //   fsubp                (DE E9)          -> st0 = (a*a + b*b) - c
  //   fxch st0             (D9 C8)          -> OP_CONSTANT C1=0 between F80SUB and F80CVT!
  //   fstp dword [eax+12]  (D9 58 0C)       -> store float result
  //   ret                  (C3)
  const std::vector<uint8_t> Code {
    0xD9, 0x00, 0xD9, 0xC0, 0xDE, 0xC9, 0xD9, 0xEE, 0xDE, 0xC1, 0xD9, 0x40, 0x04, 0xD9, 0xC0,
    0xDE, 0xC9, 0xDE, 0xC1, 0xD9, 0x40, 0x08, 0xDE, 0xE9, 0xD9, 0xC8, 0xD9, 0x58, 0x0C, 0xC3,
  };

  const auto Lines = Env.CompileDisasmBytes(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
  // Only the non-commutative fsubp (st1 - st0 where st0 is in v0) needs to move st1 into v0;
  // all commutative faddp/fmulp, fldz, and fxch steps reuse v0 directly with zero extra reloads.
  CHECK(CountContaining(Lines, "mov v0.16b,") <= 1);
#else
  (void)Lines;
#endif

#ifdef VIXL_SIMULATOR
  const float QNaN = std::numeric_limits<float>::quiet_NaN();
  const float Inf = std::numeric_limits<float>::infinity();
  struct Case {
    float A, B, C;
  };
  const std::array<Case, 6> Cases {{
    {3.0f, 4.0f, 5.0f},
    {-1.5f, 2.25f, -0.75f},
    {-0.0f, +0.0f, 0.0f},
    {1.0e-18f, 2.0e-18f, 0.0f},
    {Inf, 1.0f, 2.0f},
    {QNaN, 2.0f, 3.0f},
  }};

  auto* Data = reinterpret_cast<float*>(Env.TablePtr(0));
  for (const auto& C : Cases) {
    Data[0] = C.A;
    Data[1] = C.B;
    Data[2] = C.C;
    Data[3] = 0.0f;
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = Env.TableAddr(0);
    Env.Run(0);
    const double Expected = (static_cast<double>(C.A) * C.A + 0.0) + (static_cast<double>(C.B) * C.B) - static_cast<double>(C.C);
    const float ExpectedF = static_cast<float>(Expected);
    if (std::isnan(ExpectedF)) {
      CHECK(std::isnan(Data[3]));
    } else {
      CHECK(std::bit_cast<uint32_t>(Data[3]) == std::bit_cast<uint32_t>(ExpectedF));
    }
  }
#endif
}

// ============================================================================
// 6. R5: Generalized 2-bit SwitchJump (Xor4/HalfPlane4/BitTree4, 3-case [A,B,A])
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - R5 PlanSwitchJumpDirect generalized 2-bit Pow2 >= 8 and 3-case [A,B,A]") {
  auto RunPlanner = [](const std::vector<uint32_t>& CaseIDs, uint32_t FallbackID = 8) {
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    Emit.ReownOrClaimBuffer();
    auto Header = Emit._IRHeader(Emit.Invalid(), 0x30000, 0, 0, 0, 0);
    fextl::vector<Ref> Blocks;
    for (uint32_t i = 0; i <= 9; ++i) {
      auto B = Emit.CreateCodeNode(i == 0, i * 0x10);
      B.first->ID = i;
      if (!Blocks.empty()) {
        Emit.LinkCodeBlocks(Blocks.back(), B);
      }
      Blocks.push_back(B);
    }
    Header.first->Blocks = Emit.WrapNode(Blocks[0]);
    Emit.SetCurrentCodeBlock(Blocks[0]);
    fextl::vector<OrderedNodeWrapper> Targets;
    for (const auto ID : CaseIDs) {
      Targets.push_back(Emit.WrapNode(Blocks[ID]));
    }
    Ref Index = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    const auto Offset = Emit.AllocateSwitchJumpTable(Targets);
    auto Sw = Emit._SwitchJump(OpSize::i64Bit, Index, Blocks[FallbackID], Offset, Targets.size());
    for (uint32_t i = 1; i <= 8; ++i) {
      Emit.SetCurrentCodeBlock(Blocks[i]);
      Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
      Emit._Jump(Blocks[9]);
    }
    Emit.SetCurrentCodeBlock(Blocks[9]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit), BranchHint::Return, Emit.Invalid(), Emit.Invalid());

    const auto View = Emit.ViewIR();
    const auto Plan = PlanSwitchJumpDirect(View, Sw.first);
    BlockLayoutState Layout;
    ComputeBlockLayoutOrder(View, Layout);
    const uint32_t SecondBlockID = Layout.OrderedBlocks[1].BlockOp->ID;
    uint32_t FallthroughID = UINT32_MAX;
    if (!Plan.FallthroughTarget.IsInvalid()) {
      FallthroughID = View.GetOp<IROp_CodeBlock>(Plan.FallthroughTarget)->ID;
    }
    return std::tuple {Plan, SecondBlockID, FallthroughID};
  };

  // 8-entry diagonal on non-adjacent bits (0, 2): bit0 ^ bit2 -> Xor4 (cost 4)
  {
    const auto [P, S, F] = RunPlanner({1, 2, 1, 2, 2, 1, 2, 1});
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::Xor4);
    CHECK(P.Shift == 3);
    CHECK(P.Bit0 == 0);
    CHECK(P.Bit1 == 2);
    CHECK(P.Cost == 4);
    CHECK(F == 1);
    CHECK(S == 1);
  }

  // 8-entry HalfPlane4 on non-adjacent bits (0, 2): bit2==0 -> 1, bit2==1 && bit0==0 -> 2, else -> 3
  {
    const auto [P, S, F] = RunPlanner({1, 1, 1, 1, 2, 3, 2, 3});
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::HalfPlane4);
    CHECK(P.Shift == 3);
    CHECK(P.Cost == 4);
    CHECK(F == 3);
    CHECK(S == 3);
  }

  // 8-entry BitTree4 on non-adjacent bits (0, 2): 4 distinct targets, cost 6
  {
    const auto [P, S, F] = RunPlanner({1, 2, 1, 2, 3, 4, 3, 4});
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::BitTree4);
    CHECK(P.Shift == 3);
    CHECK(P.Bit0 == 0);
    CHECK(P.Bit1 == 2);
    CHECK(P.Cost == 6);
    CHECK(F == 4);
    CHECK(S == 4);
  }

  // 16-entry BitTree4 on bits (1, 3): 4 distinct targets, cost 6 (vs 21-insn trampoline table!)
  {
    std::vector<uint32_t> Cases(16);
    for (uint32_t i = 0; i < 16; ++i) {
      const uint32_t Quad = ((i >> 1) & 1U) | (((i >> 3) & 1U) << 1);
      Cases[i] = Quad + 1;
    }
    const auto [P, S, F] = RunPlanner(Cases);
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::BitTree4);
    CHECK(P.Shift == 4);
    CHECK(P.Bit0 == 1);
    CHECK(P.Bit1 == 3);
    CHECK(P.Cost == 6);
    CHECK(F == 4);
    CHECK(S == 4);
  }

  // Alternating 3-case [1, 2, 1]: HalfPlane4 (cost 4, hot fallthrough 2)
  {
    const auto [P, S, F] = RunPlanner({1, 2, 1});
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::HalfPlane4);
    CHECK(P.Shift == 2);
    CHECK(P.Cost == 4);
    CHECK(F == 2);
    CHECK(S == 2);
  }

  // 3-distinct [1, 2, 3] remains on DirectGroups
  {
    const auto [P, S, F] = RunPlanner({1, 2, 3});
    CHECK(P.PlanKind == SwitchJumpDirectPlan::Kind::DirectGroups);
    CHECK(F == 8);
  }
}

TEST_CASE("BranchRepLayoutOpt - R5 End-to-end generalized 2-bit SwitchJump (8/16-entry Xor4/HalfPlane4/BitTree4 and 3-case [A,B,A])") {
  auto TestTableN = [](const std::vector<uint32_t>& CaseVals, uint32_t DefaultVal, std::string_view ExpectedDisasmToken) {
    OptEnv Env;
    const size_t N = CaseVals.size();
    REQUIRE((N == 3 || N == 8 || N == 16));

    std::vector<uint32_t> UniqueVals;
    for (uint32_t V : CaseVals) {
      if (std::find(UniqueVals.begin(), UniqueVals.end(), V) == UniqueVals.end()) {
        UniqueVals.push_back(V);
      }
    }
    constexpr size_t CaseBaseOff = 0x100;
    constexpr size_t CaseStride = 0x20;
    constexpr size_t DefaultOff = 0x300;

    for (size_t i = 0; i < UniqueVals.size(); ++i) {
      std::vector<uint8_t> Block {0xB8};
      EmitU32(Block, UniqueVals[i]);
      Block.push_back(0xC3);
      Env.WriteCode(CaseBaseOff + i * CaseStride, Block);
    }
    {
      std::vector<uint8_t> Def {0xB8};
      EmitU32(Def, DefaultVal);
      Def.push_back(0xC3);
      Env.WriteCode(DefaultOff, Def);
    }

    for (size_t i = 0; i < N; ++i) {
      const auto It = std::find(UniqueVals.begin(), UniqueVals.end(), CaseVals[i]);
      const size_t UniqueIdx = static_cast<size_t>(It - UniqueVals.begin());
      const uint64_t TargetAddr = Env.CodeAddr(CaseBaseOff + UniqueIdx * CaseStride);
      std::memcpy(Env.TablePtr(i * 8), &TargetAddr, 8);
    }

    // cmp rdi, N-1; ja DefaultOff; lea rdx, [rip + TableOff]; jmp qword ptr [rdx + rdi*8]
    std::vector<uint8_t> Entry {0x48, 0x83, 0xFF, static_cast<uint8_t>(N - 1), 0x0F, 0x87};
    const size_t JaDisp = Entry.size();
    EmitI32(Entry, 0);
    const size_t AfterJa = Entry.size();
    Entry.insert(Entry.end(), {0x48, 0x8D, 0x15});
    const size_t LeaDisp = Entry.size();
    EmitI32(Entry, 0);
    const size_t AfterLea = Entry.size();
    Entry.insert(Entry.end(), {0xFF, 0x24, 0xFA});

    Env.WriteCode(0, Entry);
    EmitRel32At(Env.Mem, JaDisp, AfterJa, DefaultOff);
    const int32_t LeaDelta32 = static_cast<int32_t>(static_cast<int64_t>(Env.TableAddr(0)) - static_cast<int64_t>(Env.CodeAddr(AfterLea)));
    std::memcpy(Env.Mem + LeaDisp, &LeaDelta32, 4);

    const auto Lines = Env.CompileDisasm(0);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(Lines, "br x0") == 0);
    if (!ExpectedDisasmToken.empty()) {
      CHECK(CountContaining(Lines, ExpectedDisasmToken) >= 1);
    }
#else
    (void)Lines;
    (void)ExpectedDisasmToken;
#endif

#ifdef VIXL_SIMULATOR
    auto RunIdx = [&](uint64_t Idx) {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = Idx;
      Env.Run(0);
      return Frame->State.gregs[FEXCore::X86State::REG_RAX];
    };
    for (size_t i = 0; i < N; ++i) {
      CHECK(RunIdx(i) == CaseVals[i]);
    }
    CHECK(RunIdx(N) == DefaultVal);
    CHECK(RunIdx(N + 1) == DefaultVal);
    CHECK(RunIdx(N + 33) == DefaultVal);
    CHECK(RunIdx(0xFFFF'FFFF'FFFF'FFFFULL) == DefaultVal);
    CHECK(RunIdx(0x1'0000'0000ULL) == DefaultVal);
#endif
  };

  // 8-entry generalized Xor4 on bits (0, 2)
  TestTableN({0x111, 0x222, 0x111, 0x222, 0x222, 0x111, 0x222, 0x111}, 0x999, "eor x0,");
  // 8-entry generalized HalfPlane4 on bits (0, 2)
  TestTableN({0x111, 0x111, 0x111, 0x111, 0x222, 0x333, 0x222, 0x333}, 0x999, "#2,");
  // 8-entry BitTree4 on bits (0, 2)
  TestTableN({0x101, 0x202, 0x101, 0x202, 0x303, 0x404, 0x303, 0x404}, 0x999, "tbnz w");
  // 16-entry BitTree4 on bits (1, 3)
  TestTableN({0x10, 0x10, 0x20, 0x20, 0x10, 0x10, 0x20, 0x20, 0x30, 0x30, 0x40, 0x40, 0x30, 0x30, 0x40, 0x40}, 0x999, "#3,");
  // 3-case alternating [A, B, A] -> HalfPlane4
  TestTableN({0xAA, 0xBB, 0xAA}, 0x999, "tbz w");
}

// ============================================================================
// 7. R5: RepScanOps branchless hit extract, pure-GPR SWAR Try8, & 32B FPR tier
// ============================================================================

TEST_CASE("BranchRepLayoutOpt - R5 RepScanOps branchless Found64, pure-GPR SWAR Try8, and FPR-pressure 32B/64B tiers") {
  OptEnv Env;

  SECTION("Branchless Found64 emits csel/cset and pure-GPR SWAR Try8 avoids NEON D-reg cmeq") {
    // cld; repne scasb; ret
    const auto ScasbLines = Env.CompileDisasmBytes({0xFC, 0xF2, 0xAE, 0xC3});
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(ScasbLines, "csel x0,") >= 2);
    CHECK(CountContaining(ScasbLines, "cset x") >= 2);
    CHECK(CountContaining(ScasbLines, "bic x1, x1, x0") >= 1);
    CHECK(CountContaining(ScasbLines, "cmeq v1.8b") == 0);
    CHECK(CountContaining(ScasbLines, "cmeq v0.8b") == 0);
#else
    (void)ScasbLines;
#endif

    // cld; repne cmpsw; ret
    const auto CmpswLines = Env.CompileDisasmBytes({0xFC, 0xF2, 0x66, 0xA7, 0xC3});
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(CmpswLines, "csel x0,") >= 2);
    CHECK(CountContaining(CmpswLines, "bic x1, x1, x0") >= 1);
    CHECK(CountContaining(CmpswLines, "cmeq v1.4h") == 0);
    CHECK(CountContaining(CmpswLines, "cmeq v0.4h") == 0);
#else
    (void)CmpswLines;
#endif
  }

#ifdef VIXL_SIMULATOR
  SECTION("Pure-GPR SWAR Try8 byte and word edge values (borrow/sign/high-bit corners)") {
    // Test SCASB (REPNE & REPE) with tricky corner byte patterns across positions 0..7 + no-match.
    const std::array<uint8_t, 9> EdgeBytes {0x00, 0x01, 0x02, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF};
    std::array<uint8_t, 16> Buf {};
    for (const bool REPE : {false, true}) {
      Env.CompileDisasmBytes({0xFC, static_cast<uint8_t>(REPE ? 0xF3 : 0xF2), 0xAE, 0x9C, 0x5A, 0xC3});
      for (const uint8_t Needle : EdgeBytes) {
        for (const uint8_t Other : {uint8_t {0x00}, uint8_t {0x01}, uint8_t {0x7F}, uint8_t {0x80}, uint8_t {0xFF}}) {
          if (Needle == Other) {
            continue;
          }
          const uint8_t Fill = REPE ? Needle : Other;
          const uint8_t Stop = REPE ? Other : Needle;
          for (size_t Pos = 0; Pos <= 8; ++Pos) {
            Buf.fill(Fill);
            if (Pos < 8) {
              Buf[Pos] = Stop;
            }
            auto* Frame = Env.Thread->CurrentFrame;
            Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xCAFE'BABE'1234'0000ULL | Needle;
            Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf.data());
            Frame->State.gregs[FEXCore::X86State::REG_RCX] = 8;
            Env.Run(0);
            const size_t Consumed = Pos < 8 ? (Pos + 1) : 8;
            const bool ExpZF = ((Pos < 8 ? Stop : Fill) == Needle);
            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(Buf.data() + Consumed));
            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 8 - Consumed);
            CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 6) & 1ULL) == (ExpZF ? 1ULL : 0ULL));
          }
        }
      }
    }

    // Test SCASW & CMPSW (REPNE & REPE) with tricky 16-bit borrow/high-bit values (0x0001, 0x0100, 0x7FFF, 0x8000, 0xFFFF).
    const std::array<uint16_t, 8> EdgeWords {0x0000, 0x0001, 0x0080, 0x0100, 0x7FFF, 0x8000, 0x8001, 0xFFFF};
    std::array<uint16_t, 8> WBufA {};
    std::array<uint16_t, 8> WBufB {};
    for (const bool REPE : {false, true}) {
      Env.CompileDisasmBytes({0xFC, static_cast<uint8_t>(REPE ? 0xF3 : 0xF2), 0x66, 0xAF, 0x9C, 0x5A, 0xC3});
      for (const uint16_t Needle : EdgeWords) {
        const uint16_t Other = static_cast<uint16_t>(Needle ^ 0x0101U);
        const uint16_t Fill = REPE ? Needle : Other;
        const uint16_t Stop = REPE ? Other : Needle;
        for (size_t Pos = 0; Pos <= 4; ++Pos) {
          WBufA.fill(Fill);
          if (Pos < 4) {
            WBufA[Pos] = Stop;
          }
          auto* Frame = Env.Thread->CurrentFrame;
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'0000'0000'0000ULL | Needle;
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(WBufA.data());
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = 4;
          Env.Run(0);
          const size_t Consumed = Pos < 4 ? (Pos + 1) : 4;
          const bool ExpZF = ((Pos < 4 ? Stop : Fill) == Needle);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(WBufA.data() + Consumed));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 4 - Consumed);
          CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 6) & 1ULL) == (ExpZF ? 1ULL : 0ULL));
        }
      }

      // CMPSW across 4-word (8B) and 7-word (14B) buffers
      Env.CompileDisasmBytes({0xFC, static_cast<uint8_t>(REPE ? 0xF3 : 0xF2), 0x66, 0xA7, 0x9C, 0x5A, 0xC3});
      for (const size_t Len : {size_t {4}, size_t {7}}) {
        for (size_t Pos = 0; Pos <= Len; ++Pos) {
          for (size_t i = 0; i < Len; ++i) {
            WBufA[i] = EdgeWords[i % EdgeWords.size()];
            WBufB[i] = REPE ? WBufA[i] : static_cast<uint16_t>(WBufA[i] ^ 0x0080U);
          }
          if (Pos < Len) {
            WBufB[Pos] = REPE ? static_cast<uint16_t>(WBufA[Pos] ^ 0x8000U) : WBufA[Pos];
          }
          auto* Frame = Env.Thread->CurrentFrame;
          Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(WBufA.data());
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(WBufB.data());
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = Len;
          Env.Run(0);
          const size_t Consumed = Pos < Len ? (Pos + 1) : Len;
          const bool ExpZF = (WBufA[Consumed - 1] == WBufB[Consumed - 1]);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == reinterpret_cast<uint64_t>(WBufA.data() + Consumed));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(WBufB.data() + Consumed));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Len - Consumed);
          CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 6) & 1ULL) == (ExpZF ? 1ULL : 0ULL));
        }
      }
    }
  }

  SECTION("Branchless 64B/32B hit positions 0..111 across widths and live-FPR pressure tiers") {
    // Exercise every byte position 0..111 for repne/repe scasb & cmpsb and every word position 0..55 for repe scasw/cmpsw.
    std::array<uint8_t, 128> BufA {};
    std::array<uint8_t, 128> BufB {};
    for (const bool REPE : {false, true}) {
      Env.CompileDisasmBytes({0xFC, static_cast<uint8_t>(REPE ? 0xF3 : 0xF2), 0xA6, 0x9C, 0x5A, 0xC3});
      for (const size_t Len : {size_t {64}, size_t {96}, size_t {112}}) {
        for (size_t Pos = 0; Pos <= Len; ++Pos) {
          BufA.fill(0x33);
          BufB.fill(REPE ? 0x33 : 0x44);
          if (Pos < Len) {
            BufB[Pos] = REPE ? 0x77 : 0x33;
          }
          auto* Frame = Env.Thread->CurrentFrame;
          Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(BufA.data());
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(BufB.data());
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = Len;
          Env.Run(0);
          const size_t Consumed = Pos < Len ? (Pos + 1) : Len;
          const bool ExpZF = (BufA[Consumed - 1] == BufB[Consumed - 1]);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == reinterpret_cast<uint64_t>(BufA.data() + Consumed));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(BufB.data() + Consumed));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Len - Consumed);
          CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RDX] >> 6) & 1ULL) == (ExpZF ? 1ULL : 0ULL));
        }
      }
    }

    // Heavy live XMM pressure (11 live dynamic XMM values across rep cmpsb): triggers the 32BNoReload tier
    // (2..3 free dynamic FPRs instead of dropping to 16B/iter) while preserving all live XMM values!
    // Load xmm0..xmm10 from [r8 + i*16], run cld; repe cmpsb, then accumulate all 11 into xmm0 and store to [r9].
    std::vector<uint8_t> PressureCode;
    for (uint8_t r = 0; r < 11; ++r) {
      // movdqu xmm{r}, [r8 + disp32]
      PressureCode.push_back(0xF3);
      PressureCode.push_back(r >= 8 ? 0x45 : 0x41);
      PressureCode.push_back(0x0F);
      PressureCode.push_back(0x6F);
      PressureCode.push_back(static_cast<uint8_t>(0x80 | ((r & 7) << 3)));
      EmitU32(PressureCode, static_cast<uint32_t>(r) * 16U);
    }
    // cld; repe cmpsb; pushfq; pop rdx
    PressureCode.insert(PressureCode.end(), {0xFC, 0xF3, 0xA6, 0x9C, 0x5A});
    for (uint8_t r = 1; r < 11; ++r) {
      // paddd xmm0, xmm{r}
      PressureCode.push_back(0x66);
      if (r >= 8) {
        PressureCode.push_back(0x41);
      }
      PressureCode.push_back(0x0F);
      PressureCode.push_back(0xFE);
      PressureCode.push_back(static_cast<uint8_t>(0xC0 | (r & 7)));
    }
    // movdqu [r9], xmm0; ret
    PressureCode.insert(PressureCode.end(), {0xF3, 0x41, 0x0F, 0x7F, 0x01, 0xC3});

    const auto PressureLines = Env.CompileDisasmBytes(PressureCode);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    // Must still use paired ldp loads (32B or 64B tier) instead of falling back to 16B/iter!
    CHECK(CountContaining(PressureLines, "ldp q0, q1, [x") >= 1);
#else
    (void)PressureLines;
#endif

    alignas(16) std::array<uint32_t, 44> XmmIn {};
    for (size_t i = 0; i < 44; ++i) {
      XmmIn[i] = static_cast<uint32_t>((i + 1) * 7);
    }
    alignas(16) std::array<uint32_t, 4> XmmOut {};
    for (const size_t HitPos : {size_t {0}, size_t {15}, size_t {16}, size_t {31}, size_t {47}, size_t {63}, size_t {80}}) {
      BufA.fill(0x55);
      BufB.fill(0x55);
      if (HitPos < 80) {
        BufB[HitPos] = 0xAA;
      }
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_R8] = reinterpret_cast<uint64_t>(XmmIn.data());
      Frame->State.gregs[FEXCore::X86State::REG_R9] = reinterpret_cast<uint64_t>(XmmOut.data());
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(BufA.data());
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(BufB.data());
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 80;
      Env.Run(0);
      const size_t Consumed = HitPos < 80 ? (HitPos + 1) : 80;
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 80 - Consumed);
      for (size_t Lane = 0; Lane < 4; ++Lane) {
        uint32_t Expected = 0;
        for (size_t r = 0; r < 11; ++r) {
          Expected += XmmIn[r * 4 + Lane];
        }
        CHECK(XmmOut[Lane] == Expected);
      }
    }
  }
#endif
}
