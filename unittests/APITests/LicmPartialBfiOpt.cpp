// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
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
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <optional>
#include <set>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
using namespace FEXCore::IR;

constexpr uint32_t TestGPRFixed = 18;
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
  std::vector<IROps> Ops;

  uint32_t CountOp(IROps Op) const {
    uint32_t N = 0;
    for (IROps O : Ops) {
      if (O == Op) {
        ++N;
      }
    }
    return N;
  }
};

struct RARunResult {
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

RARunResult CollectRAStats(const IRListView& View) {
  RARunResult R {};
  R.BlockCount = View.GetHeader()->BlockCount;
  R.SpillSlots = View.GetHeader()->SpillSlots;
  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    BlockStats BS {};
    BS.ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
      BS.Ops.push_back(IROp->Op);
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

template<typename BuildFn>
RARunResult RunLICMAndValidate(BuildFn&& Build, uint32_t NumGPR = 10, uint32_t NumFPR = 14, uint32_t PairRegs = 4,
                               const LoopInvariantReadOnlyQuery* ROQuery = nullptr) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter IREmit(Alloc, false);
  Build(IREmit);

  auto RAPassOwner = CreateRegisterAllocationPass(nullptr, false, /*EnableLICM=*/true);
  auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassOwner.get());
  ConfigureRA(RAPass, NumGPR, NumFPR, PairRegs);
  RAPass->SetReadOnlyMemoryQuery(ROQuery);
  RAPass->Run(&IREmit);
  RAPass->SetReadOnlyMemoryQuery(nullptr);

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  auto Validator = Validation::CreateIRValidation();
  Validator->Run(&IREmit);
#endif

  auto View = IREmit.ViewIR();
  CHECK(View.GetHeader()->PostRA);
  return CollectRAStats(View);
}

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Val, OpSize Size = OpSize::i64Bit) {
  Ref St = IREmit._StoreRegister(Val, Size);
  St->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

void StoreFPR(IREmitter& IREmit, uint8_t Reg, Ref Val, OpSize Size = OpSize::i128Bit) {
  Ref St = IREmit._StoreRegister(Val, Size);
  St->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, OpSize::i64Bit);
}

void EmitExit(IREmitter& IREmit) {
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());
}

struct BfiPassResult {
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

template<typename BuildFn>
BfiPassResult RunBfiPass(BuildFn&& Build) {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter IREmit(Alloc, false);
  Build(IREmit);
  CreatePartialRegisterBfiEliminationPass()->Run(&IREmit);

  BfiPassResult Res {};
  auto View = IREmit.ViewIR();
  for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
    BlockStats BS {};
    BS.ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
      BS.Ops.push_back(IROp->Op);
    }
    Res.Blocks.push_back(std::move(BS));
  }
  return Res;
}

// ============================================================================
// End-to-end x86-64 JIT + Disassembly + Differential Execution Harness
// ============================================================================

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

struct GuestSnapshot {
  std::array<uint64_t, 16> GPRs {};
};

struct GuestInputs {
  std::array<uint64_t, 16> GPRs {};
  std::array<uint8_t, 256> SrcBytes {};
  std::array<uint64_t, 256> Lut64 {};
};

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize {};
  size_t TotalMemSize {};

  JITEnv(bool CaptureDisasm, bool DisableOpt = false, bool DisableSVEBitPerm = false) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    TotalMemSize = PageSize * 4;
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    // The quick tier skips PartialRegisterBfiElimination. Exercise the optimizing tier from the first execution.
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");
    if (CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, CaptureDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    if (DisableSVEBitPerm) {
      // The dispatcher forwards constant BMI2 masks only on the non-SVE path.
      HostFeatures.SupportsSVEBitPerm = false;
    }
    // Force the codegen profile only for disassembly. Execution uses the actual host or simulator features.
    if (CaptureDisasm) {
      HostFeatures.SupportsFlagM = true;
      HostFeatures.SupportsFlagM2 = true;
      HostFeatures.SupportsCRC = true;
      HostFeatures.SupportsHardwareTSO = true;
    }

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

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 3);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    if (CaptureDisasm) {
      Capture.emplace();
    }
  }

  ~JITEnv() {
    Capture.reset();
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
    if (Thread) {
      if (OwnedCallRetStack && Thread->CallRetStackBase == OwnedCallRetStack) {
        Thread->CallRetStackBase = nullptr;
      }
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

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }
  uint8_t* StackBuf() const {
    return Mem + PageSize;
  }
  uint8_t* StackTop() const {
    return StackBuf() + PageSize / 2;
  }
  uint64_t StopRIP() const {
    return reinterpret_cast<uint64_t>(StackBuf() + PageSize - 16);
  }
  uint8_t* SrcPage() const {
    return Mem + PageSize * 2;
  }
  uint8_t* LutPage() const {
    return Mem + PageSize * 3;
  }

  void InvalidateCodeRange() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), 2048);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), 2048);
  }

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    if (Capture) {
      Capture->Compile(*CTX, Thread, CodeRIP());
      REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, CodeRIP(), 0);
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
    return {};
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  GuestSnapshot RunLoaded(const GuestInputs& In, bool BindSrcRsi = false, bool BindLutRdi = false) {
    auto* Frame = Thread->CurrentFrame;
    std::memcpy(SrcPage(), In.SrcBytes.data(), In.SrcBytes.size());
    std::memcpy(LutPage(), In.Lut64.data(), In.Lut64.size() * sizeof(uint64_t));
    for (size_t i = 0; i < 16; ++i) {
      Frame->State.gregs[i] = In.GPRs[i];
    }
    if (BindSrcRsi) {
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(SrcPage());
    }
    if (BindLutRdi) {
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(LutPage());
    }
    for (size_t f = 0; f < 32; ++f) {
      Frame->State.flags[f] = 0;
    }

    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    SP[0] = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);

    GuestSnapshot Out {};
    for (size_t i = 0; i < 16; ++i) {
      Out.GPRs[i] = Frame->State.gregs[i];
    }
    return Out;
  }
};

void VerifyDifferential(const fextl::vector<uint8_t>& Code, const fextl::vector<GuestInputs>& Inputs, bool BindSrcRsi = false,
                        bool BindLutRdi = false, bool RequiresCRC = false, bool DisableSVEBitPerm = false) {
  JITEnv OptEnv(false, /*DisableOpt=*/false, DisableSVEBitPerm);
  if (RequiresCRC && !OptEnv.Impl()->HostFeatures.SupportsCRC) {
    WARN("Skipping CRC32 execution on a host without CRC support");
    return;
  }
  JITEnv BaseEnv(false, /*DisableOpt=*/true, DisableSVEBitPerm);
  OptEnv.LoadCode(Code);
  BaseEnv.LoadCode(Code);

  for (size_t CaseIdx = 0; CaseIdx < Inputs.size(); ++CaseIdx) {
    const auto Opt = OptEnv.RunLoaded(Inputs[CaseIdx], BindSrcRsi, BindLutRdi);
    const auto Base = BaseEnv.RunLoaded(Inputs[CaseIdx], BindSrcRsi, BindLutRdi);
    for (size_t r = 0; r < 16; ++r) {
      if (r == FEXCore::X86State::REG_RSP) {
        continue;
      }
      if (BindSrcRsi && r == FEXCore::X86State::REG_RSI) {
        continue;
      }
      if (BindLutRdi && r == FEXCore::X86State::REG_RDI) {
        continue;
      }
      INFO("Case " << CaseIdx << " GPR " << r << " opt=0x" << std::hex << Opt.GPRs[r] << " base=0x" << Base.GPRs[r]);
      REQUIRE(Opt.GPRs[r] == Base.GPRs[r]);
    }
  }
}

#ifdef VIXL_DISASSEMBLER
struct BackedgeLoop {
  size_t StartIdx {};
  size_t BranchIdx {};
};

fextl::vector<BackedgeLoop> FindBackwardLoops(const fextl::vector<fextl::string>& Lines) {
  fextl::vector<BackedgeLoop> Loops;
  for (size_t i = 0; i < Lines.size(); ++i) {
    const std::string_view Line = Lines[i];
    const size_t Pos = Line.find("#-0x");
    if (Pos == std::string_view::npos) {
      continue;
    }
    if (Line.find("b.") == std::string_view::npos && Line.find("cbz") == std::string_view::npos &&
        Line.find("cbnz") == std::string_view::npos && Line.find("b ") == std::string_view::npos) {
      continue;
    }
    size_t HexStart = Pos + 4;
    size_t HexEnd = HexStart;
    while (HexEnd < Line.size() && ((Line[HexEnd] >= '0' && Line[HexEnd] <= '9') || (Line[HexEnd] >= 'a' && Line[HexEnd] <= 'f') ||
                                    (Line[HexEnd] >= 'A' && Line[HexEnd] <= 'F'))) {
      ++HexEnd;
    }
    uint64_t ByteDist = 0;
    auto Res = std::from_chars(Line.data() + HexStart, Line.data() + HexEnd, ByteDist, 16);
    if (Res.ec != std::errc {} || ByteDist == 0 || (ByteDist & 3ULL) != 0) {
      continue;
    }
    const size_t InsnDist = static_cast<size_t>(ByteDist / 4);
    if (InsnDist > i) {
      continue;
    }
    Loops.push_back({i - InsnDist, i});
  }
  return Loops;
}

size_t CountMnemonicInRange(const fextl::vector<fextl::string>& Lines, size_t Start, size_t EndInclusive, std::string_view Mnemonic) {
  size_t Count = 0;
  for (size_t i = Start; i <= EndInclusive && i < Lines.size(); ++i) {
    const auto& Line = Lines[i];
    size_t Pos = Line.find(Mnemonic);
    while (Pos != fextl::string::npos) {
      const bool StartOK = (Pos == 0) || Line[Pos - 1] == ' ' || Line[Pos - 1] == '\t';
      const size_t End = Pos + Mnemonic.size();
      const bool EndOK = (End == Line.size()) || Line[End] == ' ' || Line[End] == '\t';
      if (StartOK && EndOK) {
        ++Count;
        break;
      }
      Pos = Line.find(Mnemonic, Pos + 1);
    }
  }
  return Count;
}
#endif

struct SimpleLoopBlocks {
  OrderedNode* Pre {};
  OrderedNode* Loop {};
  OrderedNode* Exit {};
};

SimpleLoopBlocks CreateSimpleLoop(IREmitter& IREmit, bool LoopEntryPoint = false) {
  IREmit.ReownOrClaimBuffer();
  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 3, 0, 0);
  OrderedNode* Pre = IREmit.CreateCodeNode(true, 0);
  OrderedNode* Loop = IREmit.CreateCodeNode(LoopEntryPoint, 16);
  OrderedNode* Exit = IREmit.CreateCodeNode(false, 64);
  Header.first->Blocks = IREmit.WrapNode(Pre);
  IREmit.LinkCodeBlocks(Pre, Loop);
  IREmit.LinkCodeBlocks(Loop, Exit);
  return {Pre, Loop, Exit};
}

} // namespace

// ============================================================================
// Part A: LoopInvariantHoist IR-level unit tests
// ============================================================================

TEST_CASE("LICM - NAMED_VECTOR_ZERO tree and multi-use VectorImm hoist cleanly") {
  // Multi-use VectorImm (2 defs, 2 non-store uses) + NAMED_VECTOR_ZERO inside invariant VAdd.
  const auto Res = RunLICMAndValidate([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    IREmit.SetCurrentCodeBlock(Pre);
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref V0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Zero = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
    Ref InvTree = IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, V0, Zero);

    Ref ImmA = IREmit._VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0x7);
    Ref ImmB = IREmit._VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0x7);
    Ref VAcc = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref V1 = IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, VAcc, InvTree);
    Ref V2 = IREmit._VAnd(OpSize::i128Bit, V1, ImmA);
    Ref V3 = IREmit._VXor(OpSize::i128Bit, V2, ImmB);
    StoreFPR(IREmit, 1, V3, OpSize::i128Bit);

    Ref Cnt = LoadGPR(IREmit, 0);
    Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 0, Next);
    IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(Res.SpillSlots == 0);
  REQUIRE(Res.FindBlock(0)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 1);
  REQUIRE(Res.FindBlock(0)->CountOp(OP_VECTORIMM) == 1);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_LOADNAMEDVECTORCONSTANT) == 0);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_VECTORIMM) == 0);
}

TEST_CASE("LICM - single-use VectorImm is not hoisted standalone") {
  const auto Res = RunLICMAndValidate([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    IREmit.SetCurrentCodeBlock(Pre);
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref Imm = IREmit._VectorImm(OpSize::i128Bit, OpSize::i32Bit, 0x5);
    Ref VAcc = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    StoreFPR(IREmit, 1, IREmit._VAnd(OpSize::i128Bit, VAcc, Imm), OpSize::i128Bit);

    Ref Cnt = LoadGPR(IREmit, 0);
    Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 0, Next);
    IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(Res.SpillSlots == 0);
  REQUIRE(Res.FindBlock(0)->CountOp(OP_VECTORIMM) == 0);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_VECTORIMM) == 1);
}

TEST_CASE("LICM - ReadOnly VLoadNonTemporal hoists only on RO pages and records page") {
  constexpr uint64_t ROAddr = 0x4000'1000ULL;
  constexpr uint64_t RWAddr = 0x5000'2000ULL;

  fextl::vector<uint64_t> RecordedPages;
  bool HasCrossImage = false;
  LoopInvariantReadOnlyQuery Query {};
  Query.IsRangeReadOnly = [](void*, uint64_t Addr, uint64_t Size, uint64_t, bool* SameImage) -> bool {
    if (SameImage) {
      *SameImage = true;
    }
    return Addr == (ROAddr & ~0xFFFULL) && Size == 4096;
  };
  Query.OutROCodePages = &RecordedPages;
  Query.OutHasCrossImageROPage = &HasCrossImage;

  auto BuildVLoadNTLoop = [](uint64_t Addr) {
    return [Addr](IREmitter& IREmit) {
      auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      Ref Base = IREmit._Constant(Addr);
      Ref Loaded = IREmit._VLoadNonTemporal(OpSize::i128Bit, Base, 0);
      Ref VAcc = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
      StoreFPR(IREmit, 1, IREmit._VAdd(OpSize::i128Bit, OpSize::i32Bit, VAcc, Loaded), OpSize::i128Bit);

      Ref Cnt = LoadGPR(IREmit, 0);
      Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 0, Next);
      IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    };
  };

  const auto RORes = RunLICMAndValidate(BuildVLoadNTLoop(ROAddr), 10, 14, 4, &Query);
  REQUIRE(RORes.SpillSlots == 0);
  REQUIRE(RORes.FindBlock(0)->CountOp(OP_VLOADNONTEMPORAL) == 1);
  REQUIRE(RORes.FindBlock(1)->CountOp(OP_VLOADNONTEMPORAL) == 0);
  REQUIRE(std::find(RecordedPages.begin(), RecordedPages.end(), ROAddr & ~0xFFFULL) != RecordedPages.end());

  RecordedPages.clear();
  const auto RWRes = RunLICMAndValidate(BuildVLoadNTLoop(RWAddr), 10, 14, 4, &Query);
  REQUIRE(RWRes.SpillSlots == 0);
  REQUIRE(RWRes.FindBlock(0)->CountOp(OP_VLOADNONTEMPORAL) == 0);
  REQUIRE(RWRes.FindBlock(1)->CountOp(OP_VLOADNONTEMPORAL) == 1);
  REQUIRE(RecordedPages.empty());
}

TEST_CASE("LICM - Header-to-Body SRA invariant propagation in diamond loop (positive & negative)") {
  auto BuildDiamond = [](bool ClobberR8InArmB) {
    return [ClobberR8InArmB](IREmitter& IREmit) {
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 6, 0, 0);
      auto Pre = IREmit.CreateCodeNode(true, 0);
      auto LoopHdr = IREmit.CreateCodeNode(false, 16);
      auto ArmA = IREmit.CreateCodeNode(false, 32);
      auto ArmB = IREmit.CreateCodeNode(false, 48);
      auto Latch = IREmit.CreateCodeNode(false, 64);
      auto Exit = IREmit.CreateCodeNode(false, 80);
      Header.first->Blocks = IREmit.WrapNode(Pre);
      IREmit.LinkCodeBlocks(Pre, LoopHdr);
      IREmit.LinkCodeBlocks(LoopHdr, ArmA);
      IREmit.LinkCodeBlocks(ArmA, ArmB);
      IREmit.LinkCodeBlocks(ArmB, Latch);
      IREmit.LinkCodeBlocks(Latch, Exit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit._Jump(LoopHdr);

      // Header computes invariant Add(r1, r2) into SRA r8.
      IREmit.SetCurrentCodeBlock(LoopHdr);
      Ref R1 = LoadGPR(IREmit, 1);
      Ref R2 = LoadGPR(IREmit, 2);
      Ref InvBase = IREmit._Add(OpSize::i64Bit, R1, R2);
      StoreGPR(IREmit, 8, InvBase);
      Ref Cnt = LoadGPR(IREmit, 0);
      IREmit._CondJump(IREmit._And(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1)), IREmit._InlineConstant(0), ArmA, ArmB, CondClass::EQ,
                       OpSize::i64Bit);

      // ArmA reads r8 and combines with invariant r3 -> invariant only with Header-to-Body seeding.
      IREmit.SetCurrentCodeBlock(ArmA);
      Ref R8A = LoadGPR(IREmit, 8);
      Ref R3A = LoadGPR(IREmit, 3);
      Ref InvA = IREmit._Xor(OpSize::i64Bit, R8A, R3A);
      StoreGPR(IREmit, 4, IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 4), InvA));
      IREmit._Jump(Latch);

      // ArmB optionally clobbers r8 with loop-variant Cnt.
      IREmit.SetCurrentCodeBlock(ArmB);
      if (ClobberR8InArmB) {
        StoreGPR(IREmit, 8, LoadGPR(IREmit, 0));
      }
      Ref R8B = LoadGPR(IREmit, 8);
      Ref R3B = LoadGPR(IREmit, 3);
      Ref InvB = IREmit._Xor(OpSize::i64Bit, R8B, R3B);
      StoreGPR(IREmit, 4, IREmit._Sub(OpSize::i64Bit, LoadGPR(IREmit, 4), InvB));
      IREmit._Jump(Latch);

      IREmit.SetCurrentCodeBlock(Latch);
      Ref C = LoadGPR(IREmit, 0);
      Ref Next = IREmit._Sub(OpSize::i64Bit, C, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 0, Next);
      IREmit._CondJump(Next, IREmit._InlineConstant(0), LoopHdr, Exit, CondClass::NEQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    };
  };

  const auto PosRes = RunLICMAndValidate(BuildDiamond(/*ClobberR8InArmB=*/false));
  REQUIRE(PosRes.SpillSlots == 0);
  // Both ArmA (block 2) and ArmB (block 3) Xor(r8, r3) collapse into a single hoisted Xor in Pre (block 0)!
  REQUIRE(PosRes.FindBlock(0)->CountOp(OP_XOR) == 1);
  REQUIRE(PosRes.FindBlock(2)->CountOp(OP_XOR) == 0);
  REQUIRE(PosRes.FindBlock(3)->CountOp(OP_XOR) == 0);

  const auto NegRes = RunLICMAndValidate(BuildDiamond(/*ClobberR8InArmB=*/true));
  REQUIRE(NegRes.SpillSlots == 0);
  // Because ArmB writes r8, Header-to-Body seeding must NOT fire; Xor stays inside ArmA and ArmB!
  REQUIRE(NegRes.FindBlock(0)->CountOp(OP_XOR) == 0);
  REQUIRE(NegRes.FindBlock(2)->CountOp(OP_XOR) == 1);
  REQUIRE(NegRes.FindBlock(3)->CountOp(OP_XOR) == 1);
}

TEST_CASE("LICM - Crypto, const-mask PDep/PExt, vector int ops hoist; variable-mask PDep/PExt and FPCR-dirty FP stay") {
  // Positive: CRC32, const-mask PDep/PExt, VAESEnc (Invalid key), VUQAdd all hoist.
  const auto PosRes = RunLICMAndValidate([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    IREmit.SetCurrentCodeBlock(Pre);
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref R1 = LoadGPR(IREmit, 1);
    Ref R2 = LoadGPR(IREmit, 2);
    Ref Crc = IREmit._CRC32(R1, R2, OpSize::i32Bit);
    Ref Dep = IREmit._PDep(OpSize::i64Bit, R1, IREmit._InlineConstant(0x5555555555555555ULL));
    Ref Ext = IREmit._PExt(OpSize::i64Bit, R2, IREmit._InlineConstant(0x0F0F0F0F0F0F0F0FULL));
    Ref Mix = IREmit._Xor(OpSize::i64Bit, Crc, IREmit._Add(OpSize::i64Bit, Dep, Ext));
    StoreGPR(IREmit, 3, IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 3), Mix));

    Ref V0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref V1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i128Bit);
    Ref Aes = IREmit._VAESEnc(OpSize::i128Bit, V0, IREmit.Invalid(), V1);
    Ref Sat = IREmit._VUQAdd(OpSize::i128Bit, OpSize::i8Bit, Aes, V1);
    StoreFPR(IREmit, 2, IREmit._VXor(OpSize::i128Bit, IREmit._LoadRegister(2, RegClass::FPR, OpSize::i128Bit), Sat), OpSize::i128Bit);

    Ref Cnt = LoadGPR(IREmit, 0);
    Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 0, Next);
    IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(PosRes.SpillSlots == 0);
  REQUIRE(PosRes.FindBlock(0)->CountOp(OP_CRC32) == 1);
  REQUIRE(PosRes.FindBlock(0)->CountOp(OP_PDEP) == 1);
  REQUIRE(PosRes.FindBlock(0)->CountOp(OP_PEXT) == 1);
  REQUIRE(PosRes.FindBlock(0)->CountOp(OP_VAESENC) == 1);
  REQUIRE(PosRes.FindBlock(0)->CountOp(OP_VUQADD) == 1);
  REQUIRE(PosRes.FindBlock(1)->CountOp(OP_CRC32) == 0);
  REQUIRE(PosRes.FindBlock(1)->CountOp(OP_PDEP) == 0);
  REQUIRE(PosRes.FindBlock(1)->CountOp(OP_PEXT) == 0);
  REQUIRE(PosRes.FindBlock(1)->CountOp(OP_VAESENC) == 0);
  REQUIRE(PosRes.FindBlock(1)->CountOp(OP_VUQADD) == 0);

  // Negative: variable-mask PDep/PExt (non-InlineConstant mask) MUST NOT hoist (lowers to blr).
  const auto VarMaskRes = RunLICMAndValidate([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    IREmit.SetCurrentCodeBlock(Pre);
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref R1 = LoadGPR(IREmit, 1);
    Ref R2 = LoadGPR(IREmit, 2);
    Ref Dep = IREmit._PDep(OpSize::i64Bit, R1, R2);
    Ref Ext = IREmit._PExt(OpSize::i64Bit, R1, R2);
    StoreGPR(IREmit, 3, IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 3), IREmit._Xor(OpSize::i64Bit, Dep, Ext)));

    Ref Cnt = LoadGPR(IREmit, 0);
    Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 0, Next);
    IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(VarMaskRes.FindBlock(0)->CountOp(OP_PDEP) == 0);
  REQUIRE(VarMaskRes.FindBlock(0)->CountOp(OP_PEXT) == 0);
  REQUIRE(VarMaskRes.FindBlock(1)->CountOp(OP_PDEP) == 1);
  REQUIRE(VarMaskRes.FindBlock(1)->CountOp(OP_PEXT) == 1);

  // Negative: FPCR-modified loop blocks hoisting of FP ops (VFRcpPrecision).
  const auto FpcrRes = RunLICMAndValidate([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    IREmit.SetCurrentCodeBlock(Pre);
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    IREmit._SetRoundingMode(LoadGPR(IREmit, 4), false, LoadGPR(IREmit, 5));
    Ref V0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i64Bit);
    Ref Recip = IREmit._VFRecpPrecision(OpSize::i64Bit, OpSize::i32Bit, V0);
    StoreFPR(IREmit, 1, IREmit._VAdd(OpSize::i64Bit, OpSize::i32Bit, IREmit._LoadRegister(1, RegClass::FPR, OpSize::i64Bit), Recip), OpSize::i64Bit);

    Ref Cnt = LoadGPR(IREmit, 0);
    Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 0, Next);
    IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(FpcrRes.FindBlock(0)->CountOp(OP_VFRECPPRECISION) == 0);
  REQUIRE(FpcrRes.FindBlock(1)->CountOp(OP_VFRECPPRECISION) == 1);
}

TEST_CASE("LICM - Commutative integer/bitwise canonicalization deduplicates swapped operands") {
  const auto Res = RunLICMAndValidate([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    IREmit.SetCurrentCodeBlock(Pre);
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref R1 = LoadGPR(IREmit, 1);
    Ref R2 = LoadGPR(IREmit, 2);
    Ref SumA = IREmit._Add(OpSize::i64Bit, R1, R2);
    Ref SumB = IREmit._Add(OpSize::i64Bit, R2, R1);
    Ref XorA = IREmit._Xor(OpSize::i64Bit, R1, R2);
    Ref XorB = IREmit._Xor(OpSize::i64Bit, R2, R1);
    Ref Acc = LoadGPR(IREmit, 3);
    Ref T1 = IREmit._Add(OpSize::i64Bit, Acc, SumA);
    Ref T2 = IREmit._Xor(OpSize::i64Bit, T1, SumB);
    Ref T3 = IREmit._Add(OpSize::i64Bit, T2, XorA);
    Ref T4 = IREmit._Xor(OpSize::i64Bit, T3, XorB);
    StoreGPR(IREmit, 3, T4);

    Ref Cnt = LoadGPR(IREmit, 0);
    Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
    StoreGPR(IREmit, 0, Next);
    IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  REQUIRE(Res.SpillSlots == 0);
  // Preheader emits ONE Add and ONE Xor shared across all swapped loop uses.
  REQUIRE(Res.FindBlock(0)->CountOp(OP_ADD) == 1);
  REQUIRE(Res.FindBlock(0)->CountOp(OP_XOR) == 1);
  // Loop has only the 2 accumulator Adds and 2 accumulator Xors (none of the invariant ones).
  REQUIRE(Res.FindBlock(1)->CountOp(OP_ADD) == 2);
  REQUIRE(Res.FindBlock(1)->CountOp(OP_XOR) == 2);
}

TEST_CASE("LICM - Register-pressure guard prevents stack spills when dynamic GPR budget is tight") {
  // Tight budget: only 4 dynamic GPRs, 2 live simultaneously inside loop, 6 distinct high-cost invariants.
  const auto Res = RunLICMAndValidate(
    [](IREmitter& IREmit) {
      auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

      IREmit.SetCurrentCodeBlock(Pre);
      IREmit._Jump(Loop);

      IREmit.SetCurrentCodeBlock(Loop);
      Ref Acc = LoadGPR(IREmit, 3);
      for (uint64_t k = 0; k < 6; ++k) {
        Ref C = IREmit._Constant(0x9e3779b97f4a7c15ULL ^ (k * 0x1111222233334444ULL));
        Acc = IREmit._Xor(OpSize::i64Bit, Acc, C);
      }
      StoreGPR(IREmit, 3, Acc);

      Ref Cnt = LoadGPR(IREmit, 0);
      Ref Next = IREmit._Sub(OpSize::i64Bit, Cnt, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 0, Next);
      IREmit._CondJump(Next, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

      IREmit.SetCurrentCodeBlock(Exit);
      EmitExit(IREmit);
    },
    /*NumGPR=*/4, /*NumFPR=*/8, /*PairRegs=*/2);

  REQUIRE(Res.SpillSlots == 0);
  REQUIRE(Res.SpillOps == 0);
}

TEST_CASE("LICM - partial register invariance includes every inserted bit and W-register zeroing", "[partial-licm]") {
  constexpr auto X = OpSize::i64Bit;
  constexpr auto W = OpSize::i32Bit;
  enum class SourceKind { Same, Chained, Other, Low32 };
  struct Case {
    IROps Insert;
    OpSize InsertSize;
    uint8_t InsertWidth, InsertLSB;
    IROps Read;
    uint8_t ReadWidth, ReadLSB;
    bool Hoist;
    SourceKind Source {SourceKind::Same};
  };
  for (const Case& C : {
         Case {OP_BFI, X, 8, 0, OP_SBFE, 8, 8, true},
         Case {OP_BFI, X, 8, 8, OP_BFE, 8, 0, true},
         Case {OP_BFXIL, X, 8, 8, OP_BFE, 8, 8, true},
         Case {OP_BFXIL, X, 8, 8, OP_BFE, 8, 0, false},
         Case {OP_BFI, X, 8, 0, OP_BFE, 16, 16, true, SourceKind::Chained},
         Case {OP_BFI, X, 8, 0, OP_BFE, 8, 8, false, SourceKind::Chained},
         Case {OP_BFI, X, 16, 0, OP_SBFE, 32, 32, true},
         Case {OP_BFI, W, 16, 0, OP_SBFE, 32, 32, false},
         Case {OP_BFI, W, 8, 0, OP_SBFE, 8, 8, true},
         Case {OP_BFI, X, 16, 0, OP_BFE, 16, 15, false},
         Case {OP_BFI, X, 8, 0, OP_BFE, 8, 8, false, SourceKind::Other},
         Case {OP_BFI, X, 64, 0, OP_SBFE, 8, 56, false},
         Case {OP_BFI, X, 8, 0, OP_AND, 16, 8, true, SourceKind::Low32},
         Case {OP_BFI, X, 8, 0, OP_AND, 16, 0, false, SourceKind::Low32},
         Case {OP_BFI, X, 8, 0, OP_AND, 32, 8, false, SourceKind::Low32},
       }) {
    CAPTURE(C.Insert, C.InsertSize, C.InsertWidth, C.InsertLSB, C.Read, C.ReadWidth, C.ReadLSB, C.Source);
    const auto Result = RunLICMAndValidate([&](IREmitter& E) {
      auto [Pre, Loop, Exit] = CreateSimpleLoop(E);
      E.SetCurrentCodeBlock(Pre);
      E._Jump(Loop);
      E.SetCurrentCodeBlock(Loop);
      Ref Base = LoadGPR(E, C.Source == SourceKind::Other ? 3 : 1);
      Ref Input = E._LoadMemGPR(OpSize::i8Bit, LoadGPR(E, 5), E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Updated;
      if (C.Insert == OP_BFXIL) {
        Updated = E._Bfxil(C.InsertSize, C.InsertWidth, C.InsertLSB, Base, Input);
      } else {
        Updated = E._Bfi(C.InsertSize, C.InsertWidth, C.InsertLSB, Base, Input);
      }
      if (C.Source == SourceKind::Chained) {
        Updated = E._Bfi(X, 8, 8, Updated, LoadGPR(E, 0));
      }
      StoreGPR(E, 1, Updated);
      Ref Full = LoadGPR(E, 1);
      Ref Source = Full;
      if (C.Source == SourceKind::Low32) {
        Source = E._Bfe(X, 32, 0, Full);
      }
      Ref Field;
      if (C.Read == OP_AND) {
        Ref Mask = E._Constant(((1ULL << C.ReadWidth) - 1) << C.ReadLSB);
        Field = E._And(X, Source, Mask);
      } else if (C.Read == OP_SBFE) {
        Field = E._Sbfe(X, C.ReadWidth, C.ReadLSB, Source);
      } else {
        Field = E._Bfe(X, C.ReadWidth, C.ReadLSB, Source);
      }
      Ref Product = E._Mul(X, Field, LoadGPR(E, 2));
      StoreGPR(E, 4, E._Xor(X, Full, Product));
      Ref Next = E._Sub(X, LoadGPR(E, 0), E._InlineConstant(1));
      StoreGPR(E, 0, Next);
      E._CondJump(Next, E._InlineConstant(0), Loop, Exit, CondClass::NEQ, X);
      E.SetCurrentCodeBlock(Exit);
      EmitExit(E);
    });
    CHECK(Result.SpillSlots == 0);
    CHECK(Result.FindBlock(0)->CountOp(OP_MUL) == unsigned(C.Hoist));
    CHECK(Result.FindBlock(1)->CountOp(OP_MUL) == unsigned(!C.Hoist));
    CHECK(Result.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
    CHECK(Result.FindBlock(1)->CountOp(OP_XOR) == 1);
  }
}

TEST_CASE("LICM - x87 slot addresses require stable TOP and nonescaping context accesses", "[x87-licm]") {
  enum class Mode { Stable, WriteTop, Overlap, Escape, UnknownStore, GuestStore, BadStride, Pressure };
  constexpr uint32_t Top = offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC;
  constexpr uint32_t MM = offsetof(FEXCore::Core::CPUState, mm);
  for (auto M : {Mode::Stable, Mode::WriteTop, Mode::Overlap, Mode::Escape, Mode::UnknownStore, Mode::GuestStore, Mode::BadStride, Mode::Pressure}) {
    for (auto Size : {OpSize::i64Bit, OpSize::i128Bit}) {
      CAPTURE(M, Size);
      const auto Result = RunLICMAndValidate(
        [&](IREmitter& E) {
          auto [Pre, Loop, Exit] = CreateSimpleLoop(E);
          E.SetCurrentCodeBlock(Pre);
          E._Jump(Loop);
          E.SetCurrentCodeBlock(Loop);
          Ref Index = E._LoadContextGPR(OpSize::i8Bit, Top);
          Ref Address = E._FormContextAddress(OpSize::i64Bit, Index, M == Mode::BadStride ? 8 : 16);
          Ref Value = E._LoadMemFPR(Size, Address, E._InlineConstant(MM), Size, MemOffsetType::SXTX, 1);
          E._StoreMem(RegClass::FPR, Size, Value, Address, E._InlineConstant(M == Mode::UnknownStore ? Top : MM), Size, MemOffsetType::SXTX,
                      1, M != Mode::GuestStore);
          if (M == Mode::WriteTop) {
            E._StoreContextGPR(OpSize::i8Bit, LoadGPR(E, 0), Top);
          } else if (M == Mode::Overlap) {
            E._StoreContextGPR(OpSize::i32Bit, LoadGPR(E, 0), Top - 3);
          } else if (M == Mode::Escape) {
            StoreGPR(E, 1, Address);
          }
          Ref Next = E._Sub(OpSize::i64Bit, LoadGPR(E, 0), E._InlineConstant(1));
          StoreGPR(E, 0, Next);
          E._CondJump(Next, E._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);
          E.SetCurrentCodeBlock(Exit);
          EmitExit(E);
        },
        M == Mode::Pressure ? 2 : 10, 14, 2);
      CHECK(Result.SpillSlots == 0);
      CHECK(Result.FindBlock(0)->CountOp(OP_FORMCONTEXTADDRESS) == unsigned(M == Mode::Stable));
      CHECK(Result.FindBlock(1)->CountOp(OP_LOADCONTEXT) == unsigned(M != Mode::Stable));
      CHECK(Result.FindBlock(1)->CountOp(OP_LOADMEM) == 1);
      CHECK(Result.FindBlock(1)->CountOp(OP_STOREMEM) == 1);
    }
  }
}

// ============================================================================
// Part B: PartialRegisterBfiElimination IR-level unit tests
// ============================================================================

TEST_CASE("PartialBfi - Cross-block forward KnownZero survives LoadMem and eliminates loop Bfi") {
  const auto Res = RunBfiPass([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit);

    // Preheader zeroes r0 (KnownZero = ~0ULL).
    IREmit.SetCurrentCodeBlock(Pre);
    StoreGPR(IREmit, 0, IREmit._Constant(0));
    IREmit._Jump(Loop);

    // Loop loads a byte from memory (faulting op, but SRA-preserving for forward KnownZero),
    // inserts into r0 via 64-bit Bfi(lsb=0, w=8), and uses full 64-bit r0 as table index!
    IREmit.SetCurrentCodeBlock(Loop);
    Ref Ptr = LoadGPR(IREmit, 1);
    Ref ByteVal = IREmit._LoadMem(RegClass::GPR, OpSize::i8Bit, Ptr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref OldR0 = LoadGPR(IREmit, 0);
    Ref Merged = IREmit._Bfi(OpSize::i64Bit, 8, 0, OldR0, ByteVal);
    StoreGPR(IREmit, 0, Merged);
    Ref Lut = LoadGPR(IREmit, 2);
    Ref Val = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Lut, Merged, OpSize::i64Bit, MemOffsetType::SXTX, 8);
    StoreGPR(IREmit, 3, IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 3), Val));
    Ref Cnt = IREmit._Sub(OpSize::i64Bit, LoadGPR(IREmit, 4), IREmit._InlineConstant(1));
    StoreGPR(IREmit, 4, Cnt);
    IREmit._CondJump(Cnt, IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  // Because r0 starts 0 in Pre and every loop backedge stores an 8-bit LoadMem (KZ = ~0xFFULL),
  // LiveInKnownZero[Loop][0] == ~0xFFULL survives LoadMem and eliminates the Bfi completely!
  REQUIRE(Res.FindBlock(1)->CountOp(OP_BFI) == 0);
}

TEST_CASE("PartialBfi - EntryPoint / unknown entry pins LiveInKnownZero to 0 (soundness)") {
  const auto Res = RunBfiPass([](IREmitter& IREmit) {
    auto [Pre, Loop, Exit] = CreateSimpleLoop(IREmit, /*LoopEntryPoint=*/true);

    IREmit.SetCurrentCodeBlock(Pre);
    StoreGPR(IREmit, 0, IREmit._Constant(0));
    IREmit._Jump(Loop);

    IREmit.SetCurrentCodeBlock(Loop);
    Ref Ptr = LoadGPR(IREmit, 1);
    Ref ByteVal = IREmit._LoadMem(RegClass::GPR, OpSize::i8Bit, Ptr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    Ref OldR0 = LoadGPR(IREmit, 0);
    Ref Merged = IREmit._Bfi(OpSize::i64Bit, 8, 0, OldR0, ByteVal);
    StoreGPR(IREmit, 0, Merged);
    IREmit._CondJump(LoadGPR(IREmit, 4), IREmit._InlineConstant(0), Loop, Exit, CondClass::NEQ, OpSize::i64Bit);

    IREmit.SetCurrentCodeBlock(Exit);
    EmitExit(IREmit);
  });

  // Loop can be entered externally with dirty upper bits in r0, so Bfi MUST be preserved!
  REQUIRE(Res.FindBlock(1)->CountOp(OP_BFI) == 1);
}

TEST_CASE("PartialBfi - CRC32, VDupFromGPR, UXTW LoadMem offset, identity Bfi, and Bfe/Sbfe bypass") {
  // 1. Narrow demand consumers eliminate dead Bfi.
  const auto NarrowRes = RunBfiPass([](IREmitter& IREmit) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref R0 = LoadGPR(IREmit, 0);
    Ref R1 = LoadGPR(IREmit, 1);
    Ref R2 = LoadGPR(IREmit, 2);

    // Bfi feeding i8Bit CRC32 Src2 -> only low 8 bits demanded -> Bfi eliminated.
    Ref BfiCrc = IREmit._Bfi(OpSize::i64Bit, 8, 0, R0, R1);
    Ref Crc = IREmit._CRC32(R2, BfiCrc, OpSize::i8Bit);
    StoreGPR(IREmit, 2, Crc);

    // Bfi feeding i8Bit VDupFromGPR -> only low 8 bits demanded -> Bfi eliminated.
    Ref BfiDup = IREmit._Bfi(OpSize::i64Bit, 8, 0, R0, R1);
    Ref Dup = IREmit._VDupFromGPR(OpSize::i128Bit, OpSize::i8Bit, BfiDup);
    StoreFPR(IREmit, 0, Dup, OpSize::i128Bit);

    // Bfi feeding UXTW LoadMem Offset -> only low 32 bits demanded -> Bfi eliminated.
    Ref BfiOff = IREmit._Bfi(OpSize::i64Bit, 32, 0, R0, R1);
    Ref Loaded = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, R2, BfiOff, OpSize::i64Bit, MemOffsetType::UXTW, 1);
    StoreGPR(IREmit, 3, Loaded);

    // Identity Bfi(x, x, w=8, lsb=0) -> x; 32-bit identity on known-zero-upper value -> x.
    Ref Id64 = IREmit._Bfi(OpSize::i64Bit, 8, 0, R1, R1);
    Ref Lo32 = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, R2, IREmit.Invalid(), OpSize::i32Bit, MemOffsetType::SXTX, 1);
    Ref Id32 = IREmit._Bfi(OpSize::i32Bit, 8, 0, Lo32, Lo32);
    StoreGPR(IREmit, 4, IREmit._Add(OpSize::i64Bit, Id64, Id32));

    EmitExit(IREmit);
  });

  REQUIRE(NarrowRes.TotalOpCount(OP_BFI) == 0);

  // 2. Direct SSA Bfe/Sbfe bypass across Bfi and overwritten-Dest Bfi chain.
  const auto BypassRes = RunBfiPass([](IREmitter& IREmit) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Orig = LoadGPR(IREmit, 0);
    Ref S1 = LoadGPR(IREmit, 1);
    Ref S2 = LoadGPR(IREmit, 2);

    // Bfe reading high byte [15:8] of Bfi(Orig, S1, lsb=8, w=8) bypasses to S1 (and zeroes [63:8]).
    Ref HiBfi = IREmit._Bfi(OpSize::i64Bit, 8, 8, Orig, S1);
    Ref ExtHi = IREmit._Bfe(OpSize::i64Bit, 8, 8, HiBfi);
    // Sbfe reading [15:8] bypasses to Sbfe(S1, lsb=0, w=8).
    Ref SExtHi = IREmit._Sbfe(OpSize::i64Bit, 8, 8, HiBfi);
    StoreGPR(IREmit, 3, IREmit._Add(OpSize::i64Bit, ExtHi, SExtHi));

    // Overwritten-Dest SSA Bfi: Bfi(Bfi(Orig, S1, 0, 8), S2, 0, 16) -> Bfi(Orig, S2, 0, 16).
    Ref Inner = IREmit._Bfi(OpSize::i64Bit, 8, 0, Orig, S1);
    Ref Outer = IREmit._Bfi(OpSize::i64Bit, 16, 0, Inner, S2);
    StoreGPR(IREmit, 4, Outer);

    EmitExit(IREmit);
  });

  // HiBfi and Inner are eliminated; only Outer remains!
  REQUIRE(BypassRes.TotalOpCount(OP_BFI) == 1);

  // 3. Negative soundness: Bfe reading bits [47:40] of a 32-bit Bfi MUST NOT bypass to Dest
  // because a 32-bit Bfi zeroes bits [63:32] relative to Dest!
  const auto NegBfi32Res = RunBfiPass([](IREmitter& IREmit) {
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    Ref Orig = LoadGPR(IREmit, 0);
    Ref S1 = LoadGPR(IREmit, 1);
    Ref Bfi32 = IREmit._Bfi(OpSize::i32Bit, 8, 0, Orig, S1);
    Ref HighBits = IREmit._Bfe(OpSize::i64Bit, 8, 40, Bfi32);
    StoreGPR(IREmit, 3, HighBits);
    EmitExit(IREmit);
  });

  // Note: Bfi32 zeroes [63:32], so HighBits MUST NOT read Orig[47:40]; Bfi32 cannot bypass to Orig.
  // (HighBits has Need = ~0ULL -> Need & ~FieldMask(8,0) != 0, Bfi32 has Need = FieldMask(8, 40)
  // which intersects BfiModifiedMask(Bfi32) = 0xFFFFFFFF000000FFULL, so Bfi32 stays!)
  REQUIRE(NegBfi32Res.TotalOpCount(OP_BFI) == 1);
}

// ============================================================================
// Part C: Full x86-64 JIT + Disassembly + Differential Execution Tests
// ============================================================================

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("End-to-end PartialBfi - Repeated clears across branches and loop backedges", "[partial-zero]") {
  struct ClearOp {
    const char* Name;
    fextl::vector<uint8_t> Bytes;
    uint64_t Mask;
  };
  const ClearOp Ops[] {
    {"movzx eax, al", {0x0F, 0xB6, 0xC0}, 0xFF},
    {"movzx eax, ax", {0x0F, 0xB7, 0xC0}, 0xFFFF},
    {"mov ah, 0", {0xB4, 0x00}, ~0xFF00ULL},
  };

  for (const auto& Op : Ops) {
    DYNAMIC_SECTION(Op.Name) {
      JITEnv Env(false);
      // Each successor overwrites the same bits. If the first clear is trimmed,
      // neither successor can assume those bits are already zero.
      fextl::vector<uint8_t> Code {0x48, 0x89, 0xF8}; // mov rax, rdi
      auto EmitClear = [&] {
        Code.insert(Code.end(), Op.Bytes.begin(), Op.Bytes.end());
      };
      EmitClear();
      const auto PrefixSize = Code.size();
      Code.insert(Code.end(), {0x48, 0x85, 0xF6, 0x74, static_cast<uint8_t>(Op.Bytes.size() + 1)}); // test rsi, rsi; jz taken
      EmitClear();
      Code.push_back(0xC3);                                    // ret
      EmitClear();                                             // taken
      Code.insert(Code.end(), {0x48, 0x83, 0xC0, 0x01, 0xC3}); // add rax, 1; ret

      auto CheckResult = [&](uint64_t RDI, uint64_t RSI, uint64_t Expected) {
        CAPTURE(RDI, RSI);
        GuestInputs In {};
        In.GPRs[FEXCore::X86State::REG_RDI] = RDI;
        In.GPRs[FEXCore::X86State::REG_RSI] = RSI;
        CHECK(Env.RunLoaded(In).GPRs[FEXCore::X86State::REG_RAX] == Expected);
      };
      constexpr uint64_t Seeds[] {0x1122334455667788ULL, ~0ULL, 0x800000000000FF00ULL, 0};
      Env.LoadCode(Code);
      for (const auto Seed : Seeds) {
        CheckResult(Seed, 1, Seed & Op.Mask);
        CheckResult(Seed, 0, (Seed & Op.Mask) + 1);
      }

      // The loop header must also account for the trimmed preheader on the first iteration.
      Code.resize(PrefixSize);
      EmitClear();
      Code.insert(Code.end(), {0x48, 0xFF, 0xCE, 0x75, static_cast<uint8_t>(-5 - Op.Bytes.size()), 0xC3}); // dec rsi; jnz loop; ret
      Env.LoadCode(Code);
      for (const auto Seed : Seeds) {
        for (uint64_t Trips : {1, 2, 7}) {
          CheckResult(Seed, Trips, Seed & Op.Mask);
        }
      }
    }
  }
}
#endif

TEST_CASE("End-to-end PartialBfi - Cross-block LUT loop eliminates bfxil across LoadMem") {
  // x86-64 kernel:
  //   xor eax, eax
  //   xor ecx, ecx
  // .loop:
  //   mov al, [rsi + rcx]
  //   add rdx, [rdi + rax*8]
  //   inc rcx
  //   cmp rcx, r8
  //   jne .loop
  //   ret
  fextl::vector<uint8_t> Code = {
    0x31,
    0xC0, // xor eax, eax
    0x31,
    0xC9, // xor ecx, ecx
    // .loop (offset 4):
    0x8A,
    0x04,
    0x0E, // mov al, [rsi + rcx]
    0x48,
    0x03,
    0x14,
    0xC7, // add rdx, [rdi + rax*8]
    0x48,
    0xFF,
    0xC1, // inc rcx
    0x4C,
    0x39,
    0xC1, // cmp rcx, r8
    0x75,
    0xF1, // jne .loop (-15)
    0xC3, // ret
  };

#ifdef VIXL_DISASSEMBLER
  {
    JITEnv DisEnv(true);
    const auto Lines = DisEnv.CompileBytes(Code);
    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(!Loops.empty());
    for (const auto& L : Loops) {
      fextl::string LoopDump;
      for (size_t i = L.StartIdx; i <= L.BranchIdx && i < Lines.size(); ++i) {
        LoopDump += Lines[i];
        LoopDump += '\n';
      }
      INFO(LoopDump);
      CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "bfxil") == 0);
      CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "bfi") == 0);
    }
  }
#endif

  fextl::vector<GuestInputs> Cases;
  for (uint64_t seed : {0xDEADBEEFCAFEBABEULL, 0xFFFFFFFFFFFFFF00ULL, 0x0123456789ABCDEFULL}) {
    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RAX] = seed; // dirty upper bits before xor eax, eax
    In.GPRs[FEXCore::X86State::REG_RDX] = seed ^ 0x55AAULL;
    In.GPRs[FEXCore::X86State::REG_R8] = 64;
    for (size_t i = 0; i < 256; ++i) {
      In.SrcBytes[i] = static_cast<uint8_t>((i * 37U + (seed & 0xFFU)) & 0xFFU);
      In.Lut64[i] = (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL) ^ seed;
    }
    Cases.push_back(In);
  }
  VerifyDifferential(Code, Cases, /*BindSrcRsi=*/true, /*BindLutRdi=*/true);
}

TEST_CASE("End-to-end PartialBfi - CRC32 + AL/AH bitpack loop preserves live AH while eliding dead Bfi") {
  // Kernel A: byte updates feeding crc32 + dead upper overwrite (eax overwritten at end of iter)
  //   xor ecx, ecx
  // .loop:
  //   mov al, [rsi + rcx]
  //   add al, bl
  //   crc32 edx, al
  //   mov eax, edx
  //   inc rcx
  //   cmp rcx, r8
  //   jne .loop
  //   ret
  fextl::vector<uint8_t> CodeDeadUpper = {
    0x31,
    0xC9, // xor ecx, ecx
    // .loop (offset 2):
    0x8A,
    0x04,
    0x0E, // mov al, [rsi + rcx]
    0x00,
    0xD8, // add al, bl
    0xF2,
    0x0F,
    0x38,
    0xF0,
    0xD0, // crc32 edx, al
    0x89,
    0xD0, // mov eax, edx
    0x48,
    0xFF,
    0xC1, // inc rcx
    0x4C,
    0x39,
    0xC1, // cmp rcx, r8
    0x75,
    0xEC, // jne .loop (-20)
    0xC3, // ret
  };

#ifdef VIXL_DISASSEMBLER
  {
    JITEnv DisEnv(true);
    const auto Lines = DisEnv.CompileBytes(CodeDeadUpper);
    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(!Loops.empty());
    for (const auto& L : Loops) {
      fextl::string LoopDump;
      for (size_t i = L.StartIdx; i <= L.BranchIdx && i < Lines.size(); ++i) {
        LoopDump += Lines[i];
        LoopDump += '\n';
      }
      INFO(LoopDump);
      CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "bfxil") == 0);
      CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "bfi") == 0);
    }
  }
#endif

  // Kernel B (negative soundness): live AH + full 64-bit RAX live-out across loop MUST preserve high byte & upper 48 bits!
  //   xor ecx, ecx
  // .loop:
  //   mov al, [rsi + rcx]
  //   xor ah, bl
  //   add rdx, rax
  //   inc rcx
  //   cmp rcx, r8
  //   jne .loop
  //   ret
  fextl::vector<uint8_t> CodeLiveAh = {
    0x31,
    0xC9, // xor ecx, ecx
    // .loop (offset 2):
    0x8A,
    0x04,
    0x0E, // mov al, [rsi + rcx]
    0x30,
    0xDC, // xor ah, bl
    0x48,
    0x01,
    0xC2, // add rdx, rax
    0x48,
    0xFF,
    0xC1, // inc rcx
    0x4C,
    0x39,
    0xC1, // cmp rcx, r8
    0x75,
    0xF0, // jne .loop (-16)
    0xC3, // ret
  };

  fextl::vector<GuestInputs> Cases;
  for (uint64_t seed : {0xABCDEF0123456789ULL, 0x800000000000FF01ULL, 0x1122334455667788ULL}) {
    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RAX] = seed;
    In.GPRs[FEXCore::X86State::REG_RBX] = (seed >> 7) | 0xA5ULL;
    In.GPRs[FEXCore::X86State::REG_RDX] = seed ^ 0x13579BDFULL;
    In.GPRs[FEXCore::X86State::REG_R8] = 48;
    for (size_t i = 0; i < 256; ++i) {
      In.SrcBytes[i] = static_cast<uint8_t>((i * 53U + (seed & 0xFFU)) & 0xFFU);
    }
    Cases.push_back(In);
  }
  VerifyDifferential(CodeDeadUpper, Cases, /*BindSrcRsi=*/true, /*BindLutRdi=*/false, /*RequiresCRC=*/true);
  VerifyDifferential(CodeLiveAh, Cases, /*BindSrcRsi=*/true, /*BindLutRdi=*/false);
}

TEST_CASE("End-to-end LICM - Diamond loop with header SRA invariant & invariant CRC32 hoists cleanly") {
  // x86-64 kernel:
  //   xor ecx, ecx
  // .loop:
  //   lea r9, [r10 + r11*4 + 0x10]   ; invariant base computed in header into SRA r9
  //   test cl, 1
  //   jz .even
  //   lea rax, [r9 + r13]            ; invariant via Header-to-Body r9 propagation!
  //   add rdx, rax
  //   jmp .latch
  // .even:
  //   lea rax, [r9 + r13]
  //   xor rdx, rax
  // .latch:
  //   add rdx, [rsi + rcx*8]
  //   inc rcx
  //   cmp rcx, r8
  //   jne .loop
  //   ret
  fextl::vector<uint8_t> Code = {
    0x31,
    0xC9, // xor ecx, ecx
    // .loop (offset 2):
    0x4F,
    0x8D,
    0x4C,
    0x9A,
    0x10, // lea r9, [r10 + r11*4 + 0x10]
    0xF6,
    0xC1,
    0x01, // test cl, 1
    0x74,
    0x09, // jz .even (+9)
    // .odd:
    0x4B,
    0x8D,
    0x04,
    0x29, // lea rax, [r9 + r13]
    0x48,
    0x01,
    0xC2, // add rdx, rax
    0xEB,
    0x07, // jmp .latch (+7)
    // .even:
    0x4B,
    0x8D,
    0x04,
    0x29, // lea rax, [r9 + r13]
    0x48,
    0x31,
    0xC2, // xor rdx, rax
    // .latch:
    0x48,
    0x03,
    0x14,
    0xCE, // add rdx, [rsi + rcx*8]
    0x48,
    0xFF,
    0xC1, // inc rcx
    0x4C,
    0x39,
    0xC1, // cmp rcx, r8
    0x75,
    0xDA, // jne .loop (-38)
    0xC3, // ret
  };

#ifdef VIXL_DISASSEMBLER
  {
    JITEnv DisEnv(true);
    const auto Lines = DisEnv.CompileBytes(Code);
    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(!Loops.empty());
    // Inside the diamond loop, `lea r9, [r10 + r11*4 + 0x10]` and both arms' `lea rax, [r9 + r13]`
    // hoist to the preheader; only the 3 variant adds (add rdx,rax; add rdx,[rsi+rcx*8]; inc rcx) remain!
    for (const auto& L : Loops) {
      CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "add") <= 3);
    }
  }
#endif

  // Invariant CRC32 inside loop:
  //   xor ecx, ecx
  // .loop:
  //   mov eax, r10d
  //   crc32 eax, r11d
  //   add rdx, rax
  //   add rdx, [rsi + rcx*8]
  //   inc rcx
  //   cmp rcx, r8
  //   jne .loop
  //   ret
  fextl::vector<uint8_t> CodeInvCrc = {
    0x31,
    0xC9, // xor ecx, ecx
    // .loop (offset 2):
    0x44,
    0x89,
    0xD0, // mov eax, r10d
    0xF2,
    0x41,
    0x0F,
    0x38,
    0xF1,
    0xC3, // crc32 eax, r11d
    0x48,
    0x01,
    0xC2, // add rdx, rax
    0x48,
    0x03,
    0x14,
    0xCE, // add rdx, [rsi + rcx*8]
    0x48,
    0xFF,
    0xC1, // inc rcx
    0x4C,
    0x39,
    0xC1, // cmp rcx, r8
    0x75,
    0xE8, // jne .loop (-24)
    0xC3, // ret
  };

#ifdef VIXL_DISASSEMBLER
  {
    JITEnv DisEnv(true);
    const auto Lines = DisEnv.CompileBytes(CodeInvCrc);
    const auto Loops = FindBackwardLoops(Lines);
    REQUIRE(!Loops.empty());
    for (const auto& L : Loops) {
      CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "crc32cw") == 0);
    }
  }
#endif

  fextl::vector<GuestInputs> Cases;
  for (uint64_t seed : {0x123456789ABCDEF0ULL, 0xFEDCBA9876543210ULL, 0x0000000000000042ULL}) {
    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RDX] = seed;
    In.GPRs[FEXCore::X86State::REG_R8] = 32;
    In.GPRs[FEXCore::X86State::REG_R10] = seed * 3ULL;
    In.GPRs[FEXCore::X86State::REG_R11] = seed ^ 0x55555555ULL;
    In.GPRs[FEXCore::X86State::REG_R13] = (seed >> 11) + 0x777ULL;
    for (size_t i = 0; i < 32; ++i) {
      const uint64_t Val = (i + 1ULL) * 0x1020304050607080ULL ^ seed;
      std::memcpy(In.SrcBytes.data() + i * 8, &Val, sizeof(Val));
    }
    Cases.push_back(In);
  }
  VerifyDifferential(Code, Cases, /*BindSrcRsi=*/true, /*BindLutRdi=*/false);
  VerifyDifferential(CodeInvCrc, Cases, /*BindSrcRsi=*/true, /*BindLutRdi=*/false, /*RequiresCRC=*/true);
}

TEST_CASE("End-to-end LICM - disjoint byte insert in a branchy loop", "[partial-licm]") {
  enum class Read { SignedAH, UnsignedAL, Masked };
  for (auto Kind : {Read::SignedAH, Read::UnsignedAL, Read::Masked}) {
    for (bool Overlap : {false, true}) {
      CAPTURE(Kind, Overlap);
      fextl::vector<uint8_t> Code = {0x31, 0xC9}; // xor ecx, ecx
      if (Kind == Read::SignedAH) {
        Code.insert(Code.end(), {0x0F, 0xBE, 0xD4}); // movsx edx, ah
      } else if (Kind == Read::UnsignedAL) {
        Code.insert(Code.end(), {0x0F, 0xB6, 0xD0}); // movzx edx, al
      } else {
        Code.insert(Code.end(), {0x89, 0xC2, 0x81, 0xE2, 0x00, 0xFF, 0xFF, 0x00}); // mov edx, eax; and edx, 0xffff00
      }
      const bool WriteAH = (Kind == Read::UnsignedAL) != Overlap;
      Code.insert(Code.end(), {0x41, 0x0F, 0xAF, 0xD2});                     // imul edx, r10d
      Code.insert(Code.end(), {0x49, 0x01, 0xD1});                           // add r9, rdx
      Code.insert(Code.end(), {0xF6, 0xC1, 0x01, 0x74, 0x03});               // test cl, 1; jz latch
      Code.insert(Code.end(), {0x8A, uint8_t(WriteAH ? 0x24 : 0x04), 0x0E}); // mov ah/al, [rsi+rcx]
      Code.insert(Code.end(), {0x49, 0x31, 0xC3});                           // latch: xor r11, rax
      Code.insert(Code.end(), {0xFF, 0xC1, 0x44, 0x39, 0xC1});               // inc ecx; cmp ecx, r8d
      Code.insert(Code.end(), {0x75, uint8_t(0 - Code.size()), 0xC3});       // jne to loop at offset 2; ret
#ifdef VIXL_DISASSEMBLER
      {
        JITEnv Env(true);
        const auto Lines = Env.CompileBytes(Code);
        const auto Loops = FindBackwardLoops(Lines);
        REQUIRE_FALSE(Loops.empty());
        for (const auto& L : Loops) {
          CAPTURE(L.BranchIdx + 1 - L.StartIdx);
          CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "mul") == unsigned(Overlap));
          if (Kind == Read::SignedAH) {
            // MOVSX EDX, AH folds to one SBFX. Only a write to AL lets it hoist into the preheader.
            CHECK(CountMnemonicInRange(Lines, 0, L.BranchIdx, "sbfx") == 1);
            CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "sbfx") == unsigned(Overlap));
          }
          CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "ldrb") == 1);
        }
      }
#endif
      fextl::vector<GuestInputs> Cases;
      for (uint64_t AX : {0x0000ULL, 0x7FF1ULL, 0x8000ULL, 0xFFFFULL}) {
        for (unsigned N : {1U, 2U, 31U, 128U}) {
          GuestInputs In {};
          In.GPRs[FEXCore::X86State::REG_RAX] = 0xBEEF1234FEDC0000ULL | AX;
          In.GPRs[FEXCore::X86State::REG_R8] = N;
          In.GPRs[FEXCore::X86State::REG_R10] = 0xDEADBEEF;
          for (unsigned i = 0; i < N; ++i) {
            In.SrcBytes[i] = static_cast<uint8_t>(i * 77 + 19);
          }
          Cases.push_back(In);
        }
      }
      VerifyDifferential(Code, Cases, /*BindSrcRsi=*/true);
    }
  }
}

TEST_CASE("LICM - shifted partial registers and constant BMI2 masks observe only selected bits", "[partial-fields]") {
  constexpr auto X = OpSize::i64Bit;
  constexpr auto W = OpSize::i32Bit;
  enum class Field { Extract, Deposit, Left, Right, Variable, ForceOnes, AndLeft, AndRight, AndVariable };
  struct Case {
    Field Op;
    OpSize Size;
    uint64_t Mask;
    bool Hoist;
    unsigned NumGPR {10};
  };
  for (const Case& C : {
         Case {Field::Extract, X, 0x8111'2244'8811'0055ULL, true},
         Case {Field::Extract, X, 0x8111'2244'8811'0155ULL, false},
         Case {Field::Extract, X, 0x8111'2244'8811'0055ULL, false, 2}, // no free pin
         Case {Field::Deposit, X, 0x8100'0044'8811'0000ULL, true},     // eight source bits
         Case {Field::Deposit, X, 0x8100'0044'8811'0001ULL, false},
         Case {Field::Deposit, X, UINT64_MAX, false},
         Case {Field::Deposit, W, 0xFFFF'FFFF'5555'0000ULL, true},
         Case {Field::Deposit, W, 0xFFFF'FFFF'5555'0001ULL, false},
         Case {Field::Right, X, 0xFFFF'FFFF'FFFF'F00FULL, true},
         Case {Field::Right, X, 0xFFFF'FFFF'FFFF'F01FULL, false},
         Case {Field::Left, W, 0xFFF0'0FFF, true},
         Case {Field::Left, W, 0xFFF8'0FFF, false},
         Case {Field::Variable, W, 0xF, false},
         Case {Field::AndLeft, W, 0xFFFF'FFFF'FFF0'0FFFULL, true},
         Case {Field::AndLeft, W, 0xFFF0'1FFF, false},
         Case {Field::AndRight, X, 0x0B, true},
         Case {Field::AndRight, X, 0x1B, false},
         Case {Field::AndVariable, X, 0, false},
         Case {Field::ForceOnes, X, 0xFF00, true},
         Case {Field::ForceOnes, X, 0xFE00, false},
       }) {
    CAPTURE(C.Op, C.Size, C.Mask, C.NumGPR);
    const auto Result = RunLICMAndValidate(
      [&](IREmitter& E) {
        auto [Pre, Loop, Exit] = CreateSimpleLoop(E);
        E.SetCurrentCodeBlock(Pre);
        E._Jump(Loop);
        E.SetCurrentCodeBlock(Loop);
        Ref Full = LoadGPR(E, 1);
        Ref Input = LoadGPR(E, 0);
        Ref Selected;
        if (C.Op == Field::Extract) {
          Selected = E._PExt(C.Size, Full, E._InlineConstant(C.Mask));
        } else if (C.Op == Field::Deposit) {
          Selected = E._PDep(C.Size, Full, E._InlineConstant(C.Mask));
        } else if (C.Op == Field::AndLeft || C.Op == Field::AndRight || C.Op == Field::AndVariable) {
          Ref Mask = C.Op == Field::AndVariable ? LoadGPR(E, 3) : Ref(E._Constant(C.Mask));
          Selected = E._AndShift(C.Size, Mask, Full, C.Op == Field::AndLeft ? ShiftType::LSL : ShiftType::LSR, 4);
        } else if (C.Op == Field::ForceOnes) {
          Selected = E._Or(C.Size, Full, E._Constant(C.Mask));
        } else {
          Ref Amount = C.Op == Field::Variable ? Input : Ref(E._InlineConstant(4));
          Ref Shifted = C.Op == Field::Left ? Ref(E._Lshl(C.Size, Full, Amount)) : Ref(E._Lshr(C.Size, Full, Amount));
          // This use must still see the changing bits of the same intermediate.
          StoreGPR(E, 6, E._Xor(X, Shifted, Input));
          Selected = E._And(C.Size, Shifted, E._Constant(C.Mask));
        }
        Ref Product = E._Mul(X, Selected, LoadGPR(E, 2));
        StoreGPR(E, 4, E._Xor(X, Product, Input));
        StoreGPR(E, 1, E._Bfi(X, 8, 8, Full, Input));
        Ref Next = E._Sub(X, Input, E._InlineConstant(1));
        StoreGPR(E, 0, Next);
        E._CondJump(Next, E._InlineConstant(0), Loop, Exit, CondClass::NEQ, X);
        E.SetCurrentCodeBlock(Exit);
        EmitExit(E);
      },
      C.NumGPR, 8, 2);
    CHECK(Result.SpillSlots == 0);
    CHECK(Result.FindBlock(0)->CountOp(OP_MUL) == unsigned(C.Hoist));
    CHECK(Result.FindBlock(1)->CountOp(OP_MUL) == unsigned(!C.Hoist));
    if (C.Op == Field::Left || C.Op == Field::Right) {
      CHECK(Result.FindBlock(1)->CountOp(C.Op == Field::Left ? OP_LSHL : OP_LSHR) == 1);
    }
  }
}

TEST_CASE("End-to-end LICM - masked fields with a changing high byte", "[partial-fields]") {
  enum class Kind { Extract, Deposit, Shift };
  for (const auto Op : {Kind::Extract, Kind::Deposit, Kind::Shift}) {
    for (const bool Overlap : {false, true}) {
      CAPTURE(Op, Overlap);
      fextl::vector<uint8_t> Code {0x31, 0xC9}; // xor ecx, ecx
      if (Op == Kind::Shift) {
        Code.insert(Code.end(), {0x89, 0xC2, 0xC1, 0xEA, 0x04});               // mov edx, eax; shr edx, 4
        Code.insert(Code.end(), {0x83, 0xE2, uint8_t(Overlap ? 0x1B : 0x0B)}); // and edx, mask
      } else {
        // PDEP reads the low eight or nine bits. PEXT reads the positions selected by the mask.
        const bool Deposit = Op == Kind::Deposit;
        const uint32_t Mask = (Deposit ? 0x55550000U : 0x55550055U) | (Overlap ? 0x100U : 0U);
        Code.insert(Code.end(), {0x41, 0xBA, uint8_t(Mask), uint8_t(Mask >> 8), uint8_t(Mask >> 16), uint8_t(Mask >> 24)}); // mov r10d, mask
        Code.insert(Code.end(), {0xC4, 0xC2, uint8_t(Deposit ? 0x7B : 0x7A), 0xF5, 0xD2}); // pdep/pext edx, eax, r10d
      }
      Code.insert(Code.end(), {0x41, 0x0F, 0xAF, 0xD4});               // imul edx, r12d
      Code.insert(Code.end(), {0x49, 0x01, 0xD1});                     // add r9, rdx
      Code.insert(Code.end(), {0xF6, 0xC1, 0x01, 0x74, 0x03});         // test cl, 1; jz latch
      Code.insert(Code.end(), {0x8A, 0x24, 0x0E});                     // mov ah, [rsi+rcx]
      Code.insert(Code.end(), {0x49, 0x31, 0xC3});                     // xor r11, rax
      Code.insert(Code.end(), {0xFF, 0xC1, 0x44, 0x39, 0xC1});         // inc ecx; cmp ecx, r8d
      Code.insert(Code.end(), {0x75, uint8_t(0 - Code.size()), 0xC3}); // jne loop; ret
#ifdef VIXL_DISASSEMBLER
      {
        JITEnv Env(true, /*DisableOpt=*/false, /*DisableSVEBitPerm=*/true);
        const auto Lines = Env.CompileBytes(Code);
        const auto Loops = FindBackwardLoops(Lines);
        REQUIRE_FALSE(Loops.empty());
        for (const auto& L : Loops) {
          CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "mul") == unsigned(Overlap));
          CHECK(CountMnemonicInRange(Lines, L.StartIdx, L.BranchIdx, "ldrb") == 1);
        }
      }
#endif
      fextl::vector<GuestInputs> Cases;
      for (uint64_t Seed : {0ULL, 0x12345678800001FFULL, 0xDEADBEEF7654ABCDULL, ~0ULL}) {
        for (unsigned N : {1U, 2U, 17U, 128U}) {
          GuestInputs In {};
          In.GPRs[FEXCore::X86State::REG_RAX] = Seed;
          In.GPRs[FEXCore::X86State::REG_R8] = N;
          In.GPRs[FEXCore::X86State::REG_R12] = 0xDEADBEEF;
          for (unsigned i = 0; i < N; ++i) {
            In.SrcBytes[i] = uint8_t(i * 77 + 19);
          }
          Cases.push_back(In);
        }
      }
      VerifyDifferential(Code, Cases, /*BindSrcRsi=*/true, /*BindLutRdi=*/false, /*RequiresCRC=*/false, /*DisableSVEBitPerm=*/true);
    }
  }
}

TEST_CASE("REP - the first differing byte selects its whole element across vector pairs and tails", "[rep-fields]") {
  for (const bool Cmps : {false, true}) {
    for (const unsigned Width : {1U, 2U, 4U, 8U}) {
      CAPTURE(Cmps, Width);
      fextl::vector<uint8_t> Code {0xFC, 0xF3}; // cld; repe
      if (Width == 2) {
        Code.push_back(0x66);
      } else if (Width == 8) {
        Code.push_back(0x48);
      }
      Code.push_back(uint8_t((Cmps ? 0xA6 : 0xAE) + (Width != 1)));
      Code.insert(Code.end(), {0x0F, 0x94, 0xC2, 0x0F, 0x92, 0xC3, 0xC3}); // sete dl; setb bl; ret
#ifdef VIXL_DISASSEMBLER
      {
        JITEnv Env(true);
        const auto Lines = Env.CompileBytes(Code);
        CHECK(CountContaining(Lines, "cmtst ") == (Width == 1 ? 6U : 3U));
        CHECK(CountContaining(Lines, "uzp1 ") == unsigned(Width != 1));
      }
#endif
      JITEnv Env(false);
      Env.LoadCode(Code);
      for (const unsigned Bytes : {16U, 32U, 48U, 64U, 80U, 96U, 112U, 128U}) {
        for (unsigned At = 0; At <= Bytes; ++At) {
          CAPTURE(Bytes, At);
          GuestInputs In {};
          In.GPRs[FEXCore::X86State::REG_RAX] = 0x4242424242424242ULL;
          In.GPRs[FEXCore::X86State::REG_RCX] = Bytes / Width;
          In.SrcBytes.fill(0x42);
          In.Lut64.fill(In.GPRs[FEXCore::X86State::REG_RAX]);
          auto* Dst = reinterpret_cast<uint8_t*>(In.Lut64.data());
          if (At < Bytes) {
            // A second difference with opposite ordering must not win.
            Dst[At] = 0xC2;
            if (At + Width < Bytes) {
              Dst[At + Width] = 0x41;
            }
          }
          const auto Out = Env.RunLoaded(In, /*BindSrcRsi=*/true, /*BindLutRdi=*/true);
          const unsigned Consumed = At == Bytes ? Bytes : (At / Width + 1) * Width;
          CHECK(Out.GPRs[FEXCore::X86State::REG_RDI] == reinterpret_cast<uint64_t>(Env.LutPage()) + Consumed);
          CHECK(Out.GPRs[FEXCore::X86State::REG_RSI] == reinterpret_cast<uint64_t>(Env.SrcPage()) + (Cmps ? Consumed : 0));
          CHECK(Out.GPRs[FEXCore::X86State::REG_RCX] == (Bytes - Consumed) / Width);
          CHECK(Out.GPRs[FEXCore::X86State::REG_RDX] == unsigned(At == Bytes));
          CHECK(Out.GPRs[FEXCore::X86State::REG_RBX] == unsigned(At != Bytes));
        }
      }
    }
  }
}
