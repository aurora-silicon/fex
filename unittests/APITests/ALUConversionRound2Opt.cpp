// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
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
#include <FEXCore/Utils/ThreadPoolAllocator.h>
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
#include <functional>
#include <limits>
#include <optional>
#include <sys/mman.h>

namespace {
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

struct HostCfg {
  bool SupportsFlagM {true};
  bool SupportsFlagM2 {true};
  bool SupportsAPFLG {false};
  bool SupportsCSSC {false};
  bool SupportsSVE128 {false};
  bool SupportsSVE256 {false};
  bool SupportsAFP {false};
  bool SupportsFRINTTS {true};
  bool SupportsSVEBitPerm {false};
};

bool HostCanExecuteCfg(const HostCfg& Cfg) {
#ifdef VIXL_SIMULATOR
  // VIXL simulator does not model FEAT_AFP (FPCR.AH) or Apple APFLG (NZCV bits 26/27).
  return !Cfg.SupportsAFP;
#elif !defined(ARCHITECTURE_arm64)
  (void)Cfg;
  return false;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto HF = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();

  if (Cfg.SupportsFlagM && !HF.SupportsFlagM) {
    return false;
  }
  if (Cfg.SupportsFlagM2 && !HF.SupportsFlagM2) {
    return false;
  }
  if (Cfg.SupportsAPFLG && !HF.SupportsAPFLG) {
    return false;
  }
  if (Cfg.SupportsCSSC && !HF.SupportsCSSC) {
    return false;
  }
  if (Cfg.SupportsSVE256 && !HF.SupportsSVE256()) {
    return false;
  }
  if (Cfg.SupportsSVE128 && !HF.SupportsSVE128()) {
    return false;
  }
  if (Cfg.SupportsAFP && !HF.SupportsAFP) {
    return false;
  }
  if (Cfg.SupportsFRINTTS && !HF.SupportsFRINTTS) {
    return false;
  }
  if (Cfg.SupportsSVEBitPerm && !HF.SupportsSVEBitPerm) {
    return false;
  }
  return true;
#endif
}

struct alignas(32) ScratchIO {
  std::array<uint64_t, 8> InGPR {};
  std::array<uint64_t, 8> OutGPR {};
  std::array<std::array<uint64_t, 2>, 4> InVec {};
  std::array<std::array<uint64_t, 2>, 4> OutVec {};
  std::array<std::array<uint64_t, 4>, 4> InVec256 {};
  std::array<std::array<uint64_t, 4>, 4> OutVec256 {};
};

struct Round2TestEnv {
  bool CanExec {};
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  ScratchIO* IO {};
  uint64_t StopRIP {};
  uint64_t NextSyntheticRIP {0x0000'5100'0000'1000ULL};

  static constexpr size_t StackBufSize = 16384;

  explicit Round2TestEnv(HostCfg Cfg = {}, bool EnableDisasm = true)
    : CanExec(HostCanExecuteCfg(Cfg)) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, CanExec ? "0" : "1");
    if (Cfg.SupportsSVE256) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, "256");
    } else if (Cfg.SupportsSVE128) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, "128");
    }
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HF = FEX::FetchHostFeatures(true);
    HF.IsInstCountCI = false;
    HF.ProcessFeatures.SupportsAVX = true;
    HF.SupportsFlagM = Cfg.SupportsFlagM;
    HF.SupportsFlagM2 = Cfg.SupportsFlagM2;
    HF.SupportsAPFLG = Cfg.SupportsAPFLG;
    HF.SupportsCSSC = Cfg.SupportsCSSC;
    HF.SupportsAFP = Cfg.SupportsAFP;
    HF.SupportsFRINTTS = Cfg.SupportsFRINTTS;
    HF.SupportsSVEBitPerm = Cfg.SupportsSVEBitPerm;
    HF.ProcessFeatures.SupportsSVE256 = Cfg.SupportsSVE256;
    HF.ProcessFeatures.SupportsSVE128 = Cfg.SupportsSVE128 || Cfg.SupportsSVE256;
    HF.SVEVectorLengthInBytes = Cfg.SupportsSVE256 ? 32 : (Cfg.SupportsSVE128 ? 16 : 0);

    CTX = FEXCore::Context::Context::CreateNewContext(HF);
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

    StackBuf =
      static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(StackBuf != MAP_FAILED);
    std::memset(StackBuf, 0, StackBufSize);
    IO = reinterpret_cast<ScratchIO*>(StackBuf);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }

    StopRIP = reinterpret_cast<uint64_t>(StackBuf) + StackBufSize - 64;
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    auto WLk = Cache->AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {StopRIP & FEXCore::Utils::FEX_PAGE_MASK};
    Cache->Shared->AddBlockMapping(StopRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
  }

  ~Round2TestEnv() {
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
    if (StackBuf && StackBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(StackBuf, StackBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  struct CompiledIR {
    uint64_t EntryRIP {};
    fextl::vector<fextl::string> Disasm;
  };

  CompiledIR CompileDirectIR(const std::function<void(FEXCore::IR::IREmitter&, FEXCore::IR::OrderedNode*)>& BuildFn,
                             const std::function<void(FEXCore::IR::IREmitter&)>& PostRAHook = nullptr) {
    TestPooledAllocator IRAlloc;
    FEXCore::IR::IREmitter Emit(IRAlloc, true);
    Emit.ReownOrClaimBuffer();
    const uint64_t EntryRIP = NextSyntheticRIP;
    NextSyntheticRIP += 0x100;

    auto HeaderPair = Emit._IRHeader(Emit.Invalid(), EntryRIP, 0, 0, 0, 0);
    auto FirstBlock = Emit.CreateCodeNode(true, 0);
    HeaderPair.first->Blocks = Emit.WrapNode(FirstBlock);
    Emit.SetCurrentCodeBlock(FirstBlock);

    auto BasePtr =
      Emit._LoadContext(FEXCore::IR::OpSize::i64Bit, FEXCore::IR::RegClass::GPR, offsetof(FEXCore::Core::CpuStateFrame, State.mm[7][0]));
    BuildFn(Emit, BasePtr);

    auto* RAPass = Thread->PassManager->GetPass<FEXCore::IR::RegisterAllocationPass>("RA");
    REQUIRE(RAPass != nullptr);
    RAPass->Run(&Emit);
    if (PostRAHook) {
      PostRAHook(Emit);
    }

    auto View = Emit.ViewIR();
    if (Capture.has_value()) {
      Capture->Lines.clear();
    }
    FEXCore::Core::DebugData DebugData {};
    auto Code = Thread->CPUBackend->EmitJITCode(EntryRIP, 16, false, &View, &DebugData, false, 0);
    REQUIRE(Code.BlockBegin != nullptr);
    void* CodeEntry = Code.EntryPoints.empty() ? (Code.BlockBegin + sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader)) : Code.EntryPoints[0].second;
    Thread->LookupCache->AddBlockMapping(Thread, EntryRIP, {}, CodeEntry);

    CompiledIR Out;
    Out.EntryRIP = EntryRIP;
    if (Capture.has_value()) {
      size_t MaxCodeEnd = 0;
      for (const auto& Sub : DebugData.Subblocks) {
        const size_t SubEnd = static_cast<size_t>(Sub.HostCodeOffset) + static_cast<size_t>(Sub.HostCodeSize);
        if (SubEnd > sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader)) {
          MaxCodeEnd = std::max(MaxCodeEnd, SubEnd - sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader));
        }
      }
      const size_t MaxLines = MaxCodeEnd > 0 ? std::min(Capture->Lines.size(), MaxCodeEnd / 4) : Capture->Lines.size();
      Out.Disasm.assign(Capture->Lines.begin(), Capture->Lines.begin() + static_cast<ptrdiff_t>(MaxLines));
    }
    Emit.DelayedDisownBuffer();
    return Out;
  }

  void RunDirectIR(const CompiledIR& Block) {
    REQUIRE(CanExec);
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->State.mm[7][0] = reinterpret_cast<uint64_t>(IO);
    auto* Stack = reinterpret_cast<uint64_t*>(StackBuf + 4096);
    Stack[512] = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[512]);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = Block.EntryRIP;
    CTX->ExecuteThread(Thread);
    REQUIRE((Thread->CurrentFrame->State.rip == Block.EntryRIP || Thread->CurrentFrame->State.rip == StopRIP));
  }

  FEXCore::IR::OrderedNode* EmitLoadInGPR(FEXCore::IR::IREmitter& E, FEXCore::IR::OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InGPR) + Idx * sizeof(uint64_t));
    return E._LoadMem(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, Base, Off, FEXCore::IR::OpSize::i64Bit,
                      FEXCore::IR::MemOffsetType::SXTX, 1);
  }

  void EmitStoreOutGPR(FEXCore::IR::IREmitter& E, FEXCore::IR::OrderedNode* Base, size_t Idx, FEXCore::IR::OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutGPR) + Idx * sizeof(uint64_t));
    E._StoreMem(FEXCore::IR::RegClass::GPR, FEXCore::IR::OpSize::i64Bit, Val, Base, Off, FEXCore::IR::OpSize::i64Bit,
                FEXCore::IR::MemOffsetType::SXTX, 1);
  }

  FEXCore::IR::OrderedNode* EmitLoadInVec(FEXCore::IR::IREmitter& E, FEXCore::IR::OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InVec) + Idx * 16);
    return E._LoadMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit, Base, Off, FEXCore::IR::OpSize::i128Bit,
                      FEXCore::IR::MemOffsetType::SXTX, 1);
  }

  void EmitStoreOutVec(FEXCore::IR::IREmitter& E, FEXCore::IR::OrderedNode* Base, size_t Idx, FEXCore::IR::OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutVec) + Idx * 16);
    E._StoreMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i128Bit, Val, Base, Off, FEXCore::IR::OpSize::i128Bit,
                FEXCore::IR::MemOffsetType::SXTX, 1);
  }

  FEXCore::IR::OrderedNode* EmitLoadInVec256(FEXCore::IR::IREmitter& E, FEXCore::IR::OrderedNode* Base, size_t Idx) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, InVec256) + Idx * 32);
    return E._LoadMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Base, Off, FEXCore::IR::OpSize::i8Bit,
                      FEXCore::IR::MemOffsetType::SXTX, 1);
  }

  void EmitStoreOutVec256(FEXCore::IR::IREmitter& E, FEXCore::IR::OrderedNode* Base, size_t Idx, FEXCore::IR::OrderedNode* Val) {
    auto Off = E._InlineConstant(offsetof(ScratchIO, OutVec256) + Idx * 32);
    E._StoreMem(FEXCore::IR::RegClass::FPR, FEXCore::IR::OpSize::i256Bit, Val, Base, Off, FEXCore::IR::OpSize::i8Bit,
                FEXCore::IR::MemOffsetType::SXTX, 1);
  }

  void EmitStopExit(FEXCore::IR::IREmitter& E) {
    E._ExitFunction(FEXCore::IR::OpSize::i64Bit, E._InlineConstant(StopRIP), FEXCore::IR::BranchHint::None, E.Invalid(), E.Invalid());
  }
};

fextl::vector<fextl::string> SyntheticBody(const fextl::vector<fextl::string>& Lines) {
  size_t Begin = 0;
  if (!Lines.empty() && Lines[0].find("ldr ") != std::string_view::npos && Lines[0].find("[x28") != std::string_view::npos) {
    Begin = 1;
  }
  size_t End = Lines.size();
  if (End > Begin && Lines[End - 1].find("b #") != std::string_view::npos) {
    --End;
  }
  return fextl::vector<fextl::string>(Lines.begin() + static_cast<ptrdiff_t>(Begin), Lines.begin() + static_cast<ptrdiff_t>(End));
}

fextl::string JoinLines(const fextl::vector<fextl::string>& Lines) {
  fextl::string Out;
  for (const auto& L : Lines) {
    Out += L;
    Out += '\n';
  }
  return Out;
}

uint64_t RefPDep(uint64_t Src, uint64_t Mask, unsigned Bits) {
  const uint64_t All = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
  Src &= All;
  Mask &= All;
  uint64_t Res = 0;
  uint64_t SrcBit = 1;
  for (unsigned b = 0; b < Bits; ++b) {
    if ((Mask >> b) & 1ULL) {
      if (Src & SrcBit) {
        Res |= 1ULL << b;
      }
      SrcBit <<= 1;
    }
  }
  return Res;
}

uint64_t RefPExt(uint64_t Src, uint64_t Mask, unsigned Bits) {
  const uint64_t All = Bits == 64U ? ~0ULL : 0xFFFF'FFFFULL;
  Src &= All;
  Mask &= All;
  uint64_t Res = 0;
  unsigned OutBit = 0;
  for (unsigned b = 0; b < Bits; ++b) {
    if ((Mask >> b) & 1ULL) {
      if ((Src >> b) & 1ULL) {
        Res |= 1ULL << OutBit;
      }
      ++OutBit;
    }
  }
  return Res;
}

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

constexpr uint32_t NZCV_MASK = 0xF000'0000U;
constexpr uint32_t FLAG_N = 1U << 31;
constexpr uint32_t FLAG_Z = 1U << 30;
constexpr uint32_t FLAG_C = 1U << 29;
constexpr uint32_t FLAG_V = 1U << 28;

} // namespace

TEST_CASE("ALUConversionRound2Opt - Constant-mask PDep and PExt deep ARM64 lowering") {
  using namespace FEXCore::IR;
  Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsSVEBitPerm = false});

  SECTION("3D Morton PDep/PExt uses clean don't-care butterfly with dramatic instruction reduction") {
    constexpr uint64_t Morton64 = 0x0924'9249'2492'4924ULL;
    const auto CodePDep = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto R = E._PDep(OpSize::i64Bit, X, E._InlineConstant(Morton64));
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto BodyPDep = SyntheticBody(CodePDep.Disasm);
    INFO(JoinLines(BodyPDep));
#ifdef VIXL_DISASSEMBLER
    // Pre-opt was 31 insns for PDep body (+2 ldr/str = 33). Clean don't-care butterfly is 15 insns (+2 = 17).
    CHECK(BodyPDep.size() <= 18);
    CHECK(CountContaining(BodyPDep, "movk ") == 0);
#endif

    const auto CodePExt = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto R = E._PExt(OpSize::i64Bit, X, E._InlineConstant(Morton64));
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto BodyPExt = SyntheticBody(CodePExt.Disasm);
    INFO(JoinLines(BodyPExt));
#ifdef VIXL_DISASSEMBLER
    // Pre-opt was 30 insns (+2 = 32). Clean don't-care butterfly is 18 insns (+2 = 20).
    CHECK(BodyPExt.size() <= 21);
#endif

    if (Env.CanExec) {
      uint64_t Rng = 0x1234'5678'9ABC'DEF0ULL;
      for (int i = 0; i < 64; ++i) {
        const uint64_t Val = i == 0 ? 0ULL : (i == 1 ? ~0ULL : SplitMix64(Rng));
        Env.IO->InGPR[0] = Val;
        Env.RunDirectIR(CodePDep);
        CHECK(Env.IO->OutGPR[0] == RefPDep(Val, Morton64, 64));
        Env.RunDirectIR(CodePExt);
        CHECK(Env.IO->OutGPR[0] == RefPExt(Val, Morton64, 64));
      }
    }
  }

  SECTION("Generalized K-run bitfield decomposition (3, 4, 5 runs) with Dst!=Input and forced Dst==Input") {
    const std::array<std::pair<uint64_t, size_t>, 3> Cases32 {{
      {0x00F8'FCF8ULL, 5}, // RGB565 (3 runs) -> 5 insns
      {0x000F'3F3FULL, 5}, // UTF-8 3-byte (3 runs) -> 5 insns
      {0x073F'3F3FULL, 7}, // UTF-8 4-byte (4 runs) -> 7 insns
    }};

    for (auto [Mask, MaxOpInsns] : Cases32) {
      for (bool ForceAlias : {false, true}) {
        OrderedNode* InNode {};
        OrderedNode* OpNode {};
        const auto CompileOp = [&](bool IsPDep) {
          return Env.CompileDirectIR(
            [&](IREmitter& E, OrderedNode* Base) {
              InNode = Env.EmitLoadInGPR(E, Base, 0);
              OpNode = IsPDep ? E._PDep(OpSize::i32Bit, InNode, E._InlineConstant(Mask)) :
                                E._PExt(OpSize::i32Bit, InNode, E._InlineConstant(Mask));
              Env.EmitStoreOutGPR(E, Base, 0, OpNode);
              Env.EmitStopExit(E);
            },
            [&](IREmitter& E) {
              if (!ForceAlias) {
                return;
              }
              const auto InReg = PhysicalRegister(InNode);
              OpNode->Reg = InReg.Raw;
              auto View = E.ViewIR();
              for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
                for (auto [Node, Op] : View.GetCode(BlockNode)) {
                  if (Op->Op == OP_STOREMEM) {
                    OrderedNodeWrapper Arg = OrderedNodeWrapper::FromImmediate(InReg.Raw);
                    if (Op->Args[0].HasKill()) {
                      Arg.SetKill();
                    }
                    Op->Args[0] = Arg;
                  }
                }
              }
            });
        };

        const auto CodeDep = CompileOp(true);
        const auto CodeExt = CompileOp(false);
        const auto BodyDep = SyntheticBody(CodeDep.Disasm);
        const auto BodyExt = SyntheticBody(CodeExt.Disasm);
        INFO(JoinLines(BodyDep));
        INFO(JoinLines(BodyExt));
#ifdef VIXL_DISASSEMBLER
        CHECK(BodyDep.size() <= MaxOpInsns + 2);
        CHECK(BodyExt.size() <= MaxOpInsns + 2);
        CHECK(CountContaining(BodyDep, "bfi ") >= 2);
        CHECK(CountContaining(BodyExt, "bfi ") >= 2);
#endif
        if (Env.CanExec) {
          uint64_t Rng = 0xCAFE'0000ULL ^ Mask;
          for (int i = 0; i < 32; ++i) {
            const uint64_t Val = i == 0 ? 0ULL : (i == 1 ? 0xFFFF'FFFFULL : SplitMix64(Rng));
            Env.IO->InGPR[0] = Val;
            Env.RunDirectIR(CodeDep);
            CHECK(Env.IO->OutGPR[0] == RefPDep(Val, Mask, 32));
            Env.RunDirectIR(CodeExt);
            CHECK(Env.IO->OutGPR[0] == RefPExt(Val, Mask, 32));
          }
        }
      }
    }
  }

  SECTION("Collision-free multiply-shift for sparse PExt/PDep and collision safety guard") {
    // 64-bit PExt(0x0101010101010101) -> collision-free mul+lsr (7 insns instead of 30!)
    constexpr uint64_t ByteLSB64 = 0x0101'0101'0101'0101ULL;
    constexpr uint64_t ByteMSB64 = 0x8080'8080'8080'8080ULL;
    constexpr uint64_t ByteLSB32 = 0x0101'0101ULL;

    const auto PExtLSB64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      Env.EmitStoreOutGPR(E, Base, 0, E._PExt(OpSize::i64Bit, X, E._InlineConstant(ByteLSB64)));
      Env.EmitStopExit(E);
    });
    const auto PExtMSB64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      Env.EmitStoreOutGPR(E, Base, 0, E._PExt(OpSize::i64Bit, X, E._InlineConstant(ByteMSB64)));
      Env.EmitStopExit(E);
    });
    const auto PDepLSB32 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      Env.EmitStoreOutGPR(E, Base, 0, E._PDep(OpSize::i32Bit, X, E._InlineConstant(ByteLSB32)));
      Env.EmitStopExit(E);
    });
    // Soundness guard: 64-bit PDep(ByteLSB64) has bit collisions (0+7 == 7+0) -> MUST NOT emit `mul`!
    const auto PDepLSB64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      Env.EmitStoreOutGPR(E, Base, 0, E._PDep(OpSize::i64Bit, X, E._InlineConstant(ByteLSB64)));
      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(PExtLSB64.Disasm), "mul ") == 1);
    CHECK(SyntheticBody(PExtLSB64.Disasm).size() <= 10);
    CHECK(CountContaining(SyntheticBody(PExtMSB64.Disasm), "mul ") == 1);
    CHECK(SyntheticBody(PExtMSB64.Disasm).size() <= 10);
    CHECK(CountContaining(SyntheticBody(PDepLSB32.Disasm), "mul ") == 1);
    CHECK(SyntheticBody(PDepLSB32.Disasm).size() <= 8);
    CHECK(CountContaining(SyntheticBody(PDepLSB64.Disasm), "mul ") == 0);
#endif
    if (Env.CanExec) {
      uint64_t Rng = 0x55AA'1122'3344'7788ULL;
      for (int i = 0; i < 64; ++i) {
        const uint64_t Val = i == 0 ? 0ULL : (i == 1 ? ~0ULL : SplitMix64(Rng));
        Env.IO->InGPR[0] = Val;
        Env.RunDirectIR(PExtLSB64);
        CHECK(Env.IO->OutGPR[0] == RefPExt(Val, ByteLSB64, 64));
        Env.RunDirectIR(PExtMSB64);
        CHECK(Env.IO->OutGPR[0] == RefPExt(Val, ByteMSB64, 64));
        Env.RunDirectIR(PDepLSB32);
        CHECK(Env.IO->OutGPR[0] == RefPDep(Val, ByteLSB32, 32));
        Env.RunDirectIR(PDepLSB64);
        CHECK(Env.IO->OutGPR[0] == RefPDep(Val, ByteLSB64, 64));
      }
    }
  }

  SECTION("Dead-constant mask fusion for PDep/PExt and randomized mask fuzzing") {
    constexpr uint64_t Mask = 0x1249'2492'4924'9249ULL;
    constexpr uint64_t KRunMask = 0x0000'0000'00F8'FCF8ULL;
    const auto CodeFused = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto M = E._Constant(Mask);
      // Bypass IREmitterBase::_PDep's InlineAny via ReplaceNodeArgument to test ALUOps dead-constant mask fusion directly.
      auto R = E._PDep(OpSize::i64Bit, X, X);
      E.ReplaceNodeArgument(R.Node, 1, M.Node);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto CodeFusedExt = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto M = E._Constant(Mask);
      auto R = E._PExt(OpSize::i64Bit, X, X);
      E.ReplaceNodeArgument(R.Node, 1, M.Node);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto CodeFusedExtKRun = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto M = E._Constant(KRunMask);
      auto R = E._PExt(OpSize::i32Bit, X, X);
      E.ReplaceNodeArgument(R.Node, 1, M.Node);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto BodyFused = SyntheticBody(CodeFused.Disasm);
    const auto BodyFusedExt = SyntheticBody(CodeFusedExt.Disasm);
    const auto BodyFusedExtKRun = SyntheticBody(CodeFusedExtKRun.Disasm);
    INFO(JoinLines(BodyFused));
    INFO(JoinLines(BodyFusedExt));
    INFO(JoinLines(BodyFusedExtKRun));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(BodyFused, "blr ") == 0);
    CHECK(CountContaining(BodyFused, "movk ") == 0);
    CHECK(BodyFused.size() <= 17);
    CHECK(CountContaining(BodyFusedExt, "blr ") == 0);
    CHECK(BodyFusedExt.size() <= 20);
    CHECK(CountContaining(BodyFusedExtKRun, "blr ") == 0);
    CHECK(CountContaining(BodyFusedExtKRun, "movk ") == 0);
    CHECK(BodyFusedExtKRun.size() <= 8);
#endif
    if (Env.CanExec) {
      Env.IO->InGPR[0] = 0x1F'FFFFULL;
      Env.RunDirectIR(CodeFused);
      CHECK(Env.IO->OutGPR[0] == RefPDep(0x1F'FFFFULL, Mask, 64));
      Env.IO->InGPR[0] = 0x1234'5678'9ABC'DEF0ULL;
      Env.RunDirectIR(CodeFusedExt);
      CHECK(Env.IO->OutGPR[0] == RefPExt(0x1234'5678'9ABC'DEF0ULL, Mask, 64));
      Env.IO->InGPR[0] = 0x1234'5678ULL;
      Env.RunDirectIR(CodeFusedExtKRun);
      CHECK(Env.IO->OutGPR[0] == RefPExt(0x1234'5678ULL, KRunMask, 32));
    }

    // Randomized fuzz sweep covering diverse 32/64-bit masks across all 3 lowering strategies.
    if (Env.CanExec) {
      uint64_t Rng = 0xFEED'FACE'DEAD'BEEFULL;
      const std::array<uint64_t, 12> ExtraMasks {
        0ULL,
        ~0ULL,
        0x5555'5555'5555'5555ULL,
        0xAAAA'AAAA'AAAA'AAAAULL,
        0x0001'0002'0004'0008ULL,
        0x8000'0000'0000'0001ULL,
        0x00FF'00F0'0F00'000FULL,
        0x1111'1111'1111'1111ULL,
        0x7E00'3C00'1800'00FFULL,
        0x0303'0303'0303'0303ULL,
        SplitMix64(Rng),
        SplitMix64(Rng) & SplitMix64(Rng),
      };
      for (uint64_t M : ExtraMasks) {
        for (auto Sz : {OpSize::i32Bit, OpSize::i64Bit}) {
          const unsigned Bits = Sz == OpSize::i64Bit ? 64U : 32U;
          const auto CD = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
            auto* X = Env.EmitLoadInGPR(E, Base, 0);
            Env.EmitStoreOutGPR(E, Base, 0, E._PDep(Sz, X, E._InlineConstant(M)));
            Env.EmitStopExit(E);
          });
          const auto CE = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
            auto* X = Env.EmitLoadInGPR(E, Base, 0);
            Env.EmitStoreOutGPR(E, Base, 0, E._PExt(Sz, X, E._InlineConstant(M)));
            Env.EmitStopExit(E);
          });
          for (int t = 0; t < 8; ++t) {
            const uint64_t X = t == 0 ? 0ULL : (t == 1 ? ~0ULL : SplitMix64(Rng));
            Env.IO->InGPR[0] = X;
            Env.RunDirectIR(CD);
            CHECK(Env.IO->OutGPR[0] == RefPDep(X, M, Bits));
            Env.RunDirectIR(CE);
            CHECK(Env.IO->OutGPR[0] == RefPExt(X, M, Bits));
          }
        }
      }
    }
  }
}

TEST_CASE("ALUConversionRound2Opt - RotateFlags and ShiftFlags ARM64 reductions") {
  using namespace FEXCore::IR;

  const auto TestRotateMatrix = [](bool SupportsFlagM) {
    Round2TestEnv Env({.SupportsFlagM = SupportsFlagM, .SupportsFlagM2 = SupportsFlagM, .SupportsAPFLG = false});
    const std::array<OpSize, 4> Sizes {OpSize::i8Bit, OpSize::i16Bit, OpSize::i32Bit, OpSize::i64Bit};

    for (OpSize Sz : Sizes) {
      const unsigned Bits = OpSizeAsBits(Sz);
      for (bool Left : {false, true}) {
        for (bool Preserve : {false, true}) {
          for (uint8_t LiveFlags : {uint8_t {0x1}, uint8_t {0x2}, uint8_t {0x3}}) {
            const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
              auto* Res = Env.EmitLoadInGPR(E, Base, 0);
              auto* Sh = Env.EmitLoadInGPR(E, Base, 1);
              auto* InitNZCV = Env.EmitLoadInGPR(E, Base, 2);
              E._StoreNZCV(InitNZCV);
              auto RF = E._RotateFlags(Sz, Res, Sh, Left);
              RF.first->LiveFlags = LiveFlags;
              RF.first->PreserveOtherFlags = Preserve;
              Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
              Env.EmitStopExit(E);
            });
            const auto Body = SyntheticBody(Code.Disasm);
            INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
            if (SupportsFlagM && Bits >= 32U) {
              CHECK(CountContaining(Body, "rmif ") == (LiveFlags == 0x3 ? 2 : 1));
              CHECK(CountContaining(Body, "mvn ") == ((LiveFlags & 0x2) ? 1 : 0));
              CHECK(CountContaining(Body, "eor ") == ((LiveFlags & 0x1) ? 1 : 0));
            }
            const bool ALUFlags = !Preserve && (!SupportsFlagM || Bits < 32U);
            // The test harness emits exactly one `msr nzcv` for `E._StoreNZCV(InitNZCV)`;
            // RotateFlags itself must emit zero additional `msr nzcv` on dead-other-flags paths.
            if (ALUFlags && LiveFlags == 0x2 && (Left || Bits >= 32U)) {
              CHECK(CountContaining(Body, "rmif ") == 0);
              CHECK(CountContaining(Body, "msr nzcv") == 1);
              CHECK(CountContaining(Body, "cmp ") == 1);
            }
            if (ALUFlags && LiveFlags == 0x1) {
              CHECK(CountContaining(Body, "rmif ") == 0);
              CHECK(CountContaining(Body, "msr nzcv") == 1);
            }
            if (ALUFlags && LiveFlags == 0x3 && (!Left || !SupportsFlagM)) {
              CHECK(CountContaining(Body, "rmif ") == 0);
              CHECK(CountContaining(Body, "msr nzcv") == 1);
              CHECK(CountContaining(Body, "cmn ") == 1);
            }
            if (Preserve && !SupportsFlagM && LiveFlags == 0x3 && !Left) {
              CHECK(CountContaining(Body, "bfi ") == 1);
              CHECK(CountContaining(Body, "#28, #2") == 1);
            }
#endif
            if (Env.CanExec) {
              const uint64_t TopBit = 1ULL << (Bits - 1U);
              const uint64_t NextBit = 1ULL << (Bits - 2U);
              const uint64_t Garbage = Bits < 64U ? (0xDEAD'BEEF'A5A5'0000ULL & ~((1ULL << Bits) - 1ULL)) : 0ULL;
              const std::array<uint64_t, 5> Samples {
                Garbage | 0ULL, Garbage | 1ULL, Garbage | TopBit, Garbage | NextBit, Garbage | TopBit | NextBit | 1ULL,
              };
              for (uint64_t R : Samples) {
                for (uint64_t Sh : {0ULL, 1ULL}) {
                  for (uint32_t InitF : {0U, FLAG_N | FLAG_Z | FLAG_C | FLAG_V, FLAG_N | FLAG_C, FLAG_Z | FLAG_V}) {
                    Env.IO->InGPR[0] = R;
                    Env.IO->InGPR[1] = Sh;
                    Env.IO->InGPR[2] = InitF;
                    Env.RunDirectIR(Code);
                    const uint32_t Got = static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK;
                    if (Sh == 0) {
                      CHECK(Got == InitF);
                      continue;
                    }
                    const uint32_t CF = static_cast<uint32_t>(Left ? (R & 1ULL) : ((R >> (Bits - 1U)) & 1ULL));
                    const uint32_t OF =
                      static_cast<uint32_t>(Left ? (((R >> (Bits - 1U)) ^ R) & 1ULL) : (((R >> (Bits - 1U)) ^ (R >> (Bits - 2U))) & 1ULL));
                    if (LiveFlags & 0x2) {
                      CHECK(((Got & FLAG_C) != 0) == (CF == 0));
                    }
                    if (LiveFlags & 0x1) {
                      CHECK(((Got & FLAG_V) != 0) == (OF != 0));
                    }
                    if (Preserve) {
                      CHECK((Got & (FLAG_N | FLAG_Z)) == (InitF & (FLAG_N | FLAG_Z)));
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  };

  SECTION("RotateFlags FlagM matrix") {
    TestRotateMatrix(true);
  }
  SECTION("RotateFlags non-FlagM matrix") {
    TestRotateMatrix(false);
  }

  SECTION("ShiftFlags C-only InvertCF and non-FlagM narrow V-only") {
    for (bool SupportsFlagM : {true, false}) {
      Round2TestEnv Env({.SupportsFlagM = SupportsFlagM, .SupportsFlagM2 = SupportsFlagM, .SupportsAPFLG = false});
      const auto CodeCOnly = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* Res = Env.EmitLoadInGPR(E, Base, 0);
        auto* Src1 = Env.EmitLoadInGPR(E, Base, 1);
        auto* Src2 = Env.EmitLoadInGPR(E, Base, 2);
        auto SF = E._ShiftFlags(OpSize::i64Bit, Res, Src1, ShiftType::LSR, Src2, Res, /*InvertCF=*/true);
        SF.first->LiveFlags = 0x2; // C only
        Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
        Env.EmitStopExit(E);
      });
      const auto BodyC = SyntheticBody(CodeCOnly.Disasm);
      INFO(JoinLines(BodyC));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(BodyC, "lsl #31") == 1);
      CHECK(CountContaining(BodyC, "rmif ") == 0);
      CHECK(CountContaining(BodyC, "msr nzcv") == 0);
#endif
      if (Env.CanExec) {
        for (uint64_t Src1 : {0ULL, 1ULL, 2ULL, 0x8000'0000'0000'0000ULL, 0xAAAA'AAAA'AAAA'AAAAULL}) {
          for (uint64_t Sh : {1ULL, 2ULL, 63ULL}) {
            Env.IO->InGPR[0] = Src1 >> Sh;
            Env.IO->InGPR[1] = Src1;
            Env.IO->InGPR[2] = Sh;
            Env.RunDirectIR(CodeCOnly);
            const uint32_t Got = static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK;
            const bool LastShiftedOut = ((Src1 >> (Sh - 1ULL)) & 1ULL) != 0;
            CHECK(((Got & FLAG_C) != 0) == !LastShiftedOut);
          }
        }
      }
    }

    // Non-FlagM 8-bit V-only (including SHRD-like non-zero Dst MSB soundness!)
    Round2TestEnv EnvNoFlagM({.SupportsFlagM = false, .SupportsFlagM2 = false, .SupportsAPFLG = false});
    const auto CodeVOnly8 = EnvNoFlagM.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Res = EnvNoFlagM.EmitLoadInGPR(E, Base, 0);
      auto* Src1 = EnvNoFlagM.EmitLoadInGPR(E, Base, 1);
      auto* Src2 = EnvNoFlagM.EmitLoadInGPR(E, Base, 2);
      auto SF = E._ShiftFlags(OpSize::i8Bit, Res, Src1, ShiftType::LSR, Src2, Res, /*InvertCF=*/true);
      SF.first->LiveFlags = 0x1; // V only
      EnvNoFlagM.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      EnvNoFlagM.EmitStopExit(E);
    });
    const auto BodyV8 = SyntheticBody(CodeVOnly8.Disasm);
    INFO(JoinLines(BodyV8));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(BodyV8, "lsl #31") == 1);
    CHECK(CountContaining(BodyV8, "ubfx ") == 0);
    CHECK(CountContaining(BodyV8, "adds ") == 0);
#endif
    if (EnvNoFlagM.CanExec) {
      for (uint64_t Src1 : {0x00ULL, 0x80ULL, 0x7FULL, 0xFFULL}) {
        for (uint64_t Dst : {0x00ULL, 0x80ULL, 0x40ULL, 0xC0ULL}) {
          EnvNoFlagM.IO->InGPR[0] = Dst;
          EnvNoFlagM.IO->InGPR[1] = Src1;
          EnvNoFlagM.IO->InGPR[2] = 1ULL;
          EnvNoFlagM.RunDirectIR(CodeVOnly8);
          const uint32_t Got = static_cast<uint32_t>(EnvNoFlagM.IO->OutGPR[0]) & NZCV_MASK;
          const bool ExpectedV = (((Src1 ^ Dst) >> 7) & 1ULL) != 0;
          CHECK(((Got & FLAG_V) != 0) == ExpectedV);
        }
      }
    }
  }
}

TEST_CASE("ALUConversionRound2Opt - Narrow TestNZ, AndWithFlags, AddNZCV(0), Adc/Sbb, Shifts, Bfi, CSSC Parity") {
  using namespace FEXCore::IR;

  SECTION("APFLG narrow TestNZ and AndWithFlags use 2-insn tst/ands + rmif") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = true});

    const auto CodeTestInline = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      E._TestNZ(OpSize::i8Bit, X, E._InlineConstant(0xC0));
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeTestDead = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto M = E._Constant(0x8000);
      E._TestNZ(OpSize::i16Bit, X, M);
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeAndInline = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto R = E._AndWithFlags(OpSize::i8Bit, X, E._InlineConstant(0xC0));
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStoreOutGPR(E, Base, 1, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeAndDead = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto M = E._Constant(0xF000);
      auto R = E._AndWithFlags(OpSize::i16Bit, X, M);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStoreOutGPR(E, Base, 1, E._LoadNZCV());
      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeTestInline.Disasm), "tst ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeTestInline.Disasm), "rmif ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeTestInline.Disasm), "and ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeTestDead.Disasm), "tst ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeTestDead.Disasm), "rmif ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeTestDead.Disasm), "and ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeAndInline.Disasm), "ands ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAndInline.Disasm), "rmif ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAndInline.Disasm), "tst ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeAndDead.Disasm), "ands ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAndDead.Disasm), "rmif ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAndDead.Disasm), "tst ") == 0);
#endif
    if (Env.CanExec) {
      for (uint64_t X : {0xFFFF'FF00ULL, 0xFFFF'FF40ULL, 0xFFFF'FF80ULL, 0xFFFF'FFC0ULL}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(CodeTestInline);
        const uint32_t GotT = static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK;
        const uint8_t Masked8 = static_cast<uint8_t>(X & 0xC0U);
        const uint32_t ExpT = (Masked8 == 0 ? FLAG_Z : 0U) | ((Masked8 & 0x80U) ? FLAG_N : 0U);
        CHECK(GotT == ExpT);

        Env.RunDirectIR(CodeAndInline);
        CHECK((Env.IO->OutGPR[0] & 0xFFU) == Masked8);
        CHECK((static_cast<uint32_t>(Env.IO->OutGPR[1]) & NZCV_MASK) == ExpT);
      }
      for (uint64_t X : {0xFFFF'0000ULL, 0xFFFF'7000ULL, 0xFFFF'8000ULL, 0xFFFF'F000ULL}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(CodeTestDead);
        const uint32_t GotT = static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK;
        const uint16_t M16 = static_cast<uint16_t>(X & 0x8000U);
        CHECK(GotT == ((M16 == 0 ? FLAG_Z : 0U) | ((M16 & 0x8000U) ? FLAG_N : 0U)));

        Env.RunDirectIR(CodeAndDead);
        const uint16_t A16 = static_cast<uint16_t>(X & 0xF000U);
        CHECK((Env.IO->OutGPR[0] & 0xFFFFU) == A16);
        CHECK((static_cast<uint32_t>(Env.IO->OutGPR[1]) & NZCV_MASK) == ((A16 == 0 ? FLAG_Z : 0U) | ((A16 & 0x8000U) ? FLAG_N : 0U)));
      }
    }
  }

  SECTION("Narrow AddNZCV(0) single cmn vs SubNZCV(0) soundness guard and TestNZ(0xFF) skip-and") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = false});

    const auto CodeAdd8Zero = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto Z = E._Constant(0);
      E._AddNZCV(OpSize::i8Bit, X, Z);
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeSub8Zero = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto Z = E._Constant(0);
      E._SubNZCV(OpSize::i8Bit, X, Z);
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeTestFull8 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      E._TestNZ(OpSize::i8Bit, X, E._InlineConstant(0xFF));
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeAdd8Zero.Disasm), "cmn wzr,") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAdd8Zero.Disasm), "lsl w") == 0);
    // Soundness guard: SubNZCV(x, 0) sets C=1, so MUST NOT fold to cmn wzr.
    CHECK(CountContaining(SyntheticBody(CodeSub8Zero.Disasm), "cmp ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeSub8Zero.Disasm), "cmn ") == 0);
    // TestNZ(i8, x, 0xFF) skips redundant `and`.
    CHECK(CountContaining(SyntheticBody(CodeTestFull8.Disasm), "and ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeTestFull8.Disasm), "cmn wzr,") == 1);
#endif
    if (Env.CanExec) {
      for (uint64_t X : {0xABCD'0000ULL, 0xABCD'007FULL, 0xABCD'0080ULL, 0xABCD'00FFULL}) {
        const uint8_t B = static_cast<uint8_t>(X);
        const uint32_t ExpAdd = (B == 0 ? FLAG_Z : 0U) | ((B & 0x80U) ? FLAG_N : 0U);
        const uint32_t ExpSub = ExpAdd | FLAG_C;
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(CodeAdd8Zero);
        CHECK((static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK) == ExpAdd);
        Env.RunDirectIR(CodeSub8Zero);
        CHECK((static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK) == ExpSub);
        Env.RunDirectIR(CodeTestFull8);
        CHECK((static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK) == ExpAdd);
      }
    }
  }

  SECTION("Adc/Sbb dead constant 0 and -1 fusion + APFLG AF safety guard + AdcZero") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = false});

    const auto CodeAdcM1 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto* InitF = Env.EmitLoadInGPR(E, Base, 1);
      E._StoreNZCV(InitF);
      auto M1 = E._Constant(~0ULL);
      auto R = E._AdcWithFlags(OpSize::i64Bit, X, M1);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStoreOutGPR(E, Base, 1, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeSbbM1 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto* InitF = Env.EmitLoadInGPR(E, Base, 1);
      E._StoreNZCV(InitF);
      auto M1 = E._Constant(~0ULL);
      auto R = E._SbbWithFlags(OpSize::i64Bit, X, M1);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStoreOutGPR(E, Base, 1, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    const auto CodeAdcZero0 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* InitF = Env.EmitLoadInGPR(E, Base, 0);
      E._StoreNZCV(InitF);
      auto Z = E._Constant(0);
      auto R = E._AdcZero(OpSize::i64Bit, Z);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto CodeAdcZeroM1 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* InitF = Env.EmitLoadInGPR(E, Base, 0);
      E._StoreNZCV(InitF);
      auto M1 = E._Constant(~0ULL);
      auto R = E._AdcZero(OpSize::i64Bit, M1);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeAdcM1.Disasm), "sbcs ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAdcM1.Disasm), "xzr") == 1);
    CHECK(CountContaining(SyntheticBody(CodeSbbM1.Disasm), "adcs ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeSbbM1.Disasm), "xzr") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAdcZero0.Disasm), "cset ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAdcZeroM1.Disasm), "csetm ") == 1);
#endif
    if (Env.CanExec) {
      for (uint64_t X : {0ULL, 1ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0000ULL, ~0ULL}) {
        for (uint32_t CIn : {0U, 1U}) {
          Env.IO->InGPR[0] = X;
          Env.IO->InGPR[1] = CIn ? FLAG_C : 0U;
          Env.RunDirectIR(CodeAdcM1);
          const unsigned __int128 SumAdc = static_cast<unsigned __int128>(X) + (~0ULL) + CIn;
          const uint64_t ResAdc = static_cast<uint64_t>(SumAdc);
          CHECK(Env.IO->OutGPR[0] == ResAdc);
          uint32_t ExpAdcF = (ResAdc >> 63 ? FLAG_N : 0U) | (ResAdc == 0 ? FLAG_Z : 0U) | ((SumAdc >> 64) ? FLAG_C : 0U) |
                             ((((~(X ^ ~0ULL)) & (X ^ ResAdc)) >> 63) ? FLAG_V : 0U);
          CHECK((static_cast<uint32_t>(Env.IO->OutGPR[1]) & NZCV_MASK) == ExpAdcF);

          Env.RunDirectIR(CodeSbbM1);
          const unsigned __int128 SumSbb = static_cast<unsigned __int128>(X) + 0ULL + CIn;
          const uint64_t ResSbb = static_cast<uint64_t>(SumSbb);
          CHECK(Env.IO->OutGPR[0] == ResSbb);
          uint32_t ExpSbbF = (ResSbb >> 63 ? FLAG_N : 0U) | (ResSbb == 0 ? FLAG_Z : 0U) | ((SumSbb >> 64) ? FLAG_C : 0U) |
                             ((((~(X ^ 0ULL)) & (X ^ ResSbb)) >> 63) ? FLAG_V : 0U);
          CHECK((static_cast<uint32_t>(Env.IO->OutGPR[1]) & NZCV_MASK) == ExpSbbF);
        }
      }
      for (uint32_t CIn : {0U, 1U}) {
        Env.IO->InGPR[0] = CIn ? FLAG_C : 0U;
        Env.RunDirectIR(CodeAdcZero0);
        CHECK(Env.IO->OutGPR[0] == (CIn ? 0ULL : 1ULL));
        Env.RunDirectIR(CodeAdcZeroM1);
        CHECK(Env.IO->OutGPR[0] == (CIn ? ~0ULL : 0ULL));
      }
    }

    // APFLG safety guard: AdcWithFlags(x, -1) MUST NOT flip to sbcs (AF differs under APFLG).
    Round2TestEnv EnvAPFLG({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = true});
    const auto CodeAdcM1APFLG = EnvAPFLG.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = EnvAPFLG.EmitLoadInGPR(E, Base, 0);
      auto M1 = E._Constant(~0ULL);
      auto R = E._AdcWithFlags(OpSize::i64Bit, X, M1);
      EnvAPFLG.EmitStoreOutGPR(E, Base, 0, R);
      EnvAPFLG.EmitStopExit(E);
    });
    const auto CodeAdcNonFlagsM1APFLG = EnvAPFLG.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = EnvAPFLG.EmitLoadInGPR(E, Base, 0);
      auto M1 = E._Constant(~0ULL);
      auto R = E._Adc(OpSize::i64Bit, X, M1);
      EnvAPFLG.EmitStoreOutGPR(E, Base, 0, R);
      EnvAPFLG.EmitStopExit(E);
    });
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeAdcM1APFLG.Disasm), "adcs ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeAdcM1APFLG.Disasm), "sbcs ") == 0);
    // Non-flag Adc(x, -1) still safely fuses to sbc x, xzr even under APFLG.
    CHECK(CountContaining(SyntheticBody(CodeAdcNonFlagsM1APFLG.Disasm), "sbc ") == 1);
#endif
  }

  SECTION("Shifted/Extended ALU, CondAdd/SubNZCV, NZCVSelectIncrement, Bfi Dst==Src, and CSSC Parity") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = false});

    // SubShift(0, y, LSL, 3) -> sub dst, xzr, y, lsl #3
    const auto CodeSubSh0 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Y = Env.EmitLoadInGPR(E, Base, 0);
      auto Z = E._Constant(0);
      auto R = E._SubShift(OpSize::i64Bit, Z, Y, ShiftType::LSL, 3);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    // SubExtNZCV(0, y, SXTB) soundness guard: MUST NOT emit `cmp sp, ...`!
    const auto CodeSubExt0 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Y = Env.EmitLoadInGPR(E, Base, 0);
      auto Z = E._Constant(0);
      E._SubExtNZCV(OpSize::i64Bit, Z, Y, OpSize::i8Bit, true);
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    // SubExtNZCV(x, -5, SXTB) -> cmn x, #5
    const auto CodeSubExtConst = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(0xFBULL); // int8_t(-5)
      E._SubExtNZCV(OpSize::i64Bit, X, C, OpSize::i8Bit, true);
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    // CondSubNZCV(x, 7) -> ccmp x, #7
    const auto CodeCondSub = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto* InitF = Env.EmitLoadInGPR(E, Base, 1);
      E._StoreNZCV(InitF);
      auto C = E._Constant(7);
      E._CondSubNZCV(OpSize::i64Bit, X, C, CondClass::EQ, 0x4);
      Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      Env.EmitStopExit(E);
    });
    // NZCVSelectIncrement(0, 0, EQ) -> cset ne
    const auto CodeSelInc = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* InitF = Env.EmitLoadInGPR(E, Base, 0);
      E._StoreNZCV(InitF);
      auto Z = E._Constant(0);
      auto R = E._NZCVSelectIncrement(OpSize::i64Bit, CondClass::EQ, Z, E._InlineConstant(0));
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    // Bfi SrcIsConst with forced Dst == ConstReg (4-insn shuffle -> 2-insn and + orr!)
    OrderedNode* BfiConst {};
    OrderedNode* BfiNode {};
    const auto CodeBfiAlias = Env.CompileDirectIR(
      [&](IREmitter& E, OrderedNode* Base) {
        auto* DestIn = Env.EmitLoadInGPR(E, Base, 0);
        BfiConst = E._Constant(0x0FULL); // 4-bit field inside 8-bit width: 0x0F << 8 == 0x0F00 (logical imm!)
        BfiNode = E._Bfi(OpSize::i64Bit, 8, 8, DestIn, BfiConst);
        Env.EmitStoreOutGPR(E, Base, 0, BfiNode);
        Env.EmitStopExit(E);
      },
      [&](IREmitter& E) {
        const auto ConstReg = PhysicalRegister(BfiConst);
        BfiNode->Reg = ConstReg.Raw;
        auto View = E.ViewIR();
        for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
          for (auto [Node, Op] : View.GetCode(BlockNode)) {
            if (Op->Op == OP_STOREMEM) {
              OrderedNodeWrapper Arg = OrderedNodeWrapper::FromImmediate(ConstReg.Raw);
              if (Op->Args[0].HasKill()) {
                Arg.SetKill();
              }
              Op->Args[0] = Arg;
            }
          }
        }
      });

#ifdef VIXL_DISASSEMBLER
    // `sub xD, xzr, xS, lsl #3` disassembles as the ARM64 alias `neg xD, xS, lsl #3`.
    CHECK(CountContaining(SyntheticBody(CodeSubSh0.Disasm), "neg ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeSubSh0.Disasm), "lsl #3") == 1);
    CHECK(CountContaining(SyntheticBody(CodeSubSh0.Disasm), "mov ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeSubExt0.Disasm), "sp") == 0);
    CHECK(CountContaining(SyntheticBody(CodeSubExtConst.Disasm), "cmn ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeCondSub.Disasm), "ccmp ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeCondSub.Disasm), "#0x7") == 1);
    CHECK(CountContaining(SyntheticBody(CodeSelInc.Disasm), "cset ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeBfiAlias.Disasm), "and ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeBfiAlias.Disasm), "orr ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeBfiAlias.Disasm), "bfi ") == 0);
#endif
    if (Env.CanExec) {
      Env.IO->InGPR[0] = 9;
      Env.RunDirectIR(CodeSubSh0);
      CHECK(Env.IO->OutGPR[0] == static_cast<uint64_t>(-72LL));

      // SubExtNZCV(0, -1, SXTB): 0 - (-1) = +1 -> N=0, Z=0, C=0, V=0
      Env.IO->InGPR[0] = 0xFFULL;
      Env.RunDirectIR(CodeSubExt0);
      CHECK((static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK) == 0U);

      // SubExtNZCV(-5, -5, SXTB): -5 - (-5) = 0 -> Z=1, C=1
      Env.IO->InGPR[0] = static_cast<uint64_t>(-5LL);
      Env.RunDirectIR(CodeSubExtConst);
      CHECK((static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK) == (FLAG_Z | FLAG_C));

      Env.IO->InGPR[0] = 7;
      Env.IO->InGPR[1] = FLAG_Z;
      Env.RunDirectIR(CodeCondSub);
      CHECK((static_cast<uint32_t>(Env.IO->OutGPR[0]) & NZCV_MASK) == (FLAG_Z | FLAG_C));

      Env.IO->InGPR[0] = FLAG_Z;
      Env.RunDirectIR(CodeSelInc);
      CHECK(Env.IO->OutGPR[0] == 0ULL);
      Env.IO->InGPR[0] = 0;
      Env.RunDirectIR(CodeSelInc);
      CHECK(Env.IO->OutGPR[0] == 1ULL);

      Env.IO->InGPR[0] = 0x1234'5678'9ABC'DEF0ULL;
      Env.RunDirectIR(CodeBfiAlias);
      CHECK(Env.IO->OutGPR[0] == 0x1234'5678'9ABC'0FF0ULL);
    }

    // CSSC Parity(!Invert) -> uxtb + cnt (2 insns vs 3)
    Round2TestEnv EnvCSSC({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsCSSC = true});
    const auto CodeParity = EnvCSSC.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = EnvCSSC.EmitLoadInGPR(E, Base, 0);
      auto R = E._Parity(X, /*Mask=*/true, /*Invert=*/false);
      EnvCSSC.EmitStoreOutGPR(E, Base, 0, R);
      EnvCSSC.EmitStopExit(E);
    });
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeParity.Disasm), "uxtb ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeParity.Disasm), "cnt ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeParity.Disasm), "eor ") == 0);
#endif
    if (EnvCSSC.CanExec) {
      for (uint32_t b = 0; b < 256; ++b) {
        EnvCSSC.IO->InGPR[0] = 0xDEAD'BE00ULL | b;
        EnvCSSC.RunDirectIR(CodeParity);
        CHECK(EnvCSSC.IO->OutGPR[0] == static_cast<uint64_t>(std::popcount(b) & 1));
      }
    }
  }
}

TEST_CASE("ALUConversionRound2Opt - ConversionOps Round-2 ARM64 optimizations") {
  using namespace FEXCore::IR;

  SECTION("Float_FromGPR_S dead-constant fusion (0 -> movi, [-31..31] -> fmov, +/-32 negative guard)") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true});

    // Zero -> movi d, #0
    const auto CodeZeroF64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto Z = E._Constant(0);
      auto F = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i64Bit, Z);
      Env.EmitStoreOutVec(E, Base, 0, F);
      Env.EmitStopExit(E);
    });
    // Signed int32 (-1 == 0xFFFF'FFFF) -> fmov s, #-1.0
    const auto CodeNeg1F32 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto C = E._Constant(0x0000'0000'FFFF'FFFFULL);
      auto F = E._Float_FromGPR_S(OpSize::i32Bit, OpSize::i32Bit, C);
      Env.EmitStoreOutVec(E, Base, 0, F);
      Env.EmitStopExit(E);
    });
    // Signed int64 (+31) -> fmov d, #31.0
    const auto Code31F64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto C = E._Constant(31);
      auto F = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i64Bit, C);
      Env.EmitStoreOutVec(E, Base, 0, F);
      Env.EmitStopExit(E);
    });
    // Negative guard: +32 is NOT an ARM64 FP8 immediate -> MUST keep scvtf!
    const auto Code32F64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto C = E._Constant(32);
      auto F = E._Float_FromGPR_S(OpSize::i64Bit, OpSize::i64Bit, C);
      Env.EmitStoreOutVec(E, Base, 0, F);
      Env.EmitStopExit(E);
    });

#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeZeroF64.Disasm), "movi ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeZeroF64.Disasm), "scvtf ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeNeg1F32.Disasm), "fmov s") == 1);
    CHECK(CountContaining(SyntheticBody(CodeNeg1F32.Disasm), "scvtf ") == 0);
    CHECK(CountContaining(SyntheticBody(Code31F64.Disasm), "fmov d") == 1);
    CHECK(CountContaining(SyntheticBody(Code31F64.Disasm), "scvtf ") == 0);
    CHECK(CountContaining(SyntheticBody(Code32F64.Disasm), "scvtf ") == 1);
#endif
    if (Env.CanExec) {
      Env.RunDirectIR(CodeZeroF64);
      CHECK(Env.IO->OutVec[0][0] == 0ULL);
      CHECK(Env.IO->OutVec[0][1] == 0ULL);

      Env.RunDirectIR(CodeNeg1F32);
      float F32 {};
      std::memcpy(&F32, Env.IO->OutVec[0].data(), 4);
      CHECK(F32 == -1.0f);

      Env.RunDirectIR(Code31F64);
      double F64 {};
      std::memcpy(&F64, Env.IO->OutVec[0].data(), 8);
      CHECK(F64 == 31.0);

      Env.RunDirectIR(Code32F64);
      std::memcpy(&F64, Env.IO->OutVec[0].data(), 8);
      CHECK(F64 == 32.0);
    }
  }

  SECTION("Float_F64ToIWithMode dead-constant RoundMode collapses 10-insn branch tree to 1 frint*") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true});
    const std::array<std::pair<uint64_t, const char*>, 4> Modes {{
      {0, "frintn "},
      {1, "frintm "},
      {2, "frintp "},
      {3, "frintz "},
    }};
    for (auto [Mode, Mnem] : Modes) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* V = Env.EmitLoadInVec(E, Base, 0);
        auto M = E._Constant(Mode);
        auto R = E._Float_F64ToIWithMode(V, M);
        Env.EmitStoreOutVec(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, Mnem) == 1);
      CHECK(CountContaining(Body, "tbz ") == 0);
#endif
      if (Env.CanExec) {
        for (double In : {-2.5, -1.7, -0.5, 0.5, 1.3, 2.5}) {
          std::memcpy(Env.IO->InVec[0].data(), &In, 8);
          Env.RunDirectIR(Code);
          double Out {};
          std::memcpy(&Out, Env.IO->OutVec[0].data(), 8);
          double Exp {};
          switch (Mode) {
          case 0: Exp = std::nearbyint(In); break;
          case 1: Exp = std::floor(In); break;
          case 2: Exp = std::ceil(In); break;
          case 3: Exp = std::trunc(In); break;
          }
          CHECK(Out == Exp);
        }
      }
    }
  }

  SECTION("VLoadTwoGPRs AdvSIMD immediate fusion and VInsGPR 128-bit lane-0 zero") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true});

    // Lower = 0 -> movi #0 + fmov d[1] (no `fmov d, xzr`)
    const auto CodeLo0 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Hi = Env.EmitLoadInGPR(E, Base, 0);
      auto Z = E._Constant(0);
      auto V = E._VLoadTwoGPRs(Z, Hi);
      Env.EmitStoreOutVec(E, Base, 0, V);
      Env.EmitStopExit(E);
    });
    // Lower = FP64 1.5 -> fmov d, #1.5 + fmov d[1], Hi
    const uint64_t Bits1_5 = std::bit_cast<uint64_t>(1.5);
    const auto CodeLoFP = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Hi = Env.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(Bits1_5);
      auto V = E._VLoadTwoGPRs(C, Hi);
      Env.EmitStoreOutVec(E, Base, 0, V);
      Env.EmitStopExit(E);
    });
    // Upper = Movi64 (0x00FF'00FF'00FF'00FF) -> movi.2d + ins d[0], Lo
    constexpr uint64_t Movi64Pat = 0x00FF'00FF'00FF'00FFULL;
    const auto CodeHiMovi = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Lo = Env.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(Movi64Pat);
      auto V = E._VLoadTwoGPRs(Lo, C);
      Env.EmitStoreOutVec(E, Base, 0, V);
      Env.EmitStopExit(E);
    });
    // VCastFromGPR(i32Bit) with multi-insn 64-bit constant whose low 32 bits fit 1 insn
    constexpr uint64_t WideConst = 0x1234'5678'00AB'0000ULL;
    const auto CodeCast32 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto C = E._Constant(WideConst);
      auto V = E._VCastFromGPR(OpSize::i32Bit, OpSize::i32Bit, C);
      Env.EmitStoreOutVec(E, Base, 0, V);
      Env.EmitStopExit(E);
    });
    // VInsGPR(128, i64, idx=0, vec, 0) with Dst != DestVector -> movi #0 + ins vD.d[1], vS.d[1]
    OrderedNode* VecInNode {};
    OrderedNode* VInsNode {};
    const auto CodeIns0 = Env.CompileDirectIR(
      [&](IREmitter& E, OrderedNode* Base) {
        VecInNode = Env.EmitLoadInVec(E, Base, 0);
        auto Z = E._Constant(0);
        VInsNode = E._VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 0, VecInNode, Z);
        Env.EmitStoreOutVec(E, Base, 0, VInsNode);
        Env.EmitStopExit(E);
      },
      [&](IREmitter& E) {
        const auto InReg = PhysicalRegister(VecInNode);
        const PhysicalRegister DiffReg(RegClass::FPR, (InReg.Reg + 1U) & 7U);
        VInsNode->Reg = DiffReg.Raw;
        auto View = E.ViewIR();
        for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
          for (auto [Node, Op] : View.GetCode(BlockNode)) {
            if (Op->Op == OP_STOREMEM) {
              OrderedNodeWrapper Arg = OrderedNodeWrapper::FromImmediate(DiffReg.Raw);
              if (Op->Args[0].HasKill()) {
                Arg.SetKill();
              }
              Op->Args[0] = Arg;
            }
          }
        }
      });

#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeLo0.Disasm), "movi ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeLo0.Disasm), "xzr") == 0);
    CHECK(CountContaining(SyntheticBody(CodeLoFP.Disasm), "fmov d") >= 1);
    CHECK(CountContaining(SyntheticBody(CodeLoFP.Disasm), "movk ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeHiMovi.Disasm), "movi ") == 1);
    // `ins vD.d[0], xN` disassembles as the ARM64 alias `mov vD.d[0], xN`.
    CHECK(CountContaining(SyntheticBody(CodeHiMovi.Disasm), ".d[0], x") == 1);
    CHECK(CountContaining(SyntheticBody(CodeHiMovi.Disasm), "movk ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeCast32.Disasm), "movk ") == 0);
    CHECK(CountContaining(SyntheticBody(CodeIns0.Disasm), "movi ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeIns0.Disasm), "xzr") == 0);
#endif
    if (Env.CanExec) {
      Env.IO->InGPR[0] = 0x1122'3344'5566'7788ULL;
      Env.RunDirectIR(CodeLo0);
      CHECK(Env.IO->OutVec[0][0] == 0ULL);
      CHECK(Env.IO->OutVec[0][1] == 0x1122'3344'5566'7788ULL);

      Env.RunDirectIR(CodeLoFP);
      CHECK(Env.IO->OutVec[0][0] == Bits1_5);
      CHECK(Env.IO->OutVec[0][1] == 0x1122'3344'5566'7788ULL);

      Env.RunDirectIR(CodeHiMovi);
      CHECK(Env.IO->OutVec[0][0] == 0x1122'3344'5566'7788ULL);
      CHECK(Env.IO->OutVec[0][1] == Movi64Pat);

      Env.RunDirectIR(CodeCast32);
      CHECK(Env.IO->OutVec[0][0] == 0x00AB'0000ULL);
      CHECK(Env.IO->OutVec[0][1] == 0ULL);

      Env.IO->InVec[0] = {0xAAAA'BBBB'CCCC'DDDDULL, 0x1234'5678'9ABC'DEF0ULL};
      Env.RunDirectIR(CodeIns0);
      CHECK(Env.IO->OutVec[0][0] == 0ULL);
      CHECK(Env.IO->OutVec[0][1] == 0x1234'5678'9ABC'DEF0ULL);
    }
  }

  SECTION("SVE256 VDupFromGPR dead-constant fusion (dup/fdup/dupm) and VInsGPR(256) zero-lane AdvSIMD move") {
    Round2TestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsSVE128 = true, .SupportsSVE256 = true});

    struct DupCase {
      OpSize ElemSize;
      uint64_t Val;
      const char* ExpectedMnem;
    };
    const std::array<DupCase, 8> Cases {{
      {OpSize::i8Bit, 0xABULL, "mov z"},
      {OpSize::i16Bit, 0x1200ULL, "mov z"},
      {OpSize::i16Bit, 0x03C0ULL, "mov z"},
      {OpSize::i32Bit, static_cast<uint64_t>(static_cast<uint32_t>(-42)), "mov z"},
      {OpSize::i32Bit, std::bit_cast<uint32_t>(1.5f), "fmov z"},
      {OpSize::i32Bit, 0x00FF'FC00ULL, "mov z"},
      {OpSize::i64Bit, std::bit_cast<uint64_t>(-2.5), "fmov z"},
      {OpSize::i64Bit, 0x0000'FFFF'FFFF'0000ULL, "mov z"},
    }};

    for (const auto& C : Cases) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto K = E._Constant(C.Val);
        auto V = E._VDupFromGPR(OpSize::i256Bit, C.ElemSize, K);
        Env.EmitStoreOutVec256(E, Base, 0, V);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "dup ") == 0);
      CHECK(CountContaining(Body, C.ExpectedMnem) >= 1);
#endif
      if (Env.CanExec) {
        Env.RunDirectIR(Code);
        const unsigned ElemBytes = OpSizeToSize(C.ElemSize);
        const uint8_t* OutBytes = reinterpret_cast<const uint8_t*>(Env.IO->OutVec256[0].data());
        for (unsigned Off = 0; Off < 32U; Off += ElemBytes) {
          uint64_t Lane = 0;
          std::memcpy(&Lane, OutBytes + Off, ElemBytes);
          const uint64_t ElemMask = ElemBytes == 8U ? ~0ULL : ((1ULL << (ElemBytes * 8U)) - 1ULL);
          CHECK(Lane == (C.Val & ElemMask));
        }
      }
    }

    // SVE256 VInsGPR lane 1 and lane 3 with zero constant -> AdvSIMD mov d, d (no `ins ..., xzr`)
    for (uint8_t LaneIdx : {uint8_t {1}, uint8_t {3}}) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* VIn = Env.EmitLoadInVec256(E, Base, 0);
        auto Z = E._Constant(0);
        auto VOut = E._VInsGPR(OpSize::i256Bit, OpSize::i64Bit, LaneIdx, VIn, Z);
        Env.EmitStoreOutVec256(E, Base, 0, VOut);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "ins ") == 0);
      CHECK(CountContaining(Body, ".8b") == 1);
#endif
      if (Env.CanExec) {
        Env.IO->InVec256[0] = {0x1111'1111'1111'1111ULL, 0x2222'2222'2222'2222ULL, 0x3333'3333'3333'3333ULL, 0x4444'4444'4444'4444ULL};
        Env.RunDirectIR(Code);
        for (uint8_t i = 0; i < 4; ++i) {
          CHECK(Env.IO->OutVec256[0][i] == (i == LaneIdx ? 0ULL : Env.IO->InVec256[0][i]));
        }
      }
    }
  }
}
