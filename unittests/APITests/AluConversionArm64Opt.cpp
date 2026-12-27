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
#include <initializer_list>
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
  bool SupportsBF16 {true};
  bool SupportsSVE128 {false};
  bool SupportsSVE256 {false};
  bool SupportsFRINTTS {true};
};

struct alignas(32) ScratchIO {
  std::array<uint64_t, 8> InGPR {};
  std::array<uint64_t, 8> OutGPR {};
  std::array<std::array<uint64_t, 2>, 4> InVec {};
  std::array<std::array<uint64_t, 2>, 4> OutVec {};
};

struct OptTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  ScratchIO* IO {};
  uint64_t StopRIP {};
  uint64_t NextSyntheticRIP {0x0000'5000'0000'1000ULL};

  static constexpr size_t CodeBufSize = 16384;
  static constexpr size_t StackBufSize = 16384;

  explicit OptTestEnv(HostCfg Cfg = {}, bool EnableExec = true, bool EnableDisasm = true) {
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
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExec ? "0" : "1");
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

#if !defined(VIXL_SIMULATOR)
    if (EnableExec) {
      HF.SupportsFlagM = Cfg.SupportsFlagM && HF.SupportsFlagM;
      HF.SupportsFlagM2 = Cfg.SupportsFlagM2 && HF.SupportsFlagM2;
      HF.SupportsAPFLG = Cfg.SupportsAPFLG && HF.SupportsAPFLG;
      HF.SupportsCSSC = Cfg.SupportsCSSC && HF.SupportsCSSC;
      HF.SupportsBF16 = Cfg.SupportsBF16 && HF.SupportsBF16;
      HF.SupportsFRINTTS = Cfg.SupportsFRINTTS && HF.SupportsFRINTTS;
      HF.ProcessFeatures.SupportsSVE256 = Cfg.SupportsSVE256 && HF.SupportsSVE256();
      HF.ProcessFeatures.SupportsSVE128 = (Cfg.SupportsSVE128 || Cfg.SupportsSVE256) && HF.SupportsSVE128();
      if (!HF.SupportsSVE()) {
        HF.SVEVectorLengthInBytes = 0;
      }
    } else
#endif
    {
      HF.SupportsFlagM = Cfg.SupportsFlagM;
      HF.SupportsFlagM2 = Cfg.SupportsFlagM2;
      HF.SupportsAPFLG = Cfg.SupportsAPFLG;
      HF.SupportsCSSC = Cfg.SupportsCSSC;
      HF.SupportsBF16 = Cfg.SupportsBF16;
      HF.SupportsFRINTTS = Cfg.SupportsFRINTTS;
      HF.ProcessFeatures.SupportsSVE256 = Cfg.SupportsSVE256;
      HF.ProcessFeatures.SupportsSVE128 = Cfg.SupportsSVE128 || Cfg.SupportsSVE256;
      HF.SVEVectorLengthInBytes = Cfg.SupportsSVE256 ? 32 : (Cfg.SupportsSVE128 ? 16 : 0);
    }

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

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    StackBuf =
      static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    REQUIRE(StackBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(StackBuf, 0, StackBufSize);
    IO = reinterpret_cast<ScratchIO*>(StackBuf);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }

    StopRIP = reinterpret_cast<uint64_t>(StackBuf) + StackBufSize - 64;
    RegisterStopMapping();
  }

  void RegisterStopMapping() {
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    auto WLk = Cache->AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {StopRIP & FEXCore::Utils::FEX_PAGE_MASK};
    Cache->Shared->AddBlockMapping(StopRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
  }

  ~OptTestEnv() {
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
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  fextl::vector<fextl::string> CompileGuestBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto lk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    RegisterStopMapping();
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    if (Capture.has_value()) {
      Capture->Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, reinterpret_cast<uint64_t>(CodeBuf), 0);
    return {};
  }

  void ResetForExec(uint64_t EntryRIP) {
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
    Frame->State.rip = EntryRIP;
  }

  void RunGuestLoaded() {
    const uint64_t StartRIP = reinterpret_cast<uint64_t>(CodeBuf);
    CTX->ExecuteThread(Thread);
    REQUIRE((Thread->CurrentFrame->State.rip == StartRIP || Thread->CurrentFrame->State.rip == StopRIP));
  }

  struct CompiledIR {
    uint64_t EntryRIP {};
    fextl::vector<fextl::string> Disasm;
  };

  // Builds a single- or multi-block IR function, runs RA (with optional post-RA tweak callback
  // for forcing exact Dst==Src / GPRFixed aliasing), emits ARM64 machine code via EmitJITCode,
  // registers EntryRIP in LookupCache, and returns captured disassembly.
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
    ResetForExec(Block.EntryRIP);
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

  void EmitStopExit(FEXCore::IR::IREmitter& E) {
    E._ExitFunction(FEXCore::IR::OpSize::i64Bit, E._InlineConstant(StopRIP), FEXCore::IR::BranchHint::None, E.Invalid(), E.Invalid());
  }
};

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  const auto PopIdx = FindFirstContaining(Lines, ", [x8], #8");
  if (!PopIdx.has_value()) {
    return Lines;
  }
  return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(*PopIdx));
}

// Extract lines inside a synthetic IR block, stripping the BasePtr load at index 0 and trailing exit branch.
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

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
constexpr uint32_t NZCV_MASK = 0xF000'0000U;

uint32_t ComputeAddNZCV32(uint32_t A, uint32_t B) {
  const uint64_t Sum = static_cast<uint64_t>(A) + static_cast<uint64_t>(B);
  const uint32_t Res = static_cast<uint32_t>(Sum);
  uint32_t F = 0;
  if (Res >> 31) {
    F |= 1U << 31;
  }
  if (Res == 0) {
    F |= 1U << 30;
  }
  if (Sum >> 32) {
    F |= 1U << 29;
  }
  if (((~(A ^ B)) & (A ^ Res)) >> 31) {
    F |= 1U << 28;
  }
  return F;
}

uint32_t ComputeSubNZCV32(uint32_t A, uint32_t B) {
  const uint32_t Res = A - B;
  uint32_t F = 0;
  if (Res >> 31) {
    F |= 1U << 31;
  }
  if (Res == 0) {
    F |= 1U << 30;
  }
  if (A >= B) {
    F |= 1U << 29;
  }
  if (((A ^ B) & (A ^ Res)) >> 31) {
    F |= 1U << 28;
  }
  return F;
}

uint32_t ComputeAddNZCV64(uint64_t A, uint64_t B) {
  const uint64_t Res = A + B;
  uint32_t F = 0;
  if (Res >> 63) {
    F |= 1U << 31;
  }
  if (Res == 0) {
    F |= 1U << 30;
  }
  if (Res < A) {
    F |= 1U << 29;
  }
  if (((~(A ^ B)) & (A ^ Res)) >> 63) {
    F |= 1U << 28;
  }
  return F;
}

uint32_t ComputeSubNZCV64(uint64_t A, uint64_t B) {
  const uint64_t Res = A - B;
  uint32_t F = 0;
  if (Res >> 63) {
    F |= 1U << 31;
  }
  if (Res == 0) {
    F |= 1U << 30;
  }
  if (A >= B) {
    F |= 1U << 29;
  }
  if (((A ^ B) & (A ^ Res)) >> 63) {
    F |= 1U << 28;
  }
  return F;
}

uint32_t ComputeAddNZCV16(uint16_t A, uint16_t B) {
  const uint32_t Sum = static_cast<uint32_t>(A) + static_cast<uint32_t>(B);
  const uint16_t Res = static_cast<uint16_t>(Sum);
  uint32_t F = 0;
  if (Res >> 15) {
    F |= 1U << 31;
  }
  if (Res == 0) {
    F |= 1U << 30;
  }
  if (Sum >> 16) {
    F |= 1U << 29;
  }
  if (((~(A ^ B)) & (A ^ Res)) >> 15) {
    F |= 1U << 28;
  }
  return F;
}

uint32_t ComputeSubNZCV16(uint16_t A, uint16_t B) {
  const uint16_t Res = static_cast<uint16_t>(A - B);
  uint32_t F = 0;
  if (Res >> 15) {
    F |= 1U << 31;
  }
  if (Res == 0) {
    F |= 1U << 30;
  }
  if (A >= B) {
    F |= 1U << 29;
  }
  if (((A ^ B) & (A ^ Res)) >> 15) {
    F |= 1U << 28;
  }
  return F;
}

uint16_t F32ToBF16RNE(float V) {
  const uint32_t Bits = std::bit_cast<uint32_t>(V);
  if ((Bits & 0x7FFF'FFFFU) > 0x7F80'0000U) {
    return static_cast<uint16_t>((Bits >> 16) | 0x0040U);
  }
  const uint32_t Bias = 0x7FFFU + ((Bits >> 16) & 1U);
  return static_cast<uint16_t>((Bits + Bias) >> 16);
}

int32_t ExpectedAdvSIMDF64ToI32(double V, FEXCore::IR::RoundMode Mode) {
  if (std::isnan(V)) {
    return 0; // FCVT*S maps NaN to 0 before caller's positive-overflow fixup
  }
  double R = V;
  switch (Mode) {
  case FEXCore::IR::RoundMode::Nearest: R = std::rint(V); break;
  case FEXCore::IR::RoundMode::NegInfinity: R = std::floor(V); break;
  case FEXCore::IR::RoundMode::PosInfinity: R = std::ceil(V); break;
  case FEXCore::IR::RoundMode::TowardsZero: R = std::trunc(V); break;
  case FEXCore::IR::RoundMode::Host: R = std::rint(V); break;
  }
  if (R <= static_cast<double>(std::numeric_limits<int32_t>::min())) {
    return std::numeric_limits<int32_t>::min();
  }
  if (R >= static_cast<double>(std::numeric_limits<int32_t>::max())) {
    return std::numeric_limits<int32_t>::max();
  }
  return static_cast<int32_t>(R);
}
#endif
} // namespace

TEST_CASE("AluConversionArm64Opt - Guest x86_64 end-to-end disassembly and execution") {
  OptTestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = false, .SupportsFRINTTS = false}, /*EnableExec=*/true,
                 /*EnableDisasm=*/true);

  SECTION("mov ax, 0x4243 emits single movk and preserves upper 48 bits") {
    // 66 B8 43 42 C3: mov ax, 0x4243; ret
    const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0x66, 0xB8, 0x43, 0x42, 0xC3}));
    INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(Body, "movk x4, #0x4243") == 1);
    CHECK(CountContaining(Body, "bfi") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    for (uint64_t InitRAX : {0ULL, ~0ULL, 0x1234'5678'9ABC'0000ULL, 0xDEAD'BEEF'CAFE'FFFFULL}) {
      Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = InitRAX;
      Env.RunGuestLoaded();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ((InitRAX & ~0xFFFFULL) | 0x4243ULL));
    }
#endif
  }

  SECTION("16-bit add/sub/cmp ax, 1 fuse constant into shifted cmn/cmp and preserve flags") {
    // 66 05 01 00 C3: add ax, 1; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0x66, 0x05, 0x01, 0x00, 0xC3}));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "cmn w0, #0x10000") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t InitRAX : {0ULL, 0x7FFFULL, 0x8000ULL, 0xFFFFULL, 0xABCD'0000'1234'FFFEULL}) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = InitRAX;
        Env.RunGuestLoaded();
        const uint16_t ExpectedLow = static_cast<uint16_t>(static_cast<uint16_t>(InitRAX) + 1U);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ((InitRAX & ~0xFFFFULL) | ExpectedLow));
      }
#endif
    }

    // 66 2D 01 00 C3: sub ax, 1; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0x66, 0x2D, 0x01, 0x00, 0xC3}));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "cmp w0, #0x10000") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t InitRAX : {0ULL, 1ULL, 0x8000ULL, 0xFFFFULL, 0x1122'3344'5566'0000ULL}) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = InitRAX;
        Env.RunGuestLoaded();
        const uint16_t ExpectedLow = static_cast<uint16_t>(static_cast<uint16_t>(InitRAX) - 1U);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ((InitRAX & ~0xFFFFULL) | ExpectedLow));
      }
#endif
    }
  }

  SECTION("8-bit test al, 0x89/0x0f omit redundant mask and all-ones or/and simplify cleanly") {
    // 83 C8 FF C3: or eax, -1; ret -> materializes #0xffffffff and sets flags via subs (no orr)
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0x83, 0xC8, 0xFF, 0xC3}));
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "orr ") == 0);
      CHECK(CountContaining(Body, "mov ") == 1);
      CHECK(CountContaining(Body, "#0xffffffff") == 1);
      CHECK(CountContaining(Body, "subs ") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'0000'0000ULL;
      Env.RunGuestLoaded();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xFFFF'FFFFULL);
#endif
    }

    // 48 83 E0 FF C3: and rax, -1; ret -> sets flags directly via subs (no ands or #0xffffffffffffffff)
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0x48, 0x83, 0xE0, 0xFF, 0xC3}));
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "ands ") == 0);
      CHECK(CountContaining(Body, "#0xffffffffffffffff") == 0);
      CHECK(CountContaining(Body, "subs ") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t V : {0ULL, 1ULL, 0x8000'0000'0000'0000ULL, ~0ULL}) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = V;
        Env.RunGuestLoaded();
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == V);
      }
#endif
    }

    // A8 89 0F 95 C0 31 D2 C3: test al, 0x89; setne al; xor edx, edx; ret
    // Trailing xor kills SF/PF/AF so RFCE lowers test al, 0x89 to OP_TESTZ (upper-zero skip mask).
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0xA8, 0x89, 0x0F, 0x95, 0xC0, 0x31, 0xD2, 0xC3}));
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "tst ") == 1);
      CHECK(CountContaining(Body, "and ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t V : {0x00ULL, 0x01ULL, 0x76ULL, 0x80ULL, 0x89ULL, 0xFF00ULL, 0xFFFF'FF76ULL}) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = V;
        Env.RunGuestLoaded();
        const uint8_t Expected = ((V & 0x89ULL) != 0) ? 1 : 0;
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFULL) == Expected);
      }
#endif
    }

    // A8 0F 0F 98 C0 31 D2 C3: test al, 0x0f; sets al; xor edx, edx; ret
    // Sign bit of 0x0f is clear: SF must be 0 and no narrow-shift cmn is emitted.
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0xA8, 0x0F, 0x0F, 0x98, 0xC0, 0x31, 0xD2, 0xC3}));
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "cmn ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t V : {0x00ULL, 0x01ULL, 0x0FULL, 0x80ULL, 0xFFULL}) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = V;
        Env.RunGuestLoaded();
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFULL) == 0);
      }
#endif
    }
  }

  SECTION("AdvSIMD cvttpd2dq / cvtpd2dq use direct fcvtzs + sqxtn") {
    // 66 0F E6 C1 C3: cvttpd2dq xmm0, xmm1; ret (truncate towards zero -> direct fcvtzs, no frintz)
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0x66, 0x0F, 0xE6, 0xC1, 0xC3}));
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fcvtzs ") >= 1);
      CHECK(CountContaining(Body, "sqxtn ") >= 1);
      CHECK(CountContaining(Body, "frintz ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      const std::array<std::pair<double, int32_t>, 12> Cases {{
        {0.0, 0},
        {-0.0, 0},
        {0.5, 0},
        {1.9, 1},
        {-0.5, 0},
        {-1.9, -1},
        {5e-324, 0},
        {-5e-324, 0},
        {2147483647.5, 2147483647},
        {2147483648.0, static_cast<int32_t>(0x8000'0000U)},
        {-2147483648.0, static_cast<int32_t>(0x8000'0000U)},
        {std::numeric_limits<double>::quiet_NaN(), static_cast<int32_t>(0x8000'0000U)},
      }};
      for (size_t i = 0; i < Cases.size(); i += 2) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        std::array<double, 2> In {Cases[i].first, Cases[i + 1].first};
        std::memcpy(Env.Thread->CurrentFrame->State.xmm.sse.data[1], In.data(), 16);
        Env.RunGuestLoaded();
        std::array<int32_t, 4> Out {};
        std::memcpy(Out.data(), Env.Thread->CurrentFrame->State.xmm.sse.data[0], 16);
        CHECK(Out[0] == Cases[i].second);
        CHECK(Out[1] == Cases[i + 1].second);
        CHECK(Out[2] == 0);
        CHECK(Out[3] == 0);
      }
#endif
    }

    // F2 0F E6 C1 C3: cvtpd2dq xmm0, xmm1; ret (MXCSR round-to-nearest-even -> frinti + fcvtzs + sqxtn)
    {
      const auto Body = BodyBeforeRet(Env.CompileGuestBytes({0xF2, 0x0F, 0xE6, 0xC1, 0xC3}));
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fcvtzs ") >= 1);
      CHECK(CountContaining(Body, "sqxtn ") >= 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      const std::array<std::pair<double, int32_t>, 12> Cases {{
        {0.0, 0},
        {-0.0, 0},
        {0.5, 0},
        {1.5, 2},
        {-0.5, 0},
        {-1.5, -2},
        {5e-324, 0},
        {-5e-324, 0},
        {2147483647.0, 2147483647},
        {2147483647.5, static_cast<int32_t>(0x8000'0000U)},
        {-2147483648.0, static_cast<int32_t>(0x8000'0000U)},
        {std::numeric_limits<double>::quiet_NaN(), static_cast<int32_t>(0x8000'0000U)},
      }};
      for (size_t i = 0; i < Cases.size(); i += 2) {
        Env.ResetForExec(reinterpret_cast<uint64_t>(Env.CodeBuf));
        std::array<double, 2> In {Cases[i].first, Cases[i + 1].first};
        std::memcpy(Env.Thread->CurrentFrame->State.xmm.sse.data[1], In.data(), 16);
        Env.RunGuestLoaded();
        std::array<int32_t, 4> Out {};
        std::memcpy(Out.data(), Env.Thread->CurrentFrame->State.xmm.sse.data[0], 16);
        CHECK(Out[0] == Cases[i].second);
        CHECK(Out[1] == Cases[i + 1].second);
        CHECK(Out[2] == 0);
        CHECK(Out[3] == 0);
      }
#endif
    }
  }
}

TEST_CASE("AluConversionArm64Opt - Direct IR ALU dead-constant fusion and edge cases") {
  using namespace FEXCore::IR;
  OptTestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = false}, /*EnableExec=*/true, /*EnableDisasm=*/true);

  [[maybe_unused]] const std::array<uint64_t, 8> EdgeVals64 {
    0ULL, 1ULL, 17ULL, ~0ULL, 0x7FFF'FFFFULL, 0x8000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x8000'0000'0000'0000ULL,
  };

#ifdef VIXL_DISASSEMBLER
  SECTION("Flags-only SBB retains both inline zeros when the result is dead") {
    for (const auto Size : {OpSize::i32Bit, OpSize::i64Bit}) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode*) {
        Ref Zero = E._InlineConstant(0);
        E._SbbNZCV(Size, Zero, Zero);
        Env.EmitStopExit(E);
      });
      CHECK(CountContaining(SyntheticBody(Code.Disasm), Size == OpSize::i32Bit ? "ngcs wzr, wzr" : "ngcs xzr, xzr") == 1);
    }
  }
#endif

  SECTION("Add / Sub: zero, imm12, neg-imm12, 24-bit split vs 16-bit non-split, 0 - x") {
    // 1. Add 64-bit with 24-bit multi-insn constant 0x12345 -> 2-step add, no movz/movk
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x12345ULL);
        auto R = E._Add(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "#0x12000") == 1);
      CHECK(CountContaining(Body, "#0x345") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        CHECK(Env.IO->OutGPR[0] == X + 0x12345ULL);
      }
#endif
    }

    // 2. Add 64-bit with single-insn 16-bit constant 0x3456 MUST NOT emit 2-step split add
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x3456ULL);
        auto R = E._Add(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "#0x3456") == 1);
      CHECK(CountContaining(Body, "#0x3000") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 0x100ULL;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutGPR[0] == 0x3556ULL);
#endif
    }

    // 3. Add 32-bit with -17 -> sub w, w, #0x11 (zero-extends upper 32 bits)
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<int64_t>(-17));
        auto R = E._Add(OpSize::i32Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "sub w") == 1);
      CHECK(CountContaining(Body, "#0x11") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        CHECK(Env.IO->OutGPR[0] == static_cast<uint32_t>(static_cast<uint32_t>(X) - 17U));
      }
#endif
    }

    // 4. SubWithFlags(0, x) -> negs (32-bit and 64-bit)
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0);
        auto R = E._SubWithFlags(OpSize::i32Bit, C, X);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Code64 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0);
        auto R = E._SubWithFlags(OpSize::i64Bit, C, X);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "negs w") == 1);
      CHECK(CountContaining(SyntheticBody(Code64.Disasm), "negs x") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        const uint32_t X32 = static_cast<uint32_t>(X);
        CHECK(Env.IO->OutGPR[0] == static_cast<uint32_t>(0U - X32));
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ComputeSubNZCV32(0U, X32));
        Env.RunDirectIR(Code64);
        CHECK(Env.IO->OutGPR[0] == 0ULL - X);
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ComputeSubNZCV64(0ULL, X));
      }
#endif
    }
  }

  SECTION("AddWithFlags / SubWithFlags / AddNZCV / SubNZCV negated flip + APFLG AF guard") {
    // Non-APFLG: AddWithFlags(x, -17) -> subs #17 (32-bit and 64-bit); exact NZCV verified
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<int64_t>(-17));
        auto R = E._AddWithFlags(OpSize::i64Bit, X, C);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Code32 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<int64_t>(-17));
        auto R = E._AddWithFlags(OpSize::i32Bit, X, C);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "subs x") == 1);
      CHECK(CountContaining(Body, "#0x11") == 1);
      CHECK(CountContaining(SyntheticBody(Code32.Disasm), "subs w") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        CHECK(Env.IO->OutGPR[0] == X + static_cast<uint64_t>(-17LL));
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ComputeAddNZCV64(X, static_cast<uint64_t>(-17LL)));
        Env.RunDirectIR(Code32);
        const uint32_t X32 = static_cast<uint32_t>(X);
        CHECK(Env.IO->OutGPR[0] == static_cast<uint32_t>(X32 + static_cast<uint32_t>(-17)));
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ComputeAddNZCV32(X32, static_cast<uint32_t>(-17)));
      }
#endif
    }

    // Non-APFLG: SubWithFlags(x, -17) -> adds #17; exact NZCV verified
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<int64_t>(-17));
        auto R = E._SubWithFlags(OpSize::i32Bit, X, C);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "adds w") == 1);
      CHECK(CountContaining(Body, "#0x11") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        const uint32_t X32 = static_cast<uint32_t>(X);
        CHECK(Env.IO->OutGPR[0] == static_cast<uint32_t>(X32 - static_cast<uint32_t>(-17)));
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ComputeSubNZCV32(X32, static_cast<uint32_t>(-17)));
      }
#endif
    }

    // Narrow 16-bit AddNZCV/SubNZCV: +0xFF, -1 (0xFFFF), and negative guard 0x8000
    {
      const auto CodeNeg1 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0xFFFFULL);
        E._AddNZCV(OpSize::i16Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
        Env.EmitStopExit(E);
      });
      const auto BodyNeg1 = SyntheticBody(CodeNeg1.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(BodyNeg1, "cmp w0, #0x10000") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint16_t A : {uint16_t {0}, uint16_t {1}, uint16_t {0x7FFF}, uint16_t {0x8000}, uint16_t {0xFFFF}}) {
        Env.IO->InGPR[0] = 0xDEAD'0000ULL | A;
        Env.RunDirectIR(CodeNeg1);
        CHECK((Env.IO->OutGPR[0] & NZCV_MASK) == ComputeAddNZCV16(A, 0xFFFFU));
      }
#endif

      const auto CodeSub8000 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x8000ULL);
        E._SubNZCV(OpSize::i16Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
        Env.EmitStopExit(E);
      });
      const auto BodySub8000 = SyntheticBody(CodeSub8000.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(BodySub8000, "#0x8000") == 1);
      CHECK(CountContaining(BodySub8000, "lsl #16") >= 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint16_t A : {uint16_t {0}, uint16_t {1}, uint16_t {0x7FFF}, uint16_t {0x8000}, uint16_t {0xFFFF}}) {
        Env.IO->InGPR[0] = A;
        Env.RunDirectIR(CodeSub8000);
        CHECK((Env.IO->OutGPR[0] & NZCV_MASK) == ComputeSubNZCV16(A, 0x8000U));
      }
#endif
    }
  }

  SECTION("Bitwise ops, Andn/AndnWithFlags, narrow TestNZ sign-bit-clear and TestZ upper-zero guard") {
    // AndnWithFlags(i32Bit, x, 0) has Eff == ~0U (all-ones mask) and stays unfused (mov + bics)
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0ULL);
        auto R = E._AndnWithFlags(OpSize::i32Bit, X, C);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "bics w") == 1);
      CHECK(CountContaining(Body, "ands w") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : {0ULL, 0x100ULL, 0x8000'0000ULL, ~0ULL}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        const uint32_t R32 = static_cast<uint32_t>(X);
        CHECK(Env.IO->OutGPR[0] == R32);
        const uint32_t ExpF = (R32 == 0 ? (1U << 30) : 0U) | ((R32 >> 31) ? (1U << 31) : 0U);
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ExpF);
      }
#endif
    }

    // AndnWithFlags(i32Bit, x, ~0U) and AndnWithFlags(i32Bit, 0, x) -> fused ands w, wzr, wzr (no mov!)
    for (bool Src1Const : {false, true}) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(Src1Const ? 0ULL : 0xFFFF'FFFFULL);
        auto R = Src1Const ? E._AndnWithFlags(OpSize::i32Bit, C, X) : E._AndnWithFlags(OpSize::i32Bit, X, C);
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "ands w") == 1);
      CHECK(CountContaining(Body, "wzr, wzr") == 1);
      CHECK(CountContaining(Body, "mov ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : {0ULL, 0x55ULL, ~0ULL}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        CHECK(Env.IO->OutGPR[0] == 0);
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == (1U << 30));
      }
#endif
    }

    // Narrow 8-bit TestNZ with sign-bit-clear imm (both InlineConstant 0x0F and dead Constant 0x10F) -> single tst w, #0xf
    for (bool UseInline : {true, false}) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        if (UseInline) {
          E._TestNZ(OpSize::i8Bit, X, E._InlineConstant(0x0FULL));
        } else {
          // 0x10F is not a 32-bit logical imm (two non-contiguous 1-runs), so it stays OP_CONSTANT
          // and exercises TryFuseDeadConstantALUOp's MaskedC = 0x0F sign-bit-clear tst path.
          auto C = E._Constant(0x10FULL);
          E._TestNZ(OpSize::i8Bit, X, C);
        }
        Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "tst w") == 1);
      CHECK(CountContaining(Body, "#0xf") == 1);
      CHECK(CountContaining(Body, "cmn ") == 0);
      CHECK(CountContaining(Body, "mov ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : {0ULL, 0xF0ULL, 0x05ULL, 0x80ULL, 0xFFFF'FF80ULL}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        const uint32_t ExpZ = ((X & 0x0FULL) == 0) ? (1U << 30) : 0U;
        CHECK((Env.IO->OutGPR[0] & NZCV_MASK) == ExpZ);
      }
#endif
    }

    // Narrow 8-bit AndWithFlags with sign-bit-clear InlineConstant (0x0F) -> single ands w, w, #0xf
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto R = E._AndWithFlags(OpSize::i8Bit, X, E._InlineConstant(0x0FULL));
        auto F = E._LoadNZCV();
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStoreOutGPR(E, Base, 1, F);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
      INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "ands w") == 1);
      CHECK(CountContaining(Body, "cmn ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : {0ULL, 0xF0ULL, 0x05ULL, 0x80ULL, 0xFFFF'FF8FULL}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        CHECK((Env.IO->OutGPR[0] & 0xFFFF'FFFFULL) == (X & 0x0FULL));
        const uint32_t ExpZ = ((X & 0x0FULL) == 0) ? (1U << 30) : 0U;
        CHECK((Env.IO->OutGPR[1] & NZCV_MASK) == ExpZ);
      }
#endif
    }

    // Narrow 8-bit TestZ with upper-non-zero non-logical-imm constant (0x189): MUST NOT skip mask!
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x189ULL);
        E._TestZ(OpSize::i8Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
        Env.EmitStopExit(E);
      });
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      // X = 0x100 has low 8 bits == 0 so 8-bit (X & 0x89) == 0 -> Z must be 1!
      Env.IO->InGPR[0] = 0x100ULL;
      Env.RunDirectIR(Code);
      CHECK(((Env.IO->OutGPR[0] >> 30) & 1U) == 1U);
      Env.IO->InGPR[0] = 0x101ULL;
      Env.RunDirectIR(Code);
      CHECK(((Env.IO->OutGPR[0] >> 30) & 1U) == 0U);
#endif
    }
  }

  SECTION("Mul / UMul / UMull / SMull / MulAdd / MulSub strength reductions + SMull 0x80000000 guard") {
    // Single-uop Mul/UMul reductions: 0 -> mov zr, 1 -> mov/nop, -1 -> neg, +2^k -> lsl
    {
      const auto CodePow2 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(8);
        auto R = E._Mul(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto CodeNeg1 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<int64_t>(-1));
        auto R = E._Mul(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto CodeZero = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0);
        auto R = E._UMul(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto CodeOne = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(1);
        auto R = E._UMul(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(SyntheticBody(CodePow2.Disasm), "lsl x") == 1);
      CHECK(CountContaining(SyntheticBody(CodePow2.Disasm), "mul ") == 0);
      CHECK(CountContaining(SyntheticBody(CodeNeg1.Disasm), "neg x") == 1);
      CHECK(CountContaining(SyntheticBody(CodeNeg1.Disasm), "mul ") == 0);
      CHECK(CountContaining(SyntheticBody(CodeZero.Disasm), "mul ") == 0);
      CHECK(CountContaining(SyntheticBody(CodeOne.Disasm), "mul ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(CodePow2);
        CHECK(Env.IO->OutGPR[0] == X * 8ULL);
        Env.RunDirectIR(CodeNeg1);
        CHECK(Env.IO->OutGPR[0] == (0ULL - X));
        Env.RunDirectIR(CodeZero);
        CHECK(Env.IO->OutGPR[0] == 0ULL);
        Env.RunDirectIR(CodeOne);
        CHECK(Env.IO->OutGPR[0] == X);
      }
#endif
    }

    // 2^k±1 and -(2^k) Mul constants stay unfused on dedicated MUL pipes (avoid 2-uop shifted-register add/sub/neg)
    for (int64_t Factor : {int64_t {9}, int64_t {-7}, int64_t {17}, int64_t {-8}}) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<uint64_t>(Factor));
        auto R = E._Mul(OpSize::i64Bit, X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "mul ") == 1);
      CHECK(CountContaining(Body, ", lsl #") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint64_t X : EdgeVals64) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(Code);
        CHECK(Env.IO->OutGPR[0] == X * static_cast<uint64_t>(Factor));
      }
#endif
    }

    // UMull by 0x80000000 -> ubfiz (k=31 is unsigned +2^31); SMull by 0x80000000 -> MUST keep smull (signed -2^31)!
    {
      const auto UCode = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x8000'0000ULL);
        auto R = E._UMull(X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto SCode = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x8000'0000ULL);
        auto R = E._SMull(X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto SCodePow = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(16ULL);
        auto R = E._SMull(X, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(SyntheticBody(UCode.Disasm), "ubfiz ") == 1);
      CHECK(CountContaining(SyntheticBody(SCode.Disasm), "smull ") == 1);
      CHECK(CountContaining(SyntheticBody(SCode.Disasm), "sbfiz ") == 0);
      CHECK(CountContaining(SyntheticBody(SCodePow.Disasm), "sbfiz ") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (uint32_t X : {0U, 1U, 7U, 0x7FFF'FFFFU, 0x8000'0000U, 0xFFFF'FFFFU}) {
        Env.IO->InGPR[0] = X;
        Env.RunDirectIR(UCode);
        CHECK(Env.IO->OutGPR[0] == static_cast<uint64_t>(X) * 0x8000'0000ULL);
        Env.RunDirectIR(SCode);
        const int64_t ExpectedS = static_cast<int64_t>(static_cast<int32_t>(X)) * static_cast<int64_t>(INT32_MIN);
        CHECK(Env.IO->OutGPR[0] == static_cast<uint64_t>(ExpectedS));
        Env.RunDirectIR(SCodePow);
        const int64_t ExpectedSPow = static_cast<int64_t>(static_cast<int32_t>(X)) * 16LL;
        CHECK(Env.IO->OutGPR[0] == static_cast<uint64_t>(ExpectedSPow));
      }
#endif
    }

    // MulAdd(x, -8, acc) -> sub x, acc, x, lsl #3; MulAdd(x, -8, 0) stays unfused (avoid shifted-reg neg)
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto* Acc = Env.EmitLoadInGPR(E, Base, 1);
        auto C = E._Constant(static_cast<int64_t>(-8));
        auto R = E._MulAdd(OpSize::i64Bit, X, C, Acc);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "sub x") >= 1);
      CHECK(CountContaining(Body, "lsl #3") == 1);
      CHECK(CountContaining(Body, "madd ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 13ULL;
      Env.IO->InGPR[1] = 1000ULL;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutGPR[0] == 1000ULL - 13ULL * 8ULL);
#endif

      const auto CodeZeroAcc = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(static_cast<int64_t>(-8));
        auto Zero = E._InlineConstant(0);
        auto R = E._MulAdd(OpSize::i64Bit, X, C, Zero);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto BodyZeroAcc = SyntheticBody(CodeZeroAcc.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(BodyZeroAcc, "mul ") + CountContaining(BodyZeroAcc, "madd ") == 1);
      CHECK(CountContaining(BodyZeroAcc, ", lsl #") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 13ULL;
      Env.RunDirectIR(CodeZeroAcc);
      CHECK(Env.IO->OutGPR[0] == 13ULL * static_cast<uint64_t>(-8LL));
#endif
    }
  }

  SECTION("Bfi / Bfxil dead-constant fusion and local shift/Bfe/Extr/RotateFlags optimizations") {
    // Bfi with Dest == 0 -> ubfiz; Bfi with Src == 0 -> and; Bfi with Src == 0xFFFF -> orr; Bfxil with Src 16-bit aligned -> movk
    {
      const auto CodeDest0 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* Src = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0);
        auto R = E._Bfi(OpSize::i64Bit, 12, 8, C, Src);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto CodeSrcZero = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* Dest = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0);
        auto R = E._Bfi(OpSize::i64Bit, 8, 16, Dest, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto CodeBfxilMovk = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* Dest = Env.EmitLoadInGPR(E, Base, 0);
        auto C = E._Constant(0x1234'5678'9ABC'DEF0ULL);
        auto R = E._Bfxil(OpSize::i64Bit, 16, 16, Dest, C);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(SyntheticBody(CodeDest0.Disasm), "ubfiz ") == 1);
      CHECK(CountContaining(SyntheticBody(CodeSrcZero.Disasm), "and ") == 1);
      CHECK(CountContaining(SyntheticBody(CodeBfxilMovk.Disasm), "movk ") == 1);
      CHECK(CountContaining(SyntheticBody(CodeBfxilMovk.Disasm), "#0x9abc") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 0xDEAD'BEEF'CAFE'BABEULL;
      Env.RunDirectIR(CodeDest0);
      CHECK(Env.IO->OutGPR[0] == ((0xBABEULL & 0xFFFULL) << 8));
      Env.RunDirectIR(CodeSrcZero);
      CHECK(Env.IO->OutGPR[0] == (0xDEAD'BEEF'CAFE'BABEULL & ~(0xFFULL << 16)));
      Env.RunDirectIR(CodeBfxilMovk);
      CHECK(Env.IO->OutGPR[0] == ((0xDEAD'BEEF'CAFE'BABEULL & ~0xFFFFULL) | 0x9ABCULL));
#endif
    }

    // Lshl by inline 0: 32-bit zero-extends upper 32 bits; 64-bit Dst==Src emits 0 shift insns
    {
      const auto Code32 = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto R = E._Lshl(OpSize::i32Bit, X, E._InlineConstant(0));
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body32 = SyntheticBody(Code32.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body32, "lsl ") == 0);
      CHECK(CountContaining(Body32, "mov w") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 0xDEAD'BEEF'1234'5678ULL;
      Env.RunDirectIR(Code32);
      CHECK(Env.IO->OutGPR[0] == 0x0000'0000'1234'5678ULL);
#endif
    }
  }

  SECTION("Select / NZCVSelect: two-const fusion (cset/cinc/cinv/cneg), NZCV preservation") {
    // 1. Two-const Select (42, 43) -> cinc; verifies NZCV untouched by LoadConstant
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* A = Env.EmitLoadInGPR(E, Base, 0);
        auto* B = Env.EmitLoadInGPR(E, Base, 1);
        auto C1 = E._Constant(43);
        auto C2 = E._Constant(42);
        auto R = E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::EQ, A, B, C1, C2);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "cinc ") == 1);
      CHECK(CountContaining(Body, "#0x2b") == 0); // 43 eliminated!
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 7;
      Env.IO->InGPR[1] = 7;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutGPR[0] == 43);
      Env.IO->InGPR[1] = 8;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutGPR[0] == 42);
#endif
    }

    // 2. Two-const NZCVSelect (-1000, +1000) -> cneg, preserving incoming NZCV!
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* A = Env.EmitLoadInGPR(E, Base, 0);
        auto* B = Env.EmitLoadInGPR(E, Base, 1);
        E._SubNZCV(OpSize::i64Bit, A, B);
        auto C1 = E._Constant(static_cast<int64_t>(-1000));
        auto C2 = E._Constant(1000);
        auto R = E._NZCVSelect(OpSize::i64Bit, CondClass::SLT, C1, C2);
        Env.EmitStoreOutGPR(E, Base, 0, R);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "cneg ") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = static_cast<uint64_t>(-5LL);
      Env.IO->InGPR[1] = 3ULL;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutGPR[0] == static_cast<uint64_t>(-1000LL));
      Env.IO->InGPR[0] = 5ULL;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutGPR[0] == 1000ULL);
#endif
    }
  }
}

TEST_CASE("AluConversionArm64Opt - Host-feature-gated ALU lowerings (APFLG, non-FlagM, CSSC)") {
  using namespace FEXCore::IR;

  SECTION("APFLG guard: (NegC & 0xF) != 0 blocks adds<->subs flip, (NegC & 0xF) == 0 allows flip") {
    OptTestEnv ApflgEnv({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = true}, /*EnableExec=*/false, /*EnableDisasm=*/true);
    const auto Blocked = ApflgEnv.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = ApflgEnv.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(static_cast<int64_t>(-17));
      auto R = E._AddWithFlags(OpSize::i32Bit, X, C);
      ApflgEnv.EmitStoreOutGPR(E, Base, 0, R);
      ApflgEnv.EmitStopExit(E);
    });
    const auto Allowed = ApflgEnv.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = ApflgEnv.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(static_cast<int64_t>(-0x20));
      auto R = E._AddWithFlags(OpSize::i32Bit, X, C);
      ApflgEnv.EmitStoreOutGPR(E, Base, 0, R);
      ApflgEnv.EmitStopExit(E);
    });
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(Blocked.Disasm), "subs ") == 0);
    CHECK(CountContaining(SyntheticBody(Blocked.Disasm), "adds ") == 1);
    CHECK(CountContaining(SyntheticBody(Allowed.Disasm), "subs w") == 1);
    CHECK(CountContaining(SyntheticBody(Allowed.Disasm), "#0x20") == 1);
#endif
  }

  SECTION("RotateFlags non-FlagM V-only 32/64-bit 1-insn cmn sequence") {
    OptTestEnv NoFlagMEnv({.SupportsFlagM = false, .SupportsFlagM2 = false, .SupportsAPFLG = false}, /*EnableExec=*/true,
                          /*EnableDisasm=*/true);
    const auto CodeRot = NoFlagMEnv.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* Res = NoFlagMEnv.EmitLoadInGPR(E, Base, 0);
      auto Sh = E._Constant(1);
      E._RotateFlags(OpSize::i64Bit, Res, Sh, /*Left=*/false, /*LiveFlags=*/0x1, /*PreserveOtherFlags=*/false);
      NoFlagMEnv.EmitStoreOutGPR(E, Base, 0, E._LoadNZCV());
      NoFlagMEnv.EmitStopExit(E);
    });
    const auto BodyRot = SyntheticBody(CodeRot.Disasm);
    INFO(JoinLines(BodyRot));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(BodyRot, "cmn x") == 1);
    CHECK(CountContaining(BodyRot, "and ") == 0);
    CHECK(CountContaining(BodyRot, "msr nzcv") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    // ROR by 1: OF = bit63 ^ bit62 of Result
    const std::array<std::pair<uint64_t, uint32_t>, 4> Cases {{
      {0x0000'0000'0000'0000ULL, 0U},
      {0x4000'0000'0000'0000ULL, 1U},
      {0x8000'0000'0000'0000ULL, 1U},
      {0xC000'0000'0000'0000ULL, 0U},
    }};
    for (auto [V, ExpV] : Cases) {
      NoFlagMEnv.IO->InGPR[0] = V;
      NoFlagMEnv.RunDirectIR(CodeRot);
      CHECK(((NoFlagMEnv.IO->OutGPR[0] >> 28) & 1U) == ExpV);
    }
#endif
  }

  SECTION("CSSC immediate Select (smin/umax) + out-of-range negative guard (256)") {
    OptTestEnv CsscEnv({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsCSSC = true}, /*EnableExec=*/false, /*EnableDisasm=*/true);
    const auto CodeSmin = CsscEnv.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = CsscEnv.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(100);
      auto R = E._Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::SLT, X, C, X, C);
      CsscEnv.EmitStoreOutGPR(E, Base, 0, R);
      CsscEnv.EmitStopExit(E);
    });
    const auto CodeUmax = CsscEnv.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = CsscEnv.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(255);
      auto R = E._Select(OpSize::i32Bit, OpSize::i32Bit, CondClass::UGT, X, C, X, C);
      CsscEnv.EmitStoreOutGPR(E, Base, 0, R);
      CsscEnv.EmitStopExit(E);
    });
    const auto CodeOutOfRange = CsscEnv.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = CsscEnv.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(256);
      auto R = E._Select(OpSize::i32Bit, OpSize::i32Bit, CondClass::UGT, X, C, X, C);
      CsscEnv.EmitStoreOutGPR(E, Base, 0, R);
      CsscEnv.EmitStopExit(E);
    });
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(SyntheticBody(CodeSmin.Disasm), "smin ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeUmax.Disasm), "umax ") == 1);
    CHECK(CountContaining(SyntheticBody(CodeOutOfRange.Disasm), "umax ") == 0);
#endif
  }
}

TEST_CASE("AluConversionArm64Opt - Direct IR ConversionOps optimizations and edge cases") {
  using namespace FEXCore::IR;
  OptTestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsBF16 = true}, /*EnableExec=*/true, /*EnableDisasm=*/true);

  SECTION("VCastFromGPR and VDupFromGPR dead-constant fusion (movi / fmov)") {
    // VCastFromGPR i64Bit 1.0 -> fmov d, #1.0
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto C = E._Constant(std::bit_cast<uint64_t>(1.0));
        auto V = E._VCastFromGPR(OpSize::i64Bit, OpSize::i64Bit, C);
        Env.EmitStoreOutVec(E, Base, 0, V);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fmov d") == 1);
      CHECK(CountContaining(Body, "1.0000") == 1);
      CHECK(CountContaining(Body, "movk ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutVec[0][0] == std::bit_cast<uint64_t>(1.0));
      CHECK(Env.IO->OutVec[0][1] == 0ULL);
#endif
    }

    // VDupFromGPR i32Bit 1.5f -> fmov v.4s, #1.5
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto C = E._Constant(std::bit_cast<uint32_t>(1.5f));
        auto V = E._VDupFromGPR(OpSize::i128Bit, OpSize::i32Bit, C);
        Env.EmitStoreOutVec(E, Base, 0, V);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fmov v") == 1);
      CHECK(CountContaining(Body, ".4s") == 1);
      CHECK(CountContaining(Body, "dup ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.RunDirectIR(Code);
      const uint32_t Bits = std::bit_cast<uint32_t>(1.5f);
      const uint64_t Pair = (static_cast<uint64_t>(Bits) << 32) | Bits;
      CHECK(Env.IO->OutVec[0][0] == Pair);
      CHECK(Env.IO->OutVec[0][1] == Pair);
#endif
    }
  }

  SECTION("VLoadTwoGPRs (same GPR -> dup.2d, same const -> fmov.2d, upper/lower zero) and VInsGPR (upper zero -> mov d)") {
    // 1. VLoadTwoGPRs(x, x) -> dup v.2d, x
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto V = E._VLoadTwoGPRs(X, X);
        Env.EmitStoreOutVec(E, Base, 0, V);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "dup v") == 1);
      CHECK(CountContaining(Body, ".2d") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 0x1122'3344'5566'7788ULL;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutVec[0][0] == 0x1122'3344'5566'7788ULL);
      CHECK(Env.IO->OutVec[0][1] == 0x1122'3344'5566'7788ULL);
#endif
    }

    // 2. VLoadTwoGPRs(const 2.0, const 2.0) -> single fmov v.2d, #2.0 (ExpectedUses=2)
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto C = E._Constant(std::bit_cast<uint64_t>(2.0));
        auto V = E._VLoadTwoGPRs(C, C);
        Env.EmitStoreOutVec(E, Base, 0, V);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fmov v") == 1);
      CHECK(CountContaining(Body, ".2d") == 1);
      CHECK(CountContaining(Body, "dup ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutVec[0][0] == std::bit_cast<uint64_t>(2.0));
      CHECK(Env.IO->OutVec[0][1] == std::bit_cast<uint64_t>(2.0));
#endif
    }

    // 3. VLoadTwoGPRs(x, 0) -> single fmov d, x (zeroes [127:64])
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        auto Z = E._Constant(0);
        auto V = E._VLoadTwoGPRs(X, Z);
        Env.EmitStoreOutVec(E, Base, 0, V);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fmov d") == 1);
      CHECK(CountContaining(Body, ".d[1]") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InGPR[0] = 0xCAFE'BABE'DEAD'BEEFULL;
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutVec[0][0] == 0xCAFE'BABE'DEAD'BEEFULL);
      CHECK(Env.IO->OutVec[0][1] == 0ULL);
#endif
    }

    // 4. VInsGPR(128, i64, idx=1, vec, 0) -> single mov v.8b, v.8b (zeroes [127:64], preserves [63:0])
    {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* VIn = Env.EmitLoadInVec(E, Base, 0);
        auto Z = E._Constant(0);
        auto VOut = E._VInsGPR(OpSize::i128Bit, OpSize::i64Bit, 1, VIn, Z);
        Env.EmitStoreOutVec(E, Base, 0, VOut);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, ".8b") == 1);
      CHECK(CountContaining(Body, "ins ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      Env.IO->InVec[0] = {0x0123'4567'89AB'CDEFULL, 0xFFFF'FFFF'FFFF'FFFFULL};
      Env.RunDirectIR(Code);
      CHECK(Env.IO->OutVec[0][0] == 0x0123'4567'89AB'CDEFULL);
      CHECK(Env.IO->OutVec[0][1] == 0ULL);
#endif
    }
  }

  SECTION("VFCVTN2 and VBFCVTN2 Dst == VectorUpper aliasing use fcvtn/bfcvtn + zip1.2d") {
    // VFCVTN2 (f64->f32) with forced Dst == VectorUpper
    {
      OrderedNode* LowerNode {};
      OrderedNode* UpperNode {};
      OrderedNode* CvtNode {};
      const auto Code = Env.CompileDirectIR(
        [&](IREmitter& E, OrderedNode* Base) {
          LowerNode = Env.EmitLoadInVec(E, Base, 0);
          UpperNode = Env.EmitLoadInVec(E, Base, 1);
          CvtNode = E._VFCVTN2(OpSize::i128Bit, OpSize::i32Bit, LowerNode, UpperNode);
          Env.EmitStoreOutVec(E, Base, 0, CvtNode);
          Env.EmitStopExit(E);
        },
        [&](IREmitter& E) {
          // Force Dst == VectorUpper (and != VectorLower) to exercise the zip1 path directly.
          const auto UpperReg = PhysicalRegister(UpperNode);
          REQUIRE(UpperReg != PhysicalRegister(LowerNode));
          CvtNode->Reg = UpperReg.Raw;
          auto View = E.ViewIR();
          for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
            for (auto [Node, Op] : View.GetCode(BlockNode)) {
              if (Op->Op == OP_STOREMEM) {
                OrderedNodeWrapper NewArg = OrderedNodeWrapper::FromImmediate(UpperReg.Raw);
                if (Op->Args[0].HasKill()) {
                  NewArg.SetKill();
                }
                Op->Args[0] = NewArg;
              }
            }
          }
        });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "fcvtn ") == 1);
      CHECK(CountContaining(Body, "zip1 ") == 1);
      CHECK(CountContaining(Body, "fcvtn2 ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      const std::array<float, 2> LoF32 {1.25f, -3.5f};
      const std::array<double, 2> HiF64 {42.5, -0.125};
      std::memcpy(Env.IO->InVec[0].data(), LoF32.data(), 8);
      Env.IO->InVec[0][1] = 0xDEAD'BEEF'CAFE'BABEULL;
      std::memcpy(Env.IO->InVec[1].data(), HiF64.data(), 16);
      Env.RunDirectIR(Code);
      std::array<float, 4> Out {};
      std::memcpy(Out.data(), Env.IO->OutVec[0].data(), 16);
      CHECK(Out[0] == 1.25f);
      CHECK(Out[1] == -3.5f);
      CHECK(Out[2] == 42.5f);
      CHECK(Out[3] == -0.125f);
#endif
    }

    // VBFCVTN2 (f32->bf16) with forced Dst == VectorUpper
    {
      OrderedNode* LowerNode {};
      OrderedNode* UpperNode {};
      OrderedNode* CvtNode {};
      const auto Code = Env.CompileDirectIR(
        [&](IREmitter& E, OrderedNode* Base) {
          LowerNode = Env.EmitLoadInVec(E, Base, 0);
          UpperNode = Env.EmitLoadInVec(E, Base, 1);
          CvtNode = E._VBFCVTN2(OpSize::i128Bit, LowerNode, UpperNode);
          Env.EmitStoreOutVec(E, Base, 0, CvtNode);
          Env.EmitStopExit(E);
        },
        [&](IREmitter& E) {
          const auto UpperReg = PhysicalRegister(UpperNode);
          REQUIRE(UpperReg != PhysicalRegister(LowerNode));
          CvtNode->Reg = UpperReg.Raw;
          auto View = E.ViewIR();
          for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
            for (auto [Node, Op] : View.GetCode(BlockNode)) {
              if (Op->Op == OP_STOREMEM) {
                OrderedNodeWrapper NewArg = OrderedNodeWrapper::FromImmediate(UpperReg.Raw);
                if (Op->Args[0].HasKill()) {
                  NewArg.SetKill();
                }
                Op->Args[0] = NewArg;
              }
            }
          }
        });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, "bfcvtn ") == 1);
      CHECK(CountContaining(Body, "zip1 ") == 1);
      CHECK(CountContaining(Body, "bfcvtn2 ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      const std::array<uint16_t, 4> LoBF16 {0x3F80, 0xC000, 0x4040, 0xBF00};
      const std::array<float, 4> HiF32 {1.5f, -2.25f, 0.0f, -std::numeric_limits<float>::infinity()};
      std::memcpy(Env.IO->InVec[0].data(), LoBF16.data(), 8);
      Env.IO->InVec[0][1] = 0x1111'2222'3333'4444ULL;
      std::memcpy(Env.IO->InVec[1].data(), HiF32.data(), 16);
      Env.RunDirectIR(Code);
      std::array<uint16_t, 8> Out {};
      std::memcpy(Out.data(), Env.IO->OutVec[0].data(), 16);
      for (size_t i = 0; i < 4; ++i) {
        CHECK(Out[i] == LoBF16[i]);
        CHECK(Out[i + 4] == F32ToBF16RNE(HiF32[i]));
      }
#endif
    }
  }

  SECTION("Vector_F64ToI32 AdvSIMD direct rounding modes (Nearest/NegInf/PosInf/TowardsZero/Host)") {
    const std::array<std::pair<RoundMode, const char*>, 5> Modes {{
      {RoundMode::Nearest, "fcvtns "},
      {RoundMode::NegInfinity, "fcvtms "},
      {RoundMode::PosInfinity, "fcvtps "},
      {RoundMode::TowardsZero, "fcvtzs "},
      {RoundMode::Host, "frinti "},
    }};
    [[maybe_unused]] const std::array<double, 12> Inputs {
      0.0,
      -0.0,
      0.5,
      -0.5,
      1.5,
      -1.5,
      5e-324,
      -5e-324,
      1e20,
      -1e20,
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
    };
    for (auto [Mode, ExpectedMnem] : Modes) {
      const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
        auto* V = Env.EmitLoadInVec(E, Base, 0);
        auto Out = E._Vector_F64ToI32(OpSize::i128Bit, V, Mode, true);
        Env.EmitStoreOutVec(E, Base, 0, Out);
        Env.EmitStopExit(E);
      });
      const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
      CHECK(CountContaining(Body, ExpectedMnem) == 1);
      CHECK(CountContaining(Body, "sqxtn ") == 1);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
      for (size_t i = 0; i < Inputs.size(); i += 2) {
        std::array<double, 2> Pair {Inputs[i], Inputs[i + 1]};
        std::memcpy(Env.IO->InVec[0].data(), Pair.data(), 16);
        Env.RunDirectIR(Code);
        std::array<int32_t, 4> Out {};
        std::memcpy(Out.data(), Env.IO->OutVec[0].data(), 16);
        CHECK(Out[0] == ExpectedAdvSIMDF64ToI32(Inputs[i], Mode));
        CHECK(Out[1] == ExpectedAdvSIMDF64ToI32(Inputs[i + 1], Mode));
        CHECK(Out[2] == 0);
        CHECK(Out[3] == 0);
      }
#endif
    }
  }
}

TEST_CASE("AluConversionArm64Opt - Soundness negative guards (multi-use, multi-block, GPRFixed, Pad, self-alias)") {
  using namespace FEXCore::IR;
  OptTestEnv Env({.SupportsFlagM = true, .SupportsFlagM2 = true, .SupportsAPFLG = false}, /*EnableExec=*/true, /*EnableDisasm=*/true);

  SECTION("Multi-use constant in same block is NOT elided") {
    const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(8);
      // Emit raw OP_MUL to exercise AluOps.cpp's dead-constant-elision negative guard.
      auto R = E.IREmitterBase::_Mul(OpSize::i64Bit, X, C);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStoreOutGPR(E, Base, 1, C);
      Env.EmitStopExit(E);
    });
    const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(Body, "mov w") + CountContaining(Body, "mov x") >= 1);
    CHECK(CountContaining(Body, "mul ") == 1);
    CHECK(CountContaining(Body, "lsl ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    Env.IO->InGPR[0] = 100;
    Env.RunDirectIR(Code);
    CHECK(Env.IO->OutGPR[0] == 800);
    CHECK(Env.IO->OutGPR[1] == 8);
#endif
  }

  SECTION("Cross-block constant in multi-block IR is NOT elided") {
    OrderedNode* ConstNode {};
    OrderedNode* MulNode {};
    OrderedNode* Store2Node {};
    const auto Code = Env.CompileDirectIR(
      [&](IREmitter& E, OrderedNode* Base) {
        auto Block2 = E.CreateNewCodeBlockAtEnd();
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        ConstNode = E._Constant(8);
        // Emit raw OP_MUL to exercise AluOps.cpp's dead-constant-elision negative guard.
        MulNode = E.IREmitterBase::_Mul(OpSize::i64Bit, X, ConstNode);
        Env.EmitStoreOutGPR(E, Base, 0, MulNode);
        E._Jump(Block2);

        E.SetCurrentCodeBlock(Block2);
        auto Base2 = E._LoadContext(OpSize::i64Bit, RegClass::GPR, offsetof(FEXCore::Core::CpuStateFrame, State.mm[7][0]));
        auto Placeholder = E._Constant(0);
        auto Off = E._InlineConstant(offsetof(ScratchIO, OutGPR) + sizeof(uint64_t));
        Store2Node = E._StoreMem(RegClass::GPR, OpSize::i64Bit, Placeholder, Base2, Off, OpSize::i64Bit, MemOffsetType::SXTX, 1);
        Env.EmitStopExit(E);
      },
      [&](IREmitter& E) {
        // Simulate a LoopInvariantHoist-pinned cross-block dynamic GPR (NumUses == 2 across Block1 -> Block2).
        const PhysicalRegister PinnedReg(RegClass::GPR, 5);
        ConstNode->Reg = PinnedReg.Raw;
        ConstNode->NumUses = 2;
        auto* MulOp = E.ViewIR().GetOp<IROp_Header>(MulNode);
        MulOp->Args[1] = OrderedNodeWrapper::FromImmediate(PinnedReg.Raw);
        auto* Store2Op = E.ViewIR().GetOp<IROp_Header>(Store2Node);
        Store2Op->Args[0] = OrderedNodeWrapper::FromImmediate(PinnedReg.Raw);
      });
    const auto Body = SyntheticBody(Code.Disasm);
    INFO(JoinLines(Body));
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(Body, "mul ") == 1);
    CHECK(CountContaining(Body, "lsl ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    Env.IO->InGPR[0] = 71;
    Env.RunDirectIR(Code);
    CHECK(Env.IO->OutGPR[0] == 568);
    CHECK(Env.IO->OutGPR[1] == 8);
#endif
  }

  SECTION("Constant with Pad != NoPad is NOT elided") {
    const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto* X = Env.EmitLoadInGPR(E, Base, 0);
      auto C = E._Constant(8, ConstPad::DoPad, 4);
      auto R = E._Mul(OpSize::i64Bit, X, C);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(Body, "#0x8") >= 1);
    CHECK(CountContaining(Body, "nop") >= 1);
    CHECK(CountContaining(Body, "mul ") == 1);
    CHECK(CountContaining(Body, "lsl ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    Env.IO->InGPR[0] = 50;
    Env.RunDirectIR(Code);
    CHECK(Env.IO->OutGPR[0] == 400);
#endif
  }

  SECTION("Self-aliasing Mul(c, c) is NOT mis-elided") {
    const auto Code = Env.CompileDirectIR([&](IREmitter& E, OrderedNode* Base) {
      auto C = E._Constant(8);
      // Emit raw OP_MUL to exercise AluOps.cpp's self-alias negative guard.
      auto R = E.IREmitterBase::_Mul(OpSize::i64Bit, C, C);
      Env.EmitStoreOutGPR(E, Base, 0, R);
      Env.EmitStopExit(E);
    });
    const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(Body, "mul ") == 1);
    CHECK(CountContaining(Body, "lsl ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    Env.RunDirectIR(Code);
    CHECK(Env.IO->OutGPR[0] == 64);
#endif
  }

  SECTION("GPRFixed destination constant is NOT elided") {
    OrderedNode* ConstNode {};
    OrderedNode* MulNode {};
    const auto Code = Env.CompileDirectIR(
      [&](IREmitter& E, OrderedNode* Base) {
        auto* X = Env.EmitLoadInGPR(E, Base, 0);
        ConstNode = E._Constant(8);
        // Emit raw OP_MUL to exercise AluOps.cpp's dead-constant-elision negative guard.
        MulNode = E.IREmitterBase::_Mul(OpSize::i64Bit, X, ConstNode);
        Env.EmitStoreOutGPR(E, Base, 0, MulNode);
        Env.EmitStopExit(E);
      },
      [&](IREmitter& E) {
        // Assign ConstNode to GPRFixed(0) (guest RAX / x4) so RA treats it as static guest state.
        const PhysicalRegister FixedReg(RegClass::GPRFixed, 0);
        ConstNode->Reg = FixedReg.Raw;
        auto* MulOp = E.ViewIR().GetOp<IROp_Header>(MulNode);
        MulOp->Args[1] = OrderedNodeWrapper::FromImmediate(FixedReg.Raw);
      });
    const auto Body = SyntheticBody(Code.Disasm);
#ifdef VIXL_DISASSEMBLER
    CHECK(CountContaining(Body, "mul ") == 1);
    CHECK(CountContaining(Body, "lsl ") == 0);
#endif
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    Env.IO->InGPR[0] = 100;
    Env.RunDirectIR(Code);
    CHECK(Env.IO->OutGPR[0] == 800);
    // Static guest RAX (GPRFixed(0)) MUST have received 8!
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 8);
#endif
  }
}
