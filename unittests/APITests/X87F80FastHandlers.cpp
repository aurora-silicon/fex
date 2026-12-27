// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Common/SoftFloat.h"
#include "Common/X87Math.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Interpreter/Fallbacks/F80Fallbacks.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string_view>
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
    return {0, UINT64_MAX, false};
  }
};

struct DisasmCompileEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  explicit DisasmCompileEnv(bool ReducedPrecision) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = true;
    HostFeatures.SupportsFlagM = true;
    HostFeatures.SupportsFlagM2 = true;
    HostFeatures.SupportsAPFLG = false;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;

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

    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~DisasmCompileEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
using UnaryFn = FEXCore::VectorRegType (*)(uint16_t, FEXCore::VectorRegType, FEXCore::Core::CpuStateFrame*);
using BinaryFn = FEXCore::VectorRegType (*)(uint16_t, FEXCore::VectorRegType, FEXCore::VectorRegType, FEXCore::Core::CpuStateFrame*);

struct SlowCountTable {
  std::atomic<uint64_t> Round {0};
  std::atomic<uint64_t> Sqrt {0};
  std::atomic<uint64_t> Scale {0};
  std::atomic<uint64_t> XtractExp {0};
  std::atomic<uint64_t> XtractSig {0};
  std::atomic<uint64_t> Fprem {0};
  std::atomic<uint64_t> Fprem1 {0};

  void Reset() {
    Round.store(0, std::memory_order_relaxed);
    Sqrt.store(0, std::memory_order_relaxed);
    Scale.store(0, std::memory_order_relaxed);
    XtractExp.store(0, std::memory_order_relaxed);
    XtractSig.store(0, std::memory_order_relaxed);
    Fprem.store(0, std::memory_order_relaxed);
    Fprem1.store(0, std::memory_order_relaxed);
  }
};

SlowCountTable g_SlowCounts;

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType CountedRound(uint16_t FCW, FEXCore::VectorRegType Src, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.Round.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ROUND>::handle(FCW, Src, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType CountedSqrt(uint16_t FCW, FEXCore::VectorRegType Src, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.Sqrt.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SQRT>::handle(FCW, Src, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType
CountedScale(uint16_t FCW, FEXCore::VectorRegType Src1, FEXCore::VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.Scale.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SCALE>::handle(FCW, Src1, Src2, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType
CountedXtractExp(uint16_t FCW, FEXCore::VectorRegType Src, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.XtractExp.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_EXP>::handle(FCW, Src, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType
CountedXtractSig(uint16_t FCW, FEXCore::VectorRegType Src, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.XtractSig.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_SIG>::handle(FCW, Src, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType
CountedFprem(uint16_t FCW, FEXCore::VectorRegType Src1, FEXCore::VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.Fprem.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FPREM>::handle(FCW, Src1, Src2, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType
CountedFprem1(uint16_t FCW, FEXCore::VectorRegType Src1, FEXCore::VectorRegType Src2, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounts.Fprem1.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FPREM1>::handle(FCW, Src1, Src2, Frame);
}

constexpr uint16_t MakeFCW(uint32_t PC, uint32_t RC) {
  return static_cast<uint16_t>(0x007F | ((PC & 3U) << 8) | ((RC & 3U) << 10));
}

X80SoftFloat MakeF80(uint16_t Sign, uint16_t Exp, uint64_t Sig) {
  return X80SoftFloat(Sign, Exp, Sig);
}

FEXCore::VectorRegType ReadMM(const FEXCore::Core::CpuStateFrame* Frame, uint8_t StackIdx) {
  const uint8_t Top = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7;
  const uint8_t Phys = (Top + StackIdx) & 7;
  FEXCore::VectorRegType Out {};
  std::memcpy(&Out, &Frame->State.mm[Phys][0], sizeof(Out));
  return Out;
}

void CheckF80BitsEqual(FEXCore::VectorRegType ActualVec, FEXCore::VectorRegType ExpectedVec) {
  uint64_t ActLo {}, ActHi {}, ExpLo {}, ExpHi {};
  std::memcpy(&ActLo, &ActualVec, 8);
  std::memcpy(&ActHi, reinterpret_cast<const uint8_t*>(&ActualVec) + 8, 8);
  std::memcpy(&ExpLo, &ExpectedVec, 8);
  std::memcpy(&ExpHi, reinterpret_cast<const uint8_t*>(&ExpectedVec) + 8, 8);
  INFO("Actual:   sig=0x" << std::hex << ActLo << " top=0x" << ActHi);
  INFO("Expected: sig=0x" << std::hex << ExpLo << " top=0x" << ExpHi);
  CHECK(ActLo == ExpLo);
  CHECK(ActHi == ExpHi);
}

struct X87FastExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  uint64_t StopHandlerAddr {};
  bool ReducedPrecision {};
  static constexpr size_t CodeSize = 32 * 1024;
  static constexpr size_t DataSize = 8192;

  explicit X87FastExecEnv(bool ReducedPrecision_ = false)
    : ReducedPrecision(ReducedPrecision_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;

    CodeMem = static_cast<uint8_t*>(mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = GDT;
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

    // Install counting slow-fallback hooks while leaving the fast ARM64 ABIHandler pointers intact.
    if (!ReducedPrecision) {
      auto& Ptrs = Frame->Pointers.FallbackHandlerPointers;
      Ptrs[FEXCore::Core::OPINDEX_F80ROUND].Func = reinterpret_cast<uint64_t>(&CountedRound);
      Ptrs[FEXCore::Core::OPINDEX_F80SQRT].Func = reinterpret_cast<uint64_t>(&CountedSqrt);
      Ptrs[FEXCore::Core::OPINDEX_F80SCALE].Func = reinterpret_cast<uint64_t>(&CountedScale);
      Ptrs[FEXCore::Core::OPINDEX_F80XTRACT_EXP].Func = reinterpret_cast<uint64_t>(&CountedXtractExp);
      Ptrs[FEXCore::Core::OPINDEX_F80XTRACT_SIG].Func = reinterpret_cast<uint64_t>(&CountedXtractSig);
      Ptrs[FEXCore::Core::OPINDEX_F80FPREM].Func = reinterpret_cast<uint64_t>(&CountedFprem);
      Ptrs[FEXCore::Core::OPINDEX_F80FPREM1].Func = reinterpret_cast<uint64_t>(&CountedFprem1);
    }

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopHandlerAddr = SigCfg.ThreadStopHandlerAddressSpillSRA;
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(StopHandlerAddr));
  }

  ~X87FastExecEnv() {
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
    if (CodeMem && CodeMem != MAP_FAILED) {
      munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      munmap(DataMem, DataSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t EmitSlot(size_t SlotIdx, std::initializer_list<uint8_t> Bytes) {
    constexpr size_t Stride = 64;
    REQUIRE((SlotIdx + 1) * Stride < CodeSize - 64);
    uint8_t* Dst = CodeMem + SlotIdx * Stride;
    std::memset(Dst, 0xCC, Stride);
    std::memcpy(Dst, Bytes.begin(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  void ResetState(uint16_t FCW) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.mm, 0, sizeof(Frame->State.mm));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    Frame->State.FCW = FCW;
    Frame->State.AbridgedFTW = 0;
    Frame->State.mxcsr = 0x1F80;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(DataMem + 4096);
    std::memcpy(DataMem + 4096, &StopRIP, sizeof(StopRIP));
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void SetGuestF80Stack(std::initializer_list<X80SoftFloat> TopToBottom) {
    auto* Frame = Thread->CurrentFrame;
    const uint8_t Count = static_cast<uint8_t>(TopToBottom.size());
    const uint8_t Top = (8 - Count) & 7;
    Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = Top;
    uint8_t FTW = 0;
    uint8_t Idx = 0;
    for (const auto& Val : TopToBottom) {
      const uint8_t Phys = (Top + Idx) & 7;
      std::memset(&Frame->State.mm[Phys][0], 0, 16);
      std::memcpy(&Frame->State.mm[Phys][0], &Val, sizeof(Val));
      FTW |= static_cast<uint8_t>(1U << Phys);
      ++Idx;
    }
    Frame->State.AbridgedFTW = FTW;
  }

  struct RefCpuStateFrame : FEXCore::Core::CpuStateFrame {
    explicit RefCpuStateFrame(FEXCore::Core::InternalThreadState* T)
      : FEXCore::Core::CpuStateFrame {} {
      Thread = T;
    }
  };

  void Run(uint64_t EntryRIP) {
    auto* Frame = Thread->CurrentFrame;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, 0x202U);
    Frame->State.rip = EntryRIP;
    CTX->ExecuteThread(Thread);
    REQUIRE(Frame->State.gregs[FEXCore::X86State::REG_RSP] == reinterpret_cast<uint64_t>(DataMem + 4096 + sizeof(StopRIP)));
  }
};

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E3779B97F4A7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D049BB133111EBULL;
  return Z ^ (Z >> 31);
}
#endif
} // namespace

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
TEST_CASE("F80 fast handler FRNDINT matches fallback across all RC/PC modes", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(false);
  // x86-64: cmp rdi, rsi; frndint; pushfq; pop rax; ret
  // Preserving NZCV across frndint is checked via pushfq -> rax!
  const uint64_t Entry = Env.EmitSlot(0, {
    0x48, 0x39, 0xF7, // cmp rdi, rsi
    0xD9, 0xFC,       // frndint
    0x9C,             // pushfq
    0x58,             // pop rax
    0xC3,             // ret
  });

  const std::array<X80SoftFloat, 28> FastInputs = {
    MakeF80(0, 0x0000, 0),                      // +0.0
    MakeF80(1, 0x0000, 0),                      // -0.0
    MakeF80(0, 0x0001, 1ULL << 63),             // +min_normal
    MakeF80(1, 0x0001, 1ULL << 63),             // -min_normal
    MakeF80(0, 0x3FFD, 1ULL << 63),             // +0.25
    MakeF80(1, 0x3FFD, ~0ULL),                  // -(0.5 - ulp)
    MakeF80(0, 0x3FFE, 1ULL << 63),             // +0.5 (exact tie -> even 0)
    MakeF80(1, 0x3FFE, 1ULL << 63),             // -0.5 (exact tie -> even -0)
    MakeF80(0, 0x3FFE, (1ULL << 63) + 1),       // +0.5 + ulp
    MakeF80(1, 0x3FFE, (1ULL << 63) + 1),       // -(0.5 + ulp)
    MakeF80(0, 0x3FFE, ~0ULL),                  // +1.0 - ulp
    MakeF80(1, 0x3FFE, ~0ULL),                  // -(1.0 - ulp)
    MakeF80(0, 0x3FFF, 1ULL << 63),             // +1.0
    MakeF80(1, 0x3FFF, 1ULL << 63),             // -1.0
    MakeF80(0, 0x3FFF, 0xC000'0000'0000'0000),  // +1.5 (odd tie -> 2)
    MakeF80(1, 0x3FFF, 0xC000'0000'0000'0000),  // -1.5 (odd tie -> -2)
    MakeF80(0, 0x4000, 0xA000'0000'0000'0000),  // +2.5 (even tie -> 2)
    MakeF80(1, 0x4000, 0xA000'0000'0000'0000),  // -2.5 (even tie -> -2)
    MakeF80(0, 0x4000, 0xA000'0000'0000'0001),  // +2.5 + ulp
    MakeF80(0, 0x4000, 0xE000'0000'0000'0000),  // +3.5 (odd tie -> 4)
    MakeF80(0, 0x403D, 0x8000'0000'0000'0001),  // +2^62 + 0.5 (even tie)
    MakeF80(0, 0x403D, 0x8000'0000'0000'0003),  // +2^62 + 1.5 (odd tie)
    MakeF80(0, 0x403D, ~0ULL),                  // +2^63 - 0.5 (rounds up to +2^63)
    MakeF80(1, 0x403D, ~0ULL),                  // -(2^63 - 0.5) (rounds to -2^63)
    MakeF80(0, 0x403E, 1ULL << 63),             // +2^63 (already int)
    MakeF80(1, 0x403E, ~0ULL),                  // -(2^64 - 1) (already int)
    MakeF80(0, 0x403F, 0xABCD'EF01'2345'6789),  // > 2^64 (already int)
    MakeF80(1, 0x7FFE, ~0ULL),                  // -max_normal (already int)
  };

  for (uint32_t PC : {0U, 1U, 2U, 3U}) {
    for (uint32_t RC = 0; RC < 4; ++RC) {
      const uint16_t FCW = MakeFCW(PC, RC);
      for (const auto& Input : FastInputs) {
        Env.ResetState(FCW);
        Env.SetGuestF80Stack({Input});
        // Set live GPR sentinels and trigger CF=1, SF=1, OF=1 via cmp(0x8000..., 0x8000...1).
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0x8000'0000'0000'0000ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x0000'0000'0000'0001ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0xDEAD'BEEF'CAFE'BABEULL;
        Frame->State.gregs[FEXCore::X86State::REG_R12] = 0x1122'3344'5566'7788ULL;
        g_SlowCounts.Reset();

        Env.Run(Entry);

        CHECK(g_SlowCounts.Round.load() == 0);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0xDEAD'BEEF'CAFE'BABEULL);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_R12] == 0x1122'3344'5566'7788ULL);
        // 0x8000... - 1 = 0x7FFF...: OF=1 (0x800), SF=0, ZF=0, CF=0.
        CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x800ULL);

        X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
        const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ROUND>::handle(FCW, Input, &RefFrame);
        CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
        CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
      }
    }
  }

  const std::array<X80SoftFloat, 8> SlowInputs = {
    MakeF80(0, 0x0000, 1ULL),                  // +denormal
    MakeF80(1, 0x0000, (1ULL << 62) | 7),      // -denormal
    MakeF80(0, 0x0000, 1ULL << 63),            // pseudo-denormal
    MakeF80(0, 0x3FFF, 0x1234'5678ULL),        // unnormal (missing int bit)
    MakeF80(0, 0x7FFF, 1ULL << 63),            // +Inf
    MakeF80(1, 0x7FFF, 1ULL << 63),            // -Inf
    MakeF80(0, 0x7FFF, 0xC000'0000'0000'1234), // +QNaN
    MakeF80(1, 0x7FFF, 0x8000'0000'0000'0001), // -SNaN
  };

  for (uint32_t RC = 0; RC < 4; ++RC) {
    const uint16_t FCW = MakeFCW(3, RC);
    for (const auto& Input : SlowInputs) {
      Env.ResetState(FCW);
      Env.SetGuestF80Stack({Input});
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 5;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = 10; // CF=1, SF=1
      g_SlowCounts.Reset();

      Env.Run(Entry);

      CHECK(g_SlowCounts.Round.load() == 1);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x81ULL); // SF|CF

      X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
      const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ROUND>::handle(FCW, Input, &RefFrame);
      CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
    }
  }
}

TEST_CASE("F80 fast handler FSQRT matches fallback across all PC/RC modes and host FPCR states", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(false);
  // x86-64: ldmxcsr [rdx]; cmp rdi, rsi; fsqrt; pushfq; pop rax; ret
  const uint64_t Entry = Env.EmitSlot(0, {
    0x0F, 0xAE, 0x12, // ldmxcsr [rdx]
    0x48, 0x39, 0xF7, // cmp rdi, rsi
    0xD9, 0xFA,       // fsqrt
    0x9C,             // pushfq
    0x58,             // pop rax
    0xC3,             // ret
  });

  fextl::vector<X80SoftFloat> FastInputs = {
    MakeF80(0, 0x0000, 0),                        // +0.0
    MakeF80(1, 0x0000, 0),                        // -0.0
    MakeF80(0, 0x0001, 1ULL << 63),               // min normal (even)
    MakeF80(0, 0x0002, 1ULL << 63),               // min normal (odd)
    MakeF80(0, 0x0001, ~0ULL),                    // min normal max sig (even)
    MakeF80(0, 0x0002, ~0ULL),                    // min normal max sig (odd)
    MakeF80(0, 0x3FFD, 1ULL << 63),               // 0.25
    MakeF80(0, 0x3FFE, 1ULL << 63),               // 0.5
    MakeF80(0, 0x3FFF, 1ULL << 63),               // 1.0
    MakeF80(0, 0x3FFF, (1ULL << 63) + 1),         // 1.0 + 1 ulp
    MakeF80(0, 0x3FFF, ~0ULL),                    // 2.0 - 1 ulp
    MakeF80(0, 0x4000, 1ULL << 63),               // 2.0
    MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL), // 3.0
    MakeF80(0, 0x4000, ~0ULL),                    // 4.0 - 1 ulp (triggers fsqrt==2.0 clamp & carry-out!)
    MakeF80(0, 0x4001, 1ULL << 63),               // 4.0
    MakeF80(0, 0x4002, 0x9000'0000'0000'0000ULL), // 9.0
    MakeF80(0, 0x7FFD, ~0ULL),                    // max even normal
    MakeF80(0, 0x7FFE, 1ULL << 63),               // max odd power of two
    MakeF80(0, 0x7FFE, ~0ULL),                    // max normal overall
    // Exact 24-bit midpoint tie: ((2^23 + 0.5) * 2^-23)^2 = 1 + 2^-23 + 2^-48 (even tie in 24-bit PC)
    MakeF80(0, 0x3FFF, (1ULL << 63) | (1ULL << 40) | (1ULL << 15)),
    // Odd 24-bit midpoint tie: ((2^23 + 1.5) * 2^-23)^2 = 1 + 3*2^-23 + 9*2^-48
    MakeF80(0, 0x3FFF, (1ULL << 63) | (3ULL << 40) | (9ULL << 15)),
    // Just above / below 24-bit midpoint tie
    MakeF80(0, 0x3FFF, ((1ULL << 63) | (1ULL << 40) | (1ULL << 15)) + 1),
    MakeF80(0, 0x3FFF, ((1ULL << 63) | (1ULL << 40) | (1ULL << 15)) - 1),
    // Near 53-bit carry-out
    MakeF80(0, 0x4000, 0xFFFF'FFFF'FFFF'F000ULL),
    MakeF80(0, 0x4000, 0xFFFF'FFFF'FFFF'F800ULL),
  };

  uint64_t Rng = 0x517CC1B727220A95ULL;
  for (int i = 0; i < 120; ++i) {
    const uint16_t Exp = static_cast<uint16_t>(1 + (SplitMix64(Rng) % 0x7FFE));
    const uint64_t Sig = (1ULL << 63) | SplitMix64(Rng);
    FastInputs.push_back(MakeF80(0, Exp, Sig));
  }

  // Test ALL valid PC in {0, 2, 3} x ALL RC in {0, 1, 2, 3}, rotating host MXCSR/FPCR rounding + FTZ/DAZ.
  const std::array<uint32_t, 5> MxcsrValues = {
    0x1F80U, // RN
    0x3F80U, // RM
    0x5F80U, // RP
    0x7F80U, // RZ
    0xFFC0U, // RZ + FTZ + DAZ
  };
  uint32_t* MxcsrMem = reinterpret_cast<uint32_t*>(Env.DataMem + 128);

  size_t Iter = 0;
  for (uint32_t PC : {0U, 2U, 3U}) {
    for (uint32_t RC = 0; RC < 4; ++RC) {
      const uint16_t FCW = MakeFCW(PC, RC);
      for (const auto& Input : FastInputs) {
        *MxcsrMem = MxcsrValues[Iter++ % MxcsrValues.size()];
        Env.ResetState(FCW);
        Env.SetGuestF80Stack({Input});
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(MxcsrMem);
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = 10;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = 10; // ZF=1
        Frame->State.gregs[FEXCore::X86State::REG_R13] = 0xA5A5'5A5A'1234'5678ULL;
        g_SlowCounts.Reset();

        Env.Run(Entry);

        CHECK(g_SlowCounts.Sqrt.load() == 0);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_R13] == 0xA5A5'5A5A'1234'5678ULL);
        CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x40ULL); // ZF=1

        X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
        const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SQRT>::handle(FCW, Input, &RefFrame);
        CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
        CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
      }
    }
  }

  // Explicitly test every MXCSR mode on the fsqrt==2.0 boundary input (4.0 - 1 ulp).
  for (uint32_t Mxcsr : MxcsrValues) {
    *MxcsrMem = Mxcsr;
    for (uint32_t PC : {0U, 2U, 3U}) {
      for (uint32_t RC = 0; RC < 4; ++RC) {
        const uint16_t FCW = MakeFCW(PC, RC);
        const auto Input = MakeF80(0, 0x4000, ~0ULL);
        Env.ResetState(FCW);
        Env.SetGuestF80Stack({Input});
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(MxcsrMem);
        g_SlowCounts.Reset();
        Env.Run(Entry);
        CHECK(g_SlowCounts.Sqrt.load() == 0);

        X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
        const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SQRT>::handle(FCW, Input, &RefFrame);
        CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
      }
    }
  }

  // Slow-path fallback cases (negative, denormal, unnormal, Inf, NaN).
  *MxcsrMem = 0x1F80U;
  const std::array<X80SoftFloat, 9> SlowInputs = {
    MakeF80(1, 0x3FFF, 1ULL << 63),            // -1.0
    MakeF80(1, 0x0001, 1ULL << 63),            // -min_normal
    MakeF80(0, 0x0000, 1ULL),                  // +denormal
    MakeF80(1, 0x0000, 1ULL),                  // -denormal
    MakeF80(0, 0x0000, 1ULL << 63),            // pseudo-denormal
    MakeF80(0, 0x3FFF, 0x4000'0000'0000'0000), // unnormal
    MakeF80(0, 0x7FFF, 1ULL << 63),            // +Inf
    MakeF80(1, 0x7FFF, 1ULL << 63),            // -Inf
    MakeF80(0, 0x7FFF, 0xC000'0000'0000'0001), // QNaN
  };

  for (const auto& Input : SlowInputs) {
    const uint16_t FCW = MakeFCW(3, 0);
    Env.ResetState(FCW);
    Env.SetGuestF80Stack({Input});
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(MxcsrMem);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 2; // CF=1, SF=1
    g_SlowCounts.Reset();

    Env.Run(Entry);

    CHECK(g_SlowCounts.Sqrt.load() == 1);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x81ULL);

    X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
    const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SQRT>::handle(FCW, Input, &RefFrame);
    CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
    CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
  }
}

TEST_CASE("F80 fast handler FSCALE matches fallback across normal, zero, and boundary cases", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(false);
  // x86-64: cmp rdi, rsi; fscale; pushfq; pop rax; ret
  const uint64_t Entry = Env.EmitSlot(0, {
    0x48, 0x39, 0xF7, // cmp rdi, rsi
    0xD9, 0xFD,       // fscale
    0x9C,             // pushfq
    0x58,             // pop rax
    0xC3,             // ret
  });

  struct Pair {
    X80SoftFloat X; // ST(0)
    X80SoftFloat Y; // ST(1)
  };

  const std::array<Pair, 20> FastPairs = {{
    {MakeF80(0, 0x3FFF, 0x9234'5678'9ABC'DEF1ULL), MakeF80(0, 0x0000, 0)},                        // x * 2^(+0)
    {MakeF80(1, 0x3FFF, 0x9234'5678'9ABC'DEF1ULL), MakeF80(1, 0x0000, 0)},                        // -x * 2^(-0)
    {MakeF80(0, 0x3FFF, 0xABCD'0000'0000'0001ULL), MakeF80(0, 0x3FFE, ~0ULL)},                    // |y| < 1 (+0.999..)
    {MakeF80(1, 0x3FFF, 0xABCD'0000'0000'0001ULL), MakeF80(1, 0x3FFE, ~0ULL)},                    // |y| < 1 (-0.999..)
    {MakeF80(0, 0x3FFF, 0x8000'0000'0000'0000ULL), MakeF80(0, 0x3FFF, 0xC000'0000'0000'0000ULL)}, // 1.0 * 2^trunc(1.5)
    {MakeF80(1, 0x3FFF, 0xC000'0000'0000'0000ULL), MakeF80(1, 0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL)}, // -1.5 * 2^trunc(-1.999)
    {MakeF80(0, 0x3FFF, 0xF000'0000'0000'0001ULL), MakeF80(0, 0x4002, 0xA800'0000'0000'0000ULL)}, // x * 2^10
    {MakeF80(0, 0x3FFF, 0xF000'0000'0000'0001ULL), MakeF80(1, 0x4002, 0xA800'0000'0000'0000ULL)}, // x * 2^-10
    // Exact boundary NewExp == 0x7FFE (1 + 32765 == 32766 == 0x7FFE)
    {MakeF80(0, 0x0001, 0x8000'0000'0000'0005ULL), MakeF80(0, 0x400D, 0xFFFA'0000'0000'0000ULL)},
    // Exact boundary NewExp == 1 (0x7FFE - 32765 == 1)
    {MakeF80(1, 0x7FFE, 0x8000'0000'0000'0005ULL), MakeF80(1, 0x400D, 0xFFFA'0000'0000'0000ULL)},
    // Boundary UnbiasedY == 14 (+32767) with Exp_x == 1 -> NewExp == 32768? Wait: 1 + 32765 ok, let's test Exp_x=0x4000, y=-16383 -> NewExp=1
    {MakeF80(0, 0x4000, 0x8123'4567'89AB'CDEFULL), MakeF80(1, 0x400C, 0xFFFC'0000'0000'0000ULL)}, // 0x4000 - 16383 = 1
    {MakeF80(0, 0x3FFF, 0x8123'4567'89AB'CDEFULL), MakeF80(0, 0x400C, 0xFFFC'0000'0000'0000ULL)}, // 0x3FFF + 16383 = 0x7FFE
    // +/-0.0 scaled by finite y
    {MakeF80(0, 0x0000, 0), MakeF80(0, 0x0000, 0)},
    {MakeF80(1, 0x0000, 0), MakeF80(0, 0x0000, 0)},
    {MakeF80(0, 0x0000, 0), MakeF80(1, 0x0000, 0)},
    {MakeF80(1, 0x0000, 0), MakeF80(1, 0x0000, 0)},
    {MakeF80(0, 0x0000, 0), MakeF80(0, 0x4005, 0x8000'0000'0000'0000ULL)},
    {MakeF80(1, 0x0000, 0), MakeF80(1, 0x4005, 0x8000'0000'0000'0000ULL)},
    {MakeF80(0, 0x0000, 0), MakeF80(0, 0x7FFE, ~0ULL)},
    {MakeF80(1, 0x0000, 0), MakeF80(1, 0x7FFE, ~0ULL)},
  }};

  for (uint32_t RC = 0; RC < 4; ++RC) {
    const uint16_t FCW = MakeFCW(3, RC);
    for (const auto& P : FastPairs) {
      Env.ResetState(FCW);
      Env.SetGuestF80Stack({P.X, P.Y}); // ST(0)=X, ST(1)=Y
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = 2; // CF=1, SF=1
      g_SlowCounts.Reset();

      Env.Run(Entry);

      CHECK(g_SlowCounts.Scale.load() == 0);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x81ULL);

      X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
      const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SCALE>::handle(FCW, P.X, P.Y, &RefFrame);
      CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
      // ST(1) must remain untouched.
      CheckF80BitsEqual(ReadMM(Frame, 1), P.Y);
    }
  }

  const std::array<Pair, 14> SlowPairs = {{
    // Overflow: NewExp == 0x7FFF
    {MakeF80(0, 0x7FFE, 1ULL << 63), MakeF80(0, 0x3FFF, 1ULL << 63)},
    // Overflow: y = +32768 (UnbiasedY == 15)
    {MakeF80(0, 0x0001, 1ULL << 63), MakeF80(0, 0x400E, 1ULL << 63)},
    // Overflow: huge y (UnbiasedY == 40)
    {MakeF80(0, 0x3FFF, 1ULL << 63), MakeF80(0, 0x4027, 1ULL << 63)},
    // Underflow: NewExp == 0 (denormal)
    {MakeF80(0, 0x0001, ~0ULL), MakeF80(1, 0x3FFF, 1ULL << 63)},
    // Underflow: NewExp == -32767 (y = -32768, tests shift >> 15 catches deep negatives!)
    {MakeF80(0, 0x0001, 1ULL << 63), MakeF80(1, 0x400E, 1ULL << 63)},
    // Underflow: y = -65535 (NewExp = 1 - 65535 = -65534)
    {MakeF80(0, 0x0001, 1ULL << 63), MakeF80(1, 0x400E, ~0ULL)},
    // 0 * 2^+Inf -> Invalid
    {MakeF80(0, 0x0000, 0), MakeF80(0, 0x7FFF, 1ULL << 63)},
    // 0 * 2^-Inf -> 0
    {MakeF80(1, 0x0000, 0), MakeF80(1, 0x7FFF, 1ULL << 63)},
    // Inf * 2^-Inf -> Invalid
    {MakeF80(0, 0x7FFF, 1ULL << 63), MakeF80(1, 0x7FFF, 1ULL << 63)},
    // Normal * 2^+Inf -> +Inf
    {MakeF80(1, 0x3FFF, 1ULL << 63), MakeF80(0, 0x7FFF, 1ULL << 63)},
    // Denormal x / denormal y / unnormal / NaN
    {MakeF80(0, 0x0000, 1ULL), MakeF80(0, 0x3FFF, 1ULL << 63)},
    {MakeF80(0, 0x3FFF, 1ULL << 63), MakeF80(0, 0x0000, 1ULL)},
    {MakeF80(0, 0x3FFF, 0x4000'0000'0000'0000ULL), MakeF80(0, 0x3FFF, 1ULL << 63)},
    {MakeF80(0, 0x3FFF, 1ULL << 63), MakeF80(0, 0x7FFF, 0xC000'0000'0000'0007ULL)},
  }};

  for (uint32_t RC = 0; RC < 4; ++RC) {
    const uint16_t FCW = MakeFCW(3, RC);
    for (const auto& P : SlowPairs) {
      Env.ResetState(FCW);
      Env.SetGuestF80Stack({P.X, P.Y});
      auto* Frame = Env.Thread->CurrentFrame;
      g_SlowCounts.Reset();

      Env.Run(Entry);

      CHECK(g_SlowCounts.Scale.load() == 1);

      X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
      const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SCALE>::handle(FCW, P.X, P.Y, &RefFrame);
      CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
    }
  }
}

TEST_CASE("F80 fast handlers FXTRACT (EXP and SIG) match fallback", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(false);
  // x86-64: cmp rdi, rsi; fxtract; pushfq; pop rax; ret
  const uint64_t Entry = Env.EmitSlot(0, {
    0x48, 0x39, 0xF7, // cmp rdi, rsi
    0xD9, 0xF4,       // fxtract
    0x9C,             // pushfq
    0x58,             // pop rax
    0xC3,             // ret
  });

  const std::array<X80SoftFloat, 14> FastInputs = {
    MakeF80(0, 0x0001, 1ULL << 63),               // min normal -> exp = -16382
    MakeF80(1, 0x0001, ~0ULL),                    // -min normal max sig
    MakeF80(0, 0x3FFE, 0xABCD'EF01'2345'6789ULL), // exp = -1
    MakeF80(1, 0x3FFE, 1ULL << 63),               // -0.5 -> exp = -1
    MakeF80(0, 0x3FFF, 1ULL << 63),               // +1.0 -> exp = +0.0
    MakeF80(1, 0x3FFF, 0xC000'0000'0000'0001ULL), // -1.5 -> exp = +0.0
    MakeF80(0, 0x4000, 1ULL << 63),               // +2.0 -> exp = +1.0
    MakeF80(1, 0x4000, ~0ULL),                    // -(4-ulp) -> exp = +1.0
    MakeF80(0, 0x4005, 0x8000'0000'0000'0001ULL), // exp = +6
    MakeF80(1, 0x3F00, 0xFEDC'BA98'7654'3210ULL), // exp = -255
    MakeF80(0, 0x7FFD, 0x9999'9999'9999'9999ULL), // exp = +16382
    MakeF80(0, 0x7FFE, 1ULL << 63),               // max normal -> exp = +16383
    MakeF80(1, 0x7FFE, ~0ULL),                    // -max normal -> exp = +16383
    MakeF80(0, 0x1234, 0x8000'1234'5678'9ABCULL),
  };

  for (const auto& Input : FastInputs) {
    const uint16_t FCW = MakeFCW(3, 0);
    Env.ResetState(FCW);
    Env.SetGuestF80Stack({Input});
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = 7;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 7; // ZF=1
    g_SlowCounts.Reset();

    Env.Run(Entry);

    CHECK(g_SlowCounts.XtractExp.load() == 0);
    CHECK(g_SlowCounts.XtractSig.load() == 0);
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x40ULL);

    X87FastExecEnv::RefCpuStateFrame RefExpFrame {Env.Thread}, RefSigFrame {Env.Thread};
    const auto ExpectedExp = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_EXP>::handle(FCW, Input, &RefExpFrame);
    const auto ExpectedSig = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_SIG>::handle(FCW, Input, &RefSigFrame);
    // FXTRACT pushes Exp then Sig: ST(0) = Sig, ST(1) = Exp.
    CheckF80BitsEqual(ReadMM(Frame, 0), ExpectedSig);
    CheckF80BitsEqual(ReadMM(Frame, 1), ExpectedExp);
  }

  const std::array<X80SoftFloat, 8> SlowInputs = {
    MakeF80(0, 0x0000, 0),                     // +0.0
    MakeF80(1, 0x0000, 0),                     // -0.0
    MakeF80(0, 0x0000, 1ULL),                  // +denormal
    MakeF80(1, 0x0000, 1ULL << 63),            // pseudo-denormal
    MakeF80(0, 0x3FFF, 0x4000'0000'0000'0000), // unnormal
    MakeF80(0, 0x7FFF, 1ULL << 63),            // +Inf
    MakeF80(1, 0x7FFF, 1ULL << 63),            // -Inf
    MakeF80(0, 0x7FFF, 0xC000'0000'0000'0042), // QNaN
  };

  for (const auto& Input : SlowInputs) {
    const uint16_t FCW = MakeFCW(3, 0);
    Env.ResetState(FCW);
    Env.SetGuestF80Stack({Input});
    auto* Frame = Env.Thread->CurrentFrame;
    g_SlowCounts.Reset();

    Env.Run(Entry);

    CHECK(g_SlowCounts.XtractExp.load() == 1);
    CHECK(g_SlowCounts.XtractSig.load() == 1);

    X87FastExecEnv::RefCpuStateFrame RefExpFrame {Env.Thread}, RefSigFrame {Env.Thread};
    const auto ExpectedExp = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_EXP>::handle(FCW, Input, &RefExpFrame);
    const auto ExpectedSig = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80XTRACT_SIG>::handle(FCW, Input, &RefSigFrame);
    CheckF80BitsEqual(ReadMM(Frame, 0), ExpectedSig);
    CheckF80BitsEqual(ReadMM(Frame, 1), ExpectedExp);
  }
}

TEST_CASE("F80 fast handlers FPREM and FPREM1 match fallback including C0/C1/C2/C3 flags", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(false);
  // Slot 0: cmp rdi, rsi; fprem;  pushfq; pop rax; ret
  const uint64_t EntryFprem = Env.EmitSlot(0, {
    0x48, 0x39, 0xF7, // cmp rdi, rsi
    0xD9, 0xF8,       // fprem
    0x9C,             // pushfq
    0x58,             // pop rax
    0xC3,             // ret
  });
  // Slot 1: cmp rdi, rsi; fprem1; pushfq; pop rax; ret
  const uint64_t EntryFprem1 = Env.EmitSlot(1, {
    0x48, 0x39, 0xF7, // cmp rdi, rsi
    0xD9, 0xF5,       // fprem1
    0x9C,             // pushfq
    0x58,             // pop rax
    0xC3,             // ret
  });

  struct Pair {
    X80SoftFloat X; // ST(0) dividend
    X80SoftFloat Y; // ST(1) divisor
  };

  fextl::vector<Pair> FastPairs = {
    // +/-0.0 % normal y
    {MakeF80(0, 0x0000, 0), MakeF80(0, 0x3FFF, 0xC000'0000'0000'0000ULL)},
    {MakeF80(1, 0x0000, 0), MakeF80(1, 0x4005, 0x9000'0000'0000'0000ULL)},
    // Distance < -1 (|x| < |y|/2)
    {MakeF80(0, 0x3FFD, 0xFFFF'FFFF'FFFF'FFFFULL), MakeF80(0, 0x3FFF, 1ULL << 63)},
    {MakeF80(1, 0x3F00, 0xABCD'EF01'2345'6789ULL), MakeF80(0, 0x4010, 0x9999'9999'9999'9999ULL)},
    // Distance == -1: Sig_x < Sig_y, == Sig_y (exact half tie), > Sig_y (FPREM1 flips!)
    {MakeF80(0, 0x3FFE, 0x8000'0000'0000'0000ULL), MakeF80(0, 0x3FFF, 0x9000'0000'0000'0000ULL)},
    {MakeF80(0, 0x3FFE, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x3FFF, 0x9000'0000'0000'0000ULL)},
    {MakeF80(1, 0x3FFE, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x3FFF, 0x9000'0000'0000'0000ULL)},
    {MakeF80(0, 0x3FFE, 0x9000'0000'0000'0001ULL), MakeF80(0, 0x3FFF, 0x9000'0000'0000'0000ULL)},
    {MakeF80(1, 0x3FFE, 0xFFFF'FFFF'FFFF'FFFFULL), MakeF80(1, 0x3FFF, 0x8000'0000'0000'0000ULL)},
    // Distance == 0: x < y, x == y (0 rem, Q=1), exact odd/even ties
    {MakeF80(0, 0x4000, 0x8000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0x9000'0000'0000'0000ULL)},
    {MakeF80(0, 0x4000, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0x9000'0000'0000'0000ULL)},
    {MakeF80(1, 0x4000, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0x9000'0000'0000'0000ULL)},
    {MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0x8000'0000'0000'0000ULL)}, // 3.0 % 2.0 (Q=1 odd tie)
    {MakeF80(0, 0x4001, 0xA000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0x8000'0000'0000'0000ULL)}, // 5.0 % 2.0 (Q=2 even tie)
    // All 8 low quotient bit patterns Q = 0..7 (exact multiples of 3.0)
    {MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=1
    {MakeF80(0, 0x4001, 0xC000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=2
    {MakeF80(0, 0x4002, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=3
    {MakeF80(0, 0x4002, 0xC000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=4
    {MakeF80(0, 0x4002, 0xF000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=5
    {MakeF80(0, 0x4003, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=6
    {MakeF80(0, 0x4003, 0xA800'0000'0000'0000ULL), MakeF80(0, 0x4000, 0xC000'0000'0000'0000ULL)}, // Q=7
    // Worst-case 32-bit digit overestimate by 2: Y = 0x80000000_FFFFFFFF, Rest = 0x80000000_FFFFFFFE
    {MakeF80(0, 0x4020, 0x8000'0000'FFFF'FFFEULL), MakeF80(0, 0x4000, 0x8000'0000'FFFF'FFFFULL)}, // Distance == 32
    {MakeF80(0, 0x401F, 0x8000'0000'FFFF'FFFEULL), MakeF80(0, 0x4000, 0x8000'0000'FFFF'FFFFULL)}, // Distance == 31
    {MakeF80(0, 0x4021, 0x8000'0000'FFFF'FFFEULL), MakeF80(0, 0x4000, 0x8000'0000'FFFF'FFFFULL)}, // Distance == 33
    {MakeF80(1, 0x403F, 0x8000'0000'FFFF'FFFEULL), MakeF80(0, 0x4000, 0x8000'0000'FFFF'FFFFULL)}, // Distance == 63
    {MakeF80(0, 0x4040, 0x8000'0000'FFFF'FFFEULL), MakeF80(1, 0x4000, 0x8000'0000'FFFF'FFFFULL)}, // Distance == 64
    {MakeF80(1, 0x40A0, 0xFEDC'BA98'7654'3211ULL), MakeF80(1, 0x4000, 0x8000'0000'FFFF'FFFFULL)}, // Distance == 160
    {MakeF80(0, 0x4200, 0xFFFF'FFFF'FFFF'FFFEULL), MakeF80(0, 0x4000, 0xFFFF'FFFF'FFFF'FFFFULL)}, // Distance == 512
  };

  uint64_t Rng = 0xD1B54A32D192ED03ULL;
  for (int i = 0; i < 80; ++i) {
    const uint16_t ExpY = static_cast<uint16_t>(0x1000 + (SplitMix64(Rng) % 0x4000));
    const int32_t Dist = static_cast<int32_t>(SplitMix64(Rng) % 130) - 5;
    const uint16_t ExpX = static_cast<uint16_t>(ExpY + Dist);
    const uint16_t SignX = static_cast<uint16_t>(SplitMix64(Rng) & 1);
    const uint16_t SignY = static_cast<uint16_t>(SplitMix64(Rng) & 1);
    const uint64_t SigX = (1ULL << 63) | SplitMix64(Rng);
    const uint64_t SigY = (1ULL << 63) | SplitMix64(Rng);
    FastPairs.push_back({MakeF80(SignX, ExpX, SigX), MakeF80(SignY, ExpY, SigY)});
  }

  for (bool Nearest : {false, true}) {
    const uint64_t Entry = Nearest ? EntryFprem1 : EntryFprem;
    const uint16_t FCW = MakeFCW(3, 0);
    for (const auto& P : FastPairs) {
      Env.ResetState(FCW);
      Env.SetGuestF80Stack({P.X, P.Y});
      auto* Frame = Env.Thread->CurrentFrame;
      // Preset C0/C1/C2/C3 to 1 so we prove the handler overwrites them accurately.
      Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 1;
      Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 1;
      Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 1;
      Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 1;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 100;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = 200; // CF=1, SF=1
      Frame->State.gregs[FEXCore::X86State::REG_R14] = 0xCAFE'0123'4567'89ABULL;
      g_SlowCounts.Reset();

      Env.Run(Entry);

      CHECK((Nearest ? g_SlowCounts.Fprem1.load() : g_SlowCounts.Fprem.load()) == 0);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R14] == 0xCAFE'0123'4567'89ABULL);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x81ULL);

      X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
      const auto Expected = Nearest ? FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FPREM1>::handle(FCW, P.X, P.Y, &RefFrame) :
                                      FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FPREM>::handle(FCW, P.X, P.Y, &RefFrame);
      CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_C0_LOC]);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_C1_LOC]);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] == 0);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_C3_LOC]);
    }
  }

  // Slow-path fallback cases: denormal remainder, div-by-zero, Inf, NaN, denormal inputs, unnormal.
  const std::array<Pair, 9> SlowPairs = {{
    // Normal inputs whose remainder underflows to denormal (Exp_x = Exp_y = 1, Rest = 1 -> NewExp = -62)
    {MakeF80(0, 0x0001, (1ULL << 63) + 1), MakeF80(0, 0x0001, 1ULL << 63)},
    // FPREM1 Dist == -1 denormal remainder (Exp_x = 1, Exp_y = 2, Sig_x = ~0, Sig_y = 1<<63 -> Rest = 1)
    {MakeF80(0, 0x0001, ~0ULL), MakeF80(0, 0x0002, 1ULL << 63)},
    // Divisor == 0 -> Invalid (NaN, C1=0, C0 & C3 preserved!)
    {MakeF80(0, 0x3FFF, 1ULL << 63), MakeF80(0, 0x0000, 0)},
    {MakeF80(0, 0x0000, 0), MakeF80(1, 0x0000, 0)},
    // Dividend == Inf -> Invalid
    {MakeF80(0, 0x7FFF, 1ULL << 63), MakeF80(0, 0x3FFF, 1ULL << 63)},
    // Divisor == Inf -> returns x with Q=0
    {MakeF80(1, 0x3FFF, 0x9000'0000'0000'0000ULL), MakeF80(0, 0x7FFF, 1ULL << 63)},
    // Denormal x / denormal y / NaN
    {MakeF80(0, 0x0000, 0x1234ULL), MakeF80(0, 0x0000, 0x100ULL)},
    {MakeF80(0, 0x3FFF, 1ULL << 63), MakeF80(0, 0x7FFF, 0xC000'0000'0000'0005ULL)},
    {MakeF80(0, 0x3FFF, 0x4000'0000'0000'0000ULL), MakeF80(0, 0x3FFF, 1ULL << 63)},
  }};

  for (bool Nearest : {false, true}) {
    const uint64_t Entry = Nearest ? EntryFprem1 : EntryFprem;
    const uint16_t FCW = MakeFCW(3, 0);
    for (size_t i = 0; i < SlowPairs.size(); ++i) {
      // SlowPairs[1] only underflows in FPREM1 (in FPREM Dist==-1 returns x unchanged on fast path).
      if (!Nearest && i == 1) {
        continue;
      }
      const auto& P = SlowPairs[i];
      Env.ResetState(FCW);
      Env.SetGuestF80Stack({P.X, P.Y});
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 1;
      Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 1;
      Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 1;
      g_SlowCounts.Reset();

      Env.Run(Entry);

      CHECK((Nearest ? g_SlowCounts.Fprem1.load() : g_SlowCounts.Fprem.load()) == 1);

      X87FastExecEnv::RefCpuStateFrame RefFrame {Env.Thread};
      RefFrame.State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 1;
      RefFrame.State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 1;
      RefFrame.State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 1;
      const auto Expected = Nearest ? FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FPREM1>::handle(FCW, P.X, P.Y, &RefFrame) :
                                      FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FPREM>::handle(FCW, P.X, P.Y, &RefFrame);
      CheckF80BitsEqual(ReadMM(Frame, 0), Expected);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_C0_LOC]);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C1_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_C1_LOC]);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_C3_LOC]);
      CHECK(Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == RefFrame.State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
    }
  }
}

TEST_CASE("X87 FILD sign-bias optimization is bit-exact across 16/32/64-bit boundaries", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(false);
  // Slot 0: fild word [rdi]; ret
  const uint64_t Entry16 = Env.EmitSlot(0, {0xDF, 0x07, 0xC3});
  // Slot 1: fild dword [rdi]; ret
  const uint64_t Entry32 = Env.EmitSlot(1, {0xDB, 0x07, 0xC3});
  // Slot 2: fild qword [rdi]; ret
  const uint64_t Entry64 = Env.EmitSlot(2, {0xDF, 0x2F, 0xC3});

  uint8_t* Mem = Env.DataMem + 256;
  const std::array<int64_t, 11> Values64 = {
    0, 1, -1, 42, -42, INT16_MIN, INT16_MAX, INT32_MIN, INT32_MAX, INT64_MIN, INT64_MAX,
  };

  for (int64_t V : Values64) {
    std::memcpy(Mem, &V, sizeof(V));
    Env.ResetState(MakeFCW(3, 0));
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mem);
    Env.Run(Entry64);
    const bool Neg = V < 0;
    const uint64_t Mag = Neg ? (0ULL - static_cast<uint64_t>(V)) : static_cast<uint64_t>(V);
    X80SoftFloat Expected = ui64_to_extF80(Mag);
    Expected.Top.Sign = Neg ? 1 : 0;
    CheckF80BitsEqual(ReadMM(Env.Thread->CurrentFrame, 0), Expected);
  }

  for (int32_t V : {0, 1, -1, 12345, -12345, INT32_MIN, INT32_MAX}) {
    std::memcpy(Mem, &V, sizeof(V));
    Env.ResetState(MakeFCW(3, 0));
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mem);
    Env.Run(Entry32);
    const X80SoftFloat Expected = i32_to_extF80(V);
    CheckF80BitsEqual(ReadMM(Env.Thread->CurrentFrame, 0), Expected);
  }

  for (int16_t V : std::array<int16_t, 5> {0, 1, -1, INT16_MIN, INT16_MAX}) {
    std::memcpy(Mem, &V, sizeof(V));
    Env.ResetState(MakeFCW(3, 0));
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mem);
    Env.Run(Entry16);
    const X80SoftFloat Expected = i32_to_extF80(V);
    CheckF80BitsEqual(ReadMM(Env.Thread->CurrentFrame, 0), Expected);
  }
}

TEST_CASE("X87F64 FXTRACT NoSign/ccmp lowering matches IEEE double semantics", "[X87F80FastHandlers]") {
  X87FastExecEnv Env(true);
  // fld qword [rdi]; fxtract; fstp qword [rsi]; fstp qword [rdx]; ret
  const uint64_t Entry = Env.EmitSlot(0, {
    0xDD, 0x07, // fld qword [rdi]
    0xD9, 0xF4, // fxtract
    0xDD, 0x1E, // fstp qword [rsi] (Sig)
    0xDD, 0x1A, // fstp qword [rdx] (Exp)
    0xC3,       // ret
  });

  uint64_t* InPtr = reinterpret_cast<uint64_t*>(Env.DataMem + 256);
  uint64_t* SigPtr = reinterpret_cast<uint64_t*>(Env.DataMem + 264);
  uint64_t* ExpPtr = reinterpret_cast<uint64_t*>(Env.DataMem + 272);

  struct Case {
    uint64_t Input;
    uint64_t ExpSig;
    uint64_t ExpExp;
  };
  const std::array<Case, 12> Cases = {{
    {0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL}, // +0.0 -> sig=+0.0, exp=-Inf
    {0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL}, // -0.0 -> sig=-0.0, exp=-Inf
    {0x3FF0'0000'0000'0000ULL, 0x3FF0'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL}, // +1.0 -> sig=+1.0, exp=+0.0
    {0xBFF0'0000'0000'0000ULL, 0xBFF0'0000'0000'0000ULL, 0x0000'0000'0000'0000ULL}, // -1.0 -> sig=-1.0, exp=+0.0
    {0x400C'0000'0000'0000ULL, 0x3FFC'0000'0000'0000ULL, 0x3FF0'0000'0000'0000ULL}, // +3.5 -> sig=+1.75, exp=+1.0
    {0xBFC0'0000'0000'0000ULL, 0xBFF0'0000'0000'0000ULL, 0xC008'0000'0000'0000ULL}, // -0.125 -> sig=-1.0, exp=-3.0
    {0x7FEF'FFFF'FFFF'FFFFULL, 0x3FFF'FFFF'FFFF'FFFFULL, 0x408F'F800'0000'0000ULL}, // +DBL_MAX -> exp=+1023.0
    {0x8010'0000'0000'0000ULL, 0xBFF0'0000'0000'0000ULL, 0xC08F'F000'0000'0000ULL}, // -DBL_MIN -> exp=-1022.0
    {0x7FF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL}, // +Inf -> sig=+Inf, exp=+Inf
    {0xFFF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL, 0x7FF0'0000'0000'0000ULL}, // -Inf -> sig=-Inf, exp=+Inf
    {0x7FF8'0000'0000'0042ULL, 0x7FF8'0000'0000'0042ULL, 0x7FF8'0000'0000'0042ULL}, // +QNaN -> sig=NaN, exp=NaN
    {0xFFF0'0000'0000'0007ULL, 0xFFF0'0000'0000'0007ULL, 0xFFF0'0000'0000'0007ULL}, // -SNaN -> sig=NaN, exp=NaN
  }};

  for (const auto& C : Cases) {
    *InPtr = C.Input;
    *SigPtr = 0xDEAD'BEEF'DEAD'BEEFULL;
    *ExpPtr = 0xDEAD'BEEF'DEAD'BEEFULL;
    Env.ResetState(MakeFCW(3, 0));
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(InPtr);
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(SigPtr);
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(ExpPtr);
    Env.Run(Entry);
    INFO("Input=0x" << std::hex << C.Input);
    CHECK(*SigPtr == C.ExpSig);
    CHECK(*ExpPtr == C.ExpExp);
  }
}
#endif

#ifdef VIXL_DISASSEMBLER
TEST_CASE("X87 FILD and X87F64 FXTRACT emit tightened ARM64 sequences", "[X87F80FastHandlers]") {
  {
    DisasmCompileEnv Env(false);
    // fild qword [rdi]; ret
    const auto Lines = Env.CompileBytes({0xDF, 0x2F, 0xC3});
    const auto ClzIdx = FindFirstContaining(Lines, "clz ");
    const auto InsIdx = FindFirstContaining(Lines, ".D[1]");
    REQUIRE(ClzIdx.has_value());
    REQUIRE(InsIdx.has_value());
    REQUIRE(*ClzIdx < *InsIdx);
    size_t CselCount = CountContaining(Lines, "csel ");
    size_t OrrBetweenClzAndIns = 0;
    for (size_t i = *ClzIdx + 1; i < *InsIdx; ++i) {
      if (Lines[i].find("orr ") != fextl::string::npos) {
        ++OrrBetweenClzAndIns;
      }
    }
    CHECK(CselCount == 2);
    CHECK(OrrBetweenClzAndIns == 0);
  }

  {
    DisasmCompileEnv Env(true);
    // fld qword [rdi]; fxtract; fstp qword [rsi]; fstp qword [rdx]; ret
    const auto Lines = Env.CompileBytes({0xDD, 0x07, 0xD9, 0xF4, 0xDD, 0x1E, 0xDD, 0x1A, 0xC3});
    size_t BslFamilyCount = 0;
    size_t SimdScvtfCount = 0;
    size_t GprScvtfCount = 0;
    size_t GprExtractCount = 0;
    size_t MrsMsrCount = 0;
    for (const auto& Line : Lines) {
      if (Line.find("bsl ") != fextl::string::npos || Line.find("bit ") != fextl::string::npos || Line.find("bif ") != fextl::string::npos) {
        ++BslFamilyCount;
      }
      if (Line.find("scvtf d") != fextl::string::npos) {
        if (Line.find(", x") != fextl::string::npos) {
          ++GprScvtfCount;
        } else {
          ++SimdScvtfCount;
        }
      }
      if (Line.find(".d[0]") != fextl::string::npos || Line.find(".D[0]") != fextl::string::npos) {
        ++GprExtractCount;
      }
      if (Line.find("mrs ") != fextl::string::npos || Line.find("msr ") != fextl::string::npos) {
        ++MrsMsrCount;
      }
    }
    CHECK(MrsMsrCount == 0);
    CHECK(GprExtractCount == 0);
    CHECK(GprScvtfCount == 0);
    CHECK(SimdScvtfCount == 1);
    CHECK(BslFamilyCount == 4);
  }
}
#endif
