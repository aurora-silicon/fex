// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/BlockLayout.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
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
#include <sys/mman.h>

namespace {
using namespace FEXCore::IR;
using FEXCore::CPU::AnalyzeLazyAFP;
using FEXCore::CPU::AnalyzeMultiblockSuspend;
using FEXCore::CPU::BlockLayoutState;
using FEXCore::CPU::ComputeBlockLayoutOrder;
using FEXCore::CPU::LazyAFPAnalysis;
using FEXCore::CPU::MultiblockSuspendAnalysis;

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

struct JitOptEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  bool RealHostSupportsAFP {};
  DisasmCapture Capture;

  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 4;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  JitOptEnv(bool EnableAFP, bool EnableLazyAFP, bool GenerateCodeCache = false, uint32_t HotCount = 0) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_ENABLECODECACHEVALIDATION, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, fextl::fmt::format("{}", HotCount));
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    RealHostSupportsAFP = HostFeatures.SupportsAFP;
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = EnableAFP;
    HostFeatures.SupportsRPRES = EnableAFP;
    HostFeatures.ProcessFeatures.LazyAFP = EnableLazyAFP;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    if (GenerateCodeCache) {
      CTX->GetCodeCache().InitiateCacheGeneration();
    }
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
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~JitOptEnv() {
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

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }

  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(Mem + TotalMemSize - 64);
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

  void InvalidateCode() {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  fextl::vector<fextl::string> CompileDisasm(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCode();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    Capture.Compile(*CTX, Thread, CodeRIP());
    return Capture.Lines;
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes, bool Recompile = true) {
    REQUIRE(Bytes.size() <= PageSize);
    if (Recompile) {
      InvalidateCode();
      std::memset(Mem, 0xCC, PageSize);
      std::memcpy(Mem, Bytes.data(), Bytes.size());
    }
    auto* Frame = Thread->CurrentFrame;
    const uint64_t RSP = StackTop();
    *reinterpret_cast<uint64_t*>(RSP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = RSP;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
std::string AFPActiveOffsetToken() {
  const auto Str = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
  return std::string(Str.data(), Str.size());
}
#endif

struct SuspendBlockSpec {
  bool EntryPoint {};
  uint64_t GuestEntryOffset {};
};

fextl::vector<Ref> CreateTestBlocks(IREmitter& Emit, uint64_t Entry, const fextl::vector<SuspendBlockSpec>& Specs) {
  Emit.ReownOrClaimBuffer();
  auto Header = Emit._IRHeader(Emit.Invalid(), Entry, 0, static_cast<uint32_t>(Specs.size()) * 2, 0, 0);
  fextl::vector<Ref> Blocks;
  Blocks.reserve(Specs.size());
  Ref Prev {};
  for (uint32_t i = 0; i < Specs.size(); ++i) {
    auto B = Emit.CreateCodeNode(Specs[i].EntryPoint, Specs[i].GuestEntryOffset);
    B.first->ID = i;
    if (Prev) {
      Emit.LinkCodeBlocks(Prev, B);
    }
    Prev = B;
    Blocks.push_back(B);
  }
  if (!Blocks.empty()) {
    Header.first->Blocks = Emit.WrapNode(Blocks[0]);
  }
  return Blocks;
}

void EmitTestCondJump(IREmitter& Emit, Ref TrueBlock, Ref FalseBlock) {
  auto Cond = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  auto Zero = Emit._InlineConstant(0);
  Emit._CondJump(Cond, Zero, TrueBlock, FalseBlock, CondClass::NEQ, OpSize::i64Bit);
}

void EmitTestIndirectReturn(IREmitter& Emit) {
  auto RetTarget = Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
  Emit._ExitFunction(OpSize::i64Bit, RetTarget, BranchHint::Return, Emit.Invalid(), Emit.Invalid());
}

void EmitTestCall(IREmitter& Emit, uint64_t CallTargetAddr, uint64_t RetOffset, Ref CallReturnBlock) {
  auto Target = Emit._InlineConstant(CallTargetAddr);
  auto RetAddr = Emit._InlineEntrypointOffset(OpSize::i64Bit, RetOffset);
  Emit._ExitFunction(OpSize::i64Bit, Target, BranchHint::Call, RetAddr, CallReturnBlock);
}
} // namespace

TEST_CASE("LazyAFPAnalysis - exitless pure-integer cycle does not hoist AFP onto integer path") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);

  // B0 -> CondJump(Taken=B1_fp, Fallthrough=B2_int_spin)
  // B1_fp: VFAdd; ExitFunction
  // B2_int_spin: pure integer spin loop (B2 -> B2) with zero FP ops.
  {
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitTestCondJump(Emit, Blocks[1], Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    Emit._Jump(Blocks[2]);

    auto IR = Emit.ViewIR();
    LazyAFPAnalysis Out;
    AnalyzeLazyAFP(IR, [](uint32_t) { return true; }, Out);
    CHECK(Out.EnsuredAtEntry == fextl::vector<uint8_t> {0, 0, 0});
    Emit.DelayedDisownBuffer();
  }

  // Contrast: integer spin loop whose exit unconditionally reaches FP DOES still hoist AFP before the loop.
  // B0 -> B1 (CondJump: B1 or B2_fp) -> B2_fp (VFAdd; ExitFunction)
  {
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[1], Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    auto IR = Emit.ViewIR();
    LazyAFPAnalysis Out;
    AnalyzeLazyAFP(IR, [](uint32_t) { return true; }, Out);
    CHECK(Out.EnsuredAtEntry == fextl::vector<uint8_t> {0, 1, 1});
    Emit.DelayedDisownBuffer();
  }

  // Packed LazyAFPEffect with First==Disables, Last==Needs (AnyFirstNeeds == false) still propagates EnabledAtExit.
  {
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._ProcessorID();
    Ref V0 = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V0, V0);
    Emit._Jump(Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[1], Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());

    Emit.GetOpHeader(Emit.WrapNode(Blocks[0]))->CW<IROp_CodeBlock>()->LazyAFPEffect = LazyAFPAnalysis::PackBlockEffect(
      static_cast<uint8_t>(LazyAFPAnalysis::Effect::Disables), static_cast<uint8_t>(LazyAFPAnalysis::Effect::Needs));
    Emit.GetOpHeader(Emit.WrapNode(Blocks[1]))->CW<IROp_CodeBlock>()->LazyAFPEffect = LazyAFPAnalysis::PackBlockEffect(
      static_cast<uint8_t>(LazyAFPAnalysis::Effect::None), static_cast<uint8_t>(LazyAFPAnalysis::Effect::None));
    Emit.GetOpHeader(Emit.WrapNode(Blocks[2]))->CW<IROp_CodeBlock>()->LazyAFPEffect = LazyAFPAnalysis::PackBlockEffect(
      static_cast<uint8_t>(LazyAFPAnalysis::Effect::Disables), static_cast<uint8_t>(LazyAFPAnalysis::Effect::Disables));

    auto IR = Emit.ViewIR();
    LazyAFPAnalysis Out;
    AnalyzeLazyAFP(IR, [](uint32_t) { return true; }, Out);
    CHECK(Out.EnsuredAtEntry == fextl::vector<uint8_t> {0, 1, 1});
    Emit.DelayedDisownBuffer();
  }
}

TEST_CASE("LazyAFP + BlockLayout - integer SIMD loop emits zero FPCR, sibling FP loop hoists guard and preserves AFP semantics") {
  JitOptEnv Env(/*EnableAFP=*/true, /*EnableLazyAFP=*/true);

  SECTION("Integer-SIMD-only loop emits zero msr fpcr / AFPActive guards and computes exact lanes") {
    // loop:
    //   paddd xmm0, xmm1   (66 0F FE C1)
    //   pxor  xmm0, xmm2   (66 0F EF C2)
    //   pshufd xmm0, xmm0, 0x39 (66 0F 70 C0 39)
    //   dec ecx            (FF C9)
    //   jnz loop           (75 EF: -17 bytes back to 0x00)
    //   ret                (C3)
    const fextl::vector<uint8_t> IntSimdLoop {
      0x66, 0x0F, 0xFE, 0xC1,       // 0x00: paddd xmm0, xmm1
      0x66, 0x0F, 0xEF, 0xC2,       // 0x04: pxor xmm0, xmm2
      0x66, 0x0F, 0x70, 0xC0, 0x39, // 0x08: pshufd xmm0, xmm0, 0x39
      0xFF, 0xC9,                   // 0x0D: dec ecx
      0x75, 0xEF,                   // 0x0F: jnz -17 -> 0x00
      0xC3,                         // 0x11: ret
    };

    const auto Lines = Env.CompileDisasm(IntSimdLoop);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    CHECK(CountContaining(Lines, AFPActiveOffsetToken()) == 0);
    CHECK(CountContaining(Lines, "fpcr") == 0);
#else
    (void)Lines;
#endif

    auto* Frame = Env.Thread->CurrentFrame;
    Frame->AFPActive = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 8;
    const std::array<uint32_t, 4> Init0 {1, 2, 3, 4};
    const std::array<uint32_t, 4> Inc1 {10, 20, 30, 40};
    const std::array<uint32_t, 4> Mask2 {0x5A5A5A5AU, 0xA5A5A5A5U, 0x12345678U, 0x87654321U};
    Env.SetXMMU32(0, Init0);
    Env.SetXMMU32(1, Inc1);
    Env.SetXMMU32(2, Mask2);
    Env.RunGuest(IntSimdLoop, /*Recompile=*/false);

    std::array<uint32_t, 4> Expected = Init0;
    for (int iter = 0; iter < 8; ++iter) {
      for (size_t i = 0; i < 4; ++i) {
        Expected[i] = (Expected[i] + Inc1[i]) ^ Mask2[i];
      }
      // pshufd 0x39 = [1, 2, 3, 0]
      Expected = {Expected[1], Expected[2], Expected[3], Expected[0]};
    }
    CHECK(Env.GetXMMU32(0) == Expected);
    CHECK(Frame->AFPActive == 0);
  }

  SECTION("Sibling FP loop (Taken) vs integer SIMD loop (Fallthrough) hoists AFPActive out of FP loop and preserves NEP/NaN") {
    // B0:
    //   test edi, edi        (85 FF)           [0x00..0x01]
    //   jnz fp_loop          (75 09 -> 0x0D)   [0x02..0x03]
    // int_loop (FalseBlock / natural fallthrough):
    //   paddd xmm0, xmm1     (66 0F FE C1)     [0x04..0x07]
    //   dec ecx              (FF C9)           [0x08..0x09]
    //   jnz int_loop         (75 F8 -> 0x04)   [0x0A..0x0B]
    //   ret                  (C3)              [0x0C]
    // fp_loop (TrueBlock / taken):
    //   addss xmm0, xmm1     (F3 0F 58 C1)     [0x0D..0x10]
    //   dec ecx              (FF C9)           [0x11..0x12]
    //   jnz fp_loop          (75 F8 -> 0x0D)   [0x13..0x14]
    //   ret                  (C3)              [0x15]
    const fextl::vector<uint8_t> SiblingLoops {
      0x85, 0xFF,             // 0x00: test edi, edi
      0x75, 0x09,             // 0x02: jnz +9 -> 0x0D (fp_loop)
      0x66, 0x0F, 0xFE, 0xC1, // 0x04: paddd xmm0, xmm1
      0xFF, 0xC9,             // 0x08: dec ecx
      0x75, 0xF8,             // 0x0A: jnz -8 -> 0x04
      0xC3,                   // 0x0C: ret
      0xF3, 0x0F, 0x58, 0xC1, // 0x0D: addss xmm0, xmm1
      0xFF, 0xC9,             // 0x11: dec ecx
      0x75, 0xF8,             // 0x13: jnz -8 -> 0x0D
      0xC3,                   // 0x15: ret
    };

    const auto Lines = Env.CompileDisasm(SiblingLoops);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    const auto LoadGuard = std::string("ldrb w0, ") + AFPActiveOffsetToken();
    REQUIRE(CountContaining(Lines, LoadGuard) == 1);
    REQUIRE(CountContaining(Lines, "msr fpcr, x0") == 1);

    const auto LoadIdx = FindFirstContaining(Lines, LoadGuard);
    const auto FaddIdx = FindFirstContaining(Lines, "fadd s");
    const auto MsrIdx = FindFirstContaining(Lines, "msr fpcr, x0");
    REQUIRE((LoadIdx && FaddIdx && MsrIdx));
    CHECK(*LoadIdx < *FaddIdx);

    // Find fp_loop's backedge branch right after fadd and verify it targets the cold stub resume
    // (AFTER the hoisted AFPActive guard, so the loop body executes zero AFPActive checks per iter).
    std::optional<size_t> FpLatchIdx;
    for (size_t i = *FaddIdx + 1; i < Lines.size(); ++i) {
      if (Lines[i].find("b.ne ") != fextl::string::npos || Lines[i].find("cbnz ") != fextl::string::npos) {
        FpLatchIdx = i;
        break;
      }
    }
    REQUIRE((FpLatchIdx && *MsrIdx + 1 < Lines.size()));
    const auto ExtractTarget = [&](size_t Idx) {
      const auto Pos = Lines[Idx].find("(addr ");
      REQUIRE(Pos != fextl::string::npos);
      return std::string(Lines[Idx].substr(Pos).c_str());
    };
    CHECK(ExtractTarget(*FpLatchIdx) == ExtractTarget(*MsrIdx + 1));
#else
    (void)Lines;
#endif

    // Path 1: edi == 0 -> integer SIMD loop. Must NOT set AFPActive and must compute exact lanes.
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 5;
      Env.SetXMMU32(0, {10, 20, 30, 40});
      Env.SetXMMU32(1, {1, 2, 3, 4});
      Env.RunGuest(SiblingLoops, /*Recompile=*/false);
      CHECK(Env.GetXMMU32(0) == std::array<uint32_t, 4> {15, 30, 45, 60});
      CHECK(Frame->AFPActive == 0);
    }

    // Path 2: edi == 1 -> FP scalar loop. Must activate AFP and compute 1.5 + 6 * 2.25 = 15.0.
    // On native FEAT_AFP hardware, FPCR.NEP=1 also preserves upper 96 bits (VIXL simulator does not model FPCR.NEP).
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 6;
      Env.SetXMMU32(0, {std::bit_cast<uint32_t>(1.5f), 0x11223344U, 0x55667788U, 0x99AABBCCU});
      Env.SetXMMU32(1, {std::bit_cast<uint32_t>(2.25f), 0xDEADBEEFU, 0xCAFEBABEU, 0x01020304U});
      Env.RunGuest(SiblingLoops, /*Recompile=*/false);
      const auto Out = Env.GetXMMU32(0);
      CHECK(std::bit_cast<float>(Out[0]) == 15.0f);
#if !defined(VIXL_SIMULATOR)
      if (Env.RealHostSupportsAFP) {
        CHECK(Out[1] == 0x11223344U);
        CHECK(Out[2] == 0x55667788U);
        CHECK(Out[3] == 0x99AABBCCU);
      }
      // On native ARM64, SwitchesAFP() is true so ThreadStopHandlerAddressSpillSRA's SpillStaticRegs
      // clears FPCR.NEP|AH|FIZ and resets AFPActive = 0 before returning to C++ (both with and without
      // hardware FEAT_AFP; on FEAT_AFP silicon, Out[1..3] above prove FPCR.NEP=1 was active in fp_loop).
      CHECK(Frame->AFPActive == 0);
#else
      // Under VIXL simulator (IsInstCountCI == false), SwitchesAFP() is false so SpillStaticRegs
      // leaves AFPActive intact on exit, letting us observe that the hoisted LazyAFP stub ran.
      CHECK(Frame->AFPActive != 0);
#endif
    }

    // Path 3: NaN preservation on scalar addss.
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 2;
      const uint32_t QNaNBits = 0x7FC12345U;
      Env.SetXMMU32(0, {QNaNBits, 0xAAAA5555U, 0x13572468U, 0xFEDCBA98U});
      Env.SetXMMU32(1, {std::bit_cast<uint32_t>(1.0f), 0, 0, 0});
      Env.RunGuest(SiblingLoops, /*Recompile=*/false);
      const auto Out = Env.GetXMMU32(0);
      CHECK(std::isnan(std::bit_cast<float>(Out[0])));
#if !defined(VIXL_SIMULATOR)
      if (Env.RealHostSupportsAFP) {
        CHECK(Out[1] == 0xAAAA5555U);
        CHECK(Out[2] == 0x13572468U);
        CHECK(Out[3] == 0xFEDCBA98U);
      }
      CHECK(Frame->AFPActive == 0);
#else
      CHECK(Frame->AFPActive != 0);
#endif
    }
  }

  SECTION("Preheader-guarded sibling FP loop preserves guest fallthrough while still hoisting AFPActive out of FP loop") {
    // Models sibling_fp_or_int_dispatch: both arms have LoopDepth == 0 preheaders before their
    // inner loops. The FP preheader already enables AFP once outside fp_loop, so BlockLayout must
    // preserve the guest fallthrough (int_preheader) rather than gratuitously inverting B0.
    //
    // B0:
    //   test edi, edi        (85 FF)           [0x00..0x01]
    //   jnz fp_preheader     (75 11 -> 0x15)   [0x02..0x03]
    // int_preheader (LoopDepth == 0, FalseBlock / natural fallthrough):
    //   pxor xmm0, xmm0      (66 0F EF C0)     [0x04..0x07]
    //   mov eax, ecx         (89 C8)           [0x08..0x09]
    // int_loop:
    //   paddd xmm0, xmm1     (66 0F FE C1)     [0x0A..0x0D]
    //   sub eax, 1           (83 E8 01)        [0x0E..0x10]
    //   jnz int_loop         (75 F7 -> 0x0A)   [0x11..0x12]
    //   ret                  (C3)              [0x13]
    //   nop                  (90)              [0x14]
    // fp_preheader (LoopDepth == 0, TrueBlock / taken, First == Needs):
    //   cvtsi2ss xmm0, edx   (F3 0F 2A C2)     [0x15..0x18]
    //   mov eax, ecx         (89 C8)           [0x19..0x1A]
    // fp_loop:
    //   addss xmm0, xmm1     (F3 0F 58 C1)     [0x1B..0x1E]
    //   sub eax, 1           (83 E8 01)        [0x1F..0x21]
    //   jnz fp_loop          (75 F7 -> 0x1B)   [0x22..0x23]
    //   ret                  (C3)              [0x24]
    const fextl::vector<uint8_t> PreheaderSiblingLoops {
      0x85, 0xFF,             // 0x00: test edi, edi
      0x75, 0x11,             // 0x02: jnz +17 -> 0x15 (fp_preheader)
      0x66, 0x0F, 0xEF, 0xC0, // 0x04: pxor xmm0, xmm0
      0x89, 0xC8,             // 0x08: mov eax, ecx
      0x66, 0x0F, 0xFE, 0xC1, // 0x0A: paddd xmm0, xmm1
      0x83, 0xE8, 0x01,       // 0x0E: sub eax, 1
      0x75, 0xF7,             // 0x11: jnz -9 -> 0x0A
      0xC3,                   // 0x13: ret
      0x90,                   // 0x14: nop
      0xF3, 0x0F, 0x2A, 0xC2, // 0x15: cvtsi2ss xmm0, edx
      0x89, 0xC8,             // 0x19: mov eax, ecx
      0xF3, 0x0F, 0x58, 0xC1, // 0x1B: addss xmm0, xmm1
      0x83, 0xE8, 0x01,       // 0x1F: sub eax, 1
      0x75, 0xF7,             // 0x22: jnz -9 -> 0x1B
      0xC3,                   // 0x24: ret
    };

    const auto Lines = Env.CompileDisasm(PreheaderSiblingLoops);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    REQUIRE(!Lines.empty());
    // Entry CondJump must NOT invert (keeps cbnz to fp_preheader, int_preheader as fallthrough).
    CHECK(Lines[0].find("cbnz ") != fextl::string::npos);

    // LazyAFP guard still executes once in fp_preheader before cvtsi2ss, outside fp_loop.
    const auto LoadGuard = std::string("ldrb w0, ") + AFPActiveOffsetToken();
    REQUIRE(CountContaining(Lines, LoadGuard) == 1);
    REQUIRE(CountContaining(Lines, "msr fpcr, x0") == 1);
    const auto LoadIdx = FindFirstContaining(Lines, LoadGuard);
    const auto IntAddIdx = FindFirstContaining(Lines, "add v");
    const auto ScvtfIdx = FindFirstContaining(Lines, "scvtf s");
    const auto FaddIdx = FindFirstContaining(Lines, "fadd s");
    REQUIRE((LoadIdx && IntAddIdx && ScvtfIdx && FaddIdx));
    CHECK(*IntAddIdx < *LoadIdx);
    CHECK(*LoadIdx < *ScvtfIdx);
    CHECK(*ScvtfIdx < *FaddIdx);
#else
    (void)Lines;
#endif

    // Path 1: edi == 0 -> integer SIMD loop keeps AFPActive == 0.
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 6;
      Env.SetXMMU32(1, {2, 3, 4, 5});
      Env.RunGuest(PreheaderSiblingLoops, /*Recompile=*/false);
      CHECK(Env.GetXMMU32(0) == std::array<uint32_t, 4> {12, 18, 24, 30});
      CHECK(Frame->AFPActive == 0);
    }

    // Path 2: edi == 1 -> FP path computes float(edx=4) + 6 * 1.5f = 13.0f.
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 6;
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = 4;
      Env.SetXMMU32(1, {std::bit_cast<uint32_t>(1.5f), 0, 0, 0});
      Env.RunGuest(PreheaderSiblingLoops, /*Recompile=*/false);
      CHECK(std::bit_cast<float>(Env.GetXMMU32(0)[0]) == 13.0f);
    }
  }

  SECTION("Direct sibling FP loop does not invert entry CondJump when LazyAFP is disabled") {
    JitOptEnv NoLazyEnv(/*EnableAFP=*/true, /*EnableLazyAFP=*/false);
    const fextl::vector<uint8_t> SiblingLoops {
      0x85, 0xFF,             // 0x00: test edi, edi
      0x75, 0x09,             // 0x02: jnz +9 -> 0x0D (fp_loop)
      0x66, 0x0F, 0xFE, 0xC1, // 0x04: paddd xmm0, xmm1
      0xFF, 0xC9,             // 0x08: dec ecx
      0x75, 0xF8,             // 0x0A: jnz -8 -> 0x04
      0xC3,                   // 0x0C: ret
      0xF3, 0x0F, 0x58, 0xC1, // 0x0D: addss xmm0, xmm1
      0xFF, 0xC9,             // 0x11: dec ecx
      0x75, 0xF8,             // 0x13: jnz -8 -> 0x0D
      0xC3,                   // 0x15: ret
    };

    const auto Lines = NoLazyEnv.CompileDisasm(SiblingLoops);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    const auto IntAddIdx = FindFirstContaining(Lines, "add v");
    const auto FaddIdx = FindFirstContaining(Lines, "fadd s");
    REQUIRE((IntAddIdx && FaddIdx));
    // Guest fallthrough (int_loop) stays placed before fp_loop when LazyAFP is disabled.
    CHECK(*IntAddIdx < *FaddIdx);
    CHECK(CountContaining(Lines, AFPActiveOffsetToken()) == 0);
#else
    (void)Lines;
#endif
  }
}

TEST_CASE("LazyAFP - x87 widening before addss preserves the loop's AFP state") {
  JitOptEnv Env(/*EnableAFP=*/true, /*EnableLazyAFP=*/true);

  struct WideningCase {
    const char* Name;
    uint8_t Opcode;
    uint64_t InputBits;
  };
  const std::array<WideningCase, 2> Cases {{
    {"fld dword", 0xD9, std::bit_cast<uint32_t>(3.0f)},
    {"fld qword", 0xDD, std::bit_cast<uint64_t>(3.0)},
  }};

  for (const auto& Case : Cases) {
    CAPTURE(Case.Name);
    const fextl::vector<uint8_t> Code {
      0x85,        0xD2, 0x74, 0x0C,       // test edx, edx; jz done
      Case.Opcode, 0x06,                   // loop: fld dword/qword [rsi]
      0xDB,        0x3F,                   // fstp tbyte [rdi]
      0xF3,        0x0F, 0x58, 0xC1,       // addss xmm0, xmm1
      0xFF,        0xC9, 0x75, 0xF4, 0xC3, // dec ecx; jnz loop; done: ret
    };
    const auto Lines = Env.CompileDisasm(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    const auto Guard = std::string("ldrb w0, ") + AFPActiveOffsetToken();
    REQUIRE(CountContaining(Lines, Guard) == 1);
    const auto GuardIdx = FindFirstContaining(Lines, Guard);
    const auto ConvertIdx = FindFirstContaining(Lines, "blr x0");
    REQUIRE((GuardIdx && ConvertIdx));
    CHECK(*GuardIdx < *ConvertIdx);
#else
    (void)Lines;
#endif
    auto* Frame = Env.Thread->CurrentFrame;
    auto* Src = Env.Mem + Env.PageSize;
    auto* Dst = Src + 16;
    std::memcpy(Src, &Case.InputBits, sizeof(Case.InputBits));
    std::memset(Dst, 0, 10);
    Frame->AFPActive = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 5;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uintptr_t>(Src);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uintptr_t>(Dst);
    Env.SetXMMU32(0, {0U, 0x11223344U, 0x55667788U, 0x99AABBCCU});
    Env.SetXMMU32(1, {std::bit_cast<uint32_t>(1.0f), 0xDEADBEEFU, 0xCAFEBABEU, 0x01020304U});
    Env.RunGuest(Code, /*Recompile=*/false);
    const auto Out = Env.GetXMMU32(0);
    CHECK(Out[0] == std::bit_cast<uint32_t>(5.0f));
#if !defined(VIXL_SIMULATOR)
    if (Env.RealHostSupportsAFP) {
      CHECK(Out[1] == 0x11223344U);
      CHECK(Out[2] == 0x55667788U);
      CHECK(Out[3] == 0x99AABBCCU);
    }
#else
    CHECK(Frame->AFPActive != 0);
#endif
    constexpr std::array<uint8_t, 10> Three {0, 0, 0, 0, 0, 0, 0, 0xC0, 0, 0x40};
    CHECK(std::memcmp(Dst, Three.data(), Three.size()) == 0);
  }

  SECTION("x87 narrowing still disables AFP and keeps the guard inside the loop") {
    const fextl::vector<uint8_t> Code {
      0x85, 0xD2, 0x74, 0x0C,       // test edx, edx; jz done
      0xDB, 0x2E,                   // loop: fld tbyte [rsi]
      0xD9, 0x1F,                   // fstp dword [rdi]
      0xF3, 0x0F, 0x58, 0xC1,       // addss xmm0, xmm1
      0xFF, 0xC9, 0x75, 0xF4, 0xC3, // dec ecx; jnz loop; done: ret
    };
    const auto Lines = Env.CompileDisasm(Code);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    const auto Guard = std::string("ldrb w0, ") + AFPActiveOffsetToken();
    const auto GuardIdx = FindFirstContaining(Lines, Guard);
    const auto ConvertIdx = FindFirstContaining(Lines, "blr x0");
    REQUIRE((GuardIdx && ConvertIdx));
    CHECK(*ConvertIdx < *GuardIdx);
#else
    (void)Lines;
#endif
    auto* Frame = Env.Thread->CurrentFrame;
    auto* Src = Env.Mem + Env.PageSize;
    auto* Dst = Src + 16;
    constexpr std::array<uint8_t, 10> Three {0, 0, 0, 0, 0, 0, 0, 0xC0, 0, 0x40};
    std::memcpy(Src, Three.data(), Three.size());
    std::memset(Dst, 0, 4);
    Frame->AFPActive = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 5;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 1;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uintptr_t>(Src);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uintptr_t>(Dst);
    Env.SetXMMU32(0, {});
    Env.SetXMMU32(1, {std::bit_cast<uint32_t>(1.0f), 0, 0, 0});
    Env.RunGuest(Code, /*Recompile=*/false);
    CHECK(Env.GetXMMU32(0)[0] == std::bit_cast<uint32_t>(5.0f));
    float OutFloat {};
    std::memcpy(&OutFloat, Dst, sizeof(OutFloat));
    CHECK(OutFloat == 3.0f);
  }
}

TEST_CASE("BlockLayout - innermost loop contiguity, tiny SwitchJump fallthrough, and cold-chain fallthrough") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  BlockLayoutState State;

  SECTION("Two sibling loops do not interleave when RawOrder(L2_hdr) < RawOrder(L1_b)") {
    // B0 -> CondJump(L2_hdr=2, L1_hdr=1)
    // L1 (blocks 1, 3, 4, 5): internal diamond {3, 4} -> 5 -> backedge to 1 / exit 7
    // L2 (blocks 2, 6): loop 2 -> 6 -> backedge to 2 / exit 7
    // Notice RawOrder(L2_hdr=2) < RawOrder(L1_b=4) (typical BFS decode order).
    auto Blocks = CreateTestBlocks(
      Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}, {false, 0x60}, {false, 0x70}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitTestCondJump(Emit, Blocks[2], Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[4], Blocks[3]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._Jump(Blocks[6]);
    Emit.SetCurrentCodeBlock(Blocks[3]);
    Emit._Jump(Blocks[5]);
    Emit.SetCurrentCodeBlock(Blocks[4]);
    Emit._Jump(Blocks[5]);
    Emit.SetCurrentCodeBlock(Blocks[5]);
    EmitTestCondJump(Emit, Blocks[1], Blocks[7]);
    Emit.SetCurrentCodeBlock(Blocks[6]);
    EmitTestCondJump(Emit, Blocks[2], Blocks[7]);
    Emit.SetCurrentCodeBlock(Blocks[7]);
    EmitTestIndirectReturn(Emit);

    auto IR = Emit.ViewIR();
    ComputeBlockLayoutOrder(IR, State);
    REQUIRE(State.OrderedBlocks.size() == 8);
    CHECK(State.LayoutPos[0] == 0);

    // All 4 blocks of L1 {1, 3, 4, 5} must occupy a contiguous span of 4 positions.
    const uint32_t L1Min = std::min({State.LayoutPos[1], State.LayoutPos[3], State.LayoutPos[4], State.LayoutPos[5]});
    const uint32_t L1Max = std::max({State.LayoutPos[1], State.LayoutPos[3], State.LayoutPos[4], State.LayoutPos[5]});
    CHECK(L1Max - L1Min == 3);

    // Both blocks of L2 {2, 6} must occupy a contiguous span of 2 positions.
    const uint32_t L2Min = std::min(State.LayoutPos[2], State.LayoutPos[6]);
    const uint32_t L2Max = std::max(State.LayoutPos[2], State.LayoutPos[6]);
    CHECK(L2Max - L2Min == 1);

    // Exit block 7 is placed at the tail.
    CHECK(State.LayoutPos[7] == 7);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Two sibling inner loops inside one outer loop remain individually contiguous") {
    // B0 -> OuterHdr(1)
    // OuterHdr(1) -> CondJump(Inner2_hdr=3, Inner1_hdr=2)
    // Inner1: 2 -> CondJump(5, 4); 4 -> 6; 5 -> 6; 6 -> CondJump(2, 8)
    // Inner2: 3 -> 7; 7 -> CondJump(3, 8)
    // OuterLatch(8) -> CondJump(1, 9)
    // Exit(9): RET
    auto Blocks = CreateTestBlocks(
      Emit, 0x10000,
      {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}, {false, 0x60}, {false, 0x70}, {false, 0x80}, {false, 0x90}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[3], Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    EmitTestCondJump(Emit, Blocks[5], Blocks[4]);
    Emit.SetCurrentCodeBlock(Blocks[3]);
    Emit._Jump(Blocks[7]);
    Emit.SetCurrentCodeBlock(Blocks[4]);
    Emit._Jump(Blocks[6]);
    Emit.SetCurrentCodeBlock(Blocks[5]);
    Emit._Jump(Blocks[6]);
    Emit.SetCurrentCodeBlock(Blocks[6]);
    EmitTestCondJump(Emit, Blocks[2], Blocks[8]);
    Emit.SetCurrentCodeBlock(Blocks[7]);
    EmitTestCondJump(Emit, Blocks[3], Blocks[8]);
    Emit.SetCurrentCodeBlock(Blocks[8]);
    EmitTestCondJump(Emit, Blocks[1], Blocks[9]);
    Emit.SetCurrentCodeBlock(Blocks[9]);
    EmitTestIndirectReturn(Emit);

    auto IR = Emit.ViewIR();
    ComputeBlockLayoutOrder(IR, State);
    REQUIRE(State.OrderedBlocks.size() == 10);

    // Inner1 {2, 4, 5, 6} must stay contiguous (not split by Inner2 {3, 7})!
    const uint32_t I1Min = std::min({State.LayoutPos[2], State.LayoutPos[4], State.LayoutPos[5], State.LayoutPos[6]});
    const uint32_t I1Max = std::max({State.LayoutPos[2], State.LayoutPos[4], State.LayoutPos[5], State.LayoutPos[6]});
    CHECK(I1Max - I1Min == 3);

    const uint32_t I2Min = std::min(State.LayoutPos[3], State.LayoutPos[7]);
    const uint32_t I2Max = std::max(State.LayoutPos[3], State.LayoutPos[7]);
    CHECK(I2Max - I2Min == 1);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Tiny SwitchJump with hot Fallback places Fallback next; exit Fallback keeps Case0 next") {
    // Subcase A: B1..B4 are all hot continuing blocks merging into B5.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Ref Idx = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      const std::array<OrderedNodeWrapper, 3> Targets {Emit.WrapNode(Blocks[1]), Emit.WrapNode(Blocks[2]), Emit.WrapNode(Blocks[3])};
      const uint32_t TableOff = Emit.AllocateSwitchJumpTable(Targets);
      Emit._SwitchJump(OpSize::i32Bit, Idx, Blocks[4], TableOff, 3);
      for (uint32_t i = 1; i <= 4; ++i) {
        Emit.SetCurrentCodeBlock(Blocks[i]);
        (void)Emit._Add(OpSize::i64Bit, Emit._Constant(i), Emit._Constant(1));
        Emit._Jump(Blocks[5]);
      }
      Emit.SetCurrentCodeBlock(Blocks[5]);
      EmitTestIndirectReturn(Emit);

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State);
      REQUIRE(State.OrderedBlocks.size() == 6);
      CHECK(State.GetNextBlockID(0) == 4);
      Emit.DelayedDisownBuffer();
    }

    // Subcase B: Terminal exit Fallback stays out-of-line behind Case0 for I-cache locality.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Ref Idx = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      const std::array<OrderedNodeWrapper, 3> Targets {Emit.WrapNode(Blocks[1]), Emit.WrapNode(Blocks[2]), Emit.WrapNode(Blocks[3])};
      const uint32_t TableOff = Emit.AllocateSwitchJumpTable(Targets);
      Emit._SwitchJump(OpSize::i32Bit, Idx, Blocks[4], TableOff, 3);
      for (uint32_t i = 1; i <= 4; ++i) {
        Emit.SetCurrentCodeBlock(Blocks[i]);
        EmitTestIndirectReturn(Emit);
      }

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State);
      REQUIRE(State.OrderedBlocks.size() == 5);
      CHECK(State.GetNextBlockID(0) == 1);
      Emit.DelayedDisownBuffer();
    }
  }

  SECTION("Direct-plan SwitchJump with guest default (2-way [A,A,B,B] & sparse [D,A,B,B,D,D]) places default next") {
    // 2-way 4-case [B1, B1, B2, B2] with Fallback=B3 -> BranchOps falls through to B2.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Ref Idx = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      const std::array<OrderedNodeWrapper, 4> Targets {
        Emit.WrapNode(Blocks[1]),
        Emit.WrapNode(Blocks[1]),
        Emit.WrapNode(Blocks[2]),
        Emit.WrapNode(Blocks[2]),
      };
      const uint32_t TableOff = Emit.AllocateSwitchJumpTable(Targets);
      Emit._SwitchJump(OpSize::i32Bit, Idx, Blocks[3], TableOff, 4);
      for (uint32_t i = 1; i <= 3; ++i) {
        Emit.SetCurrentCodeBlock(Blocks[i]);
        EmitTestIndirectReturn(Emit);
      }

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State);
      REQUIRE(State.OrderedBlocks.size() == 4);
      CHECK(State.GetNextBlockID(0) == 2);
      Emit.DelayedDisownBuffer();
    }

    // Sparse 6-case [B3, B1, B2, B2, B3, B3] with Fallback=B4 -> BranchOps falls through to repeated guest default B3.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Ref Idx = Emit._LoadRegister(0, RegClass::GPR, OpSize::i32Bit);
      const std::array<OrderedNodeWrapper, 6> Targets {
        Emit.WrapNode(Blocks[3]), Emit.WrapNode(Blocks[1]), Emit.WrapNode(Blocks[2]),
        Emit.WrapNode(Blocks[2]), Emit.WrapNode(Blocks[3]), Emit.WrapNode(Blocks[3]),
      };
      const uint32_t TableOff = Emit.AllocateSwitchJumpTable(Targets);
      Emit._SwitchJump(OpSize::i32Bit, Idx, Blocks[4], TableOff, 6);
      for (uint32_t i = 1; i <= 4; ++i) {
        Emit.SetCurrentCodeBlock(Blocks[i]);
        EmitTestIndirectReturn(Emit);
      }

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State);
      REQUIRE(State.OrderedBlocks.size() == 5);
      CHECK(State.GetNextBlockID(0) == 3);
      Emit.DelayedDisownBuffer();
    }
  }

  SECTION("CondJump with two terminal exits prefers FalseBlock fallthrough in ExitReady") {
    // B0 -> CondJump(True=B1, False=B2), where B1 has smaller RawOrder than B2.
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitTestCondJump(Emit, Blocks[1], Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestIndirectReturn(Emit);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    EmitTestIndirectReturn(Emit);

    auto IR = Emit.ViewIR();
    ComputeBlockLayoutOrder(IR, State);
    REQUIRE(State.OrderedBlocks.size() == 3);
    CHECK(State.GetNextBlockID(0) == 2);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Multi-block HardCold chains preserve direct fallthrough at the tail") {
    // B0 -> CondJump(C1=2, Hot1=1)
    // Hot1(1) -> CondJump(C3=4, HotExit=6)
    // C1(2) -> Jump(C2=3); C2(3): Break
    // C3(4) -> Jump(C4=5); C4(5): Break
    // HotExit(6): Indirect RET
    auto Blocks =
      CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}, {false, 0x60}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitTestCondJump(Emit, Blocks[2], Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[4], Blocks[6]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._Jump(Blocks[3]);
    Emit.SetCurrentCodeBlock(Blocks[3]);
    Emit._Break(BreakDefinition {}, Emit.Invalid());
    Emit.SetCurrentCodeBlock(Blocks[4]);
    Emit._Jump(Blocks[5]);
    Emit.SetCurrentCodeBlock(Blocks[5]);
    Emit._Break(BreakDefinition {}, Emit.Invalid());
    Emit.SetCurrentCodeBlock(Blocks[6]);
    EmitTestIndirectReturn(Emit);

    auto IR = Emit.ViewIR();
    ComputeBlockLayoutOrder(IR, State);
    REQUIRE(State.OrderedBlocks.size() == 7);
    // Hot path first: B0 -> Hot1 -> HotExit.
    CHECK(State.LayoutPos[0] == 0);
    CHECK(State.LayoutPos[1] == 1);
    CHECK(State.LayoutPos[6] == 2);
    // Cold chains fall through contiguously at the tail: C1->C2 and C3->C4.
    CHECK(State.GetNextBlockID(2) == 3);
    CHECK(State.GetNextBlockID(4) == 5);
    Emit.DelayedDisownBuffer();
  }

  SECTION("LazyAFP CondJump inversion requires EnableLazyAFP and strictly deeper loop entry") {
    auto SetEffect = [&](Ref BlockRef, LazyAFPAnalysis::Effect First, LazyAFPAnalysis::Effect Last) {
      Emit.GetOpHeader(Emit.WrapNode(BlockRef))->CW<IROp_CodeBlock>()->LazyAFPEffect =
        LazyAFPAnalysis::PackBlockEffect(static_cast<uint8_t>(First), static_cast<uint8_t>(Last));
    };

    // Subcase A: Direct sibling loops (LoopDepth 1 > Prev.LoopDepth 0) invert ONLY when EnableLazyAFP == true.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      EmitTestCondJump(Emit, Blocks[2], Blocks[1]);
      Emit.SetCurrentCodeBlock(Blocks[1]);
      EmitTestCondJump(Emit, Blocks[1], Blocks[3]);
      Emit.SetCurrentCodeBlock(Blocks[2]);
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      EmitTestCondJump(Emit, Blocks[2], Blocks[3]);
      Emit.SetCurrentCodeBlock(Blocks[3]);
      EmitTestIndirectReturn(Emit);

      SetEffect(Blocks[0], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[1], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[2], LazyAFPAnalysis::Effect::Needs, LazyAFPAnalysis::Effect::Needs);
      SetEffect(Blocks[3], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State, /*EnableLazyAFP=*/false);
      CHECK(State.GetNextBlockID(0) == 1);
      ComputeBlockLayoutOrder(IR, State, /*EnableLazyAFP=*/true);
      CHECK(State.GetNextBlockID(0) == 2);
      Emit.DelayedDisownBuffer();
    }

    // Subcase B: LoopDepth == 0 preheaders (both First == Needs and First == None 1-hop) must NOT invert.
    for (const bool PreheaderHasFP : {true, false}) {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      EmitTestCondJump(Emit, Blocks[3], Blocks[1]);
      Emit.SetCurrentCodeBlock(Blocks[1]); // Int preheader (LoopDepth == 0)
      Emit._Jump(Blocks[2]);
      Emit.SetCurrentCodeBlock(Blocks[2]); // Int loop (LoopDepth == 1)
      EmitTestCondJump(Emit, Blocks[2], Blocks[5]);
      Emit.SetCurrentCodeBlock(Blocks[3]); // FP preheader (LoopDepth == 0)
      if (PreheaderHasFP) {
        Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
        Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      }
      Emit._Jump(Blocks[4]);
      Emit.SetCurrentCodeBlock(Blocks[4]); // FP loop (LoopDepth == 1)
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      EmitTestCondJump(Emit, Blocks[4], Blocks[5]);
      Emit.SetCurrentCodeBlock(Blocks[5]);
      EmitTestIndirectReturn(Emit);

      SetEffect(Blocks[0], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[1], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[2], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      const auto PreEff = PreheaderHasFP ? LazyAFPAnalysis::Effect::Needs : LazyAFPAnalysis::Effect::None;
      SetEffect(Blocks[3], PreEff, PreEff);
      SetEffect(Blocks[4], LazyAFPAnalysis::Effect::Needs, LazyAFPAnalysis::Effect::Needs);
      SetEffect(Blocks[5], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State, /*EnableLazyAFP=*/true);
      CHECK(State.GetNextBlockID(0) == 1);
      Emit.DelayedDisownBuffer();
    }

    // Subcase C: Same-depth if/else diamond inside a loop (LoopDepth == Prev.LoopDepth == 1) must NOT invert.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Emit._Jump(Blocks[1]);
      Emit.SetCurrentCodeBlock(Blocks[1]); // Loop header (LoopDepth == 1)
      EmitTestCondJump(Emit, Blocks[3], Blocks[2]);
      Emit.SetCurrentCodeBlock(Blocks[2]); // Int arm (LoopDepth == 1)
      Emit._Jump(Blocks[4]);
      Emit.SetCurrentCodeBlock(Blocks[3]); // FP arm (LoopDepth == 1)
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      Emit._Jump(Blocks[4]);
      Emit.SetCurrentCodeBlock(Blocks[4]); // Latch (LoopDepth == 1)
      EmitTestCondJump(Emit, Blocks[1], Blocks[5]);
      Emit.SetCurrentCodeBlock(Blocks[5]);
      EmitTestIndirectReturn(Emit);

      SetEffect(Blocks[0], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[1], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[2], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[3], LazyAFPAnalysis::Effect::Needs, LazyAFPAnalysis::Effect::Needs);
      SetEffect(Blocks[4], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[5], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State, /*EnableLazyAFP=*/true);
      CHECK(State.GetNextBlockID(1) == 2);
      Emit.DelayedDisownBuffer();
    }

    // Subcase D: Nested sibling inner loops (Prev.LoopDepth == 1, True/False.LoopDepth == 2) DO invert.
    {
      auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}, {false, 0x30}, {false, 0x40}, {false, 0x50}});
      Emit.SetCurrentCodeBlock(Blocks[0]);
      Emit._Jump(Blocks[1]);
      Emit.SetCurrentCodeBlock(Blocks[1]); // OuterHdr (LoopDepth == 1)
      EmitTestCondJump(Emit, Blocks[3], Blocks[2]);
      Emit.SetCurrentCodeBlock(Blocks[2]); // InnerInt (LoopDepth == 2)
      EmitTestCondJump(Emit, Blocks[2], Blocks[4]);
      Emit.SetCurrentCodeBlock(Blocks[3]); // InnerFP (LoopDepth == 2)
      Ref V = Emit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
      Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, V, V);
      EmitTestCondJump(Emit, Blocks[3], Blocks[4]);
      Emit.SetCurrentCodeBlock(Blocks[4]); // OuterLatch (LoopDepth == 1)
      EmitTestCondJump(Emit, Blocks[1], Blocks[5]);
      Emit.SetCurrentCodeBlock(Blocks[5]);
      EmitTestIndirectReturn(Emit);

      SetEffect(Blocks[0], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[1], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[2], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[3], LazyAFPAnalysis::Effect::Needs, LazyAFPAnalysis::Effect::Needs);
      SetEffect(Blocks[4], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);
      SetEffect(Blocks[5], LazyAFPAnalysis::Effect::None, LazyAFPAnalysis::Effect::None);

      auto IR = Emit.ViewIR();
      ComputeBlockLayoutOrder(IR, State, /*EnableLazyAFP=*/true);
      CHECK(State.GetNextBlockID(1) == 3);
      Emit.DelayedDisownBuffer();
    }
  }
}

TEST_CASE("SuspendAnalysis - exact acyclic leaf-RET DAGs and backward-decoded CALL loops") {
  FEXCore::Utils::PooledAllocatorMalloc Alloc;
  IREmitter Emit(Alloc, false);
  MultiblockSuspendAnalysis Out;
  fextl::vector<uint32_t> BlockOrder;
  auto NoNative = [](uint64_t) {
    return false;
  };

  SECTION("Acyclic backward-jumping shared epilogue stays IsPureLeafRetDAG") {
    // B0 -> CondJump(B2_cold, B1_epilogue)
    // B1_epilogue (Order 1): Indirect RET
    // B2_cold (Order 2): Jump(B1_epilogue)  <-- backward in raw IR order, but 100% acyclic!
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {false, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    EmitTestCondJump(Emit, Blocks[2], Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestIndirectReturn(Emit);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._Jump(Blocks[1]);

    auto IR = Emit.ViewIR();
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK(Out.IsPureLeafRetDAG);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Real cycle or unreachable cycle disqualifies IsPureLeafRetDAG") {
    // B0 -> B1(RET); B2 (unreachable/secondary) -> Jump(B2)
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {false, 0x10}, {true, 0x20}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestIndirectReturn(Emit);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    Emit._Jump(Blocks[2]);

    auto IR = Emit.ViewIR();
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Backward-decoded while-CALL loop preserves SuspendDoorbell check on CallReturnBlock") {
    // B0 (Order 0): Jump(B1)
    // B1 (Order 1, EntryPoint, CallReturnBlock): CondJump(B2, B3)
    // B2 (Order 2): CALL -> CallReturnBlock = B1  <-- ONLY backward edge is CALL->CallReturnBlock!
    // B3 (Order 3): Indirect RET
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {true, 0x10}, {false, 0x20}, {false, 0x30}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[2], Blocks[3]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    EmitTestCall(Emit, 0x20000, 0x10, Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[3]);
    EmitTestIndirectReturn(Emit);

    auto IR = Emit.ViewIR();
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(Out.IsCallReturnBlock[1] == 1);
    CHECK(Out.IsCallLoopBackEdgeTarget[1] == 1);
    Emit.DelayedDisownBuffer();
  }

  SECTION("Backward CALL-return edge already dominated by a checked loop header gets no duplicate check") {
    // B0 (Order 0): Jump(B2)
    // B1 (Order 1, EntryPoint, CallReturnBlock): CondJump(B0, B3)  <-- branch backedge to B0
    // B2 (Order 2): CALL -> CallReturnBlock = B1                   <-- backward CALL-return edge
    // B3 (Order 3): Indirect RET
    auto Blocks = CreateTestBlocks(Emit, 0x10000, {{true, 0}, {true, 0x10}, {false, 0x20}, {false, 0x30}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    Emit._Jump(Blocks[2]);
    Emit.SetCurrentCodeBlock(Blocks[1]);
    EmitTestCondJump(Emit, Blocks[0], Blocks[3]);
    Emit.SetCurrentCodeBlock(Blocks[2]);
    EmitTestCall(Emit, 0x20000, 0x10, Blocks[1]);
    Emit.SetCurrentCodeBlock(Blocks[3]);
    EmitTestIndirectReturn(Emit);

    auto IR = Emit.ViewIR();
    AnalyzeMultiblockSuspend(&IR, 0x10000, false, false, false, NoNative, BlockOrder, Out);
    CHECK_FALSE(Out.IsPureLeafRetDAG);
    CHECK(Out.IsCallLoopBackEdgeTarget[0] == 1);
    CHECK(Out.IsCallLoopBackEdgeTarget[1] == 0);
    Emit.DelayedDisownBuffer();
  }
}

TEST_CASE("Arm64Relocations - skips dead relocations when uncached and preserves relocatable cache metadata") {
  // Simple block with a RIP-relative LEA (triggers InsertGuestRIPMove) + RET (triggers literal/tail relocations):
  //   lea rax, [rip + 0x100]  (48 8D 05 00 01 00 00)
  //   ret                     (C3)
  const fextl::vector<uint8_t> RipRelCode {
    0x48, 0x8D, 0x05, 0x00, 0x01, 0x00, 0x00, // lea rax, [rip + 0x100]
    0xC3,                                     // ret
  };

  SECTION("Normal JIT compile without code/disk cache emits zero dead relocations and executes accurately") {
    JitOptEnv Env(/*EnableAFP=*/false, /*EnableLazyAFP=*/false, /*GenerateCodeCache=*/false, /*HotCount=*/0);
    REQUIRE_FALSE(Env.Impl()->RequiresRelocatableConstants());
    Env.CompileDisasm(RipRelCode);
    const auto Relocs = Env.Thread->CPUBackend->TakeRelocations(0);
    CHECK(Relocs.empty());

    Env.RunGuest(RipRelCode, /*Recompile=*/false);
    // Next RIP after 7-byte LEA is CodeRIP() + 7, plus disp32 0x100.
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Env.CodeRIP() + 7 + 0x100);
  }

  SECTION("Relocatable compile records and rebases relocations properly") {
    JitOptEnv Env(/*EnableAFP=*/false, /*EnableLazyAFP=*/false, /*GenerateCodeCache=*/true, /*HotCount=*/0);
    REQUIRE(Env.Impl()->RequiresRelocatableConstants());
    Env.CompileDisasm(RipRelCode);
    const auto Relocs = Env.Thread->CPUBackend->TakeRelocations(Env.CodeRIP());
    REQUIRE_FALSE(Relocs.empty());
    bool FoundRipMove = false;
    bool FoundTailLit = false;
    for (const auto& R : Relocs) {
      if (R.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_MOVE && R.GuestRIP.GuestRIP == 7 + 0x100) {
        FoundRipMove = true;
      }
      if (R.Header.Type == FEXCore::CPU::RelocationTypes::RELOC_GUEST_RIP_LITERAL && R.GuestRIP.GuestRIP == 0) {
        FoundTailLit = true;
      }
    }
    CHECK(FoundRipMove);
    CHECK(FoundTailLit);
  }

  SECTION("Counted tier-1 unit with far RIP offset skips relocation recording and NOP padding") {
    JitOptEnv Env(/*EnableAFP=*/false, /*EnableLazyAFP=*/false, /*GenerateCodeCache=*/true, /*HotCount=*/0);
    REQUIRE(Env.Impl()->RequiresRelocatableConstants());
    Env.Thread->CPUBackend->ClearRelocations();

    // Emit a synthetic 1-block IR with an InlineEntrypointOffset > 16 MiB away from Entry
    // (forces InsertGuestRIPMove fallback path) under HotCount > 0.
    FEXCore::Utils::PooledAllocatorMalloc Alloc;
    IREmitter Emit(Alloc, false);
    constexpr uint64_t SyntheticEntry = 0x0000'0001'0000'0000ULL;
    auto Blocks = CreateTestBlocks(Emit, SyntheticEntry, {{true, 0}});
    Emit.SetCurrentCodeBlock(Blocks[0]);
    // 0x0000'0001'0200'0000 -> Distance = 32 MiB >= (1 << 24), fits in 2 movz/movk insns (no NOPs without padding!).
    auto FarAddr = Emit._InlineEntrypointOffset(OpSize::i64Bit, 0x0200'0000ULL);
    Emit._ExitFunction(OpSize::i64Bit, FarAddr, BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto View = Emit.ViewIR();

    FEXCore::Core::DebugData DebugData;
    auto Code = Env.Thread->CPUBackend->EmitJITCode(SyntheticEntry, 8, false, &View, &DebugData, false, /*HotCount=*/5);
    REQUIRE(Code.BlockBegin != nullptr);
    const auto Relocs = Env.Thread->CPUBackend->TakeRelocations(0);
    CHECK(Relocs.empty());

    // Inspect emitted code words between EntryPoint and Tail: counted fallback must not emit ARM64 NOP (0xD503201F).
    const auto* CodeWords = reinterpret_cast<const uint32_t*>(Code.BlockBegin + sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader));
    const size_t NumWords = DebugData.HostCodeSize / sizeof(uint32_t);
    size_t NopCount = 0;
    for (size_t i = 0; i < NumWords; ++i) {
      if (CodeWords[i] == 0xD503201FU) {
        ++NopCount;
      }
    }
    CHECK(NopCount == 0);
    Emit.DelayedDisownBuffer();
  }
}
