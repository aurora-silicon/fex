// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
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
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <sys/mman.h>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct JITCompileEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  JITCompileEnv() {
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

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = true;
    HostFeatures.SupportsAFP = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.LazyAFP = false;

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

  ~JITCompileEnv() {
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

std::string AvxHighDirtyMaskOffsetToken() {
  const auto Str = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CpuStateFrame, AvxHighDirtyMask));
  return std::string(Str.data(), Str.size());
}

struct AvxHighExecEnv {
  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 4;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};

  AvxHighExecEnv() {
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
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.LazyAFP = false;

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
    Frame->State.callret_sp =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    Mem = static_cast<uint8_t*>(
      FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 3);

    auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    const auto SigCfg = Impl->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {},
                                         reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~AvxHighExecEnv() {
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

  uint8_t* DataPtr() const {
    return Mem + PageSize * 2;
  }

  void RunGuest(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(Mem), PageSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(Mem), PageSize);
    }
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.begin(), Bytes.size());
    auto* Frame = Thread->CurrentFrame;
    uint8_t* StackTop = Mem + PageSize * 3;
    *reinterpret_cast<uint64_t*>(StackTop) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(StackTop);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(DataPtr());
    Frame->State.rip = reinterpret_cast<uint64_t>(Mem);
    CTX->ExecuteThread(Thread);
  }
};
} // namespace

TEST_CASE("VectorFolds - Peels VDupElement(i64, VExtr/VZip/VZip2) into indexed FMA/mul") {
  JITCompileEnv Env;

  // Classic 4x4 matrix-vector broadcast pattern (as emitted by MSVC/Clang SSE2/AVX):
  //   vunpcklps xmm3, xmm2, xmm2  (c5 e8 14 da)  -> {x2[0], x2[0], x2[1], x2[1]}
  //   vmovddup  xmm4, xmm3        (c5 fb 12 e3)  -> dup.2d lane 0 = {x2[0], x2[0], x2[0], x2[0]}
  //   vfmadd231ps xmm0, xmm1, xmm4 (c4 e2 71 b8 c4)
  //   vpshufd   xmm5, xmm3, 0xee  (66 -> c5 f9 70 eb ee) -> dup.2d lane 1 = {x2[1], x2[1], x2[1], x2[1]}
  //   vfmadd231ps xmm0, xmm6, xmm5 (c4 e2 49 b8 c5)
  //   ud2 (0f 0b)
  // With VDupElement peel + FoldVectorIndexedMul, both collapse directly into indexed `fmla ... .s[0]` / `.s[1]`
  // with zero `zip1` and zero `dup v.2d`!
  const auto Lines = Env.CompileBytes({
    0xc5, 0xe8, 0x14, 0xda,       // vunpcklps xmm3, xmm2, xmm2
    0xc5, 0xfb, 0x12, 0xe3,       // vmovddup  xmm4, xmm3
    0xc4, 0xe2, 0x71, 0xb8, 0xc4, // vfmadd231ps xmm0, xmm1, xmm4
    0xc5, 0xf9, 0x70, 0xeb, 0xee, // vpshufd   xmm5, xmm3, 0xee
    0xc4, 0xe2, 0x49, 0xb8, 0xc5, // vfmadd231ps xmm0, xmm6, xmm5
    // Overwrite scratch temps xmm3/xmm4/xmm5 (as real functions do) so they are not live-out at ud2.
    0xc5, 0xf8, 0x28, 0xd8,       // vmovaps xmm3, xmm0
    0xc5, 0xf8, 0x28, 0xe0,       // vmovaps xmm4, xmm0
    0xc5, 0xf8, 0x28, 0xe8,       // vmovaps xmm5, xmm0
    0x0f, 0x0b,                   // ud2
  });
  CHECK(CountContaining(Lines, "fmla ") >= 2);
  CHECK(CountContaining(Lines, ".s[0]") >= 1);
  CHECK(CountContaining(Lines, ".s[1]") >= 1);
  CHECK(CountContaining(Lines, "zip1 ") == 0);
  CHECK(CountContaining(Lines, "dup ") == 0);

  // Also check upper lanes via vunpckhps + vmovddup / vpshufd 0xee (lanes 2 and 3).
  const auto HighLines = Env.CompileBytes({
    0xc5, 0xe8, 0x15, 0xda,       // vunpckhps xmm3, xmm2, xmm2
    0xc5, 0xfb, 0x12, 0xe3,       // vmovddup  xmm4, xmm3
    0xc4, 0xe2, 0x71, 0xb8, 0xc4, // vfmadd231ps xmm0, xmm1, xmm4
    0xc5, 0xf9, 0x70, 0xeb, 0xee, // vpshufd   xmm5, xmm3, 0xee
    0xc4, 0xe2, 0x49, 0xb8, 0xc5, // vfmadd231ps xmm0, xmm6, xmm5
    0xc5, 0xf8, 0x28, 0xd8,       // vmovaps xmm3, xmm0
    0xc5, 0xf8, 0x28, 0xe0,       // vmovaps xmm4, xmm0
    0xc5, 0xf8, 0x28, 0xe8,       // vmovaps xmm5, xmm0
    0x0f, 0x0b,                   // ud2
  });
  CHECK(CountContaining(HighLines, "fmla ") >= 2);
  CHECK(CountContaining(HighLines, ".s[2]") >= 1);
  CHECK(CountContaining(HighLines, ".s[3]") >= 1);
  CHECK(CountContaining(HighLines, "zip2 ") == 0);
  CHECK(CountContaining(HighLines, "dup ") == 0);
}

TEST_CASE("VectorFolds - Elides redundant sshr #31 on blendvps after vector compare") {
  JITCompileEnv Env;

  // Compare + blendvps: mask is already all-0s/all-1s per 32-bit lane, so sshr #31 must be elided.
  //   vcmpps xmm3, xmm0, xmm1, 0x01 (lt) -> c5 f8 c2 d9 01
  //   vblendvps xmm4, xmm2, xmm5, xmm3   -> c4 e3 69 4a e5 30
  //   ud2                                -> 0f 0b
  const auto Folded = Env.CompileBytes({
    0xc5, 0xf8, 0xc2, 0xd9, 0x01,       // vcmpltps xmm3, xmm0, xmm1
    0xc4, 0xe3, 0x69, 0x4a, 0xe5, 0x30, // vblendvps xmm4, xmm2, xmm5, xmm3
    0x0f, 0x0b,                         // ud2
  });
  CHECK(CountContaining(Folded, "fcmgt ") + CountContaining(Folded, "fcmlt ") >= 1);
  CHECK(CountContaining(Folded, "sshr ") == 0);

  // Raw (non-compare) mask MUST still emit sshr #31 to smear the sign bit.
  //   vblendvps xmm4, xmm2, xmm5, xmm3   -> c4 e3 69 4a e5 30
  //   ud2                                -> 0f 0b
  const auto Unfolded = Env.CompileBytes({
    0xc4, 0xe3, 0x69, 0x4a, 0xe5, 0x30, // vblendvps xmm4, xmm2, xmm5, xmm3
    0x0f, 0x0b,                         // ud2
  });
  CHECK(CountContaining(Unfolded, "sshr ") == 1);
}

TEST_CASE("LazyAvxHighDirtyMask - vzeroupper and 128-bit VEX zero-flushes use NZCV-preserving guards") {
  JITCompileEnv Env;
  const auto MaskTok = AvxHighDirtyMaskOffsetToken();

  SECTION("Single vzeroupper in non-256-bit block emits ldrh+cbnz guard and out-of-line clear") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x77, // vzeroupper
      0x0f, 0x0b,       // ud2
    });
    CHECK(CountContaining(Lines, "ldrh ") == 1);
    CHECK(CountContaining(Lines, MaskTok) == 2); // ldrh guard + strh wzr in cold stub
    CHECK(CountContaining(Lines, "cbnz ") == 1);
    CHECK(CountContaining(Lines, "strh wzr, " + MaskTok) == 1);
  }

  SECTION("Duplicate vzeroupper in same block elides the second clear completely") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x77, // vzeroupper
      0xc5, 0xf8, 0x77, // vzeroupper
      0x0f, 0x0b,       // ud2
    });
    CHECK(CountContaining(Lines, "cbnz ") == 1);
    CHECK(CountContaining(Lines, "strh wzr, " + MaskTok) == 1);
  }

  SECTION("Single 128-bit VEX write uses 2-insn ldrh+tbnz guard and out-of-line 128-bit str q") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x10, 0x00, // vmovups xmm0, [rax]
      0x0f, 0x0b,             // ud2
    });
    CHECK(CountContaining(Lines, "ldrh ") == 2); // hot guard + cold mask update
    CHECK(CountContaining(Lines, "tbnz ") == 1);
    CHECK(CountContaining(Lines, "str q") == 1);
    CHECK(CountContaining(Lines, "strh ") == 1);
  }

  SECTION("Contiguous multi-reg 128-bit VEX writes (xmm5..xmm11, 0x0fe0) use 3-insn ldrh+and+cbnz guard") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x10, 0x28,       // vmovups xmm5, [rax]
      0xc5, 0xf8, 0x10, 0x70, 0x10, // vmovups xmm6, [rax+16]
      0xc5, 0xf8, 0x10, 0x78, 0x20, // vmovups xmm7, [rax+32]
      0xc5, 0x78, 0x10, 0x40, 0x30, // vmovups xmm8, [rax+48]
      0xc5, 0x78, 0x10, 0x48, 0x40, // vmovups xmm9, [rax+64]
      0xc5, 0x78, 0x10, 0x50, 0x50, // vmovups xmm10, [rax+80]
      0xc5, 0x78, 0x10, 0x58, 0x60, // vmovups xmm11, [rax+96]
      0x0f, 0x0b,                   // ud2
    });
    CHECK(CountContaining(Lines, "ldrh ") == 2); // hot guard + cold mask update
    CHECK(CountContaining(Lines, "#0xfe0") == 1);
    CHECK(CountContaining(Lines, "cbnz ") == 1);
    CHECK(CountContaining(Lines, "strh ") == 1);
  }

  SECTION("Non-contiguous 128-bit VEX writes (xmm0, xmm2, xmm5) use 4-insn movz+and+cbnz guard") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x28, 0xc1, // vmovaps xmm0, xmm1
      0xc5, 0xf8, 0x28, 0xd1, // vmovaps xmm2, xmm1
      0xc5, 0xf8, 0x28, 0xe9, // vmovaps xmm5, xmm1
      0x0f, 0x0b,             // ud2
    });
    CHECK(CountContaining(Lines, "cbnz ") == 1);
    CHECK(CountContaining(Lines, "bic ") == 1);
    CHECK(CountContaining(Lines, "str q") == 3);
  }

  SECTION("256-bit VEX writes dirty AvxHighDirtyMask once per block") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xfc, 0x10, 0x00,       // vmovups ymm0, [rax]
      0xc5, 0xfc, 0x10, 0x48, 0x20, // vmovups ymm1, [rax+32]
      0xc5, 0xf4, 0x58, 0xd0,       // vaddps  ymm2, ymm1, ymm0
      0x0f, 0x0b,                   // ud2
    });
    // Amortized to a single ldrh+orr+strh for all three 256-bit avx_high writes in the block.
    CHECK(CountContaining(Lines, "ldrh ") == 1);
    CHECK(CountContaining(Lines, "strh ") == 1);
    CHECK(CountContaining(Lines, MaskTok) == 2);
    CHECK(CountContaining(Lines, "cbnz ") == 0);
    CHECK(CountContaining(Lines, "strh wzr, " + MaskTok) == 0);
  }

  SECTION("Multi-block with two vzeroupper sites shares one out-of-line clear body") {
    const auto Lines = Env.CompileBytes({
      0x85, 0xc0,       // test eax, eax
      0x74, 0x05,       // jz +5 (to second vzeroupper)
      0xc5, 0xf8, 0x77, // vzeroupper
      0x0f, 0x0b,       // ud2
      0xc5, 0xf8, 0x77, // vzeroupper
      0x0f, 0x0b,       // ud2
    });
    // Two ldrh+cbnz guards (one per block), sharing ONE out-of-line strh wzr clear body.
    CHECK(CountContaining(Lines, "cbnz ") == 2);
    CHECK(CountContaining(Lines, "strh wzr, " + MaskTok) == 1);
  }

  SECTION("Forward-CFG multiblock elides redundant ClearAvxHigh guard in dominated successor") {
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x28, 0xc1, // vmovaps xmm0, xmm1  (clears bit 0)
      0x85, 0xc0,             // test eax, eax
      0x74, 0x06,             // jz +6 (block 2)
      0xc5, 0xf8, 0x28, 0xc2, // vmovaps xmm0, xmm2  (dominated by block 0 -> bit 0 already clean!)
      0x0f, 0x0b,             // ud2
      0xc5, 0xf8, 0x28, 0xc3, // vmovaps xmm0, xmm3  (dominated by block 0 -> bit 0 already clean!)
      0x0f, 0x0b,             // ud2
    });
    // Only block 0 needs the tbnz guard; both dominated successors elide it completely.
    CHECK(CountContaining(Lines, "tbnz ") == 1);
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("LazyAvxHighDirtyMask - Functional execution preserves NZCV and tracks per-register dirty bits") {
  AvxHighExecEnv Env;
  auto* Frame = Env.Thread->CurrentFrame;

  SECTION("128-bit VEX loop clears only targeted slots on iter 0, preserves NZCV, and skips stores when clean") {
    const std::initializer_list<uint8_t> LoopCode = {
      // loop:
      0xc5, 0xd2, 0x58, 0xe8, // vaddss xmm5, xmm5, xmm0
      0xc5, 0xca, 0x58, 0xf0, // vaddss xmm6, xmm6, xmm0
      0xc5, 0xc2, 0x58, 0xf8, // vaddss xmm7, xmm7, xmm0
      0x83, 0xc1, 0x01,       // add ecx, 1
      0x83, 0xf9, 0x04,       // cmp ecx, 4
      0x75, 0xec,             // jne loop (-20)
      0xc3,                   // ret
    };

    auto SetXmmF32 = [&](size_t Idx, float Val) {
      uint32_t Bits {};
      std::memcpy(&Bits, &Val, sizeof(Bits));
      Frame->State.xmm.sse.data[Idx][0] = Bits;
      Frame->State.xmm.sse.data[Idx][1] = 0;
    };
    auto GetXmmF32 = [&](size_t Idx) -> float {
      uint32_t Bits = static_cast<uint32_t>(Frame->State.xmm.sse.data[Idx][0]);
      float Val {};
      std::memcpy(&Val, &Bits, sizeof(Val));
      return Val;
    };

    for (size_t i = 0; i < 16; ++i) {
      Frame->State.avx_high[i][0] = 0xDEAD'0000'0000'0000ULL | i;
      Frame->State.avx_high[i][1] = 0xBEEF'0000'0000'0000ULL | i;
    }
    Frame->AvxHighDirtyMask = 0xFFFFU;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    SetXmmF32(0, 1.0f);
    SetXmmF32(5, 10.0f);
    SetXmmF32(6, 20.0f);
    SetXmmF32(7, 30.0f);

    Env.RunGuest(LoopCode);

    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 4);
    CHECK(GetXmmF32(5) == 14.0f);
    CHECK(GetXmmF32(6) == 24.0f);
    CHECK(GetXmmF32(7) == 34.0f);
    CHECK(Frame->AvxHighDirtyMask == static_cast<uint16_t>(0xFFFFU & ~0x00E0U));
    for (size_t i = 0; i < 16; ++i) {
      if (i >= 5 && i <= 7) {
        CHECK(Frame->State.avx_high[i][0] == 0);
        CHECK(Frame->State.avx_high[i][1] == 0);
      } else {
        CHECK(Frame->State.avx_high[i][0] == (0xDEAD'0000'0000'0000ULL | i));
        CHECK(Frame->State.avx_high[i][1] == (0xBEEF'0000'0000'0000ULL | i));
      }
    }

    // Negative control proving hot-path store elision: with bits 5..7 already clean in
    // AvxHighDirtyMask, re-running the loop must skip the cold stub and leave canary bytes intact.
    for (size_t i = 5; i <= 7; ++i) {
      Frame->State.avx_high[i][0] = 0xCAFE'0000'0000'0000ULL | i;
      Frame->State.avx_high[i][1] = 0xBABE'0000'0000'0000ULL | i;
    }
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Env.RunGuest(LoopCode);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 4);
    CHECK(GetXmmF32(5) == 18.0f);
    for (size_t i = 5; i <= 7; ++i) {
      CHECK(Frame->State.avx_high[i][0] == (0xCAFE'0000'0000'0000ULL | i));
      CHECK(Frame->State.avx_high[i][1] == (0xBABE'0000'0000'0000ULL | i));
    }
  }

  SECTION("256-bit write sets exact bits, subset 128-bit write clears only its bit, vzeroupper clears rest") {
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->AvxHighDirtyMask = 0;

    uint64_t* Data = reinterpret_cast<uint64_t*>(Env.DataPtr());
    Data[0] = 0x10; Data[1] = 0x11; Data[2] = 0xAAAA'0000'0000'0000ULL; Data[3] = 0xBBBB'0000'0000'0000ULL;
    Data[4] = 0x20; Data[5] = 0x21; Data[6] = 0xCCCC'0000'0000'0002ULL; Data[7] = 0xDDDD'0000'0000'0002ULL;

    // vmovups ymm0, [rdi]; vmovups ymm2, [rdi+32]; ret
    Env.RunGuest({
      0xc5, 0xfc, 0x10, 0x07,       // vmovups ymm0, [rdi]
      0xc5, 0xfc, 0x10, 0x57, 0x20, // vmovups ymm2, [rdi+32]
      0xc3,                         // ret
    });
    CHECK(Frame->AvxHighDirtyMask == 0x0005U);
    CHECK(Frame->State.avx_high[0][0] == 0xAAAA'0000'0000'0000ULL);
    CHECK(Frame->State.avx_high[0][1] == 0xBBBB'0000'0000'0000ULL);
    CHECK(Frame->State.avx_high[2][0] == 0xCCCC'0000'0000'0002ULL);
    CHECK(Frame->State.avx_high[2][1] == 0xDDDD'0000'0000'0002ULL);

    // 128-bit VEX write to xmm0 clears ONLY bit 0 and avx_high[0], preserving avx_high[2] and bit 2.
    Env.RunGuest({
      0xc5, 0xf8, 0x28, 0xc1, // vmovaps xmm0, xmm1
      0xc3,                   // ret
    });
    CHECK(Frame->AvxHighDirtyMask == 0x0004U);
    CHECK(Frame->State.avx_high[0][0] == 0);
    CHECK(Frame->State.avx_high[0][1] == 0);
    CHECK(Frame->State.avx_high[2][0] == 0xCCCC'0000'0000'0002ULL);
    CHECK(Frame->State.avx_high[2][1] == 0xDDDD'0000'0000'0002ULL);

    // vzeroupper clears remaining dirty slot 2 and drops AvxHighDirtyMask to 0.
    Env.RunGuest({
      0xc5, 0xf8, 0x77, // vzeroupper
      0xc3,             // ret
    });
    CHECK(Frame->AvxHighDirtyMask == 0x0000U);
    CHECK(Frame->State.avx_high[2][0] == 0);
    CHECK(Frame->State.avx_high[2][1] == 0);
  }

  SECTION("Non-contiguous mask (0x0025) and mixed known-dirty + unknown vzeroupper in one block") {
    for (size_t i = 0; i < 16; ++i) {
      Frame->State.avx_high[i][0] = 0x1111'0000'0000'0000ULL | i;
      Frame->State.avx_high[i][1] = 0x2222'0000'0000'0000ULL | i;
    }
    Frame->AvxHighDirtyMask = 0xFFFFU;
    Env.RunGuest({
      0xc5, 0xf8, 0x28, 0xc1, // vmovaps xmm0, xmm1
      0xc5, 0xf8, 0x28, 0xd1, // vmovaps xmm2, xmm1
      0xc5, 0xf8, 0x28, 0xe9, // vmovaps xmm5, xmm1
      0xc3,                   // ret
    });
    CHECK(Frame->AvxHighDirtyMask == static_cast<uint16_t>(0xFFFFU & ~0x0025U));
    for (size_t i = 0; i < 16; ++i) {
      if (i == 0 || i == 2 || i == 5) {
        CHECK(Frame->State.avx_high[i][0] == 0);
        CHECK(Frame->State.avx_high[i][1] == 0);
      } else {
        CHECK(Frame->State.avx_high[i][0] == (0x1111'0000'0000'0000ULL | i));
      }
    }

    // Mixed: avx_high[3] is unknown-dirty on entry; block flushes 256-bit ymm0 (known-dirty via push/pop) then vzeroupper.
    std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
    Frame->State.avx_high[3][0] = 0x9999'0000'0000'0003ULL;
    Frame->State.avx_high[3][1] = 0x8888'0000'0000'0003ULL;
    Frame->AvxHighDirtyMask = 0x0008U;
    uint64_t* Data = reinterpret_cast<uint64_t*>(Env.DataPtr());
    Data[2] = 0x7777'0000'0000'0000ULL;
    Data[3] = 0x6666'0000'0000'0000ULL;
    Env.RunGuest({
      0xc5, 0xfc, 0x10, 0x07, // vmovups ymm0, [rdi]
      0x50,                   // push rax (flushes RegCache -> MarkAvxHighDirty(0x0001))
      0x58,                   // pop rax
      0xc5, 0xf8, 0x77,       // vzeroupper (KnownDirty=0x0001 inline + Unknown=0xFFFE cold guard)
      0xc3,                   // ret
    });
    CHECK(Frame->AvxHighDirtyMask == 0x0000U);
    CHECK(Frame->State.avx_high[0][0] == 0);
    CHECK(Frame->State.avx_high[0][1] == 0);
    CHECK(Frame->State.avx_high[3][0] == 0);
    CHECK(Frame->State.avx_high[3][1] == 0);
  }
}

TEST_CASE("LazyAvxHighDirtyMask - Fused StoreContextPair marks AvxHighDirtyMask") {
  auto BuildFusedStoreContextPairIR = [](FEXCore::IR::IREmitter& E, uint64_t EntryRIP, uint64_t ExitRIP, bool ZeroFirst) {
    using namespace FEXCore::IR;
    E.ReownOrClaimBuffer();
    auto Header = E._IRHeader(E.Invalid(), EntryRIP, 0, 1, 0, 0);
    Header.first->HasAVXHigh = true;
    OrderedNode* Block = E.CreateCodeNode(true, 0);
    Header.first->Blocks = E.WrapNode(Block);
    E.SetCurrentCodeBlock(Block);

    Ref NonZero = E._LoadRegister(0, RegClass::GPR, OpSize::i64Bit);
    // Dead Constant(0) immediately preceding StoreContextPair triggers TryFuseDeadConstantALUOp.
    Ref Zero = E._Constant(0);
    const uint32_t Slot0Offset = offsetof(FEXCore::Core::CPUState, avx_high);
    if (ZeroFirst) {
      E._StoreContextPair(OpSize::i64Bit, RegClass::GPR, Zero, NonZero, Slot0Offset);
    } else {
      E._StoreContextPair(OpSize::i64Bit, RegClass::GPR, NonZero, Zero, Slot0Offset);
    }
    E._ExitFunction(OpSize::i64Bit, E._Constant(ExitRIP), BranchHint::None, E.Invalid(), E.Invalid());
  };

  SECTION("Disassembly verifies both dead-constant stp fusion and AvxHighDirtyMask update") {
    RequireDisassembly();
    JITCompileEnv Env;
    auto* RA = Env.Thread->PassManager->GetPass<FEXCore::IR::RegisterAllocationPass>("RA");
    REQUIRE(RA != nullptr);

    for (bool ZeroFirst : {true, false}) {
      FEXCore::Utils::PooledAllocatorMalloc Alloc;
      FEXCore::IR::IREmitter E(Alloc, false);
      const uint64_t FakeRIP = reinterpret_cast<uint64_t>(Env.CodeBuf) + (ZeroFirst ? 0x100 : 0x200);
      BuildFusedStoreContextPairIR(E, FakeRIP, FakeRIP + 0x10, ZeroFirst);
      RA->Run(&E);

      const auto View = E.ViewIR();
      Env.Capture.Lines.clear();
      auto& DebugData = Env.Thread->CPUBackend->GetDebugData();
      auto Compiled = Env.Thread->CPUBackend->EmitJITCode(FakeRIP, 4, false, &View, &DebugData, false, 0);
      REQUIRE(Compiled.BlockBegin != nullptr);

      const auto MaskTok = AvxHighDirtyMaskOffsetToken();
      const std::string FusedStp = ZeroFirst ? "stp xzr, " : ", xzr, [x28";
      CHECK(CountContaining(Env.Capture.Lines, FusedStp) >= 1);
      bool SawMaskStore = false;
      for (const auto& Line : Env.Capture.Lines) {
        if (Line.find("strh ") != fextl::string::npos && Line.find(MaskTok) != fextl::string::npos) {
          SawMaskStore = true;
        }
      }
      CHECK(SawMaskStore);
    }
  }

  SECTION("Functional execution marks dirty slot so subsequent vzeroupper clears non-zero lane") {
    AvxHighExecEnv Env;
    auto* Frame = Env.Thread->CurrentFrame;
    auto* RA = Env.Thread->PassManager->GetPass<FEXCore::IR::RegisterAllocationPass>("RA");
    REQUIRE(RA != nullptr);

    for (bool ZeroFirst : {true, false}) {
      FEXCore::Utils::PooledAllocatorMalloc Alloc;
      FEXCore::IR::IREmitter E(Alloc, false);
      const uint64_t FakeRIP = reinterpret_cast<uint64_t>(Env.Mem) + (ZeroFirst ? 0x400 : 0x800);
      BuildFusedStoreContextPairIR(E, FakeRIP, AvxHighExecEnv::SentinelStopRIP, ZeroFirst);
      RA->Run(&E);

      const auto View = E.ViewIR();
      auto& DebugData = Env.Thread->CPUBackend->GetDebugData();
      auto Compiled = Env.Thread->CPUBackend->EmitJITCode(FakeRIP, 4, false, &View, &DebugData, false, 0);
      REQUIRE(Compiled.BlockBegin != nullptr);
      auto* CodePtr = Compiled.EntryPoints.at(FakeRIP);
      REQUIRE(CodePtr != nullptr);
      Env.Thread->LookupCache->AddBlockMapping(Env.Thread, FakeRIP, {}, CodePtr);

      std::memset(Frame->State.avx_high, 0, sizeof(Frame->State.avx_high));
      Frame->AvxHighDirtyMask = 0;
      constexpr uint64_t Pattern = 0x1234'5678'9ABC'DEF0ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = Pattern;
      Frame->State.rip = FakeRIP;
      Env.CTX->ExecuteThread(Env.Thread);

      if (ZeroFirst) {
        CHECK(Frame->State.avx_high[0][0] == 0);
        CHECK(Frame->State.avx_high[0][1] == Pattern);
      } else {
        CHECK(Frame->State.avx_high[0][0] == Pattern);
        CHECK(Frame->State.avx_high[0][1] == 0);
      }
      CHECK((Frame->AvxHighDirtyMask & 0x0001U) != 0);

      // Subsequent vzeroupper must see bit 0 dirty and zero avx_high[0].
      Env.RunGuest({
        0xc5, 0xf8, 0x77, // vzeroupper
        0xc3,             // ret
      });
      CHECK(Frame->AvxHighDirtyMask == 0);
      CHECK(Frame->State.avx_high[0][0] == 0);
      CHECK(Frame->State.avx_high[0][1] == 0);
    }
  }
}

TEST_CASE("FPRStoreForwarding - Eliminates overwritten XMM moves and VTMP1 FMA bounces") {
  JITCompileEnv Env;

  SECTION("Live-Addend vfmadd213ps overwritten before fault avoids VTMP1 bounce") {
    // Models a hot vector FMA loop:
    //   vsubps xmm6, xmm3, xmm4
    //   vfmadd213ps xmm6, xmm5, xmm4  (xmm6 overwritten by vshufps before any faulting op)
    //   vshufps xmm6, xmm6, xmm6, 0
    //   vaddps xmm0, xmm6, xmm4       (keeps xmm4 live)
    //   ud2
    const auto Lines = Env.CompileBytes({
      0xc5, 0xe0, 0x5c, 0xf4,       // vsubps xmm6, xmm3, xmm4
      0xc4, 0xe2, 0x51, 0xa8, 0xf4, // vfmadd213ps xmm6, xmm5, xmm4
      0xc5, 0xc8, 0xc6, 0xf6, 0x00, // vshufps xmm6, xmm6, xmm6, 0
      0xc5, 0xc8, 0x58, 0xc4,       // vaddps xmm0, xmm6, xmm4
      0x0f, 0x0b,                   // ud2
    });
    // Without FPRStoreForwarding + ChooseReg non-aliasing, fmla bounces through VTMP1 (v0 on Linux, v16 on ARM64EC).
    CHECK(CountContaining(Lines, "fmla v0.") == 0);
    CHECK(CountContaining(Lines, "fmla v16.") == 0);
    CHECK(CountContaining(Lines, "fmla ") == 1);
  }

  SECTION("Faulting memory op between stores preserves StoreRegister barrier") {
    // vmovaps xmm6, xmm1; vmovups xmm2, [rax]; vaddps xmm6, xmm6, xmm2; ud2
    // The faulting load at [rax] must preserve xmm6 (v22 on Linux, v6 on ARM64EC) before the load.
    const auto Lines = Env.CompileBytes({
      0xc5, 0xf8, 0x28, 0xf1, // vmovaps xmm6, xmm1
      0xc5, 0xf8, 0x10, 0x10, // vmovups xmm2, [rax]
      0xc5, 0xc8, 0x58, 0xf2, // vaddps xmm6, xmm6, xmm2
      0x0f, 0x0b,             // ud2
    });
    CHECK(CountContaining(Lines, "mov v22.16b, v17.16b") + CountContaining(Lines, "mov v6.16b, v1.16b") == 1);
  }
}

TEST_CASE("FPRStoreForwarding - Functional execution preserves exact XMM values across copies and FMAs") {
  AvxHighExecEnv Env;
  auto* Frame = Env.Thread->CurrentFrame;

  auto SetXmmF32x4 = [&](size_t Idx, float a, float b, float c, float d) {
    float V[4] = {a, b, c, d};
    std::memcpy(Frame->State.xmm.sse.data[Idx], V, sizeof(V));
  };
  auto GetXmmF32 = [&](size_t Idx, size_t Lane) -> float {
    float V[4] {};
    std::memcpy(V, Frame->State.xmm.sse.data[Idx], sizeof(V));
    return V[Lane];
  };

  // Exercises vmovaps -> vfmadd231ss + swap-like overwrite (xmm5 = xmm7; xmm7 = xmm10*xmm0; xmm5 -= xmm10*xmm4; xmm7 = ...),
  // plus vector vfmadd213ps with live Addend (xmm4) and overwritten destination (xmm6).
  SetXmmF32x4(0, 2.0f, 0.0f, 0.0f, 0.0f);
  SetXmmF32x4(1, 3.0f, 1.0f, 2.0f, 3.0f);
  SetXmmF32x4(3, 10.0f, 20.0f, 30.0f, 40.0f);
  SetXmmF32x4(4, 1.5f, 2.5f, 3.5f, 4.5f);
  SetXmmF32x4(5, 5.0f, 6.0f, 7.0f, 8.0f);
  SetXmmF32x4(7, 9.0f, 11.0f, 12.0f, 13.0f);
  SetXmmF32x4(9, 4.0f, 0.0f, 0.0f, 0.0f);

  Env.RunGuest({
    0xc5, 0x78, 0x28, 0xd5,       // vmovaps xmm10, xmm5
    0xc4, 0x62, 0x31, 0xb9, 0xd1, // vfmadd231ss xmm10, xmm9, xmm1  -> xmm10[0] = 4*3 + 5 = 17, [1..3] = 6,7,8
    0xc5, 0xf8, 0x28, 0xef,       // vmovaps xmm5, xmm7             -> old xmm7 = (9,11,12,13)
    0xc5, 0xaa, 0x59, 0xf8,       // vmulss xmm7, xmm10, xmm0       -> xmm7[0] = 17*2 = 34, [1..3] = 6,7,8
    0xc4, 0xe2, 0x29, 0xbd, 0xec, // vfnmadd231ss xmm5, xmm10, xmm4 -> xmm5[0] = -17*1.5 + 9 = -16.5, [1..3] = 11,12,13
    0xc5, 0xe0, 0x5c, 0xf4,       // vsubps xmm6, xmm3, xmm4        -> (8.5, 17.5, 26.5, 35.5)
    0xc4, 0xe2, 0x51, 0xa8, 0xf4, // vfmadd213ps xmm6, xmm5, xmm4   -> xmm6 = xmm5 * xmm6 + xmm4
    0xc5, 0xc8, 0xc6, 0xf6, 0x00, // vshufps xmm6, xmm6, xmm6, 0    -> broadcast lane 0 of xmm6
    0xc5, 0xc8, 0x58, 0xc4,       // vaddps xmm0, xmm6, xmm4        -> lane0 + xmm4
    0xc3,                         // ret
  });

  CHECK(GetXmmF32(10, 0) == 17.0f);
  CHECK(GetXmmF32(10, 1) == 6.0f);
  CHECK(GetXmmF32(10, 2) == 7.0f);
  CHECK(GetXmmF32(10, 3) == 8.0f);
  CHECK(GetXmmF32(7, 0) == 34.0f);
  CHECK(GetXmmF32(5, 0) == -16.5f);
  CHECK(GetXmmF32(5, 1) == 11.0f);
  const float ExpectedLane0 = (-16.5f) * 8.5f + 1.5f;
  CHECK(GetXmmF32(6, 0) == ExpectedLane0);
  CHECK(GetXmmF32(6, 3) == ExpectedLane0);
  CHECK(GetXmmF32(0, 0) == ExpectedLane0 + 1.5f);
  CHECK(GetXmmF32(0, 1) == ExpectedLane0 + 2.5f);
}
#endif
