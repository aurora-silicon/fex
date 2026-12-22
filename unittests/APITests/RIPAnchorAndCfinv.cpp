// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Addressing.h"
#include "Interface/IR/IREmitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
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

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  JITTestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    // The carry-sinking checks require the FlagM CFINV instruction.
    HostFeatures.SupportsFlagM = true;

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

  ~JITTestEnv() {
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
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};
} // namespace

TEST_CASE("RIPAnchorAndCfinv - 4KB RIP-relative page anchor reuses base across nearby global/IAT loads") {
  RequireDisassembly();
  JITTestEnv Env;
  // CodeBuf is page-aligned (0x...000).
  // 0x00: 48 8B 05 09 01 05 00   mov rax, [rip + 0x50109]  -> target page +0x50000, residual 0x110
  // 0x07: 48 8B 0D 0A 01 05 00   mov rcx, [rip + 0x5010A]  -> target page +0x50000, residual 0x118
  // 0x0E: 48 8B 15 1B 01 05 00   mov rdx, [rip + 0x5011B]  -> target page +0x50000, residual 0x130
  // 0x15: C3                     ret
  const auto Lines = Env.CompileBytes({
    0x48, 0x8B, 0x05, 0x09, 0x01, 0x05, 0x00,
    0x48, 0x8B, 0x0D, 0x0A, 0x01, 0x05, 0x00,
    0x48, 0x8B, 0x15, 0x1B, 0x01, 0x05, 0x00,
    0xC3,
  });

  // Only one 48-bit address materialization (<= 2 movk instructions) should be emitted for all 3 loads
  // instead of 3 separate mov/movk/movk sequences (6 movk instructions).
  CHECK(CountContaining(Lines, "movk ") <= 2);
  CHECK(CountContaining(Lines, "#272]") == 1); // 0x110
  CHECK(CountContaining(Lines, "#280]") == 1); // 0x118
  CHECK(CountContaining(Lines, "#304]") == 1); // 0x130
}

TEST_CASE("RIPAnchorAndCfinv - SinkCarryInvert moves cfinv out of hot loop/branch into cold exit") {
  RequireDisassembly();
  JITTestEnv Env;

  // Hot loop with ADD (uninverted CF) -> JNE back-edge (kills CF) vs cold RET exit (CF live):
  // 0x0: 83 C0 01   add eax, 1
  // 0x3: 75 FB      jne -5 -> 0x0
  // 0x5: C3         ret
  const auto LoopLines = Env.CompileBytes({
    0x83, 0xC0, 0x01,
    0x75, 0xFB,
    0xC3,
  });

  const auto BneIdx = FindFirstContaining(LoopLines, "b.ne ");
  const auto CfinvIdx = FindFirstContaining(LoopLines, "cfinv");
  REQUIRE(BneIdx.has_value());
  REQUIRE(CfinvIdx.has_value());
  // cfinv must be sunk AFTER b.ne (into the cold exit block), not executed inside the hot loop.
  CHECK(*CfinvIdx > *BneIdx);

  // Hot straight-line ADD -> JZ far external exit (CF live) vs fallthrough ADD (kills CF):
  // 0x0: 01 D0                  add eax, edx
  // 0x2: 0F 84 00 00 01 00      jz +0x10000 (external exit)
  // 0x8: 83 C0 01               add eax, 1
  // 0xB: C3                     ret
  const auto BranchLines = Env.CompileBytes({
    0x01, 0xD0,
    0x0F, 0x84, 0x00, 0x00, 0x01, 0x00,
    0x83, 0xC0, 0x01,
    0xC3,
  });

  const auto BeqIdx = FindFirstContaining(BranchLines, "b.eq ");
  REQUIRE(BeqIdx.has_value());
  // No cfinv may precede the hot-path b.eq branch.
  CHECK(FindFirstContaining(BranchLines, "cfinv").value_or(BranchLines.size()) > *BeqIdx);
}
