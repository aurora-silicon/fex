// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"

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

struct DisasmCapture {
  fextl::vector<fextl::string> Lines;
  void Reset() {
    Lines.clear();
  }
};

DisasmCapture* ActiveCapture = nullptr;

void CaptureMsgHandler(LogMan::DebugLevels, char const* Message) {
  if (ActiveCapture && Message) {
    ActiveCapture->Lines.emplace_back(Message);
  }
}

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

    ActiveCapture = &Capture;
    LogMan::Msg::InstallHandler(CaptureMsgHandler);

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

    CodeBuf = mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~JITCompileEnv() {
    ActiveCapture = nullptr;
    LogMan::Msg::InstallHandler(nullptr);
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      munmap(CodeBuf, CodeBufSize);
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
    Capture.Reset();
    CTX->CompileRIP(Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};

size_t CountContaining(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find(Needle) != std::string::npos) {
      ++Count;
    }
  }
  return Count;
}

} // namespace

TEST_CASE("VectorFolds - Peels VDupElement(i64, VExtr/VZip/VZip2) into indexed FMA/mul") {
  JITCompileEnv Env;

  // Classic 4x4 matrix-vector broadcast pattern (as emitted by MSVC/Clang SSE2/AVX):
  //   vunpcklps xmm3, xmm2, xmm2  (c5 e8 14 da)  -> {x2[0], x2[0], x2[1], x2[1]}
  //   vmovddup  xmm4, xmm3        (c5 fb 12 e3)  -> dup.2d lane 0 = {x2[0], x2[0], x2[0], x2[0]}
  //   vfmadd231ps xmm0, xmm1, xmm4 (c4 e2 71 b8 c4)
  //   vpshufd   xmm5, xmm3, 0xee  (c5 f9 70 eb ee) -> dup.2d lane 1 = {x2[1], x2[1], x2[1], x2[1]}
  //   vfmadd231ps xmm0, xmm6, xmm5 (c4 e2 49 b8 c5)
  //   ud2 (0f 0b)
  const auto Lines = Env.CompileBytes({
    0xc5, 0xe8, 0x14, 0xda,       // vunpcklps xmm3, xmm2, xmm2
    0xc5, 0xfb, 0x12, 0xe3,       // vmovddup  xmm4, xmm3
    0xc4, 0xe2, 0x71, 0xb8, 0xc4, // vfmadd231ps xmm0, xmm1, xmm4
    0xc5, 0xf9, 0x70, 0xeb, 0xee, // vpshufd   xmm5, xmm3, 0xee
    0xc4, 0xe2, 0x49, 0xb8, 0xc5, // vfmadd231ps xmm0, xmm6, xmm5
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

  // Upper lanes via vunpckhps + vmovddup / vpshufd 0xee (lanes 2 and 3).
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
