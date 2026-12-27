// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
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

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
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

struct CodeBuilder {
  fextl::vector<uint8_t> Bytes;

  size_t Pos() const {
    return Bytes.size();
  }

  void Emit(std::initializer_list<uint8_t> Data) {
    Bytes.insert(Bytes.end(), Data.begin(), Data.end());
  }

  size_t EmitJcc8Placeholder(uint8_t Opcode) {
    Bytes.push_back(Opcode);
    const size_t PatchPos = Bytes.size();
    Bytes.push_back(0);
    return PatchPos;
  }

  void PatchRel8(size_t PatchPos, size_t TargetPos) {
    const intptr_t Rel = static_cast<intptr_t>(TargetPos) - static_cast<intptr_t>(PatchPos + 1);
    REQUIRE(Rel >= -128);
    REQUIRE(Rel <= 127);
    Bytes[PatchPos] = static_cast<uint8_t>(static_cast<int8_t>(Rel));
  }

  void EmitJcc8Back(uint8_t Opcode, size_t TargetPos) {
    const size_t PatchPos = EmitJcc8Placeholder(Opcode);
    PatchRel8(PatchPos, TargetPos);
  }
};

size_t CountSubstring(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find(Needle) != fextl::string::npos) {
      ++Count;
    }
  }
  return Count;
}

size_t CountMnemonic(const fextl::vector<fextl::string>& Lines, std::string_view Mnemonic) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    std::string_view SV(Line);
    // Skip leading address / whitespace if present and check word token.
    size_t Start = 0;
    while (Start < SV.size() && (SV[Start] == ' ' || SV[Start] == '\t')) {
      ++Start;
    }
    SV.remove_prefix(Start);
    if (SV.starts_with(Mnemonic) && (SV.size() == Mnemonic.size() || SV[Mnemonic.size()] == ' ' || SV[Mnemonic.size()] == '\t')) {
      ++Count;
    }
  }
  return Count;
}

fextl::vector<fextl::string> LinesBefore(const fextl::vector<fextl::string>& Lines, std::string_view Marker) {
  fextl::vector<fextl::string> Out;
  for (const auto& Line : Lines) {
    if (Line.find(Marker) != fextl::string::npos) {
      break;
    }
    Out.push_back(Line);
  }
  return Out;
}

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  fextl::vector<fextl::string> Body;
  for (const auto& Line : Lines) {
    if (Line.find("ldr x20, [x8], #8") != fextl::string::npos || Line.find("ldp x0, x1, [x25], #16") != fextl::string::npos) {
      break;
    }
    Body.push_back(Line);
  }
  return Body;
}

fextl::string JoinLines(const fextl::vector<fextl::string>& Lines) {
  fextl::string Out;
  for (const auto& L : Lines) {
    Out += L;
    Out += '\n';
  }
  return Out;
}

struct DisasmEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 8192;

  DisasmEnv(bool ReducedPrecision, bool DisableOpt = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsFlagM = true;
    HostFeatures.SupportsFlagM2 = true;
    HostFeatures.SupportsAPFLG = false;
    HostFeatures.SupportsHardwareTSO = true;
    HostFeatures.ProcessFeatures.SupportsAVX = 0;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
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

    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~DisasmEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  fextl::vector<fextl::string> Compile(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
    Capture.Lines.clear();
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
struct ExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 16 * 1024;

  ExecEnv(bool ReducedPrecision, bool DisableOpt) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.ProcessFeatures.SupportsAVX = 0;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    Features.SVEVectorLengthInBytes = 0;
#ifdef VIXL_SIMULATOR
    Features.SupportsFlagM = true;
    Features.SupportsFlagM2 = true;
    Features.SupportsAPFLG = false;
#endif

    CodeMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~ExecEnv() {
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
      FEXCore::Allocator::munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataMem, DataSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t EmitCode(size_t SlotIdx, const fextl::vector<uint8_t>& Bytes) {
    constexpr size_t Stride = 256;
    REQUIRE(Bytes.size() <= Stride);
    REQUIRE((SlotIdx + 1) * Stride < CodeSize - 64);
    uint8_t* Dst = CodeMem + SlotIdx * Stride;
    std::memset(Dst, 0xCC, Stride);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  void ResetState(uint8_t Top = 0, uint8_t FTW = 0, uint16_t FCW = 0x037F) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));
    std::memset(State.xmm.sse.data, 0, sizeof(State.xmm.sse.data));
    std::memset(State.mm, 0, sizeof(State.mm));
    State.FCW = FCW;
    State.AbridgedFTW = FTW;
    State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = Top & 7U;
    State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;

    const uint64_t SP = reinterpret_cast<uint64_t>(DataMem + 8192);
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    State.gregs[FEXCore::X86State::REG_RSP] = SP;
    State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void Execute(uint64_t EntryRIP) {
    const uint64_t ExpectedSP = Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] + 8;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, 0x202U);
    Thread->CurrentFrame->State.rip = EntryRIP;
    CTX->ExecuteThread(Thread);
    REQUIRE(Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] == ExpectedSP);
  }
};
#endif

} // namespace

TEST_CASE("Lane131 - X87/X87F64 fldz dedup, fxam valid-slot elision, fnstsw KnownTop==0, fnstenv/fnsave") {
  // 1a. Repeated fldz in F64 reuses a single zero vector constant.
  // fldz; fldz; faddp st1, st0; fld dword [rdi]; faddp st1, st0; fstp dword [rsi]; ret
  const fextl::vector<uint8_t> kFldzDedup = {
    0xD9, 0xEE, // fldz
    0xD9, 0xEE, // fldz
    0xDE, 0xC1, // faddp st1, st0
    0xD9, 0x07, // fld dword [rdi]
    0xDE, 0xC1, // faddp st1, st0
    0xD9, 0x1E, // fstp dword [rsi]
    0xC3,       // ret
  };

  // 1b. fxam on a slot pushed in the same block skips AbridgedFTW tag check.
  // fld dword [rdi]; fxam; fnstsw ax; fstp st0; ret
  const fextl::vector<uint8_t> kFxamValid = {
    0xD9, 0x07, // fld dword [rdi]
    0xD9, 0xE5, // fxam
    0xDF, 0xE0, // fnstsw ax
    0xDD, 0xD8, // fstp st0
    0xC3,       // ret
  };

  // Negative fxam: unknown/empty st(0) MUST still load AbridgedFTW and classify empty.
  // fxam; fnstsw ax; ret
  const fextl::vector<uint8_t> kFxamUnknown = {
    0xD9, 0xE5, // fxam
    0xDF, 0xE0, // fnstsw ax
    0xC3,       // ret
  };

  // 1c. fninit + fld + fcomp leaves KnownTop == 0 at fnstsw ax -> skips mov #0 before lsl.
  // fninit; fld dword [rdi]; fcomp dword [rsi]; fnstsw ax; ret
  const fextl::vector<uint8_t> kFnstswTopZero = {
    0xDB, 0xE3, // fninit
    0xD9, 0x07, // fld dword [rdi]
    0xD8, 0x1E, // fcomp dword [rsi]
    0xDF, 0xE0, // fnstsw ax
    0xC3,       // ret
  };

  // 1d. 32-bit fldcw + fnstenv with dirty upper 16 bits in source word, plus 16-bit fnstenv and fnsave.
  // fldcw [rdi]; fnstenv [rsi]; ret
  const fextl::vector<uint8_t> kFnstenv32 = {
    0xD9, 0x2F, // fldcw [rdi]
    0xD9, 0x36, // fnstenv [rsi]
    0xC3,       // ret
  };
  // fldcw [rdi]; data16 fnstenv [rsi]; ret
  const fextl::vector<uint8_t> kFnstenv16 = {
    0xD9, 0x2F,       // fldcw [rdi]
    0x66, 0xD9, 0x36, // data16 fnstenv [rsi]
    0xC3,             // ret
  };
  // fldcw [rdi]; fnsave [rsi]; ret
  const fextl::vector<uint8_t> kFnsave32 = {
    0xD9, 0x2F, // fldcw [rdi]
    0xDD, 0x36, // fnsave [rsi]
    0xC3,       // ret
  };

  {
    DisasmEnv EnvF64(true);
    const auto FldzAsm = EnvF64.Compile(kFldzDedup);
    INFO(JoinLines(FldzAsm));
    CHECK(CountSubstring(FldzAsm, "movi") <= 1);

    const auto FxamAsm = EnvF64.Compile(kFxamValid);
    INFO(JoinLines(FxamAsm));
    CHECK(CountSubstring(LinesBefore(FxamAsm, "bfxil"), "#1202") == 0);

    const auto FxamUnkAsm = EnvF64.Compile(kFxamUnknown);
    INFO(JoinLines(FxamUnkAsm));
    CHECK(CountSubstring(LinesBefore(FxamUnkAsm, "bfxil"), "#1202") >= 1);

    const auto FnswAsm = EnvF64.Compile(kFnstswTopZero);
    INFO(JoinLines(FnswAsm));
    CHECK(CountSubstring(FnswAsm, "lsl ") >= 1);
  }

  {
    DisasmEnv EnvF80(false);
    const auto FxamF80Asm = EnvF80.Compile(kFxamValid);
    INFO(JoinLines(FxamF80Asm));
    CHECK(CountSubstring(LinesBefore(FxamF80Asm, "bfxil"), "#1202") == 0);
  }

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
  // Helper: architectural x87 FXAM C3/C2/C1/C0 bits (mask 0x4700) for a finite/Inf/NaN/zero/subnormal float.
  auto ExpectedFxamFlags = [](uint32_t Bits) -> uint16_t {
    const uint16_t SignC1 = (Bits >> 31) ? 0x0200U : 0x0000U;
    const uint32_t Exp = (Bits >> 23) & 0xFFU;
    const uint32_t Frac = Bits & 0x007FFFFFU;
    if (Exp == 0xFFU) {
      return SignC1 | (Frac == 0 ? 0x0500U : 0x0100U); // Inf: C2=1,C0=1; NaN: C0=1
    }
    if (Exp == 0U) {
      // Subnormal float32 becomes normal when widened to f64/f80 on fld dword!
      return SignC1 | (Frac == 0 ? 0x4000U : 0x0400U); // Zero: C3=1; Normal: C2=1
    }
    return SignC1 | 0x0400U; // Normal: C2=1
  };

  for (bool ReducedPrecision : {true, false}) {
    ExecEnv Opt(ReducedPrecision, false);

    const uint64_t OptFxam = Opt.EmitCode(0, kFxamValid);
    const uint64_t OptFxamUnk = Opt.EmitCode(1, kFxamUnknown);
    const uint64_t OptFnsw = Opt.EmitCode(2, kFnstswTopZero);
    const uint64_t OptEnv32 = Opt.EmitCode(3, kFnstenv32);
    const uint64_t OptEnv16 = Opt.EmitCode(4, kFnstenv16);
    const uint64_t OptSave32 = Opt.EmitCode(5, kFnsave32);

    const std::array<uint32_t, 10> FxamVals = {
      0x00000000U, // +0.0
      0x80000000U, // -0.0
      0x3FC00000U, // +1.5
      0xBFC00000U, // -1.5
      0x7F800000U, // +Inf
      0xFF800000U, // -Inf
      0x7FC01234U, // +QNaN
      0xFFC01234U, // -QNaN
      0x00000001U, // +subnormal (normal in f64/f80)
      0x80000001U, // -subnormal (normal in f64/f80)
    };
    for (uint32_t Bits : FxamVals) {
      Opt.ResetState(3, 0x00);
      std::memcpy(Opt.DataMem, &Bits, 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Execute(OptFxam);
      const uint16_t FSW = static_cast<uint16_t>(Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFFFU);
      CHECK((FSW & 0x4700U) == ExpectedFxamFlags(Bits));
      CHECK(((FSW >> 11) & 7U) == 2U);                                                        // pushed from TOP=3 -> TOP=2 at fxam/fnstsw
      CHECK(Opt.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 3U); // popped back to 3
    }

    // Empty-slot fxam must report C3=1, C2=0, C0=1 (0x4100).
    Opt.ResetState(0, 0x00);
    Opt.Execute(OptFxamUnk);
    CHECK((Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0x4500U) == 0x4100U);

    // fnstsw KnownTop == 0 for <, >, ==, unordered.
    const std::array<std::tuple<uint32_t, uint32_t, uint16_t>, 4> CmpPairs = {{
      {0x3F800000U, 0x40000000U, 0x0100U}, // 1.0 < 2.0 -> C0=1
      {0x40400000U, 0x40000000U, 0x0000U}, // 3.0 > 2.0 -> all 0
      {0x40000000U, 0x40000000U, 0x4000U}, // 2.0 == 2.0 -> C3=1
      {0x7FC00000U, 0x40000000U, 0x4500U}, // NaN ? 2.0 -> C3=1, C2=1, C0=1
    }};
    for (auto [A, B, ExpFlags] : CmpPairs) {
      Opt.ResetState(3, 0xFF);
      std::memcpy(Opt.DataMem, &A, 4);
      std::memcpy(Opt.DataMem + 8, &B, 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
      Opt.Execute(OptFnsw);
      const uint16_t FSW = static_cast<uint16_t>(Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFFFU);
      CHECK((FSW & 0x4500U) == ExpFlags);
      CHECK((FSW & 0x3800U) == 0U);
    }

    // fnstenv 32-bit, fnstenv 16-bit, and fnsave 32-bit with dirty upper 16 bits in source FCW dword.
    const uint32_t DirtyFCW = 0xFFFF0F7FU;
    {
      Opt.ResetState(2, 0x05);
      std::memset(Opt.DataMem + 64, 0xA5, 28);
      std::memcpy(Opt.DataMem, &DirtyFCW, 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 64);
      Opt.Execute(OptEnv32);
      uint32_t Env[7] {};
      std::memcpy(Env, Opt.DataMem + 64, 28);
      CHECK(Env[0] == 0x00000F7FU); // upper 16 bits masked to 0
      CHECK((Env[1] & 0xFFFFU) == (2U << 11));
      CHECK(Env[3] == 0U); // FIP
      CHECK(Env[4] == 0U); // CS/Opcode
      CHECK(Env[5] == 0U); // Data offset
      CHECK(Env[6] == 0U); // Data selector
    }
    {
      Opt.ResetState(2, 0x05);
      std::memset(Opt.DataMem + 64, 0xA5, 14);
      std::memcpy(Opt.DataMem, &DirtyFCW, 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 64);
      Opt.Execute(OptEnv16);
      uint16_t Env16[7] {};
      std::memcpy(Env16, Opt.DataMem + 64, 14);
      CHECK(Env16[0] == 0x0F7FU);
      CHECK(Env16[1] == static_cast<uint16_t>(2U << 11));
      CHECK(Env16[3] == 0U);
      CHECK(Env16[4] == 0U);
      CHECK(Env16[5] == 0U);
      CHECK(Env16[6] == 0U);
    }
    {
      Opt.ResetState(2, 0x05);
      std::memset(Opt.DataMem + 64, 0xA5, 108);
      std::memcpy(Opt.DataMem, &DirtyFCW, 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 64);
      Opt.Execute(OptSave32);
      uint32_t Env[7] {};
      std::memcpy(Env, Opt.DataMem + 64, 28);
      CHECK(Env[0] == 0x00000F7FU);
      CHECK((Env[1] & 0xFFFFU) == (2U << 11));
      CHECK(Env[3] == 0U);
      CHECK(Env[4] == 0U);
      CHECK(Env[5] == 0U);
      CHECK(Env[6] == 0U);
      // fnsave reinitializes x87 state after saving.
      CHECK(Opt.Thread->CurrentFrame->State.FCW == 0x037FU);
      CHECK(Opt.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 0U);
      CHECK(Opt.Thread->CurrentFrame->State.AbridgedFTW == 0U);
    }
  }
#endif
}

TEST_CASE("Lane131 - x87 F32 fchs/fabs, fcmov, fild32/16, and square+0.0 fold") {
  // 2a. fld f32; fchs; fmul dword [rsi]; fstp dword [rdx]; ret
  const fextl::vector<uint8_t> kFchsMul = {
    0xD9, 0x07, // fld dword [rdi]
    0xD9, 0xE0, // fchs
    0xD8, 0x0E, // fmul dword [rsi]
    0xD9, 0x1A, // fstp dword [rdx]
    0xC3,       // ret
  };

  // 2b. Shared-slot fchs + fmul (Oblivion Block2 idiom).
  // fld dword [rdi]; fld st0; fchs; fld dword [rsi]; fmulp st1, st0; fstp dword [rdx]; fstp dword [rcx]; ret
  const fextl::vector<uint8_t> kSharedFchsMul = {
    0xD9, 0x07, // fld dword [rdi]
    0xD9, 0xC0, // fld st0
    0xD9, 0xE0, // fchs
    0xD9, 0x06, // fld dword [rsi]
    0xDE, 0xC9, // fmulp st1, st0
    0xD9, 0x1A, // fstp dword [rdx]
    0xD9, 0x19, // fstp dword [rcx]
    0xC3,       // ret
  };

  // 2c-1. HalfLife Block2 idiom: fabs; fabs; fucomi; fcmovbe; fstp st1; fstp f32.
  const fextl::vector<uint8_t> kFabsFcmovbe = {
    0xD9, 0x07, // fld dword [rdi]
    0xD9, 0xE1, // fabs
    0xD9, 0x06, // fld dword [rsi]
    0xD9, 0xE1, // fabs
    0xDB, 0xE9, // fucomi st0, st1
    0xDA, 0xD1, // fcmovbe st0, st1
    0xDD, 0xD9, // fstp st1
    0xD9, 0x1A, // fstp dword [rdx]
    0xC3,       // ret
  };

  // 2c-2. 2-select JP/JNP fcmovu / fcmovnu fold.
  const fextl::vector<uint8_t> kFcmovu = {
    0xD9, 0x07, // fld dword [rdi]
    0xD9, 0x06, // fld dword [rsi]
    0xDB, 0xE9, // fucomi st0, st1
    0xDA, 0xD9, // fcmovu st0, st1
    0xDD, 0xD9, // fstp st1
    0xD9, 0x1A, // fstp dword [rdx]
    0xC3,       // ret
  };
  const fextl::vector<uint8_t> kFcmovnu = {
    0xD9, 0x07, // fld dword [rdi]
    0xD9, 0x06, // fld dword [rsi]
    0xDB, 0xE9, // fucomi st0, st1
    0xDB, 0xD9, // fcmovnu st0, st1
    0xDD, 0xD9, // fstp st1
    0xD9, 0x1A, // fstp dword [rdx]
    0xC3,       // ret
  };

  // 2d. fild32 -> fstp f32 and fild16 -> fstp f32 (narrow), vs fild64 -> fstp f32 (must NOT narrow).
  const fextl::vector<uint8_t> kFild32Fstp32 = {
    0xDB, 0x07, // fild dword [rdi]
    0xD9, 0x1E, // fstp dword [rsi]
    0xC3,       // ret
  };
  const fextl::vector<uint8_t> kFild16Fstp32 = {
    0xDF, 0x07, // fild word [rdi]
    0xD9, 0x1E, // fstp dword [rsi]
    0xC3,       // ret
  };
  const fextl::vector<uint8_t> kFild64Fstp32 = {
    0xDF, 0x2F, // fild qword [rdi]
    0xD9, 0x1E, // fstp dword [rsi]
    0xC3,       // ret
  };

  // 2e. Negative: chained F64 sum + fchs + fstp f32 must preserve F64 intermediate precision.
  const fextl::vector<uint8_t> kChainedAddFchs = {
    0xD9, 0x07, // fld dword [rdi]
    0xD8, 0x06, // fadd dword [rsi]
    0xD8, 0x02, // fadd dword [rdx]
    0xD9, 0xE0, // fchs
    0xD9, 0x19, // fstp dword [rcx]
    0xC3,       // ret
  };

  // 2f. Exact (x * x) + (+0.0) fold vs negative x + (+0.0) (must NOT fold for arbitrary x due to -0.0).
  const fextl::vector<uint8_t> kSquarePlusZero = {
    0xD9, 0x07, // fld dword [rdi]
    0xD8, 0xC8, // fmul st0, st0
    0xD9, 0xEE, // fldz
    0xDE, 0xC1, // faddp st1, st0
    0xDD, 0x1E, // fstp qword [rsi]
    0xC3,       // ret
  };
  const fextl::vector<uint8_t> kArbitraryPlusZero = {
    0xDD, 0x07, // fld qword [rdi]
    0xD9, 0xEE, // fldz
    0xDE, 0xC1, // faddp st1, st0
    0xDD, 0x1E, // fstp qword [rsi]
    0xC3,       // ret
  };

  {
    DisasmEnv Env(true);

    const auto FchsAsm = Env.Compile(kFchsMul);
    INFO(JoinLines(FchsAsm));
    CHECK(CountMnemonic(FchsAsm, "fcvt") == 0);
    CHECK(CountSubstring(FchsAsm, "fmul s") >= 1);

    const auto SharedAsm = Env.Compile(kSharedFchsMul);
    INFO(JoinLines(SharedAsm));
    CHECK(CountMnemonic(SharedAsm, "fcvt") == 0);

    const auto FcmovbeAsm = Env.Compile(kFabsFcmovbe);
    INFO(JoinLines(FcmovbeAsm));
    CHECK(CountMnemonic(FcmovbeAsm, "fcvt") == 0);
    CHECK(CountSubstring(FcmovbeAsm, "fcsel s") >= 1);

    const auto FcmovuAsm = Env.Compile(kFcmovu);
    INFO(JoinLines(FcmovuAsm));
    CHECK(CountMnemonic(FcmovuAsm, "fcvt") == 0);
    CHECK(CountSubstring(FcmovuAsm, "fcsel s") >= 1);
    CHECK(CountMnemonic(FcmovuAsm, "bsl") == 0);

    const auto Fild32Asm = Env.Compile(kFild32Fstp32);
    INFO(JoinLines(Fild32Asm));
    CHECK(CountMnemonic(Fild32Asm, "fcvt") == 0);
    CHECK(CountSubstring(Fild32Asm, "scvtf s") >= 1);

    const auto Fild16Asm = Env.Compile(kFild16Fstp32);
    INFO(JoinLines(Fild16Asm));
    CHECK(CountMnemonic(Fild16Asm, "fcvt") == 0);
    CHECK(CountSubstring(Fild16Asm, "scvtf s") >= 1);

    // fild64 MUST stay f64 -> fcvt s, d to preserve reduced-precision double rounding.
    const auto Fild64Asm = Env.Compile(kFild64Fstp32);
    INFO(JoinLines(Fild64Asm));
    CHECK(CountSubstring(Fild64Asm, "scvtf d") >= 1);
    CHECK(CountMnemonic(Fild64Asm, "fcvt") >= 1);

    // (x * x) + (+0.0) folds away fadd and movi #0x0.
    const auto SqZeroAsm = Env.Compile(kSquarePlusZero);
    INFO(JoinLines(SqZeroAsm));
    CHECK(CountMnemonic(SqZeroAsm, "fadd") == 0);
    CHECK(CountSubstring(SqZeroAsm, "movi") == 0);

    // Arbitrary x + (+0.0) MUST keep fadd (handles -0.0 + +0.0).
    const auto ArbZeroAsm = Env.Compile(kArbitraryPlusZero);
    INFO(JoinLines(ArbZeroAsm));
    CHECK(CountMnemonic(ArbZeroAsm, "fadd") >= 1);
  }

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
  ExecEnv Opt(true, false);

  const uint64_t OptFchsMul = Opt.EmitCode(0, kFchsMul);
  const uint64_t OptShared = Opt.EmitCode(1, kSharedFchsMul);
  const uint64_t OptFcmovbe = Opt.EmitCode(2, kFabsFcmovbe);
  const uint64_t OptFcmovu = Opt.EmitCode(3, kFcmovu);
  const uint64_t OptFcmovnu = Opt.EmitCode(4, kFcmovnu);
  const uint64_t OptFild32 = Opt.EmitCode(5, kFild32Fstp32);
  const uint64_t OptFild16 = Opt.EmitCode(6, kFild16Fstp32);
  const uint64_t OptFild64 = Opt.EmitCode(7, kFild64Fstp32);
  const uint64_t OptChain = Opt.EmitCode(8, kChainedAddFchs);
  const uint64_t OptSqZero = Opt.EmitCode(9, kSquarePlusZero);
  const uint64_t OptArbZero = Opt.EmitCode(10, kArbitraryPlusZero);

  auto CheckF32Exact = [](uint32_t A, uint32_t B) {
    const bool NaNA = ((A & 0x7F800000U) == 0x7F800000U) && ((A & 0x007FFFFFU) != 0);
    const bool NaNB = ((B & 0x7F800000U) == 0x7F800000U) && ((B & 0x007FFFFFU) != 0);
    if (NaNA && NaNB) {
      CHECK(NaNA == NaNB);
    } else {
      CHECK(A == B);
    }
  };
  auto CheckF64Exact = [](uint64_t A, uint64_t B) {
    const bool NaNA = ((A & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((A & 0x000FFFFFFFFFFFFFULL) != 0);
    const bool NaNB = ((B & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) && ((B & 0x000FFFFFFFFFFFFFULL) != 0);
    if (NaNA && NaNB) {
      CHECK(NaNA == NaNB);
    } else {
      CHECK(A == B);
    }
  };

  const std::array<uint32_t, 12> EdgeF32 = {
    0x00000000U, // +0.0
    0x80000000U, // -0.0
    0x3F800000U, // +1.0
    0xBFC00000U, // -1.5
    0x40500000U, // +3.25
    0x00000001U, // +min subnormal
    0x80000001U, // -min subnormal
    0x7F7FFFFFU, // +FLT_MAX
    0x7F800000U, // +Inf
    0xFF800000U, // -Inf
    0x7FC01234U, // +QNaN
    0x7F801234U, // +SNaN
  };

  for (size_t i = 0; i < EdgeF32.size(); ++i) {
    const uint32_t ABits = EdgeF32[i];
    const uint32_t BBits = EdgeF32[(i * 5 + 3) % EdgeF32.size()];
    const float FA = std::bit_cast<float>(ABits);
    const float FB = std::bit_cast<float>(BBits);
    const double DA = static_cast<double>(FA);
    const double DB = static_cast<double>(FB);

    auto Run2 = [&](uint64_t Fn) -> std::pair<uint32_t, uint32_t> {
      Opt.ResetState();
      std::memcpy(Opt.DataMem, &ABits, 4);
      std::memcpy(Opt.DataMem + 4, &BBits, 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 4);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Opt.DataMem + 12);
      Opt.Execute(Fn);
      uint32_t Out0 = 0, Out1 = 0;
      std::memcpy(&Out0, Opt.DataMem + 8, 4);
      std::memcpy(&Out1, Opt.DataMem + 12, 4);
      return {Out0, Out1};
    };

    // fchs; fmul -> float((-double(A)) * double(B))
    {
      const auto [Out0, _] = Run2(OptFchsMul);
      const float RefF = static_cast<float>((-DA) * DB);
      CheckF32Exact(Out0, std::bit_cast<uint32_t>(RefF));
    }
    // shared slot: Out0 = (-A)*B, Out1 = A
    {
      const auto [Out0, Out1] = Run2(OptShared);
      const float RefF = static_cast<float>((-DA) * DB);
      CheckF32Exact(Out0, std::bit_cast<uint32_t>(RefF));
      CheckF32Exact(Out1, ABits);
    }
    // fabs; fabs; fucomi st0(|B|), st1(|A|); fcmovbe st0, st1 -> (|B| <= |A| || unordered) ? |A| : |B|
    {
      const auto [Out0, _] = Run2(OptFcmovbe);
      const double AbsA = std::fabs(DA);
      const double AbsB = std::fabs(DB);
      const bool Unord = std::isnan(AbsA) || std::isnan(AbsB);
      const float RefF = static_cast<float>((Unord || AbsB <= AbsA) ? AbsA : AbsB);
      CheckF32Exact(Out0, std::bit_cast<uint32_t>(RefF));
    }
    // fucomi st0(B), st1(A); fcmovu st0, st1 -> unordered ? A : B
    {
      const auto [Out0, _] = Run2(OptFcmovu);
      const bool Unord = std::isnan(DA) || std::isnan(DB);
      const float RefF = static_cast<float>(Unord ? DA : DB);
      CheckF32Exact(Out0, std::bit_cast<uint32_t>(RefF));
    }
    // fucomi st0(B), st1(A); fcmovnu st0, st1 -> ordered ? A : B
    {
      const auto [Out0, _] = Run2(OptFcmovnu);
      const bool Unord = std::isnan(DA) || std::isnan(DB);
      const float RefF = static_cast<float>(!Unord ? DA : DB);
      CheckF32Exact(Out0, std::bit_cast<uint32_t>(RefF));
    }
  }

  // fild32/16 across supported rounding modes + fild64 double-rounding witness.
  // Note: VIXL simulator only supports ties-to-even (SetRoundingMode is a no-op under VIXL);
  // native ARM64 runs all four IEEE-754 rounding modes.
#ifdef VIXL_SIMULATOR
  const std::array<std::pair<uint16_t, int>, 1> AllModes = {{
    {0x037F, FE_TONEAREST},
  }};
#else
  const std::array<std::pair<uint16_t, int>, 4> AllModes = {{
    {0x037F, FE_TONEAREST},
    {0x077F, FE_DOWNWARD},
    {0x0B7F, FE_UPWARD},
    {0x0F7F, FE_TOWARDZERO},
  }};
#endif
  const std::array<int32_t, 10> Int32Vals = {
    0, 1, -1, 16777216, 16777217, 16777218, -16777217, 0x7FFFFFFF, static_cast<int32_t>(0x80000000U), 123456789};
  const std::array<int16_t, 6> Int16Vals = {0, 1, -1, 32767, -32768, -12345};
  const int SavedRound = std::fegetround();
  for (auto [FCW, HostMode] : AllModes) {
    // Load the FCW via `fldcw` inside the guest so FPCR rounding matches FCW cleanly.
    // Build a tiny prologue: `fldcw [rdx]; jmp ...`? Simpler: set HostMode around C++ reference,
    // and test default RN in guest (FCW=0x037F) + explicit `fldcw` prefix for non-RN modes.
    fextl::vector<uint8_t> Fild32WithCW = {0xD9, 0x2A, 0xDB, 0x07,
                                           0xD9, 0x1E, 0xC3}; // fldcw [rdx]; fild dword [rdi]; fstp dword [rsi]; ret
    fextl::vector<uint8_t> Fild16WithCW = {0xD9, 0x2A, 0xDF, 0x07, 0xD9, 0x1E, 0xC3}; // fldcw [rdx]; fild word [rdi]; fstp dword [rsi]; ret
    fextl::vector<uint8_t> Fild64WithCW = {0xD9, 0x2A, 0xDF, 0x2F,
                                           0xD9, 0x1E, 0xC3}; // fldcw [rdx]; fild qword [rdi]; fstp dword [rsi]; ret
    fextl::vector<uint8_t> SqZeroWithCW = {0xD9, 0x2A, 0xD9, 0x07, 0xD8, 0xC8, 0xD9, 0xEE, 0xDE, 0xC1, 0xDD, 0x1E, 0xC3};
    fextl::vector<uint8_t> ArbZeroWithCW = {0xD9, 0x2A, 0xDD, 0x07, 0xD9, 0xEE, 0xDE, 0xC1, 0xDD, 0x1E, 0xC3};
    const uint64_t Fn32 = (FCW == 0x037F) ? OptFild32 : Opt.EmitCode(11, Fild32WithCW);
    const uint64_t Fn16 = (FCW == 0x037F) ? OptFild16 : Opt.EmitCode(12, Fild16WithCW);
    const uint64_t Fn64 = (FCW == 0x037F) ? OptFild64 : Opt.EmitCode(13, Fild64WithCW);
    const uint64_t FnSq = (FCW == 0x037F) ? OptSqZero : Opt.EmitCode(14, SqZeroWithCW);
    const uint64_t FnArb = (FCW == 0x037F) ? OptArbZero : Opt.EmitCode(15, ArbZeroWithCW);

    for (int32_t V : Int32Vals) {
      Opt.ResetState();
      std::memcpy(Opt.DataMem, &V, 4);
      std::memcpy(Opt.DataMem + 16, &FCW, 2);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 16);
      Opt.Execute(Fn32);
      uint32_t OptOut = 0;
      std::memcpy(&OptOut, Opt.DataMem + 8, 4);
      std::fesetround(HostMode);
      asm volatile("" ::: "memory");
      volatile int32_t VolV = V;
      volatile double RefD = static_cast<double>(VolV);
      volatile float VolRefF = static_cast<float>(RefD);
      const float RefF = VolRefF;
      asm volatile("" ::: "memory");
      std::fesetround(SavedRound);
      CHECK(OptOut == std::bit_cast<uint32_t>(RefF));
    }
    for (int16_t V : Int16Vals) {
      Opt.ResetState();
      std::memcpy(Opt.DataMem, &V, 2);
      std::memcpy(Opt.DataMem + 16, &FCW, 2);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 16);
      Opt.Execute(Fn16);
      uint32_t OptOut = 0;
      std::memcpy(&OptOut, Opt.DataMem + 8, 4);
      std::fesetround(HostMode);
      asm volatile("" ::: "memory");
      volatile int16_t VolV = V;
      volatile float VolRefF = static_cast<float>(static_cast<double>(VolV));
      const float RefF = VolRefF;
      asm volatile("" ::: "memory");
      std::fesetround(SavedRound);
      CHECK(OptOut == std::bit_cast<uint32_t>(RefF));
    }

    // fild64 double-rounding witness (must match float(double(Witness64)), NOT direct float(Witness64)).
    const int64_t Witness64 = static_cast<int64_t>((1ULL << 53) | (1ULL << 29) | 1ULL);
    Opt.ResetState();
    std::memcpy(Opt.DataMem, &Witness64, 8);
    std::memcpy(Opt.DataMem + 16, &FCW, 2);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 16);
    Opt.Execute(Fn64);
    uint32_t OptOut = 0;
    std::memcpy(&OptOut, Opt.DataMem + 8, 4);
    std::fesetround(HostMode);
    asm volatile("" ::: "memory");
    volatile int64_t VolW = Witness64;
    volatile double RefD64 = static_cast<double>(VolW);
    volatile float VolRefF64 = static_cast<float>(RefD64);
    const float RefF64 = VolRefF64;
    asm volatile("" ::: "memory");
    std::fesetround(SavedRound);
    CHECK(OptOut == std::bit_cast<uint32_t>(RefF64));

    // (x * x) + (+0.0) across all 4 rounding modes including -0.0, subnormals, Inf, NaNs.
    for (uint32_t Bits : EdgeF32) {
      Opt.ResetState();
      std::memcpy(Opt.DataMem, &Bits, 4);
      std::memcpy(Opt.DataMem + 16, &FCW, 2);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 16);
      Opt.Execute(FnSq);
      uint64_t OptD = 0;
      std::memcpy(&OptD, Opt.DataMem + 8, 8);
      std::fesetround(HostMode);
      asm volatile("" ::: "memory");
      volatile double VolX = static_cast<double>(std::bit_cast<float>(Bits));
      volatile double VolProd = VolX * VolX;
      volatile double VolZero = 0.0;
      volatile double VolRefD = VolProd + VolZero;
      const double RefD = VolRefD;
      asm volatile("" ::: "memory");
      std::fesetround(SavedRound);
      CheckF64Exact(OptD, std::bit_cast<uint64_t>(RefD));
    }

    // Negative: (-0.0) + (+0.0) MUST stay +0.0 in RN/RU/RZ and -0.0 in RD.
    const uint64_t NegZero64 = 0x8000000000000000ULL;
    Opt.ResetState();
    std::memcpy(Opt.DataMem, &NegZero64, 8);
    std::memcpy(Opt.DataMem + 16, &FCW, 2);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 16);
    Opt.Execute(FnArb);
    uint64_t OptD = 0;
    std::memcpy(&OptD, Opt.DataMem + 8, 8);
    const uint64_t ExpectedNegZeroSum = (HostMode == FE_DOWNWARD) ? 0x8000000000000000ULL : 0x0000000000000000ULL;
    CHECK(OptD == ExpectedNegZeroSum);
  }
  std::fesetround(SavedRound);

  // Negative: chained F64 sum (16777216.0f + 0.5f + 0.5f) -> fchs -> -16777217.0f (would lose 0.5+0.5 if narrowed to F32).
  {
    const float A = 16777216.0f;
    const float B = 0.5f;
    const float C = 0.5f;
    Opt.ResetState();
    std::memcpy(Opt.DataMem, &A, 4);
    std::memcpy(Opt.DataMem + 4, &B, 4);
    std::memcpy(Opt.DataMem + 8, &C, 4);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 4);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Opt.DataMem + 12);
    Opt.Execute(OptChain);
    uint32_t OptOut = 0;
    std::memcpy(&OptOut, Opt.DataMem + 12, 4);
    const float RefF = static_cast<float>(-((static_cast<double>(A) + static_cast<double>(B)) + static_cast<double>(C)));
    CHECK(OptOut == std::bit_cast<uint32_t>(RefF));
  }
#endif
}

TEST_CASE("Lane131 - x87 guarded loop preheader, exit pinning, and KnownTop propagation") {
  // 3a. Guarded dot-product loop:
  //   fldz
  //   test rcx, rcx
  //   jz exit
  // loop:
  //   fld dword [rdi]
  //   fmul dword [rsi]
  //   faddp st1, st0
  //   add rdi, 4
  //   add rsi, 4
  //   dec rcx
  //   jnz loop
  // exit:
  //   fstp qword [rdx]
  //   ret
  CodeBuilder GuardedLoop;
  GuardedLoop.Emit({0xD9, 0xEE});       // fldz
  GuardedLoop.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzExit = GuardedLoop.EmitJcc8Placeholder(0x74);
  const size_t LoopPos = GuardedLoop.Pos();
  GuardedLoop.Emit({0xD9, 0x07});             // fld dword [rdi]
  GuardedLoop.Emit({0xD8, 0x0E});             // fmul dword [rsi]
  GuardedLoop.Emit({0xDE, 0xC1});             // faddp st1, st0
  GuardedLoop.Emit({0x48, 0x83, 0xC7, 0x04}); // add rdi, 4
  GuardedLoop.Emit({0x48, 0x83, 0xC6, 0x04}); // add rsi, 4
  GuardedLoop.Emit({0x48, 0xFF, 0xC9});       // dec rcx
  GuardedLoop.EmitJcc8Back(0x75, LoopPos);    // jnz loop
  const size_t ExitPos = GuardedLoop.Pos();
  GuardedLoop.PatchRel8(JzExit, ExitPos);
  GuardedLoop.Emit({0xDD, 0x1A}); // fstp qword [rdx]
  GuardedLoop.Emit({0xC3});       // ret

  // 3b. Post-fninit KnownTop across a diamond:
  //   fninit
  //   fld dword [rdi]
  //   test rcx, rcx
  //   jz merge
  //   fadd dword [rsi]
  // merge:
  //   fstp qword [rdx]
  //   ret
  CodeBuilder KnownTopDiamond;
  KnownTopDiamond.Emit({0xDB, 0xE3});       // fninit
  KnownTopDiamond.Emit({0xD9, 0x07});       // fld dword [rdi]
  KnownTopDiamond.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzMerge = KnownTopDiamond.EmitJcc8Placeholder(0x74);
  KnownTopDiamond.Emit({0xD8, 0x06}); // fadd dword [rsi]
  const size_t MergePos = KnownTopDiamond.Pos();
  KnownTopDiamond.PatchRel8(JzMerge, MergePos);
  KnownTopDiamond.Emit({0xDD, 0x1A}); // fstp qword [rdx]
  KnownTopDiamond.Emit({0xC3});       // ret

  // 3a2. Guarded in-place sum loop (no scratch stack push -> PreClearMask == 0):
  //   fldz; test rcx, rcx; jz exit; loop: fadd dword [rdi]; add rdi, 4; dec rcx; jnz loop; exit: fstp qword [rdx]; ret
  CodeBuilder GuardedInPlaceLoop;
  GuardedInPlaceLoop.Emit({0xD9, 0xEE});       // fldz
  GuardedInPlaceLoop.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzInPlaceExit = GuardedInPlaceLoop.EmitJcc8Placeholder(0x74);
  const size_t InPlaceLoopPos = GuardedInPlaceLoop.Pos();
  GuardedInPlaceLoop.Emit({0xD8, 0x07});             // fadd dword [rdi]
  GuardedInPlaceLoop.Emit({0x48, 0x83, 0xC7, 0x04}); // add rdi, 4
  GuardedInPlaceLoop.Emit({0x48, 0xFF, 0xC9});       // dec rcx
  GuardedInPlaceLoop.EmitJcc8Back(0x75, InPlaceLoopPos);
  const size_t InPlaceExitPos = GuardedInPlaceLoop.Pos();
  GuardedInPlaceLoop.PatchRel8(JzInPlaceExit, InPlaceExitPos);
  GuardedInPlaceLoop.Emit({0xDD, 0x1A}); // fstp qword [rdx]
  GuardedInPlaceLoop.Emit({0xC3});       // ret

  {
    DisasmEnv Env(true);
    const auto LoopAsm = Env.Compile(GuardedLoop.Bytes);
    INFO(JoinLines(LoopAsm));
    // Guarded dot loop pushes a scratch slot (PreClearMask != 0), so it synthesizes a dedicated
    // preheader to keep PreClearMask tag elision intact inside the hot loop (at most 2 ldr d outside loop:
    // 1 in synthesized preheader + 1 in unpinned exit).
    CHECK(CountSubstring(LoopAsm, "ldr d") <= 2);
    CHECK(CountSubstring(LoopAsm, "fadd d") >= 1);

    const auto InPlaceAsm = Env.Compile(GuardedInPlaceLoop.Bytes);
    INFO(JoinLines(InPlaceAsm));
    // Guarded in-place loop (PreClearMask == 0) reuses NaturalPreheader + multi-pred exit pinning:
    // zero mm[] reloads (`ldr d`) anywhere across all 3 blocks.
    CHECK(CountSubstring(InPlaceAsm, "ldr d") == 0);
    CHECK(CountSubstring(InPlaceAsm, "fadd d") >= 1);

    const auto DiamondAsm = Env.Compile(KnownTopDiamond.Bytes);
    INFO(JoinLines(DiamondAsm));
    // KnownTop propagates from fninit through both arms and merge -> zero TOP loads (#1051).
    CHECK(CountSubstring(DiamondAsm, "ldrb ") == 0);
  }

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
  ExecEnv Opt(true, false);

  const uint64_t OptLoop = Opt.EmitCode(0, GuardedLoop.Bytes);
  const uint64_t OptDiam = Opt.EmitCode(1, KnownTopDiamond.Bytes);

  std::array<float, 16> VecA {}, VecB {};
  for (size_t i = 0; i < 16; ++i) {
    VecA[i] = static_cast<float>(i + 1) * 0.5f;
    VecB[i] = static_cast<float>(16 - i) * 0.25f;
  }

  for (uint8_t Top = 0; Top < 8; ++Top) {
    for (uint64_t N : {0ULL, 1ULL, 2ULL, 16ULL}) {
      Opt.ResetState(Top, 0x00);
      std::memcpy(Opt.DataMem, VecA.data(), sizeof(VecA));
      std::memcpy(Opt.DataMem + 128, VecB.data(), sizeof(VecB));
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 128);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 256);
      Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = N;
      Opt.Execute(OptLoop);
      uint64_t OptD = 0;
      std::memcpy(&OptD, Opt.DataMem + 256, 8);
      double Expected = 0.0;
      for (uint64_t k = 0; k < N; ++k) {
        Expected += static_cast<double>(VecA[k]) * static_cast<double>(VecB[k]);
      }
      CHECK(OptD == std::bit_cast<uint64_t>(Expected));
      CHECK(Opt.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == Top);
      CHECK(Opt.Thread->CurrentFrame->State.AbridgedFTW == 0U);
    }
  }

  const float X = 2.5f;
  const float Y = 7.25f;
  for (uint64_t TakeAdd : {0ULL, 1ULL}) {
    Opt.ResetState(5, 0xAA);
    std::memcpy(Opt.DataMem, &X, 4);
    std::memcpy(Opt.DataMem + 4, &Y, 4);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Opt.DataMem);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Opt.DataMem + 4);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Opt.DataMem + 8);
    Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = TakeAdd;
    Opt.Execute(OptDiam);
    uint64_t OptD = 0;
    std::memcpy(&OptD, Opt.DataMem + 8, 8);
    const double Expected = TakeAdd ? (static_cast<double>(X) + static_cast<double>(Y)) : static_cast<double>(X);
    CHECK(OptD == std::bit_cast<uint64_t>(Expected));
    CHECK(Opt.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 0);
    CHECK(Opt.Thread->CurrentFrame->State.AbridgedFTW == 0);
  }
#endif
}

TEST_CASE("Lane131 - PartialReg Bfi->Lshl/And, Pattern1 Lshr bypass, and Pattern3 Bfe/Sbfe bypass") {
  // 4a-1. xor eax, eax; movzx ebx, byte [rdi]; mov ah, bl; ret -> lsl (no bfi)
  const fextl::vector<uint8_t> kZeroMovAhBl = {
    0x31, 0xC0,       // xor eax, eax
    0x0F, 0xB6, 0x1F, // movzx ebx, byte [rdi]
    0x88, 0xDC,       // mov ah, bl
    0xC3,             // ret
  };

  // 4a-2. xor eax, eax; mov ah, bh; ret -> and #0xff00 (no bfi, no lsr)
  const fextl::vector<uint8_t> kZeroMovAhBh = {
    0x31, 0xC0, // xor eax, eax
    0x88, 0xFC, // mov ah, bh
    0xC3,       // ret
  };

  // 4a-3. Negative: xor eax, eax; mov ah, bl; ret with dirty upper RBX (bits [63:8] non-zero).
  // Must NOT fold to bare lsl x0, x1, #8 (would leak upper bits of RBX!).
  const fextl::vector<uint8_t> kZeroMovAhDirtyBl = {
    0x31, 0xC0, // xor eax, eax
    0x88, 0xDC, // mov ah, bl
    0xC3,       // ret
  };

  // 4b. Pattern 1 overwritten StoreRegister(RAX, Bfi) with LSHR consumer (test ah, 0x40).
  // mov ah, bl; test ah, 0x40; setnz cl; xor eax, eax; movzx eax, cl; ret
  const fextl::vector<uint8_t> kPattern1LshrTestAh = {
    0x88, 0xDC,       // mov ah, bl
    0xF6, 0xC4, 0x40, // test ah, 0x40
    0x0F, 0x95, 0xC1, // setnz cl
    0x31, 0xC0,       // xor eax, eax
    0x0F, 0xB6, 0xC1, // movzx eax, cl
    0xC3,             // ret
  };

  // 4c-1. Pattern 3 Bfe bypass across Lshr: mov eax, edi; shr eax, 8; movzx eax, al; xor ecx, ecx; ret -> ubfx (no lsr)
  const fextl::vector<uint8_t> kBfeOverLshr = {
    0x89, 0xF8,       // mov eax, edi
    0xC1, 0xE8, 0x08, // shr eax, 8
    0x0F, 0xB6, 0xC0, // movzx eax, al
    0x31, 0xC9,       // xor ecx, ecx (kills dead shift EFLAGS)
    0xC3,             // ret
  };

  // 4c-2. Pattern 3 Bfe bypass across And: mov eax, edi; and eax, 0xFF00; movzx eax, ah; xor ecx, ecx; ret -> ubfx (no and)
  const fextl::vector<uint8_t> kBfeOverAnd = {
    0x89, 0xF8,                   // mov eax, edi
    0x25, 0x00, 0xFF, 0x00, 0x00, // and eax, 0xFF00
    0x0F, 0xB6, 0xC4,             // movzx eax, ah
    0x31, 0xC9,                   // xor ecx, ecx (kills dead and EFLAGS)
    0xC3,                         // ret
  };

  // 4c-3. Pattern 1/3 Sbfe bypass across Lshl inside a candidate block:
  // mov eax, edi; shl eax, 8; movsx eax, ah; movzx ecx, bl; xor edx, edx; ret -> sxtb (no lsl)
  const fextl::vector<uint8_t> kSbfeOverLshl = {
    0x89, 0xF8,       // mov eax, edi
    0xC1, 0xE0, 0x08, // shl eax, 8
    0x0F, 0xBE, 0xC4, // movsx eax, ah
    0x0F, 0xB6, 0xCB, // movzx ecx, bl (OP_BFE lsb=0 candidate op)
    0x31, 0xD2,       // xor edx, edx (kills dead shift EFLAGS)
    0xC3,             // ret
  };

  // 4c-4. Negative boundary: mov eax, edi; shr eax, 20; movzx eax, ax; ret (20 + 16 = 36 > 32, must NOT fold to ubfx #20, #16!)
  const fextl::vector<uint8_t> kBfeOverLshrBoundary = {
    0x89, 0xF8,       // mov eax, edi
    0xC1, 0xE8, 0x14, // shr eax, 20
    0x0F, 0xB7, 0xC0, // movzx eax, ax
    0xC3,             // ret
  };

  // 4c-5. Negative multi-use Lshr(24): mov eax, edi; shr eax, 24; movzx ecx, al; add eax, ecx; ret
  // Bfe vanishes via KnownZero of Lshr(24) instead of turning into a second ubfx!
  const fextl::vector<uint8_t> kMultiUseLshr24 = {
    0x89, 0xF8,       // mov eax, edi
    0xC1, 0xE8, 0x18, // shr eax, 24
    0x0F, 0xB6, 0xC8, // movzx ecx, al
    0x01, 0xC8,       // add eax, ecx
    0xC3,             // ret
  };

  {
    DisasmEnv Env(true);
    {
      const auto AsmAhBl = BodyBeforeRet(Env.Compile(kZeroMovAhBl));
      INFO(JoinLines(AsmAhBl));
      CHECK(CountMnemonic(AsmAhBl, "bfi") == 0);
      CHECK(CountMnemonic(AsmAhBl, "lsl") >= 1);
    }
    {
      const auto AsmAhBh = BodyBeforeRet(Env.Compile(kZeroMovAhBh));
      INFO(JoinLines(AsmAhBh));
      CHECK(CountMnemonic(AsmAhBh, "bfi") == 0);
      CHECK(CountMnemonic(AsmAhBh, "lsr") == 0);
      CHECK(CountSubstring(AsmAhBh, "#0xff00") >= 1);
    }
    {
      const auto AsmP1 = BodyBeforeRet(Env.Compile(kPattern1LshrTestAh));
      INFO(JoinLines(AsmP1));
      CHECK(CountMnemonic(AsmP1, "bfi") == 0);
    }
    {
      const auto AsmLshr = BodyBeforeRet(Env.Compile(kBfeOverLshr));
      INFO(JoinLines(AsmLshr));
      CHECK(CountMnemonic(AsmLshr, "lsr") == 0);
      CHECK(CountMnemonic(AsmLshr, "ubfx") >= 1);
    }
    {
      const auto AsmAnd = BodyBeforeRet(Env.Compile(kBfeOverAnd));
      INFO(JoinLines(AsmAnd));
      CHECK(CountMnemonic(AsmAnd, "and") == 0);
      CHECK(CountMnemonic(AsmAnd, "ubfx") >= 1);
    }
    {
      const auto AsmLshl = BodyBeforeRet(Env.Compile(kSbfeOverLshl));
      INFO(JoinLines(AsmLshl));
      CHECK(CountMnemonic(AsmLshl, "lsl") == 0);
      CHECK((CountMnemonic(AsmLshl, "sxtb") + CountMnemonic(AsmLshl, "sbfx")) >= 1);
    }
    {
      const auto AsmMulti = BodyBeforeRet(Env.Compile(kMultiUseLshr24));
      INFO(JoinLines(AsmMulti));
      CHECK(CountMnemonic(AsmMulti, "ubfx") == 0);
    }
  }

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
  ExecEnv Opt(true, false);
  ExecEnv Ref(true, true);

  const std::array<fextl::vector<uint8_t>, 9> Snippets = {
    kZeroMovAhBl, kZeroMovAhBh,  kZeroMovAhDirtyBl,    kPattern1LshrTestAh, kBfeOverLshr,
    kBfeOverAnd,  kSbfeOverLshl, kBfeOverLshrBoundary, kMultiUseLshr24,
  };

  std::array<uint64_t, 9> OptAddrs {}, RefAddrs {};
  for (size_t s = 0; s < Snippets.size(); ++s) {
    OptAddrs[s] = Opt.EmitCode(s, Snippets[s]);
    RefAddrs[s] = Ref.EmitCode(s, Snippets[s]);
  }

  const std::array<uint64_t, 7> TestVals = {
    0x0000000000000000ULL, 0xDEADBEEF12345678ULL, 0xFFFFFFFFFFFFFFFFULL, 0x0123456789ABCDEFULL,
    0x000000008080403FULL, 0x000000007F7FBF80ULL, 0xFEDCBA9876543210ULL,
  };

  for (size_t s = 0; s < Snippets.size(); ++s) {
    for (uint64_t V : TestVals) {
      Opt.ResetState();
      Ref.ResetState();
      const uint8_t ByteVal = static_cast<uint8_t>(V & 0xFFU);
      Opt.DataMem[0] = ByteVal;
      Ref.DataMem[0] = ByteVal;

      auto Seed = [&](ExecEnv& E) {
        auto& G = E.Thread->CurrentFrame->State.gregs;
        G[FEXCore::X86State::REG_RAX] = 0xCAFEBABE11223344ULL ^ V;
        G[FEXCore::X86State::REG_RBX] = V;
        G[FEXCore::X86State::REG_RCX] = 0x55AA55AA55AA55AAULL;
        G[FEXCore::X86State::REG_RDI] = (s == 0) ? reinterpret_cast<uint64_t>(E.DataMem) : V;
      };
      Seed(Opt);
      Seed(Ref);
      Opt.Execute(OptAddrs[s]);
      Ref.Execute(RefAddrs[s]);

      CHECK(Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Ref.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]);
      CHECK(Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == Ref.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX]);
      CHECK(Opt.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == Ref.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX]);
    }
  }
#endif
}
