// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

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

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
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

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
constexpr uint64_t RF_CF = 1ULL << 0;
constexpr uint64_t RF_PF = 1ULL << 2;
constexpr uint64_t RF_ZF = 1ULL << 6;
constexpr uint64_t RF_SF = 1ULL << 7;
constexpr uint64_t RF_OF = 1ULL << 11;

bool EvenParity8(uint8_t V) {
  return (std::popcount(V) & 1) == 0;
}
#endif

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  void* OwnedCallRetStack {};
  void* StackBuf {};
  std::optional<DisasmCapture> Capture;
  static constexpr size_t CodeBufSize = 16384;
  static constexpr size_t StackBufSize = 16384;
  uint64_t StopRIP {};
  bool SupportsSVE256 {false};

  explicit JITTestEnv(bool EnableFlagM = true, bool EnableAPFLG = false, bool EnableAtomics = true, bool EnableExec = false,
                      bool EnableDisasm = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (EnableDisasm && !EnableExec) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExec ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
#if !defined(VIXL_SIMULATOR)
    if (EnableExec) {
      HostFeatures.SupportsFlagM = EnableFlagM && HostFeatures.SupportsFlagM;
      HostFeatures.SupportsFlagM2 = EnableFlagM && HostFeatures.SupportsFlagM2;
      HostFeatures.SupportsAPFLG = EnableAPFLG && HostFeatures.SupportsAPFLG;
      HostFeatures.SupportsAtomics = EnableAtomics && HostFeatures.SupportsAtomics;
    } else
#endif
    {
      HostFeatures.SupportsFlagM = EnableFlagM;
      HostFeatures.SupportsFlagM2 = EnableFlagM;
      HostFeatures.SupportsAPFLG = EnableAPFLG;
      HostFeatures.SupportsAtomics = EnableAtomics;
    }

    SupportsSVE256 = HostFeatures.SupportsSVE256();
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

    if (EnableExec) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      StackBuf = FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(StackBuf != MAP_FAILED);

      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      StopRIP = reinterpret_cast<uint64_t>(StackBuf) + StackBufSize - 64;
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~JITTestEnv() {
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

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
    if (Capture.has_value()) {
      Capture->Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, reinterpret_cast<uint64_t>(CodeBuf), 0);
    return {};
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    return CompileBytes(fextl::vector<uint8_t>(Bytes.begin(), Bytes.end()));
  }

  void ResetForExec() {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    auto* Stack = reinterpret_cast<uint64_t*>(StackBuf);
    Stack[1024] = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[1024]);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = reinterpret_cast<uint64_t>(CodeBuf);
  }
};

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  const auto PopIdx = FindFirstContaining(Lines, "ldp x0, x1, [x25], #16");
  if (!PopIdx.has_value()) {
    return Lines;
  }
  return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(*PopIdx));
}
} // namespace

TEST_CASE("ShldShrdNzcv - JIT compiles SHLD/SHRD, CMOVPE/NP, ADX, BMI1, and partial shifts cleanly") {
  for (const bool FlagM : {true, false}) {
    JITTestEnv Env(FlagM, /*EnableAPFLG=*/false, /*EnableAtomics=*/true, /*EnableExec=*/false, /*EnableDisasm=*/false);
    Env.CompileBytes({0x48, 0x0F, 0xA5, 0xD8, 0x45, 0x31, 0xC0, 0xC3});
    Env.CompileBytes({0x66, 0x0F, 0xA5, 0xD8, 0x0F, 0x94, 0xC2, 0x45, 0x31, 0xC0, 0xC3});
    Env.CompileBytes({0x48, 0x01, 0xD1, 0x48, 0x0F, 0x4A, 0xC3, 0x41, 0x0F, 0x92, 0xC1, 0x45, 0x31, 0xC0, 0xC3});
    Env.CompileBytes({0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC3, 0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xCF, 0xC3});
    Env.CompileBytes({0xC4, 0xE2, 0xF8, 0xF3, 0xCB, 0xC4, 0xE2, 0xF8, 0xF3, 0xD3, 0xC4, 0xE2, 0xF8, 0xF3, 0xDB, 0xC3});
    CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, reinterpret_cast<uint64_t>(Env.CodeBuf)) != 0);
  }
}

TEST_CASE("ShldShrdNzcv - Dead-flag variable SHLD/SHRD is branchless and NZCV-free") {
  RequireDisassembly();

  for (const bool FlagM : {true, false}) {
    JITTestEnv Env(FlagM);

    // shld rax, rbx, cl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x0F, 0xA5, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
      CHECK(CountContaining(Body, "cbz ") == 0);
      CHECK(CountContaining(Body, "csel ") == 0);
      CHECK(CountContaining(Body, "lsl ") >= 1);
      CHECK(CountContaining(Body, "lsr ") >= 2);
      CHECK(CountContaining(Body, "mvn ") >= 1);
      CHECK(CountContaining(Body, "orr ") >= 1);
    }

    // shrd rax, rbx, cl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x0F, 0xAD, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
      CHECK(CountContaining(Body, "cbz ") == 0);
      CHECK(CountContaining(Body, "csel ") == 0);
      CHECK(CountContaining(Body, "lsr ") >= 1);
      CHECK(CountContaining(Body, "lsl ") >= 2);
      CHECK(CountContaining(Body, "mvn ") >= 1);
      CHECK(CountContaining(Body, "orr ") >= 1);
    }

    // shld eax, ebx, cl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x0F, 0xA5, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
      CHECK(CountContaining(Body, "cbz ") == 0);
    }

    // shrd eax, ebx, cl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x0F, 0xAD, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
      CHECK(CountContaining(Body, "cbz ") == 0);
    }

    // Dead-flag 16-bit shrd ax, bx, cl drops redundant mask and uxth on src.
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0x0F, 0xAD, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
      CHECK(CountContaining(Body, "and ") == 0);
      CHECK(CountContaining(Body, "uxth ") == 1);
    }

    // Dead-flag 16-bit shld ax, bx, cl needs only one uxth (for src, not dest).
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0x0F, 0xA5, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
      CHECK(CountContaining(Body, "uxth ") == 1);
    }

    // Live 16-bit shld ax, bx, cl skips redundant mask inside ShiftFlags (only 1 `and ..., #0x1f`).
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0x0F, 0xA5, 0xD8, 0x0F, 0x94, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "#0x1f") == 1);
    }
  }
}

TEST_CASE("ShldShrdNzcv - CMOVPE/CMOVNP uses 1-cycle tst+csel (no sbfx bitmask mux) and direct bit-26 test under APFLG") {
  RequireDisassembly();

  for (const bool APFLG : {false, true}) {
    JITTestEnv Env(/*EnableFlagM=*/true, APFLG);

    // Live flags: add rcx, rdx; cmovpe rax, rbx; setc r9b; seto r10b; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(
        Env.CompileBytes({0x48, 0x01, 0xD1, 0x48, 0x0F, 0x4A, 0xC3, 0x41, 0x0F, 0x92, 0xC1, 0x41, 0x0F, 0x90, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "sbfx ") == 0);
      CHECK(CountContaining(Body, "tst ") >= 1);
      CHECK(CountContaining(Body, "csel ") >= 1);
      if (APFLG) {
        CHECK(CountContaining(Body, "ubfx ") == 0);
        CHECK(CountContaining(Body, "#0x4000000") >= 1);
      }
    }

    // Live flags cmovnp: add rcx, rdx; cmovnp rax, rbx; setc r9b; seto r10b; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(
        Env.CompileBytes({0x48, 0x01, 0xD1, 0x48, 0x0F, 0x4B, 0xC3, 0x41, 0x0F, 0x92, 0xC1, 0x41, 0x0F, 0x90, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "sbfx ") == 0);
      CHECK(CountContaining(Body, "tst ") >= 1);
      CHECK(CountContaining(Body, "csel ") >= 1);
      if (APFLG) {
        CHECK(CountContaining(Body, "ubfx ") == 0);
        CHECK(CountContaining(Body, "#0x4000000") >= 1);
      }
    }

    // Dead flags: add rcx, rdx; cmovpe rax, rbx; xor r8d, r8d; ret -> no msr nzcv, uses tst + csel.
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x01, 0xD1, 0x48, 0x0F, 0x4A, 0xC3, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "msr nzcv") == 0);
      if (!APFLG) {
        CHECK(CountContaining(Body, "mrs ") == 0);
      } else {
        CHECK(CountContaining(Body, "ubfx ") == 0);
        CHECK(CountContaining(Body, "#0x4000000") >= 1);
      }
      CHECK(CountContaining(Body, "sbfx ") == 0);
      CHECK(CountContaining(Body, "tst ") >= 1);
      CHECK(CountContaining(Body, "csel ") >= 1);
    }
  }
}

TEST_CASE("ShldShrdNzcv - ADCX/ADOX chain, dead-CF ADCX, dead-OF ADOX, BMI1, and partial ShiftFlags/RotateFlags codegen") {
  RequireDisassembly();

  SECTION("FlagM: interleaved ADCX+ADOX chain and dead-flag ADCX/ADOX emit zero mrs/msr nzcv") {
    JITTestEnv Env(/*EnableFlagM=*/true, /*EnableAPFLG=*/false);

    // Interleaved 4-limb chain: adcx rax, rbx; adox rcx, rdi; adcx rdx, rsi; adox r8, r9; setc r10b; seto r11b; xor esi, esi; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({
        0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC3, // adcx rax, rbx
        0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xCF, // adox rcx, rdi
        0x66, 0x48, 0x0F, 0x38, 0xF6, 0xD6, // adcx rdx, rsi
        0xF3, 0x4D, 0x0F, 0x38, 0xF6, 0xC1, // adox r8, r9
        0x41, 0x0F, 0x92, 0xC2,             // setc r10b
        0x41, 0x0F, 0x90, 0xC3,             // seto r11b
        0x31, 0xF6,                         // xor esi, esi
        0xC3,                               // ret
      }));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
    }

    // Dead-CF ADCX with live OF/ZF: adcx rax, rbx; seto r9b; sete r10b; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({
        0x66,
        0x48,
        0x0F,
        0x38,
        0xF6,
        0xC3, // adcx rax, rbx
        0x41,
        0x0F,
        0x90,
        0xC1, // seto r9b
        0x41,
        0x0F,
        0x94,
        0xC2, // sete r10b
        0x45,
        0x31,
        0xC0, // xor r8d, r8d
        0xC3, // ret
      }));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "rmif ") == 0);
      CHECK(CountContaining(Body, "adcs ") == 0);
      CHECK(CountContaining(Body, "adc ") == 1);
    }

    // Dead-OF ADOX with live CF/ZF: adox rax, rbx; setc r9b; sete r10b; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({
        0xF3,
        0x48,
        0x0F,
        0x38,
        0xF6,
        0xC3, // adox rax, rbx
        0x41,
        0x0F,
        0x92,
        0xC1, // setc r9b
        0x41,
        0x0F,
        0x94,
        0xC2, // sete r10b
        0x45,
        0x31,
        0xC0, // xor r8d, r8d
        0xC3, // ret
      }));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "rmif ") == 0);
      CHECK(CountContaining(Body, "ccmp ") == 0);
      CHECK(CountContaining(Body, "cinc ") + CountContaining(Body, "csinc ") == 1);
    }

    // Dead-flag BMI1 BLSR/BLSMSK/BLSI downgrade *WithFlags to plain ALU ops.
    {
      const auto Blsr = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0xF8, 0xF3, 0xCB, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Blsr, "subs ") == 0);
      CHECK(CountContaining(Blsr, "ands ") == 0);
      CHECK(CountContaining(Blsr, "rmif ") == 0);
      CHECK(CountContaining(Blsr, "cset ") == 0);

      const auto Blsmsk = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0xF8, 0xF3, 0xD3, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Blsmsk, "subs ") == 0);
      CHECK(CountContaining(Blsmsk, "rmif ") == 0);
      CHECK(CountContaining(Blsmsk, "cset ") == 0);

      const auto Blsi = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0xF8, 0xF3, 0xDB, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Blsi, "ands ") == 0);
      CHECK(CountContaining(Blsi, "rmif ") == 0);
      CHECK(CountContaining(Blsi, "cset ") == 0);
    }

    // LSE LOCK CMPXCHG preserves NZCV without mrs/msr.
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xF9, 0xF0, 0x48, 0x0F, 0xB1, 0x37, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "casal ") == 1);
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
    }
  }

  SECTION("Non-FlagM: single-flag ShiftFlags and RotateFlags emit zero mrs/msr nzcv") {
    JITTestEnv Env(/*EnableFlagM=*/false, /*EnableAPFLG=*/false);

    // shl rax, cl; setc dl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0xD3, 0xE0, 0x0F, 0x92, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
    }

    // shl rax, cl; seto dl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0xD3, 0xE0, 0x0F, 0x90, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
    }

    // rol rax, cl; setc dl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0xD3, 0xC0, 0x0F, 0x92, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
    }

    // ror rax, cl; seto dl; xor r8d, r8d; ret
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0xD3, 0xC8, 0x0F, 0x90, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "mrs ") == 0);
      CHECK(CountContaining(Body, "msr ") == 0);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("ShldShrdNzcv - Execution exactness across SHLD/SHRD, CMOVPE/NP, ADX, BMI1, and partial Shift/Rotate") {
  fextl::vector<bool> FlagMModes;
#ifdef VIXL_SIMULATOR
  FlagMModes = {true, false};
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto RealHostFeatures = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  if (RealHostFeatures.SupportsFlagM && RealHostFeatures.SupportsFlagM2) {
    FlagMModes.push_back(true);
  }
  FlagMModes.push_back(false);
#endif
  for (const bool FlagM : FlagMModes) {
    JITTestEnv Env(FlagM, /*EnableAPFLG=*/false, /*EnableAtomics=*/true, /*EnableExec=*/true, /*EnableDisasm=*/false);

    auto RunWithFlags = [&](const fextl::vector<uint8_t>& Body, uint64_t Rax, uint64_t Rbx, uint64_t Rcx, uint64_t InitFlags) {
      fextl::vector<uint8_t> Code = {0x57, 0x9D}; // push rdi; popfq
      Code.insert(Code.end(), Body.begin(), Body.end());
      Code.insert(Code.end(), {0x9C, 0x5A, 0x45, 0x31, 0xC0, 0xC3}); // pushfq; pop rdx; xor r8d, r8d; ret
      Env.CompileBytes(Code);
      Env.ResetForExec();
      auto* State = &Env.Thread->CurrentFrame->State;
      State->gregs[FEXCore::X86State::REG_RAX] = Rax;
      State->gregs[FEXCore::X86State::REG_RBX] = Rbx;
      State->gregs[FEXCore::X86State::REG_RCX] = Rcx;
      State->gregs[FEXCore::X86State::REG_RDI] = InitFlags | 0x2ULL;
      Env.CTX->ExecuteThread(Env.Thread);
      return std::pair<uint64_t, uint64_t> {State->gregs[FEXCore::X86State::REG_RAX], State->gregs[FEXCore::X86State::REG_RDX]};
    };

    SECTION("Variable 64-bit, 32-bit, and 16-bit SHLD/SHRD (live flags and dead flags)") {
      constexpr uint64_t Counts[] = {0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 255};
      constexpr uint64_t Dst64 = 0x9123'4567'89AB'CDEFULL;
      constexpr uint64_t Src64 = 0xFEDC'BA98'7654'3211ULL;
      constexpr uint64_t FlagSeeds[] = {0, RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF};

      for (uint64_t Seed : FlagSeeds) {
        for (uint64_t Cl : Counts) {
          // 64-bit SHLD
          {
            const auto [Res, Flags] = RunWithFlags({0x48, 0x0F, 0xA5, 0xD8}, Dst64, Src64, Cl, Seed);
            const uint64_t s = Cl & 63;
            const uint64_t Exp = s == 0 ? Dst64 : ((Dst64 << s) | (Src64 >> (64 - s)));
            CHECK(Res == Exp);
            if (s == 0) {
              CHECK((Flags & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
            } else {
              CHECK(((Flags & RF_CF) != 0) == (((Dst64 >> (64 - s)) & 1) != 0));
              CHECK(((Flags & RF_ZF) != 0) == (Exp == 0));
              CHECK(((Flags & RF_SF) != 0) == ((Exp >> 63) != 0));
              CHECK(((Flags & RF_PF) != 0) == EvenParity8(static_cast<uint8_t>(Exp)));
              if (s == 1) {
                CHECK(((Flags & RF_OF) != 0) == (((Exp ^ Dst64) >> 63) != 0));
              }
            }
          }

          // 64-bit SHRD
          {
            const auto [Res, Flags] = RunWithFlags({0x48, 0x0F, 0xAD, 0xD8}, Dst64, Src64, Cl, Seed);
            const uint64_t s = Cl & 63;
            const uint64_t Exp = s == 0 ? Dst64 : ((Dst64 >> s) | (Src64 << (64 - s)));
            CHECK(Res == Exp);
            if (s == 0) {
              CHECK((Flags & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
            } else {
              CHECK(((Flags & RF_CF) != 0) == (((Dst64 >> (s - 1)) & 1) != 0));
              CHECK(((Flags & RF_ZF) != 0) == (Exp == 0));
              CHECK(((Flags & RF_SF) != 0) == ((Exp >> 63) != 0));
              CHECK(((Flags & RF_PF) != 0) == EvenParity8(static_cast<uint8_t>(Exp)));
              if (s == 1) {
                CHECK(((Flags & RF_OF) != 0) == (((Exp ^ Dst64) >> 63) != 0));
              }
            }
          }

          // 32-bit SHLD (upper 32 bits must be zeroed even when s == 0)
          {
            const auto [Res, Flags] = RunWithFlags({0x0F, 0xA5, 0xD8}, Dst64, Src64, Cl, Seed);
            const uint32_t s = static_cast<uint32_t>(Cl & 31);
            const uint32_t d = static_cast<uint32_t>(Dst64);
            const uint32_t src = static_cast<uint32_t>(Src64);
            const uint32_t Exp = s == 0 ? d : ((d << s) | (src >> (32 - s)));
            CHECK(Res == static_cast<uint64_t>(Exp));
            if (s == 0) {
              CHECK((Flags & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
            } else {
              CHECK(((Flags & RF_CF) != 0) == (((d >> (32 - s)) & 1) != 0));
              CHECK(((Flags & RF_ZF) != 0) == (Exp == 0));
              CHECK(((Flags & RF_SF) != 0) == ((Exp >> 31) != 0));
              CHECK(((Flags & RF_PF) != 0) == EvenParity8(static_cast<uint8_t>(Exp)));
              if (s == 1) {
                CHECK(((Flags & RF_OF) != 0) == (((Exp ^ d) >> 31) != 0));
              }
            }
          }

          // 32-bit SHRD
          {
            const auto [Res, Flags] = RunWithFlags({0x0F, 0xAD, 0xD8}, Dst64, Src64, Cl, Seed);
            const uint32_t s = static_cast<uint32_t>(Cl & 31);
            const uint32_t d = static_cast<uint32_t>(Dst64);
            const uint32_t src = static_cast<uint32_t>(Src64);
            const uint32_t Exp = s == 0 ? d : ((d >> s) | (src << (32 - s)));
            CHECK(Res == static_cast<uint64_t>(Exp));
            if (s == 0) {
              CHECK((Flags & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
            } else {
              CHECK(((Flags & RF_CF) != 0) == (((d >> (s - 1)) & 1) != 0));
              CHECK(((Flags & RF_ZF) != 0) == (Exp == 0));
              CHECK(((Flags & RF_SF) != 0) == ((Exp >> 31) != 0));
              CHECK(((Flags & RF_PF) != 0) == EvenParity8(static_cast<uint8_t>(Exp)));
              if (s == 1) {
                CHECK(((Flags & RF_OF) != 0) == (((Exp ^ d) >> 31) != 0));
              }
            }
          }

          // 16-bit SHLD (upper 48 bits of RAX must be preserved, upper garbage in RBX must not leak)
          {
            const auto [Res, Flags] = RunWithFlags({0x66, 0x0F, 0xA5, 0xD8}, Dst64, Src64, Cl, Seed);
            const uint32_t s = static_cast<uint32_t>(Cl & 31);
            const uint16_t d = static_cast<uint16_t>(Dst64);
            const uint16_t src = static_cast<uint16_t>(Src64);
            CHECK((Res & ~0xFFFFULL) == (Dst64 & ~0xFFFFULL));
            if (s == 0) {
              CHECK(static_cast<uint16_t>(Res) == d);
              CHECK((Flags & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
            } else if (s <= 16) {
              const uint16_t Exp = static_cast<uint16_t>((static_cast<uint32_t>(d) << s) | (static_cast<uint32_t>(src) >> (16 - s)));
              CHECK(static_cast<uint16_t>(Res) == Exp);
              CHECK(((Flags & RF_CF) != 0) == (((d >> (16 - s)) & 1) != 0));
              CHECK(((Flags & RF_ZF) != 0) == (Exp == 0));
              CHECK(((Flags & RF_SF) != 0) == ((Exp >> 15) != 0));
              CHECK(((Flags & RF_PF) != 0) == EvenParity8(static_cast<uint8_t>(Exp)));
              if (s == 1) {
                CHECK(((Flags & RF_OF) != 0) == (((Exp ^ d) >> 15) != 0));
              }
            }
          }

          // 16-bit SHRD
          {
            const auto [Res, Flags] = RunWithFlags({0x66, 0x0F, 0xAD, 0xD8}, Dst64, Src64, Cl, Seed);
            const uint32_t s = static_cast<uint32_t>(Cl & 31);
            const uint16_t d = static_cast<uint16_t>(Dst64);
            const uint16_t src = static_cast<uint16_t>(Src64);
            CHECK((Res & ~0xFFFFULL) == (Dst64 & ~0xFFFFULL));
            if (s == 0) {
              CHECK(static_cast<uint16_t>(Res) == d);
              CHECK((Flags & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
            } else if (s <= 16) {
              const uint16_t Exp = static_cast<uint16_t>((static_cast<uint32_t>(d) >> s) | (static_cast<uint32_t>(src) << (16 - s)));
              CHECK(static_cast<uint16_t>(Res) == Exp);
              CHECK(((Flags & RF_CF) != 0) == (((d >> (s - 1)) & 1) != 0));
              CHECK(((Flags & RF_ZF) != 0) == (Exp == 0));
              CHECK(((Flags & RF_SF) != 0) == ((Exp >> 15) != 0));
              CHECK(((Flags & RF_PF) != 0) == EvenParity8(static_cast<uint8_t>(Exp)));
              if (s == 1) {
                CHECK(((Flags & RF_OF) != 0) == (((Exp ^ d) >> 15) != 0));
              }
            }
          }
        }
      }

      // Immediate 16-bit SHLD/SHRD for imm in {0, 1, 7, 15, 16, 20, 32} with upper garbage.
      for (uint8_t Imm : {uint8_t {0}, uint8_t {1}, uint8_t {7}, uint8_t {15}, uint8_t {16}, uint8_t {20}, uint8_t {32}}) {
        const uint32_t s = Imm & 31;
        const uint16_t d = static_cast<uint16_t>(Dst64);
        const uint16_t src = static_cast<uint16_t>(Src64);

        const auto [ResL, FlagsL] = RunWithFlags({0x66, 0x0F, 0xA4, 0xD8, Imm}, Dst64, Src64, 0, RF_CF | RF_OF);
        CHECK((ResL & ~0xFFFFULL) == (Dst64 & ~0xFFFFULL));
        if (s == 0) {
          CHECK(static_cast<uint16_t>(ResL) == d);
          CHECK((FlagsL & (RF_CF | RF_OF)) == (RF_CF | RF_OF));
        } else if (s <= 16) {
          const uint16_t Exp = static_cast<uint16_t>((static_cast<uint32_t>(d) << s) | (static_cast<uint32_t>(src) >> (16 - s)));
          CHECK(static_cast<uint16_t>(ResL) == Exp);
          CHECK(((FlagsL & RF_CF) != 0) == (((d >> (16 - s)) & 1) != 0));
          CHECK(((FlagsL & RF_ZF) != 0) == (Exp == 0));
          CHECK(((FlagsL & RF_SF) != 0) == ((Exp >> 15) != 0));
          if (s == 1) {
            CHECK(((FlagsL & RF_OF) != 0) == (((Exp ^ d) >> 15) != 0));
          }
        }

        const auto [ResR, FlagsR] = RunWithFlags({0x66, 0x0F, 0xAC, 0xD8, Imm}, Dst64, Src64, 0, RF_CF | RF_OF);
        CHECK((ResR & ~0xFFFFULL) == (Dst64 & ~0xFFFFULL));
        if (s == 0) {
          CHECK(static_cast<uint16_t>(ResR) == d);
          CHECK((FlagsR & (RF_CF | RF_OF)) == (RF_CF | RF_OF));
        } else if (s <= 16) {
          const uint16_t Exp = static_cast<uint16_t>((static_cast<uint32_t>(d) >> s) | (static_cast<uint32_t>(src) << (16 - s)));
          CHECK(static_cast<uint16_t>(ResR) == Exp);
          CHECK(((FlagsR & RF_CF) != 0) == (((d >> (s - 1)) & 1) != 0));
          CHECK(((FlagsR & RF_ZF) != 0) == (Exp == 0));
          CHECK(((FlagsR & RF_SF) != 0) == ((Exp >> 15) != 0));
          if (s == 1) {
            CHECK(((FlagsR & RF_OF) != 0) == (((Exp ^ d) >> 15) != 0));
          }
        }
      }
    }

    SECTION("CMOVPE and CMOVNP preserve live NZCV and zero-extend 32-bit correctly") {
      constexpr uint64_t Dst = 0xDEAD'BEEF'1111'2222ULL;
      constexpr uint64_t Src = 0xCAFE'BABE'3333'4444ULL;

      for (uint64_t Seed : {uint64_t {0}, RF_PF, RF_CF | RF_ZF | RF_SF | RF_OF, RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF}) {
        const bool PF = (Seed & RF_PF) != 0;

        // 64-bit cmovpe / cmovnp with live flags
        const auto [Pe64, Pe64F] = RunWithFlags({0x48, 0x0F, 0x4A, 0xC3}, Dst, Src, 0, Seed);
        CHECK(Pe64 == (PF ? Src : Dst));
        CHECK((Pe64F & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);

        const auto [Np64, Np64F] = RunWithFlags({0x48, 0x0F, 0x4B, 0xC3}, Dst, Src, 0, Seed);
        CHECK(Np64 == (!PF ? Src : Dst));
        CHECK((Np64F & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);

        // 32-bit cmovpe / cmovnp: must zero-extend upper 32 bits even when false
        const auto [Pe32, Pe32F] = RunWithFlags({0x0F, 0x4A, 0xC3}, Dst, Src, 0, Seed);
        CHECK(Pe32 == static_cast<uint32_t>(PF ? Src : Dst));
        CHECK((Pe32F & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);

        const auto [Np32, Np32F] = RunWithFlags({0x0F, 0x4B, 0xC3}, Dst, Src, 0, Seed);
        CHECK(Np32 == static_cast<uint32_t>(!PF ? Src : Dst));
        CHECK((Np32F & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);

        // 16-bit cmovpe / cmovnp: must preserve upper 48 bits
        const auto [Pe16, Pe16F] = RunWithFlags({0x66, 0x0F, 0x4A, 0xC3}, Dst, Src, 0, Seed);
        CHECK(Pe16 == ((Dst & ~0xFFFFULL) | static_cast<uint16_t>(PF ? Src : Dst)));
        CHECK((Pe16F & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);

        const auto [Np16, Np16F] = RunWithFlags({0x66, 0x0F, 0x4B, 0xC3}, Dst, Src, 0, Seed);
        CHECK(Np16 == ((Dst & ~0xFFFFULL) | static_cast<uint16_t>(!PF ? Src : Dst)));
        CHECK((Np16F & (RF_CF | RF_PF | RF_ZF | RF_SF | RF_OF)) == Seed);
      }

      // Dead-flag cmovpe / cmovnp (folded by RFCE to tst + csel)
      for (uint64_t InVal : {uint64_t {0x03}, uint64_t {0x01}}) { // 0x03 -> PF=1, 0x01 -> PF=0
        const bool PF = EvenParity8(static_cast<uint8_t>(InVal));
        // test cl, cl; cmovpe rax, rbx; xor r8d, r8d; ret
        Env.CompileBytes({0x84, 0xC9, 0x48, 0x0F, 0x4A, 0xC3, 0x45, 0x31, 0xC0, 0xC3});
        Env.ResetForExec();
        auto* State = &Env.Thread->CurrentFrame->State;
        State->gregs[FEXCore::X86State::REG_RAX] = Dst;
        State->gregs[FEXCore::X86State::REG_RBX] = Src;
        State->gregs[FEXCore::X86State::REG_RCX] = InVal;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(State->gregs[FEXCore::X86State::REG_RAX] == (PF ? Src : Dst));

        // test cl, cl; cmovnp rax, rbx; xor r8d, r8d; ret
        Env.CompileBytes({0x84, 0xC9, 0x48, 0x0F, 0x4B, 0xC3, 0x45, 0x31, 0xC0, 0xC3});
        Env.ResetForExec();
        State->gregs[FEXCore::X86State::REG_RAX] = Dst;
        State->gregs[FEXCore::X86State::REG_RBX] = Src;
        State->gregs[FEXCore::X86State::REG_RCX] = InVal;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(State->gregs[FEXCore::X86State::REG_RAX] == (!PF ? Src : Dst));
      }

      // Float compare + cmovpe / cmovnp (covers FloatComparePF fast path with ordered & NaN inputs)
      for (const bool IsNaN : {false, true}) {
        const uint32_t F0 = IsNaN ? 0x7FC0'0000U : 0x3F80'0000U; // NaN vs 1.0f
        const uint32_t F1 = 0x4000'0000U;                        // 2.0f

        // ucomiss xmm0, xmm1; cmovpe rax, rbx; setc r9b; xor r8d, r8d; ret
        Env.CompileBytes({0x0F, 0x2E, 0xC1, 0x48, 0x0F, 0x4A, 0xC3, 0x41, 0x0F, 0x92, 0xC1, 0x45, 0x31, 0xC0, 0xC3});
        Env.ResetForExec();
        auto* State = &Env.Thread->CurrentFrame->State;
        State->gregs[FEXCore::X86State::REG_RAX] = Dst;
        State->gregs[FEXCore::X86State::REG_RBX] = Src;
        if (Env.SupportsSVE256) {
          State->xmm.avx.data[0][0] = F0;
          State->xmm.avx.data[1][0] = F1;
        } else {
          State->xmm.sse.data[0][0] = F0;
          State->xmm.sse.data[1][0] = F1;
        }
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(State->gregs[FEXCore::X86State::REG_RAX] == (IsNaN ? Src : Dst));
        CHECK((State->gregs[FEXCore::X86State::REG_R9] & 0xFF) == 1ULL); // 1.0f < 2.0f -> CF=1; NaN -> CF=1

        // ucomiss xmm0, xmm1; cmovnp rax, rbx; setc r9b; xor r8d, r8d; ret
        Env.CompileBytes({0x0F, 0x2E, 0xC1, 0x48, 0x0F, 0x4B, 0xC3, 0x41, 0x0F, 0x92, 0xC1, 0x45, 0x31, 0xC0, 0xC3});
        Env.ResetForExec();
        State->gregs[FEXCore::X86State::REG_RAX] = Dst;
        State->gregs[FEXCore::X86State::REG_RBX] = Src;
        if (Env.SupportsSVE256) {
          State->xmm.avx.data[0][0] = F0;
          State->xmm.avx.data[1][0] = F1;
        } else {
          State->xmm.sse.data[0][0] = F0;
          State->xmm.sse.data[1][0] = F1;
        }
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(State->gregs[FEXCore::X86State::REG_RAX] == (!IsNaN ? Src : Dst));
        CHECK((State->gregs[FEXCore::X86State::REG_R9] & 0xFF) == 1ULL);
      }
    }

    SECTION("ADCX/ADOX chains, dead-CF ADCX, and dead-OF ADOX (64-bit & 32-bit wraparound)") {
      // 1. Interleaved 64-bit adcx + adox chain
      Env.CompileBytes({
        0x57, 0x9D,                         // push rdi; popfq
        0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC3, // adcx rax, rbx
        0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xCE, // adox rcx, rsi
        0x66, 0x48, 0x0F, 0x38, 0xF6, 0xD3, // adcx rdx, rbx
        0xF3, 0x4D, 0x0F, 0x38, 0xF6, 0xC1, // adox r8, r9
        0x41, 0x0F, 0x92, 0xC2,             // setc r10b
        0x41, 0x0F, 0x90, 0xC3,             // seto r11b
        0x31, 0xF6,                         // xor esi, esi
        0xC3,                               // ret
      });
      for (uint64_t Seed : {uint64_t {0}, RF_CF, RF_OF, RF_CF | RF_OF}) {
        Env.ResetForExec();
        auto* State = &Env.Thread->CurrentFrame->State;
        const uint64_t A = 0xFFFF'FFFF'FFFF'FFFFULL;
        const uint64_t B = 0x0000'0000'0000'0001ULL;
        const uint64_t C = 0xFFFF'FFFF'FFFF'FFFEULL;
        const uint64_t S = 0x0000'0000'0000'0002ULL;
        const uint64_t D = 0xFFFF'FFFF'FFFF'FFFEULL;
        const uint64_t R8 = 0x1234'5678'0000'0000ULL;
        const uint64_t R9 = 0x0000'0000'0000'0005ULL;
        State->gregs[FEXCore::X86State::REG_RDI] = Seed | 0x2ULL;
        State->gregs[FEXCore::X86State::REG_RAX] = A;
        State->gregs[FEXCore::X86State::REG_RBX] = B;
        State->gregs[FEXCore::X86State::REG_RCX] = C;
        State->gregs[FEXCore::X86State::REG_RSI] = S;
        State->gregs[FEXCore::X86State::REG_RDX] = D;
        State->gregs[FEXCore::X86State::REG_R8] = R8;
        State->gregs[FEXCore::X86State::REG_R9] = R9;
        Env.CTX->ExecuteThread(Env.Thread);

        const unsigned __int128 S1 = static_cast<unsigned __int128>(A) + B + ((Seed & RF_CF) ? 1 : 0);
        const unsigned __int128 O1 = static_cast<unsigned __int128>(C) + S + ((Seed & RF_OF) ? 1 : 0);
        const unsigned __int128 S2 = static_cast<unsigned __int128>(D) + B + static_cast<uint64_t>(S1 >> 64);
        const unsigned __int128 O2 = static_cast<unsigned __int128>(R8) + R9 + static_cast<uint64_t>(O1 >> 64);
        CHECK(State->gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(S1));
        CHECK(State->gregs[FEXCore::X86State::REG_RCX] == static_cast<uint64_t>(O1));
        CHECK(State->gregs[FEXCore::X86State::REG_RDX] == static_cast<uint64_t>(S2));
        CHECK(State->gregs[FEXCore::X86State::REG_R8] == static_cast<uint64_t>(O2));
        CHECK((State->gregs[FEXCore::X86State::REG_R10] & 0xFF) == static_cast<uint64_t>(S2 >> 64));
        CHECK((State->gregs[FEXCore::X86State::REG_R11] & 0xFF) == static_cast<uint64_t>(O2 >> 64));
      }

      // 2. Dead-OF ADOX (64-bit and 32-bit wraparound) with live CF/ZF/SF preserved
      for (bool Is64 : {true, false}) {
        fextl::vector<uint8_t> Code = {0x57, 0x9D}; // push rdi; popfq
        if (Is64) {
          Code.insert(Code.end(), {0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xC3}); // adox rax, rbx
        } else {
          Code.insert(Code.end(), {0xF3, 0x0F, 0x38, 0xF6, 0xC3}); // adox eax, ebx
        }
        Code.insert(Code.end(), {
                                  0x41,
                                  0x0F,
                                  0x92,
                                  0xC1, // setc r9b
                                  0x41,
                                  0x0F,
                                  0x94,
                                  0xC2, // sete r10b
                                  0x41,
                                  0x0F,
                                  0x98,
                                  0xC3, // sets r11b
                                  0x45,
                                  0x31,
                                  0xC0, // xor r8d, r8d
                                  0xC3, // ret
                                });
        Env.CompileBytes(Code);

        for (uint64_t Seed : {uint64_t {0}, RF_OF, RF_CF | RF_ZF | RF_SF, RF_CF | RF_ZF | RF_SF | RF_OF}) {
          Env.ResetForExec();
          auto* State = &Env.Thread->CurrentFrame->State;
          const uint64_t A = Is64 ? 0xFFFF'FFFF'FFFF'FFFFULL : 0xDEAD'BEEF'FFFF'FFFFULL;
          const uint64_t B = Is64 ? 0x0000'0000'0000'0005ULL : 0xCAFE'BABE'0000'0005ULL;
          State->gregs[FEXCore::X86State::REG_RDI] = Seed | 0x2ULL;
          State->gregs[FEXCore::X86State::REG_RAX] = A;
          State->gregs[FEXCore::X86State::REG_RBX] = B;
          Env.CTX->ExecuteThread(Env.Thread);
          const uint64_t Carry = (Seed & RF_OF) ? 1ULL : 0ULL;
          const uint64_t Exp =
            Is64 ? (A + B + Carry) : static_cast<uint64_t>(static_cast<uint32_t>(A) + static_cast<uint32_t>(B) + static_cast<uint32_t>(Carry));
          CHECK(State->gregs[FEXCore::X86State::REG_RAX] == Exp);
          CHECK((State->gregs[FEXCore::X86State::REG_R9] & 0xFF) == ((Seed & RF_CF) ? 1ULL : 0ULL));
          CHECK((State->gregs[FEXCore::X86State::REG_R10] & 0xFF) == ((Seed & RF_ZF) ? 1ULL : 0ULL));
          CHECK((State->gregs[FEXCore::X86State::REG_R11] & 0xFF) == ((Seed & RF_SF) ? 1ULL : 0ULL));
        }
      }

      // 3. Dead-CF ADCX after CMP (inverted CF) with live OF/ZF preserved
      Env.CompileBytes({
        0x48, 0x39, 0xF7,                   // cmp rdi, rsi
        0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC3, // adcx rax, rbx
        0x41, 0x0F, 0x94, 0xC1,             // sete r9b
        0x41, 0x0F, 0x90, 0xC2,             // seto r10b
        0x45, 0x31, 0xC0,                   // xor r8d, r8d
        0xC3,                               // ret
      });
      for (auto [L, R] : std::array<std::pair<uint64_t, uint64_t>, 3> {{{5, 5}, {3, 10}, {0x8000'0000'0000'0000ULL, 1}}}) {
        Env.ResetForExec();
        auto* State = &Env.Thread->CurrentFrame->State;
        State->gregs[FEXCore::X86State::REG_RDI] = L;
        State->gregs[FEXCore::X86State::REG_RSI] = R;
        State->gregs[FEXCore::X86State::REG_RAX] = 100;
        State->gregs[FEXCore::X86State::REG_RBX] = 200;
        Env.CTX->ExecuteThread(Env.Thread);
        const uint64_t Borrow = L < R ? 1ULL : 0ULL;
        const bool ExpOF =
          static_cast<int64_t>(L - R) != (static_cast<__int128>(static_cast<int64_t>(L)) - static_cast<__int128>(static_cast<int64_t>(R)));
        CHECK(State->gregs[FEXCore::X86State::REG_RAX] == 300 + Borrow);
        CHECK((State->gregs[FEXCore::X86State::REG_R9] & 0xFF) == (L == R ? 1ULL : 0ULL));
        CHECK((State->gregs[FEXCore::X86State::REG_R10] & 0xFF) == (ExpOF ? 1ULL : 0ULL));
      }
    }

    SECTION("BMI1 BLSI/BLSR/BLSMSK 32-bit and 64-bit exactness") {
      constexpr uint64_t Vals[] = {
        0, 1, 2, 0x8000'0000ULL, 0xFFFF'FFFFULL, 0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0x1234'5678'9ABC'DEF0ULL};
      for (uint64_t V : Vals) {
        // 64-bit BLSR
        {
          const auto [Res, F] = RunWithFlags({0xC4, 0xE2, 0xF8, 0xF3, 0xCB}, 0, V, 0, RF_OF | RF_CF | RF_ZF | RF_SF);
          const uint64_t Exp = (V - 1) & V;
          CHECK(Res == Exp);
          CHECK(((F & RF_ZF) != 0) == (Exp == 0));
          CHECK(((F & RF_SF) != 0) == ((Exp >> 63) != 0));
          CHECK(((F & RF_CF) != 0) == (V == 0));
          CHECK((F & RF_OF) == 0);
        }
        // 32-bit BLSR
        {
          const auto [Res, F] = RunWithFlags({0xC4, 0xE2, 0x78, 0xF3, 0xCB}, ~0ULL, V, 0, RF_OF | RF_CF | RF_ZF | RF_SF);
          const uint32_t V32 = static_cast<uint32_t>(V);
          const uint32_t Exp = (V32 - 1U) & V32;
          CHECK(Res == static_cast<uint64_t>(Exp));
          CHECK(((F & RF_ZF) != 0) == (Exp == 0));
          CHECK(((F & RF_SF) != 0) == ((Exp >> 31) != 0));
          CHECK(((F & RF_CF) != 0) == (V32 == 0));
          CHECK((F & RF_OF) == 0);
        }
        // 64-bit BLSMSK
        {
          const auto [Res, F] = RunWithFlags({0xC4, 0xE2, 0xF8, 0xF3, 0xD3}, 0, V, 0, RF_OF | RF_CF | RF_ZF | RF_SF);
          const uint64_t Exp = (V - 1) ^ V;
          CHECK(Res == Exp);
          CHECK((F & RF_ZF) == 0);
          CHECK(((F & RF_SF) != 0) == ((Exp >> 63) != 0));
          CHECK(((F & RF_CF) != 0) == (V == 0));
          CHECK((F & RF_OF) == 0);
        }
        // 32-bit BLSMSK
        {
          const auto [Res, F] = RunWithFlags({0xC4, 0xE2, 0x78, 0xF3, 0xD3}, ~0ULL, V, 0, RF_OF | RF_CF | RF_ZF | RF_SF);
          const uint32_t V32 = static_cast<uint32_t>(V);
          const uint32_t Exp = (V32 - 1U) ^ V32;
          CHECK(Res == static_cast<uint64_t>(Exp));
          CHECK((F & RF_ZF) == 0);
          CHECK(((F & RF_SF) != 0) == ((Exp >> 31) != 0));
          CHECK(((F & RF_CF) != 0) == (V32 == 0));
          CHECK((F & RF_OF) == 0);
        }
        // 64-bit BLSI
        {
          const auto [Res, F] = RunWithFlags({0xC4, 0xE2, 0xF8, 0xF3, 0xDB}, 0, V, 0, RF_OF | RF_CF | RF_ZF | RF_SF);
          const uint64_t Exp = V & (0ULL - V);
          CHECK(Res == Exp);
          CHECK(((F & RF_ZF) != 0) == (Exp == 0));
          CHECK(((F & RF_SF) != 0) == ((Exp >> 63) != 0));
          CHECK(((F & RF_CF) != 0) == (V != 0));
          CHECK((F & RF_OF) == 0);
        }
        // 32-bit BLSI
        {
          const auto [Res, F] = RunWithFlags({0xC4, 0xE2, 0x78, 0xF3, 0xDB}, ~0ULL, V, 0, RF_OF | RF_CF | RF_ZF | RF_SF);
          const uint32_t V32 = static_cast<uint32_t>(V);
          const uint32_t Exp = V32 & (0U - V32);
          CHECK(Res == static_cast<uint64_t>(Exp));
          CHECK(((F & RF_ZF) != 0) == (Exp == 0));
          CHECK(((F & RF_SF) != 0) == ((Exp >> 31) != 0));
          CHECK(((F & RF_CF) != 0) == (V32 != 0));
          CHECK((F & RF_OF) == 0);
        }
      }
    }

    SECTION("Partial-flag variable SHL/SHR/SAR/ROL/ROR (single-flag C-only and V-only paths)") {
      auto RunSingleFlag = [&](std::initializer_list<uint8_t> ShiftBytes, std::initializer_list<uint8_t> SetccBytes, uint64_t Val,
                               uint64_t Cl, uint64_t InitFlags) {
        fextl::vector<uint8_t> Code = {0x57, 0x9D}; // push rdi; popfq
        Code.insert(Code.end(), ShiftBytes.begin(), ShiftBytes.end());
        Code.insert(Code.end(), SetccBytes.begin(), SetccBytes.end());
        Code.insert(Code.end(), {0x45, 0x31, 0xC0, 0xC3}); // xor r8d, r8d; ret
        Env.CompileBytes(Code);
        Env.ResetForExec();
        auto* State = &Env.Thread->CurrentFrame->State;
        State->gregs[FEXCore::X86State::REG_RDI] = InitFlags | 0x2ULL;
        State->gregs[FEXCore::X86State::REG_RAX] = Val;
        State->gregs[FEXCore::X86State::REG_RCX] = Cl;
        Env.CTX->ExecuteThread(Env.Thread);
        return std::pair<uint64_t, uint8_t> {State->gregs[FEXCore::X86State::REG_RAX],
                                             static_cast<uint8_t>(State->gregs[FEXCore::X86State::REG_R9] & 0xFF)};
      };

      constexpr uint64_t Val = 0xC123'4567'89AB'CDEFULL;
      for (uint64_t Seed : {uint64_t {0}, RF_CF | RF_OF}) {
        for (uint64_t Cl : {uint64_t {0}, uint64_t {1}, uint64_t {2}, uint64_t {63}, uint64_t {64}, uint64_t {65}}) {
          const uint64_t s = Cl & 63;

          // SHL CF-only
          {
            const auto [Res, C] = RunSingleFlag({0x48, 0xD3, 0xE0}, {0x41, 0x0F, 0x92, 0xC1}, Val, Cl, Seed);
            CHECK(Res == (Val << s));
            const uint8_t ExpC = s == 0 ? ((Seed & RF_CF) ? 1 : 0) : static_cast<uint8_t>((Val >> (64 - s)) & 1);
            CHECK(C == ExpC);
          }
          // SHL OF-only (s == 0 preserves OF, s == 1 checks MSB change)
          {
            const auto [Res, O] = RunSingleFlag({0x48, 0xD3, 0xE0}, {0x41, 0x0F, 0x90, 0xC1}, Val, Cl, Seed);
            CHECK(Res == (Val << s));
            if (s == 0) {
              CHECK(O == ((Seed & RF_OF) ? 1 : 0));
            } else if (s == 1) {
              CHECK(O == static_cast<uint8_t>((((Val << 1) ^ Val) >> 63) & 1));
            }
          }
          // SAR OF-only (s == 0 preserves OF, s == 1 clears OF to 0)
          {
            const auto [Res, O] = RunSingleFlag({0x48, 0xD3, 0xF8}, {0x41, 0x0F, 0x90, 0xC1}, Val, Cl, Seed);
            CHECK(Res == static_cast<uint64_t>(static_cast<int64_t>(Val) >> s));
            if (s == 0) {
              CHECK(O == ((Seed & RF_OF) ? 1 : 0));
            } else if (s == 1) {
              CHECK(O == 0);
            }
          }
          // ROL CF-only and OF-only
          {
            const uint64_t Exp = std::rotl(Val, static_cast<int>(s));
            const auto [ResC, C] = RunSingleFlag({0x48, 0xD3, 0xC0}, {0x41, 0x0F, 0x92, 0xC1}, Val, Cl, Seed);
            CHECK(ResC == Exp);
            CHECK(C == (s == 0 ? ((Seed & RF_CF) ? 1 : 0) : static_cast<uint8_t>(Exp & 1)));

            const auto [ResO, O] = RunSingleFlag({0x48, 0xD3, 0xC0}, {0x41, 0x0F, 0x90, 0xC1}, Val, Cl, Seed);
            CHECK(ResO == Exp);
            if (s == 0) {
              CHECK(O == ((Seed & RF_OF) ? 1 : 0));
            } else if (s == 1) {
              CHECK(O == static_cast<uint8_t>(((Exp >> 63) ^ (Exp & 1)) & 1));
            }
          }
          // ROR CF-only and OF-only
          {
            const uint64_t Exp = std::rotr(Val, static_cast<int>(s));
            const auto [ResC, C] = RunSingleFlag({0x48, 0xD3, 0xC8}, {0x41, 0x0F, 0x92, 0xC1}, Val, Cl, Seed);
            CHECK(ResC == Exp);
            CHECK(C == (s == 0 ? ((Seed & RF_CF) ? 1 : 0) : static_cast<uint8_t>((Exp >> 63) & 1)));

            const auto [ResO, O] = RunSingleFlag({0x48, 0xD3, 0xC8}, {0x41, 0x0F, 0x90, 0xC1}, Val, Cl, Seed);
            CHECK(ResO == Exp);
            if (s == 0) {
              CHECK(O == ((Seed & RF_OF) ? 1 : 0));
            } else if (s == 1) {
              CHECK(O == static_cast<uint8_t>(((Exp >> 63) ^ (Exp >> 62)) & 1));
            }
          }
        }
      }

      // Masked count with ShiftFlags(NeedMask=false) must keep the mask alive through PartialRegisterBfiElimination.
      // mov r10d, ecx; and r10d, 0x1f; mov ecx, r10d; shl eax, cl; setz r9b (with initial ZF=1, eax=1, ecx=0x20 -> masked count=0 -> ZF stays 1!)
      {
        const auto [Res, Z] = RunSingleFlag({0x83, 0xE1, 0x1F, 0xD3, 0xE0}, {0x41, 0x0F, 0x94, 0xC1}, 1ULL, 0x20ULL, RF_ZF);
        CHECK(Res == 1ULL);
        CHECK(Z == 1);
      }
    }
  }
}
#endif
