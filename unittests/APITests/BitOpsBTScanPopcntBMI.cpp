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

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
constexpr uint64_t RF_CF = 1ULL << 0;
constexpr uint64_t RF_ZF = 1ULL << 6;
constexpr uint64_t RF_SF = 1ULL << 7;
constexpr uint64_t RF_OF = 1ULL << 11;

template<typename T>
T RefPDep(T Src, T Mask) {
  T Res = 0;
  unsigned SrcBit = 0;
  for (unsigned Bit = 0; Bit < sizeof(T) * 8; ++Bit) {
    if ((Mask >> Bit) & 1) {
      if ((Src >> SrcBit) & 1) {
        Res |= (T {1} << Bit);
      }
      ++SrcBit;
    }
  }
  return Res;
}

template<typename T>
T RefPExt(T Src, T Mask) {
  T Res = 0;
  unsigned DstBit = 0;
  for (unsigned Bit = 0; Bit < sizeof(T) * 8; ++Bit) {
    if ((Mask >> Bit) & 1) {
      if ((Src >> Bit) & 1) {
        Res |= (T {1} << DstBit);
      }
      ++DstBit;
    }
  }
  return Res;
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
  void* DataBuf {};
  std::optional<DisasmCapture> Capture;
  static constexpr size_t CodeBufSize = 16384;
  static constexpr size_t StackBufSize = 16384;
  static constexpr size_t DataBufSize = 4096;
  uint64_t StopRIP {};

  explicit JITTestEnv(bool EnableFlagM = true, bool EnableCSSC = false, bool EnableAPFLG = false, bool EnableExec = false, bool EnableDisasm = true) {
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
      HostFeatures.SupportsCSSC = EnableCSSC && HostFeatures.SupportsCSSC;
      HostFeatures.SupportsAPFLG = EnableAPFLG && HostFeatures.SupportsAPFLG;
    } else
#endif
    {
      HostFeatures.SupportsFlagM = EnableFlagM;
      HostFeatures.SupportsFlagM2 = EnableFlagM;
      HostFeatures.SupportsCSSC = EnableCSSC;
      HostFeatures.SupportsAPFLG = EnableAPFLG;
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
      DataBuf = FEXCore::Allocator::mmap(nullptr, DataBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(DataBuf != MAP_FAILED);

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
    if (DataBuf && DataBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataBuf, DataBufSize);
    }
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

TEST_CASE("BitOpsBTScanPopcntBMI - Disassembly checks across FlagM, non-FlagM, and CSSC") {
  RequireDisassembly();

  SECTION("ANDN, BZHI, and BEXTR use bics, constant folding, and CSSC umin") {
    for (const bool CSSC : {false, true}) {
      JITTestEnv Env(/*EnableFlagM=*/true, CSSC);

      // andn eax, ebx, ecx; cmovz esi, edi; xor r8d, r8d; ret -> bics, zero cfinv
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x60, 0xF2, 0xC1, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "bics ") == 1);
        CHECK(CountContaining(Body, "cfinv") == 0);
      }

      // bzhi eax, ebx, ecx; cmovz esi, edi; xor r8d, r8d; ret -> csetm + bics + csel (1 from cmovz; no cset)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x70, 0xF5, 0xC3, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "bics ") == 1);
        CHECK(CountContaining(Body, "csetm ") == 1);
        CHECK(CountContaining(Body, "csel ") == 1);
        CHECK(CountContaining(Body, "cset ") == 0);
        CHECK(CountContaining(Body, "rmif ") == 0);
      }

      // Constant index bzhi: mov ecx, 12; bzhi eax, ebx, ecx; cmovz esi, edi; xor r8d, r8d; ret
      {
        const auto Body = BodyBeforeRet(
          Env.CompileBytes({0xB9, 0x0C, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x70, 0xF5, 0xC3, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ands ") == 1);
        CHECK(CountContaining(Body, "csel ") == 1); // only from cmovz
      }

      // Constant ctrl bextr: mov ecx, 0x0804; bextr eax, ebx, ecx; cmovz esi, edi; xor r8d, r8d; ret
      {
        const auto Body = BodyBeforeRet(
          Env.CompileBytes({0xB9, 0x04, 0x08, 0x00, 0x00, 0xC4, 0xE2, 0x70, 0xF7, 0xC3, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ubfx ") == 1);
        CHECK(CountContaining(Body, "csel ") == 1); // only from cmovz
      }

      // Dynamic 32-bit bextr: CSSC uses umin + bics, non-CSSC uses csel + bics
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x70, 0xF7, 0xC3, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "bics ") == 1);
        if (CSSC) {
          CHECK(CountContaining(Body, "umin ") == 1);
        }
      }
    }
  }

  SECTION("BT/BTS/BTR/BTC 16-bit reg, word mem, LOCK asr fold, and FlagM/non-FlagM branch fusion") {
    for (const bool FlagM : {true, false}) {
      JITTestEnv Env(FlagM);

      // bts ax, bx; xor r8d, r8d; ret -> no bfxil
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0x0F, 0xAB, 0xD8, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "bfxil ") == 0);
      }

      // bt qword [rsi], rbx; setc dl; xor r8d, r8d; ret -> word ldr (not ldrb), no ubfx, no rmif, no mrs/msr
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x0F, 0xA3, 0x1E, 0x0F, 0x92, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ldrb ") == 0);
        CHECK(CountContaining(Body, "rmif ") == 0);
        CHECK(CountContaining(Body, "mrs ") == 0);
        CHECK(CountContaining(Body, "msr ") == 0);
      }

      // bt qword [rsi], 0; jc +3; add edx, 1; xor r8d, r8d; ret -> tbnz on both FlagM and non-FlagM!
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x0F, 0xBA, 0x26, 0x00, 0x72, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "tbnz ") == 1);
        CHECK(CountContaining(Body, "mrs ") == 0);
        CHECK(CountContaining(Body, "msr ") == 0);
        CHECK(CountContaining(Body, "rmif ") == 0);
      }

      // btc qword [rsi], 3; jc +3; add edx, 1; xor r8d, r8d; ret -> tbnz/tbz via OP_XOR peeling, no mrs/msr/rmif
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x0F, 0xBA, 0x3E, 0x03, 0x72, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "tbnz ") + CountContaining(Body, "tbz ") == 1);
        CHECK(CountContaining(Body, "mrs ") == 0);
        CHECK(CountContaining(Body, "msr ") == 0);
        CHECK(CountContaining(Body, "rmif ") == 0);
      }

      // lock bts qword [rsi], rbx; jc +3; add edx, 1; xor r8d, r8d; ret -> asr #3 folded + tbnz
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xF0, 0x48, 0x0F, 0xAB, 0x1E, 0x72, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "asr #3") == 1);
        CHECK(CountContaining(Body, "sbfx ") == 0);
        CHECK(CountContaining(Body, "tbnz ") == 1);
        CHECK(CountContaining(Body, "mrs ") == 0);
        CHECK(CountContaining(Body, "msr ") == 0);
      }
    }
  }

  SECTION("TZCNT/LZCNT partial flags, POPCNT flag-source bypass, and BSF/BSR known-nonzero") {
    JITTestEnv Env(/*EnableFlagM=*/true, /*EnableCSSC=*/false);

    // tzcnt eax, ebx; jz +3; add edx, 1; xor r8d, r8d; ret -> tbnz w6, #0 (no ccmp)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xF3, 0x0F, 0xBC, 0xC3, 0x74, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "tbnz ") == 1);
      CHECK(CountContaining(Body, "ccmp ") == 0);
    }

    // lzcnt eax, ebx; jz +3; add edx, 1; xor r8d, r8d; ret -> tbnz w6, #31 (no ccmp)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xF3, 0x0F, 0xBD, 0xC3, 0x74, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "tbnz ") == 1);
      CHECK(CountContaining(Body, "ccmp ") == 0);
    }

    // tzcnt eax, ebx; jc +3; add edx, 1; xor r8d, r8d; ret -> cbz w6 (no ccmp)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xF3, 0x0F, 0xBC, 0xC3, 0x72, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "cbz ") == 1);
      CHECK(CountContaining(Body, "ccmp ") == 0);
    }

    // tzcnt ax, bx; jc +3; add edx, 1; xor r8d, r8d; ret -> no ccmp
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0xF3, 0x0F, 0xBC, 0xC3, 0x72, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "ccmp ") == 0);
    }

    // popcnt eax, ebx; jz +3; add edx, 1; xor r8d, r8d; ret -> cbz w6 (tests source before AdvSIMD!)
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xF3, 0x0F, 0xB8, 0xC3, 0x74, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "cbz w6,") == 1);
    }

    // popcnt eax, ebx; js +3; add edx, 1; xor r8d, r8d; ret -> SF is live, must NOT test w6!
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xF3, 0x0F, 0xB8, 0xC3, 0x78, 0x03, 0x83, 0xC2, 0x01, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "tbnz w6,") == 0);
      CHECK(CountContaining(Body, "cmp w6,") == 0);
    }

    // mov ebx, 1; shl ebx, cl; bsf eax, ebx; xor r8d, r8d; ret -> known non-zero, no csel
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xBB, 0x01, 0x00, 0x00, 0x00, 0xD3, 0xE3, 0x0F, 0xBC, 0xC3, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "csel ") == 0);
    }

    // blsmsk esi, ebx; bsr eax, esi; xor r8d, r8d; ret -> known non-zero, no csel
    {
      const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x48, 0xF3, 0xD3, 0x0F, 0xBD, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "csel ") == 0);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("BitOpsBTScanPopcntBMI - Execution exactness across BT*, BMI1/2, TZCNT/LZCNT, POPCNT, BSF/BSR, PDEP/PEXT") {
  struct Mode {
    bool FlagM;
    bool CSSC;
  };
  fextl::vector<Mode> Modes;
#ifdef VIXL_SIMULATOR
  Modes = {{true, false}, {false, false}, {true, true}};
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto RealHost = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  Modes.push_back({false, false});
  if (RealHost.SupportsFlagM && RealHost.SupportsFlagM2) {
    Modes.push_back({true, false});
    if (RealHost.SupportsCSSC) {
      Modes.push_back({true, true});
    }
  }
#endif

  for (const auto [FlagM, CSSC] : Modes) {
    JITTestEnv Env(FlagM, CSSC, /*EnableAPFLG=*/false, /*EnableExec=*/true, /*EnableDisasm=*/false);

    struct StateSnapshot {
      uint64_t gregs[16] {};
    };

    auto RunBlock = [&](const fextl::vector<uint8_t>& Body, uint64_t Rax, uint64_t Rbx, uint64_t Rcx, uint64_t Rdx, uint64_t Rsi,
                        uint64_t InitFlags) -> StateSnapshot {
      fextl::vector<uint8_t> Code = {0x57, 0x9D}; // push rdi; popfq
      Code.insert(Code.end(), Body.begin(), Body.end());
      Code.insert(Code.end(), {0x9C, 0x41, 0x59, 0x45, 0x31, 0xC0, 0xC3}); // pushfq; pop r9; xor r8d, r8d; ret
      Env.CompileBytes(Code);
      Env.ResetForExec();
      auto* State = &Env.Thread->CurrentFrame->State;
      State->gregs[FEXCore::X86State::REG_RAX] = Rax;
      State->gregs[FEXCore::X86State::REG_RBX] = Rbx;
      State->gregs[FEXCore::X86State::REG_RCX] = Rcx;
      State->gregs[FEXCore::X86State::REG_RDX] = Rdx;
      State->gregs[FEXCore::X86State::REG_RSI] = Rsi;
      State->gregs[FEXCore::X86State::REG_RDI] = InitFlags | 0x2ULL;
      Env.CTX->ExecuteThread(Env.Thread);
      StateSnapshot Out {};
      std::memcpy(Out.gregs, State->gregs, sizeof(Out.gregs));
      return Out;
    };

    SECTION("16-bit register BT/BTS/BTR/BTC preserve upper 48 bits and exact CF/ZF") {
      constexpr uint64_t InitRax = 0xDEAD'BEEF'CAFE'A55AULL;
      for (const uint64_t Seed : {uint64_t {0}, RF_CF | RF_ZF | RF_SF | RF_OF}) {
        for (const uint64_t Idx :
             {uint64_t {0}, uint64_t {1}, uint64_t {7}, uint64_t {15}, uint64_t {16}, uint64_t {31}, uint64_t {0xFFFF'1235ULL}}) {
          const unsigned Bit = static_cast<unsigned>(Idx & 15);
          const bool OldBit = ((InitRax >> Bit) & 1) != 0;
          const uint16_t Mask = static_cast<uint16_t>(1U << Bit);

          // bt ax, bx
          {
            const auto S = RunBlock({0x66, 0x0F, 0xA3, 0xD8}, InitRax, Idx, 0, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == InitRax);
            CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & RF_ZF) == (Seed & RF_ZF));
          }
          // bts ax, bx
          {
            const auto S = RunBlock({0x66, 0x0F, 0xAB, 0xD8}, InitRax, Idx, 0, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == ((InitRax & ~0xFFFFULL) | static_cast<uint16_t>(InitRax | Mask)));
            CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & RF_ZF) == (Seed & RF_ZF));
          }
          // btr ax, bx
          {
            const auto S = RunBlock({0x66, 0x0F, 0xB3, 0xD8}, InitRax, Idx, 0, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == ((InitRax & ~0xFFFFULL) | static_cast<uint16_t>(InitRax & ~Mask)));
            CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & RF_ZF) == (Seed & RF_ZF));
          }
          // btc ax, bx
          {
            const auto S = RunBlock({0x66, 0x0F, 0xBB, 0xD8}, InitRax, Idx, 0, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == ((InitRax & ~0xFFFFULL) | static_cast<uint16_t>(InitRax ^ Mask)));
            CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & RF_ZF) == (Seed & RF_ZF));
          }
        }

        // Immediate 16-bit bts/btr/btc ax, imm8 (0, 15, 19)
        for (const uint8_t Imm : {uint8_t {0}, uint8_t {15}, uint8_t {19}}) {
          const unsigned Bit = Imm & 15;
          const bool OldBit = ((InitRax >> Bit) & 1) != 0;
          const uint16_t Mask = static_cast<uint16_t>(1U << Bit);

          const auto SSet = RunBlock({0x66, 0x0F, 0xBA, 0xE8, Imm}, InitRax, 0, 0, 0, 0, Seed);
          CHECK(SSet.gregs[FEXCore::X86State::REG_RAX] == ((InitRax & ~0xFFFFULL) | static_cast<uint16_t>(InitRax | Mask)));
          CHECK(((SSet.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);

          const auto SClr = RunBlock({0x66, 0x0F, 0xBA, 0xF0, Imm}, InitRax, 0, 0, 0, 0, Seed);
          CHECK(SClr.gregs[FEXCore::X86State::REG_RAX] == ((InitRax & ~0xFFFFULL) | static_cast<uint16_t>(InitRax & ~Mask)));
          CHECK(((SClr.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);

          const auto SCmp = RunBlock({0x66, 0x0F, 0xBA, 0xF8, Imm}, InitRax, 0, 0, 0, 0, Seed);
          CHECK(SCmp.gregs[FEXCore::X86State::REG_RAX] == ((InitRax & ~0xFFFFULL) | static_cast<uint16_t>(InitRax ^ Mask)));
          CHECK(((SCmp.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
        }
      }
    }

    SECTION("Memory BT/BTS/BTR/BTC (32/64-bit word access, negative/unaligned offsets, LOCK, setc, jc/jnc)") {
      auto* Mem = reinterpret_cast<uint8_t*>(Env.DataBuf);
      // Place base at an unaligned offset +1027 so signed negative and positive offsets stay in-page and test unaligned word access.
      constexpr size_t BaseOff = 1027;
      const uint64_t BaseAddr = reinterpret_cast<uint64_t>(Mem + BaseOff);

      auto InitPattern = [&]() {
        for (size_t i = 0; i < JITTestEnv::DataBufSize; ++i) {
          Mem[i] = static_cast<uint8_t>((i * 73U + 19U) & 0xFFU);
        }
      };

      // Test 32-bit, 64-bit, and LOCK 64-bit across positive, zero, and negative bit indices
      for (const int64_t BitIdx :
           {int64_t {-137}, int64_t {-64}, int64_t {-1}, int64_t {0}, int64_t {7}, int64_t {31}, int64_t {32}, int64_t {63}, int64_t {137}}) {
        const int64_t ByteDelta = (BitIdx >= 0) ? (BitIdx / 8) : -(((-BitIdx) + 7) / 8);
        const unsigned BitInByte = static_cast<unsigned>(BitIdx - ByteDelta * 8);

        // 64-bit unlocked bt/bts/btr/btc [rsi], rbx
        for (int Op = 0; Op < 4; ++Op) {
          InitPattern();
          const uint8_t OrigByte = Mem[BaseOff + ByteDelta];
          const bool OldBit = ((OrigByte >> BitInByte) & 1) != 0;
          const uint8_t Opcode = Op == 0 ? 0xA3 : (Op == 1 ? 0xAB : (Op == 2 ? 0xB3 : 0xBB));
          const auto S = RunBlock({0x48, 0x0F, Opcode, 0x1E}, 0, static_cast<uint64_t>(BitIdx), 0, 0, BaseAddr, RF_ZF);
          CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
          CHECK((S.gregs[FEXCore::X86State::REG_R9] & RF_ZF) == RF_ZF);
          const uint8_t ExpByte = Op == 0 ? OrigByte :
                                  Op == 1 ? static_cast<uint8_t>(OrigByte | (1U << BitInByte)) :
                                  Op == 2 ? static_cast<uint8_t>(OrigByte & ~(1U << BitInByte)) :
                                            static_cast<uint8_t>(OrigByte ^ (1U << BitInByte));
          CHECK(Mem[BaseOff + ByteDelta] == ExpByte);
        }

        // 32-bit unlocked bt/bts/btr/btc [rsi], ebx (upper 32 bits of RBX contain garbage!)
        {
          const uint64_t DirtyIdx = (0xDEAD'BEEF'0000'0000ULL) | static_cast<uint32_t>(static_cast<int32_t>(BitIdx));
          for (int Op = 0; Op < 4; ++Op) {
            InitPattern();
            const uint8_t OrigByte = Mem[BaseOff + ByteDelta];
            const bool OldBit = ((OrigByte >> BitInByte) & 1) != 0;
            const uint8_t Opcode = Op == 0 ? 0xA3 : (Op == 1 ? 0xAB : (Op == 2 ? 0xB3 : 0xBB));
            const auto S = RunBlock({0x0F, Opcode, 0x1E}, 0, DirtyIdx, 0, 0, BaseAddr, 0);
            CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
            const uint8_t ExpByte = Op == 0 ? OrigByte :
                                    Op == 1 ? static_cast<uint8_t>(OrigByte | (1U << BitInByte)) :
                                    Op == 2 ? static_cast<uint8_t>(OrigByte & ~(1U << BitInByte)) :
                                              static_cast<uint8_t>(OrigByte ^ (1U << BitInByte));
            CHECK(Mem[BaseOff + ByteDelta] == ExpByte);
          }
        }

        // 64-bit LOCK bts/btr/btc [rsi], rbx (tests folded asr #3 address calc)
        for (int Op = 1; Op <= 3; ++Op) {
          InitPattern();
          const uint8_t OrigByte = Mem[BaseOff + ByteDelta];
          const bool OldBit = ((OrigByte >> BitInByte) & 1) != 0;
          const uint8_t Opcode = Op == 1 ? 0xAB : (Op == 2 ? 0xB3 : 0xBB);
          const auto S = RunBlock({0xF0, 0x48, 0x0F, Opcode, 0x1E}, 0, static_cast<uint64_t>(BitIdx), 0, 0, BaseAddr, RF_ZF);
          CHECK(((S.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == OldBit);
          CHECK((S.gregs[FEXCore::X86State::REG_R9] & RF_ZF) == RF_ZF);
          const uint8_t ExpByte = Op == 1 ? static_cast<uint8_t>(OrigByte | (1U << BitInByte)) :
                                  Op == 2 ? static_cast<uint8_t>(OrigByte & ~(1U << BitInByte)) :
                                            static_cast<uint8_t>(OrigByte ^ (1U << BitInByte));
          CHECK(Mem[BaseOff + ByteDelta] == ExpByte);
        }

        // Fused bt [rsi], rbx; setc al; xor r8d, r8d; ret (dead flags!)
        {
          InitPattern();
          const bool OldBit = ((Mem[BaseOff + ByteDelta] >> BitInByte) & 1) != 0;
          Env.CompileBytes({0x48, 0x0F, 0xA3, 0x1E, 0x0F, 0x92, 0xC0, 0x45, 0x31, 0xC0, 0xC3});
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DE00ULL;
          St->gregs[FEXCore::X86State::REG_RBX] = static_cast<uint64_t>(BitIdx);
          St->gregs[FEXCore::X86State::REG_RSI] = BaseAddr;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == (0x1234'5678'9ABC'DE00ULL | (OldBit ? 1ULL : 0ULL)));
        }

        // Fused btc [rsi], rbx; jc +5; mov eax, 0x11; jmp +5; mov eax, 0x22; xor r8d, r8d; ret
        // And unlocked bts [rsi], rbx; jnc ...
        {
          InitPattern();
          const uint8_t OrigByte = Mem[BaseOff + ByteDelta];
          const bool OldBit = ((OrigByte >> BitInByte) & 1) != 0;
          Env.CompileBytes({
            0x48, 0x0F, 0xBB, 0x1E,       // btc qword [rsi], rbx
            0x72, 0x07,                   // jc .taken (+7: 5 + 2)
            0xB8, 0x11, 0x00, 0x00, 0x00, // mov eax, 0x11
            0xEB, 0x05,                   // jmp .done
            0xB8, 0x22, 0x00, 0x00, 0x00, // .taken: mov eax, 0x22
            0x45, 0x31, 0xC0, 0xC3,       // .done: xor r8d, r8d; ret
          });
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RBX] = static_cast<uint64_t>(BitIdx);
          St->gregs[FEXCore::X86State::REG_RSI] = BaseAddr;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == (OldBit ? 0x22ULL : 0x11ULL));
          CHECK(Mem[BaseOff + ByteDelta] == static_cast<uint8_t>(OrigByte ^ (1U << BitInByte)));
        }
      }

      // Immediate btc qword [rsi], 3 + jc (tests OP_XOR peeling on both FlagM and non-FlagM)
      for (const uint8_t Val : {uint8_t {0x00}, uint8_t {0x08}, uint8_t {0xFF}, uint8_t {0xF7}}) {
        Mem[BaseOff] = Val;
        const bool OldBit = ((Val >> 3) & 1) != 0;
        Env.CompileBytes({
          0x48, 0x0F, 0xBA, 0x3E, 0x03, // btc qword [rsi], 3
          0x72, 0x07,                   // jc .taken
          0xB8, 0x11, 0x00, 0x00, 0x00, // mov eax, 0x11
          0xEB, 0x05,                   // jmp .done
          0xB8, 0x22, 0x00, 0x00, 0x00, // .taken: mov eax, 0x22
          0x45, 0x31, 0xC0, 0xC3,       // .done: xor r8d, r8d; ret
        });
        Env.ResetForExec();
        auto* St = &Env.Thread->CurrentFrame->State;
        St->gregs[FEXCore::X86State::REG_RSI] = BaseAddr;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(St->gregs[FEXCore::X86State::REG_RAX] == (OldBit ? 0x22ULL : 0x11ULL));
        CHECK(Mem[BaseOff] == static_cast<uint8_t>(Val ^ 0x08U));
      }
    }

    SECTION("ANDN, BZHI (dynamic + constant), and BEXTR (dynamic + constant) exact values and flags") {
      constexpr uint64_t Vals[] = {
        0ULL, 1ULL, 0x8000'0000ULL, 0xFFFF'FFFFULL, 0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0xF123'4567'89AB'CDEFULL,
      };

      // ANDN 32 & 64 (live flags: SF, ZF, CF=0, OF=0)
      for (const uint64_t A : Vals) {
        for (const uint64_t B : Vals) {
          const auto S32 = RunBlock({0xC4, 0xE2, 0x60, 0xF2, 0xC1}, 0, A, B, 0, 0, RF_CF | RF_OF);
          const uint32_t Exp32 = (~static_cast<uint32_t>(A)) & static_cast<uint32_t>(B);
          CHECK(S32.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp32));
          CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp32 == 0));
          CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_SF) != 0) == ((Exp32 >> 31) != 0));
          CHECK((S32.gregs[FEXCore::X86State::REG_R9] & (RF_CF | RF_OF)) == 0);

          const auto S64 = RunBlock({0xC4, 0xE2, 0xE0, 0xF2, 0xC1}, 0, A, B, 0, 0, RF_CF | RF_OF);
          const uint64_t Exp64 = (~A) & B;
          CHECK(S64.gregs[FEXCore::X86State::REG_RAX] == Exp64);
          CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp64 == 0));
          CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_SF) != 0) == ((Exp64 >> 63) != 0));
          CHECK((S64.gregs[FEXCore::X86State::REG_R9] & (RF_CF | RF_OF)) == 0);
        }
      }

      // BZHI 32 & 64 dynamic (including dirty upper bits in Index, 0, 1, 31, 32, 63, 64, 255)
      constexpr uint64_t Indices[] = {0, 1, 7, 16, 31, 32, 33, 63, 64, 65, 255, 0xDEAD'BEEF'0000'000CULL, 0xCAFE'BABE'0000'0000ULL};
      for (const uint64_t Src : Vals) {
        for (const uint64_t Idx : Indices) {
          const uint8_t K = static_cast<uint8_t>(Idx & 0xFF);

          const auto S32 = RunBlock({0xC4, 0xE2, 0x70, 0xF5, 0xC3}, 0, Src, Idx, 0, 0, RF_OF);
          const uint32_t Exp32 = K >= 32 ? static_cast<uint32_t>(Src) : (K == 0 ? 0U : (static_cast<uint32_t>(Src) & ((1U << K) - 1U)));
          CHECK(S32.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp32));
          CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == (K >= 32));
          CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp32 == 0));
          CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_SF) != 0) == ((Exp32 >> 31) != 0));
          CHECK((S32.gregs[FEXCore::X86State::REG_R9] & RF_OF) == 0);

          const auto S64 = RunBlock({0xC4, 0xE2, 0xF0, 0xF5, 0xC3}, 0, Src, Idx, 0, 0, RF_OF);
          const uint64_t Exp64 = K >= 64 ? Src : (K == 0 ? 0ULL : (Src & ((1ULL << K) - 1ULL)));
          CHECK(S64.gregs[FEXCore::X86State::REG_RAX] == Exp64);
          CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == (K >= 64));
          CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp64 == 0));
          CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_SF) != 0) == ((Exp64 >> 63) != 0));
          CHECK((S64.gregs[FEXCore::X86State::REG_R9] & RF_OF) == 0);
        }
      }

      // Constant-index BZHI via intra-block RegCache forwarding (K = 0, 12, 32, 64)
      for (const uint8_t K : {uint8_t {0}, uint8_t {12}, uint8_t {32}, uint8_t {64}}) {
        const uint64_t Src = 0xF123'4567'89AB'CDEFULL;
        const auto S32 = RunBlock({0xB9, K, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0x70, 0xF5, 0xC3}, 0, Src, 0, 0, 0, RF_OF);
        const uint32_t Exp32 = K >= 32 ? static_cast<uint32_t>(Src) : (K == 0 ? 0U : (static_cast<uint32_t>(Src) & ((1U << K) - 1U)));
        CHECK(S32.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp32));
        CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == (K >= 32));
        CHECK(((S32.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp32 == 0));

        const auto S64 = RunBlock({0xB9, K, 0x00, 0x00, 0x00, 0xC4, 0xE2, 0xF0, 0xF5, 0xC3}, 0, Src, 0, 0, 0, RF_OF);
        const uint64_t Exp64 = K >= 64 ? Src : (K == 0 ? 0ULL : (Src & ((1ULL << K) - 1ULL)));
        CHECK(S64.gregs[FEXCore::X86State::REG_RAX] == Exp64);
        CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_CF) != 0) == (K >= 64));
        CHECK(((S64.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp64 == 0));
      }

      // BEXTR 32 & 64 dynamic & constant ctrl (including Start=0, Len=0, Start+Len>=Size, Start>=Size, Len>=Size, dirty upper bits)
      constexpr uint32_t Ctrls[] = {
        0x0000, 0x0004, 0x0800, 0x0804, 0x1010, 0x2000, 0x2010, 0xFF00, 0xFF04, 0x0820, 0x4000, 0x4020, 0x0840, 0xFFFF,
      };
      for (const uint32_t Ctrl : Ctrls) {
        const uint64_t Src = 0xF123'4567'89AB'CDEFULL;
        const uint32_t Start = Ctrl & 0xFF;
        const uint32_t Len = (Ctrl >> 8) & 0xFF;

        const uint32_t Exp32 = (Start >= 32 || Len == 0) ? 0U :
                                                           (Len >= 32 ? (static_cast<uint32_t>(Src) >> Start) :
                                                                        ((static_cast<uint32_t>(Src) >> Start) & ((1U << Len) - 1U)));
        const uint64_t Exp64 = (Start >= 64 || Len == 0) ? 0ULL : (Len >= 64 ? (Src >> Start) : ((Src >> Start) & ((1ULL << Len) - 1ULL)));

        // Dynamic (with dirty upper bits in RCX)
        const uint64_t DirtyCtrl = 0xDEAD'BEEF'ABCD'0000ULL | Ctrl;
        const auto D32 = RunBlock({0xC4, 0xE2, 0x70, 0xF7, 0xC3}, 0, Src, DirtyCtrl, 0, 0, RF_CF | RF_OF);
        CHECK(D32.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp32));
        CHECK(((D32.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp32 == 0));
        CHECK((D32.gregs[FEXCore::X86State::REG_R9] & (RF_CF | RF_OF)) == 0);

        const auto D64 = RunBlock({0xC4, 0xE2, 0xF0, 0xF7, 0xC3}, 0, Src, DirtyCtrl, 0, 0, RF_CF | RF_OF);
        CHECK(D64.gregs[FEXCore::X86State::REG_RAX] == Exp64);
        CHECK(((D64.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp64 == 0));
        CHECK((D64.gregs[FEXCore::X86State::REG_R9] & (RF_CF | RF_OF)) == 0);

        // Constant ctrl via mov ecx, Ctrl
        const uint8_t C0 = static_cast<uint8_t>(Ctrl & 0xFF);
        const uint8_t C1 = static_cast<uint8_t>((Ctrl >> 8) & 0xFF);
        const auto K32 = RunBlock({0xB9, C0, C1, 0x00, 0x00, 0xC4, 0xE2, 0x70, 0xF7, 0xC3}, 0, Src, 0, 0, 0, RF_CF | RF_OF);
        CHECK(K32.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Exp32));
        CHECK(((K32.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp32 == 0));
        CHECK((K32.gregs[FEXCore::X86State::REG_R9] & (RF_CF | RF_OF)) == 0);

        const auto K64 = RunBlock({0xB9, C0, C1, 0x00, 0x00, 0xC4, 0xE2, 0xF0, 0xF7, 0xC3}, 0, Src, 0, 0, 0, RF_CF | RF_OF);
        CHECK(K64.gregs[FEXCore::X86State::REG_RAX] == Exp64);
        CHECK(((K64.gregs[FEXCore::X86State::REG_R9] & RF_ZF) != 0) == (Exp64 == 0));
        CHECK((K64.gregs[FEXCore::X86State::REG_R9] & (RF_CF | RF_OF)) == 0);
      }
    }

    SECTION("TZCNT/LZCNT partial live-flag paths (ZF-only, CF-only, 16/32/64, Dst==Src) and POPCNT flag bypass") {
      constexpr uint64_t Inputs[] = {
        0ULL,
        1ULL,
        2ULL,
        0x8000ULL,
        0xFFFFULL,
        0x0001'0000ULL,
        0x8000'0000ULL,
        0x0000'0001'0000'0000ULL,
        0x8000'0000'0000'0000ULL,
        0xFFFF'FFFF'FFFF'FFFFULL,
        0x0010'0000'0000'0000ULL,
      };

      for (const uint64_t V : Inputs) {
        const uint32_t V32 = static_cast<uint32_t>(V);
        const uint16_t V16 = static_cast<uint16_t>(V);
        const uint32_t Tz32 = V32 == 0 ? 32U : static_cast<uint32_t>(std::countr_zero(V32));
        const uint32_t Lz32 = V32 == 0 ? 32U : static_cast<uint32_t>(std::countl_zero(V32));
        const uint64_t Tz64 = V == 0 ? 64ULL : static_cast<uint64_t>(std::countr_zero(V));
        const uint64_t Lz64 = V == 0 ? 64ULL : static_cast<uint64_t>(std::countl_zero(V));
        const uint16_t Tz16 = V16 == 0 ? 16U : static_cast<uint16_t>(std::countr_zero(V16));

        // tzcnt eax, ebx; jz .taken (ZF-only -> tbnz w6, #0)
        {
          Env.CompileBytes({
            0xF3, 0x0F, 0xBC, 0xC3,       // tzcnt eax, ebx
            0x74, 0x07,                   // jz .taken
            0xB9, 0x11, 0x00, 0x00, 0x00, // mov ecx, 0x11
            0xEB, 0x05,                   // jmp .done
            0xB9, 0x22, 0x00, 0x00, 0x00, // .taken: mov ecx, 0x22
            0x45, 0x31, 0xC0, 0xC3,       // .done: xor r8d, r8d; ret
          });
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RBX] = V;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Tz32);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (Tz32 == 0 ? 0x22ULL : 0x11ULL));
        }

        // lzcnt eax, ebx; jz .taken (ZF-only -> tbnz w6, #31)
        {
          Env.CompileBytes({
            0xF3, 0x0F, 0xBD, 0xC3, // lzcnt eax, ebx
            0x74, 0x07, 0xB9, 0x11, 0x00, 0x00, 0x00, 0xEB, 0x05, 0xB9, 0x22, 0x00, 0x00, 0x00, 0x45, 0x31, 0xC0, 0xC3,
          });
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RBX] = V;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Lz32);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (Lz32 == 0 ? 0x22ULL : 0x11ULL));
        }

        // tzcnt eax, eax; jc .taken (Dst == Src, CF-only!)
        {
          Env.CompileBytes({
            0xF3, 0x0F, 0xBC, 0xC0, // tzcnt eax, eax
            0x72, 0x07,             // jc .taken
            0xB9, 0x11, 0x00, 0x00, 0x00, 0xEB, 0x05, 0xB9, 0x22, 0x00, 0x00, 0x00, 0x45, 0x31, 0xC0, 0xC3,
          });
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RAX] = V;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Tz32);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (V32 == 0 ? 0x22ULL : 0x11ULL));
        }

        // tzcnt rax, rax; cmovc rcx, rdx (Dst == Src, CF-only non-branch)
        {
          Env.CompileBytes({0xF3, 0x48, 0x0F, 0xBC, 0xC0, 0x48, 0x0F, 0x42, 0xCA, 0x45, 0x31, 0xC0, 0xC3});
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RAX] = V;
          St->gregs[FEXCore::X86State::REG_RCX] = 0x1111;
          St->gregs[FEXCore::X86State::REG_RDX] = 0x2222;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Tz64);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (V == 0 ? 0x2222ULL : 0x1111ULL));
        }

        // lzcnt rax, rbx; cmovc rcx, rdx (CF-only non-branch)
        {
          Env.CompileBytes({0xF3, 0x48, 0x0F, 0xBD, 0xC3, 0x48, 0x0F, 0x42, 0xCA, 0x45, 0x31, 0xC0, 0xC3});
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RBX] = V;
          St->gregs[FEXCore::X86State::REG_RCX] = 0x1111;
          St->gregs[FEXCore::X86State::REG_RDX] = 0x2222;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Lz64);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (V == 0 ? 0x2222ULL : 0x1111ULL));
        }

        // 16-bit tzcnt ax, bx; jc .taken (upper garbage in RBX must not affect CF!)
        {
          Env.CompileBytes({
            0x66, 0xF3, 0x0F, 0xBC, 0xC3, // tzcnt ax, bx
            0x72, 0x07,                   // jc .taken
            0xB9, 0x11, 0x00, 0x00, 0x00, 0xEB, 0x05, 0xB9, 0x22, 0x00, 0x00, 0x00, 0x45, 0x31, 0xC0, 0xC3,
          });
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RAX] = 0xABCD'EF01'2345'0000ULL;
          St->gregs[FEXCore::X86State::REG_RBX] = V;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == (0xABCD'EF01'2345'0000ULL | Tz16));
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (V16 == 0 ? 0x22ULL : 0x11ULL));
        }

        // POPCNT 32/64: ZF-only jz/cmovz (both Dst!=Src and Dst==Src) AND live SF (js must NEVER be taken even when MSB of source is 1!)
        {
          const uint32_t Pop32 = static_cast<uint32_t>(std::popcount(V32));
          const uint64_t Pop64 = static_cast<uint64_t>(std::popcount(V));

          // popcnt eax, ebx; jz .taken
          Env.CompileBytes({
            0xF3, 0x0F, 0xB8, 0xC3, 0x74, 0x07, 0xB9, 0x11, 0x00, 0x00, 0x00,
            0xEB, 0x05, 0xB9, 0x22, 0x00, 0x00, 0x00, 0x45, 0x31, 0xC0, 0xC3,
          });
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RBX] = V;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Pop32);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (V32 == 0 ? 0x22ULL : 0x11ULL));

          // popcnt rax, rax; cmovz rcx, rdx (Dst == Src)
          Env.CompileBytes({0xF3, 0x48, 0x0F, 0xB8, 0xC0, 0x48, 0x0F, 0x44, 0xCA, 0x45, 0x31, 0xC0, 0xC3});
          Env.ResetForExec();
          St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RAX] = V;
          St->gregs[FEXCore::X86State::REG_RCX] = 0x1111;
          St->gregs[FEXCore::X86State::REG_RDX] = 0x2222;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Pop64);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == (V == 0 ? 0x2222ULL : 0x1111ULL));

          // popcnt eax, ebx; js .taken -> SF is ALWAYS 0 for popcnt!
          Env.CompileBytes({
            0xF3, 0x0F, 0xB8, 0xC3, 0x78, 0x07, 0xB9, 0x11, 0x00, 0x00, 0x00,
            0xEB, 0x05, 0xB9, 0x22, 0x00, 0x00, 0x00, 0x45, 0x31, 0xC0, 0xC3,
          });
          Env.ResetForExec();
          St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RBX] = V;
          Env.CTX->ExecuteThread(Env.Thread);
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Pop32);
          CHECK(St->gregs[FEXCore::X86State::REG_RCX] == 0x11ULL);
        }
      }
    }

    SECTION("BSF/BSR known non-zero (1 << cl and blsmsk)") {
      for (uint32_t Cl = 0; Cl < 32; ++Cl) {
        Env.CompileBytes({0xBB, 0x01, 0x00, 0x00, 0x00, 0xD3, 0xE3, 0x0F, 0xBC, 0xC3, 0x45, 0x31, 0xC0, 0xC3});
        Env.ResetForExec();
        auto* St = &Env.Thread->CurrentFrame->State;
        St->gregs[FEXCore::X86State::REG_RCX] = Cl;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(St->gregs[FEXCore::X86State::REG_RAX] == Cl);
      }

      for (const uint32_t V : {0U, 1U, 2U, 0x10U, 0x8000'0000U, 0x1234'5678U}) {
        const uint32_t Blsmsk = V ^ (V - 1U);
        const uint32_t ExpBsr = 31U - static_cast<uint32_t>(std::countl_zero(Blsmsk));
        Env.CompileBytes({0xC4, 0xE2, 0x48, 0xF3, 0xD3, 0x0F, 0xBD, 0xC6, 0x45, 0x31, 0xC0, 0xC3});
        Env.ResetForExec();
        auto* St = &Env.Thread->CurrentFrame->State;
        St->gregs[FEXCore::X86State::REG_RBX] = V;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(St->gregs[FEXCore::X86State::REG_RAX] == ExpBsr);
      }
    }

    SECTION("PDEP and PEXT 32/64-bit across zero, single-run, sparse, and dense masks (CSSC and non-CSSC) preserve NZCV") {
      constexpr uint64_t Masks[] = {
        0ULL,
        1ULL,
        0x8000'0000ULL,
        0x00FF'0000ULL,           // single contiguous run
        0x0000'00FF'FF00'0000ULL, // single contiguous run (64-bit)
        0x8000'0000'0000'0001ULL, // sparse (2 bits)
        0x0102'0408'1020'4080ULL, // dense (8 bits)
        0x5555'5555'5555'5555ULL, // dense alternating
        0xFFFF'FFFF'FFFF'FFFFULL, // all ones (single run)
        0x0F0F'3333'5555'00FFULL,
      };
      constexpr uint64_t Srcs[] = {
        0ULL,
        1ULL,
        0xFFFF'FFFF'FFFF'FFFFULL,
        0xF123'4567'89AB'CDEFULL,
      };
      constexpr uint64_t Seed = RF_CF | RF_ZF | RF_SF | RF_OF;

      for (const uint64_t Mask : Masks) {
        for (const uint64_t Src : Srcs) {
          // pdep eax, ebx, ecx
          {
            const auto S = RunBlock({0xC4, 0xE2, 0x63, 0xF5, 0xC1}, 0, Src, Mask, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == RefPDep<uint32_t>(static_cast<uint32_t>(Src), static_cast<uint32_t>(Mask)));
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & Seed) == Seed);
          }
          // pdep rax, rbx, rcx
          {
            const auto S = RunBlock({0xC4, 0xE2, 0xE3, 0xF5, 0xC1}, 0, Src, Mask, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == RefPDep<uint64_t>(Src, Mask));
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & Seed) == Seed);
          }
          // pext eax, ebx, ecx
          {
            const auto S = RunBlock({0xC4, 0xE2, 0x62, 0xF5, 0xC1}, 0, Src, Mask, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == RefPExt<uint32_t>(static_cast<uint32_t>(Src), static_cast<uint32_t>(Mask)));
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & Seed) == Seed);
          }
          // pext rax, rbx, rcx
          {
            const auto S = RunBlock({0xC4, 0xE2, 0xE2, 0xF5, 0xC1}, 0, Src, Mask, 0, 0, Seed);
            CHECK(S.gregs[FEXCore::X86State::REG_RAX] == RefPExt<uint64_t>(Src, Mask));
            CHECK((S.gregs[FEXCore::X86State::REG_R9] & Seed) == Seed);
          }
        }
      }
    }

    SECTION("ucomisd + cmc + jc/jnc preserves inverted carry across <, >, ==, and NaN with dead flags") {
      struct FloatPair {
        double A;
        double B;
        bool JcTaken; // ucomisd a, b sets CF=(a<b || unordered); cmc inverts CF => jc taken iff !(a<b || unordered)
      };
      const double QNaN = std::numeric_limits<double>::quiet_NaN();
      const FloatPair Cases[] = {
        {1.0, 2.0, false},
        {3.0, 2.0, true},
        {2.0, 2.0, true},
        {QNaN, 2.0, false},
        {2.0, QNaN, false},
      };

      for (const uint8_t JccOp : {uint8_t {0x72}, uint8_t {0x73}}) { // jc (0x72) and jnc (0x73)
        // movq xmm0, rax; movq xmm1, rbx; ucomisd xmm0, xmm1; cmc; jcc +10;
        // not-taken: mov eax, 0x11; sub r8d, r8d; jmp +8;
        // taken:     mov eax, 0x22; sub r8d, r8d;
        // ret
        Env.CompileBytes({
          0x66, 0x48, 0x0F, 0x6E, 0xC0,
          0x66, 0x48, 0x0F, 0x6E, 0xCB,
          0x66, 0x0F, 0x2E, 0xC1,
          0xF5,
          JccOp, 0x0A,
          0xB8, 0x11, 0x00, 0x00, 0x00,
          0x45, 0x29, 0xC0,
          0xEB, 0x08,
          0xB8, 0x22, 0x00, 0x00, 0x00,
          0x45, 0x29, 0xC0,
          0xC3,
        });

        for (const auto& C : Cases) {
          Env.ResetForExec();
          auto* St = &Env.Thread->CurrentFrame->State;
          St->gregs[FEXCore::X86State::REG_RAX] = std::bit_cast<uint64_t>(C.A);
          St->gregs[FEXCore::X86State::REG_RBX] = std::bit_cast<uint64_t>(C.B);
          Env.CTX->ExecuteThread(Env.Thread);
          const bool ExpectTaken = (JccOp == 0x72) ? C.JcTaken : !C.JcTaken;
          CHECK(St->gregs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? 0x22ULL : 0x11ULL));
        }
      }
    }
  }
}
#endif
