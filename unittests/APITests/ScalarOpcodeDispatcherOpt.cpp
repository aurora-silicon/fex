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
#include <bit>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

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

[[maybe_unused]] constexpr uint64_t FLAG_CF = 1ULL << 0;
[[maybe_unused]] constexpr uint64_t FLAG_PF = 1ULL << 2;
[[maybe_unused]] constexpr uint64_t FLAG_AF = 1ULL << 4;
[[maybe_unused]] constexpr uint64_t FLAG_ZF = 1ULL << 6;
[[maybe_unused]] constexpr uint64_t FLAG_SF = 1ULL << 7;
[[maybe_unused]] constexpr uint64_t FLAG_OF = 1ULL << 11;
[[maybe_unused]] constexpr uint64_t FLAG_ALL6 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;

struct FeatureConfig {
  bool SupportsFlagM;
  bool SupportsAPFLG;
};

[[maybe_unused]] FEXCore::HostFeatures FetchRealHostFeatures() {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  auto HF = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  return HF;
}

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize {};
  size_t TotalMemSize {};

  JITEnv(bool SupportsFlagM, bool SupportsAPFLG, bool CaptureDisasm, bool SupportsCSSC = false) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    TotalMemSize = PageSize * 3;
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, CaptureDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
#ifdef VIXL_SIMULATOR
    HostFeatures.SupportsFlagM = SupportsFlagM;
    HostFeatures.SupportsFlagM2 = SupportsFlagM;
    HostFeatures.SupportsCSSC = SupportsCSSC;
    HostFeatures.SupportsAPFLG = SupportsAPFLG;
#else
    HostFeatures.SupportsFlagM = CaptureDisasm ? SupportsFlagM : (SupportsFlagM && HostFeatures.SupportsFlagM);
    HostFeatures.SupportsFlagM2 = CaptureDisasm ? SupportsFlagM : (SupportsFlagM && HostFeatures.SupportsFlagM2);
    HostFeatures.SupportsCSSC = CaptureDisasm ? SupportsCSSC : (SupportsCSSC && HostFeatures.SupportsCSSC);
    HostFeatures.SupportsAPFLG = CaptureDisasm ? SupportsAPFLG : (SupportsAPFLG && HostFeatures.SupportsAPFLG);
#endif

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
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 2);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    if (CaptureDisasm) {
      Capture.emplace();
    }
  }

  ~JITEnv() {
    Capture.reset();
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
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
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }
  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }
  uint8_t* StackBuf() const {
    return Mem + PageSize;
  }
  uint8_t* StackTop() const {
    return StackBuf() + PageSize / 2;
  }
  uint64_t StopRIP() const {
    return reinterpret_cast<uint64_t>(StackBuf() + PageSize - 16);
  }
  uint8_t* DataPage() const {
    return Mem + PageSize * 2;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.begin(), Bytes.size());
    if (Capture) {
      Capture->Compile(*CTX, Thread, CodeRIP());
      REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, CodeRIP(), 0);
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
    return {};
  }

  [[maybe_unused]] void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  [[maybe_unused]] void RunLoadedGuest() {
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  const auto PopIdx = FindFirstContaining(Lines, "ldp x0, x1, [x25], #16");
  if (!PopIdx.has_value()) {
    return Lines;
  }
  return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(*PopIdx));
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
bool EvenParity8(uint8_t V) {
  return (std::popcount(V) & 1) == 0;
}

fextl::vector<uint8_t> WrapWithFlags(std::initializer_list<uint8_t> Body, bool CarryFromAdd = false) {
  fextl::vector<uint8_t> Code;
  if (CarryFromAdd) {
    // add r12, r13 (leaves CFInverted = false; caller sets r12 = ~0ULL, r13 = cf ? 1 : 0)
    Code.insert(Code.end(), {0x4D, 0x01, 0xEC});
  } else {
    // push r10; popfq
    Code.insert(Code.end(), {0x41, 0x52, 0x9D});
  }
  Code.insert(Code.end(), Body.begin(), Body.end());
  // pushfq; pop r11; ret
  Code.insert(Code.end(), {0x9C, 0x41, 0x5B, 0xC3});
  return Code;
}

fextl::vector<FeatureConfig> GetExecutableConfigs() {
  fextl::vector<FeatureConfig> Configs;
  Configs.push_back({false, false});
#ifdef VIXL_SIMULATOR
  Configs.push_back({true, false});
#else
  const auto RealHost = FetchRealHostFeatures();
  if (RealHost.SupportsFlagM) {
    Configs.push_back({true, false});
    if (RealHost.SupportsAPFLG) {
      Configs.push_back({true, true});
    }
  }
#endif
  return Configs;
}
#endif
} // namespace

TEST_CASE("ScalarOpcodeDispatcherOpt - Disassembly invariants across FlagM, non-FlagM, APFLG, and CSSC") {
  RequireDisassembly();

  SECTION("Constant results retain potentially faulting memory inputs") {
    JITEnv Env(/*SupportsFlagM=*/false, /*SupportsAPFLG=*/false, /*CaptureDisasm=*/true);
    // imul rax, [rbx], 0
    const auto Multiply = BodyBeforeRet(Env.CompileBytes({0x48, 0x6B, 0x03, 0x00, 0xC3}));
    CHECK(CountContaining(Multiply, "[x6]") == 1);

    // mov ecx, 0; pext rdx, rcx, [rdi]
    const auto Extract = BodyBeforeRet(Env.CompileBytes({0xB9, 0, 0, 0, 0, 0xC4, 0xE2, 0xF2, 0xF5, 0x17, 0xC3}));
    CHECK(CountContaining(Extract, "[x11]") == 1);
  }

  SECTION("High-byte reads feed signed extracts and low inserts directly") {
    for (const bool APFLG : {false, true}) {
      JITEnv Env(true, APFLG, /*CaptureDisasm=*/true);
      // movsx eax, ah
      const auto Extend = BodyBeforeRet(Env.CompileBytes({0x0F, 0xBE, 0xC4, 0xC3}));
      CHECK(CountContaining(Extend, "sbfx w4, w4, #8, #8") == 1);
      CHECK(CountContaining(Extend, "lsr ") == 0);

      // mov al, bh
      const auto Copy = BodyBeforeRet(Env.CompileBytes({0x88, 0xF8, 0xC3}));
      CHECK(CountContaining(Copy, "bfxil x4, x6, #8, #8") == 1);
      CHECK(CountContaining(Copy, "lsr ") == 0);

      // sar ch, 4; cmp esi, edi. The carry from SAR is dead.
      const auto Shift = BodyBeforeRet(Env.CompileBytes({0xC0, 0xFD, 4, 0x39, 0xFE, 0xC3}));
      CHECK(CountContaining(Shift, "sbfx ") == 1);
      CHECK(CountContaining(Shift, "#12, #4") == 1);
      CHECK(CountContaining(Shift, "lsr ") == 0);

      // xchg al, bh must save the old BH before writing it.
      const auto Swap = BodyBeforeRet(Env.CompileBytes({0x86, 0xC7, 0xC3}));
      CHECK(CountContaining(Swap, "mov ") == 0);
    }
  }

  SECTION("Dynamic BZHI and BEXTR eliminate constant -1 via csetm") {
    for (const bool FlagM : {true, false}) {
      for (const bool CSSC : {false, true}) {
        JITEnv Env(FlagM, /*SupportsAPFLG=*/false, /*CaptureDisasm=*/true, CSSC);

        // bzhi eax, ebx, ecx; setc dl; setz sil; xor r8d, r8d; ret -> csetm + lsl + bics, zero csel/movn
        {
          const auto Body =
            BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x70, 0xF5, 0xC3, 0x0F, 0x92, 0xC2, 0x40, 0x0F, 0x94, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
          CHECK(CountContaining(Body, "csetm ") == 1);
          CHECK(CountContaining(Body, "bics ") == 1);
          CHECK(CountContaining(Body, "csel ") == 0);
          CHECK(CountContaining(Body, "movn ") == 0);
          if (!FlagM) {
            CHECK(CountContaining(Body, "ubfx ") == 0);
          }
        }

        // bzhi rax, rbx, rcx; setc dl; setz sil; xor r8d, r8d; ret
        {
          const auto Body =
            BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0xF0, 0xF5, 0xC3, 0x0F, 0x92, 0xC2, 0x40, 0x0F, 0x94, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
          CHECK(CountContaining(Body, "csetm ") == 1);
          CHECK(CountContaining(Body, "bics ") == 1);
          CHECK(CountContaining(Body, "csel ") == 0);
        }

        // Dynamic 64-bit bextr rax, rbx, rcx; cmovz rsi, rdi; xor r8d, r8d; ret -> csetm + lsr #8
        {
          const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0xF0, 0xF7, 0xC3, 0x48, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
          CHECK(CountContaining(Body, "csetm ") == 1);
          CHECK(CountContaining(Body, "movn ") == 0);
          CHECK(CountContaining(Body, "lsr ") >= 2);
        }

        // Dynamic 32-bit bextr eax, ebx, ecx; cmovz esi, edi; xor r8d, r8d; ret
        {
          const auto Body = BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x70, 0xF7, 0xC3, 0x0F, 0x44, 0xF7, 0x45, 0x31, 0xC0, 0xC3}));
          if (CSSC) {
            CHECK(CountContaining(Body, "umin ") == 1);
          } else {
            CHECK(CountContaining(Body, "csetm ") == 1);
            CHECK(CountContaining(Body, "movn ") == 0);
          }
        }
      }
    }
  }

  SECTION("BLSMSK uses ccmp unconditionally; BLSI/BLSR use ccmn/ccmp on non-FlagM and preserve ands on FlagM") {
    for (const bool FlagM : {true, false}) {
      JITEnv Env(FlagM, /*SupportsAPFLG=*/false, /*CaptureDisasm=*/true);

      // blsmsk eax, ebx; setc dl; setz sil; xor r8d, r8d; ret -> subs + eor + ccmp (no tst/rmif/mrs/msr)
      {
        const auto Body =
          BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x78, 0xF3, 0xD3, 0x0F, 0x92, 0xC2, 0x40, 0x0F, 0x94, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ccmp ") == 1);
        CHECK(CountContaining(Body, "tst ") == 0);
        CHECK(CountContaining(Body, "rmif ") == 0);
        CHECK(CountContaining(Body, "mrs ") == 0);
        CHECK(CountContaining(Body, "msr ") == 0);
      }

      // blsi eax, ebx; setc dl; setz sil; xor r8d, r8d; ret
      {
        const auto Body =
          BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x78, 0xF3, 0xDB, 0x0F, 0x92, 0xC2, 0x40, 0x0F, 0x94, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
        if (FlagM) {
          CHECK(CountContaining(Body, "ands ") == 1);
        } else {
          CHECK(CountContaining(Body, "ccmn ") == 1);
          CHECK(CountContaining(Body, "mrs ") == 0);
          CHECK(CountContaining(Body, "msr ") == 0);
        }
      }

      // blsr eax, ebx; setc dl; setz sil; xor r8d, r8d; ret
      {
        const auto Body =
          BodyBeforeRet(Env.CompileBytes({0xC4, 0xE2, 0x78, 0xF3, 0xCB, 0x0F, 0x92, 0xC2, 0x40, 0x0F, 0x94, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
        if (FlagM) {
          CHECK(CountContaining(Body, "ands ") == 1);
        } else {
          CHECK(CountContaining(Body, "ccmp ") == 1);
          CHECK(CountContaining(Body, "mrs ") == 0);
          CHECK(CountContaining(Body, "msr ") == 0);
        }
      }
    }
  }

  SECTION("Narrow immediate SHR/SAR and RCL/RCR/non-FlagM SHR flag fusion") {
    for (const bool FlagM : {true, false}) {
      JITEnv Env(FlagM, /*SupportsAPFLG=*/false, /*CaptureDisasm=*/true);

      // shr al, 3; xor r8d, r8d; ret -> direct ubfx (no uxtb + lsr)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC0, 0xE8, 0x03, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ubfx ") == 1);
        CHECK(CountContaining(Body, "uxtb ") == 0);
      }

      // sar ax, 5; xor r8d, r8d; ret -> direct sbfx (no sxth + asr)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0xC1, 0xF8, 0x05, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "sbfx ") == 1);
        CHECK(CountContaining(Body, "sxth ") == 0);
      }

      // rcl eax, imm8=1 (C1 D0 01); adc edx, 0; ret -> fuses into adcs on FlagM, single 2-bit bfi on non-FlagM
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC1, 0xD0, 0x01, 0x83, 0xD2, 0x00, 0xC3}));
        if (FlagM) {
          CHECK(CountContaining(Body, "adcs ") >= 1);
        } else {
          CHECK(CountContaining(Body, "#28, #2") == 1);
        }
      }

      // rcl al, imm8=1 (C0 D0 01); adc edx, 0; ret -> direct 1-bit path, no branch/cascade
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC0, 0xD0, 0x01, 0x83, 0xD2, 0x00, 0xC3}));
        CHECK(CountContaining(Body, "cbz ") == 0);
        CHECK(CountContaining(Body, "cbnz ") == 0);
        if (FlagM) {
          CHECK(CountContaining(Body, "rmif ") == 1);
        } else {
          CHECK(CountContaining(Body, "#28, #2") == 1);
        }
      }

      // rcr al, imm8=1 (C0 D8 01); adc edx, 0; ret -> direct 1-bit path, no branch/cascade
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC0, 0xD8, 0x01, 0x83, 0xD2, 0x00, 0xC3}));
        CHECK(CountContaining(Body, "cbz ") == 0);
        CHECK(CountContaining(Body, "cbnz ") == 0);
      }

      // rcl al, 2 (C0 D0 02) & rcr ax, 2 (66 C1 D8 02); setc dl; xor r8d, r8d; ret -> UBFX+ORR without uxtb/uxth
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0xC0, 0xD0, 0x02, 0x0F, 0x92, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "uxtb ") == 0);
        CHECK(CountContaining(Body, "ubfx ") >= 1);
      }
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x66, 0xC1, 0xD8, 0x02, 0x0F, 0x92, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "uxth ") == 0);
        CHECK(CountContaining(Body, "ubfx ") >= 1);
      }

      // Non-FlagM shr eax, 1 / rcr eax, 1 fuse C+V into single 2-bit BFI (#28, #2)
      if (!FlagM) {
        const auto BodyShr = BodyBeforeRet(Env.CompileBytes({0xD1, 0xE8, 0x0F, 0x90, 0xC2, 0x83, 0xD1, 0x00, 0xC3}));
        CHECK(CountContaining(BodyShr, "#28, #2") == 1);

        const auto BodyRcr = BodyBeforeRet(Env.CompileBytes({0xD1, 0xD8, 0x0F, 0x90, 0xC2, 0x83, 0xD1, 0x00, 0xC3}));
        CHECK(CountContaining(BodyRcr, "#28, #2") == 1);
      }
    }
  }

  SECTION("Self-operand SHLD/SHRD, shift-by-0, and ALU self/const reductions") {
    for (const bool APFLG : {false, true}) {
      JITEnv Env(/*SupportsFlagM=*/true, APFLG, /*CaptureDisasm=*/true);

      // shld eax, eax, cl; xor r8d, r8d; ret -> ror (neg cl)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x0F, 0xA5, 0xC0, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ror ") == 1);
        CHECK(CountContaining(Body, "mvn ") == 0);
      }

      // shrd rax, rax, cl; xor r8d, r8d; ret -> ror (cl)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x0F, 0xAD, 0xC0, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "ror ") == 1);
        CHECK(CountContaining(Body, "mvn ") == 0);
      }

      // shl rax, 0; shr rax, 0; sar rax, 0; rol rax, 0; ror rax, 0; ret -> true no-ops
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes(
          {0x48, 0xC1, 0xE0, 0x00, 0x48, 0xC1, 0xE8, 0x00, 0x48, 0xC1, 0xF8, 0x00, 0x48, 0xC1, 0xC0, 0x00, 0x48, 0xC1, 0xC8, 0x00, 0xC3}));
        CHECK(CountContaining(Body, "lsl ") == 0);
        CHECK(CountContaining(Body, "lsr ") == 0);
        CHECK(CountContaining(Body, "asr ") == 0);
        CHECK(CountContaining(Body, "ror ") == 0);
      }

      // cmp al, al; setz dl; xor r8d, r8d; ret -> subs wzr, wzr (no lsl #24)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x38, 0xC0, 0x0F, 0x94, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "lsl #24") == 0);
      }

      // add eax, 0; setc dl; setz sil; xor r8d, r8d; ret -> subs (no cfinv, no add)
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x83, 0xC0, 0x00, 0x0F, 0x92, 0xC2, 0x40, 0x0F, 0x94, 0xC6, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "cfinv") == 0);
        CHECK(CountContaining(Body, "adds ") == 0);
      }

      // and rax, -1; setz dl; xor r8d, r8d; ret -> no movn / and
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x48, 0x83, 0xE0, 0xFF, 0x0F, 0x94, 0xC2, 0x45, 0x31, 0xC0, 0xC3}));
        CHECK(CountContaining(Body, "movn ") == 0);
        CHECK(CountContaining(Body, "and ") == 0);
      }

      // xor ecx, ecx; adc eax, ecx; ret -> adcs with wzr
      {
        const auto Body = BodyBeforeRet(Env.CompileBytes({0x31, 0xC9, 0x11, 0xC8, 0xC3}));
        CHECK(CountContaining(Body, "wzr") >= 1);
      }
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("ScalarOpcodeDispatcherOpt - high-byte moves, exchanges, IMUL and SAR") {
  auto Configs = GetExecutableConfigs();
#ifdef VIXL_SIMULATOR
  // VIXL can run these sequences but does not model the APFLG bits of NZCV.
  Configs.push_back({true, true});
#endif
  for (auto Cfg : Configs) {
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    uint64_t FlagsMask = FLAG_ALL6;
#ifdef VIXL_SIMULATOR
    if (Cfg.SupportsAPFLG) {
      FlagsMask &= ~(FLAG_PF | FLAG_AF);
    }
#endif
    const auto Run = [&](uint64_t A, uint64_t B, uint64_t Count, uint64_t Flags) {
      Regs[FEXCore::X86State::REG_RAX] = A;
      Regs[FEXCore::X86State::REG_RBX] = B;
      Regs[FEXCore::X86State::REG_RCX] = Count;
      Regs[FEXCore::X86State::REG_R10] = Flags;
      Env.RunLoadedGuest();
      return Regs[FEXCore::X86State::REG_R11] & FlagsMask;
    };
    constexpr uint64_t A = 0xFEDC'BA98'7654'3281ULL;
    constexpr uint64_t B = 0x0123'4567'89AB'00CDULL;
    const auto CheckMove = [&](std::initializer_list<uint8_t> Code, auto Expected) {
      Env.LoadCode(WrapWithFlags(Code));
      for (unsigned Byte = 0; Byte < 256; ++Byte) {
        const uint64_t Input = (A & ~0xFF00ULL) | (Byte << 8);
        const uint64_t Flags = Byte & 1 ? FLAG_ALL6 : 0;
        CAPTURE(Byte, Cfg.SupportsFlagM, Cfg.SupportsAPFLG);
        CHECK(Run(Input, B | ((Byte ^ 0xFFU) << 8), 0, Flags) == (Flags & FlagsMask));
        CHECK(Regs[FEXCore::X86State::REG_RAX] == Expected(Input, Byte));
      }
    };
    // mov al, ah and mov al, bh
    CheckMove({0x88, 0xE0}, [](uint64_t X, unsigned V) { return (X & ~0xFFULL) | V; });
    CheckMove({0x88, 0xF8}, [](uint64_t X, unsigned V) { return (X & ~0xFFULL) | (V ^ 0xFFU); });
    // movsx eax, ah and movsx ax, bh
    CheckMove({0x0F, 0xBE, 0xC4}, [](uint64_t, unsigned V) { return static_cast<uint32_t>(static_cast<int8_t>(V)); });
    CheckMove({0x66, 0x0F, 0xBE, 0xC7},
              [](uint64_t X, unsigned V) { return (X & ~0xFFFFULL) | static_cast<uint16_t>(static_cast<int8_t>(V ^ 0xFFU)); });

    Env.LoadCode(WrapWithFlags({0x86, 0xE3})); // xchg ah, bl
    CHECK(Run(A, B, 0, FLAG_ALL6) == FlagsMask);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == ((A & ~0xFF00ULL) | ((B & 0xFF) << 8)));
    CHECK(Regs[FEXCore::X86State::REG_RBX] == ((B & ~0xFFULL) | ((A >> 8) & 0xFF)));

    Env.LoadCode(WrapWithFlags({0xF6, 0xEF})); // imul bh
    for (unsigned Byte = 0; Byte < 256; ++Byte) {
      const int Product = static_cast<int8_t>(A) * static_cast<int8_t>(Byte);
      const bool Overflow = Product < -128 || Product > 127;
      CHECK((Run(A, B | (Byte << 8), 0, 0) & (FLAG_CF | FLAG_OF)) == (Overflow ? FLAG_CF | FLAG_OF : 0));
      CHECK(Regs[FEXCore::X86State::REG_RAX] == ((A & ~0xFFFFULL) | static_cast<uint16_t>(Product)));
    }

    for (const uint8_t Count : {0, 1, 4, 7, 8, 9, 31, 32, 63, 64}) {
      for (const bool Variable : {false, true}) {
        Env.LoadCode(Variable ? WrapWithFlags({0xD2, 0xFC}) : WrapWithFlags({0xC0, 0xFC, Count})); // sar ah, cl/imm8
        for (const uint8_t Byte : {0, 1, 2, 0x7F, 0x80, 0x81, 0xFE, 0xFF}) {
          CAPTURE(Byte, Count, Variable, Cfg.SupportsFlagM, Cfg.SupportsAPFLG);
          const unsigned Shift = Count & 31;
          const uint8_t Result = static_cast<int8_t>(Byte) >> Shift;
          const auto Flags = Run((A & ~0xFF00ULL) | (Byte << 8), B, Count, FLAG_ALL6);
          CHECK(Regs[FEXCore::X86State::REG_RAX] == ((A & ~0xFF00ULL) | (Result << 8)));
          if (!Shift) {
            CHECK(Flags == FlagsMask);
          } else {
            const uint64_t CF = (static_cast<int8_t>(Byte) >> (Shift - 1)) & 1;
            const uint64_t Expected = CF | (Result == 0 ? FLAG_ZF : 0) | (Result & 0x80 ? FLAG_SF : 0) | (EvenParity8(Result) ? FLAG_PF : 0);
            const uint64_t Defined = FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_PF | (Shift == 1 ? FLAG_OF : 0);
            CHECK((Flags & Defined) == (Expected & FlagsMask));
          }
        }
      }
    }
  }
}

TEST_CASE("ScalarOpcodeDispatcherOpt - Dynamic BZHI, BEXTR, BLSMSK/BLSI/BLSR execution") {
  constexpr std::array<uint64_t, 10> Values {
    0ULL,
    1ULL,
    2ULL,
    0x7FFF'FFFFULL,
    0x8000'0000ULL,
    0xFFFF'FFFFULL,
    0x8000'0000'0000'0000ULL,
    0x7FFF'FFFF'FFFF'FFFFULL,
    ~0ULL,
    0xDEAD'BEEF'CAFE'BABEULL,
  };
  constexpr std::array<uint64_t, 14> Indices {0, 1, 7, 16, 31, 32, 33, 63, 64, 65, 128, 255, 0x105, 0x140};

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& State = Env.Thread->CurrentFrame->State;

    // 1. Dynamic 32-bit and 64-bit BZHI (normal + dst==src + dst==idx aliasing)
    {
      // bzhi eax, ebx, ecx (C4 E2 70 F5 C3)
      Env.LoadCode(WrapWithFlags({0xC4, 0xE2, 0x70, 0xF5, 0xC3}));
      for (const uint64_t V : Values) {
        for (const uint64_t I : Indices) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0x5555'5555'5555'5555ULL;
          State.gregs[FEXCore::X86State::REG_RBX] = V;
          State.gregs[FEXCore::X86State::REG_RCX] = I;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          const uint32_t V32 = static_cast<uint32_t>(V);
          const uint32_t Idx8 = static_cast<uint32_t>(I & 0xFFU);
          const uint32_t Exp = Idx8 >= 32U ? V32 : (Idx8 == 0U ? 0U : (V32 & ((1U << Idx8) - 1U)));
          const uint64_t ExpF = (Idx8 >= 32U ? FLAG_CF : 0ULL) | (Exp == 0U ? FLAG_ZF : 0ULL) | ((Exp >> 31) ? FLAG_SF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF)) == ExpF);
        }
      }

      // bzhi rax, rbx, rcx (C4 E2 F0 F5 C3)
      Env.LoadCode(WrapWithFlags({0xC4, 0xE2, 0xF0, 0xF5, 0xC3}));
      for (const uint64_t V : Values) {
        for (const uint64_t I : Indices) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0x5555'5555'5555'5555ULL;
          State.gregs[FEXCore::X86State::REG_RBX] = V;
          State.gregs[FEXCore::X86State::REG_RCX] = I;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          const uint32_t Idx8 = static_cast<uint32_t>(I & 0xFFU);
          const uint64_t Exp = Idx8 >= 64U ? V : (Idx8 == 0U ? 0ULL : (V & ((1ULL << Idx8) - 1ULL)));
          const uint64_t ExpF = (Idx8 >= 64U ? FLAG_CF : 0ULL) | (Exp == 0ULL ? FLAG_ZF : 0ULL) | ((Exp >> 63) ? FLAG_SF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF)) == ExpF);
        }
      }
    }

    // 2. Dynamic 32-bit and 64-bit BEXTR
    {
      constexpr std::array<uint32_t, 7> Starts {0, 1, 7, 31, 32, 63, 64};
      constexpr std::array<uint32_t, 7> Lens {0, 1, 8, 31, 32, 63, 64};

      // bextr eax, ebx, ecx (C4 E2 70 F7 C3)
      Env.LoadCode(WrapWithFlags({0xC4, 0xE2, 0x70, 0xF7, 0xC3}));
      for (const uint64_t V : {0ULL, 0x8000'0001ULL, 0xDEAD'BEEFULL, 0xFFFF'FFFFULL}) {
        for (const uint32_t S : Starts) {
          for (const uint32_t L : Lens) {
            State.gregs[FEXCore::X86State::REG_RBX] = V;
            State.gregs[FEXCore::X86State::REG_RCX] = S | (L << 8) | 0xBEEF'0000ULL;
            State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
            Env.RunLoadedGuest();

            const uint32_t V32 = static_cast<uint32_t>(V);
            const uint32_t Exp = (S >= 32U || L == 0U) ? 0U : (L >= 32U ? (V32 >> S) : ((V32 >> S) & ((1U << L) - 1U)));
            const uint64_t ExpF = (Exp == 0U ? FLAG_ZF : 0ULL);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_OF)) == ExpF);
          }
        }
      }

      // bextr rax, rbx, rcx (C4 E2 F0 F7 C3)
      Env.LoadCode(WrapWithFlags({0xC4, 0xE2, 0xF0, 0xF7, 0xC3}));
      for (const uint64_t V : {0ULL, 0x8000'0000'0000'0001ULL, 0xDEAD'BEEF'CAFE'BABEULL, ~0ULL}) {
        for (const uint32_t S : Starts) {
          for (const uint32_t L : Lens) {
            State.gregs[FEXCore::X86State::REG_RBX] = V;
            State.gregs[FEXCore::X86State::REG_RCX] = uint64_t {S} | (uint64_t {L} << 8) | 0x1234'5678'0000'0000ULL;
            State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
            Env.RunLoadedGuest();

            const uint64_t Exp = (S >= 64U || L == 0U) ? 0ULL : (L >= 64U ? (V >> S) : ((V >> S) & ((1ULL << L) - 1ULL)));
            const uint64_t ExpF = (Exp == 0ULL ? FLAG_ZF : 0ULL);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_OF)) == ExpF);
          }
        }
      }
    }

    // 3. BLSMSK, BLSI, BLSR (32-bit and 64-bit)
    {
      for (const bool Is64 : {false, true}) {
        const uint8_t Vex2 = Is64 ? 0xF8 : 0x78;
        // blsmsk dst=rax, src=rbx: C4 E2 Vex2 F3 D3
        Env.LoadCode(WrapWithFlags({0xC4, 0xE2, Vex2, 0xF3, 0xD3}));
        for (const uint64_t V : Values) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'AAAA'AAAA'AAAAULL;
          State.gregs[FEXCore::X86State::REG_RBX] = V;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
          const uint64_t MV = V & Mask;
          const uint64_t Exp = (MV ^ (MV - 1ULL)) & Mask;
          const uint64_t SignBit = Is64 ? (1ULL << 63) : (1ULL << 31);
          const uint64_t ExpF = (MV == 0ULL ? FLAG_CF : 0ULL) | ((Exp & SignBit) ? FLAG_SF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF)) == ExpF);
        }

        // blsi dst=rax, src=rbx: C4 E2 Vex2 F3 DB
        Env.LoadCode(WrapWithFlags({0xC4, 0xE2, Vex2, 0xF3, 0xDB}));
        for (const uint64_t V : Values) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'AAAA'AAAA'AAAAULL;
          State.gregs[FEXCore::X86State::REG_RBX] = V;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
          const uint64_t MV = V & Mask;
          const uint64_t Exp = (MV & (0ULL - MV)) & Mask;
          const uint64_t SignBit = Is64 ? (1ULL << 63) : (1ULL << 31);
          const uint64_t ExpF = (MV != 0ULL ? FLAG_CF : 0ULL) | (Exp == 0ULL ? FLAG_ZF : 0ULL) | ((Exp & SignBit) ? FLAG_SF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF)) == ExpF);
        }

        // blsr dst=rax, src=rbx: C4 E2 Vex2 F3 CB
        Env.LoadCode(WrapWithFlags({0xC4, 0xE2, Vex2, 0xF3, 0xCB}));
        for (const uint64_t V : Values) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'AAAA'AAAA'AAAAULL;
          State.gregs[FEXCore::X86State::REG_RBX] = V;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
          const uint64_t MV = V & Mask;
          const uint64_t Exp = (MV & (MV - 1ULL)) & Mask;
          const uint64_t SignBit = Is64 ? (1ULL << 63) : (1ULL << 31);
          const uint64_t ExpF = (MV == 0ULL ? FLAG_CF : 0ULL) | (Exp == 0ULL ? FLAG_ZF : 0ULL) | ((Exp & SignBit) ? FLAG_SF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_OF)) == ExpF);
        }
      }
    }
  }
}

TEST_CASE("ScalarOpcodeDispatcherOpt - Shifts, rotates, SHLD/SHRD, and RCL/RCR imm8=1 execution") {
  constexpr uint64_t Upper8 = 0xCAFE'BABE'DEAD'BE00ULL;
  constexpr uint64_t Upper16 = 0xCAFE'BABE'DEAD'0000ULL;
  constexpr std::array<uint8_t, 9> Vals8 {0x00, 0x01, 0x3F, 0x40, 0x7F, 0x80, 0xBF, 0xC0, 0xFF};
  constexpr std::array<uint16_t, 9> Vals16 {0x0000, 0x0001, 0x3FFF, 0x4000, 0x7FFF, 0x8000, 0xBFFF, 0xC000, 0xFFFF};
  constexpr std::array<uint64_t, 8> Vals64 {
    0ULL, 1ULL, 0x3FFF'FFFFULL, 0x7FFF'FFFFULL, 0x8000'0000ULL, 0xC000'0000'0000'0001ULL, 0x8000'0000'0000'0000ULL, ~0ULL,
  };

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& State = Env.Thread->CurrentFrame->State;

    // 1. 8-bit SHR/SAR immediate (al and ah) across counts 0, 1, 3, 7, 8, 9, 31
    for (const uint8_t Shift : {uint8_t {0}, uint8_t {1}, uint8_t {3}, uint8_t {7}, uint8_t {8}, uint8_t {9}, uint8_t {31}}) {
      for (const bool IsSar : {false, true}) {
        const uint8_t ModRMAl = IsSar ? 0xF8 : 0xE8;
        Env.LoadCode(WrapWithFlags({0xC0, ModRMAl, Shift}));
        for (const uint8_t V : Vals8) {
          for (const uint64_t InitF : {uint64_t {0}, FLAG_ALL6}) {
            State.gregs[FEXCore::X86State::REG_RAX] = Upper8 | V;
            State.gregs[FEXCore::X86State::REG_R10] = InitF;
            Env.RunLoadedGuest();

            if (Shift == 0) {
              REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper8 | V));
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == InitF);
            } else {
              uint8_t Exp = 0;
              bool ExpCF = false;
              if (IsSar) {
                const int8_t SV = static_cast<int8_t>(V);
                Exp = Shift >= 8 ? static_cast<uint8_t>(SV < 0 ? 0xFF : 0x00) : static_cast<uint8_t>(SV >> Shift);
                ExpCF = Shift >= 8 ? (SV < 0) : (((V >> (Shift - 1)) & 1U) != 0);
              } else {
                Exp = Shift >= 8 ? 0 : static_cast<uint8_t>(V >> Shift);
                ExpCF = Shift > 8 ? false : (((V >> (Shift - 1)) & 1U) != 0);
              }
              uint64_t ExpF = (ExpCF ? FLAG_CF : 0ULL) | (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp & 0x80U) ? FLAG_SF : 0ULL) |
                              (EvenParity8(Exp) ? FLAG_PF : 0ULL);
              uint64_t CheckMask = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF;
              if (Shift == 1) {
                CheckMask |= FLAG_OF;
                if (!IsSar && (V & 0x80U)) {
                  ExpF |= FLAG_OF;
                }
              }
              REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper8 | Exp));
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & CheckMask) == ExpF);
            }
          }
        }
      }
    }

    // 2. 16-bit SHR/SAR immediate across counts 0, 1, 5, 15, 16, 17, 31
    for (const uint8_t Shift : {uint8_t {0}, uint8_t {1}, uint8_t {5}, uint8_t {15}, uint8_t {16}, uint8_t {17}, uint8_t {31}}) {
      for (const bool IsSar : {false, true}) {
        const uint8_t ModRMAx = IsSar ? 0xF8 : 0xE8;
        Env.LoadCode(WrapWithFlags({0x66, 0xC1, ModRMAx, Shift}));
        for (const uint16_t V : Vals16) {
          State.gregs[FEXCore::X86State::REG_RAX] = Upper16 | V;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          if (Shift == 0) {
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper16 | V));
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == FLAG_ALL6);
          } else {
            uint16_t Exp = 0;
            bool ExpCF = false;
            if (IsSar) {
              const int16_t SV = static_cast<int16_t>(V);
              Exp = Shift >= 16 ? static_cast<uint16_t>(SV < 0 ? 0xFFFF : 0x0000) : static_cast<uint16_t>(SV >> Shift);
              ExpCF = Shift >= 16 ? (SV < 0) : (((V >> (Shift - 1)) & 1U) != 0);
            } else {
              Exp = Shift >= 16 ? 0 : static_cast<uint16_t>(V >> Shift);
              ExpCF = Shift > 16 ? false : (((V >> (Shift - 1)) & 1U) != 0);
            }
            uint64_t ExpF = (ExpCF ? FLAG_CF : 0ULL) | (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp & 0x8000U) ? FLAG_SF : 0ULL) |
                            (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL);
            uint64_t CheckMask = FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF;
            if (Shift == 1) {
              CheckMask |= FLAG_OF;
              if (!IsSar && (V & 0x8000U)) {
                ExpF |= FLAG_OF;
              }
            }
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper16 | Exp));
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & CheckMask) == ExpF);
          }
        }
      }
    }

    // 3. 8/16/32/64-bit ROL & ROR immediate (0, 1, 3, 8, 16, 32) preserving SF/ZF/PF/AF
    for (const bool Left : {true, false}) {
      // 8-bit al & ah
      for (const uint8_t Shift : {uint8_t {0}, uint8_t {1}, uint8_t {3}, uint8_t {8}, uint8_t {16}}) {
        const uint8_t ModRM = Left ? 0xC0 : 0xC8;
        Env.LoadCode(WrapWithFlags({0xC0, ModRM, Shift}));
        for (const uint8_t V : Vals8) {
          for (const uint64_t BaseF : {FLAG_ZF | FLAG_PF | FLAG_AF, FLAG_SF | FLAG_CF | FLAG_OF}) {
            State.gregs[FEXCore::X86State::REG_RAX] = Upper8 | V;
            State.gregs[FEXCore::X86State::REG_R10] = BaseF;
            Env.RunLoadedGuest();

            const unsigned Eff = Shift & 7U;
            const uint8_t Exp =
              Eff == 0 ? V : (Left ? static_cast<uint8_t>((V << Eff) | (V >> (8U - Eff))) : static_cast<uint8_t>((V >> Eff) | (V << (8U - Eff))));
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper8 | Exp));

            const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
            if (Shift == 0) {
              REQUIRE(GotF == BaseF);
            } else {
              const bool ExpCF = Left ? ((Exp & 1U) != 0) : ((Exp & 0x80U) != 0);
              uint64_t KeepMask = FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF;
              REQUIRE((GotF & KeepMask) == (BaseF & KeepMask));
              REQUIRE(((GotF & FLAG_CF) != 0) == ExpCF);
              if (Shift == 1) {
                const bool ExpOF = Left ? ((((Exp >> 7) ^ (Exp & 1U)) & 1U) != 0) : ((((Exp >> 7) ^ (Exp >> 6)) & 1U) != 0);
                REQUIRE(((GotF & FLAG_OF) != 0) == ExpOF);
              }
            }
          }
        }
      }

      // 16-bit ax (1, 5, 16)
      for (const uint8_t Shift : {uint8_t {0}, uint8_t {1}, uint8_t {5}, uint8_t {16}}) {
        const uint8_t ModRM = Left ? 0xC0 : 0xC8;
        Env.LoadCode(WrapWithFlags({0x66, 0xC1, ModRM, Shift}));
        for (const uint16_t V : Vals16) {
          const uint64_t BaseF = FLAG_SF | FLAG_PF | FLAG_AF;
          State.gregs[FEXCore::X86State::REG_RAX] = Upper16 | V;
          State.gregs[FEXCore::X86State::REG_R10] = BaseF;
          Env.RunLoadedGuest();

          const unsigned Eff = Shift & 15U;
          const uint16_t Exp =
            Eff == 0 ? V :
                       (Left ? static_cast<uint16_t>((V << Eff) | (V >> (16U - Eff))) : static_cast<uint16_t>((V >> Eff) | (V << (16U - Eff))));
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper16 | Exp));
          const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
          if (Shift == 0) {
            REQUIRE(GotF == BaseF);
          } else {
            const bool ExpCF = Left ? ((Exp & 1U) != 0) : ((Exp & 0x8000U) != 0);
            REQUIRE((GotF & (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF)) == BaseF);
            REQUIRE(((GotF & FLAG_CF) != 0) == ExpCF);
            if (Shift == 1) {
              const bool ExpOF = Left ? ((((Exp >> 15) ^ (Exp & 1U)) & 1U) != 0) : ((((Exp >> 15) ^ (Exp >> 14)) & 1U) != 0);
              REQUIRE(((GotF & FLAG_OF) != 0) == ExpOF);
            }
          }
        }
      }

      // 32-bit eax & 64-bit rax (count=1 and count=0/32/64)
      for (const bool Is64 : {false, true}) {
        const uint8_t ModRM = Left ? 0xC0 : 0xC8;
        if (Is64) {
          Env.LoadCode(WrapWithFlags({0x48, 0xD1, ModRM}));
        } else {
          Env.LoadCode(WrapWithFlags({0xD1, ModRM}));
        }
        for (const uint64_t V : Vals64) {
          const uint64_t BaseF = FLAG_ZF | FLAG_PF | FLAG_AF;
          State.gregs[FEXCore::X86State::REG_RAX] = V;
          State.gregs[FEXCore::X86State::REG_R10] = BaseF;
          Env.RunLoadedGuest();

          const unsigned Bits = Is64 ? 64U : 32U;
          const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
          const uint64_t MV = V & Mask;
          const uint64_t Exp = Left ? (((MV << 1) | (MV >> (Bits - 1))) & Mask) : (((MV >> 1) | (MV << (Bits - 1))) & Mask);
          const bool ExpCF = Left ? ((Exp & 1ULL) != 0) : (((Exp >> (Bits - 1)) & 1ULL) != 0);
          const bool ExpOF =
            Left ? ((((Exp >> (Bits - 1)) ^ (Exp & 1ULL)) & 1ULL) != 0) : ((((Exp >> (Bits - 1)) ^ (Exp >> (Bits - 2))) & 1ULL) != 0);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
          REQUIRE((GotF & (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF)) == BaseF);
          REQUIRE(((GotF & FLAG_CF) != 0) == ExpCF);
          REQUIRE(((GotF & FLAG_OF) != 0) == ExpOF);
        }
      }
    }

    // 4. 16/32/64-bit SHLD imm=1 (exact CF, OF, SF, ZF, PF) and 32/64-bit self SHLD/SHRD by CL
    {
      // shld ax, bx, 1 (66 0F A4 D8 01)
      Env.LoadCode(WrapWithFlags({0x66, 0x0F, 0xA4, 0xD8, 0x01}));
      for (const uint16_t A : Vals16) {
        for (const uint16_t B : {uint16_t {0x0000}, uint16_t {0x8000}, uint16_t {0xFFFF}}) {
          State.gregs[FEXCore::X86State::REG_RAX] = Upper16 | A;
          State.gregs[FEXCore::X86State::REG_RBX] = B;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();

          const uint16_t Exp = static_cast<uint16_t>((A << 1) | (B >> 15));
          const uint64_t ExpF = ((A & 0x8000U) ? FLAG_CF : 0ULL) | ((((A ^ Exp) & 0x8000U) != 0) ? FLAG_OF : 0ULL) |
                                (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp & 0x8000U) ? FLAG_SF : 0ULL) |
                                (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper16 | Exp));
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == ExpF);
        }
      }

      // shld eax, ebx, 1 (0F A4 D8 01) and shld rax, rbx, 1 (48 0F A4 D8 01)
      for (const bool Is64 : {false, true}) {
        if (Is64) {
          Env.LoadCode(WrapWithFlags({0x48, 0x0F, 0xA4, 0xD8, 0x01}));
        } else {
          Env.LoadCode(WrapWithFlags({0x0F, 0xA4, 0xD8, 0x01}));
        }
        for (const uint64_t A : Vals64) {
          for (const uint64_t B : {0ULL, 0x8000'0000ULL, 0x8000'0000'0000'0000ULL, ~0ULL}) {
            State.gregs[FEXCore::X86State::REG_RAX] = A;
            State.gregs[FEXCore::X86State::REG_RBX] = B;
            State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
            Env.RunLoadedGuest();

            const unsigned Bits = Is64 ? 64U : 32U;
            const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
            const uint64_t MA = A & Mask;
            const uint64_t MB = B & Mask;
            const uint64_t Exp = ((MA << 1) | (MB >> (Bits - 1))) & Mask;
            const uint64_t Sign = 1ULL << (Bits - 1);
            const uint64_t ExpF = ((MA & Sign) ? FLAG_CF : 0ULL) | (((MA ^ Exp) & Sign) ? FLAG_OF : 0ULL) | (Exp == 0 ? FLAG_ZF : 0ULL) |
                                  ((Exp & Sign) ? FLAG_SF : 0ULL) | (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == ExpF);
          }
        }
      }

      // Self-operand shld/shrd r, r, cl (32/64-bit)
      for (const bool Is64 : {false, true}) {
        for (const bool IsRight : {false, true}) {
          const uint8_t Op = IsRight ? 0xAD : 0xA5;
          if (Is64) {
            Env.LoadCode(WrapWithFlags({0x48, 0x0F, Op, 0xC0}));
          } else {
            Env.LoadCode(WrapWithFlags({0x0F, Op, 0xC0}));
          }
          for (const uint64_t C : {0ULL, 1ULL, 7ULL, 15ULL, 31ULL, 32ULL, 33ULL, 63ULL, 64ULL, 0x105ULL}) {
            const uint64_t V = 0x8123'4567'89AB'CDEFULL;
            State.gregs[FEXCore::X86State::REG_RAX] = V;
            State.gregs[FEXCore::X86State::REG_RCX] = C;
            State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
            Env.RunLoadedGuest();

            const unsigned Bits = Is64 ? 64U : 32U;
            const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
            const uint64_t MV = V & Mask;
            const unsigned S = static_cast<unsigned>(C & (Bits - 1U));
            const uint64_t Exp = S == 0 ? MV : (IsRight ? (((MV >> S) | (MV << (Bits - S))) & Mask) : (((MV << S) | (MV >> (Bits - S))) & Mask));
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
            if (S == 0) {
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == FLAG_ALL6);
            } else {
              const uint64_t Sign = 1ULL << (Bits - 1);
              const bool ExpCF = IsRight ? (((MV >> (S - 1)) & 1ULL) != 0) : (((MV >> (Bits - S)) & 1ULL) != 0);
              uint64_t ExpF = (ExpCF ? FLAG_CF : 0ULL) | (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp & Sign) ? FLAG_SF : 0ULL) |
                              (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL);
              uint64_t CheckMask = FLAG_CF | FLAG_ZF | FLAG_SF | FLAG_PF;
              if (S == 1) {
                CheckMask |= FLAG_OF;
                if (((MV ^ Exp) & Sign) != 0) {
                  ExpF |= FLAG_OF;
                }
              }
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & CheckMask) == ExpF);
            }
          }
        }
      }
    }

    // 5. RCL / RCR imm8 across 0, 1, 2, 7, 8, 9, 10 (8-bit) and 0, 1, 2, 15, 16, 17 (16-bit) & 32/64-bit count=1
    {
      for (const bool IsRcr : {false, true}) {
        const uint8_t ModRM = IsRcr ? 0xD8 : 0xD0;
        // 8-bit constant counts covering EffShift == 0, 1, 2..7, and 8 (== Size)
        for (const uint8_t Imm : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {7}, uint8_t {8}, uint8_t {9}, uint8_t {10}}) {
          for (const bool CarryFromAdd : {false, true}) {
            Env.LoadCode(WrapWithFlags({0xC0, ModRM, Imm}, CarryFromAdd));
            for (const uint8_t V : Vals8) {
              for (const bool CF : {false, true}) {
                State.gregs[FEXCore::X86State::REG_RAX] = Upper8 | V;
                State.gregs[FEXCore::X86State::REG_R10] = (CF ? FLAG_CF : 0ULL) | FLAG_ZF | FLAG_PF | FLAG_AF;
                State.gregs[FEXCore::X86State::REG_R12] = ~0ULL;
                State.gregs[FEXCore::X86State::REG_R13] = CF ? 1ULL : 0ULL;
                Env.RunLoadedGuest();

                const unsigned Eff = (Imm & 0x1FU) % 9U;
                uint8_t Exp = V;
                bool ExpCF = CF;
                for (unsigned Step = 0; Step < Eff; ++Step) {
                  if (IsRcr) {
                    const bool Bot = (Exp & 1U) != 0;
                    Exp = static_cast<uint8_t>((Exp >> 1) | (ExpCF ? 0x80U : 0U));
                    ExpCF = Bot;
                  } else {
                    const bool Top = (Exp & 0x80U) != 0;
                    Exp = static_cast<uint8_t>((Exp << 1) | (ExpCF ? 1U : 0U));
                    ExpCF = Top;
                  }
                }
                const bool ExpOF = IsRcr ? ((((Exp >> 7) ^ (Exp >> 6)) & 1U) != 0) : ((((Exp >> 7) ^ (ExpCF ? 1U : 0U)) & 1U) != 0);
                REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper8 | Exp));
                const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
                REQUIRE(((GotF & FLAG_CF) != 0) == ExpCF);
                if (Imm == 1) {
                  REQUIRE(((GotF & FLAG_OF) != 0) == ExpOF);
                }
                if (!CarryFromAdd) {
                  REQUIRE((GotF & (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF)) == (FLAG_ZF | FLAG_PF | FLAG_AF));
                }
              }
            }
          }
        }

        // 16-bit constant counts covering EffShift == 0, 1, 2, 15, 16 (== Size), 17 (== 0 mod 17)
        for (const uint8_t Imm : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {15}, uint8_t {16}, uint8_t {17}}) {
          Env.LoadCode(WrapWithFlags({0x66, 0xC1, ModRM, Imm}));
          for (const uint16_t V : Vals16) {
            for (const bool CF : {false, true}) {
              State.gregs[FEXCore::X86State::REG_RAX] = Upper16 | V;
              State.gregs[FEXCore::X86State::REG_R10] = (CF ? FLAG_CF : 0ULL) | FLAG_SF | FLAG_PF | FLAG_AF;
              Env.RunLoadedGuest();

              const unsigned Eff = (Imm & 0x1FU) % 17U;
              uint16_t Exp = V;
              bool ExpCF = CF;
              for (unsigned Step = 0; Step < Eff; ++Step) {
                if (IsRcr) {
                  const bool Bot = (Exp & 1U) != 0;
                  Exp = static_cast<uint16_t>((Exp >> 1) | (ExpCF ? 0x8000U : 0U));
                  ExpCF = Bot;
                } else {
                  const bool Top = (Exp & 0x8000U) != 0;
                  Exp = static_cast<uint16_t>((Exp << 1) | (ExpCF ? 1U : 0U));
                  ExpCF = Top;
                }
              }
              const bool ExpOF = IsRcr ? ((((Exp >> 15) ^ (Exp >> 14)) & 1U) != 0) : ((((Exp >> 15) ^ (ExpCF ? 1U : 0U)) & 1U) != 0);
              REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper16 | Exp));
              const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
              REQUIRE(((GotF & FLAG_CF) != 0) == ExpCF);
              if (Imm == 1) {
                REQUIRE(((GotF & FLAG_OF) != 0) == ExpOF);
              }
              REQUIRE((GotF & (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF)) == (FLAG_SF | FLAG_PF | FLAG_AF));
            }
          }
        }

        // 32-bit and 64-bit imm8=1
        for (const bool Is64 : {false, true}) {
          for (const bool CarryFromAdd : {false, true}) {
            if (Is64) {
              Env.LoadCode(WrapWithFlags({0x48, 0xC1, ModRM, 0x01}, CarryFromAdd));
            } else {
              Env.LoadCode(WrapWithFlags({0xC1, ModRM, 0x01}, CarryFromAdd));
            }
            for (const uint64_t V : Vals64) {
              for (const bool CF : {false, true}) {
                State.gregs[FEXCore::X86State::REG_RAX] = V;
                State.gregs[FEXCore::X86State::REG_R10] = (CF ? FLAG_CF : 0ULL) | FLAG_SF | FLAG_PF | FLAG_AF;
                State.gregs[FEXCore::X86State::REG_R12] = ~0ULL;
                State.gregs[FEXCore::X86State::REG_R13] = CF ? 1ULL : 0ULL;
                Env.RunLoadedGuest();

                const unsigned Bits = Is64 ? 64U : 32U;
                const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
                const uint64_t MV = V & Mask;
                const uint64_t Exp = IsRcr ? (((MV >> 1) | ((CF ? 1ULL : 0ULL) << (Bits - 1))) & Mask) : (((MV << 1) | (CF ? 1ULL : 0ULL)) & Mask);
                const bool ExpCF = IsRcr ? ((MV & 1ULL) != 0) : (((MV >> (Bits - 1)) & 1ULL) != 0);
                const bool ExpOF = IsRcr ? ((((Exp >> (Bits - 1)) ^ (Exp >> (Bits - 2))) & 1ULL) != 0) :
                                           ((((Exp >> (Bits - 1)) ^ (ExpCF ? 1ULL : 0ULL)) & 1ULL) != 0);
                REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
                const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
                REQUIRE(((GotF & FLAG_CF) != 0) == ExpCF);
                REQUIRE(((GotF & FLAG_OF) != 0) == ExpOF);
                if (!CarryFromAdd) {
                  REQUIRE((GotF & (FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF)) == (FLAG_SF | FLAG_PF | FLAG_AF));
                }
              }
            }
          }
        }
      }
    }

    // 6. 32-bit shift/rotate by 0 (and by 32) zero-extends upper 32 bits & preserves all 6 flags
    for (const uint8_t ModRM : {uint8_t {0xE0}, uint8_t {0xE8}, uint8_t {0xF8}, uint8_t {0xC0}, uint8_t {0xC8}}) {
      for (const uint8_t Count : {uint8_t {0}, uint8_t {32}}) {
        Env.LoadCode(WrapWithFlags({0xC1, ModRM, Count}));
        for (const uint64_t InitF : {uint64_t {0}, FLAG_ALL6, FLAG_CF | FLAG_AF | FLAG_OF}) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'1234'5678ULL;
          State.gregs[FEXCore::X86State::REG_R10] = InitF;
          Env.RunLoadedGuest();
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == 0x1234'5678ULL);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == InitF);
        }
      }
    }
  }
}

TEST_CASE("ScalarOpcodeDispatcherOpt - ALU self-operand, constant 0/-1, CMP/TEST, and ADC const-0 execution") {
  constexpr uint64_t Upper8 = 0xCAFE'BABE'DEAD'BE00ULL;
  constexpr uint64_t Upper16 = 0xCAFE'BABE'DEAD'0000ULL;
  constexpr std::array<uint8_t, 5> Vals8 {0x00, 0x01, 0x10, 0x7F, 0x80};
  constexpr std::array<uint64_t, 6> Vals64 {0ULL, 1ULL, 0x10ULL, 0x7FFF'FFFFULL, 0x8000'0000ULL, 0x8000'0000'0000'0001ULL};

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& State = Env.Thread->CurrentFrame->State;

    // 1. cmp r, r (al, ah, ax, eax, rax) sets ZF=1, PF=1, SF=0, CF=0, OF=0, AF=0; cmp ah, al does NOT collapse!
    for (const auto& Code : {
           fextl::vector<uint8_t> {0x38, 0xC0},       // cmp al, al
           fextl::vector<uint8_t> {0x38, 0xE4},       // cmp ah, ah
           fextl::vector<uint8_t> {0x66, 0x39, 0xC0}, // cmp ax, ax
           fextl::vector<uint8_t> {0x39, 0xC0},       // cmp eax, eax
           fextl::vector<uint8_t> {0x48, 0x39, 0xC0}, // cmp rax, rax
         }) {
      fextl::vector<uint8_t> Wrapped {0x41, 0x52, 0x9D};
      Wrapped.insert(Wrapped.end(), Code.begin(), Code.end());
      Wrapped.insert(Wrapped.end(), {0x9C, 0x41, 0x5B, 0xC3});
      Env.LoadCode(Wrapped);
      State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'1234ULL;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_CF | FLAG_AF | FLAG_SF | FLAG_OF;
      Env.RunLoadedGuest();
      REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'CAFE'1234ULL);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == (FLAG_ZF | FLAG_PF));
    }

    // cmp ah, al (38 C4): ah=0x12, al=0x34 -> ah - al = 0xDE (borrow, SF=1, ZF=0, CF=1)
    {
      Env.LoadCode(WrapWithFlags({0x38, 0xC4}));
      State.gregs[FEXCore::X86State::REG_RAX] = 0x1234ULL;
      State.gregs[FEXCore::X86State::REG_R10] = 0;
      Env.RunLoadedGuest();
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_ZF | FLAG_SF)) == (FLAG_CF | FLAG_SF));
    }

    // 2. test r, 0 (al, eax, rax) sets ZF=1, PF=1, SF=0, CF=0, OF=0
    for (const auto& Code : {
           fextl::vector<uint8_t> {0xA8, 0x00},                         // test al, 0
           fextl::vector<uint8_t> {0xA9, 0x00, 0x00, 0x00, 0x00},       // test eax, 0
           fextl::vector<uint8_t> {0x48, 0xA9, 0x00, 0x00, 0x00, 0x00}, // test rax, 0
         }) {
      fextl::vector<uint8_t> Wrapped {0x41, 0x52, 0x9D};
      Wrapped.insert(Wrapped.end(), Code.begin(), Code.end());
      Wrapped.insert(Wrapped.end(), {0x9C, 0x41, 0x5B, 0xC3});
      Env.LoadCode(Wrapped);
      State.gregs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'FFFF'FFFFULL;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_CF | FLAG_SF | FLAG_OF;
      Env.RunLoadedGuest();
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_PF | FLAG_ZF | FLAG_SF | FLAG_OF)) == (FLAG_ZF | FLAG_PF));
    }

    // 3. sub r, r (al, ax, eax, rax) clears operand, preserves upper bits on 8/16, sets exact AF=0, ZF=1, PF=1, SF=0, CF=0, OF=0
    {
      Env.LoadCode(WrapWithFlags({0x28, 0xC0})); // sub al, al
      State.gregs[FEXCore::X86State::REG_RAX] = Upper8 | 0xFF;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
      Env.RunLoadedGuest();
      REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Upper8);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == (FLAG_ZF | FLAG_PF));

      Env.LoadCode(WrapWithFlags({0x29, 0xC0})); // sub eax, eax
      State.gregs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'1234'5678ULL;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
      Env.RunLoadedGuest();
      REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == 0ULL);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == (FLAG_ZF | FLAG_PF));
    }

    // 4. add/sub r, 0 (al, ax, eax, rax) preserves value (32-bit zext), sets exact SF/ZF/PF and CF=0, OF=0, AF=0
    for (const bool IsSub : {false, true}) {
      // 8-bit al
      Env.LoadCode(WrapWithFlags({static_cast<uint8_t>(IsSub ? 0x2C : 0x04), 0x00}));
      for (const uint8_t V : Vals8) {
        State.gregs[FEXCore::X86State::REG_RAX] = Upper8 | V;
        State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
        Env.RunLoadedGuest();
        const uint64_t ExpF = (V == 0 ? FLAG_ZF : 0ULL) | ((V & 0x80U) ? FLAG_SF : 0ULL) | (EvenParity8(V) ? FLAG_PF : 0ULL);
        REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (Upper8 | V));
        REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == ExpF);
      }

      // 32-bit eax (must zero-extend upper 32 bits!) and 64-bit rax
      for (const bool Is64 : {false, true}) {
        const uint8_t ModRM = IsSub ? 0xE8 : 0xC0;
        if (Is64) {
          Env.LoadCode(WrapWithFlags({0x48, 0x83, ModRM, 0x00}));
        } else {
          Env.LoadCode(WrapWithFlags({0x83, ModRM, 0x00}));
        }
        for (const uint64_t V : Vals64) {
          State.gregs[FEXCore::X86State::REG_RAX] = V;
          State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();
          const uint64_t Mask = Is64 ? ~0ULL : 0xFFFF'FFFFULL;
          const uint64_t Sign = Is64 ? (1ULL << 63) : (1ULL << 31);
          const uint64_t Exp = V & Mask;
          const uint64_t ExpF =
            (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp & Sign) ? FLAG_SF : 0ULL) | (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == ExpF);
        }
      }
    }

    // 5. and r, -1 / and [rdi], -1 / and r, 0 / or r, 0 / or r32/r64, -1 / xor r, 0 / and r, r / or r, r
    {
      // and eax, -1 (83 E0 FF) zero-extends upper 32 bits and sets logical flags
      Env.LoadCode(WrapWithFlags({0x83, 0xE0, 0xFF}));
      for (const uint64_t V : Vals64) {
        State.gregs[FEXCore::X86State::REG_RAX] = V;
        State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
        Env.RunLoadedGuest();
        const uint32_t Exp = static_cast<uint32_t>(V);
        const uint64_t ExpF =
          (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp >> 31) ? FLAG_SF : 0ULL) | (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL);
        REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
        REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == ExpF);
      }

      // and qword [rdi], -1 (48 83 27 FF)
      Env.LoadCode(WrapWithFlags({0x48, 0x83, 0x27, 0xFF}));
      auto* Mem64 = reinterpret_cast<uint64_t*>(Env.DataPage());
      *Mem64 = 0x8000'0000'0000'0003ULL;
      State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Mem64);
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
      Env.RunLoadedGuest();
      REQUIRE(*Mem64 == 0x8000'0000'0000'0003ULL);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == (FLAG_SF | FLAG_PF));

      // or eax, -1 (83 C8 FF) -> 0xFFFF'FFFF, SF=1, PF=1, ZF=0, CF=0, OF=0
      Env.LoadCode(WrapWithFlags({0x83, 0xC8, 0xFF}));
      State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'0000'0000ULL;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
      Env.RunLoadedGuest();
      REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == 0xFFFF'FFFFULL);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == (FLAG_SF | FLAG_PF));

      // or rax, -1 (48 83 C8 FF) -> ~0ULL
      Env.LoadCode(WrapWithFlags({0x48, 0x83, 0xC8, 0xFF}));
      State.gregs[FEXCore::X86State::REG_RAX] = 0ULL;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
      Env.RunLoadedGuest();
      REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == ~0ULL);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == (FLAG_SF | FLAG_PF));

      // and ax, 0 (66 83 E0 00) -> clears low 16 bits, preserves upper 48
      Env.LoadCode(WrapWithFlags({0x66, 0x83, 0xE0, 0x00}));
      State.gregs[FEXCore::X86State::REG_RAX] = Upper16 | 0xABCDU;
      State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
      Env.RunLoadedGuest();
      REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Upper16);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == (FLAG_ZF | FLAG_PF));

      // and eax, eax (21 C0) and or eax, eax (09 C0) zero-extend upper 32 bits
      for (const uint8_t Op : {uint8_t {0x21}, uint8_t {0x09}}) {
        Env.LoadCode(WrapWithFlags({Op, 0xC0}));
        State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'8000'0003ULL;
        State.gregs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
        Env.RunLoadedGuest();
        REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == 0x8000'0003ULL);
        REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF | FLAG_ZF | FLAG_SF | FLAG_PF)) == (FLAG_SF | FLAG_PF));
      }
    }

    // 6. ADCOp intra-block constant-0 register (mov ecx, 0; adc eax, ecx)
    {
      for (const bool CF : {false, true}) {
        // mov ecx, 0 (B9 00 00 00 00); push r10; popfq; adc eax, ecx (11 C8); pushfq; pop r11; ret
        Env.LoadCode({0xB9, 0x00, 0x00, 0x00, 0x00, 0x41, 0x52, 0x9D, 0x11, 0xC8, 0x9C, 0x41, 0x5B, 0xC3});
        for (const uint32_t V : {0U, 0x0FU, 0x7FFF'FFFFU, 0xFFFF'FFFFU}) {
          State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'0000'0000ULL | V;
          State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : 0ULL;
          Env.RunLoadedGuest();
          const uint64_t Full = uint64_t {V} + (CF ? 1ULL : 0ULL);
          const uint32_t Exp = static_cast<uint32_t>(Full);
          const uint64_t ExpF = ((Full >> 32) ? FLAG_CF : 0ULL) | (Exp == 0 ? FLAG_ZF : 0ULL) | ((Exp >> 31) ? FLAG_SF : 0ULL) |
                                (EvenParity8(static_cast<uint8_t>(Exp)) ? FLAG_PF : 0ULL) | (((V ^ Exp) & 0x10U) ? FLAG_AF : 0ULL) |
                                ((V == 0x7FFF'FFFFU && CF) ? FLAG_OF : 0ULL);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Exp);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == ExpF);
        }
      }
    }
  }
}

TEST_CASE("ScalarOpcodeDispatcherOpt - immediate IMUL overflow and truncation") {
  for (const auto Cfg : GetExecutableConfigs()) {
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    for (const bool Wide : {false, true}) {
      const uint64_t Sign = 1ULL << (Wide ? 63 : 31);
      const uint64_t Mask = Sign | (Sign - 1);
      for (const int8_t Factor : {0, 1, -1, 2, 8, 64, -8, 3}) {
        // imul rax, rax, imm8 / imul eax, eax, imm8
        const auto Imm = static_cast<uint8_t>(Factor);
        Env.LoadCode(Wide ? WrapWithFlags({0x48, 0x6B, 0xC0, Imm}) : WrapWithFlags({0x6B, 0xC0, Imm}));
        const uint64_t Limit = Sign / (Factor > 0 ? Factor : 1);
        for (const uint64_t Input : std::array<uint64_t, 10> {0, 1, ~0ULL, Sign - 1, Sign, Sign + 1, Limit - 1, Limit, -Limit, -Limit - 1}) {
          CAPTURE(Wide, Factor, Input);
          Regs[FEXCore::X86State::REG_RAX] = Input | ~Mask;
          Regs[FEXCore::X86State::REG_R10] = FLAG_ALL6;
          Env.RunLoadedGuest();
          const __int128 Value = Wide ? static_cast<int64_t>(Input) : static_cast<int32_t>(Input);
          const __int128 Product = Value * Factor;
          const bool Overflow = Product < -static_cast<__int128>(Sign) || Product >= Sign;
          REQUIRE(Regs[FEXCore::X86State::REG_RAX] == (static_cast<uint64_t>(Product) & Mask));
          REQUIRE((Regs[FEXCore::X86State::REG_R11] & (FLAG_CF | FLAG_OF)) == (Overflow ? FLAG_CF | FLAG_OF : 0));
        }
      }
    }
  }
}

TEST_CASE("ScalarOpcodeDispatcherOpt - constant DIV and IDIV quotient and remainder") {
  for (const auto Cfg : GetExecutableConfigs()) {
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    for (const bool Wide : {false, true}) {
      const uint64_t Sign = 1ULL << (Wide ? 63 : 31);
      const uint64_t Mask = Sign | (Sign - 1);
      const auto SignedValue = [Wide](uint64_t V) -> int64_t {
        return Wide ? static_cast<int64_t>(V) : static_cast<int32_t>(V);
      };
      for (const bool Signed : {false, true}) {
        for (const uint64_t Divisor : std::array<uint64_t, 8> {1, 2, 8, -8ULL, Sign / 2, Sign, 7, ~0ULL}) {
          // mov rcx, imm64 (poison the high half for ecx); cdq/cqo or xor edx, edx; [i]div ecx/rcx
          fextl::vector<uint8_t> Code {0x48, 0xB9};
          for (unsigned Shift = 0; Shift < 64; Shift += 8) {
            Code.push_back(static_cast<uint8_t>((Divisor | ~Mask) >> Shift));
          }
          if (Signed) {
            if (Wide) {
              Code.push_back(0x48);
            }
            Code.push_back(0x99);
          } else {
            Code.insert(Code.end(), {0x31, 0xD2});
          }
          if (Wide) {
            Code.push_back(0x48);
          }
          Code.insert(Code.end(), {0xF7, static_cast<uint8_t>(Signed ? 0xF9 : 0xF1), 0xC3});
          Env.LoadCode(Code);
          for (const uint64_t Input : std::array<uint64_t, 11> {0, 1, 7, 8, 9, -7ULL, -9ULL, Sign, Sign - 1, Sign + 1, ~0ULL}) {
            if (Signed && Input == Sign && SignedValue(Divisor) == -1) {
              continue; // #DE
            }
            CAPTURE(Wide, Signed, Input, Divisor);
            Regs[FEXCore::X86State::REG_RAX] = Input | ~Mask;
            Regs[FEXCore::X86State::REG_RDX] = ~0ULL;
            Env.RunLoadedGuest();
            const uint64_t Q = Signed ? static_cast<uint64_t>(SignedValue(Input) / SignedValue(Divisor)) : (Input & Mask) / (Divisor & Mask);
            const uint64_t R = Signed ? static_cast<uint64_t>(SignedValue(Input) % SignedValue(Divisor)) : (Input & Mask) % (Divisor & Mask);
            REQUIRE(Regs[FEXCore::X86State::REG_RAX] == (Q & Mask));
            REQUIRE(Regs[FEXCore::X86State::REG_RDX] == (R & Mask));
          }
        }
      }
    }

    // The same divisor with a nonzero high half must use the full dividend.
    Env.LoadCode({0xB9, 8, 0, 0, 0, 0x48, 0xF7, 0xF1, 0xC3});
    Regs[FEXCore::X86State::REG_RDX] = 1;
    Regs[FEXCore::X86State::REG_RAX] = 11;
    Env.RunLoadedGuest();
    REQUIRE(Regs[FEXCore::X86State::REG_RAX] == (1ULL << 61) + 1);
    REQUIRE(Regs[FEXCore::X86State::REG_RDX] == 3);
  }
}

TEST_CASE("ScalarOpcodeDispatcherOpt - constant BMI2 inputs with dynamic masks preserve flags") {
  for (const auto Cfg : GetExecutableConfigs()) {
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    for (const bool Wide : {false, true}) {
      const uint64_t WidthMask = Wide ? ~0ULL : ~0U;
      for (const bool Deposit : {false, true}) {
        for (const uint8_t Input : {0, 1, 0xFF}) {
          if (!Deposit && Input == 0xFF) {
            continue;
          }
          // mov rcx, 0/1/-1; pdep/pext rdx, rcx, rdx (destination aliases mask)
          const uint8_t Vex = (Wide ? 0xF0 : 0x70) | (Deposit ? 3 : 2);
          const uint8_t High = Input == 0xFF ? 0xFF : 0;
          Env.LoadCode(WrapWithFlags({0x48, 0xC7, 0xC1, Input, High, High, High, 0xC4, 0xE2, Vex, 0xF5, 0xD2}));
          for (const uint64_t Bits : {0ULL, 1ULL, ~0ULL, 0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'8000'0000ULL, 0xAAAA'5555'AAAA'5554ULL}) {
            CAPTURE(Wide, Deposit, Input, Bits);
            Regs[FEXCore::X86State::REG_RDX] = Bits;
            const uint64_t Flags = (Bits & 1) ? FLAG_ALL6 : 0;
            Regs[FEXCore::X86State::REG_R10] = Flags;
            Env.RunLoadedGuest();
            const uint64_t Mask = Bits & WidthMask;
            const uint64_t Expected = Input == 0 ? 0 : Input == 0xFF ? Mask : Deposit ? Mask & -Mask : Mask & 1;
            REQUIRE(Regs[FEXCore::X86State::REG_RDX] == Expected);
            REQUIRE((Regs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Flags);
          }
        }
      }
    }
  }
}
#endif
