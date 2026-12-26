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

constexpr uint64_t FLAG_CF = 1ULL << 0;
constexpr uint64_t FLAG_PF = 1ULL << 2;
constexpr uint64_t FLAG_AF = 1ULL << 4;
constexpr uint64_t FLAG_ZF = 1ULL << 6;
constexpr uint64_t FLAG_SF = 1ULL << 7;
constexpr uint64_t FLAG_OF = 1ULL << 11;
constexpr uint64_t FLAG_ALL6 = FLAG_CF | FLAG_PF | FLAG_AF | FLAG_ZF | FLAG_SF | FLAG_OF;
constexpr uint64_t FLAG_SZPA = FLAG_SF | FLAG_ZF | FLAG_PF | FLAG_AF;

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
  // Layout:
  //   Page 0: Code (RW)
  //   Page 1: Stack + StopRIP sentinel inside mapped StackBuf (RW)
  //   Page 2: Scratch data page (RW)
  size_t TotalMemSize {};

  JITEnv(bool SupportsFlagM, bool SupportsAPFLG, bool CaptureDisasm) {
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
    HostFeatures.SupportsFlagM = SupportsFlagM;
#ifdef VIXL_SIMULATOR
    HostFeatures.SupportsFlagM2 = SupportsFlagM;
#else
    HostFeatures.SupportsFlagM2 = CaptureDisasm ? SupportsFlagM : (SupportsFlagM && HostFeatures.SupportsFlagM2);
#endif
    HostFeatures.SupportsAPFLG = SupportsAPFLG;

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

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    if (Capture) {
      Capture->Compile(*CTX, Thread, CodeRIP());
      REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
      return Capture->Lines;
    }
    CTX->CompileRIPCount(Thread, CodeRIP(), 0);
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
    return {};
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  void RunLoadedGuest() {
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes) {
    LoadCode(Bytes);
    RunLoadedGuest();
  }
};

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

bool CalcParity(uint8_t Val) {
  return (__builtin_popcount(Val) & 1) == 0;
}

struct AluRefResult {
  uint64_t Res;
  uint64_t Flags;
};

AluRefResult RefAdc(uint64_t A, uint64_t B, bool CF, unsigned Bits) {
  const uint64_t Mask = (1ULL << Bits) - 1ULL;
  const uint64_t UA = A & Mask;
  const uint64_t UB = B & Mask;
  const uint64_t Full = UA + UB + (CF ? 1ULL : 0ULL);
  const uint64_t Res = Full & Mask;
  uint64_t F = 0;
  if ((Full >> Bits) & 1ULL) {
    F |= FLAG_CF;
  }
  if (CalcParity(static_cast<uint8_t>(Res))) {
    F |= FLAG_PF;
  }
  if (((UA ^ UB ^ Res) >> 4) & 1ULL) {
    F |= FLAG_AF;
  }
  if (Res == 0) {
    F |= FLAG_ZF;
  }
  if ((Res >> (Bits - 1)) & 1ULL) {
    F |= FLAG_SF;
  }
  if ((((~(UA ^ UB)) & (UA ^ Res)) >> (Bits - 1)) & 1ULL) {
    F |= FLAG_OF;
  }
  return {Res, F};
}

AluRefResult RefSbb(uint64_t A, uint64_t B, bool CF, unsigned Bits) {
  const uint64_t Mask = (1ULL << Bits) - 1ULL;
  const uint64_t UA = A & Mask;
  const uint64_t UB = B & Mask;
  const uint64_t Subtrahend = UB + (CF ? 1ULL : 0ULL);
  const uint64_t Res = (UA - Subtrahend) & Mask;
  uint64_t F = 0;
  if (UA < Subtrahend) {
    F |= FLAG_CF;
  }
  if (CalcParity(static_cast<uint8_t>(Res))) {
    F |= FLAG_PF;
  }
  if (((UA ^ UB ^ Res) >> 4) & 1ULL) {
    F |= FLAG_AF;
  }
  if (Res == 0) {
    F |= FLAG_ZF;
  }
  if ((Res >> (Bits - 1)) & 1ULL) {
    F |= FLAG_SF;
  }
  if ((((UA ^ UB) & (UA ^ Res)) >> (Bits - 1)) & 1ULL) {
    F |= FLAG_OF;
  }
  return {Res, F};
}

AluRefResult RefInc(uint64_t A, bool OldCF, unsigned Bits) {
  auto R = RefAdc(A, 1, false, Bits);
  R.Flags = (R.Flags & ~FLAG_CF) | (OldCF ? FLAG_CF : 0);
  return R;
}

AluRefResult RefDec(uint64_t A, bool OldCF, unsigned Bits) {
  auto R = RefSbb(A, 1, false, Bits);
  R.Flags = (R.Flags & ~FLAG_CF) | (OldCF ? FLAG_CF : 0);
  return R;
}

AluRefResult RefNeg(uint64_t A, unsigned Bits) {
  return RefSbb(0, A, false, Bits);
}

struct RotRefResult {
  uint64_t Res;
  bool CF;
  bool OF;
  bool CheckCF;
  bool CheckOF;
};

RotRefResult RefRcl(uint64_t A, unsigned Count, bool CF, unsigned Bits) {
  const uint64_t Mask = (Bits == 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
  const unsigned Eff = Count & (Bits == 64 ? 63u : 31u);
  if (Eff == 0) {
    return {A & Mask, CF, false, false, false};
  }
  const unsigned Mod = Eff % (Bits + 1);
  uint64_t Val = A & Mask;
  bool CurCF = CF;
  for (unsigned i = 0; i < Mod; ++i) {
    const bool Top = ((Val >> (Bits - 1)) & 1ULL) != 0;
    Val = ((Val << 1) | (CurCF ? 1ULL : 0ULL)) & Mask;
    CurCF = Top;
  }
  const bool NewOF = ((((Val >> (Bits - 1)) & 1ULL) ^ (CurCF ? 1ULL : 0ULL)) != 0);
  return {Val, CurCF, NewOF, true, Eff == 1};
}

RotRefResult RefRcr(uint64_t A, unsigned Count, bool CF, unsigned Bits) {
  const uint64_t Mask = (Bits == 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
  const unsigned Eff = Count & (Bits == 64 ? 63u : 31u);
  if (Eff == 0) {
    return {A & Mask, CF, false, false, false};
  }
  const unsigned Mod = Eff % (Bits + 1);
  uint64_t Val = A & Mask;
  bool CurCF = CF;
  for (unsigned i = 0; i < Mod; ++i) {
    const bool Bot = (Val & 1ULL) != 0;
    Val = (Val >> 1) | ((CurCF ? 1ULL : 0ULL) << (Bits - 1));
    CurCF = Bot;
  }
  const bool NewOF = ((((Val >> (Bits - 1)) ^ (Val >> (Bits - 2))) & 1ULL) != 0);
  return {Val, CurCF, NewOF, true, Eff == 1};
}

fextl::vector<uint8_t> WrapWithFlags(std::initializer_list<uint8_t> Body, bool CarryFromAdd = false) {
  fextl::vector<uint8_t> Code;
  if (CarryFromAdd) {
    // Load base flags from r10, then set CF via `add r12, r13` (leaves CFInverted = false).
    // Caller puts r12 = ~0ULL, r13 = cf ? 1 : 0.
    // Note: add overwrites all 6 flags, so only use when testing ADC/SBB/1-bit RCL CFInverted=false input.
    // 4D 01 EC : add r12, r13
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
  const auto RealHost = FetchRealHostFeatures();
  fextl::vector<FeatureConfig> Configs;
  Configs.push_back({false, false});
#ifdef VIXL_SIMULATOR
  Configs.push_back({true, false});
#else
  if (RealHost.SupportsFlagM) {
    Configs.push_back({true, false});
    if (RealHost.SupportsAPFLG) {
      Configs.push_back({true, true});
    }
  }
#endif
  return Configs;
}

// Builds a tight x86-64 loop sweeping all 131,072 (cf, a, b) combinations for 8-bit `adc al, bl` or `sbb al, bl`.
// Inputs: rdi = uint32_t Out[131072], r8 = 0xDEADBEEFCAFE0000, r9 = 0x123456789ABC0000, rcx = 0, r14 = 0.
// Outputs: Out[idx] = al | ((rflags & 0x8D5) << 8), r14 = 0 iff upper 56 bits of rax matched r8 every iteration.
fextl::vector<uint8_t> BuildExhaustive8BitRegRegLoop(bool IsSbb) {
  fextl::vector<uint8_t> Code;
  const size_t LoopStart = Code.size();
  // mov eax, ecx; shr eax, 8; and eax, 0xff; or rax, r8
  Code.insert(Code.end(), {0x89, 0xC8, 0xC1, 0xE8, 0x08, 0x25, 0xFF, 0x00, 0x00, 0x00, 0x4C, 0x09, 0xC0});
  // movzx ebx, cl; or rbx, r9
  Code.insert(Code.end(), {0x0F, 0xB6, 0xD9, 0x4C, 0x09, 0xCB});
  // mov r10d, 0x8D4; bt ecx, 16; mov r12d, 0x001; cmovc r10d, r12d; push r10; popfq
  Code.insert(Code.end(), {0x41, 0xBA, 0xD4, 0x08, 0x00, 0x00});
  Code.insert(Code.end(), {0x0F, 0xBA, 0xE1, 0x10});
  Code.insert(Code.end(), {0x41, 0xBC, 0x01, 0x00, 0x00, 0x00});
  Code.insert(Code.end(), {0x45, 0x0F, 0x42, 0xD4});
  Code.insert(Code.end(), {0x41, 0x52, 0x9D});
  // adc al, bl (10 D8) or sbb al, bl (18 D8)
  Code.insert(Code.end(), {static_cast<uint8_t>(IsSbb ? 0x18 : 0x10), 0xD8});
  // pushfq; pop r11
  Code.insert(Code.end(), {0x9C, 0x41, 0x5B});
  // Check upper 56 bits of rax against r8: mov rdx, rax; xor dl, dl; xor rdx, r8; or r14, rdx
  Code.insert(Code.end(), {0x48, 0x89, 0xC2, 0x30, 0xD2, 0x4C, 0x31, 0xC2, 0x49, 0x09, 0xD6});
  // movzx edx, al; and r11d, 0x8D5; shl r11d, 8; or edx, r11d; mov [rdi + rcx*4], edx
  Code.insert(Code.end(), {0x0F, 0xB6, 0xD0});
  Code.insert(Code.end(), {0x41, 0x81, 0xE3, 0xD5, 0x08, 0x00, 0x00});
  Code.insert(Code.end(), {0x41, 0xC1, 0xE3, 0x08});
  Code.insert(Code.end(), {0x44, 0x09, 0xDA});
  Code.insert(Code.end(), {0x89, 0x14, 0x8F});
  // inc ecx; cmp ecx, 0x20000; jb LoopStart
  Code.insert(Code.end(), {0xFF, 0xC1, 0x81, 0xF9, 0x00, 0x00, 0x02, 0x00});
  Code.insert(Code.end(), {0x0F, 0x82, 0x00, 0x00, 0x00, 0x00});
  const int32_t Rel = static_cast<int32_t>(LoopStart) - static_cast<int32_t>(Code.size());
  std::memcpy(&Code[Code.size() - 4], &Rel, sizeof(Rel));
  Code.push_back(0xC3); // ret
  return Code;
}

#endif // ARCHITECTURE_arm64 || VIXL_SIMULATOR
} // namespace

TEST_CASE("NarrowAdcSbbRcl - Compile smoke and codegen across all FlagM and APFLG combinations") {
  const std::array<FeatureConfig, 4> AllConfigs {{
    {false, false},
    {false, true},
    {true, false},
    {true, true},
  }};

  for (const auto& Cfg : AllConfigs) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/true);

    // 1. Narrow 8-bit adc/sbb reg-reg, imm (0, 1, -1, 0x10), same-src, ah/bh, locked mem.
    const auto Adc8Lines = Env.CompileBytes({0x10, 0xD8, 0xC3});                 // adc al, bl; ret
    const auto Sbb8Lines = Env.CompileBytes({0x18, 0xD8, 0xC3});                 // sbb al, bl; ret
    Env.CompileBytes({0x14, 0x00, 0xC3});                                        // adc al, 0
    Env.CompileBytes({0x14, 0x01, 0xC3});                                        // adc al, 1
    const auto Adc8Neg1Lines = Env.CompileBytes({0x14, 0xFF, 0xC3});             // adc al, -1
    Env.CompileBytes({0x14, 0x10, 0xC3});                                        // adc al, 0x10
    Env.CompileBytes({0x1C, 0x00, 0xC3});                                        // sbb al, 0
    Env.CompileBytes({0x1C, 0x01, 0xC3});                                        // sbb al, 1
    Env.CompileBytes({0x1C, 0xFF, 0xC3});                                        // sbb al, -1
    const auto Sbb8Imm5Lines = Env.CompileBytes({0x1C, 0x05, 0xC3});             // sbb al, 5
    Env.CompileBytes({0x1C, 0x10, 0xC3});                                        // sbb al, 0x10
    Env.CompileBytes({0x10, 0xC0, 0xC3});                                        // adc al, al
    Env.CompileBytes({0x18, 0xC0, 0xC3});                                        // sbb al, al
    Env.CompileBytes({0x10, 0xFC, 0xC3});                                        // adc ah, bh
    Env.CompileBytes({0x18, 0xFC, 0xC3});                                        // sbb ah, bh
    Env.CompileBytes({0xF0, 0x10, 0x1F, 0xC3});                                  // lock adc byte [rdi], bl
    Env.CompileBytes({0xF0, 0x18, 0x1F, 0xC3});                                  // lock sbb byte [rdi], bl
    const auto Sbb8DeadLines = Env.CompileBytes({0x18, 0xD8, 0x31, 0xC9, 0xC3}); // sbb al, bl; xor ecx, ecx; ret
    const auto Adc8DeadLines = Env.CompileBytes({0x10, 0xD8, 0x31, 0xC9, 0xC3}); // adc al, bl; xor ecx, ecx; ret

    // Narrow NEG + dead-flag ADC/SBB imm kernel (k_neg16_8):
    //   neg dx; adc r8w, 3; neg r8b; sbb dl, 5; neg r8w; adc dx, 7; neg dl; sbb r8b, 1; xor eax, eax; ret
    const auto NegAdcSbbDeadLines = Env.CompileBytes({
      0x66, 0xF7, 0xDA,             // neg dx
      0x66, 0x41, 0x83, 0xD0, 0x03, // adc r8w, 3
      0x41, 0xF6, 0xD8,             // neg r8b
      0x80, 0xDA, 0x05,             // sbb dl, 5
      0x66, 0x41, 0xF7, 0xD8,       // neg r8w
      0x66, 0x83, 0xD2, 0x07,       // adc dx, 7
      0xF6, 0xDA,                   // neg dl
      0x41, 0x80, 0xD8, 0x01,       // sbb r8b, 1
      0x31, 0xC0,                   // xor eax, eax
      0xC3,                         // ret
    });
    // Half kernel with live output flags on the final sbb dl, 5:
    //   neg dx; adc r8w, 3; neg r8b; sbb dl, 5; ret
    const auto NegAdcSbbLiveTailLines = Env.CompileBytes({
      0x66,
      0xF7,
      0xDA, // neg dx
      0x66,
      0x41,
      0x83,
      0xD0,
      0x03, // adc r8w, 3
      0x41,
      0xF6,
      0xD8, // neg r8b
      0x80,
      0xDA,
      0x05, // sbb dl, 5
      0xC3, // ret
    });

    // 2. Narrow 16-bit adc/sbb reg-reg, imm (0, 1, -1, 0x1234, -0x1234), same-src, locked mem.
    const auto Adc16Lines = Env.CompileBytes({0x66, 0x11, 0xD8, 0xC3}); // adc ax, bx; ret
    const auto Sbb16Lines = Env.CompileBytes({0x66, 0x19, 0xD8, 0xC3}); // sbb ax, bx; ret
    Env.CompileBytes({0x66, 0x15, 0x34, 0x12, 0xC3});                   // adc ax, 0x1234
    Env.CompileBytes({0x66, 0x1D, 0xCC, 0xED, 0xC3});                   // sbb ax, -0x1234
    Env.CompileBytes({0x66, 0x11, 0xC0, 0xC3});                         // adc ax, ax
    Env.CompileBytes({0x66, 0x19, 0xC0, 0xC3});                         // sbb ax, ax
    Env.CompileBytes({0xF0, 0x66, 0x11, 0x1F, 0xC3});                   // lock adc word [rdi], bx
    Env.CompileBytes({0xF0, 0x66, 0x19, 0x1F, 0xC3});                   // lock sbb word [rdi], bx

    // 3. Narrow inc/dec/neg and StoreAF coalescing on add al, 1.
    const auto Inc8Lines = Env.CompileBytes({0xFE, 0xC0, 0xC3});                                   // inc al; ret
    const auto Dec8Lines = Env.CompileBytes({0xFE, 0xC8, 0xC3});                                   // dec al; ret
    const auto Inc8SetoLines = Env.CompileBytes({0xFE, 0xC0, 0x0F, 0x90, 0xC1, 0x31, 0xC9, 0xC3}); // inc al; seto cl; xor ecx, ecx; ret
    const auto Dec8SetoLines = Env.CompileBytes({0xFE, 0xC8, 0x0F, 0x90, 0xC1, 0x31, 0xC9, 0xC3}); // dec al; seto cl; xor ecx, ecx; ret
    Env.CompileBytes({0xFE, 0xC4, 0xC3});                                                          // inc ah; ret
    Env.CompileBytes({0xFE, 0xCC, 0xC3});                                                          // dec ah; ret
    Env.CompileBytes({0x66, 0xFF, 0xC0, 0xC3});                                                    // inc ax; ret
    Env.CompileBytes({0x66, 0xFF, 0xC8, 0xC3});                                                    // dec ax; ret
    Env.CompileBytes({0xF0, 0xFE, 0x07, 0xC3});                                                    // lock inc byte [rdi]
    Env.CompileBytes({0xF0, 0xFE, 0x0F, 0xC3});                                                    // lock dec byte [rdi]
    Env.CompileBytes({0xF6, 0xD8, 0xC3});                                                          // neg al; ret
    Env.CompileBytes({0x66, 0xF7, 0xD8, 0xC3});                                                    // neg ax; ret
    const auto AddAl1Lines = Env.CompileBytes({0x04, 0x01, 0xC3});                                 // add al, 1; ret

    // 4. Narrow adc chain dead setf8 elimination: adc al, bl; adc cl, dl; ret
    const auto Adc8ChainLines = Env.CompileBytes({0x10, 0xD8, 0x10, 0xD1, 0xC3});

    // 5. 1-bit and variable RCL/RCR across 8/16/32/64-bit, including RFCE adcs fusion and live-flag guards.
    Env.CompileBytes({0xD0, 0xD0, 0xC3});                                  // rcl al, 1
    Env.CompileBytes({0x66, 0xD1, 0xD0, 0xC3});                            // rcl ax, 1
    Env.CompileBytes({0xD1, 0xD0, 0xC3});                                  // rcl eax, 1
    Env.CompileBytes({0x48, 0xD1, 0xD0, 0xC3});                            // rcl rax, 1
    Env.CompileBytes({0xD2, 0xD0, 0xC3});                                  // rcl al, cl
    const auto Rcl32VarLines = Env.CompileBytes({0xD3, 0xD0, 0xC3});       // rcl eax, cl
    const auto Rcr32VarLines = Env.CompileBytes({0xD3, 0xD8, 0xC3});       // rcr eax, cl
    Env.CompileBytes({0xD3, 0xD1, 0xC3});                                  // rcl ecx, cl
    Env.CompileBytes({0xD3, 0xD9, 0xC3});                                  // rcr ecx, cl
    const auto Rcl64VarLines = Env.CompileBytes({0x48, 0xD3, 0xD0, 0xC3}); // rcl rax, cl
    Env.CompileBytes({0x48, 0xD3, 0xD8, 0xC3});                            // rcr rax, cl

    // RCL adcs fusion when N/Z (and APFLG P/A) are dead: rcl eax, 1; rcl ebx, 1; xor ecx, ecx; ret
    const auto RclChainLines = Env.CompileBytes({0xD1, 0xD0, 0xD1, 0xD3, 0x31, 0xC9, 0xC3});

    // RCL must NOT fuse to adcs when SF/ZF are live (e.g. `rcl eax, 1; sets cl; xor ecx, ecx; ret`)
    const auto RclLiveSFLines = Env.CompileBytes({0xD1, 0xD0, 0x0F, 0x98, 0xC1, 0x31, 0xC9, 0xC3});

    // RCL under APFLG must NOT fuse to adcs when APFLG PF is live (add edx, esi; rcl eax, 1; setp r8b; setc dl; xor ecx, ecx; ret)
    const auto RclLivePFLines = Env.CompileBytes({0x01, 0xF2, 0xD1, 0xD0, 0x41, 0x0F, 0x9A, 0xC0, 0x0F, 0x92, 0xC2, 0x31, 0xC9, 0xC3});

#ifdef VIXL_DISASSEMBLER
    if (Cfg.SupportsFlagM) {
      CHECK(CountContaining(Adc8Lines, "setf8 ") == 1);
      CHECK(CountContaining(Sbb8Lines, "setf8 ") == 1);
      CHECK(CountContaining(Adc16Lines, "setf16 ") == 1);
      CHECK(CountContaining(Sbb16Lines, "setf16 ") == 1);
      // Dead first setf8 in narrow adc chain must be eliminated by RFCE.
      CHECK(CountContaining(Adc8ChainLines, "setf8 ") == 1);
      // Sign-extended narrow inc/dec need setf8 and zero V-fixup rmif (#nzcV), and zero rmif overall when PF/AF are dead.
      CHECK(CountContaining(Inc8Lines, "setf8 ") == 1);
      CHECK(CountContaining(Inc8Lines, "#nzcV") == 0);
      CHECK(CountContaining(Dec8Lines, "setf8 ") == 1);
      CHECK(CountContaining(Dec8Lines, "#nzcV") == 0);
      CHECK(CountContaining(Inc8SetoLines, "setf8 ") == 1);
      CHECK(CountContaining(Inc8SetoLines, "rmif ") == 0);
      CHECK(CountContaining(Dec8SetoLines, "setf8 ") == 1);
      CHECK(CountContaining(Dec8SetoLines, "rmif ") == 0);
      // Narrow FlagM immediate ADC/SBB compute immediate/carry delta in parallel with S1 sign-extension.
      CHECK(CountContaining(Sbb8Imm5Lines, "sbc ") == 1);
      CHECK(CountContaining(Adc8Neg1Lines, "csetm ") == 1);
      // Dead-flag narrow ADC/SBB drop dead sxtb/sxth via PartialRegisterBfiElimination.
      CHECK(CountContaining(Sbb8DeadLines, "sxtb ") == 0);
      CHECK(CountContaining(Adc8DeadLines, "sxtb ") == 0);
      CHECK(CountContaining(NegAdcSbbDeadLines, "sxtb ") == 0);
      CHECK(CountContaining(NegAdcSbbDeadLines, "sxth ") == 0);
      CHECK(CountContaining(NegAdcSbbDeadLines, "sbc ") >= 2);
      CHECK(CountContaining(NegAdcSbbDeadLines, "cinc ") >= 2);
      // Half live-tail kernel drops dead sxth on adc r8w, 3 while preserving sxtb + setf8 on live sbb dl, 5.
      CHECK(CountContaining(NegAdcSbbLiveTailLines, "sxth ") == 0);
      CHECK(CountContaining(NegAdcSbbLiveTailLines, "sxtb ") == 1);
      CHECK(CountContaining(NegAdcSbbLiveTailLines, "setf8 ") == 1);
      // RCL 1-bit chain with dead SF/ZF/PF/AF fuses into adcs with zero rmif.
      CHECK(CountContaining(RclChainLines, "adcs ") >= 1);
      CHECK(CountContaining(RclChainLines, "rmif ") == 0);
      // RCL 1-bit with live SF must NOT clobber NZCV via adcs.
      CHECK(CountContaining(RclLiveSFLines, "adcs ") == 0);
      // Under APFLG, live PF must also inhibit adcs fusion; without APFLG, PF lives in GPR so adcs is valid.
      if (Cfg.SupportsAPFLG) {
        CHECK(CountContaining(RclLivePFLines, "adcs ") == 0);
      } else {
        CHECK(CountContaining(RclLivePFLines, "adcs ") == 1);
      }
    }
    // Variable 32-bit RCL/RCR keep zero-extension strictly on the untaken shift==0 branch (never hoisted before cbz).
    {
      const auto RclCbz = FindFirstContaining(Rcl32VarLines, "cbz ");
      const auto RclZext = FindFirstContaining(Rcl32VarLines, "mov w4, w4");
      REQUIRE(RclCbz.has_value());
      if (RclZext.has_value()) {
        CHECK(*RclZext > *RclCbz);
      }
      const auto RcrCbz = FindFirstContaining(Rcr32VarLines, "cbz ");
      const auto RcrZext = FindFirstContaining(Rcr32VarLines, "mov w4, w4");
      REQUIRE(RcrCbz.has_value());
      if (RcrZext.has_value()) {
        CHECK(*RcrZext > *RcrCbz);
      }
      // Variable RCL injects CF via parallel `sub #1; lsl; orr` (not shifted-register `orr w4/x4, ..., lsr #1`).
      const auto HasShiftedDestOrr = [](const fextl::vector<fextl::string>& Lines, std::string_view DestPrefix) {
        return std::ranges::any_of(
          Lines, [DestPrefix](const auto& L) { return L.find(DestPrefix) != fextl::string::npos && L.find("lsr #1") != fextl::string::npos; });
      };
      CHECK_FALSE(HasShiftedDestOrr(Rcl32VarLines, "orr w4,"));
      CHECK_FALSE(HasShiftedDestOrr(Rcl64VarLines, "orr x4,"));
      CHECK(CountContaining(Rcl32VarLines, "#0x1 (1)") >= 1);
      CHECK(CountContaining(Rcl64VarLines, "#0x1 (1)") >= 1);
    }
    // StoreAF coalescing: `add al, 1` updates x4 in-place via bfxil (no copy-back `mov x4, x20`).
    CHECK(CountContaining(AddAl1Lines, "bfxil x4,") == 1);
    CHECK(CountContaining(AddAl1Lines, "mov x4,") == 0);
#else
    (void)Adc8Lines;
    (void)Sbb8Lines;
    (void)Adc8Neg1Lines;
    (void)Sbb8Imm5Lines;
    (void)Sbb8DeadLines;
    (void)Adc8DeadLines;
    (void)NegAdcSbbDeadLines;
    (void)NegAdcSbbLiveTailLines;
    (void)Adc16Lines;
    (void)Sbb16Lines;
    (void)Inc8Lines;
    (void)Dec8Lines;
    (void)Inc8SetoLines;
    (void)Dec8SetoLines;
    (void)AddAl1Lines;
    (void)Adc8ChainLines;
    (void)Rcl32VarLines;
    (void)Rcr32VarLines;
    (void)Rcl64VarLines;
    (void)RclChainLines;
    (void)RclLiveSFLines;
    (void)RclLivePFLines;
#endif
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

TEST_CASE("NarrowAdcSbbRcl - Exhaustive 131072 8-bit adc/sbb reg-reg execution") {
  constexpr size_t NumCombos = 2 * 256 * 256;
  constexpr size_t OutBytes = NumCombos * sizeof(uint32_t);
  auto* OutBuf = static_cast<uint32_t*>(FEXCore::Allocator::mmap(nullptr, OutBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(OutBuf != MAP_FAILED);

  constexpr uint64_t UpperA = 0xDEAD'BEEF'CAFE'0000ULL;
  constexpr uint64_t UpperB = 0x1234'5678'9ABC'0000ULL;

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);

    for (const bool IsSbb : {false, true}) {
      std::memset(OutBuf, 0, OutBytes);
      Env.LoadCode(BuildExhaustive8BitRegRegLoop(IsSbb));

      auto& State = Env.Thread->CurrentFrame->State;
      State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(OutBuf);
      State.gregs[FEXCore::X86State::REG_R8] = UpperA;
      State.gregs[FEXCore::X86State::REG_R9] = UpperB;
      State.gregs[FEXCore::X86State::REG_RCX] = 0;
      State.gregs[FEXCore::X86State::REG_R14] = 0;
      Env.RunLoadedGuest();

      REQUIRE(State.gregs[FEXCore::X86State::REG_RCX] == NumCombos);
      REQUIRE(State.gregs[FEXCore::X86State::REG_R14] == 0);

      for (uint32_t Idx = 0; Idx < NumCombos; ++Idx) {
        const bool CF = ((Idx >> 16) & 1u) != 0;
        const uint8_t A = static_cast<uint8_t>((Idx >> 8) & 0xFFu);
        const uint8_t B = static_cast<uint8_t>(Idx & 0xFFu);
        const auto Expected = IsSbb ? RefSbb(A, B, CF, 8) : RefAdc(A, B, CF, 8);
        const uint32_t GotPacked = OutBuf[Idx];
        const uint8_t GotRes = static_cast<uint8_t>(GotPacked & 0xFFu);
        const uint64_t GotFlags = static_cast<uint64_t>(GotPacked >> 8) & FLAG_ALL6;
        if (GotRes != Expected.Res || GotFlags != Expected.Flags) {
          INFO("IsSbb=" << IsSbb << " A=0x" << std::hex << unsigned(A) << " B=0x" << unsigned(B) << " CF=" << CF);
          CHECK(unsigned(GotRes) == Expected.Res);
          CHECK(GotFlags == Expected.Flags);
          FAIL("Mismatch in exhaustive 8-bit adc/sbb sweep");
        }
      }
    }
  }

  FEXCore::Allocator::munmap(OutBuf, OutBytes);
}

TEST_CASE("NarrowAdcSbbRcl - 8-bit imm, same-src, high-byte, inc/dec/neg, locked mem execution") {
  constexpr uint64_t UpperA = 0x55AA'1357'9BDF'0000ULL;
  constexpr uint64_t UpperB = 0xAA55'2468'ACE0'0000ULL;
  constexpr std::array<uint8_t, 9> Imm8Vals {0x00, 0x01, 0xFF, 0x0F, 0x10, 0x7F, 0x80, 0xEF, 0xF0};

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& State = Env.Thread->CurrentFrame->State;

    // 1. adc al, imm8 and sbb al, imm8 across all 256 A x 2 CF x 2 CarryFromAdd modes.
    for (const bool IsSbb : {false, true}) {
      for (const uint8_t Imm : Imm8Vals) {
        for (const bool CarryFromAdd : {false, true}) {
          Env.LoadCode(WrapWithFlags({static_cast<uint8_t>(IsSbb ? 0x1C : 0x14), Imm}, CarryFromAdd));
          for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
            const bool CF = CFInt != 0;
            for (unsigned A = 0; A < 256; ++A) {
              State.gregs[FEXCore::X86State::REG_RAX] = UpperA | A;
              State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
              State.gregs[FEXCore::X86State::REG_R12] = ~0ULL;
              State.gregs[FEXCore::X86State::REG_R13] = CF ? 1ULL : 0ULL;
              Env.RunLoadedGuest();

              const auto Exp = IsSbb ? RefSbb(A, Imm, CF, 8) : RefAdc(A, Imm, CF, 8);
              REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (UpperA | Exp.Res));
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
            }
          }
        }
      }
    }

    // 2. SameSrc: adc al, al (10 C0) and sbb al, al (18 C0), both CFInverted states.
    for (const bool IsSbb : {false, true}) {
      for (const bool CarryFromAdd : {false, true}) {
        Env.LoadCode(WrapWithFlags({static_cast<uint8_t>(IsSbb ? 0x18 : 0x10), 0xC0}, CarryFromAdd));
        for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
          const bool CF = CFInt != 0;
          for (unsigned A = 0; A < 256; ++A) {
            State.gregs[FEXCore::X86State::REG_RAX] = UpperA | A;
            State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
            State.gregs[FEXCore::X86State::REG_R12] = ~0ULL;
            State.gregs[FEXCore::X86State::REG_R13] = CF ? 1ULL : 0ULL;
            Env.RunLoadedGuest();

            const auto Exp = IsSbb ? RefSbb(A, A, CF, 8) : RefAdc(A, A, CF, 8);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (UpperA | Exp.Res));
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
          }
        }
      }
    }

    // 3. High-8-bit GPRs: adc ah, bh (10 FC) and sbb ah, bh (18 FC).
    constexpr std::array<uint8_t, 12> HiVals {0x00, 0x01, 0x0F, 0x10, 0x7E, 0x7F, 0x80, 0x81, 0x8F, 0xF0, 0xFE, 0xFF};
    for (const bool IsSbb : {false, true}) {
      Env.LoadCode(WrapWithFlags({static_cast<uint8_t>(IsSbb ? 0x18 : 0x10), 0xFC}));
      for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
        const bool CF = CFInt != 0;
        for (const uint8_t A : HiVals) {
          for (const uint8_t B : HiVals) {
            constexpr uint64_t KeepMaskA = 0xDEAD'BEEF'CAFE'005AULL;
            State.gregs[FEXCore::X86State::REG_RAX] = KeepMaskA | (uint64_t(A) << 8);
            State.gregs[FEXCore::X86State::REG_RBX] = UpperB | (uint64_t(B) << 8) | 0xA5ULL;
            State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
            Env.RunLoadedGuest();

            const auto Exp = IsSbb ? RefSbb(A, B, CF, 8) : RefAdc(A, B, CF, 8);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (KeepMaskA | (Exp.Res << 8)));
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
          }
        }
      }
    }

    // 4. inc/dec/neg on al and ah (all 256 values x 2 initial CF).
    struct UnarySpec {
      std::initializer_list<uint8_t> Bytes;
      bool IsHigh;
      int Kind; // 0=inc, 1=dec, 2=neg
    };
    const std::array<UnarySpec, 6> UnaryTests {{
      {{0xFE, 0xC0}, false, 0}, // inc al
      {{0xFE, 0xC8}, false, 1}, // dec al
      {{0xF6, 0xD8}, false, 2}, // neg al
      {{0xFE, 0xC4}, true, 0},  // inc ah
      {{0xFE, 0xCC}, true, 1},  // dec ah
      {{0xF6, 0xDC}, true, 2},  // neg ah
    }};
    for (const auto& Spec : UnaryTests) {
      Env.LoadCode(WrapWithFlags(Spec.Bytes));
      for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
        const bool CF = CFInt != 0;
        for (unsigned A = 0; A < 256; ++A) {
          const uint64_t Keep = Spec.IsHigh ? 0xDEAD'BEEF'CAFE'00A5ULL : UpperA;
          State.gregs[FEXCore::X86State::REG_RAX] = Keep | (Spec.IsHigh ? (uint64_t(A) << 8) : uint64_t(A));
          State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
          Env.RunLoadedGuest();

          const auto Exp = Spec.Kind == 0 ? RefInc(A, CF, 8) : (Spec.Kind == 1 ? RefDec(A, CF, 8) : RefNeg(A, 8));
          const uint64_t ExpRAX = Keep | (Spec.IsHigh ? (Exp.Res << 8) : Exp.Res);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == ExpRAX);
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
        }
      }
    }

    // 5. Locked memory ops: lock adc/sbb/inc/dec byte [rsi].
    auto* MemByte = Env.DataPage();
    struct Lock8Spec {
      std::initializer_list<uint8_t> Bytes;
      int Kind; // 0=adc, 1=sbb, 2=inc, 3=dec
    };
    const std::array<Lock8Spec, 4> Lock8Tests {{
      {{0xF0, 0x10, 0x1E}, 0}, // lock adc byte [rsi], bl
      {{0xF0, 0x18, 0x1E}, 1}, // lock sbb byte [rsi], bl
      {{0xF0, 0xFE, 0x06}, 2}, // lock inc byte [rsi]
      {{0xF0, 0xFE, 0x0E}, 3}, // lock dec byte [rsi]
    }};
    for (const auto& Spec : Lock8Tests) {
      Env.LoadCode(WrapWithFlags(Spec.Bytes));
      for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
        const bool CF = CFInt != 0;
        for (const uint8_t A : HiVals) {
          for (const uint8_t B : HiVals) {
            if (Spec.Kind >= 2 && B != HiVals[0]) {
              continue;
            }
            MemByte[0] = A;
            MemByte[1] = 0x5A;
            State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(MemByte);
            State.gregs[FEXCore::X86State::REG_RBX] = UpperB | B;
            State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
            Env.RunLoadedGuest();

            AluRefResult Exp {};
            if (Spec.Kind == 0) {
              Exp = RefAdc(A, B, CF, 8);
            } else if (Spec.Kind == 1) {
              Exp = RefSbb(A, B, CF, 8);
            } else if (Spec.Kind == 2) {
              Exp = RefInc(A, CF, 8);
            } else {
              Exp = RefDec(A, CF, 8);
            }
            REQUIRE(MemByte[0] == Exp.Res);
            REQUIRE(MemByte[1] == 0x5A);
            REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
          }
        }
      }
    }
  }
}

TEST_CASE("NarrowAdcSbbRcl - 16-bit boundary sweeps for adc, sbb, inc, dec, neg, lock mem") {
  constexpr uint64_t UpperA = 0xDEAD'BEEF'CAFE'0000ULL;
  constexpr uint64_t UpperB = 0x1234'5678'9ABC'0000ULL;
  constexpr std::array<uint16_t, 21> Vals16 {
    0x0000, 0x0001, 0x000F, 0x0010, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0FFF, 0x1000, 0x1234,
    0x4000, 0x7FEF, 0x7FFF, 0x8000, 0x8001, 0xBFFF, 0xFFEF, 0xFFF0, 0xFFFE, 0xFFFF,
  };
  constexpr std::array<uint16_t, 10> Imm16Vals {
    0x0000, 0x0001, 0xFFFF, 0x0010, 0x0FFF, 0x1234, 0xEDCC, 0x7FFF, 0x8000, 0xF001,
  };

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& State = Env.Thread->CurrentFrame->State;

    // 1. 16-bit reg-reg adc ax, bx (66 11 D8) and sbb ax, bx (66 19 D8).
    for (const bool IsSbb : {false, true}) {
      for (const bool CarryFromAdd : {false, true}) {
        Env.LoadCode(WrapWithFlags({0x66, static_cast<uint8_t>(IsSbb ? 0x19 : 0x11), 0xD8}, CarryFromAdd));
        for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
          const bool CF = CFInt != 0;
          for (const uint16_t A : Vals16) {
            for (const uint16_t B : Vals16) {
              State.gregs[FEXCore::X86State::REG_RAX] = UpperA | A;
              State.gregs[FEXCore::X86State::REG_RBX] = UpperB | B;
              State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
              State.gregs[FEXCore::X86State::REG_R12] = ~0ULL;
              State.gregs[FEXCore::X86State::REG_R13] = CF ? 1ULL : 0ULL;
              Env.RunLoadedGuest();

              const auto Exp = IsSbb ? RefSbb(A, B, CF, 16) : RefAdc(A, B, CF, 16);
              REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (UpperA | Exp.Res));
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
            }
          }
        }
      }
    }

    // 2. 16-bit imm16 adc ax, imm16 (66 15 iw) and sbb ax, imm16 (66 1D iw).
    for (const bool IsSbb : {false, true}) {
      for (const uint16_t Imm : Imm16Vals) {
        for (const bool CarryFromAdd : {false, true}) {
          Env.LoadCode(WrapWithFlags(
            {0x66, static_cast<uint8_t>(IsSbb ? 0x1D : 0x15), static_cast<uint8_t>(Imm & 0xFF), static_cast<uint8_t>(Imm >> 8)}, CarryFromAdd));
          for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
            const bool CF = CFInt != 0;
            for (const uint16_t A : Vals16) {
              State.gregs[FEXCore::X86State::REG_RAX] = UpperA | A;
              State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
              State.gregs[FEXCore::X86State::REG_R12] = ~0ULL;
              State.gregs[FEXCore::X86State::REG_R13] = CF ? 1ULL : 0ULL;
              Env.RunLoadedGuest();

              const auto Exp = IsSbb ? RefSbb(A, Imm, CF, 16) : RefAdc(A, Imm, CF, 16);
              REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (UpperA | Exp.Res));
              REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
            }
          }
        }
      }
    }

    // 3. 16-bit SameSrc, inc ax, dec ax, neg ax.
    for (const bool IsSbb : {false, true}) {
      Env.LoadCode(WrapWithFlags({0x66, static_cast<uint8_t>(IsSbb ? 0x19 : 0x11), 0xC0}));
      for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
        const bool CF = CFInt != 0;
        for (const uint16_t A : Vals16) {
          State.gregs[FEXCore::X86State::REG_RAX] = UpperA | A;
          State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
          Env.RunLoadedGuest();
          const auto Exp = IsSbb ? RefSbb(A, A, CF, 16) : RefAdc(A, A, CF, 16);
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (UpperA | Exp.Res));
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
        }
      }
    }

    struct Unary16 {
      std::initializer_list<uint8_t> Bytes;
      int Kind; // 0=inc, 1=dec, 2=neg
    };
    const std::array<Unary16, 3> U16 {{
      {{0x66, 0xFF, 0xC0}, 0}, // inc ax
      {{0x66, 0xFF, 0xC8}, 1}, // dec ax
      {{0x66, 0xF7, 0xD8}, 2}, // neg ax
    }};
    for (const auto& Spec : U16) {
      Env.LoadCode(WrapWithFlags(Spec.Bytes));
      for (unsigned CFInt = 0; CFInt < 2; ++CFInt) {
        const bool CF = CFInt != 0;
        for (const uint16_t A : Vals16) {
          State.gregs[FEXCore::X86State::REG_RAX] = UpperA | A;
          State.gregs[FEXCore::X86State::REG_R10] = CF ? FLAG_CF : (FLAG_ALL6 & ~FLAG_CF);
          Env.RunLoadedGuest();
          const auto Exp = Spec.Kind == 0 ? RefInc(A, CF, 16) : (Spec.Kind == 1 ? RefDec(A, CF, 16) : RefNeg(A, 16));
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == (UpperA | Exp.Res));
          REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6) == Exp.Flags);
        }
      }
    }

    // 4. Narrow NEG + dead-flag ADC/SBB imm kernel (k_neg16_8) with dead-sxtb/sxth elimination:
    //    neg dx; adc r8w, 3; neg r8b; sbb dl, 5; neg r8w; adc dx, 7; neg dl; sbb r8b, 1; xor eax, eax; ret
    {
      Env.LoadCode({
        0x66, 0xF7, 0xDA,             // neg dx
        0x66, 0x41, 0x83, 0xD0, 0x03, // adc r8w, 3
        0x41, 0xF6, 0xD8,             // neg r8b
        0x80, 0xDA, 0x05,             // sbb dl, 5
        0x66, 0x41, 0xF7, 0xD8,       // neg r8w
        0x66, 0x83, 0xD2, 0x07,       // adc dx, 7
        0xF6, 0xDA,                   // neg dl
        0x41, 0x80, 0xD8, 0x01,       // sbb r8b, 1
        0x31, 0xC0,                   // xor eax, eax
        0xC3,                         // ret
      });
      constexpr std::array<uint16_t, 10> SeedVals {
        0x0000, 0x0001, 0x007F, 0x0080, 0x00FF, 0x0100, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF,
      };
      for (const uint16_t D0 : SeedVals) {
        for (const uint16_t R0 : SeedVals) {
          State.gregs[FEXCore::X86State::REG_RDX] = UpperA | D0;
          State.gregs[FEXCore::X86State::REG_R8] = UpperB | R0;
          State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DEF0ULL;
          Env.RunLoadedGuest();

          uint16_t DX = D0;
          uint16_t R8W = R0;
          const auto S1 = RefNeg(DX, 16);
          DX = static_cast<uint16_t>(S1.Res);
          const auto S2 = RefAdc(R8W, 3, (S1.Flags & FLAG_CF) != 0, 16);
          R8W = static_cast<uint16_t>(S2.Res);
          const auto S3 = RefNeg(R8W & 0xFFu, 8);
          R8W = static_cast<uint16_t>((R8W & 0xFF00u) | S3.Res);
          const auto S4 = RefSbb(DX & 0xFFu, 5, (S3.Flags & FLAG_CF) != 0, 8);
          DX = static_cast<uint16_t>((DX & 0xFF00u) | S4.Res);
          const auto S5 = RefNeg(R8W, 16);
          R8W = static_cast<uint16_t>(S5.Res);
          const auto S6 = RefAdc(DX, 7, (S5.Flags & FLAG_CF) != 0, 16);
          DX = static_cast<uint16_t>(S6.Res);
          const auto S7 = RefNeg(DX & 0xFFu, 8);
          DX = static_cast<uint16_t>((DX & 0xFF00u) | S7.Res);
          const auto S8 = RefSbb(R8W & 0xFFu, 1, (S7.Flags & FLAG_CF) != 0, 8);
          R8W = static_cast<uint16_t>((R8W & 0xFF00u) | S8.Res);

          REQUIRE(State.gregs[FEXCore::X86State::REG_RDX] == (UpperA | DX));
          REQUIRE(State.gregs[FEXCore::X86State::REG_R8] == (UpperB | R8W));
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == 0);
        }
      }
    }
  }
}

TEST_CASE("NarrowAdcSbbRcl - 8/16/32/64-bit RCL and RCR execution (1-bit, variable, ecx/cl, chains)") {
  constexpr std::array<unsigned, 13> Counts {0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64};
  constexpr std::array<uint64_t, 12> TestVals {
    0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x0000'0000'0000'0040ULL, 0x0000'0000'0000'0080ULL,
    0x0000'0000'0000'00C0ULL, 0x0000'0000'0000'4000ULL, 0x0000'0000'0000'8000ULL, 0x0000'0000'4000'0001ULL,
    0x0000'0000'8000'0001ULL, 0x4000'0000'C000'C0C1ULL, 0x8000'0000'4000'8081ULL, 0xFFFF'FFFF'FFFF'FFFFULL,
  };
  constexpr uint64_t SentinelHi = 0xDEAD'BEEF'CAFE'BABEULL;

  for (const auto& Cfg : GetExecutableConfigs()) {
    INFO("SupportsFlagM=" << Cfg.SupportsFlagM << " SupportsAPFLG=" << Cfg.SupportsAPFLG);
    JITEnv Env(Cfg.SupportsFlagM, Cfg.SupportsAPFLG, /*CaptureDisasm=*/false);
    auto& State = Env.Thread->CurrentFrame->State;

    // 1. 1-bit RCL and RCR across 8/16/32/64-bit (plus ah) with all 64 initial flag combinations on sentinel values.
    struct OneBitSpec {
      std::initializer_list<uint8_t> Bytes;
      unsigned Bits;
      bool IsRcr;
      bool IsHigh8;
    };
    const std::array<OneBitSpec, 10> OneBitSpecs {{
      {{0xD0, 0xD0}, 8, false, false},        // rcl al, 1
      {{0xD0, 0xD4}, 8, false, true},         // rcl ah, 1
      {{0x66, 0xD1, 0xD0}, 16, false, false}, // rcl ax, 1
      {{0xD1, 0xD0}, 32, false, false},       // rcl eax, 1
      {{0x48, 0xD1, 0xD0}, 64, false, false}, // rcl rax, 1
      {{0xD0, 0xD8}, 8, true, false},         // rcr al, 1
      {{0xD0, 0xDC}, 8, true, true},          // rcr ah, 1
      {{0x66, 0xD1, 0xD8}, 16, true, false},  // rcr ax, 1
      {{0xD1, 0xD8}, 32, true, false},        // rcr eax, 1
      {{0x48, 0xD1, 0xD8}, 64, true, false},  // rcr rax, 1
    }};

    constexpr std::array<uint64_t, 4> InitFlagSets {
      0ULL,
      FLAG_CF | FLAG_OF,
      FLAG_SZPA,
      FLAG_ALL6,
    };

    for (const auto& Spec : OneBitSpecs) {
      Env.LoadCode(WrapWithFlags(Spec.Bytes));
      for (const uint64_t InitF : InitFlagSets) {
        const bool InitCF = (InitF & FLAG_CF) != 0;
        for (const uint64_t RawV : TestVals) {
          uint64_t InRAX = RawV;
          uint64_t KeepMask = 0;
          if (Spec.Bits == 8 && Spec.IsHigh8) {
            KeepMask = SentinelHi & ~0xFF00ULL;
            InRAX = KeepMask | ((RawV & 0xFFULL) << 8);
          } else if (Spec.Bits == 8) {
            KeepMask = SentinelHi & ~0xFFULL;
            InRAX = KeepMask | (RawV & 0xFFULL);
          } else if (Spec.Bits == 16) {
            KeepMask = SentinelHi & ~0xFFFFULL;
            InRAX = KeepMask | (RawV & 0xFFFFULL);
          } else if (Spec.Bits == 32) {
            // Put non-zero upper 32 bits to verify 32-bit zero-extension!
            InRAX = (SentinelHi & 0xFFFF'FFFF'0000'0000ULL) | (RawV & 0xFFFF'FFFFULL);
          }

          State.gregs[FEXCore::X86State::REG_RAX] = InRAX;
          State.gregs[FEXCore::X86State::REG_R10] = InitF;
          Env.RunLoadedGuest();

          const uint64_t OperandVal = Spec.IsHigh8 ? ((InRAX >> 8) & 0xFFULL) : InRAX;
          const auto Exp = Spec.IsRcr ? RefRcr(OperandVal, 1, InitCF, Spec.Bits) : RefRcl(OperandVal, 1, InitCF, Spec.Bits);

          uint64_t ExpRAX = Exp.Res;
          if (Spec.Bits == 8 && Spec.IsHigh8) {
            ExpRAX = KeepMask | (Exp.Res << 8);
          } else if (Spec.Bits == 8 || Spec.Bits == 16) {
            ExpRAX = KeepMask | Exp.Res;
          }

          const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
          REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == ExpRAX);
          REQUIRE((GotF & FLAG_SZPA) == (InitF & FLAG_SZPA));
          REQUIRE(((GotF & FLAG_CF) != 0) == Exp.CF);
          REQUIRE(((GotF & FLAG_OF) != 0) == Exp.OF);
        }
      }
    }

    // 2. Variable-count RCL and RCR via CL across 8/16/32/64-bit for all 13 counts.
    struct VarSpec {
      std::initializer_list<uint8_t> Bytes;
      unsigned Bits;
      bool IsRcr;
    };
    const std::array<VarSpec, 8> VarSpecs {{
      {{0xD2, 0xD0}, 8, false},        // rcl al, cl
      {{0x66, 0xD3, 0xD0}, 16, false}, // rcl ax, cl
      {{0xD3, 0xD0}, 32, false},       // rcl eax, cl
      {{0x48, 0xD3, 0xD0}, 64, false}, // rcl rax, cl
      {{0xD2, 0xD8}, 8, true},         // rcr al, cl
      {{0x66, 0xD3, 0xD8}, 16, true},  // rcr ax, cl
      {{0xD3, 0xD8}, 32, true},        // rcr eax, cl
      {{0x48, 0xD3, 0xD8}, 64, true},  // rcr rax, cl
    }};

    for (const auto& Spec : VarSpecs) {
      Env.LoadCode(WrapWithFlags(Spec.Bytes));
      for (const unsigned Cnt : Counts) {
        for (const uint64_t InitF : InitFlagSets) {
          const bool InitCF = (InitF & FLAG_CF) != 0;
          for (const uint64_t RawV : TestVals) {
            uint64_t KeepMask = 0;
            uint64_t InRAX = RawV;
            if (Spec.Bits == 8) {
              KeepMask = SentinelHi & ~0xFFULL;
              InRAX = KeepMask | (RawV & 0xFFULL);
            } else if (Spec.Bits == 16) {
              KeepMask = SentinelHi & ~0xFFFFULL;
              InRAX = KeepMask | (RawV & 0xFFFFULL);
            } else if (Spec.Bits == 32) {
              InRAX = (SentinelHi & 0xFFFF'FFFF'0000'0000ULL) | (RawV & 0xFFFF'FFFFULL);
            }

            State.gregs[FEXCore::X86State::REG_RAX] = InRAX;
            State.gregs[FEXCore::X86State::REG_RCX] = 0x1234'5678'9ABC'DE00ULL | Cnt;
            State.gregs[FEXCore::X86State::REG_R10] = InitF;
            Env.RunLoadedGuest();

            const auto Exp = Spec.IsRcr ? RefRcr(InRAX, Cnt, InitCF, Spec.Bits) : RefRcl(InRAX, Cnt, InitCF, Spec.Bits);
            const uint64_t ExpRAX = (Spec.Bits == 8 || Spec.Bits == 16) ? (KeepMask | Exp.Res) : Exp.Res;
            const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;

            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == ExpRAX);
            REQUIRE((GotF & FLAG_SZPA) == (InitF & FLAG_SZPA));
            if (Exp.CheckCF) {
              REQUIRE(((GotF & FLAG_CF) != 0) == Exp.CF);
              if (Exp.CheckOF) {
                REQUIRE(((GotF & FLAG_OF) != 0) == Exp.OF);
              }
            } else {
              // Effective count == 0: ALL 6 flags must be preserved!
              REQUIRE(GotF == InitF);
            }
          }
        }
      }
    }

    // 3. Dest == RCX 32-bit variable RCL/RCR: `rcl ecx, cl` (D3 D1) and `rcr ecx, cl` (D3 D9).
    // Verifies ZeroShiftResult(Op) always zero-extends upper 32 bits even when count masks to 0!
    for (const bool IsRcr : {false, true}) {
      Env.LoadCode(WrapWithFlags({0xD3, static_cast<uint8_t>(IsRcr ? 0xD9 : 0xD1)}));
      for (const unsigned Cnt : Counts) {
        for (const uint64_t InitF : InitFlagSets) {
          const bool InitCF = (InitF & FLAG_CF) != 0;
          const uint32_t Low32 = 0xC0DE'5A00u | (Cnt & 0xFFu);
          const uint64_t InRCX = 0xDEAD'BEEF'0000'0000ULL | Low32;

          State.gregs[FEXCore::X86State::REG_RCX] = InRCX;
          State.gregs[FEXCore::X86State::REG_R10] = InitF;
          Env.RunLoadedGuest();

          const auto Exp = IsRcr ? RefRcr(Low32, Cnt, InitCF, 32) : RefRcl(Low32, Cnt, InitCF, 32);
          const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;

          REQUIRE(State.gregs[FEXCore::X86State::REG_RCX] == Exp.Res);
          REQUIRE((GotF & FLAG_SZPA) == (InitF & FLAG_SZPA));
          if (Exp.CheckCF) {
            REQUIRE(((GotF & FLAG_CF) != 0) == Exp.CF);
            if (Exp.CheckOF) {
              REQUIRE(((GotF & FLAG_OF) != 0) == Exp.OF);
            }
          } else {
            REQUIRE(GotF == InitF);
          }
        }
      }
    }

    // 4. 1-bit RCL chain exercising RFCE `adcs` fusion at runtime:
    //    push r10; popfq; rcl eax, 1; rcl ebx, 1; setc r8b; seto r9b; xor edx, edx; ret
    {
      Env.LoadCode({
        0x41,
        0x52,
        0x9D, // push r10; popfq
        0xD1,
        0xD0, // rcl eax, 1
        0xD1,
        0xD3, // rcl ebx, 1
        0x41,
        0x0F,
        0x92,
        0xC0, // setc r8b
        0x41,
        0x0F,
        0x90,
        0xC1, // seto r9b
        0x31,
        0xD2, // xor edx, edx (kills N, Z, P, A, C, V)
        0xC3, // ret
      });
      for (const uint64_t InitF : InitFlagSets) {
        const bool InitCF = (InitF & FLAG_CF) != 0;
        for (const uint32_t A : {0x00000000u, 0x40000001u, 0x80000000u, 0xC0000005u}) {
          for (const uint32_t B : {0x00000000u, 0x40000000u, 0x80000001u, 0xC0000003u}) {
            State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'0000'0000ULL | A;
            State.gregs[FEXCore::X86State::REG_RBX] = 0xCAFE'BABE'0000'0000ULL | B;
            State.gregs[FEXCore::X86State::REG_R8] = 0xAA;
            State.gregs[FEXCore::X86State::REG_R9] = 0xBB;
            State.gregs[FEXCore::X86State::REG_R10] = InitF;
            Env.RunLoadedGuest();

            const auto Step1 = RefRcl(A, 1, InitCF, 32);
            const auto Step2 = RefRcl(B, 1, Step1.CF, 32);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == Step1.Res);
            REQUIRE(State.gregs[FEXCore::X86State::REG_RBX] == Step2.Res);
            REQUIRE(State.gregs[FEXCore::X86State::REG_R8] == (Step2.CF ? 1ULL : 0ULL));
            REQUIRE(State.gregs[FEXCore::X86State::REG_R9] == (Step2.OF ? 1ULL : 0ULL));
          }
        }
      }
    }

    // 5. 1-bit RCL with live PF/SF/ZF/AF after `add edx, esi` (guards APFLG + non-APFLG flag preservation).
    {
      Env.LoadCode({
        0x01,
        0xF2, // add edx, esi
        0xD1,
        0xD0, // rcl eax, 1
        0x9C,
        0x41,
        0x5B, // pushfq; pop r11
        0xC3, // ret
      });
      for (const uint32_t D : {0x00000000u, 0x0000000Fu, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu}) {
        for (const uint32_t S : {0x00000001u, 0x00000002u, 0x80000000u}) {
          for (const uint32_t A : {0x40000001u, 0x80000001u, 0xC0000000u}) {
            State.gregs[FEXCore::X86State::REG_RDX] = D;
            State.gregs[FEXCore::X86State::REG_RSI] = S;
            State.gregs[FEXCore::X86State::REG_RAX] = A;
            Env.RunLoadedGuest();

            const auto AddRef = RefAdc(D, S, false, 32);
            const auto RclRef = RefRcl(A, 1, (AddRef.Flags & FLAG_CF) != 0, 32);
            const uint64_t GotF = State.gregs[FEXCore::X86State::REG_R11] & FLAG_ALL6;
            const uint64_t ExpF = (AddRef.Flags & FLAG_SZPA) | (RclRef.CF ? FLAG_CF : 0) | (RclRef.OF ? FLAG_OF : 0);

            REQUIRE(State.gregs[FEXCore::X86State::REG_RAX] == RclRef.Res);
            REQUIRE(GotF == ExpF);
          }
        }
      }
    }
  }
}

#endif // ARCHITECTURE_arm64 || VIXL_SIMULATOR
