// SPDX-License-Identifier: MIT
#ifdef VIXL_DISASSEMBLER
#include "Disassembly.h"
#endif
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
#include <optional>
#include <string_view>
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
constexpr uint64_t FLAG_NO_AF = FLAG_ALL6 & ~FLAG_AF;

struct FeatureConfig {
  bool SupportsFlagM = true;
  bool SupportsFlagM2 = true;
  bool SupportsAPFLG = false;
  bool SupportsLRCPC2 = true;
  bool SupportsAVX = false;
  bool EnableTSO = false;
  const char* Name = "Default";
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

#ifdef VIXL_DISASSEMBLER
constexpr std::array<FeatureConfig, 4> kFlagDisasmConfigs {{
  {true, true, true, true, false, false, "FlagM+FlagM2+APFLG"},
  {true, true, false, true, false, false, "FlagM+FlagM2"},
  {true, false, false, true, false, false, "FlagM"},
  {false, false, false, true, false, false, "NoFlagM"},
}};
#endif

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
fextl::vector<FeatureConfig> GetExecutableFlagConfigs() {
  [[maybe_unused]] const auto RealHost = FetchRealHostFeatures();
  fextl::vector<FeatureConfig> Configs;
  Configs.push_back({false, false, false, RealHost.SupportsTSOImm9 != 0, false, false, "NoFlagM"});
#ifdef VIXL_SIMULATOR
  Configs.push_back({true, false, false, true, false, false, "FlagM"});
  Configs.push_back({true, true, false, true, false, false, "FlagM+FlagM2"});
#else
  if (RealHost.SupportsFlagM) {
    Configs.push_back({true, false, false, RealHost.SupportsTSOImm9 != 0, false, false, "FlagM"});
    if (RealHost.SupportsFlagM2) {
      Configs.push_back({true, true, false, RealHost.SupportsTSOImm9 != 0, false, false, "FlagM+FlagM2"});
      if (RealHost.SupportsAPFLG) {
        Configs.push_back({true, true, true, RealHost.SupportsTSOImm9 != 0, false, false, "FlagM+FlagM2+APFLG"});
      }
    }
  }
#endif
  return Configs;
}
#endif

struct GuestSnapshot {
  std::array<uint64_t, 16> GPRs {};
  uint64_t EFlags {};
  std::array<uint64_t, 8> OutMem {};
};

struct GuestInputs {
  std::array<uint64_t, 16> GPRs {};
  uint64_t InitialMem0 = 0x1122334455667788ULL;
};

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
#ifdef VIXL_DISASSEMBLER
  std::optional<DisasmCapture> Capture;
#endif
  size_t PageSize {};
  size_t TotalMemSize {};
  static constexpr size_t kNumDataPages = 8;

  JITEnv(const FeatureConfig& Cfg, bool CaptureDisasm, bool DisableOpt = false) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    // Layout:
    //   Page 0: Code page (first 2048B code, +2048B flag-capture trampoline)
    //   Page 1: Stack page
    //   Pages 2..(2+kNumDataPages-1): Data region (>= 32 KiB, supports offsets up to +0x7000)
    TotalMemSize = PageSize * (2 + kNumDataPages);

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, Cfg.EnableTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");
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
    HostFeatures.SupportsFlagM = Cfg.SupportsFlagM;
    HostFeatures.SupportsFlagM2 = Cfg.SupportsFlagM2;
    HostFeatures.SupportsAPFLG = Cfg.SupportsAPFLG;
    HostFeatures.SupportsTSOImm9 = Cfg.SupportsLRCPC2;
    HostFeatures.SupportsRCPC = Cfg.SupportsLRCPC2;
    HostFeatures.ProcessFeatures.SupportsAVX = Cfg.SupportsAVX;
    if (Cfg.SupportsAVX) {
      HostFeatures.SupportsSVEBitPerm = false;
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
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
    std::memset(Mem + PageSize, 0, TotalMemSize - PageSize);

    // Return trampoline at +2048: `pushfq; pop r15; ret`
    static constexpr uint8_t kCaptureFlagsTrampoline[] = {0x9C, 0x41, 0x5F, 0xC3};
    std::memcpy(Mem + 2048, kCaptureFlagsTrampoline, sizeof(kCaptureFlagsTrampoline));

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

#ifdef VIXL_DISASSEMBLER
    if (CaptureDisasm) {
      Capture.emplace();
    }
#endif
  }

  ~JITEnv() {
#ifdef VIXL_DISASSEMBLER
    Capture.reset();
#endif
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
  uint64_t CaptureFlagsRIP() const {
    return reinterpret_cast<uint64_t>(Mem + 2048);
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
  uint8_t* DataRegion() const {
    return Mem + PageSize * 2;
  }
  size_t DataRegionSize() const {
    return PageSize * kNumDataPages;
  }

  void InvalidateCodeRange() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), 2048);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), 2048);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

#ifdef VIXL_DISASSEMBLER
  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    LoadCode(Bytes);
    REQUIRE(Capture.has_value());
    Capture->Compile(*CTX, Thread, CodeRIP());
    REQUIRE(Thread->LookupCache->FindBlock(Thread, CodeRIP()) != 0);
    return Capture->Lines;
  }
#endif

  void InitDataPattern() {
    auto* Words = reinterpret_cast<uint64_t*>(DataRegion());
    const size_t Count = DataRegionSize() / sizeof(uint64_t);
    for (size_t i = 0; i < Count; ++i) {
      Words[i] = 0xA5A5'0000'0000'0000ULL ^ (i * 0x9E37'79B9'7F4A'7C15ULL + 0x1234'5678ULL);
    }
  }

  GuestSnapshot RunLoaded(const GuestInputs& In, bool PointRbxToData = false, bool PointRsiToData = false, bool PointRdiToDataOut = false,
                          bool SetGsToData = false) {
    auto* Frame = Thread->CurrentFrame;
    InitDataPattern();
    std::memcpy(DataRegion(), &In.InitialMem0, sizeof(In.InitialMem0));
    std::memset(DataRegion() + 0x100, 0, 64);

    for (size_t i = 0; i < 16; ++i) {
      Frame->State.gregs[i] = In.GPRs[i];
    }
    if (PointRbxToData) {
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(DataRegion());
    }
    if (PointRsiToData) {
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(DataRegion());
    }
    if (PointRdiToDataOut) {
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(DataRegion() + 0x100);
    }
    Frame->State.gs_cached = SetGsToData ? reinterpret_cast<uint64_t>(DataRegion()) : 0;
    Frame->State.fs_cached = 0;

    Frame->State.flags[FEXCore::X86State::RFLAG_CF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_PF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_AF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_ZF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_SF_RAW_LOC] = 0;
    Frame->State.flags[FEXCore::X86State::RFLAG_OF_RAW_LOC] = 0;

    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    SP[0] = CaptureFlagsRIP();
    SP[1] = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);

    GuestSnapshot Out {};
    for (size_t i = 0; i < 16; ++i) {
      Out.GPRs[i] = Frame->State.gregs[i];
    }
    Out.EFlags = Frame->State.gregs[FEXCore::X86State::REG_R15] & FLAG_ALL6;
    std::memcpy(Out.OutMem.data(), DataRegion() + 0x100, sizeof(Out.OutMem));
    return Out;
  }
};

// ---------------------------------------------------------------------------
// x86-64 test snippets for RFCE (R1-R4) and Addressing.cpp optimizations
// ---------------------------------------------------------------------------

// R1: `dec rcx; jnz -5; xor eax, eax; ret` (CF dead on loop exit)
const fextl::vector<uint8_t> kDecLoopDeadCf = {
  0x48, 0xFF, 0xC9, // dec rcx
  0x75, 0xFB,       // jnz -5
  0x31, 0xC0,       // xor eax, eax
  0xC3,             // ret
};

// R1: `stc; dec rcx; jnz -5; setc al; ret` (CF LIVE on loop exit -> must preserve CF=1!)
const fextl::vector<uint8_t> kDecLoopLiveCfSet = {
  0xF9,             // stc
  0x48, 0xFF, 0xC9, // dec rcx
  0x75, 0xFB,       // jnz -5
  0x0F, 0x92, 0xC0, // setc al
  0xC3,             // ret
};

// R1: `clc; dec rcx; jnz -5; setc al; ret` (CF LIVE on loop exit -> must preserve CF=0!)
const fextl::vector<uint8_t> kDecLoopLiveCfClear = {
  0xF8,             // clc
  0x48, 0xFF, 0xC9, // dec rcx
  0x75, 0xFB,       // jnz -5
  0x0F, 0x92, 0xC0, // setc al
  0xC3,             // ret
};

// R1: `shl rax, cl; dec rdx; jnz -8; xor ebx, ebx; ret` (variable shift in loop, flags dead on exit)
const fextl::vector<uint8_t> kVarShiftLoopDeadFlags = {
  0x48, 0xD3, 0xE0, // shl rax, cl
  0x48, 0xFF, 0xCA, // dec rdx
  0x75, 0xF8,       // jnz -8
  0x31, 0xDB,       // xor ebx, ebx
  0xC3,             // ret
};

// R1: `rol rax, cl; dec rdx; jnz -8; xor ebx, ebx; ret` (variable rotate in loop, flags dead on exit)
const fextl::vector<uint8_t> kVarRotateLoopDeadFlags = {
  0x48, 0xD3, 0xC0, // rol rax, cl
  0x48, 0xFF, 0xCA, // dec rdx
  0x75, 0xF8,       // jnz -8
  0x31, 0xDB,       // xor ebx, ebx
  0xC3,             // ret
};

// R1: `cmpxchg8b [rsi]; jnz -5; xor ecx, ecx; ret` (CmpPairZ preserve mask dead on loop exit)
const fextl::vector<uint8_t> kCmpxchg8bLoopDeadFlags = {
  0x0F, 0xC7, 0x0E, // cmpxchg8b [rsi]
  0x75, 0xFB,       // jnz -5
  0x31, 0xC9,       // xor ecx, ecx
  0xC3,             // ret
};

// R2a: Non-FlagM straight-line partial-bit kill: `dec rax; sete bl; xor ecx, ecx; ret`
const fextl::vector<uint8_t> kDecSeteDeadCf = {
  0x48, 0xFF, 0xC8, // dec rax
  0x0F, 0x94, 0xC3, // sete bl
  0x31, 0xC9,       // xor ecx, ecx
  0xC3,             // ret
};

// R2b: Carry chain with intervening `inc` (only CF live across `inc`, NZV dead):
// `add rax, rbx; inc rdx; adc rcx, r8; xor esi, esi; ret`
const fextl::vector<uint8_t> kAddIncAdcDeadNzv = {
  0x48, 0x01, 0xD8, // add rax, rbx
  0x48, 0xFF, 0xC2, // inc rdx
  0x4C, 0x11, 0xC1, // adc rcx, r8
  0x31, 0xF6,       // xor esi, esi
  0xC3,             // ret
};

// R2b: Borrow chain with intervening `dec` (only CF live across `dec`, NZV dead):
// `sub rax, rbx; dec rdx; sbb rcx, r8; xor esi, esi; ret`
const fextl::vector<uint8_t> kSubDecSbbDeadNzv = {
  0x48, 0x29, 0xD8, // sub rax, rbx
  0x48, 0xFF, 0xCA, // dec rdx
  0x4C, 0x19, 0xC1, // sbb rcx, r8
  0x31, 0xF6,       // xor esi, esi
  0xC3,             // ret
};

// R2b negative: intervening `inc` has live ZF (`sete r9b`) AND `adc` needs `add`'s CF!
// `add rax, rbx; inc rdx; sete r9b; adc rcx, r8; xor esi, esi; ret`
const fextl::vector<uint8_t> kAddIncSeteAdcLiveZf = {
  0x48, 0x01, 0xD8,       // add rax, rbx
  0x48, 0xFF, 0xC2,       // inc rdx
  0x41, 0x0F, 0x94, 0xC1, // sete r9b
  0x4C, 0x11, 0xC1,       // adc rcx, r8
  0x31, 0xF6,             // xor esi, esi
  0xC3,                   // ret
};

// R3: Back-to-back `cmc; cmc` CarryInvert cancellation:
// `add rax, rbx; cmc; cmc; adc rcx, rdx; xor esi, esi; ret`
const fextl::vector<uint8_t> kDoubleCmcCancel = {
  0x48, 0x01, 0xD8, // add rax, rbx
  0xF5,             // cmc
  0xF5,             // cmc
  0x48, 0x11, 0xD1, // adc rcx, rdx
  0x31, 0xF6,       // xor esi, esi
  0xC3,             // ret
};

// R3: Dead-CF `cmc` folded into `setc` / `cmovc`:
// `add rax, rbx; cmc; setc cl; xor edx, edx; ret`
const fextl::vector<uint8_t> kAddCmcSetcDeadCf = {
  0x48, 0x01, 0xD8, // add rax, rbx
  0xF5,             // cmc
  0x0F, 0x92, 0xC1, // setc cl
  0x31, 0xD2,       // xor edx, edx
  0xC3,             // ret
};

// `sub rax, rbx; cmc; cmovc rcx, rdx; xor esi, esi; ret`
const fextl::vector<uint8_t> kSubCmcCmovcDeadCf = {
  0x48, 0x29, 0xD8,       // sub rax, rbx
  0xF5,                   // cmc
  0x48, 0x0F, 0x42, 0xCA, // cmovc rcx, rdx
  0x31, 0xF6,             // xor esi, esi
  0xC3,                   // ret
};

// R3: `SinkCarryInvert` across non-SRA register flush (`r12` -> `OP_STORECONTEXT`):
// `add r12, 1; jne -6; ret` (loop modifies non-SRA r12; CF live on ret exit!)
const fextl::vector<uint8_t> kSinkCfinvNonSraLoop = {
  0x49, 0x83, 0xC4, 0x01, // add r12, 1
  0x75, 0xFA,             // jne -6
  0xC3,                   // ret
};

// R3: `SinkCarryInvert` cold multi-pred loop exit splitting:
// Two predecessors reach shared `ret`: early `jo exit` and loop fallthrough!
// 0x00: 83 C0 01  add eax, 1
// 0x03: 70 05     jo +5 -> 0x0A (ret)
// 0x05: 01 D0     add eax, edx
// 0x07: 75 F7     jne -9 -> 0x00
// 0x09: 90        nop
// 0x0A: C3        ret
const fextl::vector<uint8_t> kSinkCfinvMultiPredExit = {
  0x83, 0xC0, 0x01, // add eax, 1
  0x70, 0x05,       // jo +5 -> 0x0A
  0x01, 0xD0,       // add eax, edx
  0x75, 0xF7,       // jne -9 -> 0x00
  0x90,             // nop
  0xC3,             // ret
};

// R4: Redundant `test` after `sub` (only ZF live):
// `sub rax, rbx; test rax, rax; cmove rcx, rdx; xor esi, esi; ret`
const fextl::vector<uint8_t> kSubTestCmove = {
  0x48, 0x29, 0xD8,       // sub rax, rbx
  0x48, 0x85, 0xC0,       // test rax, rax
  0x48, 0x0F, 0x44, 0xCA, // cmove rcx, rdx
  0x31, 0xF6,             // xor esi, esi
  0xC3,                   // ret
};

// R4: Redundant `test` after `and`:
// `and rax, rbx; test rax, rax; sete cl; xor esi, esi; ret`
const fextl::vector<uint8_t> kAndTestSete = {
  0x48, 0x21, 0xD8, // and rax, rbx
  0x48, 0x85, 0xC0, // test rax, rax
  0x0F, 0x94, 0xC1, // sete cl
  0x31, 0xF6,       // xor esi, esi
  0xC3,             // ret
};

// R4 negative: `sub rax, rbx; test rax, rax; cmovg rcx, rdx; xor esi, esi; ret`
// `cmovg` reads OF, and `test` clears OF whereas `sub` may set OF on signed overflow!
const fextl::vector<uint8_t> kSubTestCmovgMustKeepTest = {
  0x48, 0x29, 0xD8,       // sub rax, rbx
  0x48, 0x85, 0xC0,       // test rax, rax
  0x48, 0x0F, 0x4F, 0xCA, // cmovg rcx, rdx
  0x31, 0xF6,             // xor esi, esi
  0xC3,                   // ret
};

// R4: Duplicate identical compare in same block:
// `cmp rax, rbx; cmovl rcx, r8; cmp rax, rbx; cmovg rdx, r9; xor esi, esi; ret`
const fextl::vector<uint8_t> kDuplicateCmp = {
  0x48, 0x39, 0xD8,       // cmp rax, rbx
  0x49, 0x0F, 0x4C, 0xC8, // cmovl rcx, r8
  0x48, 0x39, 0xD8,       // cmp rax, rbx
  0x49, 0x0F, 0x4F, 0xD1, // cmovg rdx, r9
  0x31, 0xF6,             // xor esi, esi
  0xC3,                   // ret
};

// R4: Narrow compare `IsZeroExtendedTo` (`shr eax, 24; cmp al, 5; sete dl; xor esi, esi; ret`)
const fextl::vector<uint8_t> kShrNarrowCmp = {
  0xC1, 0xE8, 0x18, // shr eax, 24
  0x3C, 0x05,       // cmp al, 5
  0x0F, 0x94, 0xC2, // sete dl
  0x31, 0xF6,       // xor esi, esi
  0xC3,             // ret
};

// R4: `AddNZCV(x, 0)` branch fold & 32-bit `OP_LSHL` narrowing:
// 0x00: C1 E0 03  shl eax, 3
// 0x03: 83 C0 00  add eax, 0
// 0x06: 74 04     jz +4 -> 0x0C
// 0x08: B3 01     mov bl, 1
// 0x0A: EB 02     jmp +2 -> 0x0E
// 0x0C: B3 02     mov bl, 2
// 0x0E: 31 F6     xor esi, esi
// 0x10: C3        ret
const fextl::vector<uint8_t> kShlAndAddZeroBranch = {
  0xC1, 0xE0, 0x03, // shl eax, 3
  0x83, 0xC0, 0x00, // add eax, 0
  0x74, 0x04,       // jz +4
  0xB3, 0x01,       // mov bl, 1
  0xEB, 0x02,       // jmp +2
  0xB3, 0x02,       // mov bl, 2
  0x31, 0xF6,       // xor esi, esi
  0xC3,             // ret
};

// Regression (APFLG PF live, NZCV dead): intervening `cmp ecx, edx` must block duplicate `cmp eax, ebx` elimination.
// `cmp eax, ebx; cmp ecx, edx; cmp eax, ebx; setp r8b; xor ecx, ecx; ret`
const fextl::vector<uint8_t> kApflgDupCmpInterveningSetp = {
  0x39, 0xD8,             // cmp eax, ebx
  0x39, 0xD1,             // cmp ecx, edx
  0x39, 0xD8,             // cmp eax, ebx
  0x41, 0x0F, 0x9A, 0xC0, // setp r8b
  0x31, 0xC9,             // xor ecx, ecx
  0xC3,                   // ret
};

// Regression (APFLG PF live, NZCV dead): intervening `cmp ecx, edx` must block zero-test elimination after `add`.
// `add eax, ebx; cmp ecx, edx; cmp eax, 0; setp r8b; xor ecx, ecx; ret`
const fextl::vector<uint8_t> kApflgAddInterveningCmpZeroSetp = {
  0x01, 0xD8,             // add eax, ebx
  0x39, 0xD1,             // cmp ecx, edx
  0x83, 0xF8, 0x00,       // cmp eax, 0
  0x41, 0x0F, 0x9A, 0xC0, // setp r8b
  0x31, 0xC9,             // xor ecx, ecx
  0xC3,                   // ret
};

// Exact `ret` form without trailing `xor`: `add eax, ebx; cmp ecx, edx; cmp eax, 0; setp r8b; ret`
const fextl::vector<uint8_t> kApflgAddInterveningCmpZeroSetpRet = {
  0x01, 0xD8,             // add eax, ebx
  0x39, 0xD1,             // cmp ecx, edx
  0x83, 0xF8, 0x00,       // cmp eax, 0
  0x41, 0x0F, 0x9A, 0xC0, // setp r8b
  0xC3,                   // ret
};

// Regression (APFLG PF live, NZCV dead): intervening `cmp ecx, edx` must block `test eax, eax` elimination after `and`.
// `and eax, ebx; cmp ecx, edx; test eax, eax; setp r8b; xor ecx, ecx; ret`
const fextl::vector<uint8_t> kApflgAndInterveningTestSetp = {
  0x21, 0xD8,             // and eax, ebx
  0x39, 0xD1,             // cmp ecx, edx
  0x85, 0xC0,             // test eax, eax
  0x41, 0x0F, 0x9A, 0xC0, // setp r8b
  0x31, 0xC9,             // xor ecx, ecx
  0xC3,                   // ret
};

// Exact `ret` form without trailing `xor`: `and eax, ebx; cmp ecx, edx; test eax, eax; setp r8b; ret`
const fextl::vector<uint8_t> kApflgAndInterveningTestSetpRet = {
  0x21, 0xD8,             // and eax, ebx
  0x39, 0xD1,             // cmp ecx, edx
  0x85, 0xC0,             // test eax, eax
  0x41, 0x0F, 0x9A, 0xC0, // setp r8b
  0xC3,                   // ret
};

// Regression (APFLG AF live, CF/OF dead): arithmetic op (`add`) computes half-carry AF, whereas `cmp eax, 0` clears AF.
// `rol edx, 1` overwrites CF+OF while preserving SF/ZF/PF/AF, so `lahf` leaves AF live with CF/OF dead at `cmp eax, 0`.
// `add eax, ebx; cmp eax, 0; rol edx, 1; lahf; xor ecx, ecx; ret`
const fextl::vector<uint8_t> kApflgAddCmpZeroLiveAf = {
  0x01, 0xD8,       // add eax, ebx
  0x83, 0xF8, 0x00, // cmp eax, 0
  0xD1, 0xC2,       // rol edx, 1
  0x9F,             // lahf
  0x31, 0xC9,       // xor ecx, ecx
  0xC3,             // ret
};

// Regression (non-FlagM multi-use LoadNZCV in `adcx`): `inc`/`dec` must stay flag-setting when `adcx` reuses LoadNZCV.
// `and esi, 7; inc r10; adcx rdx, rax; lahf; ret` (AT&T: `and $7, %esi; inc %r10; adcx %rax, %rdx; lahf; ret`)
const fextl::vector<uint8_t> kNoFlagmAndIncAdcxLahf = {
  0x83, 0xE6, 0x07,                   // and esi, 7
  0x49, 0xFF, 0xC2,                   // inc r10
  0x66, 0x48, 0x0F, 0x38, 0xF6, 0xD0, // adcx rdx, rax
  0x9F,                               // lahf
  0xC3,                               // ret
};

// `and esi, 7; dec r10; adcx rdx, rax; lahf; ret`
const fextl::vector<uint8_t> kNoFlagmAndDecAdcxLahf = {
  0x83, 0xE6, 0x07,                   // and esi, 7
  0x49, 0xFF, 0xCA,                   // dec r10
  0x66, 0x48, 0x0F, 0x38, 0xF6, 0xD0, // adcx rdx, rax
  0x9F,                               // lahf
  0xC3,                               // ret
};

// Addressing: scaled-index `lea rax, [rcx*8]` (inline shift constant)
const fextl::vector<uint8_t> kLeaScaledIndex = {
  0x48, 0x8D, 0x04, 0xCD, 0x00, 0x00, 0x00, 0x00, // lea rax, [rcx*8 + 0]
  0xC3,
};

// Addressing: commuted `lea rax, [rcx*1 + 0x10]` (SIB scale=1, no base, disp32)
const fextl::vector<uint8_t> kLeaIndexDispNoBase = {
  0x48, 0x8D, 0x04, 0x0D, 0x10, 0x00, 0x00, 0x00, // lea rax, [rcx*1 + 0x10]
  0xC3,
};

// Addressing: commuted segment offset `mov rax, gs:[0x30]`
const fextl::vector<uint8_t> kMovGsDisp30 = {
  0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00, // mov rax, gs:[0x30]
  0xC3,
};

// Addressing: 32-bit addr-override `67 lea rax, [ebx + ecx*4 + 0x10]`
const fextl::vector<uint8_t> kLeaAddr32Override = {
  0x67, 0x48, 0x8D, 0x44, 0x8B, 0x10, // lea rax, [ebx + ecx*4 + 0x10]
  0xC3,
};

// Addressing: GPR TSO Tier 4 exact-offset fallback anchor `[rbx + 0x1480..0x1490]`
const fextl::vector<uint8_t> kGprTsoMidPageAnchor = {
  0x48, 0x8B, 0x83, 0x80, 0x14, 0x00, 0x00, // mov rax, [rbx + 0x1480]
  0x48, 0x8B, 0x8B, 0x88, 0x14, 0x00, 0x00, // mov rcx, [rbx + 0x1488]
  0x48, 0x8B, 0x93, 0x90, 0x14, 0x00, 0x00, // mov rdx, [rbx + 0x1490]
  0xC3,
};

// Addressing: Folded `[index*8 + disp32]` (> 16 MiB) non-TSO 64-bit load (disasm only unless mapped)
#ifdef VIXL_DISASSEMBLER
const fextl::vector<uint8_t> kLoadScaledIndexDisp = {
  0x48, 0x8B, 0x04, 0xCD, 0x00, 0x00, 0x00, 0x02, // mov rax, [rcx*8 + 0x2000000]
  0xC3,
};
#endif

// Addressing: AVX2 256-bit `vmovdqu` next-page anchor (`[rbx + 0x1E00]`, `[rbx + 0x1E20]` -> store to `[rdi]`)
const fextl::vector<uint8_t> kAvx2NextPageAnchor = {
  0xC5, 0xFE, 0x6F, 0x83, 0x00, 0x1E, 0x00, 0x00, // vmovdqu ymm0, [rbx + 0x1E00]
  0xC5, 0xFE, 0x6F, 0x8B, 0x20, 0x1E, 0x00, 0x00, // vmovdqu ymm1, [rbx + 0x1E20]
  0xC5, 0xFE, 0x7F, 0x07,                         // vmovdqu [rdi], ymm0
  0xC5, 0xFE, 0x7F, 0x4F, 0x20,                   // vmovdqu [rdi + 0x20], ymm1
  0xC3,
};

// Addressing: AVX2 256-bit `vmovdqu` mid-page exact-offset fallback anchor (`[rbx + 0x1500]`, `[rbx + 0x1520]`)
const fextl::vector<uint8_t> kAvx2MidPageAnchor = {
  0xC5, 0xFE, 0x6F, 0x83, 0x00, 0x15, 0x00, 0x00, // vmovdqu ymm0, [rbx + 0x1500]
  0xC5, 0xFE, 0x6F, 0x8B, 0x20, 0x15, 0x00, 0x00, // vmovdqu ymm1, [rbx + 0x1520]
  0xC5, 0xFE, 0x7F, 0x07,                         // vmovdqu [rdi], ymm0
  0xC5, 0xFE, 0x7F, 0x4F, 0x20,                   // vmovdqu [rdi + 0x20], ymm1
  0xC3,
};

// Build 3 RIP-relative loads (`mov rax/rcx/rdx, [rip + disp32]`) targeting offsets
// BaseTargetOff + {0, 8, 16} relative to CodeRIP.
fextl::vector<uint8_t> MakeRipLoads3(int32_t BaseTargetOff) {
  fextl::vector<uint8_t> Code;
  auto EmitMov = [&](uint8_t ModRm, int32_t TargetOff) {
    const int32_t NextIpOff = static_cast<int32_t>(Code.size()) + 7;
    const int32_t Disp = TargetOff - NextIpOff;
    Code.push_back(0x48);
    Code.push_back(0x8B);
    Code.push_back(ModRm);
    Code.push_back(static_cast<uint8_t>(Disp & 0xFF));
    Code.push_back(static_cast<uint8_t>((Disp >> 8) & 0xFF));
    Code.push_back(static_cast<uint8_t>((Disp >> 16) & 0xFF));
    Code.push_back(static_cast<uint8_t>((Disp >> 24) & 0xFF));
  };
  EmitMov(0x05, BaseTargetOff + 0);  // rax
  EmitMov(0x0D, BaseTargetOff + 8);  // rcx
  EmitMov(0x15, BaseTargetOff + 16); // rdx
  Code.push_back(0xC3);
  return Code;
}

// Build 2 RIP-relative LEAs (`lea rax/rcx, [rip + disp32]`) targeting BaseTargetOff + {0, 0x40}.
fextl::vector<uint8_t> MakeRipLeas2(int32_t BaseTargetOff) {
  fextl::vector<uint8_t> Code;
  auto EmitLea = [&](uint8_t ModRm, int32_t TargetOff) {
    const int32_t NextIpOff = static_cast<int32_t>(Code.size()) + 7;
    const int32_t Disp = TargetOff - NextIpOff;
    Code.push_back(0x48);
    Code.push_back(0x8D);
    Code.push_back(ModRm);
    Code.push_back(static_cast<uint8_t>(Disp & 0xFF));
    Code.push_back(static_cast<uint8_t>((Disp >> 8) & 0xFF));
    Code.push_back(static_cast<uint8_t>((Disp >> 16) & 0xFF));
    Code.push_back(static_cast<uint8_t>((Disp >> 24) & 0xFF));
  };
  EmitLea(0x05, BaseTargetOff + 0);    // rax
  EmitLea(0x0D, BaseTargetOff + 0x40); // rcx
  Code.push_back(0xC3);
  return Code;
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

void CheckSnapshotsEqual(const GuestSnapshot& A, const GuestSnapshot& B, uint64_t FlagMask, bool CheckOutMem = false, uint32_t SkipGprMask = 0) {
  for (size_t i = 0; i < 16; ++i) {
    if (i == FEXCore::X86State::REG_RSP || i == FEXCore::X86State::REG_R15 || ((SkipGprMask >> i) & 1U)) {
      continue;
    }
    INFO("GPR " << i);
    CHECK(A.GPRs[i] == B.GPRs[i]);
  }
  INFO("EFLAGS");
  CHECK((A.EFlags & FlagMask) == (B.EFlags & FlagMask));
  if (CheckOutMem) {
    for (size_t i = 0; i < A.OutMem.size(); ++i) {
      INFO("OutMem[" << i << "]");
      CHECK(A.OutMem[i] == B.OutMem[i]);
    }
  }
}
#endif
} // namespace

#ifdef VIXL_DISASSEMBLER
TEST_CASE("FlagsAddressingOpt - RFCE R1-R4 disassembly checks across FlagM/NoFlagM/APFLG") {
  RequireDisassembly();

  for (const auto& Cfg : kFlagDisasmConfigs) {
    INFO("Config=" << Cfg.Name);
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    // R1: `dec rcx; jnz loop; xor eax, eax; ret` -> zero CF save/restore inside loop!
    {
      const auto Lines = Env.CompileBytes(kDecLoopDeadCf);
      CHECK(CountContaining(Lines, "rmif") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "msr") == 0);
      CHECK(CountContaining(Lines, "bfi") == 0);
      CHECK(CountContaining(Lines, "cset") == 0);
    }

    // R2a: Non-FlagM straight-line partial-bit kill (`dec rax; sete bl; xor ecx, ecx; ret`)
    {
      const auto Lines = Env.CompileBytes(kDecSeteDeadCf);
      CHECK(CountContaining(Lines, "rmif") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "msr") == 0);
      CHECK(CountContaining(Lines, "bfi") == 0);
    }

    // R2b: Carry chain `add; inc; adc` -> `inc` downgraded to `add`, zero `rmif`/`mrs`/`msr`/`bfi`!
    {
      const auto Lines = Env.CompileBytes(kAddIncAdcDeadNzv);
      CHECK(CountContaining(Lines, "rmif") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "msr") == 0);
      CHECK(CountContaining(Lines, "bfi") == 0);
      CHECK(CountContaining(Lines, "cset") == 0);
    }

    // R2b: Borrow chain `sub; dec; sbb` -> `dec` downgraded to `sub`, zero `rmif`/`mrs`/`msr`/`bfi`!
    {
      const auto Lines = Env.CompileBytes(kSubDecSbbDeadNzv);
      CHECK(CountContaining(Lines, "rmif") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "msr") == 0);
      CHECK(CountContaining(Lines, "bfi") == 0);
      CHECK(CountContaining(Lines, "cset") == 0);
    }

    // R3: `add; cmc; setc` & `sub; cmc; cmovc` -> CarryInvert folded into NZCVSelect!
    {
      const auto Lines = Env.CompileBytes(kAddCmcSetcDeadCf);
      CHECK(CountContaining(Lines, "cfinv") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "msr") == 0);
    }
    {
      const auto Lines = Env.CompileBytes(kSubCmcCmovcDeadCf);
      CHECK(CountContaining(Lines, "cfinv") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "msr") == 0);
    }

    // R3: `add; cmc; cmc; adc` -> back-to-back `cmc` cancels on BOTH FlagM and NoFlagM!
    {
      const auto Lines = Env.CompileBytes(kDoubleCmcCancel);
      if (Cfg.SupportsFlagM) {
        CHECK(CountContaining(Lines, "cfinv") <= 1);
      } else {
        CHECK(CountContaining(Lines, "mrs") == 0);
        CHECK(CountContaining(Lines, "msr") == 0);
      }
    }

    // R3: `SinkCarryInvert` across non-SRA `r12` (`OP_STORECONTEXT`) AND shared cold multi-pred exit!
    if (Cfg.SupportsFlagM) {
      const auto Lines = Env.CompileBytes(kSinkCfinvNonSraLoop);
      const auto BneIdx = FindFirstContaining(Lines, "b.ne ");
      const auto CfinvIdx = FindFirstContaining(Lines, "cfinv");
      REQUIRE(BneIdx.has_value());
      REQUIRE(CfinvIdx.has_value());
      CHECK(*CfinvIdx > *BneIdx);

      const auto MultiLines = Env.CompileBytes(kSinkCfinvMultiPredExit);
      const auto MultiBneIdx = FindFirstContaining(MultiLines, "b.ne ");
      const auto MultiCfinvIdx = FindFirstContaining(MultiLines, "cfinv");
      REQUIRE(MultiBneIdx.has_value());
      REQUIRE(MultiCfinvIdx.has_value());
      CHECK(*MultiCfinvIdx > *MultiBneIdx);
      CHECK(CountContaining(MultiLines, "cfinv") == 1);
    }

    // R4: Redundant `test` after `sub` / `and` eliminated!
    {
      const auto Lines = Env.CompileBytes(kSubTestCmove);
      CHECK(CountContaining(Lines, "tst ") == 0);
      CHECK(CountContaining(Lines, "cmp ") == 0);
      CHECK(CountContaining(Lines, "subs ") == 1);
    }
    {
      const auto Lines = Env.CompileBytes(kAndTestSete);
      CHECK(CountContaining(Lines, "tst ") == 0);
      CHECK(CountContaining(Lines, "cmp ") == 0);
      CHECK(CountContaining(Lines, "ands ") == 1);
    }

    // R4 negative: `sub; test; cmovg` MUST NOT eliminate `test` (`cmp x, #0`, because OF differs!)
    {
      const auto Lines = Env.CompileBytes(kSubTestCmovgMustKeepTest);
      CHECK(CountContaining(Lines, "cmp ") >= 1);
      CHECK(CountContaining(Lines, "subs ") == 0);
    }

    // R4: Duplicate `cmp rax, rbx` in same block -> only ONE `cmp`!
    {
      const auto Lines = Env.CompileBytes(kDuplicateCmp);
      CHECK(CountContaining(Lines, "cmp ") == 1);
    }

    // Regression: APFLG PF/AF liveness in same-block compare/zero-test elimination.
    if (Cfg.SupportsAPFLG) {
      // `cmp eax, ebx; cmp ecx, edx; cmp eax, ebx; setp r8b; xor ecx, ecx; ret`:
      // second `cmp eax, ebx` MUST NOT be eliminated; `setp` must observe `cmp w4, w6` (eax, ebx), NOT `cmp w7, w5` (ecx, edx)!
      {
        const auto Lines = Env.CompileBytes(kApflgDupCmpInterveningSetp);
        CHECK(CountContaining(Lines, "cmp w4, w6") == 1);
        CHECK(CountContaining(Lines, "cmp w7, w5") == 0);
      }

      // `add eax, ebx; cmp ecx, edx; cmp eax, 0; setp r8b; xor ecx, ecx; ret`:
      // `cmp eax, 0` MUST NOT be eliminated across intervening `cmp ecx, edx`!
      {
        const auto Lines = Env.CompileBytes(kApflgAddInterveningCmpZeroSetp);
        CHECK(CountContaining(Lines, "cmp w4, #0x0") == 1);
        CHECK(CountContaining(Lines, "cmp w7, w5") == 0);
      }

      // `and eax, ebx; cmp ecx, edx; test eax, eax; setp r8b; xor ecx, ecx; ret`:
      // `test eax, eax` (`cmp w4, #0x0`) MUST NOT be eliminated across intervening `cmp ecx, edx`!
      {
        const auto Lines = Env.CompileBytes(kApflgAndInterveningTestSetp);
        CHECK(CountContaining(Lines, "cmp w4, #0x0") == 1);
        CHECK(CountContaining(Lines, "cmp w7, w5") == 0);
      }

      // `add eax, ebx; cmp eax, 0; rol edx, 1; lahf; xor ecx, ecx; ret`:
      // `cmp eax, 0` MUST NOT be eliminated when AF is live (add sets half-carry AF, cmp #0 clears AF)!
      {
        const auto Lines = Env.CompileBytes(kApflgAddCmpZeroLiveAf);
        CHECK(CountContaining(Lines, "cmp w4, #0x0") == 1);
      }
    }

    // Regression: non-FlagM `inc`/`dec` before `adcx` where `adcx` reuses `LoadNZCV` for post-adcs restore.
    if (!Cfg.SupportsFlagM) {
      {
        const auto Lines = Env.CompileBytes(kNoFlagmAndIncAdcxLahf);
        CHECK(CountContaining(Lines, "adds ") >= 1);
      }
      {
        const auto Lines = Env.CompileBytes(kNoFlagmAndDecAdcxLahf);
        CHECK(CountContaining(Lines, "subs ") >= 1);
      }
    }
  }
}

TEST_CASE("FlagsAddressingOpt - Addressing.cpp disassembly checks (LEA, TSO anchors, RIP, AVX2 pairs)") {
  RequireDisassembly();

  // 1. Non-TSO LEA & folded `[index*scale + disp]`
  {
    FeatureConfig Cfg {true, true, false, true, false, false, "NonTSO"};
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    // `lea rax, [rcx*8]` -> immediate shift `lsl x..., x..., #3` (no `lslv` / separate `mov #3`)
    {
      const auto Lines = Env.CompileBytes(kLeaScaledIndex);
      CHECK(CountContaining(Lines, "lsl ") >= 1);
      CHECK(CountContaining(Lines, "#3") >= 1);
      CHECK(CountContaining(Lines, "lslv") == 0);
    }

    // `lea rax, [rcx*1 + 0x10]` -> single immediate `add x..., x..., #0x10` (no `movz` of 0x10)
    {
      const auto Lines = Env.CompileBytes(kLeaIndexDispNoBase);
      CHECK(CountContaining(Lines, "add ") >= 1);
      CHECK(CountContaining(Lines, "#0x10") >= 1);
      CHECK(CountContaining(Lines, "mov w") == 0);
    }

    // `67 lea rax, [ebx + ecx*4 + 0x10]` -> 32-bit add without trailing `uxtw` / `ubfx`
    {
      const auto Lines = Env.CompileBytes(kLeaAddr32Override);
      CHECK(CountContaining(Lines, "uxtw") == 0);
      CHECK(CountContaining(Lines, "ubfx") == 0);
      CHECK(CountContaining(Lines, "#0x10") >= 1);
    }

    // `mov rax, [rcx*8 + 0x2000000]` -> folded scaled register offset `sxtx #3]` (no standalone `lsl #3`)
    {
      const auto Lines = Env.CompileBytes(kLoadScaledIndexDisp);
      CHECK(CountContaining(Lines, "sxtx #3]") >= 1);
      CHECK(CountContaining(Lines, "lsl #3") == 0);
    }

    // RIP-relative LEA range reuse: two nearby LEAs share 1 48-bit address materialization
    {
      const auto Lines = Env.CompileBytes(MakeRipLeas2(0x50110));
      CHECK(CountContaining(Lines, "movk ") <= 2);
    }
  }

  // 2. TSO with LRCPC2 (`SupportsTSOImm9=true`): GPR Tier 4 anchor + RIP TSO target anchor
  {
    FeatureConfig Cfg {true, true, false, true, false, true, "TSO+LRCPC2"};
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    // GPR TSO mid-page `[rbx + 0x1480..0x1490]`: 1 anchor + `ldapur` `#8`, `#16`
    {
      const auto Lines = Env.CompileBytes(kGprTsoMidPageAnchor);
      CHECK(CountContaining(Lines, "ldapur") == 3);
      CHECK(CountContaining(Lines, "#8]") >= 1);
      CHECK(CountContaining(Lines, "#16]") >= 1);
      // Only one anchor materialization for 0x1480 (never 3 separate #0x1480/#0x1488/#0x1490).
      CHECK(CountContaining(Lines, "#0x1488") == 0);
      CHECK(CountContaining(Lines, "#0x1490") == 0);
    }

    // RIP-relative TSO mid-page `[rip + 0x50480..0x50490]`: 1 48-bit materialization (`<= 2 movk`) + `ldapur` `#8`, `#16`
    {
      const auto Lines = Env.CompileBytes(MakeRipLoads3(0x50480));
      CHECK(CountContaining(Lines, "movk ") <= 2);
      CHECK(CountContaining(Lines, "ldapur") == 3);
      CHECK(CountContaining(Lines, "#8]") >= 1);
      CHECK(CountContaining(Lines, "#16]") >= 1);
    }
  }

  // 3. TSO without LRCPC2 (`SupportsTSOImm9=false`): commuted `gs:[0x30]` immediate add
  {
    FeatureConfig Cfg {true, true, false, false, false, true, "TSO-NoLRCPC2"};
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    const auto Lines = Env.CompileBytes(kMovGsDisp30);
    CHECK(CountContaining(Lines, "#0x30") >= 1);
    CHECK(CountContaining(Lines, "ldar ") >= 1);
  }

  // 4. AVX2 `SelectPairAddressMode`: next-page anchor & mid-page exact-offset fallback anchor
  {
    FeatureConfig Cfg {true, true, false, true, true, false, "AVX2-NonTSO"};
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    // Next-page `[rbx + 0x1E00]`, `[rbx + 0x1E20]`: 1 anchor `#0x2, lsl #12` + negative ldp `#-512` / `#-480`
    {
      const auto Lines = Env.CompileBytes(kAvx2NextPageAnchor);
      CHECK(CountContaining(Lines, "ldp q") == 2);
      CHECK(CountContaining(Lines, "#-512]") == 1);
      CHECK(CountContaining(Lines, "#-480]") == 1);
    }

    // Mid-page `[rbx + 0x1500]`, `[rbx + 0x1520]`: 1 anchor + `ldp` `#32`
    {
      const auto Lines = Env.CompileBytes(kAvx2MidPageAnchor);
      CHECK(CountContaining(Lines, "ldp q") == 2);
      CHECK(CountContaining(Lines, "#32]") >= 1);
      CHECK(CountContaining(Lines, "#0x1520") == 0);
    }
  }
}
#endif

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("FlagsAddressingOpt - RFCE R1-R4 O0 vs Opt differential execution verification") {
  const auto ExecConfigs = GetExecutableFlagConfigs();
  REQUIRE_FALSE(ExecConfigs.empty());

  struct SnippetCase {
    const char* Name;
    const fextl::vector<uint8_t>* Code;
    uint64_t FlagMask = FLAG_NO_AF;
    bool PointRsiToData = false;
    bool SmallLoopCount = false;
    bool SmallRdxCount = false;
    bool SmallR12Loop = false;
    bool SmallEaxLoop = false;
    bool CmpxchgSetup = false;
  };

  const std::array<SnippetCase, 18> Cases {{
    {"DecLoopDeadCf", &kDecLoopDeadCf, FLAG_NO_AF, false, true, false, false, false, false},
    {"DecLoopLiveCfSet", &kDecLoopLiveCfSet, FLAG_ALL6, false, true, false, false, false, false},
    {"DecLoopLiveCfClear", &kDecLoopLiveCfClear, FLAG_ALL6, false, true, false, false, false, false},
    {"VarShiftLoopDeadFlags", &kVarShiftLoopDeadFlags, FLAG_NO_AF, false, false, true, false, false, false},
    {"VarRotateLoopDeadFlags", &kVarRotateLoopDeadFlags, FLAG_NO_AF, false, false, true, false, false, false},
    {"Cmpxchg8bLoopDeadFlags", &kCmpxchg8bLoopDeadFlags, FLAG_NO_AF, true, false, false, false, false, true},
    {"DecSeteDeadCf", &kDecSeteDeadCf, FLAG_NO_AF, false, false, false, false, false, false},
    {"AddIncAdcDeadNzv", &kAddIncAdcDeadNzv, FLAG_NO_AF, false, false, false, false, false, false},
    {"SubDecSbbDeadNzv", &kSubDecSbbDeadNzv, FLAG_NO_AF, false, false, false, false, false, false},
    {"AddIncSeteAdcLiveZf", &kAddIncSeteAdcLiveZf, FLAG_NO_AF, false, false, false, false, false, false},
    {"DoubleCmcCancel", &kDoubleCmcCancel, FLAG_NO_AF, false, false, false, false, false, false},
    {"AddCmcSetcDeadCf", &kAddCmcSetcDeadCf, FLAG_NO_AF, false, false, false, false, false, false},
    {"SubCmcCmovcDeadCf", &kSubCmcCmovcDeadCf, FLAG_NO_AF, false, false, false, false, false, false},
    {"SinkCfinvNonSraLoop", &kSinkCfinvNonSraLoop, FLAG_ALL6, false, false, false, true, false, false},
    {"SinkCfinvMultiPredExit", &kSinkCfinvMultiPredExit, FLAG_ALL6, false, false, false, false, true, false},
    {"SubTestCmove", &kSubTestCmove, FLAG_NO_AF, false, false, false, false, false, false},
    {"AndTestSete", &kAndTestSete, FLAG_NO_AF, false, false, false, false, false, false},
    {"SubTestCmovgMustKeepTest", &kSubTestCmovgMustKeepTest, FLAG_NO_AF, false, false, false, false, false, false},
  }};

  const std::array<SnippetCase, 11> ExtraCases {{
    {"DuplicateCmp", &kDuplicateCmp, FLAG_NO_AF, false, false, false, false, false, false},
    {"ShrNarrowCmp", &kShrNarrowCmp, FLAG_NO_AF, false, false, false, false, false, false},
    {"ShlAndAddZeroBranch", &kShlAndAddZeroBranch, FLAG_NO_AF, false, false, false, false, false, false},
    {"ApflgDupCmpInterveningSetp", &kApflgDupCmpInterveningSetp, FLAG_NO_AF, false, false, false, false, false, false},
    {"ApflgAddInterveningCmpZeroSetp", &kApflgAddInterveningCmpZeroSetp, FLAG_NO_AF, false, false, false, false, false, false},
    {"ApflgAddInterveningCmpZeroSetpRet", &kApflgAddInterveningCmpZeroSetpRet, FLAG_ALL6, false, false, false, false, false, false},
    {"ApflgAndInterveningTestSetp", &kApflgAndInterveningTestSetp, FLAG_NO_AF, false, false, false, false, false, false},
    {"ApflgAndInterveningTestSetpRet", &kApflgAndInterveningTestSetpRet, FLAG_NO_AF, false, false, false, false, false, false},
    {"ApflgAddCmpZeroLiveAf", &kApflgAddCmpZeroLiveAf, FLAG_NO_AF, false, false, false, false, false, false},
    {"NoFlagmAndIncAdcxLahf", &kNoFlagmAndIncAdcxLahf, FLAG_ALL6, false, false, false, false, false, false},
    {"NoFlagmAndDecAdcxLahf", &kNoFlagmAndDecAdcxLahf, FLAG_ALL6, false, false, false, false, false, false},
  }};

  const std::array<uint64_t, 11> EdgeVals {{
    0ULL,
    1ULL,
    2ULL,
    5ULL,
    0x0FULL,
    0x7FFF'FFFFULL,
    0x8000'0000ULL,
    0xFFFF'FFFFULL,
    0x7FFF'FFFF'FFFF'FFFFULL,
    0x8000'0000'0000'0000ULL,
    0xFFFF'FFFF'FFFF'FFFFULL,
  }};

  uint64_t Rng = 0xCAFE'BABE'8800'1234ULL;
  fextl::vector<GuestInputs> Inputs(64);
  for (size_t idx = 0; idx < Inputs.size(); ++idx) {
    auto& In = Inputs[idx];
    for (size_t r = 0; r < 16; ++r) {
      In.GPRs[r] = SplitMix64(Rng);
    }
    if (idx < 20) {
      // Deterministic edge-case pairs (including INT64_MIN - 1 signed overflow and 0x0F + 1 half-carry AF!)
      In.GPRs[FEXCore::X86State::REG_RAX] = EdgeVals[idx % EdgeVals.size()];
      In.GPRs[FEXCore::X86State::REG_RBX] = EdgeVals[(idx * 3 + 1) % EdgeVals.size()];
      In.GPRs[FEXCore::X86State::REG_RDX] = EdgeVals[(idx + 7) % EdgeVals.size()];
      In.GPRs[FEXCore::X86State::REG_RCX] = EdgeVals[(idx * 5) % EdgeVals.size()];
      In.GPRs[FEXCore::X86State::REG_RSI] = EdgeVals[(idx + 4) % EdgeVals.size()];
      In.GPRs[FEXCore::X86State::REG_R10] = EdgeVals[(idx + 2) % EdgeVals.size()];
    }
    In.InitialMem0 = SplitMix64(Rng);
  }

  auto PrepareInput = [](const SnippetCase& SC, GuestInputs In, size_t k) {
    if (SC.SmallLoopCount) {
      In.GPRs[FEXCore::X86State::REG_RCX] = (k % 8) + 1;
    }
    if (SC.SmallRdxCount) {
      In.GPRs[FEXCore::X86State::REG_RDX] = (k % 6) + 1;
      // Cover shift counts 0, 1, 7, 31, 63, 64 (masked to 0!)
      static constexpr uint64_t kShiftCounts[] = {0, 1, 7, 31, 63, 64, 65, 128};
      In.GPRs[FEXCore::X86State::REG_RCX] = kShiftCounts[k % 8];
    }
    if (SC.SmallR12Loop) {
      // Counts up to 0 (wraparound from -1..-8) so `add r12, 1; jne` terminates cleanly with CF=1!
      In.GPRs[FEXCore::X86State::REG_R12] = 0ULL - ((k % 7) + 1);
    }
    if (SC.SmallEaxLoop) {
      // Half hit early signed overflow (`jo`), half loop cleanly down to 0
      if ((k & 1) == 0) {
        In.GPRs[FEXCore::X86State::REG_RAX] = 0x7FFF'FFFFU - static_cast<uint32_t>(k % 4);
        In.GPRs[FEXCore::X86State::REG_RDX] = 0;
      } else {
        In.GPRs[FEXCore::X86State::REG_RAX] = 0U - static_cast<uint32_t>((k % 5) + 1);
        In.GPRs[FEXCore::X86State::REG_RDX] = 0;
      }
    }
    if (SC.CmpxchgSetup) {
      // Every other case starts mismatched (takes 1 retry iteration via `jnz`), then matches on iter 2
      if ((k & 1) == 0) {
        In.GPRs[FEXCore::X86State::REG_RAX] = static_cast<uint32_t>(In.InitialMem0);
        In.GPRs[FEXCore::X86State::REG_RDX] = static_cast<uint32_t>(In.InitialMem0 >> 32);
      } else {
        In.GPRs[FEXCore::X86State::REG_RAX] = static_cast<uint32_t>(In.InitialMem0 ^ 1ULL);
        In.GPRs[FEXCore::X86State::REG_RDX] = static_cast<uint32_t>(In.InitialMem0 >> 32);
      }
    }
    return In;
  };

  auto RunBatch = [&](const FeatureConfig& Cfg, const SnippetCase* List, size_t Count) {
    fextl::vector<fextl::vector<GuestSnapshot>> O0Out(Count);
    {
      JITEnv BaseEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/true);
      for (size_t s = 0; s < Count; ++s) {
        BaseEnv.LoadCode(*List[s].Code);
        O0Out[s].reserve(Inputs.size());
        for (size_t k = 0; k < Inputs.size(); ++k) {
          O0Out[s].push_back(BaseEnv.RunLoaded(PrepareInput(List[s], Inputs[k], k), false, List[s].PointRsiToData));
        }
      }
    }
    {
      JITEnv OptEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/false);
      for (size_t s = 0; s < Count; ++s) {
        INFO("Config=" << Cfg.Name << " Snippet=" << List[s].Name);
        OptEnv.LoadCode(*List[s].Code);
        for (size_t k = 0; k < Inputs.size(); ++k) {
          INFO("Case=" << k);
          const auto OptSnap = OptEnv.RunLoaded(PrepareInput(List[s], Inputs[k], k), false, List[s].PointRsiToData);
          const uint32_t SkipMask = List[s].PointRsiToData ? (1U << FEXCore::X86State::REG_RSI) : 0U;
          CheckSnapshotsEqual(O0Out[s][k], OptSnap, List[s].FlagMask, false, SkipMask);
        }
      }
    }
  };

  for (const auto& Cfg : ExecConfigs) {
    RunBatch(Cfg, Cases.data(), Cases.size());
    RunBatch(Cfg, ExtraCases.data(), ExtraCases.size());
  }
}

TEST_CASE("FlagsAddressingOpt - Addressing.cpp O0 vs Opt differential execution verification") {
  [[maybe_unused]] const auto RealHost = FetchRealHostFeatures();
  const bool CanRunLRCPC2 =
#ifdef VIXL_SIMULATOR
    true;
#else
    RealHost.SupportsTSOImm9 != 0;
#endif
  // 256-bit AdvSIMD AVX2 lowering runs on all AArch64 hosts when SupportsSVE256=false.
  const bool CanRunAVX = true;

  uint64_t Rng = 0x1337'ABCD'8800'9999ULL;
  fextl::vector<GuestInputs> Inputs(24);
  for (size_t idx = 0; idx < Inputs.size(); ++idx) {
    for (size_t r = 0; r < 16; ++r) {
      Inputs[idx].GPRs[r] = SplitMix64(Rng);
    }
    if (idx == 0) {
      // 32-bit address override wraparound edge case: (0xFFFF'FFF0 + 0x10*4 + 0x10) mod 2^32 == 0x40
      Inputs[idx].GPRs[FEXCore::X86State::REG_RBX] = 0xDEAD'BEEF'FFFF'FFF0ULL;
      Inputs[idx].GPRs[FEXCore::X86State::REG_RCX] = 0xCAFE'BABE'0000'0010ULL;
    } else if (idx == 1) {
      // Exact 32-bit zero wraparound
      Inputs[idx].GPRs[FEXCore::X86State::REG_RBX] = 0xAAAA'BBBB'FFFF'FFF0ULL;
      Inputs[idx].GPRs[FEXCore::X86State::REG_RCX] = 0x1111'2222'0000'0000ULL;
    }
  }

  auto RunAddrCheck = [&](const FeatureConfig& Cfg, const char* Name, const fextl::vector<uint8_t>& Code, bool PointRbx, bool PointRdi,
                          bool SetGs, bool CheckOutMem) {
    INFO("Config=" << Cfg.Name << " AddrCase=" << Name);
    uint32_t SkipMask = 0;
    if (PointRbx) {
      SkipMask |= 1U << FEXCore::X86State::REG_RBX;
    }
    if (PointRdi) {
      SkipMask |= 1U << FEXCore::X86State::REG_RDI;
    }

    fextl::vector<GuestSnapshot> BaseSnaps;
    BaseSnaps.reserve(Inputs.size());
    {
      JITEnv BaseEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/true);
      BaseEnv.LoadCode(Code);
      for (size_t k = 0; k < Inputs.size(); ++k) {
        BaseSnaps.push_back(BaseEnv.RunLoaded(Inputs[k], PointRbx, false, PointRdi, SetGs));
      }
    }
    {
      JITEnv OptEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/false);
      OptEnv.LoadCode(Code);
      for (size_t k = 0; k < Inputs.size(); ++k) {
        INFO("Case=" << k);
        const auto OptSnap = OptEnv.RunLoaded(Inputs[k], PointRbx, false, PointRdi, SetGs);
        CheckSnapshotsEqual(BaseSnaps[k], OptSnap, FLAG_ALL6, CheckOutMem, SkipMask);
      }
    }
  };

  // 1. Non-TSO LEA cases (scaled index, commuted index+disp, 32-bit addr-override wraparound)
  {
    FeatureConfig Cfg {true, true, false, CanRunLRCPC2, false, false, "NonTSO"};
    RunAddrCheck(Cfg, "LeaScaledIndex", kLeaScaledIndex, false, false, false, false);
    RunAddrCheck(Cfg, "LeaIndexDispNoBase", kLeaIndexDispNoBase, false, false, false, false);
    RunAddrCheck(Cfg, "LeaAddr32Override", kLeaAddr32Override, false, false, false, false);

    // RIP-relative LEA range reuse (only one JITEnv alive at a time; compare relative to each env's CodeRIP)
    {
      const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
      const int32_t RipTarget = static_cast<int32_t>(PageSize * 2 + 0x480);
      const auto Code = MakeRipLeas2(RipTarget);
      uint64_t BaseRaxOff = 0, BaseRcxOff = 0;
      {
        JITEnv BaseEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/true);
        BaseEnv.LoadCode(Code);
        const auto BaseSnap = BaseEnv.RunLoaded(Inputs[0]);
        BaseRaxOff = BaseSnap.GPRs[FEXCore::X86State::REG_RAX] - BaseEnv.CodeRIP();
        BaseRcxOff = BaseSnap.GPRs[FEXCore::X86State::REG_RCX] - BaseEnv.CodeRIP();
      }
      uint64_t OptRaxOff = 0, OptRcxOff = 0;
      {
        JITEnv OptEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/false);
        OptEnv.LoadCode(Code);
        const auto OptSnap = OptEnv.RunLoaded(Inputs[0]);
        OptRaxOff = OptSnap.GPRs[FEXCore::X86State::REG_RAX] - OptEnv.CodeRIP();
        OptRcxOff = OptSnap.GPRs[FEXCore::X86State::REG_RCX] - OptEnv.CodeRIP();
      }
      CHECK(BaseRaxOff == static_cast<uint64_t>(RipTarget));
      CHECK(OptRaxOff == static_cast<uint64_t>(RipTarget));
      CHECK(BaseRcxOff == static_cast<uint64_t>(RipTarget + 0x40));
      CHECK(OptRcxOff == static_cast<uint64_t>(RipTarget + 0x40));
    }
  }

  // 2. TSO + LRCPC2: GPR Tier 4 anchor + RIP TSO mid-page anchor
  if (CanRunLRCPC2) {
    FeatureConfig Cfg {true, true, false, true, false, true, "TSO+LRCPC2"};
    RunAddrCheck(Cfg, "GprTsoMidPageAnchor", kGprTsoMidPageAnchor, true, false, false, false);

    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const auto RipTsoCode = MakeRipLoads3(static_cast<int32_t>(PageSize * 2 + 0x480));
    RunAddrCheck(Cfg, "RipTsoMidPageAnchor", RipTsoCode, false, false, false, false);
  }

  // 3. TSO without LRCPC2: commuted `gs:[0x30]`
  {
    FeatureConfig Cfg {true, true, false, false, false, true, "TSO-NoLRCPC2"};
    RunAddrCheck(Cfg, "MovGsDisp30", kMovGsDisp30, false, false, true, false);
  }

  // 4. AVX2 `SelectPairAddressMode`: next-page + mid-page anchors
  if (CanRunAVX) {
    FeatureConfig Cfg {true, true, false, CanRunLRCPC2, true, false, "AVX2-NonTSO"};
    RunAddrCheck(Cfg, "Avx2NextPageAnchor", kAvx2NextPageAnchor, true, true, false, true);
    RunAddrCheck(Cfg, "Avx2MidPageAnchor", kAvx2MidPageAnchor, true, true, false, true);
  }
}
#endif

#ifdef VIXL_DISASSEMBLER
TEST_CASE("FlagsAddressingOpt - known CL and shared displaced SIB codegen") {
  RequireDisassembly();
  for (const auto& Cfg : kFlagDisasmConfigs) {
    INFO(Cfg.Name);
    JITEnv Env(Cfg, true);
    // mov cl, 9; shld rax, rbx, cl
    const auto Shift = Env.CompileBytes({0xB1, 9, 0x48, 0x0F, 0xA5, 0xD8, 0xC3});
    CHECK(CountContaining(Shift, "extr ") == 1);

    // lea r8, [rbx+rcx*4+8]; lea r9, [rbx+rcx*4-8]
    const auto Lea = Env.CompileBytes({0x4C, 0x8D, 0x44, 0x8B, 8, 0x4C, 0x8D, 0x4C, 0x8B, 0xF8, 0xC3});
    CHECK(CountContaining(Lea, "lsl #2") == 1);
  }
}
#endif

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("FlagsAddressingOpt - constant CL preserves shift flags and partial writes") {
  for (const auto& Cfg : GetExecutableFlagConfigs()) {
    INFO(Cfg.Name);
    JITEnv Env(Cfg, false);
    GuestInputs In {};
    In.GPRs[FEXCore::X86State::REG_RAX] = 0x8000'0001'C000'0003ULL;
    In.GPRs[FEXCore::X86State::REG_RBX] = 0xA55A'F00D'7654'3210ULL;
    In.GPRs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'CAFE'BABEULL;

    for (uint8_t Count : {0, 1, 9, 31, 32, 63, 64, 255}) {
      INFO("count=" << unsigned(Count));
      auto Dynamic = In;
      Dynamic.GPRs[FEXCore::X86State::REG_RCX] = (Dynamic.GPRs[FEXCore::X86State::REG_RCX] & ~0xFFULL) | Count;
      for (uint8_t ModRM : {0xE0, 0xE8, 0xF8, 0xC0, 0xC8}) {
        INFO("modrm=" << unsigned(ModRM));
        // cmp eax, eax; mov cl, count; shl/shr/sar/rol/ror eax, cl
        Env.LoadCode({0x39, 0xC0, 0xB1, Count, 0xD3, ModRM, 0xC3});
        const auto Shift = Env.RunLoaded(In);
        // Supply the same CL at entry instead, so the shift has a runtime count.
        Env.LoadCode({0x39, 0xC0, 0xD3, ModRM, 0xC3});
        const auto Reference = Env.RunLoaded(Dynamic);
        const bool Rotate = ModRM == 0xC0 || ModRM == 0xC8;
        const unsigned N = Count & 31;
        const uint64_t Defined = (N == 0 || Rotate ? FLAG_ALL6 : FLAG_NO_AF) & (N > 1 ? ~FLAG_OF : ~0ULL);
        CheckSnapshotsEqual(Shift, Reference, Defined);
      }
      for (uint8_t Opcode : {0xA5, 0xAD}) {
        // cmp eax, 1; mov cl, count; shld/shrd rax, rbx, cl
        Env.LoadCode({0x83, 0xF8, 1, 0xB1, Count, 0x48, 0x0F, Opcode, 0xD8, 0xC3});
        const auto Shift = Env.RunLoaded(In);
        Env.LoadCode({0x83, 0xF8, 1, 0x48, 0x0F, Opcode, 0xD8, 0xC3});
        const unsigned N = Count & 63;
        const uint64_t Defined = (N == 0 ? FLAG_ALL6 : FLAG_NO_AF) & (N > 1 ? ~FLAG_OF : ~0ULL);
        CheckSnapshotsEqual(Shift, Env.RunLoaded(Dynamic), Defined);
      }
    }
  }
}

TEST_CASE("FlagsAddressingOpt - displaced SIB wrap, index invalidation and block splitting") {
  JITEnv Env(GetExecutableFlagConfigs().front(), false);
  GuestInputs In {};
  In.GPRs[FEXCore::X86State::REG_RBX] = 0xFFFF'FFFF'FFFF'FFF0ULL;
  In.GPRs[FEXCore::X86State::REG_RCX] = 0x0000'0001'0000'0002ULL;
  Env.LoadCode({
    0x4C, 0x8D, 0x44, 0x8B, 8,        // lea r8, [rbx+rcx*4+8]
    0x4C, 0x8D, 0x4C, 0x8B, 0xF8,     // lea r9, [rbx+rcx*4-8]
    0x67, 0x4C, 0x8D, 0x5C, 0x8B, 12, // lea r11, [ebx+ecx*4+12]
    0x48, 0xFF, 0xC1,                 // inc rcx
    0x4C, 0x8D, 0x64, 0x8B, 12,       // lea r12, [rbx+rcx*4+12]
    0xC3,
  });
  const auto Out = Env.RunLoaded(In);
  CHECK(Out.GPRs[FEXCore::X86State::REG_R8] == 0x4'0000'0000ULL);
  CHECK(Out.GPRs[FEXCore::X86State::REG_R9] == 0x3'FFFF'FFF0ULL);
  CHECK(Out.GPRs[FEXCore::X86State::REG_R11] == 4);
  CHECK(Out.GPRs[FEXCore::X86State::REG_R12] == 0x4'0000'0008ULL);

  // The back edge splits the last block after the initial xor. The fallthrough
  // is beyond the final block entry.
  Env.LoadCode({0x31, 0xC0, 0xFF, 0xC0, 0xFF, 0xC9, 0x75, 0xFA, 0xC3}); // xor eax,eax; .loop: inc eax; dec ecx; jnz .loop; ret
  CHECK(Env.RunLoaded(In).GPRs[FEXCore::X86State::REG_RAX] == 2);
}

TEST_CASE("FlagsAddressingOpt - 32-bit Morton deposit and extract") {
  auto Cfg = GetExecutableFlagConfigs().front();
  Cfg.SupportsAVX = true; // Enable VEX decoding without SVE bit permutations.
  JITEnv Env(Cfg, false);
  uint64_t Seed = 0xF00D;
  for (uint32_t Mask : {0x09249249U, 0x12492492U, 0x24924924U, 0x49249249U, 0x92492492U}) {
    for (bool Deposit : {false, true}) {
      INFO("mask=" << Mask << " deposit=" << Deposit);
      // mov ecx, mask; pdep/pext eax, ebx, ecx; ret
      Env.LoadCode({0xB9, uint8_t(Mask), uint8_t(Mask >> 8), uint8_t(Mask >> 16), uint8_t(Mask >> 24), 0xC4, 0xE2,
                    uint8_t(Deposit ? 0x63 : 0x62), 0xF5, 0xC1, 0xC3});
      for (unsigned I = 0; I < 32; ++I) {
        GuestInputs In {};
        const uint64_t Bits = I == 0 ? ~0ULL : SplitMix64(Seed);
        In.GPRs[FEXCore::X86State::REG_RBX] = Bits;
        uint32_t Expected = 0;
        uint32_t Packed = 1;
        for (uint32_t Remaining = Mask; Remaining; Remaining &= Remaining - 1) {
          const uint32_t Bit = Remaining & -Remaining;
          if (Bits & (Deposit ? Packed : Bit)) {
            Expected |= Deposit ? Bit : Packed;
          }
          Packed <<= 1;
        }
        CHECK(Env.RunLoaded(In).GPRs[FEXCore::X86State::REG_RAX] == Expected);
      }
    }
  }
}
#endif
