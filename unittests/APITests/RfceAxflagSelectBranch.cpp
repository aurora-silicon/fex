// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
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
// x86 XOR and TEST leave AF architecturally undefined.
constexpr uint64_t FLAG_NO_AF = FLAG_ALL6 & ~FLAG_AF;

struct FeatureConfig {
  bool SupportsFlagM;
  bool SupportsFlagM2;
  bool SupportsAPFLG;
  const char* Name;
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

constexpr std::array<FeatureConfig, 4> kAllDisasmConfigs {{
  {true, true, true, "FlagM+FlagM2+APFLG"},
  {true, true, false, "FlagM+FlagM2"},
  {true, false, false, "FlagM"},
  {false, false, false, "NoFlagM"},
}};

fextl::vector<FeatureConfig> GetExecutableConfigs() {
  const auto RealHost = FetchRealHostFeatures();
  fextl::vector<FeatureConfig> Configs;
  Configs.push_back({false, false, false, "NoFlagM"});
#ifdef VIXL_SIMULATOR
  Configs.push_back({true, false, false, "FlagM"});
  Configs.push_back({true, true, false, "FlagM+FlagM2"});
#else
  if (RealHost.SupportsFlagM) {
    Configs.push_back({true, false, false, "FlagM"});
    if (RealHost.SupportsFlagM2) {
      Configs.push_back({true, true, false, "FlagM+FlagM2"});
      if (RealHost.SupportsAPFLG) {
        Configs.push_back({true, true, true, "FlagM+FlagM2+APFLG"});
      }
    }
  }
#endif
  return Configs;
}

struct GuestSnapshot {
  std::array<uint64_t, 16> GPRs {};
  std::array<std::array<uint64_t, 2>, 4> XMMs {};
  uint64_t EFlags {};
};

struct GuestInputs {
  std::array<uint64_t, 16> GPRs {};
  std::array<std::array<uint64_t, 2>, 4> XMMs {};
  uint32_t MemVal32 = 0x12345678U;
};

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

  JITEnv(const FeatureConfig& Cfg, bool CaptureDisasm, bool DisableOpt = false) {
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

    // Return trampoline in upper half of code page: `pushfq; pop r15; ret`
    static constexpr uint8_t kCaptureFlagsTrampoline[] = {0x9C, 0x41, 0x5F, 0xC3};
    std::memcpy(Mem + 2048, kCaptureFlagsTrampoline, sizeof(kCaptureFlagsTrampoline));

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
  uint8_t* DataPage() const {
    return Mem + PageSize * 2;
  }

  void InvalidateCodeRange() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), 2048);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), 2048);
  }

  fextl::vector<fextl::string> CompileBytes(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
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
    REQUIRE(Bytes.size() <= 2048);
    InvalidateCodeRange();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  GuestSnapshot RunLoaded(const GuestInputs& In, bool PointRsiToData = false) {
    auto* Frame = Thread->CurrentFrame;
    std::memcpy(DataPage(), &In.MemVal32, sizeof(In.MemVal32));
    for (size_t i = 0; i < 16; ++i) {
      Frame->State.gregs[i] = In.GPRs[i];
    }
    if (PointRsiToData) {
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(DataPage());
    }
    for (size_t i = 0; i < 4; ++i) {
      Frame->State.xmm.sse.data[i][0] = In.XMMs[i][0];
      Frame->State.xmm.sse.data[i][1] = In.XMMs[i][1];
    }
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
    for (size_t i = 0; i < 4; ++i) {
      Out.XMMs[i][0] = Frame->State.xmm.sse.data[i][0];
      Out.XMMs[i][1] = Frame->State.xmm.sse.data[i][1];
    }
    Out.EFlags = Frame->State.gregs[FEXCore::X86State::REG_R15] & FLAG_ALL6;
    return Out;
  }
};

// Goal 1: ucomiss/ucomisd/comiss/comisd + cmovcc / setcc / adc 0
const fextl::vector<uint8_t> kUcomissCmovA = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovAE = {0x0F, 0x2E, 0xC1, 0x0F, 0x43, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovB = {0x0F, 0x2E, 0xC1, 0x0F, 0x42, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovBE = {0x0F, 0x2E, 0xC1, 0x0F, 0x46, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovP = {0x0F, 0x2E, 0xC1, 0x0F, 0x4A, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovNP = {0x0F, 0x2E, 0xC1, 0x0F, 0x4B, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovE = {0x0F, 0x2E, 0xC1, 0x0F, 0x44, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovNE = {0x0F, 0x2E, 0xC1, 0x0F, 0x45, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomisdCmovA = {0x66, 0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomisdCmovBE = {0x66, 0x0F, 0x2E, 0xC1, 0x0F, 0x46, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kComissCmovAE = {0x0F, 0x2F, 0xC1, 0x0F, 0x43, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kComisdCmovB = {0x66, 0x0F, 0x2F, 0xC1, 0x0F, 0x42, 0xC1, 0x31, 0xD2, 0xC3};

const fextl::vector<uint8_t> kUcomissSetA = {0x0F, 0x2E, 0xC1, 0x0F, 0x97, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetAE = {0x0F, 0x2E, 0xC1, 0x0F, 0x93, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetB = {0x0F, 0x2E, 0xC1, 0x0F, 0x92, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetBE = {0x0F, 0x2E, 0xC1, 0x0F, 0x96, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetP = {0x0F, 0x2E, 0xC1, 0x0F, 0x9A, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetNP = {0x0F, 0x2E, 0xC1, 0x0F, 0x9B, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetE = {0x0F, 0x2E, 0xC1, 0x0F, 0x94, 0xC0, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissSetNE = {0x0F, 0x2E, 0xC1, 0x0F, 0x95, 0xC0, 0x31, 0xD2, 0xC3};

const fextl::vector<uint8_t> kUcomissAdcZero = {0x0F, 0x2E, 0xC1, 0x83, 0xD0, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomisdAdcZero = {0x66, 0x0F, 0x2E, 0xC1, 0x48, 0x83, 0xD0, 0x00, 0x31, 0xD2, 0xC3};

const fextl::vector<uint8_t> kUcomissMultiCmov = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0x0F, 0x42, 0xD6, 0x31, 0xFF, 0xC3};
const fextl::vector<uint8_t> kUcomissMultiSet = {0x0F, 0x2E, 0xC1, 0x0F, 0x97, 0xC0, 0x0F, 0x96, 0xC2, 0x31, 0xFF, 0xC3};
const fextl::vector<uint8_t> kUcomissMixedCmovAE = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0x0F, 0x44, 0xD6, 0x31, 0xFF, 0xC3};
const fextl::vector<uint8_t> kUcomissMixedCmovEA = {0x0F, 0x2E, 0xC1, 0x0F, 0x44, 0xD6, 0x0F, 0x47, 0xC1, 0x31, 0xFF, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovAndBranch = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0x77, 0x08, 0xBB, 0x01, 0x00, 0x00,
                                                      0x00, 0x31, 0xFF, 0xC3, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x31, 0xFF, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovLiveExit = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0xC3};
const fextl::vector<uint8_t> kUcomissFaultingBetween = {0x0F, 0x2E, 0xC1, 0x44, 0x8B, 0x06, 0x0F, 0x47, 0xC1, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kUcomissCrossBlockLive = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0xEB, 0x01,
                                                       0x90, 0x0F, 0x44, 0xD6, 0x31, 0xFF, 0xC3};
const fextl::vector<uint8_t> kUcomissCmovThenJp = {0x0F, 0x2E, 0xC1, 0x0F, 0x47, 0xC1, 0x7A, 0x08, 0xBB, 0x01, 0x00, 0x00,
                                                   0x00, 0x31, 0xFF, 0xC3, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x31, 0xFF, 0xC3};

// Goal 2: Setcc -> Test/Cmp -> CondJump fusion
const fextl::vector<uint8_t> kFpSetABranchDeadAl = {0x0F, 0x2E, 0xC1, 0x0F, 0x97, 0xC0, 0x84, 0xC0, 0xB8, 0x00, 0x00,
                                                    0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2,
                                                    0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kFpSetABranchLiveAl = {0x0F, 0x2E, 0xC1, 0x0F, 0x97, 0xC0, 0x84, 0xC0, 0x75, 0x08, 0xBB, 0x0A, 0x00,
                                                    0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kFpSetBEBranchJz = {0x66, 0x0F, 0x2E, 0xC1, 0x0F, 0x96, 0xC0, 0x84, 0xC0, 0xB8, 0x00,
                                                 0x00, 0x00, 0x00, 0x74, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31,
                                                 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kFpSetPBranch = {0x0F, 0x2E, 0xC1, 0x0F, 0x9A, 0xC0, 0x84, 0xC0, 0xB8, 0x00, 0x00,
                                              0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2,
                                              0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kFpSetEBranch = {0x0F, 0x2E, 0xC1, 0x0F, 0x94, 0xC0, 0x84, 0xC0, 0xB8, 0x00, 0x00,
                                              0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2,
                                              0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};

const fextl::vector<uint8_t> kIntSetLTestDeadAl = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x84, 0xC0, 0xB8, 0x00, 0x00,
                                                   0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31,
                                                   0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetLTestLiveAl = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x84, 0xC0, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00,
                                                   0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetGTestJz = {0x39, 0xF7, 0x0F, 0x9F, 0xC0, 0x84, 0xC0, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x74, 0x08, 0xBB,
                                               0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetBCmp0Jne = {0x39, 0xF7, 0x0F, 0x92, 0xC0, 0x3C, 0x00, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x75, 0x08, 0xBB,
                                                0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetAECmp1Je = {0x39, 0xF7, 0x0F, 0x93, 0xC0, 0x3C, 0x01, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x74, 0x08, 0xBB,
                                                0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetETest1Jnz = {0x39, 0xF7, 0x0F, 0x94, 0xC0, 0xA8, 0x01, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x75, 0x08, 0xBB,
                                                 0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetLXor1TestJnz = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x34, 0x01, 0x84, 0xC0, 0xB8, 0x00,
                                                    0x00, 0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31,
                                                    0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntXorEaxSetLTestEax = {0x31, 0xC0, 0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x85, 0xC0, 0xB8, 0x00, 0x00, 0x00, 0x00,
                                                      0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00,
                                                      0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetLMovzxTestEax = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xC0, 0x85, 0xC0, 0xB8, 0x00, 0x00, 0x00,
                                                     0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00,
                                                     0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetNEAhTestAh = {0x39, 0xF7, 0x0F, 0x95, 0xC4, 0x84, 0xE4, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x75, 0x08, 0xBB,
                                                  0x0A, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetLBranchLiveFlags = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x84, 0xC0, 0x75, 0x06, 0xBB, 0x0A,
                                                        0x00, 0x00, 0x00, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0xC3};
const fextl::vector<uint8_t> kIntSetLFlaglessAddBetween = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x41, 0x83, 0xC0, 0x01, 0x84, 0xC0, 0xB8,
                                                           0x00, 0x00, 0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00, 0x00, 0x31,
                                                           0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kIntSetLClobberedFlags = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x41, 0x83, 0xC0, 0x01, 0x41, 0x83, 0xD1, 0x00,
                                                       0x84, 0xC0, 0xB8, 0x00, 0x00, 0x00, 0x00, 0x75, 0x08, 0xBB, 0x0A, 0x00, 0x00,
                                                       0x00, 0x31, 0xD2, 0xC3, 0xBB, 0x14, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};

// Goal 3: CarryInvert elimination when CF is dead on both outgoing edges
const fextl::vector<uint8_t> kAddCarryDeadBothEdges = {0x01, 0xC8, 0x72, 0x08, 0xBB, 0x01, 0x00, 0x00, 0x00, 0x31,
                                                       0xD2, 0xC3, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};
const fextl::vector<uint8_t> kAddNoCarryDeadBoth = {0x01, 0xC8, 0x73, 0x08, 0xBB, 0x01, 0x00, 0x00, 0x00, 0x31,
                                                    0xD2, 0xC3, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x31, 0xD2, 0xC3};

// cmp edi, esi; setl al; test al, al; cmovne rdx, rcx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetLSelect = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x84, 0xC0, 0x48, 0x0F, 0x45, 0xD1, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setae al; cmp al, 1; cmovne edx, ecx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetAECompare = {0x39, 0xF7, 0x0F, 0x93, 0xC0, 0x3C, 0x01, 0x0F, 0x45, 0xD1, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setg al; test al, al; sete al; movzx eax, al; add ecx, eax; ret
const fextl::vector<uint8_t> kSetGInvert = {0x39, 0xF7, 0x0F, 0x9F, 0xC0, 0x84, 0xC0, 0x0F, 0x94, 0xC0, 0x0F, 0xB6, 0xC0, 0x01, 0xC1, 0xC3};
// ucomiss xmm0, xmm1; seta al; test al, al; cmovne esi, edi; xor eax, eax; ret
const fextl::vector<uint8_t> kSetAFloatSelect = {0x0F, 0x2E, 0xC1, 0x0F, 0x97, 0xC0, 0x84, 0xC0, 0x0F, 0x45, 0xF7, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setle al; movsx rax, al; add rcx, rax; ret
const fextl::vector<uint8_t> kSetLESignExtend = {0x39, 0xF7, 0x0F, 0x9E, 0xC0, 0x48, 0x0F, 0xBE, 0xC0, 0x48, 0x01, 0xC1, 0xC3};
// cmp edi, esi; setbe al; movzx eax, al; neg eax; add rcx, rax; ret
const fextl::vector<uint8_t> kSetBEMask32 = {0x39, 0xF7, 0x0F, 0x96, 0xC0, 0x0F, 0xB6, 0xC0, 0xF7, 0xD8, 0x48, 0x01, 0xC1, 0xC3};
// cmp edi, esi; setne al; movzx eax, al; neg rax; add rcx, rax; ret
const fextl::vector<uint8_t> kSetNEMask64 = {0x39, 0xF7, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0, 0x48, 0xF7, 0xD8, 0x48, 0x01, 0xC1, 0xC3};
// test dil, 32; setne al; movzx eax, al; add ecx, eax; ret
const fextl::vector<uint8_t> kSetNEBit8 = {0x40, 0xF6, 0xC7, 0x20, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0, 0x01, 0xC1, 0xC3};
// test di, 0x8000; setne al; movzx eax, al; neg eax; add ecx, eax; ret
const fextl::vector<uint8_t> kSetNEBit16Mask = {0x66, 0xF7, 0xC7, 0x00, 0x80, 0x0F, 0x95, 0xC0,
                                                0x0F, 0xB6, 0xC0, 0xF7, 0xD8, 0x01, 0xC1, 0xC3};
// test edi, 0x400; setne al; movzx eax, al; neg eax; add ecx, eax; ret
const fextl::vector<uint8_t> kSetNEBit32Mask = {0xF7, 0xC7, 0x00, 0x04, 0x00, 0x00, 0x0F, 0x95, 0xC0,
                                                0x0F, 0xB6, 0xC0, 0xF7, 0xD8, 0x01, 0xC1, 0xC3};
// test rdi, rdi; sets al; movsx rax, al; add rcx, rax; ret
const fextl::vector<uint8_t> kSetSign64 = {0x48, 0x85, 0xFF, 0x0F, 0x98, 0xC0, 0x48, 0x0F, 0xBE, 0xC0, 0x48, 0x01, 0xC1, 0xC3};
// cmp rdi, 0; setl al; movzx eax, al; neg rax; add rcx, rax; ret
const fextl::vector<uint8_t> kSetSign64Mask = {0x48, 0x83, 0xFF, 0x00, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6,
                                               0xC0, 0x48, 0xF7, 0xD8, 0x48, 0x01, 0xC1, 0xC3};
// test edi, 0x400; setne al; movzx eax, al; ret
const fextl::vector<uint8_t> kSetNELiveTest = {0xF7, 0xC7, 0x00, 0x04, 0x00, 0x00, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0, 0xC3};
// test edi, 0x401; setne al; movzx eax, al; add ecx, eax; ret
const fextl::vector<uint8_t> kSetNEMultiBit = {0xF7, 0xC7, 0x01, 0x04, 0x00, 0x00, 0x0F, 0x95, 0xC0, 0x0F, 0xB6, 0xC0, 0x01, 0xC1, 0xC3};
// test edi, 1024; setne al; sete bl; add ecx, eax; ret
const fextl::vector<uint8_t> kSetNETwoUsers = {0xF7, 0xC7, 0x00, 0x04, 0x00, 0x00, 0x0F, 0x95, 0xC0, 0x0F, 0x94, 0xC3, 0x01, 0xC1, 0xC3};
// cmp edi, esi; setl al; test al, al; cmovne edx, ecx; ret
const fextl::vector<uint8_t> kSetLLiveRetest = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x84, 0xC0, 0x0F, 0x45, 0xD1, 0xC3};
// cmp edi, esi; setl al; test eax, eax; cmovne edx, ecx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetLWideRetest = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x85, 0xC0, 0x0F, 0x45, 0xD1, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setl al; cmp al, 2; cmovne edx, ecx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetLCompareTwo = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x3C, 0x02, 0x0F, 0x45, 0xD1, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setl al; movzx eax, al; neg eax; ret
const fextl::vector<uint8_t> kSetLLiveNeg = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xC0, 0xF7, 0xD8, 0xC3};
// cmp edi, esi; setl al; movzx eax, ah; add ecx, eax; ret
const fextl::vector<uint8_t> kSetLHighByte = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xC4, 0x01, 0xC1, 0xC3};
// cmp edi, esi; setl al; movzx ebx, al; add ecx, ebx; ret
const fextl::vector<uint8_t> kSetLOtherReg = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x0F, 0xB6, 0xD8, 0x01, 0xD9, 0xC3};
// cmp edx, ecx; setb al; test al, al; cmovne esi, edi; add ecx, esi; ret
const fextl::vector<uint8_t> kSetBKeepAL = {0x39, 0xCA, 0x0F, 0x92, 0xC0, 0x84, 0xC0, 0x0F, 0x45, 0xF7, 0x01, 0xF1, 0xC3};
// cmp edi, esi; setl al; cmp al, 0; cmove edx, ecx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetLCmpZero = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x3C, 0x00, 0x0F, 0x44, 0xD1, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setl al; add edi, 1; adc esi, 2; test al, al; cmovne edx, ecx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetLIntervening = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x83, 0xC7, 0x01, 0x83, 0xD6,
                                                 0x02, 0x84, 0xC0, 0x0F, 0x45, 0xD1, 0x31, 0xC0, 0xC3};
// cmp edi, esi; setl al; mov al, bl; test al, al; cmovne edx, ecx; xor eax, eax; ret
const fextl::vector<uint8_t> kSetLClobber = {0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x88, 0xD8, 0x84, 0xC0, 0x0F, 0x45, 0xD1, 0x31, 0xC0, 0xC3};
// mov ebx, 3; .again: cmp edi, esi; setl al; test al, al; cmovne edx, ecx; jz .out; dec ebx; jnz .again; .out: ret
const fextl::vector<uint8_t> kSetCCBackedge = {0xBB, 0x03, 0x00, 0x00, 0x00, 0x39, 0xF7, 0x0F, 0x9C, 0xC0, 0x84,
                                               0xC0, 0x0F, 0x45, 0xD1, 0x74, 0x04, 0xFF, 0xCB, 0x75, 0xF0, 0xC3};
// test edi, edi; sets al; movzx eax, al; neg rax; add rcx, rax; ret
const fextl::vector<uint8_t> kSetSignLow32 = {0x85, 0xFF, 0x0F, 0x98, 0xC0, 0x0F, 0xB6, 0xC0, 0x48, 0xF7, 0xD8, 0x48, 0x01, 0xC1, 0xC3};
// cmp edi, esi; setne al; cmp al, 1; cmove edx, ecx; ret
const fextl::vector<uint8_t> kSetNELiveCmp = {0x39, 0xF7, 0x0F, 0x95, 0xC0, 0x3C, 0x01, 0x0F, 0x44, 0xD1, 0xC3};

// ptest xmm0,xmm1; setnz al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kPtestNZ = {0x66, 0x0F, 0x38, 0x17, 0xC1, 0x0F, 0x95, 0xC0, 0x31, 0xC9, 0xC3};
// ptest xmm0,xmm1; setnz al; movzx eax,al; neg eax; xor ecx,ecx; ret
const fextl::vector<uint8_t> kPtestNZMask = {0x66, 0x0F, 0x38, 0x17, 0xC1, 0x0F, 0x95, 0xC0,
                                             0x0F, 0xB6, 0xC0, 0xF7, 0xD8, 0x31, 0xC9, 0xC3};
// ptest xmm0,xmm0; setc al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kPtestSelfC = {0x66, 0x0F, 0x38, 0x17, 0xC0, 0x0F, 0x92, 0xC0, 0x31, 0xC9, 0xC3};
// ptest xmm0,xmm0; setnc al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kPtestSelfNC = {0x66, 0x0F, 0x38, 0x17, 0xC0, 0x0F, 0x93, 0xC0, 0x31, 0xC9, 0xC3};
// ptest xmm0,xmm0; cmovc eax,edx; xor ecx,ecx; ret
const fextl::vector<uint8_t> kPtestSelfMove = {0x66, 0x0F, 0x38, 0x17, 0xC0, 0x0F, 0x42, 0xC2, 0x31, 0xC9, 0xC3};
// test edi,edi; cmovc eax,edx; xor ecx,ecx; ret
const fextl::vector<uint8_t> kTestCarryMove = {0x85, 0xFF, 0x0F, 0x42, 0xC2, 0x31, 0xC9, 0xC3};
// test edi,esi; setnc al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kTestPair = {0x85, 0xF7, 0x0F, 0x93, 0xC0, 0x31, 0xC9, 0xC3};
// test edi,edi; cmovc eax,[rsi]; xor esi,esi; ret (even an untaken CMOV must read memory)
const fextl::vector<uint8_t> kTestCarryMem = {0x85, 0xFF, 0x0F, 0x42, 0x06, 0x31, 0xF6, 0xC3};
// test rdi,rdi; cmovno rax,rdx; xor ecx,ecx; ret
const fextl::vector<uint8_t> kTestNoOverflow = {0x48, 0x85, 0xFF, 0x48, 0x0F, 0x41, 0xC2, 0x31, 0xC9, 0xC3};
// cmp edi,0; seto al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kCmpOverflow = {0x83, 0xFF, 0x00, 0x0F, 0x90, 0xC0, 0x31, 0xC9, 0xC3};
// cmp edi,1; setc al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kCmpNonzero = {0x83, 0xFF, 0x01, 0x0F, 0x92, 0xC0, 0x31, 0xC9, 0xC3};
// ptest xmm0,xmm0; setc al; shl edi,0; ret
const fextl::vector<uint8_t> kPtestLive = {0x66, 0x0F, 0x38, 0x17, 0xC0, 0x0F, 0x92, 0xC0, 0xC1, 0xE7, 0x00, 0xC3};
// ptest xmm0,xmm1; setnz al; setc dl; xor ecx,ecx; ret
const fextl::vector<uint8_t> kPtestBoth = {0x66, 0x0F, 0x38, 0x17, 0xC1, 0x0F, 0x95, 0xC0, 0x0F, 0x92, 0xC2, 0x31, 0xC9, 0xC3};
// cmp edi,0; setc al; setp dl; ret
const fextl::vector<uint8_t> kTestLive = {0x83, 0xFF, 0x00, 0x0F, 0x92, 0xC0, 0x0F, 0x9A, 0xC2, 0xC3};
// cmp edi,esi; sbb ah,ah; ret
const fextl::vector<uint8_t> kSbbHigh = {0x39, 0xF7, 0x18, 0xE4, 0xC3};
// cmp edi,esi; sbb ah,al; ret
const fextl::vector<uint8_t> kSbbMixed = {0x39, 0xF7, 0x18, 0xC4, 0xC3};
// cmp edi,esi; sbb ah,bh; ret
const fextl::vector<uint8_t> kSbbOther = {0x39, 0xF7, 0x18, 0xFC, 0xC3};
// add edi,esi; sbb al,al; xor ecx,ecx; ret
const fextl::vector<uint8_t> kSbbLowDead = {0x01, 0xF7, 0x18, 0xC0, 0x31, 0xC9, 0xC3};
// add edi,esi; sbb ax,ax; ret
const fextl::vector<uint8_t> kSbbWord = {0x01, 0xF7, 0x66, 0x19, 0xC0, 0xC3};
// pcmpgtd xmm0,xmm1; pmovmskb eax,xmm0; ret
const fextl::vector<uint8_t> kMaskDwords = {0x66, 0x0F, 0x66, 0xC1, 0x66, 0x0F, 0xD7, 0xC0, 0xC3};
// pcmpgtq xmm0,xmm1; pmovmskb eax,xmm0; ret
const fextl::vector<uint8_t> kMaskQwords = {0x66, 0x0F, 0x38, 0x37, 0xC1, 0x66, 0x0F, 0xD7, 0xC0, 0xC3};
// pcmpeqq xmm0,xmm1; pcmpeqw xmm0,xmm2; pmovmskb eax,xmm0; ret
const fextl::vector<uint8_t> kMaskSplit = {0x66, 0x0F, 0x38, 0x29, 0xC1, 0x66, 0x0F, 0x75, 0xC2, 0x66, 0x0F, 0xD7, 0xC0, 0xC3};

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

void CheckSnapshotsEqual(const GuestSnapshot& A, const GuestSnapshot& B, uint64_t FlagMask) {
  for (size_t i = 0; i < 16; ++i) {
    if (i == FEXCore::X86State::REG_RSP || i == FEXCore::X86State::REG_R15) {
      continue;
    }
    INFO("GPR " << i);
    CHECK(A.GPRs[i] == B.GPRs[i]);
  }
  for (size_t i = 0; i < 4; ++i) {
    INFO("XMM " << i);
    CHECK(A.XMMs[i][0] == B.XMMs[i][0]);
    CHECK(A.XMMs[i][1] == B.XMMs[i][1]);
  }
  INFO("EFLAGS");
  CHECK((A.EFlags & FlagMask) == (B.EFlags & FlagMask));
}

bool HasAxflagLowering(const fextl::vector<fextl::string>& Lines, const FeatureConfig& Cfg) {
  if (Cfg.SupportsFlagM2) {
    return CountContaining(Lines, "axflag") > 0;
  }
  return CountContaining(Lines, "ccmn") > 0;
}
} // namespace

TEST_CASE("RFCE Goal 1 - Direct IR pass eliminates OP_AXFLAG for OP_NZCVSELECTV and preserves unmappable/live cases") {
  using namespace FEXCore::IR;

  struct Case {
    CondClass InCond;
    CondClass ExpectedCond;
    bool LiveOut;
    bool ExpectRemoved;
  };
  const std::array<Case, 7> Cases {{
    {CondClass::UGT, CondClass::FGT, false, true},
    {CondClass::UGE, CondClass::FGE, false, true},
    {CondClass::ULT, CondClass::FLU, false, true},
    {CondClass::ULE, CondClass::FLEU, false, true},
    {CondClass::EQ, CondClass::EQ, false, false},
    {CondClass::NEQ, CondClass::NEQ, false, false},
    {CondClass::UGT, CondClass::UGT, true, false},
  }};

  for (bool APFLG : {false, true}) {
    for (const auto& C : Cases) {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      Ref V0 = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i64Bit);
      Ref V1 = IREmit._LoadRegister(1, RegClass::FPR, OpSize::i64Bit);
      IREmit._FCmp(OpSize::i64Bit, V0, V1);
      Ref VInv = IREmit._NZCVSelect01(CondClass::VC);
      IREmit._AXFlag(VInv);
      Ref Sel = IREmit._NZCVSelectV(OpSize::i64Bit, C.InCond, V0, V1);
      Ref Store = IREmit._StoreRegister(Sel, OpSize::i64Bit);
      Store->Reg = PhysicalRegister(RegClass::FPRFixed, 2).Raw;
      if (!C.LiveOut) {
        IREmit._InvalidateFlags(~0U);
      }
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      auto Pass = CreateDeadFlagCalculationEliminination(APFLG);
      Pass->Run(&IREmit);

      auto IR = IREmit.ViewIR();
      bool FoundAXFlag = false;
      bool FoundVInv = false;
      CondClass OutCond = CondClass::AL;
      for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
        if (IROp->Op == OP_AXFLAG) {
          FoundAXFlag = true;
        } else if (IROp->Op == OP_NZCVSELECT) {
          FoundVInv = true;
        } else if (IROp->Op == OP_NZCVSELECTV) {
          OutCond = IROp->C<IROp_NZCVSelectV>()->Cond;
        }
      }

      INFO("APFLG=" << APFLG << " LiveOut=" << C.LiveOut);
      CHECK(FoundAXFlag == !C.ExpectRemoved);
      CHECK(FoundVInv == !C.ExpectRemoved);
      CHECK(OutCond == C.ExpectedCond);
    }
  }
}

TEST_CASE("RFCE Goal 1 - Disassembly eliminates AXFLAG for mappable NZCVSelect/NZCVSelectIncrement/CondJump chains") {
  RequireDisassembly();

  for (const auto& Cfg : kAllDisasmConfigs) {
    INFO("Config=" << Cfg.Name);
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    // Mappable single consumers: cmova/cmovae/cmovb/cmovbe/cmovp/cmovnp, seta/setae/setb/setbe/setp/setnp, ucomisd/comiss/comisd, adc 0
    for (const auto* Code :
         {&kUcomissCmovA,     &kUcomissCmovAE,   &kUcomissCmovB,        &kUcomissCmovBE, &kUcomissCmovP,   &kUcomissCmovNP,
          &kUcomisdCmovA,     &kUcomisdCmovBE,   &kComissCmovAE,        &kComisdCmovB,   &kUcomissSetA,    &kUcomissSetAE,
          &kUcomissSetB,      &kUcomissSetBE,    &kUcomissSetP,         &kUcomissSetNP,  &kUcomissAdcZero, &kUcomisdAdcZero,
          &kUcomissMultiCmov, &kUcomissMultiSet, &kUcomissCmovAndBranch}) {
      const auto Lines = Env.CompileBytes(*Code);
      CHECK_FALSE(HasAxflagLowering(Lines, Cfg));
    }

    // Verify exact raw-FCMP arm64 condition mapping on ucomiss + cmova/cmovae/cmovb/cmovbe and adc 0.
    CHECK(CountContaining(Env.CompileBytes(kUcomissCmovA), "gt") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kUcomissCmovAE), "ge") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kUcomissCmovB), "lt") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kUcomissCmovBE), "le") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kUcomissAdcZero), "cinc") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kUcomissAdcZero), "lt") >= 1);

    // Unmappable EQ/NEQ/mixed/live/faulting/cross-block guards MUST keep AXFLAG.
    for (const auto* Code : {&kUcomissCmovE, &kUcomissCmovNE, &kUcomissSetE, &kUcomissSetNE, &kUcomissMixedCmovAE, &kUcomissMixedCmovEA,
                             &kUcomissCmovLiveExit, &kUcomissFaultingBetween, &kUcomissCrossBlockLive}) {
      const auto Lines = Env.CompileBytes(*Code);
      CHECK(HasAxflagLowering(Lines, Cfg));
    }
  }
}

TEST_CASE("RFCE Goal 2 - Disassembly fuses Setcc -> Test/Cmp -> CondJump directly on flags") {
  RequireDisassembly();

  for (const auto& Cfg : kAllDisasmConfigs) {
    INFO("Config=" << Cfg.Name);
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    auto CountBefore = [](const fextl::vector<fextl::string>& Lines, size_t EndIdx, std::string_view Needle) {
      size_t Count = 0;
      for (size_t i = 0; i < EndIdx && i < Lines.size(); ++i) {
        if (Lines[i].find(Needle) != std::string_view::npos) {
          ++Count;
        }
      }
      return Count;
    };

    // FP ucomiss -> seta al -> test al, al -> mov eax, 0 -> jnz: eliminates AXFLAG, cset, tst, cbnz!
    {
      const auto Lines = Env.CompileBytes(kFpSetABranchDeadAl);
      CHECK_FALSE(HasAxflagLowering(Lines, Cfg));
      CHECK(CountContaining(Lines, "cset") == 0);
      CHECK(CountContaining(Lines, "tst") == 0);
      const auto Br = FindFirstContaining(Lines, "b.gt");
      REQUIRE(Br.has_value());
      CHECK(CountBefore(Lines, *Br, "cbnz") == 0);
    }

    // FP ucomiss -> seta al -> test al, al -> jnz (al live): Goal 1 eliminates AXFLAG,
    // while Goal 2 skips live-al non-eliminating fusion so FoldBranch keeps 1-insn cbnz.
    {
      const auto Lines = Env.CompileBytes(kFpSetABranchLiveAl);
      CHECK_FALSE(HasAxflagLowering(Lines, Cfg));
      CHECK(CountContaining(Lines, "tst") == 0);
      CHECK(CountContaining(Lines, "cbnz") >= 1);
      CHECK(CountContaining(Lines, "b.gt") == 0);
    }

    // FP ucomisd -> setbe al -> test al, al -> mov eax, 0 -> jz: inverted FLEU -> b.gt!
    {
      const auto Lines = Env.CompileBytes(kFpSetBEBranchJz);
      CHECK_FALSE(HasAxflagLowering(Lines, Cfg));
      CHECK(CountContaining(Lines, "cset") == 0);
      CHECK(CountContaining(Lines, "tst") == 0);
      const auto Br = FindFirstContaining(Lines, "b.gt");
      REQUIRE(Br.has_value());
      CHECK(CountBefore(Lines, *Br, "cbz") == 0);
    }

    // Integer cmp -> setl al -> test al, al -> mov eax, 0 -> jnz: eliminates cset & tst -> b.lt!
    {
      const auto Lines = Env.CompileBytes(kIntSetLTestDeadAl);
      CHECK(CountContaining(Lines, "cset") == 0);
      CHECK(CountContaining(Lines, "tst") == 0);
      const auto Br = FindFirstContaining(Lines, "b.lt");
      REQUIRE(Br.has_value());
      CHECK(CountBefore(Lines, *Br, "cbnz") == 0);
    }

    // Integer cmp -> setl al -> test al, al -> jnz (al live): skips live-al non-eliminating
    // fusion so FoldBranch keeps 1-insn cbnz without extending NZCV across cset/bfxil.
    {
      const auto Lines = Env.CompileBytes(kIntSetLTestLiveAl);
      CHECK(CountContaining(Lines, "tst") == 0);
      CHECK(CountContaining(Lines, "cbnz") >= 1);
      CHECK(CountContaining(Lines, "b.lt") == 0);
    }

    // Inverted jz, cmp al 0, cmp al 1, test al 1, xor al 1, xor eax+test eax, movzx+test eax, high-byte AH, flagless add between
    CHECK(CountContaining(Env.CompileBytes(kIntSetGTestJz), "b.le") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetBCmp0Jne), "b.lo") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetAECmp1Je), "b.hs") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetETest1Jnz), "b.eq") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetLXor1TestJnz), "b.ge") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntXorEaxSetLTestEax), "b.lt") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetLMovzxTestEax), "b.lt") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetNEAhTestAh), "b.ne") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kIntSetLFlaglessAddBetween), "b.lt") >= 1);

    // Negative guards: live flags at exit & live flag-clobbering add+adc between setl and test MUST NOT fuse.
    {
      const auto Lines = Env.CompileBytes(kIntSetLBranchLiveFlags);
      CHECK(CountContaining(Lines, "b.lt") == 0);
    }
    {
      const auto Lines = Env.CompileBytes(kIntSetLClobberedFlags);
      CHECK(CountContaining(Lines, "b.lt") == 0);
    }
  }
}

TEST_CASE("RFCE forwards SETcc through byte tests, extensions and masks") {
  RequireDisassembly();
  for (const auto& Cfg : kAllDisasmConfigs) {
    INFO("Config=" << Cfg.Name);
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);
    for (const auto* Code : {&kSetLSelect, &kSetAECompare, &kSetLCmpZero, &kSetAFloatSelect}) {
      const auto Lines = Env.CompileBytes(*Code);
      CHECK(CountContaining(Lines, "csel") == 1);
      CHECK(CountContaining(Lines, "cset") == 0);
      CHECK(CountContaining(Lines, "tst") == 0);
    }
    CHECK(CountContaining(Env.CompileBytes(kSetGInvert), "cset") == 1);
    CHECK(CountContaining(Env.CompileBytes(kSetLESignExtend), "sxtb") == 0);
    for (const auto* Code : {&kSetBEMask32, &kSetNEMask64}) {
      const auto Lines = Env.CompileBytes(*Code);
      CHECK(CountContaining(Lines, "csetm") == 1);
      CHECK(CountContaining(Lines, "uxtb") == 0);
    }
    for (const auto* Code : {&kSetNEBit8, &kSetNEBit16Mask, &kSetNEBit32Mask, &kSetSign64, &kSetSign64Mask, &kSetSignLow32}) {
      const auto Lines = Env.CompileBytes(*Code);
      CHECK(CountContaining(Lines, "cset") == 0);
      CHECK(CountContaining(Lines, "uxtb") == 0);
    }

    // Live flags, unknown high bits, intervening writes and additional
    // consumers preclude forwarding the condition or removing the test.
    for (const auto* Code : {&kSetNELiveTest, &kSetNEMultiBit, &kSetLLiveRetest, &kSetLWideRetest, &kSetLCompareTwo, &kSetLIntervening,
                             &kSetNELiveCmp, &kSetCCBackedge}) {
      CHECK(CountContaining(Env.CompileBytes(*Code), "cset") >= 1);
    }
    CHECK(CountContaining(Env.CompileBytes(kSetNETwoUsers), "cset") == 2);
    CHECK(CountContaining(Env.CompileBytes(kSetLLiveNeg), "csetm") == 0);
  }
}

TEST_CASE("RFCE drops constant carry/overflow selects and the unused half of PTEST") {
  RequireDisassembly();
  for (const auto& Cfg : kAllDisasmConfigs) {
    INFO(Cfg.Name);
    JITEnv Env(Cfg, true);
    for (const auto* Code : {&kPtestSelfC, &kPtestSelfNC, &kPtestSelfMove, &kTestCarryMove, &kTestPair, &kTestNoOverflow, &kCmpOverflow}) {
      const auto Lines = Env.CompileBytes(*Code);
      CHECK(CountContaining(Lines, "umax") == 0);
      CHECK(CountContaining(Lines, "cset ") == 0);
      CHECK(CountContaining(Lines, "csel ") == 0);
    }
    if (Cfg.SupportsFlagM) {
      for (const auto* Code : {&kPtestNZ, &kPtestNZMask}) {
        const auto Lines = Env.CompileBytes(*Code);
        CHECK(CountContaining(Lines, "umaxp ") == 1);
        CHECK(CountContaining(Lines, "bic v") == 0);
        CHECK(CountContaining(Lines, "cmtst ") == 0);
      }
    }
    CHECK(CountContaining(Env.CompileBytes(kTestCarryMem), "csel ") == 1);
    CHECK(CountContaining(Env.CompileBytes(kPtestLive), "umax") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kPtestBoth), "bic v") >= 1);
    CHECK(CountContaining(Env.CompileBytes(kCmpNonzero), "cset ") == 1);
  }
}

TEST_CASE("RFCE Goal 3 - Disassembly eliminates CarryInvert when CF is dead on both branch edges") {
  RequireDisassembly();

  for (const auto& Cfg : kAllDisasmConfigs) {
    INFO("Config=" << Cfg.Name);
    JITEnv Env(Cfg, /*CaptureDisasm=*/true);

    {
      const auto Lines = Env.CompileBytes(kAddCarryDeadBothEdges);
      CHECK(CountContaining(Lines, "cfinv") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "b.hs") >= 1);
    }
    {
      const auto Lines = Env.CompileBytes(kAddNoCarryDeadBoth);
      CHECK(CountContaining(Lines, "cfinv") == 0);
      CHECK(CountContaining(Lines, "mrs") == 0);
      CHECK(CountContaining(Lines, "b.lo") >= 1);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("RFCE Goals 1-3 - Exhaustive NaN/edge-case and 160-case randomized O0 vs Opt differential verification") {
  const auto ExecConfigs = GetExecutableConfigs();
  REQUIRE_FALSE(ExecConfigs.empty());

  struct SnippetCase {
    const char* Name;
    const fextl::vector<uint8_t>* Code;
    bool IsDouble;
    bool PointRsiToData;
    uint64_t FlagMask = FLAG_NO_AF;
  };

  const std::array<SnippetCase, 35> Snippets {{
    {"UcomissCmovA", &kUcomissCmovA, false, false},
    {"UcomissCmovAE", &kUcomissCmovAE, false, false},
    {"UcomissCmovB", &kUcomissCmovB, false, false},
    {"UcomissCmovBE", &kUcomissCmovBE, false, false},
    {"UcomissCmovP", &kUcomissCmovP, false, false},
    {"UcomissCmovNP", &kUcomissCmovNP, false, false},
    {"UcomissCmovE", &kUcomissCmovE, false, false},
    {"UcomissCmovNE", &kUcomissCmovNE, false, false},
    {"UcomisdCmovA", &kUcomisdCmovA, true, false},
    {"UcomisdCmovBE", &kUcomisdCmovBE, true, false},
    {"ComissCmovAE", &kComissCmovAE, false, false},
    {"ComisdCmovB", &kComisdCmovB, true, false},
    {"UcomissSetA", &kUcomissSetA, false, false},
    {"UcomissSetAE", &kUcomissSetAE, false, false},
    {"UcomissSetB", &kUcomissSetB, false, false},
    {"UcomissSetBE", &kUcomissSetBE, false, false},
    {"UcomissSetP", &kUcomissSetP, false, false},
    {"UcomissSetNP", &kUcomissSetNP, false, false},
    {"UcomissSetE", &kUcomissSetE, false, false},
    {"UcomissSetNE", &kUcomissSetNE, false, false},
    {"UcomissAdcZero", &kUcomissAdcZero, false, false},
    {"UcomisdAdcZero", &kUcomisdAdcZero, true, false},
    {"UcomissMultiCmov", &kUcomissMultiCmov, false, false},
    {"UcomissMultiSet", &kUcomissMultiSet, false, false},
    {"UcomissMixedCmovAE", &kUcomissMixedCmovAE, false, false},
    {"UcomissMixedCmovEA", &kUcomissMixedCmovEA, false, false},
    {"UcomissCmovAndBranch", &kUcomissCmovAndBranch, false, false},
    {"UcomissCmovLiveExit", &kUcomissCmovLiveExit, false, false, FLAG_ALL6},
    {"UcomissFaultingBetween", &kUcomissFaultingBetween, false, true},
    {"UcomissCrossBlockLive", &kUcomissCrossBlockLive, false, false},
    {"UcomissCmovThenJp", &kUcomissCmovThenJp, false, false},
    {"FpSetABranchDeadAl", &kFpSetABranchDeadAl, false, false},
    {"FpSetABranchLiveAl", &kFpSetABranchLiveAl, false, false},
    {"FpSetBEBranchJz", &kFpSetBEBranchJz, true, false},
    {"FpSetPBranch", &kFpSetPBranch, false, false},
  }};

  const std::array<SnippetCase, 65> IntAndMiscSnippets {{
    {"PtestNZ", &kPtestNZ, false, false},
    {"PtestNZMask", &kPtestNZMask, false, false},
    {"PtestSelfC", &kPtestSelfC, false, false},
    {"PtestSelfNC", &kPtestSelfNC, false, false},
    {"PtestSelfMove", &kPtestSelfMove, false, false},
    {"TestCarryMove", &kTestCarryMove, false, false},
    {"TestPair", &kTestPair, false, false},
    {"TestCarryMem", &kTestCarryMem, false, true},
    {"TestNoOverflow", &kTestNoOverflow, false, false},
    {"CmpOverflow", &kCmpOverflow, false, false},
    {"CmpNonzero", &kCmpNonzero, false, false},
    {"PtestLive", &kPtestLive, false, false, FLAG_ALL6},
    {"PtestBoth", &kPtestBoth, false, false},
    {"TestLive", &kTestLive, false, false, FLAG_ALL6},
    {"SbbHigh", &kSbbHigh, false, false, FLAG_ALL6},
    {"SbbMixed", &kSbbMixed, false, false, FLAG_ALL6},
    {"SbbOther", &kSbbOther, false, false, FLAG_ALL6},
    {"SbbLowDead", &kSbbLowDead, false, false},
    {"SbbWord", &kSbbWord, false, false, FLAG_ALL6},
    {"MaskDwords", &kMaskDwords, false, false},
    {"MaskQwords", &kMaskQwords, false, false},
    {"MaskSplit", &kMaskSplit, false, false},
    {"SetLSelect", &kSetLSelect, false, false},
    {"SetAECompare", &kSetAECompare, false, false},
    {"SetGInvert", &kSetGInvert, false, false, FLAG_ALL6},
    {"SetAFloatSelect", &kSetAFloatSelect, false, false},
    {"SetLESignExtend", &kSetLESignExtend, false, false, FLAG_ALL6},
    {"SetBEMask32", &kSetBEMask32, false, false, FLAG_ALL6},
    {"SetNEMask64", &kSetNEMask64, false, false, FLAG_ALL6},
    {"SetNEBit8", &kSetNEBit8, false, false, FLAG_ALL6},
    {"SetNEBit16Mask", &kSetNEBit16Mask, false, false, FLAG_ALL6},
    {"SetNEBit32Mask", &kSetNEBit32Mask, false, false, FLAG_ALL6},
    {"SetSign64", &kSetSign64, false, false, FLAG_ALL6},
    {"SetSign64Mask", &kSetSign64Mask, false, false, FLAG_ALL6},
    {"SetNELiveTest", &kSetNELiveTest, false, false},
    {"SetNEMultiBit", &kSetNEMultiBit, false, false, FLAG_ALL6},
    {"SetNETwoUsers", &kSetNETwoUsers, false, false, FLAG_ALL6},
    {"SetLLiveRetest", &kSetLLiveRetest, false, false},
    {"SetLWideRetest", &kSetLWideRetest, false, false},
    {"SetLCompareTwo", &kSetLCompareTwo, false, false},
    {"SetLLiveNeg", &kSetLLiveNeg, false, false, FLAG_ALL6},
    {"SetLHighByte", &kSetLHighByte, false, false, FLAG_ALL6},
    {"SetLOtherReg", &kSetLOtherReg, false, false, FLAG_ALL6},
    {"SetBKeepAL", &kSetBKeepAL, false, false, FLAG_ALL6},
    {"SetLCmpZero", &kSetLCmpZero, false, false},
    {"SetLIntervening", &kSetLIntervening, false, false},
    {"SetLClobber", &kSetLClobber, false, false},
    {"SetCCBackedge", &kSetCCBackedge, false, false},
    {"SetSignLow32", &kSetSignLow32, false, false, FLAG_ALL6},
    {"SetNELiveCmp", &kSetNELiveCmp, false, false, FLAG_ALL6},
    {"FpSetEBranch", &kFpSetEBranch, false, false},
    {"IntSetLTestDeadAl", &kIntSetLTestDeadAl, false, false},
    {"IntSetLTestLiveAl", &kIntSetLTestLiveAl, false, false},
    {"IntSetGTestJz", &kIntSetGTestJz, false, false},
    {"IntSetBCmp0Jne", &kIntSetBCmp0Jne, false, false},
    {"IntSetAECmp1Je", &kIntSetAECmp1Je, false, false},
    {"IntSetETest1Jnz", &kIntSetETest1Jnz, false, false},
    {"IntSetLXor1TestJnz", &kIntSetLXor1TestJnz, false, false},
    {"IntXorEaxSetLTestEax", &kIntXorEaxSetLTestEax, false, false},
    {"IntSetLMovzxTestEax", &kIntSetLMovzxTestEax, false, false},
    {"IntSetNEAhTestAh", &kIntSetNEAhTestAh, false, false},
    {"IntSetLBranchLiveFlags", &kIntSetLBranchLiveFlags, false, false},
    {"IntSetLFlaglessAddBetween", &kIntSetLFlaglessAddBetween, false, false},
    {"IntSetLClobberedFlags", &kIntSetLClobberedFlags, false, false},
    {"AddCarryDeadBothEdges", &kAddCarryDeadBothEdges, false, false},
  }};

  // Deterministic edge-case float/double inputs (covering <, ==, >, -0/+0, +-inf, qNaN, sNaN)
  const std::array<uint32_t, 8> EdgeF32 {{
    std::bit_cast<uint32_t>(-std::numeric_limits<float>::infinity()),
    std::bit_cast<uint32_t>(-1.5f),
    std::bit_cast<uint32_t>(-0.0f),
    std::bit_cast<uint32_t>(+0.0f),
    std::bit_cast<uint32_t>(+2.5f),
    std::bit_cast<uint32_t>(+std::numeric_limits<float>::infinity()),
    0x7FC0'0001U, // qNaN
    0x7FA0'0001U, // sNaN
  }};
  const std::array<uint64_t, 8> EdgeF64 {{
    std::bit_cast<uint64_t>(-std::numeric_limits<double>::infinity()),
    std::bit_cast<uint64_t>(-1.5),
    std::bit_cast<uint64_t>(-0.0),
    std::bit_cast<uint64_t>(+0.0),
    std::bit_cast<uint64_t>(+2.5),
    std::bit_cast<uint64_t>(+std::numeric_limits<double>::infinity()),
    0x7FF8'0000'0000'0001ULL, // qNaN
    0x7FF4'0000'0000'0001ULL, // sNaN
  }};

  const std::array<uint32_t, 8> EdgeI32 {{
    0x0000'0000U,
    0x0000'0001U,
    0x7FFF'FFFFU,
    0x8000'0000U,
    0x8000'0001U,
    0xFFFF'FFFEU,
    0xFFFF'FFFFU,
    0x1234'5678U,
  }};

  // Build 160 randomized test vectors (plus deterministic edge cases)
  uint64_t Rng = 0x5A17'70FA'CE01'2345ULL;
  fextl::vector<GuestInputs> FpEdgeInputs;
  for (size_t i = 0; i < EdgeF32.size(); ++i) {
    for (size_t j = 0; j < EdgeF32.size(); ++j) {
      GuestInputs In {};
      for (size_t r = 0; r < 16; ++r) {
        In.GPRs[r] = SplitMix64(Rng);
      }
      In.XMMs[0][0] = EdgeF32[i];
      In.XMMs[1][0] = EdgeF32[j];
      In.XMMs[2][0] = EdgeF64[i];
      In.XMMs[3][0] = EdgeF64[j];
      FpEdgeInputs.push_back(In);
    }
  }

  fextl::vector<GuestInputs> RandInputs(160);
  for (auto& In : RandInputs) {
    for (size_t r = 0; r < 16; ++r) {
      In.GPRs[r] = SplitMix64(Rng);
    }
    const uint64_t Pick = SplitMix64(Rng);
    if ((Pick & 3) == 0) {
      In.GPRs[FEXCore::X86State::REG_RDI] = EdgeI32[(Pick >> 2) % EdgeI32.size()];
      In.GPRs[FEXCore::X86State::REG_RSI] = EdgeI32[(Pick >> 6) % EdgeI32.size()];
      In.GPRs[FEXCore::X86State::REG_RAX] = EdgeI32[(Pick >> 10) % EdgeI32.size()];
      In.GPRs[FEXCore::X86State::REG_RCX] = EdgeI32[(Pick >> 14) % EdgeI32.size()];
    }
    if ((Pick & 4) == 0) {
      In.XMMs[0][0] = EdgeF32[(Pick >> 18) % EdgeF32.size()];
      In.XMMs[1][0] = EdgeF32[(Pick >> 22) % EdgeF32.size()];
    } else {
      In.XMMs[0][0] = SplitMix64(Rng);
      In.XMMs[1][0] = SplitMix64(Rng);
    }
    In.MemVal32 = static_cast<uint32_t>(SplitMix64(Rng));
  }

  // Make each PTEST flag independently depend on the high qword.
  for (uint64_t A : {0ULL, 1ULL << 63}) {
    for (uint64_t B : {0ULL, 1ULL << 63}) {
      GuestInputs In {};
      In.XMMs[0][1] = A;
      In.XMMs[1][1] = B;
      RandInputs.push_back(In);
    }
  }

  auto RunDifferentialBatch = [&](const FeatureConfig& Cfg, const SnippetCase* List, size_t Count, const fextl::vector<GuestInputs>& Inputs,
                                  bool DoubleInputs) {
    fextl::vector<fextl::vector<GuestSnapshot>> O0Results(Count);
    {
      JITEnv BaseEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/true);
      for (size_t s = 0; s < Count; ++s) {
        BaseEnv.LoadCode(*List[s].Code);
        O0Results[s].reserve(Inputs.size());
        for (const auto& RawIn : Inputs) {
          GuestInputs In = RawIn;
          if (DoubleInputs && List[s].IsDouble) {
            In.XMMs[0][0] = RawIn.XMMs[2][0];
            In.XMMs[1][0] = RawIn.XMMs[3][0];
          }
          O0Results[s].push_back(BaseEnv.RunLoaded(In, List[s].PointRsiToData));
        }
      }
    }
    {
      JITEnv OptEnv(Cfg, /*CaptureDisasm=*/false, /*DisableOpt=*/false);
      for (size_t s = 0; s < Count; ++s) {
        INFO("Config=" << Cfg.Name << " Snippet=" << List[s].Name);
        OptEnv.LoadCode(*List[s].Code);
        for (size_t k = 0; k < Inputs.size(); ++k) {
          GuestInputs In = Inputs[k];
          if (DoubleInputs && List[s].IsDouble) {
            In.XMMs[0][0] = Inputs[k].XMMs[2][0];
            In.XMMs[1][0] = Inputs[k].XMMs[3][0];
          }
          INFO("CaseIndex=" << k);
          const auto OptSnap = OptEnv.RunLoaded(In, List[s].PointRsiToData);
          CheckSnapshotsEqual(O0Results[s][k], OptSnap, List[s].FlagMask);
        }
      }
    }
  };

  for (const auto& Cfg : ExecConfigs) {
    // Full 7x7 = 49 NaN/+-0/+-inf edge-case matrix across all 35 FP snippets
    RunDifferentialBatch(Cfg, Snippets.data(), Snippets.size(), FpEdgeInputs, /*DoubleInputs=*/true);

    // 160 randomized + edge-case vectors across integer/branch/carry/FP snippets (including kAddNoCarryDeadBoth)
    const SnippetCase ExtraCarry {"AddNoCarryDeadBoth", &kAddNoCarryDeadBoth, false, false};
    RunDifferentialBatch(Cfg, IntAndMiscSnippets.data(), IntAndMiscSnippets.size(), RandInputs, /*DoubleInputs=*/false);
    RunDifferentialBatch(Cfg, &ExtraCarry, 1, RandInputs, /*DoubleInputs=*/false);

    // Also run all 160 randomized vectors on key Goal 1 + Goal 2 FP snippets
    const std::array<SnippetCase, 6> KeyFpSnippets {{
      {"UcomissCmovA", &kUcomissCmovA, false, false},
      {"UcomissAdcZero", &kUcomissAdcZero, false, false},
      {"UcomissMultiCmov", &kUcomissMultiCmov, false, false},
      {"UcomissCmovAndBranch", &kUcomissCmovAndBranch, false, false},
      {"FpSetABranchDeadAl", &kFpSetABranchDeadAl, false, false},
      {"FpSetBEBranchJz", &kFpSetBEBranchJz, true, false},
    }};
    RunDifferentialBatch(Cfg, KeyFpSnippets.data(), KeyFpSnippets.size(), RandInputs, /*DoubleInputs=*/false);
  }
}
#endif
