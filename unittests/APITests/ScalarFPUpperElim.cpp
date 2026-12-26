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
#include <cmath>
#include <cstdint>
#include <cstring>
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
    return {0, UINT64_MAX, true};
  }
};

bool QueryNativeHostSupportsAFP() {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Features = FEX::FetchHostFeatures(true);
  const bool SupportsAFP = Features.SupportsAFP;
  FEXCore::Config::Shutdown();
  return SupportsAFP;
}

uint32_t FloatBits(float V) {
  return std::bit_cast<uint32_t>(V);
}

uint64_t DoubleBits(double V) {
  return std::bit_cast<uint64_t>(V);
}

uint64_t PackLo32(float Low, uint32_t Upper32) {
  return (static_cast<uint64_t>(Upper32) << 32) | FloatBits(Low);
}

struct CompileInspectEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 4096;

  CompileInspectEnv(bool EnableAFP, bool EnableSVE256 = false, bool EnableRPRES = false) {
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
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = true;
    HostFeatures.SupportsAFP = EnableAFP;
    HostFeatures.SupportsRPRES = EnableAFP && EnableRPRES;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = EnableSVE256;
    HostFeatures.ProcessFeatures.SupportsSVE256 = EnableSVE256;
    HostFeatures.SVEVectorLengthInBytes = EnableSVE256 ? 32 : 0;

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

    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~CompileInspectEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      if (OwnedCallRetStack) {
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

  fextl::vector<fextl::string> Compile(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }
};

struct ExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* StackBuf {};
  uint8_t* DataBuf {};
  void* OwnedCallRetStack {};
  bool UsesSVE256 {false};
  uint64_t StopRIP {0};
  static constexpr size_t PageSize = 4096;
  static constexpr size_t StackBufSize = PageSize * 2;

  explicit ExecEnv(bool EnableAFP) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = EnableAFP;
    HostFeatures.SupportsRPRES = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;
    UsesSVE256 = HostFeatures.SupportsSVE256();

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

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    StackBuf =
      static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    REQUIRE(StackBuf != MAP_FAILED);
    REQUIRE(DataBuf != MAP_FAILED);
    std::memset(StackBuf, 0, StackBufSize);
    std::memset(DataBuf, 0, PageSize);

    // Place StopRIP inside a mapped page so native ARM64 SMC/code probes never fault on it.
    StopRIP = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 64);
    const auto SigCfg = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~ExecEnv() {
    if (DataBuf && DataBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataBuf, PageSize);
    }
    if (StackBuf && StackBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(StackBuf, StackBufSize);
    }
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, PageSize);
    }
    if (Thread) {
      if (OwnedCallRetStack) {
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

  void SetXMM(size_t Idx, uint64_t Lo, uint64_t Hi) {
    auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      State.xmm.avx.data[Idx][0] = Lo;
      State.xmm.avx.data[Idx][1] = Hi;
      State.xmm.avx.data[Idx][2] = 0;
      State.xmm.avx.data[Idx][3] = 0;
    } else {
      State.xmm.sse.data[Idx][0] = Lo;
      State.xmm.sse.data[Idx][1] = Hi;
    }
  }

  std::array<uint64_t, 2> GetXMM(size_t Idx) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      return {State.xmm.avx.data[Idx][0], State.xmm.avx.data[Idx][1]};
    }
    return {State.xmm.sse.data[Idx][0], State.xmm.sse.data[Idx][1]};
  }

  void Run(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), PageSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), PageSize);
    }
    std::memset(CodeBuf, 0xCC, PageSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());

    auto* Frame = Thread->CurrentFrame;
    uint64_t* RSP = reinterpret_cast<uint64_t*>(StackBuf + PageSize);
    *RSP = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(RSP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = reinterpret_cast<uint64_t>(CodeBuf);
    CTX->ExecuteThread(Thread);
  }
};

// Exact nasm-assembled x86-64 test sequences.
const fextl::vector<uint8_t> kFmodScalarChain {
  // movss xmm2, [rsi]; mulss xmm2, xmm0; addss xmm2, [rdi]; movss [rdi], xmm2; ret
  0xF3, 0x0F, 0x10, 0x16, 0xF3, 0x0F, 0x59, 0xD0, 0xF3, 0x0F, 0x58, 0x17, 0xF3, 0x0F, 0x11, 0x17, 0xC3};

const fextl::vector<uint8_t> kVfmadd213ssDeadUpper {// vfmadd213ss xmm0, xmm1, xmm2; vaddss xmm3, xmm3, xmm0; vxorps xmm0, xmm0, xmm0; ret
                                                    0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xC5, 0xE2, 0x58, 0xD8, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVfmadd132ssDeadUpper {// vfmadd132ss xmm0, xmm1, xmm2; vaddss xmm3, xmm3, xmm0; vxorps xmm0, xmm0, xmm0; ret
                                                    0xC4, 0xE2, 0x71, 0x99, 0xC2, 0xC5, 0xE2, 0x58, 0xD8, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVfmadd213sdDeadUpper {// vfmadd213sd xmm0, xmm1, xmm2; vaddsd xmm3, xmm3, xmm0; vxorpd xmm0, xmm0, xmm0; ret
                                                    0xC4, 0xE2, 0xF1, 0xA9, 0xC2, 0xC5, 0xE3, 0x58, 0xD8, 0xC5, 0xF9, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVfmadd132sdDeadUpper {// vfmadd132sd xmm0, xmm1, xmm2; vaddsd xmm3, xmm3, xmm0; vxorpd xmm0, xmm0, xmm0; ret
                                                    0xC4, 0xE2, 0xF1, 0x99, 0xC2, 0xC5, 0xE3, 0x58, 0xD8, 0xC5, 0xF9, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVfmadd213ssZeroInputs {// vmovss xmm0, [rsi]; vmovss xmm2, [rdx]; vfmadd213ss xmm0, xmm1, xmm2; ret
                                                     0xC5, 0xFA, 0x10, 0x06, 0xC5, 0xFA, 0x10, 0x12, 0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xC3};

const fextl::vector<uint8_t> kVfmadd213ssZeroUpperNonZeroAddend {// vmovss xmm0, [rsi]; vfmadd213ss xmm0, xmm1, xmm2; ret
                                                                 0xC5, 0xFA, 0x10, 0x06, 0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xC3};

const fextl::vector<uint8_t> kVfmadd213ssLiveChain {// vfmadd213ss xmm0, xmm1, xmm2; vfmadd213ss xmm0, xmm3, xmm4; ret
                                                    0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xC4, 0xE2, 0x61, 0xA9, 0xC4, 0xC3};

const fextl::vector<uint8_t> kVcvtsi2ssVmulssDeadUpper {
  // vcvtsi2ss xmm0, xmm1, eax; vmulss xmm0, xmm0, xmm2; vaddss xmm3, xmm3, xmm0; vxorps xmm0, xmm0, xmm0; ret
  0xC5, 0xF2, 0x2A, 0xC0, 0xC5, 0xFA, 0x59, 0xC2, 0xC5, 0xE2, 0x58, 0xD8, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVcvtsi2sdVmulsdDeadUpper {
  // vcvtsi2sd xmm0, xmm1, rax; vmulsd xmm0, xmm0, xmm2; vaddsd xmm3, xmm3, xmm0; vxorpd xmm0, xmm0, xmm0; ret
  0xC4, 0xE1, 0xF3, 0x2A, 0xC0, 0xC5, 0xFB, 0x59, 0xC2, 0xC5, 0xE3, 0x58, 0xD8, 0xC5, 0xF9, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVcvtss2sdDeadUpper {// vcvtss2sd xmm0, xmm1, xmm2; vaddsd xmm3, xmm3, xmm0; vxorpd xmm0, xmm0, xmm0; ret
                                                  0xC5, 0xF2, 0x5A, 0xC2, 0xC5, 0xE3, 0x58, 0xD8, 0xC5, 0xF9, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVcvtsd2ssDeadUpper {// vcvtsd2ss xmm0, xmm1, xmm2; vaddss xmm3, xmm3, xmm0; vxorps xmm0, xmm0, xmm0; ret
                                                  0xC5, 0xF3, 0x5A, 0xC2, 0xC5, 0xE2, 0x58, 0xD8, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVsqrtssDstEqSrc2DeadUpper {// vsqrtss xmm0, xmm1, xmm0; vmulss xmm3, xmm3, xmm0; vxorps xmm0, xmm0, xmm0; ret
                                                         0xC5, 0xF2, 0x51, 0xC0, 0xC5, 0xE2, 0x59, 0xD8, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVroundssDeadUpper {// vroundss xmm0, xmm1, xmm2, 0; vaddss xmm3, xmm3, xmm0; vxorps xmm0, xmm0, xmm0; ret
                                                 0xC4, 0xE3, 0x71, 0x0A, 0xC2, 0x00, 0xC5, 0xE2, 0x58, 0xD8, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kVxorpsAntiDepVcvtsi2ssDeadUpper {
  // vxorps xmm0, xmm0, xmm0; vcvtsi2ss xmm0, xmm0, eax; vaddss xmm3, xmm3, xmm0; vmovaps xmm0, xmm4; ret
  0xC5, 0xF8, 0x57, 0xC0, 0xC5, 0xFA, 0x2A, 0xC0, 0xC5, 0xE2, 0x58, 0xD8, 0xC5, 0xF8, 0x28, 0xC4, 0xC3};

const fextl::vector<uint8_t> kCmpssNeqDeadUpper {// cmpss xmm0, xmm1, 4; movd eax, xmm0; pxor xmm0, xmm0; ret
                                                 0xF3, 0x0F, 0xC2, 0xC1, 0x04, 0x66, 0x0F, 0x7E, 0xC0, 0x66, 0x0F, 0xEF, 0xC0, 0xC3};

const fextl::vector<uint8_t> kCmpssNeqZeroUpperLive {// movss xmm0, [rsi]; cmpss xmm0, xmm1, 4; ret
                                                     0xF3, 0x0F, 0x10, 0x06, 0xF3, 0x0F, 0xC2, 0xC1, 0x04, 0xC3};

const fextl::vector<uint8_t> kCmpssUnoZeroUpperLive {// movss xmm0, [rsi]; cmpss xmm0, xmm1, 3; ret
                                                     0xF3, 0x0F, 0x10, 0x06, 0xF3, 0x0F, 0xC2, 0xC1, 0x03, 0xC3};

const fextl::vector<uint8_t> kPreserveUpperMulAdd {// mulss xmm0, xmm1; addss xmm0, xmm2; ret
                                                   0xF3, 0x0F, 0x59, 0xC1, 0xF3, 0x0F, 0x58, 0xC2, 0xC3};

const fextl::vector<uint8_t> kPreserveUpperVfmadd213ssLive {// vfmadd213ss xmm0, xmm1, xmm2; ret
                                                            0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xC3};

const fextl::vector<uint8_t> kPreserveUpperVcvtsi2ssLive {// vcvtsi2ss xmm0, xmm1, eax; ret
                                                          0xC5, 0xF2, 0x2A, 0xC0, 0xC3};

const fextl::vector<uint8_t> kPreserveUpperVsqrtssLive {// vsqrtss xmm0, xmm1, xmm0; ret
                                                        0xC5, 0xF2, 0x51, 0xC0, 0xC3};

const fextl::vector<uint8_t> kPreserveUpperVroundssLive {// vroundss xmm0, xmm1, xmm2, 0; ret
                                                         0xC4, 0xE3, 0x71, 0x0A, 0xC2, 0x00, 0xC3};

const fextl::vector<uint8_t> kFaultBarrierMovssStore {// vfmadd213ss xmm0, xmm1, xmm2; movss [rdi], xmm0; vxorps xmm0, xmm0, xmm0; ret
                                                      0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xF3, 0x0F, 0x11, 0x07, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kFaultBarrierMovssLoad {// vfmadd213ss xmm0, xmm1, xmm2; movss xmm4, [rdi]; vxorps xmm0, xmm0, xmm0; ret
                                                     0xC4, 0xE2, 0x71, 0xA9, 0xC2, 0xF3, 0x0F, 0x10, 0x27, 0xC5, 0xF8, 0x57, 0xC0, 0xC3};

const fextl::vector<uint8_t> kMixedWidth64To32Live {// vfmadd213sd xmm0, xmm1, xmm2; vfmadd213ss xmm0, xmm3, xmm4; ret
                                                    0xC4, 0xE2, 0xF1, 0xA9, 0xC2, 0xC4, 0xE2, 0x61, 0xA9, 0xC4, 0xC3};

const fextl::vector<uint8_t> kCvtsi2ssAddssLive {// cvtsi2ss xmm0, eax; addss xmm0, xmm1; ret
                                                 0xF3, 0x0F, 0x2A, 0xC0, 0xF3, 0x0F, 0x58, 0xC1, 0xC3};
} // namespace

TEST_CASE("ScalarFPUpperElim - ARM64 disassembly checks across !AFP, FEAT_AFP, and SVE256") {
  RequireDisassembly();

  for (const bool EnableAFP : {false, true}) {
    CAPTURE(EnableAFP);
    CompileInspectEnv Env(EnableAFP);

    SECTION("FMOD scalar loop pattern emits zero lane inserts") {
      const auto Lines = Env.Compile(kFmodScalarChain);
      CHECK(CountContaining(Lines, "fmul ") == 1);
      CHECK(CountContaining(Lines, "fadd ") == 1);
      CHECK(CountContaining(Lines, ".s[0]") == 0);
      CHECK(CountContaining(Lines, ".16b") == 0);
    }

    SECTION("Dead-upper vfmadd213ss/132ss/213sd/132sd emit 1 fmadd and zero lane inserts") {
      for (const auto* Code : {&kVfmadd213ssDeadUpper, &kVfmadd132ssDeadUpper, &kVfmadd213sdDeadUpper, &kVfmadd132sdDeadUpper}) {
        const auto Lines = Env.Compile(*Code);
        CHECK(CountContaining(Lines, "fmadd ") == 1);
        CHECK(CountContaining(Lines, "v16.s[0]") == 0);
        CHECK(CountContaining(Lines, "v16.d[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
    }

    SECTION("Zero-upper vfmadd213ss inputs emit 1 fmadd with zero lane inserts") {
      const auto Lines = Env.Compile(kVfmadd213ssZeroInputs);
      CHECK(CountContaining(Lines, "fmadd ") == 1);
      CHECK(CountContaining(Lines, ".s[0]") == 0);
      CHECK(CountContaining(Lines, ".16b") == 0);
    }

    SECTION("Live vfmadd213ss with zero Upper and non-zero Addend MUST preserve zero upper on FEAT_AFP") {
      const auto Lines = Env.Compile(kVfmadd213ssZeroUpperNonZeroAddend);
      CHECK(CountContaining(Lines, "fmadd ") == 1);
      if (EnableAFP) {
        // Under FEAT_AFP, fmadd merges upper bits from Addend (v18), not Upper (v16).
        // Because Addend's upper bits are unknown/non-zero, the insert into v16 MUST stay.
        CHECK(CountContaining(Lines, "mov v16.s[0],") == 1);
      } else {
        // Without FEAT_AFP, scalar fmadd zeroes bits [127:32], matching Upper's proven zero upper bits.
        CHECK(CountContaining(Lines, ".s[0]") == 0);
      }
    }

    SECTION("Live chained vfmadd213ss defers insert to end of chain") {
      const auto Lines = Env.Compile(kVfmadd213ssLiveChain);
      CHECK(CountContaining(Lines, "fmadd ") == 2);
      CHECK(CountContaining(Lines, "mov v16.s[0],") == 1);
    }

    SECTION("Dead-upper unary scalar AVX ops eliminate upper-copy mov and lane insert") {
      {
        const auto Lines = Env.Compile(kVcvtsi2ssVmulssDeadUpper);
        CHECK(CountContaining(Lines, "scvtf ") == 1);
        CHECK(CountContaining(Lines, "fmul ") == 1);
        CHECK(CountContaining(Lines, "v16.s[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
      {
        const auto Lines = Env.Compile(kVcvtsi2sdVmulsdDeadUpper);
        CHECK(CountContaining(Lines, "scvtf ") == 1);
        CHECK(CountContaining(Lines, "fmul ") == 1);
        CHECK(CountContaining(Lines, "v16.d[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
      {
        const auto Lines = Env.Compile(kVcvtss2sdDeadUpper);
        CHECK(CountContaining(Lines, "fcvt ") == 1);
        CHECK(CountContaining(Lines, "v16.d[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
      {
        const auto Lines = Env.Compile(kVcvtsd2ssDeadUpper);
        CHECK(CountContaining(Lines, "fcvt ") == 1);
        CHECK(CountContaining(Lines, "v16.s[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
      {
        const auto Lines = Env.Compile(kVsqrtssDstEqSrc2DeadUpper);
        CHECK(CountContaining(Lines, "fsqrt ") == 1);
        CHECK(CountContaining(Lines, "v16.s[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
      {
        const auto Lines = Env.Compile(kVroundssDeadUpper);
        CHECK(CountContaining(Lines, "frintn ") == 1);
        CHECK(CountContaining(Lines, "v16.s[0]") == 0);
        CHECK(CountContaining(Lines, ".16b") == 0);
      }
    }

    SECTION("Dead-upper vxorps anti-dep before vcvtsi2ss eliminates zeroing movi") {
      const auto Lines = Env.Compile(kVxorpsAntiDepVcvtsi2ssDeadUpper);
      CHECK(CountContaining(Lines, "scvtf ") == 1);
      CHECK(CountContaining(Lines, "movi v16.2d, #0x0") == 0);
      CHECK(CountContaining(Lines, "v16.s[0]") == 0);
    }

    SECTION("Dead-upper cmpss NEQ emits direct fcmeq+mvn without lane insert") {
      const auto Lines = Env.Compile(kCmpssNeqDeadUpper);
      CHECK(CountContaining(Lines, "fcmeq ") == 1);
      CHECK(CountContaining(Lines, "mvn ") == 1);
      CHECK(CountContaining(Lines, "mov v16.s[0],") == 0);
    }

    SECTION("Live unary AVX ops with Dst != Upper MUST preserve Upper via mov v16.16b, v17.16b") {
      for (const auto* Code : {&kPreserveUpperVcvtsi2ssLive, &kPreserveUpperVsqrtssLive, &kPreserveUpperVroundssLive}) {
        const auto Lines = Env.Compile(*Code);
        CHECK(CountContaining(Lines, "mov v16.16b, v17.16b") == 1);
      }
    }

    SECTION("Faulting movss store/load mid-block forces architectural xmm0 merge before memory op") {
      auto FindXmm0ZeroWrite = [](const fextl::vector<fextl::string>& Lines) {
        if (auto Idx = FindFirstContaining(Lines, "movi v16.2d, #0x0"); Idx.has_value()) {
          return Idx;
        }
        return FindFirstContaining(Lines, "mov v16.16b, v");
      };
      {
        const auto Lines = Env.Compile(kFaultBarrierMovssStore);
        const auto InsIdx = FindFirstContaining(Lines, "mov v16.s[0],");
        const auto StrIdx = FindFirstContaining(Lines, "str s");
        const auto ZeroIdx = FindXmm0ZeroWrite(Lines);
        CAPTURE(Lines);
        REQUIRE(InsIdx.has_value());
        REQUIRE(StrIdx.has_value());
        REQUIRE(ZeroIdx.has_value());
        CHECK(*InsIdx < *StrIdx);
        CHECK(*StrIdx < *ZeroIdx);
      }
      {
        const auto Lines = Env.Compile(kFaultBarrierMovssLoad);
        CAPTURE(Lines);
        const auto InsIdx = FindFirstContaining(Lines, "mov v16.s[0],");
        const auto LdrIdx = FindFirstContaining(Lines, "ldr s");
        const auto ZeroIdx = FindXmm0ZeroWrite(Lines);
        REQUIRE(InsIdx.has_value());
        REQUIRE(LdrIdx.has_value());
        REQUIRE(ZeroIdx.has_value());
        CHECK(*InsIdx < *LdrIdx);
        CHECK(*LdrIdx < *ZeroIdx);
      }
    }

    SECTION("Mixed-width 64-bit to 32-bit live FMA chain keeps 64-bit merge for bits [63:32]") {
      const auto Lines = Env.Compile(kMixedWidth64To32Live);
      CHECK(CountContaining(Lines, "mov v16.d[0],") == 1);
      CHECK(CountContaining(Lines, "mov v16.s[0],") == 1);
    }
  }

  SECTION("SVE256 dead-upper elimination narrows TrulyDead scalar ops cleanly") {
    CompileInspectEnv Env(/*EnableAFP=*/true, /*EnableSVE256=*/true);
    const auto Lines = Env.Compile(kVsqrtssDstEqSrc2DeadUpper);
    CHECK(CountContaining(Lines, "fsqrt ") == 1);
    CHECK(CountContaining(Lines, "mov v16.16b, v17.16b") == 0);
    CHECK(CountContaining(Lines, "mov v16.s[0],") == 0);
  }
}

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64)
TEST_CASE("ScalarFPUpperElim - Bit-exact 128-bit execution for positive and negative soundness cases") {
  constexpr uint32_t kUpper32A = 0xDEAD'BEEFU;
  constexpr uint64_t kUpper64A = 0xCAFE'BABE'1234'5678ULL;
  constexpr uint32_t kUpper32B = 0x1122'3344U;
  constexpr uint64_t kUpper64B = 0x5566'7788'99AA'BBCCULL;
  constexpr uint32_t kUpper32C = 0xFEED'FACEU;
  constexpr uint64_t kUpper64C = 0x0123'4567'89AB'CDEFULL;

  [[maybe_unused]] const bool NativeHostAFP = QueryNativeHostSupportsAFP();
  // On x86 hosts under VIXL simulator, VIXL does not emulate FPCR.NEP == 1 merging on native scalar FP ops,
  // so only EnableAFP == false (and AFP tests whose architectural result does not depend on hardware NEP merging)
  // can validate full 128-bit upper preservation via execution; on native AFP ARM64 all AFP tests execute natively.
  const fextl::vector<bool> ExecutionAFPModes =
#if defined(VIXL_SIMULATOR)
    {false, true};
#else
    NativeHostAFP ? fextl::vector<bool> {false, true} : fextl::vector<bool> {false};
#endif

  for (const bool EnableAFP : ExecutionAFPModes) {
    CAPTURE(EnableAFP);
    const bool HardwareMergesNEP =
#if defined(VIXL_SIMULATOR)
      false;
#else
      EnableAFP && NativeHostAFP;
#endif
    ExecEnv Env(EnableAFP);
    auto* Frame = Env.Thread->CurrentFrame;

    SECTION("FMOD scalar chain computes exact lane 0 and zeroes upper 96 bits") {
      const float InVal = 3.25f;
      const float Scale = 2.5f;
      const float Acc = -1.75f;
      std::memcpy(Env.DataBuf + 0x00, &InVal, 4);
      std::memcpy(Env.DataBuf + 0x10, &Acc, 4);

      Env.SetXMM(0, PackLo32(Scale, kUpper32A), kUpper64A);
      Env.SetXMM(2, PackLo32(99.0f, kUpper32B), kUpper64B);
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x10);

      Env.Run(kFmodScalarChain);

      float Stored = 0.0f;
      std::memcpy(&Stored, Env.DataBuf + 0x10, 4);
      const float Expected = InVal * Scale + Acc;
      CHECK(FloatBits(Stored) == FloatBits(Expected));
      const auto Xmm2 = Env.GetXMM(2);
      CHECK(Xmm2[0] == static_cast<uint64_t>(FloatBits(Expected)));
      CHECK(Xmm2[1] == 0ULL);
    }

    SECTION("Dead-upper vfmadd213ss/132ss/213sd/132sd produce exact scalar results and overwrite xmm0") {
      // 213ss: xmm0 = xmm0 * xmm1 + xmm2 = 2.5 * 3.0 + 4.25 = 11.75; xmm3 += 11.75 -> 12.75
      Env.SetXMM(0, PackLo32(2.5f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(3.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(4.25f, kUpper32C), kUpper64C);
      Env.SetXMM(3, PackLo32(1.0f, kUpper32B), kUpper64B);
      Env.Run(kVfmadd213ssDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      const auto Xmm3_213 = Env.GetXMM(3);
      CHECK(static_cast<uint32_t>(Xmm3_213[0]) == FloatBits(12.75f));
      if (!EnableAFP || HardwareMergesNEP) {
        CHECK(Xmm3_213[0] == PackLo32(12.75f, kUpper32B));
        CHECK(Xmm3_213[1] == kUpper64B);
      }

      // 132ss: xmm0 = xmm0 * xmm2 + xmm1 = 2.5 * 4.25 + 3.0 = 13.625; xmm3 += 13.625 -> 14.625
      Env.SetXMM(0, PackLo32(2.5f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(3.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(4.25f, kUpper32C), kUpper64C);
      Env.SetXMM(3, PackLo32(1.0f, kUpper32B), kUpper64B);
      Env.Run(kVfmadd132ssDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(static_cast<uint32_t>(Env.GetXMM(3)[0]) == FloatBits(14.625f));

      // 213sd: xmm0 = 2.5 * 3.5 + 1.25 = 10.0; xmm3 += 10.0 -> 15.0
      Env.SetXMM(0, DoubleBits(2.5), kUpper64A);
      Env.SetXMM(1, DoubleBits(3.5), kUpper64B);
      Env.SetXMM(2, DoubleBits(1.25), kUpper64C);
      Env.SetXMM(3, DoubleBits(5.0), kUpper64B);
      Env.Run(kVfmadd213sdDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(Env.GetXMM(3)[0] == DoubleBits(15.0));
      if (!EnableAFP || HardwareMergesNEP) {
        CHECK(Env.GetXMM(3)[1] == kUpper64B);
      }

      // 132sd: xmm0 = 2.5 * 1.25 + 3.5 = 6.625; xmm3 += 6.625 -> 11.625
      Env.SetXMM(0, DoubleBits(2.5), kUpper64A);
      Env.SetXMM(1, DoubleBits(3.5), kUpper64B);
      Env.SetXMM(2, DoubleBits(1.25), kUpper64C);
      Env.SetXMM(3, DoubleBits(5.0), kUpper64B);
      Env.Run(kVfmadd132sdDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(Env.GetXMM(3)[0] == DoubleBits(11.625));
    }

    SECTION("Zero-upper vfmadd213ss inputs and zero-Upper/non-zero-Addend preserve exact zero upper bits") {
      const float A = 3.5f;
      const float C = 1.25f;
      std::memcpy(Env.DataBuf + 0x00, &A, 4);
      std::memcpy(Env.DataBuf + 0x10, &C, 4);
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x10);
      Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(2.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(99.0f, kUpper32C), kUpper64C);

      Env.Run(kVfmadd213ssZeroInputs);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {static_cast<uint64_t>(FloatBits(8.25f)), 0ULL});

      // Zero Upper (loaded via vmovss) with NON-ZERO Addend upper bits (xmm2 has kUpper32C/kUpper64C):
      // xmm0 upper 96 bits MUST remain strictly zero!
      Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(2.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(C, kUpper32C), kUpper64C);
      Env.Run(kVfmadd213ssZeroUpperNonZeroAddend);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {static_cast<uint64_t>(FloatBits(8.25f)), 0ULL});
    }

    SECTION("Dead-upper unary AVX ops (vcvtsi2ss/sd, vcvtss2sd, vcvtsd2ss, vsqrtss, vroundss, vxorps anti-dep) are bit-exact") {
      // vcvtsi2ss(-7) * 2.5f + 1.0f = -16.5f
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = static_cast<uint64_t>(static_cast<int64_t>(-7));
      Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(88.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(2.5f, kUpper32C), kUpper64C);
      Env.SetXMM(3, PackLo32(1.0f, kUpper32A), kUpper64A);
      Env.Run(kVcvtsi2ssVmulssDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(static_cast<uint32_t>(Env.GetXMM(3)[0]) == FloatBits(-16.5f));

      // vcvtsi2sd(42) * 0.5 + 3.0 = 24.0
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 42ULL;
      Env.SetXMM(2, DoubleBits(0.5), kUpper64C);
      Env.SetXMM(3, DoubleBits(3.0), kUpper64A);
      Env.Run(kVcvtsi2sdVmulsdDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(Env.GetXMM(3)[0] == DoubleBits(24.0));

      // vcvtss2sd(1.75f) + 2.25 = 4.0
      Env.SetXMM(2, PackLo32(1.75f, kUpper32C), kUpper64C);
      Env.SetXMM(3, DoubleBits(2.25), kUpper64A);
      Env.Run(kVcvtss2sdDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(Env.GetXMM(3)[0] == DoubleBits(4.0));

      // vcvtsd2ss(6.25) + 0.75f = 7.0f
      Env.SetXMM(2, DoubleBits(6.25), kUpper64C);
      Env.SetXMM(3, PackLo32(0.75f, kUpper32A), kUpper64A);
      Env.Run(kVcvtsd2ssDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(static_cast<uint32_t>(Env.GetXMM(3)[0]) == FloatBits(7.0f));

      // vsqrtss(9.0f) * 4.0f = 12.0f
      Env.SetXMM(0, PackLo32(9.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(99.0f, kUpper32B), kUpper64B);
      Env.SetXMM(3, PackLo32(4.0f, kUpper32C), kUpper64C);
      Env.Run(kVsqrtssDstEqSrc2DeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(static_cast<uint32_t>(Env.GetXMM(3)[0]) == FloatBits(12.0f));

      // vroundss(2.6f, nearest) + 1.0f = 4.0f
      Env.SetXMM(2, PackLo32(2.6f, kUpper32C), kUpper64C);
      Env.SetXMM(3, PackLo32(1.0f, kUpper32A), kUpper64A);
      Env.Run(kVroundssDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});
      CHECK(static_cast<uint32_t>(Env.GetXMM(3)[0]) == FloatBits(4.0f));

      // vxorps anti-dep + vcvtsi2ss(19) + vaddss(1.0f) + vmovaps xmm0, xmm4
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 19ULL;
      Env.SetXMM(3, PackLo32(1.0f, kUpper32A), kUpper64A);
      Env.SetXMM(4, PackLo32(5.5f, kUpper32C), kUpper64C);
      Env.Run(kVxorpsAntiDepVcvtsi2ssDeadUpper);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(5.5f, kUpper32C), kUpper64C});
      CHECK(static_cast<uint32_t>(Env.GetXMM(3)[0]) == FloatBits(20.0f));
    }

    SECTION("cmpss NEQ/UNO dead-upper and live zero-upper preserve exact upper bits (no 64-bit mvn leak)") {
      // Dead-upper cmpss NEQ: 1.0f != 2.0f -> 0xFFFFFFFF; 2.0f != 2.0f -> 0x00000000
      Env.SetXMM(0, PackLo32(1.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(2.0f, kUpper32B), kUpper64B);
      Env.Run(kCmpssNeqDeadUpper);
      CHECK(static_cast<uint32_t>(Frame->State.gregs[FEXCore::X86State::REG_RAX]) == 0xFFFF'FFFFU);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});

      // Live zero-upper cmpss NEQ: bits [127:32] MUST remain 0 (not 0xFFFFFFFF from 64-bit mvn!)
      const float One = 1.0f;
      std::memcpy(Env.DataBuf + 0x00, &One, 4);
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x00);
      Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(2.0f, kUpper32B), kUpper64B);
      Env.Run(kCmpssNeqZeroUpperLive);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0x0000'0000'FFFF'FFFFULL, 0ULL});

      // Live zero-upper cmpss UNO with NaN: bits [127:32] MUST remain 0!
      const float QuietNaN = std::bit_cast<float>(0x7FC0'0000U);
      std::memcpy(Env.DataBuf + 0x00, &QuietNaN, 4);
      Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(2.0f, kUpper32B), kUpper64B);
      Env.Run(kCmpssUnoZeroUpperLive);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0x0000'0000'FFFF'FFFFULL, 0ULL});
    }

    SECTION("NEGATIVE SOUNDNESS: Live non-zero upper bits MUST be preserved bit-for-bit") {
      // Live vfmadd213ss single + chained: explicit ins preserves upper bits on BOTH !AFP and AFP (even in VIXL).
      Env.SetXMM(0, PackLo32(2.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(3.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(5.0f, kUpper32C), kUpper64C);
      Env.Run(kPreserveUpperVfmadd213ssLive);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(11.0f, kUpper32A), kUpper64A});

      Env.SetXMM(0, PackLo32(2.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(3.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(5.0f, kUpper32C), kUpper64C);
      Env.SetXMM(3, PackLo32(4.0f, kUpper32B), kUpper64B);
      Env.SetXMM(4, PackLo32(1.5f, kUpper32C), kUpper64C);
      Env.Run(kVfmadd213ssLiveChain);
      // (2*3 + 5) * 4 + 1.5 = 45.5f
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(45.5f, kUpper32A), kUpper64A});

      // Mixed width 64-bit -> 32-bit FMA: bits [63:32] from 64-bit FMA result MUST be preserved!
      Env.SetXMM(0, DoubleBits(2.5), kUpper64A);
      Env.SetXMM(1, DoubleBits(3.5), kUpper64B);
      Env.SetXMM(2, DoubleBits(1.75), kUpper64C);
      Env.SetXMM(3, PackLo32(2.0f, kUpper32B), kUpper64B);
      Env.SetXMM(4, PackLo32(1.0f, kUpper32C), kUpper64C);
      Env.Run(kMixedWidth64To32Live);
      const uint64_t Fma64Bits = DoubleBits(2.5 * 3.5 + 1.75);
      const float LowAfter64 = std::bit_cast<float>(static_cast<uint32_t>(Fma64Bits));
      const float ExpectedLow32 = LowAfter64 * 2.0f + 1.0f;
      const uint64_t ExpectedLo64 = (Fma64Bits & 0xFFFF'FFFF'0000'0000ULL) | FloatBits(ExpectedLow32);
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {ExpectedLo64, kUpper64A});

      // Fault-barrier store executes cleanly on valid memory and preserves exact stored float.
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataBuf + 0x20);
      Env.SetXMM(0, PackLo32(2.0f, kUpper32A), kUpper64A);
      Env.SetXMM(1, PackLo32(3.0f, kUpper32B), kUpper64B);
      Env.SetXMM(2, PackLo32(5.0f, kUpper32C), kUpper64C);
      Env.Run(kFaultBarrierMovssStore);
      float Stored = 0.0f;
      std::memcpy(&Stored, Env.DataBuf + 0x20, 4);
      CHECK(FloatBits(Stored) == FloatBits(11.0f));
      CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {0ULL, 0ULL});

      // Hardware-NEP-dependent live ops: full 128-bit upper preservation on !AFP and real AFP ARM64.
      if (!EnableAFP || HardwareMergesNEP) {
        // mulss + addss preserve xmm0 upper 96 bits.
        Env.SetXMM(0, PackLo32(3.0f, kUpper32A), kUpper64A);
        Env.SetXMM(1, PackLo32(4.0f, kUpper32B), kUpper64B);
        Env.SetXMM(2, PackLo32(5.5f, kUpper32C), kUpper64C);
        Env.Run(kPreserveUpperMulAdd);
        CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(17.5f, kUpper32A), kUpper64A});

        // cvtsi2ss + addss live chain preserves xmm0 upper 96 bits.
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = 10ULL;
        Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
        Env.SetXMM(1, PackLo32(2.5f, kUpper32B), kUpper64B);
        Env.Run(kCvtsi2ssAddssLive);
        CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(12.5f, kUpper32A), kUpper64A});

        // vcvtsi2ss / vsqrtss / vroundss copy upper 96 bits from xmm1 (Upper), NOT xmm0!
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = 7ULL;
        Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
        Env.SetXMM(1, PackLo32(88.0f, kUpper32B), kUpper64B);
        Env.Run(kPreserveUpperVcvtsi2ssLive);
        CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(7.0f, kUpper32B), kUpper64B});

        Env.SetXMM(0, PackLo32(16.0f, kUpper32A), kUpper64A);
        Env.SetXMM(1, PackLo32(88.0f, kUpper32B), kUpper64B);
        Env.Run(kPreserveUpperVsqrtssLive);
        CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(4.0f, kUpper32B), kUpper64B});

        Env.SetXMM(0, PackLo32(99.0f, kUpper32A), kUpper64A);
        Env.SetXMM(1, PackLo32(88.0f, kUpper32B), kUpper64B);
        Env.SetXMM(2, PackLo32(3.6f, kUpper32C), kUpper64C);
        Env.Run(kPreserveUpperVroundssLive);
        CHECK(Env.GetXMM(0) == std::array<uint64_t, 2> {PackLo32(4.0f, kUpper32B), kUpper64B});
      }
    }
  }
}
#endif
