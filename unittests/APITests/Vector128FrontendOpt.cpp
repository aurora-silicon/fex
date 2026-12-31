// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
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
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

namespace {
using YmmVal = std::array<uint64_t, 4>;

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

struct ModeSpec {
  const char* Name;
  bool EnableSVE256 {false};
  bool EnableAFP {false};
  bool EnableDotProd {false};
  bool EnableI8MM {false};
};

FEXCore::HostFeatures ProbeNativeHostFeatures() {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  auto Features = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  return Features;
}

bool CanExecuteMode(const FEXCore::HostFeatures& Native, const ModeSpec& Mode) {
#ifdef VIXL_SIMULATOR
  (void)Native;
  (void)Mode;
  return true;
#else
  if (Mode.EnableSVE256 && !Native.SupportsSVE256()) {
    return false;
  }
  if (Mode.EnableAFP && !Native.SupportsAFP) {
    return false;
  }
  if (Mode.EnableDotProd && !Native.SupportsDotProd) {
    return false;
  }
  if (Mode.EnableI8MM && !Native.SupportsI8MM) {
    return false;
  }
  return true;
#endif
}

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  size_t PageSize {};
  size_t CodeBufSize {};
  size_t DataBufSize {};
  size_t StackBufSize {};
  size_t TotalRegionSize {};
  uint8_t* RegionBuf {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  bool UsesSVE256 {};
  bool DisasmEnabled {};
  std::optional<DisasmCapture> Capture;

  explicit JITEnv(const ModeSpec& Mode, bool EnableDisasm = false)
    : DisasmEnabled(EnableDisasm) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    CodeBufSize = PageSize * 4;
    DataBufSize = PageSize * 4;
    StackBufSize = PageSize * 2;
    TotalRegionSize = CodeBufSize + DataBufSize + StackBufSize;

    if (DisasmEnabled) {
      Capture.emplace();
    }

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (EnableDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.SupportsAFP = Mode.EnableAFP;
    HostFeatures.SupportsDotProd = Mode.EnableDotProd;
    HostFeatures.SupportsI8MM = Mode.EnableI8MM;
    if (Mode.EnableSVE256) {
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = true;
      HostFeatures.SVEVectorLengthInBytes = 32;
    } else {
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 0;
    }
    UsesSVE256 = HostFeatures.SupportsSVE256();

    void* Ptr = FEXCore::Allocator::mmap(nullptr, TotalRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Ptr != MAP_FAILED);
    RegionBuf = static_cast<uint8_t*>(Ptr);
    CodeBuf = RegionBuf;
    DataBuf = CodeBuf + CodeBufSize;
    StackBuf = DataBuf + DataBufSize;
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memset(DataBuf, 0, DataBufSize);
    std::memset(StackBuf, 0, StackBufSize);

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
    auto* CS = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CS, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CS, 0xF'FFFFU);
    CS->L = 1;
    CS->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CS);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    StopRIP = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 64);
    RegisterStopMapping();
  }

  ~JITEnv() {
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
    if (RegionBuf && RegionBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(RegionBuf, TotalRegionSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  void RegisterStopMapping() {
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    REQUIRE(SigCfg.ThreadStopHandlerAddressSpillSRA != 0);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(CodeBuf);
  }

  uint64_t DataAddr() const {
    return reinterpret_cast<uint64_t>(DataBuf);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), CodeBufSize);
    }
    RegisterStopMapping();
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
  }

  void CompileOnly(const fextl::vector<uint8_t>& Bytes) {
    LoadCode(Bytes);
    if (DisasmEnabled) {
      Capture->Compile(*CTX, Thread, CodeRIP(), 0);
    }
  }

  void SetYmm(uint32_t Reg, const YmmVal& Val) {
    auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      for (size_t i = 0; i < 4; ++i) {
        State.xmm.avx.data[Reg][i] = Val[i];
      }
    } else {
      State.xmm.sse.data[Reg][0] = Val[0];
      State.xmm.sse.data[Reg][1] = Val[1];
      State.avx_high[Reg][0] = Val[2];
      State.avx_high[Reg][1] = Val[3];
      Thread->CurrentFrame->AvxHighDirtyMask = 0xFFFF;
    }
  }

  YmmVal GetYmm(uint32_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      return {State.xmm.avx.data[Reg][0], State.xmm.avx.data[Reg][1], State.xmm.avx.data[Reg][2], State.xmm.avx.data[Reg][3]};
    }
    return {State.xmm.sse.data[Reg][0], State.xmm.sse.data[Reg][1], State.avx_high[Reg][0], State.avx_high[Reg][1]};
  }

  void SetMM(uint32_t Reg, uint64_t Val) {
    auto& State = Thread->CurrentFrame->State;
    State.mm[Reg][0] = Val;
    State.mm[Reg][1] = 0xFFFF;
  }

  uint64_t GetMM(uint32_t Reg) const {
    return Thread->CurrentFrame->State.mm[Reg][0];
  }

  void ResetRunState(uint64_t RDI = 0, uint64_t RSI = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.pf_raw = 1;
    Frame->State.af_raw = 0;
    Frame->State.AbridgedFTW = 0xFF;
    Frame->State.FCW = 0x037F;

    const uint64_t StackTop = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 256);
    std::memcpy(reinterpret_cast<void*>(StackTop), &StopRIP, sizeof(StopRIP));
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
  }

  void Execute() {
    CTX->ExecuteThread(Thread);
  }
};

// x86-64 encoders
uint8_t ModRMReg(uint8_t Reg, uint8_t RM) {
  return static_cast<uint8_t>(0xC0U | ((Reg & 7U) << 3) | (RM & 7U));
}

void AppendVEX3(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Vvvv, uint8_t Opcode, uint8_t ModRM, bool W = false) {
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(0xE0U | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>((W ? 0x80U : 0x00U) | ((~Vvvv & 0xFU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 3U)));
  Out.push_back(Opcode);
  Out.push_back(ModRM);
}

void AppendRet(fextl::vector<uint8_t>& Out) {
  Out.push_back(0xC3);
}

// ldmxcsr [rdi] / ldmxcsr [rsi]
void AppendLdmxcsrRdi(fextl::vector<uint8_t>& Out) {
  Out.push_back(0x0F);
  Out.push_back(0xAE);
  Out.push_back(0x17);
}

void AppendLdmxcsrRsi(fextl::vector<uint8_t>& Out) {
  Out.push_back(0x0F);
  Out.push_back(0xAE);
  Out.push_back(0x16);
}

// pushfq; pop rax
void AppendReadFlagsToRax(fextl::vector<uint8_t>& Out) {
  Out.push_back(0x9C);
  Out.push_back(0x58);
}

// movdqu [rdi + disp32], xmm
void AppendStoreXmmRdiDisp(fextl::vector<uint8_t>& Out, uint8_t Src, uint32_t Disp) {
  Out.push_back(0xF3);
  Out.push_back(0x0F);
  Out.push_back(0x7F);
  Out.push_back(static_cast<uint8_t>(0x87U | ((Src & 7U) << 3)));
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Disp >> (i * 8)) & 0xFFU));
  }
}

// vmovdqu [rdi + disp32], ymm
void AppendVStoreYmmRdiDisp(fextl::vector<uint8_t>& Out, uint8_t Src, uint32_t Disp) {
  AppendVEX3(Out, 1, 2, true, 0, 0x7F, static_cast<uint8_t>(0x87U | ((Src & 7U) << 3)));
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Disp >> (i * 8)) & 0xFFU));
  }
}

void AppendMovdqa(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x6F, ModRMReg(Dst, Src)});
}

void AppendPxor(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xEF, ModRMReg(Dst, Src)});
}

void AppendPcmpeqb(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x74, ModRMReg(Dst, Src)});
}

void AppendPcmpeqd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x76, ModRMReg(Dst, Src)});
}

void AppendPcmpgtd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x66, ModRMReg(Dst, Src)});
}

void AppendPsubd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xFA, ModRMReg(Dst, Src)});
}

void AppendPandn(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xDF, ModRMReg(Dst, Src)});
}

void AppendCmpps(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x0F, 0xC2, ModRMReg(Dst, Src), Imm});
}

void AppendCmppd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xC2, ModRMReg(Dst, Src), Imm});
}

void AppendMovmskps(fextl::vector<uint8_t>& Out, uint8_t GPR, uint8_t XMM) {
  Out.insert(Out.end(), {0x0F, 0x50, ModRMReg(GPR, XMM)});
}

void AppendMovmskpd(fextl::vector<uint8_t>& Out, uint8_t GPR, uint8_t XMM) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x50, ModRMReg(GPR, XMM)});
}

void AppendPmovmskbXmm(fextl::vector<uint8_t>& Out, uint8_t GPR, uint8_t XMM) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xD7, ModRMReg(GPR, XMM)});
}

void AppendPmovmskbMm(fextl::vector<uint8_t>& Out, uint8_t GPR, uint8_t MM) {
  Out.insert(Out.end(), {0x0F, 0xD7, ModRMReg(GPR, MM)});
}

void AppendVMovmskps(fextl::vector<uint8_t>& Out, bool L256, uint8_t GPR, uint8_t XMM) {
  AppendVEX3(Out, 1, 0, L256, 0, 0x50, ModRMReg(GPR, XMM));
}

void AppendVMovmskpd(fextl::vector<uint8_t>& Out, bool L256, uint8_t GPR, uint8_t XMM) {
  AppendVEX3(Out, 1, 1, L256, 0, 0x50, ModRMReg(GPR, XMM));
}

void AppendPshufd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x70, ModRMReg(Dst, Src), Imm});
}

void AppendVPshufd(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 1, L256, 0, 0x70, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVPermilpsImm(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, L256, 0, 0x04, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendPshuflw(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0xF2, 0x0F, 0x70, ModRMReg(Dst, Src), Imm});
}

void AppendVPshuflw(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 3, L256, 0, 0x70, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendPshufwMm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x0F, 0x70, ModRMReg(Dst, Src), Imm});
}

void AppendVCmpss(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 2, false, Src1, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVCmpsd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 3, false, Src1, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendDpps(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x3A, 0x40, ModRMReg(Dst, Src), Imm});
}

void AppendVDpps(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, L256, Src1, 0x40, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendDppd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x3A, 0x41, ModRMReg(Dst, Src), Imm});
}

void AppendVDppd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, false, Src1, 0x41, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendBlendps(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x3A, 0x0C, ModRMReg(Dst, Src), Imm});
}

void AppendVBlendps(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, L256, Src1, 0x0C, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendPblendw(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x3A, 0x0E, ModRMReg(Dst, Src), Imm});
}

void AppendVPblendw(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, L256, Src1, 0x0E, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendPsadbw(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xF6, ModRMReg(Dst, Src)});
}

void AppendVPsadbw(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0xF6, ModRMReg(Dst, Src2));
}

void AppendPmuludq(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xF4, ModRMReg(Dst, Src)});
}

void AppendPmuldq(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x38, 0x28, ModRMReg(Dst, Src)});
}

void AppendPtest(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x38, 0x17, ModRMReg(Dst, Src)});
}

void AppendVTestps(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 2, 1, L256, 0, 0x0E, ModRMReg(Dst, Src));
}

void AppendMovss(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0xF3, 0x0F, 0x10, ModRMReg(Dst, Src)});
}

void AppendVMovss(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 2, false, Src1, 0x10, ModRMReg(Dst, Src2));
}

void AppendInsertps(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x3A, 0x21, ModRMReg(Dst, Src), Imm});
}

void AppendPsrldImm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x72, ModRMReg(2, Dst), Imm});
}

void AppendPslldqImm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Imm) {
  Out.insert(Out.end(), {0x66, 0x0F, 0x73, ModRMReg(7, Dst), Imm});
}

void AppendVPermilpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Idx) {
  AppendVEX3(Out, 2, 1, L256, Src, 0x0C, ModRMReg(Dst, Idx));
}

void AppendVpdpbusd(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // VEX.128/256.66.0F38.W0 50 /r
  AppendVEX3(Out, 2, 1, L256, Src1, 0x50, ModRMReg(Dst, Src2), false);
}

void AppendVpdpbusds(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // VEX.128/256.66.0F38.W0 51 /r
  AppendVEX3(Out, 2, 1, L256, Src1, 0x51, ModRMReg(Dst, Src2), false);
}

void AppendMinps(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x0F, 0x5D, ModRMReg(Dst, Src)});
}

void AppendPmaddwdMm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x0F, 0xF5, ModRMReg(Dst, Src)});
}

void AppendPmaddwdMmMemRdiDisp(fextl::vector<uint8_t>& Out, uint8_t Dst, uint32_t Disp) {
  Out.insert(Out.end(), {0x0F, 0xF5, static_cast<uint8_t>(0x87U | ((Dst & 7U) << 3))});
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Disp >> (i * 8)) & 0xFFU));
  }
}

void AppendPmaddwdXmm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x66, 0x0F, 0xF5, ModRMReg(Dst, Src)});
}

void AppendVPmaddwd(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // VEX.128/256.66.0F.WIG F5 /r
  AppendVEX3(Out, 1, 1, L256, Src1, 0xF5, ModRMReg(Dst, Src2), false);
}

void AppendPadddMm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.insert(Out.end(), {0x0F, 0xFE, ModRMReg(Dst, Src)});
}

void AppendLoadYmmRsiDisp(fextl::vector<uint8_t>& Out, uint8_t Dst, uint32_t Disp) {
  // VEX.256.F3.0F.WIG 6F /r  (vmovdqu ymm, [rsi + disp32])
  const uint8_t Byte1 = static_cast<uint8_t>(0x61U | ((Dst < 8U) ? 0x80U : 0U));
  Out.insert(Out.end(), {0xC4, Byte1, 0x7E, 0x6F, static_cast<uint8_t>(0x86U | ((Dst & 7U) << 3))});
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Disp >> (i * 8)) & 0xFFU));
  }
}

void AppendStoreYmmRsiDisp(fextl::vector<uint8_t>& Out, uint8_t Src, uint32_t Disp) {
  // VEX.256.F3.0F.WIG 7F /r  (vmovdqu [rsi + disp32], ymm)
  const uint8_t Byte1 = static_cast<uint8_t>(0x61U | ((Src < 8U) ? 0x80U : 0U));
  Out.insert(Out.end(), {0xC4, Byte1, 0x7E, 0x7F, static_cast<uint8_t>(0x86U | ((Src & 7U) << 3))});
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Disp >> (i * 8)) & 0xFFU));
  }
}

void AppendVPadddYmm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // VEX.256.66.0F.WIG FE /r
  const uint8_t Byte1 = static_cast<uint8_t>(0x41U | ((Dst < 8U) ? 0x80U : 0U) | ((Src2 < 8U) ? 0x20U : 0U));
  const uint8_t Byte2 = static_cast<uint8_t>(0x05U | ((~Src1 & 0xFU) << 3));
  Out.insert(Out.end(), {0xC4, Byte1, Byte2, 0xFE, ModRMReg(Dst, Src2)});
}

void AppendPmaddubswXmm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  const uint8_t Rex = static_cast<uint8_t>(0x40U | ((Dst >= 8U) ? 4U : 0U) | ((Src >= 8U) ? 1U : 0U));
  if (Rex != 0x40U) {
    Out.push_back(Rex);
  }
  Out.insert(Out.end(), {0x0F, 0x38, 0x04, ModRMReg(Dst, Src)});
}

void AppendStoreMmRdiDisp(fextl::vector<uint8_t>& Out, uint8_t Src, uint32_t Disp) {
  Out.insert(Out.end(), {0x0F, 0x7F, static_cast<uint8_t>(0x87U | ((Src & 7U) << 3))});
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Disp >> (i * 8)) & 0xFFU));
  }
}

void AppendMovq2dq(fextl::vector<uint8_t>& Out, uint8_t XmmDst, uint8_t MmSrc) {
  Out.insert(Out.end(), {0xF3, 0x0F, 0xD6, ModRMReg(XmmDst, MmSrc)});
}

uint64_t PackI16x4(int16_t L0, int16_t L1, int16_t L2, int16_t L3) {
  return static_cast<uint64_t>(static_cast<uint16_t>(L0)) | (static_cast<uint64_t>(static_cast<uint16_t>(L1)) << 16) |
         (static_cast<uint64_t>(static_cast<uint16_t>(L2)) << 32) | (static_cast<uint64_t>(static_cast<uint16_t>(L3)) << 48);
}

uint64_t RefPmaddwd64(uint64_t A, uint64_t B) {
  auto Lane16 = [](uint64_t V, unsigned Idx) -> int64_t {
    return static_cast<int16_t>((V >> (Idx * 16U)) & 0xFFFFU);
  };
  const uint32_t Lo = static_cast<uint32_t>(Lane16(A, 0) * Lane16(B, 0) + Lane16(A, 1) * Lane16(B, 1));
  const uint32_t Hi = static_cast<uint32_t>(Lane16(A, 2) * Lane16(B, 2) + Lane16(A, 3) * Lane16(B, 3));
  return static_cast<uint64_t>(Lo) | (static_cast<uint64_t>(Hi) << 32);
}

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

uint32_t F32Bits(float F) {
  return std::bit_cast<uint32_t>(F);
}

float BitsToF32(uint32_t U) {
  return std::bit_cast<float>(U);
}

uint64_t F64Bits(double D) {
  return std::bit_cast<uint64_t>(D);
}

double BitsToF64(uint64_t U) {
  return std::bit_cast<double>(U);
}

YmmVal PackF32x4(uint32_t L0, uint32_t L1, uint32_t L2, uint32_t L3, uint64_t Hi0 = 0, uint64_t Hi1 = 0) {
  return {
    static_cast<uint64_t>(L0) | (static_cast<uint64_t>(L1) << 32),
    static_cast<uint64_t>(L2) | (static_cast<uint64_t>(L3) << 32),
    Hi0,
    Hi1,
  };
}

std::array<uint32_t, 4> UnpackU32x4(const YmmVal& V) {
  return {
    static_cast<uint32_t>(V[0] & 0xFFFF'FFFFU),
    static_cast<uint32_t>(V[0] >> 32),
    static_cast<uint32_t>(V[1] & 0xFFFF'FFFFU),
    static_cast<uint32_t>(V[1] >> 32),
  };
}

} // namespace

TEST_CASE("Vector128FrontendOpt: MOVMSK fast lowering and canonical mask elision", "[Vector128FrontendOpt]") {
  const auto Native = ProbeNativeHostFeatures();

  SECTION("Disassembly checks on AdvSIMD") {
    RequireDisassembly();
    JITEnv Env({.Name = "AdvSIMD"}, true);

    // General movmskps: cmlt + shrn + bfi + ubfx (no ushr/addv/tbl)
    {
      fextl::vector<uint8_t> Code;
      AppendMovmskps(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "shrn") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "bfi") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "ubfx") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "addv") == 0);
    }

    // Canonical mask chain: cmpps + movmskps elides cmlt completely
    {
      fextl::vector<uint8_t> Code;
      AppendCmpps(Code, 0, 1, 1);
      AppendMovmskps(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "cmlt") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "shrn") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "ubfx") >= 1);
    }

    // Canonical mask chain: cmppd + movmskpd uses uzp2 + ubfx without cmlt/ushr
    {
      fextl::vector<uint8_t> Code;
      AppendCmppd(Code, 0, 1, 1);
      AppendMovmskpd(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "cmlt") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "uzp2") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "ubfx") >= 1);
    }

    // Known-zero and known-all-ones constant fold
    {
      fextl::vector<uint8_t> Code;
      AppendPxor(Code, 0, 0);
      AppendMovmskps(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "shrn") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "cmlt") == 0);
    }
    {
      fextl::vector<uint8_t> Code;
      AppendPcmpeqd(Code, 0, 0);
      AppendMovmskps(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "shrn") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "cmlt") == 0);
    }

    // MMX 64-bit pmovmskb uses addv
    {
      fextl::vector<uint8_t> Code;
      AppendPmovmskbMm(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "addv") >= 1);
    }
  }

  SECTION("Execution across AdvSIMD and SVE256") {
    const std::array<ModeSpec, 2> Modes {{
      {.Name = "AdvSIMD", .EnableSVE256 = false},
      {.Name = "SVE256", .EnableSVE256 = true},
    }};
    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      JITEnv Env(Mode);

      // All 16 sign combos for movmskps & vmovmskps
      {
        fextl::vector<uint8_t> Code;
        AppendMovmskps(Code, 0, 0);
        AppendVMovmskps(Code, false, 1, 0);
        AppendRet(Code);
        Env.LoadCode(Code);

        constexpr uint32_t NegVals[4] = {0x8000'0000U, 0xFFFF'FFFFU, 0xFF80'0000U, 0xBF80'0000U};
        constexpr uint32_t PosVals[4] = {0x0000'0000U, 0x7FC0'1234U, 0x7F80'0000U, 0x3F80'0000U};
        for (uint32_t Mask = 0; Mask < 16; ++Mask) {
          Env.ResetRunState();
          Env.SetYmm(0, PackF32x4((Mask & 1) ? NegVals[0] : PosVals[0], (Mask & 2) ? NegVals[1] : PosVals[1],
                                  (Mask & 4) ? NegVals[2] : PosVals[2], (Mask & 8) ? NegVals[3] : PosVals[3]));
          Env.Execute();
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == Mask);
        }
      }

      // Canonical mask cmpps + movmskps and cmppd + movmskpd
      {
        fextl::vector<uint8_t> Code;
        AppendCmpps(Code, 0, 1, 1);
        AppendMovmskps(Code, 0, 0);
        AppendCmppd(Code, 2, 3, 1);
        AppendMovmskpd(Code, 1, 2);
        AppendRet(Code);
        Env.LoadCode(Code);

        for (uint32_t Mask = 0; Mask < 16; ++Mask) {
          Env.ResetRunState();
          Env.SetYmm(0, PackF32x4((Mask & 1) ? F32Bits(-1.0f) : F32Bits(2.0f), (Mask & 2) ? F32Bits(-1.0f) : F32Bits(2.0f),
                                  (Mask & 4) ? F32Bits(-1.0f) : F32Bits(2.0f), (Mask & 8) ? F32Bits(-1.0f) : F32Bits(2.0f)));
          Env.SetYmm(1, PackF32x4(F32Bits(0.0f), F32Bits(0.0f), F32Bits(0.0f), F32Bits(0.0f)));
          const uint32_t DMask = Mask & 3U;
          Env.SetYmm(2, {F64Bits((DMask & 1) ? -1.0 : 2.0), F64Bits((DMask & 2) ? -1.0 : 2.0), 0, 0});
          Env.SetYmm(3, {F64Bits(0.0), F64Bits(0.0), 0, 0});
          Env.Execute();
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == DMask);
        }
      }

      // 256-bit vmovmskpd (all 16 sign combos)
      {
        fextl::vector<uint8_t> Code;
        AppendVMovmskpd(Code, true, 0, 0);
        AppendRet(Code);
        Env.LoadCode(Code);
        for (uint32_t Mask = 0; Mask < 16; ++Mask) {
          Env.ResetRunState();
          Env.SetYmm(0, {
                          (Mask & 1) ? 0x8000'0000'0000'0000ULL : 0x0000'0000'0000'0000ULL,
                          (Mask & 2) ? 0xBFF0'0000'0000'0000ULL : 0x3FF0'0000'0000'0000ULL,
                          (Mask & 4) ? 0xFFF8'0000'0000'0001ULL : 0x7FF8'0000'0000'0001ULL,
                          (Mask & 8) ? 0xFFF0'0000'0000'0000ULL : 0x7FF0'0000'0000'0000ULL,
                        });
          Env.Execute();
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Mask);
        }
      }

      // Known-zero & known-all-ones folds (movmskps, movmskpd, pmovmskb)
      {
        fextl::vector<uint8_t> Code;
        AppendPxor(Code, 0, 0);
        AppendMovmskps(Code, 0, 0); // eax = 0
        AppendPcmpeqd(Code, 1, 1);
        AppendMovmskps(Code, 1, 1);    // ecx = 0xF
        AppendMovmskpd(Code, 2, 1);    // edx = 0x3
        AppendPmovmskbXmm(Code, 3, 1); // ebx = 0xFFFF
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.Execute();
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0U);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0xFU);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x3U);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == 0xFFFFU);
      }

      // MMX 64-bit pmovmskb
      {
        fextl::vector<uint8_t> Code;
        AppendPmovmskbMm(Code, 0, 0);
        AppendRet(Code);
        Env.LoadCode(Code);
        const std::array<std::pair<uint64_t, uint64_t>, 5> Cases {{
          {0x0000'0000'0000'0000ULL, 0x00U},
          {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFU},
          {0x807F'807F'807F'807FULL, 0xAAU},
          {0x7F80'7F80'7F80'7F80ULL, 0x55U},
          {0x8001'7F00'FF80'007FULL, 0x8CU},
        }};
        for (const auto& [In, Exp] : Cases) {
          Env.ResetRunState();
          Env.SetMM(0, In);
          Env.Execute();
          CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Exp);
        }
      }
    }
  }
}

TEST_CASE("Vector128FrontendOpt: PSHUFD/VPSHUFD/VPERMILPS exhaustive 256-mask table and PSHUFLW/PSHUFW", "[Vector128FrontendOpt]") {
  const auto Native = ProbeNativeHostFeatures();

  SECTION("Disassembly checks on AdvSIMD") {
    RequireDisassembly();
    JITEnv Env({.Name = "AdvSIMD"}, true);

    // 1-op PSHUFD/VPSHUFD masks emit zero tbl
    for (uint8_t Imm : {uint8_t {0x00}, uint8_t {0x39}, uint8_t {0x4E}, uint8_t {0x88}, uint8_t {0xB1}, uint8_t {0xDD}}) {
      fextl::vector<uint8_t> Code;
      AppendPshufd(Code, 0, 1, Imm);
      AppendRet(Code);
      Env.CompileOnly(Code);
      INFO("1-op pshufd imm=" << static_cast<int>(Imm));
      CHECK(CountContaining(Env.Capture->Lines, "tbl") == 0);
    }

    // General multi-op PSHUFD/VPSHUFD masks stay on LICM-hoistable single-insn tbl (no 2/3-op register expansion)
    for (uint8_t Imm : {uint8_t {0x36}, uint8_t {0x4B}, uint8_t {0x78}, uint8_t {0x6C}, uint8_t {0x81}, uint8_t {0x8D}, uint8_t {0xC6},
                        uint8_t {0x01}, uint8_t {0x9E}, uint8_t {0xB4}, uint8_t {0xD2}, uint8_t {0xE1}}) {
      fextl::vector<uint8_t> Code;
      AppendPshufd(Code, 0, 1, Imm);
      AppendRet(Code);
      Env.CompileOnly(Code);
      INFO("tbl pshufd imm=" << static_cast<int>(Imm));
      CHECK(CountContaining(Env.Capture->Lines, "tbl") >= 1);
    }

    for (uint8_t Imm : {uint8_t {0x4B}, uint8_t {0x78}, uint8_t {0x6C}, uint8_t {0x8D}, uint8_t {0xC6}, uint8_t {0x9E}, uint8_t {0xD2}}) {
      fextl::vector<uint8_t> Code;
      AppendVPshufd(Code, false, 0, 1, Imm);
      AppendRet(Code);
      Env.CompileOnly(Code);
      INFO("tbl vpshufd imm=" << static_cast<int>(Imm));
      CHECK(CountContaining(Env.Capture->Lines, "tbl") >= 1);
    }

    // 64-bit MMX PSHUFW emits 1-op uzp1/uzp2/ext with zero tbl for 0x88/0xDD/0x39/0x93,
    // while 128-bit PSHUFLW keeps LICM-hoistable single-insn tbl instead of 2-op perm+ins.
    for (uint8_t Imm : {uint8_t {0x88}, uint8_t {0xDD}, uint8_t {0x39}, uint8_t {0x93}}) {
      {
        fextl::vector<uint8_t> Code;
        AppendPshufwMm(Code, 0, 0, Imm);
        AppendRet(Code);
        Env.CompileOnly(Code);
        INFO("mmx pshufw imm=" << static_cast<int>(Imm));
        CHECK(CountContaining(Env.Capture->Lines, "tbl") == 0);
      }
      {
        fextl::vector<uint8_t> Code;
        AppendPshuflw(Code, 0, 0, Imm);
        AppendRet(Code);
        Env.CompileOnly(Code);
        INFO("128-bit pshuflw imm=" << static_cast<int>(Imm));
        CHECK(CountContaining(Env.Capture->Lines, "tbl") >= 1);
      }
    }
  }

  SECTION("Exhaustive 256-mask execution for PSHUFD, VPSHUFD, VPERMILPS and PSHUFLW") {
    const std::array<ModeSpec, 2> Modes {{
      {.Name = "AdvSIMD", .EnableSVE256 = false},
      {.Name = "SVE256", .EnableSVE256 = true},
    }};
    constexpr std::array<uint32_t, 4> SrcLanes {0x1122'3344U, 0x5566'7788U, 0x99AA'BBCCU, 0xDDEE'FF01U};
    const YmmVal SrcVec = PackF32x4(SrcLanes[0], SrcLanes[1], SrcLanes[2], SrcLanes[3], 0xCAFE'BABE'DEAD'BEEFULL, 0x0123'4567'89AB'CDEFULL);

    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      JITEnv Env(Mode);

      // Batch 16 immediates per compiled block (16 blocks = all 256 immediates) for fast execution
      for (uint32_t Base = 0; Base < 256; Base += 16) {
        fextl::vector<uint8_t> Code;
        for (uint32_t K = 0; K < 16; ++K) {
          const uint8_t Imm = static_cast<uint8_t>(Base + K);
          // 1. vpshufd xmm2, xmm0, imm (Dest != Src)
          AppendVPshufd(Code, false, 2, 0, Imm);
          AppendStoreXmmRdiDisp(Code, 2, (K * 3 + 0) * 16);
          // 2. pshufd xmm3, xmm3, imm (Dest == Src) after copying xmm0 -> xmm3 via vpshufd $0xE4
          AppendVPshufd(Code, false, 3, 0, 0xE4);
          AppendPshufd(Code, 3, 3, Imm);
          AppendStoreXmmRdiDisp(Code, 3, (K * 3 + 1) * 16);
          // 3. vpermilps xmm4, xmm0, imm
          AppendVPermilpsImm(Code, false, 4, 0, Imm);
          AppendStoreXmmRdiDisp(Code, 4, (K * 3 + 2) * 16);
        }
        AppendRet(Code);
        Env.LoadCode(Code);
        std::memset(Env.DataBuf, 0, 16 * 3 * 16);
        Env.ResetRunState(Env.DataAddr());
        Env.SetYmm(0, SrcVec);
        Env.Execute();

        for (uint32_t K = 0; K < 16; ++K) {
          const uint8_t Imm = static_cast<uint8_t>(Base + K);
          const std::array<uint32_t, 4> Expected {
            SrcLanes[(Imm >> 0) & 3U],
            SrcLanes[(Imm >> 2) & 3U],
            SrcLanes[(Imm >> 4) & 3U],
            SrcLanes[(Imm >> 6) & 3U],
          };
          for (uint32_t Variant = 0; Variant < 3; ++Variant) {
            std::array<uint32_t, 4> Got {};
            std::memcpy(Got.data(), Env.DataBuf + (K * 3 + Variant) * 16, 16);
            INFO("Mode=" << Mode.Name << " Imm=" << static_cast<int>(Imm) << " Variant=" << Variant);
            CHECK(Got == Expected);
          }
        }
      }

      // PSHUFLW / VPSHUFLW / MMX PSHUFW for the 4 newly-added low-lane patterns
      const YmmVal WordSrc {0x3333'2222'1111'0000ULL, 0x7777'6666'5555'4444ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'1234'5678ULL};
      const std::array<std::pair<uint8_t, uint64_t>, 4> WordCases {{
        {0x88, 0x2222'0000'2222'0000ULL},
        {0xDD, 0x3333'1111'3333'1111ULL},
        {0x39, 0x0000'3333'2222'1111ULL},
        {0x93, 0x2222'1111'0000'3333ULL},
      }};
      for (const auto& [Imm, ExpLow] : WordCases) {
        fextl::vector<uint8_t> Code;
        AppendPshuflw(Code, 0, 0, Imm);
        AppendVPshuflw(Code, false, 2, 1, Imm);
        AppendPshufwMm(Code, 0, 0, Imm);
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, WordSrc);
        Env.SetYmm(1, WordSrc);
        Env.SetYmm(2, WordSrc);
        Env.SetMM(0, WordSrc[0]);
        Env.Execute();

        const auto GotSse = Env.GetYmm(0);
        CHECK(GotSse[0] == ExpLow);
        CHECK(GotSse[1] == WordSrc[1]);

        const auto GotVex = Env.GetYmm(2);
        CHECK(GotVex[0] == ExpLow);
        CHECK(GotVex[1] == WordSrc[1]);
        CHECK(GotVex[2] == 0ULL);
        CHECK(GotVex[3] == 0ULL);

        CHECK(Env.GetMM(0) == ExpLow);
      }
    }
  }
}

TEST_CASE("Vector128FrontendOpt: Scalar CMPSS/CMPSD EQ_UQ/NEQ_OQ/FALSE lowering", "[Vector128FrontendOpt]") {
  const auto Native = ProbeNativeHostFeatures();

  SECTION("Disassembly checks on AdvSIMD and SVE256") {
    RequireDisassembly();
    for (bool SVE256 : {false, true}) {
      JITEnv Env({.Name = SVE256 ? "SVE256" : "AdvSIMD", .EnableSVE256 = SVE256}, true);
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpss(Code, 0, 1, 2, 0x0C); // NEQ_OQ
        AppendRet(Code);
        Env.CompileOnly(Code);
        CHECK(CountContaining(Env.Capture->Lines, "fcmgt") >= 2);
        CHECK(CountContaining(Env.Capture->Lines, "fcmeq") == 0);
      }
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpsd(Code, 0, 1, 2, 0x08); // EQ_UQ
        AppendRet(Code);
        Env.CompileOnly(Code);
        CHECK(CountContaining(Env.Capture->Lines, "fcmgt") >= 2);
        CHECK(CountContaining(Env.Capture->Lines, "fcmeq") == 0);
      }
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpss(Code, 0, 1, 2, 0x0B); // FALSE_OQ
        AppendRet(Code);
        Env.CompileOnly(Code);
        CHECK(CountContaining(Env.Capture->Lines, "fcmgt") == 0);
        CHECK(CountContaining(Env.Capture->Lines, "fcmeq") == 0);
      }
    }
  }

  SECTION("Execution across AdvSIMD, SVE256, and AFP with special IEEE-754 values") {
    const std::array<ModeSpec, 3> Modes {{
      {.Name = "AdvSIMD", .EnableSVE256 = false, .EnableAFP = false},
      {.Name = "SVE256", .EnableSVE256 = true, .EnableAFP = false},
      {.Name = "AdvSIMD+AFP", .EnableSVE256 = false, .EnableAFP = true},
    }};
    const std::array<uint32_t, 8> F32Vals {
      0x0000'0000U, 0x8000'0000U, F32Bits(1.0f), F32Bits(-1.0f), 0x7F80'0000U, 0xFF80'0000U, 0x7FC0'1234U, 0x0000'0001U,
    };
    const std::array<uint64_t, 8> F64Vals {
      0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, F64Bits(1.0), F64Bits(-1.0), 0x7FF0'0000'0000'0000ULL, 0xFFF0'0000'0000'0000ULL,
      0x7FF8'0000'0000'1234ULL, 0x0000'0000'0000'0001ULL,
    };

    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      JITEnv Env(Mode);

      fextl::vector<uint8_t> Code;
      AppendLdmxcsrRdi(Code);
      AppendVCmpss(Code, 3, 0, 1, 0x08); // EQ_UQ
      AppendVCmpss(Code, 4, 0, 1, 0x0C); // NEQ_OQ
      AppendVCmpss(Code, 5, 0, 1, 0x0B); // FALSE_OQ
      AppendVCmpsd(Code, 6, 2, 7, 0x18); // EQ_US
      AppendVCmpsd(Code, 2, 2, 7, 0x1C); // NEQ_OS
      AppendLdmxcsrRsi(Code);
      AppendRet(Code);
      Env.LoadCode(Code);

      for (uint32_t Mxcsr : {0x1F80U, 0x1FC0U, 0x9FC0U}) {
        const uint32_t DefaultMxcsr = 0x1F80U;
        std::memcpy(Env.DataBuf, &Mxcsr, sizeof(Mxcsr));
        std::memcpy(Env.DataBuf + 16, &DefaultMxcsr, sizeof(DefaultMxcsr));

        for (size_t i = 0; i < F32Vals.size(); ++i) {
          for (size_t j = 0; j < F32Vals.size(); ++j) {
            Env.ResetRunState(Env.DataAddr(), Env.DataAddr() + 16);
            Env.SetYmm(0, PackF32x4(F32Vals[i], 0x1111'1111U, 0x2222'2222U, 0x3333'3333U, 0xAAAAULL, 0xBBBBULL));
            Env.SetYmm(1, PackF32x4(F32Vals[j], 0x4444'4444U, 0x5555'5555U, 0x6666'6666U, 0xCCCCULL, 0xDDDDULL));
            Env.SetYmm(2, {F64Vals[i], 0x9999'8888'7777'6666ULL, 0x1234ULL, 0x5678ULL});
            Env.SetYmm(7, {F64Vals[j], 0x5555'4444'3333'2222ULL, 0x9ABCULL, 0xDEF0ULL});
            Env.Execute();

#if defined(VIXL_SIMULATOR)
            // VIXL simulator does not model FPCR.FZ / FPCR.FIZ input subnormal flushing.
            const bool FlushInputDenorms = false;
#else
            // MXCSR.DAZ (bit 6) maps to FPCR.FIZ when FEAT_AFP is enabled (FPCR.AH=1);
            // without FEAT_AFP (FPCR.AH=0), MXCSR.FTZ (bit 15) sets FPCR.FZ which flushes both input and output subnormals.
            const bool FlushInputDenorms = Mode.EnableAFP ? ((Mxcsr & 0x0040U) != 0) : ((Mxcsr & 0x8000U) != 0);
#endif
            const auto NormF32 = [&](uint32_t U) {
              return (FlushInputDenorms && U == 0x0000'0001U) ? 0.0f : BitsToF32(U);
            };
            const auto NormF64 = [&](uint64_t U) {
              return (FlushInputDenorms && U == 0x0000'0000'0000'0001ULL) ? 0.0 : BitsToF64(U);
            };

            const float A32 = NormF32(F32Vals[i]);
            const float B32 = NormF32(F32Vals[j]);
            const bool Nan32 = std::isnan(A32) || std::isnan(B32);
            const uint32_t ExpEq32 = (Nan32 || A32 == B32) ? 0xFFFF'FFFFU : 0U;
            const uint32_t ExpNeq32 = (!Nan32 && A32 != B32) ? 0xFFFF'FFFFU : 0U;

            const auto R3 = Env.GetYmm(3);
            const auto R4 = Env.GetYmm(4);
            const auto R5 = Env.GetYmm(5);
            CHECK(UnpackU32x4(R3) == std::array<uint32_t, 4> {ExpEq32, 0x1111'1111U, 0x2222'2222U, 0x3333'3333U});
            CHECK(UnpackU32x4(R4) == std::array<uint32_t, 4> {ExpNeq32, 0x1111'1111U, 0x2222'2222U, 0x3333'3333U});
            CHECK(UnpackU32x4(R5) == std::array<uint32_t, 4> {0U, 0x1111'1111U, 0x2222'2222U, 0x3333'3333U});
            CHECK(R3[2] == 0ULL);
            CHECK(R3[3] == 0ULL);

            const double A64 = NormF64(F64Vals[i]);
            const double B64 = NormF64(F64Vals[j]);
            const bool Nan64 = std::isnan(A64) || std::isnan(B64);
            const uint64_t ExpEq64 = (Nan64 || A64 == B64) ? ~0ULL : 0ULL;
            const uint64_t ExpNeq64 = (!Nan64 && A64 != B64) ? ~0ULL : 0ULL;

            const auto R6 = Env.GetYmm(6);
            const auto R2 = Env.GetYmm(2);
            CHECK(R6[0] == ExpEq64);
            CHECK(R6[1] == 0x9999'8888'7777'6666ULL);
            CHECK(R6[2] == 0ULL);
            CHECK(R6[3] == 0ULL);
            CHECK(R2[0] == ExpNeq64);
            CHECK(R2[1] == 0x9999'8888'7777'6666ULL);
          }
        }
      }
    }
  }
}

TEST_CASE("Vector128FrontendOpt: DPPS/DPPD AFP-safe lowering and upper-lane zeroing", "[Vector128FrontendOpt]") {
  const auto Native = ProbeNativeHostFeatures();

  SECTION("Disassembly checks on AdvSIMD") {
    RequireDisassembly();
    JITEnv Env({.Name = "AdvSIMD"}, true);

    // DPPS 0x11 must NOT use scalar fmul s (which preserves [127:32] under FEAT_AFP / FPCR.NEP=1)
    {
      fextl::vector<uint8_t> Code;
      AppendDpps(Code, 0, 1, 0x11);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "fmul s") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "fmul v") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "faddp s") == 1);
    }

    // DPPD 0x11 must NOT use scalar fmul d (which preserves [127:64] under FEAT_AFP / FPCR.NEP=1)
    {
      fextl::vector<uint8_t> Code;
      AppendDppd(Code, 0, 1, 0x11);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "fmul d") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "fmul v") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "faddp d") == 1);
    }

    // DPPS 0x51/0xA1/0x61/0x91 reduce via vector faddp v + single scalar faddp s (never double scalar faddp s)
    for (uint8_t Imm : {uint8_t {0x51}, uint8_t {0xA1}, uint8_t {0x61}, uint8_t {0x91}}) {
      fextl::vector<uint8_t> Code;
      AppendDpps(Code, 0, 1, Imm);
      AppendRet(Code);
      Env.CompileOnly(Code);
      INFO("dpps imm=" << static_cast<int>(Imm));
      CHECK(CountContaining(Env.Capture->Lines, "fmul s") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "faddp v") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "faddp s") == 1);
    }
  }

  SECTION("Execution across rounding modes, -0.0, cancellation, dual NaN, and 256-bit vdpps") {
    const std::array<ModeSpec, 3> Modes {{
      {.Name = "AdvSIMD", .EnableSVE256 = false, .EnableAFP = false},
      {.Name = "SVE256", .EnableSVE256 = true, .EnableAFP = false},
      {.Name = "AdvSIMD+AFP", .EnableSVE256 = false, .EnableAFP = true},
    }};
    constexpr uint32_t NegZero = 0x8000'0000U;
    constexpr uint32_t PosZero = 0x0000'0000U;
    constexpr uint32_t QNaN1 = 0x7FC0'1234U;
    constexpr uint32_t QNaN2 = 0x7FC0'5678U;

    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      JITEnv Env(Mode);

      fextl::vector<uint8_t> Code;
      AppendLdmxcsrRdi(Code);
      AppendVDpps(Code, false, 2, 0, 1, 0x11);
      AppendVDpps(Code, false, 3, 0, 1, 0x51);
      AppendVDpps(Code, false, 4, 0, 1, 0xA1);
      AppendVDpps(Code, false, 5, 0, 1, 0x61);
      AppendVDpps(Code, false, 6, 0, 1, 0x9F);
      AppendVDppd(Code, 7, 0, 1, 0x11);
      AppendLdmxcsrRsi(Code);
      AppendRet(Code);
      Env.LoadCode(Code);

      for (uint32_t Mxcsr : {0x1F80U, 0x3F80U, 0x5F80U, 0x7F80U, 0x9FC0U}) {
        const uint32_t DefaultMxcsr = 0x1F80U;
        std::memcpy(Env.DataBuf, &Mxcsr, sizeof(Mxcsr));
        std::memcpy(Env.DataBuf + 16, &DefaultMxcsr, sizeof(DefaultMxcsr));

        // (-0.0) * 1.0 -> +0.0 in RN/RP/RZ, -0.0 in RM (native ARM64; VIXL simulator always executes FPAdd in host RN)
#if defined(VIXL_SIMULATOR)
        const uint32_t ExpZeroSign = PosZero;
#else
        const uint32_t ExpZeroSign = (Mxcsr == 0x3F80U) ? NegZero : PosZero;
#endif
        Env.ResetRunState(Env.DataAddr(), Env.DataAddr() + 16);
        Env.SetYmm(0, PackF32x4(NegZero, NegZero, NegZero, NegZero));
        Env.SetYmm(1, PackF32x4(F32Bits(1.0f), F32Bits(1.0f), F32Bits(1.0f), F32Bits(1.0f)));
        Env.Execute();

        CHECK(UnpackU32x4(Env.GetYmm(2)) == std::array<uint32_t, 4> {ExpZeroSign, PosZero, PosZero, PosZero});
        CHECK(UnpackU32x4(Env.GetYmm(3)) == std::array<uint32_t, 4> {ExpZeroSign, PosZero, PosZero, PosZero});
        CHECK(UnpackU32x4(Env.GetYmm(4)) == std::array<uint32_t, 4> {ExpZeroSign, PosZero, PosZero, PosZero});
        CHECK(UnpackU32x4(Env.GetYmm(5)) == std::array<uint32_t, 4> {ExpZeroSign, PosZero, PosZero, PosZero});
        CHECK(UnpackU32x4(Env.GetYmm(6)) == std::array<uint32_t, 4> {ExpZeroSign, ExpZeroSign, ExpZeroSign, ExpZeroSign});

        // Cancellation (+1.5 + -1.5) -> +0.0 in RN/RP/RZ, -0.0 in RM
        Env.ResetRunState(Env.DataAddr(), Env.DataAddr() + 16);
        Env.SetYmm(0, PackF32x4(F32Bits(1.5f), F32Bits(1.5f), F32Bits(-1.5f), F32Bits(-1.5f)));
        Env.SetYmm(1, PackF32x4(F32Bits(1.0f), F32Bits(1.0f), F32Bits(1.0f), F32Bits(1.0f)));
        Env.Execute();
        CHECK(UnpackU32x4(Env.GetYmm(3))[0] == ExpZeroSign);
        CHECK(UnpackU32x4(Env.GetYmm(4))[0] == ExpZeroSign);
        CHECK(UnpackU32x4(Env.GetYmm(5))[0] == ExpZeroSign);
        CHECK(UnpackU32x4(Env.GetYmm(6))[0] == ExpZeroSign);

        // DPPD 0x11 with -0.0
        Env.ResetRunState(Env.DataAddr(), Env.DataAddr() + 16);
        Env.SetYmm(0, {0x8000'0000'0000'0000ULL, 0x7FF8'0000'0000'1234ULL, 0, 0});
        Env.SetYmm(1, {F64Bits(1.0), F64Bits(1.0), 0, 0});
        Env.Execute();
#if defined(VIXL_SIMULATOR)
        const uint64_t ExpDZero = 0ULL;
#else
        const uint64_t ExpDZero = (Mxcsr == 0x3F80U) ? 0x8000'0000'0000'0000ULL : 0ULL;
#endif
        CHECK(Env.GetYmm(7)[0] == ExpDZero);
        CHECK(Env.GetYmm(7)[1] == 0ULL);

        // Dual NaN LHS propagation on AFP=true (and NaN preservation on AFP=false)
        Env.ResetRunState(Env.DataAddr(), Env.DataAddr() + 16);
        Env.SetYmm(0, PackF32x4(QNaN1, QNaN1, QNaN2, QNaN2));
        Env.SetYmm(1, PackF32x4(F32Bits(1.0f), F32Bits(1.0f), F32Bits(1.0f), F32Bits(1.0f)));
        Env.Execute();
        for (uint32_t Reg : {3U, 4U, 5U, 6U}) {
          const uint32_t Got = UnpackU32x4(Env.GetYmm(Reg))[0];
          CHECK(std::isnan(BitsToF32(Got)));
#if !defined(VIXL_SIMULATOR)
          if (Mode.EnableAFP) {
            CHECK(Got == QNaN1);
          }
#endif
        }
      }

      // 256-bit vdpps 2-lane masks check both 128-bit lanes independently
      {
        fextl::vector<uint8_t> Code;
        AppendVDpps(Code, true, 2, 0, 1, 0x51);
        AppendVDpps(Code, true, 3, 0, 1, 0xA1);
        AppendVDpps(Code, true, 4, 0, 1, 0x61);
        AppendVDpps(Code, true, 5, 0, 1, 0x91);
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {
                        static_cast<uint64_t>(F32Bits(1.0f)) | (static_cast<uint64_t>(F32Bits(2.0f)) << 32),
                        static_cast<uint64_t>(F32Bits(3.0f)) | (static_cast<uint64_t>(F32Bits(4.0f)) << 32),
                        static_cast<uint64_t>(F32Bits(5.0f)) | (static_cast<uint64_t>(F32Bits(6.0f)) << 32),
                        static_cast<uint64_t>(F32Bits(7.0f)) | (static_cast<uint64_t>(F32Bits(8.0f)) << 32),
                      });
        Env.SetYmm(1, {
                        static_cast<uint64_t>(F32Bits(10.0f)) | (static_cast<uint64_t>(F32Bits(20.0f)) << 32),
                        static_cast<uint64_t>(F32Bits(30.0f)) | (static_cast<uint64_t>(F32Bits(40.0f)) << 32),
                        static_cast<uint64_t>(F32Bits(2.0f)) | (static_cast<uint64_t>(F32Bits(3.0f)) << 32),
                        static_cast<uint64_t>(F32Bits(4.0f)) | (static_cast<uint64_t>(F32Bits(5.0f)) << 32),
                      });
        Env.Execute();

        // Low 128-bit products: [10, 40, 90, 160]; High 128-bit products: [10, 18, 28, 40]
        CHECK(Env.GetYmm(2) == YmmVal {F32Bits(100.0f), 0, F32Bits(38.0f), 0});
        CHECK(Env.GetYmm(3) == YmmVal {F32Bits(200.0f), 0, F32Bits(58.0f), 0});
        CHECK(Env.GetYmm(4) == YmmVal {F32Bits(130.0f), 0, F32Bits(46.0f), 0});
        CHECK(Env.GetYmm(5) == YmmVal {F32Bits(170.0f), 0, F32Bits(50.0f), 0});
      }

      // Non-zero upper lanes in inputs and pre-dirtied destination (regression guard for FEAT_AFP / FPCR.NEP=1)
      {
        const std::array<uint8_t, 12> DppsMasks {0x11, 0x12, 0x18, 0x1F, 0x21, 0x41, 0x81, 0x31, 0x51, 0xA1, 0x61, 0x91};
        const std::array<float, 4> A {2.5f, 17.5f, -43.25f, 99.0f};
        const std::array<float, 4> B {4.0f, -3.0f, 2.0f, 0.5f};
        const YmmVal DirtyDst =
          PackF32x4(F32Bits(777.0f), F32Bits(-888.0f), F32Bits(999.0f), F32Bits(-111.0f), 0xDEAD'BEEF'CAFE'BABEULL, 0x1234'5678'9ABC'DEF0ULL);

        for (uint8_t Mask : DppsMasks) {
          fextl::vector<uint8_t> Code;
          // SSE dpps xmm2, xmm1 (xmm2 starts as A; in-place dst == src1 with non-zero upper lanes)
          AppendDpps(Code, 2, 1, Mask);
          // VEX 128-bit vdpps xmm3, xmm0, xmm1 (xmm3 pre-dirtied with non-zero lanes and non-zero YMM upper)
          AppendVDpps(Code, false, 3, 0, 1, Mask);
          AppendRet(Code);
          Env.LoadCode(Code);
          Env.ResetRunState();

          const YmmVal SrcA =
            PackF32x4(F32Bits(A[0]), F32Bits(A[1]), F32Bits(A[2]), F32Bits(A[3]), 0xAAAA'BBBB'CCCC'DDDDULL, 0x1111'2222'3333'4444ULL);
          const YmmVal SrcB =
            PackF32x4(F32Bits(B[0]), F32Bits(B[1]), F32Bits(B[2]), F32Bits(B[3]), 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL);
          Env.SetYmm(0, SrcA);
          Env.SetYmm(1, SrcB);
          Env.SetYmm(2, SrcA);
          Env.SetYmm(3, DirtyDst);
          Env.Execute();

          float Sum = 0.0f;
          for (uint32_t Lane = 0; Lane < 4; ++Lane) {
            if (((Mask >> (4 + Lane)) & 1U) != 0) {
              Sum += A[Lane] * B[Lane];
            }
          }
          const std::array<uint32_t, 4> Expected {
            (Mask & 0x1U) ? F32Bits(Sum) : 0U,
            (Mask & 0x2U) ? F32Bits(Sum) : 0U,
            (Mask & 0x4U) ? F32Bits(Sum) : 0U,
            (Mask & 0x8U) ? F32Bits(Sum) : 0U,
          };

          INFO("Mode=" << Mode.Name << " DPPS mask=0x" << std::hex << static_cast<int>(Mask));
          const auto GotSse = Env.GetYmm(2);
          const auto GotVex = Env.GetYmm(3);
          CHECK(UnpackU32x4(GotSse) == Expected);
          CHECK(UnpackU32x4(GotVex) == Expected);
          CHECK(GotVex[2] == 0ULL);
          CHECK(GotVex[3] == 0ULL);
        }

        // Non-zero excluded upper lanes containing NaN/Inf must never leak into DPPS 0x11 / DPPD 0x11
        {
          fextl::vector<uint8_t> Code;
          AppendDpps(Code, 2, 1, 0x11);
          AppendVDpps(Code, false, 3, 0, 1, 0x11);
          AppendDppd(Code, 4, 5, 0x11);
          AppendVDppd(Code, 6, 7, 5, 0x11);
          AppendRet(Code);
          Env.LoadCode(Code);
          Env.ResetRunState();

          const YmmVal PsA = PackF32x4(F32Bits(3.0f), QNaN1, 0x7F80'0000U, 0xFF80'0000U);
          const YmmVal PsB = PackF32x4(F32Bits(5.0f), 0x7F80'0000U, QNaN2, F32Bits(-7.0f));
          const YmmVal PdA {F64Bits(3.5), 0x7FF8'0000'0000'1234ULL, 0xDEAD'BEEFULL, 0xCAFE'BABEULL};
          const YmmVal PdB {F64Bits(4.0), 0x7FF0'0000'0000'0000ULL, 0, 0};
          Env.SetYmm(0, PsA);
          Env.SetYmm(1, PsB);
          Env.SetYmm(2, PsA);
          Env.SetYmm(3, DirtyDst);
          Env.SetYmm(4, PdA);
          Env.SetYmm(5, PdB);
          Env.SetYmm(6, DirtyDst);
          Env.SetYmm(7, PdA);
          Env.Execute();

          CHECK(UnpackU32x4(Env.GetYmm(2)) == std::array<uint32_t, 4> {F32Bits(15.0f), 0U, 0U, 0U});
          CHECK(UnpackU32x4(Env.GetYmm(3)) == std::array<uint32_t, 4> {F32Bits(15.0f), 0U, 0U, 0U});
          CHECK(Env.GetYmm(3)[2] == 0ULL);
          CHECK(Env.GetYmm(3)[3] == 0ULL);
          CHECK(Env.GetYmm(4)[0] == F64Bits(14.0));
          CHECK(Env.GetYmm(4)[1] == 0ULL);
          CHECK(Env.GetYmm(6) == YmmVal {F64Bits(14.0), 0ULL, 0ULL, 0ULL});
        }

        // All non-trivial DPPD masks with non-zero finite upper lanes in both inputs and pre-dirtied dst
        const std::array<uint8_t, 9> DppdMasks {0x11, 0x12, 0x13, 0x21, 0x22, 0x23, 0x31, 0x32, 0x33};
        const std::array<double, 2> DA {6.25, -19.5};
        const std::array<double, 2> DB {4.0, 2.0};
        for (uint8_t Mask : DppdMasks) {
          fextl::vector<uint8_t> Code;
          AppendDppd(Code, 2, 1, Mask);
          AppendVDppd(Code, 3, 0, 1, Mask);
          AppendRet(Code);
          Env.LoadCode(Code);
          Env.ResetRunState();

          const YmmVal SrcA {F64Bits(DA[0]), F64Bits(DA[1]), 0xAAAA'BBBB'CCCC'DDDDULL, 0x1111'2222'3333'4444ULL};
          const YmmVal SrcB {F64Bits(DB[0]), F64Bits(DB[1]), 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL};
          Env.SetYmm(0, SrcA);
          Env.SetYmm(1, SrcB);
          Env.SetYmm(2, SrcA);
          Env.SetYmm(3, DirtyDst);
          Env.Execute();

          double Sum = 0.0;
          if (Mask & 0x10U) {
            Sum += DA[0] * DB[0];
          }
          if (Mask & 0x20U) {
            Sum += DA[1] * DB[1];
          }
          const uint64_t Exp0 = (Mask & 0x1U) ? F64Bits(Sum) : 0ULL;
          const uint64_t Exp1 = (Mask & 0x2U) ? F64Bits(Sum) : 0ULL;

          INFO("Mode=" << Mode.Name << " DPPD mask=0x" << std::hex << static_cast<int>(Mask));
          const auto GotSse = Env.GetYmm(2);
          const auto GotVex = Env.GetYmm(3);
          CHECK(GotSse[0] == Exp0);
          CHECK(GotSse[1] == Exp1);
          CHECK(GotVex == YmmVal {Exp0, Exp1, 0ULL, 0ULL});
        }
      }
    }
  }
}

TEST_CASE("Vector128FrontendOpt: PBLENDW/VPBLENDW and BLENDPS lowering", "[Vector128FrontendOpt]") {
  const auto Native = ProbeNativeHostFeatures();

  SECTION("Disassembly checks on AdvSIMD") {
    RequireDisassembly();
    JITEnv Env({.Name = "AdvSIMD"}, true);

    // 128-bit PBLENDW/VPBLENDW masks use cached INDEXED_NAMED_VECTOR_PBLENDW (movi [+ zip1] + bit/bif/bsl)
    // with zero memory loads and no multi-ins element expansion so masks remain LICM-hoistable.
    for (uint8_t Imm : {uint8_t {0x05}, uint8_t {0x31}, uint8_t {0x3C}, uint8_t {0x5A}, uint8_t {0x69}, uint8_t {0xA5}}) {
      fextl::vector<uint8_t> Code;
      AppendVPblendw(Code, false, 0, 1, 2, Imm);
      AppendRet(Code);
      Env.CompileOnly(Code);
      INFO("vpblendw imm=" << static_cast<int>(Imm));
      CHECK(CountContaining(Env.Capture->Lines, "movi") >= 1);
      if ((Imm & 0xF0U) != 0U && (Imm & 0x0FU) != (Imm >> 4)) {
        CHECK(CountContaining(Env.Capture->Lines, "zip1") >= 1);
      }
      CHECK(CountContaining(Env.Capture->Lines, ".h[") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "ldr q") == 0);
      CHECK((CountContaining(Env.Capture->Lines, "bit ") + CountContaining(Env.Capture->Lines, "bif ") +
             CountContaining(Env.Capture->Lines, "bsl ")) >= 1);
    }

    // BLENDPS 0x06 and 0x09 stay on LICM-hoistable named mask + bit/bif/bsl (no 2x element inserts)
    for (uint8_t Imm : {uint8_t {0x06}, uint8_t {0x09}}) {
      fextl::vector<uint8_t> Code;
      AppendBlendps(Code, 0, 1, Imm);
      AppendRet(Code);
      Env.CompileOnly(Code);
      INFO("blendps imm=" << static_cast<int>(Imm));
      CHECK(CountContaining(Env.Capture->Lines, ".s[") == 0);
      CHECK((CountContaining(Env.Capture->Lines, "bit ") + CountContaining(Env.Capture->Lines, "bif ") +
             CountContaining(Env.Capture->Lines, "bsl ")) >= 1);
    }

    // Self-operand pblendw and blendps are 0-insn no-ops
    {
      fextl::vector<uint8_t> Code;
      AppendPblendw(Code, 0, 0, 0x55);
      AppendBlendps(Code, 1, 1, 0x06);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "movi") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "zip1") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "bit ") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "bif ") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "bsl ") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "ins") == 0);
    }
  }

  SECTION("Exhaustive 256-mask PBLENDW/VPBLENDW and 16-mask BLENDPS execution") {
    const std::array<ModeSpec, 2> Modes {{
      {.Name = "AdvSIMD", .EnableSVE256 = false},
      {.Name = "SVE256", .EnableSVE256 = true},
    }};
    const YmmVal A {0x1003'1002'1001'1000ULL, 0x1007'1006'1005'1004ULL, 0x100B'100A'1009'1008ULL, 0x100F'100E'100D'100CULL};
    const YmmVal B {0x2003'2002'2001'2000ULL, 0x2007'2006'2005'2004ULL, 0x200B'200A'2009'2008ULL, 0x200F'200E'200D'200CULL};

    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      JITEnv Env(Mode);

      for (uint32_t Base = 0; Base < 256; Base += 16) {
        fextl::vector<uint8_t> Code;
        for (uint32_t K = 0; K < 16; ++K) {
          const uint8_t Imm = static_cast<uint8_t>(Base + K);
          // 128-bit vpblendw
          AppendVPblendw(Code, false, 2, 0, 1, Imm);
          AppendStoreXmmRdiDisp(Code, 2, K * 64 + 0);
          // 128-bit SSE pblendw (copy xmm0 -> xmm3 first)
          AppendVPshufd(Code, false, 3, 0, 0xE4);
          AppendPblendw(Code, 3, 1, Imm);
          AppendStoreXmmRdiDisp(Code, 3, K * 64 + 16);
          // 256-bit vpblendw
          AppendVPblendw(Code, true, 4, 0, 1, Imm);
          AppendVStoreYmmRdiDisp(Code, 4, K * 64 + 32);
        }
        AppendRet(Code);
        Env.LoadCode(Code);
        std::memset(Env.DataBuf, 0, 16 * 64);
        Env.ResetRunState(Env.DataAddr());
        Env.SetYmm(0, A);
        Env.SetYmm(1, B);
        Env.Execute();

        for (uint32_t K = 0; K < 16; ++K) {
          const uint8_t Imm = static_cast<uint8_t>(Base + K);
          std::array<uint16_t, 16> Exp {};
          for (uint32_t L = 0; L < 16; ++L) {
            const bool TakeB = ((Imm >> (L & 7U)) & 1U) != 0;
            Exp[L] = static_cast<uint16_t>((TakeB ? 0x2000U : 0x1000U) + L);
          }
          std::array<uint16_t, 8> GotVex128 {}, GotSse128 {};
          std::array<uint16_t, 16> GotVex256 {};
          std::memcpy(GotVex128.data(), Env.DataBuf + K * 64 + 0, 16);
          std::memcpy(GotSse128.data(), Env.DataBuf + K * 64 + 16, 16);
          std::memcpy(GotVex256.data(), Env.DataBuf + K * 64 + 32, 32);
          std::array<uint16_t, 8> Exp128 {};
          std::copy_n(Exp.begin(), 8, Exp128.begin());
          INFO("Mode=" << Mode.Name << " Imm=" << static_cast<int>(Imm));
          CHECK(GotVex128 == Exp128);
          CHECK(GotSse128 == Exp128);
          CHECK(GotVex256 == Exp);
        }
      }

      // All 16 BLENDPS / VBLENDPS masks
      {
        fextl::vector<uint8_t> Code;
        for (uint32_t Imm = 0; Imm < 16; ++Imm) {
          AppendVPshufd(Code, false, 2, 0, 0xE4);
          AppendBlendps(Code, 2, 1, static_cast<uint8_t>(Imm));
          AppendStoreXmmRdiDisp(Code, 2, Imm * 32 + 0);
          AppendVBlendps(Code, false, 3, 0, 1, static_cast<uint8_t>(Imm));
          AppendStoreXmmRdiDisp(Code, 3, Imm * 32 + 16);
        }
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState(Env.DataAddr());
        Env.SetYmm(0, A);
        Env.SetYmm(1, B);
        Env.Execute();
        const auto ALanes = UnpackU32x4(A);
        const auto BLanes = UnpackU32x4(B);
        for (uint32_t Imm = 0; Imm < 16; ++Imm) {
          const std::array<uint32_t, 4> Exp {
            (Imm & 1) ? BLanes[0] : ALanes[0],
            (Imm & 2) ? BLanes[1] : ALanes[1],
            (Imm & 4) ? BLanes[2] : ALanes[2],
            (Imm & 8) ? BLanes[3] : ALanes[3],
          };
          std::array<uint32_t, 4> GotSse {}, GotVex {};
          std::memcpy(GotSse.data(), Env.DataBuf + Imm * 32 + 0, 16);
          std::memcpy(GotVex.data(), Env.DataBuf + Imm * 32 + 16, 16);
          CHECK(GotSse == Exp);
          CHECK(GotVex == Exp);
        }
      }
    }
  }
}

TEST_CASE("Vector128FrontendOpt: ALU idioms, PSADBW, PMULL, PTEST, VPDPBUSD, shifts, VPERMIL and AFP guard", "[Vector128FrontendOpt]") {
  const auto Native = ProbeNativeHostFeatures();

  SECTION("Disassembly checks on AdvSIMD") {
    RequireDisassembly();
    JITEnv Env({.Name = "AdvSIMD+DotProd", .EnableSVE256 = false, .EnableAFP = false, .EnableDotProd = true, .EnableI8MM = false}, true);

    // NOT via pcmpeqd + pxor (killed mask -> mvn with dead cmeq swept by RFCE) and pandn ~0 -> mvn
    {
      fextl::vector<uint8_t> Code;
      AppendPcmpeqd(Code, 1, 1);
      AppendPxor(Code, 0, 1);
      AppendMovdqa(Code, 1, 2);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "mvn") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "eor v") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "cmeq") == 0);
    }
    {
      fextl::vector<uint8_t> Code;
      AppendPcmpeqd(Code, 1, 1);
      AppendPandn(Code, 0, 1); // ~xmm0 & ~0 == ~xmm0 -> mvn
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "mvn") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "bic v") == 0);
    }

    // NEG via pxor + psubd -> neg
    {
      fextl::vector<uint8_t> Code;
      AppendPxor(Code, 1, 1);
      AppendPsubd(Code, 1, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "neg v") >= 1);
    }

    // Compare against known-zero: pcmpeqb -> cmeq #0, pcmpgtd(0, x) -> cmlt #0
    {
      fextl::vector<uint8_t> Code;
      AppendPxor(Code, 1, 1);
      AppendPcmpeqb(Code, 0, 1);
      AppendPcmpgtd(Code, 1, 2);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "cmeq") >= 1);
      CHECK(CountContaining(Env.Capture->Lines, "cmlt") >= 1);
    }

    // PSADBW with known-zero skips uabd and emits 3x uaddlp
    {
      fextl::vector<uint8_t> Code;
      AppendPxor(Code, 1, 1);
      AppendPsadbw(Code, 0, 1);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "uabd") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "uaddlp") >= 3);
    }

    // PMULUDQ self-operand uses only 1 uzp1
    {
      fextl::vector<uint8_t> Code;
      AppendPmuludq(Code, 0, 0);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "uzp1") == 1);
    }

    // PTEST with known-zero folds flags without and/umaxp
    {
      fextl::vector<uint8_t> Code;
      AppendPxor(Code, 0, 0);
      AppendPtest(Code, 0, 1);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "and v") == 0);
      CHECK(CountContaining(Env.Capture->Lines, "umaxp") == 0);
    }

    // VPDPBUSDS on DotProd without I8MM uses 2 sdots (not 3)
    {
      fextl::vector<uint8_t> Code;
      AppendVpdpbusds(Code, false, 0, 1, 2);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "sdot") == 2);
    }

    // Self-register movss and insertps 0x00 emit zero vector insns; vmovss x, y, y emits no ins
    {
      fextl::vector<uint8_t> Code;
      AppendMovss(Code, 0, 0);
      AppendInsertps(Code, 0, 0, 0x00);
      AppendVMovss(Code, 1, 2, 2);
      AppendRet(Code);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture->Lines, "ins ") == 0);
    }
  }

  SECTION("Execution across AdvSIMD, SVE256, and DotProd") {
    const std::array<ModeSpec, 2> Modes {{
      {.Name = "AdvSIMD+DotProd", .EnableSVE256 = false, .EnableAFP = false, .EnableDotProd = true, .EnableI8MM = false},
      {.Name = "SVE256+DotProd", .EnableSVE256 = true, .EnableAFP = false, .EnableDotProd = true, .EnableI8MM = false},
    }};
    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      JITEnv Env(Mode);

      // ALU idioms: NOT (pxor ~0 & pandn ~0), NEG, cmeq #0, cmlt #0, PSADBW zero & self, PMULUDQ/PMULDQ self, shifts, VPERMIL
      {
        fextl::vector<uint8_t> Code;
        AppendPcmpeqd(Code, 7, 7);           // xmm7 = ~0
        AppendPxor(Code, 6, 6);              // xmm6 = 0
        AppendPxor(Code, 0, 7);              // xmm0 = ~xmm0
        AppendVPshufd(Code, false, 1, 6, 0); // xmm1 = 0
        AppendPsubd(Code, 1, 2);             // xmm1 = -xmm2
        AppendPcmpeqb(Code, 3, 6);           // xmm3 = (xmm3 == 0)
        AppendVPshufd(Code, false, 4, 6, 0);
        AppendPcmpgtd(Code, 4, 2);           // xmm4 = (0 > xmm2) == (xmm2 < 0)
        AppendVPsadbw(Code, false, 5, 5, 6); // xmm5 = psadbw(xmm5, 0)
        AppendPmuludq(Code, 2, 2);           // xmm2 = pmuludq(xmm2, xmm2)
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();

        const YmmVal X0 {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL, 0, 0};
        const YmmVal X2 = PackF32x4(0x8000'0000U, 0xFFFF'FFFFU, 0x0000'0000U, 0x7FFF'FFFFU);
        const YmmVal X3 {0x00FF'0080'007F'0001ULL, 0x0000'0102'0300'FF00ULL, 0, 0};
        const YmmVal X5 {0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0, 0};
        Env.SetYmm(0, X0);
        Env.SetYmm(2, X2);
        Env.SetYmm(3, X3);
        Env.SetYmm(5, X5);
        Env.Execute();

        CHECK(Env.GetYmm(0)[0] == ~X0[0]);
        CHECK(Env.GetYmm(0)[1] == ~X0[1]);
        CHECK(UnpackU32x4(Env.GetYmm(1)) == std::array<uint32_t, 4> {0x8000'0000U, 0x0000'0001U, 0x0000'0000U, 0x8000'0001U});
        CHECK(Env.GetYmm(3)[0] == 0xFF00'FF00'FF00'FF00ULL);
        CHECK(Env.GetYmm(3)[1] == 0xFFFF'0000'00FF'00FFULL);
        CHECK(UnpackU32x4(Env.GetYmm(4)) == std::array<uint32_t, 4> {0xFFFF'FFFFU, 0xFFFF'FFFFU, 0U, 0U});
        CHECK(Env.GetYmm(5)[0] == 2040ULL);
        CHECK(Env.GetYmm(5)[1] == 2040ULL);
        CHECK(Env.GetYmm(2)[0] == 0x8000'0000ULL * 0x8000'0000ULL);
        CHECK(Env.GetYmm(2)[1] == 0ULL);
      }

      // PTEST / VTESTPS known-zero and known-all-ones flags (ZF=bit6, CF=bit0, SF/OF/PF/AF=0)
      {
        // Case A: ptest(0, non_zero) -> ZF=1, CF=1 (since (~0) & non_zero != 0 -> CF=0! Wait: ptest(a, b): ZF=(b&a)==0, CF=(b&~a)==0)
        // Wait: in x86 Intel syntax `ptest xmm0, xmm1` => dst=xmm0, src=xmm1:
        //   ZF = ((src & dst) == 0)
        //   CF = ((src & ~dst) == 0)
        fextl::vector<uint8_t> Code;
        AppendPxor(Code, 0, 0);
        AppendPtest(Code, 0, 1); // dst=0, src=xmm1 -> ZF=1, CF=(xmm1==0)
        AppendReadFlagsToRax(Code);
        AppendRet(Code);
        Env.LoadCode(Code);

        // xmm1 != 0 -> ZF=1 (0x40), CF=0
        Env.ResetRunState();
        Env.SetYmm(1, {1ULL, 0ULL, 0ULL, 0ULL});
        Env.Execute();
        uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
        CHECK((Flags & 0x8D5ULL) == 0x40ULL);

        // xmm1 == 0 -> ZF=1 (0x40), CF=1 (0x01)
        Env.ResetRunState();
        Env.SetYmm(1, {0ULL, 0ULL, 0ULL, 0ULL});
        Env.Execute();
        Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
        CHECK((Flags & 0x8D5ULL) == 0x41ULL);
      }
      {
        // Case B: ptest(~0, xmm1) -> ZF=(xmm1==0), CF=1 (since xmm1 & ~~0 == 0)
        fextl::vector<uint8_t> Code;
        AppendPcmpeqd(Code, 0, 0);
        AppendPtest(Code, 0, 1);
        AppendReadFlagsToRax(Code);
        AppendRet(Code);
        Env.LoadCode(Code);

        Env.ResetRunState();
        Env.SetYmm(1, {0ULL, 0x8000'0000ULL, 0ULL, 0ULL});
        Env.Execute();
        uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
        CHECK((Flags & 0x8D5ULL) == 0x01ULL);

        Env.ResetRunState();
        Env.SetYmm(1, {0ULL, 0ULL, 0ULL, 0ULL});
        Env.Execute();
        Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
        CHECK((Flags & 0x8D5ULL) == 0x41ULL);
      }
      {
        // Case C: vtestps(xmm1, 0) -> ZF=1, CF=1
        fextl::vector<uint8_t> Code;
        AppendPxor(Code, 1, 1);
        AppendVTestps(Code, false, 0, 1);
        AppendReadFlagsToRax(Code);
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {0x8000'0000'8000'0000ULL, 0x8000'0000'8000'0000ULL, 0, 0});
        Env.Execute();
        uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
        CHECK((Flags & 0x8D5ULL) == 0x41ULL);
      }

      // Over-width shifts, VPERMIL known-zero/all-ones, PMULDQ self
      {
        fextl::vector<uint8_t> Code;
        AppendPsrldImm(Code, 0, 32);
        AppendPslldqImm(Code, 1, 16);
        AppendPxor(Code, 5, 5);
        AppendPcmpeqd(Code, 6, 6);
        AppendVPermilpsReg(Code, false, 2, 4, 5); // dup lane 0
        AppendVPermilpsReg(Code, false, 3, 4, 6); // dup lane 3
        AppendPmuldq(Code, 4, 4);
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {~0ULL, ~0ULL, 0, 0});
        Env.SetYmm(1, {~0ULL, ~0ULL, 0, 0});
        Env.SetYmm(4, PackF32x4(0x8000'0000U, 0x1111'1111U, 0xFFFF'FFFEU, 0xDEAD'BEEFU));
        Env.Execute();

        CHECK(Env.GetYmm(0)[0] == 0ULL);
        CHECK(Env.GetYmm(0)[1] == 0ULL);
        CHECK(Env.GetYmm(1)[0] == 0ULL);
        CHECK(Env.GetYmm(1)[1] == 0ULL);
        CHECK(UnpackU32x4(Env.GetYmm(2)) == std::array<uint32_t, 4> {0x8000'0000U, 0x8000'0000U, 0x8000'0000U, 0x8000'0000U});
        CHECK(UnpackU32x4(Env.GetYmm(3)) == std::array<uint32_t, 4> {0xDEAD'BEEFU, 0xDEAD'BEEFU, 0xDEAD'BEEFU, 0xDEAD'BEEFU});
        CHECK(Env.GetYmm(4)[0] == static_cast<uint64_t>(int64_t {INT32_MIN} * int64_t {INT32_MIN}));
        CHECK(Env.GetYmm(4)[1] == static_cast<uint64_t>(int64_t {-2} * int64_t {-2}));
      }

      // VPDPBUSD & VPDPBUSDS on DotProd without I8MM: extreme unsigned*signed & saturation
      {
        fextl::vector<uint8_t> Code;
        AppendVpdpbusd(Code, false, 0, 1, 2);
        AppendVpdpbusds(Code, false, 3, 1, 2);
        AppendRet(Code);
        Env.LoadCode(Code);
        Env.ResetRunState();

        // Lane 0: u8={255,255,255,255} * s8={127,127,127,127} = +129540
        // Lane 1: u8={255,255,255,255} * s8={-128,-128,-128,-128} = -130560
        // Lane 2: u8={128,127,0,255} * s8={-128,127,-1,1} = -16384 + 16129 + 0 + 255 = 0
        // Lane 3: u8={1,2,3,4} * s8={-10,20,-30,40} = -10 + 40 - 90 + 160 = +100
        const YmmVal Acc {
          static_cast<uint64_t>(0x7FFF'0000U) | (static_cast<uint64_t>(0x8000'1000U) << 32),
          static_cast<uint64_t>(0x1234'5678U) | (static_cast<uint64_t>(0xFFFF'FF9CU) << 32),
          0,
          0,
        };
        const YmmVal Src1 {0xFFFF'FFFF'FFFF'FFFFULL, 0x0403'0201'FF00'7F80ULL, 0, 0};
        const YmmVal Src2 {0x8080'8080'7F7F'7F7FULL, 0x28E2'14F6'01FF'7F80ULL, 0, 0};
        Env.SetYmm(0, Acc);
        Env.SetYmm(3, Acc);
        Env.SetYmm(1, Src1);
        Env.SetYmm(2, Src2);
        Env.Execute();

        const auto GotWrap = UnpackU32x4(Env.GetYmm(0));
        const auto GotSat = UnpackU32x4(Env.GetYmm(3));
        CHECK(GotWrap[0] == static_cast<uint32_t>(0x7FFF'0000U + 129540U));
        CHECK(GotWrap[1] == static_cast<uint32_t>(0x8000'1000U - 130560U));
        CHECK(GotWrap[2] == 0x1234'5678U);
        CHECK(GotWrap[3] == 0U);
        CHECK(GotSat[0] == 0x7FFF'FFFFU); // saturated positive
        CHECK(GotSat[1] == 0x8000'0000U); // saturated negative
        CHECK(GotSat[2] == 0x1234'5678U);
        CHECK(GotSat[3] == 0U);
      }
    }
  }

  SECTION("AFP guard: FP self-operand minps is never folded and still flushes DAZ subnormals") {
    const ModeSpec Mode {.Name = "AdvSIMD+AFP", .EnableSVE256 = false, .EnableAFP = true};
#ifdef VIXL_DISASSEMBLER
    {
      JITEnv DisasmEnv(Mode, true);
      fextl::vector<uint8_t> Code;
      AppendMinps(Code, 0, 0);
      AppendRet(Code);
      DisasmEnv.CompileOnly(Code);
      CHECK(CountContaining(DisasmEnv.Capture->Lines, "fmin") >= 1);
    }
#endif
    if (CanExecuteMode(Native, Mode)) {
      JITEnv Env(Mode);
      fextl::vector<uint8_t> Code;
      AppendLdmxcsrRdi(Code);
      AppendMinps(Code, 0, 0);
      AppendLdmxcsrRsi(Code);
      AppendRet(Code);
      Env.LoadCode(Code);

      const uint32_t DazMxcsr = 0x9FC0U;
      const uint32_t DefaultMxcsr = 0x1F80U;
      std::memcpy(Env.DataBuf, &DazMxcsr, sizeof(DazMxcsr));
      std::memcpy(Env.DataBuf + 16, &DefaultMxcsr, sizeof(DefaultMxcsr));

      Env.ResetRunState(Env.DataAddr(), Env.DataAddr() + 16);
      Env.SetYmm(0, PackF32x4(0x0000'0001U, 0x8000'0001U, F32Bits(1.0f), 0x7FC0'1234U));
      Env.Execute();

      const auto Got = UnpackU32x4(Env.GetYmm(0));
#if !defined(VIXL_SIMULATOR)
      CHECK(Got[0] == 0x0000'0000U);
      CHECK((Got[1] & 0x7FFF'FFFFU) == 0U);
#endif
      CHECK(Got[2] == F32Bits(1.0f));
      CHECK(Got[3] == 0x7FC0'1234U);
    }
  }
}

TEST_CASE("Vector128FrontendOpt: MMX/SSE2/AVX2 PMADDWD full-width preservation and edge cases", "[Vector128FrontendOpt][MMX][PMADDWD]") {
  const auto Native = ProbeNativeHostFeatures();
  const std::array<ModeSpec, 2> Modes {{
    {.Name = "AdvSIMD", .EnableSVE256 = false},
    {.Name = "SVE256", .EnableSVE256 = true},
  }};

  const std::array<std::pair<uint64_t, uint64_t>, 12> EdgePairs {{
    // Positive/negative values in all 4 lanes (both 32-bit output lanes non-zero)
    {PackI16x4(1, 2, 3, 4), PackI16x4(5, 6, 7, 8)},
    {PackI16x4(-100, 200, -300, 400), PackI16x4(50, -60, 70, -80)},
    {PackI16x4(1234, -5678, 9012, -3456), PackI16x4(-4321, 8765, -2109, 6543)},
    // Isolate upper 32-bit lane 1 while lower 32-bit lane 0 is zero
    {PackI16x4(0, 0, 1000, -2000), PackI16x4(0, 0, 300, -400)},
    // Isolate lower 32-bit lane 0 while upper 32-bit lane 1 is zero
    {PackI16x4(1000, -2000, 0, 0), PackI16x4(300, -400, 0, 0)},
    // Signed 32-bit wraparound: (-32768)*(-32768) + (-32768)*(-32768) = 0x80000000 in both lanes
    {PackI16x4(-32768, -32768, -32768, -32768), PackI16x4(-32768, -32768, -32768, -32768)},
    // Signed wraparound in upper lane only, max positive in lower lane
    {PackI16x4(32767, 32767, -32768, -32768), PackI16x4(32767, 32767, -32768, -32768)},
    // INT16_MAX * INT16_MAX in all lanes
    {PackI16x4(32767, 32767, 32767, 32767), PackI16x4(32767, 32767, 32767, 32767)},
    // INT16_MIN * INT16_MAX in all lanes
    {PackI16x4(-32768, -32768, -32768, -32768), PackI16x4(32767, 32767, 32767, 32767)},
    // Alternating signs cancelling in lane 0 and reinforcing in lane 1
    {PackI16x4(32767, -32767, -32768, 32767), PackI16x4(100, 100, 1, -1)},
    // Zero inputs
    {0ULL, PackI16x4(-1, 2, -3, 4)},
    {PackI16x4(-32768, 32767, -1, 1), 0ULL},
  }};

  SECTION("MMX pmaddwd direct, edge cases, and 1024-input PRNG sweep") {
    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      DYNAMIC_SECTION(Mode.Name) {
        JITEnv Env(Mode);
        fextl::vector<uint8_t> Code;
        AppendPmaddwdMm(Code, 0, 1);
        AppendPmaddwdMm(Code, 2, 2);
        AppendRet(Code);
        Env.LoadCode(Code);

        for (const auto& [A, B] : EdgePairs) {
          Env.ResetRunState();
          Env.SetMM(0, A);
          Env.SetMM(1, B);
          Env.SetMM(2, A);
          Env.Execute();
          CHECK(Env.GetMM(0) == RefPmaddwd64(A, B));
          CHECK(Env.GetMM(2) == RefPmaddwd64(A, A));
        }

        // Verify the exact INT16_MIN wraparound value 0x80000000 in both lanes explicitly.
        {
          const uint64_t AllMin = PackI16x4(-32768, -32768, -32768, -32768);
          Env.ResetRunState();
          Env.SetMM(0, AllMin);
          Env.SetMM(1, AllMin);
          Env.SetMM(2, AllMin);
          Env.Execute();
          CHECK(Env.GetMM(0) == 0x8000'0000'8000'0000ULL);
          CHECK(Env.GetMM(2) == 0x8000'0000'8000'0000ULL);
        }

        uint64_t Seed = 0x504D'4144'4457'4431ULL;
        for (size_t i = 0; i < 1024; ++i) {
          const uint64_t A = SplitMix64(Seed);
          const uint64_t B = SplitMix64(Seed);
          Env.ResetRunState();
          Env.SetMM(0, A);
          Env.SetMM(1, B);
          Env.SetMM(2, B);
          Env.Execute();
          REQUIRE(Env.GetMM(0) == RefPmaddwd64(A, B));
          REQUIRE(Env.GetMM(2) == RefPmaddwd64(B, B));
        }
      }
    }
  }

  SECTION("MMX pmaddwd preserves upper 32-bit lane across register eviction, spill/fill, and downstream consumers") {
    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      DYNAMIC_SECTION(Mode.Name) {
        // Build a single basic block that computes 8 live MMX pmaddwd results, then saturates all 16
        // XMM SRA registers and FPR temps with live vector ops to force SRA eviction and stack spilling
        // of the MMX pmaddwd outputs before storing them and consuming them in-block.
        fextl::vector<uint8_t> Code;
        AppendPmaddwdMm(Code, 0, 1);
        AppendPmaddwdMm(Code, 2, 3);
        AppendPmaddwdMm(Code, 4, 5);
        AppendPmaddwdMm(Code, 6, 7);
        AppendPmaddwdMmMemRdiDisp(Code, 1, 0);
        AppendPmaddwdMmMemRdiDisp(Code, 3, 8);
        AppendPmaddwdMmMemRdiDisp(Code, 5, 16);
        AppendPmaddwdMmMemRdiDisp(Code, 7, 24);

        // Touch all 16 YMM registers (allocating 16 non-SRA avx_high FPRs on AdvSIMD) and
        // reuse pmaddubsw coefficients (caching VectorParts in non-SRA FPRs on both AdvSIMD
        // and SVE256) so live MMX pmaddwd values must be spilled/filled across the block.
        for (uint8_t r = 0; r < 16; ++r) {
          AppendLoadYmmRsiDisp(Code, r, static_cast<uint32_t>(r) * 32U);
        }
        for (uint8_t r = 0; r < 16; ++r) {
          AppendVPadddYmm(Code, r, r, static_cast<uint8_t>((r + 1U) & 15U));
        }
        for (uint8_t r = 0; r < 4; ++r) {
          AppendPmaddubswXmm(Code, r, static_cast<uint8_t>(r + 4U));
        }
        for (uint8_t r = 0; r < 4; ++r) {
          AppendPmaddubswXmm(Code, static_cast<uint8_t>(r + 8U), static_cast<uint8_t>(r + 4U));
        }
        for (uint8_t r = 0; r < 4; ++r) {
          AppendPmaddubswXmm(Code, static_cast<uint8_t>(r + 12U), static_cast<uint8_t>(r + 4U));
        }
        for (uint8_t r = 0; r < 16; ++r) {
          AppendStoreYmmRsiDisp(Code, r, 512U + static_cast<uint32_t>(r) * 32U);
        }

        // Store all 8 live MMX results to [rdi + 64 + k*8], plus test downstream MMX/XMM consumers
        // (movq2dq zero-extension, pmovmskb, and paddd) on the surviving pmaddwd results.
        for (uint8_t m = 0; m < 8; ++m) {
          AppendStoreMmRdiDisp(Code, m, 64U + static_cast<uint32_t>(m) * 8U);
        }
        AppendMovq2dq(Code, 0, 0);
        AppendPmovmskbMm(Code, 0, 0);
        AppendPadddMm(Code, 0, 2);
        AppendRet(Code);

#ifdef VIXL_DISASSEMBLER
        {
          JITEnv DisasmEnv(Mode, true);
          DisasmEnv.CompileOnly(Code);
          CHECK(CountContaining(DisasmEnv.Capture->Lines, "smull") >= 8);
          CHECK(CountContaining(DisasmEnv.Capture->Lines, "addp") >= 8);
          CHECK(CountContaining(DisasmEnv.Capture->Lines, "str s") == 0);
          CHECK(CountContaining(DisasmEnv.Capture->Lines, "ldr s") == 0);
        }
#endif

        JITEnv Env(Mode);
        Env.LoadCode(Code);

        auto RunStressCase = [&](const std::array<uint64_t, 8>& InitMM, const std::array<uint64_t, 4>& MemRHS) {
          const uint64_t Rdi = Env.DataAddr();
          const uint64_t Rsi = Env.DataAddr() + 512;
          std::memset(Env.DataBuf, 0, 2048);
          for (size_t i = 0; i < 4; ++i) {
            std::memcpy(Env.DataBuf + i * 8, &MemRHS[i], sizeof(uint64_t));
          }
          for (uint32_t r = 0; r < 16; ++r) {
            const uint64_t W0 = 0x0102'0304'0506'0708ULL * (r + 1U);
            const uint64_t W1 = 0x1112'1314'1516'1718ULL * (r + 1U);
            const uint64_t W2 = 0x2122'2324'2526'2728ULL * (r + 1U);
            const uint64_t W3 = 0x3132'3334'3536'3738ULL * (r + 1U);
            std::memcpy(Env.DataBuf + 512 + r * 32 + 0, &W0, sizeof(W0));
            std::memcpy(Env.DataBuf + 512 + r * 32 + 8, &W1, sizeof(W1));
            std::memcpy(Env.DataBuf + 512 + r * 32 + 16, &W2, sizeof(W2));
            std::memcpy(Env.DataBuf + 512 + r * 32 + 24, &W3, sizeof(W3));
          }

          Env.ResetRunState(Rdi, Rsi);
          for (uint32_t m = 0; m < 8; ++m) {
            Env.SetMM(m, InitMM[m]);
          }
          Env.Execute();

          const std::array<uint64_t, 8> Expected {{
            RefPmaddwd64(InitMM[0], InitMM[1]),
            RefPmaddwd64(InitMM[1], MemRHS[0]),
            RefPmaddwd64(InitMM[2], InitMM[3]),
            RefPmaddwd64(InitMM[3], MemRHS[1]),
            RefPmaddwd64(InitMM[4], InitMM[5]),
            RefPmaddwd64(InitMM[5], MemRHS[2]),
            RefPmaddwd64(InitMM[6], InitMM[7]),
            RefPmaddwd64(InitMM[7], MemRHS[3]),
          }};

          for (size_t m = 0; m < 8; ++m) {
            uint64_t Stored {};
            std::memcpy(&Stored, Env.DataBuf + 64 + m * 8, sizeof(Stored));
            REQUIRE(Stored == Expected[m]);
            if (m != 0) {
              REQUIRE(Env.GetMM(static_cast<uint32_t>(m)) == Expected[m]);
            }
          }

          // movq2dq xmm0, mm0 must preserve all 64 bits of Expected[0] and zero bits [127:64].
          const auto GotXmm0 = Env.GetYmm(0);
          REQUIRE(GotXmm0[0] == Expected[0]);
          REQUIRE(GotXmm0[1] == 0ULL);

          // pmovmskb eax, mm0 must match byte sign bits of Expected[0].
          uint64_t ExpMask = 0;
          for (unsigned b = 0; b < 8; ++b) {
            if (((Expected[0] >> (b * 8U + 7U)) & 1U) != 0) {
              ExpMask |= 1ULL << b;
            }
          }
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ExpMask);

          // paddd mm0, mm2 must add both 32-bit lanes independently.
          const uint32_t SumLo = static_cast<uint32_t>(Expected[0]) + static_cast<uint32_t>(Expected[2]);
          const uint32_t SumHi = static_cast<uint32_t>(Expected[0] >> 32) + static_cast<uint32_t>(Expected[2] >> 32);
          const uint64_t ExpSum = static_cast<uint64_t>(SumLo) | (static_cast<uint64_t>(SumHi) << 32);
          REQUIRE(Env.GetMM(0) == ExpSum);
        };

        // Targeted edge cases under full spill/eviction pressure.
        RunStressCase(
          {
            EdgePairs[0].first,
            EdgePairs[0].second,
            EdgePairs[1].first,
            EdgePairs[1].second,
            EdgePairs[3].first,
            EdgePairs[3].second,
            EdgePairs[5].first,
            EdgePairs[5].second,
          },
          {EdgePairs[2].second, EdgePairs[6].second, EdgePairs[7].second, EdgePairs[8].second});

        // Deterministic PRNG sweep (256 iterations x 8 MMX pmaddwd ops = 2048 stressed MMX pmaddwd evaluations).
        uint64_t Seed = 0xDEAD'BEEF'504D'4144ULL;
        for (size_t iter = 0; iter < 256; ++iter) {
          std::array<uint64_t, 8> InitMM {};
          std::array<uint64_t, 4> MemRHS {};
          for (auto& V : InitMM) {
            V = SplitMix64(Seed);
          }
          for (auto& V : MemRHS) {
            V = SplitMix64(Seed);
          }
          RunStressCase(InitMM, MemRHS);
        }
      }
    }
  }

  SECTION("SSE2 pmaddwd xmm and AVX2 vpmaddwd xmm/ymm correctness and upper-lane semantics") {
    for (const auto& Mode : Modes) {
      if (!CanExecuteMode(Native, Mode)) {
        continue;
      }
      DYNAMIC_SECTION(Mode.Name) {
        JITEnv Env(Mode);
        fextl::vector<uint8_t> Code;
        // SSE2 pmaddwd xmm0, xmm1 (must preserve ymm0[255:128])
        AppendPmaddwdXmm(Code, 0, 1);
        // AVX 128-bit vpmaddwd xmm2, xmm3, xmm4 (must zero ymm2[255:128])
        AppendVPmaddwd(Code, false, 2, 3, 4);
        // AVX2 256-bit vpmaddwd ymm5, ymm6, ymm7 (computes all 8x int32 lanes)
        AppendVPmaddwd(Code, true, 5, 6, 7);
        AppendRet(Code);
        Env.LoadCode(Code);

        const uint64_t SentinelHi0 = 0xCAFE'BABE'1234'5678ULL;
        const uint64_t SentinelHi1 = 0xFEED'FACE'8765'4321ULL;

        auto RunWideCase = [&](const YmmVal& A, const YmmVal& B) {
          Env.ResetRunState();
          Env.SetYmm(0, {A[0], A[1], SentinelHi0, SentinelHi1});
          Env.SetYmm(1, B);
          Env.SetYmm(2, {0, 0, SentinelHi0, SentinelHi1});
          Env.SetYmm(3, A);
          Env.SetYmm(4, B);
          Env.SetYmm(6, A);
          Env.SetYmm(7, B);
          Env.Execute();

          const YmmVal ExpSSE {RefPmaddwd64(A[0], B[0]), RefPmaddwd64(A[1], B[1]), SentinelHi0, SentinelHi1};
          const YmmVal ExpVEX128 {RefPmaddwd64(A[0], B[0]), RefPmaddwd64(A[1], B[1]), 0ULL, 0ULL};
          const YmmVal ExpVEX256 {
            RefPmaddwd64(A[0], B[0]),
            RefPmaddwd64(A[1], B[1]),
            RefPmaddwd64(A[2], B[2]),
            RefPmaddwd64(A[3], B[3]),
          };

          REQUIRE(Env.GetYmm(0) == ExpSSE);
          REQUIRE(Env.GetYmm(2) == ExpVEX128);
          REQUIRE(Env.GetYmm(5) == ExpVEX256);
        };

        // Cover all edge pairs across all 4x 64-bit chunks of YMM.
        for (size_t i = 0; i < EdgePairs.size(); ++i) {
          const auto& P0 = EdgePairs[i];
          const auto& P1 = EdgePairs[(i + 3) % EdgePairs.size()];
          const auto& P2 = EdgePairs[(i + 5) % EdgePairs.size()];
          const auto& P3 = EdgePairs[(i + 7) % EdgePairs.size()];
          RunWideCase({P0.first, P1.first, P2.first, P3.first}, {P0.second, P1.second, P2.second, P3.second});
        }

        // Deterministic PRNG sweep across 256 wide vectors.
        uint64_t Seed = 0x5650'4D41'4444'5744ULL;
        for (size_t i = 0; i < 256; ++i) {
          const YmmVal A {SplitMix64(Seed), SplitMix64(Seed), SplitMix64(Seed), SplitMix64(Seed)};
          const YmmVal B {SplitMix64(Seed), SplitMix64(Seed), SplitMix64(Seed), SplitMix64(Seed)};
          RunWideCase(A, B);
        }
      }
    }
  }
}

#endif
