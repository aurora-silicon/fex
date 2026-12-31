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

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <sys/mman.h>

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
  bool EnableSVE256;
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
  return !Mode.EnableSVE256 || Native.SupportsSVE256();
#endif
}

size_t CountDisasmLines(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find(Needle) != std::string_view::npos) {
      ++Count;
    }
  }
  return Count;
}

struct JITEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* RegionBuf {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  bool UsesSVE256 {};
  bool DisasmEnabled {};
  DisasmCapture Capture;

  static constexpr size_t CodeBufSize = 4096 * 2;
  static constexpr size_t DataBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;
  static constexpr size_t TotalRegionSize = CodeBufSize + DataBufSize + StackBufSize;

  explicit JITEnv(const ModeSpec& Mode, bool EnableDisasm = false)
    : DisasmEnabled(EnableDisasm) {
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

    void* Ptr = ::mmap(nullptr, TotalRegionSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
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
      ::munmap(RegionBuf, TotalRegionSize);
    }
    FEXCore::Config::Shutdown();
  }

  void RegisterStopMapping() {
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    auto WLk = Cache->AcquireWriteLock();
    const std::array<uint64_t, 1> Pages {StopRIP & FEXCore::Utils::FEX_PAGE_MASK};
    Cache->Shared->AddBlockMapping(StopRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(CodeBuf);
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
      Capture.Compile(*CTX, Thread, CodeRIP(), 0);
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
      Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
    }
  }

  YmmVal GetYmm(uint32_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      return {State.xmm.avx.data[Reg][0], State.xmm.avx.data[Reg][1], State.xmm.avx.data[Reg][2], State.xmm.avx.data[Reg][3]};
    }
    return {State.xmm.sse.data[Reg][0], State.xmm.sse.data[Reg][1], State.avx_high[Reg][0], State.avx_high[Reg][1]};
  }

  void ResetRunState(uint64_t RDI = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.pf_raw = 1;
    Frame->State.af_raw = 0;

    const uint64_t StackTop = reinterpret_cast<uint64_t>(StackBuf + StackBufSize - 256);
    std::memcpy(reinterpret_cast<void*>(StackTop), &StopRIP, sizeof(StopRIP));
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
  }

  void Execute() {
    CTX->ExecuteThread(Thread);
  }
};

// x86-64 byte encoders (registers 0..7)
uint8_t ModRMReg(uint8_t Reg, uint8_t RM) {
  return static_cast<uint8_t>(0xC0U | ((Reg & 7U) << 3) | (RM & 7U));
}

void AppendVEX3(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Vvvv, uint8_t Opcode, uint8_t ModRM) {
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(0xE0U | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>(((~Vvvv & 0xFU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 3U)));
  Out.push_back(Opcode);
  Out.push_back(ModRM);
}

void AppendRet(fextl::vector<uint8_t>& Out) {
  Out.push_back(0xC3);
}

// SSE encoders
void AppendMovapsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x0F);
  Out.push_back(0x28);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendAndpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x0F);
  Out.push_back(0x54);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendAndnpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x0F);
  Out.push_back(0x55);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendOrpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x0F);
  Out.push_back(0x56);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendPcmpeqdReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0x76);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendPxorReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0xEF);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendPandReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0xDB);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendPandnReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0xDF);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendPorReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0xEB);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendCmppsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.push_back(0x0F);
  Out.push_back(0xC2);
  Out.push_back(ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendBlendvpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0x38);
  Out.push_back(0x14);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendShufpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.push_back(0x0F);
  Out.push_back(0xC6);
  Out.push_back(ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendInsertpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0x3A);
  Out.push_back(0x21);
  Out.push_back(ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

// VEX encoders
void AppendVCmppsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVCmppdReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVPcmpeqbReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0x74, ModRMReg(Dst, Src2));
}

void AppendVPcmpeqdReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0x76, ModRMReg(Dst, Src2));
}

void AppendVPcmpeqqReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 1, L256, Src1, 0x29, ModRMReg(Dst, Src2));
}

void AppendVAndpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0x54, ModRMReg(Dst, Src2));
}

void AppendVAndnpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0x55, ModRMReg(Dst, Src2));
}

void AppendVOrpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0x56, ModRMReg(Dst, Src2));
}

void AppendVXorpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0x57, ModRMReg(Dst, Src2));
}

void AppendVPandReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0xDB, ModRMReg(Dst, Src2));
}

void AppendVPandnReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0xDF, ModRMReg(Dst, Src2));
}

void AppendVPorReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0xEB, ModRMReg(Dst, Src2));
}

void AppendVPxorReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 1, L256, Src1, 0xEF, ModRMReg(Dst, Src2));
}

void AppendVBlendvpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t MaskReg) {
  AppendVEX3(Out, 3, 1, L256, Src1, 0x4A, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>(MaskReg << 4));
}

void AppendVBlendvpdReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t MaskReg) {
  AppendVEX3(Out, 3, 1, L256, Src1, 0x4B, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>(MaskReg << 4));
}

void AppendVPblendvbReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t MaskReg) {
  AppendVEX3(Out, 3, 1, L256, Src1, 0x4C, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>(MaskReg << 4));
}

void AppendVShufpsReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0xC6, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVPshufdReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 1, L256, 0, 0x70, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVInsertpsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, false, Src1, 0x21, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVInsertpsMemRdi(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Imm, int8_t Disp = 0) {
  const uint8_t ModRM = Disp == 0 ? static_cast<uint8_t>(((Dst & 7U) << 3) | 7U) : static_cast<uint8_t>(0x40U | ((Dst & 7U) << 3) | 7U);
  AppendVEX3(Out, 3, 1, false, Src1, 0x21, ModRM);
  if (Disp != 0) {
    Out.push_back(static_cast<uint8_t>(Disp));
  }
  Out.push_back(Imm);
}

YmmVal RefBlend32(const YmmVal& FalseV, const YmmVal& TrueV, const YmmVal& MaskV, bool L256) {
  YmmVal Out {};
  const size_t Lanes = L256 ? 8 : 4;
  std::array<uint32_t, 8> F {}, T {}, M {}, R {};
  std::memcpy(F.data(), FalseV.data(), 32);
  std::memcpy(T.data(), TrueV.data(), 32);
  std::memcpy(M.data(), MaskV.data(), 32);
  for (size_t i = 0; i < Lanes; ++i) {
    R[i] = (M[i] & 0x80000000U) ? T[i] : F[i];
  }
  std::memcpy(Out.data(), R.data(), 32);
  return Out;
}

YmmVal RefBlend64(const YmmVal& FalseV, const YmmVal& TrueV, const YmmVal& MaskV, bool L256) {
  YmmVal Out {};
  const size_t Lanes = L256 ? 4 : 2;
  for (size_t i = 0; i < Lanes; ++i) {
    Out[i] = (MaskV[i] & (1ULL << 63)) ? TrueV[i] : FalseV[i];
  }
  return Out;
}

YmmVal RefBlend8(const YmmVal& FalseV, const YmmVal& TrueV, const YmmVal& MaskV, bool L256) {
  YmmVal Out {};
  const size_t Lanes = L256 ? 32 : 16;
  std::array<uint8_t, 32> F {}, T {}, M {}, R {};
  std::memcpy(F.data(), FalseV.data(), 32);
  std::memcpy(T.data(), TrueV.data(), 32);
  std::memcpy(M.data(), MaskV.data(), 32);
  for (size_t i = 0; i < Lanes; ++i) {
    R[i] = (M[i] & 0x80U) ? T[i] : F[i];
  }
  std::memcpy(Out.data(), R.data(), 32);
  return Out;
}

YmmVal RefShufps(const YmmVal& A, const YmmVal& B, uint8_t Imm, bool L256, bool PreserveHigh) {
  std::array<uint32_t, 8> Av {}, Bv {}, Rv {};
  std::memcpy(Av.data(), A.data(), 32);
  std::memcpy(Bv.data(), B.data(), 32);
  if (PreserveHigh) {
    for (size_t i = 4; i < 8; ++i) {
      Rv[i] = Av[i];
    }
  }
  const size_t Num128 = L256 ? 2 : 1;
  for (size_t h = 0; h < Num128; ++h) {
    const size_t Base = h * 4;
    Rv[Base + 0] = Av[Base + ((Imm >> 0) & 3U)];
    Rv[Base + 1] = Av[Base + ((Imm >> 2) & 3U)];
    Rv[Base + 2] = Bv[Base + ((Imm >> 4) & 3U)];
    Rv[Base + 3] = Bv[Base + ((Imm >> 6) & 3U)];
  }
  YmmVal Out {};
  std::memcpy(Out.data(), Rv.data(), 32);
  return Out;
}

YmmVal RefInsertps(const YmmVal& A, const YmmVal& B, uint8_t Imm, bool FromMem, bool PreserveHigh) {
  std::array<uint32_t, 8> Av {}, Bv {}, Rv {};
  std::memcpy(Av.data(), A.data(), 32);
  std::memcpy(Bv.data(), B.data(), 32);
  for (size_t i = 0; i < 4; ++i) {
    Rv[i] = Av[i];
  }
  if (PreserveHigh) {
    for (size_t i = 4; i < 8; ++i) {
      Rv[i] = Av[i];
    }
  }
  const uint8_t CountS = FromMem ? 0 : ((Imm >> 6) & 3U);
  const uint8_t CountD = (Imm >> 4) & 3U;
  const uint8_t ZMask = Imm & 0xFU;
  Rv[CountD] = Bv[CountS];
  for (size_t i = 0; i < 4; ++i) {
    if (ZMask & (1U << i)) {
      Rv[i] = 0;
    }
  }
  YmmVal Out {};
  std::memcpy(Out.data(), Rv.data(), 32);
  return Out;
}

YmmVal RefBitwiseSelect(const YmmVal& Mask, const YmmVal& TrueV, const YmmVal& FalseV, bool L256) {
  YmmVal Out {};
  const size_t Words = L256 ? 4 : 2;
  for (size_t i = 0; i < Words; ++i) {
    Out[i] = (Mask[i] & TrueV[i]) | ((~Mask[i]) & FalseV[i]);
  }
  return Out;
}

YmmVal RefAndn(const YmmVal& Mask, const YmmVal& FalseV, bool L256) {
  YmmVal Out {};
  const size_t Words = L256 ? 4 : 2;
  for (size_t i = 0; i < Words; ++i) {
    Out[i] = (~Mask[i]) & FalseV[i];
  }
  return Out;
}

YmmVal MakeFloats(std::array<float, 8> Vals) {
  YmmVal Out {};
  std::memcpy(Out.data(), Vals.data(), 32);
  return Out;
}

YmmVal MakeDoubles(std::array<double, 4> Vals) {
  YmmVal Out {};
  std::memcpy(Out.data(), Vals.data(), 32);
  return Out;
}

constexpr std::array<ModeSpec, 2> kModes {{
  {"AdvSIMD", false},
  {"SVE256", true},
}};
} // namespace

TEST_CASE("AdvSIMD variable blend canonical mask sshr elimination and negative safety guards", "[AdvSIMDBlendSelectShuf]") {
  const auto Native = ProbeNativeHostFeatures();

  for (const auto& Mode : kModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, !Mode.EnableSVE256);

      const YmmVal F1 = MakeFloats({-2.0f, 3.0f, 1.0f, 5.0f, 0.0f, 9.0f, -4.0f, 2.0f});
      const YmmVal F2 = MakeFloats({1.0f, 2.0f, 1.0f, 7.0f, -1.0f, 9.0f, 0.0f, 1.0f});
      const YmmVal FalseV {0x1111222233334444ULL, 0x5555666677778888ULL, 0x9999AAAABBBBCCCCULL, 0xDDDDEEEEFFFF0001ULL};
      const YmmVal TrueV {0xA0A1A2A3A4A5A6A7ULL, 0xB0B1B2B3B4B5B6B7ULL, 0xC0C1C2C3C4C5C6C7ULL, 0xD0D1D2D3D4D5D6D7ULL};

      // 1. Canonical vcmpps + vblendvps (256-bit): 0 sshr on AdvSIMD, bit-exact.
      {
        fextl::vector<uint8_t> Code;
        AppendVCmppsReg(Code, true, 3, 6, 7, 1); // LT_OQ
        AppendVBlendvpsReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, F1);
        Env.SetYmm(7, F2);
        Env.Execute();
        const YmmVal Mask = Env.GetYmm(3);
        CHECK(Env.GetYmm(0) == RefBlend32(FalseV, TrueV, Mask, true));
      }

      // 2. Canonical vcmppd + bitwise vpor + vblendvpd (256-bit): 0 sshr, bit-exact.
      {
        fextl::vector<uint8_t> Code;
        AppendVCmppdReg(Code, true, 3, 6, 7, 1);
        AppendVPcmpeqqReg(Code, true, 4, 6, 7);
        AppendVPorReg(Code, true, 3, 3, 4);
        AppendVBlendvpdReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, MakeDoubles({1.0, 5.0, 3.0, -2.0}));
        Env.SetYmm(7, MakeDoubles({2.0, 5.0, 1.0, 0.0}));
        Env.Execute();
        const YmmVal Mask = Env.GetYmm(3);
        CHECK(Env.GetYmm(0) == RefBlend64(FalseV, TrueV, Mask, true));
      }

      // 3. Canonical vpcmpeqb + vpblendvb (256-bit) and shuffled vpshufd(vpcmpeqd) + vblendvps: 0 sshr.
      {
        fextl::vector<uint8_t> Code;
        AppendVPcmpeqbReg(Code, true, 3, 6, 7);
        AppendVPblendvbReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, {0x0102030405060708ULL, 0x1020304050607080ULL, 0xAA00BB00CC00DD00ULL, 0x1122334455667788ULL});
        Env.SetYmm(7, {0x0199039905990708ULL, 0x1020994050997080ULL, 0xAA00BB11CC00DD11ULL, 0x1199334499667788ULL});
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBlend8(FalseV, TrueV, Env.GetYmm(3), true));
      }
      {
        fextl::vector<uint8_t> Code;
        AppendVPcmpeqdReg(Code, true, 3, 6, 7);
        AppendVPshufdReg(Code, true, 3, 3, 0xB1);
        AppendVBlendvpsReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, {0x0000000100000002ULL, 0x0000000300000004ULL, 0x0000000500000006ULL, 0x0000000700000008ULL});
        Env.SetYmm(7, {0x0000000199999999ULL, 0x9999999900000004ULL, 0x0000000500000006ULL, 0x9999999999999999ULL});
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBlend32(FalseV, TrueV, Env.GetYmm(3), true));
      }

      // 4. SSE4.1 canonical cmpps -> blendvps (XMM0 implicit mask, upper 128 preserved).
      {
        fextl::vector<uint8_t> Code;
        AppendCmppsReg(Code, 0, 6, 1);
        AppendBlendvpsReg(Code, 1, 2);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(0, F1);
        Env.SetYmm(6, F2);
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.Execute();
        YmmVal Expected = RefBlend32(FalseV, TrueV, Env.GetYmm(0), false);
        Expected[2] = FalseV[2];
        Expected[3] = FalseV[3];
        CHECK(Env.GetYmm(1) == Expected);
      }

      // 5. NEGATIVE SAFETY GUARD (CRITICAL):
      // vpcmpeqb (8-bit canonical) -> vblendvps (32-bit blend) MUST emit sshr!
      // Test byte layouts [0x00,0x00,0x00,0xFF] (MSB=1 -> full 32-bit TrueV!) and
      // [0xFF,0x00,0x00,0x00] (MSB=0 -> full 32-bit FalseV!).
      {
        fextl::vector<uint8_t> Code;
        AppendVPcmpeqbReg(Code, true, 3, 6, 7);
        AppendVBlendvpsReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") >= 2);
        }
#endif
        // Lane0: byte3 eq -> 0xFF000000 (MSB=1)
        // Lane1: byte0 eq -> 0x000000FF (MSB=0)
        // Lane2: byte3&0 eq -> 0xFF0000FF (MSB=1)
        // Lane3: byte1 eq -> 0x0000FF00 (MSB=0)
        const YmmVal A {0xAA11223344556677ULL, 0x1122334455667788ULL, 0xAA11223344556677ULL, 0x1122334455667788ULL};
        const YmmVal B {0x0000003344000000ULL, 0x0000330055000088ULL, 0x0000003344000000ULL, 0x0000330055000088ULL};
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, A);
        Env.SetYmm(7, B);
        Env.Execute();
        const YmmVal Mask = Env.GetYmm(3);
        CHECK(Mask[0] == 0x000000FF'FF000000ULL);
        CHECK(Mask[1] == 0x0000FF00'FF0000FFULL);
        CHECK(Env.GetYmm(0) == RefBlend32(FalseV, TrueV, Mask, true));
      }

      // 6. NEGATIVE SAFETY GUARD: vpcmpeqd (32-bit canonical) -> vblendvpd (64-bit blend) MUST emit sshr!
      {
        fextl::vector<uint8_t> Code;
        AppendVPcmpeqdReg(Code, true, 3, 6, 7);
        AppendVBlendvpdReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") >= 2);
        }
#endif
        // Qword 0: hi32 eq, lo32 neq -> 0xFFFFFFFF_00000000 (bit63=1 -> full TrueV!)
        // Qword 1: hi32 neq, lo32 eq -> 0x00000000_FFFFFFFF (bit63=0 -> full FalseV!)
        const YmmVal A {0x1111111122222222ULL, 0x3333333344444444ULL, 0x5555555566666666ULL, 0x7777777788888888ULL};
        const YmmVal B {0x1111111199999999ULL, 0x9999999944444444ULL, 0x5555555599999999ULL, 0x9999999988888888ULL};
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, A);
        Env.SetYmm(7, B);
        Env.Execute();
        const YmmVal Mask = Env.GetYmm(3);
        CHECK(Mask[0] == 0xFFFFFFFF'00000000ULL);
        CHECK(Mask[1] == 0x00000000'FFFFFFFFULL);
        CHECK(Env.GetYmm(0) == RefBlend64(FalseV, TrueV, Mask, true));
      }

      // 7. Reused non-canonical mask across 3 blends: only 1 sshr per 128-bit lane (2 total on AdvSIMD, not 6)!
      {
        fextl::vector<uint8_t> Code;
        AppendVBlendvpsReg(Code, true, 0, 1, 2, 3);
        AppendVBlendvpsReg(Code, true, 4, 2, 1, 3);
        AppendVBlendvpsReg(Code, true, 5, 6, 7, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 2);
        }
#endif
        const YmmVal NonCanonMask {0x7FFFFFFF'80000001ULL, 0x80000000'00000000ULL, 0x00000001'FFFFFFFEULL, 0x80123456'7FEDCBA9ULL};
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(3, NonCanonMask);
        Env.SetYmm(6, F1);
        Env.SetYmm(7, F2);
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBlend32(FalseV, TrueV, NonCanonMask, true));
        CHECK(Env.GetYmm(4) == RefBlend32(TrueV, FalseV, NonCanonMask, true));
        CHECK(Env.GetYmm(5) == RefBlend32(F1, F2, NonCanonMask, true));
      }

      // 8. Zero-source blend folding (`SrcFalse == 0` -> AND, `SrcTrue == 0` -> BIC) and all-ones/all-zero mask folding.
      {
        fextl::vector<uint8_t> Code;
        AppendVPxorReg(Code, true, 1, 1, 1);
        AppendVCmppsReg(Code, true, 3, 6, 7, 1);
        AppendVBlendvpsReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "bsl") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "bit") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "bif") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "and v") >= 2);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(2, TrueV);
        Env.SetYmm(6, F1);
        Env.SetYmm(7, F2);
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBlend32(YmmVal {}, TrueV, Env.GetYmm(3), true));
      }
      {
        fextl::vector<uint8_t> Code;
        AppendVPxorReg(Code, true, 2, 2, 2);
        AppendVCmppsReg(Code, true, 3, 6, 7, 1);
        AppendVBlendvpsReg(Code, true, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountDisasmLines(Env.Capture.Lines, "sshr") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "bic v") >= 2);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, FalseV);
        Env.SetYmm(6, F1);
        Env.SetYmm(7, F2);
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBlend32(FalseV, YmmVal {}, Env.GetYmm(3), true));
      }

      // 9. 128-bit VEX zero-mask / all-ones-mask must still zero upper 128 bits (especially on SVE256!).
      {
        fextl::vector<uint8_t> Code;
        AppendVPxorReg(Code, false, 3, 3, 3);
        AppendVBlendvpsReg(Code, false, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, TrueV);
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.Execute();
        CHECK(Env.GetYmm(0) == YmmVal {FalseV[0], FalseV[1], 0ULL, 0ULL});
      }
      {
        fextl::vector<uint8_t> Code;
        AppendVPcmpeqdReg(Code, false, 3, 3, 3);
        AppendVBlendvpsReg(Code, false, 0, 1, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, FalseV);
        Env.SetYmm(1, FalseV);
        Env.SetYmm(2, TrueV);
        Env.Execute();
        CHECK(Env.GetYmm(0) == YmmVal {TrueV[0], TrueV[1], 0ULL, 0ULL});
      }
    }
  }
}

TEST_CASE("AdvSIMD bitwise select fusion (AND + ANDN + OR/XOR -> VBSL)", "[AdvSIMDBlendSelectShuf]") {
  const auto Native = ProbeNativeHostFeatures();

  const YmmVal Mask {0x5A3CF00F12345678ULL, 0xDEADBEEF87654321ULL, 0x0F0F00FF55AA33CCULL, 0xCAFEBABE13579BDFULL};
  const YmmVal TrueV {0x1122334455667788ULL, 0x99AABBCCDDEEFF00ULL, 0x1020304050607080ULL, 0x90A0B0C0D0E0F001ULL};
  const YmmVal FalseV {0xF0E1D2C3B4A59687ULL, 0x78695A4B3C2D1E0FULL, 0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};

  for (const auto& Mode : kModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, !Mode.EnableSVE256);

      // 1. 256-bit AVX2 live-out intermediate ymm3 (Dest == True reg ymm2 -> bif on low, bsl/bif on high).
      {
        fextl::vector<uint8_t> Code;
        AppendVAndpsReg(Code, true, 2, 1, 2);  // ymm2 = M & X
        AppendVAndnpsReg(Code, true, 3, 1, 4); // ymm3 = ~M & Y (live-out!)
        AppendVOrpsReg(Code, true, 2, 2, 3);   // ymm2 = (M & X) | (~M & Y)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          const size_t SelectInsns = CountDisasmLines(Env.Capture.Lines, "bsl") + CountDisasmLines(Env.Capture.Lines, "bit") +
                                     CountDisasmLines(Env.Capture.Lines, "bif");
          CHECK(SelectInsns >= 2);
          CHECK(CountDisasmLines(Env.Capture.Lines, "and v") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "orr v") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, Mask);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(4, FalseV);
        Env.Execute();
        CHECK(Env.GetYmm(2) == RefBitwiseSelect(Mask, TrueV, FalseV, true));
        CHECK(Env.GetYmm(3) == RefAndn(Mask, FalseV, true));
      }

      // 2. 256-bit AVX2 reversed order (vpandn first, vpand second, vpor(andn, and), live-out intermediate).
      {
        fextl::vector<uint8_t> Code;
        AppendVPandnReg(Code, true, 3, 1, 4); // ymm3 = ~M & Y (live-out!)
        AppendVPandReg(Code, true, 0, 2, 1);  // ymm0 = X & M (commuted mask arg)
        AppendVPorReg(Code, true, 0, 3, 0);   // ymm0 = ymm3 | ymm0
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          const size_t SelectInsns = CountDisasmLines(Env.Capture.Lines, "bsl") + CountDisasmLines(Env.Capture.Lines, "bit") +
                                     CountDisasmLines(Env.Capture.Lines, "bif");
          CHECK(SelectInsns >= 2);
          CHECK(CountDisasmLines(Env.Capture.Lines, "and v") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "orr v") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, Mask);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(4, FalseV);
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBitwiseSelect(Mask, TrueV, FalseV, true));
        CHECK(Env.GetYmm(3) == RefAndn(Mask, FalseV, true));
      }

      // 3. 256-bit AVX2 XOR join with both intermediates killed: RFCE folds low 3->1, high folds 3->1!
      {
        fextl::vector<uint8_t> Code;
        AppendVAndpsReg(Code, true, 0, 1, 2);
        AppendVAndnpsReg(Code, true, 3, 1, 4);
        AppendVXorpsReg(Code, true, 0, 0, 3);
        AppendVPxorReg(Code, true, 3, 3, 3); // Kills ymm3 before exit!
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          const size_t SelectInsns = CountDisasmLines(Env.Capture.Lines, "bsl") + CountDisasmLines(Env.Capture.Lines, "bit") +
                                     CountDisasmLines(Env.Capture.Lines, "bif");
          CHECK(SelectInsns >= 2);
          CHECK(CountDisasmLines(Env.Capture.Lines, "and v") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "bic v") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "eor v") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, Mask);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(4, FalseV);
        Env.Execute();
        CHECK(Env.GetYmm(0) == RefBitwiseSelect(Mask, TrueV, FalseV, true));
        CHECK(Env.GetYmm(3) == YmmVal {});
      }

      // 4. SSE2 copy-forwarded bitwise select (movaps xmm3, xmm1; andps xmm2, xmm1; andnps xmm3, xmm4; orps xmm2, xmm3).
      {
        fextl::vector<uint8_t> Code;
        AppendMovapsReg(Code, 3, 1);
        AppendAndpsReg(Code, 2, 1);
        AppendAndnpsReg(Code, 3, 4);
        AppendOrpsReg(Code, 2, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          const size_t SelectInsns = CountDisasmLines(Env.Capture.Lines, "bsl") + CountDisasmLines(Env.Capture.Lines, "bit") +
                                     CountDisasmLines(Env.Capture.Lines, "bif");
          CHECK(SelectInsns >= 1);
          CHECK(CountDisasmLines(Env.Capture.Lines, "and v") == 0);
          CHECK(CountDisasmLines(Env.Capture.Lines, "orr v") == 0);
        }
#endif
        Env.ResetRunState();
        Env.SetYmm(1, Mask);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(4, FalseV);
        Env.Execute();
        YmmVal Expected = RefBitwiseSelect(Mask, TrueV, FalseV, false);
        Expected[2] = TrueV[2];
        Expected[3] = TrueV[3];
        CHECK(Env.GetYmm(2) == Expected);
        YmmVal Expected3 = RefAndn(Mask, FalseV, false);
        CHECK(Env.GetYmm(3)[0] == Expected3[0]);
        CHECK(Env.GetYmm(3)[1] == Expected3[1]);
      }

      // 5. Negative guard: mismatched masks must NOT fuse!
      {
        fextl::vector<uint8_t> Code;
        AppendVAndpsReg(Code, true, 0, 1, 2);  // M1 & X
        AppendVAndnpsReg(Code, true, 3, 5, 4); // ~M2 & Y (different mask!)
        AppendVOrpsReg(Code, true, 0, 0, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        const YmmVal Mask2 {0x0123456789ABCDEFULL, 0x1111111122222222ULL, 0x3333333344444444ULL, 0x5555555566666666ULL};
        Env.ResetRunState();
        Env.SetYmm(1, Mask);
        Env.SetYmm(2, TrueV);
        Env.SetYmm(4, FalseV);
        Env.SetYmm(5, Mask2);
        Env.Execute();
        YmmVal Expected {};
        for (size_t i = 0; i < 4; ++i) {
          Expected[i] = (Mask[i] & TrueV[i]) | ((~Mask2[i]) & FalseV[i]);
        }
        CHECK(Env.GetYmm(0) == Expected);
      }

      // 6. All-ones mask folding in TryEmitBitwiseSelectLow (SSE pand/pandn/por and AVX vandps/vandnps/vorps).
      // Exact SSE reproducer: pcmpeqd xmm0,xmm0; movaps xmm3,xmm0; pand xmm1,xmm0; pandn xmm3,xmm2; por xmm1,xmm3
      // Result aliases KilledLoad (FreshTrue == KilledLoad), which must not be deleted during cleanup.
      {
        fextl::vector<uint8_t> Code;
        AppendPcmpeqdReg(Code, 0, 0);
        AppendMovapsReg(Code, 3, 0);
        AppendPandReg(Code, 1, 0);
        AppendPandnReg(Code, 3, 2);
        AppendPorReg(Code, 1, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, Mask);
        Env.SetYmm(1, TrueV);
        Env.SetYmm(2, FalseV);
        Env.SetYmm(3, Mask);
        Env.Execute();
        CHECK(Env.GetYmm(1) == TrueV);
        CHECK(Env.GetYmm(3) == YmmVal {0ULL, 0ULL, Mask[2], Mask[3]});
      }
      for (bool L256 : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendVPcmpeqdReg(Code, L256, 0, 0, 0);
        AppendVAndpsReg(Code, L256, 1, 0, 1);  // KilledXMM=1, PullTrue=Load(xmm1) -> FreshTrue == KilledLoad
        AppendVAndnpsReg(Code, L256, 3, 0, 2); // OtherXMM=3 (live-out)
        AppendVOrpsReg(Code, L256, 1, 1, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, Mask);
        Env.SetYmm(1, TrueV);
        Env.SetYmm(2, FalseV);
        Env.SetYmm(3, Mask);
        Env.Execute();
        const YmmVal Expected = L256 ? TrueV : YmmVal {TrueV[0], TrueV[1], 0ULL, 0ULL};
        CHECK(Env.GetYmm(1) == Expected);
        CHECK(Env.GetYmm(3) == YmmVal {});
      }

      // 7. All-zeros mask folding in TryEmitBitwiseSelectLow (SSE pxor + pand/pandn/por and AVX vxorps + vandps/vandnps/vorps).
      {
        // SSE: KilledXMM = xmm1 (pand), Result = FreshFalse (Load(xmm2))
        fextl::vector<uint8_t> Code;
        AppendPxorReg(Code, 0, 0);
        AppendMovapsReg(Code, 3, 0);
        AppendPandReg(Code, 1, 0);
        AppendPandnReg(Code, 3, 2);
        AppendPorReg(Code, 1, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, Mask);
        Env.SetYmm(1, TrueV);
        Env.SetYmm(2, FalseV);
        Env.SetYmm(3, Mask);
        Env.Execute();
        CHECK(Env.GetYmm(1) == YmmVal {FalseV[0], FalseV[1], TrueV[2], TrueV[3]});
        CHECK(Env.GetYmm(3) == YmmVal {FalseV[0], FalseV[1], Mask[2], Mask[3]});
      }
      {
        // SSE: KilledXMM = xmm3 (pandn), Result = FreshFalse (Load(xmm2))
        fextl::vector<uint8_t> Code;
        AppendPxorReg(Code, 0, 0);
        AppendMovapsReg(Code, 3, 0);
        AppendPandReg(Code, 1, 0);
        AppendPandnReg(Code, 3, 2);
        AppendPorReg(Code, 3, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, Mask);
        Env.SetYmm(1, TrueV);
        Env.SetYmm(2, FalseV);
        Env.SetYmm(3, Mask);
        Env.Execute();
        CHECK(Env.GetYmm(3) == YmmVal {FalseV[0], FalseV[1], Mask[2], Mask[3]});
        CHECK(Env.GetYmm(1) == YmmVal {0ULL, 0ULL, TrueV[2], TrueV[3]});
      }
      for (bool L256 : {false, true}) {
        // AVX: Result == KilledLoad (vandnps overwrites xmm2, PullFalse = Load(xmm2))
        {
          fextl::vector<uint8_t> Code;
          AppendVXorpsReg(Code, L256, 0, 0, 0);
          AppendVAndpsReg(Code, L256, 3, 0, 1);  // OtherXMM=3
          AppendVAndnpsReg(Code, L256, 2, 0, 2); // KilledXMM=2, FreshFalse == KilledLoad
          AppendVOrpsReg(Code, L256, 2, 3, 2);
          AppendRet(Code);
          Env.CompileOnly(Code);
          Env.ResetRunState();
          Env.SetYmm(0, Mask);
          Env.SetYmm(1, TrueV);
          Env.SetYmm(2, FalseV);
          Env.SetYmm(3, Mask);
          Env.Execute();
          const YmmVal Expected = L256 ? FalseV : YmmVal {FalseV[0], FalseV[1], 0ULL, 0ULL};
          CHECK(Env.GetYmm(2) == Expected);
          CHECK(Env.GetYmm(3) == YmmVal {});
        }
        // AVX: Result == OtherLoad (vandnps pulls xmm2 written by earlier vandps)
        {
          fextl::vector<uint8_t> Code;
          AppendVXorpsReg(Code, L256, 0, 0, 0);
          AppendVAndpsReg(Code, L256, 2, 0, 1);  // OtherXMM=2
          AppendVAndnpsReg(Code, L256, 3, 0, 2); // KilledXMM=3, PullFalse=Load(xmm2) -> FreshFalse == OtherLoad
          AppendVOrpsReg(Code, L256, 3, 3, 2);
          AppendRet(Code);
          Env.CompileOnly(Code);
          Env.ResetRunState();
          Env.SetYmm(0, Mask);
          Env.SetYmm(1, TrueV);
          Env.SetYmm(2, FalseV);
          Env.SetYmm(3, Mask);
          Env.Execute();
          CHECK(Env.GetYmm(3) == YmmVal {});
          CHECK(Env.GetYmm(2) == YmmVal {});
        }
      }

      // 8. Equal-inputs folding (FreshTrue == FreshFalse) in TryEmitBitwiseSelectLow (SSE pand/pandn/por and AVX vandps/vandnps/vorps).
      {
        // SSE: both pandn and pand read xmm1, por writes xmm1 -> FreshTrue == FreshFalse == KilledLoad
        fextl::vector<uint8_t> Code;
        AppendMovapsReg(Code, 3, 0);
        AppendPandnReg(Code, 3, 1);
        AppendPandReg(Code, 1, 0);
        AppendPorReg(Code, 1, 3);
        AppendRet(Code);
        Env.CompileOnly(Code);
        Env.ResetRunState();
        Env.SetYmm(0, Mask);
        Env.SetYmm(1, TrueV);
        Env.SetYmm(3, FalseV);
        Env.Execute();
        CHECK(Env.GetYmm(1) == TrueV);
        const YmmVal Expected3 = RefAndn(Mask, TrueV, false);
        CHECK(Env.GetYmm(3) == YmmVal {Expected3[0], Expected3[1], FalseV[2], FalseV[3]});
      }
      for (bool L256 : {false, true}) {
        // AVX: equal inputs with Dest == Src (FreshTrue == FreshFalse == KilledLoad)
        {
          fextl::vector<uint8_t> Code;
          AppendVAndnpsReg(Code, L256, 3, 0, 1); // OtherXMM=3
          AppendVAndpsReg(Code, L256, 1, 0, 1);  // KilledXMM=1, Dest == Src == xmm1
          AppendVOrpsReg(Code, L256, 1, 1, 3);
          AppendRet(Code);
          Env.CompileOnly(Code);
          Env.ResetRunState();
          Env.SetYmm(0, Mask);
          Env.SetYmm(1, TrueV);
          Env.SetYmm(3, FalseV);
          Env.Execute();
          const YmmVal Expected = L256 ? TrueV : YmmVal {TrueV[0], TrueV[1], 0ULL, 0ULL};
          CHECK(Env.GetYmm(1) == Expected);
          CHECK(Env.GetYmm(3) == RefAndn(Mask, TrueV, L256));
        }
        // AVX: equal inputs with Dest != Src (both vandps and vandnps read xmm2)
        {
          fextl::vector<uint8_t> Code;
          AppendVAndpsReg(Code, L256, 1, 0, 2);  // KilledXMM=1
          AppendVAndnpsReg(Code, L256, 3, 0, 2); // OtherXMM=3
          AppendVOrpsReg(Code, L256, 1, 1, 3);
          AppendRet(Code);
          Env.CompileOnly(Code);
          Env.ResetRunState();
          Env.SetYmm(0, Mask);
          Env.SetYmm(1, FalseV);
          Env.SetYmm(2, TrueV);
          Env.SetYmm(3, FalseV);
          Env.Execute();
          const YmmVal Expected = L256 ? TrueV : YmmVal {TrueV[0], TrueV[1], 0ULL, 0ULL};
          CHECK(Env.GetYmm(1) == Expected);
          CHECK(Env.GetYmm(3) == RefAndn(Mask, TrueV, L256));
        }
      }
    }
  }
}

TEST_CASE("Exhaustive SHUFPS/VSHUFPS (all 256 immediates) and INSERTPS/VINSERTPS (all 256 immediates)", "[AdvSIMDBlendSelectShuf]") {
  const auto Native = ProbeNativeHostFeatures();

  const YmmVal A {0xA1A1A1A1A0A0A0A0ULL, 0xA3A3A3A3A2A2A2A2ULL, 0xA5A5A5A5A4A4A4A4ULL, 0xA7A7A7A7A6A6A6A6ULL};
  const YmmVal B {0xB1B1B1B1B0B0B0B0ULL, 0xB3B3B3B3B2B2B2B2ULL, 0xB5B5B5B5B4B4B4B4ULL, 0xB7B7B7B7B6B6B6B6ULL};
  const YmmVal MemVec {0xC1C1C1C1C0C0C0C0ULL, 0xC3C3C3C3C2C2C2C2ULL, 0xC5C5C5C5C4C4C4C4ULL, 0xC7C7C7C7C6C6C6C6ULL};

  for (const auto& Mode : kModes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, !Mode.EnableSVE256);

      // Exhaustive all-256 SHUFPS / VSHUFPS (128-bit & 256-bit) differential test.
      for (uint32_t Imm = 0; Imm < 256; ++Imm) {
        const uint8_t Imm8 = static_cast<uint8_t>(Imm);
        fextl::vector<uint8_t> Code;
        AppendShufpsReg(Code, 0, 1, Imm8);            // xmm0 = shufps(xmm0, xmm1, imm8)
        AppendVShufpsReg(Code, false, 2, 4, 5, Imm8); // xmm2 = vshufps(xmm4, xmm5, imm8) (zeros high)
        AppendVShufpsReg(Code, true, 3, 4, 5, Imm8);  // ymm3 = vshufps(ymm4, ymm5, imm8)
        AppendRet(Code);

        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, A);
        Env.SetYmm(1, B);
        Env.SetYmm(2, MemVec);
        Env.SetYmm(4, A);
        Env.SetYmm(5, B);
        Env.Execute();

        REQUIRE(Env.GetYmm(0) == RefShufps(A, B, Imm8, false, true));
        REQUIRE(Env.GetYmm(2) == RefShufps(A, B, Imm8, false, false));
        REQUIRE(Env.GetYmm(3) == RefShufps(A, B, Imm8, true, false));
      }

      // Disassembly verification on AdvSIMD for upgraded non-destructive double-dups and 0xb4.
#ifdef VIXL_DISASSEMBLER
      if (!Mode.EnableSVE256) {
        constexpr std::array<uint8_t, 8> FastImms {
          0x00, 0x0A, 0x0F, 0x55, 0x5F, 0xAA, 0xFF, 0xB4,
        };
        for (uint8_t Imm8 : FastImms) {
          fextl::vector<uint8_t> Code;
          AppendVShufpsReg(Code, false, 0, 1, 2, Imm8);
          AppendRet(Code);
          Env.CompileOnly(Code);
          INFO("VSHUFPS imm8 = " << static_cast<int>(Imm8));
          CHECK(CountDisasmLines(Env.Capture.Lines, "tbl") == 0);
        }
      }
#endif

      // Exhaustive all-256 INSERTPS / VINSERTPS (register, zero-offset [rdi], and [rdi+16]) differential test.
      std::memcpy(Env.DataBuf, MemVec.data(), 32);
      const uint64_t DataAddr = reinterpret_cast<uint64_t>(Env.DataBuf);

      for (uint32_t Imm = 0; Imm < 256; ++Imm) {
        const uint8_t Imm8 = static_cast<uint8_t>(Imm);
        fextl::vector<uint8_t> Code;
        AppendInsertpsReg(Code, 0, 1, Imm8);         // xmm0 = insertps(xmm0, xmm1, imm8)
        AppendVInsertpsReg(Code, 2, 4, 5, Imm8);     // xmm2 = vinsertps(xmm4, xmm5, imm8)
        AppendVInsertpsMemRdi(Code, 3, 4, Imm8, 0);  // xmm3 = vinsertps(xmm4, [rdi], imm8)
        AppendVInsertpsMemRdi(Code, 6, 4, Imm8, 16); // xmm6 = vinsertps(xmm4, [rdi+16], imm8)
        AppendRet(Code);

        Env.LoadCode(Code);
        Env.ResetRunState(DataAddr);
        Env.SetYmm(0, A);
        Env.SetYmm(1, B);
        Env.SetYmm(2, MemVec);
        Env.SetYmm(3, MemVec);
        Env.SetYmm(4, A);
        Env.SetYmm(5, B);
        Env.SetYmm(6, MemVec);
        Env.Execute();

        const YmmVal MemHi {MemVec[2], MemVec[3], 0ULL, 0ULL};
        REQUIRE(Env.GetYmm(0) == RefInsertps(A, B, Imm8, false, true));
        REQUIRE(Env.GetYmm(2) == RefInsertps(A, B, Imm8, false, false));
        REQUIRE(Env.GetYmm(3) == RefInsertps(A, MemVec, Imm8, true, false));
        REQUIRE(Env.GetYmm(6) == RefInsertps(A, MemHi, Imm8, true, false));
      }

      // Disassembly checks on AdvSIMD for key VINSERTPS fast paths.
#ifdef VIXL_DISASSEMBLER
      if (!Mode.EnableSVE256) {
        // CountD=2, ZMask=0b1000 from [rdi] -> ldr s + zip1.2d (no mov, no ins wzr).
        {
          fextl::vector<uint8_t> Code;
          AppendVInsertpsMemRdi(Code, 0, 1, 0x28, 0);
          AppendRet(Code);
          Env.CompileOnly(Code);
          CHECK(CountDisasmLines(Env.Capture.Lines, "zip1") >= 1);
          CHECK(CountDisasmLines(Env.Capture.Lines, "wzr") == 0);
        }
        // ZMask=0b1010 -> trn1 (no double ins wzr).
        {
          fextl::vector<uint8_t> Code;
          AppendVInsertpsReg(Code, 0, 1, 2, 0x0A);
          AppendRet(Code);
          Env.CompileOnly(Code);
          CHECK(CountDisasmLines(Env.Capture.Lines, "trn1") >= 1);
          CHECK(CountDisasmLines(Env.Capture.Lines, "wzr") == 0);
        }
        // ZMask=0, zero-offset [rdi] -> ld1.
        {
          fextl::vector<uint8_t> Code;
          AppendVInsertpsMemRdi(Code, 0, 0, 0x20, 0);
          AppendRet(Code);
          Env.CompileOnly(Code);
          CHECK(CountDisasmLines(Env.Capture.Lines, "ld1") >= 1);
        }
      }
#endif
    }
  }
}
