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

struct ModeSpec {
  const char* Name;
  bool EnableSVE256;
  bool EnableFlagM;
  bool EnableDotProd;
  bool EnableI8MM;
};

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
  DisasmCapture Capture;

  static constexpr size_t CodeBufSize = 4096 * 2;
  static constexpr size_t DataBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;
  static constexpr size_t TotalRegionSize = CodeBufSize + DataBufSize + StackBufSize;

  explicit JITEnv(const ModeSpec& Mode, bool EnableDisasm = false) {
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
    HostFeatures.SupportsFlagM = Mode.EnableFlagM;
    HostFeatures.SupportsFlagM2 = Mode.EnableFlagM;
    HostFeatures.SupportsAPFLG = false;
    HostFeatures.SupportsDotProd = Mode.EnableDotProd;
    HostFeatures.SupportsI8MM = Mode.EnableI8MM;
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
    Capture.Compile(*CTX, Thread, CodeRIP(), 0);
  }

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
  using YmmVal = std::array<uint64_t, 4>;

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

  void ResetRunState(uint64_t RDI = 0, uint64_t RSI = 0) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.pf_raw = 1;
    Frame->State.af_raw = 0;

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
#endif
};

// x86-64 VEX 3-byte encoder (registers 0..7)
void AppendVEX3(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t W, bool L256, uint8_t Vvvv, uint8_t PP, uint8_t Opcode, uint8_t ModRM) {
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(0xE0U | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>(((W & 1U) << 7) | ((~Vvvv & 0xFU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 3U)));
  Out.push_back(Opcode);
  Out.push_back(ModRM);
}

uint8_t ModRMReg(uint8_t Reg, uint8_t RM) {
  return static_cast<uint8_t>(0xC0U | ((Reg & 7U) << 3) | (RM & 7U));
}

uint8_t ModRMMemRdi(uint8_t Reg) {
  return static_cast<uint8_t>(((Reg & 7U) << 3) | 7U); // [rdi]
}

void AppendVDPPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x40, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVTestPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t A, uint8_t B) {
  AppendVEX3(Out, 2, 0, L256, 0, 1, 0x0F, ModRMReg(A, B));
}

void AppendVTestPDMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t A) {
  AppendVEX3(Out, 2, 0, L256, 0, 1, 0x0F, ModRMMemRdi(A));
}

void AppendVPDPBUSD(fextl::vector<uint8_t>& Out, bool L256, bool Saturating, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, Saturating ? 0x51 : 0x50, ModRMReg(Dst, Src2));
}

void AppendVCmpPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVCmpPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVBlendPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x0C, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVBlendPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x0D, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVPBlendW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x0E, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVPBlendD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x02, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVBlendVPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Mask) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x4A, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>((Mask & 0xFU) << 4));
}

void AppendVBlendVPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Mask) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x4B, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>((Mask & 0xFU) << 4));
}

void AppendVPBlendVB(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Mask) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x4C, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>((Mask & 0xFU) << 4));
}

void AppendVPMovMskB(fextl::vector<uint8_t>& Out, bool L256, uint8_t DstGpr, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0xD7, ModRMReg(DstGpr, Src));
}

void AppendVMovMskPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t DstGpr, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 0, 0x50, ModRMReg(DstGpr, Src));
}

void AppendVMovMskPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t DstGpr, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0x50, ModRMReg(DstGpr, Src));
}

void AppendVMovAPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 0, 0x28, ModRMReg(Dst, Src));
}

void AppendVMovUPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 0, 0x10, ModRMReg(Dst, Src));
}

void AppendVMovDQA(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0x6F, ModRMReg(Dst, Src));
}

void AppendVPXor(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xEF, ModRMReg(Dst, Src2));
}

void AppendVPCmpEqD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x76, ModRMReg(Dst, Src2));
}

void AppendVPSubD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xFA, ModRMReg(Dst, Src2));
}

void AppendVPAnd(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xDB, ModRMReg(Dst, Src2));
}

void AppendVPAndN(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xDF, ModRMReg(Dst, Src2));
}

void AppendVPShiftImm(fextl::vector<uint8_t>& Out, bool L256, uint8_t Opcode, uint8_t SubOp, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Dst, 1, Opcode, ModRMReg(SubOp, Src));
  Out.push_back(Imm);
}

void AppendVInsertI128(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, true, Src1, 1, 0x38, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVExtractI128(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, true, 0, 1, 0x39, ModRMReg(Src, Dst));
  Out.push_back(Imm);
}

void AppendVPerm2I128(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, true, Src1, 1, 0x46, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVPermQ(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 3, 1, true, 0, 1, 0x00, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVPermilPDImm(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, 0, 1, 0x05, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVPAlignR(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x0F, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

size_t CountInRange(const fextl::vector<fextl::string>& Lines, size_t Start, size_t End, std::string_view Needle) {
  size_t Count = 0;
  for (size_t i = Start; i <= End && i < Lines.size(); ++i) {
    if (Lines[i].find(Needle) != std::string_view::npos) {
      ++Count;
    }
  }
  return Count;
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
using YmmVal = JITEnv::YmmVal;

void AppendVPOr(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xEB, ModRMReg(Dst, Src2));
}

void AppendVPSubSW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xE9, ModRMReg(Dst, Src2));
}

void AppendVPSubUSW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xD9, ModRMReg(Dst, Src2));
}

void AppendVPCmpGtD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x66, ModRMReg(Dst, Src2));
}

void AppendVPMinSD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x39, ModRMReg(Dst, Src2));
}

void AppendVPMaxUD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x3F, ModRMReg(Dst, Src2));
}

void AppendVPAvgB(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xE0, ModRMReg(Dst, Src2));
}

void AppendVPermilPSImm(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, L256, 0, 1, 0x04, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVPShufD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0x70, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVPShufLW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, 0, 3, 0x70, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVPShufHW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, 0, 2, 0x70, ModRMReg(Dst, Src));
  Out.push_back(Imm);
}

void AppendVShufPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0, 0xC6, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVShufPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xC6, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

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
  if (Mode.EnableFlagM && (!Native.SupportsFlagM || !Native.SupportsFlagM2)) {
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

template<typename T, size_t N>
std::array<T, N> Unpack(const YmmVal& V) {
  std::array<T, N> Out {};
  static_assert(sizeof(Out) == sizeof(V));
  std::memcpy(Out.data(), V.data(), sizeof(V));
  return Out;
}

template<typename T, size_t N>
YmmVal Pack(const std::array<T, N>& In) {
  YmmVal Out {};
  static_assert(sizeof(Out) == sizeof(In));
  std::memcpy(Out.data(), In.data(), sizeof(Out));
  return Out;
}

YmmVal RefVDPPS(const YmmVal& A, const YmmVal& B, uint8_t Imm, bool L256) {
  const auto AF = Unpack<float, 8>(A);
  const auto BF = Unpack<float, 8>(B);
  std::array<float, 8> Out {};
  const size_t Halves = L256 ? 2 : 1;
  for (size_t h = 0; h < Halves; ++h) {
    std::array<float, 4> P {};
    for (size_t i = 0; i < 4; ++i) {
      P[i] = ((Imm >> (4 + i)) & 1U) ? (AF[h * 4 + i] * BF[h * 4 + i]) : 0.0f;
    }
    const float Sum = (P[0] + P[1]) + (P[2] + P[3]);
    for (size_t i = 0; i < 4; ++i) {
      Out[h * 4 + i] = ((Imm >> i) & 1U) ? Sum : 0.0f;
    }
  }
  return Pack(Out);
}

bool RefFCmpPred(double A, double B, uint8_t Pred) {
  const bool Unord = std::isnan(A) || std::isnan(B);
  switch (Pred & 0x1FU) {
  case 0x00:
  case 0x10: return !Unord && A == B;
  case 0x01:
  case 0x11: return !Unord && A < B;
  case 0x02:
  case 0x12: return !Unord && A <= B;
  case 0x03:
  case 0x13: return Unord;
  case 0x04:
  case 0x14: return Unord || A != B;
  case 0x05:
  case 0x15: return Unord || !(A < B);
  case 0x06:
  case 0x16: return Unord || !(A <= B);
  case 0x07:
  case 0x17: return !Unord;
  case 0x08:
  case 0x18: return Unord || A == B;
  case 0x09:
  case 0x19: return Unord || A < B;
  case 0x0A:
  case 0x1A: return Unord || A <= B;
  case 0x0B:
  case 0x1B: return false;
  case 0x0C:
  case 0x1C: return !Unord && A != B;
  case 0x0D:
  case 0x1D: return !Unord && !(A < B);
  case 0x0E:
  case 0x1E: return !Unord && !(A <= B);
  case 0x0F:
  case 0x1F: return true;
  default: return false;
  }
}

YmmVal RefVPDPBUSD(const YmmVal& Acc, const YmmVal& A, const YmmVal& B, bool Saturating, bool L256) {
  const auto AccD = Unpack<int32_t, 8>(Acc);
  const auto AB = Unpack<uint8_t, 32>(A);
  const auto BB = Unpack<int8_t, 32>(B);
  std::array<int32_t, 8> Out {};
  const size_t Lanes = L256 ? 8 : 4;
  for (size_t i = 0; i < Lanes; ++i) {
    int64_t Dot = 0;
    for (size_t k = 0; k < 4; ++k) {
      Dot += static_cast<int64_t>(AB[i * 4 + k]) * static_cast<int64_t>(BB[i * 4 + k]);
    }
    const int64_t Sum = static_cast<int64_t>(AccD[i]) + Dot;
    if (Saturating) {
      Out[i] = static_cast<int32_t>(std::clamp<int64_t>(Sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()));
    } else {
      Out[i] = static_cast<int32_t>(static_cast<uint32_t>(AccD[i]) + static_cast<uint32_t>(Dot));
    }
  }
  return Pack(Out);
}

YmmVal RefVPBlendW(const YmmVal& A, const YmmVal& B, uint8_t Imm, bool L256) {
  const auto AW = Unpack<uint16_t, 16>(A);
  const auto BW = Unpack<uint16_t, 16>(B);
  std::array<uint16_t, 16> Out {};
  const size_t Halves = L256 ? 2 : 1;
  for (size_t h = 0; h < Halves; ++h) {
    for (size_t i = 0; i < 8; ++i) {
      Out[h * 8 + i] = ((Imm >> i) & 1U) ? BW[h * 8 + i] : AW[h * 8 + i];
    }
  }
  return Pack(Out);
}

YmmVal RefVBlendPS(const YmmVal& A, const YmmVal& B, uint8_t Imm, bool L256) {
  const auto AD = Unpack<uint32_t, 8>(A);
  const auto BD = Unpack<uint32_t, 8>(B);
  std::array<uint32_t, 8> Out {};
  const size_t Lanes = L256 ? 8 : 4;
  for (size_t i = 0; i < Lanes; ++i) {
    Out[i] = ((Imm >> i) & 1U) ? BD[i] : AD[i];
  }
  return Pack(Out);
}

YmmVal RefVBlendPD(const YmmVal& A, const YmmVal& B, uint8_t Imm, bool L256) {
  YmmVal Out {};
  const size_t Lanes = L256 ? 4 : 2;
  for (size_t i = 0; i < Lanes; ++i) {
    Out[i] = ((Imm >> i) & 1U) ? B[i] : A[i];
  }
  return Out;
}

struct FlagsResult {
  bool ZF;
  bool CF;
  bool SF;
  bool OF;
  bool PF;
  bool AF;
};

FlagsResult RefVTestPD256(const YmmVal& A, const YmmVal& B) {
  bool AnyAnd = false;
  bool AnyAndN = false;
  for (size_t i = 0; i < 4; ++i) {
    const bool SA = (A[i] >> 63) != 0;
    const bool SB = (B[i] >> 63) != 0;
    if (SA && SB) {
      AnyAnd = true;
    }
    if (!SA && SB) {
      AnyAndN = true;
    }
  }
  return {!AnyAnd, !AnyAndN, false, false, false, false};
}

// Append: pushfq; pop rax; ret
void AppendCaptureFlagsRet(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x9C, 0x58, 0xC3});
}
#endif // ARCHITECTURE_arm64 || VIXL_SIMULATOR
} // namespace

TEST_CASE("AVX128AdvSIMDOpt - Disassembly verifies AdvSIMD 256-bit optimizations") {
  RequireDisassembly();

  const ModeSpec AdvSIMD {"AdvSIMD+FlagM", false, true, false, false};
  const ModeSpec DotProd {"AdvSIMD+DotProd", false, true, true, false};

  SECTION("VDPPS 256-bit fuses cross-half faddp reduction without scalar faddp s") {
    JITEnv Env(AdvSIMD, /*EnableDisasm=*/true);

    for (const uint8_t Imm : std::array<uint8_t, 5> {0xFF, 0xF3, 0xF5, 0xFA, 0x7F}) {
      fextl::vector<uint8_t> Code;
      AppendVDPPS(Code, true, 0, 1, 2, Imm);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "faddp v") == 2);
      CHECK(CountContaining(Env.Capture.Lines, "faddp s") == 0);
    }

    // Zero SrcMask or DstMask skips loading AVXHigh entirely.
    for (const uint8_t Imm : std::array<uint8_t, 3> {0x00, 0x0F, 0xF0}) {
      fextl::vector<uint8_t> Code;
      AppendVDPPS(Code, true, 0, 1, 2, Imm);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "fmul ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "faddp ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldp q") == 0);
    }
  }

  SECTION("VTESTPD 256-bit packs upper 32-bit halves with uzp2 before and/bic") {
    JITEnv Env(AdvSIMD, /*EnableDisasm=*/true);

    // Full flags: 2 uzp2 + 1 and + 1 bic + 2 umaxp
    {
      fextl::vector<uint8_t> Code;
      AppendVTestPD(Code, true, 0, 1);
      Code.insert(Code.end(), {0x9C, 0x58, 0xC3});
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "uzp2 ") == 2);
      CHECK(CountContaining(Env.Capture.Lines, "and v") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "bic v") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "umaxp ") == 2);
    }

    // Self-test: 1 uzp2 + 1 umaxv (no orr, no umaxp)
    {
      fextl::vector<uint8_t> Code;
      AppendVTestPD(Code, true, 0, 0);
      Code.insert(Code.end(), {0x9C, 0x58, 0xC3});
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "uzp2 ") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "umaxv ") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "orr v") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "umaxp ") == 0);
    }

    // Memory operand: 2 uzp2 + 1 and + 1 bic + 2 umaxp
    {
      fextl::vector<uint8_t> Code;
      AppendVTestPDMemRdi(Code, true, 0);
      Code.insert(Code.end(), {0x9C, 0x58, 0xC3});
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "uzp2 ") == 2);
      CHECK(CountContaining(Env.Capture.Lines, "and v") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "bic v") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "umaxp ") == 2);
    }

    // Dead-flag jz / jc: 2 uzp2 + single and/bic + umaxv
    {
      fextl::vector<uint8_t> Code;
      AppendVTestPD(Code, true, 0, 1);
      Code.insert(Code.end(), {0x74, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
      Env.CompileOnly(Code);
      const auto Br = FindFirstContaining(Env.Capture.Lines, "tbz ");
      REQUIRE(Br.has_value());
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "uzp2 ") == 2);
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "and v") == 1);
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "bic v") == 0);
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "umaxv ") == 1);
    }

    {
      fextl::vector<uint8_t> Code;
      AppendVTestPD(Code, true, 0, 1);
      Code.insert(Code.end(), {0x72, 0x03, 0x31, 0xC0, 0xC3, 0x31, 0xC0, 0x83, 0xC0, 0x01, 0xC3});
      Env.CompileOnly(Code);
      const auto Br = FindFirstContaining(Env.Capture.Lines, "tbz ");
      REQUIRE(Br.has_value());
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "uzp2 ") == 2);
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "and v") == 0);
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "bic v") == 1);
      CHECK(CountInRange(Env.Capture.Lines, 0, *Br, "umaxv ") == 1);
    }
  }

  SECTION("VPDPBUSD / VPDPBUSDS hoists DOTPROD constants and avoids uzp on AdvSIMD") {
    {
      JITEnv Env(DotProd, /*EnableDisasm=*/true);
      fextl::vector<uint8_t> Code;
      AppendVPDPBUSD(Code, true, false, 0, 1, 2);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "#0x80") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "#0x40") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "sdot ") == 6);
    }

    {
      JITEnv Env(AdvSIMD, /*EnableDisasm=*/true);
      fextl::vector<uint8_t> Code;
      AppendVPDPBUSD(Code, true, true, 0, 1, 2);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "uzp1 ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "uzp2 ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "uxtl ") == 2);
      CHECK(CountContaining(Env.Capture.Lines, "uxtl2 ") == 2);
      CHECK(CountContaining(Env.Capture.Lines, "sqadd ") == 2);
    }
  }

  SECTION("VBLEND uses shared movi.2d / constant masks and skips self-preserving halves") {
    JITEnv Env(AdvSIMD, /*EnableDisasm=*/true);

    // 256-bit vpblendd 0x55 / 0xAA / 0x5A / 0xA5 (both in-place and 3-register) use 1 movi.2d, 0 rev64/trn2.
    for (const uint8_t Imm : std::array<uint8_t, 4> {0x55, 0xAA, 0x5A, 0xA5}) {
      fextl::vector<uint8_t> Code;
      AppendVPBlendD(Code, true, 0, 1, 2, Imm);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "rev64 ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "trn2 ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "movi ") == 1);
    }

    // 256-bit vblendps 0x69 / 0x96 share a single named constant load across both halves.
    for (const uint8_t Imm : std::array<uint8_t, 2> {0x69, 0x96}) {
      fextl::vector<uint8_t> Code;
      AppendVBlendPS(Code, true, 0, 1, 2, Imm);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 1);
    }

    // Periodic 4-word vpblendw masks use 1 movi.2d and 0 named-constant ldr q.
    for (const uint8_t Imm : std::array<uint8_t, 6> {0x11, 0x22, 0x55, 0x66, 0x99, 0xEE}) {
      fextl::vector<uint8_t> Code;
      AppendVPBlendW(Code, true, 0, 1, 2, Imm);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "movi ") == 1);
    }

    // Self-preserving 256-bit blends emit 0 vector instructions.
    {
      fextl::vector<uint8_t> Code;
      AppendVPBlendD(Code, true, 0, 0, 1, 0x00);
      AppendVBlendPD(Code, true, 0, 1, 0, 0x0F);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldp q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "str q") == 0);
    }
  }

  SECTION("VFCMP folds always-false/true and self-operand predicates without extra compares") {
    JITEnv Env(AdvSIMD, /*EnableDisasm=*/true);

    // FALSE_OQ (0x0B) & TRUE_UQ (0x0F) on registers skip AVXHigh loads and FP compares.
    for (const uint8_t Pred : std::array<uint8_t, 2> {0x0B, 0x0F}) {
      fextl::vector<uint8_t> Code;
      AppendVCmpPS(Code, true, 0, 1, 2, Pred);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "fcm") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldp q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
    }

    // Self-operand LT (0x01) -> zero, NLT (0x05) -> all-ones without loading source.
    for (const uint8_t Pred : std::array<uint8_t, 2> {0x01, 0x05}) {
      fextl::vector<uint8_t> Code;
      AppendVCmpPD(Code, true, 0, 1, 1, Pred);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "fcm") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
    }

    // Self-operand ORD (0x07) -> single fcmeq per half (no fcmge/fcmgt).
    {
      fextl::vector<uint8_t> Code;
      AppendVCmpPD(Code, true, 0, 1, 1, 0x07);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "fcmeq ") == 2);
      CHECK(CountContaining(Env.Capture.Lines, "fcmge ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "fcmgt ") == 0);
    }
  }

  SECTION("RegCache known-zero/all-ones folding on MOVMSK and variable blends, plus self-op/lane elision") {
    JITEnv Env(AdvSIMD, /*EnableDisasm=*/true);

    // Known-zero high half on vpmovmskb / vmovmskps / vmovmskpd avoids loading AVXHigh.
    {
      fextl::vector<uint8_t> Code;
      AppendVMovDQA(Code, false, 1, 0); // zeroes ymm1.High in RegCache
      AppendVPMovMskB(Code, true, 0, 1);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      // Only 1 ldr q (NAMED_VECTOR_MOVMASKB), zero load of ymm1.High.
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 1);
      CHECK(CountContaining(Env.Capture.Lines, "cmlt ") == 1);
    }

    {
      fextl::vector<uint8_t> Code;
      AppendVPXor(Code, true, 1, 1, 1);
      AppendVMovMskPS(Code, true, 0, 1);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "uzp2 ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
    }

    {
      fextl::vector<uint8_t> Code;
      AppendVPCmpEqD(Code, true, 1, 1, 1);
      AppendVMovMskPD(Code, true, 0, 1);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "uzp2 ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
    }

    // Variable blend with known-zero mask high half skips touching Dest.High.
    {
      fextl::vector<uint8_t> Code;
      AppendVMovDQA(Code, false, 2, 3); // ymm2.High = 0
      AppendVBlendVPS(Code, true, 0, 0, 1, 2);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "ldp q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "sshr ") == 1);
    }

    // Self-preserving lane routing, shifts, self-moves, and self-ALU emit minimal/zero ops.
    {
      fextl::vector<uint8_t> Code;
      AppendVPAnd(Code, true, 0, 0, 0);
      AppendVInsertI128(Code, 0, 0, 0, 0);
      AppendVPermQ(Code, 0, 0, 0xE4);
      AppendVPermilPDImm(Code, true, 0, 0, 0x0A);
      AppendVPerm2I128(Code, 0, 0, 1, 0x10);
      AppendVPAlignR(Code, true, 0, 1, 0, 0);
      AppendVPShiftImm(Code, true, 0x72, 6, 0, 0, 0); // vpslld ymm0, ymm0, 0
      AppendVPShiftImm(Code, true, 0x73, 7, 0, 0, 0); // vpslldq ymm0, ymm0, 0
      AppendVBlendVPD(Code, true, 0, 0, 0, 2);
      AppendVPBlendVB(Code, true, 0, 0, 0, 2);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldp q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "str q") == 0);
    }

    // Self-zeroing ALU/VANDN and over-width shifts skip AVXHigh loads.
    {
      fextl::vector<uint8_t> Code;
      AppendVPSubD(Code, true, 0, 1, 1);
      AppendVPAndN(Code, true, 2, 3, 3);
      AppendVPShiftImm(Code, true, 0x72, 6, 4, 5, 32); // vpslld ymm4, ymm5, 32
      AppendVPShiftImm(Code, true, 0x73, 3, 6, 7, 16); // vpsrldq ymm6, ymm7, 16
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldp q") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "sub v") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "bic v") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "shl ") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ext ") == 0);
    }

    // 128-bit self-move & vextracti128 sel=0/1 skip dead halves.
    {
      fextl::vector<uint8_t> Code;
      AppendVMovAPS(Code, false, 0, 0);
      AppendVMovUPS(Code, false, 1, 1);
      AppendVExtractI128(Code, 2, 3, 1);
      AppendVExtractI128(Code, 4, 4, 0);
      Code.push_back(0xC3);
      Env.CompileOnly(Code);
      CHECK(CountContaining(Env.Capture.Lines, "mov v") == 0);
      CHECK(CountContaining(Env.Capture.Lines, "ldr q") == 1); // only ymm3.High
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("AVX128AdvSIMDOpt - VDPPS 256-bit and 128-bit exhaustive imm8 differential execution") {
  const auto Native = ProbeNativeHostFeatures();
  const ModeSpec AdvSIMD {"AdvSIMD+FlagM", false, true, false, false};
  if (!CanExecuteMode(Native, AdvSIMD)) {
    SKIP("Host cannot execute AdvSIMD+FlagM");
  }

  JITEnv Env(AdvSIMD);

  const std::array<std::pair<YmmVal, YmmVal>, 3> Inputs {{
    {
      Pack(std::array<float, 8> {1.25f, -2.5f, 3.75f, -4.5f, 5.125f, -6.25f, 7.5f, -8.75f}),
      Pack(std::array<float, 8> {0.5f, 1.5f, -2.0f, 0.25f, -1.0f, 2.0f, -0.5f, 4.0f}),
    },
    {
      Pack(std::array<float, 8> {-0.0f, +0.0f, 1.0f, -1.0f, 0.0f, -0.0f, 2.0f, -2.0f}),
      Pack(std::array<float, 8> {+0.0f, -0.0f, -0.0f, +0.0f, 3.0f, 4.0f, -0.0f, 0.0f}),
    },
    {
      Pack(std::array<float, 8> {std::numeric_limits<float>::infinity(), 1.0f, 2.0f, 3.0f, std::numeric_limits<float>::quiet_NaN(), 4.0f, 5.0f, 6.0f}),
      Pack(std::array<float, 8> {2.0f, 3.0f, 4.0f, 5.0f, 1.0f, 2.0f, 3.0f, 4.0f}),
    },
  }};

  for (const bool L256 : {true, false}) {
    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      fextl::vector<uint8_t> Code;
      AppendVDPPS(Code, L256, 0, 1, 2, static_cast<uint8_t>(Imm));
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      for (const auto& [A, B] : Inputs) {
        Env.ResetRunState();
        Env.SetYmm(0, {0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL, 0xCCCC'CCCC'CCCC'CCCCULL, 0xDDDD'DDDD'DDDD'DDDDULL});
        Env.SetYmm(1, A);
        Env.SetYmm(2, B);
        Env.Execute();

        const auto Got = Unpack<uint32_t, 8>(Env.GetYmm(0));
        const auto Exp = Unpack<uint32_t, 8>(RefVDPPS(A, B, static_cast<uint8_t>(Imm), L256));
        for (size_t i = 0; i < 8; ++i) {
          const float GF = std::bit_cast<float>(Got[i]);
          const float EF = std::bit_cast<float>(Exp[i]);
          if (std::isnan(EF)) {
            CHECK(std::isnan(GF));
          } else {
            CHECK(Got[i] == Exp[i]);
          }
        }
      }
    }
  }
}

TEST_CASE("AVX128AdvSIMDOpt - VTESTPD 256-bit pre-packed uzp2 execution across full, self, mem, and dead-flag paths") {
  const auto Native = ProbeNativeHostFeatures();
  const ModeSpec AdvSIMD {"AdvSIMD+FlagM", false, true, false, false};
  if (!CanExecuteMode(Native, AdvSIMD)) {
    SKIP("Host cannot execute AdvSIMD+FlagM");
  }

  JITEnv Env(AdvSIMD);

  const uint64_t PosZero = 0x0000'0000'0000'0000ULL;
  const uint64_t NegZero = 0x8000'0000'0000'0000ULL;
  const uint64_t PosOne = 0x3FF0'0000'0000'0000ULL;
  const uint64_t NegNaN = 0xFFF8'0000'0000'0001ULL;
  const uint64_t PosNaN = 0x7FF8'0000'0000'0001ULL;

  const std::array<std::pair<YmmVal, YmmVal>, 8> Pairs {{
    {{PosZero, PosOne, PosNaN, PosZero}, {PosZero, PosOne, PosNaN, PosZero}},
    {{NegZero, PosOne, PosZero, PosZero}, {NegZero, PosOne, PosZero, PosZero}},
    {{PosOne, PosOne, PosOne, PosOne}, {PosZero, PosZero, PosZero, NegNaN}},
    {{PosOne, NegZero, PosOne, PosOne}, {NegZero, PosOne, PosZero, PosZero}},
    {{NegZero, NegNaN, PosOne, NegZero}, {NegZero, PosOne, NegZero, PosOne}},
    {{PosZero, PosZero, PosZero, NegZero}, {PosZero, PosZero, PosZero, NegZero}},
    {{NegZero, PosZero, PosZero, PosZero}, {PosZero, PosZero, PosZero, NegZero}},
    {{NegNaN, NegNaN, NegNaN, NegNaN}, {PosOne, PosOne, PosOne, PosOne}},
  }};

  // Register full flags
  {
    fextl::vector<uint8_t> Code;
    AppendVTestPD(Code, true, 0, 1);
    AppendCaptureFlagsRet(Code);
    Env.LoadCode(Code);
    for (const auto& [A, B] : Pairs) {
      const auto Exp = RefVTestPD256(A, B);
      Env.ResetRunState();
      Env.SetYmm(0, A);
      Env.SetYmm(1, B);
      Env.Execute();
      const uint64_t F = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK(((F >> 6) & 1U) == (Exp.ZF ? 1U : 0U));
      CHECK(((F >> 0) & 1U) == (Exp.CF ? 1U : 0U));
      CHECK(((F >> 7) & 1U) == 0U);
      CHECK(((F >> 11) & 1U) == 0U);
      CHECK(((F >> 2) & 1U) == 0U);
      CHECK(((F >> 4) & 1U) == 0U);
    }
  }

  // Self-test full flags
  {
    fextl::vector<uint8_t> Code;
    AppendVTestPD(Code, true, 0, 0);
    AppendCaptureFlagsRet(Code);
    Env.LoadCode(Code);
    for (const auto& [A, B] : Pairs) {
      (void)B;
      const auto Exp = RefVTestPD256(A, A);
      Env.ResetRunState();
      Env.SetYmm(0, A);
      Env.Execute();
      const uint64_t F = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK(((F >> 6) & 1U) == (Exp.ZF ? 1U : 0U));
      CHECK(((F >> 0) & 1U) == 1U);
    }
  }

  // Memory operand full flags
  {
    fextl::vector<uint8_t> Code;
    AppendVTestPDMemRdi(Code, true, 0);
    AppendCaptureFlagsRet(Code);
    Env.LoadCode(Code);
    for (const auto& [A, B] : Pairs) {
      const auto Exp = RefVTestPD256(A, B);
      std::memcpy(Env.DataBuf, B.data(), sizeof(B));
      Env.ResetRunState(reinterpret_cast<uint64_t>(Env.DataBuf));
      Env.SetYmm(0, A);
      Env.Execute();
      const uint64_t F = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK(((F >> 6) & 1U) == (Exp.ZF ? 1U : 0U));
      CHECK(((F >> 0) & 1U) == (Exp.CF ? 1U : 0U));
    }
  }

  // Dead-flag jz / jc paths
  for (const bool CheckCF : {false, true}) {
    fextl::vector<uint8_t> Code;
    AppendVTestPD(Code, true, 0, 1);
    // jz/jc +3; xor eax, eax; ret; mov eax, 1; ret
    Code.insert(Code.end(), {static_cast<uint8_t>(CheckCF ? 0x72 : 0x74), 0x03, 0x31, 0xC0, 0xC3, 0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3});
    Env.LoadCode(Code);
    for (const auto& [A, B] : Pairs) {
      const auto Exp = RefVTestPD256(A, B);
      Env.ResetRunState();
      Env.SetYmm(0, A);
      Env.SetYmm(1, B);
      Env.Execute();
      const uint64_t Got = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK(Got == ((CheckCF ? Exp.CF : Exp.ZF) ? 1ULL : 0ULL));
    }
  }
}

TEST_CASE("AVX128AdvSIMDOpt - VPDPBUSD and VPDPBUSDS execution across AdvSIMD, DotProd, and I8MM") {
  const auto Native = ProbeNativeHostFeatures();
  const std::array<ModeSpec, 3> Modes {{
    {"AdvSIMD", false, true, false, false},
    {"AdvSIMD+DotProd", false, true, true, false},
    {"AdvSIMD+I8MM", false, true, true, true},
  }};

  const std::array<std::tuple<YmmVal, YmmVal, YmmVal>, 3> Cases {{
    {
      Pack(std::array<int32_t, 8> {0x7FFF'FFF0, -0x7FFF'FFF0, 100, -100, 0x7FFF'FFFF, std::numeric_limits<int32_t>::min(), 42, -42}),
      Pack(std::array<uint8_t, 32> {255, 255, 255, 255, 255, 255, 255, 255, 1,  2,  3,  4,  200, 150, 100, 50,
                                    255, 255, 255, 255, 255, 255, 255, 255, 10, 20, 30, 40, 128, 129, 130, 131}),
      Pack(std::array<int8_t, 32> {127, 127, 127, 127, -128, -128, -128, -128, -5, 6,  -7, 8,  -128, 127,  -64, 63,
                                   127, 127, 127, 127, -128, -128, -128, -128, -1, -2, -3, -4, 127,  -128, 1,   -1}),
    },
    {
      Pack(std::array<int32_t, 8> {0, 0, 0, 0, 0, 0, 0, 0}),
      Pack(std::array<uint8_t, 32> {0,   1, 127, 128, 255, 254, 129, 2,   3,  4,  5,  6,  7,  8,  9,  10,
                                    255, 0, 255, 0,   128, 128, 128, 128, 11, 22, 33, 44, 55, 66, 77, 88}),
      Pack(std::array<int8_t, 32> {-128, 127, -1,   1,   -128, 127,  0,   -64, 32, -16, 8, -4, 2, -1, 127, -127,
                                   -128, 127, -128, 127, -128, -128, 127, 127, 1,  -2,  3, -4, 5, -6, 7,   -8}),
    },
    {
      Pack(std::array<int32_t, 8> {0x7FFE'0000, -0x7FFE'0000, 0x7FFF'0000, -0x7FFF'0000, 0x7FFF'FC00, -0x7FFF'FC00, 123456, -123456}),
      Pack(std::array<uint8_t, 32> {255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                                    255, 255, 255, 255, 255, 255, 255, 255, 17,  34,  51,  68,  85,  102, 119, 136}),
      Pack(std::array<int8_t, 32> {127, 127, 127, 127, -128, -128, -128, -128, 64, 64,  64, 64,  -64, -64,  -64, -64,
                                   1,   1,   1,   1,   -1,   -1,   -1,   -1,   12, -34, 56, -78, 90,  -112, 120, -120}),
    },
  }};

  for (const auto& Mode : Modes) {
    if (!CanExecuteMode(Native, Mode)) {
      continue;
    }
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode);
      for (const bool L256 : {true, false}) {
        for (const bool Sat : {false, true}) {
          fextl::vector<uint8_t> Code;
          AppendVPDPBUSD(Code, L256, Sat, 0, 1, 2);
          Code.push_back(0xC3);
          Env.LoadCode(Code);

          for (const auto& [Acc, A, B] : Cases) {
            Env.ResetRunState();
            Env.SetYmm(0, Acc);
            Env.SetYmm(1, A);
            Env.SetYmm(2, B);
            Env.Execute();
            CHECK(Env.GetYmm(0) == RefVPDPBUSD(Acc, A, B, Sat, L256));
          }
        }
      }
    }
  }
}

TEST_CASE("AVX128AdvSIMDOpt - VFCMP all 32 self-operand predicates and FALSE/TRUE folding") {
  const auto Native = ProbeNativeHostFeatures();
  const ModeSpec AdvSIMD {"AdvSIMD+FlagM", false, true, false, false};
  if (!CanExecuteMode(Native, AdvSIMD)) {
    SKIP("Host cannot execute AdvSIMD+FlagM");
  }

  JITEnv Env(AdvSIMD);

  const YmmVal F32Vec =
    Pack(std::array<float, 8> {0.0f, -0.0f, 1.5f, -2.5f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN(), std::bit_cast<float>(0x7FA0'0001U)});
  const YmmVal F64Vec =
    Pack(std::array<double, 4> {0.0, -0.0, std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::infinity()});

  for (const bool L256 : {true, false}) {
    for (uint8_t Pred = 0; Pred < 32; ++Pred) {
      // Self-operand vcmpps
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpPS(Code, L256, 0, 1, 1, Pred);
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {1, 2, 3, 4});
        Env.SetYmm(1, F32Vec);
        Env.Execute();

        const auto In = Unpack<float, 8>(F32Vec);
        std::array<uint32_t, 8> Exp {};
        const size_t Lanes = L256 ? 8 : 4;
        for (size_t i = 0; i < Lanes; ++i) {
          Exp[i] = RefFCmpPred(In[i], In[i], Pred) ? 0xFFFF'FFFFU : 0U;
        }
        CHECK(Env.GetYmm(0) == Pack(Exp));
      }

      // Self-operand vcmppd
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpPD(Code, L256, 0, 1, 1, Pred);
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.ResetRunState();
        Env.SetYmm(0, {1, 2, 3, 4});
        Env.SetYmm(1, F64Vec);
        Env.Execute();

        const auto In = Unpack<double, 4>(F64Vec);
        YmmVal Exp {};
        const size_t Lanes = L256 ? 4 : 2;
        for (size_t i = 0; i < Lanes; ++i) {
          Exp[i] = RefFCmpPred(In[i], In[i], Pred) ? ~0ULL : 0ULL;
        }
        CHECK(Env.GetYmm(0) == Exp);
      }
    }

    // Distinct-operand FALSE_OQ/OS (0x0B/0x1B) and TRUE_UQ/US (0x0F/0x1F)
    for (const uint8_t Pred : std::array<uint8_t, 4> {0x0B, 0x1B, 0x0F, 0x1F}) {
      fextl::vector<uint8_t> Code;
      AppendVCmpPS(Code, L256, 0, 1, 2, Pred);
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(1, F32Vec);
      Env.SetYmm(2, F64Vec);
      Env.Execute();

      const uint64_t Fill = (Pred == 0x0F || Pred == 0x1F) ? ~0ULL : 0ULL;
      const YmmVal Exp = L256 ? YmmVal {Fill, Fill, Fill, Fill} : YmmVal {Fill, Fill, 0, 0};
      CHECK(Env.GetYmm(0) == Exp);
    }
  }
}

TEST_CASE("AVX128AdvSIMDOpt - VBLEND exhaustive periodic vpblendw and 256-bit vblendps/vpblendd/vblendpd") {
  const auto Native = ProbeNativeHostFeatures();
  const ModeSpec AdvSIMD {"AdvSIMD+FlagM", false, true, false, false};
  if (!CanExecuteMode(Native, AdvSIMD)) {
    SKIP("Host cannot execute AdvSIMD+FlagM");
  }

  JITEnv Env(AdvSIMD);
  const YmmVal A {0x0102'0304'0506'0708ULL, 0x1112'1314'1516'1718ULL, 0x2122'2324'2526'2728ULL, 0x3132'3334'3536'3738ULL};
  const YmmVal B {0xA1A2'A3A4'A5A6'A7A8ULL, 0xB1B2'B3B4'B5B6'B7B8ULL, 0xC1C2'C3C4'C5C6'C7C8ULL, 0xD1D2'D3D4'D5D6'D7D8ULL};

  // Exhaustive 256-bit & 128-bit vpblendw across all 256 masks (including all periodic 4-word masks).
  for (const bool L256 : {true, false}) {
    for (uint32_t Imm = 0; Imm < 256; ++Imm) {
      fextl::vector<uint8_t> Code;
      AppendVPBlendW(Code, L256, 0, 1, 2, static_cast<uint8_t>(Imm));
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
      Env.SetYmm(1, A);
      Env.SetYmm(2, B);
      Env.Execute();
      CHECK(Env.GetYmm(0) == RefVPBlendW(A, B, static_cast<uint8_t>(Imm), L256));
    }
  }

  // Targeted 256-bit vpblendd/vblendps patterns (including 0x55/0xAA/0x5A/0xA5, 0x69/0x96, 0x00/0x0F/0xF0/0xFF)
  // tested both out-of-place (ymm0, ymm1, ymm2) and in-place (ymm0, ymm0, ymm1) and self-operand.
  for (const uint8_t Imm : std::array<uint8_t, 12> {0x00, 0x0F, 0xF0, 0xFF, 0x55, 0xAA, 0x5A, 0xA5, 0x69, 0x96, 0x3C, 0xC3}) {
    {
      fextl::vector<uint8_t> Code;
      AppendVPBlendD(Code, true, 0, 1, 2, Imm);
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(1, A);
      Env.SetYmm(2, B);
      Env.Execute();
      CHECK(Env.GetYmm(0) == RefVBlendPS(A, B, Imm, true));
    }
    {
      fextl::vector<uint8_t> Code;
      AppendVBlendPS(Code, true, 0, 0, 1, Imm);
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, A);
      Env.SetYmm(1, B);
      Env.Execute();
      CHECK(Env.GetYmm(0) == RefVBlendPS(A, B, Imm, true));
    }
  }

  // Exhaustive 256-bit vblendpd (all 16 immediates, in-place Dest==Src1 and Dest==Src2).
  for (uint8_t Imm = 0; Imm < 16; ++Imm) {
    {
      fextl::vector<uint8_t> Code;
      AppendVBlendPD(Code, true, 0, 0, 1, Imm);
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, A);
      Env.SetYmm(1, B);
      Env.Execute();
      CHECK(Env.GetYmm(0) == RefVBlendPD(A, B, Imm, true));
    }
    {
      fextl::vector<uint8_t> Code;
      AppendVBlendPD(Code, true, 0, 1, 0, Imm);
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, B);
      Env.SetYmm(1, A);
      Env.Execute();
      CHECK(Env.GetYmm(0) == RefVBlendPD(A, B, Imm, true));
    }
  }
}

TEST_CASE("AVX128AdvSIMDOpt - Self-ALU, shifts, lane routing, variable blends, and MOVMSK RegCache execution") {
  const auto Native = ProbeNativeHostFeatures();
  const ModeSpec AdvSIMD {"AdvSIMD+FlagM", false, true, false, false};
  if (!CanExecuteMode(Native, AdvSIMD)) {
    SKIP("Host cannot execute AdvSIMD+FlagM");
  }

  JITEnv Env(AdvSIMD);
  const YmmVal A {0x8000'0001'7FFF'0002ULL, 0xFFFF'FFFE'0000'0004ULL, 0x8000'0005'1234'5678ULL, 0x0000'0007'89AB'CDEFULL};
  const YmmVal B {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0000ULL};
  const YmmVal Zero {0, 0, 0, 0};

  // Self-operand zeroing ALU & VANDN (256-bit)
  {
    fextl::vector<uint8_t> Code;
    AppendVPSubD(Code, true, 0, 1, 1);
    AppendVPSubSW(Code, true, 2, 1, 1);
    AppendVPSubUSW(Code, true, 3, 1, 1);
    AppendVPCmpGtD(Code, true, 4, 1, 1);
    AppendVPAndN(Code, true, 5, 1, 1);
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    for (uint32_t r = 0; r <= 5; ++r) {
      Env.SetYmm(r, A);
    }
    Env.Execute();
    for (uint32_t r : {0U, 2U, 3U, 4U, 5U}) {
      CHECK(Env.GetYmm(r) == Zero);
    }
  }

  // Self-operand identity ALU (256-bit in-place & 128-bit in-place upper-zeroing)
  {
    fextl::vector<uint8_t> Code;
    AppendVPAnd(Code, true, 0, 0, 0);
    AppendVPOr(Code, true, 1, 1, 1);
    AppendVPMinSD(Code, true, 2, 2, 2);
    AppendVPMaxUD(Code, true, 3, 3, 3);
    AppendVPAvgB(Code, true, 4, 4, 4);
    AppendVPAnd(Code, false, 5, 5, 5);
    AppendVMovAPS(Code, false, 6, 6);
    AppendVMovUPS(Code, false, 7, 7);
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    for (uint32_t r = 0; r <= 7; ++r) {
      Env.SetYmm(r, A);
    }
    Env.Execute();
    for (uint32_t r = 0; r <= 4; ++r) {
      CHECK(Env.GetYmm(r) == A);
    }
    const YmmVal ALow {A[0], A[1], 0, 0};
    CHECK(Env.GetYmm(5) == ALow);
    CHECK(Env.GetYmm(6) == ALow);
    CHECK(Env.GetYmm(7) == ALow);
  }

  // Shift edge cases: 0, over-width logical (zero), over-width arithmetic (sign-fill), double shift 0 & >=16
  {
    fextl::vector<uint8_t> Code;
    AppendVPShiftImm(Code, true, 0x72, 6, 0, 0, 0);  // vpslld ymm0, ymm0, 0
    AppendVPShiftImm(Code, true, 0x72, 6, 1, 0, 32); // vpslld ymm1, ymm0, 32 -> 0
    AppendVPShiftImm(Code, true, 0x72, 2, 2, 0, 99); // vpsrld ymm2, ymm0, 99 -> 0
    AppendVPShiftImm(Code, true, 0x72, 4, 3, 0, 45); // vpsrad ymm3, ymm0, 45 -> sign broadcast
    AppendVPShiftImm(Code, true, 0x73, 7, 4, 0, 16); // vpslldq ymm4, ymm0, 16 -> 0
    AppendVPShiftImm(Code, true, 0x73, 3, 5, 0, 20); // vpsrldq ymm5, ymm0, 20 -> 0
    AppendVPShiftImm(Code, false, 0x72, 6, 6, 6, 0); // vpslld xmm6, xmm6, 0 -> zero high
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    Env.SetYmm(0, A);
    Env.SetYmm(6, A);
    Env.Execute();

    CHECK(Env.GetYmm(0) == A);
    CHECK(Env.GetYmm(1) == Zero);
    CHECK(Env.GetYmm(2) == Zero);
    const auto AD = Unpack<int32_t, 8>(A);
    std::array<int32_t, 8> ExpSra {};
    for (size_t i = 0; i < 8; ++i) {
      ExpSra[i] = AD[i] < 0 ? -1 : 0;
    }
    CHECK(Env.GetYmm(3) == Pack(ExpSra));
    CHECK(Env.GetYmm(4) == Zero);
    CHECK(Env.GetYmm(5) == Zero);
    CHECK(Env.GetYmm(6) == YmmVal {A[0], A[1], 0, 0});
  }

  // Lane routing: vinserti128, vextracti128, vperm2i128, vpermq, vpermilpd/ps, vpshufd/lw/hw, vshufps/pd, vpalignr
  {
    fextl::vector<uint8_t> Code;
    AppendVInsertI128(Code, 0, 0, 1, 0);        // ymm0 = {B.lo, A.hi}
    AppendVInsertI128(Code, 2, 2, 1, 1);        // ymm2 = {A.lo, B.lo}
    AppendVExtractI128(Code, 3, 1, 1);          // ymm3 = {B.hi, 0}
    AppendVExtractI128(Code, 4, 4, 0);          // ymm4 = {A.lo, 0}
    AppendVPerm2I128(Code, 5, 5, 1, 0x20);      // ymm5 = {A.lo, B.lo}
    AppendVPermQ(Code, 6, 6, 0xB4);             // ymm6 = {A[0], A[1], A[3], A[2]}
    AppendVPermilPDImm(Code, true, 7, 7, 0x02); // ymm7 = {A[0], A[1], A[2], A[2]}
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    Env.SetYmm(0, A);
    Env.SetYmm(1, B);
    Env.SetYmm(2, A);
    Env.SetYmm(3, A);
    Env.SetYmm(4, A);
    Env.SetYmm(5, A);
    Env.SetYmm(6, A);
    Env.SetYmm(7, A);
    Env.Execute();

    CHECK(Env.GetYmm(0) == YmmVal {B[0], B[1], A[2], A[3]});
    CHECK(Env.GetYmm(2) == YmmVal {A[0], A[1], B[0], B[1]});
    CHECK(Env.GetYmm(3) == YmmVal {B[2], B[3], 0, 0});
    CHECK(Env.GetYmm(4) == YmmVal {A[0], A[1], 0, 0});
    CHECK(Env.GetYmm(5) == YmmVal {A[0], A[1], B[0], B[1]});
    CHECK(Env.GetYmm(6) == YmmVal {A[0], A[1], A[3], A[2]});
    CHECK(Env.GetYmm(7) == YmmVal {A[0], A[1], A[2], A[2]});
  }

  {
    fextl::vector<uint8_t> Code;
    AppendVPermilPSImm(Code, true, 0, 0, 0xE4);
    AppendVPShufD(Code, false, 1, 1, 0xE4);
    AppendVPShufLW(Code, true, 2, 2, 0xE4);
    AppendVPShufHW(Code, false, 3, 3, 0xE4);
    AppendVShufPS(Code, true, 4, 4, 4, 0xE4);
    AppendVShufPD(Code, true, 5, 5, 5, 0x08); // KeepHigh, low = {A[0], A[0]}
    AppendVPAlignR(Code, true, 6, 6, 7, 16);  // yields Src1 (ymm6)
    AppendVPAlignR(Code, true, 7, 0, 7, 0);   // yields Src2 (ymm7)
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    for (uint32_t r = 0; r <= 6; ++r) {
      Env.SetYmm(r, A);
    }
    Env.SetYmm(7, B);
    Env.Execute();

    CHECK(Env.GetYmm(0) == A);
    CHECK(Env.GetYmm(1) == YmmVal {A[0], A[1], 0, 0});
    CHECK(Env.GetYmm(2) == A);
    CHECK(Env.GetYmm(3) == YmmVal {A[0], A[1], 0, 0});
    CHECK(Env.GetYmm(4) == A);
    CHECK(Env.GetYmm(5) == YmmVal {A[0], A[0], A[2], A[3]});
    CHECK(Env.GetYmm(6) == A);
    CHECK(Env.GetYmm(7) == B);
  }

  // Variable blends with RegCache known-zero/all-ones mask halves + MOVMSK RegCache folding
  {
    // Test 1: known-zero high half mask on vblendvps
    fextl::vector<uint8_t> Code;
    AppendVMovDQA(Code, false, 2, 3); // ymm2 = {MaskLo, 0}
    AppendVBlendVPS(Code, true, 0, 0, 1, 2);
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.ResetRunState();
    Env.SetYmm(0, A);
    Env.SetYmm(1, B);
    Env.SetYmm(3, {0x8000'0000'0000'0000ULL, 0x0000'0000'8000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0xFFFF'FFFF'FFFF'FFFFULL});
    Env.Execute();
    // Low selects lanes 1, 2 from B; high stays A because ymm2.High is 0.
    const auto AD = Unpack<uint32_t, 8>(A);
    const auto BD = Unpack<uint32_t, 8>(B);
    const std::array<uint32_t, 8> Exp {AD[0], BD[1], BD[2], AD[3], AD[4], AD[5], AD[6], AD[7]};
    CHECK(Env.GetYmm(0) == Pack(Exp));
  }

  {
    // Test 2: vpmovmskb / vmovmskps / vmovmskpd with known-zero & known-all-ones high halves
    const YmmVal Pattern {0x8001'8001'0080'0080ULL, 0x8080'0000'8000'0080ULL, 0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL};
    const auto PBytes = Unpack<uint8_t, 32>(Pattern);
    uint32_t LowByteMask = 0;
    for (size_t i = 0; i < 16; ++i) {
      if ((PBytes[i] & 0x80U) != 0) {
        LowByteMask |= 1U << i;
      }
    }
    const auto PDwords = Unpack<uint32_t, 8>(Pattern);
    uint32_t LowPsMask = 0;
    for (size_t i = 0; i < 4; ++i) {
      if ((PDwords[i] & 0x8000'0000U) != 0) {
        LowPsMask |= 1U << i;
      }
    }
    const uint32_t LowPdMask = static_cast<uint32_t>(((Pattern[0] >> 63) & 1U) | (((Pattern[1] >> 63) & 1U) << 1));

    // Known-zero high half
    {
      fextl::vector<uint8_t> Code;
      AppendVMovDQA(Code, false, 1, 0);
      AppendVPMovMskB(Code, true, 0, 1); // eax
      AppendVMovMskPS(Code, true, 1, 1); // ecx
      AppendVMovMskPD(Code, true, 2, 1); // edx
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, Pattern);
      Env.Execute();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == LowByteMask);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == LowPsMask);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == LowPdMask);
    }

    // Known-all-ones high half
    {
      fextl::vector<uint8_t> Code;
      AppendVPCmpEqD(Code, false, 2, 2, 2); // xmm2 = all ones
      AppendVInsertI128(Code, 1, 0, 2, 1);  // ymm1 = {Pattern.lo, all ones}
      AppendVPMovMskB(Code, true, 0, 1);    // eax
      AppendVMovMskPS(Code, true, 1, 1);    // ecx
      AppendVMovMskPD(Code, true, 2, 1);    // edx
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.SetYmm(0, Pattern);
      Env.Execute();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (LowByteMask | 0xFFFF'0000U));
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == (LowPsMask | 0xF0U));
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == (LowPdMask | 0xCU));
    }

    // Both halves known-zero and both halves known-all-ones
    {
      fextl::vector<uint8_t> Code;
      AppendVPXor(Code, true, 1, 1, 1);
      AppendVPMovMskB(Code, true, 0, 1);
      AppendVPCmpEqD(Code, true, 2, 2, 2);
      AppendVPMovMskB(Code, true, 1, 2);
      AppendVMovMskPS(Code, true, 2, 2);
      AppendVMovMskPD(Code, true, 3, 2); // ebx
      Code.push_back(0xC3);
      Env.LoadCode(Code);
      Env.ResetRunState();
      Env.Execute();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0ULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0xFFFF'FFFFULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0xFFULL);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == 0xFULL);
    }
  }
}
#endif // ARCHITECTURE_arm64 || VIXL_SIMULATOR
