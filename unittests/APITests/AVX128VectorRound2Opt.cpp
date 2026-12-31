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
  bool EnableAFP;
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
  bool CanExecute {true};
  DisasmCapture Capture;

  static constexpr size_t CodeBufSize = 4096 * 2;
  static constexpr size_t DataBufSize = 4096 * 2;
  static constexpr size_t StackBufSize = 4096 * 2;
  static constexpr size_t TotalRegionSize = CodeBufSize + DataBufSize + StackBufSize;

  explicit JITEnv(const ModeSpec& Mode, bool EnableDisasm = false, bool PreferZVAForVZero = false) {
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
#ifndef VIXL_SIMULATOR
    // Check the real host before overriding its features for code generation.
    CanExecute = (!Mode.EnableSVE256 || HostFeatures.SupportsSVE256()) &&
                 (!Mode.EnableFlagM || (HostFeatures.SupportsFlagM && HostFeatures.SupportsFlagM2)) &&
                 (!Mode.EnableDotProd || HostFeatures.SupportsDotProd) && (!Mode.EnableI8MM || HostFeatures.SupportsI8MM) &&
                 (!Mode.EnableAFP || HostFeatures.SupportsAFP) && (!PreferZVAForVZero || HostFeatures.SupportsCLZERO);
#endif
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
    HostFeatures.SupportsAFP = Mode.EnableAFP;
    HostFeatures.PreferZVAForVZero = PreferZVAForVZero;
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

  uint64_t GetRAX() const {
    return Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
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

void AppendRet(fextl::vector<uint8_t>& Out) {
  Out.push_back(0xC3);
}

// Pushf; pop rax; ret -> returns architectural RFLAGS in RAX.
void AppendSaveFlagsRet(fextl::vector<uint8_t>& Out) {
  Out.push_back(0x9C); // pushfq
  Out.push_back(0x58); // pop rax
  Out.push_back(0xC3); // ret
}

void AppendVXorPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0, 0x57, ModRMReg(Dst, Src2));
}

void AppendVPXor(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xEF, ModRMReg(Dst, Src2));
}

void AppendVPAnd(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xDB, ModRMReg(Dst, Src2));
}

void AppendVPAndMemRdi(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xDB, ModRMMemRdi(Dst));
}

void AppendVPAndN(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xDF, ModRMReg(Dst, Src2));
}

void AppendVPOr(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xEB, ModRMReg(Dst, Src2));
}

void AppendVMovDQA(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0x6F, ModRMReg(Dst, Src));
}

void AppendVPCmpEqB(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x74, ModRMReg(Dst, Src2));
}

void AppendVPCmpEqW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x75, ModRMReg(Dst, Src2));
}

void AppendVPCmpEqD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x76, ModRMReg(Dst, Src2));
}

void AppendVPCmpEqQ(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x29, ModRMReg(Dst, Src2));
}

void AppendVPCmpGtB(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x64, ModRMReg(Dst, Src2));
}

void AppendVPCmpGtD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0x66, ModRMReg(Dst, Src2));
}

void AppendVPCmpGtQ(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x37, ModRMReg(Dst, Src2));
}

void AppendVPAddD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xFE, ModRMReg(Dst, Src2));
}

void AppendVPSubD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xFA, ModRMReg(Dst, Src2));
}

void AppendVPSubSW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xE9, ModRMReg(Dst, Src2));
}

void AppendVPSubUSB(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xD8, ModRMReg(Dst, Src2));
}

void AppendVPMullD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x40, ModRMReg(Dst, Src2));
}

void AppendVPMulDQ(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x28, ModRMReg(Dst, Src2));
}

void AppendVPMulUDQ(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xF4, ModRMReg(Dst, Src2));
}

void AppendVPMinUD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x3B, ModRMReg(Dst, Src2));
}

void AppendVPMaxUD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x3F, ModRMReg(Dst, Src2));
}

void AppendVCmpPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 0, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVCmpPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xC2, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVMovMskPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t DstGpr, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 0, 0x50, ModRMReg(DstGpr, Src));
}

void AppendVMovMskPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t DstGpr, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0x50, ModRMReg(DstGpr, Src));
}

void AppendVPMovMskB(fextl::vector<uint8_t>& Out, bool L256, uint8_t DstGpr, uint8_t Src) {
  AppendVEX3(Out, 1, 0, L256, 0, 1, 0xD7, ModRMReg(DstGpr, Src));
}

void AppendVInsertI128(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVEX3(Out, 3, 0, true, Src1, 1, 0x38, ModRMReg(Dst, Src2));
  Out.push_back(Imm);
}

void AppendVPDPBUSD(fextl::vector<uint8_t>& Out, bool L256, bool Saturating, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, Saturating ? 0x51 : 0x50, ModRMReg(Dst, Src2));
}

void AppendVTestPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 2, 0, L256, 0, 1, 0x0E, ModRMReg(Dst, Src));
}

void AppendVTestPD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 2, 0, L256, 0, 1, 0x0F, ModRMReg(Dst, Src));
}

void AppendVPTest(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVEX3(Out, 2, 0, L256, 0, 1, 0x17, ModRMReg(Dst, Src));
}

void AppendVPShufB(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x00, ModRMReg(Dst, Src2));
}

void AppendVPSadBW(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xF6, ModRMReg(Dst, Src2));
}

void AppendVPermD(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Idx, uint8_t Src) {
  AppendVEX3(Out, 2, 0, true, Idx, 1, 0x36, ModRMReg(Dst, Src));
}

void AppendVPermILPSReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Idx) {
  AppendVEX3(Out, 2, 0, L256, Src, 1, 0x0C, ModRMReg(Dst, Idx));
}

void AppendVPermILPDReg(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src, uint8_t Idx) {
  AppendVEX3(Out, 2, 0, L256, Src, 1, 0x0D, ModRMReg(Dst, Idx));
}

void AppendVPSignD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x0A, ModRMReg(Dst, Src2));
}

void AppendVPSllVD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x47, ModRMReg(Dst, Src2));
}

void AppendVPSrlVQ(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 1, L256, Src1, 1, 0x45, ModRMReg(Dst, Src2));
}

void AppendVPSraVD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 2, 0, L256, Src1, 1, 0x46, ModRMReg(Dst, Src2));
}

void AppendVPSraD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xE2, ModRMReg(Dst, Src2));
}

void AppendVPSrlD(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVEX3(Out, 1, 0, L256, Src1, 1, 0xD2, ModRMReg(Dst, Src2));
}

void AppendVBlendVPS(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Mask) {
  AppendVEX3(Out, 3, 0, L256, Src1, 1, 0x4A, ModRMReg(Dst, Src2));
  Out.push_back(static_cast<uint8_t>((Mask & 0xFU) << 4));
}

// Legacy SSE encoders (for VectorOps.cpp paths)
void AppendSSE_66_0F(fextl::vector<uint8_t>& Out, uint8_t Op, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(Op);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendSSE_66_0F38(fextl::vector<uint8_t>& Out, uint8_t Op, uint8_t Dst, uint8_t Src) {
  Out.push_back(0x66);
  Out.push_back(0x0F);
  Out.push_back(0x38);
  Out.push_back(Op);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendSSE_F3_0F(fextl::vector<uint8_t>& Out, uint8_t Op, uint8_t Dst, uint8_t Src) {
  Out.push_back(0xF3);
  Out.push_back(0x0F);
  Out.push_back(Op);
  Out.push_back(ModRMReg(Dst, Src));
}

void AppendSSE_F2_0F(fextl::vector<uint8_t>& Out, uint8_t Op, uint8_t Dst, uint8_t Src) {
  Out.push_back(0xF2);
  Out.push_back(0x0F);
  Out.push_back(Op);
  Out.push_back(ModRMReg(Dst, Src));
}

constexpr uint64_t RFLAG_CF = 1ULL << 0;
constexpr uint64_t RFLAG_PF = 1ULL << 2;
constexpr uint64_t RFLAG_AF = 1ULL << 4;
constexpr uint64_t RFLAG_ZF = 1ULL << 6;
constexpr uint64_t RFLAG_SF = 1ULL << 7;
constexpr uint64_t RFLAG_OF = 1ULL << 11;
constexpr uint64_t RFLAG_TEST_MASK = RFLAG_CF | RFLAG_PF | RFLAG_AF | RFLAG_ZF | RFLAG_SF | RFLAG_OF;

uint64_t ExpectedTestFlags(bool ZF, bool CF) {
  return (ZF ? RFLAG_ZF : 0ULL) | (CF ? RFLAG_CF : 0ULL);
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
using YmmVal = JITEnv::YmmVal;

YmmVal MakeDwords(const std::array<uint32_t, 8>& Lanes) {
  YmmVal Out {};
  std::memcpy(Out.data(), Lanes.data(), sizeof(Out));
  return Out;
}

YmmVal MakeBytes(const std::array<uint8_t, 32>& Bytes) {
  YmmVal Out {};
  std::memcpy(Out.data(), Bytes.data(), sizeof(Out));
  return Out;
}

std::array<uint32_t, 8> ToDwords(const YmmVal& V) {
  std::array<uint32_t, 8> Out {};
  std::memcpy(Out.data(), V.data(), sizeof(Out));
  return Out;
}

std::array<uint8_t, 32> ToBytes(const YmmVal& V) {
  std::array<uint8_t, 32> Out {};
  std::memcpy(Out.data(), V.data(), sizeof(Out));
  return Out;
}

YmmVal RefVPDPBUSDS(const YmmVal& Acc, const YmmVal& U8Vec, const YmmVal& S8Vec) {
  auto AccD = ToDwords(Acc);
  auto A = ToBytes(U8Vec);
  auto B = ToBytes(S8Vec);
  std::array<uint32_t, 8> Out {};
  for (size_t Lane = 0; Lane < 8; ++Lane) {
    int64_t Sum = static_cast<int32_t>(AccD[Lane]);
    for (size_t k = 0; k < 4; ++k) {
      Sum += static_cast<int64_t>(A[Lane * 4 + k]) * static_cast<int64_t>(static_cast<int8_t>(B[Lane * 4 + k]));
    }
    Sum = std::clamp<int64_t>(Sum, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max());
    Out[Lane] = static_cast<uint32_t>(static_cast<int32_t>(Sum));
  }
  return MakeDwords(Out);
}
#endif

constexpr std::array<ModeSpec, 3> kModes {{
  {"AdvSIMD_DotProd_FlagM", false, true, true, false, false},
  {"AdvSIMD_Baseline", false, false, false, false, false},
  {"SVE256_DotProd_FlagM", true, true, true, false, false},
}};
} // namespace

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)

TEST_CASE("AVX128 Round-2 MOVMSK and MOVMSKB compact AdvSIMD lowering", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // 1. General 128-bit vmovmskps: cmlt + shrn + mov + bfi + ubfx (no uzp2/orr), all 16 sign masks.
      {
        fextl::vector<uint8_t> Code;
        AppendVMovMskPS(Code, false, 0, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "shrn") == 1);
          CHECK(CountContaining(Env.Capture.Lines, "bfi") == 1);
          CHECK(CountContaining(Env.Capture.Lines, "ubfx") == 1);
          CHECK(CountContaining(Env.Capture.Lines, "uzp2") == 0);
        }
#endif
        if (Env.CanExecute) {
          for (uint32_t Mask = 0; Mask < 16; ++Mask) {
            std::array<uint32_t, 8> Lanes {};
            for (uint32_t i = 0; i < 4; ++i) {
              Lanes[i] = ((Mask >> i) & 1U) ? (0x8000'0000U | (i * 0x12345U)) : (0x0000'0000U | (i * 0x12345U));
            }
            // Poison upper half to confirm 128-bit ignores it.
            Lanes[4] = 0xFFFF'FFFFU;
            Lanes[7] = 0x8000'0000U;
            Env.ResetRunState();
            Env.SetYmm(1, MakeDwords(Lanes));
            Env.Execute();
            CHECK(Env.GetRAX() == Mask);
          }
        }
      }

      // 2. Canonical 128-bit vmovmskps after vcmpps: skips cmlt completely.
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpPS(Code, false, 1, 2, 3, 1); // LT_OQ
        AppendVMovMskPS(Code, false, 0, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "cmlt") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "shrn") == 1);
        }
#endif
        if (Env.CanExecute) {
          for (uint32_t Mask = 0; Mask < 16; ++Mask) {
            std::array<uint32_t, 8> A {};
            std::array<uint32_t, 8> B {};
            for (uint32_t i = 0; i < 4; ++i) {
              A[i] = std::bit_cast<uint32_t>(1.0f + static_cast<float>(i));
              B[i] = std::bit_cast<uint32_t>(((Mask >> i) & 1U) ? (10.0f + static_cast<float>(i)) : (-1.0f));
            }
            Env.ResetRunState();
            Env.SetYmm(2, MakeDwords(A));
            Env.SetYmm(3, MakeDwords(B));
            Env.Execute();
            CHECK(Env.GetRAX() == Mask);
          }
        }
      }

      // 3. Canonical 128-bit vmovmskpd after vcmppd: uzp2 + mov + ubfx (no bfi/lsr).
      {
        fextl::vector<uint8_t> Code;
        AppendVCmpPD(Code, false, 1, 2, 3, 1); // LT_OQ
        AppendVMovMskPD(Code, false, 0, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "bfi") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "ubfx") == 1);
        }
#endif
        if (Env.CanExecute) {
          for (uint32_t Mask = 0; Mask < 4; ++Mask) {
            YmmVal A {std::bit_cast<uint64_t>(1.0), std::bit_cast<uint64_t>(2.0), 0, 0};
            YmmVal B {
              std::bit_cast<uint64_t>((Mask & 1U) ? 10.0 : -1.0),
              std::bit_cast<uint64_t>((Mask & 2U) ? 10.0 : -1.0),
              0,
              0,
            };
            Env.ResetRunState();
            Env.SetYmm(2, A);
            Env.SetYmm(3, B);
            Env.Execute();
            CHECK(Env.GetRAX() == Mask);
          }
        }
      }

      // 4. General & canonical 256-bit vmovmskpd: shrn + bfi + ubfx, skips cmlt when canonical.
      {
        fextl::vector<uint8_t> CodeGen;
        AppendVMovMskPD(CodeGen, true, 0, 1);
        AppendRet(CodeGen);
        Env.CompileOnly(CodeGen);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "shrn") == 1);
          CHECK(CountContaining(Env.Capture.Lines, "bfi") == 1);
          CHECK(CountContaining(Env.Capture.Lines, "ubfx") == 1);
        }
#endif
        if (Env.CanExecute) {
          for (uint32_t Mask = 0; Mask < 16; ++Mask) {
            YmmVal V {};
            for (uint32_t i = 0; i < 4; ++i) {
              V[i] = ((Mask >> i) & 1U) ? (0x8000'0000'0000'0000ULL | (i * 0x1111ULL)) : (0x7FFF'FFFF'FFFF'FFFFULL - i);
            }
            Env.ResetRunState();
            Env.SetYmm(1, V);
            Env.Execute();
            CHECK(Env.GetRAX() == Mask);
          }
        }

        fextl::vector<uint8_t> CodeCanon;
        AppendVPCmpEqQ(CodeCanon, true, 1, 2, 3);
        AppendVMovMskPD(CodeCanon, true, 0, 1);
        AppendRet(CodeCanon);
        Env.CompileOnly(CodeCanon);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "cmlt") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "shrn") == 1);
        }
#endif
        if (Env.CanExecute) {
          for (uint32_t Mask = 0; Mask < 16; ++Mask) {
            YmmVal A {1, 2, 3, 4};
            YmmVal B {
              (Mask & 1U) ? 1ULL : 9ULL,
              (Mask & 2U) ? 2ULL : 9ULL,
              (Mask & 4U) ? 3ULL : 9ULL,
              (Mask & 8U) ? 4ULL : 9ULL,
            };
            Env.ResetRunState();
            Env.SetYmm(2, A);
            Env.SetYmm(3, B);
            Env.Execute();
            CHECK(Env.GetRAX() == Mask);
          }
        }
      }

      // 5. Canonical 256-bit vmovmskps after vpcmpeqd: shrn.4h #15 path, all 256 masks exact.
      {
        fextl::vector<uint8_t> Code;
        AppendVPCmpEqD(Code, true, 1, 2, 3);
        AppendVMovMskPS(Code, true, 0, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "shrn") == 1);
          CHECK(CountContaining(Env.Capture.Lines, "cmlt") == 0);
        }
#endif
        if (Env.CanExecute) {
          for (uint32_t Mask = 0; Mask < 256; ++Mask) {
            std::array<uint32_t, 8> A {};
            std::array<uint32_t, 8> B {};
            for (uint32_t i = 0; i < 8; ++i) {
              A[i] = i + 1;
              B[i] = ((Mask >> i) & 1U) ? (i + 1) : (i + 100);
            }
            Env.ResetRunState();
            Env.SetYmm(2, MakeDwords(A));
            Env.SetYmm(3, MakeDwords(B));
            Env.Execute();
            CHECK(Env.GetRAX() == Mask);
          }
        }
      }

      // 6. Low-zero + dynamic-high 256-bit vmovmskps & vmovmskpd, plus canonical high-half vpmovmskb.
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, false, 1, 1, 1);  // ymm1 = 0
        AppendVInsertI128(Code, 1, 1, 2, 1); // ymm1.low = 0, ymm1.high = xmm2
        AppendVMovMskPS(Code, true, 0, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          for (uint32_t HighMask = 0; HighMask < 16; ++HighMask) {
            std::array<uint32_t, 8> X2 {};
            for (uint32_t i = 0; i < 4; ++i) {
              X2[i] = ((HighMask >> i) & 1U) ? 0xBF80'0000U : 0x3F80'0000U;
            }
            Env.ResetRunState();
            Env.SetYmm(2, MakeDwords(X2));
            Env.Execute();
            CHECK(Env.GetRAX() == (HighMask << 4));
          }
        }

        fextl::vector<uint8_t> CodeMaskB;
        AppendVPCmpEqB(CodeMaskB, true, 1, 2, 3);
        AppendVPMovMskB(CodeMaskB, true, 0, 1);
        AppendRet(CodeMaskB);
        Env.CompileOnly(CodeMaskB);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "cmlt") == 0);
        }
#endif
        if (Env.CanExecute) {
          const std::array<uint32_t, 5> Patterns {0x0000'0000U, 0xFFFF'FFFFU, 0xA55A'3C96U, 0x8000'0001U, 0x00FF'FF00U};
          for (uint32_t Pat : Patterns) {
            std::array<uint8_t, 32> A {};
            std::array<uint8_t, 32> B {};
            for (uint32_t i = 0; i < 32; ++i) {
              A[i] = static_cast<uint8_t>(i);
              B[i] = ((Pat >> i) & 1U) ? static_cast<uint8_t>(i) : static_cast<uint8_t>(i ^ 0xFFU);
            }
            Env.ResetRunState();
            Env.SetYmm(2, MakeBytes(A));
            Env.SetYmm(3, MakeBytes(B));
            Env.Execute();
            CHECK(Env.GetRAX() == Pat);
          }
        }
      }
    }
  }
}

TEST_CASE("AVX128 Round-2 saturating 256-bit VPDPBUSDS DotProd neg+sdot lowering", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      fextl::vector<uint8_t> Code;
      AppendVPDPBUSD(Code, true, true, 0, 1, 2);
      AppendRet(Code);
      Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
      if (!Mode.EnableSVE256 && Mode.EnableDotProd && !Mode.EnableI8MM) {
        CHECK(CountContaining(Env.Capture.Lines, "#0x80") == 1);
        CHECK(CountContaining(Env.Capture.Lines, "#0x40") == 0);
        CHECK(CountContaining(Env.Capture.Lines, "neg ") == 2);
        CHECK(CountContaining(Env.Capture.Lines, "sdot") == 4);
        CHECK(CountContaining(Env.Capture.Lines, "sqadd") == 2);
      }
#endif

      const std::array<std::array<YmmVal, 3>, 4> Cases {{
        {
          MakeDwords({0x7FFF'FFF0U, 0x8000'0010U, 0, 12345, 0x7FFF'FFFFU, 0x8000'0000U, 0x7FFE'0000U, 0x8001'0000U}),
          MakeBytes({0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x80, 0x80, 0x80, 0x80, 0x01, 0x7F, 0x80, 0xFF,
                     0xFF, 0xFE, 0xFD, 0xFC, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}),
          MakeBytes({0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7F, 0x80, 0x01, 0xFF,
                     0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80, 0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80}),
        },
        {
          MakeDwords({0, 0, 0, 0, 0, 0, 0, 0}),
          MakeBytes({0x00, 0x00, 0x00, 0x00, 0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x81, 0xFE, 0xFF, 0x10, 0x20, 0x30, 0x40,
                     0xFF, 0x00, 0xFF, 0x00, 0xAA, 0x55, 0xCC, 0x33, 0x01, 0x02, 0x03, 0x04, 0x99, 0x88, 0x77, 0x66}),
          MakeBytes({0x80, 0x7F, 0xFF, 0x01, 0x80, 0x80, 0x80, 0x80, 0x7F, 0x80, 0x7F, 0x80, 0xFF, 0xFE, 0xFD, 0xFC,
                     0x7F, 0x80, 0x80, 0x7F, 0x01, 0xFF, 0x02, 0xFE, 0x80, 0x7F, 0x80, 0x7F, 0x7E, 0x81, 0x7D, 0x82}),
        },
        {
          MakeDwords({0x7FFF'0000U, 0x8000'FFFFU, 0xFFFF'FFFFU, 1, 0x7FFF'8000U, 0x8000'7FFFU, 0x0001'0000U, 0xFFFF'0000U}),
          MakeBytes({0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                     0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x01, 0x7F, 0x80, 0xFF, 0xFE, 0x01, 0x00}),
          MakeBytes({0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
                     0x40, 0x40, 0x40, 0x40, 0xC0, 0xC0, 0xC0, 0xC0, 0x80, 0x7F, 0x80, 0x7F, 0x80, 0x7F, 0x80, 0x7F}),
        },
        {
          MakeDwords({0x7FFE'053CU, 0x8001'FB00U, 0x7FFE'053DU, 0x8001'FAFFU, 0x7FFE'053CU, 0x8001'FB00U, 0x7FFE'053DU, 0x8001'FAFFU}),
          MakeBytes({0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                     0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF}),
          MakeBytes({0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80, 0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80,
                     0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80, 0x7F, 0x7F, 0x7F, 0x7F, 0x80, 0x80, 0x80, 0x80}),
        },
      }};

      if (Env.CanExecute) {
        for (const auto& C : Cases) {
          Env.ResetRunState();
          Env.SetYmm(0, C[0]);
          Env.SetYmm(1, C[1]);
          Env.SetYmm(2, C[2]);
          Env.Execute();
          CHECK(Env.GetYmm(0) == RefVPDPBUSDS(C[0], C[1], C[2]));
        }
      }
    }
  }
}

TEST_CASE("AVX128 Round-2 VectorALU and VANDN known-zero and all-ones folding", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      const YmmVal Sample = MakeDwords({0U, 1U, 0xFFFF'FFFFU, 0x8000'0000U, 0x7FFF'FFFFU, 0U, 0xFFFF'0000U, 0x0000'8000U});

      // 1. vpcmpeqw/d against known-zero uses cmeq #0; vpcmpgtb/d/q uses cmgt #0 and cmlt #0.
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, true, 1, 1, 1);
        AppendVPCmpEqD(Code, true, 0, 2, 1); // x == 0
        AppendVPCmpGtD(Code, true, 3, 2, 1); // x > 0
        AppendVPCmpGtD(Code, true, 4, 1, 2); // 0 > x  (x < 0)
        AppendVPCmpEqW(Code, true, 5, 2, 1); // i16 == 0
        AppendVPCmpGtB(Code, true, 6, 2, 1); // i8 > 0
        AppendVPCmpGtQ(Code, true, 7, 1, 2); // i64 < 0
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "cmeq v") == 4);
          CHECK(CountContaining(Env.Capture.Lines, "cmgt v") == 4);
          CHECK(CountContaining(Env.Capture.Lines, "cmlt v") == 4);
        }
#endif
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(2, Sample);
          Env.Execute();
          const auto In = ToDwords(Sample);
          std::array<uint32_t, 8> Eq0 {}, Gt0 {}, Lt0 {};
          for (size_t i = 0; i < 8; ++i) {
            const int32_t S = static_cast<int32_t>(In[i]);
            Eq0[i] = S == 0 ? 0xFFFF'FFFFU : 0U;
            Gt0[i] = S > 0 ? 0xFFFF'FFFFU : 0U;
            Lt0[i] = S < 0 ? 0xFFFF'FFFFU : 0U;
          }
          CHECK(Env.GetYmm(0) == MakeDwords(Eq0));
          CHECK(Env.GetYmm(3) == MakeDwords(Gt0));
          CHECK(Env.GetYmm(4) == MakeDwords(Lt0));
          YmmVal ExpLt64 {};
          for (size_t i = 0; i < 4; ++i) {
            ExpLt64[i] = static_cast<int64_t>(Sample[i]) < 0 ? ~0ULL : 0ULL;
          }
          CHECK(Env.GetYmm(7) == ExpLt64);
        }
      }

      // 2. All-ones folds: vpxor -> mvn, vpandn -> mvn, vpmulld -> neg, vpor -> ~0, in-place vpand -> no-op.
      {
        fextl::vector<uint8_t> Code;
        AppendVPCmpEqD(Code, true, 1, 1, 1); // all ones
        AppendVPXor(Code, true, 0, 2, 1);    // ~x
        AppendVPAndN(Code, true, 3, 2, 1);   // ~x & ~0 == ~x
        AppendVPMullD(Code, true, 4, 2, 1);  // -x
        AppendVPOr(Code, true, 5, 2, 1);     // x | ~0 == ~0
        AppendVPAnd(Code, true, 2, 2, 1);    // x & ~0 == x (in-place KeepLow+KeepHigh)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "eor v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "bic v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "mul v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "and v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "orr v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "mvn v") >= 4);
          CHECK(CountContaining(Env.Capture.Lines, "neg v") == 2);
        }
#endif
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(2, Sample);
          Env.Execute();
          const auto In = ToDwords(Sample);
          std::array<uint32_t, 8> NotV {}, NegV {};
          for (size_t i = 0; i < 8; ++i) {
            NotV[i] = ~In[i];
            NegV[i] = static_cast<uint32_t>(0U - In[i]);
          }
          CHECK(Env.GetYmm(0) == MakeDwords(NotV));
          CHECK(Env.GetYmm(3) == MakeDwords(NotV));
          CHECK(Env.GetYmm(4) == MakeDwords(NegV));
          CHECK(Env.GetYmm(5) == YmmVal {~0ULL, ~0ULL, ~0ULL, ~0ULL});
          CHECK(Env.GetYmm(2) == Sample);
        }
      }

      // 3. Subtraction with 0 (0 - x -> neg for vpsubd, x - 0 -> x for vpsubsw, 0 - x -> 0 for vpsubusb) & umin/umax folds.
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, true, 1, 1, 1);   // 0
        AppendVPCmpEqD(Code, true, 5, 5, 5); // ~0
        AppendVPSubD(Code, true, 0, 1, 2);   // 0 - x == neg(x)
        AppendVPSubSW(Code, true, 7, 2, 1);  // sat_s16(x - 0) == x
        AppendVPSubUSB(Code, true, 3, 1, 2); // sat_u8(0 - x) == 0
        AppendVPMinUD(Code, true, 4, 2, 5);  // min_u32(x, ~0) == x
        AppendVPMaxUD(Code, true, 6, 2, 1);  // max_u32(x, 0) == x
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "neg v") == 2);
          CHECK(CountContaining(Env.Capture.Lines, "sub v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "sqsub v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "uqsub v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "umin v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "umax v") == 0);
        }
#endif
        if (Env.CanExecute) {
          const YmmVal Words =
            MakeDwords({0x8000'7FFFU, 0x0000'FFFFU, 0x8001'0001U, 0x1234'EDCCU, 0x8000'8000U, 0x0001'FFFFU, 0x7FFF'0000U, 0xABCD'5433U});
          Env.ResetRunState();
          Env.SetYmm(2, Words);
          Env.Execute();
          const auto InD = ToDwords(Words);
          std::array<uint32_t, 8> NegD {};
          for (size_t i = 0; i < 8; ++i) {
            NegD[i] = static_cast<uint32_t>(0U - InD[i]);
          }
          CHECK(Env.GetYmm(0) == MakeDwords(NegD));
          CHECK(Env.GetYmm(7) == Words);
          CHECK(Env.GetYmm(3) == YmmVal {0, 0, 0, 0});
          CHECK(Env.GetYmm(4) == Words);
          CHECK(Env.GetYmm(6) == Words);
        }
      }

      // 4. Mixed 128-bit high-zero + in-place 256-bit vpaddd elides high-half add, and memory vpand preserves load.
      {
        fextl::vector<uint8_t> Code;
        AppendVMovDQA(Code, false, 1, 3);  // ymm1.high = 0
        AppendVPAddD(Code, true, 2, 2, 1); // ymm2.high unchanged (KeepHigh)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "add v") == 1);
        }
#endif
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(2, MakeDwords({1, 2, 3, 4, 50, 60, 70, 80}));
          Env.SetYmm(3, MakeDwords({10, 20, 30, 40, 999, 999, 999, 999}));
          Env.Execute();
          CHECK(Env.GetYmm(2) == MakeDwords({11, 22, 33, 44, 50, 60, 70, 80}));
        }

        fextl::vector<uint8_t> CodeMem;
        AppendVXorPS(CodeMem, true, 1, 1, 1);
        AppendVPAndMemRdi(CodeMem, true, 0, 1);
        AppendRet(CodeMem);
        Env.CompileOnly(CodeMem);
        if (Env.CanExecute) {
          std::memset(Env.DataBuf, 0xFF, 32);
          Env.ResetRunState(Env.DataAddr());
          Env.SetYmm(0, Sample);
          Env.Execute();
          CHECK(Env.GetYmm(0) == YmmVal {0, 0, 0, 0});
        }
      }
    }
  }
}

TEST_CASE("AVX128 Round-2 VTESTPS, VTESTPD, and VPTEST known-zero and all-ones fast paths", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // 1. Src2 == ~0 (all-ones): De Morgan orr+and+mvn, 0 bic, tests all 4 (ZF, CF) outcomes.
      for (int Kind = 0; Kind < 3; ++Kind) {
        fextl::vector<uint8_t> Code;
        AppendVPCmpEqD(Code, true, 1, 1, 1); // ymm1 = ~0
        if (Kind == 0) {
          AppendVPTest(Code, true, 0, 1);
        } else if (Kind == 1) {
          AppendVTestPS(Code, true, 0, 1);
        } else {
          AppendVTestPD(Code, true, 0, 1);
        }
        AppendSaveFlagsRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "bic") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "mvn") == 1);
        }
#endif
        if (Env.CanExecute) {
          const std::array<std::pair<YmmVal, std::pair<bool, bool>>, 5> Cases {{
            {YmmVal {0, 0, 0, 0}, {true, false}},
            {YmmVal {~0ULL, ~0ULL, ~0ULL, ~0ULL}, {false, true}},
            {MakeDwords({0x8000'0000U, 0x8000'0000U, 0x8000'0000U, 0x8000'0000U, 0x8000'0000U, 0x8000'0000U, 0x8000'0000U, 0x8000'0000U}),
             {false, Kind != 0}},
            {MakeDwords({0x8000'0000U, 0, 0, 0, 0, 0, 0, 0}), {Kind == 2, false}},
            {MakeDwords({0, 0, 0, 0, 0, 0, 0, 0x8000'0000U}), {false, false}},
          }};
          for (const auto& [Val, Expect] : Cases) {
            Env.ResetRunState();
            Env.SetYmm(0, Val);
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(Expect.first, Expect.second));
          }
        }
      }

      // 2. Src2 == 0 -> ZF=1, CF=1; Src1 == ~0 -> CF=1; Src1 == 0 -> ZF=1.
      for (int Kind = 0; Kind < 3; ++Kind) {
        auto EmitTest = [Kind](fextl::vector<uint8_t>& C, uint8_t A, uint8_t B) {
          if (Kind == 0) {
            AppendVPTest(C, true, A, B);
          } else if (Kind == 1) {
            AppendVTestPS(C, true, A, B);
          } else {
            AppendVTestPD(C, true, A, B);
          }
        };

        // Src2 == 0
        {
          fextl::vector<uint8_t> Code;
          AppendVXorPS(Code, true, 1, 1, 1);
          EmitTest(Code, 0, 1);
          AppendSaveFlagsRet(Code);
          Env.CompileOnly(Code);
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(0, YmmVal {~0ULL, 1, ~0ULL, 2});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(true, true));
          }
        }

        // Src1 == ~0
        {
          fextl::vector<uint8_t> Code;
          AppendVPCmpEqD(Code, true, 0, 0, 0);
          EmitTest(Code, 0, 1);
          AppendSaveFlagsRet(Code);
          Env.CompileOnly(Code);

          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(1, YmmVal {0, 0, 0, 0});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(true, true));

            Env.ResetRunState();
            Env.SetYmm(1, YmmVal {0, 0, 0, 0x8000'0000'0000'0000ULL});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(false, true));
          }
        }

        // Src1 == 0
        {
          fextl::vector<uint8_t> Code;
          AppendVXorPS(Code, true, 0, 0, 0);
          EmitTest(Code, 0, 1);
          AppendSaveFlagsRet(Code);
          Env.CompileOnly(Code);

          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(1, YmmVal {0, 0, 0, 0});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(true, true));

            Env.ResetRunState();
            Env.SetYmm(1, YmmVal {0, 0, 0x8000'0000'0000'0000ULL, 0});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(true, false));
          }
        }

        // Src2.High == 0 (via 128-bit vmovdqa xmm1, xmm2): collapses 256-bit test to 128-bit!
        {
          fextl::vector<uint8_t> Code;
          AppendVMovDQA(Code, false, 1, 2);
          EmitTest(Code, 0, 1);
          AppendSaveFlagsRet(Code);
          Env.CompileOnly(Code);

          if (Env.CanExecute) {
            // Upper half of ymm0 has all-1s, but Src2.High == 0 so upper half must not affect flags.
            Env.ResetRunState();
            Env.SetYmm(0, YmmVal {0, 0, ~0ULL, ~0ULL});
            Env.SetYmm(2, YmmVal {0x8000'0000'0000'0000ULL, 0, ~0ULL, ~0ULL});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(true, false));

            Env.ResetRunState();
            Env.SetYmm(0, YmmVal {0x8000'0000'0000'0000ULL, 0, 0, 0});
            Env.SetYmm(2, YmmVal {0x8000'0000'0000'0000ULL, 0, ~0ULL, ~0ULL});
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(false, true));
          }
        }
      }

      // 3. Mixed half Src1 (low zero, high all-ones) in 256-bit vptest.
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, false, 0, 0, 0);
        AppendVPCmpEqD(Code, false, 2, 2, 2);
        AppendVInsertI128(Code, 0, 0, 2, 1); // ymm0 = {0, ~0}
        AppendVPTest(Code, true, 0, 1);
        AppendSaveFlagsRet(Code);
        Env.CompileOnly(Code);

        if (Env.CanExecute) {
          // ZF = (ymm1.high == 0), CF = (ymm1.low == 0)
          for (int LowNZ = 0; LowNZ < 2; ++LowNZ) {
            for (int HighNZ = 0; HighNZ < 2; ++HighNZ) {
              Env.ResetRunState();
              Env.SetYmm(1, YmmVal {LowNZ ? 0x10ULL : 0ULL, 0, HighNZ ? 0x20ULL : 0ULL, 0});
              Env.Execute();
              CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(HighNZ == 0, LowNZ == 0));
            }
          }
        }
      }
    }
  }
}

TEST_CASE("AVX128 Round-2 VPMULL, VPSADBW, VPSHUFB, VPERMD/VPERMIL, VPSIGN, and Shift folds", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // 1. 256-bit self-operand vpmuldq / vpmuludq emits only 1 uzp1.
      {
        fextl::vector<uint8_t> Code;
        AppendVPMulDQ(Code, true, 0, 1, 1);
        AppendVPMulUDQ(Code, true, 2, 1, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "uzp1") == 2); // 1 per op instead of 2 per op
        }
#endif
        if (Env.CanExecute) {
          const YmmVal In = MakeDwords({0xFFFF'FFFB, 0xDEAD'BEEF, 0x8000'0000, 0x1111'1111, 0x7FFF'FFFF, 0x2222'2222, 0xFFFF'FFFF, 0x3333'3333});
          Env.ResetRunState();
          Env.SetYmm(1, In);
          Env.Execute();
          const auto D = ToDwords(In);
          YmmVal ExpS {}, ExpU {};
          for (size_t i = 0; i < 4; ++i) {
            const int64_t S = static_cast<int32_t>(D[i * 2]);
            const uint64_t U = D[i * 2];
            ExpS[i] = static_cast<uint64_t>(S * S);
            ExpU[i] = U * U;
          }
          CHECK(Env.GetYmm(0) == ExpS);
          CHECK(Env.GetYmm(2) == ExpU);
        }
      }

      // 2. Self-operand vpsadbw -> zero (0 uabd).
      {
        fextl::vector<uint8_t> Code;
        AppendVPSadBW(Code, true, 0, 1, 1);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "uabd") == 0);
        }
#endif
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(1, YmmVal {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0x1111'2222'3333'4444ULL});
          Env.Execute();
          CHECK(Env.GetYmm(0) == YmmVal {0, 0, 0, 0});
        }
      }

      // 3. vpshufb zero mask -> dup byte 0, all-ones mask -> zero (0 tbl).
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, true, 2, 2, 2);
        AppendVPCmpEqD(Code, true, 3, 3, 3);
        AppendVPShufB(Code, true, 0, 1, 2); // dup byte 0 per 128-bit half
        AppendVPShufB(Code, true, 4, 1, 3); // all zero
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "tbl") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "dup") == 2);
        }
#endif
        if (Env.CanExecute) {
          std::array<uint8_t, 32> InB {};
          for (size_t i = 0; i < 32; ++i) {
            InB[i] = static_cast<uint8_t>(0x30 + i);
          }
          Env.ResetRunState();
          Env.SetYmm(1, MakeBytes(InB));
          Env.Execute();
          std::array<uint8_t, 32> ExpDup {};
          std::fill_n(ExpDup.begin(), 16, InB[0]);
          std::fill_n(ExpDup.begin() + 16, 16, InB[16]);
          CHECK(Env.GetYmm(0) == MakeBytes(ExpDup));
          CHECK(Env.GetYmm(4) == YmmVal {0, 0, 0, 0});
        }
      }

      // 4. vpermd & vpermilps/pd with known-zero and known-all-ones indices (0 tbl).
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, true, 2, 2, 2);
        AppendVPCmpEqD(Code, true, 3, 3, 3);
        AppendVPermD(Code, 0, 2, 1);             // dup lane 0 across all 8 lanes
        AppendVPermD(Code, 4, 3, 1);             // dup lane 7 across all 8 lanes
        AppendVPermILPSReg(Code, true, 5, 1, 2); // per-half dup lane 0
        AppendVPermILPDReg(Code, true, 6, 1, 3); // per-half dup double 1
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "tbl") == 0);
        }
#endif
        if (Env.CanExecute) {
          const YmmVal In = MakeDwords({10, 20, 30, 40, 50, 60, 70, 80});
          Env.ResetRunState();
          Env.SetYmm(1, In);
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({10, 10, 10, 10, 10, 10, 10, 10}));
          CHECK(Env.GetYmm(4) == MakeDwords({80, 80, 80, 80, 80, 80, 80, 80}));
          CHECK(Env.GetYmm(5) == MakeDwords({10, 10, 10, 10, 50, 50, 50, 50}));
          CHECK(Env.GetYmm(6) == YmmVal {In[1], In[1], In[3], In[3]});
        }
      }

      // 5. vpsignd with zero & all-ones control; variable & wide shifts with zero & all-ones count.
      {
        fextl::vector<uint8_t> Code;
        AppendVXorPS(Code, true, 2, 2, 2);
        AppendVPCmpEqD(Code, true, 3, 3, 3);
        AppendVPSignD(Code, true, 0, 1, 3); // neg
        AppendVPSraVD(Code, true, 4, 1, 3); // sshr #31
        AppendVPSllVD(Code, true, 5, 1, 2); // copy
        AppendVPSrlVQ(Code, true, 6, 1, 3); // zero
        AppendVPSraD(Code, true, 7, 1, 3);  // sshr #31
        AppendVPSrlD(Code, true, 2, 1, 3);  // zero (overwrites ymm2)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "mul v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "ushl v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "sshl v") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "neg v") == 2);
          CHECK(CountContaining(Env.Capture.Lines, "sshr v") == 4);
        }
#endif
        if (Env.CanExecute) {
          const YmmVal In = MakeDwords({0U, 1U, 0xFFFF'FFFFU, 0x8000'0000U, 0x7FFF'FFFFU, 42U, 0x8000'0001U, 0x1234'5678U});
          Env.ResetRunState();
          Env.SetYmm(1, In);
          Env.Execute();
          const auto D = ToDwords(In);
          std::array<uint32_t, 8> Neg {}, Sign {};
          for (size_t i = 0; i < 8; ++i) {
            Neg[i] = static_cast<uint32_t>(0U - D[i]);
            Sign[i] = (D[i] & 0x8000'0000U) ? 0xFFFF'FFFFU : 0U;
          }
          CHECK(Env.GetYmm(0) == MakeDwords(Neg));
          CHECK(Env.GetYmm(4) == MakeDwords(Sign));
          CHECK(Env.GetYmm(5) == In);
          CHECK(Env.GetYmm(6) == YmmVal {0, 0, 0, 0});
          CHECK(Env.GetYmm(7) == MakeDwords(Sign));
          CHECK(Env.GetYmm(2) == YmmVal {0, 0, 0, 0});
        }
      }
    }
  }
}

TEST_CASE("VectorOps Round-2 self-operand collapses and VBSL boolean algebra", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // 1. Legacy SSE self-operand collapses: psubusb, psubsw, psadbw -> movi #0; pavgb, pminud, pmaxsd -> no-op.
      {
        fextl::vector<uint8_t> Code;
        AppendSSE_66_0F(Code, 0xD8, 0, 0);   // psubusb xmm0, xmm0 -> 0
        AppendSSE_66_0F(Code, 0xE9, 1, 1);   // psubsw  xmm1, xmm1 -> 0
        AppendSSE_66_0F(Code, 0xF6, 2, 2);   // psadbw  xmm2, xmm2 -> 0
        AppendSSE_66_0F(Code, 0xE0, 3, 3);   // pavgb   xmm3, xmm3 -> xmm3
        AppendSSE_66_0F38(Code, 0x3B, 4, 4); // pminud  xmm4, xmm4 -> xmm4
        AppendSSE_66_0F38(Code, 0x3D, 5, 5); // pmaxsd  xmm5, xmm5 -> xmm5
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "uqsub") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "sqsub") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "uabd") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "urhadd") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "umin") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "smax") == 0);
        }
#endif
        if (Env.CanExecute) {
          const YmmVal V3 {0x0123'4567'89AB'CDEFULL, 0xFEDC'BA98'7654'3210ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0x1111'2222'3333'4444ULL};
          const YmmVal V4 {0xFFFF'FFFF'0000'0001ULL, 0x8000'0000'7FFF'FFFFULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL};
          const YmmVal V5 {0x8000'0000'8000'0001ULL, 0x7FFF'FFFF'0000'0000ULL, 0x1234'5678'9ABC'DEF0ULL, 0x0FED'CBA9'8765'4321ULL};
          Env.ResetRunState();
          Env.SetYmm(0, V3);
          Env.SetYmm(1, V4);
          Env.SetYmm(2, V5);
          Env.SetYmm(3, V3);
          Env.SetYmm(4, V4);
          Env.SetYmm(5, V5);
          Env.Execute();
          CHECK(Env.GetYmm(0)[0] == 0);
          CHECK(Env.GetYmm(0)[1] == 0);
          CHECK(Env.GetYmm(1)[0] == 0);
          CHECK(Env.GetYmm(1)[1] == 0);
          CHECK(Env.GetYmm(2)[0] == 0);
          CHECK(Env.GetYmm(2)[1] == 0);
          CHECK(Env.GetYmm(3)[0] == V3[0]);
          CHECK(Env.GetYmm(3)[1] == V3[1]);
          CHECK(Env.GetYmm(4)[0] == V4[0]);
          CHECK(Env.GetYmm(4)[1] == V4[1]);
          CHECK(Env.GetYmm(5)[0] == V5[0]);
          CHECK(Env.GetYmm(5)[1] == V5[1]);
        }
      }

      // 2. Non-AFP scalar minss/maxsd/cmpltss/cmpltsd self-operand collapses (incl. -0.0, sNaN, qNaN).
      {
        fextl::vector<uint8_t> Code;
        AppendSSE_F3_0F(Code, 0x5D, 0, 0); // minss xmm0, xmm0
        AppendSSE_F2_0F(Code, 0x5F, 1, 1); // maxsd xmm1, xmm1
        AppendSSE_F3_0F(Code, 0xC2, 2, 2);
        Code.push_back(1); // cmpltss xmm2, xmm2 -> lane 0 = 0
        AppendSSE_F2_0F(Code, 0xC2, 3, 3);
        Code.push_back(1); // cmpltsd xmm3, xmm3 -> lane 0 = 0
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256 && !Mode.EnableAFP) {
          CHECK(CountContaining(Env.Capture.Lines, "fcmp") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "fcsel") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "fcmgt") == 0);
        }
#endif
        if (Env.CanExecute) {
          const std::array<uint32_t, 5> F32Cases {0x0000'0000U, 0x8000'0000U, 0x3F80'0000U, 0x7FC0'1234U, 0x7F80'1234U};
          const std::array<uint64_t, 5> F64Cases {
            0x0000'0000'0000'0000ULL, 0x8000'0000'0000'0000ULL, 0xBFF0'0000'0000'0000ULL,
            0x7FF8'0000'0000'1234ULL, 0x7FF0'0000'0000'1234ULL,
          };
          for (size_t i = 0; i < F32Cases.size(); ++i) {
            const YmmVal In0 = MakeDwords({F32Cases[i], 0xAAAA'BBBB, 0xCCCC'DDDD, 0xEEEE'FFFF, 0, 0, 0, 0});
            const YmmVal In1 {F64Cases[i], 0x1122'3344'5566'7788ULL, 0, 0};
            Env.ResetRunState();
            Env.SetYmm(0, In0);
            Env.SetYmm(1, In1);
            Env.SetYmm(2, In0);
            Env.SetYmm(3, In1);
            Env.Execute();
            CHECK(Env.GetYmm(0)[0] == In0[0]);
            CHECK(Env.GetYmm(0)[1] == In0[1]);
            CHECK(Env.GetYmm(1)[0] == In1[0]);
            CHECK(Env.GetYmm(1)[1] == In1[1]);
            const auto Cmp32 = ToDwords(Env.GetYmm(2));
            CHECK(Cmp32[0] == 0U);
            CHECK(Cmp32[1] == 0xAAAA'BBBBU);
            CHECK(Cmp32[2] == 0xCCCC'DDDDU);
            CHECK(Cmp32[3] == 0xEEEE'FFFFU);
            CHECK(Env.GetYmm(3)[0] == 0ULL);
            CHECK(Env.GetYmm(3)[1] == In1[1]);
          }
        }
      }

      // 3. VBSL boolean algebra: Mask == True -> orr(Mask, False); Mask == False -> and(Mask, True).
      {
        fextl::vector<uint8_t> Code;
        AppendVPCmpEqD(Code, true, 3, 6, 7);     // canonical mask in ymm3
        AppendVBlendVPS(Code, true, 0, 1, 3, 3); // bsl(ymm3, True=ymm3, False=ymm1) == orr(ymm3, ymm1)
        AppendVBlendVPS(Code, true, 2, 3, 4, 3); // bsl(ymm3, True=ymm4, False=ymm3) == and(ymm3, ymm4)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "bsl") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "bit") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "bif") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "orr v") == 2);
          CHECK(CountContaining(Env.Capture.Lines, "and v") == 2);
        }
#endif
        if (Env.CanExecute) {
          const YmmVal A = MakeDwords({1, 2, 3, 4, 5, 6, 7, 8});
          const YmmVal B = MakeDwords({1, 9, 3, 9, 9, 6, 9, 8});
          const YmmVal V1 {0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL, 0x0102'0304'0506'0708ULL, 0xF0E0'D0C0'B0A0'9080ULL};
          const YmmVal V4 {0xA5A5'5A5A'1234'5678ULL, 0x8765'4321'CAFE'BABEULL, 0xDEAD'BEEF'0BAD'F00DULL, 0x3141'5926'5358'9793ULL};
          Env.ResetRunState();
          Env.SetYmm(1, V1);
          Env.SetYmm(4, V4);
          Env.SetYmm(6, A);
          Env.SetYmm(7, B);
          Env.Execute();
          const YmmVal Mask = Env.GetYmm(3);
          YmmVal ExpOr {}, ExpAnd {};
          for (size_t i = 0; i < 4; ++i) {
            ExpOr[i] = Mask[i] | V1[i];
            ExpAnd[i] = Mask[i] & V4[i];
          }
          CHECK(Env.GetYmm(0) == ExpOr);
          CHECK(Env.GetYmm(2) == ExpAnd);
        }
      }
    }
  }
}

TEST_CASE("AVX128 Round-3 clean-zero VZEROUPPER/VZEROALL elision and dirty-write negative guards", "[AVX128VectorRound2Opt]") {
  auto AppendBytes = [](fextl::vector<uint8_t>& Out, std::initializer_list<uint8_t> Bytes) {
    Out.insert(Out.end(), Bytes.begin(), Bytes.end());
  };

  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // 1. Duplicate vzeroupper; vzeroupper emits only 1 bulk clear block (8 stp q clears, not 16).
      {
        fextl::vector<uint8_t> Code;
        AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper
        AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper (elided)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          size_t CtxPairClears = 0;
          for (const auto& Line : Env.Capture.Lines) {
            if (Line.find("stp q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
              ++CtxPairClears;
            }
          }
          CHECK(CtxPairClears == 8);
        }
#endif
        if (Env.CanExecute) {
          Env.ResetRunState();
          for (uint32_t r = 0; r < 16; ++r) {
            Env.SetYmm(r, {0x1111ULL + r, 0x2222ULL + r, 0xDEAD'BEEFULL + r, 0xCAFE'BABEULL + r});
          }
          Env.Execute();
          for (uint32_t r = 0; r < 16; ++r) {
            const auto Got = Env.GetYmm(r);
            CHECK(Got[0] == 0x1111ULL + r);
            CHECK(Got[1] == 0x2222ULL + r);
            CHECK(Got[2] == 0ULL);
            CHECK(Got[3] == 0ULL);
          }
        }
      }

      // 2. Post-vzeroupper 128-bit VEX op skips redundant avx_high store and feeds 256-bit zero-high ALU without high load.
      {
        fextl::vector<uint8_t> Code;
        AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper
        AppendVPAddD(Code, false, 0, 1, 2);    // vpaddd xmm0, xmm1, xmm2 (clean-zero upper half)
        AppendVPAddD(Code, true, 3, 0, 4);     // vpaddd ymm3, ymm0, ymm4 (both highs known zero!)
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          size_t HighLoads = 0;
          for (const auto& Line : Env.Capture.Lines) {
            if (Line.find("ldr q") != std::string_view::npos && Line.find("[x28, #") != std::string_view::npos) {
              ++HighLoads;
            }
          }
          CHECK(HighLoads == 0);
        }
#endif
        if (Env.CanExecute) {
          const YmmVal V1 = MakeDwords({1, 2, 3, 4, 0xDEAD, 0xBEEF, 0xCAFE, 0xBABE});
          const YmmVal V2 = MakeDwords({10, 20, 30, 40, 0x1234, 0x5678, 0x9ABC, 0xDEF0});
          const YmmVal V4 = MakeDwords({100, 200, 300, 400, 0x5555, 0x6666, 0x7777, 0x8888});
          Env.ResetRunState();
          Env.SetYmm(1, V1);
          Env.SetYmm(2, V2);
          Env.SetYmm(4, V4);
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({11, 22, 33, 44, 0, 0, 0, 0}));
          CHECK(Env.GetYmm(3) == MakeDwords({111, 222, 333, 444, 0, 0, 0, 0}));
        }
      }

      // 3. Negative guards: non-zero upper-half write after vzeroupper MUST be cleared by a subsequent 128-bit VEX op or vzeroupper.
      {
        // 3a: vzeroupper -> vinserti128 ymm0 (dirty high!) -> vpaddd xmm0 -> ymm0.high MUST be 0!
        fextl::vector<uint8_t> Code;
        AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper
        AppendVInsertI128(Code, 0, 1, 2, 1);   // ymm0.high = xmm2 (non-zero!)
        AppendVPAddD(Code, false, 0, 1, 2);    // vpaddd xmm0, xmm1, xmm2 -> MUST zero ymm0.high
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(1, MakeDwords({1, 2, 3, 4, 0xAAAA, 0xBBBB, 0xCCCC, 0xDDDD}));
          Env.SetYmm(2, MakeDwords({5, 6, 7, 8, 0x1111, 0x2222, 0x3333, 0x4444}));
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({6, 8, 10, 12, 0, 0, 0, 0}));
        }

        // 3b: vzeroupper -> vinserti128 ymm0 (dirty high!) -> vzeroupper -> MUST NOT skip second vzeroupper!
        Code.clear();
        AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper
        AppendVInsertI128(Code, 0, 1, 2, 1);   // ymm0.high = xmm2 (non-zero!)
        AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(1, MakeDwords({1, 2, 3, 4, 0xAAAA, 0xBBBB, 0xCCCC, 0xDDDD}));
          Env.SetYmm(2, MakeDwords({5, 6, 7, 8, 0x1111, 0x2222, 0x3333, 0x4444}));
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({1, 2, 3, 4, 0, 0, 0, 0}));
        }

        // 3c: vinserti128 ymm0 -> vpxor xmm0, xmm0, xmm0 (dirty zero) -> vzeroupper -> ymm0.high MUST be 0!
        Code.clear();
        AppendVInsertI128(Code, 0, 1, 2, 1);
        AppendVPXor(Code, false, 0, 0, 0);
        AppendBytes(Code, {0xC5, 0xF8, 0x77});
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(1, MakeDwords({1, 2, 3, 4, 0xAAAA, 0xBBBB, 0xCCCC, 0xDDDD}));
          Env.SetYmm(2, MakeDwords({5, 6, 7, 8, 0x1111, 0x2222, 0x3333, 0x4444}));
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({0, 0, 0, 0, 0, 0, 0, 0}));
          CHECK(Env.GetYmm(1)[2] == 0ULL);
          CHECK(Env.GetYmm(1)[3] == 0ULL);
        }
      }
    }
  }

#ifdef VIXL_DISASSEMBLER
  // Verify the Ampere PreferZVAForVZero path also elides duplicate vzeroupper (4 dc zva clears, not 8).
  {
    JITEnv ZvaEnv(kModes[1], true, /*PreferZVAForVZero=*/true);
    fextl::vector<uint8_t> Code;
    AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper
    AppendBytes(Code, {0xC5, 0xF8, 0x77}); // vzeroupper (elided)
    AppendRet(Code);
    ZvaEnv.CompileOnly(Code);
    CHECK(CountContaining(ZvaEnv.Capture.Lines, "dc zva") == 4);
  }
#endif
}

TEST_CASE("AVX128 Round-3 VPGATHER all-zero mask and single-half zero mask fault-free paths", "[AVX128VectorRound2Opt]") {
  auto AppendBytes = [](fextl::vector<uint8_t>& Out, std::initializer_list<uint8_t> Bytes) {
    Out.insert(Out.end(), Bytes.begin(), Bytes.end());
  };

  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // Populate DataBuf with distinct 32-bit values at indices 0..31.
      std::array<uint32_t, 32> Table {};
      for (uint32_t i = 0; i < 32; ++i) {
        Table[i] = 0xA000'0000U + i * 0x101U;
      }
      std::memcpy(Env.DataBuf, Table.data(), sizeof(Table));

      // 1. All-zero mask on vpgatherdd (256b), vpgatherqd (256b & 128b), vpgatherqq (256b) with NULL RDI = 0 -> ZERO loads, ZERO faults!
      const YmmVal OrigDst =
        MakeDwords({0x1111'0001U, 0x1111'0002U, 0x1111'0003U, 0x1111'0004U, 0x2222'0005U, 0x2222'0006U, 0x2222'0007U, 0x2222'0008U});
      const YmmVal BadIdx =
        MakeDwords({0x3000'0000U, 0x3000'0001U, 0x3000'0002U, 0x3000'0003U, 0x3000'0004U, 0x3000'0005U, 0x3000'0006U, 0x3000'0007U});

      struct ZeroGatherCase {
        const char* Name;
        std::initializer_list<uint8_t> Bytes;
        YmmVal ExpectedDest;
      };
      const std::array<ZeroGatherCase, 4> ZeroCases {{
        {"vpgatherdd_256", {0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8F}, OrigDst},
        {"vpgatherqd_256", {0xC4, 0xE2, 0x6D, 0x91, 0x04, 0x8F}, MakeDwords({0x1111'0001U, 0x1111'0002U, 0x1111'0003U, 0x1111'0004U, 0, 0, 0, 0})},
        {"vpgatherqd_128", {0xC4, 0xE2, 0x69, 0x91, 0x04, 0x8F}, MakeDwords({0x1111'0001U, 0x1111'0002U, 0, 0, 0, 0, 0, 0})},
        {"vpgatherqq_256", {0xC4, 0xE2, 0xED, 0x91, 0x04, 0xCF}, OrigDst},
      }};

      for (const auto& C : ZeroCases) {
        fextl::vector<uint8_t> Code;
        AppendVPXor(Code, false, 2, 2, 2); // ymm2 = 0 (all-zero mask)
        AppendBytes(Code, C.Bytes);
        AppendRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          // Zero scalar memory loads from [x0..] (guest RDI).
          CHECK(CountContaining(Env.Capture.Lines, "ldr w") == 0);
          CHECK(CountContaining(Env.Capture.Lines, "ldr s") == 0);
        }
#endif
        if (Env.CanExecute) {
          Env.ResetRunState(/*RDI=*/0);
          Env.SetYmm(0, OrigDst);
          Env.SetYmm(1, BadIdx);
          Env.SetYmm(
            2, MakeDwords({0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU}));
          Env.Execute();
          CHECK(Env.GetYmm(0) == C.ExpectedDest);
          CHECK(Env.GetYmm(2) == YmmVal {0, 0, 0, 0});
        }
      }

      // 2. Single-half zero mask on 256-bit vpgatherdd: low-only active (high half has unmapped indices -> MUST NOT fault!).
      {
        fextl::vector<uint8_t> Code;
        AppendVMovDQA(Code, false, 2, 3);                        // ymm2 = [xmm3, 0] (high mask known zero!)
        AppendBytes(Code, {0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8F}); // vpgatherdd ymm0, [rdi + ymm1*4], ymm2
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          const YmmVal Idx = MakeDwords({1, 5, 9, 13, 0x3000'0000U, 0x3000'0001U, 0x3000'0002U, 0x3000'0003U});
          const YmmVal Mask =
            MakeDwords({0x8000'0000U, 0x0000'0000U, 0xFFFF'FFFFU, 0x8000'0001U, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU});
          Env.ResetRunState(Env.DataAddr());
          Env.SetYmm(0, OrigDst);
          Env.SetYmm(1, Idx);
          Env.SetYmm(3, Mask);
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({Table[1], 0x1111'0002U, Table[9], Table[13], 0x2222'0005U, 0x2222'0006U, 0x2222'0007U, 0x2222'0008U}));
          CHECK(Env.GetYmm(2) == YmmVal {0, 0, 0, 0});
        }
      }

      // 3. Single-half zero mask on 256-bit vpgatherdd: high-only active (low half has unmapped indices -> MUST NOT fault!).
      {
        fextl::vector<uint8_t> Code;
        AppendVPXor(Code, false, 2, 2, 2);                       // ymm2 = 0
        AppendVInsertI128(Code, 2, 2, 3, 1);                     // ymm2 = [0, xmm3] (low mask known zero!)
        AppendBytes(Code, {0xC4, 0xE2, 0x6D, 0x90, 0x04, 0x8F}); // vpgatherdd ymm0, [rdi + ymm1*4], ymm2
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          const YmmVal Idx = MakeDwords({0x3000'0000U, 0x3000'0001U, 0x3000'0002U, 0x3000'0003U, 2, 6, 10, 14});
          const YmmVal Mask = MakeDwords({0xFFFF'FFFFU, 0x8000'0000U, 0x0000'0000U, 0x8000'0005U, 0, 0, 0, 0});
          Env.ResetRunState(Env.DataAddr());
          Env.SetYmm(0, OrigDst);
          Env.SetYmm(1, Idx);
          Env.SetYmm(3, Mask);
          Env.Execute();
          CHECK(Env.GetYmm(0) ==
                MakeDwords({0x1111'0001U, 0x1111'0002U, 0x1111'0003U, 0x1111'0004U, Table[2], Table[6], 0x2222'0007U, Table[14]}));
          CHECK(Env.GetYmm(2) == YmmVal {0, 0, 0, 0});
        }
      }

      // 4. Active 256-bit vpgatherqd: gathers 4 dwords into xmm0 and zeroes ymm0[255:128] without loading dead high halves.
      {
        fextl::vector<uint8_t> Code;
        AppendBytes(Code, {0xC4, 0xE2, 0x6D, 0x91, 0x04, 0x8F}); // vpgatherqd xmm0, [rdi + ymm1*4], xmm2
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          const YmmVal Idx64 {3ULL, 7ULL, 11ULL, 15ULL};
          const YmmVal Mask =
            MakeDwords({0x8000'0000U, 0x0000'0000U, 0xFFFF'FFFFU, 0x8000'0000U, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU, 0xFFFF'FFFFU});
          Env.ResetRunState(Env.DataAddr());
          Env.SetYmm(0, OrigDst);
          Env.SetYmm(1, Idx64);
          Env.SetYmm(2, Mask);
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeDwords({Table[3], 0x1111'0002U, Table[11], Table[15], 0, 0, 0, 0}));
          CHECK(Env.GetYmm(2) == YmmVal {0, 0, 0, 0});
        }
      }
    }
  }
}

TEST_CASE("AVX128 forwards VTESTPS carry and blends against zero", "[AVX128VectorRound2Opt]") {
  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);
      fextl::vector<uint8_t> Code;
      AppendVPXor(Code, false, 0, 0, 0);
      AppendVTestPS(Code, true, 0, 2);
      // SETC AL, MOVZX EAX, AL, ADD ECX, EAX. Only CF is read from VTESTPS.
      Code.insert(Code.end(), {0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0, 0x01, 0xC1});
      AppendVPTest(Code, false, 0, 3);
      // SETC AL, MOVZX EAX, AL, ADD EAX, ECX.
      Code.insert(Code.end(), {0x0F, 0x92, 0xC0, 0x0F, 0xB6, 0xC0, 0x01, 0xC8});
      AppendVEX3(Code, 3, 0, true, 0, 1, 0x02, ModRMReg(4, 2)); // vpblendd ymm4, ymm0, ymm2, 0xa5
      Code.push_back(0xA5);
      AppendRet(Code);
      Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
      if (!Mode.EnableSVE256) {
        CHECK(CountContaining(Env.Capture.Lines, "rmif ") == (Mode.EnableFlagM ? 1 : 0));
        CHECK(CountContaining(Env.Capture.Lines, "ccmp ") == (Mode.EnableFlagM ? 1 : 2));
        CHECK(CountContaining(Env.Capture.Lines, "and v") == 1);
        CHECK(CountContaining(Env.Capture.Lines, "bic v") == 1);
      }
#endif
      if (Env.CanExecute) {
        for (uint32_t Sign : {0U, 0x8000'0000U}) {
          for (uint64_t Bits : {0ULL, 1ULL}) {
            Env.ResetRunState();
            Env.SetYmm(2, MakeDwords({1, 2, 3, 4, 5, 6, 7, 8 | Sign}));
            Env.SetYmm(3, YmmVal {Bits, 0, ~0ULL, ~0ULL});
            Env.Execute();
            CHECK(Env.GetRAX() == static_cast<uint64_t>((Sign == 0) + (Bits == 0)));
            CHECK(Env.GetYmm(4) == MakeDwords({1, 0, 3, 0, 0, 6, 0, 8 | Sign}));
          }
        }
      }
    }
  }
}

TEST_CASE("AVX128 Round-3 MOVMSKB, VTESTP/VPTEST, VPERMQ, VPALIGNR, extend, multiply and identical halves", "[AVX128VectorRound2Opt]") {
  auto AppendBytes = [](fextl::vector<uint8_t>& Out, std::initializer_list<uint8_t> Bytes) {
    Out.insert(Out.end(), Bytes.begin(), Bytes.end());
  };

  for (const auto& Mode : kModes) {
    DYNAMIC_SECTION(Mode.Name) {
      JITEnv Env(Mode, true);

      // 1. VPMOVMSKB with one constant half. Reduce both halves in place before the GPR transfer.
      for (bool ConstantLow : {false, true}) {
        for (bool AllOnes : {false, true}) {
          CAPTURE(ConstantLow, AllOnes);
          fextl::vector<uint8_t> Code;
          if (AllOnes) {
            AppendVPCmpEqB(Code, !ConstantLow, 1, 1, 1);
          } else {
            AppendVPXor(Code, !ConstantLow, 1, 1, 1);
          }
          AppendVInsertI128(Code, 1, 1, 2, ConstantLow ? 1 : 0);
          AppendVPMovMskB(Code, true, 0, 1); // vpmovmskb eax, ymm1
          AppendRet(Code);
          Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
          if (!Mode.EnableSVE256) {
            CHECK(CountContaining(Env.Capture.Lines, "and v") == 1);
            CHECK(CountContaining(Env.Capture.Lines, "lsl w") == 0);
            size_t NonDirtyMaskOrrW = 0;
            for (size_t i = 0; i < Env.Capture.Lines.size(); ++i) {
              if (Env.Capture.Lines[i].find("orr w") != std::string_view::npos) {
                const bool IsAvxHighDirtyMark =
                  i + 1 < Env.Capture.Lines.size() && Env.Capture.Lines[i + 1].find("strh w") != std::string_view::npos &&
                  Env.Capture.Lines[i + 1].find("[x28, #") != std::string_view::npos;
                if (!IsAvxHighDirtyMark) {
                  ++NonDirtyMaskOrrW;
                }
              }
            }
            CHECK(NonDirtyMaskOrrW == 0);
          }
#endif
          if (Env.CanExecute) {
            std::array<uint8_t, 32> Bytes {};
            uint32_t DynamicMask = 0;
            for (uint32_t i = 0; i < 16; ++i) {
              const bool Set = ((i * 5 + (AllOnes ? 1 : 0)) % 3) == 0;
              Bytes[i] = Set ? static_cast<uint8_t>(0x80U | i) : static_cast<uint8_t>(i);
              if (Set) {
                DynamicMask |= 1U << i;
              }
            }
            Env.ResetRunState();
            Env.SetYmm(2, MakeBytes(Bytes));
            Env.Execute();
            const uint32_t FixedMask = AllOnes ? 0xFFFFU : 0U;
            const uint32_t Expected = ConstantLow ? (DynamicMask << 16) | FixedMask : (FixedMask << 16) | DynamicMask;
            CHECK(Env.GetRAX() == Expected);
          }
        }
      }

      // 2. Zero-MSR VTESTPS / VTESTPD / VPTEST with known-zero Src1 (both FlagM and Baseline).
      {
        fextl::vector<uint8_t> Code;
        AppendVPXor(Code, false, 0, 0, 0); // ymm0 = 0
        AppendVTestPS(Code, true, 0, 1);   // vtestps ymm0, ymm1 -> ZF=1, CF=all-sign-zero(ymm1)
        AppendSaveFlagsRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "msr nzcv") == 0);
        }
#endif
        if (Env.CanExecute) {
          const std::array<std::pair<YmmVal, bool>, 4> Cases {{
            {MakeDwords({0, 0, 0, 0, 0, 0, 0, 0}), true},
            {MakeDwords({0x7FFF'FFFFU, 0x3F80'0000U, 0, 1, 0x7FFF'FFFFU, 2, 3, 4}), true},
            {MakeDwords({0x8000'0000U, 0, 0, 0, 0, 0, 0, 0}), false},
            {MakeDwords({0, 0, 0, 0, 0, 0, 0, 0xBF80'0000U}), false},
          }};
          for (const auto& [V1, ExpCF] : Cases) {
            Env.ResetRunState();
            Env.SetYmm(1, V1);
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(/*ZF=*/true, ExpCF));
          }
        }
      }
      {
        // 128-bit VPTEST with known-zero Src1 skips dead loads and sets ZF=1, CF=(xmm1==0) with zero msr nzcv.
        fextl::vector<uint8_t> Code;
        AppendVPXor(Code, false, 0, 0, 0);
        AppendVPTest(Code, false, 0, 1);
        AppendSaveFlagsRet(Code);
        Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
        if (!Mode.EnableSVE256) {
          CHECK(CountContaining(Env.Capture.Lines, "msr nzcv") == 0);
        }
#endif
        if (Env.CanExecute) {
          const std::array<std::pair<YmmVal, bool>, 3> Cases {{
            {YmmVal {0, 0, 0xDEAD'BEEFULL, 0xCAFE'BABEULL}, true}, // upper half ignored in 128-bit!
            {YmmVal {1, 0, 0, 0}, false},
            {YmmVal {0, 0x8000'0000'0000'0000ULL, 0, 0}, false},
          }};
          for (const auto& [V1, ExpCF] : Cases) {
            Env.ResetRunState();
            Env.SetYmm(1, V1);
            Env.Execute();
            CHECK((Env.GetRAX() & RFLAG_TEST_MASK) == ExpectedTestFlags(/*ZF=*/true, ExpCF));
          }
        }
      }

      // 3. VPERMQ on zero-upper-half source (0xA8, 0xA9, 0xA2, 0xA6, 0xAA) and broadcast identical-halves source (0xE1).
      {
        const YmmVal Src {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0xDEAD'BEEF'CAFE'BABEULL, 0x9999'AAAA'BBBB'CCCCULL};
        struct VPermQCase {
          uint8_t Imm;
          YmmVal Exp;
        };
        const std::array<VPermQCase, 5> ZeroHighCases {{
          {0xA8, {Src[0], 0, 0, 0}},
          {0xA9, {Src[1], 0, 0, 0}},
          {0xA2, {0, Src[0], 0, 0}},
          {0xA6, {0, Src[1], 0, 0}},
          {0xAA, {0, 0, 0, 0}},
        }};
        for (const auto& C : ZeroHighCases) {
          fextl::vector<uint8_t> Code;
          AppendVMovDQA(Code, false, 1, 3);                         // ymm1 = [xmm3, 0]
          AppendBytes(Code, {0xC4, 0xE3, 0xFD, 0x00, 0xC1, C.Imm}); // vpermq ymm0, ymm1, Imm
          AppendRet(Code);
          Env.CompileOnly(Code);
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(3, Src);
            Env.Execute();
            CHECK(Env.GetYmm(0) == C.Exp);
          }
        }

        // Identical halves vpermq 0xE1 ([1, 0, 2, 3] -> [Src[1], Src[0], Src[0], Src[1]]).
        fextl::vector<uint8_t> Code;
        AppendVInsertI128(Code, 1, 3, 3, 1); // ymm1 = [xmm3, xmm3]
        AppendBytes(Code, {0xC4, 0xE3, 0xFD, 0x00, 0xC1, 0xE1});
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.SetYmm(3, Src);
          Env.Execute();
          CHECK(Env.GetYmm(0) == YmmVal {Src[1], Src[0], Src[0], Src[1]});
        }
      }

      // 4. VPALIGNR with known-zero Src1 (Index=8, 12 scalar DUP) and identical halves.
      for (uint8_t Shift : {uint8_t {8}, uint8_t {12}}) {
        fextl::vector<uint8_t> Code;
        AppendVPXor(Code, false, 1, 1, 1);                        // ymm1 = 0
        AppendVInsertI128(Code, 2, 3, 3, 1);                      // ymm2 = [xmm3, xmm3]
        AppendBytes(Code, {0xC4, 0xE3, 0x75, 0x0F, 0xC2, Shift}); // vpalignr ymm0, ymm1, ymm2, Shift
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          std::array<uint8_t, 32> InBytes {};
          for (uint32_t i = 0; i < 16; ++i) {
            InBytes[i] = static_cast<uint8_t>(0x30U + i);
          }
          std::array<uint8_t, 32> ExpBytes {};
          for (uint32_t i = 0; i < 16 - Shift; ++i) {
            ExpBytes[i] = InBytes[i + Shift];
            ExpBytes[16 + i] = InBytes[i + Shift];
          }
          Env.ResetRunState();
          Env.SetYmm(3, MakeBytes(InBytes));
          Env.Execute();
          CHECK(Env.GetYmm(0) == MakeBytes(ExpBytes));
        }
      }

      // 5. ExtendVectorElements: VPMOVSXWD all-ones -> all-ones; NEGATIVE GUARD: VPMOVZXWD all-ones -> 0x0000FFFF lanes!
      {
        fextl::vector<uint8_t> Code;
        AppendVPCmpEqD(Code, false, 1, 1, 1);              // xmm1 = all-ones
        AppendBytes(Code, {0xC4, 0xE2, 0x7D, 0x23, 0xC1}); // vpmovsxwd ymm0, xmm1
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.Execute();
          CHECK(Env.GetYmm(0) == YmmVal {~0ULL, ~0ULL, ~0ULL, ~0ULL});
        }

        Code.clear();
        AppendVPCmpEqD(Code, false, 1, 1, 1);              // xmm1 = all-ones
        AppendBytes(Code, {0xC4, 0xE2, 0x7D, 0x33, 0xC1}); // vpmovzxwd ymm0, xmm1
        AppendRet(Code);
        Env.CompileOnly(Code);
        if (Env.CanExecute) {
          Env.ResetRunState();
          Env.Execute();
          CHECK(Env.GetYmm(0) ==
                MakeDwords({0x0000'FFFFU, 0x0000'FFFFU, 0x0000'FFFFU, 0x0000'FFFFU, 0x0000'FFFFU, 0x0000'FFFFU, 0x0000'FFFFU, 0x0000'FFFFU}));
        }
      }

      // 6. VPMULHW / VPMULHRSW / VPMADDWD / VPMADDUBSW / VPDPBUSD per-half known-zero short-circuits.
      {
        const YmmVal A =
          MakeDwords({0x0003'0002U, 0xFFFE'0004U, 0x4000'4000U, 0x8000'8000U, 0x1234'5678U, 0x9ABC'DEF0U, 0x5555'AAAAU, 0x7FFF'8001U});
        const YmmVal B =
          MakeDwords({0x0005'0006U, 0x0007'FFFCU, 0x4000'4000U, 0x8000'8000U, 0x1111'2222U, 0x3333'4444U, 0x5555'6666U, 0x7777'8888U});

        // vpmaddwd with ymm1.high == 0 -> ymm0.high MUST be 0, ymm0.low matches exact i16*i16 pairwise sums.
        {
          fextl::vector<uint8_t> Code;
          AppendVMovDQA(Code, false, 1, 3);            // ymm1 = [xmm3, 0]
          AppendBytes(Code, {0xC5, 0xF5, 0xF5, 0xC2}); // vpmaddwd ymm0, ymm1, ymm2
          AppendRet(Code);
          Env.CompileOnly(Code);
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(3, A);
            Env.SetYmm(2, B);
            Env.Execute();
            std::array<uint32_t, 8> Exp {};
            for (size_t i = 0; i < 4; ++i) {
              const auto AD = ToDwords(A)[i];
              const auto BD = ToDwords(B)[i];
              const int32_t A0 = static_cast<int16_t>(AD & 0xFFFFU);
              const int32_t A1 = static_cast<int16_t>(AD >> 16);
              const int32_t B0 = static_cast<int16_t>(BD & 0xFFFFU);
              const int32_t B1 = static_cast<int16_t>(BD >> 16);
              Exp[i] = static_cast<uint32_t>(A0 * B0 + A1 * B1);
            }
            CHECK(Env.GetYmm(0) == MakeDwords(Exp));
          }
        }

        // vpmulhrsw with ymm1.high == 0 -> ymm0.high == 0, ymm0.low exact rounding high multiply.
        {
          fextl::vector<uint8_t> Code;
          AppendVMovDQA(Code, false, 1, 3);
          AppendBytes(Code, {0xC4, 0xE2, 0x75, 0x0B, 0xC2}); // vpmulhrsw ymm0, ymm1, ymm2
          AppendRet(Code);
          Env.CompileOnly(Code);
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(3, A);
            Env.SetYmm(2, B);
            Env.Execute();
            std::array<uint16_t, 16> A16 {}, B16 {}, Exp16 {};
            std::memcpy(A16.data(), A.data(), sizeof(A16));
            std::memcpy(B16.data(), B.data(), sizeof(B16));
            for (size_t i = 0; i < 8; ++i) {
              const int32_t Prod = static_cast<int32_t>(static_cast<int16_t>(A16[i])) * static_cast<int32_t>(static_cast<int16_t>(B16[i]));
              Exp16[i] = static_cast<uint16_t>(((Prod >> 14) + 1) >> 1);
            }
            YmmVal Exp {};
            std::memcpy(Exp.data(), Exp16.data(), sizeof(Exp));
            CHECK(Env.GetYmm(0) == Exp);
          }
        }

        // vpdpbusds with ymm1.high == 0 -> high half preserves Acc (ymm0.high), low half accumulates saturating dot product!
        {
          fextl::vector<uint8_t> Code;
          AppendVMovDQA(Code, false, 1, 3); // ymm1 = [xmm3, 0]
          AppendVPDPBUSD(Code, true, true, 0, 1, 2);
          AppendRet(Code);
          Env.CompileOnly(Code);
          if (Env.CanExecute) {
            const YmmVal Acc = MakeDwords({10, 20, 30, 40, 0xDEAD'0001U, 0xDEAD'0002U, 0xDEAD'0003U, 0xDEAD'0004U});
            const YmmVal AZeroHi {A[0], A[1], 0ULL, 0ULL};
            Env.ResetRunState();
            Env.SetYmm(0, Acc);
            Env.SetYmm(3, A);
            Env.SetYmm(2, B);
            Env.Execute();
            CHECK(Env.GetYmm(0) == RefVPDPBUSDS(Acc, AZeroHi, B));
          }
        }
      }

      // 7. Identical-halves unary/shift/shuffle (vpabsd, vpsrad, vpsrldq, vpshufhw, vpermilps) + vmovss reg-reg-reg.
      {
        const YmmVal In = MakeDwords({0x8000'0000U, 0xFFFF'FF80U, 0x1234'5678U, 0x8000'0001U, 0xDEAD, 0xBEEF, 0xCAFE, 0xBABE});

        // vpabsd on [xmm3, xmm3]: only 1 abs vector op on AdvSIMD!
        {
          fextl::vector<uint8_t> Code;
          AppendVInsertI128(Code, 1, 3, 3, 1);
          AppendBytes(Code, {0xC4, 0xE2, 0x7D, 0x1E, 0xC1}); // vpabsd ymm0, ymm1
          AppendRet(Code);
          Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
          if (!Mode.EnableSVE256) {
            CHECK(CountContaining(Env.Capture.Lines, "abs v") == 1);
          }
#endif
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(3, In);
            Env.Execute();
            CHECK(Env.GetYmm(0) ==
                  MakeDwords({0x8000'0000U, 0x0000'0080U, 0x1234'5678U, 0x7FFF'FFFFU, 0x8000'0000U, 0x0000'0080U, 0x1234'5678U, 0x7FFF'FFFFU}));
          }
        }

        // vpsrad ymm0, ymm1, 7 on [xmm3, xmm3]: only 1 sshr vector op on AdvSIMD!
        {
          fextl::vector<uint8_t> Code;
          AppendVInsertI128(Code, 1, 3, 3, 1);
          AppendBytes(Code, {0xC5, 0xFD, 0x72, 0xE1, 0x07}); // vpsrad ymm0, ymm1, 7
          AppendRet(Code);
          Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
          if (!Mode.EnableSVE256) {
            CHECK(CountContaining(Env.Capture.Lines, "sshr v") == 1);
          }
#endif
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(3, In);
            Env.Execute();
            const auto D = ToDwords(In);
            std::array<uint32_t, 8> Exp {};
            for (size_t i = 0; i < 4; ++i) {
              const uint32_t Shifted = static_cast<uint32_t>(static_cast<int32_t>(D[i]) >> 7);
              Exp[i] = Shifted;
              Exp[i + 4] = Shifted;
            }
            CHECK(Env.GetYmm(0) == MakeDwords(Exp));
          }
        }

        // vmovss xmm0, xmm1, xmm1 (Src0 == Src1 reg-reg-reg): no element insert (`ins`), zeroes upper 128 bits.
        {
          fextl::vector<uint8_t> Code;
          AppendBytes(Code, {0xC5, 0xF2, 0x10, 0xC1}); // vmovss xmm0, xmm1, xmm1
          AppendRet(Code);
          Env.CompileOnly(Code);
#ifdef VIXL_DISASSEMBLER
          if (!Mode.EnableSVE256) {
            CHECK(CountContaining(Env.Capture.Lines, "ins ") == 0);
          }
#endif
          if (Env.CanExecute) {
            Env.ResetRunState();
            Env.SetYmm(1, In);
            Env.Execute();
            CHECK(Env.GetYmm(0) == YmmVal {In[0], In[1], 0ULL, 0ULL});
          }
        }
      }
    }
  }
}

#endif
