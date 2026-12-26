// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Disassembly.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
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

using YmmVal = std::array<uint64_t, 4>;

constexpr uint32_t kFlagCF = 1U << FEXCore::X86State::RFLAG_CF_RAW_LOC;
constexpr uint32_t kFlagPF = 1U << FEXCore::X86State::RFLAG_PF_RAW_LOC;
constexpr uint32_t kFlagAF = 1U << FEXCore::X86State::RFLAG_AF_RAW_LOC;
constexpr uint32_t kFlagZF = 1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC;
constexpr uint32_t kFlagSF = 1U << FEXCore::X86State::RFLAG_SF_RAW_LOC;
constexpr uint32_t kFlagOF = 1U << FEXCore::X86State::RFLAG_OF_RAW_LOC;
constexpr uint32_t kFlagMask = kFlagCF | kFlagPF | kFlagAF | kFlagZF | kFlagSF | kFlagOF;
constexpr uint32_t kFlagReserved = 1U << FEXCore::X86State::RFLAG_RESERVED_LOC;

constexpr YmmVal kPoisonYmm = {
  0xDEAD'BEEF'CAFE'BABEULL,
  0x0123'4567'89AB'CDEFULL,
  0x1122'3344'5566'7788ULL,
  0x99AA'BBCC'DDEE'FF00ULL,
};

FEXCore::HostFeatures ProbeHostFeatures() {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const auto Features = FEX::FetchHostFeatures(true);
  FEXCore::Config::Shutdown();
  return Features;
}

uint32_t GetU32(const YmmVal& V, size_t Lane) {
  const uint64_t Q = V[Lane / 2];
  return static_cast<uint32_t>((Lane & 1) ? (Q >> 32) : Q);
}

void SetU32(YmmVal& V, size_t Lane, uint32_t Val) {
  uint64_t& Q = V[Lane / 2];
  if (Lane & 1) {
    Q = (Q & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(Val) << 32);
  } else {
    Q = (Q & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(Val);
  }
}

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

// x86-64 encoders for VEX map2/map3 and SSE4.1 PTEST (regs 0..7, or [rdi] memory).
fextl::vector<uint8_t> EncodeVexMap2RR(bool L, uint8_t Vvvv, uint8_t Opcode, uint8_t Reg, uint8_t Rm) {
  const uint8_t B2 = static_cast<uint8_t>((((~Vvvv) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
  const uint8_t ModRM = static_cast<uint8_t>(0xC0 | ((Reg & 7) << 3) | (Rm & 7));
  return {0xC4, 0xE2, B2, Opcode, ModRM};
}

fextl::vector<uint8_t> EncodeVexMap2MemRdi(bool L, uint8_t Vvvv, uint8_t Opcode, uint8_t Reg) {
  const uint8_t B2 = static_cast<uint8_t>((((~Vvvv) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
  const uint8_t ModRM = static_cast<uint8_t>(((Reg & 7) << 3) | 7); // [rdi]
  return {0xC4, 0xE2, B2, Opcode, ModRM};
}

fextl::vector<uint8_t> EncodeVexMap3W1ImmRR(uint8_t Opcode, uint8_t Reg, uint8_t Rm, uint8_t Imm8) {
  // VEX.256.66.0F3A.W1 Opcode /r ib
  const uint8_t ModRM = static_cast<uint8_t>(0xC0 | ((Reg & 7) << 3) | (Rm & 7));
  return {0xC4, 0xE3, 0xFD, Opcode, ModRM, Imm8};
}

fextl::vector<uint8_t> EncodeVexMap3W1ImmMemRdi(uint8_t Opcode, uint8_t Reg, uint8_t Imm8) {
  const uint8_t ModRM = static_cast<uint8_t>(((Reg & 7) << 3) | 7);
  return {0xC4, 0xE3, 0xFD, Opcode, ModRM, Imm8};
}

fextl::vector<uint8_t> EncodeSsePTestRR(uint8_t Reg, uint8_t Rm) {
  const uint8_t ModRM = static_cast<uint8_t>(0xC0 | ((Reg & 7) << 3) | (Rm & 7));
  return {0x66, 0x0F, 0x38, 0x17, ModRM};
}

fextl::vector<uint8_t> EncodeSsePTestMemRdi(uint8_t Reg) {
  const uint8_t ModRM = static_cast<uint8_t>(((Reg & 7) << 3) | 7);
  return {0x66, 0x0F, 0x38, 0x17, ModRM};
}

// Reference x86 semantics.
YmmVal RefVPermilPD(bool Is256, const YmmVal& Src, const YmmVal& Ctrl) {
  YmmVal Out {};
  Out[0] = ((Ctrl[0] >> 1) & 1ULL) ? Src[1] : Src[0];
  Out[1] = ((Ctrl[1] >> 1) & 1ULL) ? Src[1] : Src[0];
  if (Is256) {
    Out[2] = ((Ctrl[2] >> 1) & 1ULL) ? Src[3] : Src[2];
    Out[3] = ((Ctrl[3] >> 1) & 1ULL) ? Src[3] : Src[2];
  }
  return Out;
}

YmmVal RefVPermilPS(bool Is256, const YmmVal& Src, const YmmVal& Ctrl) {
  YmmVal Out {};
  for (size_t i = 0; i < 4; ++i) {
    SetU32(Out, i, GetU32(Src, GetU32(Ctrl, i) & 3U));
  }
  if (Is256) {
    for (size_t i = 0; i < 4; ++i) {
      SetU32(Out, 4 + i, GetU32(Src, 4 + (GetU32(Ctrl, 4 + i) & 3U)));
    }
  }
  return Out;
}

YmmVal RefVPermD(const YmmVal& Idx, const YmmVal& Src) {
  YmmVal Out {};
  for (size_t i = 0; i < 8; ++i) {
    SetU32(Out, i, GetU32(Src, GetU32(Idx, i) & 7U));
  }
  return Out;
}

YmmVal RefVPermQ(const YmmVal& Src, uint8_t Imm8) {
  YmmVal Out {};
  for (size_t i = 0; i < 4; ++i) {
    Out[i] = Src[(Imm8 >> (i * 2)) & 3U];
  }
  return Out;
}

uint32_t RefVTestPS(bool Is256, const YmmVal& Dst, const YmmVal& Src) {
  const size_t Lanes = Is256 ? 8 : 4;
  bool AnyAnd = false;
  bool AnyAndNot = false;
  for (size_t i = 0; i < Lanes; ++i) {
    const uint32_t A = GetU32(Dst, i);
    const uint32_t B = GetU32(Src, i);
    if ((B & A) & 0x8000'0000U) {
      AnyAnd = true;
    }
    if ((B & ~A) & 0x8000'0000U) {
      AnyAndNot = true;
    }
  }
  uint32_t Flags = 0;
  if (!AnyAnd) {
    Flags |= kFlagZF;
  }
  if (!AnyAndNot) {
    Flags |= kFlagCF;
  }
  return Flags;
}

uint32_t RefVTestPD(bool Is256, const YmmVal& Dst, const YmmVal& Src) {
  const size_t Lanes = Is256 ? 4 : 2;
  bool AnyAnd = false;
  bool AnyAndNot = false;
  for (size_t i = 0; i < Lanes; ++i) {
    const uint64_t A = Dst[i];
    const uint64_t B = Src[i];
    if ((B & A) & 0x8000'0000'0000'0000ULL) {
      AnyAnd = true;
    }
    if ((B & ~A) & 0x8000'0000'0000'0000ULL) {
      AnyAndNot = true;
    }
  }
  uint32_t Flags = 0;
  if (!AnyAnd) {
    Flags |= kFlagZF;
  }
  if (!AnyAndNot) {
    Flags |= kFlagCF;
  }
  return Flags;
}

uint32_t RefPTest(bool Is256, const YmmVal& Dst, const YmmVal& Src) {
  const size_t Lanes = Is256 ? 4 : 2;
  uint64_t AndAcc = 0;
  uint64_t AndNotAcc = 0;
  for (size_t i = 0; i < Lanes; ++i) {
    AndAcc |= (Src[i] & Dst[i]);
    AndNotAcc |= (Src[i] & ~Dst[i]);
  }
  uint32_t Flags = 0;
  if (AndAcc == 0) {
    Flags |= kFlagZF;
  }
  if (AndNotAcc == 0) {
    Flags |= kFlagCF;
  }
  return Flags;
}

struct PermDisasmEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  DisasmCapture Capture;
  size_t HeaderSize {};
  static constexpr size_t CodeBufSize = 4096;

  PermDisasmEnv(bool EnableFlagM, bool EnableSVE256) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MAXINST, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, EnableSVE256 ? "256" : "0");

    FEXCore::HostFeatures HostFeatures {};
    HostFeatures.IsInstCountCI = true;
    HostFeatures.DCacheLineLog2 = 4;
    HostFeatures.SupportsCacheMaintenanceOps = true;
    HostFeatures.SupportsAtomics = true;
    HostFeatures.SupportsPreserveAllABI = true;
    HostFeatures.Supports3DNow = true;
    HostFeatures.SupportsFlagM = EnableFlagM;
    HostFeatures.SupportsFlagM2 = EnableFlagM;
    HostFeatures.ProcessFeatures.HostType = FEXCore::HostFeatures::HostTypeEnum::Linux;
    HostFeatures.ProcessFeatures.Is64BitMode = true;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = EnableSVE256;
    HostFeatures.ProcessFeatures.SupportsSVE256 = EnableSVE256;
    HostFeatures.SVEVectorLengthInBytes = EnableSVE256 ? 32 : 0;
    HostFeatures.CPUMIDRs.resize(1);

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

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);

    const auto NopLines = CompileRaw({0x90}); // nop baseline
    const auto UdfIdx = FindFirstContaining(NopLines, "udf #0x420f");
    REQUIRE(UdfIdx.has_value());
    HeaderSize = *UdfIdx;
  }

  ~PermDisasmEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  fextl::vector<fextl::string> CompileRaw(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf), 1);
    return Capture.Lines;
  }

  // Returns only the body instructions emitted for the single x86 instruction, matching InstCountCI.
  fextl::vector<fextl::string> CompileBody(const fextl::vector<uint8_t>& Bytes) {
    auto Lines = CompileRaw(Bytes);
    const auto UdfIdx = FindFirstContaining(Lines, "udf #0x420f");
    REQUIRE(UdfIdx.has_value());
    REQUIRE(*UdfIdx >= HeaderSize);
    return fextl::vector<fextl::string>(Lines.begin() + HeaderSize, Lines.begin() + *UdfIdx);
  }
};

size_t CountSimdToGprCrossings(const fextl::vector<fextl::string>& Body) {
  size_t Count = 0;
  for (const auto& Line : Body) {
    const std::string_view V {Line};
    const bool IsVecExtract =
      (V.starts_with("mov w") || V.starts_with("mov x") || V.starts_with("umov ")) && V.find(", v") != std::string_view::npos;
    const bool IsFmov = (V.starts_with("fmov w") || V.starts_with("fmov x"));
    if (IsVecExtract || IsFmov) {
      ++Count;
    }
  }
  return Count;
}

struct PermExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  bool UsesSVE256 {};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 4096;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  PermExecEnv(bool EnableFlagM, bool EnableSVE256)
    : UsesSVE256(EnableSVE256) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_FORCESVEWIDTH, EnableSVE256 ? "256" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsFlagM = EnableFlagM;
    HostFeatures.SupportsFlagM2 = EnableFlagM && HostFeatures.SupportsFlagM2;
    HostFeatures.ProcessFeatures.SupportsSVE128 = EnableSVE256;
    HostFeatures.ProcessFeatures.SupportsSVE256 = EnableSVE256;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    if (!EnableSVE256) {
      HostFeatures.SVEVectorLengthInBytes = 0;
    } else if (HostFeatures.SVEVectorLengthInBytes < 32) {
      HostFeatures.SVEVectorLengthInBytes = 32;
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(true);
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

    CodeMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    const auto SigCfg = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~PermExecEnv() {
    if (CodeMem && CodeMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataMem, DataSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  uint64_t EmitSlot(size_t SlotIdx, const fextl::vector<uint8_t>& Insn) {
    REQUIRE((SlotIdx + 1) * 16 <= CodeSize);
    REQUIRE(Insn.size() <= 15);
    uint8_t* Slot = CodeMem + SlotIdx * 16;
    std::memcpy(Slot, Insn.data(), Insn.size());
    Slot[Insn.size()] = 0xC3; // ret
    return reinterpret_cast<uint64_t>(Slot);
  }

  void SetYmm(uint8_t Reg, const YmmVal& Val) {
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
    }
  }

  YmmVal GetYmm(uint8_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UsesSVE256) {
      return {
        State.xmm.avx.data[Reg][0],
        State.xmm.avx.data[Reg][1],
        State.xmm.avx.data[Reg][2],
        State.xmm.avx.data[Reg][3],
      };
    }
    return {
      State.xmm.sse.data[Reg][0],
      State.xmm.sse.data[Reg][1],
      State.avx_high[Reg][0],
      State.avx_high[Reg][1],
    };
  }

  uint32_t RunSlot(uint64_t SlotRIP, uint32_t SeedFlags, uint64_t RdiVal = 0) {
    auto* Frame = Thread->CurrentFrame;
    auto* StackTop = reinterpret_cast<uint64_t*>(DataMem + 2048);
    *StackTop = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(StackTop);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RdiVal;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, (SeedFlags & kFlagMask) | kFlagReserved);
    Frame->State.rip = SlotRIP;
    CTX->ExecuteThread(Thread);
    return CTX->ReconstructCompactedEFLAGS(Thread, 0, nullptr, 0) & kFlagMask;
  }
};

void RunPermSuite(bool EnableFlagM, bool EnableSVE256) {
  PermExecEnv Env(EnableFlagM, EnableSVE256);
  size_t NextSlot = 0;
  // Use an unaligned memory address inside DataMem to also exercise unaligned loads.
  uint8_t* MemSrc = Env.DataMem + 3;
  const uint64_t MemAddr = reinterpret_cast<uint64_t>(MemSrc);

  // --- 1. VPERMILPD (128-bit & 256-bit, all lane combos, control noise, all aliasing forms + mem) ---
  {
    const YmmVal Src = {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0123ULL};
    constexpr std::array<uint64_t, 6> kZeroNoise = {
      0x0000'0000'0000'0000ULL, 0x0000'0000'0000'0001ULL, 0x0000'0000'0000'0004ULL,
      0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFDULL, 0xCAFE'BABE'DEAD'BEE5ULL,
    };
    constexpr std::array<uint64_t, 6> kOneNoise = {
      0x0000'0000'0000'0002ULL, 0x0000'0000'0000'0003ULL, 0x0000'0000'0000'0006ULL,
      0x8000'0000'0000'0002ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0x1234'5678'9ABC'DEF2ULL,
    };

    for (const bool Is256 : {false, true}) {
      const uint64_t SlotDistinct = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 1, 0x0D, 0, 2)); // dst=0, src=1, idx=2
      const uint64_t SlotDstSrc = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0D, 0, 2));   // dst=0, src=0, idx=2
      const uint64_t SlotDstIdx = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 1, 0x0D, 0, 0));   // dst=0, src=1, idx=0
      const uint64_t SlotSrcIdx = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 1, 0x0D, 0, 1));   // dst=0, src=1, idx=1
      const uint64_t SlotAllSame = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0D, 0, 0));  // dst=0, src=0, idx=0
      const uint64_t SlotMem = Env.EmitSlot(NextSlot++, EncodeVexMap2MemRdi(Is256, 1, 0x0D, 0));     // dst=0, src=1, idx=[rdi]

      const unsigned Combos = Is256 ? 16U : 4U;
      for (unsigned Mask = 0; Mask < Combos; ++Mask) {
        for (size_t n = 0; n < kZeroNoise.size(); ++n) {
          YmmVal Ctrl {};
          for (size_t lane = 0; lane < 4; ++lane) {
            Ctrl[lane] = ((Mask >> lane) & 1U) ? kOneNoise[(n + lane) % kOneNoise.size()] : kZeroNoise[(n + lane) % kZeroNoise.size()];
          }
          const YmmVal Expected = RefVPermilPD(Is256, Src, Ctrl);

          // Distinct
          Env.SetYmm(0, kPoisonYmm);
          Env.SetYmm(1, Src);
          Env.SetYmm(2, Ctrl);
          Env.RunSlot(SlotDistinct, 0);
          REQUIRE(Env.GetYmm(0) == Expected);

          // dst == src
          Env.SetYmm(0, Src);
          Env.SetYmm(2, Ctrl);
          Env.RunSlot(SlotDstSrc, 0);
          REQUIRE(Env.GetYmm(0) == Expected);

          // dst == idx
          Env.SetYmm(0, Ctrl);
          Env.SetYmm(1, Src);
          Env.RunSlot(SlotDstIdx, 0);
          REQUIRE(Env.GetYmm(0) == Expected);

          // mem idx
          std::memcpy(MemSrc, Ctrl.data(), Is256 ? 32 : 16);
          Env.SetYmm(0, kPoisonYmm);
          Env.SetYmm(1, Src);
          Env.RunSlot(SlotMem, 0, MemAddr);
          REQUIRE(Env.GetYmm(0) == Expected);

          // src == idx & dst == src == idx (Ctrl used as both source and selector)
          const YmmVal ExpectedSelf = RefVPermilPD(Is256, Ctrl, Ctrl);
          Env.SetYmm(0, kPoisonYmm);
          Env.SetYmm(1, Ctrl);
          Env.RunSlot(SlotSrcIdx, 0);
          REQUIRE(Env.GetYmm(0) == ExpectedSelf);

          Env.SetYmm(0, Ctrl);
          Env.RunSlot(SlotAllSame, 0);
          REQUIRE(Env.GetYmm(0) == ExpectedSelf);
        }
      }
    }
  }

  // --- 2. VPERMILPS (128-bit & 256-bit, control noise, all aliasing forms + mem) ---
  {
    YmmVal Src {};
    for (size_t i = 0; i < 8; ++i) {
      SetU32(Src, i, 0xA000'0000U | static_cast<uint32_t>((i + 1) * 0x0102'0304U));
    }

    uint64_t Rng = 0x1234'5678'9ABC'DEF0ULL;
    constexpr std::array<uint32_t, 5> kHighNoise = {0x0000'0000U, 0xFFFF'FFFCU, 0x8000'0000U, 0xDEAD'0004U, 0x55AA'FF08U};

    for (const bool Is256 : {false, true}) {
      const uint64_t SlotDistinct = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 1, 0x0C, 0, 2));
      const uint64_t SlotDstSrc = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0C, 0, 2));
      const uint64_t SlotDstIdx = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 1, 0x0C, 0, 0));
      const uint64_t SlotSrcIdx = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 1, 0x0C, 0, 1));
      const uint64_t SlotAllSame = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0C, 0, 0));
      const uint64_t SlotMem = Env.EmitSlot(NextSlot++, EncodeVexMap2MemRdi(Is256, 1, 0x0C, 0));

      for (size_t Iter = 0; Iter < 24; ++Iter) {
        YmmVal Ctrl {};
        for (size_t i = 0; i < 8; ++i) {
          uint32_t Sel {};
          if (Iter < 4) {
            Sel = static_cast<uint32_t>(Iter); // broadcast lane 0..3
          } else if (Iter < 8) {
            Sel = static_cast<uint32_t>((i + Iter) & 3U); // rotations
          } else if (Iter == 8) {
            Sel = static_cast<uint32_t>(3U - (i & 3U)); // reverse
          } else {
            Sel = static_cast<uint32_t>(SplitMix64(Rng) & 3U);
          }
          SetU32(Ctrl, i, Sel | kHighNoise[(Iter + i) % kHighNoise.size()]);
        }
        const YmmVal Expected = RefVPermilPS(Is256, Src, Ctrl);

        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Src);
        Env.SetYmm(2, Ctrl);
        Env.RunSlot(SlotDistinct, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        Env.SetYmm(0, Src);
        Env.SetYmm(2, Ctrl);
        Env.RunSlot(SlotDstSrc, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        Env.SetYmm(0, Ctrl);
        Env.SetYmm(1, Src);
        Env.RunSlot(SlotDstIdx, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        std::memcpy(MemSrc, Ctrl.data(), Is256 ? 32 : 16);
        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Src);
        Env.RunSlot(SlotMem, 0, MemAddr);
        REQUIRE(Env.GetYmm(0) == Expected);

        const YmmVal ExpectedSelf = RefVPermilPS(Is256, Ctrl, Ctrl);
        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Ctrl);
        Env.RunSlot(SlotSrcIdx, 0);
        REQUIRE(Env.GetYmm(0) == ExpectedSelf);

        Env.SetYmm(0, Ctrl);
        Env.RunSlot(SlotAllSame, 0);
        REQUIRE(Env.GetYmm(0) == ExpectedSelf);
      }
    }
  }

  // --- 3. VPERMD (0x36) & VPERMPS (0x16) (256-bit, all lanes 0..7, noise bits, all aliasing + mem) ---
  {
    YmmVal Src {};
    for (size_t i = 0; i < 8; ++i) {
      SetU32(Src, i, 0xB000'0000U | static_cast<uint32_t>((i + 1) * 0x0111'2233U));
    }

    uint64_t Rng = 0xFEED'FACE'C0DE'1234ULL;
    constexpr std::array<uint32_t, 5> kHighNoise = {0x0000'0000U, 0xFFFF'FFF8U, 0x8000'0008U, 0xBEEF'0010U, 0x7654'3218U};

    for (const uint8_t Opcode : {uint8_t {0x36}, uint8_t {0x16}}) {
      const uint64_t SlotDistinct = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(true, 1, Opcode, 0, 2)); // dst=0, idx=1, src=2
      const uint64_t SlotDstIdx = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(true, 0, Opcode, 0, 2));   // dst=0, idx=0, src=2
      const uint64_t SlotDstSrc = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(true, 1, Opcode, 0, 0));   // dst=0, idx=1, src=0
      const uint64_t SlotIdxSrc = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(true, 1, Opcode, 0, 1));   // dst=0, idx=1, src=1
      const uint64_t SlotAllSame = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(true, 0, Opcode, 0, 0));  // dst=0, idx=0, src=0
      const uint64_t SlotMem = Env.EmitSlot(NextSlot++, EncodeVexMap2MemRdi(true, 1, Opcode, 0));     // dst=0, idx=1, src=[rdi]

      for (size_t Iter = 0; Iter < 32; ++Iter) {
        YmmVal Idx {};
        for (size_t i = 0; i < 8; ++i) {
          uint32_t Sel {};
          if (Iter < 8) {
            Sel = static_cast<uint32_t>(Iter); // broadcast each lane 0..7
          } else if (Iter < 16) {
            Sel = static_cast<uint32_t>((i + Iter) & 7U); // all 8 rotations
          } else if (Iter == 16) {
            Sel = static_cast<uint32_t>(7U - i); // full reverse
          } else {
            Sel = static_cast<uint32_t>(SplitMix64(Rng) & 7U);
          }
          SetU32(Idx, i, Sel | kHighNoise[(Iter + i) % kHighNoise.size()]);
        }
        const YmmVal Expected = RefVPermD(Idx, Src);

        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Idx);
        Env.SetYmm(2, Src);
        Env.RunSlot(SlotDistinct, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        Env.SetYmm(0, Idx);
        Env.SetYmm(2, Src);
        Env.RunSlot(SlotDstIdx, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        Env.SetYmm(0, Src);
        Env.SetYmm(1, Idx);
        Env.RunSlot(SlotDstSrc, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        std::memcpy(MemSrc, Src.data(), 32);
        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Idx);
        Env.RunSlot(SlotMem, 0, MemAddr);
        REQUIRE(Env.GetYmm(0) == Expected);

        const YmmVal ExpectedSelf = RefVPermD(Idx, Idx);
        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Idx);
        Env.RunSlot(SlotIdxSrc, 0);
        REQUIRE(Env.GetYmm(0) == ExpectedSelf);

        Env.SetYmm(0, Idx);
        Env.RunSlot(SlotAllSame, 0);
        REQUIRE(Env.GetYmm(0) == ExpectedSelf);
      }
    }
  }

  // --- 4. VPERMQ (0x00) & VPERMPD (0x01): all 256 imm8 selectors across distinct, in-place, and mem ---
  {
    const YmmVal Src = {0x1020'3040'5060'7080ULL, 0x1121'3141'5161'7181ULL, 0x2232'4252'6272'8292ULL, 0x3343'5363'7383'93A3ULL};
    for (const uint8_t Opcode : {uint8_t {0x00}, uint8_t {0x01}}) {
      for (uint32_t Imm = 0; Imm < 256; ++Imm) {
        const uint8_t Imm8 = static_cast<uint8_t>(Imm);
        const YmmVal Expected = RefVPermQ(Src, Imm8);

        const uint64_t SlotDistinct = Env.EmitSlot(NextSlot++, EncodeVexMap3W1ImmRR(Opcode, 0, 1, Imm8));
        const uint64_t SlotInPlace = Env.EmitSlot(NextSlot++, EncodeVexMap3W1ImmRR(Opcode, 0, 0, Imm8));
        const uint64_t SlotMem = Env.EmitSlot(NextSlot++, EncodeVexMap3W1ImmMemRdi(Opcode, 0, Imm8));

        Env.SetYmm(0, kPoisonYmm);
        Env.SetYmm(1, Src);
        Env.RunSlot(SlotDistinct, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        Env.SetYmm(0, Src);
        Env.RunSlot(SlotInPlace, 0);
        REQUIRE(Env.GetYmm(0) == Expected);

        std::memcpy(MemSrc, Src.data(), 32);
        Env.SetYmm(0, kPoisonYmm);
        Env.RunSlot(SlotMem, 0, MemAddr);
        REQUIRE(Env.GetYmm(0) == Expected);
      }
    }
  }
}

void RunTestFlagsSuite(bool EnableFlagM, bool EnableSVE256) {
  PermExecEnv Env(EnableFlagM, EnableSVE256);
  size_t NextSlot = 0;
  uint8_t* MemSrc = Env.DataMem + 3;
  const uint64_t MemAddr = reinterpret_cast<uint64_t>(MemSrc);

  auto CheckFlags = [&](uint64_t SlotRR, uint64_t SlotMem, bool Is256, const YmmVal& Dst, const YmmVal& Src, uint32_t Expected) {
    for (const uint32_t Seed : {uint32_t {0}, kFlagMask}) {
      Env.SetYmm(0, Dst);
      Env.SetYmm(1, Src);
      const uint32_t GotRR = Env.RunSlot(SlotRR, Seed);
      REQUIRE(GotRR == Expected);
      REQUIRE(Env.GetYmm(0) == Dst);

      std::memcpy(MemSrc, Src.data(), Is256 ? 32 : 16);
      Env.SetYmm(0, Dst);
      const uint32_t GotMem = Env.RunSlot(SlotMem, Seed, MemAddr);
      REQUIRE(GotMem == Expected);
      REQUIRE(Env.GetYmm(0) == Dst);
    }
  };

  auto CheckSelfFlags = [&](uint64_t SlotSelf, const YmmVal& Val, uint32_t Expected) {
    for (const uint32_t Seed : {uint32_t {0}, kFlagMask}) {
      Env.SetYmm(0, Val);
      const uint32_t Got = Env.RunSlot(SlotSelf, Seed);
      REQUIRE(Got == Expected);
      REQUIRE(Env.GetYmm(0) == Val);
    }
  };

  // --- 1. VTESTPS (128-bit & 256-bit): sign-bit-only edge cases, low-16-bit bit 15 traps, every lane & pair ---
  for (const bool Is256 : {false, true}) {
    const uint64_t SlotRR = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0E, 0, 1));
    const uint64_t SlotSelf = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0E, 0, 0));
    const uint64_t SlotMem = Env.EmitSlot(NextSlot++, EncodeVexMap2MemRdi(Is256, 0, 0x0E, 0));
    const size_t Lanes = Is256 ? 8 : 4;

    auto FillU32 = [](uint32_t V) {
      YmmVal R {};
      for (size_t i = 0; i < 8; ++i) {
        SetU32(R, i, V);
      }
      return R;
    };

    const std::array<YmmVal, 7> BaseVecs = {
      FillU32(0x0000'0000U), FillU32(0x7FFF'FFFFU),
      FillU32(0x0000'8000U), // low halfword sign bit MUST be ignored!
      FillU32(0x7FFF'8000U), // low halfword sign bit + all non-sign bits MUST be ignored!
      FillU32(0x8000'0000U), // pure sign bit only
      FillU32(0x8000'8000U), FillU32(0xFFFF'FFFFU),
    };

    for (const auto& A : BaseVecs) {
      CheckSelfFlags(SlotSelf, A, RefVTestPS(Is256, A, A));
      for (const auto& B : BaseVecs) {
        CheckFlags(SlotRR, SlotMem, Is256, A, B, RefVTestPS(Is256, A, B));
      }
    }

    // Single-lane isolation across every float lane (including upper half lanes in 128-bit mode must be ignored!).
    for (size_t k = 0; k < 8; ++k) {
      for (const uint32_t DstElem : {0x0000'0000U, 0x7FFF'FFFFU, 0x0000'8000U, 0x8000'0000U, 0xFFFF'FFFFU}) {
        YmmVal SelfVec = FillU32(0x7FFF'8000U);
        SetU32(SelfVec, k, DstElem);
        CheckSelfFlags(SlotSelf, SelfVec, RefVTestPS(Is256, SelfVec, SelfVec));

        for (const uint32_t SrcElem : {0x0000'0000U, 0x7FFF'FFFFU, 0x0000'8000U, 0x8000'0000U, 0xFFFF'FFFFU}) {
          YmmVal Dst = FillU32(0x7FFF'8000U);
          YmmVal Src = FillU32(0x7FFF'8000U);
          SetU32(Dst, k, DstElem);
          SetU32(Src, k, SrcElem);
          CheckFlags(SlotRR, SlotMem, Is256, Dst, Src, RefVTestPS(Is256, Dst, Src));
        }
      }
    }

    // Cross-lane pairs: lane i clears ZF, lane j clears CF -> both ZF=0 and CF=0.
    for (size_t i = 0; i < Lanes; ++i) {
      for (size_t j = 0; j < Lanes; ++j) {
        if (i == j) {
          continue;
        }
        YmmVal Dst = FillU32(0x7FFF'FFFFU);
        YmmVal Src = FillU32(0x7FFF'FFFFU);
        SetU32(Dst, i, 0x8000'0000U);
        SetU32(Src, i, 0x8000'0000U);
        SetU32(Dst, j, 0x7FFF'FFFFU);
        SetU32(Src, j, 0x8000'0000U);
        CheckFlags(SlotRR, SlotMem, Is256, Dst, Src, 0);
      }
    }
  }

  // --- 2. VTESTPD (128-bit & 256-bit): sign-bit-only edge cases, low-32-bit bit 31 traps, every lane & pair ---
  for (const bool Is256 : {false, true}) {
    const uint64_t SlotRR = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0F, 0, 1));
    const uint64_t SlotSelf = Env.EmitSlot(NextSlot++, EncodeVexMap2RR(Is256, 0, 0x0F, 0, 0));
    const uint64_t SlotMem = Env.EmitSlot(NextSlot++, EncodeVexMap2MemRdi(Is256, 0, 0x0F, 0));
    const size_t Lanes = Is256 ? 4 : 2;

    auto FillU64 = [](uint64_t V) {
      return YmmVal {V, V, V, V};
    };

    const std::array<YmmVal, 7> BaseVecs = {
      FillU64(0x0000'0000'0000'0000ULL), FillU64(0x7FFF'FFFF'FFFF'FFFFULL),
      FillU64(0x0000'0000'8000'0000ULL), // low 32-bit sign bit MUST be ignored!
      FillU64(0x7FFF'FFFF'8000'0000ULL), // low 32-bit sign bit + non-sign bits MUST be ignored!
      FillU64(0x8000'0000'0000'0000ULL), // pure 64-bit sign bit
      FillU64(0x8000'0000'8000'0000ULL), FillU64(0xFFFF'FFFF'FFFF'FFFFULL),
    };

    for (const auto& A : BaseVecs) {
      CheckSelfFlags(SlotSelf, A, RefVTestPD(Is256, A, A));
      for (const auto& B : BaseVecs) {
        CheckFlags(SlotRR, SlotMem, Is256, A, B, RefVTestPD(Is256, A, B));
      }
    }

    // Single-lane isolation across all 4 qword lanes (including upper half in 128-bit mode must be ignored!).
    for (size_t k = 0; k < 4; ++k) {
      for (const uint64_t DstElem :
           {0x0000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x0000'0000'8000'0000ULL, 0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL}) {
        YmmVal SelfVec = FillU64(0x7FFF'FFFF'8000'0000ULL);
        SelfVec[k] = DstElem;
        CheckSelfFlags(SlotSelf, SelfVec, RefVTestPD(Is256, SelfVec, SelfVec));

        for (const uint64_t SrcElem : {0x0000'0000'0000'0000ULL, 0x7FFF'FFFF'FFFF'FFFFULL, 0x0000'0000'8000'0000ULL,
                                       0x8000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL}) {
          YmmVal Dst = FillU64(0x7FFF'FFFF'8000'0000ULL);
          YmmVal Src = FillU64(0x7FFF'FFFF'8000'0000ULL);
          Dst[k] = DstElem;
          Src[k] = SrcElem;
          CheckFlags(SlotRR, SlotMem, Is256, Dst, Src, RefVTestPD(Is256, Dst, Src));
        }
      }
    }

    // Cross-lane pairs -> ZF=0, CF=0.
    for (size_t i = 0; i < Lanes; ++i) {
      for (size_t j = 0; j < Lanes; ++j) {
        if (i == j) {
          continue;
        }
        YmmVal Dst = FillU64(0x7FFF'FFFF'FFFF'FFFFULL);
        YmmVal Src = FillU64(0x7FFF'FFFF'FFFF'FFFFULL);
        Dst[i] = 0x8000'0000'0000'0000ULL;
        Src[i] = 0x8000'0000'0000'0000ULL;
        Dst[j] = 0x7FFF'FFFF'FFFF'FFFFULL;
        Src[j] = 0x8000'0000'0000'0000ULL;
        CheckFlags(SlotRR, SlotMem, Is256, Dst, Src, 0);
      }
    }
  }

  // --- 3. PTEST (SSE4.1) & VPTEST (128-bit & 256-bit): single-bit isolation across every lane/boundary ---
  struct PTestForm {
    bool IsVEX;
    bool Is256;
  };
  for (const PTestForm Form : {PTestForm {false, false}, PTestForm {true, false}, PTestForm {true, true}}) {
    const uint64_t SlotRR = Env.EmitSlot(NextSlot++, Form.IsVEX ? EncodeVexMap2RR(Form.Is256, 0, 0x17, 0, 1) : EncodeSsePTestRR(0, 1));
    const uint64_t SlotSelf = Env.EmitSlot(NextSlot++, Form.IsVEX ? EncodeVexMap2RR(Form.Is256, 0, 0x17, 0, 0) : EncodeSsePTestRR(0, 0));
    const uint64_t SlotMem = Env.EmitSlot(NextSlot++, Form.IsVEX ? EncodeVexMap2MemRdi(Form.Is256, 0, 0x17, 0) : EncodeSsePTestMemRdi(0));

    // Zero vector self-test and normal test.
    const YmmVal Zero {};
    const YmmVal Ones = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
    const YmmVal HighOnly = {0ULL, 0ULL, ~0ULL, ~0ULL};
    CheckSelfFlags(SlotSelf, Zero, RefPTest(Form.Is256, Zero, Zero));
    CheckSelfFlags(SlotSelf, Ones, RefPTest(Form.Is256, Ones, Ones));
    CheckSelfFlags(SlotSelf, HighOnly, RefPTest(Form.Is256, HighOnly, HighOnly));
    CheckFlags(SlotRR, SlotMem, Form.Is256, Zero, Zero, RefPTest(Form.Is256, Zero, Zero));
    CheckFlags(SlotRR, SlotMem, Form.Is256, Ones, Ones, RefPTest(Form.Is256, Ones, Ones));
    CheckFlags(SlotRR, SlotMem, Form.Is256, Zero, Ones, RefPTest(Form.Is256, Zero, Ones));
    CheckFlags(SlotRR, SlotMem, Form.Is256, Ones, Zero, RefPTest(Form.Is256, Ones, Zero));
    CheckFlags(SlotRR, SlotMem, Form.Is256, HighOnly, HighOnly, RefPTest(Form.Is256, HighOnly, HighOnly));

    constexpr std::array<uint64_t, 8> kSingleBits = {
      1ULL << 0, 1ULL << 7, 1ULL << 15, 1ULL << 16, 1ULL << 31, 1ULL << 32, 1ULL << 48, 1ULL << 63,
    };

    for (size_t lane = 0; lane < 4; ++lane) {
      for (const uint64_t Bit : kSingleBits) {
        YmmVal Single {};
        Single[lane] = Bit;
        CheckSelfFlags(SlotSelf, Single, RefPTest(Form.Is256, Single, Single));
        CheckFlags(SlotRR, SlotMem, Form.Is256, Single, Single, RefPTest(Form.Is256, Single, Single));
        CheckFlags(SlotRR, SlotMem, Form.Is256, Zero, Single, RefPTest(Form.Is256, Zero, Single));
        CheckFlags(SlotRR, SlotMem, Form.Is256, Single, Zero, RefPTest(Form.Is256, Single, Zero));

        // Disjoint bits in same or opposite lanes -> ZF=1, CF=0.
        YmmVal Other {};
        Other[(lane + 1) % (Form.Is256 ? 4 : 2)] = Bit ^ (1ULL << 0) ? (1ULL << 0) : (1ULL << 63);
        CheckFlags(SlotRR, SlotMem, Form.Is256, Single, Other, RefPTest(Form.Is256, Single, Other));

        // Both matching and non-matching bits -> ZF=0, CF=0.
        YmmVal Both = Single;
        Both[(lane + 1) % (Form.Is256 ? 4 : 2)] |= (Bit == (1ULL << 63)) ? 1ULL : (1ULL << 63);
        CheckFlags(SlotRR, SlotMem, Form.Is256, Single, Both, RefPTest(Form.Is256, Single, Both));
      }
    }
  }
}
} // namespace

TEST_CASE("AVX128/SVE256 Permutes and VTestP/PTest disassembly & instruction counts") {
  RequireDisassembly();

  // --- AdvSIMD (128-bit host: FlagM on and off) ---
  for (const bool EnableFlagM : {true, false}) {
    PermDisasmEnv Env(EnableFlagM, /*EnableSVE256=*/false);

    // VPERMILPD 128-bit: pure 5-insn select + 1 upper-half zero = 6 insns across all aliasing forms, zero movk/tbl/GPR-dup.
    for (const auto& Enc : {
           EncodeVexMap2RR(false, 1, 0x0D, 0, 2),
           EncodeVexMap2RR(false, 0, 0x0D, 0, 2),
           EncodeVexMap2RR(false, 1, 0x0D, 0, 0),
           EncodeVexMap2RR(false, 0, 0x0D, 0, 0),
         }) {
      const auto Body = Env.CompileBody(Enc);
      CHECK(Body.size() <= 6);
      CHECK(CountContaining(Body, "movk ") == 0);
      CHECK(CountContaining(Body, "tbl ") == 0);
      CHECK(CountContaining(Body, "bsl ") + CountContaining(Body, "bit ") + CountContaining(Body, "bif ") == 1);
    }

    // VPERMILPD 256-bit: 2x 5-insn select + 2 high loads + 1 high store <= 13 insns, zero movk/tbl.
    for (const auto& Enc : {
           EncodeVexMap2RR(true, 1, 0x0D, 0, 2),
           EncodeVexMap2RR(true, 0, 0x0D, 0, 2),
           EncodeVexMap2RR(true, 1, 0x0D, 0, 0),
         }) {
      const auto Body = Env.CompileBody(Enc);
      CHECK(Body.size() <= 13);
      CHECK(CountContaining(Body, "movk ") == 0);
      CHECK(CountContaining(Body, "tbl ") == 0);
    }

    // VPERMILPS 256-bit: hoisted constants (1x movi #0x3, 1x movi #0x4, 1x named const ldr), <= 13 insns.
    {
      const auto Body = Env.CompileBody(EncodeVexMap2RR(true, 1, 0x0C, 0, 2));
      CHECK(Body.size() <= 13);
      CHECK(CountContaining(Body, "movi ") == 2);
      CHECK(CountContaining(Body, "tbl ") == 2);
    }

    // VPERMD / VPERMPS 256-bit: single {Src.Low, Src.High} staging + zero aliasing movs.
    // Adjacent high-half loads pair into ldp (<= 14 insns); non-adjacent (0, 2) takes two ldrs (<= 15 insns).
    for (const uint8_t Opcode : {uint8_t {0x36}, uint8_t {0x16}}) {
      for (const auto& Enc : {
             EncodeVexMap2RR(true, 1, Opcode, 0, 2),
             EncodeVexMap2RR(true, 0, Opcode, 0, 1),
             EncodeVexMap2RR(true, 1, Opcode, 0, 0),
             EncodeVexMap2RR(true, 0, Opcode, 0, 0),
           }) {
        const auto Body = Env.CompileBody(Enc);
        CHECK(Body.size() <= 14);
        CHECK(CountContaining(Body, "tbl ") == 2);
      }
      const auto NonAdjBody = Env.CompileBody(EncodeVexMap2RR(true, 0, Opcode, 0, 2));
      CHECK(NonAdjBody.size() <= 15);
      CHECK(CountContaining(NonAdjBody, "tbl ") == 2);
    }

    // VPERMQ / VPERMPD: 0b11'00 (distinct) and 0b01'10 (aliasing) avoid extra mov (<= 4 insns).
    CHECK(Env.CompileBody(EncodeVexMap3W1ImmRR(0x00, 0, 1, 0x0C)).size() <= 4);
    CHECK(Env.CompileBody(EncodeVexMap3W1ImmRR(0x00, 0, 0, 0x06)).size() <= 4);
    CHECK(Env.CompileBody(EncodeVexMap3W1ImmRR(0x01, 0, 1, 0x0C)).size() <= 4);

    // VTESTPS / VTESTPD: single SIMD->GPR crossing, uzp2 packing on 256-bit, self-test fast path.
    const auto VTestPS128 = Env.CompileBody(EncodeVexMap2RR(false, 0, 0x0E, 0, 1));
    const auto VTestPS128Self = Env.CompileBody(EncodeVexMap2RR(false, 0, 0x0E, 0, 0));
    const auto VTestPD128 = Env.CompileBody(EncodeVexMap2RR(false, 0, 0x0F, 0, 1));
    const auto VTestPD128Self = Env.CompileBody(EncodeVexMap2RR(false, 0, 0x0F, 0, 0));
    const auto VTestPS256 = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0E, 0, 1));
    const auto VTestPS256Self = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0E, 0, 0));
    const auto VTestPD256 = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0F, 0, 1));
    const auto VTestPD256Self = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0F, 0, 0));

    for (const auto* Body :
         {&VTestPS128, &VTestPS128Self, &VTestPD128, &VTestPD128Self, &VTestPS256, &VTestPS256Self, &VTestPD256, &VTestPD256Self}) {
      CHECK(CountSimdToGprCrossings(*Body) == 1);
    }
    CHECK(CountContaining(VTestPS256, "uzp2 ") == 2);
    CHECK(CountContaining(VTestPD256, "uzp2 ") == 2);
    CHECK(CountContaining(VTestPD256Self, "uzp2 ") == 1);

    CHECK(VTestPS128Self.size() <= 5);
    CHECK(VTestPD128Self.size() <= 6);
    CHECK(VTestPS256Self.size() <= 7);
    CHECK(VTestPD256Self.size() <= 7);

    if (EnableFlagM) {
      CHECK(VTestPS128.size() <= 9);
      CHECK(VTestPD128.size() <= 9);
      CHECK(VTestPS256.size() <= 13);
      CHECK(VTestPD256.size() <= 12);
    } else {
      CHECK(VTestPS128.size() <= 12);
      CHECK(VTestPD128.size() <= 12);
      CHECK(VTestPS256.size() <= 16);
      CHECK(VTestPD256.size() <= 15);
    }

    // PTEST / VPTEST: single SIMD->GPR crossing.
    const auto PTest128 = Env.CompileBody(EncodeSsePTestRR(0, 1));
    const auto PTest128Self = Env.CompileBody(EncodeSsePTestRR(0, 0));
    const auto VPTest256 = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x17, 0, 1));
    const auto VPTest256Self = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x17, 0, 0));
    for (const auto* Body : {&PTest128, &PTest128Self, &VPTest256, &VPTest256Self}) {
      CHECK(CountSimdToGprCrossings(*Body) == 1);
    }
    if (EnableFlagM) {
      CHECK(PTest128.size() <= 10);
      CHECK(PTest128Self.size() <= 5);
      CHECK(VPTest256.size() <= 16);
      CHECK(VPTest256Self.size() <= 7);
    }
  }

  // --- SVE256 path (Vector.cpp fast paths: FlagM on and off) ---
  for (const bool EnableFlagM : {true, false}) {
    PermDisasmEnv Env(EnableFlagM, /*EnableSVE256=*/true);

    // VPERMILPD 128-bit (5 insns) & 256-bit (6 insns via movprfx + bsl, down from 20), zero movk/tbl.
    const auto PermPD128 = Env.CompileBody(EncodeVexMap2RR(false, 1, 0x0D, 0, 2));
    const auto PermPD256 = Env.CompileBody(EncodeVexMap2RR(true, 1, 0x0D, 0, 2));
    const auto PermPD256Alias = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0D, 0, 2));
    CHECK(PermPD128.size() <= 5);
    CHECK(PermPD256.size() <= 6);
    CHECK(PermPD256Alias.size() <= 6);
    CHECK(CountContaining(PermPD256, "tbl ") == 0);
    CHECK(CountContaining(PermPD256, "movk ") == 0);

    // VPERMILPS 128-bit (6 insns via VMLA + named constant).
    CHECK(Env.CompileBody(EncodeVexMap2RR(false, 1, 0x0C, 0, 2)).size() <= 6);

    // VTESTPS / VTESTPD / VPTEST SVE256: single SIMD->GPR crossing and reduced instruction counts.
    const auto VTestPS256 = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0E, 0, 1));
    const auto VTestPS256Self = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0E, 0, 0));
    const auto VTestPD256 = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0F, 0, 1));
    const auto VTestPD256Self = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x0F, 0, 0));
    const auto VPTest256 = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x17, 0, 1));
    const auto VPTest256Self = Env.CompileBody(EncodeVexMap2RR(true, 0, 0x17, 0, 0));

    for (const auto* Body : {&VTestPS256, &VTestPS256Self, &VTestPD256, &VTestPD256Self, &VPTest256, &VPTest256Self}) {
      CHECK(CountSimdToGprCrossings(*Body) == 1);
    }

    CHECK(VTestPS256Self.size() <= 5);
    CHECK(VTestPD256Self.size() <= 5);
    CHECK(VPTest256Self.size() <= 5);

    if (EnableFlagM) {
      CHECK(VTestPS256.size() <= 10);
      CHECK(VTestPD256.size() <= 10);
      CHECK(VPTest256.size() <= 11);
    } else {
      CHECK(VTestPS256.size() <= 13);
      CHECK(VTestPD256.size() <= 13);
      CHECK(VPTest256.size() <= 14);
    }
  }
}

TEST_CASE("AVX128 Permutes exhaustive AdvSIMD execution correctness (no FlagM)") {
  RunPermSuite(/*EnableFlagM=*/false, /*EnableSVE256=*/false);
}

TEST_CASE("AVX128 VTestP/PTest exhaustive AdvSIMD execution correctness (no FlagM)") {
  RunTestFlagsSuite(/*EnableFlagM=*/false, /*EnableSVE256=*/false);
}

TEST_CASE("AVX128 Permutes & VTestP/PTest exhaustive AdvSIMD execution correctness (FlagM)") {
  const auto Base = ProbeHostFeatures();
  if (!Base.SupportsFlagM) {
    SKIP("Host lacks FlagM");
  }
  RunPermSuite(/*EnableFlagM=*/true, /*EnableSVE256=*/false);
  RunTestFlagsSuite(/*EnableFlagM=*/true, /*EnableSVE256=*/false);
}

TEST_CASE("SVE256 Permutes & VTestP/PTest exhaustive execution correctness") {
  const auto Base = ProbeHostFeatures();
  if (!Base.SupportsSVE256()) {
    SKIP("Host lacks SVE256");
  }
  RunPermSuite(/*EnableFlagM=*/false, /*EnableSVE256=*/true);
  RunTestFlagsSuite(/*EnableFlagM=*/false, /*EnableSVE256=*/true);
  if (Base.SupportsFlagM) {
    RunPermSuite(/*EnableFlagM=*/true, /*EnableSVE256=*/true);
    RunTestFlagsSuite(/*EnableFlagM=*/true, /*EnableSVE256=*/true);
  }
}
