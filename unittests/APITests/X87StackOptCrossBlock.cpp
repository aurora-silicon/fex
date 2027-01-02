// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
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
#include <initializer_list>
#include <optional>
#include <string>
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
  uint64_t ReadOnlyStart {};
  uint64_t ReadOnlyEnd {};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    const bool Hit = ReadOnlyStart < ReadOnlyEnd && Address >= ReadOnlyStart && Size <= (ReadOnlyEnd - Address);
    if (SameImageSection) {
      *SameImageSection = Hit;
    }
    return Hit;
  }
};

void* AllocLow32(size_t Size) {
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x0100'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr =
      ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
        return FixedPtr;
      }
      ::munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
      return Ptr;
    }
    ::munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct Ext80 {
  uint64_t Mantissa {};
  uint16_t SignExp {};
};

Ext80 DoubleBitsToExt80(uint64_t Bits) {
  const uint16_t Sign = static_cast<uint16_t>((Bits >> 63) & 1U);
  const uint64_t Exp11 = (Bits >> 52) & 0x7FFULL;
  const uint64_t Frac52 = Bits & ((1ULL << 52) - 1);

  if (Exp11 == 0 && Frac52 == 0) {
    return {0, static_cast<uint16_t>(Sign << 15)};
  }
  if (Exp11 == 0x7FFULL) {
    if (Frac52 == 0) {
      return {1ULL << 63, static_cast<uint16_t>((Sign << 15) | 0x7FFFU)};
    }
    return {(1ULL << 63) | (Frac52 << 11), static_cast<uint16_t>((Sign << 15) | 0x7FFFU)};
  }
  if (Exp11 == 0) {
    const int Shift = std::countl_zero(Frac52);
    const uint64_t Mant = Frac52 << Shift;
    const uint16_t Exp15 = static_cast<uint16_t>((16383 - 1022) - (Shift - 11));
    return {Mant, static_cast<uint16_t>((Sign << 15) | Exp15)};
  }
  const uint64_t Mant = (1ULL << 63) | (Frac52 << 11);
  const uint16_t Exp15 = static_cast<uint16_t>((Exp11 - 1023) + 16383);
  return {Mant, static_cast<uint16_t>((Sign << 15) | Exp15)};
}

double Ext80ToDouble(uint64_t Mantissa, uint16_t SignExp) {
  const bool Sign = (SignExp >> 15) != 0;
  const int Exp15 = static_cast<int>(SignExp & 0x7FFFU);
  if (Exp15 == 0 && Mantissa == 0) {
    return Sign ? -0.0 : 0.0;
  }
  if (Exp15 == 0x7FFF) {
    return (Mantissa & ((1ULL << 63) - 1)) ? std::numeric_limits<double>::quiet_NaN() :
                                             (Sign ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity());
  }
  const double Val = std::ldexp(static_cast<double>(Mantissa), (Exp15 - 16383) - 63);
  return Sign ? -Val : Val;
}

uint8_t RotL8(uint8_t V, uint8_t Shift) {
  Shift &= 7;
  return static_cast<uint8_t>((V << Shift) | (V >> ((8 - Shift) & 7)));
}

// Tiny x86/x86-64 code assembler helper so branch offsets cannot drift.
struct CodeBuilder {
  fextl::vector<uint8_t> Bytes;

  size_t Pos() const {
    return Bytes.size();
  }

  void Emit(std::initializer_list<uint8_t> Data) {
    Bytes.insert(Bytes.end(), Data.begin(), Data.end());
  }

  void EmitImm32(uint32_t V) {
    Bytes.push_back(static_cast<uint8_t>(V & 0xFF));
    Bytes.push_back(static_cast<uint8_t>((V >> 8) & 0xFF));
    Bytes.push_back(static_cast<uint8_t>((V >> 16) & 0xFF));
    Bytes.push_back(static_cast<uint8_t>((V >> 24) & 0xFF));
  }

  size_t EmitJcc8Placeholder(uint8_t Opcode) {
    Bytes.push_back(Opcode);
    const size_t PatchPos = Bytes.size();
    Bytes.push_back(0);
    return PatchPos;
  }

  void PatchRel8(size_t PatchPos, size_t TargetPos) {
    const intptr_t Rel = static_cast<intptr_t>(TargetPos) - static_cast<intptr_t>(PatchPos + 1);
    REQUIRE(Rel >= -128);
    REQUIRE(Rel <= 127);
    Bytes[PatchPos] = static_cast<uint8_t>(static_cast<int8_t>(Rel));
  }

  void EmitJcc8Back(uint8_t Opcode, size_t TargetPos) {
    const size_t PatchPos = EmitJcc8Placeholder(Opcode);
    PatchRel8(PatchPos, TargetPos);
  }
};

struct X87DisasmEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  bool Is64Bit {true};
  static constexpr size_t CodeBufSize = 8192;

  X87DisasmEnv(bool Is64BitMode, bool ReducedPrecision, bool EnableAVX = false)
    : Is64Bit(Is64BitMode) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsFlagM = true;
    HostFeatures.SupportsFlagM2 = true;
    HostFeatures.SupportsAPFLG = false;
    HostFeatures.ProcessFeatures.SupportsAVX = EnableAVX ? 1 : 0;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;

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
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    CodeBuf = Is64Bit ? FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
                        AllocLow32(CodeBufSize);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~X87DisasmEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
      } else {
        ::munmap(CodeBuf, CodeBufSize);
      }
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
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

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
struct X87MultiBlockExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  bool Is64Bit {true};
  bool ReducedPrecision {true};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 16 * 1024;

  X87MultiBlockExecEnv(bool Is64BitMode, bool ReducedPrecision_, bool EnableAVX = false)
    : Is64Bit(Is64BitMode)
    , ReducedPrecision(ReducedPrecision_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, ReducedPrecision ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.ProcessFeatures.SupportsAVX = EnableAVX ? 1 : 0;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    Features.SVEVectorLengthInBytes = 0;
#ifdef VIXL_SIMULATOR
    Features.SupportsFlagM = true;
    Features.SupportsFlagM2 = true;
    Features.SupportsAPFLG = false;
#endif

    CodeMem = static_cast<uint8_t*>(
      Is64Bit ? FEXCore::Allocator::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : AllocLow32(CodeSize));
    DataMem = static_cast<uint8_t*>(
      Is64Bit ? FEXCore::Allocator::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : AllocLow32(DataSize));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = GDT;
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~X87MultiBlockExecEnv() {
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
    if (CodeMem && CodeMem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(CodeMem, CodeSize);
      } else {
        ::munmap(CodeMem, CodeSize);
      }
    }
    if (DataMem && DataMem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(DataMem, DataSize);
      } else {
        ::munmap(DataMem, DataSize);
      }
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t EmitCode(size_t SlotIdx, const fextl::vector<uint8_t>& Bytes) {
    constexpr size_t Stride = 256;
    REQUIRE(Bytes.size() <= Stride);
    REQUIRE((SlotIdx + 1) * Stride < CodeSize - 64);
    uint8_t* Dst = CodeMem + SlotIdx * Stride;
    std::memset(Dst, 0xCC, Stride);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  void PrepareStack() {
    const uint64_t SP = reinterpret_cast<uint64_t>(DataMem + 8192);
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(SP) = static_cast<uint32_t>(StopRIP);
    }
    Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Thread->CurrentFrame->State.callret_sp =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void ResetState(uint8_t Top, uint8_t FTW) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));
    Thread->CurrentFrame->AvxHighDirtyMask = 0xFFFFU;
    std::memset(State.xmm.sse.data, 0, sizeof(State.xmm.sse.data));
    std::memset(State.mm, 0, sizeof(State.mm));
    State.FCW = 0x037F;
    State.AbridgedFTW = FTW;
    State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = Top & 7U;
    State.flags[FEXCore::X86State::X87FLAG_C0_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C1_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_C3_LOC] = 0;
    State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
  }

  void SeedSentinelMM(uint8_t SkipMask = 0) {
    auto& State = Thread->CurrentFrame->State;
    for (uint8_t i = 0; i < 8; ++i) {
      if ((SkipMask >> i) & 1U) {
        continue;
      }
      State.mm[i][0] = 0x4059'0000'0000'0000ULL + i;
      State.mm[i][1] = 0x4005ULL + i;
    }
  }

  void SetSTFromDouble(uint8_t Top, uint8_t Offset, double Value) {
    const uint8_t PhysSlot = static_cast<uint8_t>((Top + Offset) & 7U);
    auto& State = Thread->CurrentFrame->State;
    if (ReducedPrecision) {
      State.mm[PhysSlot][0] = std::bit_cast<uint64_t>(Value);
      State.mm[PhysSlot][1] = 0;
    } else {
      const Ext80 V = DoubleBitsToExt80(std::bit_cast<uint64_t>(Value));
      State.mm[PhysSlot][0] = V.Mantissa;
      State.mm[PhysSlot][1] = V.SignExp;
    }
  }

  double GetSTAsDouble(uint8_t Offset) const {
    const auto& State = Thread->CurrentFrame->State;
    const uint8_t Top = State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7U;
    const uint8_t PhysSlot = static_cast<uint8_t>((Top + Offset) & 7U);
    if (ReducedPrecision) {
      return std::bit_cast<double>(State.mm[PhysSlot][0]);
    }
    return Ext80ToDouble(State.mm[PhysSlot][0], static_cast<uint16_t>(State.mm[PhysSlot][1]));
  }

  uint8_t GetTop() const {
    return Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7U;
  }

  uint8_t GetFTW() const {
    return Thread->CurrentFrame->State.AbridgedFTW;
  }

  void Run(uint64_t RIP) {
    PrepareStack();
    CTX->SetFlagsFromCompactedEFLAGS(Thread, 0x202U);
    Thread->CurrentFrame->State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};
#endif

// Emit `add reg, imm8` (REX.W in 64-bit, 32-bit in 32-bit).
void EmitAddRegImm8(CodeBuilder& B, bool Is64Bit, uint8_t RegIdx, int8_t Imm) {
  if (Is64Bit) {
    B.Emit({0x48});
  }
  B.Emit({0x83, static_cast<uint8_t>(0xC0 | (RegIdx & 7)), static_cast<uint8_t>(Imm)});
}

// Emit `sub reg, 1` (works identically in 32-bit and 64-bit, sets ZF).
void EmitDecReg(CodeBuilder& B, bool Is64Bit, uint8_t RegIdx) {
  if (Is64Bit) {
    B.Emit({0x48});
  }
  B.Emit({0x83, static_cast<uint8_t>(0xE8 | (RegIdx & 7)), 0x01});
}

// Dot product with natural preheader:
//   fldz
// .loop:
//   fld qword [rsi/esi]
//   fmul qword [rdi/edi]
//   faddp st1, st0
//   add rsi/esi, 8
//   add rdi/edi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   ret
fextl::vector<uint8_t> BuildDotProductNaturalPreheader(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xD9, 0xEE}); // fldz
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  B.Emit({0xDC, 0x0F}); // fmul qword [rdi/edi]
  B.Emit({0xDE, 0xC1}); // faddp st1, st0
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitAddRegImm8(B, Is64Bit, 7, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos); // jnz .loop
  B.Emit({0xDD, 0x1A});          // fstp qword [rdx/edx]
  B.Emit({0xC3});                // ret
  return B.Bytes;
}

// Accumulate into caller-provided st(0) (entry block IS loop header -> synthesized preheader):
// .loop:
//   fld qword [rsi/esi]
//   faddp st1, st0
//   add rsi/esi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   ret
fextl::vector<uint8_t> BuildCallerAccSynthesizedPreheader(bool Is64Bit) {
  CodeBuilder B;
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  B.Emit({0xDE, 0xC1}); // faddp st1, st0
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos); // jnz .loop
  B.Emit({0xC3});                // ret
  return B.Bytes;
}

// Multi-accumulator (2 modified accumulators + 1 read-only loop-invariant scale) in a multi-block loop:
//   fld qword [rbx/ebx]    ; st2 = scale (read-only invariant)
//   fldz                   ; st1 = acc_odd
//   fldz                   ; st0 = acc_even
// .loop:
//   fld qword [rsi/esi]    ; st0 = x, st1 = acc_even, st2 = acc_odd, st3 = scale
//   fmul st0, st3          ; st0 = x * scale
//   test byte [rdi/edi], 1
//   jnz .odd
//   faddp st1, st0         ; acc_even += x * scale
//   jmp .next
// .odd:
//   faddp st2, st0         ; acc_odd += x * scale
// .next:
//   add rsi/esi, 8
//   add rdi/edi, 1
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   fstp qword [rdx/edx + 8]
//   fstp st0               ; discard scale
//   ret
fextl::vector<uint8_t> BuildMultiAccMultiBlockLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xDD, 0x03}); // fld qword [rbx/ebx]
  B.Emit({0xD9, 0xEE}); // fldz
  B.Emit({0xD9, 0xEE}); // fldz
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06});       // fld qword [rsi/esi]
  B.Emit({0xD8, 0xCB});       // fmul st0, st3
  B.Emit({0xF6, 0x07, 0x01}); // test byte [rdi/edi], 1
  const size_t JnzOdd = B.EmitJcc8Placeholder(0x75);
  B.Emit({0xDE, 0xC1}); // faddp st1, st0
  const size_t JmpNext = B.EmitJcc8Placeholder(0xEB);
  const size_t OddPos = B.Pos();
  B.PatchRel8(JnzOdd, OddPos);
  B.Emit({0xDE, 0xC2}); // faddp st2, st0
  const size_t NextPos = B.Pos();
  B.PatchRel8(JmpNext, NextPos);
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitAddRegImm8(B, Is64Bit, 7, 1);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A});       // fstp qword [rdx/edx]
  B.Emit({0xDD, 0x5A, 0x08}); // fstp qword [rdx/edx + 8]
  B.Emit({0xDD, 0xD8});       // fstp st0
  B.Emit({0xC3});             // ret
  return B.Bytes;
}

// Acyclic if/else diamond (Deferred Sync: 1 guest store total):
//   fld qword [rsi/esi]
//   test eax, eax
//   jz .else
//   fadd qword [rdi/edi]
//   jmp .end
// .else:
//   fsub qword [rdi/edi]
// .end:
//   fstp qword [rdx/edx]
//   ret
fextl::vector<uint8_t> BuildAcyclicDiamond(bool StoreAtEnd, bool ExtraStoresForWriteThrough) {
  CodeBuilder B;
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  if (ExtraStoresForWriteThrough) {
    B.Emit({0xC7, 0x03, 0x11, 0x00, 0x00, 0x00}); // mov dword [rbx/ebx], 0x11
  }
  B.Emit({0x85, 0xC0}); // test eax, eax
  const size_t JzElse = B.EmitJcc8Placeholder(0x74);
  B.Emit({0xDC, 0x07}); // fadd qword [rdi/edi]
  if (ExtraStoresForWriteThrough) {
    B.Emit({0xC7, 0x43, 0x04, 0x22, 0x00, 0x00, 0x00}); // mov dword [rbx/ebx + 4], 0x22
  }
  const size_t JmpEnd = B.EmitJcc8Placeholder(0xEB);
  const size_t ElsePos = B.Pos();
  B.PatchRel8(JzElse, ElsePos);
  B.Emit({0xDC, 0x27}); // fsub qword [rdi/edi]
  if (ExtraStoresForWriteThrough) {
    B.Emit({0xC7, 0x43, 0x04, 0x33, 0x00, 0x00, 0x00}); // mov dword [rbx/ebx + 4], 0x33
  }
  const size_t EndPos = B.Pos();
  B.PatchRel8(JmpEnd, EndPos);
  if (StoreAtEnd) {
    B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  }
  B.Emit({0xC3}); // ret
  return B.Bytes;
}

// Fibonacci-style FXCH loop swapping 2 live accumulators every iteration:
//   fld qword [rsi/esi]      ; st1 = a
//   fld qword [rsi/esi + 8]  ; st0 = b
// .loop:
//   fadd st1, st0            ; st1 = a + b
//   fxch st1                 ; st0 = a + b, st1 = b
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]     ; new b
//   fstp qword [rdx/edx + 8] ; new a
//   ret
fextl::vector<uint8_t> BuildFxchLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xDD, 0x06});       // fld qword [rsi/esi]
  B.Emit({0xDD, 0x46, 0x08}); // fld qword [rsi/esi + 8]
  const size_t LoopPos = B.Pos();
  B.Emit({0xDC, 0xC1}); // fadd st1, st0
  B.Emit({0xD9, 0xC9}); // fxch st1
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A});       // fstp qword [rdx/edx]
  B.Emit({0xDD, 0x5A, 0x08}); // fstp qword [rdx/edx + 8]
  B.Emit({0xC3});             // ret
  return B.Bytes;
}

// Loop with early-exit branch (both before and after pop) verifying exact TOP, FTW, mm[] on early exit:
//   fldz                       ; acc
// .loop:
//   fld qword [rsi/esi]        ; x (st0), acc (st1)
//   ftst                       ; compare x with 0.0
//   fnstsw ax
//   test ah, 0x40              ; ZF=0 iff x == 0.0 (C3 == 1)
//   jnz .early_zero
//   faddp st1, st0             ; acc += x
//   add rsi/esi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   xor eax, eax               ; status = 0 (normal exit)
//   ret
// .early_zero:
//   fstp st0                   ; pop x
//   fstp qword [rdx/edx]       ; store partial acc
//   mov eax, 1                 ; status = 1 (early exit)
//   ret
fextl::vector<uint8_t> BuildEarlyExitFtstLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xD9, 0xEE}); // fldz
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06});       // fld qword [rsi/esi]
  B.Emit({0xD9, 0xE4});       // ftst
  B.Emit({0xDF, 0xE0});       // fnstsw ax
  B.Emit({0xF6, 0xC4, 0x40}); // test ah, 0x40
  const size_t JnzEarly = B.EmitJcc8Placeholder(0x75);
  B.Emit({0xDE, 0xC1}); // faddp st1, st0
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0x31, 0xC0}); // xor eax, eax
  B.Emit({0xC3});       // ret
  const size_t EarlyPos = B.Pos();
  B.PatchRel8(JnzEarly, EarlyPos);
  B.Emit({0xDD, 0xD8});                   // fstp st0
  B.Emit({0xDD, 0x1A});                   // fstp qword [rdx/edx]
  B.Emit({0xB8, 0x01, 0x00, 0x00, 0x00}); // mov eax, 1
  B.Emit({0xC3});                         // ret
  return B.Bytes;
}

// Loop with fincstp / fdecstp (depth-neutral) + fninit before loop:
//   fninit
//   fld qword [rsi/esi]        ; st0 = val
// .loop:
//   fdecstp                    ; top-- (st1 = val)
//   fld qword [rdi/edi]        ; top-- (st0 = step, st2 = val)
//   faddp st2, st0             ; top++, st1 = val + step
//   fincstp                    ; top++ (st0 = val + step)
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   ret
fextl::vector<uint8_t> BuildIncDecStpLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xDB, 0xE3}); // fninit
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  const size_t LoopPos = B.Pos();
  B.Emit({0xD9, 0xF6}); // fdecstp
  B.Emit({0xDD, 0x07}); // fld qword [rdi/edi]
  B.Emit({0xDE, 0xC2}); // faddp st2, st0
  B.Emit({0xD9, 0xF7}); // fincstp
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Loop with fprem (2 live stack slots: modulus in st1, value in st0):
//   fld qword [rdi/edi]   ; st1 = modulus
//   fld qword [rsi/esi]   ; st0 = dividend
// .loop:
//   fprem
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   fstp st0
//   ret
fextl::vector<uint8_t> BuildFpremLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xDD, 0x07}); // fld qword [rdi/edi]
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  const size_t LoopPos = B.Pos();
  B.Emit({0xD9, 0xF8}); // fprem
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0xDD, 0xD8}); // fstp st0
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Loop with fsincos (pushes cos, leaves sin; adds both into accumulator -> depth-neutral):
//   fldz                     ; acc
// .loop:
//   fld qword [rsi/esi]      ; angle
//   fsincos                  ; st0 = cos, st1 = sin, st2 = acc
//   faddp st1, st0           ; st0 = sin + cos, st1 = acc
//   faddp st1, st0           ; st0 = acc + sin + cos
//   add rsi/esi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   ret
fextl::vector<uint8_t> BuildFsincosLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xD9, 0xEE}); // fldz
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  B.Emit({0xD9, 0xFB}); // fsincos
  B.Emit({0xDE, 0xC1}); // faddp st1, st0
  B.Emit({0xDE, 0xC1}); // faddp st1, st0
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Acyclic diamond with fyl2x (NetDelta = +1, pops 1):
//   fld qword [rsi/esi]    ; st1 = y
//   fld qword [rdi/edi]    ; st0 = x
//   test eax, eax
//   jz .neg
//   fyl2x                  ; st0 = y * log2(x)
//   jmp .end
// .neg:
//   fchs                   ; st0 = -x
//   fyl2x                  ; st0 = y * log2(-x)
// .end:
//   fstp qword [rdx/edx]
//   ret
fextl::vector<uint8_t> BuildFyl2xDiamond() {
  CodeBuilder B;
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  B.Emit({0xDD, 0x07}); // fld qword [rdi/edi]
  B.Emit({0x85, 0xC0}); // test eax, eax
  const size_t JzNeg = B.EmitJcc8Placeholder(0x74);
  B.Emit({0xD9, 0xF1}); // fyl2x
  const size_t JmpEnd = B.EmitJcc8Placeholder(0xEB);
  const size_t NegPos = B.Pos();
  B.PatchRel8(JzNeg, NegPos);
  B.Emit({0xD9, 0xE0}); // fchs
  B.Emit({0xD9, 0xF1}); // fyl2x
  const size_t EndPos = B.Pos();
  B.PatchRel8(JmpEnd, EndPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Loop with fucomi + fxam on known-valid pinned slot:
//   fld qword [rdi/edi]     ; st0 = threshold
// .loop:
//   fld qword [rsi/esi]     ; st0 = x, st1 = threshold
//   fucomi st0, st1         ; compare x vs threshold
//   jbe .skip
//   fstp st0                ; pop x
//   jmp .step
// .skip:
//   fstp qword [rdx/edx]    ; store x if x <= threshold
// .step:
//   fxam                    ; examine known-valid threshold in st0
//   fnstsw ax
//   add rsi/esi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp st0
//   ret
fextl::vector<uint8_t> BuildFucomiFxamLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xDD, 0x07}); // fld qword [rdi/edi]
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  B.Emit({0xDB, 0xE9}); // fucomi st0, st1
  const size_t JbeSkip = B.EmitJcc8Placeholder(0x76);
  B.Emit({0xDD, 0xD8}); // fstp st0
  const size_t JmpStep = B.EmitJcc8Placeholder(0xEB);
  const size_t SkipPos = B.Pos();
  B.PatchRel8(JbeSkip, SkipPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  const size_t StepPos = B.Pos();
  B.PatchRel8(JmpStep, StepPos);
  B.Emit({0xD9, 0xE5}); // fxam
  B.Emit({0xDF, 0xE0}); // fnstsw ax
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0xD8}); // fstp st0
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Non-depth-neutral loop (NetDelta != 0: pushes N values onto x87 stack):
// .loop:
//   fld qword [rsi/esi]
//   add rsi/esi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   ret
fextl::vector<uint8_t> BuildNonDepthNeutralPushLoop(bool Is64Bit) {
  CodeBuilder B;
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xC3}); // ret
  return B.Bytes;
}

// Intra-block SlowPath memcpy elision + fstp st0 zero-dead-load/store:
//   fadd qword [rsi/esi]    ; reads pre-existing st0 -> forces SlowPath
//   fld dword [rdi/edi]     ; loads raw 32-bit bits (e.g. signaling NaN)
//   fstp dword [rdx/edx]    ; must copy raw bits without fcvt!
//   fstp qword [rbx/ebx]    ; pop modified st0 -> stores to memory, NO mm[] writeback!
//   fstp st0                ; pop pre-existing st1 -> NO mm[] load or store!
//   ret
fextl::vector<uint8_t> BuildSlowPathMemcpyAndPop() {
  CodeBuilder B;
  B.Emit({0xDC, 0x06}); // fadd qword [rsi/esi]
  B.Emit({0xD9, 0x07}); // fld dword [rdi/edi]
  B.Emit({0xD9, 0x1A}); // fstp dword [rdx/edx]
  B.Emit({0xDD, 0x1B}); // fstp qword [rbx/ebx]
  B.Emit({0xDD, 0xD8}); // fstp st0
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Mixed AVX256 (HasAVXHigh) + x87 loop verifying no pinned FPR collision:
//   fldz
// .loop:
//   vaddps ymm0, ymm0, ymm1
//   fld qword [rsi/esi]
//   faddp st1, st0
//   add rsi/esi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]
//   ret
fextl::vector<uint8_t> BuildMixedAVXAndX87Loop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xD9, 0xEE}); // fldz
  const size_t LoopPos = B.Pos();
  B.Emit({0xC5, 0xFC, 0x58, 0xC1}); // vaddps ymm0, ymm0, ymm1
  B.Emit({0xDD, 0x06});             // fld qword [rsi/esi]
  B.Emit({0xDE, 0xC1});             // faddp st1, st0
  EmitAddRegImm8(B, Is64Bit, 6, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Diamond with ffree / emms barrier:
//   fld qword [rsi/esi]
//   test eax, eax
//   jz .do_emms
//   fadd qword [rdi/edi]
//   fstp qword [rdx/edx]
//   ffree st0
//   ret
// .do_emms:
//   fstp qword [rdx/edx]
//   emms
//   ret
fextl::vector<uint8_t> BuildFfreeEmmsDiamond() {
  CodeBuilder B;
  B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
  B.Emit({0x85, 0xC0}); // test eax, eax
  const size_t JzEmms = B.EmitJcc8Placeholder(0x74);
  B.Emit({0xDC, 0x07}); // fadd qword [rdi/edi]
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0xDD, 0xC0}); // ffree st0
  B.Emit({0xC3});       // ret
  const size_t EmmsPos = B.Pos();
  B.PatchRel8(JzEmms, EmmsPos);
  B.Emit({0xDD, 0x1A}); // fstp qword [rdx/edx]
  B.Emit({0x0F, 0x77}); // emms
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// Stack wrap-around deep loop (3 live slots pushed in preheader, 4-deep inside loop):
//   fld qword [rsi/esi]        ; s2
//   fld qword [rsi/esi + 8]    ; s1
//   fld qword [rsi/esi + 16]   ; s0
// .loop:
//   fld qword [rdi/edi]        ; tmp (depth 4!)
//   fadd st1, st0              ; s0 += tmp
//   fadd st2, st0              ; s1 += tmp
//   faddp st3, st0             ; s2 += tmp, pop tmp
//   add rdi/edi, 8
//   sub rcx/ecx, 1
//   jnz .loop
//   fstp qword [rdx/edx]       ; s0
//   fstp qword [rdx/edx + 8]   ; s1
//   fstp qword [rdx/edx + 16]  ; s2
//   ret
fextl::vector<uint8_t> BuildDeepWrapAroundLoop(bool Is64Bit) {
  CodeBuilder B;
  B.Emit({0xDD, 0x06});       // fld qword [rsi/esi]
  B.Emit({0xDD, 0x46, 0x08}); // fld qword [rsi/esi + 8]
  B.Emit({0xDD, 0x46, 0x10}); // fld qword [rsi/esi + 16]
  const size_t LoopPos = B.Pos();
  B.Emit({0xDD, 0x07}); // fld qword [rdi/edi]
  B.Emit({0xDC, 0xC1}); // fadd st1, st0
  B.Emit({0xDC, 0xC2}); // fadd st2, st0
  B.Emit({0xDE, 0xC3}); // faddp st3, st0
  EmitAddRegImm8(B, Is64Bit, 7, 8);
  EmitDecReg(B, Is64Bit, 1);
  B.EmitJcc8Back(0x75, LoopPos);
  B.Emit({0xDD, 0x1A});       // fstp qword [rdx/edx]
  B.Emit({0xDD, 0x5A, 0x08}); // fstp qword [rdx/edx + 8]
  B.Emit({0xDD, 0x5A, 0x10}); // fstp qword [rdx/edx + 16]
  B.Emit({0xC3});             // ret
  return B.Bytes;
}

size_t CountLinesMatching(const fextl::vector<fextl::string>& Lines, std::string_view Sub1, std::string_view Sub2) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (Line.find(Sub1) != fextl::string::npos && Line.find(Sub2) != fextl::string::npos) {
      ++Count;
    }
  }
  return Count;
}
} // namespace

TEST_CASE("X87StackOptCrossBlock - ARM64 disassembly assertions for loops, diamonds, and slow-path elision") {
  RequireDisassembly();

  const auto MMOffsetTok = fextl::fmt::format("#{}]", offsetof(FEXCore::Core::CPUState, mm));
  const auto TopOffsetTok = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
  const auto FTWOffsetTok = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CPUState, AbridgedFTW));

  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87DisasmEnv Env(Is64Bit, ReducedPrecision);

        // FNINIT establishes an absolute TOP and an empty tag word. The
        // following values can be committed to fixed context offsets.
        {
          const auto Lines = Env.Compile({0xDB, 0xE3, 0xD9, 0xE8, 0xD9, 0xEE, 0xD9, 0xC9, 0xDF, 0xE0, 0xC3});
          CHECK(CountLinesMatching(Lines, "ldrb ", TopOffsetTok) == 0);
          CHECK(CountLinesMatching(Lines, "ldrb ", FTWOffsetTok) == 0);
          for (unsigned Slot : {6U, 7U}) {
            const auto Offset = offsetof(FEXCore::Core::CPUState, mm) + Slot * sizeof(FEXCore::Core::CPUState::mm[0]);
            CHECK(CountLinesMatching(Lines, "str ", fextl::fmt::format("[x28, #{}]", Offset)) == 1);
          }
        }

        // 1. Dot-product loop with natural preheader:
        //    - ZERO mm[] loads anywhere in the multiblock (neither in loop nor post-loop exit!).
        //    - At most 2 AbridgedFTW writes total (preheader + exit), ZERO inside the loop.
        //    - At most 2 TOP writes total (preheader + exit), ZERO inside the loop.
        //    - At most 2 mm[] stores total (preheader fldz + loop accumulator write-through), ZERO in exit.
        {
          const auto Lines = Env.Compile(BuildDotProductNaturalPreheader(Is64Bit));
          CHECK(CountLinesMatching(Lines, "ldr ", MMOffsetTok) == 0);
          CHECK(CountLinesMatching(Lines, "strb ", FTWOffsetTok) <= 2);
          CHECK(CountLinesMatching(Lines, "strb ", TopOffsetTok) <= 2);
          CHECK(CountLinesMatching(Lines, "str ", MMOffsetTok) <= 2);
          if (ReducedPrecision) {
            // Confirm pinned register in-place fadd (no redundant fmov around fadd).
            CHECK(CountContaining(Lines, "fadd d") == 1);
            CHECK(CountContaining(Lines, "fmul d") == 1);
          }
        }

        // 2. Multi-accumulator multi-block loop with cross-branch temporary & read-only invariant st(2):
        //    - ZERO mm[] loads anywhere across all 6 blocks (all 3 live slots + cross-branch temp pinned).
        //    - At most 5 AbridgedFTW writes (preheader + header-push + even-pop + odd-pop + exit; 0 in latch).
        //    - At most 6 mm[] stores (3 preheader + 1 header temp + 1 even acc + 1 odd acc; 0 for invariant scale in loop).
        {
          const auto Lines = Env.Compile(BuildMultiAccMultiBlockLoop(Is64Bit));
          CHECK(CountLinesMatching(Lines, "ldr ", MMOffsetTok) == 0);
          CHECK(CountLinesMatching(Lines, "strb ", FTWOffsetTok) <= 5);
          CHECK(CountLinesMatching(Lines, "str ", MMOffsetTok) <= 6);
        }

        // 3. Acyclic if/else diamond (Deferred Sync):
        //    - ZERO mm[] loads AND ZERO mm[] stores across the entire multiblock!
        //    - ZERO TOP stores across the entire multiblock (net delta == 0)!
        {
          const auto Lines = Env.Compile(BuildAcyclicDiamond(/*StoreAtEnd=*/true, /*ExtraStores=*/false));
          CHECK(CountLinesMatching(Lines, "ldr ", MMOffsetTok) == 0);
          CHECK(CountLinesMatching(Lines, "str ", MMOffsetTok) == 0);
          CHECK(CountLinesMatching(Lines, "strb ", TopOffsetTok) == 0);
        }

        // 4. SlowPath memcpy elision + zero dead pop stores + fstp st0 zero dead load:
        //    - Only 1 mm[] load (for pre-existing st0 in `fadd qword [rsi]`; `fstp st0` must NOT load st1!).
        //    - ZERO mm[] stores (all modified slots are popped!).
        //    - `fld dword [rdi]; fstp dword [rdx]` copies raw 32-bit float without fcvt!
        {
          const auto Lines = Env.Compile(BuildSlowPathMemcpyAndPop());
          CHECK(CountLinesMatching(Lines, "ldr ", MMOffsetTok) == 1);
          CHECK(CountLinesMatching(Lines, "str ", MMOffsetTok) == 0);
          if (ReducedPrecision) {
            CHECK(CountContaining(Lines, "fcvt ") == 0);
          }
        }

        // 5. Known-valid FXAM in loop folds OP_STACKVALIDTAG without loading AbridgedFTW inside loop.
        {
          const auto Lines = Env.Compile(BuildFucomiFxamLoop(Is64Bit));
          CHECK(CountLinesMatching(Lines, "ldr ", MMOffsetTok) == 0);
        }
      }
    }
  }
}

#if defined(VIXL_SIMULATOR) || defined(ARCHITECTURE_arm64) || defined(_M_ARM_64)
TEST_CASE("X87StackOptCrossBlock - FNINIT tracks physical slots through status reads and TOP wraparound") {
  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87MultiBlockExecEnv Env(Is64Bit, ReducedPrecision);
        const auto Status = Env.EmitCode(0, {0xDB, 0xE3, 0xD9, 0xE8, 0xD9, 0xEE, 0xD9, 0xC9,         // fninit, fld1, fldz, fxch
                                             0xDD, 0x3F, 0xD9, 0xC9, 0xDD, 0xD9, 0xDF, 0xE0, 0xC3}); // fnstsw [rdi], fxch, fstp st1, fnstsw ax
        const auto Wrap = Env.EmitCode(1, {0xDB, 0xE3, 0xD9, 0xF7, 0xD9, 0xE8, 0xD9, 0xEE,           // fninit, fincstp, fld1, fldz
                                           0xD9, 0xC9, 0xDF, 0xE0, 0xC3});                           // fxch, fnstsw ax
        const auto Restore = Env.EmitCode(2, {0xDB, 0xE3, 0xD9, 0x27, 0xD9, 0xE8, 0xDF, 0xE0, 0xC3}); // fninit, fldenv [rdi], fld1, fnstsw ax
        auto& GPRs = Env.Thread->CurrentFrame->State.gregs;
        auto* Words = reinterpret_cast<uint16_t*>(Env.DataMem);
        for (uint8_t Top = 0; Top < 8; ++Top) {
          CAPTURE(Top);
          Env.ResetState(Top, 0xFF);
          Env.SeedSentinelMM();
          GPRs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Words);
          Env.Run(Status);
          CHECK(((Words[0] >> 11) & 7) == 6);
          CHECK(((GPRs[FEXCore::X86State::REG_RAX] >> 11) & 7) == 7);
          CHECK(Env.GetTop() == 7);
          CHECK(Env.GetFTW() == 0x80);
          CHECK(Env.GetSTAsDouble(0) == 0.0);

          Env.ResetState(Top, 0x55);
          Env.Run(Wrap);
          CHECK(Env.GetTop() == 7);
          CHECK(Env.GetFTW() == 0x81);
          CHECK(Env.GetSTAsDouble(0) == 1.0);
          CHECK(Env.GetSTAsDouble(1) == 0.0);

          // FLDENV must invalidate the constant even within the same block.
          Env.ResetState(0, 0);
          std::memset(Words, 0, 28);
          Words[0] = 0x037F;
          Words[2] = Top << 11;
          Words[4] = 0xFFFF;
          GPRs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Words);
          Env.Run(Restore);
          const uint8_t ExpectedTop = (Top + 7) & 7;
          CHECK(Env.GetTop() == ExpectedTop);
          CHECK(Env.GetFTW() == (1U << ExpectedTop));
          CHECK(Env.GetSTAsDouble(0) == 1.0);
        }

        // Both saves observe the exchanged stack in logical order. Only FNSAVE resets it.
        for (bool Extended : {false, true}) {
          CAPTURE(Extended);
          fextl::vector<uint8_t> Code {0xDB, 0xE3, 0xD9, 0xE8, 0xD9, 0xEE, 0xD9, 0xC9}; // fninit, fld1, fldz, fxch
          if (Extended) {
            Code.insert(Code.end(), {0x0F, 0xAE, 0x07}); // fxsave [rdi]
          } else {
            Code.insert(Code.end(), {0xDD, 0x37}); // fnsave [rdi]
          }
          Code.push_back(0xC3);
          Env.ResetState(3, 0xFF);
          std::memset(Words, 0xCC, 512);
          GPRs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Words);
          Env.Run(Env.EmitCode(3 + Extended, Code));
          CHECK(((Words[Extended ? 1 : 2] >> 11) & 7) == 6);
          if (Extended) {
            CHECK((Words[2] & 0xFF) == 0xC0);
          }
          const size_t ST0 = Extended ? 16 : 14;
          CHECK(Words[ST0 + 3] == 0x8000);
          CHECK(Words[ST0 + 4] == 0x3FFF);
          CHECK(Words[ST0 + (Extended ? 8 : 5) + 4] == 0);
          CHECK(Env.GetTop() == (Extended ? 6 : 0));
          CHECK(Env.GetFTW() == (Extended ? 0xC0 : 0));
        }
      }
    }
  }
}

TEST_CASE("X87StackOptCrossBlock - Execution verification across 32/64-bit and F64/F80") {
  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87MultiBlockExecEnv Env(Is64Bit, ReducedPrecision);

        const uint64_t DotNatRIP = Env.EmitCode(0, BuildDotProductNaturalPreheader(Is64Bit));
        const uint64_t CallerAccRIP = Env.EmitCode(1, BuildCallerAccSynthesizedPreheader(Is64Bit));
        const uint64_t MultiAccRIP = Env.EmitCode(2, BuildMultiAccMultiBlockLoop(Is64Bit));
        const uint64_t DiamondStoreRIP = Env.EmitCode(3, BuildAcyclicDiamond(true, false));
        const uint64_t DiamondRetST0RIP = Env.EmitCode(4, BuildAcyclicDiamond(false, false));
        const uint64_t DiamondWriteThruRIP = Env.EmitCode(5, BuildAcyclicDiamond(true, true));
        const uint64_t FxchLoopRIP = Env.EmitCode(6, BuildFxchLoop(Is64Bit));
        const uint64_t EarlyExitRIP = Env.EmitCode(7, BuildEarlyExitFtstLoop(Is64Bit));
        const uint64_t IncDecStpRIP = Env.EmitCode(8, BuildIncDecStpLoop(Is64Bit));
        const uint64_t FpremLoopRIP = Env.EmitCode(9, BuildFpremLoop(Is64Bit));
        const uint64_t FsincosLoopRIP = Env.EmitCode(10, BuildFsincosLoop(Is64Bit));
        const uint64_t Fyl2xDiamondRIP = Env.EmitCode(11, BuildFyl2xDiamond());
        const uint64_t FucomiFxamRIP = Env.EmitCode(12, BuildFucomiFxamLoop(Is64Bit));
        const uint64_t NonDepthNeutralRIP = Env.EmitCode(13, BuildNonDepthNeutralPushLoop(Is64Bit));
        const uint64_t SlowMemcpyRIP = Env.EmitCode(14, BuildSlowPathMemcpyAndPop());
        const uint64_t FfreeEmmsRIP = Env.EmitCode(15, BuildFfreeEmmsDiamond());
        const uint64_t DeepWrapRIP = Env.EmitCode(16, BuildDeepWrapAroundLoop(Is64Bit));

        auto* ArrA = reinterpret_cast<double*>(Env.DataMem + 0);
        auto* ArrB = reinterpret_cast<double*>(Env.DataMem + 256);
        auto* OutD = reinterpret_cast<double*>(Env.DataMem + 512);
        auto* FlagsBuf = reinterpret_cast<uint8_t*>(Env.DataMem + 768);
        auto* ScratchU32 = reinterpret_cast<uint32_t*>(Env.DataMem + 1024);

        // 1. Dot-product loop with natural preheader across wrap-around TOPs & FTW patterns.
        {
          constexpr size_t N = 8;
          double Expected = 0.0;
          for (size_t i = 0; i < N; ++i) {
            ArrA[i] = static_cast<double>(i + 1) * 1.5;
            ArrB[i] = static_cast<double>(N - i) * 0.25;
            Expected += ArrA[i] * ArrB[i];
          }

          for (uint8_t InitTop : {uint8_t {0}, uint8_t {1}, uint8_t {3}, uint8_t {7}}) {
            for (uint8_t InitFTW : {uint8_t {0x00}, uint8_t {0xFF}, uint8_t {0xA5}}) {
              Env.ResetState(InitTop, InitFTW);
              Env.SeedSentinelMM();
              *OutD = -999.0;
              auto& S = Env.Thread->CurrentFrame->State;
              S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
              S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(ArrB);
              S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
              S.gregs[FEXCore::X86State::REG_RCX] = N;

              Env.Run(DotNatRIP);

              CHECK(*OutD == Expected);
              CHECK(Env.GetTop() == InitTop);
              // Both pushed slots (InitTop-1 for acc, InitTop-2 for loop scratch) are popped/empty.
              const uint8_t ClearedBits = static_cast<uint8_t>((1U << ((InitTop + 7) & 7)) | (1U << ((InitTop + 6) & 7)));
              CHECK(Env.GetFTW() == static_cast<uint8_t>(InitFTW & ~ClearedBits));
            }
          }
        }

        // 2. Caller-provided accumulator in st(0) (synthesized preheader).
        {
          constexpr size_t N = 6;
          double Expected = 100.25;
          for (size_t i = 0; i < N; ++i) {
            ArrA[i] = static_cast<double>(i + 1) * 2.5;
            Expected += ArrA[i];
          }

          for (uint8_t InitTop : {uint8_t {0}, uint8_t {2}, uint8_t {5}, uint8_t {7}}) {
            const uint8_t InitFTW = static_cast<uint8_t>(1U << InitTop);
            Env.ResetState(InitTop, InitFTW);
            Env.SeedSentinelMM();
            Env.SetSTFromDouble(InitTop, 0, 100.25);
            auto& S = Env.Thread->CurrentFrame->State;
            S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
            S.gregs[FEXCore::X86State::REG_RCX] = N;

            Env.Run(CallerAccRIP);

            CHECK(Env.GetSTAsDouble(0) == Expected);
            CHECK(Env.GetTop() == InitTop);
            CHECK(Env.GetFTW() == static_cast<uint8_t>(InitFTW & ~(1U << ((InitTop + 7) & 7))));
            // Untouched caller slots (except InitTop and popped scratch InitTop-1) retain sentinels.
            for (uint8_t Slot = 0; Slot < 8; ++Slot) {
              if (Slot == InitTop || Slot == ((InitTop + 7) & 7)) {
                continue;
              }
              CHECK(S.mm[Slot][0] == 0x4059'0000'0000'0000ULL + Slot);
            }
          }
        }

        // 3. Multi-accumulator + read-only invariant in multi-block loop.
        {
          constexpr size_t N = 10;
          const double Scale = 3.5;
          ArrB[0] = Scale;
          double ExpEven = 0.0;
          double ExpOdd = 0.0;
          for (size_t i = 0; i < N; ++i) {
            ArrA[i] = static_cast<double>(i + 1) * 0.5;
            FlagsBuf[i] = static_cast<uint8_t>((i % 3 == 0) ? 1 : 0);
            if (FlagsBuf[i] & 1) {
              ExpOdd += ArrA[i] * Scale;
            } else {
              ExpEven += ArrA[i] * Scale;
            }
          }

          for (uint8_t InitTop : {uint8_t {0}, uint8_t {3}, uint8_t {7}}) {
            Env.ResetState(InitTop, 0x00);
            OutD[0] = OutD[1] = -1.0;
            auto& S = Env.Thread->CurrentFrame->State;
            S.gregs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(&ArrB[0]);
            S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
            S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(FlagsBuf);
            S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
            S.gregs[FEXCore::X86State::REG_RCX] = N;

            Env.Run(MultiAccRIP);

            CHECK(OutD[0] == ExpEven);
            CHECK(OutD[1] == ExpOdd);
            CHECK(Env.GetTop() == InitTop);
            CHECK(Env.GetFTW() == 0x00);
          }
        }

        // 4. Acyclic diamonds: Deferred (store at end), Deferred (return in st0), and Write-Through (>1 stores).
        {
          ArrA[0] = 42.5;
          ArrB[0] = 10.25;
          for (uint32_t Cond : {0U, 1U}) {
            const double Exp = Cond ? (42.5 + 10.25) : (42.5 - 10.25);
            for (uint8_t InitTop : {uint8_t {0}, uint8_t {4}, uint8_t {7}}) {
              // 4a: Deferred sync with fstp at end.
              Env.ResetState(InitTop, 0xFF);
              OutD[0] = 0.0;
              auto& S = Env.Thread->CurrentFrame->State;
              S.gregs[FEXCore::X86State::REG_RAX] = Cond;
              S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
              S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
              S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
              Env.Run(DiamondStoreRIP);
              CHECK(OutD[0] == Exp);
              CHECK(Env.GetTop() == InitTop);
              CHECK(Env.GetFTW() == static_cast<uint8_t>(0xFF & ~(1U << ((InitTop + 7) & 7))));

              // 4b: Deferred sync returning value live in st(0) (leaf block never touches st0).
              Env.ResetState(InitTop, 0x00);
              S.gregs[FEXCore::X86State::REG_RAX] = Cond;
              S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
              S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
              Env.Run(DiamondRetST0RIP);
              const uint8_t ExpTop = static_cast<uint8_t>((InitTop + 7) & 7);
              CHECK(Env.GetTop() == ExpTop);
              CHECK(Env.GetFTW() == static_cast<uint8_t>(1U << ExpTop));
              CHECK(Env.GetSTAsDouble(0) == Exp);

              // 4c: Multi-store write-through diamond.
              Env.ResetState(InitTop, 0x00);
              ScratchU32[0] = ScratchU32[1] = 0;
              OutD[0] = 0.0;
              S.gregs[FEXCore::X86State::REG_RAX] = Cond;
              S.gregs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(ScratchU32);
              S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
              S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
              S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
              Env.Run(DiamondWriteThruRIP);
              CHECK(OutD[0] == Exp);
              CHECK(ScratchU32[0] == 0x11U);
              CHECK(ScratchU32[1] == (Cond ? 0x22U : 0x33U));
              CHECK(Env.GetTop() == InitTop);
            }
          }
        }

        // 5. FXCH across loop iterations (even and odd trip counts).
        {
          ArrA[0] = 1.0;
          ArrA[1] = 2.0;
          for (size_t Trips : {size_t {5}, size_t {6}}) {
            double A = 1.0;
            double B = 2.0;
            for (size_t i = 0; i < Trips; ++i) {
              const double Next = A + B;
              A = B;
              B = Next;
            }
            Env.ResetState(3, 0x00);
            OutD[0] = OutD[1] = 0.0;
            auto& S = Env.Thread->CurrentFrame->State;
            S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
            S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
            S.gregs[FEXCore::X86State::REG_RCX] = Trips;
            Env.Run(FxchLoopRIP);
            CHECK(OutD[0] == B);
            CHECK(OutD[1] == A);
            CHECK(Env.GetTop() == 3);
            CHECK(Env.GetFTW() == 0x00);
          }
        }

        // 6. Early-exit branch from loop with ftst + fnstsw ax (both early exit and normal exit).
        {
          // 6a: Normal exit (no zeros).
          ArrA[0] = 2.0;
          ArrA[1] = 3.0;
          ArrA[2] = 5.0;
          ArrA[3] = 7.0;
          Env.ResetState(1, 0x03); // Pre-seed bit 0 & bit 1 valid; acc=slot 0, scratch=slot 7
          OutD[0] = -1.0;
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
          S.gregs[FEXCore::X86State::REG_RCX] = 4;
          Env.Run(EarlyExitRIP);
          CHECK(S.gregs[FEXCore::X86State::REG_RAX] == 0);
          CHECK(OutD[0] == 17.0);
          CHECK(Env.GetTop() == 1);
          // Bit 1 must remain valid! Bit 0 (acc) and bit 7 (scratch) are cleared.
          CHECK(Env.GetFTW() == 0x02);

          // 6b: Early exit at index 2 (zero element).
          ArrA[2] = 0.0;
          Env.ResetState(1, 0x03);
          OutD[0] = -1.0;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
          S.gregs[FEXCore::X86State::REG_RCX] = 4;
          Env.Run(EarlyExitRIP);
          CHECK(S.gregs[FEXCore::X86State::REG_RAX] == 1);
          CHECK(OutD[0] == 5.0);
          CHECK(Env.GetTop() == 1);
          CHECK(Env.GetFTW() == 0x02);
        }

        // 7. fninit + fincstp / fdecstp depth-neutral loop.
        {
          ArrA[0] = 10.0;
          ArrB[0] = 2.5;
          Env.ResetState(5, 0xFF);
          OutD[0] = 0.0;
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
          S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
          S.gregs[FEXCore::X86State::REG_RCX] = 4;
          Env.Run(IncDecStpRIP);
          CHECK(OutD[0] == 20.0);
          CHECK(Env.GetTop() == 0);
          CHECK(Env.GetFTW() == 0x00);
        }

        // 8. fprem loop (2 live slots).
        {
          ArrA[0] = 17.5;
          ArrB[0] = 5.0;
          Env.ResetState(0, 0x00);
          OutD[0] = 0.0;
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
          S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
          S.gregs[FEXCore::X86State::REG_RCX] = 3;
          Env.Run(FpremLoopRIP);
          CHECK(OutD[0] == 2.5);
          CHECK(Env.GetTop() == 0);
          CHECK(Env.GetFTW() == 0x00);
        }

        // 9. fsincos loop.
        {
          ArrA[0] = 0.0;
          ArrA[1] = 0.5;
          ArrA[2] = 1.0;
          const double Exp = (std::sin(0.0) + std::cos(0.0)) + (std::sin(0.5) + std::cos(0.5)) + (std::sin(1.0) + std::cos(1.0));
          Env.ResetState(2, 0x00);
          OutD[0] = 0.0;
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
          S.gregs[FEXCore::X86State::REG_RCX] = 3;
          Env.Run(FsincosLoopRIP);
          CHECK(std::abs(OutD[0] - Exp) < 1e-12);
          CHECK(Env.GetTop() == 2);
          CHECK(Env.GetFTW() == 0x00);
        }

        // 10. fyl2x diamond (NetDelta = +1).
        {
          ArrA[0] = 3.0; // y
          ArrB[0] = 8.0; // x (positive)
          for (uint32_t Cond : {1U, 0U}) {
            ArrB[0] = Cond ? 8.0 : -8.0;
            Env.ResetState(0, 0x00);
            OutD[0] = 0.0;
            auto& S = Env.Thread->CurrentFrame->State;
            S.gregs[FEXCore::X86State::REG_RAX] = Cond;
            S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
            S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
            S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
            Env.Run(Fyl2xDiamondRIP);
            CHECK(std::abs(OutD[0] - 9.0) < 1e-12);
            CHECK(Env.GetTop() == 0);
          }
        }

        // 11. fucomi + fxam on known-valid pinned slot inside loop.
        {
          ArrA[0] = 10.0;
          ArrA[1] = 3.5;
          ArrA[2] = 9.0;
          ArrA[3] = 2.25;
          ArrB[0] = 5.0; // threshold (positive normal)
          Env.ResetState(4, 0x00);
          OutD[0] = -1.0;
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
          S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
          S.gregs[FEXCore::X86State::REG_RCX] = 4;
          Env.Run(FucomiFxamRIP);
          CHECK(OutD[0] == 2.25);
          CHECK(Env.GetTop() == 4);
          // Positive normal in fxam -> C3=0, C2=1, C1=0, C0=0; TOP at fxam was 3 -> (3 << 11) | (1 << 10).
          const uint16_t AX = static_cast<uint16_t>(S.gregs[FEXCore::X86State::REG_RAX] & 0xFFFFU);
          CHECK(((AX >> 11) & 7U) == 3U);
          CHECK((AX & 0x4700U) == 0x0400U);
        }

        // 12. Non-depth-neutral loop (NetDelta != 0: pushes 4 values).
        {
          ArrA[0] = 1.25;
          ArrA[1] = 2.5;
          ArrA[2] = 3.75;
          ArrA[3] = 5.0;
          for (uint8_t InitTop : {uint8_t {0}, uint8_t {2}}) {
            Env.ResetState(InitTop, 0x00);
            auto& S = Env.Thread->CurrentFrame->State;
            S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
            S.gregs[FEXCore::X86State::REG_RCX] = 4;
            Env.Run(NonDepthNeutralRIP);
            const uint8_t ExpTop = static_cast<uint8_t>((InitTop + 4) & 7);
            CHECK(Env.GetTop() == ExpTop);
            CHECK(Env.GetSTAsDouble(0) == 5.0);
            CHECK(Env.GetSTAsDouble(1) == 3.75);
            CHECK(Env.GetSTAsDouble(2) == 2.5);
            CHECK(Env.GetSTAsDouble(3) == 1.25);
            CHECK(Env.GetFTW() == RotL8(0x0FU, ExpTop));
          }
        }

        // 13. Intra-block SlowPath memcpy elision (raw signaling NaN bits preserved!) + fstp st0.
        {
          constexpr uint32_t RawSNaN32 = 0x7F80'0001U;
          ArrA[0] = 12.0;
          ScratchU32[0] = RawSNaN32;
          ScratchU32[1] = 0;
          OutD[0] = 0.0;
          Env.ResetState(2, 0x0C); // slots 2 and 3 valid
          Env.SetSTFromDouble(2, 0, 30.5);
          Env.SetSTFromDouble(2, 1, 99.0);
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
          S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ScratchU32[0]);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&ScratchU32[1]);
          S.gregs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(&OutD[0]);
          Env.Run(SlowMemcpyRIP);
          CHECK(ScratchU32[1] == RawSNaN32); // Exact bit-preservation (no quietening fcvt!)
          CHECK(OutD[0] == 42.5);
          CHECK(Env.GetTop() == 4);
          CHECK(Env.GetFTW() == 0x00);
        }

        // 14. ffree / emms diamond.
        {
          ArrA[0] = 7.0;
          ArrB[0] = 3.0;
          // 14a: ffree path.
          Env.ResetState(0, 0x03); // slots 0 and 1 valid
          OutD[0] = 0.0;
          auto& S = Env.Thread->CurrentFrame->State;
          S.gregs[FEXCore::X86State::REG_RAX] = 1;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
          S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&ArrB[0]);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
          Env.Run(FfreeEmmsRIP);
          CHECK(OutD[0] == 10.0);
          CHECK(Env.GetTop() == 0);
          CHECK(Env.GetFTW() == 0x02); // slot 0 freed, slot 1 intact

          // 14b: emms path.
          Env.ResetState(0, 0xFF);
          OutD[0] = 0.0;
          S.gregs[FEXCore::X86State::REG_RAX] = 0;
          S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&ArrA[0]);
          S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&OutD[0]);
          Env.Run(FfreeEmmsRIP);
          CHECK(OutD[0] == 7.0);
          CHECK(Env.GetTop() == 0);
          CHECK(Env.GetFTW() == 0x00); // emms clears all tags
        }

        // 15. Deep 4-slot stack wrap-around loop across all starting TOP values.
        {
          ArrA[0] = 10.0; // s2
          ArrA[1] = 20.0; // s1
          ArrA[2] = 30.0; // s0
          ArrB[0] = 1.0;
          ArrB[1] = 2.0;
          ArrB[2] = 3.0;
          ArrB[3] = 4.0;
          for (uint8_t InitTop : {uint8_t {0}, uint8_t {1}, uint8_t {2}, uint8_t {6}, uint8_t {7}}) {
            Env.ResetState(InitTop, 0x00);
            OutD[0] = OutD[1] = OutD[2] = 0.0;
            auto& S = Env.Thread->CurrentFrame->State;
            S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
            S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(ArrB);
            S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
            S.gregs[FEXCore::X86State::REG_RCX] = 4;
            Env.Run(DeepWrapRIP);
            CHECK(OutD[0] == 40.0);
            CHECK(OutD[1] == 30.0);
            CHECK(OutD[2] == 20.0);
            CHECK(Env.GetTop() == InitTop);
            CHECK(Env.GetFTW() == 0x00);
          }
        }
      }
    }
  }
}

TEST_CASE("X87StackOptCrossBlock - Mixed AVX256 (HasAVXHigh) + x87 loop preserves both YMM and x87 state") {
  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87MultiBlockExecEnv Env(Is64Bit, ReducedPrecision, /*EnableAVX=*/true);
        const uint64_t MixedRIP = Env.EmitCode(0, BuildMixedAVXAndX87Loop(Is64Bit));

        auto* ArrA = reinterpret_cast<double*>(Env.DataMem + 0);
        auto* OutD = reinterpret_cast<double*>(Env.DataMem + 256);
        constexpr size_t N = 5;
        double ExpSum = 0.0;
        for (size_t i = 0; i < N; ++i) {
          ArrA[i] = static_cast<double>(i + 1) * 1.25;
          ExpSum += ArrA[i];
        }

        Env.ResetState(0, 0x00);
        auto& S = Env.Thread->CurrentFrame->State;
        float Ymm0[8] {};
        float Ymm1[8] {};
        for (size_t i = 0; i < 8; ++i) {
          Ymm0[i] = static_cast<float>(i);
          Ymm1[i] = 1.5f;
        }
        std::memcpy(&S.xmm.sse.data[0][0], &Ymm0[0], 16);
        std::memcpy(&S.avx_high[0][0], &Ymm0[4], 16);
        std::memcpy(&S.xmm.sse.data[1][0], &Ymm1[0], 16);
        std::memcpy(&S.avx_high[1][0], &Ymm1[4], 16);
        S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ArrA);
        S.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(OutD);
        S.gregs[FEXCore::X86State::REG_RCX] = N;

        Env.Run(MixedRIP);

        CHECK(*OutD == ExpSum);
        CHECK(Env.GetTop() == 0);
        float OutYmm0[8] {};
        std::memcpy(&OutYmm0[0], &S.xmm.sse.data[0][0], 16);
        std::memcpy(&OutYmm0[4], &S.avx_high[0][0], 16);
        for (size_t i = 0; i < 8; ++i) {
          CHECK(OutYmm0[i] == static_cast<float>(i) + static_cast<float>(N) * 1.5f);
        }
      }
    }
  }
}

TEST_CASE("X87StackOptCrossBlock - Nested unrolled inner x87 loop with read-only LICM constant preserves outer pinned st1") {
  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87MultiBlockExecEnv Env(Is64Bit, ReducedPrecision, /*EnableAVX=*/false);

        // Place float constant K on a dedicated read-only page inside CodeMem (within rel32/disp32 reach).
        constexpr size_t KPageOffset = 4096;
        const uint64_t KPageAddr = reinterpret_cast<uint64_t>(Env.CodeMem + KPageOffset);
        const float KVal = 2.5f;
        std::memcpy(Env.CodeMem + KPageOffset, &KVal, sizeof(KVal));
        Env.SyscallHandler.ReadOnlyStart = KPageAddr;
        Env.SyscallHandler.ReadOnlyEnd = KPageAddr + 4096;

        // Build nested loop:
        //   pre: fld dword [rax]             ; push bias onto st0 (becomes st1 inside px)
        //   row: mov ecx, ebx                ; width
        //   px:  fld dword [rsi]             ; st0 = in[i], st1 = bias
        //        fmul dword [K]              ; LICM-hoisted read-only constant load
        //        fadd st0, st1               ; reads outer-loop pinned st1
        //        fstp dword [rdi]            ; out[i] = in[i] * K + bias
        //        add rsi/esi, 4
        //        add rdi/edi, 4
        //        dec rcx/ecx
        //        jnz px
        //        dec rdx/edx
        //        jnz row
        //   post: fstp qword [rax + 8]       ; store surviving st0 = bias
        //         jmp StopRIP
        const uint64_t CodeBase = reinterpret_cast<uint64_t>(Env.CodeMem);
        CodeBuilder B;
        B.Emit({0xD9, 0x00}); // fld dword [rax/eax]
        const size_t RowPos = B.Pos();
        B.Emit({0x89, 0xD9}); // mov ecx, ebx
        const size_t PxPos = B.Pos();
        B.Emit({0xD9, 0x06}); // fld dword [rsi/esi]
        B.Emit({0xD8, 0x0D}); // fmul dword [rip+rel32] (64-bit) / [disp32] (32-bit)
        if (Is64Bit) {
          const uint64_t NextInstRIP = CodeBase + B.Pos() + 4;
          const int64_t Rel = static_cast<int64_t>(KPageAddr) - static_cast<int64_t>(NextInstRIP);
          REQUIRE(Rel >= INT32_MIN);
          REQUIRE(Rel <= INT32_MAX);
          B.EmitImm32(static_cast<uint32_t>(static_cast<int32_t>(Rel)));
        } else {
          B.EmitImm32(static_cast<uint32_t>(KPageAddr));
        }
        B.Emit({0xD8, 0xC1}); // fadd st0, st1
        B.Emit({0xD9, 0x1F}); // fstp dword [rdi/edi]
        if (Is64Bit) {
          B.Emit({0x48, 0x83, 0xC6, 0x04}); // add rsi, 4
          B.Emit({0x48, 0x83, 0xC7, 0x04}); // add rdi, 4
          B.Emit({0x48, 0xFF, 0xC9});       // dec rcx
        } else {
          B.Emit({0x83, 0xC6, 0x04}); // add esi, 4
          B.Emit({0x83, 0xC7, 0x04}); // add edi, 4
          B.Emit({0x49});             // dec ecx
        }
        B.EmitJcc8Back(0x75, PxPos); // jnz px
        if (Is64Bit) {
          B.Emit({0x48, 0xFF, 0xCA}); // dec rdx
        } else {
          B.Emit({0x4A}); // dec edx
        }
        B.EmitJcc8Back(0x75, RowPos); // jnz row
        B.Emit({0xDD, 0x58, 0x08});   // fstp qword [rax/eax + 8]
        B.Emit({0xC3});               // ret
        const uint64_t NestedRIP = Env.EmitCode(0, B.Bytes);

        constexpr size_t Rows = 4;
        constexpr size_t Width = 12; // >= 4 so inner loop executes Unrolled + Epilogue
        constexpr size_t Total = Rows * Width;
        auto* InF = reinterpret_cast<float*>(Env.DataMem + 0);
        auto* OutF = reinterpret_cast<float*>(Env.DataMem + 1024);
        auto* BiasArea = Env.DataMem + 2048;
        const float BiasVal = 100.0f;
        std::memcpy(BiasArea, &BiasVal, sizeof(BiasVal));
        double FinalBias = 0.0;
        std::memcpy(BiasArea + 8, &FinalBias, sizeof(FinalBias));
        for (size_t i = 0; i < Total; ++i) {
          InF[i] = static_cast<float>(i + 1) * 0.5f;
          OutF[i] = -1.0f;
        }

        Env.ResetState(0, 0x00);
        auto& S = Env.Thread->CurrentFrame->State;
        S.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(BiasArea);
        S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(InF);
        S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(OutF);
        S.gregs[FEXCore::X86State::REG_RDX] = Rows;
        S.gregs[FEXCore::X86State::REG_RBX] = Width;
        Env.Run(NestedRIP);

        std::memcpy(&FinalBias, BiasArea + 8, sizeof(FinalBias));
        CHECK(FinalBias == static_cast<double>(BiasVal));
        CHECK(Env.GetTop() == 0);
        CHECK(Env.GetFTW() == 0x00);
        for (size_t i = 0; i < Total; ++i) {
          const float Expected = static_cast<float>(static_cast<double>(InF[i]) * static_cast<double>(KVal) + static_cast<double>(BiasVal));
          CHECK(OutF[i] == Expected);
        }
      }
    }
  }
}

TEST_CASE("X87StackOptCrossBlock - Zero-trip while-loop with body write-before-read preserves pre-loop pinned slot") {
  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87MultiBlockExecEnv Env(Is64Bit, ReducedPrecision, /*EnableAVX=*/false);

        // Models: x = a[0]; while (n--) { x = a[1]; if (flag) { ++cnt; x += x; } } return x;
        //   fld qword [rdi/edi]        ; st0 = a[0]
        //   jmp 1f
        // 2:
        //   fld qword [rdi/edi + 8]    ; st0 = a[1], st1 = prev
        //   fstp st1                   ; overwrites old st0 before reading it
        //   test ecx, ecx
        //   jz 3f
        //   add r8d/eax, 1
        //   fadd st0, st0              ; reads st0 inside loop -> st0 pinned
        // 3:
        //   dec edx
        // 1:
        //   test edx, edx
        //   jnz 2b
        //   fstp qword [rsi/esi]       ; post-loop exit block reads pinned st0
        //   ret
        CodeBuilder B;
        B.Emit({0xDD, 0x07}); // fld qword [rdi/edi]
        const size_t JmpCheck = B.EmitJcc8Placeholder(0xEB);
        const size_t BodyPos = B.Pos();
        B.Emit({0xDD, 0x47, 0x08}); // fld qword [rdi/edi + 8]
        B.Emit({0xDD, 0xD9});       // fstp st1
        B.Emit({0x85, 0xC9});       // test ecx, ecx
        const size_t JzStep = B.EmitJcc8Placeholder(0x74);
        if (Is64Bit) {
          B.Emit({0x41, 0x83, 0xC0, 0x01}); // add r8d, 1
        } else {
          B.Emit({0x83, 0xC0, 0x01}); // add eax, 1
        }
        B.Emit({0xD8, 0xC0}); // fadd st0, st0
        const size_t StepPos = B.Pos();
        B.PatchRel8(JzStep, StepPos);
        B.Emit({0xFF, 0xCA}); // dec edx
        const size_t CheckPos = B.Pos();
        B.PatchRel8(JmpCheck, CheckPos);
        B.Emit({0x85, 0xD2});          // test edx, edx
        B.EmitJcc8Back(0x75, BodyPos); // jnz 2b
        B.Emit({0xDD, 0x1E});          // fstp qword [rsi/esi]
        B.Emit({0xC3});                // ret
        const uint64_t ZeroTripRIP = Env.EmitCode(0, B.Bytes);

        auto* ArrA = reinterpret_cast<double*>(Env.DataMem + 0);
        auto* OutD = reinterpret_cast<double*>(Env.DataMem + 256);
        ArrA[0] = 13.75;
        ArrA[1] = -4.25;

        for (uint32_t N : {0U, 1U, 3U}) {
          for (uint32_t Flag : {0U, 1U}) {
            for (uint8_t InitTop : {uint8_t {0}, uint8_t {1}, uint8_t {3}, uint8_t {7}}) {
              Env.ResetState(InitTop, 0x00);
              Env.SeedSentinelMM();
              *OutD = -999.0;
              auto& S = Env.Thread->CurrentFrame->State;
              S.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(ArrA);
              S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(OutD);
              S.gregs[FEXCore::X86State::REG_RDX] = N;
              S.gregs[FEXCore::X86State::REG_RCX] = Flag;
              S.gregs[FEXCore::X86State::REG_R8] = 0;
              S.gregs[FEXCore::X86State::REG_RAX] = 0;

              Env.Run(ZeroTripRIP);

              const double Expected = (N == 0) ? ArrA[0] : (Flag ? (ArrA[1] + ArrA[1]) : ArrA[1]);
              CHECK(*OutD == Expected);
              CHECK(Env.GetTop() == InitTop);
              CHECK(Env.GetFTW() == 0x00);
              const uint64_t Counter = Is64Bit ? S.gregs[FEXCore::X86State::REG_R8] : S.gregs[FEXCore::X86State::REG_RAX];
              CHECK(Counter == (Flag ? N : 0U));
            }
          }
        }
      }
    }
  }
}

TEST_CASE("X87StackOptCrossBlock - Headerless x87 SCC loop from truncated switch jump table terminates") {
  for (bool Is64Bit : {true, false}) {
    for (bool ReducedPrecision : {true, false}) {
      DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " F64=" << ReducedPrecision) {
        X87MultiBlockExecEnv Env(Is64Bit, ReducedPrecision, /*EnableAVX=*/false);

        constexpr size_t NumCases = 4;
        constexpr size_t TablePageOffset = 4096;
        const uint64_t TableAddr = reinterpret_cast<uint64_t>(Env.CodeMem + TablePageOffset);
        Env.SyscallHandler.ReadOnlyStart = TableAddr;
        Env.SyscallHandler.ReadOnlyEnd = TableAddr + 4096;

        // Lay out Case0..Case3 in ascending address order so BlocksToDecode.PopMin()
        // decodes Case0's x87 self-loop first and hits MaxInst inside Case2 before Case3.
        CodeBuilder Case0B;
        const size_t LoopPos = Case0B.Pos();
        Case0B.Emit({0xDD, 0x06}); // fld qword [rsi/esi]
        Case0B.Emit({0xDE, 0xC1}); // faddp st1, st0
        EmitDecReg(Case0B, Is64Bit, 1);
        Case0B.EmitJcc8Back(0x75, LoopPos); // jnz .loop
        Case0B.Emit({0xC3});                // ret
        const uint64_t Case0RIP = Env.EmitCode(1, Case0B.Bytes);

        fextl::vector<uint8_t> PadCase(8, 0x90);
        PadCase.back() = 0xC3; // 7x nop + ret
        const uint64_t Case1RIP = Env.EmitCode(2, PadCase);
        const uint64_t Case2RIP = Env.EmitCode(3, PadCase);
        const uint64_t Case3RIP = Env.EmitCode(4, {0xC3});

        const std::array<uint64_t, NumCases> Targets = {Case0RIP, Case1RIP, Case2RIP, Case3RIP};
        if (Is64Bit) {
          std::memcpy(Env.CodeMem + TablePageOffset, Targets.data(), sizeof(Targets));
        } else {
          std::array<uint32_t, NumCases> Targets32 {};
          for (size_t i = 0; i < NumCases; ++i) {
            Targets32[i] = static_cast<uint32_t>(Targets[i]);
          }
          std::memcpy(Env.CodeMem + TablePageOffset, Targets32.data(), sizeof(Targets32));
        }

        const uint64_t CodeBase = reinterpret_cast<uint64_t>(Env.CodeMem);
        CodeBuilder EntryB;
        EntryB.Emit({0x83, 0xE0, 0x03}); // and eax, 3
        size_t JmpOff = 0;
        if (Is64Bit) {
          EntryB.Emit({0x48, 0x8D, 0x15}); // lea rdx, [rip + rel32]
          const uint64_t AfterLea = CodeBase + EntryB.Pos() + 4;
          const int64_t Rel = static_cast<int64_t>(TableAddr) - static_cast<int64_t>(AfterLea);
          REQUIRE(Rel >= INT32_MIN);
          REQUIRE(Rel <= INT32_MAX);
          EntryB.EmitImm32(static_cast<uint32_t>(static_cast<int32_t>(Rel)));
          JmpOff = EntryB.Pos();
          EntryB.Emit({0xFF, 0x24, 0xC2}); // jmp qword [rdx + rax*8]
        } else {
          JmpOff = EntryB.Pos();
          EntryB.Emit({0xFF, 0x24, 0x85}); // jmp dword [eax*4 + TableAddr32]
          EntryB.EmitImm32(static_cast<uint32_t>(TableAddr));
        }
        const uint64_t EntryRIP = Env.EmitCode(0, EntryB.Bytes);
        const uint64_t JmpPC = EntryRIP + JmpOff;

        // Compile with UnitKind::Whole and MaxInst=20: TryDiscoverSwitchJumpTable queues all 4 cases,
        // Case0's x87 self-loop decodes, and MaxInst truncates before Case3. JUMPAbsoluteOp falls back
        // to ExitFunction, leaving Case0 in CurrentIR as an unreachable x87 SCC with Headers.empty().
        Env.Impl()->CompileRIPCount(Env.Thread, EntryRIP, /*MaxInst=*/20);

        const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
        REQUIRE(Decoded != nullptr);
        REQUIRE(Decoded->SwitchTables.contains(JmpPC));
        bool HasCase0 = false;
        bool HasCase3 = false;
        for (const auto& Block : Decoded->Blocks) {
          HasCase0 |= (Block.Entry == Case0RIP);
          HasCase3 |= (Block.Entry == Case3RIP);
        }
        REQUIRE(HasCase0);
        REQUIRE_FALSE(HasCase3);

        // Execute through the fallback jump into Case0 and confirm architectural x87 results.
        auto* AddVal = reinterpret_cast<double*>(Env.DataMem + 0);
        *AddVal = 2.5;
        Env.ResetState(0, 0x01);
        Env.SetSTFromDouble(0, 0, 10.0);
        auto& S = Env.Thread->CurrentFrame->State;
        S.gregs[FEXCore::X86State::REG_RAX] = 0;
        S.gregs[FEXCore::X86State::REG_RCX] = 3;
        S.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(AddVal);

        Env.Run(EntryRIP);

        CHECK(Env.GetSTAsDouble(0) == 17.5);
        CHECK(Env.GetTop() == 0);
        CHECK(Env.GetFTW() == 0x01);
      }
    }
  }
}
#endif
