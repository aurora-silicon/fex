// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/BitSet.h"
#include "Common/HostFeatures.h"
#include "Common/SoftFloat.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IntrusiveIRList.h"
#include "Interface/IR/RegisterAllocationData.h"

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

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

#if defined(VIXL_DISASSEMBLER) || defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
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
    return {0, UINT64_MAX, false};
  }
};

size_t GetAlignedSize(size_t MinBytes) {
  const long RawPage = ::sysconf(_SC_PAGESIZE);
  const size_t PageSize = (RawPage > 0) ? static_cast<size_t>(RawPage) : 4096U;
  return ((MinBytes + PageSize - 1) / PageSize) * PageSize;
}

#ifdef VIXL_DISASSEMBLER
struct X87DisasmEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  size_t CodeBufSize {};
  DisasmCapture Capture;

  X87DisasmEnv(bool ReducedPrecision, bool EnableCSSC = false, bool Hot = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (Hot) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    }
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
    HostFeatures.SupportsCSSC = EnableCSSC;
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
    CSGDT->L = 1;
    CSGDT->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    CodeBufSize = GetAlignedSize(8192);
    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~X87DisasmEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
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

size_t CountSubstr(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    if (std::string_view(Line).find(Needle) != std::string_view::npos) {
      ++Count;
    }
  }
  return Count;
}
#endif

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
#ifdef VIXL_SIMULATOR
// VIXL simulator only supports ties-to-even (RNE) FPCR rounding (see MiscOps.cpp SetRoundingMode).
constexpr bool kReducedSupportsDynamicRounding = false;
#else
constexpr bool kReducedSupportsDynamicRounding = true;
#endif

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

uint8_t RotL8(uint8_t V, uint8_t Shift) {
  Shift &= 7;
  return static_cast<uint8_t>((V << Shift) | (V >> ((8 - Shift) & 7)));
}

struct X87ExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  size_t CodeSize {};
  size_t DataSize {};
  uint64_t StopRIP {};
  bool ReducedPrecision {true};

  X87ExecEnv(bool ReducedPrecision_, std::optional<bool> OverrideCSSC = std::nullopt, std::optional<bool> SingleBlock = std::nullopt)
    : ReducedPrecision(ReducedPrecision_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, SingleBlock.value_or(false) ? "0" : "1");
    if (SingleBlock.has_value()) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, "0");
    }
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
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    Features.SVEVectorLengthInBytes = 0;
#ifdef VIXL_SIMULATOR
    Features.SupportsFlagM = true;
    Features.SupportsFlagM2 = true;
    Features.SupportsAPFLG = false;
    if (OverrideCSSC.has_value()) {
      Features.SupportsCSSC = *OverrideCSSC;
    }
#else
    if (OverrideCSSC.has_value() && !*OverrideCSSC) {
      Features.SupportsCSSC = false;
    }
#endif

    CodeSize = GetAlignedSize(64 * 1024);
    DataSize = GetAlignedSize(16 * 1024);
    CodeMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~X87ExecEnv() {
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
      FEXCore::Allocator::munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataMem, DataSize);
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

  void ResetState(uint8_t Top = 0, uint8_t FTW = 0, uint16_t FCW = 0x037F) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(State.mm, 0, sizeof(State.mm));
    std::memset(State.flags, 0, sizeof(State.flags));
    State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] = 1;
    State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = Top & 7;
    State.AbridgedFTW = FTW;
    State.FCW = FCW;

    const uint64_t SP = reinterpret_cast<uint64_t>(DataMem + 8192);
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    State.gregs[FEXCore::X86State::REG_RSP] = SP;
    State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(DataMem);
    State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(DataMem + 256);
    State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(DataMem + 512);
    State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(DataMem + 768);
  }

  void SetSlotDouble(uint8_t PhysSlot, double Val) {
    auto& State = Thread->CurrentFrame->State;
    const uint64_t Bits = std::bit_cast<uint64_t>(Val);
    if (ReducedPrecision) {
      State.mm[PhysSlot & 7][0] = Bits;
      State.mm[PhysSlot & 7][1] = 0;
    } else {
      const Ext80 E = DoubleBitsToExt80(Bits);
      State.mm[PhysSlot & 7][0] = E.Mantissa;
      State.mm[PhysSlot & 7][1] = E.SignExp;
    }
  }

  void Run(uint64_t EntryRIP) {
    auto& State = Thread->CurrentFrame->State;
    State.rip = EntryRIP;
    CTX->ExecuteThread(Thread);
    REQUIRE(State.gregs[FEXCore::X86State::REG_RSP] == reinterpret_cast<uint64_t>(DataMem + 8192 + sizeof(StopRIP)));
  }
};
#endif
} // namespace
#endif

#ifdef VIXL_DISASSEMBLER
TEST_CASE("X87FpuStackOpt: repeated fst/fstp caches conversion", "[X87FpuStackOpt][Codegen]") {
  // 1) F64 double-precision sum stored 3 times as float32 caches the single fcvt s, d.
  const fextl::vector<uint8_t> CodeF64 = {
    0xDD, 0x07,       // fld qword [rdi]
    0xDC, 0x06,       // fadd qword [rsi]
    0xD9, 0x12,       // fst dword [rdx]
    0xD9, 0x52, 0x04, // fst dword [rdx+4]
    0xD9, 0x5A, 0x08, // fstp dword [rdx+8]
    0xC3,             // ret
  };
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile(CodeF64);
    CHECK(CountSubstr(Lines, "fcvt s") == 1);
  }

  // 2) Single-op float32 sum stored 3 times narrows to 1 fadd s with zero fcvts and shares it via StoreCvtCache.
  const fextl::vector<uint8_t> CodeF32 = {
    0xD9, 0x07,       // fld dword [rdi]
    0xD8, 0x06,       // fadd dword [rsi]
    0xD9, 0x12,       // fst dword [rdx]
    0xD9, 0x52, 0x04, // fst dword [rdx+4]
    0xD9, 0x5A, 0x08, // fstp dword [rdx+8]
    0xC3,             // ret
  };
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile(CodeF32);
    CHECK(CountSubstr(Lines, "fcvt ") == 0);
    CHECK(CountSubstr(Lines, "fadd s") == 1);
  }
  {
    X87DisasmEnv Env(false);
    const auto Lines = Env.Compile(CodeF32);
    // 2x F80CVTTo + 1x F80Add + 1x cached F80CVT (instead of 3x F80CVT).
    CHECK(CountSubstr(Lines, "blr ") == 4);
  }

  // 3) Pure 80-bit load + 3x float32 stores emits only 1 F80CVT runtime call.
  const fextl::vector<uint8_t> Pure80 = {
    0xDB, 0x2F,       // fld tword [rdi]
    0xD9, 0x12,       // fst dword [rdx]
    0xD9, 0x52, 0x04, // fst dword [rdx+4]
    0xD9, 0x5A, 0x08, // fstp dword [rdx+8]
    0xC3,             // ret
  };
  {
    X87DisasmEnv Env(false);
    const auto Lines = Env.Compile(Pure80);
    CHECK(CountSubstr(Lines, "blr ") == 1);
  }

  // 4) Mid-block fldcw between two fst dword stores invalidates StoreCvtCache (2x fcvt s).
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({
      0xDD,
      0x07, // fld qword [rdi]
      0xD9,
      0x12, // fst dword [rdx]
      0xD9,
      0x2E, // fldcw [rsi]
      0xD9,
      0x5A,
      0x04, // fstp dword [rdx+4]
      0xC3,
    });
    CHECK(CountSubstr(Lines, "fcvt s") == 2);
  }
}

TEST_CASE("X87FpuStackOpt: exact binary32 leaf narrowing, fcmp narrowing, and fninit packed zero", "[X87FpuStackOpt][Codegen]") {
  // 1) All 5 single-op binary32 leaf patterns narrow to scalar S-reg ops with zero fcvts.
  {
    X87DisasmEnv Env(true);
    // fld dword [rdi]; fadd dword [rsi]; fstp dword [rdx];
    // fld dword [rdi]; fsub dword [rsi]; fstp dword [rdx+4];
    // fld dword [rdi]; fmul dword [rsi]; fstp dword [rdx+8];
    // fld dword [rdi]; fdiv dword [rsi]; fstp dword [rdx+12];
    // fld dword [rdi]; fsqrt;            fstp dword [rdx+16]; ret
    const auto Lines = Env.Compile({
      0xD9, 0x07, 0xD8, 0x06, 0xD9, 0x1A,       // +
      0xD9, 0x07, 0xD8, 0x26, 0xD9, 0x5A, 0x04, // -
      0xD9, 0x07, 0xD8, 0x0E, 0xD9, 0x5A, 0x08, // *
      0xD9, 0x07, 0xD8, 0x36, 0xD9, 0x5A, 0x0C, // /
      0xD9, 0x07, 0xD9, 0xFA, 0xD9, 0x5A, 0x10, // sqrt
      0xC3,
    });
    CHECK(CountSubstr(Lines, "fcvt ") == 0);
    CHECK(CountSubstr(Lines, "fadd s") == 1);
    CHECK(CountSubstr(Lines, "fsub s") == 1);
    CHECK(CountSubstr(Lines, "fmul s") == 1);
    CHECK(CountSubstr(Lines, "fdiv s") == 1);
    CHECK(CountSubstr(Lines, "fsqrt s") == 1);
  }

  // 2) Chained 2-op (a - b) * c MUST NOT narrow, preserving 64-bit intermediate precision.
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({
      0xD9,
      0x07, // fld dword [rdi]
      0xD8,
      0x26, // fsub dword [rsi]
      0xD8,
      0x09, // fmul dword [rcx]
      0xD9,
      0x1A, // fstp dword [rdx]
      0xC3,
    });
    CHECK(CountSubstr(Lines, "fsub d") == 1);
    CHECK(CountSubstr(Lines, "fmul d") == 1);
    CHECK(CountSubstr(Lines, "fcvt s") == 1);
  }

  // 2b) Mid-block fldcw between fadd dword and fstp dword MUST NOT narrow (rounding mode changed).
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({
      0xD9,
      0x07, // fld dword [rdi]
      0xD8,
      0x06, // fadd dword [rsi]
      0xD9,
      0x29, // fldcw [rcx]
      0xD9,
      0x1A, // fstp dword [rdx]
      0xC3,
    });
    CHECK(CountSubstr(Lines, "fadd d") == 1);
    CHECK(CountSubstr(Lines, "fcvt s") == 1);
  }

  // 3) Exact binary32 comparison narrowing: fld dword; fcomp dword -> fcmp s, s with zero fcvts.
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({
      0xD9,
      0x07, // fld dword [rdi]
      0xD8,
      0x1E, // fcomp dword [rsi]
      0xC3,
    });
    CHECK(CountSubstr(Lines, "fcvt ") == 0);
    CHECK(CountSubstr(Lines, "fcmp s") == 1);
  }

  // 4) fninit clears C0..C3/TOP/B in one 64-bit zero store at #1048.
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({0xDB, 0xE3, 0xC3}); // fninit; ret
    CHECK(CountSubstr(Lines, "str xzr, [x28, #1048]") == 1);
    CHECK(CountSubstr(Lines, "#1050") == 0);
    CHECK(CountSubstr(Lines, "#1051") == 0);
    CHECK(CountSubstr(Lines, "#1054") == 0);
  }
}

TEST_CASE("X87FpuStackOpt: fldz and fld1 exact constant store fast paths", "[X87FpuStackOpt][Codegen]") {
  // fldz; fstp dword [rdi]; fld1; fstp dword [rdi+4]; fldz; fstp qword [rdi+8]; fld1; fstp qword [rdi+16]; ret
  const fextl::vector<uint8_t> Code = {
    0xD9, 0xEE,       // fldz
    0xD9, 0x1F,       // fstp dword [rdi]
    0xD9, 0xE8,       // fld1
    0xD9, 0x5F, 0x04, // fstp dword [rdi+4]
    0xD9, 0xEE,       // fldz
    0xDD, 0x5F, 0x08, // fstp qword [rdi+8]
    0xD9, 0xE8,       // fld1
    0xDD, 0x5F, 0x10, // fstp qword [rdi+16]
    0xC3,             // ret
  };

  for (bool Reduced : {true, false}) {
    X87DisasmEnv Env(Reduced);
    const auto Lines = Env.Compile(Code);
    CHECK(CountSubstr(Lines, "str wzr,") == 1);
    CHECK(CountSubstr(Lines, "str xzr,") == 1);
    CHECK(CountSubstr(Lines, "fcvt ") == 0);
    CHECK(CountSubstr(Lines, "blr ") == 0);
  }
}

TEST_CASE("X87FpuStackOpt: fcmovcc st0, st0 is eliminated", "[X87FpuStackOpt][Codegen]") {
  // All 8 fcmov* st0, st0 encodings followed by ret.
  const fextl::vector<uint8_t> Code = {
    0xDA, 0xC0, // fcmovb st0, st0
    0xDA, 0xC8, // fcmove st0, st0
    0xDA, 0xD0, // fcmovbe st0, st0
    0xDA, 0xD8, // fcmovu st0, st0
    0xDB, 0xC0, // fcmovnb st0, st0
    0xDB, 0xC8, // fcmovne st0, st0
    0xDB, 0xD0, // fcmovnbe st0, st0
    0xDB, 0xD8, // fcmovnu st0, st0
    0xC3,       // ret
  };

  for (bool Reduced : {true, false}) {
    X87DisasmEnv Env(Reduced);
    const auto Lines = Env.Compile(Code);
    CHECK(CountSubstr(Lines, "fcsel ") == 0);
    CHECK(CountSubstr(Lines, "bsl ") == 0);
    CHECK(CountSubstr(Lines, "#1056") == 0);
  }
}

TEST_CASE("X87FpuStackOpt: FSW reconstruction paths, F80 split-store offset, scalar FISTF64, and fxch cache", "[X87FpuStackOpt][Codegen]") {
  // 1a) Post-fninit fnstsw knows TOP (from OP_INITSTACK) and C0..C3 == 0:
  //     - When IE is also known zero (fninit; fnstsw, and Reduced fninit; fld dword; fnstsw),
  //       FSW folds to an immediate constant with zero IE/TOP loads and zero lsl #11.
  //     - In 80-bit mode, fld dword [rdi] can raise IE on SNaN, so IE is loaded and ORed
  //       with constant (7 << 11) = 0x3800 with zero TOP load and zero lsl #11.
  for (bool Reduced : {true, false}) {
    X87DisasmEnv Env(Reduced);
    for (const fextl::vector<uint8_t>& Seq : {
           fextl::vector<uint8_t> {0xDB, 0xE3, 0xDF, 0xE0, 0xC3}, // fninit; fnstsw ax; ret
           fextl::vector<uint8_t> {0xDB, 0xE3, 0xDD, 0x3F, 0xC3}, // fninit; fnstsw [rdi]; ret
         }) {
      const auto Lines = Env.Compile(Seq);
      CHECK(CountSubstr(Lines, "mul ") == 0);
      CHECK(CountSubstr(Lines, "ldrb ") == 0);
      CHECK(CountSubstr(Lines, "lsl #11") == 0);
    }

    const auto LinesFldSw = Env.Compile({0xDB, 0xE3, 0xD9, 0x07, 0xDF, 0xE0, 0xDD, 0xD8, 0xC3}); // fninit; fld dword [rdi]; fnstsw ax; fstp st0; ret
    CHECK(CountSubstr(LinesFldSw, "mul ") == 0);
    CHECK(CountSubstr(LinesFldSw, "lsl #11") == 0);
    CHECK(CountSubstr(LinesFldSw, "#1051]") == 0);
    size_t LoadIECount = 0;
    for (const auto& Line : LinesFldSw) {
      if (std::string_view(Line).find("ldrb ") != std::string_view::npos && std::string_view(Line).find("#1040]") != std::string_view::npos) {
        ++LoadIECount;
      }
    }
    if (Reduced) {
      CHECK(LoadIECount == 0);
    } else {
      CHECK(LoadIECount == 1);
      CHECK(CountSubstr(LinesFldSw, "#0x3800") == 1);
    }
  }

  // 1b) Post-ftst, post-fcom, and standalone fnstsw (live C0..C3) keep lsl #11 first and merge IE
  //     at the end; standalone fnstsw overlaps the uncached IE load with the C0..C3 shift-OR chain,
  //     while post-ftst/post-fcom fnstsw forwards the just-stored IE value directly without reloading it.
  auto CheckLatencyHidingFSW = [](const fextl::vector<fextl::string>& Lines, bool ExpectC1, bool ExpectIeLoad) {
    CHECK(CountSubstr(Lines, "mul ") == 0);
    constexpr size_t kNotFound = ~size_t {0};
    size_t OrrLsl11Count = 0;
    size_t Lsl11Idx = kNotFound;
    size_t OrrC0Idx = kNotFound;
    size_t OrrC1Idx = kNotFound;
    size_t OrrC2Idx = kNotFound;
    size_t OrrC3Idx = kNotFound;
    size_t IeLoadIdx = kNotFound;
    size_t IeOrrIdx = kNotFound;

    for (size_t i = 0; i < Lines.size(); ++i) {
      const std::string_view SV(Lines[i]);
      if (SV.find("orr ") != std::string_view::npos && SV.find("lsl #11") != std::string_view::npos) {
        ++OrrLsl11Count;
      }
      if (SV.find("lsl ") != std::string_view::npos && SV.find("#11") != std::string_view::npos && SV.find("orr ") == std::string_view::npos) {
        Lsl11Idx = i;
      }
      if (SV.find("orr ") != std::string_view::npos && SV.find("lsl #8") != std::string_view::npos) {
        OrrC0Idx = i;
      }
      if (SV.find("orr ") != std::string_view::npos && SV.find("lsl #9") != std::string_view::npos) {
        OrrC1Idx = i;
      }
      if (SV.find("orr ") != std::string_view::npos && SV.find("lsl #10") != std::string_view::npos) {
        OrrC2Idx = i;
      }
      if (SV.find("orr ") != std::string_view::npos && SV.find("lsl #14") != std::string_view::npos) {
        OrrC3Idx = i;
      }
      if (OrrC3Idx != kNotFound && i > OrrC3Idx) {
        if (IeLoadIdx == kNotFound && SV.find("ldrb ") != std::string_view::npos && SV.find("#1040]") != std::string_view::npos) {
          IeLoadIdx = i;
        } else if ((!ExpectIeLoad || IeLoadIdx != kNotFound) && IeOrrIdx == kNotFound && SV.find("orr ") != std::string_view::npos &&
                   SV.find("lsl ") == std::string_view::npos) {
          IeOrrIdx = i;
        }
      }
    }

    CHECK(OrrLsl11Count == 0);
    REQUIRE(Lsl11Idx != kNotFound);
    REQUIRE(OrrC0Idx != kNotFound);
    REQUIRE(OrrC2Idx != kNotFound);
    REQUIRE(OrrC3Idx != kNotFound);
    REQUIRE(IeOrrIdx != kNotFound);
    CHECK(Lsl11Idx < OrrC0Idx);
    if (ExpectC1) {
      REQUIRE(OrrC1Idx != kNotFound);
      CHECK(OrrC0Idx < OrrC1Idx);
      CHECK(OrrC1Idx < OrrC2Idx);
    } else {
      CHECK(OrrC1Idx == kNotFound);
      CHECK(OrrC0Idx < OrrC2Idx);
    }
    CHECK(OrrC2Idx < OrrC3Idx);
    if (ExpectIeLoad) {
      REQUIRE(IeLoadIdx != kNotFound);
      CHECK(OrrC3Idx < IeLoadIdx);
      CHECK(IeLoadIdx < IeOrrIdx);
    } else {
      CHECK(IeLoadIdx == kNotFound);
      CHECK(OrrC3Idx < IeOrrIdx);
    }
  };

  for (bool Reduced : {true, false}) {
    X87DisasmEnv Env(Reduced);
    // Post-ftst fnstsw ax (C1 known zero after ftst; C0/C2/C3 live; F80 mode forwards ftst's IE store).
    CheckLatencyHidingFSW(Env.Compile({0xD9, 0x07, 0xD9, 0xE4, 0xDF, 0xE0, 0xC3}), false, Reduced);
    // Post-fcom fnstsw ax (C1 known zero after fcom; C0/C2/C3 live; F80 mode forwards fcom's IE store).
    CheckLatencyHidingFSW(Env.Compile({0xDD, 0x07, 0xDC, 0x16, 0xDF, 0xE0, 0xC3}), false, Reduced);
    // Standalone fnstsw [rdi] (all C0..C3 live; uncached IE load overlaps shift-OR chain).
    CheckLatencyHidingFSW(Env.Compile({0xDD, 0x3F, 0xC3}), true, true);
  }

  // 2) fstp tword [rdi+10] folds 10+8 = #18 directly into strh without an extra base+10 add.
  {
    X87DisasmEnv Env(false);
    const auto Lines = Env.Compile({0xDB, 0x7F, 0x0A, 0xC3}); // fstp tword [rdi+10]; ret
    CHECK(CountSubstr(Lines, "#18") >= 1);
    CHECK(CountSubstr(Lines, "#0xa") == 0);
  }

  // 3) FISTF64 64-bit emits scalar fcvtzs d, d instead of 128-bit vector fcvtzs v.2d, v.2d.
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({0xDF, 0x3F, 0xC3}); // fistp qword [rdi]; ret
    CHECK(CountSubstr(Lines, "fcvtzs d") == 1);
    CHECK(CountSubstr(Lines, "fcvtzs v") == 0);
  }

  // 4) Round-trip fxch skips redundant mm[] writebacks via ContextValueCache.
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({
      0xD9,
      0xC9, // fxch st1
      0xDD,
      0x17, // fst qword [rdi]
      0xD9,
      0xC9, // fxch st1
      0xC3, // ret
    });
    CHECK(CountSubstr(Lines, "str d2, [x") + CountSubstr(Lines, "str d3, [x") <= 1);
    // Specifically verify zero stores back to CPUState::mm[] (offset #1056).
    CHECK(CountSubstr(Lines, "str d") == 1);
  }

  // 5) Mixed valid+invalid AbridgedFTW update packs both masks into one 64-bit shift (lsr #40).
  {
    X87DisasmEnv Env(true);
    // ffree st2; ffree st5; fld qword [rdi]; fld qword [rsi]; ret
    const auto Lines = Env.Compile({
      0xDD,
      0xC2, // ffree st2
      0xDD,
      0xC5, // ffree st5
      0xDD,
      0x07, // fld qword [rdi]
      0xDD,
      0x06, // fld qword [rsi]
      0xC3, // ret
    });
    CHECK(CountSubstr(Lines, "lsr #40") == 1);
  }
}
#endif

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
TEST_CASE("X87FpuStackOpt: repeated fst/fstp, fldcw rounding invalidation, and sNaN/fnclex IE", "[X87FpuStackOpt][Exec]") {
  // 1) Repeated fst/fstp + fld st0 + fxch interleaving with finite, -0.0, +Inf, -Inf, qNaN.
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // fld qword [rdi]; fld qword [rsi]; fst dword [rdx]; fxch st1; fst dword [rdx+4];
    // fxch st1; fstp dword [rdx+8]; fld st0; fstp dword [rdx+12]; fstp dword [rdx+16]; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0xDD, 0x07,       // fld qword [rdi]
                                           0xDD, 0x06,       // fld qword [rsi]
                                           0xD9, 0x12,       // fst dword [rdx]
                                           0xD9, 0xC9,       // fxch st1
                                           0xD9, 0x52, 0x04, // fst dword [rdx+4]
                                           0xD9, 0xC9,       // fxch st1
                                           0xD9, 0x5A, 0x08, // fstp dword [rdx+8]
                                           0xD9, 0xC0,       // fld st0
                                           0xD9, 0x5A, 0x0C, // fstp dword [rdx+12]
                                           0xD9, 0x5A, 0x10, // fstp dword [rdx+16]
                                           0xC3,             // ret
                                         });

    const std::array<std::pair<double, double>, 5> Cases = {{
      {1.5, -2.25},
      {-0.0, +0.0},
      {std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()},
      {std::numeric_limits<double>::quiet_NaN(), 3.141592653589793},
      {1.0 + 1e-7, -1.0 - 1e-7},
    }};

    for (const auto& [A, B] : Cases) {
      Env.ResetState(0, 0, 0x037F);
      std::memcpy(Env.DataMem, &A, sizeof(A));
      std::memcpy(Env.DataMem + 256, &B, sizeof(B));
      Env.Run(Rip);

      uint32_t Out[5] {};
      std::memcpy(Out, Env.DataMem + 512, sizeof(Out));
      const uint32_t ExpA = std::bit_cast<uint32_t>(static_cast<float>(A));
      const uint32_t ExpB = std::bit_cast<uint32_t>(static_cast<float>(B));

      if (std::isnan(B)) {
        CHECK(std::isnan(std::bit_cast<float>(Out[0])));
        CHECK(Out[0] == Out[2]);
      } else {
        CHECK(Out[0] == ExpB);
        CHECK(Out[2] == ExpB);
      }
      if (std::isnan(A)) {
        CHECK(std::isnan(std::bit_cast<float>(Out[1])));
        CHECK(Out[1] == Out[3]);
        CHECK(Out[1] == Out[4]);
      } else {
        CHECK(Out[1] == ExpA);
        CHECK(Out[3] == ExpA);
        CHECK(Out[4] == ExpA);
      }
    }
  }

  // 2) fldcw changing rounding mode mid-block invalidates StoreCvtCache.
  for (bool Reduced : {true, false}) {
    if (Reduced && !kReducedSupportsDynamicRounding) {
      continue;
    }
    X87ExecEnv Env(Reduced);
    // fld qword [rdi]; fldcw [rsi]; fst dword [rdx]; fldcw [rsi+2]; fst dword [rdx+4]; fldcw [rsi+4]; fstp dword [rdx+8]; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0xDD, 0x07,       // fld qword [rdi]
                                           0xD9, 0x2E,       // fldcw [rsi]
                                           0xD9, 0x12,       // fst dword [rdx]
                                           0xD9, 0x6E, 0x02, // fldcw [rsi+2]
                                           0xD9, 0x52, 0x04, // fst dword [rdx+4]
                                           0xD9, 0x6E, 0x04, // fldcw [rsi+4]
                                           0xD9, 0x5A, 0x08, // fstp dword [rdx+8]
                                           0xC3,             // ret
                                         });

    Env.ResetState(0, 0, 0x037F);
    const double Val = 1.0 + 1e-7; // Strictly between 0x3F800000 and 0x3F800001 in float32.
    std::memcpy(Env.DataMem, &Val, sizeof(Val));
    const uint16_t FCWs[3] = {
      0x037F, // RNE
      0x077F, // RDN (-inf)
      0x0B7F, // RUP (+inf)
    };
    std::memcpy(Env.DataMem + 256, FCWs, sizeof(FCWs));
    Env.Run(Rip);

    uint32_t Out[3] {};
    std::memcpy(Out, Env.DataMem + 512, sizeof(Out));
    CHECK(Out[0] == 0x3F80'0001U); // RNE rounds up (1e-7 > 0.5 ULP = 5.96e-8)
    CHECK(Out[1] == 0x3F80'0000U); // RDN rounds down
    CHECK(Out[2] == 0x3F80'0001U); // RUP rounds up
  }

  // 3) 80-bit sNaN + fnclex + second fst must re-raise IE=1 (proving fnclex invalidates StoreCvtCache).
  {
    X87ExecEnv Env(false);
    const uint64_t RipWithClex = Env.EmitCode(0, {
                                                   0xDB,
                                                   0x2F, // fld tword [rdi]
                                                   0xD9,
                                                   0x12, // fst dword [rdx]
                                                   0xDB,
                                                   0xE2, // fnclex
                                                   0xD9,
                                                   0x5A,
                                                   0x04, // fstp dword [rdx+4]
                                                   0xC3, // ret
                                                 });
    const uint64_t RipNoClex = Env.EmitCode(1, {
                                                 0xDB,
                                                 0x2F, // fld tword [rdi]
                                                 0xD9,
                                                 0x12, // fst dword [rdx]
                                                 0xD9,
                                                 0x5A,
                                                 0x04, // fstp dword [rdx+4]
                                                 0xC3, // ret
                                               });

    // 80-bit signaling NaN: exp=0x7FFF, bit 63=1 (integer bit), bit 62=0 (signaling), payload=1.
    const uint64_t SNaNMant = (1ULL << 63) | 1ULL;
    const uint16_t SNaNExp = 0x7FFFU;

    Env.ResetState(0, 0, 0x037F);
    std::memcpy(Env.DataMem, &SNaNMant, 8);
    std::memcpy(Env.DataMem + 8, &SNaNExp, 2);
    Env.Run(RipWithClex);
    CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == 1);
    uint32_t Out0 = 0, Out1 = 0;
    std::memcpy(&Out0, Env.DataMem + 512, 4);
    std::memcpy(&Out1, Env.DataMem + 516, 4);
    CHECK(std::isnan(std::bit_cast<float>(Out0)));
    CHECK(Out0 == Out1);

    Env.ResetState(0, 0, 0x037F);
    std::memcpy(Env.DataMem, &SNaNMant, 8);
    std::memcpy(Env.DataMem + 8, &SNaNExp, 2);
    Env.Run(RipNoClex);
    CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == 1);
    std::memcpy(&Out0, Env.DataMem + 512, 4);
    std::memcpy(&Out1, Env.DataMem + 516, 4);
    CHECK(std::isnan(std::bit_cast<float>(Out0)));
    CHECK(Out0 == Out1);
  }
}

TEST_CASE("X87FpuStackOpt: exact constant stores (fldz/fld1) and inexact fldpi under all rounding modes", "[X87FpuStackOpt][Exec]") {
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // fldcw [rsi];
    // fldz; fstp dword [rdx+0]; fldz; fstp qword [rdx+8]; fldz; fstp tword [rdx+16];
    // fld1; fstp dword [rdx+32]; fld1; fstp qword [rdx+40]; fld1; fstp tword [rdx+48];
    // fldpi; fstp dword [rdx+64]; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0xD9, 0x2E,       // fldcw [rsi]
                                           0xD9, 0xEE,       // fldz
                                           0xD9, 0x1A,       // fstp dword [rdx]
                                           0xD9, 0xEE,       // fldz
                                           0xDD, 0x5A, 0x08, // fstp qword [rdx+8]
                                           0xD9, 0xEE,       // fldz
                                           0xDB, 0x7A, 0x10, // fstp tword [rdx+16]
                                           0xD9, 0xE8,       // fld1
                                           0xD9, 0x5A, 0x20, // fstp dword [rdx+32]
                                           0xD9, 0xE8,       // fld1
                                           0xDD, 0x5A, 0x28, // fstp qword [rdx+40]
                                           0xD9, 0xE8,       // fld1
                                           0xDB, 0x7A, 0x30, // fstp tword [rdx+48]
                                           0xD9, 0xEB,       // fldpi
                                           0xD9, 0x5A, 0x40, // fstp dword [rdx+64]
                                           0xC3,             // ret
                                         });

    const std::array<std::pair<uint16_t, uint32_t>, 4> RoundModes = {{
      {0x037F, 0x4049'0FDBU}, // RNE: pi rounds up to 0x40490FDB
      {0x077F, 0x4049'0FDAU}, // RDN: pi rounds down to 0x40490FDA
      {0x0B7F, 0x4049'0FDBU}, // RUP: pi rounds up to 0x40490FDB
      {0x0F7F, 0x4049'0FDAU}, // RTZ: pi truncates to 0x40490FDA
    }};

    for (const auto& [FCW, ExpPi32] : RoundModes) {
      Env.ResetState(0, 0, 0x037F);
      std::memset(Env.DataMem + 512, 0xAA, 128);
      std::memcpy(Env.DataMem + 256, &FCW, sizeof(FCW));
      Env.Run(Rip);

      uint32_t Z32 = 1, One32 = 0, Pi32 = 0;
      uint64_t Z64 = 1, One64 = 0, Z80Mant = 1, One80Mant = 0;
      uint16_t Z80Exp = 1, One80Exp = 0;
      std::memcpy(&Z32, Env.DataMem + 512 + 0, 4);
      std::memcpy(&Z64, Env.DataMem + 512 + 8, 8);
      std::memcpy(&Z80Mant, Env.DataMem + 512 + 16, 8);
      std::memcpy(&Z80Exp, Env.DataMem + 512 + 24, 2);
      std::memcpy(&One32, Env.DataMem + 512 + 32, 4);
      std::memcpy(&One64, Env.DataMem + 512 + 40, 8);
      std::memcpy(&One80Mant, Env.DataMem + 512 + 48, 8);
      std::memcpy(&One80Exp, Env.DataMem + 512 + 56, 2);
      std::memcpy(&Pi32, Env.DataMem + 512 + 64, 4);

      CHECK(Z32 == 0x0000'0000U);
      CHECK(Z64 == 0x0000'0000'0000'0000ULL);
      CHECK(Z80Mant == 0ULL);
      CHECK(Z80Exp == 0U);
      CHECK(One32 == 0x3F80'0000U);
      CHECK(One64 == 0x3FF0'0000'0000'0000ULL);
      CHECK(One80Mant == 0x8000'0000'0000'0000ULL);
      CHECK(One80Exp == 0x3FFFU);
      if (!Reduced || kReducedSupportsDynamicRounding || FCW == 0x037F) {
        CHECK(Pi32 == ExpPi32);
      }
    }
  }
}

TEST_CASE("X87FpuStackOpt: 64-bit packed EmitFTWUpdate across all TOP wraparounds", "[X87FpuStackOpt][Exec]") {
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // ffree st2; ffree st5; fld qword [rdi]; fld qword [rsi]; ret
    // Relative to initial TOP: invalidates slots (TOP+2)&7 and (TOP+5)&7;
    // pushes twice -> new TOP = (TOP - 2) & 7, valid slots at (TOP-1)&7 and (TOP-2)&7.
    const uint64_t Rip = Env.EmitCode(0, {
                                           0xDD,
                                           0xC2, // ffree st2
                                           0xDD,
                                           0xC5, // ffree st5
                                           0xDD,
                                           0x07, // fld qword [rdi]
                                           0xDD,
                                           0x06, // fld qword [rsi]
                                           0xC3, // ret
                                         });

    const double A = 1.25;
    const double B = -2.5;
    std::memcpy(Env.DataMem, &A, sizeof(A));
    std::memcpy(Env.DataMem + 256, &B, sizeof(B));

    for (uint8_t StartTop = 0; StartTop < 8; ++StartTop) {
      for (uint8_t InitFTW : {uint8_t {0x00}, uint8_t {0xFF}, uint8_t {0xA5}, uint8_t {0x5A}}) {
        Env.ResetState(StartTop, InitFTW, 0x037F);
        Env.Run(Rip);

        const uint8_t ExpTop = static_cast<uint8_t>((StartTop - 2) & 7);
        // After ffree st2, st5, push, push:
        // In final TOP frame (ExpTop = StartTop - 2):
        //   valid bits: 0, 1  (mask 0x03)
        //   invalid bits: 4, 7 (since original +2 is now +4, original +5 is now +7 -> mask 0x90)
        const uint8_t ExpFTW = static_cast<uint8_t>((InitFTW | RotL8(0x03, ExpTop)) & ~RotL8(0x90, ExpTop));
        CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == ExpTop);
        CHECK(Env.Thread->CurrentFrame->State.AbridgedFTW == ExpFTW);
      }
    }
  }
}

TEST_CASE("X87FpuStackOpt: ContextValueCache fxch round-trip and mid-block sync", "[X87FpuStackOpt][Exec]") {
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // 1) Pure round-trip fxch (no mid-block sync): mm[] untouched, st(0)/st(1) preserved.
    const uint64_t RipRoundTrip = Env.EmitCode(0, {
                                                    0xD9,
                                                    0xC9, // fxch st1
                                                    0xDD,
                                                    0x12, // fst qword [rdx]
                                                    0xD9,
                                                    0xC9, // fxch st1
                                                    0xC3, // ret
                                                  });
    // 2) fxch + mid-block fnstsw [rcx] (flushes swapped mm[] to memory!) + second fxch (must write back!).
    const uint64_t RipMidSync = Env.EmitCode(1, {
                                                  0xD9,
                                                  0xC9, // fxch st1
                                                  0xDD,
                                                  0x39, // fnstsw [rcx]
                                                  0xD9,
                                                  0xC9, // fxch st1
                                                  0xC3, // ret
                                                });

    for (uint8_t StartTop = 0; StartTop < 8; ++StartTop) {
      const uint8_t Slot0 = StartTop & 7;
      const uint8_t Slot1 = (StartTop + 1) & 7;
      const uint8_t InitFTW = static_cast<uint8_t>((1U << Slot0) | (1U << Slot1));

      Env.ResetState(StartTop, InitFTW, 0x037F);
      Env.SetSlotDouble(Slot0, 11.5);
      Env.SetSlotDouble(Slot1, -23.25);
      const uint64_t Orig0Lo = Env.Thread->CurrentFrame->State.mm[Slot0][0];
      const uint64_t Orig0Hi = Env.Thread->CurrentFrame->State.mm[Slot0][1];
      const uint64_t Orig1Lo = Env.Thread->CurrentFrame->State.mm[Slot1][0];
      const uint64_t Orig1Hi = Env.Thread->CurrentFrame->State.mm[Slot1][1];

      Env.Run(RipRoundTrip);
      double Stored = 0.0;
      std::memcpy(&Stored, Env.DataMem + 512, sizeof(Stored));
      CHECK(Stored == -23.25);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot0][0] == Orig0Lo);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot0][1] == Orig0Hi);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot1][0] == Orig1Lo);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot1][1] == Orig1Hi);

      // Now test mid-block sync: mm[Slot0] and mm[Slot1] must be restored after the second fxch!
      Env.ResetState(StartTop, InitFTW, 0x037F);
      Env.SetSlotDouble(Slot0, 11.5);
      Env.SetSlotDouble(Slot1, -23.25);
      Env.Run(RipMidSync);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot0][0] == Orig0Lo);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot0][1] == Orig0Hi);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot1][0] == Orig1Lo);
      CHECK(Env.Thread->CurrentFrame->State.mm[Slot1][1] == Orig1Hi);
    }
  }
}

TEST_CASE("X87FpuStackOpt: fcmovcc st0, st0 preserves value, signed zero, NaN, and flags", "[X87FpuStackOpt][Exec]") {
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // cmp rdi, rsi; all 8 fcmov* st0, st0; pushfq; pop rax; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0x48, 0x39, 0xF7, // cmp rdi, rsi
                                           0xDA, 0xC0,       // fcmovb st0, st0
                                           0xDA, 0xC8,       // fcmove st0, st0
                                           0xDA, 0xD0,       // fcmovbe st0, st0
                                           0xDA, 0xD8,       // fcmovu st0, st0
                                           0xDB, 0xC0,       // fcmovnb st0, st0
                                           0xDB, 0xC8,       // fcmovne st0, st0
                                           0xDB, 0xD0,       // fcmovnbe st0, st0
                                           0xDB, 0xD8,       // fcmovnu st0, st0
                                           0x9C,             // pushfq
                                           0x58,             // pop rax
                                           0xC3,             // ret
                                         });

    for (double Val : {-0.0, 42.5, std::numeric_limits<double>::quiet_NaN()}) {
      Env.ResetState(3, 0x08, 0x037F);
      Env.SetSlotDouble(3, Val);
      const uint64_t OrigLo = Env.Thread->CurrentFrame->State.mm[3][0];
      const uint64_t OrigHi = Env.Thread->CurrentFrame->State.mm[3][1];
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 2;
      Env.Run(Rip);

      CHECK(Env.Thread->CurrentFrame->State.mm[3][0] == OrigLo);
      CHECK(Env.Thread->CurrentFrame->State.mm[3][1] == OrigHi);
      CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 3);
      CHECK(Env.Thread->CurrentFrame->State.AbridgedFTW == 0x08);
      const uint64_t RFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK((RFlags & 0x01ULL) != 0); // CF=1 (1 < 2)
      CHECK((RFlags & 0x40ULL) == 0); // ZF=0
      CHECK((RFlags & 0x80ULL) != 0); // SF=1
    }
  }
}

TEST_CASE("X87FpuStackOpt: 80-bit FILD exact values and live RFLAGS preservation", "[X87FpuStackOpt][Exec]") {
  fextl::vector<bool> CSSCModes = {false};
#ifdef VIXL_SIMULATOR
  CSSCModes.push_back(true);
#else
  if (FEX::FetchHostFeatures(true).SupportsCSSC) {
    CSSCModes.push_back(true);
  }
#endif

  auto ExpectedExt80 = [](int64_t V) -> Ext80 {
    if (V == 0) {
      return {0, 0};
    }
    const bool Neg = V < 0;
    const uint64_t Mag = Neg ? (0ULL - static_cast<uint64_t>(V)) : static_cast<uint64_t>(V);
    const int Shift = std::countl_zero(Mag);
    const uint64_t Mant = Mag << Shift;
    const uint16_t Exp = static_cast<uint16_t>((0x3FFF + 63 - Shift) | (Neg ? 0x8000U : 0U));
    return {Mant, Exp};
  };

  for (bool UseCSSC : CSSCModes) {
    X87ExecEnv Env(false, UseCSSC);
    // Preserve live RFLAGS across fild word/dword/qword [rdi] and store result to [rdx].
    const uint64_t Rip16 = Env.EmitCode(0, {
                                             0x48,
                                             0x39,
                                             0xCE, // cmp rsi, rcx
                                             0xDF,
                                             0x07, // fild word [rdi]
                                             0xDB,
                                             0x3A, // fstp tword [rdx]
                                             0x9C, // pushfq
                                             0x58, // pop rax
                                             0xC3, // ret
                                           });
    const uint64_t Rip32 = Env.EmitCode(1, {
                                             0x48,
                                             0x39,
                                             0xCE, // cmp rsi, rcx
                                             0xDB,
                                             0x07, // fild dword [rdi]
                                             0xDB,
                                             0x3A, // fstp tword [rdx]
                                             0x9C, // pushfq
                                             0x58, // pop rax
                                             0xC3, // ret
                                           });
    const uint64_t Rip64 = Env.EmitCode(2, {
                                             0x48,
                                             0x39,
                                             0xCE, // cmp rsi, rcx
                                             0xDF,
                                             0x2F, // fild qword [rdi]
                                             0xDB,
                                             0x3A, // fstp tword [rdx]
                                             0x9C, // pushfq
                                             0x58, // pop rax
                                             0xC3, // ret
                                           });

    for (int16_t V :
         {int16_t {0}, int16_t {1}, int16_t {-1}, int16_t {12345}, std::numeric_limits<int16_t>::min(), std::numeric_limits<int16_t>::max()}) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &V, sizeof(V));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 10;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 20; // CF=1, SF=1, ZF=0
      Env.Run(Rip16);
      Ext80 Got {};
      std::memcpy(&Got.Mantissa, Env.DataMem + 512, 8);
      std::memcpy(&Got.SignExp, Env.DataMem + 520, 2);
      const Ext80 Exp = ExpectedExt80(V);
      CHECK(Got.Mantissa == Exp.Mantissa);
      CHECK(Got.SignExp == Exp.SignExp);
      const uint64_t RFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK((RFlags & 0xC1ULL) == 0x81ULL); // SF=1, ZF=0, CF=1
    }

    for (int32_t V : {0, 1, -1, 0x12345678, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()}) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &V, sizeof(V));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 42;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 42; // ZF=1, CF=0, SF=0
      Env.Run(Rip32);
      Ext80 Got {};
      std::memcpy(&Got.Mantissa, Env.DataMem + 512, 8);
      std::memcpy(&Got.SignExp, Env.DataMem + 520, 2);
      const Ext80 Exp = ExpectedExt80(V);
      CHECK(Got.Mantissa == Exp.Mantissa);
      CHECK(Got.SignExp == Exp.SignExp);
      const uint64_t RFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK((RFlags & 0xC1ULL) == 0x40ULL); // ZF=1, SF=0, CF=0
    }

    for (int64_t V : {int64_t {0}, int64_t {1}, int64_t {-1}, int64_t {2}, int64_t {-2}, int64_t {(1LL << 62) + 1},
                      int64_t {-(1LL << 62) - 1}, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()}) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &V, sizeof(V));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 10;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 20;
      Env.Run(Rip64);
      Ext80 Got {};
      std::memcpy(&Got.Mantissa, Env.DataMem + 512, 8);
      std::memcpy(&Got.SignExp, Env.DataMem + 520, 2);
      const Ext80 Exp = ExpectedExt80(V);
      CHECK(Got.Mantissa == Exp.Mantissa);
      CHECK(Got.SignExp == Exp.SignExp);
      const uint64_t RFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK((RFlags & 0xC1ULL) == 0x81ULL);
    }
  }
}

TEST_CASE("X87FpuStackOpt: ReconstructFSW and packed ReconstructX87StateFromFSW exhaustive flags", "[X87FpuStackOpt][Exec]") {
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // 1) Standalone fnstsw ax -> mov [rdx], ax; fnstsw [rdx+2]; ret
    const uint64_t RipSwPair = Env.EmitCode(0, {
                                                 0xDF,
                                                 0xE0, // fnstsw ax
                                                 0x66,
                                                 0x89,
                                                 0x02, // mov word [rdx], ax
                                                 0xDD,
                                                 0x7A,
                                                 0x02, // fnstsw word [rdx+2]
                                                 0xC3, // ret
                                               });
    // 2) fnstenv [rdx] + fldenv [rdx] + fnstsw ax (same-block cache invalidation check) + ret
    const uint64_t RipEnvRoundTrip = Env.EmitCode(1, {
                                                       0xD9,
                                                       0x32, // fnstenv [rdx]
                                                       0xD9,
                                                       0xEE, // fldz (changes TOP & C-flags? No, ftst sets C0..C3 in cache!)
                                                       0xD9,
                                                       0xE4, // ftst (sets C0..C3 cached)
                                                       0xDD,
                                                       0xD8, // fstp st0
                                                       0xD9,
                                                       0x22, // fldenv [rdx] (must restore original TOP/C0..C3/IE and invalidate cache!)
                                                       0xDF,
                                                       0xE0, // fnstsw ax
                                                       0xC3, // ret
                                                     });
    // 3) fnsave [rdx] + frstor [rdx] + fnstsw ax + ret
    const uint64_t RipSaveRstor = Env.EmitCode(2, {
                                                    0xDD,
                                                    0x32, // fnsave [rdx]
                                                    0xDD,
                                                    0x22, // frstor [rdx]
                                                    0xDF,
                                                    0xE0, // fnstsw ax
                                                    0xC3, // ret
                                                  });

    // Test all combinations of TOP (0..7) and (C0, C1, C2, C3, IE) with non-zero sentinel bytes in unused flags[44, 45, 47].
    for (uint8_t Top = 0; Top < 8; ++Top) {
      for (uint8_t Mask = 0; Mask < 32; ++Mask) {
        const uint8_t C0 = (Mask >> 0) & 1;
        const uint8_t C1 = (Mask >> 1) & 1;
        const uint8_t C2 = (Mask >> 2) & 1;
        const uint8_t C3 = (Mask >> 3) & 1;
        const uint8_t IE = (Mask >> 4) & 1;
        const uint16_t ExpFSW = static_cast<uint16_t>((Top << 11) | (C0 << 8) | (C1 << 9) | (C2 << 10) | (C3 << 14) | IE);

        Env.ResetState(Top, 0x55, 0x037F);
        auto& Flags = Env.Thread->CurrentFrame->State.flags;
        Flags[FEXCore::X86State::X87FLAG_C0_LOC] = C0;
        Flags[FEXCore::X86State::X87FLAG_C1_LOC] = C1;
        Flags[FEXCore::X86State::X87FLAG_C2_LOC] = C2;
        Flags[FEXCore::X86State::X87FLAG_C3_LOC] = C3;
        Flags[FEXCore::X86State::X87FLAG_IE_LOC] = IE;
        // Poison unused adjacent bytes to prove the 64-bit packed load never depends on them being zero.
        Flags[44] = 0xA5;
        Flags[45] = 0x5A;
        Flags[FEXCore::X86State::X87FLAG_B_LOC] = 0xFF;

        Env.Run(RipSwPair);
        uint16_t SwAx = 0, SwMem = 0;
        std::memcpy(&SwAx, Env.DataMem + 512, 2);
        std::memcpy(&SwMem, Env.DataMem + 514, 2);
        CHECK(SwAx == ExpFSW);
        CHECK(SwMem == ExpFSW);

        // Also test fnstenv + ftst + fldenv + fnstsw ax on a subset covering every bit.
        if (Mask == 0 || Mask == 31 || Mask == (Top & 31) || Mask == ((Top * 7 + 3) & 31)) {
          Env.ResetState(Top, 0x55, 0x037F);
          Flags[FEXCore::X86State::X87FLAG_C0_LOC] = C0;
          Flags[FEXCore::X86State::X87FLAG_C1_LOC] = C1;
          Flags[FEXCore::X86State::X87FLAG_C2_LOC] = C2;
          Flags[FEXCore::X86State::X87FLAG_C3_LOC] = C3;
          Flags[FEXCore::X86State::X87FLAG_IE_LOC] = IE;
          Env.Run(RipEnvRoundTrip);
          CHECK(static_cast<uint16_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == ExpFSW);
          CHECK(Flags[FEXCore::X86State::X87FLAG_TOP_LOC] == Top);
          CHECK(Flags[FEXCore::X86State::X87FLAG_C0_LOC] == C0);
          CHECK(Flags[FEXCore::X86State::X87FLAG_C1_LOC] == C1);
          CHECK(Flags[FEXCore::X86State::X87FLAG_C2_LOC] == C2);
          CHECK(Flags[FEXCore::X86State::X87FLAG_C3_LOC] == C3);
          CHECK(Flags[FEXCore::X86State::X87FLAG_IE_LOC] == IE);

          Env.ResetState(Top, 0x55, 0x037F);
          Flags[FEXCore::X86State::X87FLAG_C0_LOC] = C0;
          Flags[FEXCore::X86State::X87FLAG_C1_LOC] = C1;
          Flags[FEXCore::X86State::X87FLAG_C2_LOC] = C2;
          Flags[FEXCore::X86State::X87FLAG_C3_LOC] = C3;
          Flags[FEXCore::X86State::X87FLAG_IE_LOC] = IE;
          Env.SetSlotDouble(Top, 7.5);
          Env.Run(RipSaveRstor);
          CHECK(static_cast<uint16_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == ExpFSW);
        }
      }
    }
  }
}

TEST_CASE("X87FpuStackOpt: FISTF64 64-bit scalar conversion and F80 split-store constant offsets", "[X87FpuStackOpt][Exec]") {
  // 1) FISTF64 64-bit (fistp qword & fisttp qword) across rounding modes.
  {
    X87ExecEnv Env(true);
    // fldcw [rsi]; fld qword [rdi]; fld st0; fistp qword [rdx]; fisttp qword [rdx+8]; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0xD9,
                                           0x2E, // fldcw [rsi]
                                           0xDD,
                                           0x07, // fld qword [rdi]
                                           0xD9,
                                           0xC0, // fld st0
                                           0xDF,
                                           0x3A, // fistp qword [rdx]
                                           0xDD,
                                           0x4A,
                                           0x08, // fisttp qword [rdx+8]
                                           0xC3, // ret
                                         });

    struct FistCase {
      double Input;
      uint16_t FCW;
      int64_t ExpFistp;
      int64_t ExpFisttp;
    };
    const std::array<FistCase, 7> Cases = {{
      {0.0, 0x037F, 0, 0},
      {-0.0, 0x037F, 0, 0},
      {42.75, 0x037F, 43, 42},
      {-42.75, 0x037F, -43, -42},
      {42.25, 0x0B7F, 43, 42},                                        // RUP
      {-42.25, 0x077F, -43, -42},                                     // RDN
      {12345678901234.5, 0x037F, 12345678901234LL, 12345678901234LL}, // RNE ties to even
    }};

    for (const auto& C : Cases) {
      if (!kReducedSupportsDynamicRounding && C.FCW != 0x037F) {
        continue;
      }
      Env.ResetState();
      std::memcpy(Env.DataMem, &C.Input, sizeof(C.Input));
      std::memcpy(Env.DataMem + 256, &C.FCW, sizeof(C.FCW));
      Env.Run(Rip);
      int64_t OutFistp = 0, OutFisttp = 0;
      std::memcpy(&OutFistp, Env.DataMem + 512, 8);
      std::memcpy(&OutFisttp, Env.DataMem + 520, 8);
      CHECK(OutFistp == C.ExpFistp);
      CHECK(OutFisttp == C.ExpFisttp);
    }
  }

  // 2) F80SplitStore_Helper constant displacement folding: non-overlapping offsets -16, 0, 10, 20, 250.
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // fld qword [rdi]; fld st0; fld st0; fld st0; fld st0;
    // fstp tword [rdx-16]; fstp tword [rdx+0]; fstp tword [rdx+10]; fstp tword [rdx+20]; fstp tword [rdx+250]; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0xDD, 0x07,                         // fld qword [rdi]
                                           0xD9, 0xC0,                         // fld st0
                                           0xD9, 0xC0,                         // fld st0
                                           0xD9, 0xC0,                         // fld st0
                                           0xD9, 0xC0,                         // fld st0
                                           0xDB, 0x7A, 0xF0,                   // fstp tword [rdx - 16]
                                           0xDB, 0x3A,                         // fstp tword [rdx + 0]
                                           0xDB, 0x7A, 0x0A,                   // fstp tword [rdx + 10]
                                           0xDB, 0x7A, 0x14,                   // fstp tword [rdx + 20]
                                           0xDB, 0xBA, 0xFA, 0x00, 0x00, 0x00, // fstp tword [rdx + 250]
                                           0xC3,                               // ret
                                         });

    Env.ResetState();
    const double Val = -13.625;
    std::memcpy(Env.DataMem, &Val, sizeof(Val));
    // Point rdx to DataMem + 528 so [rdx - 16] is DataMem + 512 and does not overlap [rdx + 0].
    uint8_t* Base = Env.DataMem + 528;
    std::memset(Env.DataMem + 512, 0xCC, 320);
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Base);
    Env.Run(Rip);

    const Ext80 Exp = DoubleBitsToExt80(std::bit_cast<uint64_t>(Val));
    for (int Disp : {-16, 0, 10, 20, 250}) {
      Ext80 Got {};
      std::memcpy(&Got.Mantissa, Base + Disp, 8);
      std::memcpy(&Got.SignExp, Base + Disp + 8, 2);
      CHECK(Got.Mantissa == Exp.Mantissa);
      CHECK(Got.SignExp == Exp.SignExp);
    }
  }
}

TEST_CASE("X87FpuStackOpt: exact binary32 leaf narrowing, chained F64 preservation, fcmp, and fninit", "[X87FpuStackOpt][Exec]") {
  // 1) All 5 single-op binary32 leaf ops match double-precision reference across edge cases and all 4 rounding modes.
  {
    X87ExecEnv Env(true);
    // fldcw [rcx];
    // fld dword [rdi]; fadd dword [rsi]; fstp dword [rdx+0];
    // fld dword [rdi]; fsub dword [rsi]; fstp dword [rdx+4];
    // fld dword [rdi]; fmul dword [rsi]; fstp dword [rdx+8];
    // fld dword [rdi]; fdiv dword [rsi]; fstp dword [rdx+12];
    // fld dword [rdi]; fsqrt;            fstp dword [rdx+16]; ret
    const uint64_t RipOps = Env.EmitCode(0, {
                                              0xD9, 0x29,                               // fldcw [rcx]
                                              0xD9, 0x07, 0xD8, 0x06, 0xD9, 0x1A,       // +
                                              0xD9, 0x07, 0xD8, 0x26, 0xD9, 0x5A, 0x04, // -
                                              0xD9, 0x07, 0xD8, 0x0E, 0xD9, 0x5A, 0x08, // *
                                              0xD9, 0x07, 0xD8, 0x36, 0xD9, 0x5A, 0x0C, // /
                                              0xD9, 0x07, 0xD9, 0xFA, 0xD9, 0x5A, 0x10, // sqrt
                                              0xC3,
                                            });

    // Edge cases in RNE: normal, subnormal, FLT_MAX, -0.0/+0.0, +/-Inf, qNaN, sNaN.
    const std::array<std::pair<uint32_t, uint32_t>, 8> RnePairs = {{
      {0x3F80'0000U, 0x3380'0000U}, // 1.0 + 2^-24 (exact midpoint)
      {0x3F80'0001U, 0x3380'0000U}, // (1 + 2^-23) + 2^-24 (ties to even -> up)
      {0x0000'0001U, 0x0000'0003U}, // subnormals
      {0x7F7F'FFFFU, 0x7300'0000U}, // FLT_MAX + 2^103 (overflow midpoint)
      {0x8000'0000U, 0x0000'0000U}, // -0.0 and +0.0
      {0x7F80'0000U, 0x3F80'0000U}, // +Inf and 1.0
      {0x7FC0'1234U, 0x3F80'0000U}, // qNaN with payload
      {0x7F80'0001U, 0x3F80'0000U}, // sNaN -> quieted to 0x7FC00001
    }};

    const uint16_t FCWRne = 0x037F;
    for (const auto& [BitsA, BitsB] : RnePairs) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &BitsA, 4);
      std::memcpy(Env.DataMem + 256, &BitsB, 4);
      std::memcpy(Env.DataMem + 768, &FCWRne, 2);
      Env.Run(RipOps);

      uint32_t Out[5] {};
      std::memcpy(Out, Env.DataMem + 512, sizeof(Out));

      const double DA = static_cast<double>(std::bit_cast<float>(BitsA));
      const double DB = static_cast<double>(std::bit_cast<float>(BitsB));
      const uint32_t Exp[5] = {
        std::bit_cast<uint32_t>(static_cast<float>(DA + DB)),       std::bit_cast<uint32_t>(static_cast<float>(DA - DB)),
        std::bit_cast<uint32_t>(static_cast<float>(DA * DB)),       std::bit_cast<uint32_t>(static_cast<float>(DA / DB)),
        std::bit_cast<uint32_t>(static_cast<float>(std::sqrt(DA))),
      };
      for (int i = 0; i < 5; ++i) {
        if (std::isnan(std::bit_cast<float>(Exp[i]))) {
          CHECK(std::isnan(std::bit_cast<float>(Out[i])));
          if ((BitsA & 0x7F80'0000U) == 0x7F80'0000U && (BitsA & 0x007F'FFFFU) != 0) {
            // Single NaN input preserves sign + quieted payload.
            CHECK(Out[i] == (BitsA | 0x0040'0000U));
          }
        } else {
          CHECK(Out[i] == Exp[i]);
        }
      }
    }

    // Directed rounding modes on 1.0f + 2^-25f (inexact): RNE=0x3F800000, RDN=0x3F800000, RUP=0x3F800001, RTZ=0x3F800000.
    const uint32_t OneBits = 0x3F80'0000U;
    const uint32_t TinyBits = 0x3300'0000U; // 2^-25
    if (kReducedSupportsDynamicRounding) {
      const std::array<std::pair<uint16_t, uint32_t>, 4> ModeExpAdd = {{
        {0x037F, 0x3F80'0000U}, // RNE
        {0x077F, 0x3F80'0000U}, // RDN
        {0x0B7F, 0x3F80'0001U}, // RUP
        {0x0F7F, 0x3F80'0000U}, // RTZ
      }};
      for (const auto& [FCW, ExpAdd] : ModeExpAdd) {
        Env.ResetState();
        std::memcpy(Env.DataMem, &OneBits, 4);
        std::memcpy(Env.DataMem + 256, &TinyBits, 4);
        std::memcpy(Env.DataMem + 768, &FCW, 2);
        Env.Run(RipOps);
        uint32_t GotAdd = 0;
        std::memcpy(&GotAdd, Env.DataMem + 512, 4);
        CHECK(GotAdd == ExpAdd);
      }

      // 2) Mid-block fldcw between fadd and fstp invalidates F32 narrowing (uses new RM for fstp).
      // 1.0f + 2^-25f is exact in double (1.0 + 2^-25), computed under RDN, then fldcw switches to RUP,
      // so fstp dword rounds UP to 0x3F800001 (narrowing under RDN would wrongly yield 0x3F800000).
      const uint64_t RipMidFldcw = Env.EmitCode(1, {
                                                     0xD9,
                                                     0x29, // fldcw [rcx] (RDN)
                                                     0xD9,
                                                     0x07, // fld dword [rdi]
                                                     0xD8,
                                                     0x06, // fadd dword [rsi]
                                                     0xD9,
                                                     0x69,
                                                     0x02, // fldcw [rcx+2] (RUP)
                                                     0xD9,
                                                     0x1A, // fstp dword [rdx]
                                                     0xC3,
                                                   });
      Env.ResetState();
      std::memcpy(Env.DataMem, &OneBits, 4);
      std::memcpy(Env.DataMem + 256, &TinyBits, 4);
      const uint16_t TwoFCW[2] = {0x077F, 0x0B7F};
      std::memcpy(Env.DataMem + 768, TwoFCW, sizeof(TwoFCW));
      Env.Run(RipMidFldcw);
      uint32_t GotMid = 0;
      std::memcpy(&GotMid, Env.DataMem + 512, 4);
      CHECK(GotMid == 0x3F80'0001U);
    }

    // 3) Chained 2-op (a + b) + c MUST retain 64-bit intermediate precision:
    // a = 1.0f, b = 3 * 2^-26 (0x33400000 = 1.5 * 2^-25):
    // in f32: (1 + 3*2^-26) rounds to 1.0, then + 3*2^-26 still rounds to 1.0 (0x3F800000);
    // in f64: 1 + 3*2^-26 + 3*2^-26 = 1 + 3*2^-25 > 1 + 2^-24 -> rounds to 0x3F800001!
    const uint64_t RipChain = Env.EmitCode(2, {
                                                0xD9,
                                                0x07, // fld dword [rdi]
                                                0xD8,
                                                0x06, // fadd dword [rsi]
                                                0xD8,
                                                0x06, // fadd dword [rsi]
                                                0xD9,
                                                0x1A, // fstp dword [rdx]
                                                0xC3,
                                              });
    Env.ResetState();
    const uint32_t ThreeQtrHalfUlp = 0x3340'0000U; // 3 * 2^-26 = 1.5 * 2^-25
    std::memcpy(Env.DataMem, &OneBits, 4);
    std::memcpy(Env.DataMem + 256, &ThreeQtrHalfUlp, 4);
    Env.Run(RipChain);
    uint32_t GotChain = 0;
    std::memcpy(&GotChain, Env.DataMem + 512, 4);
    CHECK(GotChain == 0x3F80'0001U);

    // 4) Narrowed fcomp dword preserves C0/C2/C3 flags for <, ==, >, unordered, and -0.0 == +0.0.
    const uint64_t RipCmp = Env.EmitCode(3, {
                                              0xD9,
                                              0x07, // fld dword [rdi]
                                              0xD8,
                                              0x1E, // fcomp dword [rsi]
                                              0xDF,
                                              0xE0, // fnstsw ax
                                              0xC3,
                                            });
    struct CmpCase {
      uint32_t A, B;
      uint8_t C0, C2, C3;
    };
    const std::array<CmpCase, 5> CmpCases = {{
      {0x3F80'0000U, 0x4000'0000U, 1, 0, 0}, // 1.0 < 2.0
      {0x4000'0000U, 0x3F80'0000U, 0, 0, 0}, // 2.0 > 1.0
      {0x3F80'0000U, 0x3F80'0000U, 0, 0, 1}, // 1.0 == 1.0
      {0x8000'0000U, 0x0000'0000U, 0, 0, 1}, // -0.0 == +0.0
      {0x7FC0'0001U, 0x3F80'0000U, 1, 1, 1}, // NaN unordered
    }};
    for (const auto& C : CmpCases) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &C.A, 4);
      std::memcpy(Env.DataMem + 256, &C.B, 4);
      Env.Run(RipCmp);
      const uint16_t FSW = static_cast<uint16_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]);
      CHECK(((FSW >> 8) & 1U) == C.C0);
      CHECK(((FSW >> 10) & 1U) == C.C2);
      CHECK(((FSW >> 14) & 1U) == C.C3);
    }

    // 5) fninit clears dirty C0/C1/C2/C3/TOP/IE/B/AbridgedFTW and restores FCW = 0x037F.
    const uint64_t RipFninit = Env.EmitCode(4, {
                                                 0xDB,
                                                 0xE3, // fninit
                                                 0xDF,
                                                 0xE0, // fnstsw ax
                                                 0xC3,
                                               });
    Env.ResetState(5, 0xFF, 0x0F7F);
    auto& Flags = Env.Thread->CurrentFrame->State.flags;
    Flags[FEXCore::X86State::X87FLAG_C0_LOC] = 1;
    Flags[FEXCore::X86State::X87FLAG_C1_LOC] = 1;
    Flags[FEXCore::X86State::X87FLAG_C2_LOC] = 1;
    Flags[FEXCore::X86State::X87FLAG_C3_LOC] = 1;
    Flags[FEXCore::X86State::X87FLAG_IE_LOC] = 1;
    Flags[FEXCore::X86State::X87FLAG_B_LOC] = 1;
    Env.Run(RipFninit);
    CHECK(static_cast<uint16_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == 0);
    CHECK(Env.Thread->CurrentFrame->State.FCW == 0x037F);
    CHECK(Env.Thread->CurrentFrame->State.AbridgedFTW == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_C0_LOC] == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_C1_LOC] == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_C2_LOC] == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_C3_LOC] == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_IE_LOC] == 0);
    CHECK(Flags[FEXCore::X86State::X87FLAG_B_LOC] == 0);

    // 6) Post-fninit non-zero TOP path exercises folded IE | (Top << 11) when all C0..C3 are known zero.
    const uint64_t RipFninitPushSw = Env.EmitCode(5, {
                                                       0xDB,
                                                       0xE3, // fninit
                                                       0xD9,
                                                       0x07, // fld dword [rdi] (TOP becomes 7)
                                                       0xDF,
                                                       0xE0, // fnstsw ax
                                                       0xC3,
                                                     });
    Env.ResetState(3, 0xFF, 0x0F7F);
    std::memcpy(Env.DataMem, &OneBits, 4);
    Env.Run(RipFninitPushSw);
    CHECK(static_cast<uint16_t>(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX]) == static_cast<uint16_t>(7U << 11));
    CHECK(Flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 7);
  }
}
#endif

#if defined(VIXL_DISASSEMBLER) || defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
namespace {
fextl::vector<uint8_t> ExchangeLoop(bool AdvanceTop) {
  fextl::vector<uint8_t> Code {0x31, 0xC9}; // xor ecx, ecx
  if (AdvanceTop) {
    Code.insert(Code.end(), {0xD9, 0xF7}); // fincstp
  }
  Code.insert(Code.end(), {0xD9, 0xC9});                         // fxch st(1)
  Code.insert(Code.end(), {0xFF, 0xC1, 0x44, 0x39, 0xC1});       // inc ecx; cmp ecx, r8d
  Code.insert(Code.end(), {0x75, uint8_t(0 - Code.size())});     // jne to loop at offset 2
  Code.insert(Code.end(), {0xDF, 0xE0, 0x0F, 0xAE, 0x07, 0xC3}); // fnstsw ax; fxsave [rdi]; ret
  return Code;
}
} // namespace
#endif

#ifdef VIXL_DISASSEMBLER
TEST_CASE("X87FpuStackOpt: LICM leaves both FXCH slot write-throughs in the loop", "[x87-licm]") {
  for (bool Reduced : {true, false}) {
    X87DisasmEnv Env(Reduced, /*EnableCSSC=*/false, /*Hot=*/true);
    for (bool Advance : {false, true}) {
      CAPTURE(Reduced, Advance);
      const auto Lines = Env.Compile(ExchangeLoop(Advance));
      const auto Back = std::find_if(Lines.begin(), Lines.end(), [](const auto& L) { return L.find("#-0x") != L.npos; });
      REQUIRE(Back != Lines.end());
      const std::string_view Branch = *Back;
      size_t Bytes {};
      REQUIRE(std::from_chars(Branch.data() + Branch.find("#-0x") + 4, Branch.data() + Branch.size(), Bytes, 16).ec == std::errc {});
      REQUIRE(Bytes / 4 <= size_t(Back - Lines.begin()));
      const fextl::vector<fextl::string> Loop(Back - Bytes / 4, Back);
      const auto Top = fextl::fmt::format("[x28, #{}]", offsetof(FEXCore::Core::CPUState, flags) + FEXCore::X86State::X87FLAG_TOP_LOC);
      CAPTURE(Loop.size());
      CHECK(CountSubstr(Loop, Top) == (Advance ? 2 : 0));
      CHECK(CountSubstr(Loop, "lsl #4") == (Advance ? 2 : 0));
      CHECK(CountSubstr(Loop, Reduced ? "str d" : "str q") == 2);
    }
  }
}
#endif

#ifdef VIXL_DISASSEMBLER
TEST_CASE("X87FpuStackOpt: Round-2 codegen (FXTRACT, FILD64, FIST16, const reuse, FCMOVU, FLDCW brackets, known-zero IE)", "[X87FpuStackOpt"
                                                                                                                           "][Codegen]["
                                                                                                                           "Round2]") {
  // 1) X87FXTRACTF64 stays purely in AdvSIMD/FP registers (0 NZCV saves, 0 GPR<->FP moves, 1 scalar scvtf d, d).
  {
    X87DisasmEnv Env(true);
    const auto Lines = Env.Compile({0xDD, 0x07, 0xD9, 0xF4, 0xDD, 0x1E, 0xDD, 0x1A, 0xC3});
    CHECK(CountSubstr(Lines, "mrs ") == 0);
    CHECK(CountSubstr(Lines, "msr ") == 0);
    CHECK(CountSubstr(Lines, "fcsel ") == 0);
    CHECK(CountSubstr(Lines, "ccmp ") == 0);
    CHECK(CountSubstr(Lines, ".d[0]") == 0);
    CHECK(CountSubstr(Lines, "scvtf d") == 1);
    size_t GprScvtf = 0;
    size_t BslFamily = 0;
    for (const auto& Line : Lines) {
      const std::string_view SV(Line);
      if (SV.find("scvtf d") != std::string_view::npos && SV.find(", x") != std::string_view::npos) {
        ++GprScvtf;
      }
      if (SV.find("bsl ") != std::string_view::npos || SV.find("bit ") != std::string_view::npos || SV.find("bif ") != std::string_view::npos) {
        ++BslFamily;
      }
    }
    CHECK(GprScvtf == 0);
    CHECK(BslFamily == 4);
  }

  // 2) FILDF64 (64-bit) and FISTF64 (16-bit) stay in FP registers without GPR crossings.
  {
    X87DisasmEnv Env(true);
    // fild qword [rdi]; fstp qword [rsi]; ret
    const auto FildLines = Env.Compile({0xDF, 0x2F, 0xDD, 0x1E, 0xC3});
    CHECK(CountSubstr(FildLines, "ldr d") == 1);
    CHECK(CountSubstr(FildLines, "scvtf d") == 1);
    for (const auto& Line : FildLines) {
      if (std::string_view(Line).find("scvtf d") != std::string_view::npos) {
        CHECK(std::string_view(Line).find(", x") == std::string_view::npos);
      }
    }

    // fld qword [rdi]; fistp word [rsi]; ret
    const auto FistpLines = Env.Compile({0xDD, 0x07, 0xDF, 0x1E, 0xC3});
    CHECK(CountSubstr(FistpLines, "fcvtzs d") == 1);
    CHECK(CountSubstr(FistpLines, "str h") == 1);
    CHECK(CountSubstr(FistpLines, "fcvtzs x") == 0);
    CHECK(CountSubstr(FistpLines, "fcvtzs w") == 0);
    CHECK(CountSubstr(FistpLines, "strh ") == 0);

    // fld qword [rdi]; fisttp word [rsi]; ret
    const auto FisttpLines = Env.Compile({0xDD, 0x07, 0xDF, 0x0E, 0xC3});
    CHECK(CountSubstr(FisttpLines, "fcvtzs d") == 1);
    CHECK(CountSubstr(FisttpLines, "str h") == 1);
    CHECK(CountSubstr(FisttpLines, "frinti ") == 0);
  }

  // 3) FLDF64_Const reuses identical transcendental constants within a block.
  {
    X87DisasmEnv Env(true);
    // fldpi; fldpi; faddp st1, st0; fstp qword [rdi]; ret
    const auto SameConstLines = Env.Compile({0xD9, 0xEB, 0xD9, 0xEB, 0xDE, 0xC1, 0xDD, 0x1F, 0xC3});
    // fldpi; fldln2; faddp st1, st0; fstp qword [rdi]; ret
    const auto DiffConstLines = Env.Compile({0xD9, 0xEB, 0xD9, 0xED, 0xDE, 0xC1, 0xDD, 0x1F, 0xC3});
    CHECK(CountSubstr(SameConstLines, "fmov d") == 1);
    CHECK(CountSubstr(DiffConstLines, "fmov d") == 2);
  }

  // 4) X87FCMOV (fcmovu/fcmovnu) after fucomi eliminates PF reads & parity trees;
  //    in F64 known-valid mode it lowers to 2 pure-FP fcsels.
  {
    X87DisasmEnv EnvF64(true);
    // fld qword [rdi]; fld qword [rsi]; fucomi st0, st1; fcmovu st0, st1; fstp qword [rdx]; fstp st0; ret
    const auto LinesU = EnvF64.Compile({0xDD, 0x07, 0xDD, 0x06, 0xDB, 0xE9, 0xDA, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    CHECK(CountSubstr(LinesU, "fcsel ") == 2);
    CHECK(CountSubstr(LinesU, "dup ") == 0);
    CHECK(CountSubstr(LinesU, "bsl ") == 0);
    CHECK(CountSubstr(LinesU, "#1032]") == 0);

    // Same with fcmovnu st0, st1.
    const auto LinesNU = EnvF64.Compile({0xDD, 0x07, 0xDD, 0x06, 0xDB, 0xE9, 0xDB, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    CHECK(CountSubstr(LinesNU, "fcsel ") == 2);
    CHECK(CountSubstr(LinesNU, "dup ") == 0);
    CHECK(CountSubstr(LinesNU, "#1032]") == 0);

    // Unknown-entry F64: fucomi st0, st1; fcmovu st0, st1; ret -> no PF read.
    const auto LinesUnknown = EnvF64.Compile({0xDB, 0xE9, 0xDA, 0xD9, 0xC3});
    CHECK(CountSubstr(LinesUnknown, "#1032]") == 0);
    CHECK(CountSubstr(LinesUnknown, "csel ") + CountSubstr(LinesUnknown, "csetm ") >= 2);
  }
  {
    X87DisasmEnv EnvF80(false);
    // 80-bit: fld qword [rdi]; fld qword [rsi]; fucomi st0, st1; fcmovu st0, st1; fstp qword [rdx]; fstp st0; ret
    const auto Lines80 = EnvF80.Compile({0xDD, 0x07, 0xDD, 0x06, 0xDB, 0xE9, 0xDA, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    CHECK(CountSubstr(Lines80, "#1032]") == 0);
    CHECK(CountSubstr(Lines80, "csel ") + CountSubstr(Lines80, "csetm ") >= 2);
  }

  // 5) FLDCW/FSTCW forwarding, caching, and FISTP/FRNDINT rounding-mode bracket elimination.
  {
    X87DisasmEnv Env(true);

    // 5a) GCC ftol bracket (or ah, 0x0c; fistp dword [rsp-8]): 0 mrs/msr fpcr, 0 frinti/frintz, 0 tbz.
    const auto FtolAh = Env.Compile({
      0xD9, 0x7C, 0x24, 0xFC,       // fnstcw [rsp-4]
      0x0F, 0xB7, 0x44, 0x24, 0xFC, // movzx eax, word [rsp-4]
      0x80, 0xCC, 0x0C,             // or ah, 0x0c
      0x66, 0x89, 0x44, 0x24, 0xFE, // mov [rsp-2], ax
      0xD9, 0x6C, 0x24, 0xFE,       // fldcw [rsp-2]
      0xDD, 0x07,                   // fld qword [rdi]
      0xDB, 0x5C, 0x24, 0xF8,       // fistp dword [rsp-8]
      0xD9, 0x6C, 0x24, 0xFC,       // fldcw [rsp-4]
      0xC3,                         // ret
    });
    CHECK(CountSubstr(FtolAh, "fpcr") == 0);
    CHECK(CountSubstr(FtolAh, "frint") == 0);
    CHECK(CountSubstr(FtolAh, "tbz ") == 0);
    CHECK(CountSubstr(FtolAh, "fcvtzs ") == 1);

    // 5a2) Arbitrary-pointer fistp dword [rsi] may alias [rsp-4], so restoring fldcw [rsp-4] keeps
    //      its FPCR write, while known-RTZ opening fldcw [rsp-2] still eliminates Change1 + frint/tbz.
    const auto FtolAliasPtr = Env.Compile({
      0xD9, 0x7C, 0x24, 0xFC,       // fnstcw [rsp-4]
      0x0F, 0xB7, 0x44, 0x24, 0xFC, // movzx eax, word [rsp-4]
      0x80, 0xCC, 0x0C,             // or ah, 0x0c
      0x66, 0x89, 0x44, 0x24, 0xFE, // mov [rsp-2], ax
      0xD9, 0x6C, 0x24, 0xFE,       // fldcw [rsp-2]
      0xDD, 0x07,                   // fld qword [rdi]
      0xDB, 0x1E,                   // fistp dword [rsi]
      0xD9, 0x6C, 0x24, 0xFC,       // fldcw [rsp-4]
      0xC3,                         // ret
    });
    CHECK(CountSubstr(FtolAliasPtr, "msr fpcr") == 1);
    CHECK(CountSubstr(FtolAliasPtr, "frint") == 0);
    CHECK(CountSubstr(FtolAliasPtr, "tbz ") == 0);
    CHECK(CountSubstr(FtolAliasPtr, "fcvtzs ") == 1);

    // 5b) 32-bit `or eax, 0x0c00` + fistp word [rsp-8]: 0 fpcr, 0 frint, scalar fcvtzs d + str h.
    const auto Ftol16 = Env.Compile({
      0xD9, 0x7C, 0x24, 0xFC,       // fnstcw [rsp-4]
      0x0F, 0xB7, 0x44, 0x24, 0xFC, // movzx eax, word [rsp-4]
      0x0D, 0x00, 0x0C, 0x00, 0x00, // or eax, 0x0c00
      0x66, 0x89, 0x44, 0x24, 0xFE, // mov [rsp-2], ax
      0xD9, 0x6C, 0x24, 0xFE,       // fldcw [rsp-2]
      0xDD, 0x07,                   // fld qword [rdi]
      0xDF, 0x5C, 0x24, 0xF8,       // fistp word [rsp-8]
      0xD9, 0x6C, 0x24, 0xFC,       // fldcw [rsp-4]
      0xC3,                         // ret
    });
    CHECK(CountSubstr(Ftol16, "fpcr") == 0);
    CHECK(CountSubstr(Ftol16, "frint") == 0);
    CHECK(CountSubstr(Ftol16, "fcvtzs d") == 1);
    CHECK(CountSubstr(Ftol16, "str h") + CountSubstr(Ftol16, "stur h") == 1);

    // 5c) floor/ceil/nearbyint/trunc via FRNDINT brackets emit single frintm/p/n/z with 0 fpcr & 0 tbz.
    auto CompileFrndintBracket = [&](const fextl::vector<uint8_t>& ModifyAh) {
      fextl::vector<uint8_t> Code = {
        0xD9, 0x7C, 0x24, 0xFC,       // fnstcw [rsp-4]
        0x0F, 0xB7, 0x44, 0x24, 0xFC, // movzx eax, word [rsp-4]
      };
      Code.insert(Code.end(), ModifyAh.begin(), ModifyAh.end());
      const fextl::vector<uint8_t> Tail = {
        0x66, 0x89, 0x44, 0x24, 0xFE, // mov [rsp-2], ax
        0xD9, 0x6C, 0x24, 0xFE,       // fldcw [rsp-2]
        0xDD, 0x07,                   // fld qword [rdi]
        0xD9, 0xFC,                   // frndint
        0xDD, 0x5C, 0x24, 0xF0,       // fstp qword [rsp-16]
        0xD9, 0x6C, 0x24, 0xFC,       // fldcw [rsp-4]
        0xC3,                         // ret
      };
      Code.insert(Code.end(), Tail.begin(), Tail.end());
      return Env.Compile(Code);
    };
    const auto FloorLines = CompileFrndintBracket({0x80, 0xE4, 0xF3, 0x80, 0xCC, 0x04}); // and ah, 0xf3; or ah, 0x04 (RDN)
    CHECK(CountSubstr(FloorLines, "fpcr") == 0);
    CHECK(CountSubstr(FloorLines, "tbz ") == 0);
    CHECK(CountSubstr(FloorLines, "frintm ") == 1);

    const auto CeilLines = CompileFrndintBracket({0x80, 0xE4, 0xF3, 0x80, 0xCC, 0x08}); // and ah, 0xf3; or ah, 0x08 (RUP)
    CHECK(CountSubstr(CeilLines, "fpcr") == 0);
    CHECK(CountSubstr(CeilLines, "tbz ") == 0);
    CHECK(CountSubstr(CeilLines, "frintp ") == 1);

    const auto NearLines = CompileFrndintBracket({0x80, 0xE4, 0xF3}); // and ah, 0xf3 (RNE)
    CHECK(CountSubstr(NearLines, "fpcr") == 0);
    CHECK(CountSubstr(NearLines, "tbz ") == 0);
    CHECK(CountSubstr(NearLines, "frintn ") == 1);

    const auto TruncLines = CompileFrndintBracket({0x80, 0xCC, 0x0C}); // or ah, 0x0c (RTZ)
    CHECK(CountSubstr(TruncLines, "fpcr") == 0);
    CHECK(CountSubstr(TruncLines, "tbz ") == 0);
    CHECK(CountSubstr(TruncLines, "frintz ") == 1);

    // 5d) Back-to-back brackets in one block: 0 fpcr writes across both.
    const auto DoubleBracket = Env.Compile({
      0xD9, 0x7C, 0x24, 0xFC,       // fnstcw [rsp-4]
      0x0F, 0xB7, 0x44, 0x24, 0xFC, // movzx eax, word [rsp-4]
      0x80, 0xCC, 0x0C,             // or ah, 0x0c
      0x66, 0x89, 0x44, 0x24, 0xFE, // mov [rsp-2], ax
      0xD9, 0x6C, 0x24, 0xFE,       // fldcw [rsp-2]
      0xDD, 0x07,                   // fld qword [rdi]
      0xDB, 0x5C, 0x24, 0xF8,       // fistp dword [rsp-8]
      0xD9, 0x6C, 0x24, 0xFC,       // fldcw [rsp-4]
      0xD9, 0x6C, 0x24, 0xFE,       // fldcw [rsp-2]
      0xDD, 0x06,                   // fld qword [rsi]
      0xDB, 0x5C, 0x24, 0xF4,       // fistp dword [rsp-12]
      0xD9, 0x6C, 0x24, 0xFC,       // fldcw [rsp-4]
      0xC3,                         // ret
    });
    CHECK(CountSubstr(DoubleBracket, "fpcr") == 0);
    CHECK(CountSubstr(DoubleBracket, "frint") == 0);

    // 5e) Dynamic-RC restoring bracket avoids both FPCR writes (uses Float_F64ToIWithMode).
    const auto DynBracket = Env.Compile({
      0xD9,
      0x7C,
      0x24,
      0xFC, // fnstcw [rsp-4]
      0xD9,
      0x2E, // fldcw [rsi]
      0xDD,
      0x07, // fld qword [rdi]
      0xDB,
      0x5C,
      0x24,
      0xF8, // fistp dword [rsp-8]
      0xD9,
      0x6C,
      0x24,
      0xFC, // fldcw [rsp-4]
      0xC3, // ret
    });
    CHECK(CountSubstr(DynBracket, "fpcr") == 0);

    // 5f) 3-FLDCW non-restoring chain: final fldcw(RZ) after fninit(RN) -> RZ -> RD MUST still update FPCR,
    //     while both intermediate brackets specialize (0 tbz, direct fcvtzs for RZ, frintm for RD).
    //     Adding an fadd right after fninit keeps fninit's RN live so both fninit and final fldcw(RZ) emit msr fpcr.
    const auto ThreeFldcw = Env.Compile({
      0xDB, 0xE3,                               // fninit (RN)
      0xDD, 0x07,                               // fld qword [rdi]
      0xDC, 0x06,                               // fadd qword [rsi] (consumes RN -> fninit msr fpcr stays)
      0xDD, 0x5C, 0x24, 0xE8,                   // fstp qword [rsp-24]
      0x66, 0xC7, 0x44, 0x24, 0xFC, 0x7F, 0x0F, // mov word [rsp-4], 0x0f7f (RZ)
      0xD9, 0x6C, 0x24, 0xFC,                   // fldcw [rsp-4]
      0xDD, 0x07,                               // fld qword [rdi]
      0xDB, 0x5C, 0x24, 0xF4,                   // fistp dword [rsp-12]
      0x66, 0xC7, 0x44, 0x24, 0xFA, 0x7F, 0x07, // mov word [rsp-6], 0x077f (RD)
      0xD9, 0x6C, 0x24, 0xFA,                   // fldcw [rsp-6]
      0xDD, 0x07,                               // fld qword [rdi]
      0xDB, 0x5C, 0x24, 0xF0,                   // fistp dword [rsp-16]
      0xD9, 0x6C, 0x24, 0xFC,                   // fldcw [rsp-4] (RZ != fninit RN -> must emit msr fpcr!)
      0xC3,                                     // ret
    });
    CHECK(CountSubstr(ThreeFldcw, "msr fpcr") == 2); // fninit(RN) + final fldcw(RZ)
    CHECK(CountSubstr(ThreeFldcw, "tbz ") == 0);
    CHECK(CountSubstr(ThreeFldcw, "frintm ") == 1);
    CHECK(CountSubstr(ThreeFldcw, "frintz ") == 0);

    // 5g) GetCachedFCW elides CPUState::FCW reload on fldcw; fnstcw and fninit; fnstcw.
    const auto FldStcw = Env.Compile({0xD9, 0x2F, 0xD9, 0x3E, 0xC3}); // fldcw [rdi]; fnstcw [rsi]; ret
    CHECK(CountSubstr(FldStcw, "#1200]") == 1);                       // only strh [x28, #1200], no ldrh

    // 5h) Redundant fldcw with matching known RC after fninit + fadd skips second msr fpcr.
    const auto RedundantRM = Env.Compile({
      0xDB, 0xE3,                               // fninit (RC=0)
      0xDD, 0x07,                               // fld qword [rdi]
      0xDC, 0x06,                               // fadd qword [rsi] (consumes host rounding -> fninit msr fpcr stays)
      0xDD, 0x1A,                               // fstp qword [rdx]
      0x66, 0xC7, 0x44, 0x24, 0xFE, 0x7F, 0x03, // mov word [rsp-2], 0x037f (RC=0)
      0xD9, 0x6C, 0x24, 0xFE,                   // fldcw [rsp-2] (matches active RC=0 -> skipped)
      0xC3,                                     // ret
    });
    CHECK(CountSubstr(RedundantRM, "msr fpcr") == 1);
  }

  // 6) Known-zero IE elision on FNCLEX, FCOMI/FTST, and ReconstructFSW.
  {
    X87DisasmEnv EnvF64(true);
    // fninit; fnclex; ret -> fnclex skipped (only 1 store to #1040).
    const auto InitClex = EnvF64.Compile({0xDB, 0xE3, 0xDB, 0xE2, 0xC3});
    CHECK(CountSubstr(InitClex, "#1040]") == 1);

    // fnclex; fld qword [rdi]; fld qword [rsi]; fcompp; fnstsw ax; ret -> 0 loads from #1040.
    const auto ClexFcomSw = EnvF64.Compile({0xDB, 0xE2, 0xDD, 0x07, 0xDD, 0x06, 0xDE, 0xD9, 0xDF, 0xE0, 0xC3});
    size_t LoadIEClex = 0;
    for (const auto& Line : ClexFcomSw) {
      if (std::string_view(Line).find("ldrb ") != std::string_view::npos && std::string_view(Line).find("#1040]") != std::string_view::npos) {
        ++LoadIEClex;
      }
    }
    CHECK(LoadIEClex == 0);
    CHECK(CountSubstr(ClexFcomSw, "#1040]") == 1); // only fnclex's strb wzr
  }
  {
    X87DisasmEnv EnvF80(false);
    // 80-bit: fnclex; fld tword [rdi]; ftst; ret -> ftst stores IE directly (0 ldrb #1040).
    const auto ClexTwordFtst = EnvF80.Compile({0xDB, 0xE2, 0xDB, 0x2F, 0xD9, 0xE4, 0xC3});
    size_t LoadIE = 0;
    for (const auto& Line : ClexTwordFtst) {
      if (std::string_view(Line).find("ldrb ") != std::string_view::npos && std::string_view(Line).find("#1040]") != std::string_view::npos) {
        ++LoadIE;
      }
    }
    CHECK(LoadIE == 0);

    // 80-bit soundness: fnclex; fld dword [rdi]; ftst; ret -> fld dword can raise IE on SNaN,
    // so ftst MUST still load #1040 to preserve sticky IE.
    const auto ClexDwordFtst = EnvF80.Compile({0xDB, 0xE2, 0xD9, 0x07, 0xD9, 0xE4, 0xC3});
    size_t LoadIEDword = 0;
    for (const auto& Line : ClexDwordFtst) {
      if (std::string_view(Line).find("ldrb ") != std::string_view::npos && std::string_view(Line).find("#1040]") != std::string_view::npos) {
        ++LoadIEDword;
      }
    }
    CHECK(LoadIEDword == 1);
  }
}
#endif

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
TEST_CASE("X87FpuStackOpt: LICM preserves live slots, flags and saved x87 state across TOP wrap", "[x87-licm]") {
  for (bool Reduced : {true, false}) {
    // O0 omits mandatory x87 stack lowering. Single-block translation keeps
    // it enabled but cannot form a loop preheader.
    auto Run = [Reduced](bool SingleBlock) {
      X87ExecEnv Env(Reduced, std::nullopt, SingleBlock);
      fextl::vector<std::array<uint8_t, 160>> Snapshots;
      for (bool Advance : {false, true}) {
        const auto Rip = Env.EmitCode(Advance, ExchangeLoop(Advance));
        for (uint8_t Top = 0; Top < 8; ++Top) {
          for (unsigned Count : {1U, 2U, 17U}) {
            for (uint8_t Tags : {0x00, 0x55, 0xFF}) {
              CAPTURE(Reduced, SingleBlock, Advance, Top, Count, Tags);
              Env.ResetState(Top, Tags);
              auto& State = Env.Thread->CurrentFrame->State;
              for (unsigned i = 0; i < 8; ++i) {
                Env.SetSlotDouble(i, 1.25 + i);
              }
              State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = Top & 1;
              State.gregs[FEXCore::X86State::REG_R8] = Count;
              std::memset(Env.DataMem, 0, 512);
              Env.Run(Rip);
              const auto FinalTop = (Top + (Advance ? Count : 0U)) & 7;
              const auto Status = State.gregs[FEXCore::X86State::REG_RAX] & 0xFFFF;
              CHECK(((Status >> 11) & 7) == FinalTop);
              CHECK((Status & 1) == (Top & 1));
              CHECK(State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == FinalTop);
              CHECK(Env.DataMem[4] == State.AbridgedFTW);

              // FXSAVE's control/status/tag bytes and eight x87 slots.
              // Ignore instruction/data pointers and unrelated SIMD state.
              std::array<uint8_t, 160> Saved {};
              std::memcpy(Saved.data(), Env.DataMem, 5);
              std::memcpy(Saved.data() + 32, Env.DataMem + 32, 128);
              Snapshots.push_back(Saved);
            }
          }
        }
      }
      return Snapshots;
    };
    const auto Reference = Run(true);
    const auto Optimized = Run(false);
    REQUIRE(Optimized.size() == Reference.size());
    for (size_t i = 0; i < Reference.size(); ++i) {
      CAPTURE(Reduced, i);
      CHECK(Optimized[i] == Reference[i]);
    }
  }
}

TEST_CASE("X87FpuStackOpt: Round-2 exec differential (FXTRACT, FILD64, FIST16, const reuse, FCMOVU/NU, FLDCW brackets, IE/TOP)", "[X87FpuSt"
                                                                                                                                 "ackOpt]["
                                                                                                                                 "Exec]["
                                                                                                                                 "Round2"
                                                                                                                                 "]") {
  // 1) X87FXTRACTF64 exact bit-for-bit semantics + live RFLAGS preservation.
  {
    X87ExecEnv Env(true);
    // cmp r8, r9; fld qword [rdi]; fxtract; fstp qword [rsi]; fstp qword [rdx]; pushfq; pop rax; ret
    const uint64_t Rip = Env.EmitCode(0, {
                                           0x4D,
                                           0x39,
                                           0xC8, // cmp r8, r9
                                           0xDD,
                                           0x07, // fld qword [rdi]
                                           0xD9,
                                           0xF4, // fxtract
                                           0xDD,
                                           0x1E, // fstp qword [rsi] (sig)
                                           0xDD,
                                           0x1A, // fstp qword [rdx] (exp)
                                           0x9C, // pushfq
                                           0x58, // pop rax
                                           0xC3, // ret
                                         });

    const std::array<uint64_t, 16> Inputs = {
      0x0000'0000'0000'0000ULL, // +0.0
      0x8000'0000'0000'0000ULL, // -0.0
      0x7FF0'0000'0000'0000ULL, // +Inf
      0xFFF0'0000'0000'0000ULL, // -Inf
      0x7FF8'0000'0000'1234ULL, // +qNaN
      0xFFF8'0000'0000'5678ULL, // -qNaN
      0x7FF0'0000'0000'0001ULL, // +sNaN
      0xFFF0'0000'0000'0001ULL, // -sNaN
      0x0000'0000'0000'0001ULL, // +smallest subnormal
      0x8000'0000'0000'0001ULL, // -smallest subnormal
      0x0010'0000'0000'0000ULL, // +DBL_MIN
      0xFFEFFFFFFFFFFFFFULL,    // -DBL_MAX
      0x3FF0'0000'0000'0000ULL, // +1.0
      0xBFF0'0000'0000'0000ULL, // -1.0
      0x400C'0000'0000'0000ULL, // +3.5
      0xBFC0'0000'0000'0000ULL, // -0.125
    };

    for (uint64_t Bits : Inputs) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &Bits, 8);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R8] = 10;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] = 20; // CF=1, SF=1, ZF=0
      Env.Run(Rip);

      uint64_t GotSig = 0, GotExp = 0;
      std::memcpy(&GotSig, Env.DataMem + 256, 8);
      std::memcpy(&GotExp, Env.DataMem + 512, 8);

      const uint64_t Abs = Bits & 0x7FFF'FFFF'FFFF'FFFFULL;
      uint64_t ExpSig = Bits;
      uint64_t ExpExp = Bits;
      if (Abs == 0) {
        ExpExp = 0xFFF0'0000'0000'0000ULL; // -Inf
      } else if (Abs == 0x7FF0'0000'0000'0000ULL) {
        ExpExp = 0x7FF0'0000'0000'0000ULL; // +Inf
      } else if (Abs > 0x7FF0'0000'0000'0000ULL) {
        // NaN: both sig and exp preserve input bits.
      } else {
        ExpSig = (Bits & ~0x7FF0'0000'0000'0000ULL) | 0x3FF0'0000'0000'0000ULL;
        const int64_t Unbiased = static_cast<int64_t>(Abs >> 52) - 1023;
        ExpExp = std::bit_cast<uint64_t>(static_cast<double>(Unbiased));
      }
      CHECK(GotSig == ExpSig);
      CHECK(GotExp == ExpExp);
      const uint64_t RFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX];
      CHECK((RFlags & 0xC1ULL) == 0x81ULL);
    }
  }

  // 2) FILDF64 (64-bit), FISTF64 (16-bit), and FLDF64_Const transcendental reuse.
  {
    X87ExecEnv Env(true);
    const uint64_t RipFild64 = Env.EmitCode(0, {0xDF, 0x2F, 0xDD, 0x1E, 0xC3}); // fild qword [rdi]; fstp qword [rsi]; ret
    const std::array<int64_t, 10> Ints = {
      0,
      1,
      -1,
      42,
      -42,
      (1LL << 53) - 1,
      (1LL << 53),
      (1LL << 53) + 1,
      std::numeric_limits<int64_t>::min(),
      std::numeric_limits<int64_t>::max(),
    };
    for (int64_t V : Ints) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &V, 8);
      Env.Run(RipFild64);
      double Got = 0.0;
      std::memcpy(&Got, Env.DataMem + 256, 8);
      CHECK(std::bit_cast<uint64_t>(Got) == std::bit_cast<uint64_t>(static_cast<double>(V)));
    }

    // fld qword [rdi]; fld st0; fld st0; fist word [rsi]; fistp word [rsi+2]; fisttp word [rsi+4]; fstp qword [rdx]; ret
    const uint64_t RipFist16 = Env.EmitCode(1, {
                                                 0xDD,
                                                 0x07, // fld qword [rdi]
                                                 0xD9,
                                                 0xC0, // fld st0
                                                 0xD9,
                                                 0xC0, // fld st0
                                                 0xDF,
                                                 0x16, // fist word [rsi]
                                                 0xDF,
                                                 0x5E,
                                                 0x02, // fistp word [rsi+2]
                                                 0xDF,
                                                 0x4E,
                                                 0x04, // fisttp word [rsi+4]
                                                 0xDD,
                                                 0x1A, // fstp qword [rdx]
                                                 0xC3, // ret
                                               });
    struct Fist16Case {
      double In;
      int16_t ExpNear;
      int16_t ExpTrunc;
    };
    const std::array<Fist16Case, 10> Fist16Cases = {{
      {0.0, 0, 0},
      {-0.0, 0, 0},
      {1.5, 2, 1},
      {-1.5, -2, -1},
      {2.5, 2, 2},
      {-2.5, -2, -2},
      {32767.0, 32767, 32767},
      {-32768.0, -32768, -32768},
      {100.75, 101, 100},
      {-100.75, -101, -100},
    }};
    for (const auto& C : Fist16Cases) {
      Env.ResetState();
      std::memcpy(Env.DataMem, &C.In, 8);
      Env.Run(RipFist16);
      int16_t Out[3] {};
      double Kept = 0.0;
      std::memcpy(Out, Env.DataMem + 256, sizeof(Out));
      std::memcpy(&Kept, Env.DataMem + 512, 8);
      CHECK(Out[0] == C.ExpNear);
      CHECK(Out[1] == C.ExpNear);
      CHECK(Out[2] == C.ExpTrunc);
      CHECK(std::bit_cast<uint64_t>(Kept) == std::bit_cast<uint64_t>(C.In));
    }

    // All 5 transcendental constants pushed twice each and stored to [rdx + 16*i .. +8].
    const uint64_t RipConsts = Env.EmitCode(2, {
                                                 0xD9, 0xEB, 0xD9, 0xEB, 0xDD, 0x1A, 0xDD, 0x5A, 0x08,       // fldpi x2
                                                 0xD9, 0xE9, 0xD9, 0xE9, 0xDD, 0x5A, 0x10, 0xDD, 0x5A, 0x18, // fldl2t x2
                                                 0xD9, 0xEA, 0xD9, 0xEA, 0xDD, 0x5A, 0x20, 0xDD, 0x5A, 0x28, // fldl2e x2
                                                 0xD9, 0xEC, 0xD9, 0xEC, 0xDD, 0x5A, 0x30, 0xDD, 0x5A, 0x38, // fldlg2 x2
                                                 0xD9, 0xED, 0xD9, 0xED, 0xDD, 0x5A, 0x40, 0xDD, 0x5A, 0x48, // fldln2 x2
                                                 0xC3,
                                               });
    Env.ResetState();
    Env.Run(RipConsts);
    const std::array<uint64_t, 5> ExpConstBits = {
      0x4009'21FB'5444'2D18ULL, // pi
      0x400A'934F'0979'A372ULL, // log2(10)
      0x3FF7'1547'652B'82FEULL, // log2(e)
      0x3FD3'4413'509F'79FFULL, // log10(2)
      0x3FE6'2E42'FEFA'39EFULL, // ln(2)
    };
    for (size_t i = 0; i < 5; ++i) {
      uint64_t A = 0, B = 0;
      std::memcpy(&A, Env.DataMem + 512 + i * 16, 8);
      std::memcpy(&B, Env.DataMem + 512 + i * 16 + 8, 8);
      CHECK(A == ExpConstBits[i]);
      CHECK(B == ExpConstBits[i]);
    }
  }

  // 3) X87FCMOV (fcmovu/fcmovnu) after fucomi (known-valid, unknown-entry, wraparound) + non-FP test fallback.
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // Known-valid: fld qword [rsi] (st1); fld qword [rdi] (st0); fucomi st0, st1; fcmovu/nu st0, st1; fstp qword [rdx]; fstp st0; ret
    const uint64_t RipKnownU = Env.EmitCode(0, {0xDD, 0x06, 0xDD, 0x07, 0xDB, 0xE9, 0xDA, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    const uint64_t RipKnownNU = Env.EmitCode(1, {0xDD, 0x06, 0xDD, 0x07, 0xDB, 0xE9, 0xDB, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    // Unknown-entry: fucomi st0, st1; fcmovu/nu st0, st1; fstp qword [rdx]; fstp st0; ret
    const uint64_t RipUnkU = Env.EmitCode(2, {0xDB, 0xE9, 0xDA, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    const uint64_t RipUnkNU = Env.EmitCode(3, {0xDB, 0xE9, 0xDB, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    // Non-FP PF fallback: test r8d, r8d; fcmovu/nu st0, st1; fstp qword [rdx]; fstp st0; ret
    const uint64_t RipNonFpU = Env.EmitCode(4, {0x45, 0x85, 0xC0, 0xDA, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    const uint64_t RipNonFpNU = Env.EmitCode(5, {0x45, 0x85, 0xC0, 0xDB, 0xD9, 0xDD, 0x1A, 0xDD, 0xD8, 0xC3});
    // 80-bit/F64 fucomi + lahf + test ah, 0x44 + setp al
    const uint64_t RipLahf =
      Env.EmitCode(6, {0xDD, 0x06, 0xDD, 0x07, 0xDB, 0xE9, 0x9F, 0xF6, 0xC4, 0x44, 0x0F, 0x9A, 0xC0, 0xDD, 0xD8, 0xDD, 0xD8, 0xC3});

    const double QNaN = std::numeric_limits<double>::quiet_NaN();
    const double Inf = std::numeric_limits<double>::infinity();
    const std::array<std::pair<double, double>, 7> Pairs = {{
      {1.0, 2.0},   // <
      {2.0, 1.0},   // >
      {3.5, 3.5},   // ==
      {-0.0, +0.0}, // ==
      {Inf, Inf},   // ==
      {QNaN, 7.25}, // unordered
      {7.25, QNaN}, // unordered
    }};

    for (const auto& [A, B] : Pairs) {
      const bool Unordered = std::isnan(A) || std::isnan(B);
      const double ExpU = Unordered ? B : A;
      const double ExpNU = Unordered ? A : B;
      auto CheckSameDouble = [](double Got, double Exp) {
        if (std::isnan(Exp)) {
          CHECK(std::isnan(Got));
        } else {
          CHECK(std::bit_cast<uint64_t>(Got) == std::bit_cast<uint64_t>(Exp));
        }
      };

      // Known-valid
      for (auto [Rip, Exp] : {std::pair {RipKnownU, ExpU}, std::pair {RipKnownNU, ExpNU}}) {
        Env.ResetState(0, 0, 0x037F);
        std::memcpy(Env.DataMem, &A, 8);
        std::memcpy(Env.DataMem + 256, &B, 8);
        Env.Run(Rip);
        double Got = 0.0;
        std::memcpy(&Got, Env.DataMem + 512, 8);
        CheckSameDouble(Got, Exp);
        CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] == 0);
        CHECK(Env.Thread->CurrentFrame->State.AbridgedFTW == 0);
      }

      // Unknown-entry with wraparound TOP=7 (st0=7, st1=0)
      for (auto [Rip, Exp] : {std::pair {RipUnkU, ExpU}, std::pair {RipUnkNU, ExpNU}}) {
        Env.ResetState(7, 0x81, 0x037F);
        Env.SetSlotDouble(7, A);
        Env.SetSlotDouble(0, B);
        Env.Run(Rip);
        double Got = 0.0;
        std::memcpy(&Got, Env.DataMem + 512, 8);
        CheckSameDouble(Got, Exp);
      }

      // fucomi; lahf; test ah, 0x44; setp al
      Env.ResetState(0, 0, 0x037F);
      std::memcpy(Env.DataMem, &A, 8);
      std::memcpy(Env.DataMem + 256, &B, 8);
      Env.Run(RipLahf);
      // After `fucomi; lahf; test ah, 0x44`: AH bit 6 = ZF, bit 2 = PF.
      // For ordered `==` (ZF=1, PF=0): ah&0x44 = 0x40 (1 bit -> odd parity -> PF=0).
      // For ordered `<` or `>` (ZF=0, PF=0): ah&0x44 = 0x00 (0 bits -> even parity -> PF=1).
      // For unordered (ZF=1, PF=1): ah&0x44 = 0x44 (2 bits -> even parity -> PF=1).
      const uint8_t ExpSetp = (!Unordered && A == B) ? 0 : 1;
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == ExpSetp);
    }

    // Non-FP PF fallback: r8d=3 (popcount=2 -> PF=1), r8d=1 (popcount=1 -> PF=0).
    for (uint32_t R8Val : {3U, 1U}) {
      const bool PF = (R8Val == 3U);
      for (auto [Rip, Exp] : {std::pair {RipNonFpU, PF ? 22.0 : 11.0}, std::pair {RipNonFpNU, PF ? 11.0 : 22.0}}) {
        Env.ResetState(2, 0x0C, 0x037F);
        Env.SetSlotDouble(2, 11.0);
        Env.SetSlotDouble(3, 22.0);
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R8] = R8Val;
        Env.Run(Rip);
        double Got = 0.0;
        std::memcpy(&Got, Env.DataMem + 512, 8);
        CHECK(Got == Exp);
      }
    }
  }

  // 4) FLDCW rounding-mode brackets (all 4 modes on FISTP & FRNDINT), dynamic RC, 3-FLDCW chain, and aliasing store.
  {
    X87ExecEnv Env(true);

    // 4a) FRNDINT + FISTP(32) brackets in all 4 rounding modes (RN/RD/RU/RZ).
    auto EmitModeBracket = [&](size_t Slot, const fextl::vector<uint8_t>& ModAh) {
      fextl::vector<uint8_t> Code = {
        0xD9, 0x7C, 0x24, 0xF8,       // fnstcw [rsp-8]
        0x0F, 0xB7, 0x44, 0x24, 0xF8, // movzx eax, word [rsp-8]
      };
      Code.insert(Code.end(), ModAh.begin(), ModAh.end());
      const fextl::vector<uint8_t> Tail = {
        0x66, 0x89, 0x44, 0x24, 0xFA, // mov [rsp-6], ax
        0xD9, 0x6C, 0x24, 0xFA,       // fldcw [rsp-6]
        0xDD, 0x07,                   // fld qword [rdi]
        0xD9, 0xC0,                   // fld st0
        0xD9, 0xFC,                   // frndint
        0xDD, 0x1A,                   // fstp qword [rdx]
        0xDB, 0x5A, 0x08,             // fistp dword [rdx+8]
        0xD9, 0x6C, 0x24, 0xF8,       // fldcw [rsp-8]
        0xC3,                         // ret
      };
      Code.insert(Code.end(), Tail.begin(), Tail.end());
      return Env.EmitCode(Slot, Code);
    };

    const uint64_t RipRN = EmitModeBracket(0, {0x80, 0xE4, 0xF3});
    const uint64_t RipRD = EmitModeBracket(1, {0x80, 0xE4, 0xF3, 0x80, 0xCC, 0x04});
    const uint64_t RipRU = EmitModeBracket(2, {0x80, 0xE4, 0xF3, 0x80, 0xCC, 0x08});
    const uint64_t RipRZ = EmitModeBracket(3, {0x80, 0xCC, 0x0C});

    struct ModeCase {
      double X;
      double RN, RD, RU, RZ;
    };
    const std::array<ModeCase, 8> ModeCases = {{
      {0.0, 0.0, 0.0, 0.0, 0.0},
      {0.5, 0.0, 0.0, 1.0, 0.0},
      {-0.5, -0.0, -1.0, -0.0, -0.0},
      {1.25, 1.0, 1.0, 2.0, 1.0},
      {-1.25, -1.0, -2.0, -1.0, -1.0},
      {1.5, 2.0, 1.0, 2.0, 1.0},
      {-1.5, -2.0, -2.0, -1.0, -1.0},
      {2.5, 2.0, 2.0, 3.0, 2.0},
    }};
    for (const auto& C : ModeCases) {
      const std::array<std::pair<uint64_t, double>, 4> Runs = {{
        {RipRN, C.RN},
        {RipRD, C.RD},
        {RipRU, C.RU},
        {RipRZ, C.RZ},
      }};
      for (const auto& [Rip, Exp] : Runs) {
        Env.ResetState(0, 0, 0x037F);
        std::memcpy(Env.DataMem, &C.X, 8);
        Env.Run(Rip);
        double GotD = 0.0;
        int32_t GotI = 0;
        std::memcpy(&GotD, Env.DataMem + 512, 8);
        std::memcpy(&GotI, Env.DataMem + 520, 4);
        CHECK(GotD == Exp);
        CHECK(GotI == static_cast<int32_t>(Exp));
        CHECK(Env.Thread->CurrentFrame->State.FCW == 0x037F);
      }
    }

    // 4b) Dynamic-RC restoring bracket across all 4 modes at runtime.
    const uint64_t RipDyn = Env.EmitCode(4, {
                                              0xD9,
                                              0x7C,
                                              0x24,
                                              0xF8, // fnstcw [rsp-8]
                                              0xD9,
                                              0x2E, // fldcw [rsi]
                                              0xDD,
                                              0x07, // fld qword [rdi]
                                              0xDB,
                                              0x1A, // fistp dword [rdx]
                                              0xD9,
                                              0x6C,
                                              0x24,
                                              0xF8, // fldcw [rsp-8]
                                              0xC3, // ret
                                            });
    const std::array<std::pair<uint16_t, int32_t>, 4> DynExpect = {{
      {0x037F, -2}, // RN(-1.5) = -2
      {0x077F, -2}, // RD(-1.5) = -2
      {0x0B7F, -1}, // RU(-1.5) = -1
      {0x0F7F, -1}, // RZ(-1.5) = -1
    }};
    const double NegOneHalf = -1.5;
    for (const auto& [ModeFCW, ExpI] : DynExpect) {
      Env.ResetState(0, 0, 0x037F);
      std::memcpy(Env.DataMem, &NegOneHalf, 8);
      std::memcpy(Env.DataMem + 256, &ModeFCW, 2);
      Env.Run(RipDyn);
      int32_t GotI = 0;
      std::memcpy(&GotI, Env.DataMem + 512, 4);
      CHECK(GotI == ExpI);
      CHECK(Env.Thread->CurrentFrame->State.FCW == 0x037F);
    }

    // 4c) Aliasing store to [rsp-8] between fnstcw [rsp-8] and restoring fldcw [rsp-8] must NOT use stale forwarded FCW.
    const uint64_t RipAlias = Env.EmitCode(5, {
                                                0xD9, 0x7C, 0x24, 0xF8,                   // fnstcw [rsp-8]
                                                0x66, 0x8B, 0x44, 0x24, 0xF8,             // mov ax, [rsp-8]
                                                0x80, 0xCC, 0x0C,                         // or ah, 0x0c
                                                0x66, 0x89, 0x44, 0x24, 0xFA,             // mov [rsp-6], ax
                                                0xD9, 0x6C, 0x24, 0xFA,                   // fldcw [rsp-6]
                                                0x66, 0xC7, 0x44, 0x24, 0xF8, 0x7F, 0x07, // mov word [rsp-8], 0x077f
                                                0xDD, 0x07,                               // fld qword [rdi]
                                                0xDB, 0x1A,                               // fistp dword [rdx]
                                                0xD9, 0x6C, 0x24, 0xF8,                   // fldcw [rsp-8]
                                                0xC3,                                     // ret
                                              });
    Env.ResetState(0, 0, 0x037F);
    const double PosFrac = 3.75;
    std::memcpy(Env.DataMem, &PosFrac, 8);
    Env.Run(RipAlias);
    int32_t GotAliasI = 0;
    std::memcpy(&GotAliasI, Env.DataMem + 512, 4);
    CHECK(GotAliasI == 3);
    CHECK(Env.Thread->CurrentFrame->State.FCW == 0x077F);

    // 4d) 3-FLDCW chain: fninit -> RZ -> fistp -> RD -> fistp -> RZ -> fnstcw.
    const uint64_t RipThree = Env.EmitCode(6, {
                                                0xDB, 0xE3,                               // fninit
                                                0x66, 0xC7, 0x44, 0x24, 0xFC, 0x7F, 0x0F, // mov word [rsp-4], 0x0f7f (RZ)
                                                0xD9, 0x6C, 0x24, 0xFC,                   // fldcw [rsp-4]
                                                0xDD, 0x07,                               // fld qword [rdi]
                                                0xDB, 0x1A,                               // fistp dword [rdx]
                                                0x66, 0xC7, 0x44, 0x24, 0xFA, 0x7F, 0x07, // mov word [rsp-6], 0x077f (RD)
                                                0xD9, 0x6C, 0x24, 0xFA,                   // fldcw [rsp-6]
                                                0xDD, 0x07,                               // fld qword [rdi]
                                                0xDB, 0x5A, 0x04,                         // fistp dword [rdx+4]
                                                0xD9, 0x6C, 0x24, 0xFC,                   // fldcw [rsp-4]
                                                0xD9, 0x7A, 0x08,                         // fnstcw [rdx+8]
                                                0xC3,                                     // ret
                                              });
    Env.ResetState(0, 0, 0x037F);
    const double NegFrac = -1.25;
    std::memcpy(Env.DataMem, &NegFrac, 8);
    Env.Run(RipThree);
    int32_t GotRZ = 0, GotRD = 0;
    uint16_t GotFCW = 0;
    std::memcpy(&GotRZ, Env.DataMem + 512, 4);
    std::memcpy(&GotRD, Env.DataMem + 516, 4);
    std::memcpy(&GotFCW, Env.DataMem + 520, 2);
    CHECK(GotRZ == -1);
    CHECK(GotRD == -2);
    CHECK(GotFCW == 0x0F7F);
    CHECK(Env.Thread->CurrentFrame->State.FCW == 0x0F7F);
  }

  // 5) Known-zero IE & sticky IE soundness across fnclex, NaN compares, and 80-bit SNaN fld dword.
  for (bool Reduced : {true, false}) {
    X87ExecEnv Env(Reduced);
    // fnclex; fld qword [rdi]; fld qword [rsi]; fucomi st0, st1; fstp st0; fstp st0;
    // fld1; fld1; fucomi st0, st1; fstp st0; fstp st0; fnstsw ax; ret
    // Second compare is ordered (1.0 == 1.0) and must preserve IE=1 set by the first NaN compare.
    const uint64_t RipSticky = Env.EmitCode(0, {
                                                 0xDB, 0xE2, // fnclex
                                                 0xDD, 0x07, // fld qword [rdi]
                                                 0xDD, 0x06, // fld qword [rsi]
                                                 0xDB, 0xE9, // fucomi st0, st1
                                                 0xDD, 0xD8, // fstp st0
                                                 0xDD, 0xD8, // fstp st0
                                                 0xD9, 0xE8, // fld1
                                                 0xD9, 0xE8, // fld1
                                                 0xDB, 0xE9, // fucomi st0, st1
                                                 0xDD, 0xD8, // fstp st0
                                                 0xDD, 0xD8, // fstp st0
                                                 0xDF, 0xE0, // fnstsw ax
                                                 0xC3,       // ret
                                               });
    // Ordered first compare after fnclex keeps IE=0 even if IE started at 1.
    Env.ResetState(0, 0, 0x037F);
    Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 1;
    const double One = 1.0, Two = 2.0, QNaN = std::numeric_limits<double>::quiet_NaN();
    std::memcpy(Env.DataMem, &One, 8);
    std::memcpy(Env.DataMem + 256, &Two, 8);
    Env.Run(RipSticky);
    CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 1U) == 0);
    CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == 0);

    // Unordered first compare sets IE=1 in 80-bit mode; second ordered compare must preserve sticky IE=1.
    if (!Reduced) {
      Env.ResetState(0, 0, 0x037F);
      std::memcpy(Env.DataMem, &QNaN, 8);
      std::memcpy(Env.DataMem + 256, &Two, 8);
      Env.Run(RipSticky);
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 1U) == 1);
      CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == 1);
    }
  }

  // 80-bit soundness: fnclex; fld tword [rdi (sNaN)]; fst dword [rdx]; fld1; ftst; fnstsw ax -> IE must remain 1!
  {
    X87ExecEnv Env(false);
    const uint64_t RipSNaN = Env.EmitCode(0, {
                                               0xDB,
                                               0xE2, // fnclex
                                               0xDB,
                                               0x2F, // fld tword [rdi]
                                               0xD9,
                                               0x12, // fst dword [rdx] (sNaN -> sets IE=1 via softfloat)
                                               0xD9,
                                               0xE8, // fld1
                                               0xD9,
                                               0xE4, // ftst (ordered 1.0 vs 0.0 -> must NOT clobber IE=1!)
                                               0xDD,
                                               0xD8, // fstp st0
                                               0xDD,
                                               0xD8, // fstp st0
                                               0xDF,
                                               0xE0, // fnstsw ax
                                               0xC3, // ret
                                             });
    Env.ResetState(0, 0, 0x037F);
    const uint64_t SNaNMant = (1ULL << 63) | 1ULL;
    const uint16_t SNaNExp = 0x7FFFU;
    std::memcpy(Env.DataMem, &SNaNMant, 8);
    std::memcpy(Env.DataMem + 8, &SNaNExp, 2);
    Env.Run(RipSNaN);
    CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] & 1U) == 1);
    CHECK(Env.Thread->CurrentFrame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] == 1);
  }
}
#endif

namespace {

uint64_t SplitMix64(uint64_t& State) noexcept {
  uint64_t Z = (State += 0x9E3779B97F4A7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D049BB133111EBULL;
  return Z ^ (Z >> 31);
}

softfloat_state MakeSFState(uint_fast8_t RoundMode, uint_fast8_t Precision = 80) noexcept {
  softfloat_state S {};
  S.roundingMode = RoundMode;
  S.detectTininess = softfloat_tininess_afterRounding;
  S.exceptionFlags = 0;
  S.roundingPrecision = Precision;
  return S;
}

X80SoftFloat MakeX80(uint16_t SignExp, uint64_t Sig) noexcept {
  X80SoftFloat V;
  V.Top.Raw = SignExp;
  V.Significand = Sig;
  return V;
}

bool SameX80(const X80SoftFloat& A, extFloat80_t B) noexcept {
  return A.Top.Raw == B.signExp && A.Significand == B.signif;
}

fextl::vector<X80SoftFloat> BuildExt80Corpus() {
  fextl::vector<X80SoftFloat> Out;
  constexpr uint16_t Exps[] = {
    0x0000, 0x0001, 0x0002, 0x1FFF, 0x2000, 0x3BFF, 0x3C00, 0x3C01, 0x3C02, 0x3F80, 0x3F81, 0x3F82, 0x3FFD,
    0x3FFE, 0x3FFF, 0x4000, 0x4001, 0x400E, 0x400F, 0x401D, 0x401E, 0x4031, 0x4032, 0x403D, 0x403E, 0x403F,
    0x407C, 0x407D, 0x407E, 0x43FC, 0x43FD, 0x43FE, 0x5FFF, 0x6000, 0x7FFC, 0x7FFD, 0x7FFE, 0x7FFF,
  };
  constexpr uint64_t Sigs[] = {
    0x0000000000000000ULL, 0x0000000000000001ULL, 0x4000000000000000ULL, 0x7FFFFFFFFFFFFFFFULL, 0x8000000000000000ULL,
    0x8000000000000001ULL, 0x8000000000000400ULL, 0x8000000000000800ULL, 0x8000000000000C00ULL, 0x8000000100000000ULL,
    0x8000008000000000ULL, 0xAAAAAAAAAAAAAAAAULL, 0xC000000000000000ULL, 0xC000000000000001ULL, 0xFFFFFF0000000000ULL,
    0xFFFFFF8000000000ULL, 0xFFFFFFFFFFFFF800ULL, 0xFFFFFFFFFFFFFC00ULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL,
  };
  for (uint16_t Sign : {uint16_t {0}, uint16_t {0x8000U}}) {
    for (uint16_t Exp : Exps) {
      for (uint64_t Sig : Sigs) {
        Out.push_back(MakeX80(static_cast<uint16_t>(Sign | Exp), Sig));
      }
    }
  }
  return Out;
}

} // namespace

TEST_CASE("X80SoftFloat Round5 Bit-Exact Parity: Conversions, FCMP, FRNDINT, Vector", "[X87][SoftFloat][Round5]") {
  constexpr uint_fast8_t AllRoundModes[] = {
    softfloat_round_near_even, softfloat_round_minMag,      softfloat_round_min,
    softfloat_round_max,       softfloat_round_near_maxMag, softfloat_round_odd,
  };
  const auto Corpus = BuildExt80Corpus();

  // 1. float -> X80SoftFloat vs f32_to_extF80
  {
    constexpr uint32_t F32Cases[] = {
      0x00000000U, 0x80000000U, 0x00000001U, 0x80000001U, 0x00000002U, 0x00400000U, 0x007FFFFFU, 0x807FFFFFU,
      0x00800000U, 0x3F800000U, 0xBF800000U, 0x40490FDBU, 0x7F7FFFFFU, 0xFF7FFFFFU, 0x7F800000U, 0xFF800000U,
      0x7F800001U, 0xFF800001U, 0x7FBFFFFFU, 0x7FC00000U, 0xFFC00000U, 0x7FC01234U, 0xFFFFFFFFU,
    };
    uint64_t Rng = 0x123456789ABCDEF0ULL;
    for (size_t i = 0; i < std::size(F32Cases) + 512; ++i) {
      const uint32_t Bits = (i < std::size(F32Cases)) ? F32Cases[i] : static_cast<uint32_t>(SplitMix64(Rng));
      const float F = std::bit_cast<float>(Bits);
      auto SFast = MakeSFState(softfloat_round_near_even);
      auto SRef = MakeSFState(softfloat_round_near_even);
      const X80SoftFloat Got(&SFast, F);
      const extFloat80_t Ref = f32_to_extF80(&SRef, std::bit_cast<float32_t>(Bits));
      REQUIRE(SameX80(Got, Ref));
      REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
    }
  }

  // 2. double -> X80SoftFloat vs f64_to_extF80
  {
    constexpr uint64_t F64Cases[] = {
      0x0000000000000000ULL, 0x8000000000000000ULL, 0x0000000000000001ULL, 0x8000000000000001ULL, 0x0008000000000000ULL,
      0x000FFFFFFFFFFFFFULL, 0x800FFFFFFFFFFFFFULL, 0x0010000000000000ULL, 0x3FF0000000000000ULL, 0xBFF0000000000000ULL,
      0x400921FB54442D18ULL, 0x7FEFFFFFFFFFFFFFULL, 0xFFEFFFFFFFFFFFFFULL, 0x7FF0000000000000ULL, 0xFFF0000000000000ULL,
      0x7FF0000000000001ULL, 0xFFF0000000000001ULL, 0x7FF7FFFFFFFFFFFFULL, 0x7FF8000000000000ULL, 0xFFF8000000000000ULL,
      0x7FF8000012345678ULL, 0xFFFFFFFFFFFFFFFFULL,
    };
    uint64_t Rng = 0xCAFEBABE11223344ULL;
    for (size_t i = 0; i < std::size(F64Cases) + 512; ++i) {
      const uint64_t Bits = (i < std::size(F64Cases)) ? F64Cases[i] : SplitMix64(Rng);
      const double D = std::bit_cast<double>(Bits);
      auto SFast = MakeSFState(softfloat_round_near_even);
      auto SRef = MakeSFState(softfloat_round_near_even);
      const X80SoftFloat Got(&SFast, D);
      const extFloat80_t Ref = f64_to_extF80(&SRef, std::bit_cast<float64_t>(Bits));
      REQUIRE(SameX80(Got, Ref));
      REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
    }
  }

  // 3. float128_t -> X80SoftFloat vs f128_to_extF80 across all rounding modes & precision settings
  {
    constexpr uint16_t F128Exps[] = {0x0000, 0x0001, 0x0002, 0x3FFF, 0x4000, 0x7FFD, 0x7FFE, 0x7FFF};
    uint64_t Rng = 0x55AA33CC77EE1122ULL;
    for (uint_fast8_t RM : AllRoundModes) {
      for (uint_fast8_t Prec : {uint_fast8_t {32}, uint_fast8_t {64}, uint_fast8_t {80}}) {
        for (uint16_t Exp : F128Exps) {
          for (uint64_t Sign : {0ULL, 1ULL << 63}) {
            constexpr uint64_t LoPatterns[] = {
              0ULL, 1ULL, 1ULL << 48, (1ULL << 48) - 1, (1ULL << 48) + 1, 1ULL << 49, (1ULL << 49) | (1ULL << 48), UINT64_MAX,
            };
            constexpr uint64_t HiFracPatterns[] = {0ULL, 1ULL, 0x0000800000000000ULL, 0x0000FFFFFFFFFFFFULL};
            for (uint64_t HiFrac : HiFracPatterns) {
              for (uint64_t Lo : LoPatterns) {
                const float128_t F128 {{Lo, Sign | (static_cast<uint64_t>(Exp) << 48) | HiFrac}};
                auto SFast = MakeSFState(RM, Prec);
                auto SRef = MakeSFState(RM, Prec);
                const X80SoftFloat Got(&SFast, F128);
                const extFloat80_t Ref = f128_to_extF80(&SRef, F128);
                REQUIRE(SameX80(Got, Ref));
                REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
              }
            }
          }
        }
        for (int i = 0; i < 128; ++i) {
          const float128_t F128 {{SplitMix64(Rng), SplitMix64(Rng)}};
          auto SFast = MakeSFState(RM, Prec);
          auto SRef = MakeSFState(RM, Prec);
          const X80SoftFloat Got(&SFast, F128);
          const extFloat80_t Ref = f128_to_extF80(&SRef, F128);
          REQUIRE(SameX80(Got, Ref));
          REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
        }
      }
    }
  }

  // 4. ToF32, ToF64, ToFMax, ToI32, ToI64, ToUI64, FRNDINT across full corpus & all rounding modes
  for (uint_fast8_t RM : AllRoundModes) {
    for (const auto& V : Corpus) {
      const extFloat80_t Raw = V;

      // ToF32
      {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        const uint32_t GotBits = std::bit_cast<uint32_t>(V.ToF32(&SFast));
        const uint32_t RefBits = extF80_to_f32(&SRef, Raw).v;
        REQUIRE(GotBits == RefBits);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }

      // ToF64
      {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        const uint64_t GotBits = std::bit_cast<uint64_t>(V.ToF64(&SFast));
        const uint64_t RefBits = extF80_to_f64(&SRef, Raw).v;
        REQUIRE(GotBits == RefBits);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }

      // ToFMax (note intentional normalization of pseudo-denormal exp==0 && bit63 to exp==1)
      if (RM == softfloat_round_near_even) {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        extFloat80_t AdjustedRaw = Raw;
        if ((AdjustedRaw.signExp & 0x7FFFU) == 0 && (AdjustedRaw.signif & (1ULL << 63))) {
          AdjustedRaw.signExp |= 1U;
        }
        const float128_t Got = V.ToFMax(&SFast);
        const float128_t Ref = extF80_to_f128(&SRef, AdjustedRaw);
        REQUIRE(Got.v[0] == Ref.v[0]);
        REQUIRE(Got.v[1] == Ref.v[1]);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }

      // ToI32
      {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        const int32_t Got = V.ToI32(&SFast);
        const int32_t Ref = static_cast<int32_t>(extF80_to_i32(&SRef, Raw, RM, false));
        REQUIRE(Got == Ref);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }

      // ToI64
      {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        const int64_t Got = V.ToI64(&SFast);
        const int64_t Ref = static_cast<int64_t>(extF80_to_i64(&SRef, Raw, RM, false));
        REQUIRE(Got == Ref);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }

      // ToUI64
      {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        const uint64_t Got = V.ToUI64(&SFast);
        const uint64_t Ref = static_cast<uint64_t>(extF80_to_ui64(&SRef, Raw, RM, false));
        REQUIRE(Got == Ref);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }

      // FRNDINT
      {
        auto SFast = MakeSFState(RM);
        auto SRef = MakeSFState(RM);
        const X80SoftFloat Got = X80SoftFloat::FRNDINT(&SFast, V, RM);
        const extFloat80_t Ref = extF80_roundToInt(&SRef, Raw, RM, false);
        REQUIRE(SameX80(Got, Ref));
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }
    }
  }

  // 5. FCMP exhaustive pair check on diverse subset + ToVector/VectorRegType roundtrip
  {
    fextl::vector<X80SoftFloat> CmpCases = {
      MakeX80(0x0000, 0),
      MakeX80(0x8000, 0),
      MakeX80(0x0000, 1),
      MakeX80(0x8000, 1),
      MakeX80(0x0000, 1ULL << 63),
      MakeX80(0x0001, 0),
      MakeX80(0x0001, 1ULL << 63),
      MakeX80(0x8001, 1ULL << 63),
      MakeX80(0x3FFF, 1ULL << 63),
      MakeX80(0xBFFF, 1ULL << 63),
      MakeX80(0x3FFF, (1ULL << 63) | 1ULL),
      MakeX80(0xBFFF, (1ULL << 63) | 1ULL),
      MakeX80(0x4000, 1ULL << 63),
      MakeX80(0x7FFE, UINT64_MAX),
      MakeX80(0xFFFE, UINT64_MAX),
      MakeX80(0x7FFF, 0),
      MakeX80(0xFFFF, 0),
      MakeX80(0x7FFF, 1ULL << 63),
      MakeX80(0xFFFF, 1ULL << 63),
      MakeX80(0x7FFF, (1ULL << 63) | 1ULL),
      MakeX80(0x7FFF, 0xC000000000000000ULL),
      MakeX80(0xFFFF, 0xC000000000000001ULL),
      MakeX80(0x7FFF, 1ULL),
    };
    for (const auto& A : CmpCases) {
      // Roundtrip through VectorRegType
      const FEXCore::VectorRegType Vec = A.ToVector();
      const X80SoftFloat Back(Vec);
      REQUIRE(Back.Top.Raw == A.Top.Raw);
      REQUIRE(Back.Significand == A.Significand);
      const auto Words = std::bit_cast<std::array<uint64_t, 2>>(Vec);
      REQUIRE((Words[1] >> 16) == 0);

      for (const auto& B : CmpCases) {
        auto SFast = MakeSFState(softfloat_round_near_even);
        auto SRef = MakeSFState(softfloat_round_near_even);
        bool FastEq = false, FastLt = false, FastNan = false;
        X80SoftFloat::FCMP(&SFast, A, B, &FastEq, &FastLt, &FastNan);

        // Reference semantics matching original X80SoftFloat::FCMP using extF80_lt
        bool RefEq = false, RefLt = false, RefNan = false;
        const bool IsNanA = ((A.Top.Exponent == 0x7FFF) && (A.Significand & ((1ULL << 63) - 1)));
        const bool IsNanB = ((B.Top.Exponent == 0x7FFF) && (B.Significand & ((1ULL << 63) - 1)));
        if (IsNanA || IsNanB) {
          SRef.exceptionFlags |= softfloat_flag_invalid;
          RefNan = true;
        } else {
          RefLt = extF80_lt(&SRef, A, B);
          RefEq = !RefLt && !extF80_lt(&SRef, B, A);
        }
        REQUIRE(FastNan == RefNan);
        REQUIRE(FastEq == RefEq);
        REQUIRE(FastLt == RefLt);
        REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
      }
    }
  }
}

TEST_CASE("X80SoftFloat Round5 Bit-Exact Parity: FADD, FSUB, FMUL, FDIV", "[X87][SoftFloat][Round5]") {
  constexpr uint_fast8_t AllRoundModes[] = {
    softfloat_round_near_even, softfloat_round_minMag,      softfloat_round_min,
    softfloat_round_max,       softfloat_round_near_maxMag, softfloat_round_odd,
  };
  constexpr uint_fast8_t AllPrecs[] = {80, 64, 32, 0};

  auto CheckAllFour = [](const X80SoftFloat& A, const X80SoftFloat& B, uint_fast8_t RM, uint_fast8_t Prec) {
    // FADD
    {
      auto SFast = MakeSFState(RM, Prec);
      auto SRef = MakeSFState(RM, Prec);
      const X80SoftFloat Got = X80SoftFloat::FADD(&SFast, A, B);
      const extFloat80_t Ref = extF80_add(&SRef, A, B);
      REQUIRE(SameX80(Got, Ref));
      REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
    }
    // FSUB
    {
      auto SFast = MakeSFState(RM, Prec);
      auto SRef = MakeSFState(RM, Prec);
      const X80SoftFloat Got = X80SoftFloat::FSUB(&SFast, A, B);
      const extFloat80_t Ref = extF80_sub(&SRef, A, B);
      REQUIRE(SameX80(Got, Ref));
      REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
    }
    // FMUL
    {
      auto SFast = MakeSFState(RM, Prec);
      auto SRef = MakeSFState(RM, Prec);
      const X80SoftFloat Got = X80SoftFloat::FMUL(&SFast, A, B);
      const extFloat80_t Ref = extF80_mul(&SRef, A, B);
      REQUIRE(SameX80(Got, Ref));
      REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
    }
    // FDIV
    {
      auto SFast = MakeSFState(RM, Prec);
      auto SRef = MakeSFState(RM, Prec);
      const X80SoftFloat Got = X80SoftFloat::FDIV(&SFast, A, B);
      const extFloat80_t Ref = extF80_div(&SRef, A, B);
      REQUIRE(SameX80(Got, Ref));
      REQUIRE(SFast.exceptionFlags == SRef.exceptionFlags);
    }
  };

  // 1. Targeted corner pairs (cancellation, exact ties, expDiff 0..128, carry-out, div worst cases, NaN/Inf/subnormals)
  fextl::vector<std::pair<X80SoftFloat, X80SoftFloat>> EdgePairs = {
    // Exact cancellation & diffHi == 0 edge
    {MakeX80(0x3FFF, 0x8000000000000000ULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    {MakeX80(0x3FFF, 0x8000000000000000ULL), MakeX80(0xBFFF, 0x8000000000000000ULL)},
    {MakeX80(0x3FFF, 0x8000000000000000ULL), MakeX80(0xBFFE, 0xFFFFFFFFFFFFFFFFULL)},
    {MakeX80(0x3FFE, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0xBFFF, 0x8000000000000000ULL)},
    {MakeX80(0x0040, 0x8000000000000000ULL), MakeX80(0x803F, 0xFFFFFFFFFFFFFFFFULL)},
    {MakeX80(0x0041, 0x8000000000000000ULL), MakeX80(0x8040, 0xFFFFFFFFFFFFFFFFULL)},
    // Overflow / near-overflow boundaries
    {MakeX80(0x7FFD, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x7FFD, 0xFFFFFFFFFFFFFFFFULL)},
    {MakeX80(0x7FFD, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x7FBD, 0x8000000000000000ULL)},
    {MakeX80(0x7FFE, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x7FFE, 0x8000000000000000ULL)},
    {MakeX80(0x5FFE, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x5FFF, 0xFFFFFFFFFFFFFFFFULL)},
    {MakeX80(0x5FFF, 0xB504F333F9DE6484ULL), MakeX80(0x5FFF, 0xB504F333F9DE6485ULL)},
    // Underflow / near-underflow boundaries
    {MakeX80(0x0001, 0x8000000000000000ULL), MakeX80(0x8001, 0x8000000000000001ULL)},
    {MakeX80(0x2000, 0x8000000000000000ULL), MakeX80(0x2000, 0x8000000000000000ULL)},
    {MakeX80(0x2000, 0x8000000000000000ULL), MakeX80(0x1FFF, 0xFFFFFFFFFFFFFFFFULL)},
    // Division worst-case trial quotients & exact/halfway remainders
    {MakeX80(0x3FFF, 0x8000000000000000ULL), MakeX80(0x3FFF, 0xFFFFFFFFFFFFFFFFULL)},
    {MakeX80(0x3FFF, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    {MakeX80(0x3FFF, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x3FFF, 0x8000000000000001ULL)},
    {MakeX80(0x3FFF, 0x8000000000000000ULL), MakeX80(0x3FFF, 0x80000000FFFFFFFFULL)},
    {MakeX80(0x3FFF, 0x8000000000000000ULL), MakeX80(0x3FFF, 0x8000000100000000ULL)},
    {MakeX80(0x3FFF, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x3FFF, 0xFFFFFFFF00000000ULL)},
    {MakeX80(0x3FFF, 0xC000000000000000ULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    {MakeX80(0x4005, 0x8000000000000001ULL), MakeX80(0x3FF9, 0x8000000000000002ULL)},
    {MakeX80(0x7FFD, 0xFFFFFFFFFFFFFFFFULL), MakeX80(0x3FFE, 0x8000000000000000ULL)},
    // Prec 64 / Prec 32 tie carry-outs
    {MakeX80(0x3FFF, 0xFFFFFFFFFFFFFC00ULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    {MakeX80(0x3FFF, 0xFFFFFF8000000000ULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    // Subnormals, unnormals, zeros, Inf, NaN
    {MakeX80(0x0000, 0), MakeX80(0x8000, 0)},
    {MakeX80(0x0000, 1), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    {MakeX80(0x3FFF, 0x4000000000000000ULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
    {MakeX80(0x7FFF, 0x8000000000000000ULL), MakeX80(0xFFFF, 0x8000000000000000ULL)},
    {MakeX80(0x7FFF, 0x8000000000000001ULL), MakeX80(0x3FFF, 0x8000000000000000ULL)},
  };

  // Add alignment distance sweep dist = 0, 1, 2, 31, 32, 62, 63, 64, 65, 66, 125, 126, 127, 128, 200
  constexpr uint16_t Dists[] = {0, 1, 2, 31, 32, 62, 63, 64, 65, 66, 125, 126, 127, 128, 200};
  constexpr uint64_t EdgeSigs[] = {0x8000000000000000ULL, 0x8000000000000001ULL, 0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL};
  for (uint16_t Dist : Dists) {
    for (uint64_t SA : EdgeSigs) {
      for (uint64_t SB : EdgeSigs) {
        EdgePairs.emplace_back(MakeX80(0x4100, SA), MakeX80(static_cast<uint16_t>(0x4100 - Dist), SB));
        EdgePairs.emplace_back(MakeX80(0x4100, SA), MakeX80(static_cast<uint16_t>(0x8000U | (0x4100 - Dist)), SB));
      }
    }
  }

  for (uint_fast8_t RM : AllRoundModes) {
    for (uint_fast8_t Prec : AllPrecs) {
      for (const auto& [A, B] : EdgePairs) {
        CheckAllFour(A, B, RM, Prec);
      }
    }
  }

  // 2. Deterministic PRNG stress over normal & mixed operands across rounding modes and precisions
  uint64_t Rng = 0xDEADBEEF42424242ULL;
  for (uint_fast8_t RM : AllRoundModes) {
    for (uint_fast8_t Prec : {uint_fast8_t {80}, uint_fast8_t {64}, uint_fast8_t {32}}) {
      for (int i = 0; i < 400; ++i) {
        const uint64_t R1 = SplitMix64(Rng);
        const uint64_t R2 = SplitMix64(Rng);
        const uint64_t R3 = SplitMix64(Rng);
        const uint16_t BaseExp = static_cast<uint16_t>(1U + (R3 % 0x7FFDU));
        const int32_t Delta = static_cast<int32_t>((R3 >> 16) % 140U) - 70;
        const int32_t ExpBInt = std::clamp<int32_t>(static_cast<int32_t>(BaseExp) + Delta, 1, 0x7FFE);
        const uint16_t SignA = static_cast<uint16_t>((R3 >> 32) & 0x8000U);
        const uint16_t SignB = static_cast<uint16_t>((R3 >> 33) & 0x8000U);
        const X80SoftFloat A = MakeX80(static_cast<uint16_t>(SignA | BaseExp), R1 | (1ULL << 63));
        const X80SoftFloat B = MakeX80(static_cast<uint16_t>(SignB | static_cast<uint16_t>(ExpBInt)), R2 | (1ULL << 63));
        CheckAllFour(A, B, RM, Prec);
      }
    }
  }
}

TEST_CASE("BitSet Round5 Word-Level Operations and Tail Masking", "[Common][BitSet][Round5]") {
  auto TestWithType = []<typename ElemT>() {
    constexpr size_t Sizes[] = {0, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 130};
    for (size_t N : Sizes) {
      fextl::vector<ElemT> BufA(FEXCore::BitSet<ElemT>::WordCount(N) + 1, static_cast<ElemT>(~ElemT {0}));
      fextl::vector<ElemT> BufB(FEXCore::BitSet<ElemT>::WordCount(N) + 1, static_cast<ElemT>(0));
      FEXCore::BitSetView<ElemT> ViewA(BufA.data());
      FEXCore::BitSetView<ElemT> ViewB(BufB.data());

      // MemClear / None / Any / PopCount / FindFirstSet / FindFirstClear
      ViewA.MemClear(N);
      // Poison unused tail bits in the last word (if any) to verify tail-bit masking.
      if (N > 0) {
        constexpr size_t Bits = sizeof(ElemT) * 8;
        const size_t Rem = N & (Bits - 1);
        if (Rem != 0) {
          BufA[FEXCore::BitSet<ElemT>::WordCount(N) - 1] |= static_cast<ElemT>(~((ElemT {1} << Rem) - ElemT {1}));
        }
      }
      REQUIRE(ViewA.None(N));
      REQUIRE_FALSE(ViewA.Any(N));
      REQUIRE(ViewA.PopCount(N) == 0);
      REQUIRE(ViewA.FindFirstSet(N) == N);
      REQUIRE(ViewA.FindFirstClear(N) == (N > 0 ? 0 : N));

      size_t VisitedCount = 0;
      ViewA.ForEachSetBit(N, [&](size_t) { ++VisitedCount; });
      REQUIRE(VisitedCount == 0);

      // Set pattern via TestAndSet and verify Get / PopCount / FindFirstSet / ForEachSetBit
      fextl::vector<size_t> Expected;
      for (size_t i = 0; i < N; i += 3) {
        REQUIRE_FALSE(ViewA.TestAndSet(i));
        REQUIRE(ViewA.TestAndSet(i));
        REQUIRE(ViewA.Get(i));
        Expected.push_back(i);
      }
      REQUIRE(ViewA.PopCount(N) == Expected.size());
      REQUIRE(ViewA.Any(N) == !Expected.empty());
      REQUIRE(ViewA.None(N) == Expected.empty());

      fextl::vector<size_t> Visited;
      ViewA.ForEachSetBit(N, [&](size_t Bit) { Visited.push_back(Bit); });
      REQUIRE(Visited == Expected);

      // Verify FindFirstSet stepping
      size_t Cursor = 0;
      for (size_t ExpBit : Expected) {
        REQUIRE(ViewA.FindFirstSet(N, Cursor) == ExpBit);
        Cursor = ExpBit + 1;
      }
      REQUIRE(ViewA.FindFirstSet(N, Cursor) == N);

      // BitwiseOr / BitwiseAnd / MemSet / TestAndClear
      ViewB.MemSet(N);
      REQUIRE(ViewB.PopCount(N) == N);
      REQUIRE(ViewB.FindFirstClear(N) == N);
      if (N > 0) {
        REQUIRE(ViewB.TestAndClear(N - 1));
        REQUIRE_FALSE(ViewB.TestAndClear(N - 1));
        REQUIRE(ViewB.FindFirstClear(N) == N - 1);
      }

      ViewA.BitwiseAnd(ViewB, N);
      if (!Expected.empty() && Expected.back() == N - 1) {
        Expected.pop_back();
      }
      REQUIRE(ViewA.PopCount(N) == Expected.size());

      ViewA.BitwiseOr(ViewB, N);
      REQUIRE(ViewA.PopCount(N) == (N > 0 ? N - 1 : 0));
    }
  };

  TestWithType.template operator()<uint8_t>();
  TestWithType.template operator()<uint16_t>();
  TestWithType.template operator()<uint32_t>();
  TestWithType.template operator()<uint64_t>();
}

TEST_CASE("PhysicalRegister and IntrusiveIRList Round5 Invariants", "[IR][Round5]") {
  static_assert(std::is_trivially_copyable_v<FEXCore::IR::PhysicalRegister>);
  static_assert(sizeof(FEXCore::IR::PhysicalRegister) == 1);
  static_assert(FEXCore::IR::PhysicalRegister::Invalid().IsInvalid());
  static_assert(FEXCore::IR::PhysicalRegister::Invalid().Raw == 0);

  for (uint8_t Cls = 0; Cls < 8; ++Cls) {
    for (uint8_t Reg = 0; Reg < 32; ++Reg) {
      const FEXCore::IR::PhysicalRegister PR(static_cast<FEXCore::IR::RegClass>(Cls), Reg);
      REQUIRE(PR.Class == Cls);
      REQUIRE(PR.Reg == Reg);
      REQUIRE(static_cast<uint8_t>(PR.AsRegClass()) == Cls);
      REQUIRE(PR.Raw == static_cast<uint8_t>((Cls << 5) | Reg));
      const FEXCore::IR::PhysicalRegister From = FEXCore::IR::PhysicalRegister::FromRaw(PR.Raw);
      REQUIRE(From == PR);
      REQUIRE(PR.IsInvalid() == (Cls == static_cast<uint8_t>(FEXCore::IR::RegClass::Invalid) && Reg == 0));
    }
  }

  // DualIntrusiveAllocatorMalloc & IRListView sentinel end() tests
  FEXCore::IR::DualIntrusiveAllocatorMalloc Alloc(4096);
  REQUIRE(Alloc.DataSize() == 0);
  REQUIRE(Alloc.ListSize() == 0);
  const auto Data0 = Alloc.DataAllocateOffset(64);
  const auto List0 = Alloc.ListAllocateOffset(32);
  REQUIRE(Data0 == 0);
  REQUIRE(List0 == 0);
  REQUIRE(Alloc.DataSize() == 64);
  REQUIRE(Alloc.ListSize() == 32);
  const auto Data1 = Alloc.DataAllocateOffset(128);
  REQUIRE(Data1 == 64);
  const void* DataPtr = Alloc.DataAllocate(64);
  REQUIRE(reinterpret_cast<uintptr_t>(DataPtr) == Alloc.DataBegin() + 192);

  // Empty CopyData must be safe
  FEXCore::IR::DualIntrusiveAllocatorMalloc EmptyAlloc(256);
  Alloc.CopyData(EmptyAlloc);
  REQUIRE(Alloc.DataSize() == 0);
  REQUIRE(Alloc.ListSize() == 0);

  // IRListView valid header iteration and sentinel end() equality
  auto* SentinelNode = static_cast<FEXCore::IR::OrderedNode*>(Alloc.ListAllocate(sizeof(FEXCore::IR::OrderedNode)));
  auto* HeaderNode = static_cast<FEXCore::IR::OrderedNode*>(Alloc.ListAllocate(sizeof(FEXCore::IR::OrderedNode)));
  auto* HeaderOp = static_cast<FEXCore::IR::IROp_IRHeader*>(Alloc.DataAllocate(sizeof(FEXCore::IR::IROp_IRHeader)));
  std::memset(SentinelNode, 0, sizeof(*SentinelNode));
  std::memset(HeaderNode, 0, sizeof(*HeaderNode));
  std::memset(HeaderOp, 0, sizeof(*HeaderOp));
  HeaderOp->Header.Op = FEXCore::IR::OP_IRHEADER;
  HeaderNode->Header.Value.SetOffset(Alloc.DataBegin(), reinterpret_cast<uintptr_t>(HeaderOp));
  FEXCore::IR::IRListView View(reinterpret_cast<void*>(Alloc.DataBegin()), reinterpret_cast<void*>(Alloc.ListBegin()), Alloc.DataSize(),
                               Alloc.ListSize());
  REQUIRE(View.GetBlocks().begin() == View.GetBlocks().end());
  REQUIRE(View.GetAllCode().begin() == View.GetAllCode().end());
  auto It = View.begin();
  REQUIRE(It != View.end());
  ++It;
  REQUIRE(It == View.end());

  // CPUBackend::EntryPointList lookup
  FEXCore::CPU::CPUBackend::EntryPointList Entries;
  REQUIRE(Entries.at(0x1000) == nullptr);
  REQUIRE_FALSE(Entries.contains(0x1000));
  uint8_t DummyA = 1, DummyB = 2, DummyC = 3;
  Entries.emplace_back(0x1000, &DummyA);
  Entries.emplace_back(0x2000, &DummyB);
  Entries.emplace_back(0x3000, &DummyC);
  REQUIRE(Entries.at(0x1000) == &DummyA);
  REQUIRE(Entries.at(0x2000) == &DummyB);
  REQUIRE(Entries.at(0x3000) == &DummyC);
  REQUIRE(Entries.at(0x4000) == nullptr);
  REQUIRE(Entries.contains(0x2000));
  REQUIRE_FALSE(Entries.contains(0x4000));
}
