// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Common/SoftFloat.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Interpreter/Fallbacks/F80Fallbacks.h"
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

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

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

#ifdef VIXL_DISASSEMBLER
fextl::vector<fextl::string> DisassembleRange(const void* BeginPtr, const void* EndPtr) {
  FILE* fp = tmpfile();
  REQUIRE(fp != nullptr);
  vixl::aarch64::PrintDisassembler Disasm(fp);
  const auto* Begin = reinterpret_cast<const vixl::aarch64::Instruction*>(BeginPtr);
  const auto* End = reinterpret_cast<const vixl::aarch64::Instruction*>(EndPtr);
  Disasm.DisassembleBuffer(Begin, End);
  fseek(fp, 0, SEEK_SET);

  fextl::vector<fextl::string> Lines;
  char Tmp[512];
  uint64_t Addr {};
  uint32_t Encoding {};
  while (fscanf(fp, "0x%lx %x %[^\n]\n", &Addr, &Encoding, Tmp) == 3) {
    Lines.emplace_back(Tmp);
  }
  fclose(fp);
  return Lines;
}

size_t CountLinesContaining(const fextl::vector<fextl::string>& Lines, std::string_view Needle) {
  return static_cast<size_t>(std::ranges::count_if(Lines, [Needle](const auto& Line) { return Line.find(Needle) != fextl::string::npos; }));
}
#endif

// Decodes ARM64 logical-immediate bitmask fields (N, immr, imms) into the exact 64-bit mask.
bool DecodeLogicalImmediate(bool Is64, uint32_t N, uint32_t ImmR, uint32_t ImmS, uint64_t& Out) {
  if (!Is64 && N != 0) {
    return false;
  }
  const uint32_t Enc = (N << 6) | (~ImmS & 0x3FU);
  if (Enc == 0) {
    return false;
  }
  const uint32_t Len = 31U - static_cast<uint32_t>(std::countl_zero(Enc));
  if (Len < 1) {
    return false;
  }
  const uint32_t ESize = 1U << Len;
  const uint32_t Levels = ESize - 1U;
  const uint32_t S = ImmS & Levels;
  const uint32_t R = ImmR & Levels;
  if (S == Levels) {
    return false;
  }
  const uint32_t Ones = S + 1U;
  uint64_t Elem = (Ones == 64U) ? ~0ULL : ((1ULL << Ones) - 1ULL);
  if (R != 0) {
    const uint64_t Mask = (ESize == 64U) ? ~0ULL : ((1ULL << ESize) - 1ULL);
    Elem = ((Elem >> R) | (Elem << (ESize - R))) & Mask;
  }
  uint64_t Rep = Elem;
  for (uint32_t Shift = ESize; Shift < (Is64 ? 64U : 32U); Shift <<= 1) {
    Rep |= Rep << Shift;
  }
  Out = Is64 ? Rep : (Rep & 0xFFFF'FFFFULL);
  return true;
}

// Evaluates a sequence emitted by Arm64Emitter::LoadConstant (movz/movn/movk/orr-imm-zr/nop).
bool EvalLoadConstantInsns(std::span<const uint32_t> Insns, uint32_t ExpectedRd, uint64_t& OutVal) {
  uint64_t Reg = 0;
  for (uint32_t Word : Insns) {
    if (Word == 0xD503'201FU) {
      continue; // nop
    }
    const uint32_t Rd = Word & 0x1FU;
    if (Rd != ExpectedRd) {
      return false;
    }
    const bool Is64 = (Word >> 31) != 0;
    const uint32_t Op23 = (Word >> 23) & 0xFFU;
    if (Op23 == 0xA5U || Op23 == 0x25U || Op23 == 0xE5U) {
      // MOVZ (0xA5), MOVN (0x25), MOVK (0xE5)
      const uint32_t Hw = (Word >> 21) & 0x3U;
      const uint64_t Imm16 = (Word >> 5) & 0xFFFFULL;
      const uint32_t Shift = Hw * 16U;
      if (Op23 == 0xA5U) {
        Reg = Imm16 << Shift;
      } else if (Op23 == 0x25U) {
        Reg = ~(Imm16 << Shift);
      } else {
        Reg = (Reg & ~(0xFFFFULL << Shift)) | (Imm16 << Shift);
      }
      if (!Is64) {
        Reg &= 0xFFFF'FFFFULL;
      }
    } else if (Op23 == 0x64U) {
      // ORR (immediate): sf 01100100 N immr imms Rn Rd (Rn must be XZR=31)
      const uint32_t Rn = (Word >> 5) & 0x1FU;
      if (Rn != 31U) {
        return false;
      }
      const uint32_t N = (Word >> 22) & 1U;
      const uint32_t ImmR = (Word >> 16) & 0x3FU;
      const uint32_t ImmS = (Word >> 10) & 0x3FU;
      uint64_t Mask {};
      if (!DecodeLogicalImmediate(Is64, N, ImmR, ImmS, Mask)) {
        return false;
      }
      Reg = Mask;
    } else {
      return false;
    }
  }
  OutVal = Reg;
  return true;
}

class TestArm64Emitter final : public FEXCore::CPU::Arm64Emitter {
public:
  explicit TestArm64Emitter(FEXCore::Context::ContextImpl* ctx)
    : Arm64Emitter(ctx) {
    Buf = reinterpret_cast<uint8_t*>(::mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Buf != MAP_FAILED);
    SetBuffer(Buf, BufSize);
  }

  ~TestArm64Emitter() {
    if (Buf && Buf != MAP_FAILED) {
      ::munmap(Buf, BufSize);
    }
  }

  std::span<const uint32_t> EmittedWords() const {
    const size_t Bytes = GetCursorOffset();
    REQUIRE((Bytes % sizeof(uint32_t)) == 0);
    return {reinterpret_cast<const uint32_t*>(Buf), Bytes / sizeof(uint32_t)};
  }

  const uint8_t* BeginPtr() const {
    return Buf;
  }

  const uint8_t* EndPtr() const {
    return Buf + GetCursorOffset();
  }

  std::span<const uint32_t>
  EmitLoadConst(ARMEmitter::Size s, ARMEmitter::Register Reg, uint64_t Constant, PadType Pad = PadType::NOPAD, int MaxBytes = 0) {
    SetCursorOffset(0);
    LoadConstant(s, Reg, Constant, Pad, MaxBytes);
    return EmittedWords();
  }

  std::span<const uint32_t> EmitPushCalleeSaved() {
    SetCursorOffset(0);
    PushCalleeSavedRegisters();
    return EmittedWords();
  }

  std::span<const uint32_t> EmitPopCalleeSaved() {
    SetCursorOffset(0);
    PopCalleeSavedRegisters();
    return EmittedWords();
  }

  std::span<const uint32_t> EmitSpillStaticFPRsOnly() {
    SetCursorOffset(0);
    SpillStaticRegs(FEXCore::CPU::TMP1, {.GPRSpillMask = 0, .FPRs = true, .NZCV = false, .FPCR = false});
    return EmittedWords();
  }

  std::span<const uint32_t> EmitFillStaticWithFPRs() {
    SetCursorOffset(0);
    FillStaticRegs({.FPRs = true, .NZCV = false, .FPCR = false});
    return EmittedWords();
  }

  std::span<const uint32_t> EmitPushGeneral(std::span<const ARMEmitter::Register> Regs) {
    SetCursorOffset(0);
    PushGeneralRegisters(FEXCore::CPU::TMP1, Regs);
    return EmittedWords();
  }

  std::span<const uint32_t> EmitPopGeneral(std::span<const ARMEmitter::Register> Regs) {
    SetCursorOffset(0);
    PopGeneralRegisters(Regs);
    return EmittedWords();
  }

  std::span<const uint32_t> EmitPopDynamic() {
    SetCursorOffset(0);
    PopDynamicRegs();
    return EmittedWords();
  }

  std::span<const uint32_t> EmitSpillPreserveAll(bool FPRs) {
    SetCursorOffset(0);
    SpillForPreserveAllABICall(FEXCore::CPU::TMP1, FPRs);
    return EmittedWords();
  }

  std::span<const uint32_t> EmitFillPreserveAll(bool FPRs) {
    SetCursorOffset(0);
    FillForPreserveAllABICall(FPRs);
    return EmittedWords();
  }

private:
  static constexpr size_t BufSize = 64 * 1024;
  uint8_t* Buf {};
};

struct EmitterEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  std::unique_ptr<TestArm64Emitter> Emitter;

  explicit EmitterEnv(FEXCore::HostFeatures Features, bool Is64Bit = true) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    Features.ProcessFeatures.Is64BitMode = Is64Bit;

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    Emitter = std::make_unique<TestArm64Emitter>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  }

  ~EmitterEnv() {
    Emitter.reset();
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

struct CoreEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  uint64_t StopRIP {};
  uint64_t StopHandlerAddr {};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 16 * 1024;

  explicit CoreEnv(bool DisableL2Cache = false, bool DynamicL1Cache = true, std::optional<bool> ForceCSSC = std::nullopt) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, DisableL2Cache ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DYNAMICL1CACHE, DynamicL1Cache ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    if (ForceCSSC.has_value()) {
      Features.SupportsCSSC = *ForceCSSC;
    }

    CodeMem = static_cast<uint8_t*>(::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(::mmap(nullptr, DataSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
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
    StopHandlerAddr = SigCfg.ThreadStopHandlerAddressSpillSRA;
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(StopHandlerAddr));
  }

  ~CoreEnv() {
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
      ::munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      ::munmap(DataMem, DataSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
  uint64_t EmitCode(size_t Offset, std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Offset + Bytes.size() < CodeSize - 64);
    uint8_t* Dst = CodeMem + Offset;
    std::memcpy(Dst, Bytes.begin(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  void ResetState(uint16_t FCW = 0x037F) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    std::memset(Frame->State.mm, 0, sizeof(Frame->State.mm));
    std::memset(Frame->State.xmm.avx.data, 0, sizeof(Frame->State.xmm.avx.data));
    Frame->State.FCW = FCW;
    Frame->State.AbridgedFTW = 0;
    Frame->State.mxcsr = 0x1F80;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(DataMem + 8192);
    std::memcpy(DataMem + 8192, &StopRIP, sizeof(StopRIP));
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
  }

  void Run(uint64_t EntryRIP) {
    auto* Frame = Thread->CurrentFrame;
    CTX->SetFlagsFromCompactedEFLAGS(Thread, 0x202U);
    Frame->State.rip = EntryRIP;
    CTX->ExecuteThread(Thread);
    REQUIRE(Frame->State.gregs[FEXCore::X86State::REG_RSP] == reinterpret_cast<uint64_t>(DataMem + 8192 + sizeof(StopRIP)));
  }
#endif
};

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
std::atomic<uint64_t> g_F80ToF32SlowCount {0};

FEXCORE_PRESERVE_ALL_ATTR float CountedF80ToF32(uint16_t FCW, FEXCore::VectorRegType Src, FEXCore::Core::CpuStateFrame* Frame) {
  g_F80ToF32SlowCount.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle4(FCW, Src, Frame);
}

FEXCore::VectorRegType ReadTopF80(const FEXCore::Core::CpuStateFrame* Frame) {
  const uint8_t Top = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7;
  FEXCore::VectorRegType Out {};
  std::memcpy(&Out, &Frame->State.mm[Top][0], sizeof(Out));
  return Out;
}

void CheckF80Equal(FEXCore::VectorRegType Actual, FEXCore::VectorRegType Expected) {
  uint64_t ActLo {}, ActHi {}, ExpLo {}, ExpHi {};
  std::memcpy(&ActLo, &Actual, 8);
  std::memcpy(&ActHi, reinterpret_cast<const uint8_t*>(&Actual) + 8, 8);
  std::memcpy(&ExpLo, &Expected, 8);
  std::memcpy(&ExpHi, reinterpret_cast<const uint8_t*>(&Expected) + 8, 8);
  CHECK(ActLo == ExpLo);
  CHECK(ActHi == ExpHi);
}
#endif

} // namespace

TEST_CASE("DispatcherEmitterOpt - LoadConstant cross-half E=32 3-insn synthesis") {
  FEXCore::HostFeatures Features {};
  EmitterEnv Env(Features);
  auto& E = *Env.Emitter;

  // Constants where chunks {0,3} or {1,2} form a valid E=32 ARM64 logical immediate
  // while all 4 16-bit chunks are distinct non-0/non-FFFF values (previously 4 insns, now 3).
  constexpr std::array<uint64_t, 12> CrossHalf3Insn = {
    0x00FF12345678FF00ULL, // {0,3} = 0x00FF_FF00
    0x1234F00000FF5678ULL, // {1,2} = 0xF000_00FF
    0xFF001122334400FFULL, // {0,3} = 0xFF00_00FF
    0x000FAAAA5555F000ULL, // {0,3} = 0x000F_F000
    0x0F0FDEAD5678F0F0ULL, // {0,3} = 0x0F0F_F0F0 -> wait: check below!
    0xF000BEEF1234000FULL, // {0,3} = 0xF000_000F
    0x00FFFFFF12345678ULL, // {0,3} or {1,2}
    0x123400FFFF005678ULL, // {1,2} = 0x00FF_FF00
    0x00F013579BDF0F00ULL, // {0,3} = 0x00F0_0F00 -> wait: non-contiguous? Check!
    0xFFE012345678001FULL, // {0,3} = 0xFFE0_001F (16 contiguous 1s across wrap)
    0x1234800000015678ULL, // {1,2} = 0x8000_0001 (2 contiguous 1s across wrap)
    0xABCD000180001234ULL, // {1,2} = 0x0001_8000 (2 contiguous 1s in middle)
  };

  for (uint64_t C : CrossHalf3Insn) {
    CAPTURE(C);
    const auto Words = E.EmitLoadConst(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r5, C, FEXCore::CPU::Arm64Emitter::PadType::NOPAD);
    uint64_t Eval {};
    REQUIRE(EvalLoadConstantInsns(Words, 5, Eval));
    CHECK(Eval == C);
  }

  // Strictly verify exact 3-instruction count for guaranteed E=32 cross-half logical immediates.
  constexpr std::array<uint64_t, 8> Guaranteed3Insn = {
    0x00FF12345678FF00ULL, // Cross03: 0x00FF_FF00 (16 contiguous ones)
    0x1234F00000FF5678ULL, // Cross12: 0xF000_00FF (12 contiguous ones wrapping 32b)
    0xFF001122334400FFULL, // Cross03: 0xFF00_00FF (16 contiguous ones wrapping 32b)
    0x000FAAAA5555F000ULL, // Cross03: 0x000F_F000 (8 contiguous ones)
    0xF000BEEF1234000FULL, // Cross03: 0xF000_000F (8 contiguous ones wrapping 32b)
    0x123400FFFF005678ULL, // Cross12: 0x00FF_FF00 (16 contiguous ones)
    0xFFE012345678001FULL, // Cross03: 0xFFE0_001F (16 contiguous ones wrapping 32b)
    0xABCD000180001234ULL, // Cross12: 0x0001_8000 (2 contiguous ones)
  };
  for (uint64_t C : Guaranteed3Insn) {
    CAPTURE(C);
    const auto Words = E.EmitLoadConst(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r7, C, FEXCore::CPU::Arm64Emitter::PadType::NOPAD);
    CHECK(Words.size() == 3);
    uint64_t Eval {};
    REQUIRE(EvalLoadConstantInsns(Words, 7, Eval));
    CHECK(Eval == C);

    // DOPAD with MaxBytes=8 (64-bit constant = 4 16-bit segments) must pad to exact 4 instructions and evaluate identically.
    const auto Padded = E.EmitLoadConst(ARMEmitter::Size::i64Bit, ARMEmitter::Reg::r7, C, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 8);
    CHECK(Padded.size() == 4);
    uint64_t EvalPad {};
    REQUIRE(EvalLoadConstantInsns(Padded, 7, EvalPad));
    CHECK(EvalPad == C);
  }
}

TEST_CASE("DispatcherEmitterOpt - Callee-saved and general register push/pop codegen") {
  FEXCore::HostFeatures Features {};
  EmitterEnv Env(Features);
  auto& E = *Env.Emitter;

  // PushCalleeSavedRegisters: single pre-index stp (-160) + 9 offset stp = 10 insns (no st4!).
  const auto PushWords = E.EmitPushCalleeSaved();
  CHECK(PushWords.size() == 10);
#ifdef VIXL_DISASSEMBLER
  {
    const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
    CHECK(Lines.size() == 10);
    CHECK(CountLinesContaining(Lines, "st4") == 0);
    CHECK(CountLinesContaining(Lines, "stp") == 10);
    CHECK(Lines.front().find("[sp, #-160]!") != fextl::string::npos);
  }
#endif

  // PopCalleeSavedRegisters: 9 offset ldp + final post-index ldp (+160) = 10 insns (async-signal-safe).
  const auto PopWords = E.EmitPopCalleeSaved();
  CHECK(PopWords.size() == 10);
#ifdef VIXL_DISASSEMBLER
  {
    const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
    CHECK(Lines.size() == 10);
    CHECK(CountLinesContaining(Lines, "ldp") == 10);
    CHECK(Lines.back().find("[sp], #160") != fextl::string::npos);
  }
#endif

  // PushGeneralRegisters / PopGeneralRegisters: both even and odd counts.
  constexpr std::array<ARMEmitter::Register, 5> OddRegs = {
    ARMEmitter::Reg::r4, ARMEmitter::Reg::r5, ARMEmitter::Reg::r6, ARMEmitter::Reg::r7, ARMEmitter::Reg::r8,
  };
  const auto PushOdd = E.EmitPushGeneral(OddRegs);
  // 16-byte aligned size = 48: sub sp + 2 stp + 1 str = 4 insns (uses sp directly when TmpReg != sp? Wait: Emit uses sub sp + mov/offset)
  CHECK(PushOdd.size() <= 5);
  const auto PopOdd = E.EmitPopGeneral(OddRegs);
  // 2 offset ldp + 1 final post-index ldr (+48) = 3 insns!
  CHECK(PopOdd.size() == 3);
#ifdef VIXL_DISASSEMBLER
  {
    const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
    CHECK(Lines.size() == 3);
    CHECK(Lines.back().find("[sp], #48") != fextl::string::npos);
  }
#endif

  constexpr std::array<ARMEmitter::Register, 4> EvenRegs = {
    ARMEmitter::Reg::r4,
    ARMEmitter::Reg::r5,
    ARMEmitter::Reg::r6,
    ARMEmitter::Reg::r7,
  };
  const auto PopEven = E.EmitPopGeneral(EvenRegs);
  // 1 offset ldp + 1 final post-index ldp (+32) = 2 insns!
  CHECK(PopEven.size() == 2);
#ifdef VIXL_DISASSEMBLER
  {
    const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
    CHECK(Lines.size() == 2);
    CHECK(Lines.back().find("[sp], #32") != fextl::string::npos);
  }
#endif
}

TEST_CASE("DispatcherEmitterOpt - SVE256 SpillStaticRegs/FillStaticRegs mul vl addressing and 512-bit safety") {
  size_t Fill32Count = 0;
  // 256-bit SVE (SVEVectorLengthInBytes == 32): 1 add base + 16 st1b/ld1b = 17 insns (down from 32).
  {
    FEXCore::HostFeatures Features {};
    Features.ProcessFeatures.SupportsAVX = true;
    Features.ProcessFeatures.SupportsSVE256 = true;
    Features.SVEVectorLengthInBytes = 32;
    EmitterEnv Env(Features, true);
    auto& E = *Env.Emitter;

    const auto SpillWords = E.EmitSpillStaticFPRsOnly();
    CHECK(SpillWords.size() == 17);
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
      CHECK(Lines.size() == 17);
      CHECK(CountLinesContaining(Lines, "st1b") == 16);
      CHECK(CountLinesContaining(Lines, "mul vl") == 15);
    }
#endif

    const auto FillWords = E.EmitFillStaticWithFPRs();
    Fill32Count = FillWords.size();
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
      CHECK(CountLinesContaining(Lines, "ld1b") == 16);
      CHECK(CountLinesContaining(Lines, "mul vl") == 15);
    }
#endif
  }

  // 512-bit SVE (SVEVectorLengthInBytes == 64): MUST NOT use mul vl (would stride by 64B instead of 32B)!
  for (uint32_t VL : {0U, 64U}) {
    CAPTURE(VL);
    FEXCore::HostFeatures Features {};
    Features.ProcessFeatures.SupportsAVX = true;
    Features.ProcessFeatures.SupportsSVE256 = true;
    Features.SVEVectorLengthInBytes = VL;
    EmitterEnv Env(Features, true);
    auto& E = *Env.Emitter;

    const auto SpillWords = E.EmitSpillStaticFPRsOnly();
    CHECK(SpillWords.size() == 32);
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
      CHECK(CountLinesContaining(Lines, "st1b") == 16);
      CHECK(CountLinesContaining(Lines, "mul vl") == 0);
    }
#endif

    const auto FillWords = E.EmitFillStaticWithFPRs();
    CHECK(FillWords.size() == Fill32Count + 15);
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(E.BeginPtr(), E.EndPtr());
      CHECK(CountLinesContaining(Lines, "ld1b") == 16);
      CHECK(CountLinesContaining(Lines, "mul vl") == 0);
    }
#endif
  }
}

TEST_CASE("DispatcherEmitterOpt - PopDynamicRegs and PreserveAll ABI stack pop coalescing") {
  // With HasSlowVectorPairLoads = true (Apple Silicon), PopDynamicRegs and FillForPreserveAllABICall
  // coalesce vector+GPR stack pops into offset loads + a single SP release at the end.
  {
    FEXCore::HostFeatures SlowPair {};
    SlowPair.HasSlowVectorPairLoads = true;
    SlowPair.SupportsPreserveAllABI = true;
    EmitterEnv EnvSlow(SlowPair, true);

    const auto PopDynSlow = EnvSlow.Emitter->EmitPopDynamic();
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(EnvSlow.Emitter->BeginPtr(), EnvSlow.Emitter->EndPtr());
      // No repeated per-pair `add sp, sp, #32` adjustments in the coalesced path.
      CHECK(CountLinesContaining(Lines, "add sp, sp, #0x20") == 0);
      CHECK(CountLinesContaining(Lines, "ldp q") == 0);
    }
#endif

    FEXCore::HostFeatures FastPair {};
    FastPair.HasSlowVectorPairLoads = false;
    FastPair.SupportsPreserveAllABI = true;
    EmitterEnv EnvFast(FastPair, true);
    const auto PopDynFast = EnvFast.Emitter->EmitPopDynamic();
    CHECK(!PopDynSlow.empty());
    CHECK(!PopDynFast.empty());

    // FillForPreserveAllABICall(true) on HasSlowVectorPairLoads should avoid serial per-pair SP bumps.
    const auto FillPresSlow = EnvSlow.Emitter->EmitFillPreserveAll(true);
    CHECK(!FillPresSlow.empty());
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(EnvSlow.Emitter->BeginPtr(), EnvSlow.Emitter->EndPtr());
      CHECK(CountLinesContaining(Lines, "add sp, sp, #0x20") == 0);
      CHECK(CountLinesContaining(Lines, "ldp q") == 0);
    }
#endif

    // SpillForPreserveAllABICall(false) must emit cleanly without zero-offset SP sub.
    const auto SpillPresNoFPR = EnvSlow.Emitter->EmitSpillPreserveAll(false);
    CHECK(!SpillPresNoFPR.empty());
#ifdef VIXL_DISASSEMBLER
    {
      const auto Lines = DisassembleRange(EnvSlow.Emitter->BeginPtr(), EnvSlow.Emitter->EndPtr());
      CHECK(CountLinesContaining(Lines, "sub sp, sp, #0x0") == 0);
    }
#endif
  }
}

TEST_CASE("DispatcherEmitterOpt - Dispatcher hot entrypoints are 16-byte aligned and EmitI32ToExtF80 selects CSSC vs parallel csel") {
  for (bool SupportsCSSC : {false, true}) {
    CAPTURE(SupportsCSSC);
    CoreEnv Env(false, true, SupportsCSSC);
    const auto& Ptrs = Env.Thread->CurrentFrame->Pointers;

    // Verify hot dispatcher and F80 handler entrypoints are 16-byte aligned.
    CHECK((Ptrs.ExitFunctionLinker & 0xFULL) == 0);
    CHECK((Ptrs.ThreadDispatchSyscallHandler & 0xFULL) == 0);
    CHECK((Ptrs.ThreadDispatchCPUIDHandler & 0xFULL) == 0);
    CHECK((Ptrs.DispatcherLoopTop & 0xFULL) == 0);
    for (auto Idx : {FEXCore::Core::OPINDEX_F80CVTTOINT_2, FEXCore::Core::OPINDEX_F80CVTTOINT_4, FEXCore::Core::OPINDEX_F80CVTTO_4,
                     FEXCore::Core::OPINDEX_F80CVTTO_8, FEXCore::Core::OPINDEX_F80ADD, FEXCore::Core::OPINDEX_F80CVT_4,
                     FEXCore::Core::OPINDEX_F80CVT_8}) {
      CHECK((Ptrs.FallbackHandlerPointers[Idx].ABIHandler & 0xFULL) == 0);
    }

    // Verify EmitI16ToExtF80 / EmitI32ToExtF80 codegen:
    // - CSSC hosts emit flagless lsr+abs with zero nzcv save/restore.
    // - Non-CSSC hosts emit 2-cycle parallel lsr+tst+neg+csel (not 3-cycle serial asr+eor+sub)
    //   with register-only mrs/msr NZCV preservation (zero str/ldr memory spill/reload).
#ifdef VIXL_DISASSEMBLER
    for (auto Idx : {FEXCore::Core::OPINDEX_F80CVTTOINT_2, FEXCore::Core::OPINDEX_F80CVTTOINT_4}) {
      const uint64_t HandlerAddr = Ptrs.FallbackHandlerPointers[Idx].ABIHandler;
      REQUIRE(HandlerAddr != 0);
      const auto* Words = reinterpret_cast<const uint32_t*>(HandlerAddr);
      // Scan up to the first `ret` (0xD65F03C0) or at most 32 instructions.
      size_t Count = 0;
      while (Count < 32 && Words[Count] != 0xD65F'03C0U) {
        ++Count;
      }
      REQUIRE(Count < 32);
      const auto Lines = DisassembleRange(Words, Words + Count + 1);
      CHECK(CountLinesContaining(Lines, "lsr ") >= 1);
      CHECK(CountLinesContaining(Lines, "asr ") == 0);
      CHECK(CountLinesContaining(Lines, "eor ") == 0);
      CHECK(CountLinesContaining(Lines, "str ") == 0);
      CHECK(CountLinesContaining(Lines, "ldr ") == 0);
      if (SupportsCSSC) {
        CHECK(CountLinesContaining(Lines, "abs ") == 1);
        CHECK(CountLinesContaining(Lines, "nzcv") == 0);
        CHECK(CountLinesContaining(Lines, "tst ") == 0);
        CHECK(CountLinesContaining(Lines, "csel ") == 0);
      } else {
        CHECK(CountLinesContaining(Lines, "abs ") == 0);
        CHECK(CountLinesContaining(Lines, "tst ") == 1);
        CHECK(CountLinesContaining(Lines, "neg ") == 1);
        CHECK(CountLinesContaining(Lines, "csel ") == 1);
        CHECK(CountLinesContaining(Lines, "mrs ") == 1);
        CHECK(CountLinesContaining(Lines, "msr ") == 1);
      }
    }
#endif
  }
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
TEST_CASE("DispatcherEmitterOpt - Indirect dispatch L1/L2 lookup and UnlinkedExit execution") {
  for (bool DisableL2 : {false, true}) {
    CAPTURE(DisableL2);
    CoreEnv Env(DisableL2);

    // Emit 16 tiny leaf functions in guest CodeMem:
    //   add rax, <k>; ret   (48 83 C0 <k> C3)
    std::array<uint64_t, 16> Targets {};
    for (size_t i = 0; i < Targets.size(); ++i) {
      const uint8_t K = static_cast<uint8_t>(i + 1);
      Targets[i] = Env.EmitCode(0x1000 + i * 0x100, {0x48, 0x83, 0xC0, K, 0xC3});
    }
    std::memcpy(Env.DataMem, Targets.data(), sizeof(Targets));

    // Driver loop calling all 16 targets indirectly via `call qword ptr [rsi + rcx*8]` 4 times (64 calls):
    //   xor eax, eax              (31 C0)
    //   xor ecx, ecx              (31 C9)
    // loop:
    //   mov rdx, rcx              (48 89 CA)
    //   and edx, 15               (83 E2 0F)
    //   call qword ptr [rsi+rdx*8](FF 14 D6)
    //   inc ecx                   (FF C1)
    //   cmp ecx, 64               (83 F9 40)
    //   jb loop                   (72 F0)
    //   ret                       (C3)
    const uint64_t Driver = Env.EmitCode(
      0x100, {
               0x31, 0xC0, 0x31, 0xC9, 0x48, 0x89, 0xCA, 0x83, 0xE2, 0x0F, 0xFF, 0x14, 0xD6, 0xFF, 0xC1, 0x83, 0xF9, 0x40, 0x72, 0xF0, 0xC3,
             });

    Env.ResetState();
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataMem);
    Env.Run(Driver);

    // Sum(1..16) = 136; 4 rounds = 544.
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 544ULL);

    // Clear L1 entries while keeping L2/L3 warm and re-run to force L1 miss -> L2/NoBlock fast refill!
    {
      auto* LC = Env.Thread->LookupCache.get();
      const size_t NumSets = (LC->GetScaledL1PointerMask() / sizeof(FEXCore::LookupCache::L1Set)) + 1;
      FEXCore::LookupCache::ClearL1Table(reinterpret_cast<FEXCore::LookupCache::L1Set*>(LC->GetL1Pointer()), NumSets);
    }
    Env.ResetState();
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.DataMem);
    Env.Run(Driver);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 544ULL);
  }
}

TEST_CASE("DispatcherEmitterOpt - Inline F80 integer/float converters preserve NZCV and +0.0 fast path") {
  CoreEnv Env(false);

  // 1. fiadd word [rdx] (DE 02) via EmitI16ToExtF80, preserving live x86 NZCV flags from `cmp rdi, rsi`.
  const uint64_t Fiadd16Entry = Env.EmitCode(0x200, {
                                                      0xD9,
                                                      0xEE, // fldz (+0.0)
                                                      0x48,
                                                      0x39,
                                                      0xF7, // cmp rdi, rsi
                                                      0xDE,
                                                      0x02, // fiadd word ptr [rdx] -> EmitI16ToExtF80
                                                      0x9C, // pushfq
                                                      0x58, // pop rax
                                                      0xC3, // ret
                                                    });

  // 2. fiadd dword [rdx] (DA 02) via EmitI32ToExtF80, preserving live x86 NZCV flags from `cmp rdi, rsi`.
  const uint64_t Fiadd32Entry = Env.EmitCode(0x240, {
                                                      0xD9,
                                                      0xEE, // fldz (+0.0)
                                                      0x48,
                                                      0x39,
                                                      0xF7, // cmp rdi, rsi
                                                      0xDA,
                                                      0x02, // fiadd dword ptr [rdx] -> EmitI32ToExtF80
                                                      0x9C, // pushfq
                                                      0x58, // pop rax
                                                      0xC3, // ret
                                                    });

  // 3. fld dword [rdx] (D9 02) and fld qword [rdx] (DD 02).
  const uint64_t Fld32Entry = Env.EmitCode(0x280, {0xD9, 0x02, 0xC3});
  const uint64_t Fld64Entry = Env.EmitCode(0x2C0, {0xDD, 0x02, 0xC3});

  // 4. fstp dword [rdx] (D9 1A).
  const uint64_t Fstp32Entry = Env.EmitCode(0x300, {0xD9, 0x1A, 0xC3});

  auto* Frame = Env.Thread->CurrentFrame;
  const uint64_t ValAddr = reinterpret_cast<uint64_t>(Env.DataMem + 256);

  // Verify fiadd m16 (EmitI16ToExtF80) across edge cases + live NZCV preservation.
  constexpr std::array<int16_t, 7> I16Cases = {
    0, 1, -1, 42, -1234, std::numeric_limits<int16_t>::min(), std::numeric_limits<int16_t>::max()};
  for (int16_t V : I16Cases) {
    CAPTURE(V);
    std::memcpy(Env.DataMem + 256, &V, sizeof(V));
    Env.ResetState();
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0x8000'0000'0000'0000ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 1ULL; // OF=1 (0x800), SF=0, ZF=0, CF=0
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
    Env.Run(Fiadd16Entry);

    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x800ULL);
    const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTOINT>::handle2(0x037F, V, Frame);
    CheckF80Equal(ReadTopF80(Frame), Expected);
  }

  // Verify fiadd m32 (EmitI32ToExtF80) across edge cases + live NZCV preservation (with CF=1, SF=1).
  constexpr std::array<int32_t, 8> I32Cases = {
    0, 1, -1, 1024, -65537, 0x12345678, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(),
  };
  for (int32_t V : I32Cases) {
    CAPTURE(V);
    std::memcpy(Env.DataMem + 256, &V, sizeof(V));
    Env.ResetState();
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = 5ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 10ULL; // CF=1 (0x001), SF=1 (0x080)
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
    Env.Run(Fiadd32Entry);

    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x081ULL);
    const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTOINT>::handle4(0x037F, V, Frame);
    CheckF80Equal(ReadTopF80(Frame), Expected);
  }

  // Verify fld m32 (EmitF32ToExtF80) across +0, -0, normal, subnormal, +Inf, -Inf, QNaN, SNaN.
  constexpr std::array<uint32_t, 9> F32Bits = {
    0x0000'0000U, // +0.0
    0x8000'0000U, // -0.0
    0x3F80'0000U, // +1.0
    0xBF80'0000U, // -1.0
    0x0000'0001U, // +min_subnormal
    0x8040'0000U, // -subnormal
    0x7F80'0000U, // +Inf
    0xFF80'0000U, // -Inf
    0x7FC0'1234U, // +QNaN
  };
  for (uint32_t Bits : F32Bits) {
    CAPTURE(Bits);
    float FVal {};
    std::memcpy(&FVal, &Bits, sizeof(FVal));
    std::memcpy(Env.DataMem + 256, &Bits, sizeof(Bits));
    Env.ResetState();
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
    Env.Run(Fld32Entry);

    const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTO>::handle4(0x037F, FVal, Frame);
    CheckF80Equal(ReadTopF80(Frame), Expected);
  }

  // Verify fld m64 (EmitF64ToExtF80) across +0, -0, normal, subnormal, +Inf, -Inf, QNaN.
  constexpr std::array<uint64_t, 9> F64Bits = {
    0x0000'0000'0000'0000ULL, // +0.0
    0x8000'0000'0000'0000ULL, // -0.0
    0x3FF0'0000'0000'0000ULL, // +1.0
    0xBFF0'0000'0000'0000ULL, // -1.0
    0x0000'0000'0000'0001ULL, // +min_subnormal
    0x8008'0000'0000'0000ULL, // -subnormal
    0x7FF0'0000'0000'0000ULL, // +Inf
    0xFFF0'0000'0000'0000ULL, // -Inf
    0x7FF8'0000'1234'5678ULL, // +QNaN
  };
  for (uint64_t Bits : F64Bits) {
    CAPTURE(Bits);
    double DVal {};
    std::memcpy(&DVal, &Bits, sizeof(DVal));
    std::memcpy(Env.DataMem + 256, &Bits, sizeof(Bits));
    Env.ResetState();
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
    Env.Run(Fld64Entry);

    const auto Expected = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTTO>::handle8(0x037F, DVal, Frame);
    CheckF80Equal(ReadTopF80(Frame), Expected);
  }

  // Verify FABI_F32_I16_F80_PTR +0.0 fast path under non-default rounding modes (RC = 1, 2, 3),
  // where EmitF80ToFloat takes Slow -> FABI_F32_I16_F80_PTR.
  Frame->Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F80CVT_4].Func = reinterpret_cast<uint64_t>(&CountedF80ToF32);
  for (uint16_t RC : {uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
    const uint16_t FCW = static_cast<uint16_t>(0x037FU | (RC << 10));
    // +0.0 hits FABI_F32_I16_F80_PTR fast path (0 slow calls!).
    {
      Env.ResetState(FCW);
      Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 7;
      Frame->State.AbridgedFTW = 1U << 7;
      const X80SoftFloat PosZero(0, 0, 0);
      std::memcpy(&Frame->State.mm[7][0], &PosZero, sizeof(PosZero));
      uint32_t OutBits = 0xDEAD'BEEFU;
      std::memcpy(Env.DataMem + 256, &OutBits, sizeof(OutBits));
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
      g_F80ToF32SlowCount.store(0, std::memory_order_relaxed);
      Env.Run(Fstp32Entry);
      std::memcpy(&OutBits, Env.DataMem + 256, sizeof(OutBits));
      CHECK(OutBits == 0x0000'0000U);
      CHECK(g_F80ToF32SlowCount.load() == 0);
    }
    // -0.0 takes slow fallback and produces exact -0.0f (0x80000000).
    {
      Env.ResetState(FCW);
      Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 7;
      Frame->State.AbridgedFTW = 1U << 7;
      const X80SoftFloat NegZero(1, 0, 0);
      std::memcpy(&Frame->State.mm[7][0], &NegZero, sizeof(NegZero));
      uint32_t OutBits = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
      g_F80ToF32SlowCount.store(0, std::memory_order_relaxed);
      Env.Run(Fstp32Entry);
      std::memcpy(&OutBits, Env.DataMem + 256, sizeof(OutBits));
      CHECK(OutBits == 0x8000'0000U);
      CHECK(g_F80ToF32SlowCount.load() == 1);
    }
  }
}
#endif

TEST_CASE("DispatcherEmitterOpt - LookupCache GrowL1Table and ShrinkL1Table skip untouched zero pages") {
  using FEXCore::LookupCache;
  using L1Set = LookupCache::L1Set;

  const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  REQUIRE(PageSize >= 4096);
  REQUIRE((PageSize % sizeof(L1Set)) == 0);
  const size_t SetsPerPage = PageSize / sizeof(L1Set);

  // GrowL1Table: 8 lower pages -> 16 total pages; only page 2 is populated.
  // Protect all untouched pages in BOTH lower and upper halves as PROT_READ so any spurious write faults!
  {
    constexpr size_t LowerPages = 8;
    const size_t NumSets = LowerPages * SetsPerPage;
    const size_t TotalBytes = NumSets * 2 * sizeof(L1Set);
    auto* Mem = static_cast<uint8_t*>(::mmap(nullptr, TotalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    auto* Table = reinterpret_cast<L1Set*>(Mem);

    // Populate a few sets strictly inside lower page 2 (including Way 0 empty / Way 1 populated).
    std::vector<uint64_t> Addrs;
    const size_t Page2Start = 2 * SetsPerPage;
    const size_t Page2End = Page2Start + SetsPerPage;
    for (uint64_t Addr = 0x1000'0000ULL; Addrs.size() < 24; Addr += 0x10) {
      const size_t Idx = LookupCache::HashL1Index(Addr) & (NumSets - 1);
      if (Idx >= Page2Start && Idx < Page2End) {
        auto& Set = Table[Idx];
        if (Set.Ways[0].GuestCode == 0 && Set.Ways[1].GuestCode == 0) {
          // Put some entries in Way 1 only to test Way 1 -> Way 0 promotion too!
          if ((Addrs.size() & 1U) != 0) {
            Set.Ways[1] = {Addr + 0x5000'0000ULL, Addr};
          } else {
            Set.Ways[0] = {Addr + 0x5000'0000ULL, Addr};
          }
          Addrs.push_back(Addr);
        }
      }
    }

    // Protect all pages EXCEPT lower page 2 and upper page (LowerPages + 2).
    for (size_t p = 0; p < LowerPages * 2; ++p) {
      if (p != 2 && p != LowerPages + 2) {
        REQUIRE(::mprotect(Mem + p * PageSize, PageSize, PROT_READ) == 0);
      }
    }

    LookupCache::GrowL1Table(Table, NumSets);

    for (uint64_t Addr : Addrs) {
      const size_t BigIdx = LookupCache::HashL1Index(Addr) & (NumSets * 2 - 1);
      const auto& Set = Table[BigIdx];
      const bool Found = (Set.Ways[0].GuestCode == Addr && Set.Ways[0].HostCode == Addr + 0x5000'0000ULL) ||
                         (Set.Ways[1].GuestCode == Addr && Set.Ways[1].HostCode == Addr + 0x5000'0000ULL);
      CHECK(Found);
    }

    REQUIRE(::munmap(Mem, TotalBytes) == 0);
  }

  // ShrinkL1Table: 16 total pages -> 8 lower pages; only upper page (8 + 3) is populated.
  // Protect all other pages (both lower and upper, except lower page 3 and upper page 11) as PROT_READ!
  {
    constexpr size_t LowerPages = 8;
    const size_t NumSets = LowerPages * SetsPerPage;
    const size_t TotalBytes = NumSets * 2 * sizeof(L1Set);
    auto* Mem = static_cast<uint8_t*>(::mmap(nullptr, TotalBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    auto* Table = reinterpret_cast<L1Set*>(Mem);

    std::vector<uint64_t> Addrs;
    const size_t UpperPage3Start = (LowerPages + 3) * SetsPerPage;
    const size_t UpperPage3End = UpperPage3Start + SetsPerPage;
    for (uint64_t Addr = 0x2000'0000ULL; Addrs.size() < 24; Addr += 0x10) {
      const size_t BigIdx = LookupCache::HashL1Index(Addr) & (NumSets * 2 - 1);
      if (BigIdx >= UpperPage3Start && BigIdx < UpperPage3End) {
        auto& Set = Table[BigIdx];
        if (Set.Ways[0].GuestCode == 0 && Set.Ways[1].GuestCode == 0) {
          Set.Ways[(Addrs.size() & 1U)] = {Addr + 0x6000'0000ULL, Addr};
          Addrs.push_back(Addr);
        }
      }
    }

    for (size_t p = 0; p < LowerPages * 2; ++p) {
      if (p != 3 && p != LowerPages + 3) {
        REQUIRE(::mprotect(Mem + p * PageSize, PageSize, PROT_READ) == 0);
      }
    }

    LookupCache::ShrinkL1Table(Table, NumSets);

    for (uint64_t Addr : Addrs) {
      const size_t SmallIdx = LookupCache::HashL1Index(Addr) & (NumSets - 1);
      const auto& Set = Table[SmallIdx];
      const bool Found = (Set.Ways[0].GuestCode == Addr && Set.Ways[0].HostCode == Addr + 0x6000'0000ULL) ||
                         (Set.Ways[1].GuestCode == Addr && Set.Ways[1].HostCode == Addr + 0x6000'0000ULL);
      CHECK(Found);
    }

    REQUIRE(::munmap(Mem, TotalBytes) == 0);
  }
}

TEST_CASE("DispatcherEmitterOpt - LookupCache TryFindBlockNoFP LastCachedPageIdx hit and invalidation safety") {
  // DisableL2Cache=true + DynamicL1Cache=false so every call exercises TryFindBlockNoFP L3 + CachedCodePages + direct L1Bucket refill.
  CoreEnv Env(true, false);
  auto* Thread = Env.Thread;
  auto* LC = Thread->LookupCache.get();

  // Populate 64 blocks on the same guest page + multi-page blocks.
  constexpr uint64_t BasePage = 0x4000'0000ULL;
  std::vector<uint64_t> SinglePageAddrs;
  for (uint64_t i = 0; i < 64; ++i) {
    const uint64_t Guest = BasePage + i * 0x20ULL;
    const uint64_t Host = 0x7000'0000ULL + i * 0x100ULL;
    const std::array<uint64_t, 1> Pages = {BasePage};
    LC->AddBlockMapping(Thread, Guest, Pages, reinterpret_cast<void*>(Host));
    SinglePageAddrs.push_back(Guest);
  }

  // Multi-page block spanning 3 pages.
  constexpr uint64_t MultiGuest = 0x4001'0FF0ULL;
  constexpr uint64_t MultiHost = 0x7100'0000ULL;
  const std::array<uint64_t, 3> MultiPages = {0x4001'0000ULL, 0x4001'1000ULL, 0x4001'2000ULL};
  LC->AddBlockMapping(Thread, MultiGuest, MultiPages, reinterpret_cast<void*>(MultiHost));

  auto ClearL1Only = [LC]() {
    const size_t NumSets = (LC->GetScaledL1PointerMask() / sizeof(FEXCore::LookupCache::L1Set)) + 1;
    FEXCore::LookupCache::ClearL1Table(reinterpret_cast<FEXCore::LookupCache::L1Set*>(LC->GetL1Pointer()), NumSets);
  };

  // Clear L1 so TryFindBlockNoFP must hit L3 + CachedCodePages (exercising LastCachedPageIdx!).
  ClearL1Only();

  // Repeated same-page lookups exercise LastCachedPageIdx fast path + direct L1Bucket refill.
  for (size_t i = 0; i < SinglePageAddrs.size(); ++i) {
    const uint64_t Guest = SinglePageAddrs[i];
    const uintptr_t ExpectedHost = 0x7000'0000ULL + i * 0x100ULL;
    CHECK(LC->TryFindBlockNoFP(Thread, Guest) == ExpectedHost);
    CHECK(LC->LookupL1(Guest) == ExpectedHost);
  }
  CHECK(LC->TryFindBlockNoFP(Thread, MultiGuest) == MultiHost);

  // Insert 300 additional distinct pages to force CachedCodePages rehashing/reallocation,
  // then invalidate BasePage and verify LastCachedPageIdx never returns stale entries or faults.
  for (uint64_t p = 1; p <= 300; ++p) {
    const uint64_t PageAddr = 0x5000'0000ULL + p * 0x1000ULL;
    const std::array<uint64_t, 1> Pages = {PageAddr};
    LC->AddBlockMapping(Thread, PageAddr + 0x10, Pages, reinterpret_cast<void*>(0x8000'0000ULL + p * 0x40ULL));
  }

  // Re-prime LastCachedPageIdx on BasePage, then invalidate BasePage completely.
  ClearL1Only();
  CHECK(LC->TryFindBlockNoFP(Thread, SinglePageAddrs[0]) == 0x7000'0000ULL);
  {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Thread);
    Env.CTX->InvalidateCodeBuffersCodeRange(BasePage, 0x1000);
    Env.CTX->InvalidateThreadCachedCodeRange(Thread, BasePage, 0x1000);
  }
  CHECK(LC->TryFindBlockNoFP(Thread, SinglePageAddrs[0]) == 0);
  CHECK(LC->TryFindBlockNoFP(Thread, SinglePageAddrs[32]) == 0);

  // Unrelated pages must still resolve cleanly via TryFindBlockNoFP after invalidation + rehash!
  const uint64_t SurvivorGuest = 0x5000'0000ULL + 150 * 0x1000ULL + 0x10;
  const uintptr_t SurvivorHost = 0x8000'0000ULL + 150 * 0x40ULL;
  ClearL1Only();
  CHECK(LC->TryFindBlockNoFP(Thread, SurvivorGuest) == SurvivorHost);
}
