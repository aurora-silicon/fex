// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Common/SoftFloat.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Interpreter/Fallbacks/F80Fallbacks.h"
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
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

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
    SpillForPreserveAllABICall(FEXCore::CPU::TMP1, FPRs, true);
    return EmittedWords();
  }

  std::span<const uint32_t> EmitFillPreserveAll(bool FPRs) {
    SetCursorOffset(0);
    FillForPreserveAllABICall(FPRs, true);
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

  // Verify EmitF80ToFloat handles both +0.0 and -0.0 natively across RC = 1, 2, 3 (0 slow calls),
  // while a subnormal still falls back to CountedF80ToF32 (1 slow call) with exact IEEE bits.
  Frame->Pointers.FallbackHandlerPointers[FEXCore::Core::OPINDEX_F80CVT_4].Func = reinterpret_cast<uint64_t>(&CountedF80ToF32);
  for (uint16_t RC : {uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
    const uint16_t FCW = static_cast<uint16_t>(0x037FU | (RC << 10));
    // +0.0 handled natively by EmitF80ToFloat (0 slow calls!).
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
    // -0.0 also handled natively by EmitF80ToFloat (0 slow calls, exact -0.0f = 0x80000000).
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
      CHECK(g_F80ToF32SlowCount.load() == 0);
    }
    // Subnormal input takes slow fallback (1 slow call) and matches SoftFloat exactly.
    {
      Env.ResetState(FCW);
      Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 7;
      Frame->State.AbridgedFTW = 1U << 7;
      const X80SoftFloat NegSubnormal(1, 0, 1);
      FEXCore::VectorRegType Vec {};
      std::memcpy(&Vec, &NegSubnormal, sizeof(NegSubnormal));
      std::memcpy(&Frame->State.mm[7][0], &NegSubnormal, sizeof(NegSubnormal));
      uint32_t OutBits = 0xDEAD'BEEFU;
      std::memcpy(Env.DataMem + 256, &OutBits, sizeof(OutBits));
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
      g_F80ToF32SlowCount.store(0, std::memory_order_relaxed);
      Env.Run(Fstp32Entry);
      std::memcpy(&OutBits, Env.DataMem + 256, sizeof(OutBits));
      const float Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle4(FCW, Vec, Frame);
      uint32_t RefBits = 0;
      std::memcpy(&RefBits, &Ref, sizeof(RefBits));
      CHECK(OutBits == RefBits);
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

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64) || defined(__aarch64__)
namespace {
std::atomic<uint64_t> g_SlowCounter {0};

template<FEXCore::IR::IROps Op>
FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType CountedUnaryF80(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<Op>::handle(FCW, A, Frame);
}

template<FEXCore::IR::IROps Op>
FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegType
CountedBinaryF80(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::VectorRegType B, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<Op>::handle(FCW, A, B, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR uint64_t CountedF80Cmp(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::VectorRegType B,
                                                 FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CMP>::handle(FCW, A, B, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR double CountedF80ToF64(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle8(FCW, A, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR int16_t CountedF80ToI16(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle2(FCW, A, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR int32_t CountedF80ToI32(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle4(FCW, A, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR int64_t CountedF80ToI64(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle8(FCW, A, Frame);
}

FEXCORE_PRESERVE_ALL_ATTR FEXCore::VectorRegPairType CountedF80SinCos(uint16_t FCW, FEXCore::VectorRegType A, FEXCore::Core::CpuStateFrame* Frame) {
  g_SlowCounter.fetch_add(1, std::memory_order_relaxed);
  return FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SINCOS>::handle(FCW, A, Frame);
}

FEXCore::VectorRegType PackF80(uint16_t SignExp, uint64_t Sig) {
  X80SoftFloat V {};
  V.Significand = Sig;
  V.Top.Raw = SignExp;
  return V;
}

void LoadStack1(FEXCore::Core::CpuStateFrame* Frame, FEXCore::VectorRegType ST0) {
  Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 7;
  Frame->State.AbridgedFTW = 1U << 7;
  std::memcpy(&Frame->State.mm[7][0], &ST0, sizeof(ST0));
}

void LoadStack2(FEXCore::Core::CpuStateFrame* Frame, FEXCore::VectorRegType ST0, FEXCore::VectorRegType ST1) {
  Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] = 6;
  Frame->State.AbridgedFTW = (1U << 6) | (1U << 7);
  std::memcpy(&Frame->State.mm[6][0], &ST0, sizeof(ST0));
  std::memcpy(&Frame->State.mm[7][0], &ST1, sizeof(ST1));
}
} // namespace

TEST_CASE("DispatcherEmitterOpt - F80Handlers directed RC, edge cases, BCD SWAR, transcendentals, and zero-spill Cmp") {
  CoreEnv Env(false);
  auto* Frame = Env.Thread->CurrentFrame;
  auto& Ptrs = Frame->Pointers.FallbackHandlerPointers;

  Ptrs[FEXCore::Core::OPINDEX_F80ADD].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80ADD>);
  Ptrs[FEXCore::Core::OPINDEX_F80SUB].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80SUB>);
  Ptrs[FEXCore::Core::OPINDEX_F80MUL].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80MUL>);
  Ptrs[FEXCore::Core::OPINDEX_F80DIV].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80DIV>);
  Ptrs[FEXCore::Core::OPINDEX_F80CMP].Func = reinterpret_cast<uint64_t>(&CountedF80Cmp);
  Ptrs[FEXCore::Core::OPINDEX_F80CVT_4].Func = reinterpret_cast<uint64_t>(&CountedF80ToF32);
  Ptrs[FEXCore::Core::OPINDEX_F80CVT_8].Func = reinterpret_cast<uint64_t>(&CountedF80ToF64);
  Ptrs[FEXCore::Core::OPINDEX_F80CVTINT_2].Func = reinterpret_cast<uint64_t>(&CountedF80ToI16);
  Ptrs[FEXCore::Core::OPINDEX_F80CVTINT_4].Func = reinterpret_cast<uint64_t>(&CountedF80ToI32);
  Ptrs[FEXCore::Core::OPINDEX_F80CVTINT_8].Func = reinterpret_cast<uint64_t>(&CountedF80ToI64);
  Ptrs[FEXCore::Core::OPINDEX_F80BCDLOAD].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80BCDLOAD>);
  Ptrs[FEXCore::Core::OPINDEX_F80BCDSTORE].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80BCDSTORE>);
  Ptrs[FEXCore::Core::OPINDEX_F80SIN].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80SIN>);
  Ptrs[FEXCore::Core::OPINDEX_F80COS].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80COS>);
  Ptrs[FEXCore::Core::OPINDEX_F80SINCOS].Func = reinterpret_cast<uint64_t>(&CountedF80SinCos);
  Ptrs[FEXCore::Core::OPINDEX_F80TAN].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80TAN>);
  Ptrs[FEXCore::Core::OPINDEX_F80F2XM1].Func = reinterpret_cast<uint64_t>(&CountedUnaryF80<FEXCore::IR::OP_F80F2XM1>);
  Ptrs[FEXCore::Core::OPINDEX_F80FYL2X].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80FYL2X>);
  Ptrs[FEXCore::Core::OPINDEX_F80FYL2XP1].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80FYL2XP1>);
  Ptrs[FEXCore::Core::OPINDEX_F80ATAN].Func = reinterpret_cast<uint64_t>(&CountedBinaryF80<FEXCore::IR::OP_F80ATAN>);

  // Each guest snippet brackets the x87 op with `cmp rdi, rsi; <op>; pushfq; pop rax; ret` to verify NZCV preservation.
  const uint64_t FcomEntry = Env.EmitCode(0x200, {0x48, 0x39, 0xF7, 0xD8, 0xD1, 0x9C, 0x58, 0xC3});
  const uint64_t FaddpEntry = Env.EmitCode(0x240, {0x48, 0x39, 0xF7, 0xDE, 0xC1, 0x9C, 0x58, 0xC3});
  const uint64_t FsubpEntry = Env.EmitCode(0x280, {0x48, 0x39, 0xF7, 0xDE, 0xE9, 0x9C, 0x58, 0xC3});
  const uint64_t FmulpEntry = Env.EmitCode(0x2C0, {0x48, 0x39, 0xF7, 0xDE, 0xC9, 0x9C, 0x58, 0xC3});
  const uint64_t FdivpEntry = Env.EmitCode(0x300, {0x48, 0x39, 0xF7, 0xDE, 0xF9, 0x9C, 0x58, 0xC3});
  const uint64_t Fstp32Entry = Env.EmitCode(0x340, {0x48, 0x39, 0xF7, 0xD9, 0x1A, 0x9C, 0x58, 0xC3});
  const uint64_t Fstp64Entry = Env.EmitCode(0x380, {0x48, 0x39, 0xF7, 0xDD, 0x1A, 0x9C, 0x58, 0xC3});
  const uint64_t Fistp16Entry = Env.EmitCode(0x3C0, {0x48, 0x39, 0xF7, 0xDF, 0x1A, 0x9C, 0x58, 0xC3});
  const uint64_t Fistp32Entry = Env.EmitCode(0x400, {0x48, 0x39, 0xF7, 0xDB, 0x1A, 0x9C, 0x58, 0xC3});
  const uint64_t Fistp64Entry = Env.EmitCode(0x440, {0x48, 0x39, 0xF7, 0xDF, 0x3A, 0x9C, 0x58, 0xC3});
  const uint64_t FbldEntry = Env.EmitCode(0x480, {0x48, 0x39, 0xF7, 0xDF, 0x22, 0x9C, 0x58, 0xC3});
  const uint64_t FbstpEntry = Env.EmitCode(0x4C0, {0x48, 0x39, 0xF7, 0xDF, 0x32, 0x9C, 0x58, 0xC3});
  const uint64_t FsinEntry = Env.EmitCode(0x500, {0x48, 0x39, 0xF7, 0xD9, 0xFE, 0x9C, 0x58, 0xC3});
  const uint64_t FcosEntry = Env.EmitCode(0x540, {0x48, 0x39, 0xF7, 0xD9, 0xFF, 0x9C, 0x58, 0xC3});
  const uint64_t FsincosEntry = Env.EmitCode(0x580, {0x48, 0x39, 0xF7, 0xD9, 0xFB, 0x9C, 0x58, 0xC3});
  const uint64_t FptanEntry = Env.EmitCode(0x5C0, {0x48, 0x39, 0xF7, 0xD9, 0xF2, 0x9C, 0x58, 0xC3});
  const uint64_t F2xm1Entry = Env.EmitCode(0x600, {0x48, 0x39, 0xF7, 0xD9, 0xF0, 0x9C, 0x58, 0xC3});
  const uint64_t Fyl2xEntry = Env.EmitCode(0x640, {0x48, 0x39, 0xF7, 0xD9, 0xF1, 0x9C, 0x58, 0xC3});
  const uint64_t Fyl2xp1Entry = Env.EmitCode(0x680, {0x48, 0x39, 0xF7, 0xD9, 0xF9, 0x9C, 0x58, 0xC3});
  const uint64_t FpatanEntry = Env.EmitCode(0x6C0, {0x48, 0x39, 0xF7, 0xD9, 0xF3, 0x9C, 0x58, 0xC3});

  const uint64_t ValAddr = reinterpret_cast<uint64_t>(Env.DataMem + 256);

  auto SetupNZCVCheck = [&]() {
    // cmp 5, 10 -> CF=1 (0x001), SF=1 (0x080), ZF=0, OF=0
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = 5ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = 10ULL;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = ValAddr;
  };
  auto VerifyNZCVPreserved = [&]() {
    CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0x8C1ULL) == 0x081ULL);
  };

  // 1. Zero-spill F80Cmp across Cartesian grid of normals, +/-0, subnormals, unnormal, Inf, NaN.
  {
    const std::array<FEXCore::VectorRegType, 18> CmpVals = {
      PackF80(0x0000, 0),                        // +0.0
      PackF80(0x8000, 0),                        // -0.0
      PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), // +1.0
      PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), // +1.0 + 1 ULP
      PackF80(0x3FFF, 0xFFFF'FFFF'FFFF'FFFFULL), // +2.0 - 1 ULP
      PackF80(0x4000, 0x8000'0000'0000'0000ULL), // +2.0
      PackF80(0xBFFF, 0x8000'0000'0000'0000ULL), // -1.0
      PackF80(0xBFFF, 0x8000'0000'0000'0001ULL), // -1.0 - 1 ULP
      PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), // -2.0 + 1 ULP
      PackF80(0xC000, 0x8000'0000'0000'0000ULL), // -2.0
      PackF80(0x2000, 0x8000'0000'0000'0000ULL), // low edge of fast range
      PackF80(0x5FFF, 0xFFFF'FFFF'FFFF'FFFFULL), // high edge of fast range
      PackF80(0x0001, 0x8000'0000'0000'0000ULL), // min normal (slow)
      PackF80(0x0000, 0x0000'0000'0000'0001ULL), // subnormal (slow)
      PackF80(0x4000, 0x0000'0000'0000'0001ULL), // unnormal (slow)
      PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), // +Inf (slow)
      PackF80(0xFFFF, 0x8000'0000'0000'0000ULL), // -Inf (slow)
      PackF80(0x7FFF, 0xC000'0000'0000'0001ULL), // QNaN (slow)
    };
    auto IsFastCmp = [](size_t idx) {
      return idx < 12;
    };
    for (size_t i = 0; i < CmpVals.size(); ++i) {
      for (size_t j = 0; j < CmpVals.size(); ++j) {
        CAPTURE(i, j);
        Env.ResetState(0x037F);
        LoadStack2(Frame, CmpVals[i], CmpVals[j]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FcomEntry);
        VerifyNZCVPreserved();

        const uint8_t ActC0 = Frame->State.flags[FEXCore::X86State::X87FLAG_C0_LOC];
        const uint8_t ActC2 = Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC];
        const uint8_t ActC3 = Frame->State.flags[FEXCore::X86State::X87FLAG_C3_LOC];
        const uint64_t RefFlags = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CMP>::handle(0x037F, CmpVals[i], CmpVals[j], Frame);
        CHECK(ActC0 == ((RefFlags >> FEXCore::IR::FCMP_FLAG_LT) & 1U));
        CHECK(ActC2 == ((RefFlags >> FEXCore::IR::FCMP_FLAG_UNORDERED) & 1U));
        CHECK(ActC3 == ((RefFlags >> FEXCore::IR::FCMP_FLAG_EQ) & 1U));
        if (IsFastCmp(i) && IsFastCmp(j)) {
          CHECK(g_SlowCounter.load() == 0);
        }
      }
    }
  }

  // 2. Zero-spill F80Mul & F80Div across ALL 4 RC (0..3) x ALL 4 PC (0..3).
  {
    const std::array<FEXCore::VectorRegType, 10> MulDivVals = {
      PackF80(0x0000, 0),                        // +0.0
      PackF80(0x8000, 0),                        // -0.0
      PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), // +1.0
      PackF80(0xBFFF, 0xC000'0000'0000'0000ULL), // -1.5
      PackF80(0x4000, 0xAAAA'AAAA'AAAA'AAABULL), // ~+2.666...
      PackF80(0xC001, 0xFFFF'FFFF'FFFF'FFFFULL), // max mantissa
      PackF80(0x3FFF, 0x8000'0000'0000'0800ULL), // double-PC tie probe
      PackF80(0x3FFF, 0x8000'0100'0000'0000ULL), // float-PC tie probe
      PackF80(0x5FFE, 0xFFFF'FFFF'FFFF'FFFFULL), // near overflow product
      PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), // +Inf (slow)
    };
    for (uint16_t PC : {uint16_t {0}, uint16_t {2}, uint16_t {3}}) {
      for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
        const uint16_t FCW = static_cast<uint16_t>(0x007FU | (PC << 8) | (RC << 10));
        for (size_t i = 0; i < MulDivVals.size(); ++i) {
          for (size_t j = 0; j < MulDivVals.size(); ++j) {
            CAPTURE(PC, RC, i, j);
            // F80Mul: fmulp computes ST1 * ST0
            {
              Env.ResetState(FCW);
              LoadStack2(Frame, MulDivVals[j], MulDivVals[i]);
              SetupNZCVCheck();
              g_SlowCounter.store(0, std::memory_order_relaxed);
              Env.Run(FmulpEntry);
              VerifyNZCVPreserved();
              const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80MUL>::handle(FCW, MulDivVals[i], MulDivVals[j], Frame);
              CheckF80Equal(ReadTopF80(Frame), Ref);
              if (PC != 1 && i < 8 && j < 8) {
                CHECK(g_SlowCounter.load() == 0);
              }
            }
            // F80Div: fdivp computes ST1 / ST0
            {
              Env.ResetState(FCW);
              LoadStack2(Frame, MulDivVals[j], MulDivVals[i]);
              SetupNZCVCheck();
              g_SlowCounter.store(0, std::memory_order_relaxed);
              Env.Run(FdivpEntry);
              VerifyNZCVPreserved();
              const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80DIV>::handle(FCW, MulDivVals[i], MulDivVals[j], Frame);
              CheckF80Equal(ReadTopF80(Frame), Ref);
              if (PC != 1 && i < 8 && j >= 2 && j < 8) {
                CHECK(g_SlowCounter.load() == 0);
              }
            }
          }
        }
      }
    }
  }

  // 3. F80Add & F80Sub: 0+0, x+0 (PC=3 and PC=0/2), ExpDiff=0/1/63/64/65/66/5000, M_big=2^63 ties,
  //    catastrophic cancellation (fast & subnormal), exact cancellation, directed RC=0..3, PC=0..3.
  {
    struct AddSubPair {
      FEXCore::VectorRegType A;
      FEXCore::VectorRegType B;
      bool ExpectFastAllValidPC;
    };
    const std::array<AddSubPair, 18> Pairs = {{
      {PackF80(0x0000, 0), PackF80(0x0000, 0), true},                                                    // +0 + +0
      {PackF80(0x0000, 0), PackF80(0x8000, 0), true},                                                    // +0 + -0
      {PackF80(0x8000, 0), PackF80(0x8000, 0), true},                                                    // -0 + -0
      {PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), PackF80(0x0000, 0), true},                             // x + 0
      {PackF80(0x8000, 0), PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), true},                             // -0 + (-x)
      {PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), PackF80(0x3FFF - 64, 0x8000'0000'0000'0000ULL), true}, // ExpDiff=64 exact half, M_big=2^63
      {PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), PackF80(0x3FFF - 64, 0x8000'0000'0000'0001ULL), true}, // ExpDiff=64 >half, M_big=2^63
      {PackF80(0x3FFF, 0x8000'0000'0000'0001ULL), PackF80(0x3FFF - 64, 0x8000'0000'0000'0000ULL), true}, // ExpDiff=64 odd tie
      {PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), PackF80(0xBFFF - 65, 0x8000'0000'0000'0000ULL), true}, // ExpDiff=65 sub tie at M_big=2^63
      {PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), PackF80(0xBFFF - 65, 0x8000'0000'0000'0001ULL), true}, // ExpDiff=65 sub >half at M_big=2^63
      {PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), PackF80(0xBFFF - 66, 0xFFFF'FFFF'FFFF'FFFFULL), true},  // ExpDiff=66 sticky sub
      {PackF80(0x4500, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x4500 - 200, 0x8000'0000'0000'0000ULL), true}, // ExpDiff=200 carry boundary
      {PackF80(0x4000, 0x8000'0000'0000'0000ULL), PackF80(0xBFFF, 0xFFFF'FFFF'FFFF'FFFFULL), true}, // catastrophic cancel: TMP1=0, TMP2!=0
      {PackF80(0x4000, 0x8000'0000'0000'0000ULL), PackF80(0xBFFE, 0xFFFF'FFFF'FFFF'FFFFULL), true}, // ExpDiff=2 cancel
      {PackF80(0x3FFF, 0xAAAA'BBBB'CCCC'DDDDULL), PackF80(0xBFFF, 0xAAAA'BBBB'CCCC'DDDDULL), true}, // exact cancellation -> +/-0
      {PackF80(0x0010, 0x8000'0000'0000'0000ULL), PackF80(0x800F, 0xFFFF'FFFF'FFFF'FFFFULL), false}, // catastrophic cancel underflowing to subnormal
      {PackF80(0x7FFE, 0xFFFF'FFFF'FFFF'FFFFULL), PackF80(0x7FFE, 0xFFFF'FFFF'FFFF'FFFFULL), false}, // overflow to Inf/max
      {PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), false}, // Inf + normal
    }};

    for (uint16_t PC : {uint16_t {0}, uint16_t {2}, uint16_t {3}}) {
      for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
        const uint16_t FCW = static_cast<uint16_t>(0x007FU | (PC << 8) | (RC << 10));
        for (size_t k = 0; k < Pairs.size(); ++k) {
          CAPTURE(PC, RC, k);
          // F80Add: ST1 + ST0
          {
            Env.ResetState(FCW);
            LoadStack2(Frame, Pairs[k].B, Pairs[k].A);
            SetupNZCVCheck();
            g_SlowCounter.store(0, std::memory_order_relaxed);
            Env.Run(FaddpEntry);
            VerifyNZCVPreserved();
            const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ADD>::handle(FCW, Pairs[k].A, Pairs[k].B, Frame);
            CheckF80Equal(ReadTopF80(Frame), Ref);
            if (PC != 1 && Pairs[k].ExpectFastAllValidPC) {
              CHECK(g_SlowCounter.load() == 0);
            }
          }
          // F80Sub: ST1 - ST0
          {
            Env.ResetState(FCW);
            LoadStack2(Frame, Pairs[k].B, Pairs[k].A);
            SetupNZCVCheck();
            g_SlowCounter.store(0, std::memory_order_relaxed);
            Env.Run(FsubpEntry);
            VerifyNZCVPreserved();
            const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SUB>::handle(FCW, Pairs[k].A, Pairs[k].B, Frame);
            CheckF80Equal(ReadTopF80(Frame), Ref);
            if (PC != 1 && Pairs[k].ExpectFastAllValidPC) {
              CHECK(g_SlowCounter.load() == 0);
            }
          }
        }
      }
    }
  }

  // 4. F80ToFloat (f32 + f64) across ALL 4 RC including ties, +/-0, max-exponent overflow/clamp, subnormals, Inf, NaN.
  {
    const std::array<FEXCore::VectorRegType, 16> FloatVals = {
      PackF80(0x0000, 0),                        // +0.0
      PackF80(0x8000, 0),                        // -0.0
      PackF80(0x3FFF, 0x8000'0080'0000'0000ULL), // f32 exact even tie
      PackF80(0x3FFF, 0x8000'0180'0000'0000ULL), // f32 exact odd tie
      PackF80(0xBFFF, 0x8000'0000'0000'0400ULL), // f64 exact even tie (negative)
      PackF80(0xBFFF, 0x8000'0000'0000'0C00ULL), // f64 exact odd tie (negative)
      PackF80(0x407E, 0xFFFF'FF80'0000'0000ULL), // f32 FLT_MAX + 0.5 ULP (carry-to-Inf vs clamp!)
      PackF80(0xC07E, 0xFFFF'FF00'0000'0001ULL), // -FLT_MAX - tiny (floor -> -Inf, ceil -> -FLT_MAX)
      PackF80(0x407F, 0x8000'0000'0000'0000ULL), // f32 overflow 2^128 (slow for f32, fast for f64)
      PackF80(0x3F80, 0xFFFF'FFFF'FFFF'FFFFULL), // f32 max subnormal boundary (slow for f32, fast for f64)
      PackF80(0x43FE, 0xFFFF'FFFF'FFFF'FC00ULL), // f64 DBL_MAX + 0.5 ULP
      PackF80(0xC3FE, 0xFFFF'FFFF'FFFF'F801ULL), // -DBL_MAX - tiny
      PackF80(0x43FF, 0x8000'0000'0000'0000ULL), // f64 overflow 2^1024 (slow)
      PackF80(0x3C00, 0xFFFF'FFFF'FFFF'FFFFULL), // f64 subnormal boundary (slow)
      PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), // +Inf (slow)
      PackF80(0x7FFF, 0xC000'0000'0000'0001ULL), // QNaN (slow)
    };
    for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
      const uint16_t FCW = static_cast<uint16_t>(0x037FU | (RC << 10));
      for (size_t i = 0; i < FloatVals.size(); ++i) {
        CAPTURE(RC, i);
        // f32
        {
          Env.ResetState(FCW);
          LoadStack1(Frame, FloatVals[i]);
          SetupNZCVCheck();
          g_F80ToF32SlowCount.store(0, std::memory_order_relaxed);
          Env.Run(Fstp32Entry);
          VerifyNZCVPreserved();
          uint32_t ActBits = 0, RefBits = 0;
          std::memcpy(&ActBits, Env.DataMem + 256, sizeof(ActBits));
          const float Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle4(FCW, FloatVals[i], Frame);
          std::memcpy(&RefBits, &Ref, sizeof(RefBits));
          CHECK(ActBits == RefBits);
          if (i < 8) {
            CHECK(g_F80ToF32SlowCount.load() == 0);
          }
        }
        // f64
        {
          Env.ResetState(FCW);
          LoadStack1(Frame, FloatVals[i]);
          SetupNZCVCheck();
          g_SlowCounter.store(0, std::memory_order_relaxed);
          Env.Run(Fstp64Entry);
          VerifyNZCVPreserved();
          uint64_t ActBits = 0, RefBits = 0;
          std::memcpy(&ActBits, Env.DataMem + 256, sizeof(ActBits));
          const double Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVT>::handle8(FCW, FloatVals[i], Frame);
          std::memcpy(&RefBits, &Ref, sizeof(RefBits));
          CHECK(ActBits == RefBits);
          if (i < 12) {
            CHECK(g_SlowCounter.load() == 0);
          }
        }
      }
    }
  }

  // 5. F80ToInt (i16/i32/i64) across ALL 4 RC including TMP3==63 (0.25..0.5), <0.25, 0.5 ties, boundaries, IE flag.
  {
    const std::array<FEXCore::VectorRegType, 21> IntVals = {
      PackF80(0x0000, 0),                        // +0.0
      PackF80(0x8000, 0),                        // -0.0
      PackF80(0x3F00, 0x8000'0000'0000'0000ULL), // +2^-255 (< 1/4)
      PackF80(0xBF00, 0x8000'0000'0000'0000ULL), // -2^-255 (< 1/4)
      PackF80(0x3FFD, 0x8000'0000'0000'0000ULL), // +0.25 (TMP3 == 63!)
      PackF80(0xBFFD, 0xC000'0000'0000'0000ULL), // -0.375 (TMP3 == 63!)
      PackF80(0x3FFE, 0x8000'0000'0000'0000ULL), // +0.5 (TMP3 == 62!)
      PackF80(0xBFFE, 0x8000'0000'0000'0001ULL), // -0.5 - 1 ULP
      PackF80(0x3FFF, 0x8000'0000'0000'0000ULL), // +1.0 (TMP3 == 61)
      PackF80(0xBFFF, 0xC000'0000'0000'0000ULL), // -1.5
      PackF80(0x4000, 0xA000'0000'0000'0000ULL), // +2.5
      PackF80(0x400D, 0xFFFE'0000'0000'0000ULL), // +32767.0
      PackF80(0xC00D, 0xFFFF'0000'0000'0000ULL), // -32767.5 (floor -> -32768!)
      PackF80(0xC00E, 0x8000'0000'0000'0000ULL), // -32768.0
      PackF80(0x400D, 0xFFFF'0000'0000'0000ULL), // +32767.5 (RC=0/2 overflows i16 -> slow; RC=1/3 fits!)
      PackF80(0x403C, 0xFFFF'FFFF'FFFF'FFFFULL), // 2^62 - 0.25 (TMP3 == 0!)
      PackF80(0xC03C, 0xFFFF'FFFF'FFFF'FFFCULL), // -(2^62 - 1) (TMP3 == 0)
      PackF80(0x403E, 0x8000'0000'0000'0000ULL), // +2^63 (overflow i64 -> IE)
      PackF80(0xC03E, 0x8000'0000'0000'0000ULL), // -2^63 (exact INT64_MIN)
      PackF80(0x0000, 0x0000'0000'0000'0001ULL), // subnormal
      PackF80(0x7FFF, 0xC000'0000'0000'0001ULL), // QNaN
    };
    for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
      const uint16_t FCW = static_cast<uint16_t>(0x037FU | (RC << 10));
      for (size_t i = 0; i < IntVals.size(); ++i) {
        CAPTURE(RC, i);
        // i16
        {
          Env.ResetState(FCW);
          LoadStack1(Frame, IntVals[i]);
          SetupNZCVCheck();
          g_SlowCounter.store(0, std::memory_order_relaxed);
          Env.Run(Fistp16Entry);
          VerifyNZCVPreserved();
          int16_t Act = 0;
          std::memcpy(&Act, Env.DataMem + 256, sizeof(Act));
          const uint8_t ActIE = Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
          Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
          const int16_t Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle2(FCW, IntVals[i], Frame);
          CHECK(Act == Ref);
          CHECK(ActIE == Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
          if (i < 14) {
            CHECK(g_SlowCounter.load() == 0);
          } else if (i == 14) {
            CHECK(g_SlowCounter.load() == ((RC == 0 || RC == 2) ? 1ULL : 0ULL));
          }
        }
        // i32
        {
          Env.ResetState(FCW);
          LoadStack1(Frame, IntVals[i]);
          SetupNZCVCheck();
          g_SlowCounter.store(0, std::memory_order_relaxed);
          Env.Run(Fistp32Entry);
          VerifyNZCVPreserved();
          int32_t Act = 0;
          std::memcpy(&Act, Env.DataMem + 256, sizeof(Act));
          const uint8_t ActIE = Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
          Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
          const int32_t Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle4(FCW, IntVals[i], Frame);
          CHECK(Act == Ref);
          CHECK(ActIE == Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
          if (i < 15) {
            CHECK(g_SlowCounter.load() == 0);
          }
        }
        // i64
        {
          Env.ResetState(FCW);
          LoadStack1(Frame, IntVals[i]);
          SetupNZCVCheck();
          g_SlowCounter.store(0, std::memory_order_relaxed);
          Env.Run(Fistp64Entry);
          VerifyNZCVPreserved();
          int64_t Act = 0;
          std::memcpy(&Act, Env.DataMem + 256, sizeof(Act));
          const uint8_t ActIE = Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
          Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
          const int64_t Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80CVTINT>::handle8(FCW, IntVals[i], Frame);
          CHECK(Act == Ref);
          CHECK(ActIE == Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
          if (i < 17) {
            CHECK(g_SlowCounter.load() == 0);
          }
        }
      }
    }
  }

  // 6. Native SWAR F80BCDLoad (including invalid A..F nibbles!) and F80BCDStore (all 4 RC + overflow).
  {
    auto ScalarBCDLoadRef = [](const uint8_t BCD[10]) -> FEXCore::VectorRegType {
      uint64_t Val = 0;
      uint64_t Mult = 1;
      for (size_t i = 0; i < 9; ++i) {
        const uint8_t Byte = BCD[i];
        Val += (Byte & 0x0FU) * Mult;
        Mult *= 10;
        Val += (Byte >> 4) * Mult;
        Mult *= 10;
      }
      X80SoftFloat Tmp;
      Tmp = Val;
      Tmp.Top.Sign = (BCD[9] & 0x80U) != 0;
      return Tmp;
    };

    const std::array<std::array<uint8_t, 10>, 11> BcdCases = {{
      {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, // +0
      {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80}, // -0
      {0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7F}, // +1 with non-zero unused sign bits
      {0x42, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81}, // -42 with low sign bits
      {0x89, 0x67, 0x45, 0x23, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00}, // +123456789
      {0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x00}, // +999999999999999999
      {0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x80}, // -999999999999999999
      {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x90, 0x00}, // +9 * 10^17
      {0x10, 0x32, 0x54, 0x76, 0x98, 0x10, 0x32, 0x54, 0x76, 0x80}, // -765432109876543210
      {0xFF, 0xAB, 0xCD, 0xEF, 0xFA, 0x00, 0x00, 0x00, 0x00, 0x00}, // invalid A..F nibbles
      {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x80}, // all-0xFF invalid nibbles
    }};

    for (size_t i = 0; i < BcdCases.size(); ++i) {
      CAPTURE(i);
      std::memcpy(Env.DataMem + 256, BcdCases[i].data(), 10);
      Env.ResetState(0x037F);
      SetupNZCVCheck();
      g_SlowCounter.store(0, std::memory_order_relaxed);
      Env.Run(FbldEntry);
      VerifyNZCVPreserved();
      CHECK(g_SlowCounter.load() == 0);

      FEXCore::VectorRegType RawVec {};
      std::memcpy(&RawVec, BcdCases[i].data(), 10);
      const auto RefFallback = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80BCDLOAD>::handle(0x037F, RawVec, Frame);
      const auto RefScalar = ScalarBCDLoadRef(BcdCases[i].data());
      CheckF80Equal(ReadTopF80(Frame), RefScalar);
      CheckF80Equal(RefFallback, RefScalar);
    }

    const std::array<FEXCore::VectorRegType, 14> BcdStoreVals = {
      PackF80(0x0000, 0),                        // +0.0
      PackF80(0x8000, 0),                        // -0.0
      PackF80(0x3FFD, 0x8000'0000'0000'0000ULL), // +0.25
      PackF80(0xBFFD, 0x8000'0000'0000'0000ULL), // -0.25
      PackF80(0x3FFE, 0x8000'0000'0000'0000ULL), // +0.5
      PackF80(0xBFFF, 0xC000'0000'0000'0000ULL), // -1.5
      PackF80(0x4000, 0xA000'0000'0000'0000ULL), // +2.5
      PackF80(0x4019, 0xEB79'A200'0000'0000ULL), // +123456784
      PackF80(0x403A, 0xDE0B'6B3A'763F'FFF0ULL), // +999999999999999999.0 (max 18-digit BCD!)
      PackF80(0xC03A, 0xDE0B'6B3A'763F'FFF0ULL), // -999999999999999999.0
      PackF80(0x403A, 0xDE0B'6B3A'763F'FFF8ULL), // +999999999999999999.5 (rounds to 10^18 under RC=0/2 -> slow!)
      PackF80(0x403A, 0xDE0B'6B3A'7640'0000ULL), // +10^18 (slow)
      PackF80(0x7FFF, 0x8000'0000'0000'0000ULL), // +Inf (slow)
      PackF80(0x7FFF, 0xC000'0000'0000'0001ULL), // QNaN (slow)
    };

    for (uint16_t RC : {uint16_t {0}, uint16_t {1}, uint16_t {2}, uint16_t {3}}) {
      const uint16_t FCW = static_cast<uint16_t>(0x037FU | (RC << 10));
      for (size_t i = 0; i < BcdStoreVals.size(); ++i) {
        CAPTURE(RC, i);
        std::memset(Env.DataMem + 256, 0xCC, 16);
        Env.ResetState(FCW);
        LoadStack1(Frame, BcdStoreVals[i]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FbstpEntry);
        VerifyNZCVPreserved();

        const uint8_t ActIE = Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC];
        Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC] = 0;
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80BCDSTORE>::handle(FCW, BcdStoreVals[i], Frame);
        uint8_t RefBytes[10] {};
        std::memcpy(RefBytes, &Ref, 10);
        CHECK(std::memcmp(Env.DataMem + 256, RefBytes, 10) == 0);
        CHECK(ActIE == Frame->State.flags[FEXCore::X86State::X87FLAG_IE_LOC]);
        if (i < 10) {
          CHECK(g_SlowCounter.load() == 0);
        }
      }
    }
  }

  // 7. All 8 transcendental native identity wrappers (0 slow calls on exact identities + parity on normal/special inputs).
  {
    const auto PosZero = PackF80(0x0000, 0);
    const auto NegZero = PackF80(0x8000, 0);
    const auto PosOne = PackF80(0x3FFF, 0x8000'0000'0000'0000ULL);
    const auto NegOne = PackF80(0xBFFF, 0x8000'0000'0000'0000ULL);
    const auto PosHalf = PackF80(0x3FFE, 0x8000'0000'0000'0000ULL);
    const auto PosInf = PackF80(0x7FFF, 0x8000'0000'0000'0000ULL);
    const auto BigArg = PackF80(0x403F, 0x8000'0000'0000'0000ULL); // 2^64 (trig C2=1 out-of-range)
    const auto QNaN = PackF80(0x7FFF, 0xC000'0000'0000'0001ULL);

    // Unary transcendentals: fsin, fcos, fptan, f2xm1
    const std::array<FEXCore::VectorRegType, 6> UnaryInputs = {PosZero, NegZero, PosHalf, PosInf, BigArg, QNaN};
    for (size_t i = 0; i < UnaryInputs.size(); ++i) {
      const bool IsZero = (i < 2);
      CAPTURE(i);
      // fsin
      {
        Env.ResetState(0x037F);
        LoadStack1(Frame, UnaryInputs[i]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FsinEntry);
        VerifyNZCVPreserved();
        const uint8_t ActC2 = Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC];
        Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SIN>::handle(0x037F, UnaryInputs[i], Frame);
        CheckF80Equal(ReadTopF80(Frame), Ref);
        CHECK(ActC2 == Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC]);
        CHECK(g_SlowCounter.load() == (IsZero ? 0ULL : 1ULL));
      }
      // fcos
      {
        Env.ResetState(0x037F);
        LoadStack1(Frame, UnaryInputs[i]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FcosEntry);
        VerifyNZCVPreserved();
        const uint8_t ActC2 = Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC];
        Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80COS>::handle(0x037F, UnaryInputs[i], Frame);
        CheckF80Equal(ReadTopF80(Frame), Ref);
        CHECK(ActC2 == Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC]);
        CHECK(g_SlowCounter.load() == (IsZero ? 0ULL : 1ULL));
      }
      // fptan (pushes 1.0 onto ST0 when C2==0, tan(x) in ST1)
      {
        Env.ResetState(0x037F);
        LoadStack1(Frame, UnaryInputs[i]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FptanEntry);
        VerifyNZCVPreserved();
        const uint8_t ActC2 = Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC];
        const uint8_t Top = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7;
        FEXCore::VectorRegType ActTan {};
        std::memcpy(&ActTan, &Frame->State.mm[ActC2 ? Top : ((Top + 1) & 7)][0], sizeof(ActTan));
        Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80TAN>::handle(0x037F, UnaryInputs[i], Frame);
        CheckF80Equal(ActTan, Ref);
        CHECK(ActC2 == Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC]);
        CHECK(g_SlowCounter.load() == (IsZero ? 0ULL : 1ULL));
      }
      // fsincos (ST0 = cos, ST1 = sin when C2==0)
      {
        Env.ResetState(0x037F);
        LoadStack1(Frame, UnaryInputs[i]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FsincosEntry);
        VerifyNZCVPreserved();
        const uint8_t ActC2 = Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC];
        const uint8_t Top = Frame->State.flags[FEXCore::X86State::X87FLAG_TOP_LOC] & 7;
        FEXCore::VectorRegType ActCos {}, ActSin {};
        std::memcpy(&ActCos, &Frame->State.mm[Top][0], sizeof(ActCos));
        std::memcpy(&ActSin, &Frame->State.mm[(Top + 1) & 7][0], sizeof(ActSin));
        Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC] = 0;
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80SINCOS>::handle(0x037F, UnaryInputs[i], Frame);
        CHECK(ActC2 == Frame->State.flags[FEXCore::X86State::X87FLAG_C2_LOC]);
        if (!ActC2) {
          FEXCore::VectorRegType RefSin {}, RefCos {};
          std::memcpy(&RefSin, &Ref, sizeof(RefSin));
          std::memcpy(&RefCos, reinterpret_cast<const uint8_t*>(&Ref) + sizeof(RefSin), sizeof(RefCos));
          CheckF80Equal(ActSin, RefSin);
          CheckF80Equal(ActCos, RefCos);
        }
#ifdef VIXL_SIMULATOR
        // Under VIXL simulator with indirect calls enabled, x87StackOptimizationPass lowers FSINCOS to F80SIN + F80COS.
        CHECK(g_SlowCounter.load() == (IsZero ? 0ULL : 2ULL));
#else
        CHECK(g_SlowCounter.load() == (IsZero ? 0ULL : 1ULL));
#endif
      }
      // f2xm1
      {
        Env.ResetState(0x037F);
        LoadStack1(Frame, UnaryInputs[i]);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(F2xm1Entry);
        VerifyNZCVPreserved();
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80F2XM1>::handle(0x037F, UnaryInputs[i], Frame);
        CheckF80Equal(ReadTopF80(Frame), Ref);
        CHECK(g_SlowCounter.load() == (IsZero ? 0ULL : 1ULL));
      }
    }

    // Binary transcendentals: fyl2x (ST0=x, ST1=y), fyl2xp1 (ST0=x, ST1=y), fpatan (ST0=x, ST1=y)
    // Verify both RC=0 (0x037F) and RC=1 (0x077F, floor) so signed-zero fast paths match across rounding modes.
    for (uint16_t FCW : {uint16_t {0x037FU}, uint16_t {0x077FU}}) {
      // fyl2x: x in {0.5, 1.0, 2.0} or y==+/-0.0 with positive normal x hits fast path (0 slow calls).
      for (auto [X, Y, ExpectFast] : std::array<std::tuple<FEXCore::VectorRegType, FEXCore::VectorRegType, bool>, 8> {{
             {PosOne, PosHalf, true},
             {PosOne, NegOne, true},
             {PosOne, PosZero, true},
             {PosHalf, NegOne, true},
             {PackF80(0x4000, 0x8000'0000'0000'0000ULL), PosHalf, true}, // x = 2.0
             {PosOne, PosInf, false},
             {PosHalf, PosHalf, true},
             {NegOne, PosHalf, false},
           }}) {
        Env.ResetState(FCW);
        LoadStack2(Frame, X, Y);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(Fyl2xEntry);
        VerifyNZCVPreserved();
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FYL2X>::handle(FCW, X, Y, Frame);
        CheckF80Equal(ReadTopF80(Frame), Ref);
        CHECK(g_SlowCounter.load() == (ExpectFast ? 0ULL : 1ULL));
      }

      // fyl2xp1: x==+/-0.0 (normal/zero y) or y==+/-0.0 (normal x > -1.0) hits fast path; x <= -1.0 goes slow.
      for (auto [X, Y, ExpectFast] : std::array<std::tuple<FEXCore::VectorRegType, FEXCore::VectorRegType, bool>, 9> {{
             {PosZero, PosHalf, true},
             {NegZero, PosHalf, true},
             {PosZero, NegOne, true},
             {NegZero, NegOne, true},
             {PosHalf, PosZero, true},
             {PackF80(0xBFFE, 0x8000'0000'0000'0000ULL), NegZero, true}, // x = -0.5 > -1.0, y = -0.0
             {NegOne, PosZero, false},                                   // x = -1.0, y = 0 -> slow
             {PosZero, PosInf, false},
             {PosHalf, PosHalf, false},
           }}) {
        Env.ResetState(FCW);
        LoadStack2(Frame, X, Y);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(Fyl2xp1Entry);
        VerifyNZCVPreserved();
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80FYL2XP1>::handle(FCW, X, Y, Frame);
        CheckF80Equal(ReadTopF80(Frame), Ref);
        CHECK(g_SlowCounter.load() == (ExpectFast ? 0ULL : 1ULL));
      }

      // fpatan: ST1=y, ST0=x. y==+/-0.0 & (+0.0 or +normal x) hits fast path; x < 0 or Inf falls back.
      for (auto [X, Y, ExpectFast] : std::array<std::tuple<FEXCore::VectorRegType, FEXCore::VectorRegType, bool>, 6> {{
             {PosOne, PosZero, true},
             {PosHalf, NegZero, true},
             {NegOne, PosZero, false},
             {PosZero, PosZero, true},
             {PosInf, PosZero, false},
             {PosOne, PosHalf, false},
           }}) {
        Env.ResetState(FCW);
        LoadStack2(Frame, X, Y);
        SetupNZCVCheck();
        g_SlowCounter.store(0, std::memory_order_relaxed);
        Env.Run(FpatanEntry);
        VerifyNZCVPreserved();
        const auto Ref = FEXCore::CPU::OpHandlers<FEXCore::IR::OP_F80ATAN>::handle(FCW, Y, X, Frame);
        CheckF80Equal(ReadTopF80(Frame), Ref);
        CHECK(g_SlowCounter.load() == (ExpectFast ? 0ULL : 1ULL));
      }
    }
  }
}
#endif

namespace {
void RunAtomicPass(auto&& Build, auto&& Verify) {
  using namespace FEXCore::IR;

  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);
  Header.first->HasAtomicFetch = true;

  Build(IREmit);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  CreateAtomicConstantFoldPass()->Run(&IREmit);
  LogMan::Msg::InstallHandler([](LogMan::DebugLevels Level, const char* Message) {
    if (Level == LogMan::ERROR) {
      FAIL_CHECK(Message);
    }
  });
  Validation::CreateIRValidation()->Run(&IREmit);
  LogMan::Msg::UnInstallHandler();
  Verify(IREmit.ViewIR(), Block);
}
} // namespace

TEST_CASE("DispatcherEmitterOpt - AtomicConstantFoldPass 32-bit movn cost, derived consts, algebraic andn/ornror, multi-use narrow "
          "shrinks, and CAS") {
  using namespace FEXCore::IR;

  // 1. 32-bit movn cost fix: ~0x8DCB0000 == 0x7234FFFF (bit 31 == 0, 1-insn movn w!) must fold And -> CLR.
  RunAtomicPass(
    [](IREmitter& E) {
      Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref C = E._Constant(0x8DCB'0000ULL);
      Ref R = E._AtomicFetchAnd(OpSize::i32Bit, C, Addr);
      Ref St = E._StoreRegister(R, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    },
    [](const IRListView& IR, Ref Block) {
      bool FoundCLR = false;
      bool FoundAnd = false;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_ATOMICFETCHCLR) {
          FoundCLR = true;
          const auto* C = IR.GetOp<IROp_Constant>(Op->Args[0]);
          CHECK(C->Constant == 0x7234'FFFFULL);
        } else if (Op->Op == OP_ATOMICFETCHAND) {
          FoundAnd = true;
        }
      }
      CHECK(FoundCLR);
      CHECK(!FoundAnd);
    });

  // 2. 32-bit movn cost fix on Sub: -0x8DCB0001 == 0x7234FFFF (bit 31 == 0, 1-insn movn w!) must fold Sub -> Add.
  RunAtomicPass(
    [](IREmitter& E) {
      Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref C = E._Constant(0x8DCB'0001ULL);
      Ref R = E._AtomicFetchSub(OpSize::i32Bit, C, Addr);
      Ref St = E._StoreRegister(R, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    },
    [](const IRListView& IR, Ref Block) {
      bool FoundAdd = false;
      bool FoundSub = false;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_ATOMICFETCHADD) {
          FoundAdd = true;
          const auto* C = IR.GetOp<IROp_Constant>(Op->Args[0]);
          CHECK(C->Constant == 0x7234'FFFFULL);
        } else if (Op->Op == OP_ATOMICFETCHSUB) {
          FoundSub = true;
        }
      }
      CHECK(FoundAdd);
      CHECK(!FoundSub);
    });

  // 3. Grouped multi-use narrow constant shrinking across AtomicFetchOr(i16) + AtomicSwap(i32) sharing one wide Constant.
  RunAtomicPass(
    [](IREmitter& E) {
      Ref Addr1 = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref Addr2 = E._LoadRegister(FEXCore::X86State::REG_RSI, RegClass::GPR, OpSize::i64Bit);
      Ref C = E._Constant(0x1234'5678'0000'0005ULL);
      Ref R1 = E._AtomicFetchOr(OpSize::i16Bit, C, Addr1);
      Ref R2 = E._AtomicSwap(OpSize::i32Bit, C, Addr2);
      Ref St = E._StoreRegister(E._Add(OpSize::i64Bit, R1, R2), OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    },
    [](const IRListView& IR, Ref Block) {
      size_t ConstCount = 0;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_CONSTANT) {
          ++ConstCount;
          CHECK(Op->C<IROp_Constant>()->Constant == 5ULL);
        }
      }
      CHECK(ConstCount == 1);
    });

  // 4. OP_CAS shrinks wide 64-bit narrow constants to _Constant (and NEVER to _InlineConstant(0)!).
  RunAtomicPass(
    [](IREmitter& E) {
      Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref CExp = E._Constant(0x1234'5678'0000'0000ULL);
      Ref CDes = E._Constant(0xABCD'EF01'0000'0007ULL);
      Ref R = E._CAS(OpSize::i32Bit, CExp, CDes, Addr);
      Ref St = E._StoreRegister(R, OpSize::i64Bit);
      St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
    },
    [](const IRListView& IR, Ref Block) {
      bool CheckedCAS = false;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_CAS) {
          CheckedCAS = true;
          const auto* ExpH = IR.GetOp<IROp_Header>(Op->Args[0]);
          const auto* DesH = IR.GetOp<IROp_Header>(Op->Args[1]);
          REQUIRE(ExpH->Op == OP_CONSTANT);
          REQUIRE(DesH->Op == OP_CONSTANT);
          CHECK(ExpH->C<IROp_Constant>()->Constant == 0ULL);
          CHECK(DesH->C<IROp_Constant>()->Constant == 7ULL);
        }
      }
      CHECK(CheckedCAS);
    });

  // 5. Derived zero resolution (Xor(x, x) / Bfe(Const)) folds to InlineConstant(0), AND 32-bit StoreRegister
  //    does NOT unsoundly leak constant values into a 64-bit LoadRegister.
  RunAtomicPass(
    [](IREmitter& E) {
      Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref X = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
      Ref SelfXor = E._Xor(OpSize::i64Bit, X, X);
      E._AtomicSwap(OpSize::i32Bit, SelfXor, Addr);

      // 32-bit StoreRegister with non-zero upper bits in constant must NOT fold a 64-bit atomic!
      Ref St32 = E._StoreRegister(E._Constant(0xDEAD'BEEF'0000'0000ULL), OpSize::i32Bit);
      St32->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RDX).Raw;
      Ref Load64 = E._LoadRegister(FEXCore::X86State::REG_RDX, RegClass::GPR, OpSize::i64Bit);
      E._AtomicFetchAdd(OpSize::i64Bit, Load64, Addr);
    },
    [](const IRListView& IR, Ref Block) {
      bool CheckedSwap = false;
      bool CheckedAdd = false;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_ATOMICSWAP) {
          CheckedSwap = true;
          const auto* ArgH = IR.GetOp<IROp_Header>(Op->Args[0]);
          REQUIRE(ArgH->Op == OP_INLINECONSTANT);
          CHECK(ArgH->C<IROp_InlineConstant>()->Constant == 0ULL);
        } else if (Op->Op == OP_ATOMICFETCHADD) {
          CheckedAdd = true;
          const auto* ArgH = IR.GetOp<IROp_Header>(Op->Args[0]);
          CHECK(ArgH->Op == OP_LOADREGISTER);
        }
      }
      CHECK(CheckedSwap);
      CHECK(CheckedAdd);
    });

  // 6. Algebraic OP_ANDN(Mask, x) and OP_ORNROR(0, x, 0) fold AtomicFetchAnd -> AtomicFetchCLR(x),
  //    and redundant single-use narrow Bfe bypasses directly to source register.
  RunAtomicPass(
    [](IREmitter& E) {
      Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref X = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
      Ref AndnVal = E._Andn(OpSize::i32Bit, E._Constant(0xFFFF'FFFFULL), X);
      E._AtomicFetchAnd(OpSize::i32Bit, AndnVal, Addr);

      Ref OrnVal = E._Ornror(OpSize::i32Bit, E._Constant(0ULL), X, 0);
      E._AtomicFetchAnd(OpSize::i32Bit, OrnVal, Addr);

      Ref NarrowBfe = E._Bfe(OpSize::i64Bit, 8, 0, X);
      E._AtomicFetchAdd(OpSize::i8Bit, NarrowBfe, Addr);
    },
    [](const IRListView& IR, Ref Block) {
      size_t CLRCount = 0;
      size_t AndCount = 0;
      size_t BfeCount = 0;
      bool CheckedAddArg = false;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_ATOMICFETCHCLR) {
          ++CLRCount;
          CHECK(IR.GetOp<IROp_Header>(Op->Args[0])->Op == OP_LOADREGISTER);
        } else if (Op->Op == OP_ATOMICFETCHAND) {
          ++AndCount;
        } else if (Op->Op == OP_BFE) {
          ++BfeCount;
        } else if (Op->Op == OP_ATOMICFETCHADD) {
          CheckedAddArg = true;
          CHECK(IR.GetOp<IROp_Header>(Op->Args[0])->Op == OP_LOADREGISTER);
        }
      }
      CHECK(CLRCount == 2);
      CHECK(AndCount == 0);
      CHECK(BfeCount == 0);
      CHECK(CheckedAddArg);
    });
}

TEST_CASE("DispatcherEmitterOpt - AtomicConstantFoldPass defines a shared narrow constant before the first deferred use") {
  using namespace FEXCore::IR;

  const auto First = GENERATE(OP_ATOMICFETCHSUB, OP_ATOMICFETCHAND);
  const auto Second = First == OP_ATOMICFETCHSUB ? OP_ATOMICFETCHADD : OP_CAS;
  RunAtomicPass(
    [First](IREmitter& E) {
      Ref Addr1 = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
      Ref Addr2 = E._LoadRegister(FEXCore::X86State::REG_RSI, RegClass::GPR, OpSize::i64Bit);
      Ref C = E._Constant(0x1234'5678'0000'0001ULL);
      if (First == OP_ATOMICFETCHSUB) {
        E._AtomicFetchSub(OpSize::i32Bit, C, Addr1);
        E._AtomicFetchAdd(OpSize::i32Bit, C, Addr2);
      } else {
        E._AtomicFetchAnd(OpSize::i32Bit, C, Addr1);
        Ref Desired = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i32Bit);
        E._CAS(OpSize::i32Bit, C, Desired, Addr2);
      }
    },
    [First, Second](const IRListView& IR, Ref Block) {
      Ref Shrunk = nullptr;
      size_t Uses = 0;
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_CONSTANT) {
          REQUIRE(Shrunk == nullptr);
          CHECK(Op->C<IROp_Constant>()->Constant == 1);
          Shrunk = Node;
        } else if (Op->Op == First || Op->Op == Second) {
          REQUIRE(Shrunk != nullptr);
          CHECK(Op->Op == (Uses == 0 ? First : Second));
          CHECK(IR.GetNode(Op->Args[0]) == Shrunk);
          ++Uses;
        }
      }
      CHECK(Uses == 2);
    });
}
