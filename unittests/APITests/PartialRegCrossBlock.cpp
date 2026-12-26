// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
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
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
};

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

  void EmitImm64(uint64_t V) {
    EmitImm32(static_cast<uint32_t>(V & 0xFFFF'FFFFULL));
    EmitImm32(static_cast<uint32_t>(V >> 32));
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

struct PartialRegDisasmEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  static constexpr size_t CodeBufSize = 8192;

  PartialRegDisasmEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");

    auto Features = FEX::FetchHostFeatures(true);
    Features.IsInstCountCI = false;
    Features.SupportsFlagM = true;
    Features.SupportsFlagM2 = true;
    Features.SupportsAPFLG = false;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;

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

    CodeBuf = FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~PartialRegDisasmEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t ArmRegForX86(uint8_t X86Reg) const {
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    return SigCfg.SRAGPRMapping[X86Reg];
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

size_t CountBfiLike(const fextl::vector<fextl::string>& Lines) {
  return CountContaining(Lines, "bfi ") + CountContaining(Lines, "bfxil ");
}

size_t CountBfiWritingArmReg(const fextl::vector<fextl::string>& Lines, uint8_t ArmReg) {
  const fextl::string XNeedle = fextl::fmt::format("bfi x{},", ArmReg);
  const fextl::string WNeedle = fextl::fmt::format("bfi w{},", ArmReg);
  const fextl::string BfxXNeedle = fextl::fmt::format("bfxil x{},", ArmReg);
  const fextl::string BfxWNeedle = fextl::fmt::format("bfxil w{},", ArmReg);
  return CountContaining(Lines, XNeedle) + CountContaining(Lines, WNeedle) + CountContaining(Lines, BfxXNeedle) + CountContaining(Lines, BfxWNeedle);
}

std::string JoinLines(const fextl::vector<fextl::string>& Lines) {
  std::string Out;
  for (const auto& L : Lines) {
    Out += L;
    Out += '\n';
  }
  return Out;
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
struct PartialRegExecEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  static constexpr size_t CodeSize = 64 * 1024;
  static constexpr size_t DataSize = 16 * 1024;

  explicit PartialRegExecEnv(bool DisableOpt = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, DisableOpt ? "0" : "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpt ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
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
#endif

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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopRIP = reinterpret_cast<uint64_t>(DataMem + DataSize - 64);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~PartialRegExecEnv() {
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

  uint8_t* InputBuf() const {
    return DataMem + 0;
  }

  uint8_t* OutputBuf() const {
    return DataMem + 2048;
  }

  void Run(uint64_t EntryRIP, const std::array<uint64_t, 16>& InitRegs) {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    for (size_t i = 0; i < 16; ++i) {
      State.gregs[i] = InitRegs[i];
    }
    const uint64_t SP = reinterpret_cast<uint64_t>(DataMem + 8192);
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    State.gregs[FEXCore::X86State::REG_RSP] = SP;
    State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    State.rip = EntryRIP;
    CTX->ExecuteThread(Thread);
  }
};
#endif

// 1. Loop: xor eax, eax; loop: mov al, [rsi+rcx]; add dl, al; inc rcx; cmp rcx, r8; jb loop; ret
fextl::vector<uint8_t> BuildByteLoopMovAl(bool ZeroEax) {
  CodeBuilder B;
  if (ZeroEax) {
    B.Emit({0x31, 0xC0}); // xor eax, eax
  } else {
    B.Emit({0x48, 0xB8}); // mov rax, 0xdeadbeef00000000
    B.EmitImm64(0xDEAD'BEEF'0000'0000ULL);
  }
  const size_t LoopPos = B.Pos();
  B.Emit({0x8A, 0x04, 0x0E});    // mov al, [rsi + rcx]
  B.Emit({0x00, 0xC2});          // add dl, al
  B.Emit({0x48, 0xFF, 0xC1});    // inc rcx
  B.Emit({0x4C, 0x39, 0xC1});    // cmp rcx, r8
  B.EmitJcc8Back(0x72, LoopPos); // jb loop
  B.Emit({0xC3});                // ret
  return B.Bytes;
}

// 2. Loop: xor eax, eax; loop: mov ax, [rsi+rcx*2]; add edx, eax; inc rcx; cmp rcx, r8; jb loop; ret
fextl::vector<uint8_t> BuildWordLoopMovAx() {
  CodeBuilder B;
  B.Emit({0x31, 0xC0}); // xor eax, eax
  const size_t LoopPos = B.Pos();
  B.Emit({0x66, 0x8B, 0x04, 0x4E}); // mov ax, [rsi + rcx*2]
  B.Emit({0x01, 0xC2});             // add edx, eax
  B.Emit({0x48, 0xFF, 0xC1});       // inc rcx
  B.Emit({0x4C, 0x39, 0xC1});       // cmp rcx, r8
  B.EmitJcc8Back(0x72, LoopPos);    // jb loop
  B.Emit({0xC3});                   // ret
  return B.Bytes;
}

// 4. Cross-block diamond: if (rcx) { cmp rdx, r8; setne al; } else { mov al, 1; } test al, al; jz ...; xor eax, eax; ret
fextl::vector<uint8_t> BuildDiamondSetcc() {
  CodeBuilder B;
  B.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzElse = B.EmitJcc8Placeholder(0x74);
  B.Emit({0x4C, 0x39, 0xC2}); // cmp rdx, r8
  B.Emit({0x0F, 0x95, 0xC0}); // setne al
  const size_t JmpMerge = B.EmitJcc8Placeholder(0xEB);
  const size_t ElsePos = B.Pos();
  B.PatchRel8(JzElse, ElsePos);
  B.Emit({0xB0, 0x01}); // mov al, 1
  const size_t MergePos = B.Pos();
  B.PatchRel8(JmpMerge, MergePos);
  B.Emit({0x84, 0xC0}); // test al, al
  const size_t JzZero = B.EmitJcc8Placeholder(0x74);
  B.Emit({0x41, 0xB9}); // mov r9d, 42
  B.EmitImm32(42);
  const size_t JmpDone = B.EmitJcc8Placeholder(0xEB);
  const size_t ZeroPos = B.Pos();
  B.PatchRel8(JzZero, ZeroPos);
  B.Emit({0x41, 0xB9}); // mov r9d, 7
  B.EmitImm32(7);
  const size_t DonePos = B.Pos();
  B.PatchRel8(JmpDone, DonePos);
  B.Emit({0x31, 0xC0}); // xor eax, eax
  B.Emit({0xC3});       // ret
  return B.Bytes;
}

// 5. Cross-block fault barrier negative test:
//    test rcx, rcx; jz alt; mov al, bl; jmp B; alt: mov al, dl; B: mov [rdi], r8; xor eax, eax; ret
fextl::vector<uint8_t> BuildCrossBlockFaultBarrier() {
  CodeBuilder B;
  B.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzAlt = B.EmitJcc8Placeholder(0x74);
  B.Emit({0x88, 0xD8}); // mov al, bl
  const size_t JmpB = B.EmitJcc8Placeholder(0xEB);
  const size_t AltPos = B.Pos();
  B.PatchRel8(JzAlt, AltPos);
  B.Emit({0x88, 0xD0}); // mov al, dl
  const size_t BPos = B.Pos();
  B.PatchRel8(JmpB, BPos);
  B.Emit({0x4C, 0x89, 0x07}); // mov [rdi], r8 (fault barrier)
  B.Emit({0x31, 0xC0});       // xor eax, eax
  B.Emit({0xC3});             // ret
  return B.Bytes;
}

// 6a. Cross-block redundant movzx after LoadMem i8Bit into zeroed RAX
fextl::vector<uint8_t> BuildCrossBlockMovzxAfterByteLoad() {
  CodeBuilder B;
  B.Emit({0x31, 0xC0});       // xor eax, eax
  B.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzAlt = B.EmitJcc8Placeholder(0x74);
  B.Emit({0x8A, 0x06}); // mov al, [rsi]
  const size_t JmpMerge = B.EmitJcc8Placeholder(0xEB);
  const size_t AltPos = B.Pos();
  B.PatchRel8(JzAlt, AltPos);
  B.Emit({0x8A, 0x07}); // mov al, [rdi]
  const size_t MergePos = B.Pos();
  B.PatchRel8(JmpMerge, MergePos);
  B.Emit({0x0F, 0xB6, 0xD0}); // movzx edx, al
  B.Emit({0xC3});             // ret
  return B.Bytes;
}

// 6b. Cross-block redundant movsx + movzx after `and eax, 0x7f` (vs negative `and eax, 0xff`)
fextl::vector<uint8_t> BuildCrossBlockMovsxAfterAnd(bool Mask7F) {
  CodeBuilder B;
  if (Mask7F) {
    B.Emit({0x83, 0xE0, 0x7F}); // and eax, 0x7f
  } else {
    B.Emit({0x25}); // and eax, 0xff
    B.EmitImm32(0xFF);
  }
  B.Emit({0x48, 0x85, 0xC9}); // test rcx, rcx
  const size_t JzAlt = B.EmitJcc8Placeholder(0x74);
  B.Emit({0x41, 0x83, 0xC1, 0x01}); // add r9d, 1
  const size_t JmpMerge = B.EmitJcc8Placeholder(0xEB);
  const size_t AltPos = B.Pos();
  B.PatchRel8(JzAlt, AltPos);
  B.Emit({0x41, 0x83, 0xC1, 0x02}); // add r9d, 2
  const size_t MergePos = B.Pos();
  B.PatchRel8(JmpMerge, MergePos);
  B.Emit({0x0F, 0xBE, 0xD0});       // movsx edx, al
  B.Emit({0x44, 0x0F, 0xB6, 0xC0}); // movzx r8d, al
  B.Emit({0xC3});                   // ret
  return B.Bytes;
}

struct SplitMix64 {
  uint64_t State;
  uint64_t Next() {
    uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
    Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
    Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
    return Z ^ (Z >> 31);
  }
  uint32_t NextU32(uint32_t Bound) {
    return static_cast<uint32_t>(Next() % Bound);
  }
};

struct RandomProgram {
  fextl::vector<uint8_t> Code;
  std::array<uint64_t, 16> InitRegs {};
  std::array<uint8_t, 256> InitInput {};
};

RandomProgram GenerateRandomPartialRegProgram(SplitMix64& Rng, uint32_t SeedIdx) {
  RandomProgram P;
  for (size_t i = 0; i < 256; ++i) {
    // Bias toward boundary values (0x00, 0x7F, 0x80, 0xFF) as well as arbitrary bytes.
    const uint32_t Pick = Rng.NextU32(8);
    if (Pick == 0) {
      P.InitInput[i] = 0x00;
    } else if (Pick == 1) {
      P.InitInput[i] = 0x7F;
    } else if (Pick == 2) {
      P.InitInput[i] = 0x80;
    } else if (Pick == 3) {
      P.InitInput[i] = 0xFF;
    } else {
      P.InitInput[i] = static_cast<uint8_t>(Rng.Next() & 0xFF);
    }
  }

  for (size_t r = 0; r < 16; ++r) {
    P.InitRegs[r] = Rng.Next();
  }
  // rcx = 0 (loop counter), r8 = iteration count in [1..12].
  P.InitRegs[FEXCore::X86State::REG_RCX] = 0;
  P.InitRegs[FEXCore::X86State::REG_R8] = 1 + (SeedIdx % 12);

  CodeBuilder B;

  // Preheader choice for RAX/RBX upper bits.
  switch (Rng.NextU32(6)) {
  case 0: B.Emit({0x31, 0xC0}); break; // xor eax, eax
  case 1:
    B.Emit({0x48, 0xB8});
    B.EmitImm64(0xDEAD'BEEF'0000'0000ULL | (Rng.Next() & 0xFFFF'FFFFULL));
    break;
  case 2: B.Emit({0x83, 0xE0, 0x7F}); break; // and eax, 0x7f
  case 3:
    B.Emit({0x25});
    B.EmitImm32(0xFF);
    break;                                         // and eax, 0xff
  case 4: B.Emit({0x31, 0xC0, 0x31, 0xDB}); break; // xor eax, eax; xor ebx, ebx
  default: break;                                  // leave arbitrary dirty 64-bit RAX
  }

  const uint32_t Shape = SeedIdx % 4;
  if (Shape == 0 || Shape == 1) {
    // Counted loop with partial-reg ops, optional inner diamond, optional barrier store.
    const size_t LoopPos = B.Pos();
    if (Shape == 0) {
      B.Emit({0x8A, 0x04, 0x0E}); // mov al, [rsi + rcx]
    } else {
      B.Emit({0x66, 0x8B, 0x04, 0x4E}); // mov ax, [rsi + rcx*2]
    }

    const uint32_t BodyOp = Rng.NextU32(7);
    switch (BodyOp) {
    case 0: B.Emit({0x00, 0xC2}); break;                              // add dl, al
    case 1: B.Emit({0x66, 0x01, 0xC2}); break;                        // add dx, ax
    case 2: B.Emit({0x24, 0x7F}); break;                              // and al, 0x7f
    case 3: B.Emit({0x0C, 0x80}); break;                              // or al, 0x80
    case 4: B.Emit({0x34, static_cast<uint8_t>(Rng.Next())}); break;  // xor al, imm8
    case 5: B.Emit({0x88, 0xDC}); break;                              // mov ah, bl
    default: B.Emit({0x04, static_cast<uint8_t>(Rng.Next())}); break; // add al, imm8
    }

    if (Rng.NextU32(2) == 0) {
      B.Emit({0x0F, 0xB6, 0xD0}); // movzx edx, al
    } else if (Rng.NextU32(2) == 0) {
      B.Emit({0x0F, 0xBE, 0xD0}); // movsx edx, al
    } else if (Rng.NextU32(2) == 0) {
      B.Emit({0x0F, 0xB6, 0xD4}); // movzx edx, ah
    } else {
      B.Emit({0x0F, 0xBE, 0xD4}); // movsx edx, ah
    }

    if (Rng.NextU32(3) == 0) {
      // Inner branch testing AL or AH.
      B.Emit({0x84, 0xC0}); // test al, al
      const size_t JzSkip = B.EmitJcc8Placeholder(0x74);
      B.Emit({0x0F, 0x95, 0xC3}); // setne bl
      if (Rng.NextU32(2) == 0) {
        B.Emit({0x48, 0x89, 0x47, 0x08}); // mov [rdi+8], rax (fault barrier)
      }
      B.PatchRel8(JzSkip, B.Pos());
    }

    B.Emit({0x48, 0xFF, 0xC1}); // inc rcx
    B.Emit({0x4C, 0x39, 0xC1}); // cmp rcx, r8
    B.EmitJcc8Back(0x72, LoopPos);
  } else {
    // Multi-block diamond with partial-reg writes, setcc, extensions, and optional kill/barrier.
    B.Emit({0x49, 0xF7, 0xC1}); // test r9, imm32
    B.EmitImm32(1);
    const size_t JzElse = B.EmitJcc8Placeholder(0x74);

    // Then arm
    switch (Rng.NextU32(5)) {
    case 0:
      B.Emit({0x4C, 0x39, 0xC2}); // cmp rdx, r8
      B.Emit({0x0F, 0x95, 0xC0}); // setne al
      break;
    case 1:
      B.Emit({0x8A, 0x06}); // mov al, [rsi]
      B.Emit({0x24, 0x7F}); // and al, 0x7f
      break;
    case 2:
      B.Emit({0x88, 0xD8}); // mov al, bl
      B.Emit({0x88, 0xDC}); // mov ah, bl
      break;
    case 3:
      B.Emit({0x0F, 0x94, 0xC0}); // sete al
      break;
    default:
      B.Emit({0x66, 0x8B, 0x06}); // mov ax, [rsi]
      break;
    }
    const size_t JmpMerge = B.EmitJcc8Placeholder(0xEB);

    // Else arm
    B.PatchRel8(JzElse, B.Pos());
    switch (Rng.NextU32(5)) {
    case 0: B.Emit({0xB0, static_cast<uint8_t>(Rng.Next())}); break; // mov al, imm8
    case 1: B.Emit({0xB4, static_cast<uint8_t>(Rng.Next())}); break; // mov ah, imm8
    case 2: B.Emit({0x8A, 0x06}); break;                             // mov al, [rsi]
    case 3:
      B.Emit({0x4C, 0x39, 0xD0}); // cmp rax, r10
      B.Emit({0x0F, 0x9F, 0xC0}); // setg al
      break;
    default: B.Emit({0x88, 0xD0}); break; // mov al, dl
    }

    // Merge block
    B.PatchRel8(JmpMerge, B.Pos());
    B.Emit({0x84, 0xC0}); // test al, al
    const size_t JzZero = B.EmitJcc8Placeholder(0x74);
    B.Emit({0x0F, 0xBE, 0xD0});       // movsx edx, al
    B.Emit({0x44, 0x0F, 0xB6, 0xC0}); // movzx r8d, al
    const size_t JmpAfter = B.EmitJcc8Placeholder(0xEB);
    B.PatchRel8(JzZero, B.Pos());
    B.Emit({0x0F, 0xB7, 0xD0}); // movzx edx, ax
    B.Emit({0x0F, 0xBF, 0xD8}); // movsx ebx, ax
    B.PatchRel8(JmpAfter, B.Pos());
  }

  // Optional barrier store + optional full overwrite of RAX before exit.
  if (Rng.NextU32(3) == 0) {
    B.Emit({0x48, 0x89, 0x07}); // mov [rdi], rax
  } else if (Rng.NextU32(2) == 0) {
    B.Emit({0x4C, 0x89, 0x07}); // mov [rdi], r8 (fault barrier without reading rax)
  }

  if (Rng.NextU32(2) == 0) {
    B.Emit({0x31, 0xC0}); // xor eax, eax (kills rax across blocks)
  } else {
    B.Emit({0x48, 0x89, 0x47, 0x10}); // mov [rdi+16], rax (observes full 64-bit rax)
  }

  B.Emit({0xC3}); // ret
  P.Code = std::move(B.Bytes);
  return P;
}
} // namespace

TEST_CASE("PartialRegCrossBlock - byte loop mov al eliminates Bfi when RAX upper bits are zeroed") {
  const auto Code = BuildByteLoopMovAl(/*ZeroEax=*/true);

  SECTION("Disassembly eliminates Bfi on RAX") {
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    const uint8_t ArmRAX = Env.ArmRegForX86(FEXCore::X86State::REG_RAX);
    CHECK(CountBfiWritingArmReg(Lines, ArmRAX) == 0);
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
  SECTION("Execution preserves exact 64-bit RAX and RDX across iterations") {
    PartialRegExecEnv Env;
    const uint64_t Entry = Env.EmitCode(0, Code);
    const std::array<uint8_t, 8> Bytes {0x11, 0x80, 0x7F, 0xFF, 0x05, 0xAA, 0x00, 0xC3};
    std::memcpy(Env.InputBuf(), Bytes.data(), Bytes.size());

    std::array<uint64_t, 16> Init {};
    Init[FEXCore::X86State::REG_RAX] = 0xCAFE'BABE'DEAD'BEEFULL;
    Init[FEXCore::X86State::REG_RDX] = 0x1122'3344'5566'7700ULL;
    Init[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.InputBuf());
    Init[FEXCore::X86State::REG_RCX] = 0;
    Init[FEXCore::X86State::REG_R8] = Bytes.size();

    Env.Run(Entry, Init);

    uint8_t ExpectedSum = 0;
    for (uint8_t B : Bytes) {
      ExpectedSum = static_cast<uint8_t>(ExpectedSum + B);
    }
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xC3ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == (0x1122'3344'5566'7700ULL | ExpectedSum));
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == Bytes.size());
  }
#endif
}

TEST_CASE("PartialRegCrossBlock - word loop mov ax eliminates Bfi when RAX upper bits are zeroed") {
  const auto Code = BuildWordLoopMovAx();

  SECTION("Disassembly eliminates all Bfi") {
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    CHECK(CountBfiLike(Lines) == 0);
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
  SECTION("Execution preserves exact 64-bit RAX and 32-bit RDX sum") {
    PartialRegExecEnv Env;
    const uint64_t Entry = Env.EmitCode(0, Code);
    const std::array<uint16_t, 6> Words {0x0001, 0x7FFF, 0x8000, 0xFFFF, 0x1234, 0xABCD};
    std::memcpy(Env.InputBuf(), Words.data(), Words.size() * sizeof(uint16_t));

    std::array<uint64_t, 16> Init {};
    Init[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'FFFF'FFFFULL;
    Init[FEXCore::X86State::REG_RDX] = 0xDEAD'BEEF'0000'0000ULL;
    Init[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.InputBuf());
    Init[FEXCore::X86State::REG_RCX] = 0;
    Init[FEXCore::X86State::REG_R8] = Words.size();

    Env.Run(Entry, Init);

    uint32_t ExpectedSum = 0;
    for (uint16_t W : Words) {
      ExpectedSum += W;
    }
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xABCDULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == ExpectedSum);
  }
#endif
}

TEST_CASE("PartialRegCrossBlock - negative byte loop preserves Bfi when upper RAX bits are non-zero") {
  const auto Code = BuildByteLoopMovAl(/*ZeroEax=*/false);

  SECTION("Disassembly preserves Bfi on RAX") {
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    const uint8_t ArmRAX = Env.ArmRegForX86(FEXCore::X86State::REG_RAX);
    CHECK(CountBfiWritingArmReg(Lines, ArmRAX) >= 1);
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
  SECTION("Execution preserves 0xdeadbeef00000000 upper bits in RAX") {
    PartialRegExecEnv Env;
    const uint64_t Entry = Env.EmitCode(0, Code);
    const std::array<uint8_t, 5> Bytes {0x12, 0x34, 0x56, 0x78, 0x9A};
    std::memcpy(Env.InputBuf(), Bytes.data(), Bytes.size());

    std::array<uint64_t, 16> Init {};
    Init[FEXCore::X86State::REG_RDX] = 0xAABB'CCDD'EEFF'0000ULL;
    Init[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.InputBuf());
    Init[FEXCore::X86State::REG_RCX] = 0;
    Init[FEXCore::X86State::REG_R8] = Bytes.size();

    Env.Run(Entry, Init);

    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'0000'009AULL);
  }
#endif
}

TEST_CASE("PartialRegCrossBlock - cross-block diamond setcc eliminates Bfi via demanded-bits") {
  const auto Code = BuildDiamondSetcc();

  SECTION("Disassembly eliminates Bfi on both diamond arms") {
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    CHECK(CountBfiLike(Lines) == 0);
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
  SECTION("Execution produces exact results across all branch paths") {
    PartialRegExecEnv Env;
    const uint64_t Entry = Env.EmitCode(0, Code);

    // Path 1: rcx == 0 -> else arm sets al = 1 -> r9d = 42, rax = 0
    {
      std::array<uint64_t, 16> Init {};
      Init[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'1234'5600ULL;
      Init[FEXCore::X86State::REG_RCX] = 0;
      Env.Run(Entry, Init);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 42);
    }

    // Path 2: rcx != 0, rdx == r8 -> then arm sets al = 0 -> r9d = 7, rax = 0
    {
      std::array<uint64_t, 16> Init {};
      Init[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'1234'56FFULL;
      Init[FEXCore::X86State::REG_RCX] = 1;
      Init[FEXCore::X86State::REG_RDX] = 99;
      Init[FEXCore::X86State::REG_R8] = 99;
      Env.Run(Entry, Init);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 7);
    }

    // Path 3: rcx != 0, rdx != r8 -> then arm sets al = 1 -> r9d = 42, rax = 0
    {
      std::array<uint64_t, 16> Init {};
      Init[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'1234'5600ULL;
      Init[FEXCore::X86State::REG_RCX] = 1;
      Init[FEXCore::X86State::REG_RDX] = 10;
      Init[FEXCore::X86State::REG_R8] = 20;
      Env.Run(Entry, Init);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 42);
    }
  }
#endif
}

TEST_CASE("PartialRegCrossBlock - cross-block fault barrier preserves Bfi when upper bits are unknown") {
  const auto Code = BuildCrossBlockFaultBarrier();

  SECTION("Disassembly preserves Bfi before cross-block StoreMem barrier") {
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    const uint8_t ArmRAX = Env.ArmRegForX86(FEXCore::X86State::REG_RAX);
    CHECK(CountBfiWritingArmReg(Lines, ArmRAX) >= 2);
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
  SECTION("Execution stores r8 and clears rax") {
    PartialRegExecEnv Env;
    const uint64_t Entry = Env.EmitCode(0, Code);
    std::array<uint64_t, 16> Init {};
    Init[FEXCore::X86State::REG_RAX] = 0x1122'3344'5566'7788ULL;
    Init[FEXCore::X86State::REG_RBX] = 0xAA;
    Init[FEXCore::X86State::REG_RCX] = 1;
    Init[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.OutputBuf());
    Init[FEXCore::X86State::REG_R8] = 0x5566'7788'99AA'BBCCULL;

    Env.Run(Entry, Init);
    CHECK(*reinterpret_cast<uint64_t*>(Env.OutputBuf()) == 0x5566'7788'99AA'BBCCULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0);
  }
#endif
}

TEST_CASE("PartialRegCrossBlock - cross-block redundant movzx and movsx elimination") {
  SECTION("LoadMem i8Bit into zeroed RAX eliminates cross-block Bfi and movzx") {
    const auto Code = BuildCrossBlockMovzxAfterByteLoad();
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    CHECK(CountBfiLike(Lines) == 0);
    CHECK(CountContaining(Lines, "ubfx ") == 0);
    CHECK(CountContaining(Lines, "uxtb ") == 0);
  }

  SECTION("and eax, 0x7f eliminates cross-block movsx and movzx") {
    const auto Code = BuildCrossBlockMovsxAfterAnd(/*Mask7F=*/true);
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    CHECK(CountContaining(Lines, "sbfx ") == 0);
    CHECK(CountContaining(Lines, "sxtb ") == 0);
    CHECK(CountContaining(Lines, "ubfx ") == 0);
    CHECK(CountContaining(Lines, "uxtb ") == 0);
  }

  SECTION("and eax, 0xff eliminates movzx but preserves movsx since sign bit 7 may be set") {
    const auto Code = BuildCrossBlockMovsxAfterAnd(/*Mask7F=*/false);
    RequireDisassembly();
    PartialRegDisasmEnv Env;
    const auto Lines = Env.Compile(Code);
    INFO(JoinLines(Lines));
    CHECK(CountContaining(Lines, "ubfx ") == 0);
    CHECK(CountContaining(Lines, "uxtb ") == 0);
    CHECK((CountContaining(Lines, "sbfx ") + CountContaining(Lines, "sxtb ")) >= 1);
  }

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
  SECTION("Execution of movzx and movsx cross-block cases is exact") {
    PartialRegExecEnv Env;
    const uint64_t EntryLoad = Env.EmitCode(0, BuildCrossBlockMovzxAfterByteLoad());
    const uint64_t Entry7F = Env.EmitCode(1, BuildCrossBlockMovsxAfterAnd(/*Mask7F=*/true));
    const uint64_t EntryFF = Env.EmitCode(2, BuildCrossBlockMovsxAfterAnd(/*Mask7F=*/false));

    Env.InputBuf()[0] = 0xE5;
    Env.OutputBuf()[0] = 0x91;

    std::array<uint64_t, 16> Init {};
    Init[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'FFFF'FF80ULL;
    Init[FEXCore::X86State::REG_RCX] = 1;
    Init[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.InputBuf());
    Init[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.OutputBuf());
    Env.Run(EntryLoad, Init);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xE5ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0xE5ULL);

    Init[FEXCore::X86State::REG_RCX] = 0;
    Env.Run(EntryLoad, Init);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x91ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x91ULL);

    Init[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DEF5ULL;
    Init[FEXCore::X86State::REG_RCX] = 1;
    Env.Run(Entry7F, Init);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x75ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x75ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R8] == 0x75ULL);

    Init[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DE80ULL;
    Init[FEXCore::X86State::REG_RCX] = 0;
    Env.Run(EntryFF, Init);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x80ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0xFFFF'FF80ULL);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R8] == 0x80ULL);
  }
#endif
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
TEST_CASE("PartialRegCrossBlock - randomized differential O0 vs optimized execution across 128 patterns") {
  constexpr uint32_t NumCases = 128;
  SplitMix64 Rng {0x68A1'7C3E'91B5'2D4FULL};
  fextl::vector<RandomProgram> Programs;
  Programs.reserve(NumCases);
  for (uint32_t i = 0; i < NumCases; ++i) {
    Programs.push_back(GenerateRandomPartialRegProgram(Rng, i));
  }

  struct ExecSnapshot {
    std::array<uint64_t, 16> Regs {};
    std::array<uint8_t, 64> OutMem {};
  };

  auto RunSuite = [&](bool DisableOpt) {
    PartialRegExecEnv Env(DisableOpt);
    fextl::vector<ExecSnapshot> Results;
    Results.reserve(NumCases);
    for (uint32_t i = 0; i < NumCases; ++i) {
      const auto& P = Programs[i];
      std::memcpy(Env.InputBuf(), P.InitInput.data(), P.InitInput.size());
      std::memset(Env.OutputBuf(), 0x5A, 64);

      auto Regs = P.InitRegs;
      Regs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.InputBuf());
      Regs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.OutputBuf());

      const uint64_t Entry = Env.EmitCode(i, P.Code);
      Env.Run(Entry, Regs);

      ExecSnapshot Snap;
      for (size_t r = 0; r < 16; ++r) {
        Snap.Regs[r] = Env.Thread->CurrentFrame->State.gregs[r];
      }
      // Normalize RSP/RSI/RDI which hold env-specific pointers (we check values written to OutMem instead).
      Snap.Regs[FEXCore::X86State::REG_RSP] = 0;
      Snap.Regs[FEXCore::X86State::REG_RSI] = 0;
      Snap.Regs[FEXCore::X86State::REG_RDI] = 0;
      std::memcpy(Snap.OutMem.data(), Env.OutputBuf(), Snap.OutMem.size());
      Results.push_back(Snap);
    }
    return Results;
  };

  const auto Expected = RunSuite(/*DisableOpt=*/true);
  const auto Actual = RunSuite(/*DisableOpt=*/false);

  for (uint32_t i = 0; i < NumCases; ++i) {
    INFO("Randomized case #" << i);
    for (size_t r = 0; r < 16; ++r) {
      INFO("GPR index " << r);
      REQUIRE(Actual[i].Regs[r] == Expected[i].Regs[r]);
    }
    REQUIRE(Actual[i].OutMem == Expected[i].OutMem);
  }
}
#endif
