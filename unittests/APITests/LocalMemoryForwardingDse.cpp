// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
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
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using namespace FEXCore::IR;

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

bool IsArm64MemoryLoad(uint32_t W, uint8_t& OutRn) {
  OutRn = static_cast<uint8_t>((W >> 5) & 0x1FU);

  if ((W & 0x3B000000U) == 0x39000000U || (W & 0x3B000000U) == 0x38000000U) {
    const uint32_t V = (W >> 26) & 1U;
    const uint32_t Opc = (W >> 22) & 3U;
    const uint32_t Size = (W >> 30) & 3U;
    if (V == 0) {
      return Opc != 0 && !(Size == 3 && Opc == 2);
    }
    return Opc == 1 || (Size == 0 && Opc == 3);
  }

  if ((W & 0x3F200C00U) == 0x19000000U) {
    const uint32_t Opc = (W >> 22) & 3U;
    return Opc != 0;
  }

  if ((W & 0x3A000000U) == 0x28000000U) {
    return (W & 0x00400000U) != 0;
  }

  if ((W & 0x3F400000U) == 0x08400000U) {
    return true;
  }

  if ((W & 0xBFFF0000U) == 0x0C400000U || (W & 0xBFE00000U) == 0x0D400000U) {
    return true;
  }

  return false;
}

bool IsArm64MemoryStore(uint32_t W, uint8_t& OutRn) {
  OutRn = static_cast<uint8_t>((W >> 5) & 0x1FU);

  // Load/Store register (unsigned imm, unscaled imm, pre/post, reg offset).
  if ((W & 0x3B000000U) == 0x39000000U || (W & 0x3B000000U) == 0x38000000U) {
    const uint32_t V = (W >> 26) & 1U;
    const uint32_t Opc = (W >> 22) & 3U;
    const uint32_t Size = (W >> 30) & 3U;
    if (V == 0) {
      return Opc == 0;
    }
    return Opc == 0 || (Size == 0 && Opc == 2);
  }

  // RCPC2 STLUR*.
  if ((W & 0x3FE00C00U) == 0x19000000U) {
    return true;
  }

  // Load/Store pair (STP / STNP).
  if ((W & 0x3A000000U) == 0x28000000U) {
    return (W & 0x00400000U) == 0;
  }

  // Store-release / Store-exclusive (STLR* / STXR* / STLXR*).
  if ((W & 0x3F400000U) == 0x08000000U) {
    return true;
  }

  // AdvSIMD ST1/ST2/ST3/ST4.
  if ((W & 0xBFFF0000U) == 0x0C000000U || (W & 0xBFE00000U) == 0x0D000000U) {
    return true;
  }

  return false;
}

bool IsArm64Ldp(uint32_t W, uint8_t& OutRn) {
  OutRn = static_cast<uint8_t>((W >> 5) & 0x1FU);
  return (W & 0x3A400000U) == 0x28400000U;
}

struct CompileStats {
  size_t TotalInsns {0};
  size_t GuestLoads {0};
  size_t BaseLoads {0};
  size_t BaseLdp {0};
  size_t GuestStores {0};
  size_t BaseStores {0};
};

struct DseEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  static constexpr size_t PageSize = 4096;
  static constexpr size_t CodeMemSize = PageSize * 16;
  static constexpr size_t DataMemSize = PageSize * 4;
  uint64_t SentinelStopRIP {0x0000'7FFF'DEAD'0000ULL};

  explicit DseEnv(bool DisableOpts = false, bool EnableSoftwareTSO = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, DisableOpts ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, EnableSoftwareTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, EnableSoftwareTSO ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = false;
    HostFeatures.SupportsRPRES = false;
    HostFeatures.SupportsRCPC = true;
    HostFeatures.SupportsTSOImm9 = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    if (!EnableSoftwareTSO) {
      CTX->SetHardwareTSOSupport(true);
    }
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

    CodeMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, CodeMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataMem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, DataMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeMem != MAP_FAILED);
    REQUIRE(DataMem != MAP_FAILED);
    std::memset(CodeMem, 0xCC, CodeMemSize);
    std::memset(DataMem, 0, DataMemSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~DseEnv() {
    if (CodeMem && CodeMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeMem, CodeMemSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataMem, DataMemSize);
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

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t* DataMid() const {
    return DataMem + PageSize * 2;
  }

  uint64_t CodeSlotRIP(size_t Slot) const {
    return reinterpret_cast<uint64_t>(CodeMem) + Slot * 256;
  }

  CompileStats CompileAndInspect(const fextl::vector<uint8_t>& Bytes, uint8_t X86BaseReg = FEXCore::X86State::REG_RDI, size_t Slot = 0) {
    uint8_t* Dst = CodeMem + Slot * 256;
    std::memset(Dst, 0xCC, 256);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    const uint64_t RIP = CodeSlotRIP(Slot);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Res = Impl()->CompileCode(Thread, RIP, 256);
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    const uint8_t ArmBase = SigCfg.SRAGPRMapping[X86BaseReg];

    CompileStats Stats {};
    for (const uint32_t W : InstructionsUntilExit(Res.CompiledCode, RIP)) {
      ++Stats.TotalInsns;
      uint8_t Rn = 0;
      if (IsArm64MemoryLoad(W, Rn)) {
        if (Rn != 28 && Rn != 31) {
          ++Stats.GuestLoads;
          if (Rn == ArmBase) {
            ++Stats.BaseLoads;
            if (IsArm64Ldp(W, Rn)) {
              ++Stats.BaseLdp;
            }
          }
        }
      } else if (IsArm64MemoryStore(W, Rn)) {
        if (Rn != 28 && Rn != 31) {
          ++Stats.GuestStores;
          if (Rn == ArmBase) {
            ++Stats.BaseStores;
          }
        }
      }
    }
    return Stats;
  }

  void RunGuestAtSlot(const fextl::vector<uint8_t>& Bytes, uint64_t StackPtr, size_t Slot = 0) {
    uint8_t* Dst = CodeMem + Slot * 256;
    std::memset(Dst, 0xCC, 256);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    *reinterpret_cast<uint64_t*>(StackPtr) = SentinelStopRIP;
    auto* Frame = Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.rip = CodeSlotRIP(Slot);
    CTX->ExecuteThread(Thread);
  }
};

struct IRPassResult {
  fextl::vector<IROps> After;
  uint32_t SpillSlots {0};

  size_t Count(IROps Op) const {
    return std::count(After.begin(), After.end(), Op);
  }
};

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Value, OpSize Size = OpSize::i64Bit) {
  Ref Store = IREmit._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

void StoreFPR(IREmitter& IREmit, uint8_t Reg, Ref Value, OpSize Size = OpSize::i128Bit) {
  Ref Store = IREmit._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg, OpSize Size = OpSize::i64Bit) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, Size);
}

Ref LoadFPR(IREmitter& IREmit, uint8_t Reg, OpSize Size = OpSize::i128Bit) {
  return IREmit._LoadRegister(Reg, RegClass::FPR, Size);
}

template<typename Fn>
IRPassResult RunIRPass(Fn&& Build, bool SupportsSVE256 = false, bool SupportsAFP = false, bool RunRA = false) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
  auto Block = IREmit.CreateCodeNode();
  IREmit.SetCurrentCodeBlock(Block);
  Header.first->Blocks = IREmit.WrapNode(Block);

  Build(IREmit);
  IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

  CreateLocalMemoryForwardingPass(SupportsSVE256, SupportsAFP)->Run(&IREmit);
  Validation::CreateIRValidation()->Run(&IREmit);

  IRPassResult Result;
  auto IR = IREmit.ViewIR();
  for (auto [CodeNode, IROp] : IR.GetCode(Block)) {
    Result.After.push_back(IROp->Op);
  }

  if (RunRA) {
    auto RAPassPtr = CreateRegisterAllocationPass(nullptr);
    auto* RAPass = static_cast<RegisterAllocationPass*>(RAPassPtr.get());
    RAPass->AddRegisters(RegClass::GPR, 6);
    RAPass->AddRegisters(RegClass::GPRFixed, 16);
    RAPass->AddRegisters(RegClass::FPR, 14);
    RAPass->AddRegisters(RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(0);
    RAPass->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);
    Result.SpillSlots = IREmit.ViewIR().GetHeader()->SpillSlots;
  }

  return Result;
}

template<typename Fn>
IRPassResult RunMultiBlockIRPass(Fn&& Build) {
  FEXCore::Utils::PooledAllocatorMalloc Allocator;
  IREmitter IREmit(Allocator, false);
  IREmit.ReownOrClaimBuffer();

  auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 2, 0, 0);
  auto Block0 = IREmit.CreateCodeNode();
  Header.first->Blocks = IREmit.WrapNode(Block0);
  IREmit.SetCurrentCodeBlock(Block0);
  auto Block1 = IREmit.CreateNewCodeBlockAtEnd();

  Build(IREmit, Block0, Block1);

  CreateLocalMemoryForwardingPass(false, false)->Run(&IREmit);
  Validation::CreateIRValidation()->Run(&IREmit);

  IRPassResult Result;
  auto IR = IREmit.ViewIR();
  for (auto [BlockNode, BlockHdr] : IR.GetBlocks()) {
    for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
      Result.After.push_back(IROp->Op);
    }
  }
  return Result;
}

#ifdef VIXL_SIMULATOR
int RunInForkedChildExpectSignal(DseEnv& Env, const fextl::vector<uint8_t>& Bytes, uint64_t StackPtr, size_t Slot) {
  // Pre-compile in parent so only execution occurs in the forked child.
  Env.CompileAndInspect(Bytes, FEXCore::X86State::REG_RDI, Slot);
  std::fflush(nullptr);
  const pid_t Pid = ::fork();
  REQUIRE(Pid >= 0);
  if (Pid == 0) {
    // Reset Catch2's fatal signal handlers so expected SIGSEGV terminates cleanly with WIFSIGNALED.
    struct sigaction DefaultAction {};
    DefaultAction.sa_handler = SIG_DFL;
    sigemptyset(&DefaultAction.sa_mask);
    ::sigaction(SIGSEGV, &DefaultAction, nullptr);
    ::sigaction(SIGBUS, &DefaultAction, nullptr);
    ::sigaction(SIGABRT, &DefaultAction, nullptr);
    Env.RunGuestAtSlot(Bytes, StackPtr, Slot);
    ::_exit(0);
  }
  int Status = 0;
  REQUIRE(::waitpid(Pid, &Status, 0) == Pid);
  return Status;
}

struct XorShift64 {
  uint64_t State;
  uint64_t Next() {
    uint64_t X = State;
    X ^= X << 13;
    X ^= X >> 7;
    X ^= X << 17;
    State = X;
    return X;
  }
  uint32_t Range(uint32_t N) {
    return static_cast<uint32_t>(Next() % N);
  }
};

struct GuestSnapshot {
  std::array<uint64_t, 16> GPRs {};
  std::array<std::array<uint64_t, 2>, 16> XMMs {};
  std::array<std::array<uint64_t, 2>, 16> YMMHigh {};
  std::array<uint8_t, 256> Mem {};

  bool operator==(const GuestSnapshot& Other) const = default;
};

// Emit randomized x86-64 sequences exercising overwritten stores, wider/narrower stores,
// RMW load-after-store-then-store, redundant re-stores, cross-class stores/loads,
// AVX2 256-bit loads (LoadMemPair), dynamic indexed accesses, aliasing loads, and barriers.
fextl::vector<uint8_t> BuildRandomDseProgram(XorShift64& Rng) {
  fextl::vector<uint8_t> Code;
  auto Emit = [&](std::initializer_list<uint8_t> Bytes) {
    for (uint8_t B : Bytes) {
      Code.push_back(B);
    }
  };

  // GPRs used: rax(0), rcx(1), rdx(2), rbx(3) as value regs; rdi(7) = base buf, rsi(6) = alias/alt ptr, r8(8) = index (0..3).
  constexpr uint8_t ValRegs[4] = {0, 1, 2, 3};
  constexpr uint8_t Offsets[4] = {0x20, 0x28, 0x30, 0x40};

  const uint32_t NumOps = 4 + Rng.Range(10);
  for (uint32_t Step = 0; Step < NumOps; ++Step) {
    const uint8_t Reg = ValRegs[Rng.Range(4)];
    const uint8_t Reg2 = ValRegs[Rng.Range(4)];
    const uint8_t Off = Offsets[Rng.Range(4)];
    const uint8_t Xmm = static_cast<uint8_t>(Rng.Range(4));
    const uint8_t Xmm2 = static_cast<uint8_t>(Rng.Range(4));
    const uint32_t Kind = Rng.Range(22);

    switch (Kind) {
    case 0: // mov [rdi + Off], r64
      Emit({0x48, 0x89, static_cast<uint8_t>(0x47 | (Reg << 3)), Off});
      break;
    case 1: // mov [rdi + Off], r32
      Emit({0x89, static_cast<uint8_t>(0x47 | (Reg << 3)), Off});
      break;
    case 2: // mov [rdi + Off], r16
      Emit({0x66, 0x89, static_cast<uint8_t>(0x47 | (Reg << 3)), Off});
      break;
    case 3: // mov [rdi + Off], r8 (low byte)
      Emit({0x88, static_cast<uint8_t>(0x47 | (Reg << 3)), Off});
      break;
    case 4: // mov r64, [rdi + Off]
      Emit({0x48, 0x8B, static_cast<uint8_t>(0x47 | (Reg << 3)), Off});
      break;
    case 5: // mov r32, [rdi + Off]
      Emit({0x8B, static_cast<uint8_t>(0x47 | (Reg << 3)), Off});
      break;
    case 6: // mov qword [rdi + Off], imm32 (sign-extended)
    {
      const uint32_t Imm = (Rng.Range(3) == 0) ? 0U : static_cast<uint32_t>(Rng.Next() & 0xFFU);
      Emit({0x48, 0xC7, 0x47, Off, static_cast<uint8_t>(Imm), static_cast<uint8_t>(Imm >> 8), static_cast<uint8_t>(Imm >> 16),
            static_cast<uint8_t>(Imm >> 24)});
      break;
    }
    case 7: // mov dword [rdi + Off], imm32
    {
      const uint32_t Imm = (Rng.Range(3) == 0) ? 0U : static_cast<uint32_t>(Rng.Next() & 0xFFFFU);
      Emit({0xC7, 0x47, Off, static_cast<uint8_t>(Imm), static_cast<uint8_t>(Imm >> 8), static_cast<uint8_t>(Imm >> 16),
            static_cast<uint8_t>(Imm >> 24)});
      break;
    }
    case 8: // add r64, imm8
      Emit({0x48, 0x83, static_cast<uint8_t>(0xC0 | Reg), static_cast<uint8_t>(1 + Rng.Range(31))});
      break;
    case 9: // xor r64, r64_2
      Emit({0x48, 0x31, static_cast<uint8_t>(0xC0 | (Reg2 << 3) | Reg)});
      break;
    case 10: // mov r64, r64_2 (SRA copy for redundant re-store testing)
      Emit({0x48, 0x89, static_cast<uint8_t>(0xC0 | (Reg2 << 3) | Reg)});
      break;
    case 11: // vmovups [rdi + Off], xmm
      Emit({0xC5, 0xF8, 0x11, static_cast<uint8_t>(0x47 | (Xmm << 3)), Off});
      break;
    case 12: // vmovups xmm, [rdi + Off]
      Emit({0xC5, 0xF8, 0x10, static_cast<uint8_t>(0x47 | (Xmm << 3)), Off});
      break;
    case 13: // vmovsd [rdi + Off], xmm
      Emit({0xC5, 0xFB, 0x11, static_cast<uint8_t>(0x47 | (Xmm << 3)), Off});
      break;
    case 14: // vmovsd xmm, [rdi + Off]
      Emit({0xC5, 0xFB, 0x10, static_cast<uint8_t>(0x47 | (Xmm << 3)), Off});
      break;
    case 15: // vmovups ymm, [rdi + 0x20] (LoadMemPair candidate!)
      Emit({0xC5, 0xFC, 0x10, static_cast<uint8_t>(0x47 | (Xmm << 3)), 0x20});
      break;
    case 16: // vaddps ymm, ymm2, [rdi + 0x20] (single-half LoadMemPair consumer!)
      Emit({0xC5, static_cast<uint8_t>(0xFC ^ (Xmm2 << 3)), 0x58, static_cast<uint8_t>(0x47 | (Xmm << 3)), 0x20});
      break;
    case 17: // vpxor xmm, xmm, xmm (zero vector for cross-class zero re-store)
      Emit({0xC5, static_cast<uint8_t>(0xF9 ^ (Xmm << 3)), 0xEF, static_cast<uint8_t>(0xC0 | (Xmm << 3) | Xmm)});
      break;
    case 18: // mov r32, [rsi + Off] (aliasing load guard!)
      Emit({0x8B, static_cast<uint8_t>(0x46 | (Reg << 3)), Off});
      break;
    case 19: // mov [rdi + r8*4 + 0x60], r32 (dynamic indexed store)
      Emit({0x42, 0x89, static_cast<uint8_t>(0x44 | (Reg << 3)), 0x87, 0x60});
      break;
    case 20: // mfence (barrier guard)
      Emit({0x0F, 0xAE, 0xF0});
      break;
    case 21: // lock add dword [rdi + 0x70], 1 (atomic barrier guard)
      Emit({0xF0, 0x83, 0x47, 0x70, 0x01});
      break;
    }
  }

  Code.push_back(0xC3); // ret
  return Code;
}
#endif
} // namespace

TEST_CASE("LocalMemoryForwardingDse - Direct IR positive overwritten-store DSE and redundant re-store") {
  SECTION("Store -> pure ALU -> same-addr same-width StoreMem deletes dead first store (store-only block)") {
    const auto Res = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = IREmit._Add(OpSize::i32Bit, V1, IREmit._InlineConstant(5));
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.SpillSlots == 0);
  }

  SECTION("Wider overwrite at exact same 64-bit address deletes narrower pending store (including cross-class)") {
    const auto Gpr4To8 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 3);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(Gpr4To8.Count(OP_STOREMEM) == 1);
    CHECK(Gpr4To8.SpillSlots == 0);

    const auto Gpr4ToFpr16 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref Vec = LoadFPR(IREmit, 0);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(Gpr4ToFpr16.Count(OP_STOREMEM) == 1);
    CHECK(Gpr4ToFpr16.SpillSlots == 0);
  }

  SECTION("RMW stack/struct slot: Store -> forwarded Load -> pure ALU -> Store eliminates BOTH Load and first Store") {
    const auto Res = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4); // RSP
        Ref V1 = LoadGPR(IREmit, 0);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Updated = IREmit._Add(OpSize::i64Bit, Reload, IREmit._InlineConstant(1));
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Updated, Base, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 0, Updated);
      },
      false, false, true);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.SpillSlots == 0);
  }

  SECTION("Linear-base rebased RSP overwrite and dynamic-indexed SRA overwrite delete first store") {
    const auto RebasedRsp = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Rsp0 = LoadGPR(IREmit, 4);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 3);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rsp0, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Rsp1 = IREmit._Sub(OpSize::i64Bit, Rsp0, IREmit._InlineConstant(8));
        StoreGPR(IREmit, 4, Rsp1);
        Ref RspNow = LoadGPR(IREmit, 4);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, RspNow, IREmit._InlineConstant(8), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(RebasedRsp.Count(OP_STOREMEM) == 1);

    const auto DynIndexed = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base0 = LoadGPR(IREmit, 7);
        Ref Idx0 = LoadGPR(IREmit, 6);
        Ref V1 = LoadGPR(IREmit, 0);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base0, Idx0, OpSize::i8Bit, MemOffsetType::SXTX, 4);
        Ref Base1 = LoadGPR(IREmit, 7);
        Ref Idx1 = LoadGPR(IREmit, 6);
        Ref V2 = IREmit._Add(OpSize::i32Bit, V1, IREmit._InlineConstant(9));
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Base1, Idx1, OpSize::i8Bit, MemOffsetType::SXTX, 4);
      },
      false, false, true);
    CHECK(DynIndexed.Count(OP_STOREMEM) == 1);
  }

  SECTION("Redundant same-value re-stores (same reg, narrowed const, cross-class zero, SRA copy, StoreMemPair half, chained overwrite)") {
    const auto SameReg = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref V1Again = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1Again, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(SameReg.Count(OP_STOREMEM) == 1);

    const auto NarrowedConst = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref C64 = IREmit._Constant(0x1122'3344'5566'7788ULL);
      Ref C32 = IREmit._Constant(0x5566'7788ULL);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, C64, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, C32, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(NarrowedConst.Count(OP_STOREMEM) == 1);

    const auto CrossClassZero = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref ZVec = IREmit._LoadNamedVectorConstant(OpSize::i128Bit, NamedVectorConstant::NAMED_VECTOR_ZERO);
      Ref ZeroGpr = IREmit._Constant(0);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, ZVec, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, ZeroGpr, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(CrossClassZero.Count(OP_STOREMEM) == 1);

    const auto ForwardedReloadAndSRACopy = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Rax = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Rax, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reloaded = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 3, Reloaded);
      StoreGPR(IREmit, 0, IREmit._Constant(0x9999)); // Clobber original RAX
      Ref Rbx = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Rbx, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(ForwardedReloadAndSRACopy.Count(OP_LOADMEM) == 0);
    CHECK(ForwardedReloadAndSRACopy.Count(OP_STOREMEM) == 1);

    const auto ChainedRedundantThenOverwrite = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    // Both the redundant narrow re-store AND the overwritten initial store are deleted.
    CHECK(ChainedRedundantThenOverwrite.Count(OP_STOREMEM) == 1);

    const auto StorePairThenRedundant = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 2);
      IREmit._StoreMemPair(RegClass::GPR, OpSize::i64Bit, V1, V2, Base, 0x20);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(StorePairThenRedundant.Count(OP_STOREMEMPAIR) == 1);
    CHECK(StorePairThenRedundant.Count(OP_STOREMEM) == 0);
  }

  SECTION("Multi-block store-only block runs DSE (NumLoads == 0 fix)") {
    const auto Res = RunMultiBlockIRPass([](IREmitter& IREmit, Ref Block0, Ref Block1) {
      IREmit.SetCurrentCodeBlock(Block0);
      Ref Base = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._Jump(Block1);

      IREmit.SetCurrentCodeBlock(Block1);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(Res.Count(OP_STOREMEM) == 1);
  }
}

TEST_CASE("LocalMemoryForwardingDse - Direct IR single-half LoadMemPair forwarding") {
  SECTION("Low half cached and high half uncached replaces LoadMemPair with 1 LoadMem") {
    const auto Res = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref X0 = LoadFPR(IREmit, 0);
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, X0, Base, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Out1 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        Ref Out2 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        IREmit._LoadMemPair(RegClass::FPR, OpSize::i128Bit, Base, 0, Out1, Out2);
        Ref X1 = LoadFPR(IREmit, 1);
        StoreFPR(IREmit, 1, IREmit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, X1, Out1));
        StoreFPR(IREmit, 2, Out2);
      },
      false, false, true);
    CHECK(Res.Count(OP_LOADMEMPAIR) == 0);
    CHECK(Res.Count(OP_LOADMEM) == 1);
    CHECK(Res.SpillSlots == 0);
  }

  SECTION("High half cached and low half uncached replaces LoadMemPair with 1 LoadMem (including -16 ldur offset)") {
    const auto ZeroOff = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref X0 = LoadFPR(IREmit, 0);
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, X0, Base, IREmit._InlineConstant(16), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Out1 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        Ref Out2 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        IREmit._LoadMemPair(RegClass::FPR, OpSize::i128Bit, Base, 0, Out1, Out2);
        StoreFPR(IREmit, 1, Out1);
        StoreFPR(IREmit, 2, Out2);
      },
      false, false, true);
    CHECK(ZeroOff.Count(OP_LOADMEMPAIR) == 0);
    CHECK(ZeroOff.Count(OP_LOADMEM) == 1);

    const auto NegInRange = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref X0 = LoadFPR(IREmit, 0);
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, X0, Base, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Out1 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        Ref Out2 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        IREmit._LoadMemPair(RegClass::FPR, OpSize::i128Bit, Base, static_cast<uint32_t>(-16), Out1, Out2);
        StoreFPR(IREmit, 1, Out1);
        StoreFPR(IREmit, 2, Out2);
      },
      false, false, true);
    CHECK(NegInRange.Count(OP_LOADMEMPAIR) == 0);
    CHECK(NegInRange.Count(OP_LOADMEM) == 1);
  }

  SECTION("Out-of-range negative LoadMemPair offset (-320) stays LoadMemPair to respect ldur [-256, 255] limit") {
    const auto OutOfRange = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref X0 = LoadFPR(IREmit, 0);
        Ref AddrHi = IREmit._Sub(OpSize::i64Bit, Base, IREmit._InlineConstant(304));
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, X0, AddrHi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Out1 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        Ref Out2 = IREmit._AllocateFPR(OpSize::i128Bit, OpSize::i128Bit);
        IREmit._LoadMemPair(RegClass::FPR, OpSize::i128Bit, Base, static_cast<uint32_t>(-320), Out1, Out2);
        StoreFPR(IREmit, 1, Out1);
        StoreFPR(IREmit, 2, Out2);
      },
      false, false, true);
    CHECK(OutOfRange.Count(OP_LOADMEMPAIR) == 1);
    CHECK(OutOfRange.Count(OP_LOADMEM) == 0);
  }
}

TEST_CASE("LocalMemoryForwardingDse - Direct IR negative soundness guards") {
  SECTION("Intervening aliasing load or disjoint faulting load prevents DSE") {
    const auto AliasLoad = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref Rsi = LoadGPR(IREmit, 6);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref L = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Rsi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, L);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(AliasLoad.Count(OP_STOREMEM) == 2);

    const auto DisjointFaultingLoad = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref L = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Rdi, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, L);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(DisjointFaultingLoad.Count(OP_STOREMEM) == 2);
  }

  SECTION("Intervening disjoint store blocks both DSE and redundant re-store (x86-TSO + SEH ordering)") {
    const auto DisjointDse = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      Ref V3 = LoadGPR(IREmit, 2);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rdi, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(DisjointDse.Count(OP_STOREMEM) == 3);

    const auto DisjointRedundant = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rdi, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(DisjointRedundant.Count(OP_STOREMEM) == 3);
  }

  SECTION("Intervening Div, Fence, Atomic, StoreMemTSO, and F64 host-call ops block DSE and redundant re-store") {
    const auto InterveningDiv = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      Ref Divisor = LoadGPR(IREmit, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Q = IREmit._AllocateGPR(false);
      Ref R = IREmit._AllocateGPR(false);
      IREmit._Div(OpSize::i32Bit, V1, IREmit._Constant(0), Divisor, Q, R);
      StoreGPR(IREmit, 0, Q);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(InterveningDiv.Count(OP_STOREMEM) == 2);

    const auto InterveningFence = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._Fence(FenceType::LoadStore);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(InterveningFence.Count(OP_STOREMEM) == 2);

    const auto InterveningAtomic = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref Rsi = LoadGPR(IREmit, 6);
      Ref V1 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._AtomicFetchAdd(OpSize::i32Bit, Rsi, IREmit._Constant(1));
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(InterveningAtomic.Count(OP_STOREMEM) == 2);

    const auto StoreTSONeverDeleted = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(StoreTSONeverDeleted.Count(OP_STOREMEMTSO) == 3);

    const auto InterveningF64HostCall = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      Ref X0 = LoadFPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref S = IREmit._F64SIN(X0);
      StoreFPR(IREmit, 0, S);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(InterveningF64HostCall.Count(OP_STOREMEM) == 2);
  }

  SECTION("Read-only page guard (LoadMem -> StoreMem), ToContext, Push, Cross-Block, Narrower overwrite, and 32-bit wrap") {
    const auto LoadThenStore = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref Val = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, Val, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(LoadThenStore.Count(OP_LOADMEM) == 1);
    CHECK(LoadThenStore.Count(OP_STOREMEM) == 1);

    const auto ToContextNeverDeleted = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1, /*ToContext=*/true);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1, /*ToContext=*/true);
    });
    CHECK(ToContextNeverDeleted.Count(OP_STOREMEM) == 2);

    const auto PushDoesNotProveWritable = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref NewSp = IREmit._Push(OpSize::i64Bit, OpSize::i64Bit, Rsp, V1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, NewSp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(PushDoesNotProveWritable.Count(OP_PUSH) == 1);
    CHECK(PushDoesNotProveWritable.Count(OP_STOREMEM) == 1);

    const auto CrossBlockDoesNotProveWritable = RunMultiBlockIRPass([](IREmitter& IREmit, Ref Block0, Ref Block1) {
      IREmit.SetCurrentCodeBlock(Block0);
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._Jump(Block1);

      IREmit.SetCurrentCodeBlock(Block1);
      Ref Rdi1 = LoadGPR(IREmit, 7);
      Ref V1Again = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1Again, Rdi1, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(CrossBlockDoesNotProveWritable.Count(OP_STOREMEM) == 2);

    const auto NarrowerOverwrite = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(NarrowerOverwrite.Count(OP_STOREMEM) == 2);

    const auto Wrap32WiderGuard = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Addr = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x200));
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Wrap32WiderGuard.Count(OP_STOREMEM) == 2);

    const auto Wrap32EqualWidthDse = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Addr = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x200));
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Wrap32EqualWidthDse.Count(OP_STOREMEM) == 1);
  }
}

TEST_CASE("LocalMemoryForwardingDse - End-to-end x86-64 codegen and SIGSEGV fault parity") {
  SECTION("ARM64 store/load count verification on positive and negative x86-64 sequences") {
    DseEnv Env;

    // 1. Overwritten store (same width): mov [rdi+0x20], eax; add eax, 7; mov [rdi+0x20], eax; ret
    const fextl::vector<uint8_t> OverwriteSame {
      0x89, 0x47, 0x20, 0x83, 0xC0, 0x07, 0x89, 0x47, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(OverwriteSame, FEXCore::X86State::REG_RDI, 0).BaseStores == 1);

    // 2. Wider overwrite: mov [rdi+0x20], eax; mov [rdi+0x20], rbx; ret
    const fextl::vector<uint8_t> OverwriteWider {
      0x89, 0x47, 0x20, 0x48, 0x89, 0x5F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(OverwriteWider, FEXCore::X86State::REG_RDI, 1).BaseStores == 1);

    // 3. RMW stack/struct slot: mov [rdi+0x20], eax; mov ebx, [rdi+0x20]; add ebx, 5; mov [rdi+0x20], ebx; ret
    const fextl::vector<uint8_t> RmwSlot {
      0x89, 0x47, 0x20, 0x8B, 0x5F, 0x20, 0x83, 0xC3, 0x05, 0x89, 0x5F, 0x20, 0xC3,
    };
    const auto RmwStats = Env.CompileAndInspect(RmwSlot, FEXCore::X86State::REG_RDI, 2);
    CHECK(RmwStats.BaseLoads == 0);
    CHECK(RmwStats.BaseStores == 1);

    // 4. Redundant same-value re-store: mov [rdi+0x20], rax; mov [rdi+0x20], rax; ret
    const fextl::vector<uint8_t> RedundantStore {
      0x48, 0x89, 0x47, 0x20, 0x48, 0x89, 0x47, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(RedundantStore, FEXCore::X86State::REG_RDI, 3).BaseStores == 1);

    // 5. AVX2 single-half LoadMemPair: vmovups [rdi+0x20], xmm0; vaddps ymm1, ymm1, [rdi+0x20]; ret
    const fextl::vector<uint8_t> AvxSingleHalf {
      0xC5, 0xF8, 0x11, 0x47, 0x20, 0xC5, 0xF4, 0x58, 0x4F, 0x20, 0xC3,
    };
    const auto AvxStats = Env.CompileAndInspect(AvxSingleHalf, FEXCore::X86State::REG_RDI, 4);
    CHECK(AvxStats.BaseLdp == 0);
    CHECK(AvxStats.BaseLoads == 1);

    // 6. Negative: aliasing load [rsi] between stores to [rdi]
    const fextl::vector<uint8_t> AliasGuard {
      0x89, 0x07, 0x8B, 0x0E, 0x89, 0x1F, 0xC3,
    };
    CHECK(Env.CompileAndInspect(AliasGuard, FEXCore::X86State::REG_RDI, 5).BaseStores == 2);

    // 7. Negative: disjoint faulting load [rdi+0x28] between stores to [rdi+0x20]
    const fextl::vector<uint8_t> DisjointLoadGuard {
      0x89, 0x47, 0x20, 0x8B, 0x4F, 0x28, 0x89, 0x5F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(DisjointLoadGuard, FEXCore::X86State::REG_RDI, 6).BaseStores == 2);

    // 8. Negative: idiv ecx between stores to [rdi+0x20]
    const fextl::vector<uint8_t> IdivGuard {
      0x89, 0x47, 0x20, 0xF7, 0xF9, 0x89, 0x5F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(IdivGuard, FEXCore::X86State::REG_RDI, 7).BaseStores == 2);

    // 9. Negative: mfence between stores to [rdi+0x20]
    const fextl::vector<uint8_t> MfenceGuard {
      0x89, 0x47, 0x20, 0x0F, 0xAE, 0xF0, 0x89, 0x5F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(MfenceGuard, FEXCore::X86State::REG_RDI, 8).BaseStores == 2);

    // 10. Negative: read-only guard: mov eax, [rdi]; mov [rdi], eax; ret
    const fextl::vector<uint8_t> RoGuard {
      0x8B, 0x07, 0x89, 0x07, 0xC3,
    };
    CHECK(Env.CompileAndInspect(RoGuard, FEXCore::X86State::REG_RDI, 9).BaseStores == 1);

    // 11. Negative: narrower overwrite: mov [rdi+0x20], rax; mov [rdi+0x20], ebx; ret
    const fextl::vector<uint8_t> NarrowerGuard {
      0x48, 0x89, 0x47, 0x20, 0x89, 0x5F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(NarrowerGuard, FEXCore::X86State::REG_RDI, 10).BaseStores == 2);
  }

  SECTION("Software-TSO mode keeps StoreMemTSO intact (zero stores deleted)") {
    DseEnv EnvTSO(/*DisableOpts=*/false, /*EnableSoftwareTSO=*/true);
    const fextl::vector<uint8_t> OverwriteSame {
      0x89, 0x47, 0x20, 0x83, 0xC0, 0x07, 0x89, 0x47, 0x20, 0xC3,
    };
    CHECK(EnvTSO.CompileAndInspect(OverwriteSame, FEXCore::X86State::REG_RDI, 0).BaseStores == 2);
  }

#ifdef VIXL_SIMULATOR
  SECTION("Read-only page and disjoint-faulting-load SIGSEGV parity matches O0") {
    // mov eax, [rdi]; mov [rdi], eax; ret
    const fextl::vector<uint8_t> LoadThenSameStore {
      0x8B, 0x07, 0x89, 0x07, 0xC3,
    };
    // mov dword [rdi], eax; mov ecx, [rsi]; mov dword [rdi], ebx; ret
    const fextl::vector<uint8_t> StoreFaultLoadStore {
      0x89, 0x07, 0x8B, 0x0E, 0x89, 0x1F, 0xC3,
    };
    // mov dword [rdi], eax; add eax, 1; mov dword [rdi], eax; ret
    const fextl::vector<uint8_t> OverwriteOnRo {
      0x89, 0x07, 0x83, 0xC0, 0x01, 0x89, 0x07, 0xC3,
    };

    const size_t PageSize = 4096;
    auto* RoPage = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    auto* SharedRwPage = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    auto* NonePage = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(RoPage != MAP_FAILED);
    REQUIRE(SharedRwPage != MAP_FAILED);
    REQUIRE(NonePage != MAP_FAILED);

    *reinterpret_cast<uint32_t*>(RoPage) = 0xCAFE'BABEU;
    REQUIRE(::mprotect(RoPage, PageSize, PROT_READ) == 0);

    for (bool DisableOpts : {true, false}) {
      CAPTURE(DisableOpts);
      DseEnv Env(DisableOpts);
      auto* Frame = Env.Thread->CurrentFrame;
      const uint64_t StackPtr = reinterpret_cast<uint64_t>(Env.DataMid());

      // 1. LoadMem -> StoreMem on RO page MUST raise SIGSEGV.
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(RoPage);
      const int St1 = RunInForkedChildExpectSignal(Env, LoadThenSameStore, StackPtr, 0);
      CHECK(WIFSIGNALED(St1));
      CHECK(WTERMSIG(St1) == SIGSEGV);

      // 2. Overwritten store on RO page MUST still raise SIGSEGV.
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(RoPage);
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678U;
      const int St2 = RunInForkedChildExpectSignal(Env, OverwriteOnRo, StackPtr, 1);
      CHECK(WIFSIGNALED(St2));
      CHECK(WTERMSIG(St2) == SIGSEGV);

      // 3. Disjoint faulting load [rsi] between two stores to [rdi] MUST preserve Store1 before SIGSEGV.
      *reinterpret_cast<uint32_t*>(SharedRwPage) = 0xDEAD'BEEFU;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(SharedRwPage);
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(NonePage);
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1122'3344U;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0x5566'7788U;
      const int St3 = RunInForkedChildExpectSignal(Env, StoreFaultLoadStore, StackPtr, 2);
      CHECK(WIFSIGNALED(St3));
      CHECK(WTERMSIG(St3) == SIGSEGV);
      CHECK(*reinterpret_cast<uint32_t*>(SharedRwPage) == 0x1122'3344U);
    }

    ::munmap(RoPage, PageSize);
    ::munmap(SharedRwPage, PageSize);
    ::munmap(NonePage, PageSize);
  }
#endif
}

#ifdef VIXL_SIMULATOR
TEST_CASE("LocalMemoryForwardingDse - Randomized differential VIXL execution O0 vs Opt (200 cases)") {
  constexpr size_t NumCases = 200;
  XorShift64 GenRng {0x51A7'C0DE'7400'2026ULL};

  fextl::vector<fextl::vector<uint8_t>> Programs;
  fextl::vector<GuestSnapshot> InitStates;
  fextl::vector<bool> AliasPtr;
  Programs.reserve(NumCases);
  InitStates.reserve(NumCases);
  AliasPtr.reserve(NumCases);

  for (size_t i = 0; i < NumCases; ++i) {
    Programs.push_back(BuildRandomDseProgram(GenRng));
    GuestSnapshot Init {};
    for (size_t r = 0; r < 16; ++r) {
      Init.GPRs[r] = GenRng.Next();
    }
    Init.GPRs[FEXCore::X86State::REG_R8] = GenRng.Range(4); // Bounded index for [rdi + r8*4 + 0x60]
    for (size_t x = 0; x < 16; ++x) {
      Init.XMMs[x][0] = GenRng.Next();
      Init.XMMs[x][1] = GenRng.Next();
      Init.YMMHigh[x][0] = GenRng.Next();
      Init.YMMHigh[x][1] = GenRng.Next();
    }
    for (size_t b = 0; b < Init.Mem.size(); ++b) {
      Init.Mem[b] = static_cast<uint8_t>(GenRng.Next());
    }
    InitStates.push_back(Init);
    AliasPtr.push_back((i % 2) == 0);
  }

  auto RunBatch = [&](bool DisableOpts) {
    DseEnv Env(DisableOpts);
    fextl::vector<GuestSnapshot> Results;
    Results.reserve(NumCases);

    for (size_t i = 0; i < NumCases; ++i) {
      auto* Frame = Env.Thread->CurrentFrame;
      uint8_t* Buf = Env.DataMid();
      std::memset(Buf, 0, 512);
      std::memcpy(Buf, InitStates[i].Mem.data(), InitStates[i].Mem.size());

      const uint64_t BaseAddr = reinterpret_cast<uint64_t>(Buf);
      const uint64_t AltAddr = AliasPtr[i] ? BaseAddr : (BaseAddr + 0x80);
      const uint64_t StackPtr = BaseAddr + 0x200;

      for (size_t r = 0; r < 16; ++r) {
        Frame->State.gregs[r] = InitStates[i].GPRs[r];
      }
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = BaseAddr;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = AltAddr;
      for (size_t x = 0; x < 16; ++x) {
        Frame->State.xmm.avx.data[x][0] = InitStates[i].XMMs[x][0];
        Frame->State.xmm.avx.data[x][1] = InitStates[i].XMMs[x][1];
        Frame->State.xmm.avx.data[x][2] = InitStates[i].YMMHigh[x][0];
        Frame->State.xmm.avx.data[x][3] = InitStates[i].YMMHigh[x][1];
      }

      Env.RunGuestAtSlot(Programs[i], StackPtr, i);

      GuestSnapshot Out {};
      for (size_t r = 0; r < 16; ++r) {
        if (r == FEXCore::X86State::REG_RSP || r == FEXCore::X86State::REG_RDI || r == FEXCore::X86State::REG_RSI) {
          Out.GPRs[r] = Frame->State.gregs[r] - BaseAddr;
        } else {
          Out.GPRs[r] = Frame->State.gregs[r];
        }
      }
      for (size_t x = 0; x < 16; ++x) {
        Out.XMMs[x][0] = Frame->State.xmm.avx.data[x][0];
        Out.XMMs[x][1] = Frame->State.xmm.avx.data[x][1];
        Out.YMMHigh[x][0] = Frame->State.xmm.avx.data[x][2];
        Out.YMMHigh[x][1] = Frame->State.xmm.avx.data[x][3];
      }
      std::memcpy(Out.Mem.data(), Buf, Out.Mem.size());
      Results.push_back(Out);
    }
    return Results;
  };

  const auto RefResults = RunBatch(/*DisableOpts=*/true);
  const auto OptResults = RunBatch(/*DisableOpts=*/false);

  for (size_t i = 0; i < NumCases; ++i) {
    CAPTURE(i);
    CHECK(OptResults[i].GPRs == RefResults[i].GPRs);
    CHECK(OptResults[i].XMMs == RefResults[i].XMMs);
    CHECK(OptResults[i].YMMHigh == RefResults[i].YMMHigh);
    CHECK(OptResults[i].Mem == RefResults[i].Mem);
  }
}
#endif
