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

// Matches ARM64 register-to-register `mov Xd, Xm` / `mov Wd, Wm` (`orr Rd, Rzr, Rm`, Rm != 31).
bool IsArm64GprRegMove(uint32_t W) {
  return (W & 0x7FE0FFE0U) == 0x2A0003E0U && ((W >> 16) & 0x1FU) != 31U;
}

struct CompileStats {
  size_t TotalInsns {0};
  size_t GuestLoads {0};
  size_t BaseLoads {0};
  size_t BaseLdp {0};
  size_t GuestStores {0};
  size_t BaseStores {0};
  size_t GprRegMoves {0};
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
      if (IsArm64GprRegMove(W)) {
        ++Stats.GprRegMoves;
      }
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
  SECTION("Stack [rsp+off] same-width 2-store deletes dead first store (store-only block)") {
    const auto Stack32 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4); // RSP
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = IREmit._Add(OpSize::i32Bit, V1, IREmit._InlineConstant(5));
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(Stack32.Count(OP_STOREMEM) == 1);
    CHECK(Stack32.SpillSlots == 0);

    const auto Stack64 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 4); // RSP
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 3);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(Stack64.Count(OP_STOREMEM) == 1);
    CHECK(Stack64.SpillSlots == 0);
  }

  SECTION("Non-stack 3+ store chains and proven-writable wider overwrites eliminate middle stores") {
    // Non-stack 3-store chain: S1(8B) -> S2(8B) -> S3(8B) at [rdi]: S2 is eliminated, S1 and S3 remain.
    const auto NonStackChain3 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 1);
        Ref V3 = LoadGPR(IREmit, 2);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(NonStackChain3.Count(OP_STOREMEM) == 2);
    CHECK(NonStackChain3.SpillSlots == 0);

    // Non-stack 4-store chain: S1(8B) -> S2(8B) -> S3(8B) -> S4(8B): S2 and S3 are eliminated while S1 and S4 remain.
    const auto NonStackChain4 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 1);
        Ref V3 = LoadGPR(IREmit, 2);
        Ref V4 = LoadGPR(IREmit, 3);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V4, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(NonStackChain4.Count(OP_STOREMEM) == 2);
    CHECK(NonStackChain4.SpillSlots == 0);

    // Non-stack 8B proof -> 4B -> 8B: S1(8B) proves all 8 bytes writable, so S3(8B) eliminates S2(4B).
    const auto Proven8To4To8 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 1);
        Ref V3 = LoadGPR(IREmit, 3);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(Proven8To4To8.Count(OP_STOREMEM) == 2);
    CHECK(Proven8To4To8.SpillSlots == 0);

    // Cross-class 16B proof -> 4B -> 16B: S1(16B) proves all 16 bytes writable, so S3(16B) eliminates S2(4B).
    const auto ProvenFpr16ToGpr4ToFpr16 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref Vec1 = LoadFPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 0);
        Ref Vec3 = LoadFPR(IREmit, 1);
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec3, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(ProvenFpr16ToGpr4ToFpr16.Count(OP_STOREMEM) == 2);
    CHECK(ProvenFpr16ToGpr4ToFpr16.SpillSlots == 0);

    // StoreMemPair proves 8B writable at +0x20, enabling subsequent S1(8B) -> S2(8B) DSE at +0x20.
    const auto StorePairProvesOverwrite = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 1);
        Ref V3 = LoadGPR(IREmit, 2);
        Ref V4 = LoadGPR(IREmit, 3);
        IREmit._StoreMemPair(RegClass::GPR, OpSize::i64Bit, V1, V2, Base, 0x20);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V4, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      false, false, true);
    CHECK(StorePairProvesOverwrite.Count(OP_STOREMEMPAIR) == 1);
    CHECK(StorePairProvesOverwrite.Count(OP_STOREMEM) == 1);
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

    const auto DynIndexedChain3 = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base0 = LoadGPR(IREmit, 7);
        Ref Idx0 = LoadGPR(IREmit, 6);
        Ref V1 = LoadGPR(IREmit, 0);
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base0, Idx0, OpSize::i8Bit, MemOffsetType::SXTX, 4);
        Ref Base1 = LoadGPR(IREmit, 7);
        Ref Idx1 = LoadGPR(IREmit, 6);
        Ref V2 = IREmit._Add(OpSize::i32Bit, V1, IREmit._InlineConstant(9));
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Base1, Idx1, OpSize::i8Bit, MemOffsetType::SXTX, 4);
        Ref Base2 = LoadGPR(IREmit, 7);
        Ref Idx2 = LoadGPR(IREmit, 6);
        Ref V3 = IREmit._Add(OpSize::i32Bit, V2, IREmit._InlineConstant(3));
        IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V3, Base2, Idx2, OpSize::i8Bit, MemOffsetType::SXTX, 4);
      },
      false, false, true);
    CHECK(DynIndexedChain3.Count(OP_STOREMEM) == 2);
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

    const auto ChainedRedundantThenOverwriteStack = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 4); // RSP
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    // On stack [rsp+0x20]: both the redundant narrow re-store AND the overwritten initial store are deleted.
    CHECK(ChainedRedundantThenOverwriteStack.Count(OP_STOREMEM) == 1);

    const auto ChainedRedundantThenOverwriteNonStack = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7); // RDI
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    // On non-stack [rdi+0x20]: redundant narrow re-store is deleted, initial S1 is preserved for fault ordering.
    CHECK(ChainedRedundantThenOverwriteNonStack.Count(OP_STOREMEM) == 2);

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
      Ref Base = LoadGPR(IREmit, 4); // RSP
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

    const auto Wrap32EqualWidthTwoStores = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Addr = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x200));
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Wrap32EqualWidthTwoStores.Count(OP_STOREMEM) == 2);

    const auto Wrap32EqualWidthChain3 = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Addr = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x200));
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 1);
      Ref V3 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V3, Addr, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Wrap32EqualWidthChain3.Count(OP_STOREMEM) == 2);
  }

  SECTION("SEH / fault-ordering guards: non-stack 2-store, widening without proof, and stack widening/indexed guards") {
    // Repro 1: non-stack 4B store + 8B store to [rdi]: 4B store MUST be preserved so pre-boundary bytes survive if 8B faults.
    const auto Repro1NonStack4Then8 = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref Rsi = LoadGPR(IREmit, 6);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, IREmit._Constant(0x1111'1111U), Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 3, IREmit._Constant(2));
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Rsi, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Repro1NonStack4Then8.Count(OP_STOREMEM) == 2);

    // Cross-class variant of Repro 1: non-stack 4B GPR + 16B FPR without prior 16B proof.
    const auto NonStack4ThenFpr16 = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref Vec = LoadFPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(NonStack4ThenFpr16.Count(OP_STOREMEM) == 2);

    // Repro 2: non-stack 8B store + reg write + 8B store to [rdi]: 1st store MUST be preserved for exact fault RIP & reg state.
    const auto Repro2NonStack8Then8 = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref Rsi = LoadGPR(IREmit, 6);
      StoreGPR(IREmit, 3, IREmit._Constant(1));
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Rsi, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 3, IREmit._Constant(2));
      Ref RsiPlus5 = IREmit._Add(OpSize::i64Bit, Rsi, IREmit._InlineConstant(5));
      StoreGPR(IREmit, 6, RsiPlus5);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, RsiPlus5, Rdi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Repro2NonStack8Then8.Count(OP_STOREMEM) == 2);

    // Non-stack narrow-then-wider after 4B proof: S1(4B) -> S2(4B) -> S3(8B) at [rdi]:
    // S1 proves only 4B, so S3(8B) MUST NOT eliminate S2(4B) (all 3 stores preserved).
    const auto NonStack4Then4Then8 = RunIRPass([](IREmitter& IREmit) {
      Ref Rdi = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 1);
      Ref V3 = LoadGPR(IREmit, 2);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3, Rdi, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(NonStack4Then4Then8.Count(OP_STOREMEM) == 3);

    // Stack [rsp+off] narrow-then-wider without prior 8B proof: S1(4B) -> S2(8B): S1 MUST be preserved.
    const auto Stack4Then8 = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rsp, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rsp, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Stack4Then8.Count(OP_STOREMEM) == 2);

    // Stack [rsp+off] S1(8B) -> S2(8B) -> S3(16B): S2 eliminates S1 and keeps ProvenWritableBytes=0,
    // so S3(16B) MUST NOT eliminate S2 (2 stores remain: S2 and S3).
    const auto Stack8Then8Then16 = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      Ref Vec = LoadFPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Rsp, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, Rsp, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec, Rsp, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    });
    CHECK(Stack8Then8Then16.Count(OP_STOREMEM) == 2);

    // Dynamic-indexed RSP address ([rsp + rsi*4]) is NOT treated as a fixed stack slot: 2 stores keep both.
    const auto DynIndexedRsp2 = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref Idx = LoadGPR(IREmit, 6);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 3);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V1, Rsp, Idx, OpSize::i8Bit, MemOffsetType::SXTX, 4);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, V2, Rsp, Idx, OpSize::i8Bit, MemOffsetType::SXTX, 4);
    });
    CHECK(DynIndexedRsp2.Count(OP_STOREMEM) == 2);
  }
}

TEST_CASE("LocalMemoryForwardingDse - Intra-block dead SRA GPR copy forwarding and coalescing") {
  SECTION("Direct IR: LMF-created dead SRA copy before multi-op LEA is eliminated") {
    const auto Res = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Rsp = LoadGPR(IREmit, 4);
        Ref R9 = LoadGPR(IREmit, 9);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 10, Reload);
        // Multi-op LEA: lea r10, [r10 + rdx + 0x11]
        Ref R10 = LoadGPR(IREmit, 10);
        Ref Rdx = LoadGPR(IREmit, 2);
        Ref T1 = IREmit._Add(OpSize::i64Bit, R10, IREmit._InlineConstant(0x11));
        Ref T2 = IREmit._Add(OpSize::i64Bit, T1, Rdx);
        StoreGPR(IREmit, 10, T2);
        Ref R10Out = LoadGPR(IREmit, 10);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R10Out, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_STOREREGISTER) == 1);
    CHECK(Res.SpillSlots == 0);
  }

  SECTION("Direct IR: overlapping LoadRegister(SrcReg) across dead copy window is coalesced") {
    const auto Res = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Rsp = LoadGPR(IREmit, 4);
        Ref R8 = LoadGPR(IREmit, 8);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R8, Rsp, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 9, Reload);
        // lea r9, [r9 + r8*2 + 0x1f] -> R9 read rewritten to R8 overlaps R8 read!
        Ref R9Read = LoadGPR(IREmit, 9);
        Ref R8Read = LoadGPR(IREmit, 8);
        Ref T1 = IREmit._Add(OpSize::i64Bit, R9Read, IREmit._InlineConstant(0x1f));
        Ref T2 = IREmit._AddShift(OpSize::i64Bit, T1, R8Read, ShiftType::LSL, 1);
        StoreGPR(IREmit, 9, T2);
        Ref R9Out = LoadGPR(IREmit, 9);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9Out, Rsp, IREmit._InlineConstant(0x18), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(Res.Count(OP_LOADMEM) == 0);
    CHECK(Res.Count(OP_STOREMEM) == 1);
    CHECK(Res.Count(OP_STOREREGISTER) == 1);
    // Initial Rsp + R8 (dead after DSE), coalesced R8, and R9Out -> only 3 live LoadRegisters (no duplicate R8).
    CHECK(Res.Count(OP_LOADREGISTER) == 3);
    CHECK(Res.SpillSlots == 0);
  }

  SECTION("Direct IR negative guards: faulting load, SrcReg clobber, use-after-overwrite, tied Bfi, fence") {
    const auto InterveningFaultLoad = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref Rsi = LoadGPR(IREmit, 6);
      Ref R9 = LoadGPR(IREmit, 9);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      Ref Fault = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsi, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 0, Fault);
      Ref R10 = LoadGPR(IREmit, 10);
      Ref T1 = IREmit._Add(OpSize::i64Bit, R10, IREmit._InlineConstant(0x11));
      StoreGPR(IREmit, 10, T1);
    });
    // StoreRegister(R10, R9), StoreRegister(R0, Fault), StoreRegister(R10, T1) all preserved.
    CHECK(InterveningFaultLoad.Count(OP_STOREREGISTER) == 3);

    const auto SrcRegClobbered = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref R9 = LoadGPR(IREmit, 9);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      Ref R9Plus1 = IREmit._Add(OpSize::i64Bit, LoadGPR(IREmit, 9), IREmit._InlineConstant(1));
      StoreGPR(IREmit, 9, R9Plus1);
      Ref R10 = LoadGPR(IREmit, 10);
      Ref T1 = IREmit._Add(OpSize::i64Bit, R10, IREmit._InlineConstant(0x11));
      StoreGPR(IREmit, 10, T1);
    });
    CHECK(SrcRegClobbered.Count(OP_STOREREGISTER) == 3);

    const auto ReadUsedAfterOverwrite = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref R9 = LoadGPR(IREmit, 9);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      Ref R10 = LoadGPR(IREmit, 10);
      StoreGPR(IREmit, 10, IREmit._Constant(0x42));
      Ref After = IREmit._Add(OpSize::i64Bit, R10, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 0, After);
    });
    CHECK(ReadUsedAfterOverwrite.Count(OP_STOREREGISTER) == 3);

    const auto TiedBfiGuard = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref R9 = LoadGPR(IREmit, 9);
      Ref Rax = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      Ref R10 = LoadGPR(IREmit, 10);
      Ref Inserted = IREmit._Bfi(OpSize::i64Bit, 8, 0, R10, Rax);
      StoreGPR(IREmit, 10, Inserted);
    });
    CHECK(TiedBfiGuard.Count(OP_STOREREGISTER) == 2);

    const auto InterveningFenceGuard = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref R9 = LoadGPR(IREmit, 9);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      IREmit._Fence(FenceType::LoadStore);
      Ref R10 = LoadGPR(IREmit, 10);
      Ref T1 = IREmit._Add(OpSize::i64Bit, R10, IREmit._InlineConstant(0x11));
      StoreGPR(IREmit, 10, T1);
    });
    CHECK(InterveningFenceGuard.Count(OP_STOREREGISTER) == 2);

    // Narrow 32-bit overwrite must NOT delete a 64-bit pending SRA copy.
    const auto NarrowOverwriteGuard = RunIRPass([](IREmitter& IREmit) {
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref R9 = LoadGPR(IREmit, 9);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      Ref R10 = LoadGPR(IREmit, 10);
      Ref T1 = IREmit._Add(OpSize::i32Bit, R10, IREmit._InlineConstant(0x11));
      StoreGPR(IREmit, 10, T1, OpSize::i32Bit);
    });
    CHECK(NarrowOverwriteGuard.Count(OP_STOREREGISTER) == 2);

    // Cross-block overwrite must NOT delete a pending SRA copy from an earlier block.
    const auto CrossBlockCopyGuard = RunMultiBlockIRPass([](IREmitter& IREmit, Ref Block0, Ref Block1) {
      IREmit.SetCurrentCodeBlock(Block0);
      Ref Rsp = LoadGPR(IREmit, 4);
      Ref R9 = LoadGPR(IREmit, 9);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, R9, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Reload = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Rsp, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 10, Reload);
      IREmit._Jump(Block1);

      IREmit.SetCurrentCodeBlock(Block1);
      Ref R10 = LoadGPR(IREmit, 10);
      Ref After = IREmit._Add(OpSize::i64Bit, R10, IREmit._InlineConstant(1));
      StoreGPR(IREmit, 10, After);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    });
    CHECK(CrossBlockCopyGuard.Count(OP_STOREREGISTER) == 2);
  }

  SECTION("End-to-end x86-64 codegen eliminates dead SRA copies and coalesces overlapping reads") {
    DseEnv Env;

    // 1. Stack RMW: mov [rsp+0x20], r9; mov r10, [rsp+0x20]; lea r10, [r10+rdx+0x11]; mov [rsp+0x20], r10; ret
    // Note: `ret` itself emits 1 RSP return-address pop load (O0 has 2 RSP loads: reload + ret).
    const fextl::vector<uint8_t> LeaRmw1Stack {
      0x4C, 0x89, 0x4C, 0x24, 0x20, 0x4C, 0x8B, 0x54, 0x24, 0x20, 0x4D, 0x8D, 0x54, 0x12, 0x11, 0x4C, 0x89, 0x54, 0x24, 0x20, 0xC3,
    };
    const auto S1Stack = Env.CompileAndInspect(LeaRmw1Stack, FEXCore::X86State::REG_RSP, 0);
    CHECK(S1Stack.BaseLoads == 1);
    CHECK(S1Stack.BaseStores == 1);
    CHECK(S1Stack.GprRegMoves == 0);

    // 1b. Non-stack RMW: mov [rdi+0x20], r9; mov r10, [rdi+0x20]; lea r10, [r10+rdx+0x11]; mov [rdi+0x20], r10; ret
    // Reload and dead SRA copy are eliminated; both non-stack stores remain to preserve SEH fault order.
    const fextl::vector<uint8_t> LeaRmw1 {
      0x4C, 0x89, 0x4F, 0x20, 0x4C, 0x8B, 0x57, 0x20, 0x4D, 0x8D, 0x54, 0x12, 0x11, 0x4C, 0x89, 0x57, 0x20, 0xC3,
    };
    const auto S1 = Env.CompileAndInspect(LeaRmw1, FEXCore::X86State::REG_RDI, 4);
    CHECK(S1.BaseLoads == 0);
    CHECK(S1.BaseStores == 2);
    CHECK(S1.GprRegMoves == 0);

    // 2. Stack overlap RMW: mov [rsp+0x20], r8; mov r9, [rsp+0x20]; lea r9, [r9+r8*2+0x1f]; mov [rsp+0x20], r9; ret
    const fextl::vector<uint8_t> LeaRmwOverlapStack {
      0x4C, 0x89, 0x44, 0x24, 0x20, 0x4C, 0x8B, 0x4C, 0x24, 0x20, 0x4F, 0x8D, 0x4C, 0x41, 0x1F, 0x4C, 0x89, 0x4C, 0x24, 0x20, 0xC3,
    };
    const auto S2Stack = Env.CompileAndInspect(LeaRmwOverlapStack, FEXCore::X86State::REG_RSP, 1);
    CHECK(S2Stack.BaseLoads == 1);
    CHECK(S2Stack.BaseStores == 1);
    CHECK(S2Stack.GprRegMoves == 0);

    // 2b. Non-stack overlap RMW: mov [rdi+0x20], r8; mov r9, [rdi+0x20]; lea r9, [r9+r8*2+0x1f]; mov [rdi+0x20], r9; ret
    const fextl::vector<uint8_t> LeaRmwOverlap {
      0x4C, 0x89, 0x47, 0x20, 0x4C, 0x8B, 0x4F, 0x20, 0x4F, 0x8D, 0x4C, 0x41, 0x1F, 0x4C, 0x89, 0x4F, 0x20, 0xC3,
    };
    const auto S2 = Env.CompileAndInspect(LeaRmwOverlap, FEXCore::X86State::REG_RDI, 5);
    CHECK(S2.BaseLoads == 0);
    CHECK(S2.BaseStores == 2);
    CHECK(S2.GprRegMoves == 0);

    // 3. Negative fault guard: mov [rdi+0x20], r9; mov r10, [rdi+0x20]; mov eax, [rsi]; lea r10, [r10+rdx+0x11]; mov [rdi+0x20], r10; ret
    const fextl::vector<uint8_t> FaultBetweenCopyAndOverwrite {
      0x4C, 0x89, 0x4F, 0x20, 0x4C, 0x8B, 0x57, 0x20, 0x8B, 0x06, 0x4D, 0x8D, 0x54, 0x12, 0x11, 0x4C, 0x89, 0x57, 0x20, 0xC3,
    };
    const auto S3 = Env.CompileAndInspect(FaultBetweenCopyAndOverwrite, FEXCore::X86State::REG_RDI, 2);
    CHECK(S3.BaseStores == 2);
    CHECK(S3.GprRegMoves >= 1);

    // 4. Full 4-slot stack RMW chain (exact KernelStackRmwDse body with sub/jnz loop):
    // Verify 0 loads, 4 stores, and 0 register-to-register mov instructions inside the loop body.
    // clang-format off
    const fextl::vector<uint8_t> StackRmwFull {
      // sub rsp, 0x40
      0x48, 0x83, 0xEC, 0x40,
      // loop:
      0x48, 0x89, 0x04, 0x24,                   // mov [rsp], rax
      0x4C, 0x8B, 0x04, 0x24,                   // mov r8, [rsp]
      0x49, 0x01, 0xD0,                         // add r8, rdx
      0x4C, 0x89, 0x04, 0x24,                   // mov [rsp], r8
      0x4C, 0x8B, 0x0C, 0x24,                   // mov r9, [rsp]
      0x49, 0x81, 0xF1, 0xAA, 0x55, 0xAA, 0x55, // xor r9, 0x55aa55aa
      0x4C, 0x89, 0x0C, 0x24,                   // mov [rsp], r9
      0x4C, 0x8B, 0x14, 0x24,                   // mov r10, [rsp]
      0x4D, 0x8D, 0x54, 0x12, 0x11,             // lea r10, [r10 + rdx + 0x11]
      0x4C, 0x89, 0x14, 0x24,                   // mov [rsp], r10
      0x4C, 0x89, 0x54, 0x24, 0x08,             // mov [rsp+8], r10
      0x4C, 0x8B, 0x44, 0x24, 0x08,             // mov r8, [rsp+8]
      0x49, 0xC1, 0xC8, 0x07,                   // ror r8, 7
      0x4C, 0x89, 0x44, 0x24, 0x08,             // mov [rsp+8], r8
      0x4C, 0x8B, 0x4C, 0x24, 0x08,             // mov r9, [rsp+8]
      0x49, 0x01, 0xC1,                         // add r9, rax
      0x4C, 0x89, 0x4C, 0x24, 0x08,             // mov [rsp+8], r9
      0x4C, 0x8B, 0x54, 0x24, 0x08,             // mov r10, [rsp+8]
      0x4D, 0x31, 0xC2,                         // xor r10, r8
      0x4C, 0x89, 0x54, 0x24, 0x08,             // mov [rsp+8], r10
      0x4C, 0x89, 0x54, 0x24, 0x10,             // mov [rsp+0x10], r10
      0x4C, 0x8B, 0x44, 0x24, 0x10,             // mov r8, [rsp+0x10]
      0x49, 0x81, 0xC0, 0x45, 0x23, 0x01, 0x00, // add r8, 0x12345
      0x4C, 0x89, 0x44, 0x24, 0x10,             // mov [rsp+0x10], r8
      0x4C, 0x8B, 0x4C, 0x24, 0x10,             // mov r9, [rsp+0x10]
      0x49, 0xC1, 0xC1, 0x0D,                   // rol r9, 13
      0x4C, 0x89, 0x4C, 0x24, 0x10,             // mov [rsp+0x10], r9
      0x4C, 0x8B, 0x54, 0x24, 0x10,             // mov r10, [rsp+0x10]
      0x49, 0x29, 0xD2,                         // sub r10, rdx
      0x4C, 0x89, 0x54, 0x24, 0x10,             // mov [rsp+0x10], r10
      0x4C, 0x89, 0x54, 0x24, 0x18,             // mov [rsp+0x18], r10
      0x4C, 0x8B, 0x44, 0x24, 0x18,             // mov r8, [rsp+0x18]
      0x49, 0x31, 0xD0,                         // xor r8, rdx
      0x4C, 0x89, 0x44, 0x24, 0x18,             // mov [rsp+0x18], r8
      0x4C, 0x8B, 0x4C, 0x24, 0x18,             // mov r9, [rsp+0x18]
      0x4F, 0x8D, 0x4C, 0x41, 0x1F,             // lea r9, [r9 + r8*2 + 0x1f]
      0x4C, 0x89, 0x4C, 0x24, 0x18,             // mov [rsp+0x18], r9
      0x48, 0x8B, 0x44, 0x24, 0x18,             // mov rax, [rsp+0x18]
      0x48, 0x83, 0xC0, 0x01,                   // add rax, 1
      0x48, 0x89, 0x44, 0x24, 0x18,             // mov [rsp+0x18], rax
      0x48, 0xFF, 0xC9,                         // dec rcx
      0x0F, 0x85, 0x3F, 0xFF, 0xFF, 0xFF,       // jnz loop
      // epilogue: xor rax with all 4 stack slots; add rsp, 0x40; ret
      0x4C, 0x8B, 0x04, 0x24,                   // mov r8, [rsp]
      0x4C, 0x33, 0x44, 0x24, 0x08,             // xor r8, [rsp+8]
      0x4C, 0x33, 0x44, 0x24, 0x10,             // xor r8, [rsp+0x10]
      0x4C, 0x33, 0x44, 0x24, 0x18,             // xor r8, [rsp+0x18]
      0x4C, 0x31, 0xC0,                         // xor rax, r8
      0x48, 0x83, 0xC4, 0x40,                   // add rsp, 0x40
      0xC3,                                     // ret
    };
    // clang-format on
    const auto FullStats = Env.CompileAndInspect(StackRmwFull, FEXCore::X86State::REG_RSP, 3);
    // At most 4 stores in loop (3 after RA StoreMemPair coalescing), 0 loads in loop
    // (only the 4 epilogue stack-slot loads + 1 ret pop = 5 total loads, 3-4 insns with RA LoadMemPair).
    CHECK(FullStats.BaseStores <= 4);
    CHECK(FullStats.BaseLoads <= 4);
    CHECK(FullStats.BaseLoads + FullStats.BaseLdp == 5);

    // Inspect the compiled instructions up to the loop backedge (`b.ne` with negative imm19):
    // zero GPR reg-to-reg moves allowed anywhere in prologue or loop body.
    uint8_t* Dst = Env.CodeMem + 3 * 256;
    const uint64_t RIP = Env.CodeSlotRIP(3);
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 256, false, false);
    auto Res = Env.Impl()->CompileCode(Env.Thread, RIP, 256);
    size_t LoopEndIdx = 0;
    const auto Insns = InstructionsUntilExit(Res.CompiledCode, RIP);
    for (size_t i = 0; i < Insns.size(); ++i) {
      const uint32_t W = Insns[i];
      // B.NE backward branch: top bits 01010100, cond=0001 (NE), sign bit imm19[18] == 1 (bit 23).
      if ((W & 0xFF80001FU) == 0x54800001U) {
        LoopEndIdx = i;
        break;
      }
    }
    REQUIRE(LoopEndIdx > 0);
    size_t PreAndLoopMoves = 0;
    for (size_t i = 0; i <= LoopEndIdx; ++i) {
      if (IsArm64GprRegMove(Insns[i])) {
        ++PreAndLoopMoves;
      }
    }
    CHECK(PreAndLoopMoves == 0);
    (void)Dst;

#ifdef VIXL_SIMULATOR
    // Differential VIXL execution parity (O0 vs Opt) on StackRmwFull + edge-case sequences.
    const fextl::vector<uint8_t> SrcClobberProg {
      // mov [rdi+0x20], r9; mov r10, [rdi+0x20]; add r9, 1; lea r10, [r10+rdx+0x11]; mov [rdi+0x20], r10; ret
      0x4C, 0x89, 0x4F, 0x20, 0x4C, 0x8B, 0x57, 0x20, 0x49, 0x83, 0xC1, 0x01, 0x4D, 0x8D, 0x54, 0x12, 0x11, 0x4C, 0x89, 0x57, 0x20, 0xC3,
    };
    const fextl::vector<uint8_t> ChainedCopyProg {
      // mov [rdi+0x20], r8; mov r9, [rdi+0x20]; mov r10, r9; lea r10, [r10+rdx+5]; lea r9, [r9+r8*2+3]; mov [rdi+0x20], r9; mov [rdi+0x28], r10; ret
      0x4C, 0x89, 0x47, 0x20, 0x4C, 0x8B, 0x4F, 0x20, 0x4D, 0x89, 0xCA, 0x4D, 0x8D, 0x54, 0x12,
      0x05, 0x4F, 0x8D, 0x4C, 0x41, 0x03, 0x4C, 0x89, 0x4F, 0x20, 0x4C, 0x89, 0x57, 0x28, 0xC3,
    };
    const fextl::vector<uint8_t> TiedBfiProg {
      // mov [rdi+0x20], r9; mov r10, [rdi+0x20]; mov r10b, al; mov [rdi+0x20], r10; ret
      0x4C, 0x89, 0x4F, 0x20, 0x4C, 0x8B, 0x57, 0x20, 0x41, 0x88, 0xC2, 0x4C, 0x89, 0x57, 0x20, 0xC3,
    };
    const fextl::vector<uint8_t> ZeroExt32Prog {
      // mov [rdi+0x20], r9d; mov r10d, [rdi+0x20]; lea r10, [r10+rdx+0x11]; mov [rdi+0x20], r10; ret
      0x44, 0x89, 0x4F, 0x20, 0x44, 0x8B, 0x57, 0x20, 0x4D, 0x8D, 0x54, 0x12, 0x11, 0x4C, 0x89, 0x57, 0x20, 0xC3,
    };
    const fextl::vector<uint8_t> ChainedSrcFirstProg {
      // mov [rdi+0x20], r8; mov r9, [rdi+0x20]; mov r10, r9; lea r9, [r9+r8*2+3]; lea r10, [r10+rdx+5]; mov [rdi+0x20], r9; mov [rdi+0x28], r10; ret
      0x4C, 0x89, 0x47, 0x20, 0x4C, 0x8B, 0x4F, 0x20, 0x4D, 0x89, 0xCA, 0x4F, 0x8D, 0x4C, 0x41,
      0x03, 0x4D, 0x8D, 0x54, 0x12, 0x05, 0x4C, 0x89, 0x4F, 0x20, 0x4C, 0x89, 0x57, 0x28, 0xC3,
    };

    const std::array<fextl::vector<uint8_t>, 8> Cases = {
      LeaRmw1, LeaRmwOverlap, StackRmwFull, SrcClobberProg, ChainedCopyProg, TiedBfiProg, ZeroExt32Prog, ChainedSrcFirstProg,
    };

    auto RunCases = [&](bool DisableOpts) {
      DseEnv RunEnv(DisableOpts);
      fextl::vector<GuestSnapshot> Outs;
      for (size_t c = 0; c < Cases.size(); ++c) {
        auto* Frame = RunEnv.Thread->CurrentFrame;
        uint8_t* Buf = RunEnv.DataMid();
        std::memset(Buf, 0x5A, 512);
        const uint64_t BaseAddr = reinterpret_cast<uint64_t>(Buf);
        const uint64_t StackPtr = BaseAddr + 0x180;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DEF0ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RCX] = 8;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x9E37'79B9'7F4A'7C15ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0xCAFE'BABE'DEAD'BEEFULL;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = BaseAddr;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = BaseAddr + 0x40;
        Frame->State.gregs[FEXCore::X86State::REG_R8] = 0x1111'2222'3333'4444ULL;
        Frame->State.gregs[FEXCore::X86State::REG_R9] = 0x5555'6666'7777'8888ULL;
        Frame->State.gregs[FEXCore::X86State::REG_R10] = 0x9999'AAAA'BBBB'CCCCULL;
        RunEnv.RunGuestAtSlot(Cases[c], StackPtr, c);

        GuestSnapshot Out {};
        for (size_t r = 0; r < 16; ++r) {
          if (r == FEXCore::X86State::REG_RSP || r == FEXCore::X86State::REG_RDI || r == FEXCore::X86State::REG_RSI) {
            Out.GPRs[r] = Frame->State.gregs[r] - BaseAddr;
          } else {
            Out.GPRs[r] = Frame->State.gregs[r];
          }
        }
        std::memcpy(Out.Mem.data(), Buf, Out.Mem.size());
        Outs.push_back(Out);
      }
      return Outs;
    };

    const auto RefOuts = RunCases(/*DisableOpts=*/true);
    const auto OptOuts = RunCases(/*DisableOpts=*/false);
    for (size_t c = 0; c < Cases.size(); ++c) {
      CAPTURE(c);
      CHECK(OptOuts[c].GPRs == RefOuts[c].GPRs);
      CHECK(OptOuts[c].Mem == RefOuts[c].Mem);
    }

    // SIGSEGV parity when faulting load sits between dead SRA copy and overwrite.
    auto* NonePage = static_cast<uint8_t*>(::mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(NonePage != MAP_FAILED);
    for (bool DisableOpts : {true, false}) {
      CAPTURE(DisableOpts);
      DseEnv FaultEnv(DisableOpts);
      auto* Frame = FaultEnv.Thread->CurrentFrame;
      const uint64_t BaseAddr = reinterpret_cast<uint64_t>(FaultEnv.DataMid());
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = BaseAddr;
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(NonePage);
      Frame->State.gregs[FEXCore::X86State::REG_R9] = 0xDEAD'BEEF'CAFE'BABEULL;
      const int St = RunInForkedChildExpectSignal(FaultEnv, FaultBetweenCopyAndOverwrite, BaseAddr + 0x180, 0);
      CHECK(WIFSIGNALED(St));
      CHECK(WTERMSIG(St) == SIGSEGV);
    }
    ::munmap(NonePage, 4096);
#endif
  }
}

TEST_CASE("LocalMemoryForwardingDse - End-to-end x86-64 codegen and SIGSEGV fault parity") {
  SECTION("ARM64 store/load count verification on positive and negative x86-64 sequences") {
    DseEnv Env;

    // 1. Stack overwritten store (same width): mov [rsp+0x20], eax; add eax, 7; mov [rsp+0x20], eax; ret
    const fextl::vector<uint8_t> OverwriteSameStack {
      0x89, 0x44, 0x24, 0x20, 0x83, 0xC0, 0x07, 0x89, 0x44, 0x24, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(OverwriteSameStack, FEXCore::X86State::REG_RSP, 0).BaseStores == 1);

    // 2. Non-stack 3-store chain: mov [rdi+0x20], rax; mov [rdi+0x20], rbx; mov [rdi+0x20], rcx; ret
    const fextl::vector<uint8_t> NonStackChain3 {
      0x48, 0x89, 0x47, 0x20, 0x48, 0x89, 0x5F, 0x20, 0x48, 0x89, 0x4F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(NonStackChain3, FEXCore::X86State::REG_RDI, 1).BaseStores == 2);

    // 2b. Non-stack 8B proof -> 4B -> 8B: mov [rdi+0x20], rax; mov [rdi+0x20], ebx; mov [rdi+0x20], rcx; ret
    const fextl::vector<uint8_t> ProvenWiderOverwrite {
      0x48, 0x89, 0x47, 0x20, 0x89, 0x5F, 0x20, 0x48, 0x89, 0x4F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(ProvenWiderOverwrite, FEXCore::X86State::REG_RDI, 11).BaseStores == 2);

    // 3. RMW stack slot: mov [rsp+0x20], eax; mov ebx, [rsp+0x20]; add ebx, 5; mov [rsp+0x20], ebx; ret
    // 1 RSP load is the `ret` return-address pop (guest `[rsp+0x20]` reload and first store are eliminated).
    const fextl::vector<uint8_t> RmwStackSlot {
      0x89, 0x44, 0x24, 0x20, 0x8B, 0x5C, 0x24, 0x20, 0x83, 0xC3, 0x05, 0x89, 0x5C, 0x24, 0x20, 0xC3,
    };
    const auto RmwStats = Env.CompileAndInspect(RmwStackSlot, FEXCore::X86State::REG_RSP, 2);
    CHECK(RmwStats.BaseLoads == 1);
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

    // 12. Negative (Repro 1): mov dword [rdi], 0x11111111; mov ebx, 2; mov [rdi], rsi; ret
    const fextl::vector<uint8_t> Repro1Wider {
      0xC7, 0x07, 0x11, 0x11, 0x11, 0x11, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x48, 0x89, 0x37, 0xC3,
    };
    CHECK(Env.CompileAndInspect(Repro1Wider, FEXCore::X86State::REG_RDI, 12).BaseStores == 2);

    // 13. Negative (Repro 2): mov ebx, 1; mov [rdi], rsi; mov ebx, 2; add rsi, 5; mov [rdi], rsi; ret
    const fextl::vector<uint8_t> Repro2SameWidth {
      0xBB, 0x01, 0x00, 0x00, 0x00, 0x48, 0x89, 0x37, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x48, 0x83, 0xC6, 0x05, 0x48, 0x89, 0x37, 0xC3,
    };
    CHECK(Env.CompileAndInspect(Repro2SameWidth, FEXCore::X86State::REG_RDI, 13).BaseStores == 2);

    // 14. Negative: stack narrow-then-wider without prior 8B proof: mov [rsp+0x20], eax; mov [rsp+0x20], rbx; ret
    const fextl::vector<uint8_t> StackWiderGuard {
      0x89, 0x44, 0x24, 0x20, 0x48, 0x89, 0x5C, 0x24, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(StackWiderGuard, FEXCore::X86State::REG_RSP, 14).BaseStores == 2);

    // 15. Negative: non-stack 4B -> 4B -> 8B (4B proof must NOT allow widening to 8B)
    const fextl::vector<uint8_t> NonStack448Guard {
      0x89, 0x47, 0x20, 0x89, 0x5F, 0x20, 0x48, 0x89, 0x4F, 0x20, 0xC3,
    };
    CHECK(Env.CompileAndInspect(NonStack448Guard, FEXCore::X86State::REG_RDI, 15).BaseStores == 3);
  }

  SECTION("Software-TSO mode keeps StoreMemTSO intact (zero stores deleted)") {
    DseEnv EnvTSO(/*DisableOpts=*/false, /*EnableSoftwareTSO=*/true);
    // Use non-stack [rdi+0x20] 3-store chain (FEX elides Software-TSO on [rsp+off], whereas
    // non-stack stores emit OP_STOREMEMTSO; hardware-TSO eliminates the middle store -> 2 stores).
    const fextl::vector<uint8_t> NonStackChain3 {
      0x48, 0x89, 0x47, 0x20, 0x48, 0x89, 0x5F, 0x20, 0x48, 0x89, 0x4F, 0x20, 0xC3,
    };
    CHECK(EnvTSO.CompileAndInspect(NonStackChain3, FEXCore::X86State::REG_RDI, 0).BaseStores == 3);
  }

#ifdef VIXL_SIMULATOR
  SECTION("Read-only page, page-boundary widening, and disjoint-faulting-load SIGSEGV parity matches O0") {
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
    // Repro 1: mov dword [rdi], 0x11111111; mov ebx, 2; mov qword [rdi], rsi; ret
    const fextl::vector<uint8_t> Repro1Boundary {
      0xC7, 0x07, 0x11, 0x11, 0x11, 0x11, 0xBB, 0x02, 0x00, 0x00, 0x00, 0x48, 0x89, 0x37, 0xC3,
    };

    const size_t PageSize = 4096;
    auto* RoPage = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    auto* SharedRwPage = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    auto* NonePage = static_cast<uint8_t*>(::mmap(nullptr, PageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    auto* BoundaryPages = static_cast<uint8_t*>(::mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    REQUIRE(RoPage != MAP_FAILED);
    REQUIRE(SharedRwPage != MAP_FAILED);
    REQUIRE(NonePage != MAP_FAILED);
    REQUIRE(BoundaryPages != MAP_FAILED);

    *reinterpret_cast<uint32_t*>(RoPage) = 0xCAFE'BABEU;
    REQUIRE(::mprotect(RoPage, PageSize, PROT_READ) == 0);
    REQUIRE(::mprotect(BoundaryPages + PageSize, PageSize, PROT_NONE) == 0);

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

      // 4. Repro 1: 4B store + 8B store straddling PROT_NONE page boundary MUST preserve 0x11111111 before SIGSEGV.
      auto* StraddleAddr = reinterpret_cast<uint32_t*>(BoundaryPages + PageSize - 4);
      *StraddleAddr = 0x0000'0000U;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(StraddleAddr);
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x2222'2222'3333'3333ULL;
      const int St4 = RunInForkedChildExpectSignal(Env, Repro1Boundary, StackPtr, 3);
      CHECK(WIFSIGNALED(St4));
      CHECK(WTERMSIG(St4) == SIGSEGV);
      CHECK(*StraddleAddr == 0x1111'1111U);
    }

    ::munmap(RoPage, PageSize);
    ::munmap(SharedRwPage, PageSize);
    ::munmap(NonePage, PageSize);
    ::munmap(BoundaryPages, PageSize * 2);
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
