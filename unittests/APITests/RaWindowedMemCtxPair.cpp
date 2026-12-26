// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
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
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/ThreadPoolAllocator.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using namespace FEXCore::IR;

class TestPooledAllocator final : public FEXCore::Utils::IntrusivePooledAllocator {
public:
  ~TestPooledAllocator() {
    FreeAllBuffers();
  }
  void* Alloc(size_t Size) override {
    return std::aligned_alloc(4096, (Size + 4095) & ~size_t(4095));
  }
  void Free(void* Ptr, size_t) override {
    std::free(Ptr);
  }
};

struct OpCounts {
  uint32_t LoadMem {};
  uint32_t LoadMemPairs {};
  uint32_t StoreMem {};
  uint32_t StoreMemPairs {};
  uint32_t LoadCtx {};
  uint32_t LoadCtxPairs {};
  uint32_t StoreCtx {};
  uint32_t StoreCtxPairs {};
  uint32_t Spills {};
  uint32_t SpillPairs {};
  uint32_t Fills {};
  uint32_t FillPairs {};
};

struct RAHarness {
  TestPooledAllocator Allocator;
  IREmitter Emit;
  IROp_IRHeader* Header {};
  Ref FirstBlock {};

  RAHarness()
    : Emit(Allocator, true) {
    Emit.ReownOrClaimBuffer();
    auto HeaderPair = Emit._IRHeader(Emit.Invalid(), 0x1000, 0, 1, 0, 0);
    Header = HeaderPair.first;
    FirstBlock = Emit.CreateCodeNode(true, 0);
    HeaderPair.first->Blocks = Emit.WrapNode(FirstBlock);
    Emit.SetCurrentCodeBlock(FirstBlock);
  }

  ~RAHarness() {
    Emit.DelayedDisownBuffer();
  }

  Ref LoadGPR(uint32_t Reg) {
    return Emit._LoadRegister(Reg, RegClass::GPR, OpSize::i64Bit);
  }

  Ref LoadFPR(uint32_t Reg, OpSize Size = OpSize::i128Bit) {
    return Emit._LoadRegister(Reg, RegClass::FPR, Size);
  }

  void StoreGPR(uint32_t Reg, Ref Val) {
    Ref S = Emit._StoreRegister(Val, OpSize::i64Bit);
    S->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
  }

  void StoreFPR(uint32_t Reg, Ref Val, OpSize Size = OpSize::i128Bit) {
    Ref S = Emit._StoreRegister(Val, Size);
    S->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
  }

  void RunRA(uint32_t GPRs = 6, uint32_t FPRs = 12, bool SlowVectorPairLoads = false, bool SupportsSVE256 = false, bool Validate = true) {
    Emit._ExitFunction(OpSize::i64Bit, Emit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, Emit.Invalid(), Emit.Invalid());
    auto Pass = CreateRegisterAllocationPass(nullptr, SlowVectorPairLoads, /*EnableLICM=*/false, SupportsSVE256);
    auto* RAPass = static_cast<RegisterAllocationPass*>(Pass.get());
    RAPass->AddRegisters(RegClass::GPR, GPRs);
    RAPass->AddRegisters(RegClass::GPRFixed, 18);
    RAPass->AddRegisters(RegClass::FPR, FPRs);
    RAPass->AddRegisters(RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(0);
    RAPass->Run(&Emit);
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    if (Validate) {
      auto Validator = Validation::CreateIRValidation();
      Validator->Run(&Emit);
    }
#else
    (void)Validate;
#endif
  }

  OpCounts CountOps() {
    OpCounts C {};
    auto View = Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        switch (IROp->Op) {
        case OP_LOADMEM: ++C.LoadMem; break;
        case OP_LOADMEMPAIR: ++C.LoadMemPairs; break;
        case OP_STOREMEM: ++C.StoreMem; break;
        case OP_STOREMEMPAIR: ++C.StoreMemPairs; break;
        case OP_LOADCONTEXT: ++C.LoadCtx; break;
        case OP_LOADCONTEXTPAIR: ++C.LoadCtxPairs; break;
        case OP_STORECONTEXT: ++C.StoreCtx; break;
        case OP_STORECONTEXTPAIR: ++C.StoreCtxPairs; break;
        case OP_SPILLREGISTER: ++C.Spills; break;
        case OP_SPILLREGISTERPAIR: ++C.SpillPairs; break;
        case OP_FILLREGISTER: ++C.Fills; break;
        case OP_FILLREGISTERPAIR: ++C.FillPairs; break;
        default: break;
        }
      }
    }
    return C;
  }

  fextl::vector<IROps> CollectOps() {
    fextl::vector<IROps> Ops;
    auto View = Emit.ViewIR();
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNode)) {
        Ops.push_back(IROp->Op);
      }
    }
    return Ops;
  }
};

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

struct Arm64PairStats {
  size_t LdpX {};
  size_t StpX {};
  size_t LdpW {};
  size_t StpW {};
  size_t LdpQ {};
  size_t StpQ {};
  size_t LdpD {};
  size_t StpD {};
  size_t LdpS {};
  size_t StpS {};
  size_t LdrX {};
  size_t StrX {};
  size_t LdrW {};
  size_t StrW {};
  size_t LdrQ {};
  size_t StrQ {};
  size_t LdrD {};
  size_t StrD {};
  size_t LdrS {};
  size_t StrS {};
};

Arm64PairStats CountMemInsnsForBase(const FEXCore::CPU::CPUBackend::CompiledCode& Code, uint64_t GuestRIP, uint8_t BaseArmReg) {
  Arm64PairStats S {};
  for (const uint32_t W : InstructionsUntilExit(Code, GuestRIP)) {
    const uint8_t Rn = static_cast<uint8_t>((W >> 5) & 0x1FU);
    if (Rn != BaseArmReg) {
      continue;
    }
    if ((W & 0xFFC00000U) == 0xA9400000U) {
      ++S.LdpX;
    } else if ((W & 0xFFC00000U) == 0xA9000000U) {
      ++S.StpX;
    } else if ((W & 0xFFC00000U) == 0x29400000U) {
      ++S.LdpW;
    } else if ((W & 0xFFC00000U) == 0x29000000U) {
      ++S.StpW;
    } else if ((W & 0xFFC00000U) == 0xAD400000U) {
      ++S.LdpQ;
    } else if ((W & 0xFFC00000U) == 0xAD000000U) {
      ++S.StpQ;
    } else if ((W & 0xFFC00000U) == 0x6D400000U) {
      ++S.LdpD;
    } else if ((W & 0xFFC00000U) == 0x6D000000U) {
      ++S.StpD;
    } else if ((W & 0xFFC00000U) == 0x2D400000U) {
      ++S.LdpS;
    } else if ((W & 0xFFC00000U) == 0x2D000000U) {
      ++S.StpS;
    } else if ((W & 0xFFE00C00U) == 0xF8400000U || (W & 0xFFC00000U) == 0xF9400000U) {
      ++S.LdrX;
    } else if ((W & 0xFFE00C00U) == 0xF8000000U || (W & 0xFFC00000U) == 0xF9000000U) {
      ++S.StrX;
    } else if ((W & 0xFFE00C00U) == 0xB8400000U || (W & 0xFFC00000U) == 0xB9400000U) {
      ++S.LdrW;
    } else if ((W & 0xFFE00C00U) == 0xB8000000U || (W & 0xFFC00000U) == 0xB9000000U) {
      ++S.StrW;
    } else if ((W & 0xFFE00C00U) == 0x3CC00000U || (W & 0xFFC00000U) == 0x3DC00000U) {
      ++S.LdrQ;
    } else if ((W & 0xFFE00C00U) == 0x3C800000U || (W & 0xFFC00000U) == 0x3D800000U) {
      ++S.StrQ;
    } else if ((W & 0xFFE00C00U) == 0xFC400000U || (W & 0xFFC00000U) == 0xFD400000U) {
      ++S.LdrD;
    } else if ((W & 0xFFE00C00U) == 0xFC000000U || (W & 0xFFC00000U) == 0xFD000000U) {
      ++S.StrD;
    } else if ((W & 0xFFE00C00U) == 0xBC400000U || (W & 0xFFC00000U) == 0xBD400000U) {
      ++S.LdrS;
    } else if ((W & 0xFFE00C00U) == 0xBC000000U || (W & 0xFFC00000U) == 0xBD000000U) {
      ++S.StrS;
    }
  }
  return S;
}

struct ExecEnv {
  size_t PageSize {};
  size_t CodeAreaSize {};
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* Mem {};
  size_t CodeCursor {};

  explicit ExecEnv(bool EnableTSO = false, bool SlowVectorPairLoads = false) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    CodeAreaSize = PageSize * 16;
    TotalMemSize = CodeAreaSize + PageSize * 3;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, EnableTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, EnableTSO ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.HasSlowVectorPairLoads = SlowVectorPairLoads;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.SVEVectorLengthInBytes = 0;
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    if (EnableTSO) {
      HostFeatures.SupportsTSOImm9 = true;
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    if (!EnableTSO) {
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

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, CodeAreaSize);
    std::memset(Mem + CodeAreaSize, 0, PageSize * 3);
    StopRIP = reinterpret_cast<uint64_t>(Mem + CodeAreaSize + PageSize * 2 + PageSize - 64);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~ExecEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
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
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint8_t* DataMid() const {
    return Mem + CodeAreaSize + PageSize;
  }

  uint64_t StageCode(const fextl::vector<uint8_t>& Bytes) {
    const size_t SlotSize = ((Bytes.size() + 63) / 64) * 64;
    REQUIRE(CodeCursor + SlotSize <= CodeAreaSize);
    uint8_t* Dst = Mem + CodeCursor;
    CodeCursor += SlotSize;
    std::memset(Dst, 0xCC, SlotSize);
    std::memcpy(Dst, Bytes.data(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  Arm64PairStats CompileAndCountForX86Reg(const fextl::vector<uint8_t>& Bytes, uint8_t X86Reg) {
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 512, false, false);
    const auto Res = Impl()->CompileCode(Thread, RIP, 512);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    return CountMemInsnsForBase(Res.CompiledCode, RIP, SigCfg.SRAGPRMapping[X86Reg]);
  }

  Arm64PairStats CompileAndCountState(const fextl::vector<uint8_t>& Bytes) {
    const uint64_t RIP = StageCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 512, false, false);
    const auto Res = Impl()->CompileCode(Thread, RIP, 512);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    // STATE is x28 on AArch64 in FEXCore JIT.
    return CountMemInsnsForBase(Res.CompiledCode, RIP, 28);
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t SP) {
    const uint64_t RIP = StageCode(Bytes);
    auto& State = Thread->CurrentFrame->State;
    *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    State.gregs[FEXCore::X86State::REG_RSP] = SP;
    State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};

// x86-64 encoders for targeted tests and differential execution.
void EmitDispModRM(fextl::vector<uint8_t>& Out, uint8_t Reg, uint8_t Base, int32_t Disp) {
  if (Disp >= -128 && Disp <= 127) {
    Out.push_back(static_cast<uint8_t>(0x40 | ((Reg & 7) << 3) | (Base & 7)));
    if ((Base & 7) == 4) {
      Out.push_back(0x24);
    }
    Out.push_back(static_cast<uint8_t>(static_cast<int8_t>(Disp)));
  } else {
    Out.push_back(static_cast<uint8_t>(0x80 | ((Reg & 7) << 3) | (Base & 7)));
    if ((Base & 7) == 4) {
      Out.push_back(0x24);
    }
    for (int i = 0; i < 4; ++i) {
      Out.push_back(static_cast<uint8_t>((static_cast<uint32_t>(Disp) >> (i * 8)) & 0xFF));
    }
  }
}

void EmitMovLoad64(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Base, int32_t Disp) {
  Out.push_back(static_cast<uint8_t>(0x48 | (Dst >= 8 ? 0x04 : 0) | (Base >= 8 ? 0x01 : 0)));
  Out.push_back(0x8B);
  EmitDispModRM(Out, Dst, Base, Disp);
}

void EmitMovStore64(fextl::vector<uint8_t>& Out, uint8_t Base, int32_t Disp, uint8_t Src) {
  Out.push_back(static_cast<uint8_t>(0x48 | (Src >= 8 ? 0x04 : 0) | (Base >= 8 ? 0x01 : 0)));
  Out.push_back(0x89);
  EmitDispModRM(Out, Src, Base, Disp);
}

void EmitMovLoad32(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Base, int32_t Disp) {
  const uint8_t Rex = static_cast<uint8_t>((Dst >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x8B);
  EmitDispModRM(Out, Dst, Base, Disp);
}

void EmitMovStore32(fextl::vector<uint8_t>& Out, uint8_t Base, int32_t Disp, uint8_t Src) {
  const uint8_t Rex = static_cast<uint8_t>((Src >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x89);
  EmitDispModRM(Out, Src, Base, Disp);
}

void EmitMovReg64(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(static_cast<uint8_t>(0x48 | (Src >= 8 ? 0x04 : 0) | (Dst >= 8 ? 0x01 : 0)));
  Out.push_back(0x89);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7)));
}

void EmitAddImm64(fextl::vector<uint8_t>& Out, uint8_t Dst, int8_t Imm) {
  Out.push_back(static_cast<uint8_t>(0x48 | (Dst >= 8 ? 0x01 : 0)));
  Out.push_back(0x83);
  Out.push_back(static_cast<uint8_t>(0xC0 | (Dst & 7)));
  Out.push_back(static_cast<uint8_t>(Imm));
}

void EmitAddReg64(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(static_cast<uint8_t>(0x48 | (Src >= 8 ? 0x04 : 0) | (Dst >= 8 ? 0x01 : 0)));
  Out.push_back(0x01);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7)));
}

void EmitXorReg64(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  Out.push_back(static_cast<uint8_t>(0x48 | (Src >= 8 ? 0x04 : 0) | (Dst >= 8 ? 0x01 : 0)));
  Out.push_back(0x31);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Src & 7) << 3) | (Dst & 7)));
}

void EmitMovupsLoad(fextl::vector<uint8_t>& Out, uint8_t Xmm, uint8_t Base, int32_t Disp) {
  const uint8_t Rex = static_cast<uint8_t>((Xmm >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x10);
  EmitDispModRM(Out, Xmm, Base, Disp);
}

void EmitMovupsStore(fextl::vector<uint8_t>& Out, uint8_t Base, int32_t Disp, uint8_t Xmm) {
  const uint8_t Rex = static_cast<uint8_t>((Xmm >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x11);
  EmitDispModRM(Out, Xmm, Base, Disp);
}

void EmitMovapsReg(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  const uint8_t Rex = static_cast<uint8_t>((Dst >= 8 ? 0x44 : 0) | (Src >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x28);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src & 7)));
}

void EmitMovsdLoad(fextl::vector<uint8_t>& Out, uint8_t Xmm, uint8_t Base, int32_t Disp) {
  Out.push_back(0xF2);
  const uint8_t Rex = static_cast<uint8_t>((Xmm >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x10);
  EmitDispModRM(Out, Xmm, Base, Disp);
}

void EmitMovsdStore(fextl::vector<uint8_t>& Out, uint8_t Base, int32_t Disp, uint8_t Xmm) {
  Out.push_back(0xF2);
  const uint8_t Rex = static_cast<uint8_t>((Xmm >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x11);
  EmitDispModRM(Out, Xmm, Base, Disp);
}

void EmitMovssLoad(fextl::vector<uint8_t>& Out, uint8_t Xmm, uint8_t Base, int32_t Disp) {
  Out.push_back(0xF3);
  const uint8_t Rex = static_cast<uint8_t>((Xmm >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x10);
  EmitDispModRM(Out, Xmm, Base, Disp);
}

void EmitMovssStore(fextl::vector<uint8_t>& Out, uint8_t Base, int32_t Disp, uint8_t Xmm) {
  Out.push_back(0xF3);
  const uint8_t Rex = static_cast<uint8_t>((Xmm >= 8 ? 0x44 : 0) | (Base >= 8 ? 0x41 : 0));
  if (Rex) {
    Out.push_back(Rex);
  }
  Out.push_back(0x0F);
  Out.push_back(0x11);
  EmitDispModRM(Out, Xmm, Base, Disp);
}

void EmitVmovupsStoreYmm(fextl::vector<uint8_t>& Out, uint8_t Base, int32_t Disp, uint8_t Ymm) {
  // VEX.256.0F.WIG 11 /r
  const uint8_t R = Ymm >= 8 ? 0 : 1;
  const uint8_t B = Base >= 8 ? 0 : 1;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>((R << 7) | (1U << 6) | (B << 5) | 0x01));
  Out.push_back(static_cast<uint8_t>((0xFU << 3) | 0x04));
  Out.push_back(0x11);
  EmitDispModRM(Out, Ymm, Base, Disp);
}

void EmitVmovupsLoadYmm(fextl::vector<uint8_t>& Out, uint8_t Ymm, uint8_t Base, int32_t Disp) {
  // VEX.256.0F.WIG 10 /r
  const uint8_t R = Ymm >= 8 ? 0 : 1;
  const uint8_t B = Base >= 8 ? 0 : 1;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>((R << 7) | (1U << 6) | (B << 5) | 0x01));
  Out.push_back(static_cast<uint8_t>((0xFU << 3) | 0x04));
  Out.push_back(0x10);
  EmitDispModRM(Out, Ymm, Base, Disp);
}

void EmitVpaddqYmm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // VEX.256.66.0F.WIG D4 /r
  const uint8_t R = Dst >= 8 ? 0 : 1;
  const uint8_t B = Src2 >= 8 ? 0 : 1;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>((R << 7) | (1U << 6) | (B << 5) | 0x01));
  Out.push_back(static_cast<uint8_t>(((~Src1 & 0xFU) << 3) | 0x05));
  Out.push_back(0xD4);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src2 & 7)));
}

void EmitVpxorYmm(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // VEX.256.66.0F.WIG EF /r
  const uint8_t R = Dst >= 8 ? 0 : 1;
  const uint8_t B = Src2 >= 8 ? 0 : 1;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>((R << 7) | (1U << 6) | (B << 5) | 0x01));
  Out.push_back(static_cast<uint8_t>(((~Src1 & 0xFU) << 3) | 0x05));
  Out.push_back(0xEF);
  Out.push_back(static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Src2 & 7)));
}
} // namespace

TEST_CASE("RaWindowedMemCtxPair - Goal 1: IR bounded-window LoadMemPair/StoreMemPair positive cases") {
  SECTION("RSP StoreMem pairs across interleaved ALU ops (PlaceAtFirst and PlaceAtSecond)") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto V1 = H.LoadGPR(FEXCore::X86State::REG_RBX);
    auto V2 = H.LoadGPR(FEXCore::X86State::REG_RBP);
    auto R8 = H.LoadGPR(FEXCore::X86State::REG_R8);

    // Pair 1 (PlaceAtFirst): intervening op writes V1, does not touch V2 or RSP.
    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(4);
    auto V1New = H.Emit._Add(OpSize::i64Bit, V1, R8);
    H.StoreGPR(FEXCore::X86State::REG_RBX, V1New);
    H.Emit._GuestOpcode(8);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, V2, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    // Pair 2 (PlaceAtSecond): intervening op produces the second stored value V3New.
    H.Emit._GuestOpcode(12);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, R8, RSP, H.Emit._InlineConstant(0x30), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(16);
    auto V3New = H.Emit._Xor(OpSize::i64Bit, V2, R8);
    H.Emit._GuestOpcode(20);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, V3New, RSP, H.Emit._InlineConstant(0x38), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 2);
    REQUIRE(C.StoreMem == 0);
  }

  SECTION("RSP StoreMem with InlineConstant zero pairs across interleaved ALU ops") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, H.Emit._InlineConstant(0), RSP, H.Emit._InlineConstant(0x40), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(4);
    auto RAX2 = H.Emit._Add(OpSize::i64Bit, RAX, H.Emit._InlineConstant(1));
    H.StoreGPR(FEXCore::X86State::REG_RAX, RAX2);
    H.Emit._GuestOpcode(8);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, H.Emit._InlineConstant(0), RSP, H.Emit._InlineConstant(0x48), OpSize::i8Bit,
                     MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 1);
    REQUIRE(C.StoreMem == 0);
  }

  SECTION("RSP LoadMem pairs across interleaved ALU ops (PlaceAtFirst and PlaceAtSecond)") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto R9 = H.LoadGPR(FEXCore::X86State::REG_R9);
    auto RCX = H.LoadGPR(FEXCore::X86State::REG_RCX);

    // Pair 1 (PlaceAtFirst): intervening op reads/modifies L1, does not touch L2 or RSP.
    H.Emit._GuestOpcode(0);
    auto L1 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(4);
    auto UseL1 = H.Emit._Add(OpSize::i64Bit, L1, R9);
    H.Emit._GuestOpcode(8);
    auto L2 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.StoreGPR(FEXCore::X86State::REG_RBX, UseL1);
    H.StoreGPR(FEXCore::X86State::REG_RBP, L2);

    // Pair 2 (PlaceAtSecond): intervening op reads old RCX before L4 overwrites RCX.
    H.Emit._GuestOpcode(12);
    auto L3 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x30), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(16);
    auto Sum = H.Emit._Add(OpSize::i64Bit, R9, RCX);
    H.StoreGPR(FEXCore::X86State::REG_R9, Sum);
    H.Emit._GuestOpcode(20);
    auto L4 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x38), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.StoreGPR(FEXCore::X86State::REG_RDX, L3);
    H.StoreGPR(FEXCore::X86State::REG_RCX, L4);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.LoadMemPairs == 2);
    REQUIRE(C.LoadMem == 0);
  }

  SECTION("Same-guest-opcode non-RSP base pairs across intervening LoadContext (AVX2 256-bit store shape)") {
    RAHarness H;
    constexpr uint32_t AVXHi0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
    auto RDI = H.LoadGPR(FEXCore::X86State::REG_RDI);
    auto XMM0 = H.LoadFPR(0, OpSize::i128Bit);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, XMM0, RDI, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, Hi0, RDI, H.Emit._InlineConstant(16), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 1);
    REQUIRE(C.StoreMem == 0);
  }

  SECTION("Window boundary: distance 8 pairs, distance 9 does not") {
    for (int Intervening : {8, 9}) {
      RAHarness H;
      auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
      auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
      auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);
      auto RCX = H.LoadGPR(FEXCore::X86State::REG_RCX);

      H.Emit._GuestOpcode(0);
      H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Acc = RCX;
      for (int i = 0; i < Intervening; ++i) {
        Acc = H.Emit._Add(OpSize::i64Bit, Acc, H.Emit._InlineConstant(1));
      }
      H.Emit._GuestOpcode(4);
      H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.StoreGPR(FEXCore::X86State::REG_RCX, Acc);

      H.RunRA();
      const auto C = H.CountOps();
      if (Intervening == 8) {
        REQUIRE(C.StoreMemPairs == 1);
        REQUIRE(C.StoreMem == 0);
      } else {
        REQUIRE(C.StoreMemPairs == 0);
        REQUIRE(C.StoreMem == 2);
      }
    }
  }
}

TEST_CASE("RaWindowedMemCtxPair - Goal 1: IR MemPairWindow negative safety & hazard guards") {
  SECTION("Non-RSP base across GuestOpcode MUST NOT pair") {
    RAHarness H;
    auto RBP = H.LoadGPR(FEXCore::X86State::REG_RBP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
    auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RBP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(4);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RBP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 0);
    REQUIRE(C.StoreMem == 2);
  }

  SECTION("Intervening unknown-base store or load clears MemPairWindow (zero memory reordering)") {
    for (bool InterveningIsStore : {false, true}) {
      RAHarness H;
      auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
      auto RDI = H.LoadGPR(FEXCore::X86State::REG_RDI);
      auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
      auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);

      H.Emit._GuestOpcode(0);
      H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.Emit._GuestOpcode(4);
      if (InterveningIsStore) {
        H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RDI, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      } else {
        auto L = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RDI, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        H.StoreGPR(FEXCore::X86State::REG_R8, L);
      }
      H.Emit._GuestOpcode(8);
      H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);

      H.RunRA();
      const auto C = H.CountOps();
      REQUIRE(C.StoreMemPairs == 0);
    }
  }

  SECTION("Descending RSP stores/loads MUST NOT pair (strictly ascending Hardware TSO)") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
    auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);
    auto RCX = H.LoadGPR(FEXCore::X86State::REG_RCX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto Tmp = H.Emit._Add(OpSize::i64Bit, RCX, H.Emit._InlineConstant(1));
    H.StoreGPR(FEXCore::X86State::REG_RCX, Tmp);
    H.Emit._GuestOpcode(4);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 0);
    REQUIRE(C.StoreMem == 2);
  }

  SECTION("Modifying RSP between stores prevents pairing") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
    auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(4);
    auto RSP2 = H.Emit._Add(OpSize::i64Bit, RSP, H.Emit._InlineConstant(16));
    H.StoreGPR(FEXCore::X86State::REG_RSP, RSP2);
    auto RSP3 = H.LoadGPR(FEXCore::X86State::REG_RSP);
    H.Emit._GuestOpcode(8);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RSP3, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 0);
    REQUIRE(C.StoreMem == 2);
  }

  SECTION("Both StoreMem values clobbered blocks both PlaceAtFirst and PlaceAtSecond") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._GuestOpcode(4);
    auto RAX2 = H.Emit._Add(OpSize::i64Bit, RAX, H.Emit._InlineConstant(1));
    H.StoreGPR(FEXCore::X86State::REG_RAX, RAX2);
    auto RAXReload = H.LoadGPR(FEXCore::X86State::REG_RAX);
    H.Emit._GuestOpcode(8);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAXReload, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 0);
    REQUIRE(C.StoreMem == 2);
  }

  SECTION("LoadMemTSO and StoreMemTSO NEVER pair") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
    auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, RBX, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto L1 = H.Emit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x30), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    auto L2 = H.Emit._LoadMemTSO(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x38), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.StoreGPR(FEXCore::X86State::REG_RCX, L1);
    H.StoreGPR(FEXCore::X86State::REG_RDX, L2);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 0);
    REQUIRE(C.LoadMemPairs == 0);
  }

  SECTION("Interleaved cross-instruction 128-bit RSP LoadMem/StoreMem do not pair while strictly adjacent do") {
    for (bool Interleave : {false, true}) {
      RAHarness H;
      auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
      auto R8 = H.LoadGPR(FEXCore::X86State::REG_R8);
      auto X6 = H.LoadFPR(6, OpSize::i128Bit);
      auto X7 = H.LoadFPR(7, OpSize::i128Bit);

      H.Emit._GuestOpcode(0);
      H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, X6, RSP, H.Emit._InlineConstant(0x10), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref R8Cur = R8;
      if (Interleave) {
        H.Emit._GuestOpcode(4);
        R8Cur = H.Emit._Add(OpSize::i64Bit, R8Cur, H.Emit._InlineConstant(1));
      }
      H.Emit._GuestOpcode(8);
      H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, X7, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);

      H.Emit._GuestOpcode(12);
      auto V1 = H.Emit._LoadMem(RegClass::FPR, OpSize::i128Bit, RSP, H.Emit._InlineConstant(0x50), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      if (Interleave) {
        H.Emit._GuestOpcode(16);
        R8Cur = H.Emit._Add(OpSize::i64Bit, R8Cur, H.Emit._InlineConstant(2));
      }
      H.Emit._GuestOpcode(20);
      auto V2 = H.Emit._LoadMem(RegClass::FPR, OpSize::i128Bit, RSP, H.Emit._InlineConstant(0x60), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.StoreFPR(0, V1);
      H.StoreFPR(1, V2);
      H.StoreGPR(FEXCore::X86State::REG_R8, R8Cur);

      H.RunRA(6, 12, /*SlowVectorPairLoads=*/false);
      const auto C = H.CountOps();
      if (Interleave) {
        REQUIRE(C.StoreMemPairs == 0);
        REQUIRE(C.StoreMem == 2);
        REQUIRE(C.LoadMemPairs == 0);
        REQUIRE(C.LoadMem == 2);
      } else {
        REQUIRE(C.StoreMemPairs == 1);
        REQUIRE(C.StoreMem == 0);
        REQUIRE(C.LoadMemPairs == 1);
        REQUIRE(C.LoadMem == 0);
      }
    }
  }

  SECTION("SlowVectorPairLoads=true prevents 128-bit LoadMemPair and StoreMemPair while allowing 64-bit GPR pairs") {
    constexpr uint32_t AVXHi0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
    for (bool SlowVectorPairLoads : {false, true}) {
      RAHarness H;
      auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
      auto RDI = H.LoadGPR(FEXCore::X86State::REG_RDI);
      auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
      auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);
      auto R8 = H.LoadGPR(FEXCore::X86State::REG_R8);
      auto X0 = H.LoadFPR(0, OpSize::i128Bit);
      auto X1 = H.LoadFPR(1, OpSize::i128Bit);

      // 1) Intra-instruction 128-bit StoreMem pair (256-bit vmovups store shape).
      H.Emit._GuestOpcode(0);
      H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, X0, RDI, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
      H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, Hi0, RDI, H.Emit._InlineConstant(16), OpSize::i8Bit, MemOffsetType::SXTX, 1);

      // 2) Adjacent cross-instruction 128-bit RSP StoreMem and LoadMem.
      H.Emit._GuestOpcode(4);
      H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, X0, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.Emit._GuestOpcode(8);
      H.Emit._StoreMem(RegClass::FPR, OpSize::i128Bit, X1, RSP, H.Emit._InlineConstant(0x30), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.Emit._GuestOpcode(12);
      auto V1 = H.Emit._LoadMem(RegClass::FPR, OpSize::i128Bit, RSP, H.Emit._InlineConstant(0x50), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.Emit._GuestOpcode(16);
      auto V2 = H.Emit._LoadMem(RegClass::FPR, OpSize::i128Bit, RSP, H.Emit._InlineConstant(0x60), OpSize::i8Bit, MemOffsetType::SXTX, 1);

      // 3) Interleaved 64-bit GPR RSP StoreMem and LoadMem (must pair regardless of SlowVectorPairLoads).
      H.Emit._GuestOpcode(20);
      H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x80), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      auto T = H.Emit._Add(OpSize::i64Bit, R8, H.Emit._InlineConstant(1));
      H.Emit._GuestOpcode(24);
      H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RSP, H.Emit._InlineConstant(0x88), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      H.Emit._GuestOpcode(28);
      auto G1 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x90), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      auto T2 = H.Emit._Add(OpSize::i64Bit, T, H.Emit._InlineConstant(2));
      H.Emit._GuestOpcode(32);
      auto G2 = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0x98), OpSize::i8Bit, MemOffsetType::SXTX, 1);

      H.StoreFPR(2, V1);
      H.StoreFPR(3, V2);
      H.StoreGPR(FEXCore::X86State::REG_RCX, G1);
      H.StoreGPR(FEXCore::X86State::REG_RDX, G2);
      H.StoreGPR(FEXCore::X86State::REG_R8, T2);

      H.RunRA(6, 12, SlowVectorPairLoads);
      const auto C = H.CountOps();
      if (SlowVectorPairLoads) {
        REQUIRE(C.StoreMemPairs == 1); // Only 64-bit GPR pair
        REQUIRE(C.StoreMem == 4);      // 2x intra-inst + 2x adjacent RSP 128-bit
        REQUIRE(C.LoadMemPairs == 1);  // Only 64-bit GPR pair
        REQUIRE(C.LoadMem == 2);       // 2x adjacent RSP 128-bit
      } else {
        REQUIRE(C.StoreMemPairs == 3); // Intra-inst + adjacent RSP 128-bit + 64-bit GPR
        REQUIRE(C.StoreMem == 0);
        REQUIRE(C.LoadMemPairs == 2); // Adjacent RSP 128-bit + 64-bit GPR
        REQUIRE(C.LoadMem == 0);
      }
    }
  }

  SECTION("StoreMem with ToContext=true never pairs into StoreMemPair") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
    auto RBX = H.LoadGPR(FEXCore::X86State::REG_RBX);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RAX, RSP, H.Emit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1,
                     /*ToContext=*/true);
    H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, RBX, RSP, H.Emit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1,
                     /*ToContext=*/true);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreMemPairs == 0);
    REQUIRE(C.StoreMem == 2);
  }
}

TEST_CASE("RaWindowedMemCtxPair - Goal 2: IR bounded-window LoadContextPair/StoreContextPair positive & negative") {
  constexpr uint32_t AVXHi0 = offsetof(FEXCore::Core::CPUState, avx_high[0][0]);
  constexpr uint32_t AVXHi1 = offsetof(FEXCore::Core::CPUState, avx_high[1][0]);
  constexpr uint32_t AVXHi2 = offsetof(FEXCore::Core::CPUState, avx_high[2][0]);
  constexpr uint32_t AVXHi3 = offsetof(FEXCore::Core::CPUState, avx_high[3][0]);
  constexpr uint32_t AVXHi4 = offsetof(FEXCore::Core::CPUState, avx_high[4][0]);
  static_assert((AVXHi4 % 64) == 0 && AVXHi4 == AVXHi3 + 16);
  constexpr uint32_t L1Ptr = offsetof(FEXCore::Core::CPUState, L1Pointer);
  constexpr uint32_t L1Mask = offsetof(FEXCore::Core::CPUState, L1Mask);
  static_assert(L1Mask == L1Ptr + 8 && L1Ptr <= 504);
  constexpr uint32_t PFRaw = offsetof(FEXCore::Core::CPUState, pf_raw);
  constexpr uint32_t AFRaw = offsetof(FEXCore::Core::CPUState, af_raw);
  static_assert(AFRaw == PFRaw + 4 && PFRaw <= 252);

  SECTION("Non-adjacent 128-bit avx_high LoadContext and StoreContext pair (ascending & descending)") {
    RAHarness H;
    auto X0 = H.LoadFPR(0, OpSize::i128Bit);
    auto X1 = H.LoadFPR(1, OpSize::i128Bit);
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);

    // Ascending LoadContext across intervening vector op.
    H.Emit._GuestOpcode(0);
    auto Hi0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
    auto Sum0 = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, X0, X1);
    H.Emit._GuestOpcode(4);
    auto Hi1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
    auto Out0 = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, Hi0, Hi1);

    // Descending StoreContext across intervening GPR ALU op.
    H.Emit._GuestOpcode(8);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Sum0, AVXHi3);
    auto RAX2 = H.Emit._Add(OpSize::i64Bit, RAX, H.Emit._InlineConstant(5));
    H.Emit._GuestOpcode(12);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, Out0, AVXHi2);
    H.StoreGPR(FEXCore::X86State::REG_RAX, RAX2);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.LoadCtxPairs == 1);
    REQUIRE(C.LoadCtx == 0);
    REQUIRE(C.StoreCtxPairs == 1);
    REQUIRE(C.StoreCtx == 0);
  }

  SECTION("32-bit and 64-bit GPR LoadContext/StoreContext pair across intervening ops including InlineConstant 0") {
    RAHarness H;
    auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);

    H.Emit._GuestOpcode(0);
    auto PF = H.Emit._LoadContext(OpSize::i32Bit, RegClass::GPR, PFRaw);
    auto RAX2 = H.Emit._Add(OpSize::i64Bit, RAX, H.Emit._InlineConstant(3));
    auto AF = H.Emit._LoadContext(OpSize::i32Bit, RegClass::GPR, AFRaw);
    auto Mix = H.Emit._Xor(OpSize::i32Bit, PF, AF);
    H.StoreGPR(FEXCore::X86State::REG_RAX, RAX2);
    H.StoreGPR(FEXCore::X86State::REG_RBX, Mix);

    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, H.Emit._InlineConstant(0), L1Mask);
    auto Tmp = H.Emit._Add(OpSize::i64Bit, RAX2, H.Emit._InlineConstant(7));
    H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, Tmp, L1Ptr);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.LoadCtxPairs == 1);
    REQUIRE(C.StoreCtxPairs == 1);
  }

  SECTION("StoreContext MUST NOT pair across any potentially faulting op (LoadMem/StoreMem)") {
    RAHarness H;
    auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
    auto X0 = H.LoadFPR(0, OpSize::i128Bit);
    auto X1 = H.LoadFPR(1, OpSize::i128Bit);

    H.Emit._GuestOpcode(0);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X0, AVXHi0);
    auto L = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X1, AVXHi1);
    H.StoreGPR(FEXCore::X86State::REG_RAX, L);

    H.RunRA();
    const auto C = H.CountOps();
    REQUIRE(C.StoreCtxPairs == 0);
    REQUIRE(C.StoreCtx == 2);
  }

  SECTION("Fixed-SRA-dest LoadContext MUST NOT cross GuestOpcode or faulting op") {
    for (bool UseFault : {false, true}) {
      RAHarness H;
      auto RSP = H.LoadGPR(FEXCore::X86State::REG_RSP);
      H.Emit._GuestOpcode(0);
      auto L1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
      if (UseFault) {
        auto M = H.Emit._LoadMem(RegClass::GPR, OpSize::i64Bit, RSP, H.Emit._InlineConstant(0), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        H.StoreGPR(FEXCore::X86State::REG_RAX, M);
      } else {
        H.Emit._GuestOpcode(4);
      }
      auto L2 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
      // Coalesce L1 and L2 directly into fixed SRA FPRs XMM0 and XMM1.
      H.StoreFPR(0, L1);
      H.StoreFPR(1, L2);

      H.RunRA();
      const auto C = H.CountOps();
      REQUIRE(C.LoadCtxPairs == 0);
      REQUIRE(C.LoadCtx == 2);
    }
  }

  SECTION("Overlapping narrow StoreContext / ContextClear blocks illegal StoreContext/LoadContext pairing") {
    // 1) Overlapping ContextClear on AVXHi4 (64-byte aligned) blocks PlaceAtFirst, and overlapping LoadContext on AVXHi3 blocks PlaceAtSecond.
    {
      RAHarness H;
      auto X0 = H.LoadFPR(0, OpSize::i128Bit);
      auto X1 = H.LoadFPR(1, OpSize::i128Bit);

      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X0, AVXHi3);
      auto Read0 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, AVXHi3);
      H.Emit._ContextClear(AVXHi4, 64);
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X1, AVXHi4);
      H.StoreGPR(FEXCore::X86State::REG_RAX, Read0);

      H.RunRA();
      const auto C = H.CountOps();
      REQUIRE(C.StoreCtxPairs == 0);
      REQUIRE(C.StoreCtx == 2);
    }

    // 2) Overlapping narrow byte write to AVXHi0+4 blocks LoadContext(AVXHi0) + LoadContext(AVXHi1) PlaceAtSecond,
    //    and narrow byte write to AVXHi1+8 blocks PlaceAtFirst.
    {
      RAHarness H;
      auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
      auto L0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
      H.Emit._StoreContext(OpSize::i8Bit, RegClass::GPR, RAX, AVXHi0 + 4);
      H.Emit._StoreContext(OpSize::i8Bit, RegClass::GPR, RAX, AVXHi1 + 8);
      auto L1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
      auto Mix = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, L0, L1);
      H.StoreFPR(0, Mix);

      H.RunRA();
      const auto C = H.CountOps();
      REQUIRE(C.LoadCtxPairs == 0);
      REQUIRE(C.LoadCtx == 2);
    }
  }

  SECTION("StoreMem(ToContext=true), LoadDF, and LoadContextIndexed clear CtxPairWindow") {
    for (int Mode = 0; Mode < 3; ++Mode) {
      RAHarness H;
      auto X0 = H.LoadFPR(0, OpSize::i128Bit);
      auto X1 = H.LoadFPR(1, OpSize::i128Bit);
      auto Idx = H.LoadGPR(FEXCore::X86State::REG_RAX);

      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X0, AVXHi0);
      if (Mode == 0) {
        H.Emit._StoreMem(RegClass::GPR, OpSize::i64Bit, Idx, Idx, H.Emit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1,
                         /*ToContext=*/true);
      } else if (Mode == 1) {
        auto DF = H.Emit._LoadDF();
        H.StoreGPR(FEXCore::X86State::REG_RBX, DF);
      } else {
        auto Val = H.Emit._LoadContextIndexed(Idx, OpSize::i128Bit, AVXHi0, 16, RegClass::FPR);
        H.StoreFPR(2, Val);
      }
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X1, AVXHi1);

      H.RunRA();
      const auto C = H.CountOps();
      REQUIRE(C.StoreCtxPairs == 0);
      REQUIRE(C.StoreCtx == 2);
    }
  }

  SECTION("SlowVectorPairLoads=true prevents 128-bit LoadContextPair and StoreContextPair while keeping 64-bit GPR pairs") {
    for (bool SlowVectorPairLoads : {false, true}) {
      for (bool Interleave : {false, true}) {
        RAHarness H;
        auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);
        auto X0 = H.LoadFPR(0, OpSize::i128Bit);
        auto X1 = H.LoadFPR(1, OpSize::i128Bit);

        auto L0 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi0);
        Ref RAXCur = RAX;
        if (Interleave) {
          RAXCur = H.Emit._Add(OpSize::i64Bit, RAXCur, H.Emit._InlineConstant(1));
        }
        auto L1 = H.Emit._LoadContext(OpSize::i128Bit, RegClass::FPR, AVXHi1);
        auto Mix = H.Emit._VFAdd(OpSize::i128Bit, OpSize::i32Bit, L0, L1);

        H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X0, AVXHi2);
        if (Interleave) {
          RAXCur = H.Emit._Add(OpSize::i64Bit, RAXCur, H.Emit._InlineConstant(2));
        }
        H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X1, AVXHi3);

        // 64-bit GPR LoadContext/StoreContext must still pair even under SlowVectorPairLoads=true.
        auto G0 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, L1Ptr);
        if (Interleave) {
          RAXCur = H.Emit._Add(OpSize::i64Bit, RAXCur, H.Emit._InlineConstant(3));
        }
        auto G1 = H.Emit._LoadContext(OpSize::i64Bit, RegClass::GPR, L1Mask);
        auto GSum = H.Emit._Xor(OpSize::i64Bit, G0, G1);
        H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, GSum, L1Ptr);
        if (Interleave) {
          RAXCur = H.Emit._Add(OpSize::i64Bit, RAXCur, H.Emit._InlineConstant(4));
        }
        H.Emit._StoreContext(OpSize::i64Bit, RegClass::GPR, RAXCur, L1Mask);

        H.StoreFPR(0, Mix);
        H.StoreGPR(FEXCore::X86State::REG_RAX, RAXCur);

        H.RunRA(6, 12, SlowVectorPairLoads);
        const auto C = H.CountOps();
        if (SlowVectorPairLoads) {
          REQUIRE(C.LoadCtxPairs == 1);  // Only 64-bit GPR pair
          REQUIRE(C.LoadCtx == 2);       // 2x 128-bit avx_high loads stay unpaired
          REQUIRE(C.StoreCtxPairs == 1); // Only 64-bit GPR pair
          REQUIRE(C.StoreCtx == 2);      // 2x 128-bit avx_high stores stay unpaired
        } else {
          REQUIRE(C.LoadCtxPairs == 2); // 128-bit avx_high + 64-bit GPR
          REQUIRE(C.LoadCtx == 0);
          REQUIRE(C.StoreCtxPairs == 2); // 128-bit avx_high + 64-bit GPR
          REQUIRE(C.StoreCtx == 0);
        }
      }
    }
  }

  SECTION("CtxPairWindow distance boundary: distance 8 pairs, distance 9 does not") {
    for (int Intervening : {8, 9}) {
      RAHarness H;
      auto X0 = H.LoadFPR(0, OpSize::i128Bit);
      auto X1 = H.LoadFPR(1, OpSize::i128Bit);
      auto RAX = H.LoadGPR(FEXCore::X86State::REG_RAX);

      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X0, AVXHi0);
      Ref Acc = RAX;
      for (int i = 0; i < Intervening; ++i) {
        Acc = H.Emit._Add(OpSize::i64Bit, Acc, H.Emit._InlineConstant(1));
      }
      H.Emit._StoreContext(OpSize::i128Bit, RegClass::FPR, X1, AVXHi1);
      H.StoreGPR(FEXCore::X86State::REG_RAX, Acc);

      H.RunRA();
      const auto C = H.CountOps();
      if (Intervening == 8) {
        REQUIRE(C.StoreCtxPairs == 1);
        REQUIRE(C.StoreCtx == 0);
      } else {
        REQUIRE(C.StoreCtxPairs == 0);
        REQUIRE(C.StoreCtx == 2);
      }
    }
  }
}

TEST_CASE("RaWindowedMemCtxPair - Full JIT codegen and VIXL simulation verification") {
  SECTION("Interleaved Win64 64-bit GPR stack prologue & epilogue emit ldp/stp x and match exact values") {
    ExecEnv Env;
    fextl::vector<uint8_t> Code;
    // Prologue: 4 interleaved [rsp+off] 64-bit GPR stores with mov/add between them.
    EmitMovStore64(Code, 4, 0x20, 3); // mov [rsp+0x20], rbx
    EmitMovReg64(Code, 3, 1);         // mov rbx, rcx
    EmitMovStore64(Code, 4, 0x28, 5); // mov [rsp+0x28], rbp
    EmitMovReg64(Code, 5, 2);         // mov rbp, rdx
    EmitMovStore64(Code, 4, 0x30, 6); // mov [rsp+0x30], rsi
    EmitAddImm64(Code, 6, 17);        // add rsi, 17
    EmitMovStore64(Code, 4, 0x38, 7); // mov [rsp+0x38], rdi
    // Compute something with modified regs so none are dead.
    EmitAddReg64(Code, 0, 3); // add rax, rbx
    EmitAddReg64(Code, 0, 5); // add rax, rbp
    EmitAddReg64(Code, 0, 6); // add rax, rsi
    // Epilogue: 4 interleaved [rsp+off] 64-bit GPR loads (including PlaceAtSecond: read rbp before overwriting it).
    EmitMovLoad64(Code, 3, 4, 0x20); // mov rbx, [rsp+0x20]
    EmitXorReg64(Code, 0, 5);        // xor rax, rbp (reads old rbp!)
    EmitMovLoad64(Code, 5, 4, 0x28); // mov rbp, [rsp+0x28]
    EmitMovLoad64(Code, 6, 4, 0x30); // mov rsi, [rsp+0x30]
    EmitAddReg64(Code, 0, 6);        // add rax, rsi (reads new rsi!)
    EmitMovLoad64(Code, 7, 4, 0x38); // mov rdi, [rsp+0x38]
    Code.push_back(0xC3);            // ret

    const auto Stats = Env.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
    CHECK(Stats.StpX == 2);
    CHECK(Stats.StrX == 0);
    CHECK(Stats.LdpX == 2);
    // Note: ret also performs 1 ldr x from [rsp] if not paired.
    CHECK(Stats.LdrX <= 1);

    auto& State = Env.Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    State.gregs[FEXCore::X86State::REG_RAX] = 0x1000;
    State.gregs[FEXCore::X86State::REG_RCX] = 0x2222;
    State.gregs[FEXCore::X86State::REG_RDX] = 0x3333;
    State.gregs[FEXCore::X86State::REG_RBX] = 0xAAAA'BBBB'CCCC'DDDDULL;
    State.gregs[FEXCore::X86State::REG_RBP] = 0x1111'2222'3333'4444ULL;
    State.gregs[FEXCore::X86State::REG_RSI] = 0x5555'6666'7777'8888ULL;
    State.gregs[FEXCore::X86State::REG_RDI] = 0x9999'0000'AAAA'BBBBULL;

    const uint64_t SP = reinterpret_cast<uint64_t>(Env.DataMid());
    Env.RunGuest(Code, SP);

    uint64_t ExpectedRAX = 0x1000ULL + 0x2222ULL + 0x3333ULL + (0x5555'6666'7777'8888ULL + 17ULL);
    ExpectedRAX ^= 0x3333ULL;
    ExpectedRAX += 0x5555'6666'7777'8888ULL;
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == ExpectedRAX);
    CHECK(State.gregs[FEXCore::X86State::REG_RBX] == 0xAAAA'BBBB'CCCC'DDDDULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RBP] == 0x1111'2222'3333'4444ULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RSI] == 0x5555'6666'7777'8888ULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RDI] == 0x9999'0000'AAAA'BBBBULL);
  }

  SECTION("Interleaved Win64 32-bit GPR and 64/32-bit FPR stack frames emit ldp/stp w/d/s while interleaved 128-bit XMM stays str/ldr q") {
    ExecEnv Env;
    // 1) 32-bit GPR interleaved save/load (distinct offsets so LoadstoreElimination doesn't forward stores into loads)
    {
      fextl::vector<uint8_t> Code;
      EmitMovStore32(Code, 4, 0x20, 0); // mov [rsp+0x20], eax
      EmitAddImm64(Code, 8, 5);         // add r8, 5
      EmitMovStore32(Code, 4, 0x24, 1); // mov [rsp+0x24], ecx
      EmitMovLoad32(Code, 2, 4, 0x60);  // mov edx, [rsp+0x60]
      EmitAddImm64(Code, 8, 3);         // add r8, 3
      EmitMovLoad32(Code, 3, 4, 0x64);  // mov ebx, [rsp+0x64]
      Code.push_back(0xC3);

      const auto Stats = Env.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
      CHECK(Stats.StpW == 1);
      CHECK(Stats.StrW == 0);
      CHECK(Stats.LdpW == 1);
      CHECK(Stats.LdrW == 0);
    }

    // 2) 128-bit XMM interleaved prologue/epilogue MUST stay 16-byte str/ldr q even when SlowVectorPairLoads=false
    //    (x86-64 RSP is not guaranteed 32-byte aligned; unaligned/cacheline-splitting 32-byte stp/ldp q regresses Apple Silicon TSO)
    {
      fextl::vector<uint8_t> Code;
      // Exact Win64 XMM6-XMM13 interleaved stack save/restore shape at [rsp+0x10..0x80].
      for (int i = 0; i < 8; ++i) {
        EmitMovupsStore(Code, 4, 0x10 + i * 0x10, static_cast<uint8_t>(6 + i));
        EmitMovapsReg(Code, static_cast<uint8_t>(6 + i), static_cast<uint8_t>(i & 3));
      }
      // lfence prevents local store-to-load forwarding from eliding the reloads.
      Code.insert(Code.end(), {0x0F, 0xAE, 0xE8});
      for (int i = 0; i < 8; ++i) {
        EmitMovupsLoad(Code, static_cast<uint8_t>(6 + i), 4, 0x10 + i * 0x10);
        EmitMovapsReg(Code, static_cast<uint8_t>(i & 3), static_cast<uint8_t>(6 + i));
      }
      Code.push_back(0xC3);

      const auto Stats = Env.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
      CHECK(Stats.StpQ == 0);
      CHECK(Stats.StrQ == 8);
      CHECK(Stats.LdpQ == 0);
      CHECK(Stats.LdrQ == 8);
    }

    // 3) 64-bit movsd and 32-bit movss interleaved saves/loads
    {
      fextl::vector<uint8_t> Code;
      EmitMovsdStore(Code, 4, 0x20, 0);
      EmitAddImm64(Code, 8, 1);
      EmitMovsdStore(Code, 4, 0x28, 1);
      EmitMovssStore(Code, 4, 0x40, 2);
      EmitAddImm64(Code, 8, 2);
      EmitMovssStore(Code, 4, 0x44, 3);
      EmitMovsdLoad(Code, 4, 4, 0x60);
      EmitAddImm64(Code, 8, 3);
      EmitMovsdLoad(Code, 5, 4, 0x68);
      EmitMovssLoad(Code, 6, 4, 0x80);
      EmitAddImm64(Code, 8, 4);
      EmitMovssLoad(Code, 7, 4, 0x84);
      Code.push_back(0xC3);

      const auto Stats = Env.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
      CHECK(Stats.StpD == 1);
      CHECK(Stats.LdpD == 1);
      CHECK(Stats.StpS == 1);
      CHECK(Stats.LdpS == 1);
    }
  }

  SECTION("256-bit AVX2 vmovups [rdi], ymm0 pairs into stp q even on non-RSP base and executes accurately") {
    ExecEnv Env;
    fextl::vector<uint8_t> Code;
    EmitVmovupsStoreYmm(Code, 7, 0x00, 0); // vmovups [rdi+0x00], ymm0
    EmitVmovupsStoreYmm(Code, 7, 0x20, 1); // vmovups [rdi+0x20], ymm1
    EmitVmovupsLoadYmm(Code, 2, 7, 0x40);  // vmovups ymm2, [rdi+0x40]
    EmitVmovupsLoadYmm(Code, 3, 7, 0x60);  // vmovups ymm3, [rdi+0x60]
    Code.push_back(0xC3);

    const auto Stats = Env.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RDI);
    CHECK(Stats.StpQ == 2);
    CHECK(Stats.StrQ == 0);
    CHECK(Stats.LdpQ == 2);
    CHECK(Stats.LdrQ == 0);

    auto& State = Env.Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(&State.xmm, 0, sizeof(State.xmm));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));

    State.xmm.sse.data[0][0] = 0x1111'2222'3333'4444ULL;
    State.xmm.sse.data[0][1] = 0x5555'6666'7777'8888ULL;
    State.avx_high[0][0] = 0x9999'AAAA'BBBB'CCCCULL;
    State.avx_high[0][1] = 0xDDDD'EEEE'FFFF'0001ULL;
    State.xmm.sse.data[1][0] = 0x0123'4567'89AB'CDEFULL;
    State.xmm.sse.data[1][1] = 0xFEDC'BA98'7654'3210ULL;
    State.avx_high[1][0] = 0xCAFE'BABE'DEAD'BEEFULL;
    State.avx_high[1][1] = 0xFEED'FACE'1234'5678ULL;

    uint8_t* Buf = Env.DataMid() + 0x100;
    uint64_t* Buf64 = reinterpret_cast<uint64_t*>(Buf);
    std::memset(Buf, 0, 0x80);
    for (int i = 0; i < 8; ++i) {
      Buf64[8 + i] = 0xA500'0000'0000'0000ULL | (static_cast<uint64_t>(i + 1) * 0x1111'2222ULL);
    }
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Buf);
    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

    CHECK(Buf64[0] == State.xmm.sse.data[0][0]);
    CHECK(Buf64[1] == State.xmm.sse.data[0][1]);
    CHECK(Buf64[2] == State.avx_high[0][0]);
    CHECK(Buf64[3] == State.avx_high[0][1]);
    CHECK(Buf64[4] == State.xmm.sse.data[1][0]);
    CHECK(Buf64[5] == State.xmm.sse.data[1][1]);
    CHECK(Buf64[6] == State.avx_high[1][0]);
    CHECK(Buf64[7] == State.avx_high[1][1]);

    CHECK(State.xmm.sse.data[2][0] == Buf64[8]);
    CHECK(State.xmm.sse.data[2][1] == Buf64[9]);
    CHECK(State.avx_high[2][0] == Buf64[10]);
    CHECK(State.avx_high[2][1] == Buf64[11]);
    CHECK(State.xmm.sse.data[3][0] == Buf64[12]);
    CHECK(State.xmm.sse.data[3][1] == Buf64[13]);
    CHECK(State.avx_high[3][0] == Buf64[14]);
    CHECK(State.avx_high[3][1] == Buf64[15]);
  }

  SECTION("Interleaved AVX2 avx_high context burst emits LoadContextPair and StoreContextPair (ldp/stp q [x28])") {
    ExecEnv Env;
    fextl::vector<uint8_t> Code;
    // Two AVX2 ops writing adjacent avx_high[0], avx_high[1] and reading adjacent avx_high[2], avx_high[3]
    // interleaved with GPR ALU ops so loads/stores are non-adjacent in IR.
    EmitVpaddqYmm(Code, 0, 2, 4); // reads avx_high[2], avx_high[4], writes avx_high[0]
    EmitAddImm64(Code, 0, 1);
    EmitVpaddqYmm(Code, 1, 3, 5); // reads avx_high[3], avx_high[5], writes avx_high[1]
    EmitAddImm64(Code, 1, 2);
    EmitVpxorYmm(Code, 6, 0, 2);
    EmitVpxorYmm(Code, 7, 1, 3);
    Code.push_back(0xC3);

    const auto StateStats = Env.CompileAndCountState(Code);
    CHECK(StateStats.StpQ >= 2);
    CHECK(StateStats.LdpQ >= 1);

    auto& State = Env.Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(&State.xmm, 0, sizeof(State.xmm));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));

    for (uint64_t r = 0; r < 8; ++r) {
      State.xmm.sse.data[r][0] = 0x10000ULL * (r + 1) + 1;
      State.xmm.sse.data[r][1] = 0x10000ULL * (r + 1) + 2;
      State.avx_high[r][0] = 0x20000ULL * (r + 1) + 3;
      State.avx_high[r][1] = 0x20000ULL * (r + 1) + 4;
    }

    Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

    for (int lane = 0; lane < 2; ++lane) {
      const uint64_t Lo0 = (0x10000ULL * 3 + lane + 1) + (0x10000ULL * 5 + lane + 1);
      const uint64_t Hi0 = (0x20000ULL * 3 + lane + 3) + (0x20000ULL * 5 + lane + 3);
      const uint64_t Lo1 = (0x10000ULL * 4 + lane + 1) + (0x10000ULL * 6 + lane + 1);
      const uint64_t Hi1 = (0x20000ULL * 4 + lane + 3) + (0x20000ULL * 6 + lane + 3);
      CHECK(State.xmm.sse.data[0][lane] == Lo0);
      CHECK(State.avx_high[0][lane] == Hi0);
      CHECK(State.xmm.sse.data[1][lane] == Lo1);
      CHECK(State.avx_high[1][lane] == Hi1);
      CHECK(State.xmm.sse.data[6][lane] == (Lo0 ^ (0x10000ULL * 3 + lane + 1)));
      CHECK(State.avx_high[6][lane] == (Hi0 ^ (0x20000ULL * 3 + lane + 3)));
      CHECK(State.xmm.sse.data[7][lane] == (Lo1 ^ (0x10000ULL * 4 + lane + 1)));
      CHECK(State.avx_high[7][lane] == (Hi1 ^ (0x20000ULL * 4 + lane + 3)));
    }
  }

  SECTION("SlowVectorPairLoads=true disables RA 128-bit stp/ldp q on RSP and CpuState while keeping 64-bit GPR pairing") {
    // 1) Adjacent 128-bit XMM RSP stores/loads pair when SlowVectorPairLoads=false and stay 16-byte str/ldr q when SlowVectorPairLoads=true.
    {
      fextl::vector<uint8_t> Code;
      EmitMovupsStore(Code, 4, 0x20, 6);
      EmitMovupsStore(Code, 4, 0x30, 7);
      EmitMovupsLoad(Code, 8, 4, 0x60);
      EmitMovupsLoad(Code, 9, 4, 0x70);
      Code.push_back(0xC3);

      ExecEnv FastEnv(/*EnableTSO=*/false, /*SlowVectorPairLoads=*/false);
      const auto FastStats = FastEnv.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
      CHECK(FastStats.StpQ == 1);
      CHECK(FastStats.StrQ == 0);
      CHECK(FastStats.LdpQ == 1);
      CHECK(FastStats.LdrQ == 0);

      ExecEnv SlowEnv(/*EnableTSO=*/false, /*SlowVectorPairLoads=*/true);
      const auto SlowStats = SlowEnv.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
      CHECK(SlowStats.StpQ == 0);
      CHECK(SlowStats.StrQ == 2);
      CHECK(SlowStats.LdpQ == 0);
      CHECK(SlowStats.LdrQ == 2);
    }

    // 2) Interleaved 64-bit GPR RSP saves/loads still coalesce into stp/ldp x when SlowVectorPairLoads=true.
    {
      ExecEnv SlowEnv(/*EnableTSO=*/false, /*SlowVectorPairLoads=*/true);
      fextl::vector<uint8_t> Code;
      EmitMovStore64(Code, 4, 0x20, 3);
      EmitAddImm64(Code, 8, 1);
      EmitMovStore64(Code, 4, 0x28, 5);
      EmitMovLoad64(Code, 6, 4, 0x60);
      EmitAddImm64(Code, 8, 2);
      EmitMovLoad64(Code, 7, 4, 0x68);
      Code.push_back(0xC3);

      const auto Stats = SlowEnv.CompileAndCountForX86Reg(Code, FEXCore::X86State::REG_RSP);
      CHECK(Stats.StpX == 1);
      CHECK(Stats.StrX == 0);
      CHECK(Stats.LdpX == 1);
      CHECK(Stats.LdrX <= 1);
    }

    // 3) Interleaved AVX2 avx_high context burst emits no 128-bit ldp q [x28] when SlowVectorPairLoads=true and executes accurately.
    {
      ExecEnv SlowEnv(/*EnableTSO=*/false, /*SlowVectorPairLoads=*/true);
      fextl::vector<uint8_t> Code;
      EmitVpaddqYmm(Code, 0, 2, 4);
      EmitAddImm64(Code, 0, 1);
      EmitVpaddqYmm(Code, 1, 3, 5);
      EmitAddImm64(Code, 1, 2);
      EmitVpxorYmm(Code, 6, 0, 2);
      EmitVpxorYmm(Code, 7, 1, 3);
      Code.push_back(0xC3);

      const auto StateStats = SlowEnv.CompileAndCountState(Code);
      CHECK(StateStats.LdpQ == 0);
      CHECK(StateStats.LdrQ >= 4);

      auto& State = SlowEnv.Thread->CurrentFrame->State;
      std::memset(State.gregs, 0, sizeof(State.gregs));
      std::memset(&State.xmm, 0, sizeof(State.xmm));
      std::memset(State.avx_high, 0, sizeof(State.avx_high));
      for (uint64_t r = 0; r < 8; ++r) {
        State.xmm.sse.data[r][0] = 0x10000ULL * (r + 1) + 1;
        State.xmm.sse.data[r][1] = 0x10000ULL * (r + 1) + 2;
        State.avx_high[r][0] = 0x20000ULL * (r + 1) + 3;
        State.avx_high[r][1] = 0x20000ULL * (r + 1) + 4;
      }
      SlowEnv.RunGuest(Code, reinterpret_cast<uint64_t>(SlowEnv.DataMid()));
      for (int lane = 0; lane < 2; ++lane) {
        const uint64_t Hi0 = (0x20000ULL * 3 + lane + 3) + (0x20000ULL * 5 + lane + 3);
        const uint64_t Hi1 = (0x20000ULL * 4 + lane + 3) + (0x20000ULL * 6 + lane + 3);
        CHECK(State.avx_high[0][lane] == Hi0);
        CHECK(State.avx_high[1][lane] == Hi1);
      }
    }
  }
}

TEST_CASE("RaWindowedMemCtxPair - Randomized differential VIXL execution stress (200 cases)") {
  ExecEnv Env;

  uint64_t RngState = 0x72A5'9E37'79B9'7F4AULL;
  auto NextRng = [&]() -> uint64_t {
    uint64_t x = RngState;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    RngState = x;
    return x;
  };

  // Safe working GPRs (avoid RSP=4 and RDI=7 which holds non-stack buffer ptr).
  constexpr std::array<uint8_t, 8> WorkGPRs = {0, 1, 2, 3, 5, 6, 8, 9};
  constexpr uint8_t StackReg = 4; // RSP
  constexpr uint8_t BufReg = 7;   // RDI

  for (int Trial = 0; Trial < 200; ++Trial) {
    fextl::vector<uint8_t> Code;
    std::array<uint64_t, 16> RefGPR {};
    std::array<std::array<uint64_t, 4>, 16> RefYMM {}; // [0..1]=xmm, [2..3]=avx_high
    std::array<uint8_t, 256> RefStack {};
    std::array<uint8_t, 256> RefBuf {};

    for (uint8_t r : WorkGPRs) {
      RefGPR[r] = NextRng();
    }
    for (int r = 0; r < 16; ++r) {
      for (int l = 0; l < 4; ++l) {
        RefYMM[r][l] = NextRng();
      }
    }
    for (size_t i = 0; i < RefStack.size(); i += 8) {
      const uint64_t v = NextRng();
      std::memcpy(&RefStack[i], &v, 8);
      const uint64_t v2 = NextRng();
      std::memcpy(&RefBuf[i], &v2, 8);
    }

    const auto InitGPR = RefGPR;
    const auto InitYMM = RefYMM;
    const auto InitStack = RefStack;
    const auto InitBuf = RefBuf;

    auto ReadMem = [](const std::array<uint8_t, 256>& Mem, int32_t Off, void* Dst, size_t Sz) {
      std::memcpy(Dst, &Mem[static_cast<size_t>(Off)], Sz);
    };
    auto WriteMem = [](std::array<uint8_t, 256>& Mem, int32_t Off, const void* Src, size_t Sz) {
      std::memcpy(&Mem[static_cast<size_t>(Off)], Src, Sz);
    };

    const int NumOps = 18 + static_cast<int>(NextRng() % 18);
    int32_t LastStackSlot = 0x20;
    for (int k = 0; k < NumOps; ++k) {
      const uint64_t Choice = NextRng() % 12;
      if (Choice == 0 || Choice == 1) {
        // Ascending/random 64-bit GPR store to [rsp + slot]
        const int32_t Off = (Choice == 0 && LastStackSlot + 8 <= 0xE0) ? (LastStackSlot + 8) : static_cast<int32_t>(0x20 + (NextRng() % 12) * 8);
        LastStackSlot = Off;
        const uint8_t Src = WorkGPRs[NextRng() % WorkGPRs.size()];
        EmitMovStore64(Code, StackReg, Off, Src);
        WriteMem(RefStack, Off, &RefGPR[Src], 8);
      } else if (Choice == 2 || Choice == 3) {
        // Ascending/random 64-bit GPR load from [rsp + slot]
        const int32_t Off = (Choice == 2 && LastStackSlot + 8 <= 0xE0) ? (LastStackSlot + 8) : static_cast<int32_t>(0x20 + (NextRng() % 12) * 8);
        LastStackSlot = Off;
        const uint8_t Dst = WorkGPRs[NextRng() % WorkGPRs.size()];
        EmitMovLoad64(Code, Dst, StackReg, Off);
        ReadMem(RefStack, Off, &RefGPR[Dst], 8);
      } else if (Choice == 4) {
        // 32-bit GPR load/store to [rsp + slot]
        const int32_t Off = static_cast<int32_t>(0x20 + (NextRng() % 20) * 4);
        const uint8_t Reg = WorkGPRs[NextRng() % WorkGPRs.size()];
        if (NextRng() & 1) {
          EmitMovStore32(Code, StackReg, Off, Reg);
          const uint32_t V32 = static_cast<uint32_t>(RefGPR[Reg]);
          WriteMem(RefStack, Off, &V32, 4);
        } else {
          EmitMovLoad32(Code, Reg, StackReg, Off);
          uint32_t V32 {};
          ReadMem(RefStack, Off, &V32, 4);
          RefGPR[Reg] = V32;
        }
      } else if (Choice == 5 || Choice == 6) {
        // GPR ALU / mov (frequently interleaved between stack ops!)
        const uint8_t Dst = WorkGPRs[NextRng() % WorkGPRs.size()];
        const uint8_t Src = WorkGPRs[NextRng() % WorkGPRs.size()];
        const uint64_t Alu = NextRng() % 3;
        if (Alu == 0) {
          EmitAddReg64(Code, Dst, Src);
          RefGPR[Dst] += RefGPR[Src];
        } else if (Alu == 1) {
          EmitXorReg64(Code, Dst, Src);
          RefGPR[Dst] ^= RefGPR[Src];
        } else {
          const int8_t Imm = static_cast<int8_t>((NextRng() % 63) - 31);
          EmitAddImm64(Code, Dst, Imm);
          RefGPR[Dst] += static_cast<uint64_t>(static_cast<int64_t>(Imm));
        }
      } else if (Choice == 7) {
        // 128-bit XMM store/load on [rsp + aligned]
        const int32_t Off = static_cast<int32_t>(0x20 + (NextRng() % 6) * 16);
        const uint8_t Xmm = static_cast<uint8_t>(NextRng() % 8);
        if (NextRng() & 1) {
          EmitMovupsStore(Code, StackReg, Off, Xmm);
          WriteMem(RefStack, Off, &RefYMM[Xmm][0], 16);
        } else {
          EmitMovupsLoad(Code, Xmm, StackReg, Off);
          ReadMem(RefStack, Off, &RefYMM[Xmm][0], 16);
        }
      } else if (Choice == 8 || Choice == 9) {
        // 256-bit AVX2 vpaddq / vpxor (exercises avx_high CtxPairWindow!)
        const uint8_t Dst = static_cast<uint8_t>(NextRng() % 8);
        const uint8_t S1 = static_cast<uint8_t>(NextRng() % 8);
        const uint8_t S2 = static_cast<uint8_t>(NextRng() % 8);
        if (Choice == 8) {
          EmitVpaddqYmm(Code, Dst, S1, S2);
          for (int l = 0; l < 4; ++l) {
            RefYMM[Dst][l] = RefYMM[S1][l] + RefYMM[S2][l];
          }
        } else {
          EmitVpxorYmm(Code, Dst, S1, S2);
          for (int l = 0; l < 4; ++l) {
            RefYMM[Dst][l] = RefYMM[S1][l] ^ RefYMM[S2][l];
          }
        }
      } else if (Choice == 10) {
        // 256-bit AVX2 store/load on non-RSP buffer [rdi + aligned]
        const int32_t Off = static_cast<int32_t>((NextRng() % 4) * 32);
        const uint8_t Ymm = static_cast<uint8_t>(NextRng() % 8);
        if (NextRng() & 1) {
          EmitVmovupsStoreYmm(Code, BufReg, Off, Ymm);
          WriteMem(RefBuf, Off, &RefYMM[Ymm][0], 32);
        } else {
          EmitVmovupsLoadYmm(Code, Ymm, BufReg, Off);
          ReadMem(RefBuf, Off, &RefYMM[Ymm][0], 32);
        }
      } else {
        // Non-RSP 64-bit load/store on [rdi + off] (tests TSO/alias barrier clearing MemPairWindow!)
        const int32_t Off = static_cast<int32_t>((NextRng() % 8) * 8);
        const uint8_t Reg = WorkGPRs[NextRng() % WorkGPRs.size()];
        if (NextRng() & 1) {
          EmitMovStore64(Code, BufReg, Off, Reg);
          WriteMem(RefBuf, Off, &RefGPR[Reg], 8);
        } else {
          EmitMovLoad64(Code, Reg, BufReg, Off);
          ReadMem(RefBuf, Off, &RefGPR[Reg], 8);
        }
      }
    }
    Code.push_back(0xC3); // ret

    auto& State = Env.Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    std::memset(&State.xmm, 0, sizeof(State.xmm));
    std::memset(State.avx_high, 0, sizeof(State.avx_high));

    uint8_t* StackMem = Env.DataMid();
    uint8_t* BufMem = Env.DataMid() + 0x200;
    std::memcpy(StackMem, InitStack.data(), InitStack.size());
    std::memcpy(BufMem, InitBuf.data(), InitBuf.size());

    for (uint8_t r : WorkGPRs) {
      State.gregs[r] = InitGPR[r];
    }
    State.gregs[BufReg] = reinterpret_cast<uint64_t>(BufMem);
    for (int r = 0; r < 16; ++r) {
      State.xmm.sse.data[r][0] = InitYMM[r][0];
      State.xmm.sse.data[r][1] = InitYMM[r][1];
      State.avx_high[r][0] = InitYMM[r][2];
      State.avx_high[r][1] = InitYMM[r][3];
    }

    Env.RunGuest(Code, reinterpret_cast<uint64_t>(StackMem));

    for (uint8_t r : WorkGPRs) {
      REQUIRE(State.gregs[r] == RefGPR[r]);
    }
    for (int r = 0; r < 8; ++r) {
      REQUIRE(State.xmm.sse.data[r][0] == RefYMM[r][0]);
      REQUIRE(State.xmm.sse.data[r][1] == RefYMM[r][1]);
      REQUIRE(State.avx_high[r][0] == RefYMM[r][2]);
      REQUIRE(State.avx_high[r][1] == RefYMM[r][3]);
    }
    // Check stack bytes [0x20..0xFF] (bytes [0..7] hold StopRIP) and buffer bytes [0..0xFF].
    REQUIRE(std::memcmp(StackMem + 0x20, RefStack.data() + 0x20, RefStack.size() - 0x20) == 0);
    REQUIRE(std::memcmp(BufMem, RefBuf.data(), RefBuf.size()) == 0);
  }
}
