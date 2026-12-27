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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sys/mman.h>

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

  // Load/Store register (unsigned offset, unscaled imm, pre/post, reg offset, LDAPR).
  if ((W & 0x3B000000U) == 0x39000000U || (W & 0x3B000000U) == 0x38000000U) {
    const uint32_t V = (W >> 26) & 1U;
    const uint32_t Opc = (W >> 22) & 3U;
    const uint32_t Size = (W >> 30) & 3U;
    if (V == 0) {
      return Opc != 0 && !(Size == 3 && Opc == 2);
    }
    return Opc == 1 || (Size == 0 && Opc == 3);
  }

  // RCPC2 LDAPUR* (size 011001 opc 0 imm9 00 Rn Rt).
  if ((W & 0x3F200C00U) == 0x19000000U) {
    const uint32_t Opc = (W >> 22) & 3U;
    return Opc != 0;
  }

  // Load/Store pair (LDP / LDNP / LDPSW).
  if ((W & 0x3A000000U) == 0x28000000U) {
    return (W & 0x00400000U) != 0;
  }

  // Load-exclusive / Load-acquire (LDAR* / LDXR* / LDAXR*).
  if ((W & 0x3F400000U) == 0x08400000U) {
    return true;
  }

  // AdvSIMD LD1/LD2/LD3/LD4 / LD1R.
  if ((W & 0xBFFF0000U) == 0x0C400000U || (W & 0xBFE00000U) == 0x0D400000U) {
    return true;
  }

  return false;
}

struct CompileStats {
  size_t TotalInsns {0};
  size_t GuestLoads {0};
  size_t BaseLoads {0};
};

void* MapLow32BitMemory(size_t Size) {
  int HintFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_32BIT
  HintFlags |= MAP_32BIT;
#endif
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x1000'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
        return FixedPtr;
      }
      munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, HintFlags, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
      return Ptr;
    }
    munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct CrossClassEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  bool Is64Bit {true};
  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 4;
  uint64_t SentinelStopRIP {0};

  explicit CrossClassEnv(bool Is64BitMode = true, bool EnableAFP = false, bool EnableSoftwareTSO = false)
    : Is64Bit(Is64BitMode) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64BitMode ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, EnableSoftwareTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, EnableSoftwareTSO ? "1" : "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = EnableAFP;
    HostFeatures.SupportsRPRES = EnableAFP;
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
    CSGDT->L = Is64BitMode ? 1 : 0;
    CSGDT->D = Is64BitMode ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    if (Is64BitMode) {
      Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;
    } else {
      Mem = static_cast<uint8_t*>(MapLow32BitMemory(TotalMemSize));
      REQUIRE(Mem != MAP_FAILED);
      REQUIRE(reinterpret_cast<uint64_t>(Mem) + TotalMemSize <= 0x1'0000'0000ULL);
      SentinelStopRIP = 0x1FFF'0000ULL;
    }
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 3);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~CrossClassEnv() {
    if (Mem && Mem != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(Mem, TotalMemSize);
      } else {
        munmap(Mem, TotalMemSize);
      }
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

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }

  uint8_t* DataMid() const {
    return Mem + PageSize * 2;
  }

  CompileStats CompileAndInspect(const fextl::vector<uint8_t>& Bytes, uint8_t X86BaseReg = FEXCore::X86State::REG_RDI) {
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP(), 256, false, false);
    auto Res = Impl()->CompileCode(Thread, CodeRIP(), 256);
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    const uint8_t ArmBase = SigCfg.SRAGPRMapping[X86BaseReg];

    CompileStats Stats {};
    for (const uint32_t W : InstructionsUntilExit(Res.CompiledCode, CodeRIP())) {
      ++Stats.TotalInsns;
      uint8_t Rn = 0;
      if (IsArm64MemoryLoad(W, Rn)) {
        if (Rn != 28 && Rn != 31) {
          ++Stats.GuestLoads;
          if (Rn == ArmBase) {
            ++Stats.BaseLoads;
          }
        }
      }
    }
    return Stats;
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t BasePtr) {
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    auto* Frame = Thread->CurrentFrame;
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(BasePtr) = SentinelStopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(BasePtr) = static_cast<uint32_t>(SentinelStopRIP);
    }
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = BasePtr;
    Frame->State.gregs[FEXCore::X86State::REG_RBP] = BasePtr;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = BasePtr;
    Frame->State.rip = CodeRIP();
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

void StoreGPR(IREmitter& IREmit, uint8_t Reg, Ref Value) {
  Ref Store = IREmit._StoreRegister(Value, OpSize::i64Bit);
  Store->Reg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
}

void StoreFPR(IREmitter& IREmit, uint8_t Reg, Ref Value, OpSize Size = OpSize::i128Bit) {
  Ref Store = IREmit._StoreRegister(Value, Size);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, Reg).Raw;
}

Ref LoadGPR(IREmitter& IREmit, uint8_t Reg) {
  return IREmit._LoadRegister(Reg, RegClass::GPR, OpSize::i64Bit);
}

Ref LoadFPR(IREmitter& IREmit, uint8_t Reg, OpSize Size = OpSize::i128Bit) {
  return IREmit._LoadRegister(Reg, RegClass::FPR, Size);
}

template<typename Fn>
IRPassResult RunIRPass(Fn&& Build, bool SupportsSVE256 = false, bool SupportsAFP = false, bool RunRA = false, uint32_t DynamicGPRs = 6,
                       uint32_t DynamicFPRs = 14) {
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
    RAPass->AddRegisters(RegClass::GPR, DynamicGPRs);
    RAPass->AddRegisters(RegClass::GPRFixed, 16);
    RAPass->AddRegisters(RegClass::FPR, DynamicFPRs);
    RAPass->AddRegisters(RegClass::FPRFixed, 16);
    RAPass->SetNumPairRegs(0);
    RAPass->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);
    Result.SpillSlots = IREmit.ViewIR().GetHeader()->SpillSlots;
  }

  return Result;
}
} // namespace

TEST_CASE("LocalMemoryForwardingCrossClass - GPR to FPR forwarding") {
  SECTION("Forwards 64b/32b reg, +0/+4 sub-width, zero const, and single-insn const with strict upper-lane zeroing") {
    // mov [rdi+0x20], rax; movsd xmm0, [rdi+0x20]
    // mov [rdi+0x30], ebx; movss xmm1, [rdi+0x30]
    // movss xmm2, [rdi+0x24]
    // mov qword [rdi+0x40], 0; movsd xmm3, [rdi+0x40]
    // mov dword [rdi+0x48], 0x3f800000; movss xmm4, [rdi+0x48]
    // movss xmm5, [rdi+0x20]; ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x89, 0x47, 0x20, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0x89, 0x5F, 0x30, 0xF3, 0x0F, 0x10, 0x4F, 0x30, 0xF3,
      0x0F, 0x10, 0x57, 0x24, 0x48, 0xC7, 0x47, 0x40, 0x00, 0x00, 0x00, 0x00, 0xF2, 0x0F, 0x10, 0x5F, 0x40, 0xC7,
      0x47, 0x48, 0x00, 0x00, 0x80, 0x3F, 0xF3, 0x0F, 0x10, 0x67, 0x48, 0xF3, 0x0F, 0x10, 0x6F, 0x20, 0xC3,
    };

    for (bool EnableAFP : {false, true}) {
      CAPTURE(EnableAFP);
      CrossClassEnv Env(/*Is64BitMode=*/true, EnableAFP);
      CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 0);

#ifdef VIXL_SIMULATOR
      if (!EnableAFP) {
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x8877'6655'4433'2211ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0xDEAD'BEEF'99AA'BBCCULL;
        for (int r = 0; r <= 5; ++r) {
          Frame->State.xmm.sse.data[r][0] = ~0ULL;
          Frame->State.xmm.sse.data[r][1] = ~0ULL;
        }

        Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

        CHECK(Frame->State.xmm.sse.data[0][0] == 0x8877'6655'4433'2211ULL);
        CHECK(Frame->State.xmm.sse.data[0][1] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[1][0] == 0x0000'0000'99AA'BBCCULL);
        CHECK(Frame->State.xmm.sse.data[1][1] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[2][0] == 0x0000'0000'8877'6655ULL);
        CHECK(Frame->State.xmm.sse.data[2][1] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[3][0] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[3][1] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[4][0] == 0x0000'0000'3F80'0000ULL);
        CHECK(Frame->State.xmm.sse.data[4][1] == 0ULL);
        CHECK(Frame->State.xmm.sse.data[5][0] == 0x0000'0000'4433'2211ULL);
        CHECK(Frame->State.xmm.sse.data[5][1] == 0ULL);
      }
#endif
    }
  }
}

TEST_CASE("LocalMemoryForwardingCrossClass - FPR to GPR forwarding") {
  SECTION("Forwards 8/16/32/64-bit unsigned and signed loads at aligned offsets, declines unaligned") {
    // movups [rdi+0x20], xmm0
    // mov rax, [rdi+0x20]; mov rbx, [rdi+0x28]; mov ecx, [rdi+0x24]; mov edx, [rdi+0x2c]
    // movzx r8d, word [rdi+0x26]; movzx r9d, byte [rdi+0x2b]
    // movsx r10, byte [rdi+0x2b]; movsx r11, word [rdi+0x26]
    // movsxd r12, dword [rdi+0x24]; movsx r13d, word [rdi+0x26]; ret
    const fextl::vector<uint8_t> Code {
      0x0F, 0x11, 0x47, 0x20, 0x48, 0x8B, 0x47, 0x20, 0x48, 0x8B, 0x5F, 0x28, 0x8B, 0x4F, 0x24, 0x8B,
      0x57, 0x2C, 0x44, 0x0F, 0xB7, 0x47, 0x26, 0x44, 0x0F, 0xB6, 0x4F, 0x2B, 0x4C, 0x0F, 0xBE, 0x57,
      0x2B, 0x4C, 0x0F, 0xBF, 0x5F, 0x26, 0x4C, 0x63, 0x67, 0x24, 0x44, 0x0F, 0xBF, 0x6F, 0x26, 0xC3,
    };
    // Scalar FPR stores -> equal-width GPR loads:
    // movsd [rdi+0x20], xmm0; mov rax, [rdi+0x20]; movss [rdi+0x30], xmm1; mov ebx, [rdi+0x30]; ret
    const fextl::vector<uint8_t> ScalarCode {
      0xF2, 0x0F, 0x11, 0x47, 0x20, 0x48, 0x8B, 0x47, 0x20, 0xF3, 0x0F, 0x11, 0x4F, 0x30, 0x8B, 0x5F, 0x30, 0xC3,
    };
    // Zero-known FPR store -> GPR loads fold to zero:
    // pxor xmm0, xmm0; movups [rdi+0x20], xmm0; mov rax, [rdi+0x28]; mov ebx, [rdi+0x24]; ret
    const fextl::vector<uint8_t> ZeroFprCode {
      0x66, 0x0F, 0xEF, 0xC0, 0x0F, 0x11, 0x47, 0x20, 0x48, 0x8B, 0x47, 0x28, 0x8B, 0x5F, 0x24, 0xC3,
    };
    // Unaligned: movups [rdi+0x20], xmm0; mov eax, [rdi+0x22]; ret
    const fextl::vector<uint8_t> UnalignedCode {
      0x0F, 0x11, 0x47, 0x20, 0x8B, 0x47, 0x22, 0xC3,
    };

#ifdef VIXL_SIMULATOR
    constexpr uint64_t Lo = 0x8877'6655'4433'2211ULL;
    constexpr uint64_t Hi = 0x01FF'EEDD'CCBB'AA99ULL;
#endif

    {
      CrossClassEnv Env;
      CHECK(Env.CompileAndInspect(Code, FEXCore::X86State::REG_RDI).BaseLoads == 0);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env.Thread->CurrentFrame;
      // Bytes [0..7]: 11 22 33 44 55 66 77 88  -> word@6 = 0x8877 (negative), dword@4 = 0x88776655 (negative)
      // Bytes [8..15]: 99 AA BB CC DD EE FF 01 -> byte@11 = 0xCC (negative), dword@12 = 0x01FFEEDD
      Frame->State.xmm.sse.data[0][0] = Lo;
      Frame->State.xmm.sse.data[0][1] = Hi;

      Env.RunGuest(Code, reinterpret_cast<uint64_t>(Env.DataMid()));

      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == Lo);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == Hi);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0x0000'0000'8877'6655ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 0x0000'0000'01FF'EEDDULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R8] == 0x0000'0000'0000'8877ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R9] == 0x0000'0000'0000'00CCULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R10] == 0xFFFF'FFFF'FFFF'FFCCULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R11] == 0xFFFF'FFFF'FFFF'8877ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R12] == 0xFFFF'FFFF'8877'6655ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_R13] == 0x0000'0000'FFFF'8877ULL);
#endif
    }

    {
      CrossClassEnv Env;
      CHECK(Env.CompileAndInspect(ScalarCode, FEXCore::X86State::REG_RDI).BaseLoads == 0);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.xmm.sse.data[0][0] = Lo;
      Frame->State.xmm.sse.data[0][1] = ~0ULL;
      Frame->State.xmm.sse.data[1][0] = 0xDEAD'BEEF'3F80'0000ULL;
      Frame->State.xmm.sse.data[1][1] = ~0ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = ~0ULL;
      Env.RunGuest(ScalarCode, reinterpret_cast<uint64_t>(Env.DataMid()));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == Lo);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0x0000'0000'3F80'0000ULL);
#endif
    }

    {
      CrossClassEnv Env;
      CHECK(Env.CompileAndInspect(ZeroFprCode, FEXCore::X86State::REG_RDI).BaseLoads == 0);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.xmm.sse.data[0][0] = ~0ULL;
      Frame->State.xmm.sse.data[0][1] = ~0ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = ~0ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = ~0ULL;
      Env.RunGuest(ZeroFprCode, reinterpret_cast<uint64_t>(Env.DataMid()));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0ULL);
#endif
    }

    {
      CrossClassEnv Env;
      CHECK(Env.CompileAndInspect(UnalignedCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.xmm.sse.data[0][0] = Lo;
      Frame->State.xmm.sse.data[0][1] = Hi;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      Env.RunGuest(UnalignedCode, reinterpret_cast<uint64_t>(Env.DataMid()));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0000'0000'6655'4433ULL);
#endif
    }
  }
}

TEST_CASE("LocalMemoryForwardingCrossClass - Cross-block, aliasing, TSO, and 32-bit wraparound safety") {
  SECTION("Cross-block single-pred cross-class forward succeeds; diamond clobber and seqlock block forwarding") {
    // mov [rdi+0x20], r14; test rcx, rcx; jz +5; movsd xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> CrossBlockGprToFpr {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x05, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };
    // movups [rdi+0x20], xmm0; test rcx, rcx; jz +4; mov rax, [rdi+0x28]; ret
    const fextl::vector<uint8_t> CrossBlockFprToGpr {
      0x0F, 0x11, 0x47, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x04, 0x48, 0x8B, 0x47, 0x28, 0xC3,
    };
    // mov [rdi+0x20], r14; test rcx, rcx; jz .alias; add r8, 1; jmp .join; .alias: mov [rsi+0x20], r13; .join: movsd xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> DiamondClobberCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x06, 0x49, 0x83, 0xC0, 0x01,
      0xEB, 0x04, 0x4C, 0x89, 0x6E, 0x20, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };
    // mov [rdi+0x20], r14; test rcx, rcx; jz .ld; add r8, 1; jmp .join; .ld: mov r9, [rdi+0x60]; .join: movsd xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> DiamondSeqlockCode {
      0x4C, 0x89, 0x77, 0x20, 0x48, 0x85, 0xC9, 0x74, 0x06, 0x49, 0x83, 0xC0, 0x01,
      0xEB, 0x04, 0x4C, 0x8B, 0x4F, 0x60, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };

    CrossClassEnv Env;
    CHECK(Env.CompileAndInspect(CrossBlockGprToFpr, FEXCore::X86State::REG_RDI).BaseLoads == 0);
    CHECK(Env.CompileAndInspect(CrossBlockFprToGpr, FEXCore::X86State::REG_RDI).BaseLoads == 0);
    CHECK(Env.CompileAndInspect(DiamondClobberCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(DiamondSeqlockCode, FEXCore::X86State::REG_RDI).BaseLoads == 2);

#ifdef VIXL_SIMULATOR
    {
      CrossClassEnv RunEnv;
      auto* Frame = RunEnv.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_R14] = 0x1111'2222'3333'4444ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
      Frame->State.xmm.sse.data[0][0] = ~0ULL;
      Frame->State.xmm.sse.data[0][1] = ~0ULL;
      RunEnv.RunGuest(CrossBlockGprToFpr, reinterpret_cast<uint64_t>(RunEnv.DataMid()));
      CHECK(Frame->State.xmm.sse.data[0][0] == 0x1111'2222'3333'4444ULL);
      CHECK(Frame->State.xmm.sse.data[0][1] == 0ULL);
    }

    {
      CrossClassEnv RunEnv;
      auto* Frame = RunEnv.Thread->CurrentFrame;
      Frame->State.xmm.sse.data[0][0] = 0x1111'2222'3333'4444ULL;
      Frame->State.xmm.sse.data[0][1] = 0x5555'6666'7777'8888ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 1;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
      RunEnv.RunGuest(CrossBlockFprToGpr, reinterpret_cast<uint64_t>(RunEnv.DataMid()));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x5555'6666'7777'8888ULL);
    }

    {
      CrossClassEnv ClobberEnv;
      uint8_t* ClobberBase = ClobberEnv.DataMid();
      auto* CFrame = ClobberEnv.Thread->CurrentFrame;
      CFrame->State.gregs[FEXCore::X86State::REG_R14] = 0xAAAA'AAAA'AAAA'AAAAULL;
      CFrame->State.gregs[FEXCore::X86State::REG_R13] = 0xCCCC'CCCC'CCCC'CCCCULL;
      CFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(ClobberBase);
      CFrame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
      CFrame->State.xmm.sse.data[0][0] = ~0ULL;
      CFrame->State.xmm.sse.data[0][1] = ~0ULL;
      ClobberEnv.RunGuest(DiamondClobberCode, reinterpret_cast<uint64_t>(ClobberBase));
      CHECK(CFrame->State.xmm.sse.data[0][0] == 0xCCCC'CCCC'CCCC'CCCCULL);
      CHECK(CFrame->State.xmm.sse.data[0][1] == 0ULL);
    }
#endif
  }

  SECTION("Partial byte overwrite invalidates cross-class entry; software TSO forwards TSO and blocks across intervening load") {
    // mov [rdi+0x20], rax; mov byte [rdi+0x21], 0xff; movsd xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> PartialOverwriteCode {
      0x48, 0x89, 0x47, 0x20, 0xC6, 0x47, 0x21, 0xFF, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };
    // mov [rdi+0x20], rax; movsd xmm0, [rdi+0x20]; movups [rdi+0x30], xmm1; mov rbx, [rdi+0x38]; ret
    const fextl::vector<uint8_t> TsoCrossOkCode {
      0x48, 0x89, 0x47, 0x20, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0x0F, 0x11, 0x4F, 0x30, 0x48, 0x8B, 0x5F, 0x38, 0xC3,
    };
    // mov [rdi+0x20], rax; mov r9, [rdi+0x60]; movsd xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> TsoInterveningLoadCode {
      0x48, 0x89, 0x47, 0x20, 0x4C, 0x8B, 0x4F, 0x60, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };

    {
      CrossClassEnv Env;
      CHECK(Env.CompileAndInspect(PartialOverwriteCode, FEXCore::X86State::REG_RDI).BaseLoads == 1);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1122'3344'5566'7788ULL;
      Frame->State.xmm.sse.data[0][0] = ~0ULL;
      Frame->State.xmm.sse.data[0][1] = ~0ULL;
      Env.RunGuest(PartialOverwriteCode, reinterpret_cast<uint64_t>(Env.DataMid()));
      CHECK(Frame->State.xmm.sse.data[0][0] == 0x1122'3344'5566'FF88ULL);
      CHECK(Frame->State.xmm.sse.data[0][1] == 0ULL);
#endif
    }

    {
      CrossClassEnv TsoEnv(/*Is64BitMode=*/true, /*EnableAFP=*/false, /*EnableSoftwareTSO=*/true);
      CHECK(TsoEnv.CompileAndInspect(TsoCrossOkCode, FEXCore::X86State::REG_RDI).BaseLoads == 0);
      CHECK(TsoEnv.CompileAndInspect(TsoInterveningLoadCode, FEXCore::X86State::REG_RDI).BaseLoads == 2);
#ifdef VIXL_SIMULATOR
      auto* Frame = TsoEnv.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DEF0ULL;
      Frame->State.xmm.sse.data[1][0] = 0x1111'2222'3333'4444ULL;
      Frame->State.xmm.sse.data[1][1] = 0x0FED'CBA9'8765'4321ULL;
      Frame->State.xmm.sse.data[0][0] = ~0ULL;
      Frame->State.xmm.sse.data[0][1] = ~0ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
      TsoEnv.RunGuest(TsoCrossOkCode, reinterpret_cast<uint64_t>(TsoEnv.DataMid()));
      CHECK(Frame->State.xmm.sse.data[0][0] == 0x1234'5678'9ABC'DEF0ULL);
      CHECK(Frame->State.xmm.sse.data[0][1] == 0ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0x0FED'CBA9'8765'4321ULL);
#endif
    }
  }

  SECTION("32-bit wrapped addressing rejects non-zero offset cross-class, permits zero-offset cross-class") {
    // 32-bit wrapped large disp (-0x200) with non-zero offset (+4):
    //   movups [edi-0x200], xmm0; mov eax, [edi-0x1fc]; ret
    const fextl::vector<uint8_t> WrapNonZeroCode {
      0x0F, 0x11, 0x87, 0x00, 0xFE, 0xFF, 0xFF, 0x8B, 0x87, 0x04, 0xFE, 0xFF, 0xFF, 0xC3,
    };
    // 32-bit wrapped large disp at ByteDelta == 0:
    //   mov [edi-0x200], eax; movss xmm3, [edi-0x200]; movups [edi-0x220], xmm0; mov ebx, [edi-0x220]; ret
    const fextl::vector<uint8_t> ZeroOffsetCrossCode {
      0x89, 0x87, 0x00, 0xFE, 0xFF, 0xFF, 0xF3, 0x0F, 0x10, 0x9F, 0x00, 0xFE, 0xFF, 0xFF,
      0x0F, 0x11, 0x87, 0xE0, 0xFD, 0xFF, 0xFF, 0x8B, 0x9F, 0xE0, 0xFD, 0xFF, 0xFF, 0xC3,
    };

    {
      CrossClassEnv Env32(/*Is64BitMode=*/false);
      // mov eax, [edi-0x1fc] stays a load + 2 ret loads (guest esp pop + callret stack) = 3 guest loads.
      CHECK(Env32.CompileAndInspect(WrapNonZeroCode, FEXCore::X86State::REG_RDI).GuestLoads == 3);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env32.Thread->CurrentFrame;
      Frame->State.xmm.sse.data[0][0] = 0x4040'0000'3F80'0000ULL;
      Frame->State.xmm.sse.data[0][1] = 0x1122'3344'5566'7788ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;

      Env32.RunGuest(WrapNonZeroCode, reinterpret_cast<uint64_t>(Env32.DataMid()));
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0000'0000'4040'0000ULL);
#endif
    }

    {
      CrossClassEnv Env32(/*Is64BitMode=*/false);
      // Both zero-offset wrapped cross-class loads forward: only the 2 ret loads remain.
      CHECK(Env32.CompileAndInspect(ZeroOffsetCrossCode, FEXCore::X86State::REG_RDI).GuestLoads == 2);
#ifdef VIXL_SIMULATOR
      auto* Frame = Env32.Thread->CurrentFrame;
      Frame->State.xmm.sse.data[0][0] = 0x4040'0000'3F80'0000ULL;
      Frame->State.xmm.sse.data[0][1] = 0x1122'3344'5566'7788ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678ULL;
      Frame->State.xmm.sse.data[3][0] = ~0ULL;
      Frame->State.xmm.sse.data[3][1] = ~0ULL;
      Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;

      Env32.RunGuest(ZeroOffsetCrossCode, reinterpret_cast<uint64_t>(Env32.DataMid()));
      CHECK(Frame->State.xmm.sse.data[3][0] == 0x0000'0000'1234'5678ULL);
      CHECK(Frame->State.xmm.sse.data[3][1] == 0ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0x0000'0000'3F80'0000ULL);
#endif
    }
  }
}

TEST_CASE("LocalMemoryForwardingCrossClass - Regression guards against sub-vector FPR and narrow-pair STLF synthesis") {
  SECTION("Sub-vector non-zero offset FPR -> FPR loads stay memory loads") {
    // movups [rdi+0x20], xmm0; movss xmm1, [rdi+0x24]; movsd xmm2, [rdi+0x28]; ret
    const fextl::vector<uint8_t> SubvecFpr {
      0x0F, 0x11, 0x47, 0x20, 0xF3, 0x0F, 0x10, 0x4F, 0x24, 0xF2, 0x0F, 0x10, 0x57, 0x28, 0xC3,
    };
    CrossClassEnv Env;
    CHECK(Env.CompileAndInspect(SubvecFpr, FEXCore::X86State::REG_RDI).BaseLoads == 2);
  }

  SECTION("Narrow-pair stores to wide loads (2x32G->64G/64F, 2x64F->128F, 2x64G->128F, 2x32F->64F/64G) stay memory loads") {
    // 2x32b GPR -> 64b GPR: mov [rdi+0x20], eax; mov [rdi+0x24], edx; mov rbx, [rdi+0x20]; ret
    const fextl::vector<uint8_t> Pair2x32G64G {
      0x89, 0x47, 0x20, 0x89, 0x57, 0x24, 0x48, 0x8B, 0x5F, 0x20, 0xC3,
    };
    // 2x32b GPR -> 64b FPR: mov [rdi+0x20], eax; mov [rdi+0x24], edx; movsd xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> Pair2x32G64F {
      0x89, 0x47, 0x20, 0x89, 0x57, 0x24, 0xF2, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };
    // 2x64b FPR -> 128b FPR: movsd [rdi+0x20], xmm0; movsd [rdi+0x28], xmm1; movups xmm2, [rdi+0x20]; ret
    const fextl::vector<uint8_t> Pair2x64F128F {
      0xF2, 0x0F, 0x11, 0x47, 0x20, 0xF2, 0x0F, 0x11, 0x4F, 0x28, 0x0F, 0x10, 0x57, 0x20, 0xC3,
    };
    // 2x64b GPR -> 128b FPR: mov [rdi+0x20], rax; mov [rdi+0x28], rdx; movups xmm0, [rdi+0x20]; ret
    const fextl::vector<uint8_t> Pair2x64G128F {
      0x48, 0x89, 0x47, 0x20, 0x48, 0x89, 0x57, 0x28, 0x0F, 0x10, 0x47, 0x20, 0xC3,
    };
    // 2x32b FPR -> 64b FPR + 64b GPR: movss [rdi+0x20], xmm0; movss [rdi+0x24], xmm1; movsd xmm2, [rdi+0x20]; mov rax, [rdi+0x20]; ret
    const fextl::vector<uint8_t> Pair2x32F64 {
      0xF3, 0x0F, 0x11, 0x47, 0x20, 0xF3, 0x0F, 0x11, 0x4F, 0x24, 0xF2, 0x0F, 0x10, 0x57, 0x20, 0x48, 0x8B, 0x47, 0x20, 0xC3,
    };

    CrossClassEnv Env;
    CHECK(Env.CompileAndInspect(Pair2x32G64G, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(Pair2x32G64F, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(Pair2x64F128F, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    CHECK(Env.CompileAndInspect(Pair2x64G128F, FEXCore::X86State::REG_RDI).BaseLoads == 1);
    // Note: movsd xmm2, [rdi+0x20] stays a load and populates cache with 64b FPR entry,
    // which then validly forwards cross-class into mov rax, [rdi+0x20] -> 1 base load total.
    CHECK(Env.CompileAndInspect(Pair2x32F64, FEXCore::X86State::REG_RDI).BaseLoads == 1);
  }
}

TEST_CASE("LocalMemoryForwardingCrossClass - Direct IR StoreMemPair, TSO gating, pressure budget, and SVE256 validation") {
  SECTION("StoreMemPair forwards individual halves cross-class without synthesizing wide 128-bit pair loads") {
    const auto GprPairHalfToFpr = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 2);
        IREmit._StoreMemPair(RegClass::GPR, OpSize::i64Bit, V1, V2, Base, 0x20);
        Ref F1 = IREmit._LoadMem(RegClass::FPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref F2 = IREmit._LoadMem(RegClass::FPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 0, F1);
        StoreFPR(IREmit, 1, F2);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(GprPairHalfToFpr.Count(OP_LOADMEM) == 0);
    CHECK(GprPairHalfToFpr.Count(OP_VCASTFROMGPR) == 2);
    CHECK(GprPairHalfToFpr.SpillSlots == 0);

    const auto FprPairHalfToGpr = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadFPR(IREmit, 0);
        Ref V2 = LoadFPR(IREmit, 1);
        IREmit._StoreMemPair(RegClass::FPR, OpSize::i64Bit, V1, V2, Base, 0x20);
        Ref G1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref G2 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 0, G1);
        StoreGPR(IREmit, 2, G2);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(FprPairHalfToGpr.Count(OP_LOADMEM) == 0);
    CHECK(FprPairHalfToGpr.Count(OP_VEXTRACTTOGPR) == 2);
    CHECK(FprPairHalfToGpr.SpillSlots == 0);

    const auto NoWideSynth = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref V1 = LoadGPR(IREmit, 0);
        Ref V2 = LoadGPR(IREmit, 2);
        IREmit._StoreMemPair(RegClass::GPR, OpSize::i64Bit, V1, V2, Base, 0x20);
        Ref Wide = IREmit._LoadMem(RegClass::FPR, OpSize::i128Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 0, Wide);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(NoWideSynth.Count(OP_LOADMEM) == 1);
    CHECK(NoWideSynth.Count(OP_VLOADTWOGPRS) == 0);
  }

  SECTION("LoadMemTSO refuses cross-class forwarding from non-TSO StoreMem and non-TSO StoreMemPair") {
    const auto NonTsoStoreToTso = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, V1, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref Fpr = IREmit._LoadMemTSO(RegClass::FPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 0, Fpr);
    });
    CHECK(NonTsoStoreToTso.Count(OP_LOADMEMTSO) == 1);

    const auto StorePairToTso = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref V1 = LoadGPR(IREmit, 0);
      Ref V2 = LoadGPR(IREmit, 2);
      IREmit._StoreMemPair(RegClass::GPR, OpSize::i64Bit, V1, V2, Base, 0x20);
      Ref Fpr = IREmit._LoadMemTSO(RegClass::FPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 0, Fpr);
    });
    CHECK(StorePairToTso.Count(OP_LOADMEMTSO) == 1);
  }

  SECTION("Combined GPR pressure guard declines +4 Bfe temp GPR when MaxLiveGPRBudget would be exceeded") {
    const auto HighPressure = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref Seed0 = LoadGPR(IREmit, 0);
        Ref Seed1 = LoadGPR(IREmit, 1);
        Ref Val = IREmit._Add(OpSize::i64Bit, Seed0, IREmit._InlineConstant(3));
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Val, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);

        // Keep 4 dynamic GPRs simultaneously live across the load (4 + 1 temp Bfe > MaxLiveGPRBudget=4).
        Ref LiveA = IREmit._Xor(OpSize::i64Bit, Seed0, IREmit._InlineConstant(11));
        Ref LiveB = IREmit._Xor(OpSize::i64Bit, Seed1, IREmit._InlineConstant(13));
        Ref LiveC = IREmit._Add(OpSize::i64Bit, LiveA, LiveB);
        Ref LiveD = IREmit._Xor(OpSize::i64Bit, LiveC, IREmit._InlineConstant(17));
        Ref HiFpr = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base, IREmit._InlineConstant(0x24), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 0, HiFpr);
        Ref Sum = IREmit._Add(OpSize::i64Bit, IREmit._Add(OpSize::i64Bit, LiveA, LiveB), IREmit._Add(OpSize::i64Bit, LiveC, LiveD));
        StoreGPR(IREmit, 2, Sum);
      },
      /*SupportsSVE256=*/false, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(HighPressure.Count(OP_LOADMEM) == 1);
    CHECK(HighPressure.SpillSlots == 0);
  }

  SECTION("SVE256 mode forwards lower-128b cross-class cleanly and refuses upper-128b (+16/+24) and sub-vector FPR extraction") {
    const auto SveLower = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref Ymm = LoadFPR(IREmit, 0, OpSize::i256Bit);
        Ref Gpr = LoadGPR(IREmit, 0);
        IREmit._StoreMem(RegClass::FPR, OpSize::i256Bit, Ymm, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, Gpr, Base, IREmit._InlineConstant(0x40), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref G1 = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x28), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref F1 = IREmit._LoadMem(RegClass::FPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x40), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreGPR(IREmit, 3, G1);
        StoreFPR(IREmit, 1, F1, OpSize::i256Bit);
      },
      /*SupportsSVE256=*/true, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(SveLower.Count(OP_LOADMEM) == 0);
    CHECK(SveLower.Count(OP_VEXTRACTTOGPR) == 1);
    CHECK(SveLower.Count(OP_VCASTFROMGPR) == 1);
    CHECK(SveLower.SpillSlots == 0);

    const auto SveUpperAndSubvec = RunIRPass(
      [](IREmitter& IREmit) {
        Ref Base = LoadGPR(IREmit, 7);
        Ref Ymm = LoadFPR(IREmit, 0, OpSize::i256Bit);
        IREmit._StoreMem(RegClass::FPR, OpSize::i256Bit, Ymm, Base, IREmit._InlineConstant(0x20), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        // Offset +16/+24 lie in upper 128-bit SVE lane; +4 is sub-vector FPR -> FPR: all must stay loads.
        Ref SubFpr = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Base, IREmit._InlineConstant(0x24), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref UpperFpr = IREmit._LoadMem(RegClass::FPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x30), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        Ref UpperGpr = IREmit._LoadMem(RegClass::GPR, OpSize::i64Bit, Base, IREmit._InlineConstant(0x38), OpSize::i8Bit, MemOffsetType::SXTX, 1);
        StoreFPR(IREmit, 1, SubFpr, OpSize::i256Bit);
        StoreFPR(IREmit, 2, UpperFpr, OpSize::i256Bit);
        StoreGPR(IREmit, 2, UpperGpr);
      },
      /*SupportsSVE256=*/true, /*SupportsAFP=*/false, /*RunRA=*/true);
    CHECK(SveUpperAndSubvec.Count(OP_LOADMEM) == 3);
  }

  SECTION("Direct IR 32-bit wrapped addresses reject non-zero offset cross-class, allow zero-offset cross-class") {
    const auto WrapNonZero = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Addr0 = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x200));
      Ref Addr4 = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x1fc));
      Ref Vec = LoadFPR(IREmit, 0);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, Vec, Addr0, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref SubGpr = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Addr4, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 1, SubGpr);

      Ref Addr10 = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x210));
      Ref Addr14 = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x20c));
      Ref G0 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i64Bit, G0, Addr10, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref SubFpr = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Addr14, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 2, SubFpr);
    });
    CHECK(WrapNonZero.Count(OP_LOADMEM) == 2);

    const auto WrapZeroCross = RunIRPass([](IREmitter& IREmit) {
      Ref Base = LoadGPR(IREmit, 7);
      Ref Addr0 = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x200));
      Ref G0 = LoadGPR(IREmit, 0);
      IREmit._StoreMem(RegClass::GPR, OpSize::i32Bit, G0, Addr0, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref FprOut = IREmit._LoadMem(RegClass::FPR, OpSize::i32Bit, Addr0, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreFPR(IREmit, 1, FprOut);

      Ref Addr20 = IREmit._Sub(OpSize::i32Bit, Base, IREmit._InlineConstant(0x220));
      Ref V0 = LoadFPR(IREmit, 0);
      IREmit._StoreMem(RegClass::FPR, OpSize::i128Bit, V0, Addr20, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      Ref GprOut = IREmit._LoadMem(RegClass::GPR, OpSize::i32Bit, Addr20, IREmit.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      StoreGPR(IREmit, 2, GprOut);
    });
    CHECK(WrapZeroCross.Count(OP_LOADMEM) == 0);
    CHECK(WrapZeroCross.Count(OP_VCASTFROMGPR) == 1);
    CHECK(WrapZeroCross.Count(OP_VEXTRACTTOGPR) == 1);
  }
}

TEST_CASE("LocalMemoryForwardingCrossClass - contained writebacks require matching fields and an uninterrupted writable window") {
  enum class Mode { Match, WrongSource, ShortExtract, ShortShift, Wrapped, Fence, Atomic, FirstTSO, LastTSO, ReadOnly };
  for (const auto M : {Mode::Match, Mode::WrongSource, Mode::ShortExtract, Mode::ShortShift, Mode::Wrapped, Mode::Fence, Mode::Atomic,
                       Mode::FirstTSO, Mode::LastTSO, Mode::ReadOnly}) {
    CAPTURE(static_cast<unsigned>(M));
    const auto Result = RunIRPass([M](IREmitter& E) {
      Ref Base = LoadGPR(E, 7);
      Ref Wide = LoadGPR(E, 0);
      Ref First = E._Sub(M == Mode::Wrapped ? OpSize::i32Bit : OpSize::i64Bit, Base, E._InlineConstant(16));
      Ref Second = E._Sub(M == Mode::Wrapped ? OpSize::i32Bit : OpSize::i64Bit, Base, E._InlineConstant(13));
      if (M == Mode::FirstTSO) {
        E._StoreMemTSO(RegClass::GPR, OpSize::i64Bit, Wide, First, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      } else if (M == Mode::ReadOnly) {
        Wide = E._LoadMem(RegClass::GPR, OpSize::i64Bit, First, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      } else {
        E._StoreMem(RegClass::GPR, OpSize::i64Bit, Wide, First, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      }
      if (M == Mode::Fence) {
        E._Fence(FenceType::Load);
      } else if (M == Mode::Atomic) {
        StoreGPR(E, 3, E._AtomicFetchAdd(OpSize::i64Bit, First, E._Constant(1)));
      }
      Ref Src = M == Mode::WrongSource ? LoadGPR(E, 1) : Wide;
      Ref Field = M == Mode::ShortShift ? E._Lshr(OpSize::i32Bit, Src, E._InlineConstant(24)).Node :
                                          E._Bfe(OpSize::i64Bit, M == Mode::ShortExtract ? 8 : 16, 24, Src).Node;
      if (M == Mode::LastTSO) {
        E._StoreMemTSO(RegClass::GPR, OpSize::i16Bit, Field, Second, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      } else {
        E._StoreMem(RegClass::GPR, OpSize::i16Bit, Field, Second, E.Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      }
    });
    CHECK(Result.Count(OP_STOREMEMTSO) == (M == Mode::FirstTSO || M == Mode::LastTSO ? 1 : 0));
    CHECK(Result.Count(OP_STOREMEM) == (M == Mode::Match || M == Mode::ReadOnly || M == Mode::FirstTSO || M == Mode::LastTSO ? 1 : 2));
  }
}
