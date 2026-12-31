// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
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
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#include <csetjmp>
#include <csignal>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <unistd.h>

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

void AppendPushR10Popfq(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x41, 0x52, 0x9D});
}

void AppendPushfqPopR11(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x9C, 0x41, 0x5B});
}

void AppendVexMap2MemRdi(fextl::vector<uint8_t>& Out, bool W, bool L, uint8_t VvvvReg, uint8_t Opcode, uint8_t RegField) {
  // C4 E2 [W ~vvvv L 01] Opcode [00 reg 111]  (base = rdi)
  const uint8_t B2 = static_cast<uint8_t>((W ? 0x80 : 0x00) | (((~VvvvReg) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
  const uint8_t ModRM = static_cast<uint8_t>(((RegField & 7) << 3) | 7);
  Out.insert(Out.end(), {0xC4, 0xE2, B2, Opcode, ModRM});
}

void AppendVexGatherRdi(fextl::vector<uint8_t>& Out, bool W, bool L, uint8_t MaskReg, uint8_t Opcode, uint8_t DstReg, uint8_t IdxReg,
                        uint8_t Scale, bool Baseless = false) {
  const uint8_t B2 = static_cast<uint8_t>((W ? 0x80 : 0x00) | (((~MaskReg) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
  const uint8_t ModRM = static_cast<uint8_t>(((DstReg & 7) << 3) | 4); // SIB follows, mod=00
  uint8_t SS = 0;
  switch (Scale) {
  case 1: SS = 0; break;
  case 2: SS = 1; break;
  case 4: SS = 2; break;
  case 8: SS = 3; break;
  default: FAIL("Invalid gather scale"); break;
  }
  const uint8_t Base = Baseless ? 5 : 7; // 5 with mod=00 => disp32 only (no base); 7 => rdi
  const uint8_t SIB = static_cast<uint8_t>((SS << 6) | ((IdxReg & 7) << 3) | Base);
  Out.insert(Out.end(), {0xC4, 0xE2, B2, Opcode, ModRM, SIB});
  if (Baseless) {
    Out.insert(Out.end(), {0x00, 0x00, 0x00, 0x00});
  }
}

void AppendVpcmpeqSelf(fextl::vector<uint8_t>& Out, bool L, uint8_t DstReg, uint8_t SrcReg, uint8_t ElemBytes) {
  const uint8_t ModRM = static_cast<uint8_t>(0xC0 | ((DstReg & 7) << 3) | (SrcReg & 7));
  if (ElemBytes == 8) {
    // VPCMPEQQ: C4 E2 [0 ~Src L 01] 29 ModRM
    const uint8_t B2 = static_cast<uint8_t>((((~SrcReg) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
    Out.insert(Out.end(), {0xC4, 0xE2, B2, 0x29, ModRM});
  } else {
    // VPCMPEQB (74) / W (75) / D (76): C5 [1 ~Src L 01] Opcode ModRM
    const uint8_t B1 = static_cast<uint8_t>(0x80 | (((~SrcReg) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
    const uint8_t Op = (ElemBytes == 1) ? 0x74 : (ElemBytes == 2 ? 0x75 : 0x76);
    Out.insert(Out.end(), {0xC5, B1, Op, ModRM});
  }
}

struct MaskedGatherEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  size_t PageSize {};
  // Layout:
  //   Page 0: Code
  //   Page 1: Stack (StopRIP sits at +PageSize - 64 inside this mapped page)
  //   Page 2: DataBeforeGuard (RW)
  //   Page 3: GuardPage (PROT_NONE)
  //   Page 4: DataAfterGuard (RW)
  //   Page 5: DataTable (RW)
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  explicit MaskedGatherEnv(bool SlowVectorPairLoads = false) {
    PageSize = std::max<size_t>(FEXCore::Utils::FEX_PAGE_SIZE, static_cast<size_t>(::sysconf(_SC_PAGESIZE)));
    TotalMemSize = PageSize * 6;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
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

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 5);
    REQUIRE(mprotect(GuardPage(), PageSize, PROT_NONE) == 0);
    StopRIP = reinterpret_cast<uint64_t>(Mem + PageSize + PageSize - 64);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~MaskedGatherEnv() {
    if (Mem && Mem != MAP_FAILED) {
      mprotect(GuardPage(), PageSize, PROT_READ | PROT_WRITE);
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

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }
  uint8_t* StackTop() const {
    return Mem + PageSize + PageSize / 2;
  }
  uint8_t* DataBeforeGuard() const {
    return Mem + PageSize * 2;
  }
  uint8_t* GuardPage() const {
    return Mem + PageSize * 3;
  }
  uint8_t* DataAfterGuard() const {
    return Mem + PageSize * 4;
  }
  uint8_t* DataTable() const {
    return Mem + PageSize * 5;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  FEXCore::Context::ContextImpl::CompileCodeResult Compile(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 256) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP(), MaxInst, false, false);
    return Impl()->CompileCode(Thread, CodeRIP(), MaxInst);
  }

  void SetYmm(uint8_t Reg, const std::array<uint64_t, 4>& Vals) {
    auto& State = Thread->CurrentFrame->State;
    State.xmm.sse.data[Reg][0] = Vals[0];
    State.xmm.sse.data[Reg][1] = Vals[1];
    State.avx_high[Reg][0] = Vals[2];
    State.avx_high[Reg][1] = Vals[3];
    Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
  }

  std::array<uint64_t, 4> GetYmm(uint8_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    return {
      State.xmm.sse.data[Reg][0],
      State.xmm.sse.data[Reg][1],
      State.avx_high[Reg][0],
      State.avx_high[Reg][1],
    };
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  void RunLoadedGuest(uint64_t RdiVal = 0) {
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RdiVal;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

#ifdef VIXL_SIMULATOR
thread_local sigjmp_buf g_FaultJmp;
thread_local volatile sig_atomic_t g_InFaultTest = 0;

void TestSegvHandler(int) {
  if (g_InFaultTest) {
    g_InFaultTest = 0;
    siglongjmp(g_FaultJmp, 1);
  }
  _exit(99);
}

struct ScopedSegvCatcher {
  struct sigaction Old {};
  ScopedSegvCatcher() {
    struct sigaction SA {};
    SA.sa_handler = TestSegvHandler;
    SA.sa_flags = SA_NODEFER;
    REQUIRE(sigaction(SIGSEGV, &SA, &Old) == 0);
  }
  ~ScopedSegvCatcher() {
    g_InFaultTest = 0;
    sigaction(SIGSEGV, &Old, nullptr);
  }
};
#endif
} // namespace

TEST_CASE("AdvSIMD Gather Codegen - paired 256-bit single mask check, 128-bit QPS no zip1, MaskAllOnes dead-load elimination") {
  MaskedGatherEnv Env;

  // 1. 256-bit vpgatherdd / vgatherdps / vpgatherdq / vgatherdpd / vpgatherqq / vgatherqpd must emit a single TBZ mask check.
  struct PairGatherCase {
    const char* Name;
    uint8_t Opcode;
    bool W;
  };
  constexpr PairGatherCase PairCases[] = {
    {"vpgatherdd_256", 0x90, false}, {"vgatherdps_256", 0x92, false}, {"vpgatherdq_256", 0x90, true},
    {"vgatherdpd_256", 0x92, true},  {"vpgatherqq_256", 0x91, true},  {"vgatherqpd_256", 0x93, true},
  };
  for (const auto& C : PairCases) {
    fextl::vector<uint8_t> Code;
    AppendVexGatherRdi(Code, C.W, /*L=*/true, /*mask=*/2, C.Opcode, /*dst=*/0, /*idx=*/1, 4);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    const auto Insns = InstructionsUntilExit(Res.CompiledCode, Env.CodeRIP());
    size_t TbzCount = 0;
    const uint32_t* TbzPtr = nullptr;
    uint32_t TbzWord = 0;
    for (const uint32_t& W : Insns) {
      if ((W & 0x7F000000U) == 0x36000000U) {
        ++TbzCount;
        TbzPtr = &W;
        TbzWord = W;
      }
    }
    INFO("Case=" << C.Name);
    REQUIRE(TbzCount == 1);

    // Scan only emitted instructions (inline block + out-of-line gather cold stub reached by the TBZ),
    // excluding JITCodeHeader, trailing symbol literals, JITCodeTail, and JITRIPEntries (whose ASLR
    // 64-bit addresses can spuriously match ARM64 instruction encodings like 64-bit EOR-immediate):
    // - Both 32-bit and 64-bit paired gathers must emit exactly 1 UZP2 total (reused across both halves).
    // - 64-bit paired gathers (2 lanes/half) must emit 0 64-bit EOR-immediate instructions
    //   (no per-half CheckHalfAllOnes branch overhead in the cold stub).
    const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Res.CompiledCode.BlockBegin);
    const auto* TailEnd = reinterpret_cast<const uint32_t*>(Res.CompiledCode.BlockBegin + Header->OffsetToBlockTail);
    const int32_t TbzImm14 = static_cast<int32_t>(((TbzWord >> 5) & 0x3FFFU) << 18) >> 18;
    const uint32_t* ColdStart = TbzPtr + TbzImm14;
    REQUIRE(ColdStart >= Insns.data() + Insns.size());
    REQUIRE(ColdStart < TailEnd);

    size_t Uzp2Count = 0;
    size_t EorImm64Count = 0;
    auto InspectInsn = [&](uint32_t W) {
      if ((W & 0xFF20FC00U) == 0x4E005800U) {
        ++Uzp2Count;
      } else if ((W & 0xFF800000U) == 0xD2000000U) {
        ++EorImm64Count;
      }
    };
    for (uint32_t W : Insns) {
      InspectInsn(W);
    }
    bool FoundColdResume = false;
    for (const uint32_t* P = ColdStart; P < TailEnd; ++P) {
      const uint32_t W = *P;
      if ((W & 0xFC000000U) == 0x14000000U) {
        const int32_t Imm26 = static_cast<int32_t>((W & 0x03FFFFFFU) << 6) >> 6;
        const uint32_t* Target = P + Imm26;
        if (Target >= Insns.data() && Target < Insns.data() + Insns.size()) {
          FoundColdResume = true;
          break;
        }
      }
      InspectInsn(W);
    }
    REQUIRE(FoundColdResume);
    CHECK(Uzp2Count == 1);
    if (C.W) {
      CHECK(EorImm64Count == 0);
    }
  }

  // 2. 128-bit vpgatherqd / vgatherqps must not emit redundant ZIP1 (fmov dDst, x0 and cold mov dDst, dInc already zero [127:64]).
  for (const uint8_t Op : {uint8_t {0x91}, uint8_t {0x93}}) {
    fextl::vector<uint8_t> Code;
    AppendVexGatherRdi(Code, /*W=*/false, /*L=*/false, /*mask=*/2, Op, /*dst=*/0, /*idx=*/1, 4);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    const auto Insns = InstructionsUntilExit(Res.CompiledCode, Env.CodeRIP());
    size_t Zip1Count = 0;
    for (uint32_t W : Insns) {
      // ZIP1 Vd.2D, Vn.2D, Vm.2D: 0x4EC03800 mask 0xFFE0FC00
      if ((W & 0xFFE0FC00U) == 0x4EC03800U) {
        ++Zip1Count;
      }
    }
    CHECK(Zip1Count == 0);
  }

  // 3. vpcmpeqd ymm2, ymm2, ymm2; vpgatherdd ymm0, [ymm1*4 + rdi], ymm2:
  //    must emit 0 CMEQ, 0 TBZ, 0 LDP q (dead ymm0.hi load eliminated), and only 1 LDR q (ymm1.hi).
  {
    fextl::vector<uint8_t> Code;
    AppendVpcmpeqSelf(Code, /*L=*/true, /*dst=*/2, /*src=*/2, 4);
    AppendVexGatherRdi(Code, /*W=*/false, /*L=*/true, /*mask=*/2, 0x90, /*dst=*/0, /*idx=*/1, 4);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    const auto Insns = InstructionsUntilExit(Res.CompiledCode, Env.CodeRIP());
    size_t CmeqCount = 0, TbzCount = 0, LdpQCount = 0, LdrQCount = 0;
    for (uint32_t W : Insns) {
      if ((W & 0xBF20FC00U) == 0x2E208C00U) {
        ++CmeqCount;
      } else if ((W & 0x7F000000U) == 0x36000000U) {
        ++TbzCount;
      } else if ((W & 0xFFC00000U) == 0xAD400000U) {
        ++LdpQCount;
      } else if ((W & 0xFFC00000U) == 0x3DC00000U) {
        ++LdrQCount;
      }
    }
    CHECK(CmeqCount == 0);
    CHECK(TbzCount == 0);
    CHECK(LdpQCount == 0);
    CHECK(LdrQCount == 1);
  }
}

TEST_CASE("AdvSIMD Masked Load/Store - exhaustive 2, 4 and 8-lane masks, Dst==Mask, PROT_NONE, NZCV") {
  struct Variant {
    const char* Name;
    uint8_t LoadOp;
    uint8_t StoreOp;
    bool W;
    bool Is256;
    bool Is64;
  };
  constexpr Variant Variants[] = {
    {"vmaskmovps_128", 0x2C, 0x2E, false, false, false}, {"vmaskmovps_256", 0x2C, 0x2E, false, true, false},
    {"vmaskmovpd_128", 0x2D, 0x2F, false, false, true},  {"vmaskmovpd_256", 0x2D, 0x2F, false, true, true},
    {"vpmaskmovd_128", 0x8C, 0x8E, false, false, false}, {"vpmaskmovd_256", 0x8C, 0x8E, false, true, false},
    {"vpmaskmovq_128", 0x8C, 0x8E, true, false, true},   {"vpmaskmovq_256", 0x8C, 0x8E, true, true, true},
  };

  for (const bool SlowPair : {false, true}) {
    MaskedGatherEnv Env(SlowPair);
    uint8_t* ValidBuf = Env.DataAfterGuard() + 64;
    for (size_t i = 0; i < 32; ++i) {
      ValidBuf[i] = static_cast<uint8_t>(0x41 + i * 3);
    }

    for (const auto& V : Variants) {
      const size_t TotalBytes = V.Is256 ? 32 : 16;
      const size_t ElemBytes = V.Is64 ? 8 : 4;
      const size_t NumLanes = TotalBytes / ElemBytes;

      // Exercise every combination of low and high mask bits, including noncanonical masks.
      const uint32_t NumMasks = 1U << NumLanes;

      // Loads (distinct Dst/Mask and Dst == Mask)
      for (const bool AliasDstMask : {false, true}) {
        const uint8_t DstReg = 0;
        const uint8_t MaskReg = AliasDstMask ? 0 : 1;
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendVexMap2MemRdi(Code, V.W, V.Is256, MaskReg, V.LoadOp, DstReg);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        for (uint32_t BitMask = 0; BitMask < NumMasks; ++BitMask) {
          std::array<uint8_t, 32> MaskBytes {};
          std::array<uint8_t, 32> Expected {};
          for (size_t Lane = 0; Lane < NumLanes; ++Lane) {
            const bool Active = ((BitMask >> Lane) & 1U) != 0;
            if (V.Is64) {
              const uint64_t M = Active ? 0x8000'0000'0000'0000ULL : 0x7FFF'FFFF'FFFF'FFFFULL;
              std::memcpy(MaskBytes.data() + Lane * 8, &M, 8);
            } else {
              const uint32_t M = Active ? 0x8000'0000U : 0x7FFF'FFFFU;
              std::memcpy(MaskBytes.data() + Lane * 4, &M, 4);
            }
            if (Active) {
              std::memcpy(Expected.data() + Lane * ElemBytes, ValidBuf + Lane * ElemBytes, ElemBytes);
            }
          }
          std::array<uint64_t, 4> MaskYmm {};
          std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
          Env.SetYmm(DstReg, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
          Env.SetYmm(MaskReg, MaskYmm);
          const uint64_t FlagIn = 0x8C5ULL;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = FlagIn;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;

          const uint64_t Addr = (BitMask == 0) ? reinterpret_cast<uint64_t>(Env.GuardPage()) : reinterpret_cast<uint64_t>(ValidBuf);
          Env.RunLoadedGuest(Addr);

          const auto Got = Env.GetYmm(DstReg);
          std::array<uint8_t, 32> GotBytes {};
          std::memcpy(GotBytes.data(), Got.data(), 32);
          INFO("Load=" << V.Name << " SlowPair=" << SlowPair << " Alias=" << AliasDstMask << " Mask=0x" << std::hex << BitMask);
          REQUIRE(GotBytes == Expected);
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
        }
      }

      // Stores (once per variant on SlowPair == false)
      if (!SlowPair) {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendVexMap2MemRdi(Code, V.W, V.Is256, /*mask=*/0, V.StoreOp, /*data=*/1);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        std::array<uint8_t, 32> SrcBytes {};
        for (size_t i = 0; i < 32; ++i) {
          SrcBytes[i] = static_cast<uint8_t>(0x21 + i * 7);
        }
        std::array<uint64_t, 4> SrcYmm {};
        std::memcpy(SrcYmm.data(), SrcBytes.data(), 32);
        uint8_t* OutBuf = Env.DataAfterGuard() + 128;

        for (uint32_t BitMask = 0; BitMask < NumMasks; ++BitMask) {
          std::memset(OutBuf, 0xAA, 32);
          std::array<uint8_t, 32> MaskBytes {};
          std::array<uint8_t, 32> Expected {};
          Expected.fill(0xAA);
          for (size_t Lane = 0; Lane < NumLanes; ++Lane) {
            const bool Active = ((BitMask >> Lane) & 1U) != 0;
            if (V.Is64) {
              const uint64_t M = Active ? ~0ULL : 0ULL;
              std::memcpy(MaskBytes.data() + Lane * 8, &M, 8);
            } else {
              const uint32_t M = Active ? 0xFFFF'FFFFU : 0U;
              std::memcpy(MaskBytes.data() + Lane * 4, &M, 4);
            }
            if (Active) {
              std::memcpy(Expected.data() + Lane * ElemBytes, SrcBytes.data() + Lane * ElemBytes, ElemBytes);
            }
          }
          std::array<uint64_t, 4> MaskYmm {};
          std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
          Env.SetYmm(0, MaskYmm);
          Env.SetYmm(1, SrcYmm);
          const uint64_t FlagIn = 0x8C1ULL;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = FlagIn;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;

          const uint64_t Addr = (BitMask == 0) ? reinterpret_cast<uint64_t>(Env.GuardPage()) : reinterpret_cast<uint64_t>(OutBuf);
          Env.RunLoadedGuest(Addr);

          if (BitMask != 0) {
            std::array<uint8_t, 32> Got {};
            std::memcpy(Got.data(), OutBuf, 32);
            INFO("Store=" << V.Name << " Mask=0x" << std::hex << BitMask);
            REQUIRE(Got == Expected);
          }
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
        }
      }
    }
  }
}

TEST_CASE("AdvSIMD masked moves skip zero halves across guard pages") {
  MaskedGatherEnv Env;
  using Ymm = std::array<uint64_t, 4>;
  const Ymm Values {0x1111222233334444, 0x5555666677778888, 0x9999AAAABBBBCCCC, 0xDDDDEEEEFFFF0000};
  for (bool Is64 : {false, true}) {
    for (bool Integer : {false, true}) {
      const uint8_t Load = Integer ? 0x8C : (Is64 ? 0x2D : 0x2C);
      for (bool High : {false, true}) {
        CAPTURE(Is64, Integer, High);
        fextl::vector<uint8_t> Code;
        if (High) {
          Code = {0xC4, 0xE3, 0x6D, 0x46, 0xCA, 0x18}; // VPERM2I128 ymm1, ymm2, ymm2, 0x18
        } else {
          Code = {0xC5, 0xF9, 0x6F, 0xCA}; // VMOVDQA xmm1, xmm2
        }
        AppendVexMap2MemRdi(Code, Integer && Is64, true, 1, Load + 2, 3);
        AppendVexMap2MemRdi(Code, Integer && Is64, true, 1, Load, 1); // destination aliases mask
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        auto* Valid = High ? Env.DataAfterGuard() : Env.GuardPage() - 16;
        const size_t Offset = High ? 16 : 0;
        const size_t Width = Is64 ? 8 : 4;
        for (unsigned Bits = 0; Bits < (1U << (16 / Width)); ++Bits) {
          Ymm Mask {~0ULL, ~0ULL, ~0ULL, ~0ULL};
          Ymm Expected {};
          std::array<uint8_t, 16> Stored;
          Stored.fill(0xAA);
          for (size_t i = 0; i < 16; i += Width) {
            const auto* Value = reinterpret_cast<const uint8_t*>(Values.data()) + Offset + i;
            if (Bits & (1U << (i / Width))) {
              std::memcpy(Stored.data() + i, Value, Width);
              std::memcpy(reinterpret_cast<uint8_t*>(Expected.data()) + Offset + i, Value, Width);
            } else {
              reinterpret_cast<uint8_t*>(Mask.data())[Offset + i + Width - 1] = 0x7F;
            }
          }
          std::memset(Valid, 0xAA, 16);
          Env.SetYmm(2, Mask);
          Env.SetYmm(3, Values);
          Env.RunLoadedGuest(reinterpret_cast<uint64_t>(Valid - Offset));
          CHECK(Env.GetYmm(1) == Expected);
          CHECK(std::memcmp(Valid, Stored.data(), 16) == 0);
        }
      }

      for (bool Wide : {false, true}) {
        fextl::vector<uint8_t> Code {0xC5, 0xF5, 0xEF, 0xC9}; // VPXOR ymm1, ymm1, ymm1
        AppendVexMap2MemRdi(Code, Integer && Is64, Wide, 1, Load + 2, 3);
        AppendVexMap2MemRdi(Code, Integer && Is64, Wide, 1, Load, 0);
        Code.push_back(0xC3);
        auto Res = Env.Compile(Code);
        for (uint32_t Word : InstructionsUntilExit(Res.CompiledCode, Env.CodeRIP())) {
          CHECK((Word & 0x7F000000U) != 0x36000000U); // No runtime mask test (TBZ).
        }
        Env.SetYmm(0, Values);
        Env.RunLoadedGuest(reinterpret_cast<uint64_t>(Env.GuardPage()));
        CHECK(Env.GetYmm(0) == Ymm {});
      }
    }
  }
}

TEST_CASE("AdvSIMD Paired 256-bit & 128-bit Gathers - all 8 opcodes, per-half cold fast paths, QPS zeroing, baseless, MaskAllOnes") {
  MaskedGatherEnv Env;
  uint8_t* TableBase = Env.DataTable() + Env.PageSize / 2;
  for (size_t i = 0; i < Env.PageSize; ++i) {
    Env.DataTable()[i] = static_cast<uint8_t>((i * 53 + 17) & 0xFF);
  }
  const int64_t GuardDeltaBytes = static_cast<int64_t>(Env.GuardPage() - TableBase);

  struct GatherDesc {
    const char* Name;
    uint8_t Opcode;
    bool W;
    bool IdxIs64;
    bool Is256;
  };
  constexpr GatherDesc Variants[] = {
    {"vpgatherdd_128", 0x90, false, false, false}, {"vpgatherdd_256", 0x90, false, false, true},
    {"vpgatherdq_128", 0x90, true, false, false},  {"vpgatherdq_256", 0x90, true, false, true},
    {"vpgatherqd_128", 0x91, false, true, false},  {"vpgatherqd_256", 0x91, false, true, true},
    {"vpgatherqq_128", 0x91, true, true, false},   {"vpgatherqq_256", 0x91, true, true, true},
    {"vgatherdps_128", 0x92, false, false, false}, {"vgatherdps_256", 0x92, false, false, true},
    {"vgatherdpd_128", 0x92, true, false, false},  {"vgatherdpd_256", 0x92, true, false, true},
    {"vgatherqps_128", 0x93, false, true, false},  {"vgatherqps_256", 0x93, false, true, true},
    {"vgatherqpd_128", 0x93, true, true, false},   {"vgatherqpd_256", 0x93, true, true, true},
  };

  constexpr int64_t BaseIdx[8] = {-23, 0, 13, -7, 13, 31, -37, 5};

  for (const auto& V : Variants) {
    const size_t ElemBytes = V.W ? 8 : 4;
    const size_t NumLanes = (V.IdxIs64 && !V.W) ? (V.Is256 ? 4 : 2) : ((V.Is256 ? 32 : 16) / ElemBytes);

    for (const uint8_t Scale : {uint8_t {1}, uint8_t {2}, uint8_t {4}, uint8_t {8}}) {
      fextl::vector<uint8_t> Code;
      AppendPushR10Popfq(Code);
      AppendVexGatherRdi(Code, V.W, V.Is256, /*mask=*/2, V.Opcode, /*dst=*/0, /*idx=*/1, Scale);
      AppendPushfqPopR11(Code);
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      // Cover all 2^NumLanes masks for <=4 lanes (including all-zero, single-lane, low/high half, all-ones),
      // and every per-half cold-stub combination (0/all/partial x 0/all/partial) for 8-lane gathers!
      fextl::vector<uint32_t> TestMasks;
      if (NumLanes <= 4) {
        for (uint32_t M = 0; M < (1U << NumLanes); ++M) {
          TestMasks.push_back(M);
        }
      } else {
        TestMasks = {0x00U, 0x0FU, 0xF0U, 0xFFU, 0x1FU, 0x3FU, 0x7FU, 0xF1U, 0xFAU, 0x5AU, 0xA5U, 0x81U, 0x01U, 0x80U};
      }

      for (uint32_t BitMask : TestMasks) {
        std::array<uint8_t, 32> IdxRaw {}, MaskRaw {}, InitDstRaw {}, Expected {};
        for (size_t i = 0; i < 32; ++i) {
          InitDstRaw[i] = static_cast<uint8_t>(0xB0 + i);
        }
        std::memcpy(Expected.data(), InitDstRaw.data(), NumLanes * ElemBytes);

        // For 128-bit QPS/QD, poison unused mask lanes 2..3 with alternating +/- values to verify
        // both hot and cold paths ignore lanes 2..3 AND always zero bits [127:64] of Dst!
        if (V.IdxIs64 && !V.W && !V.Is256) {
          const uint32_t Poison = (BitMask & 1U) ? 0xFFFF'FFFFU : 0x0000'0000U;
          std::memcpy(MaskRaw.data() + 8, &Poison, 4);
          std::memcpy(MaskRaw.data() + 12, &Poison, 4);
        }

        for (size_t Lane = 0; Lane < NumLanes; ++Lane) {
          const bool Active = ((BitMask >> Lane) & 1U) != 0;
          const int64_t IdxVal = Active ? BaseIdx[Lane] : (GuardDeltaBytes / static_cast<int64_t>(Scale));
          if (V.IdxIs64) {
            std::memcpy(IdxRaw.data() + Lane * 8, &IdxVal, 8);
          } else {
            const int32_t Idx32 = static_cast<int32_t>(IdxVal);
            std::memcpy(IdxRaw.data() + Lane * 4, &Idx32, 4);
          }
          if (V.W) {
            const uint64_t M = Active ? 0x8000'0000'0000'0000ULL : 0x7FFF'FFFF'FFFF'FFFFULL;
            std::memcpy(MaskRaw.data() + Lane * 8, &M, 8);
          } else {
            const uint32_t M = Active ? 0x8000'0000U : 0x7FFF'FFFFU;
            std::memcpy(MaskRaw.data() + Lane * 4, &M, 4);
          }
          if (Active) {
            std::memcpy(Expected.data() + Lane * ElemBytes, TableBase + IdxVal * static_cast<int64_t>(Scale), ElemBytes);
          }
        }

        std::array<uint64_t, 4> DstYmm {}, IdxYmm {}, MaskYmm {};
        std::memcpy(DstYmm.data(), InitDstRaw.data(), 32);
        std::memcpy(IdxYmm.data(), IdxRaw.data(), 32);
        std::memcpy(MaskYmm.data(), MaskRaw.data(), 32);
        Env.SetYmm(0, DstYmm);
        Env.SetYmm(1, IdxYmm);
        Env.SetYmm(2, MaskYmm);

        const uint64_t FlagIn = 0x8D5ULL;
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = FlagIn;
        Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;
        Env.RunLoadedGuest(reinterpret_cast<uint64_t>(TableBase));

        const auto GotDst = Env.GetYmm(0);
        std::array<uint8_t, 32> GotBytes {};
        std::memcpy(GotBytes.data(), GotDst.data(), 32);
        INFO("Gather=" << V.Name << " Scale=" << int(Scale) << " Mask=0x" << std::hex << BitMask);
        REQUIRE(GotBytes == Expected);
        CHECK(Env.GetYmm(2) == std::array<uint64_t, 4> {0, 0, 0, 0});
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
      }
    }
  }

  // Test vpcmpeq{b,w,d,q} self-compare MaskAllOnes idiom (both full 256-bit and mixed 128-bit low / 0 high!).
  for (const uint8_t CmpElem : {uint8_t {1}, uint8_t {2}, uint8_t {4}, uint8_t {8}}) {
    // Full 256-bit MaskAllOnes: vpcmpeq ymm2, ymm3, ymm3; vpgatherdd ymm0, [ymm1*4 + rdi], ymm2
    fextl::vector<uint8_t> Code;
    AppendPushR10Popfq(Code);
    AppendVpcmpeqSelf(Code, /*L=*/true, /*dst=*/2, /*src=*/3, CmpElem);
    AppendVexGatherRdi(Code, /*W=*/false, /*L=*/true, /*mask=*/2, 0x90, /*dst=*/0, /*idx=*/1, 4);
    AppendPushfqPopR11(Code);
    Code.push_back(0xC3);
    Env.LoadCode(Code);

    std::array<uint8_t, 32> IdxRaw {}, Expected {};
    for (size_t Lane = 0; Lane < 8; ++Lane) {
      const int32_t Idx32 = static_cast<int32_t>(BaseIdx[Lane]);
      std::memcpy(IdxRaw.data() + Lane * 4, &Idx32, 4);
      std::memcpy(Expected.data() + Lane * 4, TableBase + BaseIdx[Lane] * 4, 4);
    }
    std::array<uint64_t, 4> IdxYmm {};
    std::memcpy(IdxYmm.data(), IdxRaw.data(), 32);
    Env.SetYmm(0, {0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL, 0xCCCC'CCCC'CCCC'CCCCULL, 0xDDDD'DDDD'DDDD'DDDDULL});
    Env.SetYmm(1, IdxYmm);
    Env.SetYmm(2, {0, 0, 0, 0});
    Env.SetYmm(3, {0x1234, 0x5678, 0x9ABC, 0xDEF0});
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = 0x8C5ULL;
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;
    Env.RunLoadedGuest(reinterpret_cast<uint64_t>(TableBase));

    const auto GotDst = Env.GetYmm(0);
    std::array<uint8_t, 32> GotBytes {};
    std::memcpy(GotBytes.data(), GotDst.data(), 32);
    REQUIRE(GotBytes == Expected);
    CHECK(Env.GetYmm(2) == std::array<uint64_t, 4> {0, 0, 0, 0});
    CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == 0x8C5ULL);
  }

  // Mixed MaskAllOnesLow=true, MaskAllOnesHigh=false: vpcmpeqd xmm2, xmm2, xmm2 (zeroes ymm2.hi); vpgatherdd ymm0, [ymm1*4 + rdi], ymm2
  {
    fextl::vector<uint8_t> Code;
    AppendVpcmpeqSelf(Code, /*L=*/false, /*dst=*/2, /*src=*/2, 4);
    AppendVexGatherRdi(Code, /*W=*/false, /*L=*/true, /*mask=*/2, 0x90, /*dst=*/0, /*idx=*/1, 4);
    Code.push_back(0xC3);
    Env.LoadCode(Code);

    const std::array<uint64_t, 4> InitDst = {0x1111'1111'1111'1111ULL, 0x2222'2222'2222'2222ULL, 0xCAFE'BABE'DEAD'BEEFULL, 0x0123'4567'89AB'CDEFULL};
    std::array<uint8_t, 32> IdxRaw {}, Expected {};
    std::memcpy(Expected.data(), InitDst.data(), 32);
    for (size_t Lane = 0; Lane < 8; ++Lane) {
      const int32_t Idx32 = (Lane < 4) ? static_cast<int32_t>(BaseIdx[Lane]) : static_cast<int32_t>(GuardDeltaBytes / 4);
      std::memcpy(IdxRaw.data() + Lane * 4, &Idx32, 4);
      if (Lane < 4) {
        std::memcpy(Expected.data() + Lane * 4, TableBase + BaseIdx[Lane] * 4, 4);
      }
    }
    std::array<uint64_t, 4> IdxYmm {};
    std::memcpy(IdxYmm.data(), IdxRaw.data(), 32);
    Env.SetYmm(0, InitDst);
    Env.SetYmm(1, IdxYmm);
    Env.SetYmm(2, {0, 0, ~0ULL, ~0ULL});
    Env.RunLoadedGuest(reinterpret_cast<uint64_t>(TableBase));

    const auto GotDst = Env.GetYmm(0);
    std::array<uint8_t, 32> GotBytes {};
    std::memcpy(GotBytes.data(), GotDst.data(), 32);
    REQUIRE(GotBytes == Expected);
    CHECK(Env.GetYmm(2) == std::array<uint64_t, 4> {0, 0, 0, 0});
  }

  // Baseless 64-bit VSIB gather: vpgatherqq ymm0, [ymm1*1], ymm2 (indices hold full 64-bit pointers).
  {
    fextl::vector<uint8_t> Code;
    AppendVexGatherRdi(Code, /*W=*/true, /*L=*/true, /*mask=*/2, 0x91, /*dst=*/0, /*idx=*/1, 1, /*Baseless=*/true);
    Code.push_back(0xC3);
    Env.LoadCode(Code);

    const uint64_t P0 = reinterpret_cast<uint64_t>(TableBase + 16);
    const uint64_t P1 = reinterpret_cast<uint64_t>(Env.GuardPage()); // masked off
    const uint64_t P2 = reinterpret_cast<uint64_t>(TableBase - 32);
    const uint64_t P3 = reinterpret_cast<uint64_t>(TableBase + 64);
    const std::array<uint64_t, 4> InitDst = {0x1111ULL, 0x2222'3333'4444'5555ULL, 0x3333ULL, 0x4444ULL};
    Env.SetYmm(0, InitDst);
    Env.SetYmm(1, {P0, P1, P2, P3});
    Env.SetYmm(2, {~0ULL, 0ULL, ~0ULL, ~0ULL});
    Env.RunLoadedGuest(0);

    uint64_t Exp0 = 0, Exp2 = 0, Exp3 = 0;
    std::memcpy(&Exp0, TableBase + 16, 8);
    std::memcpy(&Exp2, TableBase - 32, 8);
    std::memcpy(&Exp3, TableBase + 64, 8);
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {Exp0, InitDst[1], Exp2, Exp3});
    CHECK(Env.GetYmm(2) == std::array<uint64_t, 4> {0, 0, 0, 0});
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("AdvSIMD Paired 256-bit Gather and Masked Load Fault Atomicity - Half 1 fault preserves XMM0, YMMH0, and Mask") {
  ScopedSegvCatcher Catcher;
  MaskedGatherEnv Env;

  auto VerifyLoadFault = [&](const fextl::vector<uint8_t>& Code, uint64_t RdiVal, const std::array<uint64_t, 4>& InitDst,
                             const std::array<uint64_t, 4>& InitIdx, const std::array<uint64_t, 4>& InitMask) {
    auto Res = Env.Compile(Code);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();

    Env.SetYmm(0, InitDst);
    Env.SetYmm(1, InitIdx);
    Env.SetYmm(2, InitMask);

    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    auto* Frame = Env.Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(Env.StackTop());
    *SP = Env.StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RdiVal;

    Sim.WriteXRegister(28, reinterpret_cast<uintptr_t>(Frame));
    Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RSP], reinterpret_cast<uintptr_t>(SP));
    Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RDI], RdiVal);
    Sim.WriteXRegister(30, reinterpret_cast<uintptr_t>(SigCfg.ThreadStopHandlerAddressSpillSRA));

    auto WriteSimQ = [&](uint8_t VIdx, uint64_t Lo, uint64_t Hi) {
      vixl::aarch64::Simulator::qreg_t Q {};
      std::memcpy(&Q.val[0], &Lo, 8);
      std::memcpy(&Q.val[8], &Hi, 8);
      Sim.WriteQRegister(VIdx, Q);
    };
    WriteSimQ(SigCfg.SRAFPRMapping[0], InitDst[0], InitDst[1]);
    WriteSimQ(SigCfg.SRAFPRMapping[1], InitIdx[0], InitIdx[1]);
    WriteSimQ(SigCfg.SRAFPRMapping[2], InitMask[0], InitMask[1]);

    bool Faulted = false;
    const uint8_t* EntryPtr = Res.CompiledCode.EntryPoints.at(Env.CodeRIP());
    if (sigsetjmp(g_FaultJmp, 1) == 0) {
      g_InFaultTest = 1;
      Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPtr));
      g_InFaultTest = 0;
    } else {
      Faulted = true;
    }

    REQUIRE(Faulted);
    const auto GotV0 = Sim.ReadQRegister(SigCfg.SRAFPRMapping[0]);
    uint64_t GotV0Lo = 0, GotV0Hi = 0;
    std::memcpy(&GotV0Lo, &GotV0.val[0], 8);
    std::memcpy(&GotV0Hi, &GotV0.val[8], 8);
    CHECK(GotV0Lo == InitDst[0]);
    CHECK(GotV0Hi == InitDst[1]);
    CHECK(Frame->State.avx_high[0][0] == InitDst[2]);
    CHECK(Frame->State.avx_high[0][1] == InitDst[3]);

    const auto GotV2 = Sim.ReadQRegister(SigCfg.SRAFPRMapping[2]);
    uint64_t GotV2Lo = 0, GotV2Hi = 0;
    std::memcpy(&GotV2Lo, &GotV2.val[0], 8);
    std::memcpy(&GotV2Hi, &GotV2.val[8], 8);
    CHECK(GotV2Lo == InitMask[0]);
    CHECK(GotV2Hi == InitMask[1]);
  };

  uint8_t* Base = Env.DataTable() + Env.PageSize / 2;
  const int32_t BadIdx = static_cast<int32_t>((Env.GuardPage() - Base) / 4);
  const std::array<uint64_t, 4> SentinelDst = {0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL, 0xCAFE'BABE'0123'4567ULL,
                                               0x89AB'CDEF'FEDC'BA98ULL};

  fextl::vector<uint8_t> Code;
  AppendVexGatherRdi(Code, /*W=*/false, /*L=*/true, /*mask=*/2, 0x90, /*dst=*/0, /*idx=*/1, 4);
  Code.push_back(0xC3);

  std::array<int32_t, 8> Idx32 = {0, 1, 2, 3, 4, BadIdx, 6, 7};
  std::array<uint64_t, 4> IdxYmm {};
  std::memcpy(IdxYmm.data(), Idx32.data(), 32);

  // Hot path: all 8 lanes active, lane 5 (in Half 1) faults after Half 0 completes.
  VerifyLoadFault(Code, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxYmm, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
  // Cold path (Half 0 all-ones via CheckHalfAllOnes, Half 1 partial with lane 5 active -> faults):
  VerifyLoadFault(Code, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxYmm, {~0ULL, ~0ULL, 0xFFFF'FFFF'0000'0000ULL, 0ULL});
  // Cold path (Half 0 partial, Half 1 all-ones via CheckHalfAllOnes -> lane 5 faults):
  VerifyLoadFault(Code, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxYmm, {0x0000'0000'FFFF'FFFFULL, 0ULL, ~0ULL, ~0ULL});

  // Scale two needs an explicit address. Fault on the last lane load of the
  // second half with both a full mask and a partial mask.
  fextl::vector<uint8_t> ScaleTwo;
  AppendVexGatherRdi(ScaleTwo, false, true, 2, 0x90, 0, 1, 2);
  ScaleTwo.push_back(0xC3);
  const std::array<int32_t, 8> LastFault {0, 1, 2, 3, 4, 5, 6, BadIdx * 2};
  std::array<uint64_t, 4> LastFaultYmm {};
  std::memcpy(LastFaultYmm.data(), LastFault.data(), sizeof(LastFault));
  VerifyLoadFault(ScaleTwo, reinterpret_cast<uint64_t>(Base), SentinelDst, LastFaultYmm, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
  VerifyLoadFault(ScaleTwo, reinterpret_cast<uint64_t>(Base), SentinelDst, LastFaultYmm, {~0ULL, ~0ULL, ~0ULL, 0x8000'0000'0000'0000ULL});

  // An active upper lane faults after a complete or partial low half.
  for (const bool Is64 : {false, true}) {
    fextl::vector<uint8_t> Masked;
    AppendVexMap2MemRdi(Masked, Is64, true, 2, 0x8C, 0);
    Masked.push_back(0xC3);
    const auto Edge = reinterpret_cast<uint64_t>(Env.GuardPage() - 16);
    VerifyLoadFault(Masked, Edge, SentinelDst, IdxYmm, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
    VerifyLoadFault(Masked, Edge, SentinelDst, IdxYmm, {~0ULL, ~0ULL, 0, ~0ULL});
    VerifyLoadFault(Masked, Edge, SentinelDst, IdxYmm, {0, ~0ULL, ~0ULL, ~0ULL});

    // The zero lower half must not be committed if the only live half faults.
    fextl::vector<uint8_t> HighOnly {0xC4, 0xE3, 0x6D, 0x46, 0xCA, 0x18}; // VPERM2I128 ymm1, ymm2, ymm2, 0x18
    AppendVexMap2MemRdi(HighOnly, Is64, true, 1, 0x8C, 0);
    HighOnly.push_back(0xC3);
    VerifyLoadFault(HighOnly, Edge, SentinelDst, IdxYmm, {~0ULL, ~0ULL, 0, ~0ULL});
  }

  // 64-bit paired gather (vpgatherqq): hot all-ones and cold alternating [0, -1, 0, -1] mask
  // where lane 1 in Half 0 succeeds and lane 3 in Half 1 faults.
  fextl::vector<uint8_t> CodeQQ;
  AppendVexGatherRdi(CodeQQ, /*W=*/true, /*L=*/true, /*mask=*/2, 0x91, /*dst=*/0, /*idx=*/1, 8);
  CodeQQ.push_back(0xC3);
  const int64_t BadIdx64 = (Env.GuardPage() - Base) / 8;
  const std::array<uint64_t, 4> IdxQQ = {0ULL, 1ULL, 2ULL, static_cast<uint64_t>(BadIdx64)};
  VerifyLoadFault(CodeQQ, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxQQ, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
  VerifyLoadFault(CodeQQ, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxQQ, {0ULL, ~0ULL, 0ULL, ~0ULL});
}
#endif
