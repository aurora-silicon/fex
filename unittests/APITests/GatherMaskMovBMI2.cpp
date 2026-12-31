// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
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

// Reference scalar BMI2 PDEP / PEXT implementations.
uint64_t RefPDep(uint64_t Src, uint64_t Mask, unsigned Bits) {
  const uint64_t WidthMask = (Bits == 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
  Src &= WidthMask;
  Mask &= WidthMask;
  uint64_t Res = 0;
  uint64_t SrcBit = 0;
  for (unsigned i = 0; i < Bits; ++i) {
    if ((Mask >> i) & 1ULL) {
      if ((Src >> SrcBit) & 1ULL) {
        Res |= (1ULL << i);
      }
      ++SrcBit;
    }
  }
  return Res;
}

uint64_t RefPExt(uint64_t Src, uint64_t Mask, unsigned Bits) {
  const uint64_t WidthMask = (Bits == 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
  Src &= WidthMask;
  Mask &= WidthMask;
  uint64_t Res = 0;
  uint64_t DstBit = 0;
  for (unsigned i = 0; i < Bits; ++i) {
    if ((Mask >> i) & 1ULL) {
      if ((Src >> i) & 1ULL) {
        Res |= (1ULL << DstBit);
      }
      ++DstBit;
    }
  }
  return Res;
}

uint64_t SplitMix64(uint64_t& State) {
  uint64_t Z = (State += 0x9E37'79B9'7F4A'7C15ULL);
  Z = (Z ^ (Z >> 30)) * 0xBF58'476D'1CE4'E5B9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94D0'49BB'1331'11EBULL;
  return Z ^ (Z >> 31);
}

// x86-64 encoders for AVX masked loads/stores, gathers, BMI2 PDEP/PEXT, and flags helpers.
void AppendPushR10Popfq(fextl::vector<uint8_t>& Out) {
  // push r10 (41 52); popfq (9D)
  Out.insert(Out.end(), {0x41, 0x52, 0x9D});
}

void AppendPushfqPopR11(fextl::vector<uint8_t>& Out) {
  // pushfq (9C); pop r11 (41 5B)
  Out.insert(Out.end(), {0x9C, 0x41, 0x5B});
}

void AppendVexMap2MemRdi(fextl::vector<uint8_t>& Out, bool W, bool L, uint8_t VvvvReg, uint8_t Opcode, uint8_t RegField) {
  // C4 E2 [W vvvv L 01] Opcode [00 reg 111]  (base = rdi = 7)
  const uint8_t B2 = static_cast<uint8_t>((W ? 0x80 : 0x00) | (((~VvvvReg) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
  const uint8_t ModRM = static_cast<uint8_t>((RegField & 7) << 3 | 7);
  Out.insert(Out.end(), {0xC4, 0xE2, B2, Opcode, ModRM});
}

void AppendVexGatherRdi(fextl::vector<uint8_t>& Out, bool W, bool L, uint8_t MaskReg, uint8_t Opcode, uint8_t DstReg, uint8_t IdxReg,
                        uint8_t Scale, bool Addr32 = false, bool Baseless = false) {
  if (Addr32) {
    Out.push_back(0x67);
  }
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
    Out.insert(Out.end(), {0x00, 0x00, 0x00, 0x00}); // disp32 = 0
  }
}

void AppendVpcmpeqdSelf(fextl::vector<uint8_t>& Out, bool L, uint8_t Reg) {
  // C5 [1 ~Reg L 01] 76 [11 Reg Reg]
  const uint8_t B1 = static_cast<uint8_t>(0x80 | (((~Reg) & 0x0F) << 3) | (L ? 0x04 : 0x00) | 0x01);
  const uint8_t ModRM = static_cast<uint8_t>(0xC0 | ((Reg & 7) << 3) | (Reg & 7));
  Out.insert(Out.end(), {0xC5, B1, 0x76, ModRM});
}

void AppendMovImm64(fextl::vector<uint8_t>& Out, uint8_t Gpr, uint64_t Imm) {
  const uint8_t Rex = static_cast<uint8_t>(0x48 | (Gpr >= 8 ? 0x01 : 0x00));
  Out.push_back(Rex);
  Out.push_back(static_cast<uint8_t>(0xB8 + (Gpr & 7)));
  for (int i = 0; i < 8; ++i) {
    Out.push_back(static_cast<uint8_t>((Imm >> (i * 8)) & 0xFF));
  }
}

void AppendMovImm32(fextl::vector<uint8_t>& Out, uint8_t Gpr, uint32_t Imm) {
  if (Gpr >= 8) {
    Out.push_back(0x41);
  }
  Out.push_back(static_cast<uint8_t>(0xB8 + (Gpr & 7)));
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Imm >> (i * 8)) & 0xFF));
  }
}

void AppendBMI2(fextl::vector<uint8_t>& Out, bool IsPDep, bool Is64Bit, uint8_t Dst, uint8_t Src, uint8_t Mask) {
  // VEX.LZ.F2/F3.0F38.W0/W1 F5 /r -> C4 [~R 1 ~B 00010] [W ~Src 0 pp] F5 [11 Dst Mask]
  const uint8_t R = Dst >= 8 ? 0 : 0x80;
  const uint8_t B = Mask >= 8 ? 0 : 0x20;
  const uint8_t B1 = static_cast<uint8_t>(R | 0x40 | B | 0x02);
  const uint8_t PP = IsPDep ? 0x03 : 0x02; // F2=3 (PDEP), F3=2 (PEXT)
  const uint8_t B2 = static_cast<uint8_t>((Is64Bit ? 0x80 : 0x00) | (((~Src) & 0x0F) << 3) | PP);
  const uint8_t ModRM = static_cast<uint8_t>(0xC0 | ((Dst & 7) << 3) | (Mask & 7));
  Out.insert(Out.end(), {0xC4, B1, B2, 0xF5, ModRM});
}

struct AdvSIMDBMI2Env {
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
  //   Page 1: Stack
  //   Page 2: DataBeforeGuard (RW)
  //   Page 3: GuardPage (PROT_NONE)
  //   Page 4: DataAfterGuard (RW)
  //   Page 5: DataTable (RW)
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  explicit AdvSIMDBMI2Env(bool SlowVectorPairLoads = false, bool IsInstCountCI = false) {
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
    HostFeatures.IsInstCountCI = IsInstCountCI;
    HostFeatures.HasSlowVectorPairLoads = SlowVectorPairLoads;
    HostFeatures.SupportsSVEBitPerm = false;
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

  ~AdvSIMDBMI2Env() {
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

  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t RdiVal = 0) {
    LoadCode(Bytes);
    RunLoadedGuest(RdiVal);
  }
};

bool IsBranchEncoding(uint32_t W) {
  // B / BL
  if ((W & 0x7C000000U) == 0x14000000U) {
    return true;
  }
  // B.cond
  if ((W & 0xFF000010U) == 0x54000000U) {
    return true;
  }
  // CBZ / CBNZ
  if ((W & 0x7E000000U) == 0x34000000U) {
    return true;
  }
  // TBZ / TBNZ
  if ((W & 0x7E000000U) == 0x36000000U) {
    return true;
  }
  // BR / BLR / RET
  if ((W & 0xFE1FFC1FU) == 0xD61F0000U) {
    return true;
  }
  return false;
}

#ifdef VIXL_SIMULATOR
// Signal helper for verifying fault atomicity on PROT_NONE pages under VIXL simulator.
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

TEST_CASE("AdvSIMD Masked Load/Store - hot path codegen uses single ldr/ldp/str/stp q") {
  for (const bool SlowPair : {false, true}) {
    AdvSIMDBMI2Env Env(SlowPair);

    // 256-bit vpmaskmovd ymm0, ymm1, [rdi]; ret
    fextl::vector<uint8_t> Load256;
    AppendVexMap2MemRdi(Load256, /*W=*/false, /*L=*/true, /*mask=*/1, 0x8C, /*dst=*/0);
    Load256.push_back(0xC3);
    auto ResL = Env.Compile(Load256);
    const auto InsnsL = InstructionsUntilExit(ResL.CompiledCode, Env.CodeRIP());
    size_t LdpQ = 0, LdrQ = 0, TbzCount = 0;
    for (uint32_t W : InsnsL) {
      if ((W & 0xFFC00000U) == 0xAD400000U) {
        ++LdpQ;
      } else if ((W & 0xFFC00000U) == 0x3DC00000U) {
        ++LdrQ;
      } else if ((W & 0x7F000000U) == 0x36000000U) {
        ++TbzCount;
      }
    }
    CHECK(TbzCount == 1);
    if (!SlowPair) {
      CHECK(LdpQ >= 1);
    } else {
      CHECK(LdrQ >= 2);
    }

    // 256-bit vpmaskmovd [rdi], ymm0, ymm1; ret
    fextl::vector<uint8_t> Store256;
    AppendVexMap2MemRdi(Store256, /*W=*/false, /*L=*/true, /*mask=*/0, 0x8E, /*data=*/1);
    Store256.push_back(0xC3);
    auto ResS = Env.Compile(Store256);
    const auto InsnsS = InstructionsUntilExit(ResS.CompiledCode, Env.CodeRIP());
    size_t StpQ = 0, TbzS = 0;
    for (uint32_t W : InsnsS) {
      if ((W & 0xFFC00000U) == 0xAD000000U) {
        ++StpQ;
      } else if ((W & 0x7F000000U) == 0x36000000U) {
        ++TbzS;
      }
    }
    CHECK(TbzS == 1);
    CHECK(StpQ == 1);
  }
}

TEST_CASE("AdvSIMD Masked Loads - 128/256-bit d/q/ps/pd all mask patterns, guard pages, Dst==Mask, NZCV") {
  struct LoadVariant {
    const char* Name;
    uint8_t Opcode;
    bool W;
    bool Is256;
    bool Is64Elem;
  };
  constexpr LoadVariant Variants[] = {
    {"vpmaskmovd_128", 0x8C, false, false, false}, {"vpmaskmovd_256", 0x8C, false, true, false},
    {"vpmaskmovq_128", 0x8C, true, false, true},   {"vpmaskmovq_256", 0x8C, true, true, true},
    {"vmaskmovps_128", 0x2C, false, false, false}, {"vmaskmovps_256", 0x2C, false, true, false},
    {"vmaskmovpd_128", 0x2D, false, false, true},  {"vmaskmovpd_256", 0x2D, false, true, true},
  };

  for (const bool SlowPair : {false, true}) {
    AdvSIMDBMI2Env Env(SlowPair);
    for (const auto& V : Variants) {
      for (const bool AliasDstMask : {false, true}) {
        const uint8_t DstReg = 0;
        const uint8_t MaskReg = AliasDstMask ? 0 : 1;

        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendVexMap2MemRdi(Code, V.W, V.Is256, MaskReg, V.Opcode, DstReg);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        const size_t TotalBytes = V.Is256 ? 32 : 16;
        const size_t ElemBytes = V.Is64Elem ? 8 : 4;
        const size_t NumLanes = TotalBytes / ElemBytes;

        // Fill source data with distinct recognizable bytes.
        uint8_t* ValidBuf = Env.DataAfterGuard() + 64;
        for (size_t i = 0; i < 32; ++i) {
          ValidBuf[i] = static_cast<uint8_t>(0x30 + i * 7);
        }

        // Test exhaustive 2^NumLanes mask bit patterns (16 for 4-lane, 256 for 8-lane) with non-trivial payloads!
        const uint32_t NumMasks = 1U << NumLanes;
        for (uint32_t BitMask = 0; BitMask < NumMasks; ++BitMask) {
          std::array<uint8_t, 32> MaskBytes {};
          std::array<uint8_t, 32> Expected {};
          for (size_t Lane = 0; Lane < NumLanes; ++Lane) {
            const bool Active = ((BitMask >> Lane) & 1U) != 0;
            // Alternate pure sign-bit (0x8000... / 0x7FFF...) and all-1s/0s payloads to ensure only MSB is tested.
            const bool EdgePayload = ((BitMask + Lane) & 1U) != 0;
            if (V.Is64Elem) {
              const uint64_t MVal = Active ? (EdgePayload ? 0x8000'0000'0000'0000ULL : ~0ULL) : (EdgePayload ? 0x7FFF'FFFF'FFFF'FFFFULL : 0ULL);
              std::memcpy(MaskBytes.data() + Lane * 8, &MVal, 8);
            } else {
              const uint32_t MVal = Active ? (EdgePayload ? 0x8000'0000U : 0xFFFF'FFFFU) : (EdgePayload ? 0x7FFF'FFFFU : 0U);
              std::memcpy(MaskBytes.data() + Lane * 4, &MVal, 4);
            }
            if (Active) {
              std::memcpy(Expected.data() + Lane * ElemBytes, ValidBuf + Lane * ElemBytes, ElemBytes);
            }
          }

          std::array<uint64_t, 4> MaskYmm {};
          std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
          Env.SetYmm(DstReg, {0xDEAD'BEEF'1111'1111ULL, 0xDEAD'BEEF'2222'2222ULL, 0xDEAD'BEEF'3333'3333ULL, 0xDEAD'BEEF'4444'4444ULL});
          Env.SetYmm(MaskReg, MaskYmm);

          const uint64_t FlagIn = (BitMask & 1U) ? 0x8D5ULL : 0x000ULL;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = FlagIn;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;

          // When BitMask == 0, point straight at PROT_NONE GuardPage to prove zero memory accesses!
          const uint64_t Addr = (BitMask == 0) ? reinterpret_cast<uint64_t>(Env.GuardPage()) : reinterpret_cast<uint64_t>(ValidBuf);
          Env.RunLoadedGuest(Addr);

          const auto GotYmm = Env.GetYmm(DstReg);
          std::array<uint8_t, 32> GotBytes {};
          std::memcpy(GotBytes.data(), GotYmm.data(), 32);
          INFO("Variant=" << V.Name << " SlowPair=" << SlowPair << " Alias=" << AliasDstMask << " BitMask=" << BitMask);
          REQUIRE(GotBytes == Expected);
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
        }

        // Guard-page boundary tests: trailing inactive lanes in PROT_NONE, leading inactive lanes in PROT_NONE!
        for (size_t ActivePrefix = 1; ActivePrefix < NumLanes; ++ActivePrefix) {
          uint8_t* TrailingBase = Env.GuardPage() - ActivePrefix * ElemBytes;
          for (size_t i = 0; i < ActivePrefix * ElemBytes; ++i) {
            TrailingBase[i] = static_cast<uint8_t>(0xA0 + i);
          }
          std::array<uint8_t, 32> MaskBytes {};
          std::array<uint8_t, 32> Expected {};
          for (size_t Lane = 0; Lane < ActivePrefix; ++Lane) {
            std::memset(MaskBytes.data() + Lane * ElemBytes, 0xFF, ElemBytes);
            std::memcpy(Expected.data() + Lane * ElemBytes, TrailingBase + Lane * ElemBytes, ElemBytes);
          }
          std::array<uint64_t, 4> MaskYmm {};
          std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
          Env.SetYmm(DstReg, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
          Env.SetYmm(MaskReg, MaskYmm);
          Env.RunLoadedGuest(reinterpret_cast<uint64_t>(TrailingBase));
          const auto Got = Env.GetYmm(DstReg);
          std::array<uint8_t, 32> GotBytes {};
          std::memcpy(GotBytes.data(), Got.data(), 32);
          REQUIRE(GotBytes == Expected);

          // Leading inactive lanes in PROT_NONE: base starts inside GuardPage, active suffix in DataAfterGuard.
          uint8_t* LeadingBase = Env.DataAfterGuard() - (NumLanes - ActivePrefix) * ElemBytes;
          for (size_t i = 0; i < ActivePrefix * ElemBytes; ++i) {
            Env.DataAfterGuard()[i] = static_cast<uint8_t>(0x55 + i);
          }
          MaskBytes.fill(0);
          Expected.fill(0);
          for (size_t Lane = NumLanes - ActivePrefix; Lane < NumLanes; ++Lane) {
            std::memset(MaskBytes.data() + Lane * ElemBytes, 0xFF, ElemBytes);
            const size_t OffInValid = (Lane - (NumLanes - ActivePrefix)) * ElemBytes;
            std::memcpy(Expected.data() + Lane * ElemBytes, Env.DataAfterGuard() + OffInValid, ElemBytes);
          }
          std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
          Env.SetYmm(DstReg, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
          Env.SetYmm(MaskReg, MaskYmm);
          Env.RunLoadedGuest(reinterpret_cast<uint64_t>(LeadingBase));
          const auto GotLead = Env.GetYmm(DstReg);
          std::memcpy(GotBytes.data(), GotLead.data(), 32);
          REQUIRE(GotBytes == Expected);
        }
      }
    }
  }
}

TEST_CASE("AdvSIMD Masked Stores - 128/256-bit d/q/ps/pd all mask patterns, guard pages, NZCV") {
  struct StoreVariant {
    const char* Name;
    uint8_t Opcode;
    bool W;
    bool Is256;
    bool Is64Elem;
  };
  constexpr StoreVariant Variants[] = {
    {"vpmaskmovd_st_128", 0x8E, false, false, false}, {"vpmaskmovd_st_256", 0x8E, false, true, false},
    {"vpmaskmovq_st_128", 0x8E, true, false, true},   {"vpmaskmovq_st_256", 0x8E, true, true, true},
    {"vmaskmovps_st_128", 0x2E, false, false, false}, {"vmaskmovps_st_256", 0x2E, false, true, false},
    {"vmaskmovpd_st_128", 0x2F, false, false, true},  {"vmaskmovpd_st_256", 0x2F, false, true, true},
  };

  AdvSIMDBMI2Env Env;
  for (const auto& V : Variants) {
    fextl::vector<uint8_t> Code;
    AppendPushR10Popfq(Code);
    AppendVexMap2MemRdi(Code, V.W, V.Is256, /*mask=*/0, V.Opcode, /*data=*/1);
    AppendPushfqPopR11(Code);
    Code.push_back(0xC3);
    Env.LoadCode(Code);

    const size_t TotalBytes = V.Is256 ? 32 : 16;
    const size_t ElemBytes = V.Is64Elem ? 8 : 4;
    const size_t NumLanes = TotalBytes / ElemBytes;

    std::array<uint8_t, 32> SrcBytes {};
    for (size_t i = 0; i < 32; ++i) {
      SrcBytes[i] = static_cast<uint8_t>(0x11 + i * 5);
    }
    std::array<uint64_t, 4> SrcYmm {};
    std::memcpy(SrcYmm.data(), SrcBytes.data(), 32);

    uint8_t* OutBuf = Env.DataAfterGuard() + 128;
    const uint32_t NumMasks = 1U << NumLanes;
    for (uint32_t BitMask = 0; BitMask < NumMasks; ++BitMask) {
      std::memset(OutBuf, 0xCC, 32);
      std::array<uint8_t, 32> MaskBytes {};
      std::array<uint8_t, 32> Expected {};
      Expected.fill(0xCC);
      for (size_t Lane = 0; Lane < NumLanes; ++Lane) {
        const bool Active = ((BitMask >> Lane) & 1U) != 0;
        const bool EdgePayload = ((BitMask ^ Lane) & 1U) != 0;
        if (V.Is64Elem) {
          const uint64_t MVal = Active ? (EdgePayload ? 0x8000'0000'0000'0000ULL : ~0ULL) : (EdgePayload ? 0x7FFF'FFFF'FFFF'FFFFULL : 0ULL);
          std::memcpy(MaskBytes.data() + Lane * 8, &MVal, 8);
        } else {
          const uint32_t MVal = Active ? (EdgePayload ? 0x8000'0000U : 0xFFFF'FFFFU) : (EdgePayload ? 0x7FFF'FFFFU : 0U);
          std::memcpy(MaskBytes.data() + Lane * 4, &MVal, 4);
        }
        if (Active) {
          std::memcpy(Expected.data() + Lane * ElemBytes, SrcBytes.data() + Lane * ElemBytes, ElemBytes);
        }
      }

      std::array<uint64_t, 4> MaskYmm {};
      std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
      Env.SetYmm(0, MaskYmm);
      Env.SetYmm(1, SrcYmm);

      const uint64_t FlagIn = (BitMask & 1U) ? 0x8C1ULL : 0x044ULL;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = FlagIn;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;

      // All-zeroes store points directly at PROT_NONE GuardPage to prove zero memory writes!
      const uint64_t Addr = (BitMask == 0) ? reinterpret_cast<uint64_t>(Env.GuardPage()) : reinterpret_cast<uint64_t>(OutBuf);
      Env.RunLoadedGuest(Addr);

      if (BitMask != 0) {
        std::array<uint8_t, 32> Got {};
        std::memcpy(Got.data(), OutBuf, 32);
        INFO("Variant=" << V.Name << " BitMask=" << BitMask);
        REQUIRE(Got == Expected);
      }
      CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
    }

    // Guard-page boundary tests for masked stores: inactive lanes in PROT_NONE must NOT fault!
    for (size_t ActivePrefix = 1; ActivePrefix < NumLanes; ++ActivePrefix) {
      uint8_t* TrailingBase = Env.GuardPage() - ActivePrefix * ElemBytes;
      std::memset(TrailingBase, 0xEE, ActivePrefix * ElemBytes);
      std::array<uint8_t, 32> MaskBytes {};
      for (size_t Lane = 0; Lane < ActivePrefix; ++Lane) {
        std::memset(MaskBytes.data() + Lane * ElemBytes, 0xFF, ElemBytes);
      }
      std::array<uint64_t, 4> MaskYmm {};
      std::memcpy(MaskYmm.data(), MaskBytes.data(), 32);
      Env.SetYmm(0, MaskYmm);
      Env.SetYmm(1, SrcYmm);
      Env.RunLoadedGuest(reinterpret_cast<uint64_t>(TrailingBase));
      REQUIRE(std::memcmp(TrailingBase, SrcBytes.data(), ActivePrefix * ElemBytes) == 0);
    }
  }
}

TEST_CASE("AdvSIMD Gathers - all 8 opcodes x 128/256-bit x scales 1/2/4/8, negative/dup indices, guard pages, NZCV") {
  struct GatherVariant {
    const char* Name;
    uint8_t Opcode;
    bool W;       // true => 64-bit data elements
    bool IdxIs64; // true => 64-bit indices
    bool Is256;
  };
  constexpr GatherVariant Variants[] = {
    {"vpgatherdd_128", 0x90, false, false, false}, {"vpgatherdd_256", 0x90, false, false, true},
    {"vpgatherdq_128", 0x90, true, false, false},  {"vpgatherdq_256", 0x90, true, false, true},
    {"vpgatherqd_128", 0x91, false, true, false},  {"vpgatherqd_256", 0x91, false, true, true},
    {"vpgatherqq_128", 0x91, true, true, false},   {"vpgatherqq_256", 0x91, true, true, true},
    {"vgatherdps_128", 0x92, false, false, false}, {"vgatherdps_256", 0x92, false, false, true},
    {"vgatherdpd_128", 0x92, true, false, false},  {"vgatherdpd_256", 0x92, true, false, true},
    {"vgatherqps_128", 0x93, false, true, false},  {"vgatherqps_256", 0x93, false, true, true},
    {"vgatherqpd_128", 0x93, true, true, false},   {"vgatherqpd_256", 0x93, true, true, true},
  };

  AdvSIMDBMI2Env Env;
  // Populate DataTable with deterministic pattern; base sits at +PageSize/2 so negative indices are valid!
  uint8_t* TableBase = Env.DataTable() + Env.PageSize / 2;
  for (size_t i = 0; i < Env.PageSize; ++i) {
    Env.DataTable()[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
  }

  // Offset from TableBase into PROT_NONE GuardPage (negative offset: GuardPage is 2 pages before DataTable!).
  const int64_t GuardDeltaBytes = static_cast<int64_t>(Env.GuardPage() - TableBase);

  for (const auto& V : Variants) {
    const size_t ElemBytes = V.W ? 8 : 4;
    const size_t NumLanes = [&]() -> size_t {
      if (V.IdxIs64 && !V.W) {
        // vpgatherqd / vgatherqps: 128-bit => 2 lanes (upper 64 zeroed), 256-bit => 4 lanes (upper 128 zeroed).
        return V.Is256 ? 4 : 2;
      }
      return (V.Is256 ? 32 : 16) / ElemBytes;
    }();

    for (const uint8_t Scale : {uint8_t {1}, uint8_t {2}, uint8_t {4}, uint8_t {8}}) {
      for (const bool MaskAllOnesIdiom : {false, true}) {
        // Only test MaskAllOnesIdiom on Scale=4 to keep runtime crisp while covering all variants.
        if (MaskAllOnesIdiom && Scale != 4) {
          continue;
        }
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        if (MaskAllOnesIdiom) {
          AppendVpcmpeqdSelf(Code, V.Is256, /*mask=*/2);
        }
        AppendVexGatherRdi(Code, V.W, V.Is256, /*mask=*/2, V.Opcode, /*dst=*/0, /*idx=*/1, Scale);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        // Diverse mask set: all-ones, all-zeroes, single lanes, alternating, low/high halves.
        fextl::vector<uint32_t> TestMasks;
        if (MaskAllOnesIdiom) {
          TestMasks.push_back((1U << NumLanes) - 1U);
        } else {
          TestMasks = {0U,
                       (1U << NumLanes) - 1U,
                       1U,
                       1U << (NumLanes - 1),
                       0xAAU & ((1U << NumLanes) - 1U),
                       0x55U & ((1U << NumLanes) - 1U),
                       (1U << (NumLanes / 2)) - 1U};
        }

        // Indices include negative, zero, positive, and duplicate values; inactive lanes point to PROT_NONE!
        constexpr int64_t BaseIdx[8] = {-17, 0, 11, -3, 11, 29, -41, 7};
        for (uint32_t BitMask : TestMasks) {
          std::array<uint8_t, 32> IdxRaw {};
          std::array<uint8_t, 32> MaskRaw {};
          std::array<uint8_t, 32> InitDstRaw {};
          std::array<uint8_t, 32> Expected {};

          for (size_t i = 0; i < 32; ++i) {
            InitDstRaw[i] = static_cast<uint8_t>(0xC0 + i);
          }
          // 128-bit gathers zero upper 128 bits; 128-bit QPS/QD also zeroes bits [127:64]; 256-bit QPS/QD zeroes [255:128].
          const size_t ActiveResultBytes = NumLanes * ElemBytes;
          std::memcpy(Expected.data(), InitDstRaw.data(), ActiveResultBytes);

          // For 128-bit QPS/QD, intentionally set mask lanes 2..3 to ZERO while lanes 0..1 are ACTIVE
          // to verify the 2-lane fast-path check ignores unused lanes 2..3!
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
              const uint64_t MVal = Active ? 0x8000'0000'0000'0001ULL : 0x7FFF'FFFF'FFFF'FFFFULL;
              std::memcpy(MaskRaw.data() + Lane * 8, &MVal, 8);
            } else {
              const uint32_t MVal = Active ? 0x8000'0001U : 0x7FFF'FFFFU;
              std::memcpy(MaskRaw.data() + Lane * 4, &MVal, 4);
            }
            if (Active) {
              const uint8_t* SrcPtr = TableBase + IdxVal * static_cast<int64_t>(Scale);
              std::memcpy(Expected.data() + Lane * ElemBytes, SrcPtr, ElemBytes);
            }
          }

          std::array<uint64_t, 4> DstYmm {}, IdxYmm {}, MaskYmm {};
          std::memcpy(DstYmm.data(), InitDstRaw.data(), 32);
          std::memcpy(IdxYmm.data(), IdxRaw.data(), 32);
          std::memcpy(MaskYmm.data(), MaskRaw.data(), 32);

          Env.SetYmm(0, DstYmm);
          Env.SetYmm(1, IdxYmm);
          Env.SetYmm(2, MaskYmm);

          const uint64_t FlagIn = 0x8C5ULL;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = FlagIn;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;

          Env.RunLoadedGuest(reinterpret_cast<uint64_t>(TableBase));

          const auto GotDst = Env.GetYmm(0);
          std::array<uint8_t, 32> GotBytes {};
          std::memcpy(GotBytes.data(), GotDst.data(), 32);
          INFO("Gather=" << V.Name << " Scale=" << int(Scale) << " AllOnesIdiom=" << MaskAllOnesIdiom << " BitMask=" << BitMask);
          REQUIRE(GotBytes == Expected);

          // Mask register must be cleared to 0 after successful gather.
          const auto GotMask = Env.GetYmm(2);
          CHECK(GotMask == std::array<uint64_t, 4> {0, 0, 0, 0});
          CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
        }
      }
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("AdvSIMD Fault Atomicity - active-lane fault preserves architectural XMM Dst and gather Mask") {
  ScopedSegvCatcher Catcher;

  auto RunAndVerifyFault = [](AdvSIMDBMI2Env& Env, const fextl::vector<uint8_t>& Code, uint64_t RdiVal, const std::array<uint64_t, 4>& InitXmm0,
                              const std::array<uint64_t, 4>& InitXmm1, const std::array<uint64_t, 4>& InitXmm2, bool CheckMaskPreserved) {
    auto Res = Env.Compile(Code);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
    const uint8_t Xmm0ArmReg = SigCfg.SRAFPRMapping[0];
    const uint8_t Xmm2ArmReg = SigCfg.SRAFPRMapping[2];

    Env.SetYmm(0, InitXmm0);
    Env.SetYmm(1, InitXmm1);
    Env.SetYmm(2, InitXmm2);

    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    // Initialize simulator architectural registers matching FEX SRA mapping.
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
    WriteSimQ(SigCfg.SRAFPRMapping[0], InitXmm0[0], InitXmm0[1]);
    WriteSimQ(SigCfg.SRAFPRMapping[1], InitXmm1[0], InitXmm1[1]);
    WriteSimQ(SigCfg.SRAFPRMapping[2], InitXmm2[0], InitXmm2[1]);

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
    // Faulting PC must belong to the compiled block (either main body or cold stub).
    const auto FaultPC = reinterpret_cast<uintptr_t>(Sim.ReadPc());
    const auto Begin = reinterpret_cast<uintptr_t>(Res.CompiledCode.BlockBegin);
    const auto End = Begin + Res.CompiledCode.Size;
    CHECK(FaultPC >= Begin);
    CHECK(FaultPC < End);

    // Architectural XMM0 (and YMMH0 in Frame) MUST remain 100% untouched!
    const auto GotV0 = Sim.ReadQRegister(Xmm0ArmReg);
    uint64_t GotV0Lo = 0, GotV0Hi = 0;
    std::memcpy(&GotV0Lo, &GotV0.val[0], 8);
    std::memcpy(&GotV0Hi, &GotV0.val[8], 8);
    CHECK(GotV0Lo == InitXmm0[0]);
    CHECK(GotV0Hi == InitXmm0[1]);
    CHECK(Frame->State.avx_high[0][0] == InitXmm0[2]);
    CHECK(Frame->State.avx_high[0][1] == InitXmm0[3]);

    if (CheckMaskPreserved) {
      const auto GotV2 = Sim.ReadQRegister(Xmm2ArmReg);
      uint64_t GotV2Lo = 0, GotV2Hi = 0;
      std::memcpy(&GotV2Lo, &GotV2.val[0], 8);
      std::memcpy(&GotV2Hi, &GotV2.val[8], 8);
      CHECK(GotV2Lo == InitXmm2[0]);
      CHECK(GotV2Hi == InitXmm2[1]);
    }
  };

  const std::array<uint64_t, 4> SentinelDst = {0x1122'3344'5566'7788ULL, 0x99AA'BBCC'DDEE'FF00ULL, 0xCAFE'BABE'0123'4567ULL,
                                               0x89AB'CDEF'FEDC'BA98ULL};

  SECTION("128-bit vpmaskmovd partial-mask fault on lane 2 leaves XMM0 untouched") {
    AdvSIMDBMI2Env Env;
    fextl::vector<uint8_t> Code;
    AppendVexMap2MemRdi(Code, /*W=*/false, /*L=*/false, /*mask=*/1, 0x8C, /*dst=*/0);
    Code.push_back(0xC3);
    // Lanes 0, 1 valid (last 8 bytes of DataBeforeGuard); lane 2 active -> hits GuardPage! Lane 3 inactive.
    const uint64_t Addr = reinterpret_cast<uint64_t>(Env.GuardPage() - 8);
    const std::array<uint64_t, 4> Mask = {0xFFFF'FFFF'FFFF'FFFFULL, 0x0000'0000'FFFF'FFFFULL, 0, 0};
    RunAndVerifyFault(Env, Code, Addr, SentinelDst, Mask, {0, 0, 0, 0}, false);
  }

  SECTION("256-bit vpmaskmovd hot-path and cold-path faults on upper half leave XMM0 & YMMH0 untouched") {
    for (const bool SlowPair : {false, true}) {
      AdvSIMDBMI2Env Env(SlowPair);
      fextl::vector<uint8_t> Code;
      AppendVexMap2MemRdi(Code, /*W=*/false, /*L=*/true, /*mask=*/1, 0x8C, /*dst=*/0);
      Code.push_back(0xC3);
      // Low 16 bytes valid (last 16 bytes of DataBeforeGuard), high 16 bytes hit GuardPage!
      const uint64_t Addr = reinterpret_cast<uint64_t>(Env.GuardPage() - 16);
      // All-ones (hot path):
      RunAndVerifyFault(Env, Code, Addr, SentinelDst, {~0ULL, ~0ULL, ~0ULL, ~0ULL}, {0, 0, 0, 0}, false);
      // Partial mask (cold path, low half all-ones, high half lane 4 active):
      RunAndVerifyFault(Env, Code, Addr, SentinelDst, {~0ULL, ~0ULL, 0x0000'0000'FFFF'FFFFULL, 0ULL}, {0, 0, 0, 0}, false);
    }
  }

  SECTION("128-bit vpgatherdd hot-path and cold-path faults on lane 2 leave XMM0 and Mask untouched") {
    AdvSIMDBMI2Env Env;
    fextl::vector<uint8_t> Code;
    AppendVexGatherRdi(Code, /*W=*/false, /*L=*/false, /*mask=*/2, 0x90, /*dst=*/0, /*idx=*/1, 4);
    Code.push_back(0xC3);

    uint8_t* Base = Env.DataTable() + Env.PageSize / 2;
    const int32_t BadIdx = static_cast<int32_t>((Env.GuardPage() - Base) / 4);
    std::array<int32_t, 4> Idx32 = {0, 1, BadIdx, 2};
    std::array<uint64_t, 4> IdxYmm {};
    std::memcpy(IdxYmm.data(), Idx32.data(), 16);

    // Hot path (all 4 lanes active, lane 2 faults):
    RunAndVerifyFault(Env, Code, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxYmm, {~0ULL, ~0ULL, 0, 0}, true);
    // Cold path (lanes 0, 2 active; lane 1, 3 inactive; lane 2 faults):
    RunAndVerifyFault(Env, Code, reinterpret_cast<uint64_t>(Base), SentinelDst, IdxYmm,
                      {0x0000'0000'FFFF'FFFFULL, 0x0000'0000'FFFF'FFFFULL, 0, 0}, true);
  }
}
#endif

TEST_CASE("BMI2 PDEP/PEXT - constant-mask codegen is branchless and compact across all tiers") {
  AdvSIMDBMI2Env Env(/*SlowVectorPairLoads=*/false, /*IsInstCountCI=*/true);

  auto InstructionsBeforeExitMarker = [](const FEXCore::CPU::CPUBackend::CompiledCode& Compiled, uint64_t GuestRIP) {
    REQUIRE(Compiled.BlockBegin != nullptr);
    REQUIRE(Compiled.EntryPoints.contains(GuestRIP));
    const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Compiled.BlockBegin);
    const uint8_t* EntryPtr = Compiled.EntryPoints.at(GuestRIP);
    const uint8_t* CodeEnd = Compiled.BlockBegin + Header->OffsetToBlockTail;
    REQUIRE(CodeEnd > EntryPtr);
    const std::span<const uint32_t> All {reinterpret_cast<const uint32_t*>(EntryPtr), static_cast<size_t>(CodeEnd - EntryPtr) / 4};
    // IsInstCountCI emits `udf #0x420F` (0x0000420F) immediately before ExitFunction linking.
    const auto EndMarker = std::ranges::find(All, 0x0000420FU);
    REQUIRE(EndMarker != All.end());
    return All.first(static_cast<size_t>(EndMarker - All.begin()));
  };

  auto CheckBMI2Codegen = [&](bool IsPDep, bool Is64Bit, uint64_t Mask, size_t MaxInsns) {
    fextl::vector<uint8_t> MovOnly;
    if (Is64Bit) {
      AppendMovImm64(MovOnly, /*rcx=*/1, Mask);
    } else {
      AppendMovImm32(MovOnly, /*ecx=*/1, static_cast<uint32_t>(Mask));
    }
    auto BaseRes = Env.Compile(MovOnly, 1);
    const auto BaseInsns = InstructionsBeforeExitMarker(BaseRes.CompiledCode, Env.CodeRIP());

    fextl::vector<uint8_t> Code = MovOnly;
    AppendBMI2(Code, IsPDep, Is64Bit, /*rax=*/0, /*rbx=*/3, /*rcx=*/1);
    auto Res = Env.Compile(Code, 2);
    const auto Insns = InstructionsBeforeExitMarker(Res.CompiledCode, Env.CodeRIP());

    size_t BranchCount = 0;
    for (uint32_t W : Insns) {
      if (IsBranchEncoding(W)) {
        ++BranchCount;
      }
    }
    REQUIRE(Insns.size() >= BaseInsns.size());
    const size_t BMI2Count = Insns.size() - BaseInsns.size();
    INFO("IsPDep=" << IsPDep << " Is64Bit=" << Is64Bit << " Mask=0x" << std::hex << Mask << std::dec << " BMI2Count=" << BMI2Count);
    CHECK(BranchCount == 0);
    CHECK(BMI2Count >= 1);
    CHECK(BMI2Count <= MaxInsns);
  };

  for (const bool IsPDep : {false, true}) {
    // Zero and all-ones masks: 1 instruction (mov wzr/xzr or mov).
    CheckBMI2Codegen(IsPDep, true, 0ULL, 1);
    CheckBMI2Codegen(IsPDep, true, ~0ULL, 1);
    CheckBMI2Codegen(IsPDep, false, 0ULL, 1);
    CheckBMI2Codegen(IsPDep, false, 0xFFFF'FFFFULL, 1);
    // Single contiguous run: 1 instruction (ubfx / ubfiz).
    CheckBMI2Codegen(IsPDep, false, 0x00FF'0000ULL, 1);
    CheckBMI2Codegen(IsPDep, true, 0x00FF'FF00'0000'0000ULL, 1);
    // Two disjoint runs: 3 branchless bitfield instructions.
    CheckBMI2Codegen(IsPDep, false, 0xFF00'00FFULL, 3);
    CheckBMI2Codegen(IsPDep, true, 0xFF00'0000'0000'00FFULL, 3);
    // 64-bit Morton 2D: 11 branchless instructions (no helper call, no branches).
    CheckBMI2Codegen(IsPDep, true, 0x5555'5555'5555'5555ULL, 11);
    // 64-bit Morton 3D uses shifted ORs and reuses the guest's lane mask.
    CheckBMI2Codegen(IsPDep, true, 0x0924'9249'2492'4924ULL, 22);
  }
}

TEST_CASE("BMI2 PDEP/PEXT - constant-mask lowering (32/64-bit, all tiers, aliasing, NZCV)") {
  AdvSIMDBMI2Env Env;

  constexpr uint64_t EdgeMasks[] = {
    0x0000'0000'0000'0000ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0x0000'0000'FFFF'FFFFULL, 0xFFFF'FFFF'0000'0000ULL,
    0x0000'0000'0000'0001ULL, 0x8000'0000'0000'0000ULL, 0x0000'0000'8000'0000ULL,
    0x0000'0000'00FF'0000ULL, // single contiguous run
    0x00FF'FFFF'0000'0000ULL, // single high run
    0x8000'0000'0000'0001ULL, // 2 runs at extreme ends
    0x0000'0000'FF00'00FFULL, // 2 runs in 32-bit
    0xFF00'0000'0000'00FFULL, // 2 runs in 64-bit
    0x0F00'0F00'0000'0000ULL, // 2 runs shifted
    0x5555'5555'5555'5555ULL, // Morton 2D even
    0xAAAA'AAAA'AAAA'AAAAULL, // Morton 2D odd
    0x0924'9249'2492'4924ULL, // Morton 3D lane 2
    0x1249'2492'4924'9249ULL, // Morton 3D lane 0
    0x2492'4924'9249'2492ULL, // Morton 3D lane 1
    0x9249'2492'4924'9249ULL, // 22 interleaved bits including bit 63
    0x4924'9249'2492'4924ULL, // 21 interleaved bits starting at bit 2
    0x9249'2492'4924'9240ULL, // 21 interleaved bits ending at bit 63
    0x9249'2492'4924'9200ULL, // 20 interleaved bits ending at bit 63
    0x0F0F'0F0F'0F0F'0F0FULL, // alternating nibbles
    0xF0F0'F0F0'F0F0'F0F0ULL,
    0x00FF'00FF'00FF'00FFULL, // alternating bytes
    0xFF00'FF00'FF00'FF00ULL,
    0x0000'FFFF'0000'FFFFULL, // alternating halfwords
    0x3333'3333'3333'3333ULL, // alternating pairs
    0x0101'0101'0101'0101ULL, // 1 bit per byte (popcount 8)
    0x8080'8080'8080'8080ULL,
    0x7FFF'FFFF'FFFF'FFFEULL, // popcount 62
    0xFEFE'FEFE'FEFE'FEFEULL, // popcount 56
    0x1357'9BDF'2468'ACE0ULL, // irregular dense
    0x0100'0020'0004'0001ULL, // irregular sparse (popcount 4)
    0x0010'4008'0201'8040ULL, // irregular sparse (popcount 7)
    0x0010'4008'0201'8041ULL, // irregular (popcount 8)
  };

  // Add 32 pseudo-random constant masks for broad coverage of general parallel-prefix schedules.
  fextl::vector<uint64_t> Masks(std::begin(EdgeMasks), std::end(EdgeMasks));
  uint64_t Rng = 0x1234'5678'9ABC'DEF0ULL;
  for (int i = 0; i < 32; ++i) {
    Masks.push_back(SplitMix64(Rng));
  }

  for (const bool IsPDep : {false, true}) {
    for (const bool Is64Bit : {false, true}) {
      const unsigned Bits = Is64Bit ? 64 : 32;
      for (size_t mi = 0; mi < Masks.size(); ++mi) {
        const uint64_t Mask = Is64Bit ? Masks[mi] : static_cast<uint32_t>(Masks[mi]);
        // Alternate Dst == Src (rax, rax, rcx) and distinct Dst/Src (rax, rbx, rcx) and Dst == Mask (rcx, rbx, rcx).
        const uint8_t DstGpr = (mi % 3 == 2) ? 1 : 0;
        const uint8_t SrcGpr = (mi % 3 == 1) ? 0 : 3;
        const uint8_t MaskGpr = 1; // rcx

        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        if (Is64Bit) {
          AppendMovImm64(Code, MaskGpr, Mask);
        } else {
          AppendMovImm32(Code, MaskGpr, static_cast<uint32_t>(Mask));
        }
        AppendBMI2(Code, IsPDep, Is64Bit, DstGpr, SrcGpr, MaskGpr);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        // Test 64 inputs per constant mask (edge values + randomized).
        for (int si = 0; si < 64; ++si) {
          uint64_t Src = 0;
          switch (si) {
          case 0: Src = 0; break;
          case 1: Src = ~0ULL; break;
          case 2: Src = 0x5555'5555'5555'5555ULL; break;
          case 3: Src = 0xAAAA'AAAA'AAAA'AAAAULL; break;
          case 4: Src = 1ULL; break;
          case 5: Src = 1ULL << (Bits - 1); break;
          default: Src = SplitMix64(Rng); break;
          }

          auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
          // Seed upper 32 bits of Dst with poison to verify 32-bit ops zero-extend!
          Gregs[DstGpr] = 0xDEAD'BEEF'CAFE'BABEULL;
          Gregs[SrcGpr] = Src;
          const uint64_t FlagIn = (si & 1) ? 0x8D5ULL : 0x041ULL;
          Gregs[FEXCore::X86State::REG_R10] = FlagIn;
          Gregs[FEXCore::X86State::REG_R11] = 0;

          Env.RunLoadedGuest();

          const uint64_t Expected = IsPDep ? RefPDep(Src, Mask, Bits) : RefPExt(Src, Mask, Bits);
          const uint64_t Got = Gregs[DstGpr];
          INFO("Const IsPDep=" << IsPDep << " Bits=" << Bits << " Mask=0x" << std::hex << Mask << " Src=0x" << Src);
          REQUIRE(Got == Expected);
          CHECK((Gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
        }
      }
    }
  }
}

TEST_CASE("BMI2 PDEP/PEXT - variable-mask Dispatcher helper (all popcounts, aliasing, NZCV, 12000+ fuzz pairs)") {
  AdvSIMDBMI2Env Env;

  // First test all register-aliasing combinations & NZCV preservation on edge masks across all popcounts 0..64.
  for (const bool IsPDep : {false, true}) {
    for (const bool Is64Bit : {false, true}) {
      const unsigned Bits = Is64Bit ? 64 : 32;
      struct AliasCase {
        uint8_t Dst;
        uint8_t Src;
        uint8_t Mask;
      };
      constexpr AliasCase Aliases[] = {
        {0, 3, 1}, // distinct: rax, rbx, rcx
        {0, 0, 1}, // Dst == Src
        {0, 3, 0}, // Dst == Mask
        {0, 1, 1}, // Src == Mask
        {0, 0, 0}, // Dst == Src == Mask
      };

      for (const auto& A : Aliases) {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendBMI2(Code, IsPDep, Is64Bit, A.Dst, A.Src, A.Mask);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        uint64_t Rng = 0xCAFE'BABE'0123'4567ULL;
        // Test every single-bit mask, contiguous runs, popcounts 0..Bits (covering zero, contiguous, sparse <=7, butterfly >=8).
        for (unsigned k = 0; k <= Bits; ++k) {
          uint64_t Mask = 0;
          if (k == 0) {
            Mask = 0;
          } else if (k == Bits) {
            Mask = (Bits == 64) ? ~0ULL : 0xFFFF'FFFFULL;
          } else if ((k & 1U) == 0) {
            // Contiguous run of length k shifted by (k % (Bits - k + 1)).
            const unsigned Shift = (k * 3) % (Bits - k + 1);
            Mask = ((1ULL << k) - 1ULL) << Shift;
          } else {
            // Non-contiguous mask of exact popcount k.
            unsigned Set = 0;
            while (Set < k) {
              const unsigned Bit = static_cast<unsigned>(SplitMix64(Rng) % Bits);
              if (((Mask >> Bit) & 1ULL) == 0) {
                Mask |= (1ULL << Bit);
                ++Set;
              }
            }
          }

          const uint64_t Src = (A.Src == A.Mask) ? Mask : SplitMix64(Rng);
          auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
          Gregs[A.Dst] = 0xBAAD'F00D'DEAD'BEEFULL;
          Gregs[A.Src] = Src;
          Gregs[A.Mask] = Mask;
          const uint64_t FlagIn = (k & 1U) ? 0x8D5ULL : 0x004ULL;
          Gregs[FEXCore::X86State::REG_R10] = FlagIn;
          Gregs[FEXCore::X86State::REG_R11] = 0;

          Env.RunLoadedGuest();

          const uint64_t Expected = IsPDep ? RefPDep(Src, Mask, Bits) : RefPExt(Src, Mask, Bits);
          INFO("VarAlias IsPDep=" << IsPDep << " Bits=" << Bits << " k=" << k << " Mask=0x" << std::hex << Mask);
          REQUIRE(Gregs[A.Dst] == Expected);
          CHECK((Gregs[FEXCore::X86State::REG_R11] & 0x8D5ULL) == FlagIn);
        }
      }
    }
  }

  // Batch fuzz 12,000 randomized (src, mask) pairs across all 4 variants (3,000 each) in a tight guest loop!
  struct FuzzEntry {
    uint64_t Src;
    uint64_t Mask;
    uint64_t Out;
  };
  constexpr size_t CountPerVariant = 3000;
  fextl::vector<FuzzEntry> Entries(CountPerVariant);
  uint64_t Rng = 0xF00D'CAFE'9876'5432ULL;

  for (const bool IsPDep : {false, true}) {
    for (const bool Is64Bit : {false, true}) {
      const unsigned Bits = Is64Bit ? 64 : 32;
      for (size_t i = 0; i < CountPerVariant; ++i) {
        const uint64_t Src = SplitMix64(Rng);
        uint64_t Mask = SplitMix64(Rng);
        // Bias some entries to sparse masks (popcount 0..8) and dense masks (popcount 56..64) in addition to uniform.
        if ((i & 7) == 0) {
          Mask &= SplitMix64(Rng) & SplitMix64(Rng); // sparse
        } else if ((i & 7) == 1) {
          Mask |= SplitMix64(Rng) | SplitMix64(Rng); // dense
        } else if ((i & 7) == 2) {
          // Exact random contiguous run
          const unsigned Len = static_cast<unsigned>((SplitMix64(Rng) % Bits) + 1);
          const unsigned Sh = static_cast<unsigned>(SplitMix64(Rng) % (Bits - Len + 1));
          Mask = (Len == 64 ? ~0ULL : ((1ULL << Len) - 1ULL)) << Sh;
        }
        Entries[i] = {Src, Mask, 0xDEAD'BEEF'CAFE'BABEULL};
      }

      // Guest loop: rdi = &Entries[0], rdx = CountPerVariant
      // loop:
      //   mov rbx, [rdi + 0]     ; 48 8B 1F
      //   mov rcx, [rdi + 8]     ; 48 8B 4F 08
      //   pdep/pext rax/eax, rbx/ebx, rcx/ecx
      //   mov [rdi + 16], rax    ; 48 89 47 10
      //   add rdi, 24            ; 48 83 C7 18
      //   dec rdx                ; 48 FF CA
      //   jnz loop               ; 75 rel8
      //   ret                    ; C3
      fextl::vector<uint8_t> Code;
      const size_t LoopStart = Code.size();
      Code.insert(Code.end(), {0x48, 0x8B, 0x1F});       // mov rbx, [rdi]
      Code.insert(Code.end(), {0x48, 0x8B, 0x4F, 0x08}); // mov rcx, [rdi + 8]
      AppendBMI2(Code, IsPDep, Is64Bit, /*rax=*/0, /*rbx=*/3, /*rcx=*/1);
      Code.insert(Code.end(), {0x48, 0x89, 0x47, 0x10}); // mov [rdi + 16], rax
      Code.insert(Code.end(), {0x48, 0x83, 0xC7, 0x18}); // add rdi, 24
      Code.insert(Code.end(), {0x48, 0xFF, 0xCA});       // dec rdx
      const int8_t Rel = static_cast<int8_t>(static_cast<intptr_t>(LoopStart) - static_cast<intptr_t>(Code.size() + 2));
      Code.insert(Code.end(), {0x75, static_cast<uint8_t>(Rel)}); // jnz LoopStart
      Code.push_back(0xC3);                                       // ret

      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = CountPerVariant;
      Env.RunGuest(Code, reinterpret_cast<uint64_t>(Entries.data()));

      for (size_t i = 0; i < CountPerVariant; ++i) {
        const uint64_t Expected = IsPDep ? RefPDep(Entries[i].Src, Entries[i].Mask, Bits) : RefPExt(Entries[i].Src, Entries[i].Mask, Bits);
        if (Entries[i].Out != Expected) {
          INFO("Fuzz mismatch IsPDep=" << IsPDep << " Bits=" << Bits << " i=" << i << " Src=0x" << std::hex << Entries[i].Src << " Mask=0x"
                                       << Entries[i].Mask << " Got=0x" << Entries[i].Out << " Exp=0x" << Expected);
          REQUIRE(Entries[i].Out == Expected);
        }
      }
    }
  }
}
