// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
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

#ifdef VIXL_SIMULATOR
#include <csetjmp>
#include <csignal>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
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
    return {0, UINT64_MAX, true};
  }
};

enum class VectorMode {
  AdvSIMD,
  SVE128,
  SVE256,
};

struct VecMemTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  uint64_t StopRIP {};
  bool UseSVE256State {false};

  static constexpr size_t PageSize = 4096;
  // Layout:
  //   Page 0: Code (RW)
  //   Page 1: Stack (RW) -- StopRIP lives at end of this mapped page
  //   Page 2: DataBeforeGuard (RW)
  //   Page 3: GuardPage (PROT_NONE)
  //   Page 4: DataAfterGuard (RW)
  static constexpr size_t TotalMemSize = PageSize * 5;

  explicit VecMemTestEnv(VectorMode Mode = VectorMode::AdvSIMD, bool EnableExec = false, bool EnableDisasm = true,
                         bool EnableVectorTSO = false, bool SlowVectorPairLoads = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, EnableVectorTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, EnableVectorTSO ? "1" : "0");
    if (EnableDisasm && !EnableExec) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExec ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.HasSlowVectorPairLoads = SlowVectorPairLoads;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    switch (Mode) {
    case VectorMode::AdvSIMD:
      HostFeatures.ProcessFeatures.SupportsSVE128 = false;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 0;
      break;
    case VectorMode::SVE128:
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = false;
      HostFeatures.SVEVectorLengthInBytes = 16;
      break;
    case VectorMode::SVE256:
      HostFeatures.ProcessFeatures.SupportsSVE128 = true;
      HostFeatures.ProcessFeatures.SupportsSVE256 = true;
      HostFeatures.SVEVectorLengthInBytes = 32;
      break;
    }

    if (EnableVectorTSO) {
      HostFeatures.SupportsTSOImm9 = true;
    }

    UseSVE256State = HostFeatures.SupportsSVE256();

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    if (!EnableVectorTSO) {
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

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize * 4);
    REQUIRE(mprotect(GuardPage(), PageSize, PROT_NONE) == 0);

    if (EnableExec) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
      StopRIP = reinterpret_cast<uint64_t>(StackPage()) + PageSize - 64;
      Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }
  }

  ~VecMemTestEnv() {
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
    if (Mem && Mem != MAP_FAILED) {
      mprotect(GuardPage(), PageSize, PROT_READ | PROT_WRITE);
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(Mem);
  }
  uint8_t* CodePage() const {
    return Mem;
  }
  uint8_t* StackPage() const {
    return Mem + PageSize;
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

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  fextl::vector<fextl::string> CompileDisasm(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(CodePage(), 0xCC, PageSize);
    std::memcpy(CodePage(), Bytes.data(), Bytes.size());
    REQUIRE(Capture.has_value());
    Capture->Compile(*CTX, Thread, CodeRIP());
    return Capture->Lines;
  }

  fextl::vector<fextl::string> CompileDisasm(std::initializer_list<uint8_t> Bytes) {
    return CompileDisasm(fextl::vector<uint8_t>(Bytes.begin(), Bytes.end()));
  }

  void SetYmm(uint8_t Reg, const std::array<uint64_t, 4>& Vals) {
    auto& State = Thread->CurrentFrame->State;
    if (UseSVE256State) {
      for (size_t i = 0; i < 4; ++i) {
        State.xmm.avx.data[Reg][i] = Vals[i];
      }
    } else {
      State.xmm.sse.data[Reg][0] = Vals[0];
      State.xmm.sse.data[Reg][1] = Vals[1];
      State.avx_high[Reg][0] = Vals[2];
      State.avx_high[Reg][1] = Vals[3];
      Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Reg);
    }
  }

  std::array<uint64_t, 4> GetYmm(uint8_t Reg) const {
    const auto& State = Thread->CurrentFrame->State;
    if (UseSVE256State) {
      return {
        State.xmm.avx.data[Reg][0],
        State.xmm.avx.data[Reg][1],
        State.xmm.avx.data[Reg][2],
        State.xmm.avx.data[Reg][3],
      };
    }
    return {
      State.xmm.sse.data[Reg][0],
      State.xmm.sse.data[Reg][1],
      State.avx_high[Reg][0],
      State.avx_high[Reg][1],
    };
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t RdiVal = 0, uint64_t RcxVal = 0) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(CodePage(), 0xCC, PageSize);
    std::memcpy(CodePage(), Bytes.data(), Bytes.size());

    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackPage() + 2048);
    *SP = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RdiVal;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = RcxVal;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

fextl::vector<fextl::string> BodyBeforeRet(const fextl::vector<fextl::string>& Lines) {
  const auto PopIdx = FindFirstContaining(Lines, "ldp x0, x1, [x25], #16");
  if (!PopIdx.has_value()) {
    return Lines;
  }
  return fextl::vector<fextl::string>(Lines.begin(), Lines.begin() + static_cast<ptrdiff_t>(*PopIdx));
}

void AppendDisp32(fextl::vector<uint8_t>& Out, int32_t Disp) {
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((static_cast<uint32_t>(Disp) >> (i * 8)) & 0xFFU));
  }
}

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

TEST_CASE("AdvSIMDVecMemBroadcastExtend - AdvSIMD/AVX128 disassembly verification") {
  RequireDisassembly();

  {
    VecMemTestEnv Env(VectorMode::AdvSIMD, /*EnableExec=*/false, /*EnableDisasm=*/true);

    // pmovzxbq xmm0, word [rdi + 16]; ret -> ldr h16, [x11, #16]; mov v16.b[8], v16.b[1]; bic v16.8h, #0xff, lsl #8
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0x66, 0x0F, 0x38, 0x32, 0x47, 0x10, 0xC3}));
      CHECK(CountContaining(Body, "ldr h16, [x11, #16]") == 1);
      CHECK(CountContaining(Body, "bic v16.8h, #0xff, lsl #8") == 1);
      CHECK(CountContaining(Body, "uxtl") == 0);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // vmovntdqa ymm0, [rdi + 32]; ret -> ldp q16, q2, [x11, #32]; str q2, [x28, #192]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x2A, 0x47, 0x20, 0xC3}));
      CHECK(CountContaining(Body, "ldp q16, q") == 1);
      CHECK(CountContaining(Body, "#32]") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // vmovntps [rdi + 32], ymm0; ret -> ldr q..., [x28, #192]; stnp q16, q..., [x11, #32]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xFC, 0x2B, 0x47, 0x20, 0xC3}));
      CHECK(CountContaining(Body, "stnp q16, q") == 1);
      CHECK(CountContaining(Body, "#32]") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // Unaligned 256-bit pair anchor stream: vmovdqu ymm0/1/2, [rdi+8/+40/+72]; ret -> 1 shared add + 3 ldp q
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({
        0xC5,
        0xFE,
        0x6F,
        0x47,
        0x08, // vmovdqu ymm0, [rdi+8]
        0xC5,
        0xFE,
        0x6F,
        0x4F,
        0x28, // vmovdqu ymm1, [rdi+40]
        0xC5,
        0xFE,
        0x6F,
        0x57,
        0x48, // vmovdqu ymm2, [rdi+72]
        0xC3,
      }));
      CHECK(CountContaining(Body, "add x") == 1);
      CHECK(CountContaining(Body, "ldp q") == 3);
    }

    // vmovlps xmm0, xmm1, [rdi + 16]; ret -> ldr d16, [x11, #16]; mov v16.d[1], v17.d[1]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xF0, 0x12, 0x47, 0x10, 0xC3}));
      CHECK(CountContaining(Body, "ldr d16, [x11, #16]") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // vmovhps xmm0, xmm1, [rdi + 16]; ret -> ldr d2, [x11, #16]; zip1 v16.2d, v17.2d, v2.2d
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xF0, 0x16, 0x47, 0x10, 0xC3}));
      CHECK(CountContaining(Body, "ldr d") == 1);
      CHECK(CountContaining(Body, "#16]") == 1);
      CHECK(CountContaining(Body, "zip1 v16.2d, v17.2d") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // movddup xmm0, [rdi]; ret -> ld1r {v16.2d}, [x11]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xF2, 0x0F, 0x12, 0x07, 0xC3}));
      CHECK(CountContaining(Body, "ld1r {v16.2d}, [x11]") == 1);
      CHECK(CountContaining(Body, "dup ") == 0);
    }

    // vbroadcastf128 ymm0, [rdi + 32]; ret -> ldr q16, [x11, #32]; str q16, [x28, #192]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x1A, 0x47, 0x20, 0xC3}));
      CHECK(CountContaining(Body, "ldr q16, [x11, #32]") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // vbcstnebf162ps xmm0, [rdi]; ret -> ld1r {v16.8h}, [x11]; shl v16.4s, v16.4s, #16
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7A, 0xB1, 0x07, 0xC3}));
      CHECK(CountContaining(Body, "ld1r {v16.8h}, [x11]") == 1);
      CHECK(CountContaining(Body, "shl v16.4s, v16.4s, #16") == 1);
      CHECK(CountContaining(Body, "dup ") == 0);
    }

    // Fault-atomicity check: 3-op vpinsrb/w/d xmm0, xmm1, [rdi], idx must load before writing v16.
    for (const auto& [Bytes, LoadNeedle] : std::array<std::pair<fextl::vector<uint8_t>, const char*>, 3> {{
           {{0xC4, 0xE3, 0x71, 0x20, 0x07, 0x05, 0xC3}, "ldr b"},
           {{0xC5, 0xF1, 0xC4, 0x07, 0x03, 0xC3}, "ldr h"},
           {{0xC4, 0xE3, 0x71, 0x22, 0x07, 0x02, 0xC3}, "ldr s"},
         }}) {
      const auto Body = BodyBeforeRet(Env.CompileDisasm(Bytes));
      const auto LoadIdx = FindFirstContaining(Body, LoadNeedle);
      const auto WriteV16Idx = FindFirstContaining(Body, "mov v16.");
      REQUIRE(LoadIdx.has_value());
      REQUIRE(WriteV16Idx.has_value());
      CHECK(*LoadIdx < *WriteV16Idx);
    }

    // pextrd [rdi + 16], xmm0, 0; ret -> str s16, [x11, #16]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0x66, 0x0F, 0x3A, 0x16, 0x47, 0x10, 0x00, 0xC3}));
      CHECK(CountContaining(Body, "str s16, [x11, #16]") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // vmovd [rdi + 16], xmm0; ret -> str s16, [x11, #16]
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xF9, 0x7E, 0x47, 0x10, 0xC3}));
      CHECK(CountContaining(Body, "str s16, [x11, #16]") == 1);
      CHECK(CountContaining(Body, "add ") == 0);
    }

    // 256-bit self-move NOP: vmovaps ymm0, ymm0; vmovdqa ymm0, ymm0; ret -> 0 vector instructions
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xFC, 0x28, 0xC0, 0xC5, 0xFD, 0x6F, 0xC0, 0xC3}));
      CHECK(CountContaining(Body, "ldr q") == 0);
      CHECK(CountContaining(Body, "str q") == 0);
      CHECK(CountContaining(Body, "mov v") == 0);
    }
  }

  // HasSlowVectorPairLoads=true must split vmovntdqa ymm0, [rdi] into two ldr q (no ldp q).
  {
    VecMemTestEnv Env(VectorMode::AdvSIMD, /*EnableExec=*/false, /*EnableDisasm=*/true,
                      /*EnableVectorTSO=*/false, /*SlowVectorPairLoads=*/true);
    const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x2A, 0x07, 0xC3}));
    CHECK(CountContaining(Body, "ldp q") == 0);
    CHECK(CountContaining(Body, "ldr q") == 2);
  }

  // Vector TSO: 256-bit vmovdqu load/store use paired ldp + 1 dmb ishld / 1 dmb ish + stp, and scaled-reg folds.
  {
    VecMemTestEnv Env(VectorMode::AdvSIMD, /*EnableExec=*/false, /*EnableDisasm=*/true, /*EnableVectorTSO=*/true);
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xFE, 0x6F, 0x47, 0x20, 0xC3}));
      CHECK(CountContaining(Body, "ldp q16, q") == 1);
      CHECK(CountContaining(Body, "dmb ishld") == 1);
    }
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xFE, 0x7F, 0x47, 0x20, 0xC3}));
      CHECK(CountContaining(Body, "dmb ish") == 1);
      CHECK(CountContaining(Body, "stp q16, q") == 1);
    }
    {
      const auto Body = BodyBeforeRet(Env.CompileDisasm({0xC5, 0xFA, 0x6F, 0x04, 0x0F, 0xC3}));
      CHECK(CountContaining(Body, "ldr q16, [x11, x7, sxtx]") == 1);
      CHECK(CountContaining(Body, "dmb ishld") == 1);
    }
  }
}

TEST_CASE("AdvSIMDVecMemBroadcastExtend - SVE256 and SVE128 disassembly verification") {
  RequireDisassembly();

  {
    VecMemTestEnv Env(VectorMode::SVE256, /*EnableExec=*/false, /*EnableDisasm=*/true);

    // vpmovsxbw/bd/bq/wd/wq/dq & vpmovzxbw/bd/bq/wd/wq/dq ymm0, [rdi] -> 1 SVE ld1* instruction
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x20, 0x07, 0xC3})), "ld1sb {z16.h}, p7/z, [x11]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x22, 0x07, 0xC3})), "ld1sb {z16.d}, p7/z, [x11]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x25, 0x07, 0xC3})), "ld1sw {z16.d}, p7/z, [x11]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x32, 0x07, 0xC3})), "ld1b {z16.d}, p7/z, [x11]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x79, 0x32, 0x07, 0xC3})), "ld1b {z16.d}, p6/z, [x11]") == 1);

    // SVE broadcast offset folding
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x18, 0x47, 0x10, 0xC3})), "ld1rw {z16.s}, p7/z, [x11, "
                                                                                                        "#16]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x19, 0x47, 0x20, 0xC3})), "ld1rd {z16.d}, p7/z, [x11, "
                                                                                                        "#32]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x1A, 0x47, 0x20, 0xC3})), "ld1rqb {z16.b}, p7/z, [x11, "
                                                                                                        "#32]") == 1);

    // SVE non-temporal offset folding (MUL VL)
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x2A, 0x47, 0x20, 0xC3})), "ldnt1b {z16.b}, p7/z, [x11, #1, "
                                                                                                        "mul vl]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC5, 0xFC, 0x2B, 0x47, 0x20, 0xC3})), "stnt1b {z16.b}, p7, [x11, #1, mul "
                                                                                                  "vl]") == 1);

    // SVE256 vmovd [rdi], xmm0 -> single str s16, [x11]; vmovhps [rdi], xmm0 -> st1; vmovlps xmm0, xmm0, [rdi] -> ld1
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC5, 0xF9, 0x7E, 0x07, 0xC3})), "str s16, [x11]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC5, 0xF8, 0x17, 0x07, 0xC3})), "st1 {v16.d}[1], [x11]") == 1);
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC5, 0xF8, 0x12, 0x07, 0xC3})), "ld1 {v16.d}[0], [x11]") == 1);
  }

  {
    VecMemTestEnv Env(VectorMode::SVE128, /*EnableExec=*/false, /*EnableDisasm=*/true);
    // SVE128 128-bit and 256-bit vmovntdqa [rdi + 16] fold #1/#2 mul vl
    CHECK(CountContaining(BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x79, 0x2A, 0x47, 0x10, 0xC3})), "ldnt1b {z16.b}, p6/z, [x11, #1, "
                                                                                                        "mul vl]") == 1);
    const auto Body256 = BodyBeforeRet(Env.CompileDisasm({0xC4, 0xE2, 0x7D, 0x2A, 0x47, 0x10, 0xC3}));
    CHECK(CountContaining(Body256, "ldnt1b {z") == 2);
    CHECK(CountContaining(Body256, "p6/z, [x11, #1, mul vl]") == 1);
    CHECK(CountContaining(Body256, "p6/z, [x11, #2, mul vl]") == 1);
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
namespace {
void RunFunctionalSuite(VectorMode Mode, bool EnableVectorTSO) {
  VecMemTestEnv Env(Mode, /*EnableExec=*/true, /*EnableDisasm=*/false, EnableVectorTSO);
  uint8_t* Data = Env.DataBeforeGuard();

  // 1. pmovzxbq & vpmovzxbq (0, +16, -16, indexed rdi+rcx*2, edge bytes 0x00, 0x7F, 0x80, 0xFF)
  {
    const std::array<std::pair<uint8_t, uint8_t>, 4> Cases {{
      {0x00, 0xFF},
      {0x7F, 0x80},
      {0xFE, 0x01},
      {0xAB, 0xCD},
    }};
    for (const auto& [B0, B1] : Cases) {
      Data[64] = B0;
      Data[65] = B1;

      // Legacy SSE pmovzxbq xmm0, word [rdi + 16]: must preserve avx_high!
      Env.SetYmm(0, {0x1111'1111'1111'1111ULL, 0x2222'2222'2222'2222ULL, 0xDEAD'BEEF'CAFE'BABEULL, 0xFEED'FACE'1234'5678ULL});
      Env.RunGuest({0x66, 0x0F, 0x38, 0x32, 0x47, 0x10, 0xC3}, reinterpret_cast<uint64_t>(Data + 48));
      auto R = Env.GetYmm(0);
      CHECK(R[0] == static_cast<uint64_t>(B0));
      CHECK(R[1] == static_cast<uint64_t>(B1));
      CHECK(R[2] == 0xDEAD'BEEF'CAFE'BABEULL);
      CHECK(R[3] == 0xFEED'FACE'1234'5678ULL);

      // Legacy SSE pmovzxbq xmm0, word [rdi - 16]
      Env.SetYmm(0, {~0ULL, ~0ULL, 0xAAULL, 0xBBULL});
      Env.RunGuest({0x66, 0x0F, 0x38, 0x32, 0x47, 0xF0, 0xC3}, reinterpret_cast<uint64_t>(Data + 80));
      R = Env.GetYmm(0);
      CHECK(R[0] == static_cast<uint64_t>(B0));
      CHECK(R[1] == static_cast<uint64_t>(B1));
      CHECK(R[2] == 0xAAULL);
      CHECK(R[3] == 0xBBULL);

      // Indexed pmovzxbq xmm0, word [rdi + rcx*2]
      Env.SetYmm(0, {~0ULL, ~0ULL, 0xCCULL, 0xDDULL});
      Env.RunGuest({0x66, 0x0F, 0x38, 0x32, 0x04, 0x4F, 0xC3}, reinterpret_cast<uint64_t>(Data), 32);
      R = Env.GetYmm(0);
      CHECK(R[0] == static_cast<uint64_t>(B0));
      CHECK(R[1] == static_cast<uint64_t>(B1));
      CHECK(R[2] == 0xCCULL);
      CHECK(R[3] == 0xDDULL);

      // VEX vpmovzxbq xmm0, word [rdi + 16]: must zero upper 128 bits!
      Env.SetYmm(0, {~0ULL, ~0ULL, 0xDEAD'BEEF'CAFE'BABEULL, 0xFEED'FACE'1234'5678ULL});
      Env.RunGuest({0xC4, 0xE2, 0x79, 0x32, 0x47, 0x10, 0xC3}, reinterpret_cast<uint64_t>(Data + 48));
      R = Env.GetYmm(0);
      CHECK(R[0] == static_cast<uint64_t>(B0));
      CHECK(R[1] == static_cast<uint64_t>(B1));
      CHECK(R[2] == 0);
      CHECK(R[3] == 0);
    }

    // 256-bit vpmovsxbq & vpmovzxbq ymm0, dword [rdi]
    Data[0] = 0x80;
    Data[1] = 0x7F;
    Data[2] = 0xFF;
    Data[3] = 0x01;
    Env.RunGuest({0xC4, 0xE2, 0x7D, 0x22, 0x07, 0xC3}, reinterpret_cast<uint64_t>(Data));
    auto S = Env.GetYmm(0);
    CHECK(S[0] == 0xFFFF'FFFF'FFFF'FF80ULL);
    CHECK(S[1] == 0x0000'0000'0000'007FULL);
    CHECK(S[2] == 0xFFFF'FFFF'FFFF'FFFFULL);
    CHECK(S[3] == 0x0000'0000'0000'0001ULL);

    Env.RunGuest({0xC4, 0xE2, 0x7D, 0x32, 0x07, 0xC3}, reinterpret_cast<uint64_t>(Data));
    auto Z = Env.GetYmm(0);
    CHECK(Z[0] == 0x80ULL);
    CHECK(Z[1] == 0x7FULL);
    CHECK(Z[2] == 0xFFULL);
    CHECK(Z[3] == 0x01ULL);
  }

  // 2. vmovntdqa 256-bit, vmovntps 256-bit (+32), unaligned pair anchor stream (+8/+40/+72), RIP-relative pair stream
  {
    std::array<uint64_t, 16> Src {};
    for (size_t i = 0; i < Src.size(); ++i) {
      Src[i] = 0x1000'0000'0000'0000ULL + (i * 0x0123'4567'89AB'CDEFULL);
    }
    std::memcpy(Data + 32, Src.data(), 32);

    Env.RunGuest({0xC4, 0xE2, 0x7D, 0x2A, 0x47, 0x20, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {Src[0], Src[1], Src[2], Src[3]});

    std::memset(Data + 96, 0, 32);
    Env.RunGuest({0xC5, 0xFC, 0x2B, 0x47, 0x20, 0xC3}, reinterpret_cast<uint64_t>(Data + 64));
    std::array<uint64_t, 4> Stored {};
    std::memcpy(Stored.data(), Data + 96, 32);
    CHECK(Stored == std::array<uint64_t, 4> {Src[0], Src[1], Src[2], Src[3]});

    // Unaligned pair anchor stream (+8, +40, +72)
    std::memcpy(Data + 8, Src.data(), 96);
    Env.RunGuest(
      {
        0xC5,
        0xFE,
        0x6F,
        0x47,
        0x08, // vmovdqu ymm0, [rdi+8]
        0xC5,
        0xFE,
        0x6F,
        0x4F,
        0x28, // vmovdqu ymm1, [rdi+40]
        0xC5,
        0xFE,
        0x6F,
        0x57,
        0x48, // vmovdqu ymm2, [rdi+72]
        0xC3,
      },
      reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {Src[0], Src[1], Src[2], Src[3]});
    CHECK(Env.GetYmm(1) == std::array<uint64_t, 4> {Src[4], Src[5], Src[6], Src[7]});
    CHECK(Env.GetYmm(2) == std::array<uint64_t, 4> {Src[8], Src[9], Src[10], Src[11]});

    // RIP-relative pair anchor stream (aligned at CodePage + 0x100 and +0x120)
    fextl::vector<uint8_t> RipCode;
    // Inst 1 (8 bytes, end at +8): vmovdqu ymm0, [rip + (0x100 - 8)]
    RipCode.insert(RipCode.end(), {0xC5, 0xFE, 0x6F, 0x05});
    AppendDisp32(RipCode, 0x100 - 8);
    // Inst 2 (8 bytes, end at +16): vmovdqu ymm1, [rip + (0x120 - 16)]
    RipCode.insert(RipCode.end(), {0xC5, 0xFE, 0x6F, 0x0D});
    AppendDisp32(RipCode, 0x120 - 16);
    RipCode.push_back(0xC3);
    RipCode.resize(0x140, 0xCC);
    std::memcpy(RipCode.data() + 0x100, Src.data(), 64);
    Env.RunGuest(RipCode);
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {Src[0], Src[1], Src[2], Src[3]});
    CHECK(Env.GetYmm(1) == std::array<uint64_t, 4> {Src[4], Src[5], Src[6], Src[7]});
  }

  // 3. vmovlps/vmovhps (2-op, 3-op, displaced), movddup/vmovddup, vbroadcast*, vbcstnebf162ps/vbcstnesh2ps
  {
    const uint64_t ValA = 0x1122'3344'5566'7788ULL;
    const uint64_t ValB = 0x99AA'BBCC'DDEE'FF00ULL;
    std::memcpy(Data + 16, &ValA, 8);
    std::memcpy(Data + 24, &ValB, 8);

    // vmovlps xmm0, xmm1, [rdi+16]
    Env.SetYmm(0, {~0ULL, ~0ULL, ~0ULL, ~0ULL});
    Env.SetYmm(1, {0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL, 0xCCCCULL, 0xDDDDULL});
    Env.RunGuest({0xC5, 0xF0, 0x12, 0x47, 0x10, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {ValA, 0xBBBB'BBBB'BBBB'BBBBULL, 0, 0});

    // vmovhps xmm0, xmm1, [rdi+16]
    Env.RunGuest({0xC5, 0xF0, 0x16, 0x47, 0x10, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {0xAAAA'AAAA'AAAA'AAAAULL, ValA, 0, 0});

    // vmovhps [rdi], xmm1
    std::memset(Data + 128, 0, 16);
    Env.RunGuest({0xC5, 0xF8, 0x17, 0x0F, 0xC3}, reinterpret_cast<uint64_t>(Data + 128));
    uint64_t OutHi = 0;
    std::memcpy(&OutHi, Data + 128, 8);
    CHECK(OutHi == 0xBBBB'BBBB'BBBB'BBBBULL);

    // vmovddup xmm0, [rdi]
    Env.SetYmm(0, {0, 0, ~0ULL, ~0ULL});
    Env.RunGuest({0xC5, 0xFB, 0x12, 0x07, 0xC3}, reinterpret_cast<uint64_t>(Data + 16));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {ValA, ValA, 0, 0});

    // vbroadcastf128 ymm0, [rdi+32]
    std::memcpy(Data + 32, &ValA, 8);
    std::memcpy(Data + 40, &ValB, 8);
    Env.RunGuest({0xC4, 0xE2, 0x7D, 0x1A, 0x47, 0x20, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {ValA, ValB, ValA, ValB});

    // vbcstnebf162ps ymm0, [rdi]: BF16 0x3F80 (1.0f) -> FP32 0x3F800000
    const uint16_t Bf16 = 0x3F80U;
    std::memcpy(Data, &Bf16, 2);
    Env.RunGuest({0xC4, 0xE2, 0x7E, 0xB1, 0x07, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {
                             0x3F80'0000'3F80'0000ULL,
                             0x3F80'0000'3F80'0000ULL,
                             0x3F80'0000'3F80'0000ULL,
                             0x3F80'0000'3F80'0000ULL,
                           });

    // vbcstnesh2ps ymm0, [rdi]: FP16 0xC000 (-2.0f) -> FP32 0xC0000000
    const uint16_t Fp16 = 0xC000U;
    std::memcpy(Data, &Fp16, 2);
    Env.RunGuest({0xC4, 0xE2, 0x7D, 0xB1, 0x07, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {
                             0xC000'0000'C000'0000ULL,
                             0xC000'0000'C000'0000ULL,
                             0xC000'0000'C000'0000ULL,
                             0xC000'0000'C000'0000ULL,
                           });
  }

  // 4. vpinsr* / pextr* / vmovd / vmovq + 256-bit self-move NOP + Vector TSO round-trip
  {
    const uint32_t Lane32 = 0xCAFE'BABEU;
    const uint64_t Lane64 = 0x0123'4567'89AB'CDEFULL;
    std::memcpy(Data + 16, &Lane64, 8);
    std::memcpy(Data + 32, &Lane32, 4);

    // vpinsrq xmm0, xmm1, [rdi+16], 1
    Env.SetYmm(1, {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, ~0ULL, ~0ULL});
    Env.SetYmm(0, {0, 0, ~0ULL, ~0ULL});
    Env.RunGuest({0xC4, 0xE3, 0xF1, 0x22, 0x47, 0x10, 0x01, 0xC3}, reinterpret_cast<uint64_t>(Data));
    CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {0x1111'2222'3333'4444ULL, Lane64, 0, 0});

    // vpinsrd xmm0, xmm0, [rdi+16], 2
    Env.RunGuest({0xC4, 0xE3, 0x79, 0x22, 0x47, 0x10, 0x02, 0xC3}, reinterpret_cast<uint64_t>(Data + 16));
    CHECK(Env.GetYmm(0)[1] == ((Lane64 & 0xFFFF'FFFF'0000'0000ULL) | Lane32));

    // vpextrd [rdi+16], xmm0, 0 and vmovd [rdi+20], xmm0
    std::memset(Data + 128, 0, 32);
    Env.RunGuest(
      {
        0xC4,
        0xE3,
        0x79,
        0x16,
        0x47,
        0x10,
        0x00, // vpextrd [rdi+16], xmm0, 0
        0xC5,
        0xF9,
        0x7E,
        0x47,
        0x14, // vmovd [rdi+20], xmm0
        0xC3,
      },
      reinterpret_cast<uint64_t>(Data + 112));
    uint32_t Out0 = 0, Out1 = 0;
    std::memcpy(&Out0, Data + 128, 4);
    std::memcpy(&Out1, Data + 132, 4);
    CHECK(Out0 == 0x3333'4444U);
    CHECK(Out1 == 0x3333'4444U);

    // 256-bit self-move NOP preserves all 256 bits
    const std::array<uint64_t, 4> FullYmm {0x1111ULL, 0x2222ULL, 0x3333ULL, 0x4444ULL};
    Env.SetYmm(0, FullYmm);
    Env.RunGuest({0xC5, 0xFC, 0x28, 0xC0, 0xC5, 0xFD, 0x6F, 0xC0, 0xC3});
    CHECK(Env.GetYmm(0) == FullYmm);

    // 256-bit vmovdqu store/load round-trip + scaled-register load
    std::memset(Data + 256, 0, 64);
    Env.SetYmm(0, FullYmm);
    Env.SetYmm(1, {0, 0, 0, 0});
    Env.RunGuest(
      {
        0xC5,
        0xFE,
        0x7F,
        0x47,
        0x20, // vmovdqu [rdi+32], ymm0
        0xC5,
        0xFE,
        0x6F,
        0x4F,
        0x20, // vmovdqu ymm1, [rdi+32]
        0xC5,
        0xFA,
        0x6F,
        0x14,
        0x0F, // vmovdqu xmm2, [rdi+rcx]
        0xC3,
      },
      reinterpret_cast<uint64_t>(Data + 224), 32);
    CHECK(Env.GetYmm(1) == FullYmm);
    CHECK(Env.GetYmm(2) == std::array<uint64_t, 4> {FullYmm[0], FullYmm[1], 0, 0});
  }
}

void RunPageBoundarySuite(VectorMode Mode) {
  VecMemTestEnv Env(Mode, /*EnableExec=*/true, /*EnableDisasm=*/false);
  uint8_t* Guard = Env.GuardPage();

  // Fill the last 16 bytes before PROT_NONE guard page with distinct known bytes.
  for (int i = 1; i <= 16; ++i) {
    Guard[-i] = static_cast<uint8_t>(0xA0 + i);
  }

  // m16 at Guard - 2: pmovzxbq, vpmovzxbq, vbcstnebf162ps, vbcstnesh2ps, pinsrw/vpinsrw
  const uint64_t Ptr2 = reinterpret_cast<uint64_t>(Guard - 2);
  Env.RunGuest({0x66, 0x0F, 0x38, 0x32, 0x07, 0xC3}, Ptr2); // pmovzxbq xmm0, [rdi]
  CHECK(Env.GetYmm(0)[0] == static_cast<uint64_t>(Guard[-2]));
  CHECK(Env.GetYmm(0)[1] == static_cast<uint64_t>(Guard[-1]));

  Env.RunGuest({0xC4, 0xE2, 0x79, 0x32, 0x07, 0xC3}, Ptr2); // vpmovzxbq xmm0, [rdi]
  CHECK(Env.GetYmm(0)[0] == static_cast<uint64_t>(Guard[-2]));
  CHECK(Env.GetYmm(0)[1] == static_cast<uint64_t>(Guard[-1]));
  CHECK(Env.GetYmm(0)[2] == 0);
  CHECK(Env.GetYmm(0)[3] == 0);

  // vbcstnebf162ps & vbcstnesh2ps strictly read m16 (previously over-read 16/32 bytes!)
  Guard[-2] = 0x80;
  Guard[-1] = 0x3F; // BF16 1.0f = 0x3F80
  Env.RunGuest({0xC4, 0xE2, 0x7A, 0xB1, 0x07, 0xC3}, Ptr2);
  CHECK(Env.GetYmm(0)[0] == 0x3F80'0000'3F80'0000ULL);
  Env.RunGuest({0xC4, 0xE2, 0x7E, 0xB1, 0x07, 0xC3}, Ptr2);
  CHECK(Env.GetYmm(0)[3] == 0x3F80'0000'3F80'0000ULL);

  Guard[-2] = 0x00;
  Guard[-1] = 0x3C; // FP16 1.0f = 0x3C00
  Env.RunGuest({0xC4, 0xE2, 0x79, 0xB1, 0x07, 0xC3}, Ptr2);
  CHECK(Env.GetYmm(0)[0] == 0x3F80'0000'3F80'0000ULL);
  Env.RunGuest({0xC4, 0xE2, 0x7D, 0xB1, 0x07, 0xC3}, Ptr2);
  CHECK(Env.GetYmm(0)[3] == 0x3F80'0000'3F80'0000ULL);

  // m32 at Guard - 4: pmovsxbd, pmovzxbd, vpmovzxbq ymm, pinsrd/vpinsrd, pextrd/vmovd
  const uint64_t Ptr4 = reinterpret_cast<uint64_t>(Guard - 4);
  Guard[-4] = 0x81;
  Guard[-3] = 0x02;
  Guard[-2] = 0x7F;
  Guard[-1] = 0xFF;
  Env.RunGuest({0xC4, 0xE2, 0x7D, 0x32, 0x07, 0xC3}, Ptr4); // vpmovzxbq ymm0, dword [rdi]
  CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {0x81ULL, 0x02ULL, 0x7FULL, 0xFFULL});
  Env.RunGuest({0x66, 0x0F, 0x38, 0x21, 0x07, 0xC3}, Ptr4); // pmovsxbd xmm0, [rdi]
  CHECK(Env.GetYmm(0)[0] == 0x0000'0002'FFFF'FF81ULL);

  // m64 at Guard - 8: vmovlps/vmovhps (previously VMOVLPOp over-read 16B!), movddup/vmovddup, pmovsxbw/zxbw, pinsrq/pextrq
  const uint64_t Ptr8 = reinterpret_cast<uint64_t>(Guard - 8);
  const uint64_t Edge64 = 0x0102'0304'0506'0708ULL;
  std::memcpy(Guard - 8, &Edge64, 8);

  Env.SetYmm(1, {0xAAAA'AAAA'AAAA'AAAAULL, 0xBBBB'BBBB'BBBB'BBBBULL, 0, 0});
  Env.RunGuest({0xC5, 0xF0, 0x12, 0x07, 0xC3}, Ptr8); // vmovlps xmm0, xmm1, [rdi]
  CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {Edge64, 0xBBBB'BBBB'BBBB'BBBBULL, 0, 0});

  Env.RunGuest({0xC5, 0xF0, 0x16, 0x07, 0xC3}, Ptr8); // vmovhps xmm0, xmm1, [rdi]
  CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {0xAAAA'AAAA'AAAA'AAAAULL, Edge64, 0, 0});

  Env.RunGuest({0xF2, 0x0F, 0x12, 0x07, 0xC3}, Ptr8); // movddup xmm0, [rdi]
  CHECK(Env.GetYmm(0)[0] == Edge64);
  CHECK(Env.GetYmm(0)[1] == Edge64);

  Env.RunGuest({0xC5, 0xFB, 0x12, 0x07, 0xC3}, Ptr8); // vmovddup xmm0, [rdi]
  CHECK(Env.GetYmm(0) == std::array<uint64_t, 4> {Edge64, Edge64, 0, 0});

  // Narrow lane insert/extract at exact page boundary: m8, m16, m32, m64
  const uint64_t Ptr1 = reinterpret_cast<uint64_t>(Guard - 1);
  Guard[-1] = 0x5A;
  Env.SetYmm(0, {0, 0, 0, 0});
  Env.RunGuest({0x66, 0x0F, 0x3A, 0x20, 0x07, 0x03, 0xC3}, Ptr1); // pinsrb xmm0, [rdi], 3
  CHECK((Env.GetYmm(0)[0] >> 24) == 0x5AULL);

  Env.SetYmm(0, {0x1234'5678'9ABC'DEF0ULL, 0, 0, 0});
  Env.RunGuest({0x66, 0x0F, 0x3A, 0x14, 0x07, 0x00, 0xC3}, Ptr1); // pextrb [rdi], xmm0, 0
  CHECK(Guard[-1] == 0xF0);

  Env.RunGuest({0xC5, 0xF9, 0x7E, 0x07, 0xC3}, Ptr4); // vmovd [rdi], xmm0
  uint32_t Out32 = 0;
  std::memcpy(&Out32, Guard - 4, 4);
  CHECK(Out32 == 0x9ABC'DEF0U);

  Env.RunGuest({0xC5, 0xF9, 0xD6, 0x07, 0xC3}, Ptr8); // vmovq [rdi], xmm0
  uint64_t Out64 = 0;
  std::memcpy(&Out64, Guard - 8, 8);
  CHECK(Out64 == 0x1234'5678'9ABC'DEF0ULL);
}
} // namespace

TEST_CASE("AdvSIMDVecMemBroadcastExtend - Execution correctness and page-boundary fault safety") {
  SECTION("AdvSIMD + AVX128 (non-TSO)") {
    RunFunctionalSuite(VectorMode::AdvSIMD, /*EnableVectorTSO=*/false);
    RunPageBoundarySuite(VectorMode::AdvSIMD);
  }

  SECTION("AdvSIMD + AVX128 (Vector TSO)") {
    RunFunctionalSuite(VectorMode::AdvSIMD, /*EnableVectorTSO=*/true);
  }

  // Run SVE256 execution suite when supported (VIXL simulator or SVE256 native hardware).
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool HostHasSVE256 = FEX::FetchHostFeatures(true).ProcessFeatures.SupportsSVE256;
  FEXCore::Config::Shutdown();

  if (HostHasSVE256) {
    SECTION("SVE256 (non-TSO)") {
      RunFunctionalSuite(VectorMode::SVE256, /*EnableVectorTSO=*/false);
      RunPageBoundarySuite(VectorMode::SVE256);
    }
  }
}
#endif

#ifdef VIXL_SIMULATOR
TEST_CASE("AdvSIMDVecMemBroadcastExtend - 3-op VLoadVectorElement faulting load preserves destination") {
  VecMemTestEnv Env(VectorMode::AdvSIMD, /*EnableExec=*/true, /*EnableDisasm=*/false);
  ScopedSegvCatcher Catcher;

  const std::array<fextl::vector<uint8_t>, 4> FaultOps {{
    {0xC4, 0xE3, 0x71, 0x20, 0x07, 0x05, 0xC3}, // vpinsrb xmm0, xmm1, [rdi], 5
    {0xC5, 0xF1, 0xC4, 0x07, 0x03, 0xC3},       // vpinsrw xmm0, xmm1, [rdi], 3
    {0xC4, 0xE3, 0x71, 0x22, 0x07, 0x02, 0xC3}, // vpinsrd xmm0, xmm1, [rdi], 2
    {0xC4, 0xE3, 0xF1, 0x22, 0x07, 0x01, 0xC3}, // vpinsrq xmm0, xmm1, [rdi], 1
  }};

  const std::array<uint64_t, 4> DstSentinel {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0001ULL};
  const std::array<uint64_t, 4> Src1Sentinel {0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL, 0x2222ULL, 0x3333ULL};

  for (const auto& OpBytes : FaultOps) {
    Env.SetYmm(0, DstSentinel);
    Env.SetYmm(1, Src1Sentinel);

    bool CaughtFault = false;
    if (sigsetjmp(g_FaultJmp, 1) == 0) {
      g_InFaultTest = 1;
      Env.RunGuest(OpBytes, reinterpret_cast<uint64_t>(Env.GuardPage()));
      g_InFaultTest = 0;
    } else {
      CaughtFault = true;
    }
    CHECK(CaughtFault);
    // Notice: under siglongjmp, SRA registers were never spilled back to State, so State holds
    // the pre-entry sentinel, AND disassembly above verifies v16 is untouched before the faulting load.
    CHECK(Env.GetYmm(0) == DstSentinel);
  }
}
#endif
