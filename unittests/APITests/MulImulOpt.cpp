// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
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
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <sys/mman.h>

namespace {
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
constexpr uint64_t RFLAGS_CF = 1ULL << 0;
constexpr uint64_t RFLAGS_OF = 1ULL << 11;
#endif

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

struct MulTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeBuf {};
  uint8_t* DataBuf {};
  uint8_t* StackBuf {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  uint64_t StopRIP {};

  static constexpr size_t PageSize = 4096;
  static constexpr size_t StackBufSize = 16384;

  explicit MulTestEnv(bool EnableDisasm = false, std::optional<bool> OverrideFlagM = std::nullopt) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    if (OverrideFlagM.has_value()) {
#ifdef VIXL_SIMULATOR
      HostFeatures.SupportsFlagM = *OverrideFlagM;
      HostFeatures.SupportsFlagM2 = *OverrideFlagM;
      HostFeatures.SupportsAPFLG = false;
#else
      // On native ARM64 only override for disassembly-only compile tests; execution respects real host features.
      if (EnableDisasm) {
        HostFeatures.SupportsFlagM = *OverrideFlagM;
        HostFeatures.SupportsFlagM2 = *OverrideFlagM;
        HostFeatures.SupportsAPFLG = false;
      }
#endif
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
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

    CodeBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    DataBuf = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    StackBuf =
      static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, StackBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodeBuf != MAP_FAILED);
    REQUIRE(DataBuf != MAP_FAILED);
    REQUIRE(StackBuf != MAP_FAILED);
    std::memset(CodeBuf, 0xCC, PageSize);
    std::memset(DataBuf, 0, PageSize);
    std::memset(StackBuf, 0, StackBufSize);

    StopRIP = reinterpret_cast<uint64_t>(StackBuf) + StackBufSize - 64;
    RegisterStopSentinel();
  }

  ~MulTestEnv() {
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
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(CodeBuf, PageSize);
    }
    if (DataBuf && DataBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(DataBuf, PageSize);
    }
    if (StackBuf && StackBuf != MAP_FAILED) {
      FEXCore::Allocator::munmap(StackBuf, StackBufSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t CodeRIP() const {
    return reinterpret_cast<uint64_t>(CodeBuf);
  }

  uint64_t DataAddr() const {
    return reinterpret_cast<uint64_t>(DataBuf);
  }

  void RegisterStopSentinel() {
    auto* Cache = Thread->LookupCache.get();
    const uint64_t StopHandler = Thread->CurrentFrame->Pointers.ThreadStopHandlerSpillSRA;
    REQUIRE(StopHandler != 0);
    {
      auto WLk = Cache->AcquireWriteLock();
      const std::array<uint64_t, 1> Pages {StopRIP & FEXCore::Utils::FEX_PAGE_MASK};
      Cache->Shared->AddBlockMapping(StopRIP, Pages, reinterpret_cast<void*>(StopHandler), WLk);
    }
    REQUIRE(Cache->FindBlock(Thread, StopRIP) == StopHandler);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    {
      auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
    }
    std::memset(CodeBuf, 0xCC, PageSize);
    std::memcpy(CodeBuf, Bytes.data(), Bytes.size());
    RegisterStopSentinel();
  }

  FEXCore::Context::ContextImpl::CompileCodeResult Compile(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 16) {
    LoadCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP(), MaxInst, false, false);
    return Impl()->CompileCode(Thread, CodeRIP(), MaxInst);
  }

  fextl::vector<fextl::string> CompileDisasm(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 16) {
    REQUIRE(Capture.has_value());
    LoadCode(Bytes);
    Capture->Compile(*CTX, Thread, CodeRIP(), MaxInst);
    return Capture->Lines;
  }

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
  struct ExecState {
    uint64_t RAX {};
    uint64_t RBX {};
    uint64_t RCX {};
    uint64_t RDX {};
    uint64_t RSI {};
    uint64_t RDI {};
    uint64_t R8 {};
    uint64_t R9 {};
    uint64_t R10 {};
    uint64_t R11 {};
    uint64_t R12 {};
    uint64_t R13 {};
  };

  ExecState RunLoaded(const ExecState& In) {
    auto* Frame = Thread->CurrentFrame;
    std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
    std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = In.RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = In.RBX;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = In.RCX;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = In.RDX;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = In.RSI;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = In.RDI;
    Frame->State.gregs[FEXCore::X86State::REG_R8] = In.R8;
    Frame->State.gregs[FEXCore::X86State::REG_R9] = In.R9;
    Frame->State.gregs[FEXCore::X86State::REG_R10] = In.R10;
    Frame->State.gregs[FEXCore::X86State::REG_R11] = In.R11;
    Frame->State.gregs[FEXCore::X86State::REG_R12] = In.R12;
    Frame->State.gregs[FEXCore::X86State::REG_R13] = In.R13;

    auto* Stack = reinterpret_cast<uint64_t*>(StackBuf);
    Stack[1024] = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&Stack[1024]);
    const uint64_t CallRetMid = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    std::memset(reinterpret_cast<void*>(CallRetMid - 128), 0, 256);
    Frame->State.callret_sp = CallRetMid;
    Frame->State.rip = CodeRIP();

    CTX->ExecuteThread(Thread);

    return {
      .RAX = Frame->State.gregs[FEXCore::X86State::REG_RAX],
      .RBX = Frame->State.gregs[FEXCore::X86State::REG_RBX],
      .RCX = Frame->State.gregs[FEXCore::X86State::REG_RCX],
      .RDX = Frame->State.gregs[FEXCore::X86State::REG_RDX],
      .RSI = Frame->State.gregs[FEXCore::X86State::REG_RSI],
      .RDI = Frame->State.gregs[FEXCore::X86State::REG_RDI],
      .R8 = Frame->State.gregs[FEXCore::X86State::REG_R8],
      .R9 = Frame->State.gregs[FEXCore::X86State::REG_R9],
      .R10 = Frame->State.gregs[FEXCore::X86State::REG_R10],
      .R11 = Frame->State.gregs[FEXCore::X86State::REG_R11],
      .R12 = Frame->State.gregs[FEXCore::X86State::REG_R12],
      .R13 = Frame->State.gregs[FEXCore::X86State::REG_R13],
    };
  }
#endif
};

fextl::vector<uint8_t> WrapDeadFlags(std::initializer_list<uint8_t> Insn) {
  fextl::vector<uint8_t> Code(Insn.begin(), Insn.end());
  // xor ecx, ecx (31 c9) kills all arithmetic flags; ret (c3)
  Code.insert(Code.end(), {0x31, 0xC9, 0xC3});
  return Code;
}

fextl::vector<uint8_t> WrapDisasm(std::initializer_list<uint8_t> Insn) {
  fextl::vector<uint8_t> Code(Insn.begin(), Insn.end());
  // End block with ret so live flags stay live at block exit
  Code.push_back(0xC3);
  return Code;
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
// Appends flag-capture epilogue that tests OF/CF via pushfq, seto/setc, jo/jc, and adc/sbb:
//   r11  = RFLAGS (from pushfq; pop r11)
//   r8b  = seto (0/1)
//   r9b  = setc (0/1)
//   r12d = (0 + CF) via adc r12d, 0
//   r13d = (1 - CF) via sbb r13d, 0
//   rdi  = bit0 from jo branch, bit1 from jc branch
fextl::vector<uint8_t> WrapWithFlagChecks(std::initializer_list<uint8_t> Insn) {
  fextl::vector<uint8_t> Code(Insn.begin(), Insn.end());
  // Preserve flags via pushfq; pop r11 (does not modify flags)
  // 9c        pushfq
  // 41 5b     pop r11
  Code.insert(Code.end(), {0x9C, 0x41, 0x5B});
  // seto r8b  (41 0f 90 c0)
  // setc r9b  (41 0f 92 c1)
  Code.insert(Code.end(), {0x41, 0x0F, 0x90, 0xC0, 0x41, 0x0F, 0x92, 0xC1});
  // mov edi, 0 (bf 00 00 00 00)  -- does not modify flags
  Code.insert(Code.end(), {0xBF, 0x00, 0x00, 0x00, 0x00});
  // jno +5 (71 05); mov edi, 1 (bf 01 00 00 00)
  Code.insert(Code.end(), {0x71, 0x05, 0xBF, 0x01, 0x00, 0x00, 0x00});
  // jnc +3 (73 03); lea edi, [rdi+2] (8d 7f 02)  -- lea does not modify flags
  Code.insert(Code.end(), {0x73, 0x03, 0x8D, 0x7F, 0x02});
  // mov r12d, 0 (41 bc 00 00 00 00) -- does not modify flags
  // mov r13d, 1 (41 bd 01 00 00 00) -- does not modify flags
  // adc r12d, 0 (41 83 d4 00)       -- reads CF from MUL/IMUL (clobbers flags)
  // push r11; popfq (41 53 9d)      -- restore flags for sbb
  // sbb r13d, 0 (41 83 dd 00)       -- reads CF from restored flags
  // ret (c3)
  Code.insert(Code.end(), {0x41, 0xBC, 0x00, 0x00, 0x00, 0x00, 0x41, 0xBD, 0x01, 0x00, 0x00, 0x00,
                           0x41, 0x83, 0xD4, 0x00, 0x41, 0x53, 0x9D, 0x41, 0x83, 0xDD, 0x00, 0xC3});
  return Code;
}

void CheckFlagsMatch(const MulTestEnv::ExecState& Out, bool ExpectedOverflow) {
  const bool GotCF = (Out.R11 & RFLAGS_CF) != 0;
  const bool GotOF = (Out.R11 & RFLAGS_OF) != 0;
  CHECK(GotCF == ExpectedOverflow);
  CHECK(GotOF == ExpectedOverflow);
  CHECK((Out.R8 & 0xFF) == (ExpectedOverflow ? 1ULL : 0ULL));
  CHECK((Out.R9 & 0xFF) == (ExpectedOverflow ? 1ULL : 0ULL));
  CHECK(Out.RDI == (ExpectedOverflow ? 3ULL : 0ULL));
  CHECK(Out.R12 == (ExpectedOverflow ? 1ULL : 0ULL));
  CHECK(Out.R13 == (ExpectedOverflow ? 0ULL : 1ULL));
}
#endif
} // namespace

TEST_CASE("MulImulOpt - JIT compile smoke test across all widths and forms") {
  MulTestEnv Env(/*EnableDisasm=*/false);

  const std::array<fextl::vector<uint8_t>, 16> Programs {
    WrapDisasm({0xF6, 0xE3}),                               // mul bl
    WrapDisasm({0xF6, 0xEB}),                               // imul bl
    WrapDisasm({0x66, 0xF7, 0xE3}),                         // mul bx
    WrapDisasm({0x66, 0xF7, 0xEB}),                         // imul bx
    WrapDisasm({0xF7, 0xE3}),                               // mul ebx
    WrapDisasm({0xF7, 0xEB}),                               // imul ebx
    WrapDisasm({0x48, 0xF7, 0xE3}),                         // mul rbx
    WrapDisasm({0x48, 0xF7, 0xEB}),                         // imul rbx
    WrapDisasm({0x66, 0x0F, 0xAF, 0xC3}),                   // imul ax, bx
    WrapDisasm({0x66, 0x69, 0xC3, 0x01, 0x01}),             // imul ax, bx, 257
    WrapDisasm({0x0F, 0xAF, 0xC3}),                         // imul eax, ebx
    WrapDisasm({0x69, 0xC3, 0x01, 0x01, 0x00, 0x00}),       // imul eax, ebx, 257
    WrapDisasm({0x48, 0x0F, 0xAF, 0xC3}),                   // imul rax, rbx
    WrapDisasm({0x48, 0x69, 0xC3, 0x01, 0x01, 0x00, 0x00}), // imul rax, rbx, 257
    WrapDeadFlags({0x0F, 0xAF, 0xC3}),                      // dead-flag imul eax, ebx
    WrapDeadFlags({0x69, 0xC3, 0x01, 0x01, 0x00, 0x00}),    // dead-flag imul eax, ebx, 257
  };

  for (const auto& Code : Programs) {
    auto Res = Env.Compile(Code);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    REQUIRE(Res.CompiledCode.EntryPoints.contains(Env.CodeRIP()));
  }
}

TEST_CASE("MulImulOpt - ARM64 disassembly verifies widening multiply, folded overflow, and dead-flag collapse") {
  RequireDisassembly();

  for (bool FlagM : {false, true}) {
    INFO("FlagM=" << FlagM);
    MulTestEnv Env(/*EnableDisasm=*/true, FlagM);

    {
      // mul bl: tst w..., #0xff00; ccmp (no ubfx)
      auto Lines = Env.CompileDisasm(WrapDisasm({0xF6, 0xE3}));
      CHECK(CountContaining(Lines, "tst w") == 1);
      CHECK(CountContaining(Lines, "#0xff00") == 1);
      CHECK(CountContaining(Lines, "ubfx ") == 0);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul bl: cmp w..., w..., sxtb; ccmp (no sbfx)
      auto Lines = Env.CompileDisasm(WrapDisasm({0xF6, 0xEB}));
      CHECK(CountContaining(Lines, ", sxtb") == 1);
      CHECK(CountContaining(Lines, "sbfx ") == 0);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // mul bx: bfxil x5, x..., #16, #16; tst w..., #0xffff0000; ccmp
      auto Lines = Env.CompileDisasm(WrapDisasm({0x66, 0xF7, 0xE3}));
      CHECK(CountContaining(Lines, "bfxil x5,") == 1);
      CHECK(CountContaining(Lines, "#16, #16") == 1);
      CHECK(CountContaining(Lines, "tst w") == 1);
      CHECK(CountContaining(Lines, "#0xffff0000") == 1);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul bx: bfxil x5, x..., #16, #16; cmp w..., w..., sxth; ccmp
      auto Lines = Env.CompileDisasm(WrapDisasm({0x66, 0xF7, 0xEB}));
      CHECK(CountContaining(Lines, "bfxil x5,") == 1);
      CHECK(CountContaining(Lines, "#16, #16") == 1);
      CHECK(CountContaining(Lines, ", sxth") == 1);
      CHECK(CountContaining(Lines, "sbfx ") == 0);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // mul ebx: single umull (no extra mul)
      auto Lines = Env.CompileDisasm(WrapDisasm({0xF7, 0xE3}));
      CHECK(CountContaining(Lines, "umull ") == 1);
      CHECK(CountContaining(Lines, "mul ") == 0);
      CHECK(CountContaining(Lines, "lsr x5,") == 1);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul ebx: single smull + cmp x..., w..., sxtw (no extra mul, no sbfx)
      auto Lines = Env.CompileDisasm(WrapDisasm({0xF7, 0xEB}));
      CHECK(CountContaining(Lines, "smull ") == 1);
      CHECK(CountContaining(Lines, "mul ") == 0);
      CHECK(CountContaining(Lines, ", sxtw") == 1);
      CHECK(CountContaining(Lines, "sbfx ") == 0);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul rbx: smulh + mul + cmp x5, x4, asr #63
      auto Lines = Env.CompileDisasm(WrapDisasm({0x48, 0xF7, 0xEB}));
      CHECK(CountContaining(Lines, "smulh ") == 1);
      CHECK(CountContaining(Lines, "mul ") == 1);
      CHECK(CountContaining(Lines, "asr #63") == 1);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    auto HasMovWRegToReg = [](const fextl::vector<fextl::string>& Lines) {
      return std::ranges::any_of(Lines, [](const auto& Line) {
        const auto Pos = Line.find("mov w");
        return Pos != fextl::string::npos && Line.find(", w", Pos) != fextl::string::npos;
      });
    };

    {
      // imul eax, ebx (live flags): parallel smull x... + mul w4, w4, w6 + cmp x..., w..., sxtw (zero mov w truncation on data path!)
      auto Lines = Env.CompileDisasm(WrapDisasm({0x0F, 0xAF, 0xC3}));
      CHECK(CountContaining(Lines, "smull x") == 1);
      CHECK(CountContaining(Lines, "mul w4,") == 1);
      CHECK_FALSE(HasMovWRegToReg(Lines));
      CHECK(CountContaining(Lines, "mov w4,") == 0);
      const auto SxtwIdx = FindFirstContaining(Lines, ", sxtw");
      REQUIRE(SxtwIdx.has_value());
      CHECK(Lines[*SxtwIdx].find("cmp x") != fextl::string::npos);
      CHECK(Lines[*SxtwIdx].find(", w") != fextl::string::npos);
      CHECK(CountContaining(Lines, ", sxtw") == 1);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul eax, ebx, 257 (live flags): parallel smull x... + mul w4, w6, w... + cmp x..., w..., sxtw (zero mov w truncation on data path!)
      auto Lines = Env.CompileDisasm(WrapDisasm({0x69, 0xC3, 0x01, 0x01, 0x00, 0x00}));
      CHECK(CountContaining(Lines, "smull x") == 1);
      CHECK(CountContaining(Lines, "mul w4,") == 1);
      CHECK_FALSE(HasMovWRegToReg(Lines));
      CHECK(CountContaining(Lines, "mov w4,") == 0);
      const auto SxtwIdx = FindFirstContaining(Lines, ", sxtw");
      REQUIRE(SxtwIdx.has_value());
      CHECK(Lines[*SxtwIdx].find("cmp x") != fextl::string::npos);
      CHECK(Lines[*SxtwIdx].find(", w") != fextl::string::npos);
      CHECK(CountContaining(Lines, ", sxtw") == 1);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul eax, ebx (DEAD flags): RFCE strips flag compare and RA drops unused smull, leaving plain 32-bit `mul w4, w4, w6`!
      auto Lines = Env.CompileDisasm(WrapDeadFlags({0x0F, 0xAF, 0xC3}));
      CHECK(CountContaining(Lines, "smull ") == 0);
      CHECK(CountContaining(Lines, "mul w4,") == 1);
      CHECK_FALSE(HasMovWRegToReg(Lines));
      CHECK(CountContaining(Lines, "mov w4,") == 0);
      CHECK(CountContaining(Lines, ", sxtw") == 0);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
    }

    {
      // imul eax, ebx, 257 (DEAD flags): RFCE strips flag compare and RA drops unused smull, leaving plain 32-bit `mul w4, w6, w...`!
      auto Lines = Env.CompileDisasm(WrapDeadFlags({0x69, 0xC3, 0x01, 0x01, 0x00, 0x00}));
      CHECK(CountContaining(Lines, "smull ") == 0);
      CHECK(CountContaining(Lines, "mul w4,") == 1);
      CHECK_FALSE(HasMovWRegToReg(Lines));
      CHECK(CountContaining(Lines, "mov w4,") == 0);
      CHECK(CountContaining(Lines, ", sxtw") == 0);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
    }

    {
      // imul ax, bx (live flags): sxth w... + mul w... + cmp w..., w..., sxth
      auto Lines = Env.CompileDisasm(WrapDisasm({0x66, 0x0F, 0xAF, 0xC3}));
      CHECK(CountContaining(Lines, "mul w") == 1);
      CHECK(CountContaining(Lines, ", sxth") == 1);
      CHECK(CountContaining(Lines, "sbfx ") == 0);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }

    {
      // imul rax, rbx (live flags): smulh + mul + cmp ..., asr #63
      auto Lines = Env.CompileDisasm(WrapDisasm({0x48, 0x0F, 0xAF, 0xC3}));
      CHECK(CountContaining(Lines, "smulh ") == 1);
      CHECK(CountContaining(Lines, "mul ") == 1);
      CHECK(CountContaining(Lines, "asr #63") == 1);
      CHECK(CountContaining(Lines, "ccmp xzr, #0, #nzcV, eq") == 1);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
static void RunExecutionSuite(std::optional<bool> OverrideFlagM) {
  MulTestEnv Env(/*EnableDisasm=*/false, OverrideFlagM);
  constexpr uint64_t HighRAX = 0xDEAD'BEEF'CAFE'0000ULL;
  constexpr uint64_t HighRDX = 0x1234'5678'9ABC'0000ULL;
  constexpr uint64_t HighRBX = 0xFACE'B00C'1337'0000ULL;

  // 1. 8-bit mul / imul (register, high-byte ah/bh, same-reg al, memory)
  {
    const std::array<uint8_t, 11> Vals8 {0, 1, 2, 15, 16, 17, 127, 128, 129, 254, 255};

    // mul bl (F6 E3)
    Env.LoadCode(WrapWithFlagChecks({0xF6, 0xE3}));
    for (uint8_t A : Vals8) {
      for (uint8_t B : Vals8) {
        const uint16_t Prod = static_cast<uint16_t>(A) * static_cast<uint16_t>(B);
        const bool Ov = (Prod & 0xFF00U) != 0;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x5500U | A, .RBX = HighRBX | 0xAA00U | B, .RDX = HighRDX | 0x3344U});
        CHECK(Out.RAX == (HighRAX | Prod));
        CHECK(Out.RDX == (HighRDX | 0x3344U));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul bl (F6 EB)
    Env.LoadCode(WrapWithFlagChecks({0xF6, 0xEB}));
    for (uint8_t UA : Vals8) {
      for (uint8_t UB : Vals8) {
        const int16_t Prod = static_cast<int16_t>(static_cast<int8_t>(UA)) * static_cast<int16_t>(static_cast<int8_t>(UB));
        const bool Ov = static_cast<int16_t>(static_cast<int8_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x5500U | UA, .RBX = HighRBX | 0xAA00U | UB, .RDX = HighRDX | 0x7788U});
        CHECK(Out.RAX == (HighRAX | static_cast<uint16_t>(Prod)));
        CHECK(Out.RDX == (HighRDX | 0x7788U));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // High-byte mul bh (F6 E7), imul bh (F6 EF), mul ah (F6 E4), imul ah (F6 EC), mul al (F6 E0), imul al (F6 E8)
    {
      Env.LoadCode(WrapWithFlagChecks({0xF6, 0xE7})); // mul bh
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x9910U, .RBX = HighRBX | 0x1055U});
      CHECK(Out.RAX == (HighRAX | 0x0100U));
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF6, 0xEF}));                                       // imul bh
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x9980U, .RBX = HighRBX | 0xFF55U}); // -128 * -1 = +128 (overflow!)
      CHECK(Out.RAX == (HighRAX | 0x0080U));
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF6, 0xE4}));             // mul ah
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x100FU}); // al=0x0F, ah=0x10 -> 0x00F0 (no overflow)
      CHECK(Out.RAX == (HighRAX | 0x00F0U));
      CheckFlagsMatch(Out, false);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF6, 0xEC}));             // imul ah
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0xFE80U}); // al=-128, ah=-2 -> +256 (overflow)
      CHECK(Out.RAX == (HighRAX | 0x0100U));
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF6, 0x26})); // mul byte [rsi]
      Env.DataBuf[0] = 0xFF;
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x00FFU, .RSI = Env.DataAddr()});
      CHECK(Out.RAX == (HighRAX | 0xFE01U));
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF6, 0x2E})); // imul byte [rsi]
      Env.DataBuf[0] = 0x01;
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x0080U, .RSI = Env.DataAddr()}); // -128 * 1 = -128 (no overflow)
      CHECK(Out.RAX == (HighRAX | 0xFF80U));
      CheckFlagsMatch(Out, false);
    }
  }

  // 2. 16-bit mul / imul (1-op, 2-op, 3-op imm8 & imm16, same-reg ax/dx, memory)
  {
    const std::array<uint16_t, 12> Vals16 {0, 1, 2, 0x007F, 0x0080, 0x00FF, 0x0100, 0x0101, 0x7FFF, 0x8000, 0x8001, 0xFFFF};

    // mul bx (66 F7 E3)
    Env.LoadCode(WrapWithFlagChecks({0x66, 0xF7, 0xE3}));
    for (uint16_t A : Vals16) {
      for (uint16_t B : Vals16) {
        const uint32_t Prod = static_cast<uint32_t>(A) * static_cast<uint32_t>(B);
        const bool Ov = (Prod & 0xFFFF'0000U) != 0;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | A, .RBX = HighRBX | B, .RDX = HighRDX | 0x4242U});
        CHECK(Out.RAX == (HighRAX | (Prod & 0xFFFFU)));
        CHECK(Out.RDX == (HighRDX | (Prod >> 16)));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul bx (66 F7 EB)
    Env.LoadCode(WrapWithFlagChecks({0x66, 0xF7, 0xEB}));
    for (uint16_t UA : Vals16) {
      for (uint16_t UB : Vals16) {
        const int32_t Prod = static_cast<int32_t>(static_cast<int16_t>(UA)) * static_cast<int32_t>(static_cast<int16_t>(UB));
        const uint32_t UProd = static_cast<uint32_t>(Prod);
        const bool Ov = static_cast<int32_t>(static_cast<int16_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | UA, .RBX = HighRBX | UB, .RDX = HighRDX | 0x4242U});
        CHECK(Out.RAX == (HighRAX | (UProd & 0xFFFFU)));
        CHECK(Out.RDX == (HighRDX | (UProd >> 16)));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // Same-register mul dx (66 F7 E2) and imul dx (66 F7 EA) - DX is both operand and high-half dest!
    {
      Env.LoadCode(WrapWithFlagChecks({0x66, 0xF7, 0xE2}));
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0xFFFFU, .RDX = HighRDX | 0xFFFFU});
      CHECK(Out.RAX == (HighRAX | 0x0001U));
      CHECK(Out.RDX == (HighRDX | 0xFFFEU));
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0x66, 0xF7, 0xEA}));
      const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x8000U, .RDX = HighRDX | 0x8000U}); // -32768 * -32768 = +0x4000_0000
      CHECK(Out.RAX == (HighRAX | 0x0000U));
      CHECK(Out.RDX == (HighRDX | 0x4000U));
      CheckFlagsMatch(Out, true);
    }

    // imul ax, bx (66 0F AF C3)
    Env.LoadCode(WrapWithFlagChecks({0x66, 0x0F, 0xAF, 0xC3}));
    for (uint16_t UA : Vals16) {
      for (uint16_t UB : Vals16) {
        const int32_t Prod = static_cast<int32_t>(static_cast<int16_t>(UA)) * static_cast<int32_t>(static_cast<int16_t>(UB));
        const bool Ov = static_cast<int32_t>(static_cast<int16_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | UA, .RBX = HighRBX | UB, .RDX = HighRDX | 0x5A5AU});
        CHECK(Out.RAX == (HighRAX | (static_cast<uint32_t>(Prod) & 0xFFFFU)));
        CHECK(Out.RDX == (HighRDX | 0x5A5AU));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul ax, bx, -1 (66 6B C3 FF) and imul ax, bx, -32768 (66 69 C3 00 80) and imul ax, bx, 257 (66 69 C3 01 01)
    {
      Env.LoadCode(WrapWithFlagChecks({0x66, 0x6B, 0xC3, 0xFF})); // imm8 = -1
      for (uint16_t UB : Vals16) {
        const int32_t Prod = static_cast<int32_t>(static_cast<int16_t>(UB)) * -1;
        const bool Ov = static_cast<int32_t>(static_cast<int16_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x9999U, .RBX = HighRBX | UB});
        CHECK(Out.RAX == (HighRAX | (static_cast<uint32_t>(Prod) & 0xFFFFU)));
        CheckFlagsMatch(Out, Ov);
      }
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0x66, 0x69, 0xC3, 0x00, 0x80})); // imm16 = -32768
      for (uint16_t UB : Vals16) {
        const int32_t Prod = static_cast<int32_t>(static_cast<int16_t>(UB)) * -32768;
        const bool Ov = static_cast<int32_t>(static_cast<int16_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x9999U, .RBX = HighRBX | UB});
        CHECK(Out.RAX == (HighRAX | (static_cast<uint32_t>(Prod) & 0xFFFFU)));
        CheckFlagsMatch(Out, Ov);
      }
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0x66, 0x69, 0xC3, 0x01, 0x01})); // imm16 = 257
      for (uint16_t UB : Vals16) {
        const int32_t Prod = static_cast<int32_t>(static_cast<int16_t>(UB)) * 257;
        const bool Ov = static_cast<int32_t>(static_cast<int16_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = HighRAX | 0x9999U, .RBX = HighRBX | UB});
        CHECK(Out.RAX == (HighRAX | (static_cast<uint32_t>(Prod) & 0xFFFFU)));
        CheckFlagsMatch(Out, Ov);
      }
    }
  }

  // 3. 32-bit mul / imul (1-op, 2-op live & dead flags, 3-op live & dead flags, same-reg, memory)
  {
    const std::array<uint32_t, 12> Vals32 {0U,           1U,           2U,           0x0000'FFFFU, 0x0001'0000U, 0x7FFF'FFFEU,
                                           0x7FFF'FFFFU, 0x8000'0000U, 0x8000'0001U, 0xFFFF'FFFEU, 0xFFFF'FFFFU, 0x1234'5678U};
    constexpr uint64_t UpperGarbage = 0xDEAD'BEEF'0000'0000ULL;

    // mul ebx (F7 E3)
    Env.LoadCode(WrapWithFlagChecks({0xF7, 0xE3}));
    for (uint32_t A : Vals32) {
      for (uint32_t B : Vals32) {
        const uint64_t Prod = static_cast<uint64_t>(A) * static_cast<uint64_t>(B);
        const bool Ov = (Prod >> 32) != 0;
        const auto Out = Env.RunLoaded({.RAX = UpperGarbage | A, .RBX = UpperGarbage | B, .RDX = UpperGarbage | 0xCAFE'BABEU});
        CHECK(Out.RAX == (Prod & 0xFFFF'FFFFULL)); // Zero-extended to 64-bit
        CHECK(Out.RDX == (Prod >> 32));            // Zero-extended to 64-bit
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul ebx (F7 EB)
    Env.LoadCode(WrapWithFlagChecks({0xF7, 0xEB}));
    for (uint32_t UA : Vals32) {
      for (uint32_t UB : Vals32) {
        const int64_t Prod = static_cast<int64_t>(static_cast<int32_t>(UA)) * static_cast<int64_t>(static_cast<int32_t>(UB));
        const uint64_t UProd = static_cast<uint64_t>(Prod);
        const bool Ov = static_cast<int64_t>(static_cast<int32_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = UpperGarbage | UA, .RBX = UpperGarbage | UB, .RDX = UpperGarbage | 0xCAFE'BABEU});
        CHECK(Out.RAX == (UProd & 0xFFFF'FFFFULL));
        CHECK(Out.RDX == (UProd >> 32));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // Same-register mul eax (F7 E0), imul eax (F7 E8), mul edx (F7 E2), imul edx (F7 EA)
    {
      Env.LoadCode(WrapWithFlagChecks({0xF7, 0xE0}));
      const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0xFFFF'FFFFU, .RDX = UpperGarbage | 0x1234U});
      CHECK(Out.RAX == 0x0000'0001ULL);
      CHECK(Out.RDX == 0xFFFF'FFFEULL);
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF7, 0xE8}));
      const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0x8000'0000U, .RDX = UpperGarbage | 0x1234U});
      CHECK(Out.RAX == 0x0000'0000ULL);
      CHECK(Out.RDX == 0x4000'0000ULL);
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF7, 0xEA}));
      const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0x8000'0000U, .RDX = UpperGarbage | 0xFFFF'FFFFU}); // -2^31 * -1 = +2^31
      CHECK(Out.RAX == 0x8000'0000ULL);
      CHECK(Out.RDX == 0x0000'0000ULL);
      CheckFlagsMatch(Out, true);
    }

    // imul eax, ebx (0F AF C3) - live flags
    Env.LoadCode(WrapWithFlagChecks({0x0F, 0xAF, 0xC3}));
    for (uint32_t UA : Vals32) {
      for (uint32_t UB : Vals32) {
        const int64_t Prod = static_cast<int64_t>(static_cast<int32_t>(UA)) * static_cast<int64_t>(static_cast<int32_t>(UB));
        const bool Ov = static_cast<int64_t>(static_cast<int32_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = UpperGarbage | UA, .RBX = UpperGarbage | UB, .RDX = HighRDX | 0x55AAU});
        CHECK(Out.RAX == (static_cast<uint64_t>(Prod) & 0xFFFF'FFFFULL));
        CHECK(Out.RDX == (HighRDX | 0x55AAU));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul eax, ebx (0F AF C3) - DEAD flags (collapsed to 32-bit `mul w4, w4, w6`, must still zero-extend!)
    Env.LoadCode(WrapDeadFlags({0x0F, 0xAF, 0xC3}));
    for (uint32_t UA : Vals32) {
      for (uint32_t UB : Vals32) {
        const uint32_t Prod = UA * UB;
        const auto Out = Env.RunLoaded({.RAX = UpperGarbage | UA, .RBX = UpperGarbage | UB, .RCX = 0x1234'5678'9ABC'DEF0ULL});
        CHECK(Out.RAX == static_cast<uint64_t>(Prod));
        CHECK(Out.RCX == 0ULL);
      }
    }

    // imul eax, ebx, -1 (6B C3 FF) and imul eax, ebx, 257 (69 C3 01 01 00 00) - live AND dead flags
    {
      Env.LoadCode(WrapWithFlagChecks({0x6B, 0xC3, 0xFF}));
      for (uint32_t UB : Vals32) {
        const int64_t Prod = static_cast<int64_t>(static_cast<int32_t>(UB)) * -1LL;
        const bool Ov = static_cast<int64_t>(static_cast<int32_t>(Prod)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0x9999U, .RBX = UpperGarbage | UB});
        CHECK(Out.RAX == (static_cast<uint64_t>(Prod) & 0xFFFF'FFFFULL));
        CheckFlagsMatch(Out, Ov);
      }
    }
    {
      Env.LoadCode(WrapDeadFlags({0x69, 0xC3, 0x01, 0x01, 0x00, 0x00}));
      for (uint32_t UB : Vals32) {
        const uint32_t Prod = UB * 257U;
        const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0x9999U, .RBX = UpperGarbage | UB});
        CHECK(Out.RAX == static_cast<uint64_t>(Prod));
      }
    }

    // Memory operand: imul eax, dword [rsi] (0F AF 06) and mul dword [rsi] (F7 26)
    {
      Env.LoadCode(WrapWithFlagChecks({0x0F, 0xAF, 0x06}));
      const uint32_t MemVal = 0xFFFF'FFFFU;
      std::memcpy(Env.DataBuf, &MemVal, sizeof(MemVal));
      const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0x8000'0000U, .RSI = Env.DataAddr()});
      CHECK(Out.RAX == 0x8000'0000ULL);
      CheckFlagsMatch(Out, true);
    }
    {
      Env.LoadCode(WrapWithFlagChecks({0xF7, 0x26}));
      const uint32_t MemVal = 0x0001'0000U;
      std::memcpy(Env.DataBuf, &MemVal, sizeof(MemVal));
      const auto Out = Env.RunLoaded({.RAX = UpperGarbage | 0x0001'0000U, .RSI = Env.DataAddr()});
      CHECK(Out.RAX == 0ULL);
      CHECK(Out.RDX == 1ULL);
      CheckFlagsMatch(Out, true);
    }
  }

  // 4. 64-bit imul (1-op, 2-op, 3-op imm8 & imm32, same-reg)
  {
    const std::array<uint64_t, 12> Vals64 {
      0ULL,
      1ULL,
      2ULL,
      static_cast<uint64_t>(-1LL),
      static_cast<uint64_t>(-2LL),
      0x0000'0000'7FFF'FFFFULL,
      0x0000'0000'8000'0000ULL,
      0x0000'0001'0000'0000ULL,
      0x7FFF'FFFF'FFFF'FFFEULL,
      0x7FFF'FFFF'FFFF'FFFFULL,
      0x8000'0000'0000'0000ULL,
      0x8000'0000'0000'0001ULL,
    };

    // imul rbx (48 F7 EB)
    Env.LoadCode(WrapWithFlagChecks({0x48, 0xF7, 0xEB}));
    for (uint64_t UA : Vals64) {
      for (uint64_t UB : Vals64) {
        const __int128 Prod = static_cast<__int128>(static_cast<int64_t>(UA)) * static_cast<__int128>(static_cast<int64_t>(UB));
        const uint64_t Low = static_cast<uint64_t>(Prod);
        const uint64_t High = static_cast<uint64_t>(static_cast<unsigned __int128>(Prod) >> 64);
        const bool Ov = static_cast<__int128>(static_cast<int64_t>(Low)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = UA, .RBX = UB, .RDX = 0x5555'5555'5555'5555ULL});
        CHECK(Out.RAX == Low);
        CHECK(Out.RDX == High);
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul rax, rbx (48 0F AF C3)
    Env.LoadCode(WrapWithFlagChecks({0x48, 0x0F, 0xAF, 0xC3}));
    for (uint64_t UA : Vals64) {
      for (uint64_t UB : Vals64) {
        const __int128 Prod = static_cast<__int128>(static_cast<int64_t>(UA)) * static_cast<__int128>(static_cast<int64_t>(UB));
        const uint64_t Low = static_cast<uint64_t>(Prod);
        const bool Ov = static_cast<__int128>(static_cast<int64_t>(Low)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = UA, .RBX = UB, .RDX = HighRDX | 0x1122U});
        CHECK(Out.RAX == Low);
        CHECK(Out.RDX == (HighRDX | 0x1122U));
        CheckFlagsMatch(Out, Ov);
      }
    }

    // imul rax, rbx, -1 (48 6B C3 FF) and imul rax, rbx, 0x8646c299 (48 69 C3 99 C2 46 86)
    {
      Env.LoadCode(WrapWithFlagChecks({0x48, 0x6B, 0xC3, 0xFF}));
      for (uint64_t UB : Vals64) {
        const __int128 Prod = static_cast<__int128>(static_cast<int64_t>(UB)) * static_cast<__int128>(-1LL);
        const uint64_t Low = static_cast<uint64_t>(Prod);
        const bool Ov = static_cast<__int128>(static_cast<int64_t>(Low)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = 0x9999ULL, .RBX = UB});
        CHECK(Out.RAX == Low);
        CheckFlagsMatch(Out, Ov);
      }
    }
    {
      constexpr int64_t Imm = static_cast<int64_t>(static_cast<int32_t>(0x8646'C299U));
      Env.LoadCode(WrapWithFlagChecks({0x48, 0x69, 0xC3, 0x99, 0xC2, 0x46, 0x86}));
      for (uint64_t UB : Vals64) {
        const __int128 Prod = static_cast<__int128>(static_cast<int64_t>(UB)) * static_cast<__int128>(Imm);
        const uint64_t Low = static_cast<uint64_t>(Prod);
        const bool Ov = static_cast<__int128>(static_cast<int64_t>(Low)) != Prod;
        const auto Out = Env.RunLoaded({.RAX = 0x9999ULL, .RBX = UB});
        CHECK(Out.RAX == Low);
        CheckFlagsMatch(Out, Ov);
      }
    }
  }
}

TEST_CASE("MulImulOpt - Exhaustive execution and OF/CF flag semantics across 8/16/32/64-bit") {
#ifdef VIXL_SIMULATOR
  SECTION("Non-FlagM") {
    RunExecutionSuite(false);
  }
  SECTION("FlagM") {
    RunExecutionSuite(true);
  }
#else
  SECTION("HostNative") {
    RunExecutionSuite(std::nullopt);
  }
#endif
}
#endif
