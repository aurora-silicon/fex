// SPDX-License-Identifier: MIT
#include "BlockInstructions.h"
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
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
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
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

struct CompileStats {
  std::span<const uint32_t> Instructions;
  size_t TotalInsns {0};
  size_t GuestLoads {0};
  size_t BodyLoads {0};
};

struct OptEnvOptions {
  bool DisableOpts {false};
  bool EnableAFP {false};
  bool EnableSoftwareTSO {false};
  bool X87ReducedPrecision {false};
  bool CaptureDisasm {false};
  bool DisableVixlIndirectCalls {false};
};

struct OptEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize {};
  size_t CodeMemSize {};
  size_t DataMemSize {};
  std::optional<size_t> CachedRetLoads;
  uint64_t SentinelStopRIP {0x0000'7FFF'DEAD'0000ULL};

  explicit OptEnv(const OptEnvOptions& Opts = {}) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    CodeMemSize = PageSize * 8;
    DataMemSize = PageSize * 4;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_O0, Opts.DisableOpts ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, Opts.EnableSoftwareTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, Opts.EnableSoftwareTSO ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_X87REDUCEDPRECISION, Opts.X87ReducedPrecision ? "1" : "0");
    if (Opts.CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    const bool DisableIndirect = Opts.DisableVixlIndirectCalls || Opts.CaptureDisasm;
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, DisableIndirect ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsAFP = Opts.EnableAFP;
    HostFeatures.SupportsRPRES = Opts.EnableAFP;
    HostFeatures.SupportsRCPC = true;
    HostFeatures.SupportsTSOImm9 = true;
    HostFeatures.SupportsAtomics = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    HostFeatures.ProcessFeatures.SupportsAVX = true;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    if (!Opts.EnableSoftwareTSO) {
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

    if (Opts.CaptureDisasm) {
      Capture.emplace();
    }
  }

  ~OptEnv() {
    Capture.reset();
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

  uint64_t SlotRIP(size_t Slot) const {
    return reinterpret_cast<uint64_t>(CodeMem) + Slot * 256;
  }

  uint8_t* DataMid() const {
    return DataMem + PageSize * 2;
  }

  CompileStats CompileAndInspectRaw(const fextl::vector<uint8_t>& Bytes, size_t Slot) {
    const uint64_t RIP = SlotRIP(Slot);
    std::memset(CodeMem + Slot * 256, 0xCC, 256);
    std::memcpy(CodeMem + Slot * 256, Bytes.data(), Bytes.size());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, RIP, 256, false, false);
    auto Res = Impl()->CompileCode(Thread, RIP, 256);

    CompileStats Stats {};
    Stats.Instructions = InstructionsUntilExit(Res.CompiledCode, RIP);
    for (const uint32_t W : Stats.Instructions) {
      ++Stats.TotalInsns;
      uint8_t Rn = 0;
      if (IsArm64MemoryLoad(W, Rn) && Rn != 28 && Rn != 31) {
        ++Stats.GuestLoads;
      }
    }
    return Stats;
  }

  CompileStats CompileAndInspect(const fextl::vector<uint8_t>& Bytes, size_t Slot = 0) {
    if (!CachedRetLoads.has_value()) {
      CachedRetLoads = CompileAndInspectRaw({0xC3}, 15).GuestLoads;
    }
    auto Stats = CompileAndInspectRaw(Bytes, Slot);
    REQUIRE(Stats.GuestLoads >= *CachedRetLoads);
    Stats.BodyLoads = Stats.GuestLoads - *CachedRetLoads;
    return Stats;
  }

  [[maybe_unused]]
  const fextl::vector<fextl::string>& CompileDisasm(const fextl::vector<uint8_t>& Bytes, size_t Slot = 0) {
    REQUIRE(Capture.has_value());
    const uint64_t RIP = SlotRIP(Slot);
    std::memset(CodeMem + Slot * 256, 0xCC, 256);
    std::memcpy(CodeMem + Slot * 256, Bytes.data(), Bytes.size());
    Capture->Compile(*CTX, Thread, RIP, 256);
    return Capture->Lines;
  }

  [[maybe_unused]]
  void RunGuest(const fextl::vector<uint8_t>& Bytes, uint64_t StackPtr, size_t Slot = 0) {
    const uint64_t RIP = SlotRIP(Slot);
    std::memset(CodeMem + Slot * 256, 0xCC, 256);
    std::memcpy(CodeMem + Slot * 256, Bytes.data(), Bytes.size());
    *reinterpret_cast<uint64_t*>(StackPtr) = SentinelStopRIP;
    auto* Frame = Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackPtr;
    Frame->State.rip = RIP;
    CTX->ExecuteThread(Thread);
  }
};

#ifdef VIXL_SIMULATOR
struct DiffState {
  std::array<uint64_t, 16> GPRs {};
  std::array<std::array<uint64_t, 2>, 16> XMMs {};
  uint64_t RFlags {0};
  std::array<uint8_t, 512> Mem {};
};

constexpr uint64_t EFLAGS_ARITH_MASK = (1ULL << 0) | (1ULL << 2) | (1ULL << 4) | (1ULL << 6) | (1ULL << 7) | (1ULL << 11);

template<typename SetupFn>
DiffState ExecuteAndCapture(const fextl::vector<uint8_t>& Code, const OptEnvOptions& BaseOpts, bool DisableOpts, SetupFn&& Setup) {
  OptEnvOptions Opts = BaseOpts;
  Opts.DisableOpts = DisableOpts;
  Opts.CaptureDisasm = false;
  Opts.DisableVixlIndirectCalls = false;
  OptEnv Env(Opts);
  auto* Frame = Env.Thread->CurrentFrame;
  std::memset(Env.DataMem, 0xA5, Env.DataMemSize);
  uint8_t* Base = Env.DataMid();
  const uint64_t StackPtr = reinterpret_cast<uint64_t>(Base + 512);
  Frame->State.gregs[FEXCore::X86State::REG_RBP] = StackPtr;
  Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Base);
  Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Base + 128);
  Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Base + 256);
  Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
  Setup(Frame, Base, StackPtr);

  Env.RunGuest(Code, StackPtr);

  DiffState Out {};
  for (size_t r = 0; r < 16; ++r) {
    Out.GPRs[r] = Frame->State.gregs[r];
    Out.XMMs[r][0] = Frame->State.xmm.sse.data[r][0];
    Out.XMMs[r][1] = Frame->State.xmm.sse.data[r][1];
  }
  Out.RFlags = Env.Impl()->ReconstructCompactedEFLAGS(Env.Thread, false, nullptr, 0) & EFLAGS_ARITH_MASK;
  std::memcpy(Out.Mem.data(), Base, Out.Mem.size());
  return Out;
}

template<typename SetupFn>
DiffState CheckDifferentialParity(const fextl::vector<uint8_t>& Code, const OptEnvOptions& BaseOpts, SetupFn&& Setup, bool CheckFlags = true) {
  const DiffState Ref = ExecuteAndCapture(Code, BaseOpts, /*DisableOpts=*/true, Setup);
  const DiffState Opt = ExecuteAndCapture(Code, BaseOpts, /*DisableOpts=*/false, Setup);
  // Compare every GPR except RSP/RBP/RDI/RSI/RDX pointer values if they differ by mmap base:
  // capture relative offset for pointer-like values and exact match for non-pointer values.
  for (size_t r = 0; r < 16; ++r) {
    if (r == FEXCore::X86State::REG_RSP || r == FEXCore::X86State::REG_RBP || r == FEXCore::X86State::REG_RDI ||
        r == FEXCore::X86State::REG_RSI || r == FEXCore::X86State::REG_RDX) {
      continue;
    }
    CAPTURE(r);
    CHECK(Opt.GPRs[r] == Ref.GPRs[r]);
  }
  for (size_t r = 0; r < 16; ++r) {
    CAPTURE(r);
    CHECK(Opt.XMMs[r][0] == Ref.XMMs[r][0]);
    CHECK(Opt.XMMs[r][1] == Ref.XMMs[r][1]);
  }
  if (CheckFlags) {
    CHECK(Opt.RFlags == Ref.RFlags);
  }
  CHECK(Opt.Mem == Ref.Mem);
  return Opt;
}

int RunInForkedChildExpectSignal(OptEnv& Env, const fextl::vector<uint8_t>& Bytes, uint64_t StackPtr, size_t Slot) {
  const uint64_t RIP = Env.SlotRIP(Slot);
  std::memset(Env.CodeMem + Slot * 256, 0xCC, 256);
  std::memcpy(Env.CodeMem + Slot * 256, Bytes.data(), Bytes.size());
  Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 256, false, false);
  (void)Env.Impl()->CompileCode(Env.Thread, RIP, 256);

  std::fflush(nullptr);
  const pid_t Pid = ::fork();
  REQUIRE(Pid >= 0);
  if (Pid == 0) {
    // Restore default signal handlers so Catch2 does not intercept the expected guard-page SIGSEGV in the child.
    std::signal(SIGSEGV, SIG_DFL);
    std::signal(SIGBUS, SIG_DFL);
    std::signal(SIGABRT, SIG_DFL);
    std::signal(SIGILL, SIG_DFL);
    Env.RunGuest(Bytes, StackPtr, Slot);
    ::_exit(0);
  }
  int Status = 0;
  REQUIRE(::waitpid(Pid, &Status, 0) == Pid);
  return Status;
}
#endif

} // namespace

TEST_CASE("LocalMemoryForwardingOpt - Affine [Base + Index*Scale + Disp] forwarding and aliasing safety") {
  SECTION("Disjoint struct fields on identical indexed anchor forward with zero guest loads") {
    // mov [rdi + rcx*4 + 0], eax; mov [rdi + rcx*4 + 4], edx
    // mov r8d, [rdi + rcx*4 + 0]; mov r9d, [rdi + rcx*4 + 4]; ret
    const fextl::vector<uint8_t> Code {
      0x89, 0x04, 0x8F, 0x89, 0x54, 0x8F, 0x04, 0x44, 0x8B, 0x04, 0x8F, 0x44, 0x8B, 0x4C, 0x8F, 0x04, 0xC3,
    };
    OptEnv Env;
    const auto Stats = Env.CompileAndInspect(Code);
    CHECK(Stats.BodyLoads == 0);

#ifdef VIXL_SIMULATOR
    const auto Res = CheckDifferentialParity(Code, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0x1122'3344'5566'7788ULL;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 0x99AA'BBCC'DDEE'FF00ULL;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 3;
    });
    CHECK(Res.GPRs[FEXCore::X86State::REG_R8] == 0x5566'7788ULL);
    CHECK(Res.GPRs[FEXCore::X86State::REG_R9] == 0xDDEE'FF00ULL);
#endif
  }

  SECTION("Commutative [rdi + rcx + 8] and [rcx + rdi + 8] canonicalize to identical anchor") {
    // mov [rdi + rcx + 8], rax; mov r8, [rcx + rdi + 8]; ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x89, 0x44, 0x0F, 0x08, 0x4C, 0x8B, 0x44, 0x39, 0x08, 0xC3,
    };
    OptEnv Env;
    const auto Stats = Env.CompileAndInspect(Code);
    CHECK(Stats.BodyLoads == 0);

#ifdef VIXL_SIMULATOR
    const auto Res = CheckDifferentialParity(Code, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0xCAFE'BABE'DEAD'BEEFULL;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 16;
    });
    CHECK(Res.GPRs[FEXCore::X86State::REG_R8] == 0xCAFE'BABE'DEAD'BEEFULL);
#endif
  }

  SECTION("Linear index step (rcx + 1)*4 matches prior [rdi + rcx*4 + 4]") {
    // mov [rdi + rcx*4 + 4], eax; inc rcx; mov edx, [rdi + rcx*4]; ret
    const fextl::vector<uint8_t> Code {
      0x89, 0x44, 0x8F, 0x04, 0x48, 0xFF, 0xC1, 0x8B, 0x14, 0x8F, 0xC3,
    };
    OptEnv Env;
    const auto Stats = Env.CompileAndInspect(Code);
    CHECK(Stats.BodyLoads == 0);

#ifdef VIXL_SIMULATOR
    const auto Res = CheckDifferentialParity(Code, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0xA1B2'C3D4ULL;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 5;
    });
    CHECK(Res.GPRs[FEXCore::X86State::REG_RDX] == 0xA1B2'C3D4ULL);
    CHECK(Res.GPRs[FEXCore::X86State::REG_RCX] == 6);
#endif
  }

  SECTION("Zero-extended 32-bit index (UXTW) and cross-block indexed forwarding") {
    // mov ecx, ecx; mov [rdi + rcx*8 + 0], rax; mov [rdi + rcx*8 + 8], rdx; mov r8, [rdi + rcx*8 + 0]; ret
    const fextl::vector<uint8_t> UxtwCode {
      0x89, 0xC9, 0x48, 0x89, 0x04, 0xCF, 0x48, 0x89, 0x54, 0xCF, 0x08, 0x4C, 0x8B, 0x04, 0xCF, 0xC3,
    };
    // mov [rdi + rcx*8], rax; test rdx, rdx; jz .skip; inc rsi; .skip: mov r8, [rdi + rcx*8]; ret
    const fextl::vector<uint8_t> CrossBlockCode {
      0x48, 0x89, 0x04, 0xCF, 0x48, 0x85, 0xD2, 0x74, 0x03, 0x48, 0xFF, 0xC6, 0x4C, 0x8B, 0x04, 0xCF, 0xC3,
    };

    OptEnv Env;
    CHECK(Env.CompileAndInspect(UxtwCode, 0).BodyLoads == 0);
    CHECK(Env.CompileAndInspect(CrossBlockCode, 1).BodyLoads == 0);

#ifdef VIXL_SIMULATOR
    const auto ResUxtw = CheckDifferentialParity(UxtwCode, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0x1234'5678'9ABC'DEF0ULL;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 0x0FED'CBA9'8765'4321ULL;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 0xFFFF'0000'0000'0002ULL;
    });
    CHECK(ResUxtw.GPRs[FEXCore::X86State::REG_R8] == 0x1234'5678'9ABC'DEF0ULL);

    for (uint64_t BranchVal : {0ULL, 1ULL}) {
      const auto ResCB = CheckDifferentialParity(CrossBlockCode, {}, [BranchVal](auto* F, uint8_t*, uint64_t) {
        F->State.gregs[FEXCore::X86State::REG_RAX] = 0x4242'1337'9001'ABCDULL;
        F->State.gregs[FEXCore::X86State::REG_RCX] = 4;
        F->State.gregs[FEXCore::X86State::REG_RDX] = BranchVal;
      });
      CHECK(ResCB.GPRs[FEXCore::X86State::REG_R8] == 0x4242'1337'9001'ABCDULL);
    }
#endif
  }

  SECTION("Negative tests: aliasing different index, different scale, and intervening TSO load block forwarding") {
    // mov [rdi + rcx*4], eax; mov [rdi + rdx*4], r8d; mov r9d, [rdi + rcx*4]; ret
    const fextl::vector<uint8_t> DiffIdx {
      0x89, 0x04, 0x8F, 0x44, 0x89, 0x04, 0x97, 0x44, 0x8B, 0x0C, 0x8F, 0xC3,
    };
    // mov [rdi + rcx*4], eax; mov [rdi + rcx*8], r8d; mov r9d, [rdi + rcx*4]; ret
    const fextl::vector<uint8_t> DiffScale {
      0x89, 0x04, 0x8F, 0x44, 0x89, 0x04, 0xCF, 0x44, 0x8B, 0x0C, 0x8F, 0xC3,
    };
    // mov [rdi + rcx*4], eax; mov r10d, [rsi]; mov r9d, [rdi + rcx*4]; ret
    const fextl::vector<uint8_t> InterveningLoad {
      0x89, 0x04, 0x8F, 0x44, 0x8B, 0x16, 0x44, 0x8B, 0x0C, 0x8F, 0xC3,
    };

    OptEnv Env;
    CHECK(Env.CompileAndInspect(DiffIdx, 0).BodyLoads >= 1);
    CHECK(Env.CompileAndInspect(DiffScale, 1).BodyLoads >= 1);
    CHECK(Env.CompileAndInspect(InterveningLoad, 2).BodyLoads >= 2);

#ifdef VIXL_SIMULATOR
    // When rcx == rdx, store via rdx overwrites [rdi + rcx*4].
    const auto ResIdx = CheckDifferentialParity(DiffIdx, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0x1111'1111U;
      F->State.gregs[FEXCore::X86State::REG_R8] = 0x2222'2222U;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 2;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 2;
    });
    CHECK(ResIdx.GPRs[FEXCore::X86State::REG_R9] == 0x2222'2222U);

    // When rcx == 0, [rdi + rcx*8] aliases [rdi + rcx*4].
    const auto ResScale = CheckDifferentialParity(DiffScale, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0x3333'3333U;
      F->State.gregs[FEXCore::X86State::REG_R8] = 0x4444'4444U;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    });
    CHECK(ResScale.GPRs[FEXCore::X86State::REG_R9] == 0x4444'4444U);
#endif
  }
}

TEST_CASE("LocalMemoryForwardingOpt - Frame reloads and forwarded copies at block boundaries") {
  SECTION("Stack stores through RSP require a fresh RBP load in successor blocks") {
    // mov rbp, rsp; sub rsp, 0x40; mov [rbp - 8], rax; test rdx, rdx; jz .done
    // mov [rsp + 0x10], r8; .done: mov r9, [rbp - 8]; add rsp, 0x40; ret
    const fextl::vector<uint8_t> SinglePred {
      0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x89, 0x45, 0xF8, 0x48, 0x85, 0xD2, 0x74,
      0x05, 0x4C, 0x89, 0x44, 0x24, 0x10, 0x4C, 0x8B, 0x4D, 0xF8, 0x48, 0x83, 0xC4, 0x40, 0xC3,
    };
    // mov rbp, rsp; sub rsp, 0x40; mov [rbp - 8], rax; test rdx, rdx; jz .arm_b
    // mov [rsp + 0x10], r8; jmp .merge; .arm_b: mov [rsp + 0x18], r10
    // .merge: mov r9, [rbp - 8]; add rsp, 0x40; ret
    const fextl::vector<uint8_t> DiamondSame {
      0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x89, 0x45, 0xF8, 0x48, 0x85, 0xD2, 0x74, 0x07, 0x4C, 0x89, 0x44,
      0x24, 0x10, 0xEB, 0x05, 0x4C, 0x89, 0x54, 0x24, 0x18, 0x4C, 0x8B, 0x4D, 0xF8, 0x48, 0x83, 0xC4, 0x40, 0xC3,
    };

    OptEnv Env;
    CHECK(Env.CompileAndInspect(SinglePred, 0).BodyLoads >= 1);
    CHECK(Env.CompileAndInspect(DiamondSame, 1).BodyLoads >= 1);

#ifdef VIXL_SIMULATOR
    for (uint64_t Flag : {0ULL, 1ULL}) {
      const auto R1 = CheckDifferentialParity(SinglePred, {}, [Flag](auto* F, uint8_t*, uint64_t) {
        F->State.gregs[FEXCore::X86State::REG_RAX] = 0x0102'0304'0506'0708ULL;
        F->State.gregs[FEXCore::X86State::REG_R8] = 0x8877'6655'4433'2211ULL;
        F->State.gregs[FEXCore::X86State::REG_RDX] = Flag;
      });
      CHECK(R1.GPRs[FEXCore::X86State::REG_R9] == 0x0102'0304'0506'0708ULL);

      const auto R2 = CheckDifferentialParity(DiamondSame, {}, [Flag](auto* F, uint8_t*, uint64_t) {
        F->State.gregs[FEXCore::X86State::REG_RAX] = 0xFEED'FACE'C0DE'CAFEULL;
        F->State.gregs[FEXCore::X86State::REG_R8] = 0x1111'2222'3333'4444ULL;
        F->State.gregs[FEXCore::X86State::REG_R10] = 0x5555'6666'7777'8888ULL;
        F->State.gregs[FEXCore::X86State::REG_RDX] = Flag;
      });
      CHECK(R2.GPRs[FEXCore::X86State::REG_R9] == 0xFEED'FACE'C0DE'CAFEULL);
    }
#endif
  }

  SECTION("Negative test: conflicting RSP adjustment across diamond arms aliases [rbp - 8] on one path") {
    // mov rbp, rsp; sub rsp, 0x20; mov [rbp - 8], rax; test rdx, rdx; jz .arm_b
    // sub rsp, 0x20; mov [rsp + 0x18], r8; jmp .merge
    // .arm_b: mov [rsp + 0x18], r8 (here rsp + 0x18 == rbp - 8!)
    // .merge: mov r9, [rbp - 8]; mov rsp, rbp; ret
    const fextl::vector<uint8_t> DiamondConflict {
      0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0x45, 0xF8, 0x48, 0x85, 0xD2, 0x74, 0x0B, 0x48, 0x83, 0xEC, 0x20,
      0x4C, 0x89, 0x44, 0x24, 0x18, 0xEB, 0x05, 0x4C, 0x89, 0x44, 0x24, 0x18, 0x4C, 0x8B, 0x4D, 0xF8, 0x48, 0x89, 0xEC, 0xC3,
    };

    OptEnv Env;
    CHECK(Env.CompileAndInspect(DiamondConflict).BodyLoads >= 1);

#ifdef VIXL_SIMULATOR
    // When rdx == 0 (arm_b), [rsp + 0x18] == [rbp - 8], so r9 MUST observe r8.
    const auto ResAlias = CheckDifferentialParity(DiamondConflict, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'BBBB'CCCC'DDDDULL;
      F->State.gregs[FEXCore::X86State::REG_R8] = 0x1357'9BDF'2468'ACE0ULL;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 0;
    });
    CHECK(ResAlias.GPRs[FEXCore::X86State::REG_R9] == 0x1357'9BDF'2468'ACE0ULL);

    // When rdx != 0 (arm_a), [rsp + 0x18] == [rbp - 0x28], so r9 MUST observe rax.
    const auto ResDisjoint = CheckDifferentialParity(DiamondConflict, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0xAAAA'BBBB'CCCC'DDDDULL;
      F->State.gregs[FEXCore::X86State::REG_R8] = 0x1357'9BDF'2468'ACE0ULL;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 1;
    });
    CHECK(ResDisjoint.GPRs[FEXCore::X86State::REG_R9] == 0xAAAA'BBBB'CCCC'DDDDULL);
#endif
  }

  SECTION("An untied XOR can read the original register of a forwarded copy") {
    // mov [rdi], rcx; test cl, 1; jz .merge; mov [rdi+8], rax
    // .merge: mov r10, [rdi]; xor rax, r10; add rax, 1; ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x89, 0x0F, 0xF6, 0xC1, 0x01, 0x74, 0x04, 0x48, 0x89, 0x47, 0x08,
      0x4C, 0x8B, 0x17, 0x4C, 0x31, 0xD0, 0x48, 0x83, 0xC0, 0x01, 0xC3,
    };
    OptEnv Env;
    const auto Once = Env.CompileAndInspect(Code);
    CHECK(Once.BodyLoads == 0);
    // The bit test reads RCX. The 64-bit XOR should read RCX directly too, even
    // though the copy to R10 must survive. Do not assume a particular host ABI.
    const auto Test = std::ranges::find_if(Once.Instructions, [](uint32_t W) { return (W & 0xFEF80000U) == 0x36000000U; }); // TBZ/TBNZ bit 0
    const auto Xor = std::ranges::find_if(Once.Instructions, [](uint32_t W) { return (W & 0xFFE0FC00U) == 0xCA000000U; }); // EOR Xd, Xn, Xm
    REQUIRE(Test != Once.Instructions.end());
    REQUIRE(Xor != Once.Instructions.end());
    const auto Counter = *Test & 31;
    const auto Xn = (*Xor >> 5) & 31;
    const auto Xm = (*Xor >> 16) & 31;
    CHECK((Xn == Counter || Xm == Counter));

#ifdef VIXL_SIMULATOR
    for (uint64_t Value : {0x1234ULL, 0x1235ULL}) {
      const auto Result = CheckDifferentialParity(Code, {}, [Value](auto* F, uint8_t*, uint64_t) {
        F->State.gregs[FEXCore::X86State::REG_RAX] = 0xA5;
        F->State.gregs[FEXCore::X86State::REG_RCX] = Value;
      });
      CHECK(Result.GPRs[FEXCore::X86State::REG_R10] == Value);
      CHECK(Result.GPRs[FEXCore::X86State::REG_RAX] == ((0xA5 ^ Value) + 1));
    }
#endif
  }

  SECTION("A forwarded copy keeps the old source when the source register changes") {
    // mov [rdi], rcx; test edx, edx; jz .merge; mov [rdi+8], rax
    // .merge: mov r10, [rdi]; mov ecx, 0x5a; xor rax, r10; add rax, 1; ret
    const fextl::vector<uint8_t> Code {
      0x48, 0x89, 0x0F, 0x85, 0xD2, 0x74, 0x04, 0x48, 0x89, 0x47, 0x08, 0x4C, 0x8B, 0x17,
      0xB9, 0x5A, 0x00, 0x00, 0x00, 0x4C, 0x31, 0xD0, 0x48, 0x83, 0xC0, 0x01, 0xC3,
    };
    OptEnv Env;
    CHECK(Env.CompileAndInspect(Code).BodyLoads == 0);
#ifdef VIXL_SIMULATOR
    const auto Result = CheckDifferentialParity(Code, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0xA5;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 0x1234;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 1;
    });
    CHECK(Result.GPRs[FEXCore::X86State::REG_R10] == 0x1234);
    CHECK(Result.GPRs[FEXCore::X86State::REG_RAX] == ((0xA5 ^ 0x1234) + 1));
#endif
  }

  SECTION("Frame reloads survive a diamond with or without a backedge") {
    // push rbp; mov rbp, rsp; sub rsp, 0x40; mov rax, rdx; xor r8d, r8d
    // .loop: mov [rbp-8], rax; mov [rbp-0x10], rcx; test cl, 1; jz .arm_b
    //        mov [rsp+0x10], rax; jmp .merge
    // .arm_b: mov [rsp+0x18], rdx
    // .merge: mov r9, [rbp-8]; mov r10, [rbp-0x10]; xor r9, r10; add r8, r9
    //         rol rax, 7; xor eax, 0x12345678; dec rcx; jnz .loop
    // mov rax, r8; add rsp, 0x40; pop rbp; ret
    const fextl::vector<uint8_t> FrameBody {
      0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x40, 0x48, 0x89, 0xD0, 0x45, 0x31, 0xC0, 0x48, 0x89, 0x45, 0xF8, 0x48, 0x89, 0x4D, 0xF0,
      0xF6, 0xC1, 0x01, 0x74, 0x07, 0x48, 0x89, 0x44, 0x24, 0x10, 0xEB, 0x05, 0x48, 0x89, 0x54, 0x24, 0x18, 0x4C, 0x8B, 0x4D, 0xF8, 0x4C,
      0x8B, 0x55, 0xF0, 0x4D, 0x31, 0xD1, 0x4D, 0x01, 0xC8, 0x48, 0xC1, 0xC0, 0x07, 0x35, 0x78, 0x56, 0x34, 0x12, 0x48, 0xFF, 0xC9,
    };
    const fextl::vector<uint8_t> Epilogue {0x4C, 0x89, 0xC0, 0x48, 0x83, 0xC4, 0x40, 0x5D, 0xC3};
    const auto FrameCode = [&](bool Repeat) {
      auto Code = FrameBody;
      if (Repeat) {
        Code.insert(Code.end(), {0x75, 0xCB}); // jnz .loop
      }
      Code.insert(Code.end(), Epilogue.begin(), Epilogue.end());
      return Code;
    };

    // RSP changes between iterations, so [rsp+0x18] aliases [rbp-8] only on the first iteration.
    // push rbp; mov rbp, rsp; sub rsp, 0x20; mov rax, rdx; xor r8d, r8d
    // .loop: mov [rbp-8], rax; mov [rsp+0x18], r9; mov r10, [rbp-8]; add r8, r10
    //        sub rsp, 8; dec rcx; jnz .loop
    // mov rsp, rbp; pop rbp; ret
    const fextl::vector<uint8_t> LoopMutatesRsp {
      0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xD0, 0x45, 0x31, 0xC0, 0x48, 0x89, 0x45, 0xF8, 0x4C, 0x89, 0x4C, 0x24,
      0x18, 0x4C, 0x8B, 0x55, 0xF8, 0x4D, 0x01, 0xD0, 0x48, 0x83, 0xEC, 0x08, 0x48, 0xFF, 0xC9, 0x75, 0xE7, 0x48, 0x89, 0xEC, 0x5D, 0xC3,
    };

    OptEnv Env;
    // Keep the frame reloads at the merge. Forwarding through the loop
    // header would require a live-out copy of RCX on every iteration.
    const auto LoopFramePtr = FrameCode(true);
    const auto Loop = Env.CompileAndInspect(LoopFramePtr, 0);
    CHECK(Loop.BodyLoads >= 1);

    const auto StraightLine = FrameCode(false);
    CHECK(Env.CompileAndInspect(StraightLine, 2).BodyLoads >= 1);

    // LoopMutatesRsp MUST keep the `[rbp-8]` load inside the loop (BodyLoads >= 1).
    CHECK(Env.CompileAndInspect(LoopMutatesRsp, 1).BodyLoads >= 1);

#ifdef VIXL_SIMULATOR
    for (uint64_t CounterValue : {1ULL, 2ULL}) {
      const auto Res = CheckDifferentialParity(StraightLine, {}, [CounterValue](auto* F, uint8_t*, uint64_t) {
        F->State.gregs[FEXCore::X86State::REG_RCX] = CounterValue;
        F->State.gregs[FEXCore::X86State::REG_RDX] = 0x0123'4567'89AB'CDEFULL;
      });
      CHECK(Res.GPRs[FEXCore::X86State::REG_R10] == CounterValue);
      CHECK(Res.GPRs[FEXCore::X86State::REG_RAX] == (0x0123'4567'89AB'CDEFULL ^ CounterValue));
    }

    const auto ResLoop = CheckDifferentialParity(LoopFramePtr, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RCX] = 17;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 0x0123'4567'89AB'CDEFULL;
    });
    CHECK(ResLoop.GPRs[FEXCore::X86State::REG_RAX] == ResLoop.GPRs[FEXCore::X86State::REG_R8]);
    CHECK(ResLoop.GPRs[FEXCore::X86State::REG_R10] == 1);

    // Iteration 1: rsp = rbp - 0x20 -> [rsp+0x18] == [rbp-8] (aliases -> observes r9).
    // Iteration 2: rsp = rbp - 0x28 -> [rsp+0x18] == [rbp-0x10] (disjoint -> observes rax).
    const auto ResMut = CheckDifferentialParity(LoopMutatesRsp, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RCX] = 2;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 0x1111'2222'3333'4444ULL;
      F->State.gregs[FEXCore::X86State::REG_R9] = 0x5555'6666'7777'8888ULL;
    });
    CHECK(ResMut.GPRs[FEXCore::X86State::REG_R8] == (0x5555'6666'7777'8888ULL + 0x1111'2222'3333'4444ULL));
#endif
  }
}

TEST_CASE("LocalMemoryForwardingOpt - KnownZeroAboveBits zero-folding and x87 FToF scalar forwarding") {
  SECTION("GPR->GPR high-half reloads of 32-bit zero-extended store fold to zero") {
    // mov eax, ecx; mov [rdi], rax; mov r8d, [rdi + 4]; movsxd r9, dword [rdi + 4]; ret
    const fextl::vector<uint8_t> PosCode {
      0x89, 0xC8, 0x48, 0x89, 0x07, 0x44, 0x8B, 0x47, 0x04, 0x4C, 0x63, 0x4F, 0x04, 0xC3,
    };
    // mov rax, rcx; mov [rdi], rax; mov r8d, [rdi + 4]; movsxd r9, dword [rdi + 4]; ret
    const fextl::vector<uint8_t> NegCode {
      0x48, 0x89, 0xC8, 0x48, 0x89, 0x07, 0x44, 0x8B, 0x47, 0x04, 0x4C, 0x63, 0x4F, 0x04, 0xC3,
    };

    OptEnv Env;
    CHECK(Env.CompileAndInspect(PosCode, 0).BodyLoads == 0);
    CHECK(Env.CompileAndInspect(NegCode, 1).BodyLoads == 0);

#ifdef VIXL_SIMULATOR
    const auto PosRes = CheckDifferentialParity(
      PosCode, {}, [](auto* F, uint8_t*, uint64_t) { F->State.gregs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'8000'1234ULL; });
    CHECK(PosRes.GPRs[FEXCore::X86State::REG_R8] == 0);
    CHECK(PosRes.GPRs[FEXCore::X86State::REG_R9] == 0);

    const auto NegRes = CheckDifferentialParity(
      NegCode, {}, [](auto* F, uint8_t*, uint64_t) { F->State.gregs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'8000'1234ULL; });
    CHECK(NegRes.GPRs[FEXCore::X86State::REG_R8] == 0xDEAD'BEEFULL);
    CHECK(NegRes.GPRs[FEXCore::X86State::REG_R9] == 0xFFFF'FFFF'DEAD'BEEFULL);
#endif
  }

  SECTION("FPR->FPR zero-vector store folds reload even after source XMM is overwritten") {
    // pxor xmm0, xmm0; movups [rdi], xmm0; movdqa xmm0, xmm2; movups xmm1, [rdi]; ret
    const fextl::vector<uint8_t> Code {
      0x66, 0x0F, 0xEF, 0xC0, 0x0F, 0x11, 0x07, 0x66, 0x0F, 0x6F, 0xC2, 0x0F, 0x10, 0x0F, 0xC3,
    };
    OptEnv Env;
    CHECK(Env.CompileAndInspect(Code).BodyLoads == 0);

#ifdef VIXL_SIMULATOR
    const auto Res = CheckDifferentialParity(Code, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.xmm.sse.data[0][0] = 0xFFFF'FFFF'FFFF'FFFFULL;
      F->State.xmm.sse.data[0][1] = 0xFFFF'FFFF'FFFF'FFFFULL;
      F->State.xmm.sse.data[1][0] = 0xAAAA'BBBB'CCCC'DDDDULL;
      F->State.xmm.sse.data[1][1] = 0xEEEE'FFFF'1111'2222ULL;
      F->State.xmm.sse.data[2][0] = 0x1234'5678'9ABC'DEF0ULL;
      F->State.xmm.sse.data[2][1] = 0x0FED'CBA9'8765'4321ULL;
    });
    CHECK(Res.XMMs[1][0] == 0);
    CHECK(Res.XMMs[1][1] == 0);
    CHECK(Res.XMMs[0][0] == 0x1234'5678'9ABC'DEF0ULL);
    CHECK(Res.XMMs[0][1] == 0x0FED'CBA9'8765'4321ULL);
#endif
  }

  SECTION("x87_f64 fstp dword -> fld dword eliminates scalar float reload under both !AFP and AFP") {
    // fld qword [rsi]; fstp dword [rdi]; fld dword [rdi]; fstp qword [rdx]; ret
    const fextl::vector<uint8_t> X87Code {
      0xDD, 0x06, 0xD9, 0x1F, 0xD9, 0x07, 0xDD, 0x1A, 0xC3,
    };
    // movss [rdi], xmm0; cvtss2sd xmm1, [rdi]; ret (AFP dirty upper lane safety)
    const fextl::vector<uint8_t> AfpCode {
      0xF3, 0x0F, 0x11, 0x07, 0xF3, 0x0F, 0x5A, 0x0F, 0xC3,
    };

    for (bool EnableAFP : {false, true}) {
      CAPTURE(EnableAFP);
      OptEnvOptions Opts {.EnableAFP = EnableAFP, .X87ReducedPrecision = true};
      OptEnv Env(Opts);
      // Only the initial `fld qword [rsi]` should remain as a guest memory load; `fld dword [rdi]` forwards.
      CHECK(Env.CompileAndInspect(X87Code, 0).BodyLoads == 1);

#ifdef VIXL_SIMULATOR
      // Note: CONFIG_O0 skips X87StackOptimizationPass (so x87 code cannot run at O0); verify exact IEEE-754 output directly.
      for (double In : {-123.456789012345, -0.0, 1.5e-10}) {
        CAPTURE(In);
        const auto ResX87 = ExecuteAndCapture(X87Code, Opts, /*DisableOpts=*/false,
                                              [In](auto*, uint8_t* Base, uint64_t) { std::memcpy(Base + 128, &In, sizeof(In)); });
        uint64_t OutBits = 0;
        uint64_t ExpectedBits = 0;
        const double Expected = static_cast<double>(static_cast<float>(In));
        std::memcpy(&OutBits, ResX87.Mem.data() + 256, sizeof(OutBits));
        std::memcpy(&ExpectedBits, &Expected, sizeof(ExpectedBits));
        CHECK(OutBits == ExpectedBits);
      }

      const auto ResAfp = CheckDifferentialParity(
        AfpCode, Opts,
        [](auto* F, uint8_t*, uint64_t) {
          const float V = 3.25F;
          uint32_t Bits = 0;
          std::memcpy(&Bits, &V, sizeof(Bits));
          F->State.xmm.sse.data[0][0] = 0xDEAD'BEEF'0000'0000ULL | Bits;
          F->State.xmm.sse.data[0][1] = 0xCAFE'BABE'1234'5678ULL;
          F->State.xmm.sse.data[1][0] = 0x1111'2222'3333'4444ULL;
          F->State.xmm.sse.data[1][1] = 0x5555'6666'7777'8888ULL;
        },
        /*CheckFlags=*/false);
      double Conv = 0.0;
      std::memcpy(&Conv, &ResAfp.XMMs[1][0], sizeof(Conv));
      CHECK(Conv == 3.25);
      // VIXL simulator does not emulate hardware FPCR.NEP == 1 upper-lane preservation on scalar fcvt.
      if (!EnableAFP) {
        CHECK(ResAfp.XMMs[1][1] == 0x5555'6666'7777'8888ULL);
      }
#endif
    }
  }

#ifdef VIXL_SIMULATOR
  SECTION("Guard-page fault preservation for affine indexed stores") {
    // mov dword [rdi + rcx*4 + 0], eax; mov dword [rdi + rcx*4 + 4], edx; ret
    const fextl::vector<uint8_t> GuardCode {
      0x89, 0x04, 0x8F, 0x89, 0x54, 0x8F, 0x04, 0xC3,
    };
    const size_t PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(PageSize >= 4096);
    auto* Pages = static_cast<uint8_t*>(::mmap(nullptr, PageSize * 2, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Pages != MAP_FAILED);
    REQUIRE(::mprotect(Pages + PageSize, PageSize, PROT_NONE) == 0);

    OptEnv Env;
    auto* Frame = Env.Thread->CurrentFrame;
    const uint64_t StackPtr = reinterpret_cast<uint64_t>(Env.DataMid());
    // rdi + rcx*4 + 0 lands at Pages + PageSize - 4 (writable); +4 lands on PROT_NONE guard page.
    *reinterpret_cast<uint32_t*>(Pages + PageSize - 4) = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Pages + PageSize - 20);
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 4;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xABCD'1234U;
    Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x5678'EF01U;

    const int Status = RunInForkedChildExpectSignal(Env, GuardCode, StackPtr, 0);
    CHECK(WIFSIGNALED(Status));
    CHECK(WTERMSIG(Status) == SIGSEGV);
    CHECK(*reinterpret_cast<uint32_t*>(Pages + PageSize - 4) == 0xABCD'1234U);

    // A four-byte zero writeback at +5 crosses into the guard by one byte.
    // The preceding qword proves only three of those bytes writable.
    const fextl::vector<uint8_t> Overhang {0x89, 0xC8, 0x48, 0x89, 0x07, 0xC7, 0x47, 0x05, 0, 0, 0, 0, 0xC3};
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Pages + PageSize - 8);
    const int OverhangStatus = RunInForkedChildExpectSignal(Env, Overhang, StackPtr, 1);
    REQUIRE(WIFSIGNALED(OverhangStatus));
    CHECK(WTERMSIG(OverhangStatus) == SIGSEGV);
    CHECK(*reinterpret_cast<uint64_t*>(Pages + PageSize - 8) == 4);

    ::munmap(Pages, PageSize * 2);
  }
#endif
}

TEST_CASE("LocalMemoryForwardingOpt - AtomicConstantFoldPass zero-and, SRA const, algebraic, and narrow-const folds") {
  SECTION("lock and [rdi], 0 keeps ldclral (no swpal) across 8/16/32/64-bit with exact flags and memory") {
    // lock and byte [rdi+0], 0; lock and word [rdi+8], 0; lock and dword [rdi+16], 0; lock and qword [rdi+24], 0; ret
    const fextl::vector<uint8_t> AllSizes {
      0xF0, 0x80, 0x27, 0x00, 0xF0, 0x66, 0x83, 0x67, 0x08, 0x00, 0xF0, 0x83, 0x67, 0x10, 0x00, 0xF0, 0x48, 0x83, 0x67, 0x18, 0x00, 0xC3,
    };
    // lock and qword [rdi], 0; ret
    const fextl::vector<uint8_t> Single64 {
      0xF0, 0x48, 0x83, 0x27, 0x00, 0xC3,
    };

#ifdef VIXL_DISASSEMBLER
    {
      OptEnv Env(OptEnvOptions {.CaptureDisasm = true, .DisableVixlIndirectCalls = true});
      const auto& Lines = Env.CompileDisasm(AllSizes, 0);
      CHECK(CountContaining(Lines, "ldclralb ") == 1);
      CHECK(CountContaining(Lines, "ldclralh ") == 1);
      CHECK(CountContaining(Lines, "ldclral ") == 2);
      CHECK(CountContaining(Lines, "swpal") == 0);
    }
#endif

#ifdef VIXL_SIMULATOR
    const auto ResAll = CheckDifferentialParity(AllSizes, {}, [](auto*, uint8_t* Base, uint64_t) { std::memset(Base, 0xFF, 32); });
    CHECK(ResAll.Mem[0] == 0);
    CHECK(ResAll.Mem[1] == 0xFF);
    CHECK(*reinterpret_cast<const uint16_t*>(ResAll.Mem.data() + 8) == 0);
    CHECK(*reinterpret_cast<const uint32_t*>(ResAll.Mem.data() + 16) == 0);
    CHECK(*reinterpret_cast<const uint64_t*>(ResAll.Mem.data() + 24) == 0);

    const auto Res64 = CheckDifferentialParity(
      Single64, {}, [](auto*, uint8_t* Base, uint64_t) { *reinterpret_cast<uint64_t*>(Base) = 0x1234'5678'9ABC'DEF0ULL; });
    CHECK(*reinterpret_cast<const uint64_t*>(Res64.Mem.data()) == 0);
#endif
  }

  SECTION("Combined atomic loop folds SRA const + algebraic not/neg without swpal or dead SRA eviction copies") {
    // xor r8d, r8d; mov r9d, 0x12345678
    // .loop: mov [rcx], r9d; lock and dword [rcx], 0; mov eax, 5
    //        lock sub [rcx+4], eax; lock sub [rcx+8], eax
    //        mov r10d, r9d; not r10d; lock and [rcx+12], r10d
    //        mov r11d, r9d; neg r11d; lock sub [rcx+16], r11d
    //        add r9d, 0x61c88647; add r8d, [rcx+16]; dec rdx; jnz .loop
    // mov eax, [rcx+4]; xor eax, [rcx+8]; xor eax, [rcx+12]; xor eax, [rcx+16]; shl r8, 32; or rax, r8; ret
    const fextl::vector<uint8_t> AtomicLoop {
      0x45, 0x31, 0xC0, 0x41, 0xB9, 0x78, 0x56, 0x34, 0x12, 0x44, 0x89, 0x09, 0xF0, 0x83, 0x21, 0x00, 0xB8, 0x05, 0x00, 0x00, 0x00, 0xF0,
      0x29, 0x41, 0x04, 0xF0, 0x29, 0x41, 0x08, 0x45, 0x89, 0xCA, 0x41, 0xF7, 0xD2, 0xF0, 0x44, 0x21, 0x51, 0x0C, 0x45, 0x89, 0xCB, 0x41,
      0xF7, 0xDB, 0xF0, 0x44, 0x29, 0x59, 0x10, 0x41, 0x81, 0xC1, 0x47, 0x86, 0xC8, 0x61, 0x44, 0x03, 0x41, 0x10, 0x48, 0xFF, 0xCA, 0x75,
      0xC6, 0x8B, 0x41, 0x04, 0x33, 0x41, 0x08, 0x33, 0x41, 0x0C, 0x33, 0x41, 0x10, 0x49, 0xC1, 0xE0, 0x20, 0x4C, 0x09, 0xC0, 0xC3,
    };

#ifdef VIXL_DISASSEMBLER
    {
      OptEnv Env(OptEnvOptions {.CaptureDisasm = true, .DisableVixlIndirectCalls = true});
      const auto& Lines = Env.CompileDisasm(AtomicLoop, 0);
      CHECK(CountContaining(Lines, "swpal") == 0);
      CHECK(CountContaining(Lines, "ldclral ") == 2);
      CHECK(CountContaining(Lines, "ldaddal ") == 3);
      // Only the architectural `not r10d` / `neg r11d` remain; all redundant LSE pre-neg/mvn ops are gone.
      CHECK(CountContaining(Lines, "mvn ") == 1);
      CHECK(CountContaining(Lines, "neg ") == 1);
      // Dead LoadRegister(RAX) nodes removed so RA emits no spurious eviction copy `mov xN, x4`.
      const size_t SpuriousRaxCopies = std::count_if(Lines.begin(), Lines.end(), [](const fextl::string& L) {
        return L.find("mov x") != fextl::string::npos && L.find(", x4") != fextl::string::npos;
      });
      CHECK(SpuriousRaxCopies == 0);
    }
#endif

#ifdef VIXL_SIMULATOR
    const auto ResLoop = CheckDifferentialParity(AtomicLoop, {}, [](auto* F, uint8_t* Base, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Base);
      F->State.gregs[FEXCore::X86State::REG_RDX] = 8;
      auto* Slots = reinterpret_cast<uint32_t*>(Base);
      Slots[0] = 0xFFFF'FFFFU;
      Slots[1] = 0x7000'0000U;
      Slots[2] = 0x6000'0000U;
      Slots[3] = 0xFFFF'FFFFU;
      Slots[4] = 0x1020'3040U;
    });
    CHECK(*reinterpret_cast<const uint32_t*>(ResLoop.Mem.data()) == 0);
#endif
  }

  SECTION("SRA constant tracking and algebraic Not/Xor/Neg folding eliminate mvn/neg before LSE atomics") {
    // mov eax, 5; lock sub dword [rdi], eax; lock sub dword [rsi], eax; ret
    const fextl::vector<uint8_t> SraConstSub {
      0xB8, 0x05, 0x00, 0x00, 0x00, 0xF0, 0x29, 0x07, 0xF0, 0x29, 0x06, 0xC3,
    };
    // mov eax, ecx; not eax; lock and dword [rdi], eax; ret
    const fextl::vector<uint8_t> AlgNot {
      0x89, 0xC8, 0xF7, 0xD0, 0xF0, 0x21, 0x07, 0xC3,
    };
    // mov eax, ecx; xor eax, -1; lock and dword [rdi], eax; ret
    const fextl::vector<uint8_t> AlgXor {
      0x89, 0xC8, 0x83, 0xF0, 0xFF, 0xF0, 0x21, 0x07, 0xC3,
    };
    // shl eax, cl; not eax; lock and dword [rdi], eax; ret
    const fextl::vector<uint8_t> AlgShlNot {
      0xD3, 0xE0, 0xF7, 0xD0, 0xF0, 0x21, 0x07, 0xC3,
    };
    // mov eax, ecx; neg eax; lock sub dword [rdi], eax; ret
    const fextl::vector<uint8_t> AlgNeg {
      0x89, 0xC8, 0xF7, 0xD8, 0xF0, 0x29, 0x07, 0xC3,
    };
    // Negative test: mov eax, ecx; not eax; mov ecx, edx; lock and dword [rdi], eax; ret
    const fextl::vector<uint8_t> AlgOverwrittenSra {
      0x89, 0xC8, 0xF7, 0xD0, 0x89, 0xD1, 0xF0, 0x21, 0x07, 0xC3,
    };

#ifdef VIXL_DISASSEMBLER
    {
      OptEnv Env(OptEnvOptions {.CaptureDisasm = true, .DisableVixlIndirectCalls = true});

      const auto& LinesNot = Env.CompileDisasm(AlgNot, 0);
      CHECK(CountContaining(LinesNot, "ldclral ") == 1);
      // Only the architectural `not eax` remains (for rax output); the second `mvn` inside AtomicFetchAnd is gone.
      CHECK(CountContaining(LinesNot, "mvn ") <= 1);

      const auto& LinesXor = Env.CompileDisasm(AlgXor, 1);
      CHECK(CountContaining(LinesXor, "ldclral ") == 1);
      CHECK(CountContaining(LinesXor, "mvn ") <= 1);

      const auto& LinesShlNot = Env.CompileDisasm(AlgShlNot, 2);
      CHECK(CountContaining(LinesShlNot, "ldclral ") == 1);
      CHECK(CountContaining(LinesShlNot, "mvn ") <= 1);

      const auto& LinesNeg = Env.CompileDisasm(AlgNeg, 3);
      CHECK(CountContaining(LinesNeg, "ldaddal ") == 1);
      CHECK(CountContaining(LinesNeg, "neg ") <= 1);

      const auto& LinesSraConst = Env.CompileDisasm(SraConstSub, 4);
      CHECK(CountContaining(LinesSraConst, "ldaddal ") == 2);
      CHECK(CountContaining(LinesSraConst, "neg ") == 0);

      const auto& LinesOvr = Env.CompileDisasm(AlgOverwrittenSra, 5);
      CHECK(CountContaining(LinesOvr, "ldclral ") == 1);
      CHECK(CountContaining(LinesOvr, "mvn ") == 2);
    }
#endif

#ifdef VIXL_SIMULATOR
    auto RunSetup = [](auto* F, uint8_t* Base, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0x0000'0007ULL;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 0x0000'0005ULL;
      F->State.gregs[FEXCore::X86State::REG_RDX] = 0xFFFF'FF00ULL;
      *reinterpret_cast<uint32_t*>(Base) = 0xABCD'EF55U;
      *reinterpret_cast<uint32_t*>(Base + 128) = 0x1234'5678U;
    };

    const auto ResConst = CheckDifferentialParity(SraConstSub, {}, RunSetup);
    CHECK(*reinterpret_cast<const uint32_t*>(ResConst.Mem.data()) == 0xABCD'EF50U);
    CHECK(*reinterpret_cast<const uint32_t*>(ResConst.Mem.data() + 128) == 0x1234'5673U);

    const auto ResNot = CheckDifferentialParity(AlgNot, {}, RunSetup);
    CHECK(*reinterpret_cast<const uint32_t*>(ResNot.Mem.data()) == (0xABCD'EF55U & ~5U));

    const auto ResXor = CheckDifferentialParity(AlgXor, {}, RunSetup);
    CHECK(*reinterpret_cast<const uint32_t*>(ResXor.Mem.data()) == (0xABCD'EF55U & ~5U));

    const auto ResShlNot = CheckDifferentialParity(AlgShlNot, {}, RunSetup);
    CHECK(*reinterpret_cast<const uint32_t*>(ResShlNot.Mem.data()) == (0xABCD'EF55U & ~(7U << 5)));

    const auto ResNeg = CheckDifferentialParity(AlgNeg, {}, RunSetup);
    CHECK(*reinterpret_cast<const uint32_t*>(ResNeg.Mem.data()) == (0xABCD'EF55U + 5U));

    // Overwritten RCX must NOT be read by lock and [rdi], eax!
    const auto ResOvr = CheckDifferentialParity(AlgOverwrittenSra, {}, RunSetup);
    CHECK(*reinterpret_cast<const uint32_t*>(ResOvr.Mem.data()) == (0xABCD'EF55U & ~5U));
#endif
  }

  SECTION("Direct IR tests: shared multi-use constant fold, narrow constant shrinking, and conditional Neg safety") {
    auto RunAtomicPass = [](auto&& Build, auto&& Verify) {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();

      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);
      Header.first->HasAtomicFetch = true;

      Build(IREmit);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());

      CreateAtomicConstantFoldPass()->Run(&IREmit);
      Validation::CreateIRValidation()->Run(&IREmit);
      Verify(IREmit.ViewIR(), Block);
    };

    // A zero-valued atomic can remove the most recent RCX load. A later
    // fold of AND NOT(RCX) still needs a live definition of RCX.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Init = E._StoreRegister(E._Constant(0), OpSize::i64Bit);
        Init->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RCX).Raw;
        Ref X = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
        Ref Inverted = E._Not(OpSize::i64Bit, X);
        Ref Reload = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
        E._AtomicFetchAdd(OpSize::i64Bit, Reload, Addr);
        E._AtomicFetchAnd(OpSize::i64Bit, Inverted, Addr);
      },
      [](const IRListView& IR, Ref Block) {
        Ref LiveLoad = nullptr;
        bool Checked = false;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_LOADREGISTER && Op->C<IROp_LoadRegister>()->Reg == FEXCore::X86State::REG_RCX) {
            LiveLoad = Node;
          } else if (Op->Op == OP_ATOMICFETCHCLR) {
            REQUIRE(LiveLoad != nullptr);
            CHECK(IR.GetNode(Op->Args[0]) == LiveLoad);
            Checked = true;
          }
        }
        CHECK(Checked);
      });

    // 1. Multi-use shared constant feeding two AtomicFetchSub ops folds both to AtomicFetchAdd sharing one constant.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr1 = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Addr2 = E._LoadRegister(FEXCore::X86State::REG_RSI, RegClass::GPR, OpSize::i64Bit);
        Ref C = E._Constant(5);
        Ref R1 = E._AtomicFetchSub(OpSize::i32Bit, C, Addr1);
        Ref R2 = E._AtomicFetchSub(OpSize::i32Bit, C, Addr2);
        Ref Sum = E._Add(OpSize::i64Bit, R1, R2);
        Ref St = E._StoreRegister(Sum, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t AddCount = 0;
        size_t SubCount = 0;
        size_t ConstCount = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_ATOMICFETCHADD) {
            ++AddCount;
          } else if (Op->Op == OP_ATOMICFETCHSUB) {
            ++SubCount;
          } else if (Op->Op == OP_CONSTANT) {
            ++ConstCount;
            CHECK(static_cast<uint32_t>(Op->C<IROp_Constant>()->Constant) == static_cast<uint32_t>(-5));
          }
        }
        CHECK(AddCount == 2);
        CHECK(SubCount == 0);
        CHECK(ConstCount == 1);
      });

    // 2. Narrow constant shrinking: 64-bit multi-chunk constant used only by i32Bit AtomicFetchAdd shrinks to 0x1.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref C = E._Constant(0x1234'5678'0000'0001ULL);
        Ref R = E._AtomicFetchAdd(OpSize::i32Bit, C, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        bool FoundShrunkConst = false;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_CONSTANT) {
            CHECK(Op->C<IROp_Constant>()->Constant == 1ULL);
            FoundShrunkConst = true;
          }
        }
        CHECK(FoundShrunkConst);
      });

    // 3. Negative test: conditional Neg (Cond != AL) MUST NOT fold AtomicFetchSub into AtomicFetchAdd.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref X = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
        Ref CNeg = E._Neg(OpSize::i32Bit, X, CondClass::NEQ);
        Ref R = E._AtomicFetchSub(OpSize::i32Bit, CNeg, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t SubCount = 0;
        size_t AddCount = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_ATOMICFETCHSUB) {
            ++SubCount;
          } else if (Op->Op == OP_ATOMICFETCHADD) {
            ++AddCount;
          }
        }
        CHECK(SubCount == 1);
        CHECK(AddCount == 0);
      });
  }
}

TEST_CASE("LocalMemoryForwardingOpt - x87RoundingModeElimination across fchs/fabs and negative fadd barrier") {
  // fld qword [rsi]; fldcw [rdi]; fchs; fistp dword [rdx]; fldcw [rcx]; ret
  const fextl::vector<uint8_t> PosFchsCode {
    0xDD, 0x06, 0xD9, 0x2F, 0xD9, 0xE0, 0xDB, 0x1A, 0xD9, 0x29, 0xC3,
  };
  // fld qword [rsi]; fldcw [rdi]; fchs; fabs; fistp dword [rdx]; fldcw [rcx]; ret
  const fextl::vector<uint8_t> PosFchsFabsCode {
    0xDD, 0x06, 0xD9, 0x2F, 0xD9, 0xE0, 0xD9, 0xE1, 0xDB, 0x1A, 0xD9, 0x29, 0xC3,
  };
  // Negative test: fld qword [rsi]; fld qword [r8]; fldcw [rdi]; faddp st1, st0; fistp dword [rdx]; fldcw [rcx]; ret
  const fextl::vector<uint8_t> NegFaddCode {
    0xDD, 0x06, 0x41, 0xDD, 0x00, 0xD9, 0x2F, 0xDE, 0xC1, 0xDB, 0x1A, 0xD9, 0x29, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  SECTION("Disassembly verifies first SetRoundingMode eliminated across fchs/fabs and preserved across faddp") {
    OptEnv Env(OptEnvOptions {
      .X87ReducedPrecision = true,
      .CaptureDisasm = true,
      .DisableVixlIndirectCalls = true,
    });

    const auto& LinesFchs = Env.CompileDisasm(PosFchsCode, 0);
    CHECK(CountContaining(LinesFchs, ", fpcr") == 1);
    CHECK(CountContaining(LinesFchs, "frintz ") == 1);
    CHECK(CountContaining(LinesFchs, "frintm ") == 1);
    CHECK(CountContaining(LinesFchs, "frintp ") == 1);
    CHECK(CountContaining(LinesFchs, "frintn ") == 1);

    const auto& LinesFchsFabs = Env.CompileDisasm(PosFchsFabsCode, 1);
    CHECK(CountContaining(LinesFchsFabs, ", fpcr") == 1);
    CHECK(CountContaining(LinesFchsFabs, "frintz ") == 1);

    const auto& LinesNegFadd = Env.CompileDisasm(NegFaddCode, 2);
    CHECK(CountContaining(LinesNegFadd, ", fpcr") == 2);
    CHECK(CountContaining(LinesNegFadd, "frintz ") == 0);
  }
#endif

#ifdef VIXL_SIMULATOR
  SECTION("Execution across all 4 x87 rounding modes (RN/RM/RP/RZ) produces exact results") {
    // x87 FCW rounding control bits [11:10]: 0=Nearest, 1=Down (-inf), 2=Up (+inf), 3=Trunc (towards 0).
    struct RoundCase {
      double Input;
      uint16_t ModeBits;
      int32_t ExpectedFchs;
    };
    // fchs negates Input first, then fistp rounds with ModeBits.
    const std::array<RoundCase, 12> Cases {{
      // Input = -2.3 -> fchs = +2.3
      {-2.3, 0, 2},
      {-2.3, 1, 2},
      {-2.3, 2, 3},
      {-2.3, 3, 2},
      // Input = +2.3 -> fchs = -2.3
      {2.3, 0, -2},
      {2.3, 1, -3},
      {2.3, 2, -2},
      {2.3, 3, -2},
      // Ties to even: Input = -2.5 -> fchs = +2.5
      {-2.5, 0, 2},
      {-2.5, 1, 2},
      {-2.5, 2, 3},
      {-2.5, 3, 2},
    }};

    OptEnv Env(OptEnvOptions {.X87ReducedPrecision = true});
    uint8_t* Base = Env.DataMid();
    const uint64_t StackPtr = reinterpret_cast<uint64_t>(Base + 512);

    for (const auto& C : Cases) {
      CAPTURE(C.Input, C.ModeBits);
      const uint16_t FcwTemp = static_cast<uint16_t>(0x037FU | (C.ModeBits << 10));
      const uint16_t FcwRestore = 0x037FU;
      std::memcpy(Base + 0, &FcwTemp, sizeof(FcwTemp));
      std::memcpy(Base + 16, &FcwRestore, sizeof(FcwRestore));
      std::memcpy(Base + 128, &C.Input, sizeof(C.Input));
      int32_t OutVal = 0x7FFF'FFFF;
      std::memcpy(Base + 256, &OutVal, sizeof(OutVal));

      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.FCW = FcwRestore;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Base + 0);
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(Base + 16);
      Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Base + 128);
      Frame->State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(Base + 256);

      Env.RunGuest(PosFchsCode, StackPtr, 0);
      std::memcpy(&OutVal, Base + 256, sizeof(OutVal));
      CHECK(OutVal == C.ExpectedFchs);
      CHECK(Frame->State.FCW == FcwRestore);
    }
  }
#endif

  SECTION("Direct IR test: OP_RMWHANDLE between two SetRoundingMode ops preserves rounding elimination") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);
    Header.first->HasX87 = true;

    Ref Mode1 = IREmit._Constant(3);
    Ref Mode2 = IREmit._Constant(0);
    IREmit._SetRoundingMode(Mode1, false, IREmit.Invalid());
    Ref R0 = IREmit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    Ref Handle = IREmit._RMWHandle(R0);
    Ref V = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Rounded = IREmit._Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, V, RoundMode::Host);
    Ref StF = IREmit._StoreRegister(Rounded, OpSize::i128Bit);
    StF->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    Ref StG = IREmit._StoreRegister(Handle, OpSize::i64Bit);
    StG->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RBX).Raw;
    IREmit._SetRoundingMode(Mode2, false, IREmit.Invalid());
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateX87RoundingModeEliminationPass()->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);

    size_t SetRMCount = 0;
    size_t WithModeCount = 0;
    size_t TowardsZeroCount = 0;
    auto View = IREmit.ViewIR();
    for (auto [Node, Op] : View.GetCode(Block)) {
      if (Op->Op == OP_SETROUNDINGMODE) {
        ++SetRMCount;
      } else if (Op->Op == OP_FLOAT_F64TOIWITHMODE) {
        ++WithModeCount;
      } else if (Op->Op == OP_VECTOR_FTOI && Op->C<IROp_Vector_FToI>()->Round == RoundMode::TowardsZero) {
        ++TowardsZeroCount;
      }
    }
    CHECK(SetRMCount == 1);
    CHECK(WithModeCount == 0);
    CHECK(TowardsZeroCount == 1);
  }

  SECTION("Direct IR test: OP_RMWHANDLE between two SetRoundingMode ops preserves dynamic rounding elimination") {
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();

    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 1, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);
    Header.first->HasX87 = true;

    Ref Mode1 = IREmit._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
    Ref Mode2 = IREmit._Constant(0);
    IREmit._SetRoundingMode(Mode1, false, IREmit.Invalid());
    Ref R0 = IREmit._LoadRegister(FEXCore::X86State::REG_RAX, RegClass::GPR, OpSize::i64Bit);
    Ref Handle = IREmit._RMWHandle(R0);
    Ref V = IREmit._LoadRegister(0, RegClass::FPR, OpSize::i128Bit);
    Ref Rounded = IREmit._Vector_FToI(OpSize::i64Bit, OpSize::i64Bit, V, RoundMode::Host);
    Ref StF = IREmit._StoreRegister(Rounded, OpSize::i128Bit);
    StF->Reg = PhysicalRegister(RegClass::FPRFixed, 0).Raw;
    Ref StG = IREmit._StoreRegister(Handle, OpSize::i64Bit);
    StG->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RBX).Raw;
    IREmit._SetRoundingMode(Mode2, false, IREmit.Invalid());
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());

    CreateX87RoundingModeEliminationPass()->Run(&IREmit);
    Validation::CreateIRValidation()->Run(&IREmit);

    size_t SetRMCount = 0;
    size_t WithModeCount = 0;
    auto View = IREmit.ViewIR();
    for (auto [Node, Op] : View.GetCode(Block)) {
      if (Op->Op == OP_SETROUNDINGMODE) {
        ++SetRMCount;
      } else if (Op->Op == OP_FLOAT_F64TOIWITHMODE) {
        ++WithModeCount;
      }
    }
    CHECK(SetRMCount == 1);
    CHECK(WithModeCount == 1);
  }
}

TEST_CASE("LocalMemoryForwardingOpt - contained writebacks preserve the wide store") {
  struct Writeback {
    const char* Name;
    fextl::vector<uint8_t> Code;
    size_t Stores;
  };
  const Writeback Cases[] {
    {"mov [rdi], rax / mov [rdi+1], ah", {0x48, 0x89, 0x07, 0x88, 0x67, 0x01, 0xC3}, 1},
    {"different byte", {0x48, 0x89, 0x07, 0x88, 0x67, 0x02, 0xC3}, 2},
    {"changed source", {0x48, 0x89, 0x07, 0x89, 0xC8, 0x88, 0x67, 0x01, 0xC3}, 2},
    {"mov [rdi], rax / movsx ebx, word [rdi+2] / mov [rdi+2], bx", {0x48, 0x89, 0x07, 0x0F, 0xBF, 0x5F, 0x02, 0x66, 0x89, 0x5F, 0x02, 0xC3}, 1},
    {"movups [rdi], xmm0 / mov ebx, [rdi+12] / mov [rdi+12], ebx", {0x0F, 0x11, 0x07, 0x8B, 0x5F, 0x0C, 0x89, 0x5F, 0x0C, 0xC3}, 1},
    {"last dword, wrong lane", {0x0F, 0x11, 0x07, 0x8B, 0x5F, 0x08, 0x89, 0x5F, 0x0C, 0xC3}, 2},
    {"mov qword [rdi], -2 / mov dword [rdi+4], -1", {0x48, 0xC7, 0x07, 0xFE, 0xFF, 0xFF, 0xFF, 0xC7, 0x47, 0x04, 0xFF, 0xFF, 0xFF, 0xFF, 0xC3}, 1},
    {"mov eax, ecx / mov [rdi], rax / mov dword [rdi+4], 0", {0x89, 0xC8, 0x48, 0x89, 0x07, 0xC7, 0x47, 0x04, 0, 0, 0, 0, 0xC3}, 1},
    {"zero extends past store", {0x89, 0xC8, 0x48, 0x89, 0x07, 0xC7, 0x47, 0x05, 0, 0, 0, 0, 0xC3}, 2},
    {"nonmatching constant", {0x48, 0xC7, 0x07, 0xFE, 0xFF, 0xFF, 0xFF, 0xC7, 0x47, 0x04, 0xFE, 0xFF, 0xFF, 0xFF, 0xC3}, 2},
    {"intervening mfence", {0x48, 0x89, 0x07, 0x0F, 0xAE, 0xF0, 0x88, 0x67, 0x01, 0xC3}, 2},
  };

  for (const auto& C : Cases) {
    CAPTURE(C.Name);
    {
      OptEnv Env;
      const auto Stats = Env.CompileAndInspect(C.Code);
      const auto Base = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig().SRAGPRMapping[FEXCore::X86State::REG_RDI];
      // Immediate STR or STUR (integer or SIMD) through the guest's RDI.
      const auto Stores = std::count_if(Stats.Instructions.begin(), Stats.Instructions.end(), [Base](uint32_t W) {
        const bool Immediate = (W & 0x3B000000U) == 0x39000000U || (W & 0x3B200C00U) == 0x38000000U;
        const bool Store = (W & 0x00C00000U) == 0 || (W & 0xC4C00000U) == 0x04800000U;
        return Immediate && Store && ((W >> 5) & 31U) == Base;
      });
      CHECK(static_cast<size_t>(Stores) == C.Stores);
    }
#ifdef VIXL_SIMULATOR
    CheckDifferentialParity(C.Code, {}, [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = 0x0123'4567'FEDC'BA98ULL;
      F->State.gregs[FEXCore::X86State::REG_RCX] = 0xF1F2'F3F4'F5F6'F7F8ULL;
      F->State.xmm.sse.data[0][0] = 0xDEAD'BEEF'0123'4567ULL;
      F->State.xmm.sse.data[0][1] = 0x89AB'CDEF'FEDC'BA98ULL;
    });
#endif
  }
}

TEST_CASE("LocalMemoryForwardingOpt - reloads wholly inside zeroed SIMD lanes") {
  // movq xmm0, rax / movups [rdi], xmm0 / movsd xmm1, [rdi+8] / movss xmm2, [rdi+12]
  const fextl::vector<uint8_t> Code {
    0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x0F, 0x11, 0x07, 0xF2, 0x0F, 0x10, 0x4F, 0x08, 0xF3, 0x0F, 0x10, 0x57, 0x0C, 0xC3,
  };
  // Crossing the boundary at +8 still observes four live bytes.
  const fextl::vector<uint8_t> Straddling {0x66, 0x48, 0x0F, 0x6E, 0xC0, 0x0F, 0x11, 0x07, 0xF2, 0x0F, 0x10, 0x4F, 0x04, 0xC3};
  for (bool AFP : {false, true}) {
    CAPTURE(AFP);
    const OptEnvOptions Opts {.EnableAFP = AFP};
    {
      OptEnv Ordered(OptEnvOptions {.EnableAFP = AFP, .EnableSoftwareTSO = true});
      CHECK(Ordered.CompileAndInspect(Code).BodyLoads == 2);
    }
    {
      OptEnv Env(Opts);
      CHECK(Env.CompileAndInspect(Code).BodyLoads == 0);
      CHECK(Env.CompileAndInspect(Straddling, 1).BodyLoads == 1);
    }
#ifdef VIXL_SIMULATOR
    const auto Setup = [](auto* F, uint8_t*, uint64_t) {
      F->State.gregs[FEXCore::X86State::REG_RAX] = ~0ULL;
      for (unsigned i = 0; i < 3; ++i) {
        F->State.xmm.sse.data[i][0] = ~0ULL;
        F->State.xmm.sse.data[i][1] = ~0ULL;
      }
    };
    const auto Result = CheckDifferentialParity(Code, Opts, Setup);
    const auto Partial = CheckDifferentialParity(Straddling, Opts, Setup);
    CHECK(Partial.XMMs[1][0] == 0xFFFF'FFFFULL);
    CHECK(Result.XMMs[1] == std::array<uint64_t, 2> {});
    CHECK(Result.XMMs[2] == std::array<uint64_t, 2> {});
#endif
  }
}

TEST_CASE("LocalMemoryForwardingOpt - signed reloads of extended fields") {
  struct Reload {
    const char* Name;
    fextl::vector<uint8_t> Prefix;
    fextl::vector<uint8_t> Suffix;
    uint64_t Expected;
    bool Redundant;
  };
  const Reload Cases[] {
    {"movsx rax, cl / movsxd rax, [rdi]", {0x48, 0x0F, 0xBE, 0xC1}, {0x48, 0x63, 0x07}, 0xFFFF'FFFF'FFFF'FF80ULL, true},
    {"movsx eax, ch / movsx eax, word [rdi]", {0x0F, 0xBE, 0xC5}, {0x0F, 0xBF, 0x07}, 0xFFFF'FF90ULL, true},
    {"destination widens", {0x0F, 0xBE, 0xC1}, {0x48, 0x63, 0x07}, 0xFFFF'FFFF'FFFF'FF80ULL, false},
    {"narrower signed field", {0x48, 0x0F, 0xBF, 0xC1}, {0x48, 0x0F, 0xBE, 0x07}, 0xFFFF'FFFF'FFFF'FF80ULL, false},
  };
  for (const auto& C : Cases) {
    CAPTURE(C.Name);
    auto Code = C.Prefix;
    Code.insert(Code.end(), {0x48, 0x89, 0x07, 0xC3}); // mov [rdi], rax / ret
    auto WithReload = Code;
    WithReload.insert(WithReload.end() - 1, C.Suffix.begin(), C.Suffix.end());
    if (C.Redundant) {
      OptEnv Env;
      const auto Before = Env.CompileAndInspect(Code, 0);
      const auto After = Env.CompileAndInspect(WithReload, 1);
      CHECK(After.TotalInsns == Before.TotalInsns);
    }
#ifdef VIXL_SIMULATOR
    const auto Result = CheckDifferentialParity(
      WithReload, {}, [](auto* F, uint8_t*, uint64_t) { F->State.gregs[FEXCore::X86State::REG_RCX] = 0x1234'5678'1234'9080ULL; });
    CHECK(Result.GPRs[FEXCore::X86State::REG_RAX] == C.Expected);
#endif
  }
}

TEST_CASE("LocalMemoryForwardingOpt - AtomicConstantFoldPass derived ALU chains, absorbing masks, CAS, and CASPair") {
  auto RunAtomicPass = [](auto&& Build, auto&& Verify) {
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
    Validation::CreateIRValidation()->Run(&IREmit);
    Verify(IREmit.ViewIR(), Block);
  };

  SECTION("Direct IR: derived constant ALU chains fold into one Constant and prune dead producers") {
    // 1. AtomicFetchOr(Lshl(1, 5), Addr) -> Constant(32), dead Lshl + constants removed.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Shift = E.IREmitterBase::_Lshl(OpSize::i32Bit, E._Constant(1), E._InlineConstant(5));
        Ref R = E._AtomicFetchOr(OpSize::i32Bit, Shift, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t LshlCount = 0;
        size_t ConstCount = 0;
        uint64_t ConstVal = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_LSHL) {
            ++LshlCount;
          } else if (Op->Op == OP_CONSTANT) {
            ++ConstCount;
            ConstVal = Op->C<IROp_Constant>()->Constant;
          }
        }
        CHECK(LshlCount == 0);
        CHECK(ConstCount == 1);
        CHECK(ConstVal == 32ULL);
      });

    // 2. AtomicFetchAnd(Not(Lshl(1, 5)), Addr) -> AtomicFetchCLR(Constant(32), Addr), dead Not + Lshl + constants removed.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Mask = E.IREmitterBase::_Not(OpSize::i32Bit, E.IREmitterBase::_Lshl(OpSize::i32Bit, E._Constant(1), E._InlineConstant(5)));
        Ref R = E._AtomicFetchAnd(OpSize::i32Bit, Mask, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t ClrCount = 0;
        size_t DeadOps = 0;
        size_t ConstCount = 0;
        uint64_t ConstVal = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_ATOMICFETCHCLR) {
            ++ClrCount;
          } else if (Op->Op == OP_NOT || Op->Op == OP_LSHL || Op->Op == OP_ATOMICFETCHAND) {
            ++DeadOps;
          } else if (Op->Op == OP_CONSTANT) {
            ++ConstCount;
            ConstVal = Op->C<IROp_Constant>()->Constant;
          }
        }
        CHECK(ClrCount == 1);
        CHECK(DeadOps == 0);
        CHECK(ConstCount == 1);
        CHECK(ConstVal == 32ULL);
      });

    // 3. AtomicFetchSub(Or(0x100, 0x20), Addr) -> AtomicFetchAdd(Constant(-0x120 & 0xFFFFFFFF), Addr), dead Or pruned.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Val = E.IREmitterBase::_Or(OpSize::i32Bit, E._Constant(0x100), E._InlineConstant(0x20));
        Ref R = E._AtomicFetchSub(OpSize::i32Bit, Val, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t AddCount = 0;
        size_t DeadOps = 0;
        size_t ConstCount = 0;
        uint64_t ConstVal = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_ATOMICFETCHADD) {
            ++AddCount;
          } else if (Op->Op == OP_OR || Op->Op == OP_ATOMICFETCHSUB) {
            ++DeadOps;
          } else if (Op->Op == OP_CONSTANT) {
            ++ConstCount;
            ConstVal = Op->C<IROp_Constant>()->Constant;
          }
        }
        CHECK(AddCount == 1);
        CHECK(DeadOps == 0);
        CHECK(ConstCount == 1);
        CHECK(static_cast<uint32_t>(ConstVal) == static_cast<uint32_t>(-0x120));
      });

    // 4. Absorbing masks: And(x, 0) -> InlineConstant(0); AtomicFetchAnd(Or(x, ~0)) -> AtomicFetchCLR(InlineConstant(0)).
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Dyn = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
        Ref Zero = E.IREmitterBase::_And(OpSize::i32Bit, Dyn, E._Constant(0));
        Ref AllOnes = E.IREmitterBase::_Or(OpSize::i32Bit, Dyn, E._Constant(0xFFFF'FFFFULL));
        Ref R1 = E._AtomicFetchAdd(OpSize::i32Bit, Zero, Addr);
        Ref R2 = E._AtomicFetchAnd(OpSize::i32Bit, AllOnes, Addr);
        Ref St = E._StoreRegister(E._Xor(OpSize::i64Bit, R1, R2), OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t InlineZeroAtomics = 0;
        size_t DeadOps = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_ATOMICFETCHADD || Op->Op == OP_ATOMICFETCHCLR) {
            const auto* ArgH = IR.GetOp<IROp_Header>(Op->Args[0]);
            if (ArgH->Op == OP_INLINECONSTANT && ArgH->C<IROp_InlineConstant>()->Constant == 0) {
              ++InlineZeroAtomics;
            }
          } else if (Op->Op == OP_AND || Op->Op == OP_OR || Op->Op == OP_ATOMICFETCHAND || Op->Op == OP_CONSTANT) {
            ++DeadOps;
          }
        }
        CHECK(InlineZeroAtomics == 2);
        CHECK(DeadOps == 0);
      });

    // 5. Complex derived chains: Bfi + AddShift + Orlshl + Ror fold cleanly; multi-use chain is NOT duplicated.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Chain = E.IREmitterBase::_Orlshl(
          OpSize::i32Bit, E._Constant(0x03), E.IREmitterBase::_AddShift(OpSize::i32Bit, E._Constant(1), E._Constant(2), ShiftType::LSL, 1), 4);
        // 1 + (2 << 1) = 5; 0x03 | (5 << 4) = 0x53.
        Ref R = E._AtomicFetchXor(OpSize::i32Bit, Chain, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t ConstCount = 0;
        uint64_t ConstVal = 0;
        size_t DeadALU = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_ORLSHL || Op->Op == OP_ADDSHIFT) {
            ++DeadALU;
          } else if (Op->Op == OP_CONSTANT) {
            ++ConstCount;
            ConstVal = Op->C<IROp_Constant>()->Constant;
          }
        }
        CHECK(DeadALU == 0);
        CHECK(ConstCount == 1);
        CHECK(ConstVal == 0x53ULL);
      });

    // Multi-use guard: Lshl(1, 5) used by both AtomicFetchOr and StoreRegister must stay intact.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Shared = E.IREmitterBase::_Lshl(OpSize::i32Bit, E._Constant(1), E._Constant(5));
        Ref R = E._AtomicFetchOr(OpSize::i32Bit, Shared, Addr);
        Ref St1 = E._StoreRegister(Shared, OpSize::i64Bit);
        St1->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RDX).Raw;
        Ref St2 = E._StoreRegister(R, OpSize::i64Bit);
        St2->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t LshlCount = 0;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_LSHL) {
            ++LshlCount;
          }
        }
        CHECK(LshlCount == 1);
      });
  }

  SECTION("Direct IR: OP_CAS and OP_CASPAIR derived constant folding, 32-bit shrink, extract bypass, and 64-bit guard") {
    // 1. OP_CAS derived constant chain folds to one Constant.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Exp = E._Constant(0);
        Ref Des = E.IREmitterBase::_Lshl(OpSize::i32Bit, E._Constant(1), E._Constant(6));
        Ref R = E._CAS(OpSize::i32Bit, Exp, Des, Addr);
        Ref St = E._StoreRegister(R, OpSize::i64Bit);
        St->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t LshlCount = 0;
        bool Found64 = false;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_LSHL) {
            ++LshlCount;
          } else if (Op->Op == OP_CONSTANT && Op->C<IROp_Constant>()->Constant == 64ULL) {
            Found64 = true;
          }
        }
        CHECK(LshlCount == 0);
        CHECK(Found64);
      });

    // 2. OP_CASPAIR (ElementSize == i32Bit): shrinks 64-bit constant, folds derived Lshl, bypasses single-use Bfe.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Src = E._LoadRegister(FEXCore::X86State::REG_RCX, RegClass::GPR, OpSize::i64Bit);
        Ref ExpLo = E._Constant(0x1234'5678'0000'0005ULL);
        Ref ExpHi = E.IREmitterBase::_Lshl(OpSize::i32Bit, E._Constant(1), E._Constant(7));
        Ref DesLo = E._Bfe(OpSize::i64Bit, 32, 0, Src);
        Ref DesHi = E._Constant(0x9ABC'DEF0'0000'0009ULL);
        Ref OutLo = E._AllocateGPR(true);
        Ref OutHi = E._AllocateGPR(true);
        E._CASPair(OpSize::i32Bit, ExpLo, ExpHi, DesLo, DesHi, Addr, OutLo, OutHi);
        Ref St1 = E._StoreRegister(OutLo, OpSize::i64Bit);
        St1->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
        Ref St2 = E._StoreRegister(OutHi, OpSize::i64Bit);
        St2->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RDX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        size_t BfeCount = 0;
        size_t LshlCount = 0;
        bool Found5 = false;
        bool Found128 = false;
        bool Found9 = false;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_BFE) {
            ++BfeCount;
          } else if (Op->Op == OP_LSHL) {
            ++LshlCount;
          } else if (Op->Op == OP_CONSTANT) {
            const uint64_t C = Op->C<IROp_Constant>()->Constant;
            Found5 |= (C == 5ULL);
            Found128 |= (C == 128ULL);
            Found9 |= (C == 9ULL);
            CHECK((C >> 32) == 0);
          }
        }
        CHECK(BfeCount == 0);
        CHECK(LshlCount == 0);
        CHECK(Found5);
        CHECK(Found128);
        CHECK(Found9);
      });

    // 3. Negative guard: OP_CASPAIR with ElementSize == i64Bit MUST NOT truncate 64-bit constants.
    RunAtomicPass(
      [](IREmitter& E) {
        Ref Addr = E._LoadRegister(FEXCore::X86State::REG_RDI, RegClass::GPR, OpSize::i64Bit);
        Ref Wide = E._Constant(0x1234'5678'0000'0005ULL);
        Ref Zero = E._Constant(0);
        Ref OutLo = E._AllocateGPR(true);
        Ref OutHi = E._AllocateGPR(true);
        E._CASPair(OpSize::i64Bit, Wide, Zero, Zero, Zero, Addr, OutLo, OutHi);
        Ref St1 = E._StoreRegister(OutLo, OpSize::i64Bit);
        St1->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RAX).Raw;
        Ref St2 = E._StoreRegister(OutHi, OpSize::i64Bit);
        St2->Reg = PhysicalRegister(RegClass::GPRFixed, FEXCore::X86State::REG_RDX).Raw;
      },
      [](const IRListView& IR, Ref Block) {
        bool FoundWide = false;
        for (auto [Node, Op] : IR.GetCode(Block)) {
          if (Op->Op == OP_CONSTANT && Op->C<IROp_Constant>()->Constant == 0x1234'5678'0000'0005ULL) {
            FoundWide = true;
          }
        }
        CHECK(FoundWide);
      });
  }

  SECTION("x86-64 ARM64 disassembly and VIXL differential parity for derived-mask atomics and cmpxchg8b") {
    // mov eax, 1; shl eax, 5; not eax; lock and dword [rdi], eax; ret
    const fextl::vector<uint8_t> BitClearMask {
      0xB8, 0x01, 0x00, 0x00, 0x00, 0xC1, 0xE0, 0x05, 0xF7, 0xD0, 0xF0, 0x21, 0x07, 0xC3,
    };
    // mov eax, 0x10; or eax, 0x20; lock or dword [rdi], eax; ret
    const fextl::vector<uint8_t> BitSetMask {
      0xB8, 0x10, 0x00, 0x00, 0x00, 0x83, 0xC8, 0x20, 0xF0, 0x09, 0x07, 0xC3,
    };
    // mov eax, 1; lock xadd dword [rsi], eax; mov eax, 0x11; mov edx, 0x22; mov ebx, 0x33; mov ecx, 0x44; lock cmpxchg8b [rdi]; ret
    const fextl::vector<uint8_t> CasPairWithAtomic {
      0xB8, 0x01, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC1, 0x06, 0xB8, 0x11, 0x00, 0x00, 0x00, 0xBA, 0x22, 0x00,
      0x00, 0x00, 0xBB, 0x33, 0x00, 0x00, 0x00, 0xB9, 0x44, 0x00, 0x00, 0x00, 0xF0, 0x0F, 0xC7, 0x0F, 0xC3,
    };

#ifdef VIXL_DISASSEMBLER
    {
      OptEnv Env(OptEnvOptions {.CaptureDisasm = true, .DisableVixlIndirectCalls = true});
      const auto& LinesClr = Env.CompileDisasm(BitClearMask, 0);
      CHECK(CountContaining(LinesClr, "ldclral ") == 1);
      CHECK(CountContaining(LinesClr, "swpal") == 0);

      const auto& LinesOr = Env.CompileDisasm(BitSetMask, 1);
      CHECK(CountContaining(LinesOr, "ldsetal ") == 1);

      const auto& LinesCasPair = Env.CompileDisasm(CasPairWithAtomic, 2);
      CHECK(CountContaining(LinesCasPair, "caspal ") == 1);
    }
#endif

#ifdef VIXL_SIMULATOR
    const auto ResClr =
      CheckDifferentialParity(BitClearMask, {}, [](auto*, uint8_t* Base, uint64_t) { *reinterpret_cast<uint32_t*>(Base) = 0xFFFF'FFFFU; });
    CHECK(*reinterpret_cast<const uint32_t*>(ResClr.Mem.data()) == (0xFFFF'FFFFU & ~(1U << 5)));

    const auto ResOr =
      CheckDifferentialParity(BitSetMask, {}, [](auto*, uint8_t* Base, uint64_t) { *reinterpret_cast<uint32_t*>(Base) = 0x0000'0005U; });
    CHECK(*reinterpret_cast<const uint32_t*>(ResOr.Mem.data()) == 0x0000'0035U);

    const auto ResCasPair = CheckDifferentialParity(CasPairWithAtomic, {}, [](auto*, uint8_t* Base, uint64_t) {
      *reinterpret_cast<uint32_t*>(Base) = 0x11U;
      *reinterpret_cast<uint32_t*>(Base + 4) = 0x22U;
      *reinterpret_cast<uint32_t*>(Base + 128) = 0x100U;
    });
    CHECK(*reinterpret_cast<const uint32_t*>(ResCasPair.Mem.data()) == 0x33U);
    CHECK(*reinterpret_cast<const uint32_t*>(ResCasPair.Mem.data() + 4) == 0x44U);
    CHECK(*reinterpret_cast<const uint32_t*>(ResCasPair.Mem.data() + 128) == 0x101U);
#endif
  }
}
