// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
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

struct BlockLayoutEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  DisasmCapture Capture;

  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 4; // Page0: code, Page1-2: data, Page3: stack
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  explicit BlockLayoutEnv(bool EnableLazyAFP = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    if (EnableLazyAFP) {
      HostFeatures.SupportsAFP = true;
      HostFeatures.ProcessFeatures.LazyAFP = true;
    }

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
    std::memset(Mem + PageSize, 0, PageSize * 3);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~BlockLayoutEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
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

  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(Mem + TotalMemSize - 64);
  }

  uint64_t* DataPtr() const {
    return reinterpret_cast<uint64_t*>(Mem + PageSize);
  }

  void SetXMMFloat(size_t Idx, float Val) {
    const uint32_t Bits = std::bit_cast<uint32_t>(Val);
    auto& State = Thread->CurrentFrame->State;
    if (Impl()->HostFeatures.SupportsSVE256()) {
      State.xmm.avx.data[Idx][0] = Bits;
      State.xmm.avx.data[Idx][1] = 0;
      State.xmm.avx.data[Idx][2] = 0;
      State.xmm.avx.data[Idx][3] = 0;
    } else {
      State.xmm.sse.data[Idx][0] = Bits;
      State.xmm.sse.data[Idx][1] = 0;
    }
  }

  float GetXMMFloat(size_t Idx) const {
    const auto& State = Thread->CurrentFrame->State;
    const uint32_t Bits = static_cast<uint32_t>(Impl()->HostFeatures.SupportsSVE256() ? State.xmm.avx.data[Idx][0] : State.xmm.sse.data[Idx][0]);
    return std::bit_cast<float>(Bits);
  }

  void InvalidateCode() {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  fextl::vector<fextl::string> CompileDisasm(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCode();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    Capture.Compile(*CTX, Thread, CodeRIP());
    return Capture.Lines;
  }

  void RunGuest(const fextl::vector<uint8_t>& Bytes, bool Recompile = true) {
    REQUIRE(Bytes.size() <= PageSize);
    if (Recompile) {
      InvalidateCode();
      std::memset(Mem, 0xCC, PageSize);
      std::memcpy(Mem, Bytes.data(), Bytes.size());
    }
    auto* Frame = Thread->CurrentFrame;
    const uint64_t RSP = StackTop();
    *reinterpret_cast<uint64_t*>(RSP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = RSP;
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

// Returns x86-64 code with:
//   B0: cmp rdi, rsi; jcc B2_hot;
//   B1 (interleaved cold exit): xor eax, eax; ret
//   B2_hot (non-terminal -> placed immediately after B0 -> forces CondJump inversion):
//       mov eax, 1; test rdx, rdx; jnz B3; ret
//   B3: add eax, 10; ret
fextl::vector<uint8_t> BuildNZCVInvertedJump(uint8_t JccOpcode) {
  return {
    0x48,      0x39, 0xF7,             // cmp rdi, rsi
    JccOpcode, 0x03,                   // jcc +3 -> B2_hot
    0x31,      0xC0,                   // B1_cold: xor eax, eax
    0xC3,                              // ret
    0xB8,      0x01, 0x00, 0x00, 0x00, // B2_hot: mov eax, 1
    0x48,      0x85, 0xD2,             // test rdx, rdx
    0x75,      0x01,                   // jnz +1 -> B3
    0xC3,                              // ret
    0x83,      0xC0, 0x0A,             // B3: add eax, 10
    0xC3,                              // ret
  };
}

// Same layout shape, but B0 uses ucomiss xmm0, xmm1; jcc B2_hot.
// When HotReadsFlags == false, only B1_cold reads ZF/CF/PF (exercising RFCE SetFloatFlagsAfterBranch
// with TrueFloatFlags == 0, FalseFloatFlags != 0 -> inverted TakenFloatFlags != 0, FallthroughFloatFlags == 0).
fextl::vector<uint8_t> BuildFloatFlagsInvertedJump(uint8_t JccOpcode, bool HotReadsFlags) {
  if (HotReadsFlags) {
    return {
      0x0F,      0x2E, 0xC1,             // ucomiss xmm0, xmm1
      JccOpcode, 0x0F,                   // jcc +15 -> B2_hot (0x14)
      0x0F,      0x94, 0xC0,             // B1_cold: sete al
      0x0F,      0x92, 0xC1,             // setb cl
      0x0F,      0x9A, 0xC2,             // setp dl
      0xBE,      0x00, 0x00, 0x00, 0x00, // mov esi, 0
      0xC3,                              // ret
      0x0F,      0x94, 0xC0,             // B2_hot: sete al
      0x0F,      0x92, 0xC1,             // setb cl
      0x0F,      0x9A, 0xC2,             // setp dl
      0xBE,      0x01, 0x00, 0x00, 0x00, // mov esi, 1
      0x48,      0x85, 0xFF,             // test rdi, rdi
      0x75,      0x01,                   // jnz +1 -> B3
      0xC3,                              // ret
      0x83,      0xC6, 0x0A,             // B3: add esi, 10
      0xC3,                              // ret
    };
  }
  return {
    0x0F,      0x2E, 0xC1,             // ucomiss xmm0, xmm1
    JccOpcode, 0x0F,                   // jcc +15 -> B2_hot (0x14)
    0x0F,      0x94, 0xC0,             // B1_cold: sete al
    0x0F,      0x92, 0xC1,             // setb cl
    0x0F,      0x9A, 0xC2,             // setp dl
    0xBE,      0x00, 0x00, 0x00, 0x00, // mov esi, 0
    0xC3,                              // ret
    0xBE,      0x01, 0x00, 0x00, 0x00, // B2_hot: mov esi, 1
    0x48,      0x85, 0xFF,             // test rdi, rdi (clobbers flags -> TrueFloatFlags == 0)
    0x75,      0x01,                   // jnz +1 -> B3
    0xC3,                              // ret
    0x83,      0xC6, 0x0A,             // B3: add esi, 10
    0xC3,                              // ret
  };
}
} // namespace

TEST_CASE("BlockLayout - Hot loop packs contiguously, inverts hot branches, and executes identically") {
  BlockLayoutEnv Env;
  // B0: test rcx, rcx; jnz B2_loop
  // B1 (interleaved early exit): mov eax, -1; ret
  // B2_loop: cmp qword [rdi], 0; jne B4_body
  // B3 (interleaved cold trap): ud2
  // B4_body: add rax, [rdi]; add rdi, 8; dec rcx; jnz B2_loop
  // B5: ret
  const fextl::vector<uint8_t> LoopCode {
    0x48, 0x85, 0xC9,             // test rcx, rcx
    0x75, 0x06,                   // jnz +6 -> B2_loop (0x0B)
    0xB8, 0xFF, 0xFF, 0xFF, 0xFF, // B1_early: mov eax, -1
    0xC3,                         // ret
    0x48, 0x83, 0x3F, 0x00,       // B2_loop: cmp qword [rdi], 0
    0x75, 0x02,                   // jne +2 -> B4_body (0x13)
    0x0F, 0x0B,                   // B3_trap: ud2
    0x48, 0x03, 0x07,             // B4_body: add rax, [rdi]
    0x48, 0x83, 0xC7, 0x08,       // add rdi, 8
    0x48, 0xFF, 0xC9,             // dec rcx
    0x75, 0xEC,                   // jnz -20 -> B2_loop (0x0B)
    0xC3,                         // B5_exit: ret
  };

#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
  {
    const auto Lines = Env.CompileDisasm(LoopCode);
    // Entry B0 must invert `jnz B2_loop` to `b.eq #+...` (or `cbz x5, #+...`) and fall straight into B2_loop.
    std::optional<size_t> EntryBranch;
    for (size_t i = 0; i < Lines.size(); ++i) {
      if (Lines[i].find("b.eq #+") != fextl::string::npos || Lines[i].find("cbz x5, #+") != fextl::string::npos) {
        EntryBranch = i;
        break;
      }
    }
    REQUIRE(EntryBranch.has_value());

    // Find the backward loop latch branch (`b.ne #-` or `cbnz x5, #-`).
    std::optional<size_t> LatchIdx;
    for (size_t i = *EntryBranch + 1; i < Lines.size(); ++i) {
      if (Lines[i].find("b.ne #-") != fextl::string::npos || Lines[i].find("cbnz x5, #-") != fextl::string::npos) {
        LatchIdx = i;
        break;
      }
    }
    REQUIRE(LatchIdx.has_value());

    // Zero unconditional `b ` instructions anywhere between entry check and loop latch!
    size_t UncondInHotLoop = 0;
    for (size_t i = *EntryBranch; i <= *LatchIdx; ++i) {
      if (Lines[i].starts_with("b ")) {
        ++UncondInHotLoop;
      }
    }
    CHECK(UncondInHotLoop == 0);

    // Cold B1_early (`mov w4, #0xffffffff`) must be sunk AFTER the loop latch.
    const auto ColdEarlyIdx = FindFirstContaining(Lines, "mov w4, #0xffffffff");
    REQUIRE(ColdEarlyIdx.has_value());
    CHECK(*ColdEarlyIdx > *LatchIdx);
  }
#endif

  // Execute: rcx == 0 takes early exit B1 -> eax == 0xFFFF'FFFF.
  {
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataPtr());
    Env.RunGuest(LoopCode, /*Recompile=*/true);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0xFFFF'FFFFULL);
  }

  // Execute: rcx == 5 sums {10, 20, 30, 40, 50} -> rax == 150.
  {
    uint64_t* Arr = Env.DataPtr();
    Arr[0] = 10;
    Arr[1] = 20;
    Arr[2] = 30;
    Arr[3] = 40;
    Arr[4] = 50;

    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = 5;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Arr);
    Env.RunGuest(LoopCode, /*Recompile=*/false);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 150);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
  }
}

TEST_CASE("BlockLayout - CondJump fallthrough inversion executes accurately across NZCV, cbz/cbnz, and tbz/tbnz") {
  BlockLayoutEnv Env;

  SECTION("All NZCV branch conditions (EQ/NEQ/ULT/UGE/ULE/UGT/SLT/SGE/SLE/SGT/MI/PL/VS/VC)") {
    struct CondCase {
      uint8_t Opcode;
      bool (*Pred)(uint64_t A, uint64_t B);
    };

    const std::array<CondCase, 14> Cases {{
      {0x74, [](uint64_t A, uint64_t B) { return A == B; }},                                             // je  (EQ)
      {0x75, [](uint64_t A, uint64_t B) { return A != B; }},                                             // jne (NEQ)
      {0x72, [](uint64_t A, uint64_t B) { return A < B; }},                                              // jb  (ULT)
      {0x73, [](uint64_t A, uint64_t B) { return A >= B; }},                                             // jae (UGE)
      {0x76, [](uint64_t A, uint64_t B) { return A <= B; }},                                             // jbe (ULE)
      {0x77, [](uint64_t A, uint64_t B) { return A > B; }},                                              // ja  (UGT)
      {0x7C, [](uint64_t A, uint64_t B) { return static_cast<int64_t>(A) < static_cast<int64_t>(B); }},  // jl  (SLT)
      {0x7D, [](uint64_t A, uint64_t B) { return static_cast<int64_t>(A) >= static_cast<int64_t>(B); }}, // jge (SGE)
      {0x7E, [](uint64_t A, uint64_t B) { return static_cast<int64_t>(A) <= static_cast<int64_t>(B); }}, // jle (SLE)
      {0x7F, [](uint64_t A, uint64_t B) { return static_cast<int64_t>(A) > static_cast<int64_t>(B); }},  // jg  (SGT)
      {0x78, [](uint64_t A, uint64_t B) { return static_cast<int64_t>(A - B) < 0; }},                    // js  (MI)
      {0x79, [](uint64_t A, uint64_t B) { return static_cast<int64_t>(A - B) >= 0; }},                   // jns (PL)
      {0x70,
       [](uint64_t A, uint64_t B) { // jo  (VS)
         int64_t Diff {};
         return __builtin_sub_overflow(static_cast<int64_t>(A), static_cast<int64_t>(B), &Diff);
       }},
      {0x71,
       [](uint64_t A, uint64_t B) { // jno (VC)
         int64_t Diff {};
         return !__builtin_sub_overflow(static_cast<int64_t>(A), static_cast<int64_t>(B), &Diff);
       }},
    }};

    constexpr std::array<std::pair<uint64_t, uint64_t>, 6> Inputs {{
      {5, 5},
      {5, 10},
      {10, 5},
      {0, UINT64_MAX},
      {static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), static_cast<uint64_t>(-1LL)},
      {static_cast<uint64_t>(std::numeric_limits<int64_t>::min()), 1},
    }};

    for (const auto& C : Cases) {
      const auto Code = BuildNZCVInvertedJump(C.Opcode);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
      const auto Lines = Env.CompileDisasm(Code);
      const auto MovHot = FindFirstContaining(Lines, "mov w4, #0x1");
      REQUIRE(MovHot.has_value());
      // No unconditional `b` before the inverted fallthrough into B2_hot.
      for (size_t i = 0; i < *MovHot; ++i) {
        CHECK_FALSE(Lines[i].starts_with("b "));
      }
#endif
      bool First = true;
      for (const auto [A, B] : Inputs) {
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = A;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = B;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
        Env.RunGuest(Code, /*Recompile=*/First);
        First = false;
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == (C.Pred(A, B) ? 1ULL : 0ULL));
      }
    }
  }

  SECTION("Non-NZCV cbz <-> cbnz inversion") {
    for (const bool JumpIfNotZero : {true, false}) {
      const fextl::vector<uint8_t> Code {
        0x48,
        0x85,
        0xFF, // test rdi, rdi
        static_cast<uint8_t>(JumpIfNotZero ? 0x75 : 0x74),
        0x03, // jnz/jz +3 -> B2_hot
        0x31,
        0xC0, // B1_cold: xor eax, eax
        0xC3, // ret
        0xB8,
        0x01,
        0x00,
        0x00,
        0x00, // B2_hot: mov eax, 1
        0x48,
        0x85,
        0xD2, // test rdx, rdx
        0x75,
        0x01, // jnz +1 -> B3
        0xC3, // ret
        0x83,
        0xC0,
        0x0A, // B3: add eax, 10
        0xC3, // ret
      };
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
      const auto Lines = Env.CompileDisasm(Code);
      const auto ExpectedInv = JumpIfNotZero ? "cbz " : "cbnz ";
      const auto BranchIdx = FindFirstContaining(Lines, ExpectedInv);
      const auto MovHot = FindFirstContaining(Lines, "mov w4, #0x1");
      REQUIRE((BranchIdx && MovHot));
      CHECK(*BranchIdx < *MovHot);
      for (size_t i = 0; i < *MovHot; ++i) {
        CHECK_FALSE(Lines[i].starts_with("b "));
      }
#endif
      bool First = true;
      for (const uint64_t Val : {0ULL, 1ULL, 0x8000'0000'0000'0000ULL}) {
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = Val;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
        Env.RunGuest(Code, /*Recompile=*/First);
        First = false;
        const bool Expected = JumpIfNotZero ? (Val != 0) : (Val == 0);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == (Expected ? 1ULL : 0ULL));
      }
    }
  }

  SECTION("Non-NZCV tbz <-> tbnz inversion") {
    for (const bool JumpIfBitSet : {true, false}) {
      const fextl::vector<uint8_t> Code {
        0xF7,
        0xC7,
        0x10,
        0x00,
        0x00,
        0x00, // test edi, 0x10 (bit 4)
        static_cast<uint8_t>(JumpIfBitSet ? 0x75 : 0x74),
        0x03, // jnz/jz +3 -> B2_hot
        0x31,
        0xC0, // B1_cold: xor eax, eax
        0xC3, // ret
        0xB8,
        0x01,
        0x00,
        0x00,
        0x00, // B2_hot: mov eax, 1
        0x48,
        0x85,
        0xD2, // test rdx, rdx
        0x75,
        0x01, // jnz +1 -> B3
        0xC3, // ret
        0x83,
        0xC0,
        0x0A, // B3: add eax, 10
        0xC3, // ret
      };
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
      const auto Lines = Env.CompileDisasm(Code);
      const auto ExpectedInv = JumpIfBitSet ? "tbz " : "tbnz ";
      const auto BranchIdx = FindFirstContaining(Lines, ExpectedInv);
      const auto MovHot = FindFirstContaining(Lines, "mov w4, #0x1");
      REQUIRE((BranchIdx && MovHot));
      CHECK(*BranchIdx < *MovHot);
      for (size_t i = 0; i < *MovHot; ++i) {
        CHECK_FALSE(Lines[i].starts_with("b "));
      }
#endif
      bool First = true;
      for (const uint64_t Val : {0x00ULL, 0x10ULL, 0xEFULL, 0xFFULL}) {
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = Val;
        Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
        Env.RunGuest(Code, /*Recompile=*/First);
        First = false;
        const bool BitSet = (Val & 0x10ULL) != 0;
        const bool Expected = JumpIfBitSet ? BitSet : !BitSet;
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == (Expected ? 1ULL : 0ULL));
      }
    }
  }
}

TEST_CASE("BlockLayout - Float flags (TrueFloatFlags/FalseFloatFlags) and LazyAFP stay exact across inverted CondJump") {
  SECTION("COMISS/UCOMISS float flags across all 4 RFCE conditions (ja/jae/jb/jbe) and NaN") {
    BlockLayoutEnv Env;
    struct FloatCase {
      uint8_t Opcode;
      bool (*TakesJump)(float A, float B);
    };
    const std::array<FloatCase, 4> Cases {{
      {0x77, [](float A, float B) { return A > B; }},     // ja  (FGT)
      {0x73, [](float A, float B) { return A >= B; }},    // jae (FGE)
      {0x72, [](float A, float B) { return !(A >= B); }}, // jb  (FLU: < or NaN)
      {0x76, [](float A, float B) { return !(A > B); }},  // jbe (FLEU: <= or NaN)
    }};

    const float NaN = std::numeric_limits<float>::quiet_NaN();
    const std::array<std::pair<float, float>, 4> Pairs {{
      {2.0f, 1.0f},
      {1.0f, 2.0f},
      {1.0f, 1.0f},
      {NaN, 1.0f},
    }};

    for (const bool HotReadsFlags : {false, true}) {
      for (const auto& C : Cases) {
        const auto Code = BuildFloatFlagsInvertedJump(C.Opcode, HotReadsFlags);
#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
        if (!HotReadsFlags && Env.Impl()->HostFeatures.SupportsFlagM2) {
          // Verify SetFloatFlagsAfterBranch + CondJump inversion emits zero unconditional `b `
          // before B2_hot (`mov w10, #0x1` / RSI is SRA r10). Without APFLG, ja/jae (inverted
          // taken = FLEU/FLU) sink `axflag` into the out-of-line cold stub while jb/jbe
          // (inverted taken = FGE/FGT) elide `axflag` completely. Under APFLG (PF live in
          // B1_cold), all four sink `cmn`/`cmp` materialization into the cold stub.
          const auto Lines = Env.CompileDisasm(Code);
          const auto FcmpIdx = FindFirstContaining(Lines, "fcmp s");
          const auto MovHotIdx = FindFirstContaining(Lines, "mov w10, #0x1");
          REQUIRE((FcmpIdx && MovHotIdx));
          CHECK(*FcmpIdx < *MovHotIdx);
          if (Env.Impl()->HostFeatures.SupportsAPFLG) {
            const auto FlagFixIdx = FindFirstContaining(Lines, (C.Opcode == 0x77 || C.Opcode == 0x73) ? "cmn w" : "cmp w");
            REQUIRE(FlagFixIdx);
            CHECK(*FlagFixIdx > *MovHotIdx);
          } else {
            const auto AxflagIdx = FindFirstContaining(Lines, "axflag");
            if (C.Opcode == 0x77 || C.Opcode == 0x73) {
              REQUIRE(AxflagIdx);
              CHECK(*AxflagIdx > *MovHotIdx);
            } else {
              CHECK_FALSE(AxflagIdx.has_value());
            }
          }
          for (size_t i = *FcmpIdx; i < *MovHotIdx; ++i) {
            CHECK_FALSE(Lines[i].starts_with("b "));
          }
        }
#endif
        bool First = true;
        for (const auto [A, B] : Pairs) {
          auto* Frame = Env.Thread->CurrentFrame;
          std::memset(&Frame->State.xmm, 0, sizeof(Frame->State.xmm));
          Env.SetXMMFloat(0, A);
          Env.SetXMMFloat(1, B);
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x55;
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0x55;
          Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0x55;
          Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x99;
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = 0;

          Env.RunGuest(Code, /*Recompile=*/First);
          First = false;

          const bool Unordered = std::isnan(A) || std::isnan(B);
          const uint8_t ExpZF = (Unordered || A == B) ? 1 : 0;
          const uint8_t ExpCF = (Unordered || A < B) ? 1 : 0;
          const uint8_t ExpPF = Unordered ? 1 : 0;
          const uint64_t ExpPath = C.TakesJump(A, B) ? 1ULL : 0ULL;

          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == ExpPath);
          if (HotReadsFlags || ExpPath == 0) {
            CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == ExpZF);
            CHECK((Frame->State.gregs[FEXCore::X86State::REG_RCX] & 0xFFU) == ExpCF);
            CHECK((Frame->State.gregs[FEXCore::X86State::REG_RDX] & 0xFFU) == ExpPF);
          }
        }
      }
    }
  }

  SECTION("LazyAFP hoists AFPActive check out of an FP loop entered via an inverted CondJump") {
    BlockLayoutEnv Env(/*EnableLazyAFP=*/true);
    // B0: test rcx, rcx; jnz B2_loop
    // B1 (interleaved early exit, no FP): ret
    // B2_loop: addss xmm0, xmm1; dec rcx; jnz B2_loop
    // B3: ret
    const fextl::vector<uint8_t> LoopCode {
      0x48, 0x85, 0xC9,       // test rcx, rcx
      0x75, 0x01,             // jnz +1 -> B2_loop (0x06)
      0xC3,                   // B1_early: ret
      0xF3, 0x0F, 0x58, 0xC1, // B2_loop: addss xmm0, xmm1
      0x48, 0xFF, 0xC9,       // dec rcx
      0x75, 0xF7,             // jnz -9 -> B2_loop (0x06)
      0xC3,                   // B3_exit: ret
    };

#if defined(VIXL_DISASSEMBLER) && VIXL_DISASSEMBLER
    const auto Lines = Env.CompileDisasm(LoopCode);
    const auto GuardTok = fextl::fmt::format("ldrb w0, [x28, #{}]", offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
    CHECK(CountContaining(Lines, GuardTok) == 1);

    std::optional<size_t> EntryBranch;
    for (size_t i = 0; i < Lines.size(); ++i) {
      if (Lines[i].find("b.eq #+") != fextl::string::npos || Lines[i].find("cbz x5, #+") != fextl::string::npos) {
        EntryBranch = i;
        break;
      }
    }
    const auto GuardIdx = FindFirstContaining(Lines, GuardTok);
    const auto FaddIdx = FindFirstContaining(Lines, "fadd s16,");
    const auto MsrIdx = FindFirstContaining(Lines, "msr fpcr, x0");
    REQUIRE((EntryBranch && GuardIdx && FaddIdx && MsrIdx));
    // Guard runs ONLY on the inverted fallthrough path into the loop (after inverted branch, before fadd).
    CHECK(*EntryBranch < *GuardIdx);
    CHECK(*GuardIdx < *FaddIdx);

    // Loop backedge target must match the cold stub's resume target (after the hoisted guard).
    std::optional<size_t> LatchIdx;
    for (size_t i = *FaddIdx + 1; i < Lines.size(); ++i) {
      if (Lines[i].find("b.ne #-") != fextl::string::npos || Lines[i].find("cbnz x5, #-") != fextl::string::npos) {
        LatchIdx = i;
        break;
      }
    }
    REQUIRE((LatchIdx && *MsrIdx + 1 < Lines.size()));
    const auto ExtractTarget = [&](size_t Idx) {
      const auto Pos = Lines[Idx].find("(addr ");
      REQUIRE(Pos != fextl::string::npos);
      return std::string(Lines[Idx].substr(Pos).c_str());
    };
    CHECK(ExtractTarget(*LatchIdx) == ExtractTarget(*MsrIdx + 1));
#endif

    // Execute rcx == 0: early exit must NOT set AFPActive.
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
      Env.SetXMMFloat(0, 0.0f);
      Env.SetXMMFloat(1, 3.0f);
      Env.RunGuest(LoopCode, /*Recompile=*/true);
      CHECK(Frame->AFPActive == 0);
    }

    // Execute rcx == 4: enters loop, enables AFP, computes 0 + 4 * 3.0 = 12.0.
    {
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->AFPActive = 0;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 4;
      Env.SetXMMFloat(0, 0.0f);
      Env.SetXMMFloat(1, 3.0f);
      Env.RunGuest(LoopCode, /*Recompile=*/false);
      CHECK(Env.GetXMMFloat(0) == 12.0f);
    }
  }
}

TEST_CASE("BlockLayout - DebugData GuestOpcodes remain monotonic and RestoreRIPFromHostPC is exact on reordered blocks") {
  BlockLayoutEnv Env;
  // Guest offsets:
  //   0x00: test rdi, rdi; jnz 0x08        [B0]
  //   0x05: mov eax, [rcx]; ret            [B1_cold_exit -> sunk AFTER B2_hot/B3_tail]
  //   0x08: mov eax, [rsi]; test rdx, rdx; jnz 0x10; ret  [B2_hot -> moved BEFORE B1_cold_exit]
  //   0x10: add eax, eax; ret              [B3_tail]
  const fextl::vector<uint8_t> Code {
    0x48, 0x85, 0xFF, // 0x00: test rdi, rdi
    0x75, 0x03,       // 0x03: jnz +3 -> 0x08
    0x8B, 0x01,       // 0x05: mov eax, [rcx]
    0xC3,             // 0x07: ret
    0x8B, 0x06,       // 0x08: mov eax, [rsi]
    0x48, 0x85, 0xD2, // 0x0A: test rdx, rdx
    0x75, 0x01,       // 0x0D: jnz +1 -> 0x10
    0xC3,             // 0x0F: ret
    0x01, 0xC0,       // 0x10: add eax, eax
    0xC3,             // 0x12: ret
  };

  Env.InvalidateCode();
  std::memset(Env.Mem, 0xCC, BlockLayoutEnv::PageSize);
  std::memcpy(Env.Mem, Code.data(), Code.size());
  Env.Capture.Compile(*Env.CTX, Env.Thread, Env.CodeRIP());

  const uint64_t GuestEntry = Env.CodeRIP();
  const uintptr_t HostEntry = Env.Thread->LookupCache->FindBlock(Env.Thread, GuestEntry);
  REQUIRE(HostEntry != 0);

  // Verify the JITCodeHeader's compressed GuestOpcode map decodes with strictly non-decreasing
  // HostEntryOffsets and maps both the hoisted hot load (0x08) and sunk cold block (0x05) accurately.
  const auto& DebugData = Env.Thread->CPUBackend->GetDebugData();
  REQUIRE(!DebugData.GuestOpcodes.empty());
  for (size_t i = 1; i < DebugData.GuestOpcodes.size(); ++i) {
    CHECK(DebugData.GuestOpcodes[i].HostEntryOffset >= DebugData.GuestOpcodes[i - 1].HostEntryOffset);
  }

  // Locate guest offsets 0x08 (hoisted B2_hot load) and 0x05 (sunk B1_cold_exit load) in GuestOpcodes.
  std::optional<int64_t> HotHostOff;
  std::optional<int64_t> ColdHostOff;
  for (const auto& Entry : DebugData.GuestOpcodes) {
    if (Entry.GuestEntryOffset == 0x08 && !HotHostOff.has_value()) {
      HotHostOff = Entry.HostEntryOffset;
    }
    if (Entry.GuestEntryOffset == 0x05 && !ColdHostOff.has_value()) {
      ColdHostOff = Entry.HostEntryOffset;
    }
  }
  REQUIRE(HotHostOff.has_value());
  REQUIRE(ColdHostOff.has_value());
  // Reordering actually happened: higher guest RIP (0x08) sits at a LOWER host offset than 0x05.
  CHECK(*HotHostOff < *ColdHostOff);

  // CodeBegin is HostEntry; BlockBegin is HostEntry - sizeof(JITCodeHeader).
  // Use BlockStartBitmap/RestoreRIPFromHostPC directly on the exact host instruction addresses.
  const uintptr_t BlockBegin = HostEntry - sizeof(FEXCore::CPU::CPUBackend::JITCodeHeader);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BlockBegin + static_cast<uintptr_t>(*HotHostOff)) == GuestEntry + 0x08);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, BlockBegin + static_cast<uintptr_t>(*ColdHostOff)) == GuestEntry + 0x05);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, HostEntry) == GuestEntry);
}
