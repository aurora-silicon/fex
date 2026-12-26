// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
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

#ifdef VIXL_SIMULATOR
#include <CodeEmitter/Emitter.h>
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#endif

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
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

void* AllocLow32(size_t Size) {
  for (uint64_t Hint = 0x2000'0000ULL; Hint < 0x7000'0000ULL; Hint += 0x0100'0000ULL) {
    void* Ptr = ::mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0xFFFF'0000ULL) {
      return Ptr;
    }
    ::munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct JITTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* CodeBuf {};
  DisasmCapture Capture;
  bool Is64Bit {true};
  static constexpr size_t CodeBufSize = 4096;

  explicit JITTestEnv(bool EnableL2Cache = false, bool EnableFlagM = true, bool EnableAPFLG = false, bool EnableAtomics = true,
                      bool EnableVixlExec = false, bool Is64BitMode = true)
    : Is64Bit(Is64BitMode) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                         fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableVixlExec ? "0" : "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    if (EnableL2Cache) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, "0");
    }

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsFlagM = EnableFlagM;
    HostFeatures.SupportsAPFLG = EnableAPFLG;
    HostFeatures.SupportsAtomics = EnableAtomics;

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
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    CodeBuf = Is64Bit ? FEXCore::Allocator::mmap(nullptr, CodeBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) :
                        AllocLow32(CodeBufSize);
    REQUIRE(CodeBuf != MAP_FAILED);
  }

  ~JITTestEnv() {
    if (CodeBuf && CodeBuf != MAP_FAILED) {
      if (Is64Bit) {
        FEXCore::Allocator::munmap(CodeBuf, CodeBufSize);
      } else {
        ::munmap(CodeBuf, CodeBufSize);
      }
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  fextl::vector<fextl::string> CompileBytes(std::initializer_list<uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    {
      auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
      CTX->InvalidateCodeBuffersCodeRange(reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
      CTX->InvalidateThreadCachedCodeRange(Thread, reinterpret_cast<uint64_t>(CodeBuf), CodeBufSize);
    }
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    Capture.Compile(*CTX, Thread, reinterpret_cast<uint64_t>(CodeBuf));
    return Capture.Lines;
  }

  FEXCore::CPU::MultiblockSuspendAnalysis AnalyzeBytes(std::initializer_list<uint8_t> Bytes, bool SingleInst = false,
                                                       bool CheckTF = false, bool BlockDebugging = false) {
    REQUIRE(Bytes.size() <= CodeBufSize);
    std::memset(CodeBuf, 0xCC, CodeBufSize);
    std::memcpy(CodeBuf, Bytes.begin(), Bytes.size());
    const uint64_t Entry = reinterpret_cast<uint64_t>(CodeBuf);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, Entry, SingleInst ? 1 : 0);
    auto IRRes = Impl()->GenerateIR(Thread, Entry, /*ExtendedDebugInfo=*/false, SingleInst ? 1 : 0);
    REQUIRE(IRRes.IRView.has_value());
    fextl::vector<uint32_t> BlockOrder;
    FEXCore::CPU::MultiblockSuspendAnalysis Out;
    FEXCore::CPU::AnalyzeMultiblockSuspend(
      &*IRRes.IRView, Entry, SingleInst, CheckTF, BlockDebugging, [](uint64_t) { return false; }, BlockOrder, Out);
    Thread->OpDispatcher->DelayedDisownBuffer();
    return Out;
  }
};

size_t CountNonZero(const fextl::vector<uint8_t>& Vec) {
  size_t Count = 0;
  for (uint8_t V : Vec) {
    if (V != 0) {
      ++Count;
    }
  }
  return Count;
}
} // namespace

TEST_CASE("ColdBranchStubs - RET falls straight through into ret and cold miss stub balances HW RAS") {
  RequireDisassembly();
  JITTestEnv Env;
  // mov eax, edi; ret
  const auto Lines = Env.CompileBytes({0x89, 0xF8, 0xC3});

  const auto PopIdx = FindFirstContaining(Lines, "ldp x0, x1, [x25], #16");
  REQUIRE(PopIdx.has_value());
  REQUIRE(*PopIdx + 3 < Lines.size());

  // Hot path: 4 adjacent instructions (ldp, sub, cbnz -> cold stub, ret x1).
  CHECK(Lines[*PopIdx + 1].find("sub x0, x0,") != fextl::string::npos);
  CHECK(Lines[*PopIdx + 2].find("cbnz x0, #+") != fextl::string::npos);
  CHECK(Lines[*PopIdx + 3] == "ret x1");

  // Cold miss stub preserves popped host addr in x3 (TMP4): zero sentinel -> br x1,
  // non-zero (real bl/blr push) -> ret x1 to keep HW RAS balanced.
  const auto SaveIdx = FindFirstContaining(Lines, "mov x3, x1", *PopIdx + 4);
  REQUIRE(SaveIdx.has_value());
  const auto GuardIdx = FindFirstContaining(Lines, "cbz x3, #+", *SaveIdx + 1);
  REQUIRE(GuardIdx.has_value());
  REQUIRE(*GuardIdx + 2 < Lines.size());
  CHECK(Lines[*GuardIdx + 1] == "ret x1");
  CHECK(Lines[*GuardIdx + 2] == "br x1");
}

TEST_CASE("ColdBranchStubs - Indirect JMP and CALL invert L1 hit to fall-through cbnz") {
  RequireDisassembly();
  JITTestEnv Env;

  SECTION("Indirect JMP falls through into br x1 with out-of-line Way-1 + Dispatcher stub") {
    // jmp rax
    const auto Lines = Env.CompileBytes({0xFF, 0xE0});

    const auto L1Idx = FindFirstContaining(Lines, "ldp x1, x2, [x0]");
    REQUIRE(L1Idx.has_value());
    REQUIRE(*L1Idx + 3 < Lines.size());
    CHECK(Lines[*L1Idx + 1].find("sub x2, x2,") != fextl::string::npos);
    CHECK(Lines[*L1Idx + 2].find("cbnz x2, #+") != fextl::string::npos);
    CHECK(Lines[*L1Idx + 3] == "br x1");

    // Out-of-line cold stub after hot `br x1` probes Way 1 at [x0, #16], dispatches on hit,
    // and otherwise loads DispatcherLoopTop and ends in `br x1`.
    const auto Way1Idx = FindFirstContaining(Lines, "ldp x1, x2, [x0, #16]", *L1Idx + 4);
    REQUIRE(Way1Idx.has_value());
    REQUIRE(*Way1Idx + 6 < Lines.size());
    CHECK(Lines[*Way1Idx + 1].find("sub x2, x2,") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 2].find("cbnz x2, #+") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 3] == "br x1");
    CHECK(Lines[*Way1Idx + 4].find("ldr x1, [x28") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 5].find("str ") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 6] == "br x1");
  }

  SECTION("Indirect CALL with known return block falls through into adr+stp+blr x1") {
    // call rax; mov eax, 1; ud2 (avoid 0x90 nop after call, which Frontend treats as noreturn padding)
    const auto Lines = Env.CompileBytes({0xFF, 0xD0, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x0B});

    const auto L1Idx = FindFirstContaining(Lines, "ldp x1, x2, [x0]");
    REQUIRE(L1Idx.has_value());
    REQUIRE(*L1Idx + 5 < Lines.size());
    CHECK(Lines[*L1Idx + 1].find("sub x2, x2,") != fextl::string::npos);
    CHECK(Lines[*L1Idx + 2].find("cbnz x2, #+") != fextl::string::npos);
    CHECK(Lines[*L1Idx + 3].find("adr x0, #+0xc") != fextl::string::npos);
    CHECK(Lines[*L1Idx + 4].find("stp ") != fextl::string::npos);
    CHECK(Lines[*L1Idx + 5] == "blr x1");

    // Out-of-line cold stub after hot `blr x1` probes Way 1 at [x0, #16] and branches back
    // to `adr x0, #+0xc` on either Way-1 hit (cbz) or DispatcherLoopTop fallback (b).
    const auto Way1Idx = FindFirstContaining(Lines, "ldp x1, x2, [x0, #16]", *L1Idx + 6);
    REQUIRE(Way1Idx.has_value());
    REQUIRE(*Way1Idx + 5 < Lines.size());
    CHECK(Lines[*Way1Idx + 1].find("sub x2, x2,") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 2].find("cbz x2, #-") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 3].find("ldr x1, [x28") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 4].find("str ") != fextl::string::npos);
    CHECK(Lines[*Way1Idx + 5].find("b #-") != fextl::string::npos);
  }
}

TEST_CASE("ColdBranchStubs - Truncated CALL (invalid CallReturnBlock) uses b/br instead of bl/blr") {
  RequireDisassembly();
  JITTestEnv Env;

  SECTION("Direct CALL followed by INT3 padding emits b (not bl)") {
    // call +0x1000; int3 (0xCC stops multiblock decoding past CALL -> CallReturnBlock invalid)
    const auto Lines = Env.CompileBytes({0xE8, 0xFB, 0x0F, 0x00, 0x00, 0xCC});

    const auto PushZeroIdx = FindFirstContaining(Lines, "stp xzr, xzr, [x25, #-16]!");
    REQUIRE(PushZeroIdx.has_value());
    REQUIRE(*PushZeroIdx + 1 < Lines.size());
    CHECK(Lines[*PushZeroIdx + 1].find("b #+") == 0);
    CHECK(Lines[*PushZeroIdx + 1].find("bl ") == fextl::string::npos);
  }

  SECTION("Indirect CALL followed by INT3 padding emits br (not blr)") {
    // call rax; int3
    const auto Lines = Env.CompileBytes({0xFF, 0xD0, 0xCC});

    const auto PushZeroIdx = FindFirstContaining(Lines, "stp xzr, xzr, [x25, #-16]!");
    REQUIRE(PushZeroIdx.has_value());
    REQUIRE(*PushZeroIdx + 1 < Lines.size());
    CHECK(Lines[*PushZeroIdx + 1] == "br x1");
    CHECK(CountContaining(Lines, "blr ") == 0);
  }
}

TEST_CASE("ColdBranchStubs - Leaf-RET DAG, post-CALL return, and call-loop suspend analysis") {
  JITTestEnv Env;

  SECTION("Single-block leaf-RET function qualifies as pure leaf-RET DAG") {
    // mov eax, edi; add eax, 1; ret
    const auto Res = Env.AnalyzeBytes({0x89, 0xF8, 0x83, 0xC0, 0x01, 0xC3});
    CHECK(Res.IsPureLeafRetDAG);
    CHECK(CountNonZero(Res.IsBackEdgeTarget) == 0);
    CHECK(CountNonZero(Res.IsCallReturnBlock) == 0);
    CHECK(CountNonZero(Res.IsCallLoopBackEdgeTarget) == 0);
  }

  SECTION("Forward-only diamond DAG ending in RET qualifies as pure leaf-RET DAG") {
    // test edi, edi; jz +6 (L1); mov eax, 1; ret; L1: mov eax, 2; ret
    const auto Res = Env.AnalyzeBytes({
      0x85, 0xFF,                   // test edi, edi
      0x74, 0x06,                   // jz +6
      0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
      0xC3,                         // ret
      0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax, 2
      0xC3,                         // ret
    });
    CHECK(Res.IsPureLeafRetDAG);
    CHECK(CountNonZero(Res.IsBackEdgeTarget) == 0);
  }

  SECTION("SingleInst, CheckTF, and BlockDebugging disable leaf-RET DAG skip") {
    const auto SingleRes = Env.AnalyzeBytes({0xC3}, /*SingleInst=*/true);
    CHECK_FALSE(SingleRes.IsPureLeafRetDAG);

    const auto TFRes = Env.AnalyzeBytes({0x89, 0xF8, 0xC3}, /*SingleInst=*/false, /*CheckTF=*/true);
    CHECK_FALSE(TFRes.IsPureLeafRetDAG);

    const auto DebugRes = Env.AnalyzeBytes({0x89, 0xF8, 0xC3}, /*SingleInst=*/false, /*CheckTF=*/false, /*BlockDebugging=*/true);
    CHECK_FALSE(DebugRes.IsPureLeafRetDAG);
  }

  SECTION("Loop with back-edge is rejected from leaf-RET DAG") {
    // L0: dec edi; jnz L0; ret
    const auto Res = Env.AnalyzeBytes({
      0xFF, 0xCF, // dec edi
      0x75, 0xFC, // jnz -4
      0xC3,       // ret
    });
    CHECK_FALSE(Res.IsPureLeafRetDAG);
    CHECK(CountNonZero(Res.IsBackEdgeTarget) == 1);
    CHECK(CountNonZero(Res.IsCallLoopBackEdgeTarget) == 0);
  }

  SECTION("External JMP exit is rejected from leaf-RET DAG") {
    // jmp +0x10000
    const auto Res = Env.AnalyzeBytes({0xE9, 0xFB, 0xFF, 0x00, 0x00});
    CHECK_FALSE(Res.IsPureLeafRetDAG);
  }

  SECTION("Non-looping CALL marks post-CALL return block with zero call-loop back-edges") {
    // call +0x1000; mov eax, 1; ret
    const auto Res = Env.AnalyzeBytes({
      0xE8, 0xFB, 0x0F, 0x00, 0x00, // call +0x1000
      0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
      0xC3,                         // ret
    });
    CHECK_FALSE(Res.IsPureLeafRetDAG);
    CHECK(CountNonZero(Res.IsCallReturnBlock) == 1);
    CHECK(CountNonZero(Res.IsCallLoopBackEdgeTarget) == 0);
  }

  SECTION("Spin loop containing CALL marks loop header in IsCallLoopBackEdgeTarget") {
    // L0: call +0x1000; test eax, eax; jz L0; ret
    const auto Res = Env.AnalyzeBytes({
      0xE8, 0xFB, 0x0F, 0x00, 0x00, // call +0x1000 (5 bytes)
      0x85, 0xC0,                   // test eax, eax (2 bytes)
      0x74, 0xF7,                   // jz -9 -> L0 (2 bytes)
      0xC3,                         // ret
    });
    CHECK_FALSE(Res.IsPureLeafRetDAG);
    CHECK(CountNonZero(Res.IsCallReturnBlock) == 1);
    CHECK(CountNonZero(Res.IsCallLoopBackEdgeTarget) == 1);
  }

  SECTION("Compute loop beside an out-of-loop CALL does NOT mark compute loop in IsCallLoopBackEdgeTarget") {
    // L0: dec ecx; jnz L0; call +0x1000; mov eax, 1; ret
    const auto Res = Env.AnalyzeBytes({
      0xFF, 0xC9,                   // dec ecx
      0x75, 0xFC,                   // jnz -4 -> L0
      0xE8, 0xFB, 0x0F, 0x00, 0x00, // call +0x1000
      0xB8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
      0xC3,                         // ret
    });
    CHECK_FALSE(Res.IsPureLeafRetDAG);
    CHECK(CountNonZero(Res.IsBackEdgeTarget) == 1);
    CHECK(CountNonZero(Res.IsCallReturnBlock) == 1);
    CHECK(CountNonZero(Res.IsCallLoopBackEdgeTarget) == 0);
  }
}

TEST_CASE("CMPXCHG16B and CMPXCHG8B - dead flags, Z-only CmpPairZ, and contrasting live-flag preservation") {
  RequireDisassembly();

  SECTION("Dead-flag LOCK CMPXCHG16B eliminates CmpPairZ and both csels") {
    for (const bool APFLG : {false, true}) {
      JITTestEnv Env(false, /*EnableFlagM=*/true, /*EnableAPFLG=*/APFLG);
      // lock cmpxchg16b [rdi]; xor r8d, r8d; ret
      // (MSVC std::atomic<__m128i>::load() idiom: flags dead after cmpxchg16b)
      const auto Lines = Env.CompileBytes({
        0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
        0x45, 0x31, 0xC0,             // xor r8d, r8d (clobbers all flags)
        0xC3,                         // ret
      });
      CHECK(CountContaining(Lines, "caspal ") == 1);
      CHECK(CountContaining(Lines, "mrs ") == 0);
      CHECK(CountContaining(Lines, "msr nzcv") == 0);
      CHECK(CountContaining(Lines, "rmif ") == 0);
      CHECK(CountContaining(Lines, "ccmp ") == 0);
      CHECK(CountContaining(Lines, "csel ") == 0);
    }
  }

  SECTION("Live-ZF-only LOCK CMPXCHG16B drops mrs/rmif/msr NZCV and both csels under FlagM and APFLG") {
    for (const bool APFLG : {false, true}) {
      JITTestEnv Env(false, /*EnableFlagM=*/true, /*EnableAPFLG=*/APFLG);
      // lock cmpxchg16b [rdi]; sete cl; xor r8d, r8d; ret
      const auto Lines = Env.CompileBytes({
        0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
        0x0F, 0x94, 0xC1,             // sete cl (reads ZF only)
        0x45, 0x31, 0xC0,             // xor r8d, r8d (kills all other flags)
        0xC3,                         // ret
      });
      CHECK(CountContaining(Lines, "caspal ") == 1);
      CHECK(CountContaining(Lines, "ccmp ") == 1);
      CHECK(CountContaining(Lines, "mrs ") == 0);
      CHECK(CountContaining(Lines, "msr nzcv") == 0);
      CHECK(CountContaining(Lines, "rmif ") == 0);
      CHECK(CountContaining(Lines, "csel ") == 0);
    }
  }

  SECTION("Contrasting workload: live CF or APFLG PF after LOCK CMPXCHG16B preserves NZCV") {
    // Live CF (setc dl) must preserve NZCV under both FlagM and APFLG.
    for (const bool APFLG : {false, true}) {
      JITTestEnv Env(false, /*EnableFlagM=*/true, /*EnableAPFLG=*/APFLG);
      // lock cmpxchg16b [rdi]; setz cl; setc dl; xor r8d, r8d; ret
      const auto Lines = Env.CompileBytes({
        0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
        0x0F, 0x94, 0xC1,             // sete cl
        0x0F, 0x92, 0xC2,             // setc dl (reads CF!)
        0x45, 0x31, 0xC0,             // xor r8d, r8d
        0xC3,                         // ret
      });
      CHECK(CountContaining(Lines, "caspal ") == 1);
      CHECK(CountContaining(Lines, "mrs ") >= 1);
      if (APFLG) {
        CHECK(CountContaining(Lines, "msr nzcv") >= 1);
      } else {
        CHECK(CountContaining(Lines, "rmif ") >= 1);
      }
      CHECK(CountContaining(Lines, "csel ") == 0);
    }

    // Live PF (setp dl): under APFLG, PF lives in NZCV[26], so mrs+msr MUST remain;
    // without APFLG, PF lives in a separate GPR so mrs+rmif can be skipped.
    for (const bool APFLG : {false, true}) {
      JITTestEnv Env(false, /*EnableFlagM=*/true, /*EnableAPFLG=*/APFLG);
      // lock cmpxchg16b [rdi]; setz cl; setp dl; xor r8d, r8d; ret
      const auto Lines = Env.CompileBytes({
        0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
        0x0F, 0x94, 0xC1,             // sete cl
        0x0F, 0x9A, 0xC2,             // setp dl (reads PF!)
        0x45, 0x31, 0xC0,             // xor r8d, r8d
        0xC3,                         // ret
      });
      CHECK(CountContaining(Lines, "caspal ") == 1);
      CHECK(CountContaining(Lines, "ccmp ") == 1);
      if (APFLG) {
        CHECK(CountContaining(Lines, "mrs ") >= 1);
        CHECK(CountContaining(Lines, "msr nzcv") >= 1);
      } else {
        CHECK(CountContaining(Lines, "mrs ") == 0);
        CHECK(CountContaining(Lines, "rmif ") == 0);
      }
    }
  }

  SECTION("Contrasting workload: 64-bit guest CMPXCHG8B retains both csels while dropping mrs/rmif when other flags die") {
    JITTestEnv Env(false, /*EnableFlagM=*/true, /*EnableAPFLG=*/false);
    // cmpxchg8b [rdi]; xor r8d, r8d; ret
    const auto Lines = Env.CompileBytes({
      0x0F, 0xC7, 0x0F, // cmpxchg8b [rdi]
      0x45, 0x31, 0xC0, // xor r8d, r8d
      0xC3,             // ret
    });
    CHECK(CountContaining(Lines, "caspal ") == 1);
    CHECK(CountContaining(Lines, "ccmp ") == 1);
    CHECK(CountContaining(Lines, "csel ") == 2);
    CHECK(CountContaining(Lines, "mrs ") == 0);
    CHECK(CountContaining(Lines, "rmif ") == 0);
  }

  SECTION("32-bit guest CMPXCHG8B drops csels and tightens CmpPairZ under FlagM and APFLG") {
    for (const bool APFLG : {false, true}) {
      JITTestEnv Env(false, /*EnableFlagM=*/true, /*EnableAPFLG=*/APFLG, /*EnableAtomics=*/true, /*EnableVixlExec=*/false,
                     /*Is64BitMode=*/false);
      // Dead flags: lock cmpxchg8b [edi]; xor esi, esi; ret
      const auto DeadLines = Env.CompileBytes({
        0xF0, 0x0F, 0xC7, 0x0F, // lock cmpxchg8b [edi]
        0x31, 0xF6,             // xor esi, esi
        0xC3,                   // ret
      });
      CHECK(CountContaining(DeadLines, "caspal ") == 1);
      CHECK(CountContaining(DeadLines, "mrs ") == 0);
      CHECK(CountContaining(DeadLines, "msr nzcv") == 0);
      CHECK(CountContaining(DeadLines, "rmif ") == 0);
      CHECK(CountContaining(DeadLines, "ccmp ") == 0);
      CHECK(CountContaining(DeadLines, "csel ") == 0);

      // Live ZF only: lock cmpxchg8b [edi]; sete bl; xor esi, esi; ret
      const auto ZOnlyLines = Env.CompileBytes({
        0xF0, 0x0F, 0xC7, 0x0F, // lock cmpxchg8b [edi]
        0x0F, 0x94, 0xC3,       // sete bl
        0x31, 0xF6,             // xor esi, esi
        0xC3,                   // ret
      });
      CHECK(CountContaining(ZOnlyLines, "caspal ") == 1);
      CHECK(CountContaining(ZOnlyLines, "ccmp ") == 1);
      CHECK(CountContaining(ZOnlyLines, "mrs ") == 0);
      CHECK(CountContaining(ZOnlyLines, "msr nzcv") == 0);
      CHECK(CountContaining(ZOnlyLines, "rmif ") == 0);
      CHECK(CountContaining(ZOnlyLines, "csel ") == 0);
    }
  }
}

TEST_CASE("ColdBranchStubs - RestoreRIPFromHostPC returns Frame->State.rip for Dispatcher addresses") {
  JITTestEnv Env;
  // Compile a block; BlockStartBitmap automatically maps HostPC -> JITCodeHeader without
  // needing any runtime InlineJITBlockHeader store.
  Env.CompileBytes({0x89, 0xF8, 0xC3});

  const uint64_t GuestEntry = reinterpret_cast<uint64_t>(Env.CodeBuf);
  const uintptr_t HostEntry = Env.Thread->LookupCache->FindBlock(Env.Thread, GuestEntry);
  REQUIRE(HostEntry != 0);

  auto* Frame = Env.Thread->CurrentFrame;
  constexpr uint64_t ExpectedRetTarget = 0x00007FF712345678ULL;
  Frame->State.rip = ExpectedRetTarget;

  // Inside the JIT block itself (even at instruction #0), RestoreRIPFromHostPC reconstructs GuestEntry.
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, HostEntry) == GuestEntry);

  // Inside the Dispatcher (outside the JIT block), RestoreRIPFromHostPC must return Frame->State.rip.
  const auto Config = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
  REQUIRE(Config.DispatcherBegin < Config.DispatcherEnd);
  CHECK(Env.CTX->RestoreRIPFromHostPC(Env.Thread, Config.DispatcherBegin) == ExpectedRetTarget);
}

#ifdef VIXL_SIMULATOR
TEST_CASE("ColdBranchStubs - Dispatcher lockless L2->L1 fill uses empty-way-first then 1-bit rotating victim") {
  JITTestEnv Env(true);
  auto* Frame = Env.Thread->CurrentFrame;
  auto* Cache = Env.Thread->LookupCache.get();
  REQUIRE(Frame->Pointers.DispatcherLoopTop != 0);
  REQUIRE(Frame->Pointers.L2Pointer != 0);

  // Build 4 sentinel host blocks that record their index in x20 and terminate VIXL simulation via br x21.
  constexpr size_t SentinelBufSize = 4096;
  auto* SentinelBuf = static_cast<uint8_t*>(mmap(nullptr, SentinelBufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  REQUIRE(SentinelBuf != MAP_FAILED);

  std::array<uintptr_t, 4> Sentinels {};
  {
    ARMEmitter::Emitter Emit(SentinelBuf, SentinelBufSize);
    for (size_t i = 0; i < Sentinels.size(); ++i) {
      while ((Emit.GetCursorAddress<uintptr_t>() & 0xFU) != 0) {
        Emit.nop();
      }
      Sentinels[i] = Emit.GetCursorAddress<uintptr_t>();
      Emit.movz(ARMEmitter::XReg::x20, static_cast<uint32_t>(i + 1));
      Emit.br(ARMEmitter::XReg::x21);
    }
  }

  // Pick 4 guest RIPs that all hash to the same 2-way L1 set regardless of L1 size.
  const uint64_t SetMask = Frame->State.L1Mask >> FEXCore::ilog2(sizeof(FEXCore::LookupCache::L1Set));
  const uint64_t SetCount = SetMask + 1;
  const uint64_t CollisionStride = SetCount << FEXCore::LookupCache::L1_HASH_SHIFT;
  constexpr uint64_t BaseGuest = 0x0010'0000ULL;
  std::array<uint64_t, 4> Guests {};
  for (size_t i = 0; i < Guests.size(); ++i) {
    Guests[i] = BaseGuest + i * CollisionStride;
    REQUIRE((FEXCore::LookupCache::HashL1Index(Guests[i]) & SetMask) == (FEXCore::LookupCache::HashL1Index(Guests[0]) & SetMask));
  }

  // Populate L3 + L2 for all 4 guest addresses (AddBlockMapping fills L3+L1; FindBlock fills L2 from L3).
  {
    auto WLk = Cache->AcquireWriteLock();
    for (size_t i = 0; i < Guests.size(); ++i) {
      const std::array<uint64_t, 1> CodePages {Guests[i] & ~0xFFFULL};
      Cache->Shared->AddBlockMapping(Guests[i], CodePages, reinterpret_cast<void*>(Sentinels[i]), WLk);
    }
  }
  for (size_t i = 0; i < Guests.size(); ++i) {
    REQUIRE(Cache->FindBlock(Env.Thread, Guests[i]) == Sentinels[i]);
  }

  auto* Set = &reinterpret_cast<FEXCore::LookupCache::L1Set*>(Frame->State.L1Pointer)[FEXCore::LookupCache::HashL1Index(Guests[0]) & SetMask];
  std::memset(Set, 0, sizeof(*Set));
  Frame->L1VictimOffset = 0;
  Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0;

  constexpr uint32_t TestNZCV = 0xB000'0000U; // N=1, Z=0, C=1, V=1

  auto RunLoopTop = [&](uint64_t GuestRIP) -> uint64_t {
    Frame->State.rip = GuestRIP;
    vixl::aarch64::Decoder Decoder;
    vixl::aarch64::Simulator Sim(&Decoder);
    Sim.WriteXRegister(20, 0);
    Sim.WriteXRegister(21, reinterpret_cast<uint64_t>(vixl::aarch64::Simulator::kEndOfSimAddress));
    Sim.WriteXRegister(28, reinterpret_cast<uint64_t>(Frame));
    Sim.ReadNzcv().SetRawValue(TestNZCV);
    Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(Frame->Pointers.DispatcherLoopTop));
    CHECK(Sim.ReadNzcv().GetRawValue() == TestNZCV);
    return static_cast<uint64_t>(Sim.ReadXRegister(20));
  };

  // 1. Both ways empty -> fills Way 0, leaves Way 1 empty and L1VictimOffset untouched.
  CHECK(RunLoopTop(Guests[0]) == 1);
  CHECK(Set->Ways[0].GuestCode == Guests[0]);
  CHECK(Set->Ways[0].HostCode == Sentinels[0]);
  CHECK(Set->Ways[1].GuestCode == 0);
  CHECK(Frame->L1VictimOffset == 0);

  // 2. Way 0 already holds Guests[0] -> updates Way 0 in-place without duplicating into Way 1.
  CHECK(RunLoopTop(Guests[0]) == 1);
  CHECK(Set->Ways[0].GuestCode == Guests[0]);
  CHECK(Set->Ways[0].HostCode == Sentinels[0]);
  CHECK(Set->Ways[1].GuestCode == 0);
  CHECK(Frame->L1VictimOffset == 0);

  // 3. Way 0 occupied, Way 1 empty -> fills Way 1 directly, preserving Way 0.
  CHECK(RunLoopTop(Guests[1]) == 2);
  CHECK(Set->Ways[0].GuestCode == Guests[0]);
  CHECK(Set->Ways[0].HostCode == Sentinels[0]);
  CHECK(Set->Ways[1].GuestCode == Guests[1]);
  CHECK(Set->Ways[1].HostCode == Sentinels[1]);
  CHECK(Frame->L1VictimOffset == 0);

  // 4. Way 1 already holds Guests[1] -> updates Way 1 in-place without evicting Way 0.
  CHECK(RunLoopTop(Guests[1]) == 2);
  CHECK(Set->Ways[0].GuestCode == Guests[0]);
  CHECK(Set->Ways[1].GuestCode == Guests[1]);
  CHECK(Frame->L1VictimOffset == 0);

  // 5. Both ways full -> toggles L1VictimOffset 0 -> 16 and overwrites Way 1 without copying Way 0 -> Way 1.
  CHECK(RunLoopTop(Guests[2]) == 3);
  CHECK(Frame->L1VictimOffset == sizeof(FEXCore::LookupCache::LookupCacheEntry));
  CHECK(Set->Ways[0].GuestCode == Guests[0]);
  CHECK(Set->Ways[0].HostCode == Sentinels[0]);
  CHECK(Set->Ways[1].GuestCode == Guests[2]);
  CHECK(Set->Ways[1].HostCode == Sentinels[2]);

  // 6. Both ways full again -> toggles L1VictimOffset 16 -> 0 and overwrites Way 0, preserving Way 1.
  CHECK(RunLoopTop(Guests[3]) == 4);
  CHECK(Frame->L1VictimOffset == 0);
  CHECK(Set->Ways[0].GuestCode == Guests[3]);
  CHECK(Set->Ways[0].HostCode == Sentinels[3]);
  CHECK(Set->Ways[1].GuestCode == Guests[2]);
  CHECK(Set->Ways[1].HostCode == Sentinels[2]);

  // 7. Cross-thread InvalidateCache clears Way 0 GuestCode=0 while leaving stale HostCode intact:
  // lockless fill reuses Way 0 directly and never copies Way 0 -> Way 1.
  Set->Ways[0].GuestCode = 0;
  CHECK(RunLoopTop(Guests[0]) == 1);
  CHECK(Set->Ways[0].GuestCode == Guests[0]);
  CHECK(Set->Ways[0].HostCode == Sentinels[0]);
  CHECK(Set->Ways[1].GuestCode == Guests[2]);
  CHECK(Set->Ways[1].HostCode == Sentinels[2]);

  munmap(SentinelBuf, SentinelBufSize);
}

TEST_CASE("CMPXCHG16B and CMPXCHG8B - VIXL execution verifies registers, memory, and preserved flags (LSE and LL/SC, 64-bit and 32-bit)") {
  SECTION("64-bit guest CMPXCHG16B and CMPXCHG8B across FlagM/non-FlagM and LSE/LL-SC") {
    constexpr uint64_t SentinelStopRIP = 0x0000'DEAD'BEEF'0000ULL;

    for (const bool EnableAtomics : {true, false}) {
      for (const bool EnableFlagM : {true, false}) {
        JITTestEnv Env(false, /*EnableFlagM=*/EnableFlagM, /*EnableAPFLG=*/false, /*EnableAtomics=*/EnableAtomics, /*EnableVixlExec=*/true);
        void* OwnedCallRetStack = nullptr;
        if (!Env.Thread->CallRetStackBase) {
          OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                       PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
          REQUIRE(OwnedCallRetStack != MAP_FAILED);
          Env.Thread->CallRetStackBase = OwnedCallRetStack;
        }
        const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
        Env.Thread->LookupCache->AddBlockMapping(Env.Thread, SentinelStopRIP, {},
                                                 reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

        alignas(16) uint64_t StackBuf[64] {};
        alignas(16) uint64_t TargetMem[2] {};

        auto RunBlock = [&](std::initializer_list<uint8_t> Code, uint64_t InRAX, uint64_t InRDX, uint64_t InRBX, uint64_t InRCX,
                            uint64_t MemLo, uint64_t MemHi) {
          TargetMem[0] = MemLo;
          TargetMem[1] = MemHi;
          Env.CompileBytes(Code);

          auto* Frame = Env.Thread->CurrentFrame;
          std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
          std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
          StackBuf[32] = SentinelStopRIP;
          Frame->State.callret_sp =
            reinterpret_cast<uint64_t>(Env.Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
          Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&StackBuf[32]);
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(TargetMem);
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = InRAX;
          Frame->State.gregs[FEXCore::X86State::REG_RDX] = InRDX;
          Frame->State.gregs[FEXCore::X86State::REG_RBX] = InRBX;
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = InRCX;
          Frame->State.rip = reinterpret_cast<uint64_t>(Env.CodeBuf);
          Env.CTX->ExecuteThread(Env.Thread);
        };

        // 1. Dead-flag LOCK CMPXCHG16B (128-bit atomic load / CAS with dead flags): match, lo-mismatch, hi-mismatch.
        const std::initializer_list<uint8_t> DeadFlag16B = {
          0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
          0x45, 0x31, 0xC0,             // xor r8d, r8d
          0xC3,                         // ret
        };
        RunBlock(DeadFlag16B, 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL,
                 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1111'2222'3333'4444ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5555'6666'7777'8888ULL);
        CHECK(TargetMem[0] == 0xAAAA'BBBB'CCCC'DDDDULL);
        CHECK(TargetMem[1] == 0xEEEE'FFFF'0000'1111ULL);

        RunBlock(DeadFlag16B, 0x1111'2222'3333'4445ULL, 0x5555'6666'7777'8888ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL,
                 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL); // lo mismatch
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1111'2222'3333'4444ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5555'6666'7777'8888ULL);
        CHECK(TargetMem[0] == 0x1111'2222'3333'4444ULL);
        CHECK(TargetMem[1] == 0x5555'6666'7777'8888ULL);

        RunBlock(DeadFlag16B, 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8889ULL, 0xAAAA'BBBB'CCCC'DDDDULL, 0xEEEE'FFFF'0000'1111ULL,
                 0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL); // hi mismatch
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1111'2222'3333'4444ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5555'6666'7777'8888ULL);
        CHECK(TargetMem[0] == 0x1111'2222'3333'4444ULL);
        CHECK(TargetMem[1] == 0x5555'6666'7777'8888ULL);

        // 2. Live-ZF-only LOCK CMPXCHG16B: sets R9B = ZF (match=1, lo-mismatch=0, hi-mismatch=0).
        const std::initializer_list<uint8_t> LiveZOnly16B = {
          0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
          0x41, 0x0F, 0x94, 0xC1,       // sete r9b
          0x45, 0x31, 0xC0,             // xor r8d, r8d
          0xC3,                         // ret
        };
        RunBlock(LiveZOnly16B, 0x10, 0x20, 0x30, 0x40, 0x10, 0x20);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 1);
        CHECK(TargetMem[0] == 0x30);
        CHECK(TargetMem[1] == 0x40);

        RunBlock(LiveZOnly16B, 0x10, 0x21, 0x30, 0x40, 0x10, 0x20); // hi mismatch only
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 0);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x10);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x20);
        CHECK(TargetMem[0] == 0x10);
        CHECK(TargetMem[1] == 0x20);

        RunBlock(LiveZOnly16B, 0x11, 0x20, 0x30, 0x40, 0x10, 0x20); // lo mismatch only
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 0);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x10);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x20);

        // 3. Live CF preserved across LOCK CMPXCHG16B (stc; lock cmpxchg16b [rdi]; sete r9b; setc r10b; xor r8d, r8d; ret).
        const std::initializer_list<uint8_t> LiveCF16B = {
          0xF9,                         // stc (CF=1)
          0xF0, 0x48, 0x0F, 0xC7, 0x0F, // lock cmpxchg16b [rdi]
          0x41, 0x0F, 0x94, 0xC1,       // sete r9b
          0x41, 0x0F, 0x92, 0xC2,       // setc r10b
          0x45, 0x31, 0xC0,             // xor r8d, r8d
          0xC3,                         // ret
        };
        RunBlock(LiveCF16B, 0x10, 0x20, 0x30, 0x40, 0x10, 0x20);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 1);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);
        RunBlock(LiveCF16B, 0x11, 0x20, 0x30, 0x40, 0x10, 0x20);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R9] == 0);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] == 1);

        // 4. 64-bit guest executing 32-bit CMPXCHG8B: match MUST preserve RAX/RDX[63:32]; mismatch MUST zero-extend.
        const std::initializer_list<uint8_t> Cmpxchg8B64 = {
          0x0F, 0xC7, 0x0F, // cmpxchg8b [rdi]
          0x45, 0x31, 0xC0, // xor r8d, r8d
          0xC3,             // ret
        };
        const uint64_t Packed8B = (0x2222'3333ULL << 32) | 0x1111'0000ULL;
        RunBlock(Cmpxchg8B64, 0xDEAD'BEEF'1111'0000ULL, 0xCAFE'BABE'2222'3333ULL, 0x4444'5555ULL, 0x6666'7777ULL, Packed8B, 0);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'1111'0000ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0xCAFE'BABE'2222'3333ULL);
        CHECK(TargetMem[0] == ((0x6666'7777ULL << 32) | 0x4444'5555ULL));

        RunBlock(Cmpxchg8B64, 0xDEAD'BEEF'9999'9999ULL, 0xCAFE'BABE'2222'3333ULL, 0x4444'5555ULL, 0x6666'7777ULL, Packed8B, 0);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x0000'0000'1111'0000ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x0000'0000'2222'3333ULL);
        CHECK(TargetMem[0] == Packed8B);

        if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
          FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
        }
      }
    }
  }

  SECTION("32-bit guest CMPXCHG8B across FlagM/non-FlagM and LSE/LL-SC") {
    constexpr uint32_t SentinelStopEIP = 0x00FE'E000U;

    for (const bool EnableAtomics : {true, false}) {
      for (const bool EnableFlagM : {true, false}) {
        JITTestEnv Env(false, /*EnableFlagM=*/EnableFlagM, /*EnableAPFLG=*/false, /*EnableAtomics=*/EnableAtomics,
                       /*EnableVixlExec=*/true, /*Is64BitMode=*/false);
        void* OwnedCallRetStack = nullptr;
        if (!Env.Thread->CallRetStackBase) {
          OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                       PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
          REQUIRE(OwnedCallRetStack != MAP_FAILED);
          Env.Thread->CallRetStackBase = OwnedCallRetStack;
        }
        const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
        Env.Thread->LookupCache->AddBlockMapping(Env.Thread, SentinelStopEIP, {},
                                                 reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

        void* LowData = AllocLow32(4096);
        REQUIRE(LowData != MAP_FAILED);
        auto* StackBuf32 = reinterpret_cast<uint32_t*>(LowData);
        auto* TargetMem64 = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(LowData) + 512);

        auto RunBlock32 = [&](std::initializer_list<uint8_t> Code, uint32_t InEAX, uint32_t InEDX, uint32_t InEBX, uint32_t InECX,
                              uint64_t MemVal) {
          *TargetMem64 = MemVal;
          Env.CompileBytes(Code);

          auto* Frame = Env.Thread->CurrentFrame;
          std::memset(Frame->State.gregs, 0, sizeof(Frame->State.gregs));
          std::memset(Frame->State.flags, 0, sizeof(Frame->State.flags));
          StackBuf32[32] = SentinelStopEIP;
          Frame->State.callret_sp =
            reinterpret_cast<uint64_t>(Env.Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
          Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&StackBuf32[32]);
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(TargetMem64);
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = InEAX;
          Frame->State.gregs[FEXCore::X86State::REG_RDX] = InEDX;
          Frame->State.gregs[FEXCore::X86State::REG_RBX] = InEBX;
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = InECX;
          Frame->State.rip = reinterpret_cast<uint64_t>(Env.CodeBuf);
          Env.CTX->ExecuteThread(Env.Thread);
        };

        const uint64_t InitVal = (0x5566'7788ULL << 32) | 0x1122'3344ULL;
        const uint64_t NewVal = (0xCCDD'EEFFULL << 32) | 0x8899'AABBULL;

        // 1. Dead-flag 32-bit LOCK CMPXCHG8B: match, lo-mismatch, hi-mismatch.
        const std::initializer_list<uint8_t> DeadFlag8B32 = {
          0xF0, 0x0F, 0xC7, 0x0F, // lock cmpxchg8b [edi]
          0x31, 0xF6,             // xor esi, esi
          0xC3,                   // ret
        };
        RunBlock32(DeadFlag8B32, 0x1122'3344U, 0x5566'7788U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1122'3344ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5566'7788ULL);
        CHECK(*TargetMem64 == NewVal);

        RunBlock32(DeadFlag8B32, 0x1122'3345U, 0x5566'7788U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal); // lo mismatch
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1122'3344ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5566'7788ULL);
        CHECK(*TargetMem64 == InitVal);

        RunBlock32(DeadFlag8B32, 0x1122'3344U, 0x5566'7789U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal); // hi mismatch
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1122'3344ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5566'7788ULL);
        CHECK(*TargetMem64 == InitVal);

        // 2. Live-ZF-only 32-bit LOCK CMPXCHG8B: sets BL = ZF (match=1, lo-mismatch=0, hi-mismatch=0).
        const std::initializer_list<uint8_t> LiveZOnly8B32 = {
          0xF0, 0x0F, 0xC7, 0x0F, // lock cmpxchg8b [edi]
          0x0F, 0x94, 0xC3,       // sete bl
          0x31, 0xF6,             // xor esi, esi
          0xC3,                   // ret
        };
        RunBlock32(LiveZOnly8B32, 0x1122'3344U, 0x5566'7788U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal);
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFFU) == 1U);
        CHECK(*TargetMem64 == NewVal);

        RunBlock32(LiveZOnly8B32, 0x1122'3345U, 0x5566'7788U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal); // lo mismatch
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFFU) == 0U);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1122'3344ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5566'7788ULL);

        RunBlock32(LiveZOnly8B32, 0x1122'3344U, 0x5566'7789U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal); // hi mismatch
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFFU) == 0U);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1122'3344ULL);
        CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] == 0x5566'7788ULL);

        // 3. Live CF preserved across 32-bit LOCK CMPXCHG8B.
        const std::initializer_list<uint8_t> LiveCF8B32 = {
          0xF9,                   // stc (CF=1)
          0xF0, 0x0F, 0xC7, 0x0F, // lock cmpxchg8b [edi]
          0x0F, 0x94, 0xC3,       // sete bl
          0x0F, 0x92, 0xC7,       // setc bh
          0x31, 0xF6,             // xor esi, esi
          0xC3,                   // ret
        };
        RunBlock32(LiveCF8B32, 0x1122'3344U, 0x5566'7788U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal);
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFFFFU) == 0x0101U);

        RunBlock32(LiveCF8B32, 0x1122'3345U, 0x5566'7788U, 0x8899'AABBU, 0xCCDD'EEFFU, InitVal);
        CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFFFFU) == 0x0100U);

        ::munmap(LowData, 4096);
        if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
          FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
        }
      }
    }
  }
}
#endif
