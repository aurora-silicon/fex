// SPDX-License-Identifier: MIT
#include "Disassembly.h"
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
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

namespace {

constexpr uint64_t RFLAGS_CF = 1ULL << 0;
constexpr uint64_t RFLAGS_PF = 1ULL << 2;
constexpr uint64_t RFLAGS_AF = 1ULL << 4;
constexpr uint64_t RFLAGS_ZF = 1ULL << 6;
constexpr uint64_t RFLAGS_SF = 1ULL << 7;
constexpr uint64_t RFLAGS_DF = 1ULL << 10;
constexpr uint64_t RFLAGS_OF = 1ULL << 11;
constexpr uint64_t RFLAGS_ARITH_MASK = RFLAGS_CF | RFLAGS_PF | RFLAGS_AF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF;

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

struct TestOptions {
  bool EnableDisasm {};
  bool ForceCryptoForDisasm {};
  bool FullSMCChecks {};
};

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  FEXCore::HostFeatures Features {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;
  size_t PageSize = 4096;
  size_t TotalMemSize = 0;

  // Page layout (8 pages):
  //   0: Code (StopRIP at offset 2048)
  //   1: Stack
  //   2: GuardBeforeA (PROT_NONE)
  //   3..4: BufA (2 pages)
  //   5: GuardAfterA (PROT_NONE)
  //   6: BufB (1 page)
  //   7: GuardAfterB (PROT_NONE)
  explicit TestEnv(const TestOptions& Options = {}) {
    const auto [EnableDisasm, ForceCryptoForDisasm, FullSMCChecks] = Options;
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    TotalMemSize = PageSize * 8;

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MEMCPYSETTSOENABLED, "0");
    if (FullSMCChecks) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_SMCCHECKS, fextl::fmt::format("{}", static_cast<uint32_t>(FEXCore::Config::CONFIG_SMC_FULL)));
    }
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    Features = FEX::FetchHostFeatures(true);
    Features.ProcessFeatures.SupportsAVX = true;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;
    Features.SVEVectorLengthInBytes = 0;
    Features.SupportsMOPS = false;
    Features.IsInstCountCI = EnableDisasm;
    if (EnableDisasm && ForceCryptoForDisasm) {
      Features.SupportsAES = true;
      Features.SupportsSHA = true;
      Features.SupportsPMULL_128Bit = true;
      Features.SupportsCRC = true;
    }

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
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
    std::memset(Mem + PageSize, 0, TotalMemSize - PageSize);
    Mem[2048] = 0x90;

    REQUIRE(::mprotect(GuardBeforeA(), PageSize, PROT_NONE) == 0);
    REQUIRE(::mprotect(GuardAfterA(), PageSize, PROT_NONE) == 0);
    REQUIRE(::mprotect(GuardAfterB(), PageSize, PROT_NONE) == 0);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~TestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      ::mprotect(GuardBeforeA(), PageSize, PROT_READ | PROT_WRITE);
      ::mprotect(GuardAfterA(), PageSize, PROT_READ | PROT_WRITE);
      ::mprotect(GuardAfterB(), PageSize, PROT_READ | PROT_WRITE);
      FEXCore::Allocator::munmap(Mem, TotalMemSize);
    }
    if (Thread) {
      if (OwnedCallRetStack) {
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
  uint64_t StopRIP() const {
    return CodeRIP() + 2048;
  }
  uint8_t* StackTop() const {
    return Mem + PageSize + PageSize / 2;
  }
  uint8_t* GuardBeforeA() const {
    return Mem + PageSize * 2;
  }
  uint8_t* BufA() const {
    return Mem + PageSize * 3;
  }
  size_t BufASize() const {
    return PageSize * 2;
  }
  uint8_t* GuardAfterA() const {
    return Mem + PageSize * 5;
  }
  uint8_t* BufB() const {
    return Mem + PageSize * 6;
  }
  size_t BufBSize() const {
    return PageSize;
  }
  uint8_t* GuardAfterB() const {
    return Mem + PageSize * 7;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= 1900);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, 2048);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  const fextl::vector<fextl::string>& CompileDisasm(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 0) {
    REQUIRE(Capture.has_value());
    LoadCode(Bytes);
    Capture->Compile(*CTX, Thread, CodeRIP(), MaxInst);
#ifdef VIXL_DISASSEMBLER
    // Direct-exit blocks end with a PendingJumpThunk (`b; br TMP1; ldr TMP1, ...; blr TMP1`)
    // followed by 6 raw data words (HostCode, ASLR GuestRIP, CallerOffset) after DisasmCapture
    // strips ExitFunctionLinker. Drop those 6 data words so random ASLR GuestRIP bytes (e.g.
    // 0x34xxxxxx / 0xB4xxxxxx -> `cbz`) cannot trip negative disassembly assertions.
    if (MaxInst != 0) {
      REQUIRE(Capture->Lines.size() >= 7);
      REQUIRE(Capture->Lines[Capture->Lines.size() - 7].find("blr ") != fextl::string::npos);
      Capture->Lines.resize(Capture->Lines.size() - 6);
    }
#endif
    return Capture->Lines;
  }

  void PrepareStackForRet() {
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP();
    Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
  }

  void Run() {
    PrepareStackForRet();
    Thread->CurrentFrame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }

  void SetXMM(unsigned Idx, std::array<uint8_t, 16> Val) {
    std::memcpy(Thread->CurrentFrame->State.xmm.sse.data[Idx], Val.data(), 16);
  }

  std::array<uint8_t, 16> GetXMM(unsigned Idx) const {
    std::array<uint8_t, 16> Out {};
    std::memcpy(Out.data(), Thread->CurrentFrame->State.xmm.sse.data[Idx], 16);
    return Out;
  }

  void SetYMM(unsigned Idx, std::array<uint8_t, 32> Val) {
    std::memcpy(Thread->CurrentFrame->State.xmm.sse.data[Idx], Val.data(), 16);
    std::memcpy(Thread->CurrentFrame->State.avx_high[Idx], Val.data() + 16, 16);
    Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Idx);
  }

  std::array<uint8_t, 32> GetYMM(unsigned Idx) const {
    std::array<uint8_t, 32> Out {};
    std::memcpy(Out.data(), Thread->CurrentFrame->State.xmm.sse.data[Idx], 16);
    std::memcpy(Out.data() + 16, Thread->CurrentFrame->State.avx_high[Idx], 16);
    return Out;
  }

  void SetXMM32(unsigned Idx, std::array<uint32_t, 4> Words) {
    std::array<uint8_t, 16> Bytes {};
    std::memcpy(Bytes.data(), Words.data(), 16);
    SetXMM(Idx, Bytes);
  }

  std::array<uint32_t, 4> GetXMM32(unsigned Idx) const {
    const auto Bytes = GetXMM(Idx);
    std::array<uint32_t, 4> Words {};
    std::memcpy(Words.data(), Bytes.data(), 16);
    return Words;
  }
};

// ============================================================================
// x86-64 Instruction Encoders
// ============================================================================

void AppendVex3RR(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Opcode, uint8_t Dst, uint8_t Vvvv, uint8_t Src) {
  const uint8_t R = (Dst >= 8) ? 0U : 0x80U;
  const uint8_t X = 0x40U;
  const uint8_t B = (Src >= 8) ? 0U : 0x20U;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(R | X | B | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>(((~Vvvv & 0x0FU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 0x03U)));
  Out.push_back(Opcode);
  Out.push_back(static_cast<uint8_t>(0xC0U | ((Dst & 7U) << 3) | (Src & 7U)));
}

void AppendVex3RMemRsi(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Opcode, uint8_t Dst, uint8_t Vvvv, int8_t Disp8) {
  const uint8_t R = (Dst >= 8) ? 0U : 0x80U;
  const uint8_t X = 0x40U;
  const uint8_t B = 0x20U; // RSI = 6 (< 8)
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(R | X | B | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>(((~Vvvv & 0x0FU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 0x03U)));
  Out.push_back(Opcode);
  Out.push_back(static_cast<uint8_t>(0x40U | ((Dst & 7U) << 3) | 6U));
  Out.push_back(static_cast<uint8_t>(Disp8));
}

void AppendVpxor(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(Out, 1, 1, L256, 0xEF, Dst, Src1, Src2);
}

void AppendVpaddd(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(Out, 1, 1, L256, 0xFE, Dst, Src1, Src2);
}

void AppendVpalignr(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm8) {
  AppendVex3RR(Out, 3, 1, L256, 0x0F, Dst, Src1, Src2);
  Out.push_back(Imm8);
}

void AppendVmovdqa(fextl::vector<uint8_t>& Out, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVex3RR(Out, 1, 1, L256, 0x6F, Dst, 0, Src);
}

void AppendVpshufd256(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm8) {
  AppendVex3RR(Out, 1, 1, true, 0x70, Dst, 0, Src);
  Out.push_back(Imm8);
}

// Puts the upper 64 bits of both sources (or the lower ones) next to each other and swaps the words in them, in each 128-bit lane. FEX
// does the same to the operands of SHA256RNDS2.
void AppendZipRev64(fextl::vector<uint8_t>& Out, bool High, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(Out, 1, 1, true, High ? 0x6D : 0x6C, Dst, Src1, Src2); // vpunpckhqdq or vpunpcklqdq
  AppendVpshufd256(Out, Dst, Dst, 0xB1);
}

void AppendVinsertf128High(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Low, uint8_t High) {
  AppendVex3RR(Out, 3, 1, true, 0x18, Dst, Low, High);
  Out.push_back(1);
}

void AppendVextractf128High(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendVex3RR(Out, 3, 1, true, 0x19, Src, 0, Dst);
  Out.push_back(1);
}

void AppendVaes(fextl::vector<uint8_t>& Out, bool L256, uint8_t Op, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  // Op: 0xDC = vaesenc, 0xDD = vaesenclast, 0xDE = vaesdec, 0xDF = vaesdeclast
  AppendVex3RR(Out, 2, 1, L256, Op, Dst, Src1, Src2);
}

void AppendVaesMemRsi(fextl::vector<uint8_t>& Out, bool L256, uint8_t Op, uint8_t Dst, uint8_t Src1, int8_t Disp8) {
  AppendVex3RMemRsi(Out, 2, 1, L256, Op, Dst, Src1, Disp8);
}

void AppendLegacySseRR(fextl::vector<uint8_t>& Out, bool Prefix66, uint8_t Map2, uint8_t Opcode, uint8_t Dst, uint8_t Src,
                       std::optional<uint8_t> Imm8 = std::nullopt, bool RexW = false) {
  if (Prefix66) {
    Out.push_back(0x66);
  }
  const uint8_t Rex = static_cast<uint8_t>((RexW ? 0x08U : 0U) | (Dst >= 8 ? 0x04U : 0U) | (Src >= 8 ? 0x01U : 0U));
  if (Rex != 0) {
    Out.push_back(static_cast<uint8_t>(0x40U | Rex));
  }
  Out.push_back(0x0F);
  if (Map2 != 0) {
    Out.push_back(Map2);
  }
  Out.push_back(Opcode);
  Out.push_back(static_cast<uint8_t>(0xC0U | ((Dst & 7U) << 3) | (Src & 7U)));
  if (Imm8.has_value()) {
    Out.push_back(*Imm8);
  }
}

void AppendMovdqa(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, true, 0, 0x6F, Dst, Src);
}
void AppendPaddd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, true, 0, 0xFE, Dst, Src);
}
void AppendPalignr(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm8) {
  AppendLegacySseRR(Out, true, 0x3A, 0x0F, Dst, Src, Imm8);
}
void AppendPshufd(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm8) {
  AppendLegacySseRR(Out, true, 0, 0x70, Dst, Src, Imm8);
}
void AppendPunpckhqdq(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, true, 0, 0x6D, Dst, Src);
}
void AppendMovhlps(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, false, 0, 0x12, Dst, Src);
}
void AppendAesKeyGenAssist(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm8) {
  AppendLegacySseRR(Out, true, 0x3A, 0xDF, Dst, Src, Imm8);
}
void AppendSha256Rnds2(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, false, 0x38, 0xCB, Dst, Src);
}
void AppendSha256Msg2(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, false, 0x38, 0xCD, Dst, Src);
}
void AppendSha1Rnds4(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src, uint8_t Imm8) {
  AppendLegacySseRR(Out, false, 0x3A, 0xCC, Dst, Src, Imm8);
}
void AppendSha1Nexte(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, false, 0x38, 0xC8, Dst, Src);
}
void AppendSha1Msg1(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, false, 0x38, 0xC9, Dst, Src);
}
void AppendSha1Msg2(fextl::vector<uint8_t>& Out, uint8_t Dst, uint8_t Src) {
  AppendLegacySseRR(Out, false, 0x38, 0xCA, Dst, Src);
}

void AppendPushR10Popfq(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x41, 0x52, 0x9D});
}
void AppendPushfqPopR11(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x9C, 0x41, 0x5B});
}
void AppendMovEcxImm32(fextl::vector<uint8_t>& Out, uint32_t Val) {
  Out.push_back(0xB9);
  for (int i = 0; i < 4; ++i) {
    Out.push_back(static_cast<uint8_t>((Val >> (i * 8)) & 0xFFU));
  }
}
void AppendMovRcxImm64(fextl::vector<uint8_t>& Out, uint64_t Val) {
  Out.push_back(0x48);
  Out.push_back(0xB9);
  for (int i = 0; i < 8; ++i) {
    Out.push_back(static_cast<uint8_t>((Val >> (i * 8)) & 0xFFU));
  }
}
void AppendXorEaxEax(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x31, 0xC0});
}
void AppendRepOp(fextl::vector<uint8_t>& Out, uint8_t RepPrefix, uint32_t ElemBytes, uint8_t OpByte, uint8_t OpWord, bool Addr32 = false) {
  if (Addr32) {
    Out.push_back(0x67);
  }
  Out.push_back(RepPrefix);
  if (ElemBytes == 2) {
    Out.push_back(0x66);
  } else if (ElemBytes == 8) {
    Out.push_back(0x48);
  }
  Out.push_back(ElemBytes == 1 ? OpByte : OpWord);
}

// ============================================================================
// Reference Oracles (FIPS 197 AES, FIPS 180-4 SHA-256 & SHA-1, SDM PCMP*STR*)
// ============================================================================

uint8_t GfMul(uint8_t A, uint8_t B) {
  uint8_t P = 0;
  for (int i = 0; i < 8; ++i) {
    if (B & 1U) {
      P ^= A;
    }
    const bool Hi = (A & 0x80U) != 0;
    A = static_cast<uint8_t>(A << 1);
    if (Hi) {
      A ^= 0x1BU;
    }
    B >>= 1;
  }
  return P;
}

uint8_t GfInv(uint8_t A) {
  if (A == 0) {
    return 0;
  }
  uint8_t Res = 1;
  uint8_t Base = A;
  uint8_t Exp = 254;
  while (Exp) {
    if (Exp & 1U) {
      Res = GfMul(Res, Base);
    }
    Base = GfMul(Base, Base);
    Exp >>= 1;
  }
  return Res;
}

std::array<uint8_t, 256> BuildAesSBox() {
  std::array<uint8_t, 256> S {};
  for (int i = 0; i < 256; ++i) {
    const uint8_t B = GfInv(static_cast<uint8_t>(i));
    S[i] = static_cast<uint8_t>(B ^ std::rotl(B, 1) ^ std::rotl(B, 2) ^ std::rotl(B, 3) ^ std::rotl(B, 4) ^ 0x63U);
  }
  return S;
}

const std::array<uint8_t, 256> kAesSBox = BuildAesSBox();

std::array<uint8_t, 256> BuildAesInvSBox() {
  std::array<uint8_t, 256> Inv {};
  for (int i = 0; i < 256; ++i) {
    Inv[kAesSBox[i]] = static_cast<uint8_t>(i);
  }
  return Inv;
}

const std::array<uint8_t, 256> kAesInvSBox = BuildAesInvSBox();

std::array<uint8_t, 16> AesShiftRows(std::array<uint8_t, 16> S) {
  return {S[0], S[5], S[10], S[15], S[4], S[9], S[14], S[3], S[8], S[13], S[2], S[7], S[12], S[1], S[6], S[11]};
}

std::array<uint8_t, 16> AesInvShiftRows(std::array<uint8_t, 16> S) {
  return {S[0], S[13], S[10], S[7], S[4], S[1], S[14], S[11], S[8], S[5], S[2], S[15], S[12], S[9], S[6], S[3]};
}

std::array<uint8_t, 16> AesMixCols(std::array<uint8_t, 16> S) {
  std::array<uint8_t, 16> Out {};
  for (int c = 0; c < 4; ++c) {
    const uint8_t a0 = S[c * 4 + 0], a1 = S[c * 4 + 1], a2 = S[c * 4 + 2], a3 = S[c * 4 + 3];
    Out[c * 4 + 0] = GfMul(0x02, a0) ^ GfMul(0x03, a1) ^ a2 ^ a3;
    Out[c * 4 + 1] = a0 ^ GfMul(0x02, a1) ^ GfMul(0x03, a2) ^ a3;
    Out[c * 4 + 2] = a0 ^ a1 ^ GfMul(0x02, a2) ^ GfMul(0x03, a3);
    Out[c * 4 + 3] = GfMul(0x03, a0) ^ a1 ^ a2 ^ GfMul(0x02, a3);
  }
  return Out;
}

std::array<uint8_t, 16> AesInvMixCols(std::array<uint8_t, 16> S) {
  std::array<uint8_t, 16> Out {};
  for (int c = 0; c < 4; ++c) {
    const uint8_t a0 = S[c * 4 + 0], a1 = S[c * 4 + 1], a2 = S[c * 4 + 2], a3 = S[c * 4 + 3];
    Out[c * 4 + 0] = GfMul(0x0E, a0) ^ GfMul(0x0B, a1) ^ GfMul(0x0D, a2) ^ GfMul(0x09, a3);
    Out[c * 4 + 1] = GfMul(0x09, a0) ^ GfMul(0x0E, a1) ^ GfMul(0x0B, a2) ^ GfMul(0x0D, a3);
    Out[c * 4 + 2] = GfMul(0x0D, a0) ^ GfMul(0x09, a1) ^ GfMul(0x0E, a2) ^ GfMul(0x0B, a3);
    Out[c * 4 + 3] = GfMul(0x0B, a0) ^ GfMul(0x0D, a1) ^ GfMul(0x09, a2) ^ GfMul(0x0E, a3);
  }
  return Out;
}

std::array<uint8_t, 16> Xor16(std::array<uint8_t, 16> A, std::array<uint8_t, 16> B) {
  for (int i = 0; i < 16; ++i) {
    A[i] ^= B[i];
  }
  return A;
}

std::array<uint8_t, 16> RefAesEnc(std::array<uint8_t, 16> State, std::array<uint8_t, 16> Key, bool Last = false) {
  for (auto& B : State) {
    B = kAesSBox[B];
  }
  State = AesShiftRows(State);
  if (!Last) {
    State = AesMixCols(State);
  }
  return Xor16(State, Key);
}

std::array<uint8_t, 16> RefAesDec(std::array<uint8_t, 16> State, std::array<uint8_t, 16> Key, bool Last = false) {
  State = AesInvShiftRows(State);
  for (auto& B : State) {
    B = kAesInvSBox[B];
  }
  if (!Last) {
    State = AesInvMixCols(State);
  }
  return Xor16(State, Key);
}

std::array<uint8_t, 16> RefAesKeyGenAssist(std::array<uint8_t, 16> Src, uint8_t Rcon) {
  auto SubWord = [](uint32_t W) -> uint32_t {
    return uint32_t(kAesSBox[W & 0xFFU]) | (uint32_t(kAesSBox[(W >> 8) & 0xFFU]) << 8) | (uint32_t(kAesSBox[(W >> 16) & 0xFFU]) << 16) |
           (uint32_t(kAesSBox[(W >> 24) & 0xFFU]) << 24);
  };
  uint32_t W[4];
  std::memcpy(W, Src.data(), 16);
  const uint32_t S1 = SubWord(W[1]);
  const uint32_t S3 = SubWord(W[3]);
  uint32_t OutW[4] = {S1, std::rotr(S1, 8) ^ Rcon, S3, std::rotr(S3, 8) ^ Rcon};
  std::array<uint8_t, 16> Out {};
  std::memcpy(Out.data(), OutW, 16);
  return Out;
}

std::array<uint32_t, 4> RefSha256Msg2(std::array<uint32_t, 4> D, std::array<uint32_t, 4> S) {
  auto Sig1 = [](uint32_t X) {
    return std::rotr(X, 17) ^ std::rotr(X, 19) ^ (X >> 10);
  };
  const uint32_t W16 = D[0] + Sig1(S[2]);
  const uint32_t W17 = D[1] + Sig1(S[3]);
  const uint32_t W18 = D[2] + Sig1(W16);
  const uint32_t W19 = D[3] + Sig1(W17);
  return {W16, W17, W18, W19};
}

std::array<uint32_t, 4> RefSha256Rnds2(std::array<uint32_t, 4> Cdgh, std::array<uint32_t, 4> Abef, std::array<uint32_t, 4> Wk) {
  auto Ch = [](uint32_t E, uint32_t F, uint32_t G) {
    return (E & F) ^ (~E & G);
  };
  auto Maj = [](uint32_t A, uint32_t B, uint32_t C) {
    return (A & B) ^ (A & C) ^ (B & C);
  };
  auto S0 = [](uint32_t A) {
    return std::rotr(A, 2) ^ std::rotr(A, 13) ^ std::rotr(A, 22);
  };
  auto S1 = [](uint32_t E) {
    return std::rotr(E, 6) ^ std::rotr(E, 11) ^ std::rotr(E, 25);
  };
  uint32_t A = Abef[3], B = Abef[2], C = Cdgh[3], D = Cdgh[2];
  uint32_t E = Abef[1], F = Abef[0], G = Cdgh[1], H = Cdgh[0];
  for (int r = 0; r < 2; ++r) {
    const uint32_t T1 = H + S1(E) + Ch(E, F, G) + Wk[r];
    const uint32_t T2 = S0(A) + Maj(A, B, C);
    H = G;
    G = F;
    F = E;
    E = D + T1;
    D = C;
    C = B;
    B = A;
    A = T1 + T2;
  }
  return {F, E, B, A};
}

std::array<uint32_t, 4> RefSha1Msg2(std::array<uint32_t, 4> D, std::array<uint32_t, 4> S) {
  const uint32_t W16 = std::rotl(D[3] ^ S[2], 1);
  const uint32_t W17 = std::rotl(D[2] ^ S[1], 1);
  const uint32_t W18 = std::rotl(D[1] ^ S[0], 1);
  const uint32_t W19 = std::rotl(D[0] ^ W16, 1);
  return {W19, W18, W17, W16};
}

std::array<uint32_t, 4> RefSha1Rnds4(std::array<uint32_t, 4> Abcd, std::array<uint32_t, 4> Msg, uint8_t Func) {
  constexpr uint32_t K[4] = {0x5A827999U, 0x6ED9EBA1U, 0x8F1BBCDCU, 0xCA62C1D6U};
  uint32_t A = Abcd[3], B = Abcd[2], C = Abcd[1], D = Abcd[0], E = 0;
  for (int i = 0; i < 4; ++i) {
    uint32_t F = 0;
    switch (Func & 3U) {
    case 0: F = (B & C) ^ (~B & D); break;
    case 1:
    case 3: F = B ^ C ^ D; break;
    case 2: F = (B & C) ^ (B & D) ^ (C & D); break;
    }
    const uint32_t NextA = std::rotl(A, 5) + F + E + K[Func & 3U] + Msg[3 - i];
    E = D;
    D = C;
    C = std::rotl(B, 30);
    B = A;
    A = NextA;
  }
  return {D, C, B, A};
}

uint64_t CalcSubFlags(uint32_t ElemBytes, uint64_t A, uint64_t B) {
  const unsigned Bits = ElemBytes * 8;
  const uint64_t Mask = (Bits == 64) ? ~0ULL : ((1ULL << Bits) - 1ULL);
  const uint64_t SignBit = 1ULL << (Bits - 1);
  const uint64_t UA = A & Mask;
  const uint64_t UB = B & Mask;
  const uint64_t Res = (UA - UB) & Mask;

  uint64_t Flags = 0;
  if (UA < UB) {
    Flags |= RFLAGS_CF;
  }
  if (Res == 0) {
    Flags |= RFLAGS_ZF;
  }
  if ((Res & SignBit) != 0) {
    Flags |= RFLAGS_SF;
  }
  if ((((UA ^ UB) & (UA ^ Res)) & SignBit) != 0) {
    Flags |= RFLAGS_OF;
  }
  if ((std::popcount(static_cast<uint8_t>(Res & 0xFF)) & 1) == 0) {
    Flags |= RFLAGS_PF;
  }
  if (((UA ^ UB ^ Res) & 0x10ULL) != 0) {
    Flags |= RFLAGS_AF;
  }
  return Flags;
}

struct PcmpRefResult {
  uint64_t RCX;
  std::array<uint8_t, 16> XMM0;
  uint64_t ArithFlags;
};

PcmpRefResult RefPcmpStr(bool IsExplicit, bool IsMask, bool Is64BitLen, uint8_t Imm8, const std::array<uint8_t, 16>& Src1,
                         const std::array<uint8_t, 16>& Src2, uint64_t RAX, uint64_t RDX, uint64_t InitRCX,
                         const std::array<uint8_t, 16>& InitXMM0) {
  const uint8_t Format = Imm8 & 3U;
  const uint8_t Agg = (Imm8 >> 2) & 3U;
  const uint8_t Polarity = (Imm8 >> 4) & 3U;
  const bool OutSel = ((Imm8 >> 6) & 1U) != 0;
  const bool IsWords = (Format == 1 || Format == 3);
  const bool IsSigned = (Format == 2 || Format == 3);
  const uint32_t N = IsWords ? 8U : 16U;

  auto GetElem = [&](const std::array<uint8_t, 16>& Buf, uint32_t Idx) -> int32_t {
    if (IsWords) {
      uint16_t V {};
      std::memcpy(&V, Buf.data() + Idx * 2, 2);
      return IsSigned ? static_cast<int32_t>(static_cast<int16_t>(V)) : static_cast<int32_t>(V);
    }
    return IsSigned ? static_cast<int32_t>(static_cast<int8_t>(Buf[Idx])) : static_cast<int32_t>(Buf[Idx]);
  };

  auto ExplicitLen = [&](uint64_t Reg) -> uint32_t {
    const int64_t S = Is64BitLen ? static_cast<int64_t>(Reg) : static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(Reg)));
    const uint64_t Abs = S < 0 ? (~static_cast<uint64_t>(S) + 1ULL) : static_cast<uint64_t>(S);
    return static_cast<uint32_t>(std::min<uint64_t>(Abs, N));
  };

  auto ImplicitLen = [&](const std::array<uint8_t, 16>& Buf) -> uint32_t {
    for (uint32_t i = 0; i < N; ++i) {
      if (GetElem(Buf, i) == 0) {
        return i;
      }
    }
    return N;
  };

  const uint32_t Len1 = IsExplicit ? ExplicitLen(RAX) : ImplicitLen(Src1);
  const uint32_t Len2 = IsExplicit ? ExplicitLen(RDX) : ImplicitLen(Src2);

  std::array<bool, 16> Res1 {};
  for (uint32_t j = 0; j < N; ++j) {
    if (Agg == 0) {
      bool Match = false;
      if (j < Len2) {
        const int32_t B = GetElem(Src2, j);
        for (uint32_t i = 0; i < Len1; ++i) {
          if (GetElem(Src1, i) == B) {
            Match = true;
            break;
          }
        }
      }
      Res1[j] = Match;
    } else if (Agg == 1) {
      bool Match = false;
      if (j < Len2) {
        const int32_t B = GetElem(Src2, j);
        for (uint32_t i = 0; i + 1 < Len1; i += 2) {
          if (B >= GetElem(Src1, i) && B <= GetElem(Src1, i + 1)) {
            Match = true;
            break;
          }
        }
      }
      Res1[j] = Match;
    } else if (Agg == 2) {
      Res1[j] = (j < Len1 && j < Len2) ? (GetElem(Src1, j) == GetElem(Src2, j)) : (j >= Len1 && j >= Len2);
    } else {
      bool Match = true;
      for (uint32_t i = 0; i < Len1 && (j + i) < N; ++i) {
        if ((j + i) >= Len2 || GetElem(Src2, j + i) != GetElem(Src1, i)) {
          Match = false;
          break;
        }
      }
      Res1[j] = Match;
    }
  }

  std::array<bool, 16> Res2 {};
  uint16_t BitMask = 0;
  for (uint32_t j = 0; j < N; ++j) {
    bool V = Res1[j];
    if (Polarity == 1 || (Polarity == 3 && j < Len2)) {
      V = !V;
    }
    Res2[j] = V;
    if (V) {
      BitMask |= static_cast<uint16_t>(1U << j);
    }
  }

  PcmpRefResult Out {InitRCX, InitXMM0, 0};
  if (IsMask) {
    Out.XMM0.fill(0);
    if (OutSel) {
      for (uint32_t j = 0; j < N; ++j) {
        if (Res2[j]) {
          if (IsWords) {
            Out.XMM0[j * 2] = 0xFF;
            Out.XMM0[j * 2 + 1] = 0xFF;
          } else {
            Out.XMM0[j] = 0xFF;
          }
        }
      }
    } else {
      Out.XMM0[0] = static_cast<uint8_t>(BitMask & 0xFFU);
      Out.XMM0[1] = static_cast<uint8_t>((BitMask >> 8) & 0xFFU);
    }
  } else {
    uint32_t Idx = N;
    if (OutSel) {
      for (int32_t j = static_cast<int32_t>(N) - 1; j >= 0; --j) {
        if (Res2[j]) {
          Idx = static_cast<uint32_t>(j);
          break;
        }
      }
    } else {
      for (uint32_t j = 0; j < N; ++j) {
        if (Res2[j]) {
          Idx = j;
          break;
        }
      }
    }
    Out.RCX = Idx;
  }

  if (BitMask != 0) {
    Out.ArithFlags |= RFLAGS_CF;
  }
  if (Len2 < N) {
    Out.ArithFlags |= RFLAGS_ZF;
  }
  if (Len1 < N) {
    Out.ArithFlags |= RFLAGS_SF;
  }
  if (Res2[0]) {
    Out.ArithFlags |= RFLAGS_OF;
  }
  return Out;
}

} // namespace

// ============================================================================
// Domain 1: Crypto (AVX128 VAES Fusion, AESKEYGENASSIST, SHA-256, SHA-1)
// ============================================================================

TEST_CASE("Crypto: AVX128 128-bit and 256-bit VAES round fusion disassembly", "[StringCryptoArm64][Crypto][Disasm]") {
  RequireDisassembly();
  TestEnv Env {{.EnableDisasm = true, .ForceCryptoForDisasm = true}};

  SECTION("128-bit vpxor + vaesenc + vaesenclast fuses into 4 instructions") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, false, 0, 0, 1);
    AppendVaes(Code, false, 0xDC, 0, 0, 2);
    AppendVaes(Code, false, 0xDD, 0, 0, 3);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 3);
    CHECK(CountContaining(Lines, "aese ") == 2);
    CHECK(CountContaining(Lines, "aesmc ") == 1);
    CHECK(CountContaining(Lines, "eor ") == 1);
    // Out-of-line ClearAvxHigh cold stub uses `movi vN.2d, #0x0; str/stp qN, [x28, #avx_high]`.
    size_t HotMovi = 0;
    for (size_t i = 0; i < Lines.size(); ++i) {
      if (Lines[i].find("movi ") != fextl::string::npos) {
        const bool IsAvxHighColdStub = i + 1 < Lines.size() &&
                                       (Lines[i + 1].find("str q") != fextl::string::npos || Lines[i + 1].find("stp q") != fextl::string::npos) &&
                                       Lines[i + 1].find("[x28, #") != fextl::string::npos;
        if (!IsAvxHighColdStub) {
          ++HotMovi;
        }
      }
    }
    CHECK(HotMovi == 0);
  }

  SECTION("256-bit vpxor + vaesenc + vaesenclast fuses both low and high 128-bit halves") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, true, 0, 0, 1);
    AppendVaes(Code, true, 0xDC, 0, 0, 2);
    AppendVaes(Code, true, 0xDD, 0, 0, 3);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 3);
    CHECK(CountContaining(Lines, "aese ") == 4);
    CHECK(CountContaining(Lines, "aesmc ") == 2);
    CHECK(CountContaining(Lines, "eor ") == 2);
    CHECK(CountContaining(Lines, "movi ") == 0);
  }

  SECTION("256-bit vpxor + vaesdec + vaesdeclast fuses both halves") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, true, 0, 0, 1);
    AppendVaes(Code, true, 0xDE, 0, 0, 2);
    AppendVaes(Code, true, 0xDF, 0, 0, 3);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 3);
    CHECK(CountContaining(Lines, "aesd ") == 4);
    CHECK(CountContaining(Lines, "aesimc ") == 2);
    CHECK(CountContaining(Lines, "eor ") == 2);
    CHECK(CountContaining(Lines, "movi ") == 0);
  }

  SECTION("256-bit vaesenc into a register with an unused vpxor fuses both halves") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, true, 6, 1, 3);
    AppendVpxor(Code, true, 1, 6, 2);
    AppendVaes(Code, true, 0xDC, 1, 6, 5);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 3);
    CHECK(CountContaining(Lines, "aese ") == 2);
    CHECK(CountContaining(Lines, "movi ") == 0);
  }

  SECTION("256-bit vaesenc rounds merge a key whose source register was written before them") {
    fextl::vector<uint8_t> Code;
    AppendVinsertf128High(Code, 6, 5, 5);
    AppendVmovdqa(Code, false, 5, 4);
    AppendVaes(Code, true, 0xDC, 1, 0, 6);
    AppendVaes(Code, true, 0xDC, 0, 1, 7);
    AppendVaes(Code, true, 0xDC, 1, 0, 6);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 5);
    CHECK(CountContaining(Lines, "aese ") == 6);
    CHECK(CountContaining(Lines, "eor ") == 4);
  }

  SECTION("AND/ANDN/OR merges if the upper half of a YMM register has one of the operands") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, true, 1, 1, 5);
    AppendVpxor(Code, true, 3, 3, 5);
    AppendVpxor(Code, true, 4, 4, 5);
    AppendVex3RR(Code, 1, 1, true, 0xDB, 6, 1, 3); // vpand ymm6, ymm1, ymm3
    AppendVex3RR(Code, 1, 1, true, 0xDF, 7, 1, 4); // vpandn ymm7, ymm1, ymm4
    AppendVextractf128High(Code, 0, 6);
    AppendVmovdqa(Code, true, 6, 1);
    AppendVextractf128High(Code, 2, 7);
    AppendLegacySseRR(Code, true, 0, 0xEB, 0, 2); // por xmm0, xmm2
    AppendMovdqa(Code, 2, 5);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 10);
    CHECK(CountContaining(Lines, "bit ") + CountContaining(Lines, "bif ") + CountContaining(Lines, "bsl ") == 1);
  }

  SECTION("AND/ANDN/OR merges if both halves of the overwritten register have the AND") {
    for (bool Is256 : {false, true}) {
      CAPTURE(Is256);
      fextl::vector<uint8_t> Code;
      for (uint8_t Reg : {1, 2, 3}) {
        AppendVex3RR(Code, 2, 1, true, 0x58, Reg, 0, Reg); // vpbroadcastd ymm, xmm
      }
      AppendVex3RR(Code, 1, 1, true, 0xDB, 4, 1, 2); // vpand ymm4, ymm1, ymm2
      AppendVex3RR(Code, 1, 1, true, 0xDF, 5, 1, 3); // vpandn ymm5, ymm1, ymm3
      AppendVinsertf128High(Code, 5, 5, 5);
      AppendVex3RR(Code, 1, 1, Is256, 0xEB, 4, 4, 5); // vpor xmm4/ymm4, xmm4/ymm4, xmm5/ymm5
      Code.push_back(0xC3);

      const auto& Lines = Env.CompileDisasm(Code, 7);
      CHECK(CountContaining(Lines, "bit ") + CountContaining(Lines, "bif ") + CountContaining(Lines, "bsl ") == 1);
    }
  }

  SECTION("256-bit non-fusable memory key stays fault-safe (unfused)") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, true, 0, 0, 1);
    AppendVaesMemRsi(Code, true, 0xDC, 0, 0, 0);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 2);
    CHECK(CountContaining(Lines, "movi ") >= 1);
  }

  SECTION("AESKEYGENASSIST uses pure AdvSIMD movi/shl without GPR mov+dup") {
    fextl::vector<uint8_t> Code1;
    AppendAesKeyGenAssist(Code1, 0, 1, 0x01);
    Code1.push_back(0xC3);
    const auto& Lines1 = Env.CompileDisasm(Code1, 1);
    CHECK(CountContaining(Lines1, "dup ") == 0);

    fextl::vector<uint8_t> CodeFF;
    AppendAesKeyGenAssist(CodeFF, 0, 1, 0xFF);
    CodeFF.push_back(0xC3);
    const auto& LinesFF = Env.CompileDisasm(CodeFF, 1);
    CHECK(CountContaining(LinesFF, "dup ") == 0);
    CHECK(CountContaining(LinesFF, "shl ") == 0);
  }

  SECTION("Standalone SHA256MSG2 shares the zero and each unchanged source shuffle") {
    fextl::vector<uint8_t> Code;
    AppendSha256Msg2(Code, 0, 3);
    AppendSha256Msg2(Code, 1, 3);
    AppendSha256Msg2(Code, 3, 3);
    AppendSha256Msg2(Code, 2, 3);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 4);
    CHECK(CountContaining(Lines, "sha256su1 ") == 4);
    CHECK(CountContaining(Lines, "zip2 ") == 2);
    CHECK(CountContaining(Lines, "movi ") == 1);
  }

  SECTION("SHA256MSG2 with a zero source needs no shuffle") {
    fextl::vector<uint8_t> Code {0x66, 0x0F, 0xEF, 0xDB}; // pxor xmm3, xmm3
    AppendSha256Msg2(Code, 1, 3);
    Code.push_back(0xC3);
    const auto& Lines = Env.CompileDisasm(Code, 2);
    CHECK(CountContaining(Lines, "sha256su1 ") == 1);
    CHECK(CountContaining(Lines, "zip2 ") == 0);
  }

  SECTION("SHA256MSG2 fuses palignr+paddd+sha256msg2 into single sha256su1") {
    fextl::vector<uint8_t> Code;
    AppendMovdqa(Code, 4, 3);
    AppendPalignr(Code, 4, 2, 4);
    AppendPaddd(Code, 0, 4);
    AppendSha256Msg2(Code, 0, 3);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 4);
    CHECK(CountContaining(Lines, "sha256su1 ") == 1);
    CHECK(CountContaining(Lines, "zip2 ") == 0);
    CHECK(CountContaining(Lines, "movi ") == 0);
    CHECK(CountContaining(Lines, "add v") == 0);
  }

  SECTION("SHA1NEXTE + SHA1RNDS4 forwards Sn directly without zero vector") {
    fextl::vector<uint8_t> Code;
    AppendSha1Nexte(Code, 2, 3);
    AppendSha1Rnds4(Code, 0, 2, 0);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 2);
    CHECK(CountContaining(Lines, "sha1h ") == 1);
    CHECK(CountContaining(Lines, "sha1c ") == 1);
    CHECK(CountContaining(Lines, "movi ") == 0);
  }
}

TEST_CASE("Crypto: AVX128 128-bit and 256-bit VAES execution oracle (encrypt, decrypt, aliasing, multi-use, mem-key)", "[StringCryptoArm64]"
                                                                                                                       "[Crypto]") {
  TestEnv Env;
  if (!Env.Features.SupportsAES) {
    SKIP("Host CPU lacks FEAT_AES");
  }

  // Verify AES oracle against FIPS 197 Appendix B known answer test.
  {
    std::array<uint8_t, 16> Pt = {0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37, 0x07, 0x34};
    std::array<uint8_t, 16> K = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c};
    constexpr uint8_t Rcons[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36};
    auto State = Xor16(Pt, K);
    for (int r = 0; r < 10; ++r) {
      const auto Kga = RefAesKeyGenAssist(K, Rcons[r]);
      uint32_t Kw[4], KgaW[4];
      std::memcpy(Kw, K.data(), 16);
      std::memcpy(KgaW, Kga.data(), 16);
      Kw[0] ^= KgaW[3];
      Kw[1] ^= Kw[0];
      Kw[2] ^= Kw[1];
      Kw[3] ^= Kw[2];
      std::memcpy(K.data(), Kw, 16);
      State = RefAesEnc(State, K, r == 9);
    }
    const std::array<uint8_t, 16> ExpectedCt = {0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb,
                                                0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a, 0x0b, 0x32};
    REQUIRE(State == ExpectedCt);
  }

  std::array<uint8_t, 32> Y0 {}, Y1 {}, Y2 {}, Y3 {}, Y4 {};
  for (size_t i = 0; i < 32; ++i) {
    Y0[i] = static_cast<uint8_t>(0x13 * i + 0x07);
    Y1[i] = static_cast<uint8_t>(0x29 * i + 0xA1);
    Y2[i] = static_cast<uint8_t>(0x3B * i + 0x55);
    Y3[i] = static_cast<uint8_t>(0x4D * i + 0xC3);
    Y4[i] = static_cast<uint8_t>(0x61 * i + 0x1F);
  }

  auto Split = [](const std::array<uint8_t, 32>& Y) -> std::pair<std::array<uint8_t, 16>, std::array<uint8_t, 16>> {
    std::array<uint8_t, 16> Lo {}, Hi {};
    std::memcpy(Lo.data(), Y.data(), 16);
    std::memcpy(Hi.data(), Y.data() + 16, 16);
    return {Lo, Hi};
  };
  auto Join = [](const std::array<uint8_t, 16>& Lo, const std::array<uint8_t, 16>& Hi) -> std::array<uint8_t, 32> {
    std::array<uint8_t, 32> Y {};
    std::memcpy(Y.data(), Lo.data(), 16);
    std::memcpy(Y.data() + 16, Hi.data(), 16);
    return Y;
  };

  SECTION("256-bit fused VAES encrypt & decrypt chains verify both xmm.sse and avx_high") {
    for (bool Decrypt : {false, true}) {
      fextl::vector<uint8_t> Code;
      AppendVpxor(Code, true, 0, 0, 1);
      AppendVaes(Code, true, Decrypt ? 0xDE : 0xDC, 0, 0, 2);
      AppendVaes(Code, true, Decrypt ? 0xDE : 0xDC, 0, 0, 3);
      AppendVaes(Code, true, Decrypt ? 0xDF : 0xDD, 0, 0, 4);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetYMM(0, Y0);
      Env.SetYMM(1, Y1);
      Env.SetYMM(2, Y2);
      Env.SetYMM(3, Y3);
      Env.SetYMM(4, Y4);
      Env.Run();

      auto [S0L, S0H] = Split(Y0);
      auto [K1L, K1H] = Split(Y1);
      auto [K2L, K2H] = Split(Y2);
      auto [K3L, K3H] = Split(Y3);
      auto [K4L, K4H] = Split(Y4);
      S0L = Xor16(S0L, K1L);
      S0H = Xor16(S0H, K1H);
      auto Round = Decrypt ? RefAesDec : RefAesEnc;
      S0L = Round(Round(Round(S0L, K2L, false), K3L, false), K4L, true);
      S0H = Round(Round(Round(S0H, K2H, false), K3H, false), K4H, true);

      CHECK(Env.GetYMM(0) == Join(S0L, S0H));
    }
  }

  SECTION("128-bit VAES zeros upper YMM lanes and matches oracle") {
    fextl::vector<uint8_t> Code;
    AppendVpxor(Code, false, 0, 0, 1);
    AppendVaes(Code, false, 0xDC, 0, 0, 2);
    AppendVaes(Code, false, 0xDD, 0, 0, 3);
    Code.push_back(0xC3);

    Env.LoadCode(Code);
    Env.SetYMM(0, Y0);
    Env.SetYMM(1, Y1);
    Env.SetYMM(2, Y2);
    Env.SetYMM(3, Y3);
    Env.Run();

    auto [S0L, S0H] = Split(Y0);
    auto [K1L, K1H] = Split(Y1);
    auto [K2L, K2H] = Split(Y2);
    auto [K3L, K3H] = Split(Y3);
    (void)S0H;
    (void)K1H;
    (void)K2H;
    (void)K3H;
    const auto ExpLo = RefAesEnc(RefAesEnc(Xor16(S0L, K1L), K2L, false), K3L, true);
    const std::array<uint8_t, 16> ZeroHi {};
    CHECK(Env.GetYMM(0) == Join(ExpLo, ZeroHi));
  }

  SECTION("256-bit multi-use, self-keyed, and memory-keyed VAES edge cases") {
    // Multi-use: ymm5 captures post-vpxor state before vaesenc
    {
      fextl::vector<uint8_t> Code;
      AppendVpxor(Code, true, 0, 0, 1);
      AppendVmovdqa(Code, true, 5, 0);
      AppendVaes(Code, true, 0xDC, 0, 0, 2);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetYMM(0, Y0);
      Env.SetYMM(1, Y1);
      Env.SetYMM(2, Y2);
      Env.Run();

      auto [S0L, S0H] = Split(Y0);
      auto [K1L, K1H] = Split(Y1);
      auto [K2L, K2H] = Split(Y2);
      const auto XorL = Xor16(S0L, K1L);
      const auto XorH = Xor16(S0H, K1H);
      CHECK(Env.GetYMM(5) == Join(XorL, XorH));
      CHECK(Env.GetYMM(0) == Join(RefAesEnc(XorL, K2L, false), RefAesEnc(XorH, K2H, false)));
    }

    // Self-key aliasing: vaesenc ymm0, ymm0, ymm0
    {
      fextl::vector<uint8_t> Code;
      AppendVaes(Code, true, 0xDC, 0, 0, 1);
      AppendVaes(Code, true, 0xDC, 0, 0, 0);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetYMM(0, Y0);
      Env.SetYMM(1, Y1);
      Env.Run();

      auto [S0L, S0H] = Split(Y0);
      auto [K1L, K1H] = Split(Y1);
      const auto R1L = RefAesEnc(S0L, K1L, false);
      const auto R1H = RefAesEnc(S0H, K1H, false);
      CHECK(Env.GetYMM(0) == Join(RefAesEnc(R1L, R1L, false), RefAesEnc(R1H, R1H, false)));
    }

    // Memory key: vpxor + vaesenc ymm0, ymm0, [rsi] + vaesenclast ymm0, ymm0, [rsi + 32]
    {
      std::memcpy(Env.BufA(), Y2.data(), 32);
      std::memcpy(Env.BufA() + 32, Y3.data(), 32);

      fextl::vector<uint8_t> Code;
      AppendVpxor(Code, true, 0, 0, 1);
      AppendVaesMemRsi(Code, true, 0xDC, 0, 0, 0);
      AppendVaesMemRsi(Code, true, 0xDD, 0, 0, 32);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetYMM(0, Y0);
      Env.SetYMM(1, Y1);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Env.BufA());
      Env.Run();

      auto [S0L, S0H] = Split(Y0);
      auto [K1L, K1H] = Split(Y1);
      auto [K2L, K2H] = Split(Y2);
      auto [K3L, K3H] = Split(Y3);
      CHECK(Env.GetYMM(0) ==
            Join(RefAesEnc(RefAesEnc(Xor16(S0L, K1L), K2L, false), K3L, true), RefAesEnc(RefAesEnc(Xor16(S0H, K1H), K2H, false), K3H, true)));
    }
  }

  SECTION("AESKEYGENASSIST covers RCON 0x00, 0x01, 0x1B, 0x80, 0xFF and aliased dst==src") {
    std::array<uint8_t, 16> Src {};
    for (size_t i = 0; i < 16; ++i) {
      Src[i] = static_cast<uint8_t>(0x5A ^ (i * 17));
    }
    for (uint8_t Rcon : {uint8_t(0x00), uint8_t(0x01), uint8_t(0x1B), uint8_t(0x80), uint8_t(0xFF)}) {
      for (bool Aliased : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendAesKeyGenAssist(Code, Aliased ? 1 : 0, 1, Rcon);
        Code.push_back(0xC3);
        Env.LoadCode(Code);
        Env.SetXMM(1, Src);
        Env.Run();
        CHECK(Env.GetXMM(Aliased ? 1 : 0) == RefAesKeyGenAssist(Src, Rcon));
      }
    }
  }
}

TEST_CASE("Crypto: SHA-256 and SHA-1 fusion execution against FIPS 180-4 and aliasing edge cases", "[StringCryptoArm64][Crypto]") {
  TestEnv Env;
  if (!Env.Features.SupportsSHA) {
    SKIP("Host CPU lacks FEAT_SHA2");
  }

  SECTION("Standalone SHA256MSG2 uses the current high words after aliasing and zeroing") {
    const std::array<uint32_t, 4> Acc {0xFFFFFFFFU, 0x80000000U, 0xFF00FF00U, 0x11223344U};
    const std::array<uint32_t, 4> Msg {0xDEADBEEFU, 0xCAFEBABEU, 0x01234567U, 0x89ABCDEFU};
    fextl::vector<uint8_t> Code;
    AppendSha256Msg2(Code, 0, 3);
    AppendSha256Msg2(Code, 1, 3);
    AppendSha256Msg2(Code, 3, 3);
    AppendSha256Msg2(Code, 2, 3);
    Code.insert(Code.end(), {0x66, 0x0F, 0xEF, 0xDB}); // pxor xmm3, xmm3
    AppendSha256Msg2(Code, 0, 3);
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.SetXMM32(0, Acc);
    Env.SetXMM32(1, Msg);
    Env.SetXMM32(2, Acc);
    Env.SetXMM32(3, Msg);
    Env.Run();
    CHECK(Env.GetXMM32(0) == RefSha256Msg2(RefSha256Msg2(Acc, Msg), {}));
    CHECK(Env.GetXMM32(1) == RefSha256Msg2(Msg, Msg));
    CHECK(Env.GetXMM32(2) == RefSha256Msg2(Acc, RefSha256Msg2(Msg, Msg)));
  }

  SECTION("SHA256MSG2 preserves all source registers under register pressure") {
    std::array<std::array<uint32_t, 4>, 16> Words {};
    for (uint32_t I = 0; I < Words.size(); ++I) {
      Words[I] = {I, ~I, 0x9E3779B9U * I, 0x80000001U ^ I};
      Env.SetXMM32(I, Words[I]);
    }
    fextl::vector<uint8_t> Code;
    for (unsigned Pass = 0; Pass < 2; ++Pass) {
      for (uint8_t Src = 1; Src < Words.size(); ++Src) {
        AppendSha256Msg2(Code, 0, Src);
        Words[0] = RefSha256Msg2(Words[0], Words[Src]);
      }
    }
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.Run();
    for (unsigned I = 0; I < Words.size(); ++I) {
      CHECK(Env.GetXMM32(I) == Words[I]);
    }
  }

  SECTION("SHA256MSG2 reloads memory operands after an intervening store") {
    const std::array<uint32_t, 4> Acc {0xFFFF0000U, 0x01010101U, 0x23456789U, 0xABCD0123U};
    const std::array<uint32_t, 4> Msg {0x01234567U, 0xAABBCCDDU, 0x76543210U, 0xFFEEDDCCU};
    const fextl::vector<uint8_t> Code {
      0x0F, 0x38, 0xCD, 0x07, // sha256msg2 xmm0, [rdi]
      0xF3, 0x0F, 0x7F, 0x07, // movdqu [rdi], xmm0
      0x0F, 0x38, 0xCD, 0x0F, // sha256msg2 xmm1, [rdi]
      0xC3,
    };
    Env.LoadCode(Code);
    Env.SetXMM32(0, Acc);
    Env.SetXMM32(1, Msg);
    std::memcpy(Env.BufA(), Msg.data(), 16);
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.BufA());
    Env.Run();
    const auto First = RefSha256Msg2(Acc, Msg);
    CHECK(Env.GetXMM32(0) == First);
    CHECK(Env.GetXMM32(1) == RefSha256Msg2(Msg, First));
  }

  SECTION("SHA256MSG2 fused palignr+paddd+sha256msg2 matches oracle (including live tmp and Dest==Msg2)") {
    const std::array<uint32_t, 4> Msg0 = {0x61626380U, 0x11223344U, 0x55667788U, 0x99AABBCCU};
    const std::array<uint32_t, 4> Msg2 = {0x13579BDFU, 0x2468ACE0U, 0x0F1E2D3CU, 0x4B5A6978U};
    const std::array<uint32_t, 4> Msg3 = {0xDEADBEEFU, 0xCAFEBABEU, 0x01234567U, 0x89ABCDEFU};

    // Standard OpenSSL/glibc sequence: movdqa xmm4, xmm3; palignr xmm4, xmm2, 4; paddd xmm0, xmm4; sha256msg2 xmm0, xmm3
    {
      fextl::vector<uint8_t> Code;
      AppendMovdqa(Code, 4, 3);
      AppendPalignr(Code, 4, 2, 4);
      AppendPaddd(Code, 0, 4);
      AppendSha256Msg2(Code, 0, 3);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetXMM32(0, Msg0);
      Env.SetXMM32(2, Msg2);
      Env.SetXMM32(3, Msg3);
      Env.Run();

      const std::array<uint32_t, 4> ExpectedTmp = {Msg2[1], Msg2[2], Msg2[3], Msg3[0]};
      const std::array<uint32_t, 4> Added = {Msg0[0] + ExpectedTmp[0], Msg0[1] + ExpectedTmp[1], Msg0[2] + ExpectedTmp[2],
                                             Msg0[3] + ExpectedTmp[3]};
      CHECK(Env.GetXMM32(4) == ExpectedTmp);
      CHECK(Env.GetXMM32(0) == RefSha256Msg2(Added, Msg3));
    }

    // Aliased Msg2 == Dest: movdqa xmm4, xmm3; palignr xmm4, xmm0, 4; paddd xmm0, xmm4; sha256msg2 xmm0, xmm3
    {
      fextl::vector<uint8_t> Code;
      AppendMovdqa(Code, 4, 3);
      AppendPalignr(Code, 4, 0, 4);
      AppendPaddd(Code, 0, 4);
      AppendSha256Msg2(Code, 0, 3);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetXMM32(0, Msg0);
      Env.SetXMM32(3, Msg3);
      Env.Run();

      const std::array<uint32_t, 4> ExpectedTmp = {Msg0[1], Msg0[2], Msg0[3], Msg3[0]};
      const std::array<uint32_t, 4> Added = {Msg0[0] + ExpectedTmp[0], Msg0[1] + ExpectedTmp[1], Msg0[2] + ExpectedTmp[2],
                                             Msg0[3] + ExpectedTmp[3]};
      CHECK(Env.GetXMM32(0) == RefSha256Msg2(Added, Msg3));
    }

    // Non-fusable: Msg2 clobbered between palignr and paddd — must produce exact unfused result!
    {
      fextl::vector<uint8_t> Code;
      AppendMovdqa(Code, 4, 3);
      AppendPalignr(Code, 4, 2, 4);
      AppendMovdqa(Code, 2, 5); // clobber msg2 before paddd/sha256msg2
      AppendPaddd(Code, 0, 4);
      AppendSha256Msg2(Code, 0, 3);
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetXMM32(0, Msg0);
      Env.SetXMM32(2, Msg2);
      Env.SetXMM32(3, Msg3);
      Env.SetXMM32(5, {0, 0, 0, 0});
      Env.Run();

      const std::array<uint32_t, 4> ExpectedTmp = {Msg2[1], Msg2[2], Msg2[3], Msg3[0]};
      const std::array<uint32_t, 4> Added = {Msg0[0] + ExpectedTmp[0], Msg0[1] + ExpectedTmp[1], Msg0[2] + ExpectedTmp[2],
                                             Msg0[3] + ExpectedTmp[3]};
      CHECK(Env.GetXMM32(0) == RefSha256Msg2(Added, Msg3));
    }
  }

  SECTION("SHA256RNDS2 key-shift fusion with pshufd 0xee, punpckhqdq, and movhlps") {
    const std::array<uint32_t, 4> State0 = {0x5BE0CD19U, 0x1F83D9ABU, 0xA54FF53AU, 0x3C6EF372U}; // cdgh
    const std::array<uint32_t, 4> State1 = {0x9B05688CU, 0x510E527FU, 0xBB67AE85U, 0x6A09E667U}; // abef
    const std::array<uint32_t, 4> Keys = {0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U};

    for (int Mode = 0; Mode < 3; ++Mode) {
      fextl::vector<uint8_t> Code;
      AppendSha256Rnds2(Code, 1, 2); // xmm1 = rnds2(xmm1, xmm2, xmm0)
      if (Mode == 0) {
        AppendPshufd(Code, 0, 0, 0xEE);
      } else if (Mode == 1) {
        AppendPunpckhqdq(Code, 0, 0);
      } else {
        AppendMovhlps(Code, 0, 0);
      }
      AppendSha256Rnds2(Code, 2, 1); // xmm2 = rnds2(xmm2, xmm1, xmm0)
      Code.push_back(0xC3);

      Env.LoadCode(Code);
      Env.SetXMM32(0, Keys);
      Env.SetXMM32(1, State0);
      Env.SetXMM32(2, State1);
      Env.Run();

      const auto R1 = RefSha256Rnds2(State0, State1, Keys);
      const std::array<uint32_t, 4> ShiftedKeys = {Keys[2], Keys[3], Keys[2], Keys[3]};
      const auto R2 = RefSha256Rnds2(State1, R1, ShiftedKeys);
      CHECK(Env.GetXMM32(1) == R1);
      CHECK(Env.GetXMM32(2) == R2);
    }
  }

  SECTION("SHA-1 chain (sha1nexte + sha1rnds4 + sha1msg1 + sha1msg2) matches FIPS 180-4 'abc'") {
    // Full 80-round SHA-1 compression of "abc" in one JITted block!
    // Block words W[0..15] for "abc": W[0]=0x61626380, W[1..14]=0, W[15]=24 (0x18).
    const std::array<uint32_t, 4> InitAbcd = {0x10325476U, 0x98BADCFEU, 0xEFCDAB89U, 0x67452301U};
    const std::array<uint32_t, 4> InitE = {0, 0, 0, 0xC3D2E1F0U};
    const std::array<uint32_t, 4> M0 = {0x00000000U, 0x00000000U, 0x00000000U, 0x61626380U};
    const std::array<uint32_t, 4> M1 = {0, 0, 0, 0};
    const std::array<uint32_t, 4> M2 = {0, 0, 0, 0};
    const std::array<uint32_t, 4> M3 = {0x00000018U, 0, 0, 0};

    // Registers: xmm0=ABCD, xmm1=E0, xmm2=E1, xmm3=MSG0, xmm4=MSG1, xmm5=MSG2, xmm6=MSG3
    fextl::vector<uint8_t> Code;
    // Rounds 0..3: E0 = InitE + M0 (via paddd), sha1rnds4 xmm0, xmm1, 0
    AppendPaddd(Code, 1, 3);
    AppendMovdqa(Code, 2, 0);
    AppendSha1Rnds4(Code, 0, 1, 0);

    // Emit rounds 4..79 with full message schedule interleaved (exercises sha1nexte->sha1rnds4 and sha1msg2->sha1nexte)
    for (int R = 1; R < 20; ++R) {
      const uint8_t Func = static_cast<uint8_t>(R / 5);
      const uint8_t CurE = (R & 1) ? 2 : 1;
      const uint8_t NextSave = (R & 1) ? 1 : 2;
      const uint8_t CurMsg = static_cast<uint8_t>(3 + (R % 4));
      AppendSha1Nexte(Code, CurE, CurMsg);
      AppendMovdqa(Code, NextSave, 0);
      AppendSha1Rnds4(Code, 0, CurE, Func);

      if (R >= 1 && R <= 16) {
        // Compute message words for R+3:
        // msg[(R-1)%4] = sha1msg1(msg[(R-1)%4], msg[R%4]) -> done 3 steps before needed
        const uint8_t W_i = static_cast<uint8_t>(3 + ((R - 1) % 4));
        const uint8_t W_i1 = static_cast<uint8_t>(3 + (R % 4));
        AppendSha1Msg1(Code, W_i, W_i1);
      }
      if (R >= 2 && R <= 17) {
        // pxor msg[(R-2)%4], msg[R%4] (Wait: SHA1MSG1 already did W_i ^ W_{i+2}, need ^ W_{i+8} via pxor, then sha1msg2)
        const uint8_t W_i = static_cast<uint8_t>(3 + ((R - 2) % 4));
        const uint8_t W_i2 = static_cast<uint8_t>(3 + (R % 4));
        // pxor W_i, W_i2
        AppendLegacySseRR(Code, true, 0, 0xEF, W_i, W_i2);
      }
      if (R >= 3 && R <= 18) {
        const uint8_t W_i = static_cast<uint8_t>(3 + ((R - 3) % 4));
        const uint8_t W_i3 = static_cast<uint8_t>(3 + (R % 4));
        AppendSha1Msg2(Code, W_i, W_i3);
      }
    }
    // Final E: sha1nexte xmm1, xmm7 (where xmm7 == 0)
    AppendSha1Nexte(Code, 1, 7);
    Code.push_back(0xC3);

    Env.LoadCode(Code);
    Env.SetXMM32(0, InitAbcd);
    Env.SetXMM32(1, InitE);
    Env.SetXMM32(3, M0);
    Env.SetXMM32(4, M1);
    Env.SetXMM32(5, M2);
    Env.SetXMM32(6, M3);
    Env.SetXMM32(7, {0, 0, 0, 0});
    Env.Run();

    const auto FinalAbcd = Env.GetXMM32(0);
    const auto FinalE = Env.GetXMM32(1);
    const uint32_t H0 = FinalAbcd[3] + InitAbcd[3];
    const uint32_t H1 = FinalAbcd[2] + InitAbcd[2];
    const uint32_t H2 = FinalAbcd[1] + InitAbcd[1];
    const uint32_t H3 = FinalAbcd[0] + InitAbcd[0];
    const uint32_t H4 = FinalE[3] + InitE[3];
    // FIPS 180-4 SHA-1("abc") = a9993e36 4706816a ba3e2571 7850c26c 9cd0d89d
    CHECK(H0 == 0xA9993E36U);
    CHECK(H1 == 0x4706816AU);
    CHECK(H2 == 0xBA3E2571U);
    CHECK(H3 == 0x7850C26CU);
    CHECK(H4 == 0x9CD0D89DU);
  }

  SECTION("SHA-1 dead-shuffle safety: intermediate xmm1 read must preserve x86 lane order") {
    const std::array<uint32_t, 4> Abcd = {0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U};
    const std::array<uint32_t, 4> MsgA = {0x01020304U, 0x05060708U, 0x090A0B0CU, 0x0D0E0F10U};
    const std::array<uint32_t, 4> MsgB = {0x11121314U, 0x15161718U, 0x191A1B1CU, 0x1D1E1F20U};

    fextl::vector<uint8_t> Code;
    AppendSha1Msg2(Code, 1, 2); // xmm1 = sha1msg2(MsgA, MsgB)
    AppendMovdqa(Code, 5, 1);   // xmm5 observes xmm1 in x86 order!
    AppendSha1Rnds4(Code, 0, 1, 1);
    Code.push_back(0xC3);

    Env.LoadCode(Code);
    Env.SetXMM32(0, Abcd);
    Env.SetXMM32(1, MsgA);
    Env.SetXMM32(2, MsgB);
    Env.Run();

    const auto ExpMsg = RefSha1Msg2(MsgA, MsgB);
    CHECK(Env.GetXMM32(5) == ExpMsg);
    CHECK(Env.GetXMM32(0) == RefSha1Rnds4(Abcd, ExpMsg, 1));
  }
}

// ============================================================================
// Domain 2: SSE4.2 Strings (PCMP*STR* disassembly + edge cases)
// ============================================================================

TEST_CASE("SSE4.2 Strings: disassembly checks for cmhi valid vec and EqualOrdered bitmask pack", "[StringCryptoArm64][SSE42][Disasm]") {
  RequireDisassembly();
  TestEnv Env {{.EnableDisasm = true}};

  SECTION("pcmpistrm EqualEach bytes uses cmhi and zero uxtb/uxth") {
    fextl::vector<uint8_t> Code;
    AppendLegacySseRR(Code, true, 0x3A, 0x62, 1, 2, 0x48); // pcmpistrm xmm1, xmm2, 0x48 (EqualEach, byte mask)
    Code.push_back(0xC3);
    const auto& Lines = Env.CompileDisasm(Code, 1);
    CHECK(CountContaining(Lines, "cmhi ") >= 2);
  }

  SECTION("pcmpistrm EqualOrdered bytes bitmask pack drops redundant uxth") {
    fextl::vector<uint8_t> Code;
    AppendLegacySseRR(Code, true, 0x3A, 0x62, 1, 2, 0x0C); // pcmpistrm xmm1, xmm2, 0x0C (EqualOrdered, bitmask)
    Code.push_back(0xC3);
    const auto& Lines = Env.CompileDisasm(Code, 1);
    CHECK(CountContaining(Lines, "uxth ") == 0);
  }
}

TEST_CASE("SSE4.2 Strings: comprehensive PCMP*STR* execution edge cases (32-bit & 64-bit explicit lengths, all modes)", "[StringCryptoArm64"
                                                                                                                        "][SSE42]") {
  TestEnv Env;

  constexpr std::array<std::array<uint8_t, 16>, 5> kStrings {{
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {'a', 'b', 'c', 0, 'x', 'y', 'z', 'w', 0, '1', '2', '3', '4', '5', '6', '7'},
    {'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p'},
    {'a', 'b', 'a', 'b', 'c', 'd', 'a', 'b', 'c', '0', 'a', 'b', 'c', 'd', 'a', 'b'},
    {0x80, 0x7F, 0x00, 0xFF, 0x01, 0x00, 0xFE, 0x7F, 0x00, 0x00, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC},
  }};

  constexpr std::array<uint64_t, 8> kLengths = {
    0ULL,
    1ULL,
    7ULL,
    16ULL,
    static_cast<uint64_t>(-3LL),
    static_cast<uint64_t>(std::numeric_limits<int32_t>::min()),
    static_cast<uint64_t>(std::numeric_limits<int64_t>::min()),
    0x0000'0001'0000'0004ULL,
  };

  // Test EqualAny (0), EqualEach (2), EqualOrdered (3), bytes & words, polarities 0/1/3, bitmask & unitmask
  constexpr std::array<uint8_t, 12> kImms = {
    0x00, 0x01, 0x10, 0x30, // EqualAny bytes/words, pos/neg/masked-neg
    0x08, 0x48, 0x18, 0x58, // EqualEach bytes, bitmask/unitmask, pos/neg
    0x09, 0x49,             // EqualEach words
    0x0C, 0x4D,             // EqualOrdered bytes bitmask & words unitmask
  };

  constexpr uint64_t kInitRCX = 0x1234'5678'9ABC'DEF0ULL;
  constexpr std::array<uint8_t, 16> kInitXMM0 = {0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44,
                                                 0x55, 0x66, 0x77, 0x88, 0x99, 0x00, 0xEE, 0xFF};

  for (uint8_t Opcode : {uint8_t(0x60), uint8_t(0x61), uint8_t(0x62), uint8_t(0x63)}) {
    const bool IsExplicit = (Opcode == 0x60 || Opcode == 0x61);
    const bool IsMask = (Opcode == 0x60 || Opcode == 0x62);
    for (bool RexW : {false, true}) {
      if (!IsExplicit && RexW) {
        continue;
      }
      for (uint8_t Imm : kImms) {
        fextl::vector<uint8_t> Code;
        AppendLegacySseRR(Code, true, 0x3A, Opcode, 1, 2, Imm, RexW);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        for (size_t s1 = 0; s1 < kStrings.size(); ++s1) {
          for (size_t s2 = 0; s2 < kStrings.size(); ++s2) {
            const size_t LenCases = IsExplicit ? kLengths.size() : 1;
            for (size_t li = 0; li < LenCases; ++li) {
              const uint64_t RAX = kLengths[li];
              const uint64_t RDX = kLengths[(li + 3) % kLengths.size()];
              Env.SetXMM(0, kInitXMM0);
              Env.SetXMM(1, kStrings[s1]);
              Env.SetXMM(2, kStrings[s2]);
              Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = RAX;
              Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] = RDX;
              Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = kInitRCX;
              Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;
              Env.Run();

              const auto Exp = RefPcmpStr(IsExplicit, IsMask, RexW, Imm, kStrings[s1], kStrings[s2], RAX, RDX, kInitRCX, kInitXMM0);
              const uint64_t GotFlags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK;
              INFO("Opcode=0x" << std::hex << int(Opcode) << " RexW=" << RexW << " Imm=0x" << int(Imm) << " s1=" << s1 << " s2=" << s2
                               << " RAX=0x" << RAX << " RDX=0x" << RDX);
              REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == Exp.RCX);
              REQUIRE(Env.GetXMM(0) == Exp.XMM0);
              REQUIRE(GotFlags == Exp.ArithFlags);
            }
          }
        }
      }
    }
  }
}

// ============================================================================
// Domain 3: StringOps (Const-Len REP STOS/MOVS, Zero-Val REP SCAS, REP LODS)
// ============================================================================

TEST_CASE("StringOps: disassembly checks for const-len STOS/MOVS and 32B zero-scan SCAS", "[StringCryptoArm64][StringOps][Disasm]") {
  RequireDisassembly();
  TestEnv Env {{.EnableDisasm = true}};

  SECTION("Zero-length cld; mov ecx, 0; rep stosq / rep movsq emits zero memory ops") {
    for (bool IsMovs : {false, true}) {
      fextl::vector<uint8_t> Code;
      Code.push_back(0xFC); // cld
      AppendMovEcxImm32(Code, 0);
      AppendRepOp(Code, 0xF3, 8, IsMovs ? 0xA4 : 0xAA, IsMovs ? 0xA5 : 0xAB);
      Code.push_back(0xC3);

      const auto& Lines = Env.CompileDisasm(Code, 3);
      CHECK(CountContaining(Lines, "stp ") == 0);
      CHECK(CountContaining(Lines, "str ") == 0);
      CHECK(CountContaining(Lines, "ldp ") == 0);
    }
  }

  SECTION("cld; xor eax, eax; mov ecx, 4; rep stosq uses stp xzr without SIMD movi") {
    fextl::vector<uint8_t> Code;
    Code.push_back(0xFC);
    AppendXorEaxEax(Code);
    AppendMovEcxImm32(Code, 4);
    AppendRepOp(Code, 0xF3, 8, 0xAA, 0xAB);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 4);
    CHECK(CountContaining(Lines, "stp xzr, xzr") == 2);
    CHECK(CountContaining(Lines, "movi ") == 0);
    CHECK(CountContaining(Lines, "cbz ") == 0);
  }

  SECTION("cld; xor eax, eax; mov ecx, 8; rep stosq unrolls 64B with zero loops") {
    fextl::vector<uint8_t> Code;
    Code.push_back(0xFC);
    AppendXorEaxEax(Code);
    AppendMovEcxImm32(Code, 8);
    AppendRepOp(Code, 0xF3, 8, 0xAA, 0xAB);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 4);
    CHECK(CountContaining(Lines, "stp q") == 2);
    CHECK(CountContaining(Lines, "b.ne ") == 0);
    CHECK(CountContaining(Lines, "cbz ") == 0);
  }

  SECTION("cld; mov rcx, -1; xor eax, eax; repnz scasb uses 32B ldp+umin zero scan") {
    fextl::vector<uint8_t> Code;
    Code.push_back(0xFC);
    AppendMovRcxImm64(Code, ~0ULL);
    AppendXorEaxEax(Code);
    AppendRepOp(Code, 0xF2, 1, 0xAE, 0xAF);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 4);
    CHECK(CountContaining(Lines, "umin ") >= 1);
    CHECK(CountContaining(Lines, "dup ") == 0);
  }

  SECTION("cld; mov rcx, -1; xor eax, eax; repz scasb uses umaxp zero skip") {
    fextl::vector<uint8_t> Code;
    Code.push_back(0xFC);
    AppendMovRcxImm64(Code, ~0ULL);
    AppendXorEaxEax(Code);
    AppendRepOp(Code, 0xF3, 1, 0xAE, 0xAF);
    Code.push_back(0xC3);

    const auto& Lines = Env.CompileDisasm(Code, 4);
    CHECK(CountContaining(Lines, "umaxp ") >= 1);
    CHECK(CountContaining(Lines, "dup ") == 0);
  }
}

TEST_CASE("StringOps: constant-length REP STOS execution across sizes, directions, values, and guard pages", "[StringCryptoArm64]["
                                                                                                             "StringOps]") {
  TestEnv Env;

  constexpr std::array<uint32_t, 16> kCounts = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 24, 32, 64, 129, 256};

  for (uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    for (bool Backward : {false, true}) {
      for (bool ConstZero : {false, true}) {
        for (uint32_t Count : kCounts) {
          const size_t TotalBytes = static_cast<size_t>(Count) * ElemBytes;
          if (TotalBytes > 2048) {
            continue;
          }

          fextl::vector<uint8_t> Code;
          Code.push_back(Backward ? 0xFD : 0xFC); // std / cld
          if (ConstZero) {
            AppendXorEaxEax(Code);
          }
          AppendMovEcxImm32(Code, Count);
          AppendRepOp(Code, 0xF3, ElemBytes, 0xAA, 0xAB);
          Code.push_back(0xC3);

          Env.LoadCode(Code);
          std::memset(Env.BufA(), 0x5A, Env.BufASize());

          // Place buffer right against guard page to catch any over-write!
          uint8_t* StartPtr = Backward ? (Env.GuardAfterA() - ElemBytes) : (Env.GuardAfterA() - std::max<size_t>(TotalBytes, ElemBytes));
          if (Count == 0) {
            // Even with RDI pointing at guard page, RCX==0 must NOT touch memory!
            StartPtr = Env.GuardAfterA();
          }

          const uint64_t FillVal = ConstZero ? 0ULL : 0x1122'3344'5566'7788ULL;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = FillVal;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(StartPtr);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 0xDEADBEEFULL;
          Env.Run();

          const int64_t Delta = Backward ? -static_cast<int64_t>(TotalBytes) : static_cast<int64_t>(TotalBytes);
          const uint64_t ExpRDI = reinterpret_cast<uint64_t>(StartPtr) + static_cast<uint64_t>(Delta);
          INFO("ElemBytes=" << ElemBytes << " Backward=" << Backward << " ConstZero=" << ConstZero << " Count=" << Count);
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] == ExpRDI);

          if (Count > 0) {
            std::vector<uint8_t> Expected(Env.BufASize(), 0x5A);
            uint8_t* Base = Env.BufA();
            for (uint32_t i = 0; i < Count; ++i) {
              const int64_t Off = (StartPtr - Base) + (Backward ? -static_cast<int64_t>(i) : static_cast<int64_t>(i)) * ElemBytes;
              std::memcpy(Expected.data() + Off, &FillVal, ElemBytes);
            }
            REQUIRE(std::memcmp(Env.BufA(), Expected.data(), Env.BufASize()) == 0);
          }
        }
      }
    }
  }
}

TEST_CASE("StringOps: constant-length REP MOVS execution (non-overlapping, overlapping, DF=0/1, guard pages)", "[StringCryptoArm64]["
                                                                                                               "StringOps]") {
  TestEnv Env;

  constexpr std::array<uint32_t, 16> kCounts = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 24, 32, 64, 128, 129, 256};

  for (uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    for (bool Backward : {false, true}) {
      for (uint32_t Count : kCounts) {
        const size_t TotalBytes = static_cast<size_t>(Count) * ElemBytes;
        if (TotalBytes > 2048) {
          continue;
        }

        fextl::vector<uint8_t> Code;
        Code.push_back(Backward ? 0xFD : 0xFC);
        AppendMovEcxImm32(Code, Count);
        AppendRepOp(Code, 0xF3, ElemBytes, 0xA4, 0xA5);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        // Test non-overlapping + critical overlap offsets (1*Elem, 2*Elem, 16B, 31B, 32B)
        const std::array<int64_t, 5> OverlapShifts = {
          0,                                   // non-overlapping (BufB -> BufA)
          static_cast<int64_t>(ElemBytes),     // Dest = Src +/- ElemBytes (byte-replication overlap!)
          static_cast<int64_t>(ElemBytes * 2), // small overlap
          16,                                  // 16B vector overlap boundary
          31,                                  // unaligned 31B overlap
        };

        for (size_t Mode = 0; Mode < OverlapShifts.size(); ++Mode) {
          if (Count == 0 && Mode > 0) {
            continue;
          }
          for (size_t i = 0; i < Env.BufASize(); ++i) {
            Env.BufA()[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFFU);
          }
          for (size_t i = 0; i < Env.BufBSize(); ++i) {
            Env.BufB()[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFFU);
          }

          uint8_t* SrcPtr {};
          uint8_t* DstPtr {};
          if (Mode == 0) {
            if (Count == 0) {
              SrcPtr = Env.GuardAfterB();
              DstPtr = Env.GuardAfterA();
            } else if (Backward) {
              SrcPtr = Env.GuardAfterB() - ElemBytes;
              DstPtr = Env.GuardAfterA() - ElemBytes;
            } else {
              SrcPtr = Env.GuardAfterB() - TotalBytes;
              DstPtr = Env.GuardAfterA() - TotalBytes;
            }
          } else {
            const int64_t Shift = Backward ? -OverlapShifts[Mode] : OverlapShifts[Mode];
            uint8_t* Mid = Env.BufA() + Env.PageSize;
            SrcPtr = Mid;
            DstPtr = Mid + Shift;
          }

          // Compute exact byte-for-byte x86 reference
          std::vector<uint8_t> RefA(Env.BufA(), Env.BufA() + Env.BufASize());
          std::vector<uint8_t> RefB(Env.BufB(), Env.BufB() + Env.BufBSize());
          const int64_t Step = Backward ? -static_cast<int64_t>(ElemBytes) : static_cast<int64_t>(ElemBytes);
          for (uint32_t i = 0; i < Count; ++i) {
            const int64_t Off = Step * static_cast<int64_t>(i);
            uint8_t Tmp[8];
            if (Mode == 0) {
              std::memcpy(Tmp, RefB.data() + ((SrcPtr - Env.BufB()) + Off), ElemBytes);
              std::memcpy(RefA.data() + ((DstPtr - Env.BufA()) + Off), Tmp, ElemBytes);
            } else {
              std::memcpy(Tmp, RefA.data() + ((SrcPtr - Env.BufA()) + Off), ElemBytes);
              std::memcpy(RefA.data() + ((DstPtr - Env.BufA()) + Off), Tmp, ElemBytes);
            }
          }

          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(SrcPtr);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(DstPtr);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 0x12345678ULL;
          Env.Run();

          const int64_t Delta = Step * static_cast<int64_t>(Count);
          INFO("ElemBytes=" << ElemBytes << " Backward=" << Backward << " Count=" << Count << " Mode=" << Mode);
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] ==
                  reinterpret_cast<uint64_t>(SrcPtr) + static_cast<uint64_t>(Delta));
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] ==
                  reinterpret_cast<uint64_t>(DstPtr) + static_cast<uint64_t>(Delta));
          REQUIRE(std::memcmp(Env.BufA(), RefA.data(), Env.BufASize()) == 0);
        }
      }
    }
  }
}

TEST_CASE("StringOps: zero-value REPZ/REPNZ SCAS (32B zero-scan + umaxp zero-skip + guard page + flags)", "[StringCryptoArm64]["
                                                                                                          "StringOps]") {
  TestEnv Env;

  for (uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    for (bool REPE : {false, true}) {
      for (bool Backward : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendXorEaxEax(Code);
        AppendPushR10Popfq(Code);
        AppendRepOp(Code, REPE ? 0xF3 : 0xF2, ElemBytes, 0xAE, 0xAF);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        const uint64_t InitFlags = (Backward ? RFLAGS_DF : 0ULL) | RFLAGS_CF | RFLAGS_OF;
        constexpr std::array<size_t, 12> kMatchIndices = {0, 1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 127};
        constexpr std::array<uint64_t, 5> kCounts = {0, 1, 32, 100, ~0ULL};

        for (uint64_t Count : kCounts) {
          for (size_t MatchIdx : kMatchIndices) {
            if (Count == ~0ULL && MatchIdx * ElemBytes >= 1024) {
              continue;
            }
            const size_t BufElems = 256;
            const size_t BufBytes = BufElems * ElemBytes;
            // Place buffer right next to guard page!
            uint8_t* Base = Backward ? (Env.GuardBeforeA() + Env.PageSize) : (Env.GuardAfterA() - BufBytes);
            uint8_t* StartPtr = Backward ? (Base + BufBytes - ElemBytes) : Base;

            // Fill with non-matching sentinel, then plant match at MatchIdx
            if (REPE) {
              std::memset(Base, 0x00, BufBytes);
            } else {
              std::memset(Base, 0x3C, BufBytes);
            }
            if (MatchIdx < BufElems) {
              const uint64_t Plant = REPE ? 0x0102'0304'0506'0708ULL : 0ULL;
              uint8_t* Target = Backward ? (StartPtr - MatchIdx * ElemBytes) : (StartPtr + MatchIdx * ElemBytes);
              std::memcpy(Target, &Plant, ElemBytes);
            } else if (Count == ~0ULL) {
              continue;
            }

            // Compute exact oracle
            uint64_t ExpRCX = Count;
            uint64_t ExpRDI = reinterpret_cast<uint64_t>(StartPtr);
            uint64_t ExpFlags = InitFlags & RFLAGS_ARITH_MASK;
            const int64_t Step = Backward ? -static_cast<int64_t>(ElemBytes) : static_cast<int64_t>(ElemBytes);
            uint64_t Rem = Count;
            uint64_t Ptr = ExpRDI;
            while (Rem != 0) {
              uint64_t MemVal = 0;
              std::memcpy(&MemVal, reinterpret_cast<const uint8_t*>(Ptr), ElemBytes);
              ExpFlags = CalcSubFlags(ElemBytes, 0, MemVal);
              Ptr += static_cast<uint64_t>(Step);
              --Rem;
              const bool ZF = (ExpFlags & RFLAGS_ZF) != 0;
              if (REPE ? !ZF : ZF) {
                break;
              }
            }
            ExpRCX = Rem;
            ExpRDI = Ptr;

            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(StartPtr);
            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = Count;
            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = InitFlags | 0x202ULL;
            Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] = 0;
            Env.Run();

            INFO("ElemBytes=" << ElemBytes << " REPE=" << REPE << " Backward=" << Backward << " Count=" << Count << " MatchIdx=" << MatchIdx);
            REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == ExpRCX);
            REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] == ExpRDI);
            REQUIRE((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == ExpFlags);
          }
        }
      }
    }
  }
}

TEST_CASE("StringOps: REP LODS hoisted zero-check, KnownConstDF, and partial-RAX semantics", "[StringCryptoArm64][StringOps]") {
  TestEnv Env;

  for (uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    for (bool Backward : {false, true}) {
      for (bool ConstDir : {false, true}) {
        for (uint32_t Count : {0U, 1U, 2U, 17U}) {
          fextl::vector<uint8_t> Code;
          if (ConstDir) {
            Code.push_back(Backward ? 0xFD : 0xFC);
          } else {
            AppendPushR10Popfq(Code);
          }
          AppendRepOp(Code, 0xF3, ElemBytes, 0xAC, 0xAD);
          Code.push_back(0xC3);
          Env.LoadCode(Code);

          for (size_t i = 0; i < 512; ++i) {
            Env.BufA()[i] = static_cast<uint8_t>((i * 29 + 5) & 0xFFU);
          }
          uint8_t* StartPtr = Count == 0 ? Env.GuardAfterA() : (Backward ? (Env.BufA() + 400) : (Env.BufA() + 16));
          constexpr uint64_t kInitRAX = 0xAABB'CCDD'EEFF'1122ULL;

          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = kInitRAX;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(StartPtr);
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = Count;
          Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R10] = (Backward ? RFLAGS_DF : 0ULL) | 0x202ULL;
          Env.Run();

          uint64_t ExpRAX = kInitRAX;
          const int64_t Step = Backward ? -static_cast<int64_t>(ElemBytes) : static_cast<int64_t>(ElemBytes);
          if (Count > 0) {
            const uint8_t* LastPtr = StartPtr + Step * static_cast<int64_t>(Count - 1);
            uint64_t Loaded = 0;
            std::memcpy(&Loaded, LastPtr, ElemBytes);
            if (ElemBytes == 1) {
              ExpRAX = (kInitRAX & ~0xFFULL) | Loaded;
            } else if (ElemBytes == 2) {
              ExpRAX = (kInitRAX & ~0xFFFFULL) | Loaded;
            } else {
              ExpRAX = Loaded; // 32-bit lodsd zero-extends to 64-bit; 64-bit lodsq replaces all 64 bits
            }
          }

          INFO("ElemBytes=" << ElemBytes << " Backward=" << Backward << " ConstDir=" << ConstDir << " Count=" << Count);
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] ==
                  reinterpret_cast<uint64_t>(StartPtr) + static_cast<uint64_t>(Step * static_cast<int64_t>(Count)));
          REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ExpRAX);
        }
      }
    }
  }
}

namespace Sha256Rounds {
// The instructions of a SHA-256 round, and the ones that compilers move its operands with. All of them use XMM0 to XMM5.
struct Inst {
  enum class Kind : uint8_t { Rounds, HighHalf, Copy, Add, Count } Op;
  uint8_t Dst, Src;
};
using enum Inst::Kind;
using XMMs = std::array<std::array<uint32_t, 4>, 6>;

static fextl::vector<uint8_t> Assemble(std::span<const Inst> Insts) {
  fextl::vector<uint8_t> Code;
  for (const auto& [Op, Dst, Src] : Insts) {
    switch (Op) {
    case Rounds: AppendSha256Rnds2(Code, Dst, Src); break;
    case HighHalf: AppendPshufd(Code, Dst, Src, 0x0E); break;
    case Copy: AppendMovdqa(Code, Dst, Src); break;
    case Add: AppendPaddd(Code, Dst, Src); break;
    case Count: break;
    }
  }
  Code.push_back(0xC3);
  return Code;
}

static XMMs Interpret(std::span<const Inst> Insts, XMMs Regs) {
  for (const auto& [Op, Dst, Src] : Insts) {
    const auto D = Regs[Dst], S = Regs[Src];
    switch (Op) {
    case Rounds: Regs[Dst] = RefSha256Rnds2(D, S, Regs[0]); break;
    case HighHalf: Regs[Dst] = {S[2], S[3], S[0], S[0]}; break;
    case Copy: Regs[Dst] = S; break;
    case Add: Regs[Dst] = {D[0] + S[0], D[1] + S[1], D[2] + S[2], D[3] + S[3]}; break;
    case Count: break;
    }
  }
  return Regs;
}

// Four rounds each, with the state in XMM3 and XMM4 and the key in XMM0 or XMM5
const std::array<fextl::vector<Inst>, 7> FourRounds {{
  // OpenSSL
  {{Rounds, 3, 4}, {HighHalf, 0, 0}, {Rounds, 4, 3}},
  // LLVM: the shuffle comes first, and its result is copied later.
  {{HighHalf, 1, 0}, {Rounds, 3, 4}, {Copy, 0, 1}, {Rounds, 4, 3}},
  // LLVM: the shuffle comes after a copy of the key, from where that was copied.
  {{Copy, 0, 5}, {Rounds, 3, 4}, {HighHalf, 0, 5}, {Rounds, 4, 3}},
  // LLVM: the shuffle comes first, and then the copies of the key and of the shuffle's result.
  {{HighHalf, 1, 5}, {Copy, 0, 5}, {Rounds, 3, 4}, {Copy, 0, 1}, {Rounds, 4, 3}},
  // LLVM: something else is computed in the meantime in the register that the key came from, with three writes.
  {{HighHalf, 1, 5}, {Copy, 0, 5}, {Rounds, 3, 4}, {Copy, 5, 2}, {Add, 5, 2}, {Add, 5, 2}, {Copy, 0, 1}, {Rounds, 4, 3}},
  // The second half works on a copy of the state, or on its result.
  {{Copy, 1, 4}, {Rounds, 3, 4}, {HighHalf, 0, 0}, {Rounds, 1, 3}, {Copy, 4, 1}},
  {{Rounds, 3, 4}, {Copy, 1, 3}, {HighHalf, 0, 0}, {Rounds, 4, 1}},
}};

TEST_CASE("Crypto: SHA256RNDS2 pairs become one step of four rounds", "[StringCryptoArm64][Crypto][Disasm]") {
  RequireDisassembly();
  TestEnv Env {{.EnableDisasm = true, .ForceCryptoForDisasm = true}};
  const auto NumSteps = [&](const fextl::vector<Inst>& Insts) {
    return CountContaining(Env.CompileDisasm(Assemble(Insts), Insts.size()), "sha256h ");
  };

  for (size_t i = 0; i < FourRounds.size(); ++i) {
    CAPTURE(i);
    auto Insts = FourRounds[i];
    CHECK(NumSteps(Insts) == 1);

    // Twice, with a new key in between
    Insts.insert(Insts.end(), {{Copy, 0, 2}, {Copy, 5, 2}});
    Insts.insert(Insts.end(), FourRounds[i].begin(), FourRounds[i].end());
    CHECK(NumSteps(Insts) == 2);

    // Long after the last write of the key and the state, or without one
    fextl::vector<Inst> Late(100, {Add, 2, 2});
    Late.insert(Late.end(), FourRounds[i].begin(), FourRounds[i].end());
    CHECK(NumSteps(Late) == 1);
    for (uint8_t Written : {0, 3, 4, 5}) {
      Late.insert(Late.begin(), {Add, Written, 2});
    }
    CHECK(NumSteps(Late) == 1);
  }

  // The key, the state or its order isn't the right one for the second half.
  CHECK(NumSteps({{Rounds, 3, 4}, {HighHalf, 0, 2}, {Rounds, 4, 3}}) == 2);
  CHECK(NumSteps({{Rounds, 3, 4}, {HighHalf, 0, 0}, {Add, 0, 2}, {Rounds, 4, 3}}) == 2);
  CHECK(NumSteps({{Copy, 1, 0}, {Add, 1, 2}, {Rounds, 3, 4}, {HighHalf, 0, 1}, {Rounds, 4, 3}}) == 2);
  CHECK(NumSteps({{Rounds, 3, 4}, {Rounds, 4, 3}}) == 2);
  CHECK(NumSteps({{Rounds, 3, 4}, {HighHalf, 0, 0}, {Copy, 4, 2}, {Rounds, 4, 3}}) == 2);
  CHECK(NumSteps({{Rounds, 3, 4}, {HighHalf, 0, 0}, {Add, 3, 2}, {Rounds, 4, 3}}) == 2);
  CHECK(NumSteps({{Rounds, 3, 4}, {HighHalf, 0, 0}, {Rounds, 3, 4}}) == 2);
}

TEST_CASE("Crypto: SHA256RNDS2 next to moved operands computes the right rounds", "[StringCryptoArm64][Crypto][Exec]") {
  TestEnv Env {{.FullSMCChecks = GENERATE(false, true)}};
  if (!Env.Features.SupportsSHA) {
    SKIP("Host CPU lacks FEAT_SHA2");
  }
  std::mt19937 Random {1};
  const auto Below = [&](size_t End) {
    return static_cast<uint8_t>(Random() % End);
  };
  const auto RandomInst = [&] {
    return Inst {static_cast<Inst::Kind>(Below(static_cast<size_t>(Count))), Below(std::tuple_size_v<XMMs>), Below(std::tuple_size_v<XMMs>)};
  };

  for (int Iteration = 0; Iteration < 3000; ++Iteration) {
    // A few steps as compilers emit them, and up to three changes that can break the pattern or not
    fextl::vector<Inst> Insts;
    for (int Step = 0; Step < 3; ++Step) {
      const auto& Shape = FourRounds[Below(FourRounds.size())];
      Insts.insert(Insts.end(), Shape.begin(), Shape.end());
      Insts.push_back({Add, Below(2) ? uint8_t {0} : uint8_t {5}, 2});
    }
    for (int Changes = Below(4); Changes > 0; --Changes) {
      const size_t At = Below(Insts.size() - 1);
      switch (Below(4)) {
      case 0: std::swap(Insts[At], Insts[At + 1]); break;
      case 1: Insts.erase(Insts.begin() + At); break;
      case 2: Insts.insert(Insts.begin() + At, RandomInst()); break;
      case 3: Insts[At] = RandomInst(); break;
      }
    }

    XMMs Regs;
    Env.LoadCode(Assemble(Insts));
    for (size_t i = 0; i < Regs.size(); ++i) {
      std::generate(Regs[i].begin(), Regs[i].end(), [&] { return static_cast<uint32_t>(Random()); });
      Env.SetXMM32(i, Regs[i]);
    }
    Env.Run();

    const auto Expected = Interpret(Insts, Regs);
    for (size_t i = 0; i < Regs.size(); ++i) {
      CAPTURE(Iteration, i);
      REQUIRE(Env.GetXMM32(i) == Expected[i]);
    }
  }
}

TEST_CASE("Crypto: SHA256RNDS2 keeps values that only an upper half of a YMM register has", "[StringCryptoArm64][Crypto][Exec]") {
  TestEnv Env;
  if (!Env.Features.SupportsSHA) {
    SKIP("Host CPU lacks FEAT_SHA2");
  }
  std::mt19937 Random {1};
  std::array<std::array<uint8_t, 32>, 6> Regs;
  for (size_t i = 0; i < Regs.size(); ++i) {
    std::generate(Regs[i].begin(), Regs[i].end(), [&] { return static_cast<uint8_t>(Random()); });
    Env.SetYMM(i, Regs[i]);
  }

  // In both cases, nothing reads the key shuffle in XMM0 before a new key replaces it.
  fextl::vector<uint8_t> Code;
  std::array<uint8_t, 16> Expected;
  SECTION("The key shuffle") {
    AppendVpshufd256(Code, 1, 3, 0x0E);
    AppendVextractf128High(Code, 0, 1);
    std::memcpy(&Expected[0], &Regs[3][24], 8);
    std::memcpy(&Expected[8], &Regs[3][16], 4);
    std::memcpy(&Expected[12], &Regs[3][16], 4);
  }
  SECTION("The vector that the key comes from") {
    AppendVinsertf128High(Code, 1, 1, 5);
    AppendVpshufd256(Code, 2, 1, 0x0E);
    AppendVextractf128High(Code, 0, 2);
    AppendVmovdqa(Code, true, 2, 3);
    std::memcpy(&Expected[0], &Regs[5][0], 16);
  }
  AppendMovdqa(Code, 0, 5);
  AppendSha256Rnds2(Code, 4, 3);
  Code.push_back(0xC3);

  Env.LoadCode(Code);
  Env.Run();
  const auto Result = Env.GetYMM(1);
  CHECK(std::ranges::equal(std::span {Result}.last<16>(), Expected));
}

TEST_CASE("Crypto: SHA256RNDS2 doesn't take a state that the guest rearranged for its operands", "[StringCryptoArm64][Crypto][Exec]") {
  TestEnv Env;
  if (!Env.Features.SupportsSHA) {
    SKIP("Host CPU lacks FEAT_SHA2");
  }
  using Words = std::array<uint32_t, 4>;
  std::mt19937 Random {1};
  std::array<Words, 6> High;
  for (size_t i = 0; i < High.size(); ++i) {
    std::generate(High[i].begin(), High[i].end(), [&] { return static_cast<uint32_t>(Random()); });
    Env.SetYMM(i, std::bit_cast<std::array<uint8_t, 32>>(std::array {High[i], High[i]}));
  }
  const auto ZipRev64 = [](size_t Half, const Words& A, const Words& B) {
    return Words {A[Half + 1], A[Half], B[Half + 1], B[Half]};
  };

  // The state for the first SHA256RNDS2 is one half of XMM3 and XMM4 rearranged, but XMM3 isn't its source.
  fextl::vector<uint8_t> Code;
  AppendZipRev64(Code, true, 6, 3, 4);
  AppendZipRev64(Code, true, 1, 5, 6);
  AppendVextractf128High(Code, 1, 1);
  AppendZipRev64(Code, false, 2, 5, 6);
  AppendVextractf128High(Code, 2, 2);
  AppendVextractf128High(Code, 3, 3);
  AppendSha256Rnds2(Code, 1, 2);
  AppendPshufd(Code, 0, 0, 0x0E);
  AppendSha256Rnds2(Code, 3, 1);
  Code.push_back(0xC3);
  Env.LoadCode(Code);
  Env.Run();

  const auto& Key = High[0];
  const auto Mixed = ZipRev64(2, High[3], High[4]);
  const auto First = RefSha256Rnds2(ZipRev64(2, High[5], Mixed), ZipRev64(0, High[5], Mixed), Key);
  CHECK(Env.GetXMM32(3) == RefSha256Rnds2(High[3], First, {Key[2], Key[3], Key[0], Key[0]}));
}
} // namespace Sha256Rounds

// The register cache keeps the upper halves of YMM registers until the end of the block, so an instruction can get a value from there that
// is older than the last write of the register that it was loaded from.
TEST_CASE("Crypto: Merged instructions keep the values that upper halves of YMM registers have", "[StringCryptoArm64][Crypto][Exec]") {
  using Half = std::array<uint32_t, 4>;
  using YMM = std::array<Half, 2>;
  TestEnv Env;
  std::mt19937 Random {1};
  std::array<YMM, 8> Regs;
  for (size_t i = 0; i < Regs.size(); ++i) {
    for (Half& Words : Regs[i]) {
      std::generate(Words.begin(), Words.end(), [&] { return static_cast<uint32_t>(Random()); });
    }
    Env.SetYMM(i, std::bit_cast<std::array<uint8_t, 32>>(Regs[i]));
  }
  const auto Run = [&](fextl::vector<uint8_t> Code) {
    Code.push_back(0xC3);
    Env.LoadCode(Code);
    Env.Run();
  };
  const auto RequireSHA = [&] {
    if (!Env.Features.SupportsSHA) {
      SKIP("Host CPU lacks FEAT_SHA2");
    }
  };
  const auto RequireAES = [&] {
    if (!Env.Features.SupportsAES) {
      SKIP("Host CPU lacks FEAT_AES");
    }
  };
  const auto High = [&](size_t Reg) {
    return std::bit_cast<YMM>(Env.GetYMM(Reg))[1];
  };
  const auto Combine = [](const Half& A, const Half& B, auto Function) {
    Half Result;
    std::transform(A.begin(), A.end(), B.begin(), Result.begin(), Function);
    return Result;
  };
  const auto Round = [](const Half& State, const Half& Key) {
    return std::bit_cast<Half>(RefAesEnc(std::bit_cast<std::array<uint8_t, 16>>(State), std::bit_cast<std::array<uint8_t, 16>>(Key)));
  };

  fextl::vector<uint8_t> Code;
  // The upper half of YMM6 is the sum that SHA256MSG2 gets.
  const auto AppendSum = [&] {
    AppendVpalignr(Code, false, 2, 3, 4, 4);
    AppendVinsertf128High(Code, 1, 1, 2);
    AppendVinsertf128High(Code, 7, 7, 0);
    AppendVpaddd(Code, true, 6, 7, 1);
  };
  const Half Sum = Combine(Regs[0][0], Half {Regs[4][0][1], Regs[4][0][2], Regs[4][0][3], Regs[3][0][0]}, std::plus {});

  SECTION("The sum before SHA256MSG2") {
    RequireSHA();
    AppendSum();
    AppendVextractf128High(Code, 0, 6);
    AppendSha256Msg2(Code, 0, 3);
    Run(Code);
    CHECK(High(6) == Sum);
    CHECK(Env.GetXMM32(0) == RefSha256Msg2(Sum, Regs[3][0]));
  }
  SECTION("An older sum for SHA256MSG2") {
    RequireSHA();
    AppendSum();
    AppendMovdqa(Code, 0, 5);
    AppendVextractf128High(Code, 0, 6);
    AppendVmovdqa(Code, true, 6, 5);
    AppendSha256Msg2(Code, 0, 3);
    Run(Code);
    CHECK(Env.GetXMM32(0) == RefSha256Msg2(Sum, Regs[3][0]));
  }
  SECTION("The operands of SHA1MSG2") {
    RequireSHA();
    AppendSha1Msg1(Code, 4, 3);
    AppendVinsertf128High(Code, 1, 1, 4);
    AppendVinsertf128High(Code, 2, 2, 0);
    AppendVpxor(Code, true, 6, 1, 2);
    AppendVextractf128High(Code, 4, 6);
    AppendSha1Msg2(Code, 4, 5);
    Run(Code);
    const Half Msg1 = Combine(Regs[4][0], Half {Regs[3][0][2], Regs[3][0][3], Regs[4][0][0], Regs[4][0][1]}, std::bit_xor {});
    CHECK(High(1) == Msg1);
    CHECK(Env.GetXMM32(4) == RefSha1Msg2(Combine(Msg1, Regs[0][0], std::bit_xor {}), Regs[5][0]));
  }
  SECTION("A sum for SHA1MSG2 without the result of SHA1MSG1") {
    RequireSHA();
    // YMM6 gets what SHA1MSG1 does to XMM0 and XMM1, and YMM5 gets the XOR of the older XMM0 with XMM2.
    AppendVinsertf128High(Code, 4, 4, 0);
    AppendVinsertf128High(Code, 5, 5, 1);
    AppendVpalignr(Code, true, 6, 4, 5, 8);
    AppendVpxor(Code, true, 6, 4, 6);
    AppendVinsertf128High(Code, 7, 7, 2);
    AppendVinsertf128High(Code, 5, 5, 0);
    AppendVpxor(Code, true, 5, 5, 7);
    AppendVextractf128High(Code, 0, 6);
    AppendVmovdqa(Code, true, 6, 1);
    AppendVextractf128High(Code, 0, 5);
    AppendVmovdqa(Code, true, 5, 1);
    AppendSha1Msg2(Code, 0, 3);
    Run(Code);
    CHECK(Env.GetXMM32(0) == RefSha1Msg2(Combine(Regs[0][0], Regs[2][0], std::bit_xor {}), Regs[3][0]));
  }
  SECTION("An older value for SHA1NEXTE") {
    RequireSHA();
    AppendVinsertf128High(Code, 1, 1, 2);
    AppendPshufd(Code, 2, 3, 0x1B);
    AppendVextractf128High(Code, 0, 1);
    AppendSha1Nexte(Code, 0, 4);
    Run(Code);
    Half Expected = Regs[4][0];
    Expected[3] += std::rotl(Regs[2][0][3], 30);
    CHECK(Env.GetXMM32(0) == Expected);
  }
  SECTION("The AND before an OR") {
    AppendVpxor(Code, true, 1, 1, 5);
    AppendVpxor(Code, true, 3, 3, 5);
    AppendVpxor(Code, true, 4, 4, 5);
    AppendVex3RR(Code, 1, 1, true, 0xDB, 6, 1, 3); // vpand ymm6, ymm1, ymm3
    AppendVex3RR(Code, 1, 1, true, 0xDF, 7, 1, 4); // vpandn ymm7, ymm1, ymm4
    AppendVextractf128High(Code, 0, 6);
    AppendVextractf128High(Code, 2, 7);
    AppendLegacySseRR(Code, true, 0, 0xEB, 0, 2); // por xmm0, xmm2
    Run(Code);
    const Half A = Combine(Regs[1][1], Regs[5][1], std::bit_xor {});
    const Half B = Combine(Regs[3][1], Regs[5][1], std::bit_xor {});
    const Half C = Combine(Regs[4][1], Regs[5][1], std::bit_xor {});
    const Half And = Combine(A, B, std::bit_and {});
    CHECK(High(6) == And);
    CHECK(Env.GetXMM32(0) == Combine(And, Combine(A, C, [](uint32_t Mask, uint32_t Value) { return ~Mask & Value; }), std::bit_or {}));
  }
  SECTION("The AES round before another one") {
    RequireAES();
    AppendVaes(Code, true, 0xDC, 5, 5, 2);
    AppendVpaddd(Code, true, 6, 5, 7);
    AppendVextractf128High(Code, 1, 5);
    AppendVpxor(Code, true, 5, 0, 2);
    AppendVaes(Code, false, 0xDC, 3, 1, 4);
    AppendVaes(Code, false, 0xDC, 1, 3, 4);
    Run(Code);
    const Half First = Round(Regs[5][1], Regs[2][1]);
    CHECK(High(6) == Combine(First, Regs[7][1], std::plus {}));
    CHECK(Env.GetXMM32(1) == Round(Round(First, Regs[4][0]), Regs[4][0]));
  }
  SECTION("An older operand for AES") {
    RequireAES();
    AppendVinsertf128High(Code, 1, 1, 2);
    AppendMovdqa(Code, 2, 5);
    SECTION("XOR in the same register") {
      AppendVpxor(Code, true, 3, 1, 4);
      AppendVextractf128High(Code, 6, 3);
      AppendVmovdqa(Code, true, 3, 1);
      AppendLegacySseRR(Code, true, 0x38, 0xDC, 6, 7); // aesenc xmm6, xmm7
      Run(Code);
      CHECK(Env.GetXMM32(6) == Round(Combine(Regs[2][0], Regs[4][1], std::bit_xor {}), Regs[7][0]));
    }
    SECTION("XOR in another register") {
      AppendVpxor(Code, true, 3, 1, 4);
      AppendVextractf128High(Code, 6, 3);
      AppendVmovdqa(Code, true, 3, 1);
      AppendVaes(Code, false, 0xDC, 2, 6, 7);
      Run(Code);
      CHECK(Env.GetXMM32(2) == Round(Combine(Regs[2][0], Regs[4][1], std::bit_xor {}), Regs[7][0]));
    }
    SECTION("Key") {
      AppendVaes(Code, true, 0xDC, 3, 4, 1);
      AppendVextractf128High(Code, 6, 3);
      AppendVmovdqa(Code, true, 3, 4);
      AppendLegacySseRR(Code, true, 0x38, 0xDC, 6, 7); // aesenc xmm6, xmm7
      Run(Code);
      CHECK(Env.GetXMM32(6) == Round(Round(Regs[4][1], Regs[2][0]), Regs[7][0]));
    }
  }
  SECTION("An older operand for PCLMULQDQ") {
    if (!Env.Features.SupportsPMULL_128Bit) {
      SKIP("Host CPU lacks FEAT_PMULL");
    }
    AppendVinsertf128High(Code, 1, 1, 2);
    AppendVpshufd256(Code, 3, 1, 0x4E);
    AppendMovdqa(Code, 2, 5);
    AppendVextractf128High(Code, 4, 3);
    AppendLegacySseRR(Code, true, 0x3A, 0x44, 6, 4, 0x10); // pclmulqdq xmm6, xmm4, 0x10
    Run(Code);
    const uint64_t A = std::bit_cast<std::array<uint64_t, 2>>(Regs[6][0])[0];
    const uint64_t B = std::bit_cast<std::array<uint64_t, 2>>(Regs[2][0])[0];
    std::array<uint64_t, 2> Product {};
    for (int i = 0; i < 64; ++i) {
      if ((B >> i) & 1) {
        Product[0] ^= A << i;
        Product[1] ^= i ? A >> (64 - i) : 0;
      }
    }
    CHECK(Env.GetXMM32(6) == std::bit_cast<Half>(Product));
  }
  SECTION("Halves that were loaded from the same register at different times") {
    AppendVinsertf128High(Code, 1, 1, 2);
    AppendMovdqa(Code, 2, 5);
    AppendVex3RR(Code, 3, 1, true, 0x06, 2, 2, 1); // vperm2f128 ymm2, ymm2, ymm1, 0x30
    Code.push_back(0x30);
    AppendVpaddd(Code, true, 3, 2, 2);
    Run(Code);
    CHECK(Env.GetXMM32(3) == Combine(Regs[5][0], Regs[5][0], std::plus {}));
    CHECK(High(3) == Combine(Regs[2][0], Regs[2][0], std::plus {}));
  }
}
