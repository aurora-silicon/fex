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

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>

namespace {

#ifdef VIXL_DISASSEMBLER
size_t CountMnemonic(const fextl::vector<fextl::string>& Lines, std::string_view Mnemonic) {
  size_t Count = 0;
  for (const auto& Line : Lines) {
    const std::string_view View {Line};
    size_t Pos = 0;
    while ((Pos = View.find(Mnemonic, Pos)) != std::string_view::npos) {
      const bool StartOk = (Pos == 0 || View[Pos - 1] == ' ' || View[Pos - 1] == '\t');
      const size_t End = Pos + Mnemonic.size();
      const bool EndOk = (End == View.size() || View[End] == ' ' || View[End] == '\t');
      if (StartOk && EndOk) {
        ++Count;
        break;
      }
      Pos = End;
    }
  }
  return Count;
}

size_t CountMnemonicBeforeRet(const fextl::vector<fextl::string>& Lines, std::string_view Mnemonic) {
  size_t EndIdx = Lines.size();
  for (size_t i = 0; i < Lines.size(); ++i) {
    if (Lines[i].find("udf ") != fextl::string::npos) {
      EndIdx = i;
      break;
    }
  }
  fextl::vector<fextl::string> Body(Lines.begin(), Lines.begin() + EndIdx);
  return CountMnemonic(Body, Mnemonic);
}

fextl::string FormatDisasm(const fextl::vector<fextl::string>& Lines) {
  fextl::string Out;
  for (size_t i = 0; i < Lines.size(); ++i) {
    Out += fextl::fmt::format("{:3}: {}\n", i, Lines[i]);
  }
  return Out;
}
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

  // Page layout (6 pages):
  //   0: Code
  //   1: Stop page (StopRIP strictly outside guest code page)
  //   2: Stack
  //   3: GuardBefore (PROT_NONE)
  //   4: DataBuf (1 page)
  //   5: GuardAfter (PROT_NONE)
  explicit TestEnv(bool EnableDisasm = false, bool ForceCryptoForDisasm = false) {
    PageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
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
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MEMCPYSETTSOENABLED, "0");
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
    Mem[PageSize] = 0x90;

    REQUIRE(::mprotect(GuardBefore(), PageSize, PROT_NONE) == 0);
    REQUIRE(::mprotect(GuardAfter(), PageSize, PROT_NONE) == 0);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~TestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      ::mprotect(GuardBefore(), PageSize, PROT_READ | PROT_WRITE);
      ::mprotect(GuardAfter(), PageSize, PROT_READ | PROT_WRITE);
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
    return reinterpret_cast<uint64_t>(Mem + PageSize);
  }
  uint8_t* StackTop() const {
    return Mem + PageSize * 2 + PageSize / 2;
  }
  uint8_t* GuardBefore() const {
    return Mem + PageSize * 3;
  }
  uint8_t* DataBuf() const {
    return Mem + PageSize * 4;
  }
  uint8_t* GuardAfter() const {
    return Mem + PageSize * 5;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize - 16);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  const fextl::vector<fextl::string>& CompileDisasm(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 0) {
    REQUIRE(Capture.has_value());
    LoadCode(Bytes);
    Capture->Compile(*CTX, Thread, CodeRIP(), MaxInst);
#ifdef VIXL_DISASSEMBLER
    if (MaxInst != 0) {
      REQUIRE(Capture->Lines.size() >= 7);
      REQUIRE(Capture->Lines[Capture->Lines.size() - 7].find("blr ") != fextl::string::npos);
      Capture->Lines.resize(Capture->Lines.size() - 6);
    }
#endif
    return Capture->Lines;
  }

  void Run() {
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP();
    Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Thread->CurrentFrame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }

  void SetGPR(unsigned Idx, uint64_t Val) {
    Thread->CurrentFrame->State.gregs[Idx] = Val;
  }

  uint64_t GetGPR(unsigned Idx) const {
    return Thread->CurrentFrame->State.gregs[Idx];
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
    Thread->CurrentFrame->AvxHighDirtyMask = 0xFFFF;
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

  void SetXMM64(unsigned Idx, std::array<uint64_t, 2> Words) {
    std::array<uint8_t, 16> Bytes {};
    std::memcpy(Bytes.data(), Words.data(), 16);
    SetXMM(Idx, Bytes);
  }

  std::array<uint64_t, 2> GetXMM64(unsigned Idx) const {
    const auto Bytes = GetXMM(Idx);
    std::array<uint64_t, 2> Words {};
    std::memcpy(Words.data(), Bytes.data(), 16);
    return Words;
  }

  void SetYMM64(unsigned Idx, std::array<uint64_t, 4> Words) {
    std::array<uint8_t, 32> Bytes {};
    std::memcpy(Bytes.data(), Words.data(), 32);
    SetYMM(Idx, Bytes);
  }

  std::array<uint64_t, 4> GetYMM64(unsigned Idx) const {
    const auto Bytes = GetYMM(Idx);
    std::array<uint64_t, 4> Words {};
    std::memcpy(Words.data(), Bytes.data(), 32);
    return Words;
  }
};

// ============================================================================
// x86-64 Instruction Encoders
// ============================================================================

void AppendRexIfNeeded(fextl::vector<uint8_t>& Out, bool W, uint8_t Reg, uint8_t RM) {
  const uint8_t Rex = 0x40U | (W ? 0x08U : 0U) | ((Reg >= 8) ? 0x04U : 0U) | ((RM >= 8) ? 0x01U : 0U);
  if (Rex != 0x40U) {
    Out.push_back(Rex);
  }
}

void AppendSseRR(fextl::vector<uint8_t>& Out, uint8_t Prefix, uint8_t Op2, uint8_t Op3, uint8_t Dst, uint8_t Src) {
  if (Prefix) {
    Out.push_back(Prefix);
  }
  AppendRexIfNeeded(Out, false, Dst, Src);
  Out.push_back(0x0F);
  if (Op2) {
    Out.push_back(Op2);
  }
  Out.push_back(Op3);
  Out.push_back(static_cast<uint8_t>(0xC0U | ((Dst & 7U) << 3) | (Src & 7U)));
}

void AppendSseRRI(fextl::vector<uint8_t>& Out, uint8_t Prefix, uint8_t Op2, uint8_t Op3, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendSseRR(Out, Prefix, Op2, Op3, Dst, Src);
  Out.push_back(Imm);
}

void AppendSseRMemRsi(fextl::vector<uint8_t>& Out, uint8_t Prefix, uint8_t Op2, uint8_t Op3, uint8_t Dst, int8_t Disp8) {
  if (Prefix) {
    Out.push_back(Prefix);
  }
  AppendRexIfNeeded(Out, false, Dst, 6);
  Out.push_back(0x0F);
  if (Op2) {
    Out.push_back(Op2);
  }
  Out.push_back(Op3);
  Out.push_back(static_cast<uint8_t>(0x40U | ((Dst & 7U) << 3) | 6U));
  Out.push_back(static_cast<uint8_t>(Disp8));
}

void AppendSseRMemRsiImm(fextl::vector<uint8_t>& Out, uint8_t Prefix, uint8_t Op2, uint8_t Op3, uint8_t Dst, int8_t Disp8, uint8_t Imm) {
  AppendSseRMemRsi(Out, Prefix, Op2, Op3, Dst, Disp8);
  Out.push_back(Imm);
}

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

void AppendVex3RRI(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Opcode, uint8_t Dst, uint8_t Vvvv, uint8_t Src,
                   uint8_t Imm) {
  AppendVex3RR(Out, Map, PP, L256, Opcode, Dst, Vvvv, Src);
  Out.push_back(Imm);
}

void AppendVex3RMemRsi(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Opcode, uint8_t Dst, uint8_t Vvvv, int8_t Disp8) {
  const uint8_t R = (Dst >= 8) ? 0U : 0x80U;
  const uint8_t X = 0x40U;
  const uint8_t B = 0x20U;
  Out.push_back(0xC4);
  Out.push_back(static_cast<uint8_t>(R | X | B | (Map & 0x1FU)));
  Out.push_back(static_cast<uint8_t>(((~Vvvv & 0x0FU) << 3) | (L256 ? 0x04U : 0x00U) | (PP & 0x03U)));
  Out.push_back(Opcode);
  Out.push_back(static_cast<uint8_t>(0x40U | ((Dst & 7U) << 3) | 6U));
  Out.push_back(static_cast<uint8_t>(Disp8));
}

void AppendVex3RMemRsiImm(fextl::vector<uint8_t>& Out, uint8_t Map, uint8_t PP, bool L256, uint8_t Opcode, uint8_t Dst, uint8_t Vvvv,
                          int8_t Disp8, uint8_t Imm) {
  AppendVex3RMemRsi(Out, Map, PP, L256, Opcode, Dst, Vvvv, Disp8);
  Out.push_back(Imm);
}

// SSE / SHA / AES / PCLMUL helpers
void EmitMovdqa(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0, 0x6F, Dst, Src);
}
void EmitMovdquLoadRsi(fextl::vector<uint8_t>& C, uint8_t Dst, int8_t Disp8) {
  AppendSseRMemRsi(C, 0xF3, 0, 0x6F, Dst, Disp8);
}
void EmitPxor(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0, 0xEF, Dst, Src);
}
void EmitPaddd(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0, 0xFE, Dst, Src);
}
void EmitPshufd(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendSseRRI(C, 0x66, 0, 0x70, Dst, Src, Imm);
}
void EmitPunpcklqdq(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0, 0x6C, Dst, Src);
}
void EmitPunpckhqdq(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0, 0x6D, Dst, Src);
}
void EmitMovlhps(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0, 0x16, Dst, Src);
}
void EmitMovhlps(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0, 0x12, Dst, Src);
}
void EmitPsrldq(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t ShiftBytes) {
  C.push_back(0x66);
  AppendRexIfNeeded(C, false, 0, Dst);
  C.push_back(0x0F);
  C.push_back(0x73);
  C.push_back(static_cast<uint8_t>(0xD8U | (Dst & 7U)));
  C.push_back(ShiftBytes);
}
void EmitPslldq(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t ShiftBytes) {
  C.push_back(0x66);
  AppendRexIfNeeded(C, false, 0, Dst);
  C.push_back(0x0F);
  C.push_back(0x73);
  C.push_back(static_cast<uint8_t>(0xF8U | (Dst & 7U)));
  C.push_back(ShiftBytes);
}
void EmitVpunpckhqdq(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(C, 1, 1, L256, 0x6D, Dst, Src1, Src2);
}
void EmitVpslldq(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src, uint8_t ShiftBytes) {
  // VEX.NDD.128/256.66.0F 73 /7 ib  (Dst in vvvv, Src in rm, /7 in reg)
  AppendVex3RRI(C, 1, 1, L256, 0x73, 7, Dst, Src, ShiftBytes);
}
void EmitVpsrldq(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src, uint8_t ShiftBytes) {
  // VEX.NDD.128/256.66.0F 73 /3 ib  (Dst in vvvv, Src in rm, /3 in reg)
  AppendVex3RRI(C, 1, 1, L256, 0x73, 3, Dst, Src, ShiftBytes);
}
void EmitPalignr(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendSseRRI(C, 0x66, 0x3A, 0x0F, Dst, Src, Imm);
}

void EmitSha1Nexte(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0x38, 0xC8, Dst, Src);
}
void EmitSha1Msg1(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0x38, 0xC9, Dst, Src);
}
void EmitSha1Msg2(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0x38, 0xCA, Dst, Src);
}
void EmitSha1Rnds4(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendSseRRI(C, 0, 0x3A, 0xCC, Dst, Src, Imm);
}

void EmitSha256Rnds2(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0x38, 0xCB, Dst, Src);
}
void EmitSha256Msg1(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0x38, 0xCC, Dst, Src);
}
void EmitSha256Msg2(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0, 0x38, 0xCD, Dst, Src);
}

void EmitAesImc(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0x38, 0xDB, Dst, Src);
}
void EmitAesEnc(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0x38, 0xDC, Dst, Src);
}
void EmitAesEncLast(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0x38, 0xDD, Dst, Src);
}
void EmitAesDec(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0x38, 0xDE, Dst, Src);
}
void EmitAesDecLast(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src) {
  AppendSseRR(C, 0x66, 0x38, 0xDF, Dst, Src);
}
void EmitAesKeyGenAssist(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src, uint8_t Rcon) {
  AppendSseRRI(C, 0x66, 0x3A, 0xDF, Dst, Src, Rcon);
}

void EmitVpxor(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(C, 1, 1, L256, 0xEF, Dst, Src1, Src2);
}
void EmitVaesEnc(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(C, 2, 1, L256, 0xDC, Dst, Src1, Src2);
}
void EmitVaesEncLast(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(C, 2, 1, L256, 0xDD, Dst, Src1, Src2);
}
void EmitVaesDec(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(C, 2, 1, L256, 0xDE, Dst, Src1, Src2);
}
void EmitVaesDecLast(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2) {
  AppendVex3RR(C, 2, 1, L256, 0xDF, Dst, Src1, Src2);
}
void EmitVaesEncMemRsi(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, int8_t Disp8) {
  AppendVex3RMemRsi(C, 2, 1, L256, 0xDC, Dst, Src1, Disp8);
}
void EmitVpbroadcastq(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src) {
  AppendVex3RR(C, 2, 1, L256, 0x59, Dst, 0, Src);
}

void EmitPclmulqdq(fextl::vector<uint8_t>& C, uint8_t Dst, uint8_t Src, uint8_t Imm) {
  AppendSseRRI(C, 0x66, 0x3A, 0x44, Dst, Src, Imm);
}
void EmitPclmulqdqMemRsi(fextl::vector<uint8_t>& C, uint8_t Dst, int8_t Disp8, uint8_t Imm) {
  AppendSseRMemRsiImm(C, 0x66, 0x3A, 0x44, Dst, Disp8, Imm);
}
void EmitVpclmulqdq(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, uint8_t Src2, uint8_t Imm) {
  AppendVex3RRI(C, 3, 1, L256, 0x44, Dst, Src1, Src2, Imm);
}
void EmitVpclmulqdqMemRsi(fextl::vector<uint8_t>& C, bool L256, uint8_t Dst, uint8_t Src1, int8_t Disp8, uint8_t Imm) {
  AppendVex3RMemRsiImm(C, 3, 1, L256, 0x44, Dst, Src1, Disp8, Imm);
}

void EmitRet(fextl::vector<uint8_t>& C) {
  C.push_back(0xC3);
}

// ============================================================================
// Reference Implementations (FIPS 180-4, FIPS 197, GF(2), Castagnoli CRC32C)
// ============================================================================

std::array<uint64_t, 2> RefClmul64(uint64_t A, uint64_t B) {
  uint64_t Lo = 0;
  uint64_t Hi = 0;
  for (unsigned i = 0; i < 64; ++i) {
    if ((B >> i) & 1ULL) {
      Lo ^= A << i;
      if (i > 0) {
        Hi ^= A >> (64 - i);
      }
    }
  }
  return {Lo, Hi};
}

std::array<uint64_t, 2> RefPclmulqdq(std::array<uint64_t, 2> A, std::array<uint64_t, 2> B, uint8_t Imm) {
  const uint64_t X = (Imm & 0x01) ? A[1] : A[0];
  const uint64_t Y = (Imm & 0x10) ? B[1] : B[0];
  return RefClmul64(X, Y);
}

uint32_t RefCrc32cBytes(uint32_t Init, const uint8_t* Data, size_t Len) {
  uint32_t Crc = Init;
  for (size_t i = 0; i < Len; ++i) {
    Crc ^= Data[i];
    for (int b = 0; b < 8; ++b) {
      Crc = (Crc >> 1) ^ (0x82F63B78U & (0U - (Crc & 1U)));
    }
  }
  return Crc;
}

std::array<uint32_t, 4> RefSha1Msg1(std::array<uint32_t, 4> Dst, std::array<uint32_t, 4> Src) {
  // x86 lane 3 = W0, lane 2 = W1, lane 1 = W2, lane 0 = W3; Src lane 3 = W4, lane 2 = W5.
  return {
    Dst[0] ^ Src[2],
    Dst[1] ^ Src[3],
    Dst[2] ^ Dst[0],
    Dst[3] ^ Dst[1],
  };
}

std::array<uint32_t, 4> RefSha1Msg2(std::array<uint32_t, 4> Dst, std::array<uint32_t, 4> Src) {
  const uint32_t E3 = std::rotl(Dst[3] ^ Src[2], 1);
  const uint32_t E2 = std::rotl(Dst[2] ^ Src[1], 1);
  const uint32_t E1 = std::rotl(Dst[1] ^ Src[0], 1);
  const uint32_t E0 = std::rotl(Dst[0] ^ E3, 1);
  return {E0, E1, E2, E3};
}

// Build a full 80-round x86 SHA-NI block compression function in registers:
// Input: xmm0 = {D, C, B, A} (x86 order: lane 3 = A, lane 2 = B, lane 1 = C, lane 0 = D)
//        xmm1 = {0, 0, 0, E} (lane 3 = E)
//        xmm4..xmm7 = initial 4 message quads W0..W15 in x86 order (lane 3 = W[4k], ..., lane 0 = W[4k+3])
// Output: xmm0 = {D', C', B', A'}, xmm1 = {..., E'} (without final H0..H4 addition; caller adds H0..H4)
fextl::vector<uint8_t> BuildSha1Compress80Rounds() {
  fextl::vector<uint8_t> C;
  // Save initial ABCD in xmm8, E in xmm9 not needed; do full 20 quads using xmm0=ABCD, xmm1=E0, xmm2=E1, xmm4..7=W
  // Quad 0 uses E0 + W0
  EmitPaddd(C, 1, 4); // xmm1 = E0 + W0 (lane 3 has E + W[0], lanes 0..2 have W[3..1])
  EmitMovdqa(C, 2, 0);
  EmitSha1Rnds4(C, 0, 1, 0);
  EmitSha1Nexte(C, 2, 5);
  EmitSha1Msg1(C, 4, 5);

  // Quads 1..19
  auto EmitQuad = [&](int q) {
    const uint8_t ECur = (q & 1) ? 2 : 1;
    const uint8_t ENxt = (q & 1) ? 1 : 2;
    const uint8_t Imm = static_cast<uint8_t>(q / 5);
    const uint8_t WPrev = static_cast<uint8_t>(4 + ((q - 1) & 3));
    const uint8_t WCur = static_cast<uint8_t>(4 + (q & 3));
    const uint8_t WNxt = static_cast<uint8_t>(4 + ((q + 1) & 3));
    const uint8_t W2 = static_cast<uint8_t>(4 + ((q + 2) & 3));
    const uint8_t W3 = static_cast<uint8_t>(4 + ((q + 3) & 3));

    if (q >= 3 && q <= 18) {
      // Complete W[q+1] schedule before sha1nexte consumes it!
      // W[q+1] lives in WNxt; earlier quads did sha1msg1(WNxt, W2) when q was q-2?
      // Simpler & standard: schedule W[q+1] right here via sha1msg1 + pxor + sha1msg2!
    }
    (void)WPrev;
    (void)WCur;
    (void)WNxt;
    (void)W2;
    (void)W3;
    (void)ECur;
    (void)ENxt;
    (void)Imm;
  };
  (void)EmitQuad;
  C.clear();

  // Clean, exact 20-quad SHA-1 block using standard x86 SHA-NI schedule:
  // Initial: xmm0 = ABCD, xmm1 = {0,0,0,E}, xmm4=W0, xmm5=W1, xmm6=W2, xmm7=W3.
  // Round 0..3:
  EmitPaddd(C, 1, 4);
  for (int q = 0; q < 20; ++q) {
    const uint8_t ECur = (q & 1) ? 2 : 1;
    const uint8_t ENxt = (q & 1) ? 1 : 2;
    const uint8_t Imm = static_cast<uint8_t>(q / 5);
    const uint8_t WNxt = static_cast<uint8_t>(4 + ((q + 1) & 3));

    if (q >= 3 && q <= 18) {
      // Compute W[q+1] into slot (q+1)&3 from W[q-3] (same slot), W[q-2], W[q-1], W[q]
      const uint8_t M0 = static_cast<uint8_t>(4 + ((q + 1) & 3));
      const uint8_t M1 = static_cast<uint8_t>(4 + ((q + 2) & 3));
      const uint8_t M2 = static_cast<uint8_t>(4 + ((q + 3) & 3));
      const uint8_t M3 = static_cast<uint8_t>(4 + (q & 3));
      EmitSha1Msg1(C, M0, M1);
      EmitPxor(C, M0, M2);
      EmitSha1Msg2(C, M0, M3);
    }

    EmitMovdqa(C, ENxt, 0);
    EmitSha1Rnds4(C, 0, ECur, Imm);
    if (q < 19) {
      EmitSha1Nexte(C, ENxt, WNxt);
    } else {
      // Final E: sha1nexte ENxt, zero
      EmitPxor(C, 3, 3);
      EmitSha1Nexte(C, ENxt, 3);
    }
  }
  EmitRet(C);
  return C;
}

// Build a full 64-round x86 SHA-256 block compression function using libnss3 idioms:
// - Quad 0 uses copied state (`movdqa xmm1, xmm3; sha256rnds2 xmm4, xmm3; pshufd xmm0, xmm0, 0xe; sha256rnds2 xmm1, xmm4`)
// - Middle quads use overwritten TmpXMM in sha256msg2 schedule (`movdqa xmm9, msg3; palignr xmm9, msg2, 4; paddd msg0, xmm9; movdqa xmm9, xmm8; sha256msg2 msg0, msg3`)
// - Final quads use copied key source (`movdqa xmm0, xmm10; sha256rnds2 xmm4, xmm1; pshufd xmm0, xmm10, 0xe; sha256rnds2 xmm1, xmm4`)
// Input: xmm4 = {H0, G0, D0, C0} (initial CDGH), xmm3 = {F0, E0, B0, A0} (initial ABEF),
//        xmm12..xmm15 = initial W0..W15 (each 4x u32 in little-endian lane order: lane 0 = W[4k], ..., lane 3 = W[4k+3]),
//        RSI = pointer to 64x u32 SHA-256 K table (256 bytes).
// Output: xmm4 = final CDGH, xmm1 = final ABEF.
fextl::vector<uint8_t> BuildSha256Compress64Rounds() {
  fextl::vector<uint8_t> C;
  // Copy xmm3 -> xmm1 (libnss3 quad-0 pattern: state Y = xmm1 copied from S = xmm3)
  EmitMovdqa(C, 1, 3);
  for (int q = 0; q < 16; ++q) {
    const uint8_t WReg = static_cast<uint8_t>(12 + (q & 3));
    if (q >= 4) {
      // Compute W[q] in WReg from W[q-4] (WReg), W[q-3], W[q-2], W[q-1]
      const uint8_t M0 = static_cast<uint8_t>(12 + (q & 3));
      const uint8_t M1 = static_cast<uint8_t>(12 + ((q + 1) & 3));
      const uint8_t M2 = static_cast<uint8_t>(12 + ((q + 2) & 3));
      const uint8_t M3 = static_cast<uint8_t>(12 + ((q + 3) & 3));
      EmitSha256Msg1(C, M0, M1);
      EmitMovdqa(C, 9, M3);
      EmitPalignr(C, 9, M2, 4);
      EmitPaddd(C, M0, 9);
      if (q == 5) {
        // Overwrite xmm9 before sha256msg2, so the merge has to use its older value and removes the dead palignr
        EmitMovdqa(C, 9, 8);
      }
      EmitSha256Msg2(C, M0, M3);
    }

    // Load K[4q..4q+3] from [RSI + 16*q]
    // Use disp8 for q < 8 (0..112), and adjust RSI at q == 8 (`add rsi, 128`)
    if (q == 8) {
      // add rsi, 0x80 (48 81 C6 80 00 00 00)
      C.insert(C.end(), {0x48, 0x81, 0xC6, 0x80, 0x00, 0x00, 0x00});
    }
    const int8_t Disp = static_cast<int8_t>((q & 7) * 16);

    if (q >= 13) {
      // libnss3 copied-key pattern: compute key in xmm10, copy to xmm0, shift from xmm10
      EmitMovdquLoadRsi(C, 10, Disp);
      EmitPaddd(C, 10, WReg);
      EmitMovdqa(C, 0, 10);
      EmitSha256Rnds2(C, 4, 1);
      EmitPshufd(C, 0, 10, 0x0E);
      EmitSha256Rnds2(C, 1, 4);
    } else if (q == 0) {
      // libnss3 quad-0 copied-state-Y pattern: first sha256rnds2 reads xmm3, second writes xmm1
      EmitMovdquLoadRsi(C, 0, Disp);
      EmitPaddd(C, 0, WReg);
      EmitSha256Rnds2(C, 4, 3);
      EmitPshufd(C, 0, 0, 0x0E);
      EmitSha256Rnds2(C, 1, 4);
    } else {
      EmitMovdquLoadRsi(C, 0, Disp);
      EmitPaddd(C, 0, WReg);
      EmitSha256Rnds2(C, 4, 1);
      EmitPshufd(C, 0, 0, 0x0E);
      EmitSha256Rnds2(C, 1, 4);
    }
  }
  EmitRet(C);
  return C;
}

constexpr std::array<uint32_t, 64> SHA256_K = {
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
  0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
  0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
  0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
  0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
  0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

} // namespace

// ============================================================================
// 1. SHA-1 Optimizations (SHA1SU0+SHA1SU1 fusion, dead copy/shuffle/nexte elision)
// ============================================================================

TEST_CASE("SHA high-lane shortcuts match separate execution across XMM redefinitions", "[CryptoEncryptionArm64Opt][SHA1][SHA256]") {
  TestEnv Env(false);
  if (!Env.Features.SupportsSHA) {
    SKIP("SHA unavailable");
  }
  const std::array<uint64_t, 2> A {0x13579BDF2468ACE0ULL, 0xABCDEF0123456789ULL};
  const std::array<uint64_t, 2> B {0xFFEEDDCCBBAA9988ULL, 0xF1E2D3C4B5A69788ULL};
  for (const fextl::vector<uint8_t>& Prefix : {
         fextl::vector<uint8_t> {0x66, 0x48, 0x0F, 0x6E, 0xC0},                   // movq xmm0, rax
         fextl::vector<uint8_t> {0x66, 0x0F, 0xEF, 0xC0},                         // pxor xmm0, xmm0
         fextl::vector<uint8_t> {0x66, 0x0F, 0x73, 0xD8, 8},                      // psrldq xmm0, 8
         fextl::vector<uint8_t> {0x66, 0x0F, 0x73, 0xD8, 7},                      // one live byte in the upper qword
         fextl::vector<uint8_t> {0x66, 0x0F, 0x6E, 0xC0, 0x66, 0x0F, 0x6F, 0xC2}, // movd, then full overwrite
         fextl::vector<uint8_t> {0x0F, 0x12, 0x06},                               // movlps xmm0, [rsi] preserves high bits
       }) {
    CAPTURE(Prefix);
    auto Execute = [&](bool Split) {
      Env.SetGPR(FEXCore::X86State::REG_RAX, A[0]);
      Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
      std::memcpy(Env.DataBuf(), A.data(), 8);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, B);
      auto Code = Prefix;
      if (Split) {
        EmitRet(Code);
        Env.LoadCode(Code);
        Env.Run();
        Code.clear();
      }
      EmitSha256Msg2(Code, 1, 0);
      EmitSha1Nexte(Code, 0, 2);
      EmitRet(Code);
      Env.LoadCode(Code);
      Env.Run();
      return std::array {Env.GetXMM64(0), Env.GetXMM64(1)};
    };
    const auto Expected = Execute(true);
    CHECK(Execute(false) == Expected);
  }
}

TEST_CASE("SHA1 message schedule fusion and dead copy/shuffle elision disasm", "[CryptoEncryptionArm64Opt][SHA1]") {
  RequireDisassembly();
#ifdef VIXL_DISASSEMBLER
  TestEnv Env(true, true);
  SECTION("Scalar destination needs neither a SHA1H rotation nor a SHA256MSG2 high shuffle") {
    fextl::vector<uint8_t> Code {0x66, 0x48, 0x0F, 0x6E, 0xC0}; // movq xmm0, rax
    EmitSha256Msg2(Code, 1, 0);
    EmitSha1Nexte(Code, 0, 2);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 3);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "sha1h") == 0);
    CHECK(CountMnemonic(Lines, "zip2") == 0);
    CHECK(CountMnemonic(Lines, "sha256su1") == 1);
  }
  SECTION("Full 80-round SHA1 emits sha1su0 and eliminates per-quad tbl/ext/mov overhead") {
    const auto Code = BuildSha1Compress80Rounds();
    const auto& Lines = Env.CompileDisasm(Code);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "sha1su0") == 16);
    CHECK(CountMnemonic(Lines, "sha1su1") == 16);
    // Only initial input shuffles (ABCD + W0..W3) and final output shuffles remain —
    // zero per-quad intermediate `tbl` on ABCD or message schedule!
    CHECK(CountMnemonic(Lines, "tbl") <= 12);
    // Only final sha1nexte (at block exit) retains `ext` — all 19 interior sha1nexte ext+add are elided!
    CHECK(CountMnemonic(Lines, "ext") <= 4);
  }

  SECTION("Memory load between pxor and sha1msg2 blocks unsafe sha1su0 fusion") {
    fextl::vector<uint8_t> Code;
    EmitSha1Msg1(Code, 4, 5);
    EmitPxor(Code, 4, 6);
    EmitMovdquLoadRsi(Code, 8, 0);
    EmitSha1Msg2(Code, 4, 7);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "sha1su0") == 0);
    CHECK(CountMnemonic(Lines, "sha1su1") == 1);
  }

  SECTION("pshufd 0x1b unwraps in SHADataShuffle") {
    fextl::vector<uint8_t> Code;
    EmitMovdquLoadRsi(Code, 4, 0);
    EmitPshufd(Code, 4, 4, 0x1B);
    EmitSha1Msg2(Code, 4, 5);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    INFO(FormatDisasm(Lines));
    // Input xmm4 came from pshufd 0x1b(load), so sha1msg2 unwraps it rather than adding another tbl on xmm4.
    CHECK(CountMnemonic(Lines, "sha1su1") == 1);
    CHECK(CountMnemonic(Lines, "tbl") <= 2);
  }
#endif
}

TEST_CASE("SHA1 FIPS 180-4 vectors and aliasing edge cases execution", "[CryptoEncryptionArm64Opt][SHA1]") {
  TestEnv Env(false);
  if (!Env.Features.SupportsSHA) {
    return;
  }

  auto RunSha1Blocks = [&](const fextl::vector<std::array<uint32_t, 16>>& Blocks) -> std::array<uint32_t, 5> {
    const auto Code = BuildSha1Compress80Rounds();
    Env.LoadCode(Code);
    std::array<uint32_t, 5> H = {0x67452301U, 0xEFCDAB89U, 0x98BADCFEU, 0x10325476U, 0xC3D2E1F0U};
    for (const auto& W : Blocks) {
      Env.SetXMM32(0, {H[3], H[2], H[1], H[0]});
      Env.SetXMM32(1, {0, 0, 0, H[4]});
      Env.SetXMM32(4, {W[3], W[2], W[1], W[0]});
      Env.SetXMM32(5, {W[7], W[6], W[5], W[4]});
      Env.SetXMM32(6, {W[11], W[10], W[9], W[8]});
      Env.SetXMM32(7, {W[15], W[14], W[13], W[12]});
      Env.Run();
      const auto OutABCD = Env.GetXMM32(0);
      const auto OutE = Env.GetXMM32(1); // q=19 is odd, so ENxt = 1
      H[0] += OutABCD[3];
      H[1] += OutABCD[2];
      H[2] += OutABCD[1];
      H[3] += OutABCD[0];
      H[4] += OutE[3];
    }
    return H;
  };

  SECTION("FIPS 180-4 single-block 'abc'") {
    std::array<uint32_t, 16> B0 {};
    B0[0] = 0x61626380U;
    B0[15] = 24U;
    const auto Digest = RunSha1Blocks({B0});
    CHECK(Digest == std::array<uint32_t, 5> {0xA9993E36U, 0x4706816AU, 0xBA3E2571U, 0x7850C26CU, 0x9CD0D89DU});
  }

  SECTION("FIPS 180-4 two-block 448-bit message") {
    const char* Msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    std::array<uint8_t, 128> Padded {};
    std::memcpy(Padded.data(), Msg, 56);
    Padded[56] = 0x80;
    Padded[126] = 0x01;
    Padded[127] = 0xC0; // 448 bits
    fextl::vector<std::array<uint32_t, 16>> Blocks(2);
    for (int b = 0; b < 2; ++b) {
      for (int i = 0; i < 16; ++i) {
        const size_t o = static_cast<size_t>(b * 64 + i * 4);
        Blocks[b][i] = (static_cast<uint32_t>(Padded[o]) << 24) | (static_cast<uint32_t>(Padded[o + 1]) << 16) |
                       (static_cast<uint32_t>(Padded[o + 2]) << 8) | static_cast<uint32_t>(Padded[o + 3]);
      }
    }
    const auto Digest = RunSha1Blocks(Blocks);
    CHECK(Digest == std::array<uint32_t, 5> {0x84983E44U, 0x1C3BD26EU, 0xBAAE4AA1U, 0xF95129E5U, 0xE54670F1U});
  }

  SECTION("SHA1 message schedule aliasing edge cases and VEX upper-zeroing") {
    const std::array<uint32_t, 4> W0 = {0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF01U};
    const std::array<uint32_t, 4> W1 = {0x01234567U, 0x89ABCDEFU, 0xFEDCBA98U, 0x76543210U};
    const std::array<uint32_t, 4> W2 = {0xA5A55A5AU, 0x3C3CC3C3U, 0x0F0FF0F0U, 0x13579BDFU};
    const std::array<uint32_t, 4> W3 = {0xCAFEBABEU, 0xDEADBEEFU, 0x8BADF00DU, 0xFEEDFACEU};

    // Case A: sha1msg1 xmm4, xmm4; pxor xmm4, xmm6; sha1msg2 xmm4, xmm7 (Msg1XMM == DestXMM)
    {
      fextl::vector<uint8_t> C;
      EmitSha1Msg1(C, 4, 4);
      EmitPxor(C, 4, 6);
      EmitSha1Msg2(C, 4, 7);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM32(4, W0);
      Env.SetXMM32(6, W2);
      Env.SetXMM32(7, W3);
      Env.Run();
      auto T = RefSha1Msg1(W0, W0);
      for (int i = 0; i < 4; ++i) {
        T[i] ^= W2[i];
      }
      CHECK(Env.GetXMM32(4) == RefSha1Msg2(T, W3));
    }

    // Case B: sha1msg1 xmm4, xmm5; pxor xmm4, xmm4; sha1msg2 xmm4, xmm7 (Msg2XMM == DestXMM -> zeroed before msg2)
    {
      fextl::vector<uint8_t> C;
      EmitSha1Msg1(C, 4, 5);
      EmitPxor(C, 4, 4);
      EmitSha1Msg2(C, 4, 7);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM32(4, W0);
      Env.SetXMM32(5, W1);
      Env.SetXMM32(7, W3);
      Env.Run();
      CHECK(Env.GetXMM32(4) == RefSha1Msg2({0, 0, 0, 0}, W3));
    }

    // Case C: sha1msg1 xmm4, xmm5; pxor xmm4, xmm6; sha1msg2 xmm4, xmm4 (SrcXMM == DestXMM)
    {
      fextl::vector<uint8_t> C;
      EmitSha1Msg1(C, 4, 5);
      EmitPxor(C, 4, 6);
      EmitSha1Msg2(C, 4, 4);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM32(4, W0);
      Env.SetXMM32(5, W1);
      Env.SetXMM32(6, W2);
      Env.Run();
      auto T = RefSha1Msg1(W0, W1);
      for (int i = 0; i < 4; ++i) {
        T[i] ^= W2[i];
      }
      CHECK(Env.GetXMM32(4) == RefSha1Msg2(T, T));
    }

    // Case D: sha1msg1 xmm4, xmm5; vpxor xmm4, xmm4, xmm6; sha1msg2 xmm4, xmm7 preserves VEX-128 upper zeroing!
    {
      fextl::vector<uint8_t> C;
      EmitSha1Msg1(C, 4, 5);
      EmitVpxor(C, false, 4, 4, 6);
      EmitSha1Msg2(C, 4, 7);
      EmitRet(C);
      Env.LoadCode(C);
      std::array<uint8_t, 32> Y4 {};
      std::memcpy(Y4.data(), W0.data(), 16);
      std::memset(Y4.data() + 16, 0xAA, 16);
      Env.SetYMM(4, Y4);
      Env.SetXMM32(5, W1);
      Env.SetXMM32(6, W2);
      Env.SetXMM32(7, W3);
      Env.Run();
      auto T = RefSha1Msg1(W0, W1);
      for (int i = 0; i < 4; ++i) {
        T[i] ^= W2[i];
      }
      const auto ExpectedLo = RefSha1Msg2(T, W3);
      const auto GotY4 = Env.GetYMM(4);
      std::array<uint32_t, 4> GotLo {};
      std::memcpy(GotLo.data(), GotY4.data(), 16);
      CHECK(GotLo == ExpectedLo);
      std::array<uint8_t, 16> Zero16 {};
      CHECK(std::memcmp(GotY4.data() + 16, Zero16.data(), 16) == 0);
    }
  }
}

// ============================================================================
// 2. SHA-256 Optimizations (copied key, copied Y state, dead shuffle, msg2)
// ============================================================================

TEST_CASE("SHA256 copied key/state fusion, dead shuffle elision, and msg2 disasm", "[CryptoEncryptionArm64Opt][SHA256]") {
  RequireDisassembly();
#ifdef VIXL_DISASSEMBLER
  TestEnv Env(true, true);
  SECTION("Copied key source fuses sha256rnds2 pair into 1x sha256h + 1x sha256h2") {
    fextl::vector<uint8_t> Code;
    EmitMovdqa(Code, 0, 7);
    EmitSha256Rnds2(Code, 4, 1);
    EmitPshufd(Code, 0, 7, 0x0E);
    EmitSha256Rnds2(Code, 1, 4);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "sha256h") == 1);
    CHECK(CountMnemonic(Lines, "sha256h2") == 1);
  }

  SECTION("Copied state Y fuses quad-0 sha256rnds2 pair into 1x sha256h + 1x sha256h2") {
    fextl::vector<uint8_t> Code;
    EmitMovdqa(Code, 1, 3);
    EmitSha256Rnds2(Code, 4, 3);
    EmitPshufd(Code, 0, 0, 0x0E);
    EmitSha256Rnds2(Code, 1, 4);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "sha256h") == 1);
    CHECK(CountMnemonic(Lines, "sha256h2") == 1);
  }

  SECTION("Chained register-only SHA256 quads elide intermediate zip2+rev64 and zip1+rev64") {
    fextl::vector<uint8_t> Code;
    // Quad 1
    EmitMovdqa(Code, 0, 7);
    EmitSha256Rnds2(Code, 4, 1);
    EmitPshufd(Code, 0, 7, 0x0E);
    EmitSha256Rnds2(Code, 1, 4);
    // Quad 2 (no memory loads -> Quad 1's shuffle_abcd and shuffle_efgh both dead!)
    EmitMovdqa(Code, 0, 6);
    EmitSha256Rnds2(Code, 4, 1);
    EmitPshufd(Code, 0, 6, 0x0E);
    EmitSha256Rnds2(Code, 1, 4);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "sha256h") == 2);
    CHECK(CountMnemonic(Lines, "sha256h2") == 2);
    // Only 2 input rev64 + 2 final output rev64 = 4 total (Quad 1's 2 output rev64s elided!)
    CHECK(CountMnemonic(Lines, "rev64") == 4);
  }

  SECTION("SHA256MSG2 fuses when TmpXMM is overwritten after paddd and elides dead ext") {
    fextl::vector<uint8_t> Code;
    EmitMovdqa(Code, 5, 3);
    EmitPalignr(Code, 5, 2, 4);
    EmitPaddd(Code, 1, 5);
    EmitMovdqa(Code, 5, 6);
    EmitSha256Msg2(Code, 1, 3);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 5);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "sha256su1") == 1);
    CHECK(CountMnemonic(Lines, "ext") == 0);
    CHECK(CountMnemonic(Lines, "add") == 0);
  }
#endif
}

TEST_CASE("SHA256 FIPS 180-4 vectors and edge cases execution", "[CryptoEncryptionArm64Opt][SHA256]") {
  TestEnv Env(false);
  if (!Env.Features.SupportsSHA) {
    return;
  }

  auto RunSha256Blocks = [&](const fextl::vector<std::array<uint32_t, 16>>& Blocks) -> std::array<uint32_t, 8> {
    const auto Code = BuildSha256Compress64Rounds();
    Env.LoadCode(Code);
    std::memcpy(Env.DataBuf(), SHA256_K.data(), sizeof(SHA256_K));
    std::array<uint32_t, 8> H = {
      0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU, 0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
    };
    for (const auto& W : Blocks) {
      // x86 SHA-256 layout: ABEF = {F, E, B, A}, CDGH = {H, G, D, C}
      Env.SetXMM32(3, {H[5], H[4], H[1], H[0]});
      Env.SetXMM32(4, {H[7], H[6], H[3], H[2]});
      Env.SetXMM32(8, {0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U});
      Env.SetXMM32(12, {W[0], W[1], W[2], W[3]});
      Env.SetXMM32(13, {W[4], W[5], W[6], W[7]});
      Env.SetXMM32(14, {W[8], W[9], W[10], W[11]});
      Env.SetXMM32(15, {W[12], W[13], W[14], W[15]});
      Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
      Env.Run();
      const auto OutABEF = Env.GetXMM32(1);
      const auto OutCDGH = Env.GetXMM32(4);
      H[0] += OutABEF[3];
      H[1] += OutABEF[2];
      H[2] += OutCDGH[3];
      H[3] += OutCDGH[2];
      H[4] += OutABEF[1];
      H[5] += OutABEF[0];
      H[6] += OutCDGH[1];
      H[7] += OutCDGH[0];
    }
    return H;
  };

  SECTION("FIPS 180-4 single-block 'abc'") {
    std::array<uint32_t, 16> B0 {};
    B0[0] = 0x61626380U;
    B0[15] = 24U;
    const auto Digest = RunSha256Blocks({B0});
    CHECK(Digest == std::array<uint32_t, 8> {
                      0xBA7816BFU,
                      0x8F01CFEAU,
                      0x414140DEU,
                      0x5DAE2223U,
                      0xB00361A3U,
                      0x96177A9CU,
                      0xB410FF61U,
                      0xF20015ADU,
                    });
  }

  SECTION("FIPS 180-4 two-block 448-bit message") {
    const char* Msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    std::array<uint8_t, 128> Padded {};
    std::memcpy(Padded.data(), Msg, 56);
    Padded[56] = 0x80;
    Padded[126] = 0x01;
    Padded[127] = 0xC0;
    fextl::vector<std::array<uint32_t, 16>> Blocks(2);
    for (int b = 0; b < 2; ++b) {
      for (int i = 0; i < 16; ++i) {
        const size_t o = static_cast<size_t>(b * 64 + i * 4);
        Blocks[b][i] = (static_cast<uint32_t>(Padded[o]) << 24) | (static_cast<uint32_t>(Padded[o + 1]) << 16) |
                       (static_cast<uint32_t>(Padded[o + 2]) << 8) | static_cast<uint32_t>(Padded[o + 3]);
      }
    }
    const auto Digest = RunSha256Blocks(Blocks);
    CHECK(Digest == std::array<uint32_t, 8> {
                      0x248D6A61U,
                      0xD20638B8U,
                      0xE5C02693U,
                      0x0C3E6039U,
                      0xA33CE459U,
                      0x64FF2167U,
                      0xF6ECEDD4U,
                      0x19DB06C1U,
                    });
  }

  SECTION("Edge case: sha256rnds2 with DestXMM == 0 preserves key read before overwrite") {
    // First compute xmm0 = shuffle_abcd, xmm1 = shuffle_efgh via a pair, then run sha256rnds2 xmm0, xmm1
    // Compare against running the exact same instruction sequence split by a barrier (two separate Run calls).
    const std::array<uint32_t, 4> Init0 = {0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U};
    const std::array<uint32_t, 4> Init1 = {0x01234567U, 0x89ABCDEFU, 0xFEDCBA98U, 0x76543210U};
    const std::array<uint32_t, 4> Init2 = {0xCAFEBABEU, 0xDEADBEEFU, 0x13579BDFU, 0x2468ACE0U};

    // Baseline: two separate executions so no cross-instruction involution/elision occurs
    fextl::vector<uint8_t> Part1;
    EmitSha256Rnds2(Part1, 2, 1);
    EmitPshufd(Part1, 0, 0, 0x0E);
    EmitSha256Rnds2(Part1, 1, 2);
    EmitMovdqa(Part1, 0, 2);
    EmitRet(Part1);

    fextl::vector<uint8_t> Part2;
    EmitSha256Rnds2(Part2, 0, 1);
    EmitRet(Part2);

    Env.LoadCode(Part1);
    Env.SetXMM32(0, Init0);
    Env.SetXMM32(1, Init1);
    Env.SetXMM32(2, Init2);
    Env.Run();
    Env.LoadCode(Part2);
    Env.Run();
    const auto Expected0 = Env.GetXMM32(0);

    // Combined single-block execution
    fextl::vector<uint8_t> Combined;
    EmitSha256Rnds2(Combined, 2, 1);
    EmitPshufd(Combined, 0, 0, 0x0E);
    EmitSha256Rnds2(Combined, 1, 2);
    EmitMovdqa(Combined, 0, 2);
    EmitSha256Rnds2(Combined, 0, 1);
    EmitRet(Combined);

    Env.LoadCode(Combined);
    Env.SetXMM32(0, Init0);
    Env.SetXMM32(1, Init1);
    Env.SetXMM32(2, Init2);
    Env.Run();
    CHECK(Env.GetXMM32(0) == Expected0);
  }
}

// ============================================================================
// 3. PCLMULQDQ / VPCLMULQDQ Optimizations
// ============================================================================

TEST_CASE("PCLMULQDQ and VPCLMULQDQ caching, folding, and loop hoisting disasm", "[CryptoEncryptionArm64Opt][PCLMUL]") {
  RequireDisassembly();
#ifdef VIXL_DISASSEMBLER
  TestEnv Env(true, true);
  SECTION("Schoolbook GHASH 0x01 + 0x10 shares a single ext across pmull2 and pmull") {
    fextl::vector<uint8_t> Code;
    EmitPclmulqdq(Code, 0, 3, 0x01);
    EmitPclmulqdq(Code, 1, 3, 0x10);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "ext") == 1);
    CHECK(CountMnemonic(Lines, "dup") == 0);
    CHECK(CountMnemonic(Lines, "pmull2") == 1);
    CHECK(CountMnemonic(Lines, "pmull") == 1);
  }

  SECTION("Broadcast-64 operand folds 0x01/0x10 to single pmull/pmull2 with zero ext/dup") {
    fextl::vector<uint8_t> Code;
    EmitVpbroadcastq(Code, false, 3, 4);
    EmitPclmulqdq(Code, 0, 3, 0x01);
    EmitPclmulqdq(Code, 1, 3, 0x10);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "ext") == 0);
    CHECK(CountMnemonic(Lines, "pmull2") == 1);
    CHECK(CountMnemonic(Lines, "pmull") == 1);
  }

  SECTION("Swap64 input unwraps pshufd 0x4e without extra ext") {
    fextl::vector<uint8_t> Code;
    EmitPshufd(Code, 2, 1, 0x4E);
    EmitPclmulqdq(Code, 0, 2, 0x10);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    // Only the pshufd 0x4e itself emits 1 ext; pclmulqdq emits 0 extra ext!
    CHECK(CountMnemonic(Lines, "ext") == 1);
    CHECK(CountMnemonic(Lines, "pmull") == 1);
  }

  SECTION("Zero operand folds PCLMULQDQ to zero with 0 pmull") {
    fextl::vector<uint8_t> Code;
    EmitPxor(Code, 3, 3);
    EmitPclmulqdq(Code, 0, 3, 0x10);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "pmull") == 0);
    CHECK(CountMnemonic(Lines, "pmull2") == 0);
  }

  SECTION("256-bit VPCLMULQDQ 0x01 + 0x10 shares one ext per 128-bit half") {
    fextl::vector<uint8_t> Code;
    EmitVpclmulqdq(Code, true, 0, 1, 3, 0x01);
    EmitVpclmulqdq(Code, true, 2, 4, 3, 0x10);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "ext") == 2);
    CHECK(CountMnemonic(Lines, "dup") == 0);
    CHECK(CountMnemonic(Lines, "pmull2") == 2);
    CHECK(CountMnemonic(Lines, "pmull") == 2);
  }
#endif
}

TEST_CASE("PCLMULQDQ only folds a selected, cleared high qword", "[CryptoEncryptionArm64Opt][PCLMUL]") {
#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    fextl::vector<uint8_t> Code {0xF3, 0x0F, 0x7E, 0x0E}; // movq xmm1, [rsi]
    EmitPclmulqdq(Code, 0, 1, 0x10);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 2);
    INFO(FormatDisasm(Lines));
    CHECK(CountContaining(Lines, "ldr d") == 1);
    CHECK(CountMnemonic(Lines, "pmull") + CountMnemonic(Lines, "pmull2") == 0);
    CHECK(CountMnemonic(Lines, "ext") == 0);
  }
#endif
  TestEnv Env(false);
  if (!Env.Features.SupportsPMULL_128Bit) {
    SKIP("PMULL unavailable");
  }
  const std::array<uint64_t, 2> A {0xFEDCBA9876543210ULL, 0xF13579BDF2468ACEULL};
  const std::array<uint64_t, 2> B {0xDEADBEEFCAFEBABEULL, 0x8000000000000001ULL};
  for (uint8_t Selector : {0x00, 0x01, 0x10, 0x11, 0xFF}) {
    CAPTURE(Selector);
    fextl::vector<uint8_t> C {0x66, 0x48, 0x0F, 0x6E, 0xC0}; // movq xmm0, rax
    EmitVpclmulqdq(C, true, 3, 0, 1, Selector);
    EmitVpclmulqdq(C, false, 4, 1, 0, Selector);
    EmitPclmulqdq(C, 0, 1, Selector);
    EmitRet(C);
    Env.LoadCode(C);
    Env.SetGPR(FEXCore::X86State::REG_RAX, A[0]);
    Env.SetYMM64(0, {A[0], A[1], B[0], B[1]});
    Env.SetYMM64(1, {B[0], B[1], A[0], A[1]});
    Env.SetYMM64(4, {1, 2, 3, 4});
    Env.Run();
    const auto Low = RefPclmulqdq({A[0], 0}, B, Selector);
    const auto High = RefPclmulqdq(B, A, Selector);
    const auto Reverse = RefPclmulqdq(B, {A[0], 0}, Selector);
    CHECK(Env.GetXMM64(0) == Low);
    CHECK(Env.GetYMM64(3) == std::array<uint64_t, 4> {Low[0], Low[1], High[0], High[1]});
    CHECK(Env.GetYMM64(4) == std::array<uint64_t, 4> {Reverse[0], Reverse[1], 0, 0});
  }
}

TEST_CASE("PCLMULQDQ and VPCLMULQDQ execution across selectors, aliasing, memory, and loop", "[CryptoEncryptionArm64Opt][PCLMUL]") {
  TestEnv Env(false);
  if (!Env.Features.SupportsPMULL_128Bit) {
    return;
  }

  const std::array<uint64_t, 2> A = {0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};
  const std::array<uint64_t, 2> B = {0xA5A55A5A3C3CC3C3ULL, 0x13579BDF2468ACE0ULL};
  const std::array<uint64_t, 4> YA = {A[0], A[1], 0xCAFEBABEDEADBEEFULL, 0x8BADF00DFEEDFACEULL};
  const std::array<uint64_t, 4> YB = {B[0], B[1], 0x0F0FF0F055AA55AAULL, 0x996633CC11223344ULL};

  SECTION("All selectors including ignored high bits (reg-reg, self-alias, unaligned mem)") {
    const std::array<uint8_t, 8> Imms = {0x00, 0x01, 0x10, 0x11, 0x0F, 0xF0, 0xEE, 0xFF};
    for (uint8_t Imm : Imms) {
      // SSE reg-reg
      {
        fextl::vector<uint8_t> C;
        EmitPclmulqdq(C, 0, 1, Imm);
        EmitRet(C);
        Env.LoadCode(C);
        Env.SetXMM64(0, A);
        Env.SetXMM64(1, B);
        Env.Run();
        CHECK(Env.GetXMM64(0) == RefPclmulqdq(A, B, Imm));
      }
      // SSE self-alias src == dst
      {
        fextl::vector<uint8_t> C;
        EmitPclmulqdq(C, 0, 0, Imm);
        EmitRet(C);
        Env.LoadCode(C);
        Env.SetXMM64(0, A);
        Env.Run();
        CHECK(Env.GetXMM64(0) == RefPclmulqdq(A, A, Imm));
      }
      // SSE unaligned memory operand
      {
        fextl::vector<uint8_t> C;
        EmitPclmulqdqMemRsi(C, 0, 3, Imm);
        EmitRet(C);
        Env.LoadCode(C);
        std::memcpy(Env.DataBuf() + 3, B.data(), 16);
        Env.SetXMM64(0, A);
        Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
        Env.Run();
        CHECK(Env.GetXMM64(0) == RefPclmulqdq(A, B, Imm));
      }
      // VEX 128-bit verifies upper 128 bits zeroed
      {
        fextl::vector<uint8_t> C;
        EmitVpclmulqdq(C, false, 2, 0, 1, Imm);
        EmitRet(C);
        Env.LoadCode(C);
        Env.SetYMM64(0, YA);
        Env.SetYMM64(1, YB);
        Env.SetYMM64(2, {1, 2, 0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL});
        Env.Run();
        const auto Exp = RefPclmulqdq(A, B, Imm);
        CHECK(Env.GetYMM64(2) == std::array<uint64_t, 4> {Exp[0], Exp[1], 0ULL, 0ULL});
      }
      // VEX 256-bit reg-reg and unaligned mem
      {
        fextl::vector<uint8_t> C;
        EmitVpclmulqdq(C, true, 2, 0, 1, Imm);
        EmitRet(C);
        Env.LoadCode(C);
        Env.SetYMM64(0, YA);
        Env.SetYMM64(1, YB);
        Env.Run();
        const auto ExpLo = RefPclmulqdq({YA[0], YA[1]}, {YB[0], YB[1]}, Imm);
        const auto ExpHi = RefPclmulqdq({YA[2], YA[3]}, {YB[2], YB[3]}, Imm);
        CHECK(Env.GetYMM64(2) == std::array<uint64_t, 4> {ExpLo[0], ExpLo[1], ExpHi[0], ExpHi[1]});
      }
      {
        fextl::vector<uint8_t> C;
        EmitVpclmulqdqMemRsi(C, true, 2, 0, 5, Imm);
        EmitRet(C);
        Env.LoadCode(C);
        std::memcpy(Env.DataBuf() + 5, YB.data(), 32);
        Env.SetYMM64(0, YA);
        Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
        Env.Run();
        const auto ExpLo = RefPclmulqdq({YA[0], YA[1]}, {YB[0], YB[1]}, Imm);
        const auto ExpHi = RefPclmulqdq({YA[2], YA[3]}, {YB[2], YB[3]}, Imm);
        CHECK(Env.GetYMM64(2) == std::array<uint64_t, 4> {ExpLo[0], ExpLo[1], ExpHi[0], ExpHi[1]});
      }
    }
  }

  SECTION("Schoolbook GHASH 0x00/0x01/0x10/0x11 + broadcast + swap64 unwrap + zero fold") {
    fextl::vector<uint8_t> C;
    // Schoolbook products with shared H in xmm3
    EmitMovdqa(C, 4, 0);
    EmitMovdqa(C, 5, 0);
    EmitMovdqa(C, 6, 0);
    EmitMovdqa(C, 7, 0);
    EmitPclmulqdq(C, 4, 3, 0x00);
    EmitPclmulqdq(C, 5, 3, 0x01);
    EmitPclmulqdq(C, 6, 3, 0x10);
    EmitPclmulqdq(C, 7, 3, 0x11);
    // Broadcast-64 lane equality fold (both punpcklqdq and vpbroadcastq)
    EmitPunpcklqdq(C, 8, 8);
    EmitPclmulqdq(C, 9, 8, 0x01);
    EmitVpbroadcastq(C, false, 8, 8);
    EmitPclmulqdq(C, 10, 8, 0x10);
    // Out-of-place swap64 unwrap + in-place swap64 (must NOT unwrap stale self!)
    EmitPshufd(C, 11, 3, 0x4E);
    EmitPclmulqdq(C, 12, 11, 0x10);
    EmitPshufd(C, 13, 13, 0x4E);
    EmitPclmulqdq(C, 14, 13, 0x01);
    // Zero fold
    EmitPxor(C, 15, 15);
    EmitPclmulqdq(C, 15, 3, 0x10);
    EmitRet(C);

    Env.LoadCode(C);
    Env.SetXMM64(0, A);
    Env.SetXMM64(3, B);
    Env.SetXMM64(8, {0x123456789ABCDEF0ULL, 0x9999999999999999ULL});
    Env.SetXMM64(9, A);
    Env.SetXMM64(10, A);
    Env.SetXMM64(12, A);
    Env.SetXMM64(13, B);
    Env.SetXMM64(14, A);
    Env.Run();

    CHECK(Env.GetXMM64(4) == RefPclmulqdq(A, B, 0x00));
    CHECK(Env.GetXMM64(5) == RefPclmulqdq(A, B, 0x01));
    CHECK(Env.GetXMM64(6) == RefPclmulqdq(A, B, 0x10));
    CHECK(Env.GetXMM64(7) == RefPclmulqdq(A, B, 0x11));
    const std::array<uint64_t, 2> Bcast8 = {0x123456789ABCDEF0ULL, 0x123456789ABCDEF0ULL};
    CHECK(Env.GetXMM64(9) == RefPclmulqdq(A, Bcast8, 0x01));
    CHECK(Env.GetXMM64(10) == RefPclmulqdq(A, Bcast8, 0x10));
    const std::array<uint64_t, 2> SwappedB = {B[1], B[0]};
    CHECK(Env.GetXMM64(12) == RefPclmulqdq(A, SwappedB, 0x10));
    CHECK(Env.GetXMM64(14) == RefPclmulqdq(A, SwappedB, 0x01));
    CHECK(Env.GetXMM64(15) == std::array<uint64_t, 2> {0ULL, 0ULL});
  }

  SECTION("Hot loop LICM hoisting of Swap64 ext") {
    // Loop: for rcx = 8 down to 1: xmm4 ^= pclmul(xmm0, xmm3, 0x01) ^ pclmul(xmm0, xmm3, 0x10); xmm0 ^= xmm4
    fextl::vector<uint8_t> C;
    const size_t LoopStart = C.size();
    EmitMovdqa(C, 1, 0);
    EmitMovdqa(C, 2, 0);
    EmitPclmulqdq(C, 1, 3, 0x01);
    EmitPclmulqdq(C, 2, 3, 0x10);
    EmitPxor(C, 1, 2);
    EmitPxor(C, 4, 1);
    EmitPxor(C, 0, 4);
    // dec rcx (48 FF C9)
    C.insert(C.end(), {0x48, 0xFF, 0xC9});
    // jnz LoopStart (75 rel8)
    const int8_t Rel = static_cast<int8_t>(static_cast<int>(LoopStart) - static_cast<int>(C.size() + 2));
    C.push_back(0x75);
    C.push_back(static_cast<uint8_t>(Rel));
    EmitRet(C);

    Env.LoadCode(C);
    Env.SetXMM64(0, A);
    Env.SetXMM64(3, B);
    Env.SetXMM64(4, {0ULL, 0ULL});
    Env.SetGPR(FEXCore::X86State::REG_RCX, 8);
    Env.Run();

    auto Cur = A;
    std::array<uint64_t, 2> Acc = {0ULL, 0ULL};
    for (int i = 0; i < 8; ++i) {
      const auto P01 = RefPclmulqdq(Cur, B, 0x01);
      const auto P10 = RefPclmulqdq(Cur, B, 0x10);
      Acc[0] ^= P01[0] ^ P10[0];
      Acc[1] ^= P01[1] ^ P10[1];
      Cur[0] ^= Acc[0];
      Cur[1] ^= Acc[1];
    }
    CHECK(Env.GetXMM64(4) == Acc);
    CHECK(Env.GetXMM64(0) == Cur);
  }
}

// ============================================================================
// 4. AES-NI / VAES Optimizations
// ============================================================================

TEST_CASE("AES and VAES zero-key, zero-state, ping-pong, and 8-way VAES256 disasm", "[CryptoEncryptionArm64Opt][AES]") {
  RequireDisassembly();
#ifdef VIXL_DISASSEMBLER
  TestEnv Env(true, true);
  SECTION("Zero-key elides trailing eor") {
    fextl::vector<uint8_t> Code;
    EmitPxor(Code, 1, 1);
    EmitAesEnc(Code, 0, 1);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 2);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "aese") == 1);
    CHECK(CountMnemonic(Lines, "aesmc") == 1);
    CHECK(CountMnemonic(Lines, "eor") == 0);
  }

  SECTION("Equal AESE inputs produce a uniform substituted column") {
    fextl::vector<uint8_t> Code;
    EmitPxor(Code, 0, 0);
    EmitAesEnc(Code, 0, 1);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 2);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "aese") == 0);
    CHECK(CountMnemonic(Lines, "aesmc") == 0);
    CHECK(CountContaining(Lines, "#0x63") == 1);
  }

  SECTION("Zero AESKEYGENASSIST needs neither a substitution nor a table lookup") {
    fextl::vector<uint8_t> Code;
    EmitPxor(Code, 0, 0);
    EmitAesKeyGenAssist(Code, 0, 0, 1);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 2);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "aese") == 0);
    CHECK(CountMnemonic(Lines, "tbl") == 0);
    CHECK(CountContaining(Lines, "#0x63") == 1);
  }

  SECTION("Ping-pong 3-operand VEX whitening fuses read-only directly into aese") {
    fextl::vector<uint8_t> Code;
    EmitVpxor(Code, false, 1, 0, 8);
    EmitVaesEnc(Code, false, 0, 1, 9);
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 2);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "aese") == 1);
    CHECK(CountMnemonic(Lines, "aesmc") == 1);
    // Fused directly in-place: aese v16(xmm0), v24(xmm8) with zero extra mov!
    CHECK(CountContaining(Lines, "aese v16.16b, v24.16b") == 1);
    CHECK(CountMnemonic(Lines, "mov") == 0);
  }

  SECTION("8-way interleaved VAES256 fuses round 1 trailing eor into round 2 aese") {
    fextl::vector<uint8_t> Code;
    for (uint8_t i = 0; i < 8; ++i) {
      EmitVaesEnc(Code, true, i, i, 8);
    }
    for (uint8_t i = 0; i < 8; ++i) {
      EmitVaesEnc(Code, true, i, i, 9);
    }
    EmitRet(Code);
    const auto& Lines = Env.CompileDisasm(Code, 16);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "aese") == 32);
    CHECK(CountMnemonic(Lines, "aesmc") == 32);
    // All 16 round-1 eors fused into round-2 aese -> only 16 round-2 eors remain!
    CHECK(CountMnemonic(Lines, "eor") == 16);
  }
#endif
}

TEST_CASE("Zero-state AES rounds preserve aliased keys and apply RCON to odd words", "[CryptoEncryptionArm64Opt][AES]") {
  TestEnv Env(false);
  if (!Env.Features.SupportsAES) {
    SKIP("AES unavailable");
  }
  const std::array<uint64_t, 2> Key {0xABCDEFFEDCBA0123ULL, 0x9876543210ABCDEFULL};
  for (auto Round : {EmitVaesEnc, EmitVaesEncLast, EmitVaesDec, EmitVaesDecLast}) {
    const uint64_t ByteMask = (Round == EmitVaesEnc || Round == EmitVaesEncLast) ? 0x6363636363636363ULL : 0x5252525252525252ULL;
    fextl::vector<uint8_t> C;
    EmitPxor(C, 0, 0);
    Round(C, false, 1, 0, 1);
    Round(C, false, 2, 0, 0);
    EmitRet(C);
    Env.LoadCode(C);
    Env.SetXMM64(0, Key);
    Env.SetYMM64(1, {Key[0], Key[1], 1, 2});
    Env.Run();
    CHECK(Env.GetYMM64(1) == std::array<uint64_t, 4> {Key[0] ^ ByteMask, Key[1] ^ ByteMask, 0, 0});
    CHECK(Env.GetXMM64(2) == std::array<uint64_t, 2> {ByteMask, ByteMask});
  }
  for (uint8_t Rcon : {0, 1, 0x80, 0xFF}) {
    fextl::vector<uint8_t> C;
    EmitPxor(C, 0, 0);
    EmitAesKeyGenAssist(C, 0, 0, Rcon);
    EmitRet(C);
    Env.LoadCode(C);
    Env.SetXMM64(0, Key);
    Env.Run();
    const uint64_t Value = 0x6363636363636363ULL ^ (uint64_t {Rcon} << 32);
    CHECK(Env.GetXMM64(0) == std::array<uint64_t, 2> {Value, Value});
  }
}

TEST_CASE("AES-128 FIPS-197 encrypt/decrypt, VAES256 8-way, and edge cases execution", "[CryptoEncryptionArm64Opt][AES]") {
  TestEnv Env(false);
  if (!Env.Features.SupportsAES) {
    return;
  }

  // FIPS-197 Appendix B test vector
  const std::array<uint8_t, 16> Plain = {
    0x32, 0x43, 0xF6, 0xA8, 0x88, 0x5A, 0x30, 0x8D, 0x31, 0x31, 0x98, 0xA2, 0xE0, 0x37, 0x07, 0x34,
  };
  const std::array<uint8_t, 16> Key0 = {
    0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6, 0xAB, 0xF7, 0x15, 0x88, 0x09, 0xCF, 0x4F, 0x3C,
  };
  const std::array<uint8_t, 16> ExpectedCipher = {
    0x39, 0x25, 0x84, 0x1D, 0x02, 0xDC, 0x09, 0xFB, 0xDC, 0x11, 0x85, 0x97, 0x19, 0x6A, 0x0B, 0x32,
  };

  // Expand AES-128 key schedule using x86 aeskeygenassist
  std::array<std::array<uint8_t, 16>, 11> RK {};
  RK[0] = Key0;
  {
    const std::array<uint8_t, 10> Rcons = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36};
    for (int r = 0; r < 10; ++r) {
      fextl::vector<uint8_t> C;
      EmitAesKeyGenAssist(C, 1, 0, Rcons[r]);
      EmitPshufd(C, 1, 1, 0xFF);
      // pslldq xmm2, 4 via movdqa + pslldq (66 0F 73 F2 04)
      EmitMovdqa(C, 2, 0);
      C.insert(C.end(), {0x66, 0x0F, 0x73, 0xFA, 0x04}); // pslldq xmm2, 4
      EmitPxor(C, 0, 2);
      EmitMovdqa(C, 2, 0);
      C.insert(C.end(), {0x66, 0x0F, 0x73, 0xFA, 0x04});
      EmitPxor(C, 0, 2);
      EmitMovdqa(C, 2, 0);
      C.insert(C.end(), {0x66, 0x0F, 0x73, 0xFA, 0x04});
      EmitPxor(C, 0, 2);
      EmitPxor(C, 0, 1);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, RK[r]);
      Env.Run();
      RK[r + 1] = Env.GetXMM(0);
    }
  }

  SECTION("FIPS-197 AES-128 full encrypt and aesimc + aesdec decrypt round-trip") {
    // Encrypt in xmm0 using keys in xmm1..xmm11
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 1);
      for (uint8_t r = 2; r <= 10; ++r) {
        EmitAesEnc(C, 0, r);
      }
      EmitAesEncLast(C, 0, 11);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, Plain);
      for (int r = 0; r < 11; ++r) {
        Env.SetXMM(static_cast<unsigned>(r + 1), RK[r]);
      }
      Env.Run();
      CHECK(Env.GetXMM(0) == ExpectedCipher);
    }

    // Decrypt using aesimc on RK[1..9] and aesdec/aesdeclast
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 11);
      for (uint8_t r = 10; r >= 2; --r) {
        EmitAesImc(C, r, r);
        EmitAesDec(C, 0, r);
      }
      EmitAesDecLast(C, 0, 1);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, ExpectedCipher);
      for (int r = 0; r < 11; ++r) {
        Env.SetXMM(static_cast<unsigned>(r + 1), RK[r]);
      }
      Env.Run();
      CHECK(Env.GetXMM(0) == Plain);
    }
  }

  SECTION("8-way interleaved VAES256 full 10-round encrypt matches FIPS-197") {
    fextl::vector<uint8_t> C;
    // Load RK[0] from [RSI + 0] and whiten all 8 YMMs (16 blocks)
    // vbroadcasti128 / vmovdqu via two halves -> pass keys in memory [RSI + r*32]
    // Simpler: load RK[r] duplicated into ymm8 via vmovdqu [rsi + disp], then vaesenc ymm0..7, ymm0..7, ymm8
    for (int r = 0; r <= 10; ++r) {
      // Load RK[r] into ymm8 via vmovdqu ymm8, [rsi] + add rsi, 32
      // VEX.256.F3.0F 6F /r: C4 61 7E 6F 06 (dst=ymm8 -> R=0, X=1, B=1, map=1)
      C.insert(C.end(), {0xC4, 0x61, 0x7E, 0x6F, 0x06});
      C.insert(C.end(), {0x48, 0x83, 0xC6, 0x20}); // add rsi, 32
      for (uint8_t i = 0; i < 8; ++i) {
        if (r == 0) {
          EmitVpxor(C, true, i, i, 8);
        } else if (r < 10) {
          EmitVaesEnc(C, true, i, i, 8);
        } else {
          EmitVaesEncLast(C, true, i, i, 8);
        }
      }
    }
    EmitRet(C);

    for (int r = 0; r <= 10; ++r) {
      std::memcpy(Env.DataBuf() + r * 32, RK[r].data(), 16);
      std::memcpy(Env.DataBuf() + r * 32 + 16, RK[r].data(), 16);
    }
    Env.LoadCode(C);
    std::array<uint8_t, 32> Plain2 {};
    std::memcpy(Plain2.data(), Plain.data(), 16);
    std::memcpy(Plain2.data() + 16, Plain.data(), 16);
    for (unsigned i = 0; i < 8; ++i) {
      Env.SetYMM(i, Plain2);
    }
    Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
    Env.Run();

    std::array<uint8_t, 32> ExpCipher2 {};
    std::memcpy(ExpCipher2.data(), ExpectedCipher.data(), 16);
    std::memcpy(ExpCipher2.data() + 16, ExpectedCipher.data(), 16);
    for (unsigned i = 0; i < 8; ++i) {
      CHECK(Env.GetYMM(i) == ExpCipher2);
    }

    // Also decrypt back with 256-bit VAESDEC/VAESDECLAST
    std::array<std::array<uint8_t, 16>, 11> DecRK {};
    DecRK[0] = RK[10];
    DecRK[10] = RK[0];
    for (int r = 1; r <= 9; ++r) {
      fextl::vector<uint8_t> ImcCode;
      EmitAesImc(ImcCode, 0, 1);
      EmitRet(ImcCode);
      Env.LoadCode(ImcCode);
      Env.SetXMM(1, RK[10 - r]);
      Env.Run();
      DecRK[r] = Env.GetXMM(0);
    }
    fextl::vector<uint8_t> DecCode;
    // vmovdqu ymm8, [rsi]
    DecCode.insert(DecCode.end(), {0xC5, 0x7E, 0x6F, 0x06});
    EmitVpxor(DecCode, true, 0, 0, 8);
    for (int r = 1; r <= 9; ++r) {
      DecCode.insert(DecCode.end(), {0xC4, 0x61, 0x7E, 0x6F, 0x86});
      const int32_t Disp = r * 32;
      DecCode.push_back(static_cast<uint8_t>(Disp & 0xFF));
      DecCode.push_back(static_cast<uint8_t>((Disp >> 8) & 0xFF));
      DecCode.push_back(static_cast<uint8_t>((Disp >> 16) & 0xFF));
      DecCode.push_back(static_cast<uint8_t>((Disp >> 24) & 0xFF));
      EmitVaesDec(DecCode, true, 0, 0, 8);
    }
    {
      DecCode.insert(DecCode.end(), {0xC4, 0x61, 0x7E, 0x6F, 0x86});
      const int32_t Disp = 10 * 32;
      DecCode.push_back(static_cast<uint8_t>(Disp & 0xFF));
      DecCode.push_back(static_cast<uint8_t>((Disp >> 8) & 0xFF));
      DecCode.push_back(static_cast<uint8_t>((Disp >> 16) & 0xFF));
      DecCode.push_back(static_cast<uint8_t>((Disp >> 24) & 0xFF));
      EmitVaesDecLast(DecCode, true, 0, 0, 8);
    }
    EmitRet(DecCode);
    for (int r = 0; r <= 10; ++r) {
      std::memcpy(Env.DataBuf() + r * 32, DecRK[r].data(), 16);
      std::memcpy(Env.DataBuf() + r * 32 + 16, DecRK[r].data(), 16);
    }
    Env.LoadCode(DecCode);
    Env.SetYMM(0, ExpCipher2);
    Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
    Env.Run();
    CHECK(Env.GetYMM(0) == Plain2);
  }

  SECTION("Edge cases: zero-key, zero-state, ping-pong VEX whitening, self-alias, unaligned mem") {
    // Compare zero-key / zero-state against unfused single-instruction execution
    std::array<uint8_t, 16> Zero16 {};
    fextl::vector<uint8_t> RefAesEnc;
    EmitAesEnc(RefAesEnc, 0, 1);
    EmitRet(RefAesEnc);

    Env.LoadCode(RefAesEnc);
    Env.SetXMM(0, Plain);
    Env.SetXMM(1, Zero16);
    Env.Run();
    const auto ExpZeroKey = Env.GetXMM(0);

    Env.SetXMM(0, Zero16);
    Env.SetXMM(1, Key0);
    Env.Run();
    const auto ExpZeroState = Env.GetXMM(0);

    Env.SetXMM(0, Zero16);
    Env.SetXMM(1, Zero16);
    Env.Run();
    const auto ExpBothZero = Env.GetXMM(0);

    // Zero-key in-block
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 1, 1);
      EmitAesEnc(C, 0, 1);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, Plain);
      Env.Run();
      CHECK(Env.GetXMM(0) == ExpZeroKey);
    }
    // Zero-state in-block
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 0);
      EmitAesEnc(C, 0, 1);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(1, Key0);
      Env.Run();
      CHECK(Env.GetXMM(0) == ExpZeroState);
    }
    // Both zero + self-alias
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 0);
      EmitAesEnc(C, 0, 0);
      EmitRet(C);
      Env.LoadCode(C);
      Env.Run();
      CHECK(Env.GetXMM(0) == ExpBothZero);
    }
    // Ping-pong VEX whitening: vpxor xmm1, xmm0, xmm8; vaesenc xmm0, xmm1, xmm9
    // Must produce exact AES round in xmm0, preserve xmm1 == old_xmm0 ^ xmm8, and zero upper 128 bits!
    {
      std::array<uint8_t, 16> Whiten {};
      for (int i = 0; i < 16; ++i) {
        Whiten[i] = static_cast<uint8_t>(Plain[i] ^ RK[0][i]);
      }
      Env.LoadCode(RefAesEnc);
      Env.SetXMM(0, Whiten);
      Env.SetXMM(1, RK[1]);
      Env.Run();
      const auto ExpRound = Env.GetXMM(0);

      fextl::vector<uint8_t> C;
      EmitVpxor(C, false, 1, 0, 8);
      EmitVaesEnc(C, false, 0, 1, 9);
      EmitRet(C);
      Env.LoadCode(C);
      std::array<uint8_t, 32> Y0 {};
      std::memcpy(Y0.data(), Plain.data(), 16);
      std::memset(Y0.data() + 16, 0xCC, 16);
      Env.SetYMM(0, Y0);
      Env.SetXMM(8, RK[0]);
      Env.SetXMM(9, RK[1]);
      Env.Run();
      const auto GotY0 = Env.GetYMM(0);
      CHECK(std::memcmp(GotY0.data(), ExpRound.data(), 16) == 0);
      CHECK(std::memcmp(GotY0.data() + 16, Zero16.data(), 16) == 0);
      CHECK(Env.GetXMM(1) == Whiten);
    }
    // Unaligned memory key on vaesenc
    {
      fextl::vector<uint8_t> C;
      EmitVaesEncMemRsi(C, false, 2, 0, 7);
      EmitRet(C);
      Env.LoadCode(C);
      std::memcpy(Env.DataBuf() + 7, RK[1].data(), 16);
      Env.SetXMM(0, Plain);
      Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
      Env.Run();
      Env.LoadCode(RefAesEnc);
      Env.SetXMM(0, Plain);
      Env.SetXMM(1, RK[1]);
      Env.Run();
      CHECK(Env.GetXMM(2) == Env.GetXMM(0));
    }
  }
}

// ============================================================================
// 5. CRC32 (8/16/32/64-bit, high byte, unaligned memory, upper-32 zeroing)
// ============================================================================

TEST_CASE("CRC32 upper-32 zero tracking disasm and execution", "[CryptoEncryptionArm64Opt][CRC32]") {
#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    // crc32 rax, rdx (F2 48 0F 38 F1 C2); mov ecx, eax (89 C1); ret (C3)
    fextl::vector<uint8_t> Code = {0xF2, 0x48, 0x0F, 0x38, 0xF1, 0xC2, 0x89, 0xC1, 0xC3};
    const auto& Lines = Env.CompileDisasm(Code);
    CHECK(CountMnemonic(Lines, "crc32cx") == 1);
    // Because OP_CRC32 is tracked in IsValueUpper32Zero, `mov ecx, eax` copies directly without uxtw/and.
    CHECK(CountMnemonic(Lines, "uxtw") == 0);
  }
#endif

  TestEnv Env(false);
  if (!Env.Features.SupportsCRC) {
    return;
  }

  const char* TestStr = "123456789";
  constexpr uint32_t ExpectedCrc32c = 0xE3069283U;

  SECTION("8-bit low, 8-bit high (bh), 16-bit, 32-bit, and 64-bit register/unaligned-mem CRC32C") {
    // 1. 64-bit on first 8 bytes + 8-bit high byte (bh) on 9th byte
    //    crc32 rax, qword [rsi+3] (F2 48 0F 38 F1 46 03)
    //    crc32 eax, bh            (F2 0F 38 F0 C7)
    //    ret                      (C3)
    {
      fextl::vector<uint8_t> C = {0xF2, 0x48, 0x0F, 0x38, 0xF1, 0x46, 0x03, 0xF2, 0x0F, 0x38, 0xF0, 0xC7, 0xC3};
      Env.LoadCode(C);
      std::memcpy(Env.DataBuf() + 3, TestStr, 9);
      Env.SetGPR(FEXCore::X86State::REG_RAX, 0xDEADBEEF'FFFFFFFFULL);
      Env.SetGPR(FEXCore::X86State::REG_RBX, static_cast<uint64_t>(static_cast<uint8_t>(TestStr[8])) << 8);
      Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
      Env.Run();
      const uint64_t Got = Env.GetGPR(FEXCore::X86State::REG_RAX);
      CHECK((Got >> 32) == 0ULL);
      CHECK((static_cast<uint32_t>(Got) ^ 0xFFFFFFFFU) == ExpectedCrc32c);
    }

    // 2. 32-bit + 16-bit + 16-bit + 8-bit across "123456789" via unaligned memory
    //    crc32 eax, dword [rsi+1] (F2 0F 38 F1 46 01)
    //    crc32 eax, word  [rsi+5] (66 F2 0F 38 F1 46 05)
    //    crc32 eax, word  [rsi+7] (66 F2 0F 38 F1 46 07)
    //    crc32 eax, byte  [rsi+9] (F2 0F 38 F0 46 09)
    //    mov rcx, rax             (48 89 C1) -- verifies upper 32 bits are 0
    //    ret                      (C3)
    {
      fextl::vector<uint8_t> C = {
        0xF2, 0x0F, 0x38, 0xF1, 0x46, 0x01, 0x66, 0xF2, 0x0F, 0x38, 0xF1, 0x46, 0x05, 0x66, 0xF2,
        0x0F, 0x38, 0xF1, 0x46, 0x07, 0xF2, 0x0F, 0x38, 0xF0, 0x46, 0x09, 0x48, 0x89, 0xC1, 0xC3,
      };
      Env.LoadCode(C);
      std::memcpy(Env.DataBuf() + 1, TestStr, 9);
      Env.SetGPR(FEXCore::X86State::REG_RAX, 0xCAFEBABE'FFFFFFFFULL);
      Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
      Env.Run();
      const uint64_t Got = Env.GetGPR(FEXCore::X86State::REG_RCX);
      CHECK((Got >> 32) == 0ULL);
      CHECK((static_cast<uint32_t>(Got) ^ 0xFFFFFFFFU) == ExpectedCrc32c);
      CHECK(RefCrc32cBytes(0xFFFFFFFFU, reinterpret_cast<const uint8_t*>(TestStr), 9) == (ExpectedCrc32c ^ 0xFFFFFFFFU));
    }
  }
}

// ============================================================================
// 6. Round-3 Interleaved SHA-1 (OpenSSL/Linux/BoringSSL schedule + SHA1NEXTE pre-sched)
// ============================================================================

TEST_CASE("SHA-1 interleaved OpenSSL schedule fusion and SHA1NEXTE pre-scheduling", "[CryptoEncryptionArm64Opt][SHA1][R3]") {
  // Build full 80-round OpenSSL-style interleaved SHA-1 block:
  //   Quad 0: paddd E0, W0; movdqa E1, ABCD; sha1rnds4 ABCD, E0, 0; sha1nexte E1, W1; sha1msg1 W0, W1
  //   Quad q (1..15): movdqa ENxt, ABCD; sha1rnds4 ABCD, ECur, q/5; sha1nexte ENxt, W[q+1];
  //                   sha1msg1 W[q], W[q+1] (for q <= 15); pxor W[q-1], W[q+1] (for q >= 1); sha1msg2 W[q-2], W[q+1] (for q >= 2)
  // Notice W[q-2]'s Msg1 (W[q-1]) and Msg2 (W[q]) are ALREADY overwritten by sha1msg1/pxor before sha1msg2 W[q-2], W[q+1] runs!
  auto BuildInterleavedSha1_80Rounds = []() {
    fextl::vector<uint8_t> C;
    auto W = [](int idx) -> uint8_t {
      return static_cast<uint8_t>(4 + (idx & 3));
    };

    EmitPaddd(C, 1, W(0));
    for (int q = 0; q < 20; ++q) {
      const uint8_t ECur = (q & 1) ? 2 : 1;
      const uint8_t ENxt = (q & 1) ? 1 : 2;
      const uint8_t Imm = static_cast<uint8_t>(q / 5);

      EmitMovdqa(C, ENxt, 0);
      EmitSha1Rnds4(C, 0, ECur, Imm);

      if (q >= 2 && q <= 17) {
        // Completes W[q+2] in slot (q+2)&3 == (q-2)&3 BEFORE sha1nexte consumes W[q+1] (already ready)
        // Wait: at quad q, W[q+1] was completed at quad q-1 (for q >= 3). Complete W[q+2] here!
        EmitSha1Msg2(C, W(q - 2), W(q + 1));
      }
      if (q < 19) {
        EmitSha1Nexte(C, ENxt, W(q + 1));
      } else {
        EmitPxor(C, 3, 3);
        EmitSha1Nexte(C, ENxt, 3);
      }
      if (q >= 1 && q <= 16) {
        // pxor W[q-1], W[q+1] prepares W[q+3] (in slot (q-1)&3)
        EmitPxor(C, W(q - 1), W(q + 1));
      }
      if (q <= 15) {
        // sha1msg1 W[q], W[q+1] begins W[q+4] (in slot q&3)
        EmitSha1Msg1(C, W(q), W(q + 1));
      }
    }
    EmitRet(C);
    return C;
  };

  const auto InterleavedCode = BuildInterleavedSha1_80Rounds();

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    const auto& Lines = Env.CompileDisasm(InterleavedCode);
    INFO(FormatDisasm(Lines));
    CHECK(CountMnemonic(Lines, "sha1su0") == 16);
    CHECK(CountMnemonic(Lines, "sha1su1") == 16);
    CHECK(CountMnemonic(Lines, "sha1h") == 20);
    CHECK(CountMnemonic(Lines, "sha1c") + CountMnemonic(Lines, "sha1m") + CountMnemonic(Lines, "sha1p") == 20);
    // Steady-state quads keep message/state in ARMv8 order with zero per-quad tbl/ext/eor/mov copies
    // (6 entry tbls for initial W0..W3 + ABCD + W0+E, and 5 exit tbls for live architectural registers).
    CHECK(CountMnemonicBeforeRet(Lines, "tbl") <= 11);
    CHECK(CountMnemonicBeforeRet(Lines, "ext") <= 3);
    CHECK(CountMnemonicBeforeRet(Lines, "eor") == 0);
    CHECK(CountMnemonicBeforeRet(Lines, "mov") <= 4);
  }
#endif

  TestEnv Env(false);
  if (!Env.Features.SupportsSHA) {
    return;
  }

  SECTION("FIPS 180-4 'abc' full 80-round interleaved SHA-1 exact execution") {
    constexpr uint32_t H0 = 0x67452301U;
    constexpr uint32_t H1 = 0xEFCDAB89U;
    constexpr uint32_t H2 = 0x98BADCFEU;
    constexpr uint32_t H3 = 0x10325476U;
    constexpr uint32_t H4 = 0xC3D2E1F0U;

    Env.LoadCode(InterleavedCode);
    Env.SetXMM32(0, {H3, H2, H1, H0});
    Env.SetXMM32(1, {0, 0, 0, H4});
    // "abc" padded 512-bit block in x86 SHA-NI word order (lane 3 = W[4k], ..., lane 0 = W[4k+3])
    Env.SetXMM32(4, {0, 0, 0, 0x61626380U});
    Env.SetXMM32(5, {0, 0, 0, 0});
    Env.SetXMM32(6, {0, 0, 0, 0});
    Env.SetXMM32(7, {24U, 0, 0, 0});
    Env.Run();

    const auto ABCD = Env.GetXMM32(0);
    const auto EVec = Env.GetXMM32(1);
    CHECK(ABCD[3] + H0 == 0xA9993E36U);
    CHECK(ABCD[2] + H1 == 0x4706816AU);
    CHECK(ABCD[1] + H2 == 0xBA3E2571U);
    CHECK(ABCD[0] + H3 == 0x7850C26CU);
    CHECK(EVec[3] + H4 == 0x9CD0D89DU);
  }

  SECTION("Negative: overwritten Msg1 without prior SHADataShuffle must not miscompile") {
    // xmm5 is overwritten by paddd (NOT a SHADataShuffle) before sha1msg2 runs,
    // and no SHADataShuffle VTBL1 existed for xmm5 before the overwrite.
    fextl::vector<uint8_t> Code;
    EmitSha1Msg1(Code, 4, 5);
    EmitPxor(Code, 4, 6);
    EmitPaddd(Code, 5, 8);
    EmitSha1Msg2(Code, 4, 7);
    EmitRet(Code);

    const std::array<uint32_t, 4> W4 = {0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U};
    const std::array<uint32_t, 4> W5 = {0x13579BDFU, 0x2468ACE0U, 0xFEDCBA98U, 0x76543210U};
    const std::array<uint32_t, 4> W6 = {0xCAFEBABEU, 0xDEADBEEFU, 0x01234567U, 0x89ABCDEFU};
    const std::array<uint32_t, 4> W7 = {0xA5A55A5AU, 0x3C3CC3C3U, 0x0F0FF0F0U, 0x12345678U};
    const std::array<uint32_t, 4> W8 = {0x01020304U, 0x05060708U, 0x090A0B0CU, 0x0D0E0F10U};

    auto T = RefSha1Msg1(W4, W5);
    for (int i = 0; i < 4; ++i) {
      T[i] ^= W6[i];
    }
    const auto ExpectedW4 = RefSha1Msg2(T, W7);
    std::array<uint32_t, 4> ExpectedW5 {};
    for (int i = 0; i < 4; ++i) {
      ExpectedW5[i] = W5[i] + W8[i];
    }

    Env.LoadCode(Code);
    Env.SetXMM32(4, W4);
    Env.SetXMM32(5, W5);
    Env.SetXMM32(6, W6);
    Env.SetXMM32(7, W7);
    Env.SetXMM32(8, W8);
    Env.Run();
    CHECK(Env.GetXMM32(4) == ExpectedW4);
    CHECK(Env.GetXMM32(5) == ExpectedW5);
  }
}

// ============================================================================
// 7. Round-3 SHA-256 dead key-shift elision, fault-safety, and OP_VTBL1 0x1e
// ============================================================================

TEST_CASE("SHA-256 dead key-shift elision, fault-safety, and pshufd 0x1e peephole", "[CryptoEncryptionArm64Opt][SHA256][R3]") {
  // Two consecutive 4-round quads with dead `pshufd xmm0, xmm0, 0xe` overwritten before a memory load (libnss3 pattern)
  auto BuildTwoQuadsDeadKeyShift = [](bool FaultLoadBeforeOverwrite, bool ReadKeyAfterQuad0, uint8_t ShufImm) {
    fextl::vector<uint8_t> C;
    EmitSha256Rnds2(C, 4, 1);
    EmitPshufd(C, 0, 0, ShufImm);
    EmitSha256Rnds2(C, 1, 4);
    if (ReadKeyAfterQuad0) {
      EmitMovdqa(C, 9, 0);
    }
    if (FaultLoadBeforeOverwrite) {
      // Potentially faulting load BEFORE xmm0 is overwritten: MUST NOT elide quad 0's pshufd!
      EmitMovdquLoadRsi(C, 8, 0);
      EmitMovdqa(C, 0, 5);
    } else {
      // Non-faulting overwrite BEFORE faulting load (libnss3 pattern): safe to elide quad 0's pshufd!
      EmitMovdqa(C, 0, 5);
      EmitMovdquLoadRsi(C, 8, 0);
    }
    EmitSha256Rnds2(C, 4, 1);
    EmitPshufd(C, 0, 0, 0x0E);
    EmitSha256Rnds2(C, 1, 4);
    EmitRet(C);
    return C;
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    // Positive: dead `pshufd xmm0, xmm0, 0xe` overwritten before faulting load is elided (only quad 1's key shift remains).
    {
      const auto& Lines = Env.CompileDisasm(BuildTwoQuadsDeadKeyShift(false, false, 0x0E));
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "sha256h") == 2);
      CHECK(CountMnemonic(Lines, "sha256h2") == 2);
      CHECK(CountMnemonic(Lines, "dup") == 1);
      CHECK(CountMnemonic(Lines, "ext") == 1);
    }
    // Positive: `pshufd xmm0, xmm0, 0x1e` (OP_VTBL1) matches the 4-round peephole AND is elided when dead.
    {
      const auto& Lines = Env.CompileDisasm(BuildTwoQuadsDeadKeyShift(false, false, 0x1E));
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "sha256h") == 2);
      CHECK(CountMnemonic(Lines, "sha256h2") == 2);
      CHECK(CountMnemonic(Lines, "tbl") == 0);
    }
    // Negative (fault safety): faulting load BEFORE xmm0 overwrite must keep quad 0's key shift!
    {
      const auto& Lines = Env.CompileDisasm(BuildTwoQuadsDeadKeyShift(true, false, 0x0E));
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "sha256h") == 2);
      CHECK(CountMnemonic(Lines, "sha256h2") == 2);
      CHECK(CountMnemonic(Lines, "dup") == 2);
      CHECK(CountMnemonic(Lines, "ext") == 2);
    }
    // Negative (live read): reading xmm0 via movdqa xmm9, xmm0 must keep quad 0's key shift!
    {
      const auto& Lines = Env.CompileDisasm(BuildTwoQuadsDeadKeyShift(false, true, 0x0E));
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "dup") == 2);
      CHECK(CountMnemonic(Lines, "ext") == 2);
    }
  }
#endif

  TestEnv Env(false);
  if (!Env.Features.SupportsSHA) {
    return;
  }

  SECTION("Live pshufd 0x1e peephole preserves exact SHA-256 state and exact shifted xmm0") {
    // Compare 1 quad with `pshufd xmm0, xmm0, 0x1e` vs 1 quad with `pshufd xmm0, xmm0, 0x0e`
    const std::array<uint32_t, 4> CDGH = {0x5BE0CD19U, 0x1F83D9ABU, 0xA54FF53AU, 0x3C6EF372U};
    const std::array<uint32_t, 4> ABEF = {0x9B05688CU, 0x510E527FU, 0xBB67AE85U, 0x6A09E667U};
    const std::array<uint32_t, 4> Key0 = {0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U};
    const std::array<uint32_t, 4> Key1 = {0x3956C25BU, 0x59F111F1U, 0x923F82A4U, 0xAB1C5ED5U};

    fextl::vector<uint8_t> RefCode;
    EmitSha256Rnds2(RefCode, 4, 1);
    EmitPshufd(RefCode, 0, 0, 0x0E);
    EmitSha256Rnds2(RefCode, 1, 4);
    EmitRet(RefCode);

    Env.LoadCode(RefCode);
    Env.SetXMM32(4, CDGH);
    Env.SetXMM32(1, ABEF);
    Env.SetXMM32(0, Key0);
    Env.Run();
    const auto ExpCDGH = Env.GetXMM32(4);
    const auto ExpABEF = Env.GetXMM32(1);

    fextl::vector<uint8_t> Code1E;
    EmitSha256Rnds2(Code1E, 4, 1);
    EmitPshufd(Code1E, 0, 0, 0x1E); // {Key0[2], Key0[3], Key0[1], Key0[0]}
    EmitSha256Rnds2(Code1E, 1, 4);
    EmitRet(Code1E);

    Env.LoadCode(Code1E);
    Env.SetXMM32(4, CDGH);
    Env.SetXMM32(1, ABEF);
    Env.SetXMM32(0, Key0);
    Env.Run();
    CHECK(Env.GetXMM32(4) == ExpCDGH);
    CHECK(Env.GetXMM32(1) == ExpABEF);
    CHECK(Env.GetXMM32(0) == std::array<uint32_t, 4> {Key0[2], Key0[3], Key0[1], Key0[0]});

    // Also verify ReadKeyAfterQuad0 preserves exact shifted xmm0 in xmm9
    const auto LiveKeyCode = BuildTwoQuadsDeadKeyShift(false, true, 0x1E);
    Env.LoadCode(LiveKeyCode);
    std::memset(Env.DataBuf(), 0x5A, 16);
    Env.SetGPR(FEXCore::X86State::REG_RSI, reinterpret_cast<uint64_t>(Env.DataBuf()));
    Env.SetXMM32(4, CDGH);
    Env.SetXMM32(1, ABEF);
    Env.SetXMM32(0, Key0);
    Env.SetXMM32(5, Key1);
    Env.Run();
    CHECK(Env.GetXMM32(9) == std::array<uint32_t, 4> {Key0[2], Key0[3], Key0[1], Key0[0]});
  }
}

// ============================================================================
// 8. Round-3 PCLMULQDQ / VPCLMULQDQ opposite-lane unwrap & shift-zero folding
// ============================================================================

TEST_CASE("PCLMULQDQ shift-zero folding and opposite-lane source unwrap", "[CryptoEncryptionArm64Opt][PCLMUL][R3]") {
#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    // psrldq xmm0, 9; pclmulqdq xmm0, xmm1, 0x01 -> zero-folded (0 pmull/pmull2)
    {
      fextl::vector<uint8_t> C;
      EmitPsrldq(C, 0, 9);
      EmitPclmulqdq(C, 0, 1, 0x01);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "pmull") == 0);
      CHECK(CountMnemonic(Lines, "pmull2") == 0);
    }
    // pslldq xmm0, 8; pclmulqdq xmm0, xmm1, 0x00 -> zero-folded (0 pmull/pmull2)
    {
      fextl::vector<uint8_t> C;
      EmitPslldq(C, 0, 8);
      EmitPclmulqdq(C, 0, 1, 0x00);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "pmull") == 0);
      CHECK(CountMnemonic(Lines, "pmull2") == 0);
    }
    // punpcklqdq xmm2, xmm0; pclmulqdq xmm2, xmm1, 0x01 -> 1-insn pmull (no ext/dup)
    {
      fextl::vector<uint8_t> C;
      EmitPunpcklqdq(C, 2, 0);
      EmitPclmulqdq(C, 2, 1, 0x01);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "pmull") == 1);
      CHECK(CountMnemonic(Lines, "pmull2") == 0);
      CHECK(CountMnemonic(Lines, "ext") == 0);
    }
    // vpunpckhqdq xmm2, xmm0, xmm3; vpclmulqdq xmm2, xmm2, xmm1, 0x10 -> 1-insn pmull2 (no ext)
    {
      fextl::vector<uint8_t> C;
      EmitVpunpckhqdq(C, false, 2, 0, 3);
      EmitVpclmulqdq(C, false, 2, 2, 1, 0x10);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonicBeforeRet(Lines, "pmull2") == 1);
      CHECK(CountMnemonicBeforeRet(Lines, "pmull") == 0);
      CHECK(CountMnemonicBeforeRet(Lines, "ext") == 0);
    }
    // pshufd xmm2, xmm0, 0x1e; pclmulqdq xmm2, xmm1, 0x10 -> 1-insn pmull2 (no ext)
    {
      fextl::vector<uint8_t> C;
      EmitPshufd(C, 2, 0, 0x1E);
      EmitPclmulqdq(C, 2, 1, 0x10);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonicBeforeRet(Lines, "pmull2") == 1);
      CHECK(CountMnemonicBeforeRet(Lines, "ext") == 0);
    }
    // vpslldq xmm2, xmm0, 8; vpclmulqdq xmm2, xmm2, xmm1, 0x01 -> 1-insn pmull (no second ext)
    {
      fextl::vector<uint8_t> C;
      EmitVpslldq(C, false, 2, 0, 8);
      EmitVpclmulqdq(C, false, 2, 2, 1, 0x01);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonicBeforeRet(Lines, "pmull") == 1);
      CHECK(CountMnemonicBeforeRet(Lines, "pmull2") == 0);
    }
    // vpsrldq xmm2, xmm0, 8; vpclmulqdq xmm2, xmm2, xmm1, 0x10 -> 1-insn pmull2 (no ext)
    {
      fextl::vector<uint8_t> C;
      EmitVpsrldq(C, false, 2, 0, 8);
      EmitVpclmulqdq(C, false, 2, 2, 1, 0x10);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonicBeforeRet(Lines, "pmull2") == 1);
      CHECK(CountMnemonicBeforeRet(Lines, "pmull") == 0);
      CHECK(CountMnemonicBeforeRet(Lines, "ext") == 0);
    }
  }
#endif

  TestEnv Env(false);
  if (!Env.Features.SupportsPMULL_128Bit) {
    return;
  }

  const std::array<uint64_t, 2> A = {0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL};
  const std::array<uint64_t, 2> B = {0xCAFEBABE1337C0DEULL, 0x8000000000000001ULL};
  const std::array<uint64_t, 2> CVal = {0x1111222233334444ULL, 0x5555666677778888ULL};
  const std::array<uint64_t, 2> Mask = {0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL};

  SECTION("Shift-zero positive and boundary negative cases") {
    // psrldq 9 + imm 0x01 -> 0
    {
      fextl::vector<uint8_t> C;
      EmitPsrldq(C, 0, 9);
      EmitPclmulqdq(C, 0, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.Run();
      CHECK(Env.GetXMM64(0) == std::array<uint64_t, 2> {0, 0});
    }
    // pslldq 8 + imm 0x00 -> 0
    {
      fextl::vector<uint8_t> C;
      EmitPslldq(C, 0, 8);
      EmitPclmulqdq(C, 0, 1, 0x00);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.Run();
      CHECK(Env.GetXMM64(0) == std::array<uint64_t, 2> {0, 0});
    }
    // Negative boundary: psrldq 7 + imm 0x01 -> high qword is (A[1] >> 56), MUST NOT zero-fold!
    {
      fextl::vector<uint8_t> C;
      EmitPsrldq(C, 0, 7);
      EmitPclmulqdq(C, 0, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.Run();
      CHECK(Env.GetXMM64(0) == RefClmul64(A[1] >> 56, B[0]));
    }
    // Negative boundary: pslldq 7 + imm 0x00 -> low qword is (A[0] << 56), MUST NOT zero-fold!
    {
      fextl::vector<uint8_t> C;
      EmitPslldq(C, 0, 7);
      EmitPclmulqdq(C, 0, 1, 0x00);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.Run();
      CHECK(Env.GetXMM64(0) == RefClmul64(A[0] << 56, B[0]));
    }
  }

  SECTION("Opposite-lane source unwrap differential execution across all producers and overwrite guard") {
    // 1. punpcklqdq xmm2, xmm0; pclmulqdq xmm2, xmm1, 0x01 -> clmul(A[0], B[0])
    {
      fextl::vector<uint8_t> C;
      EmitPunpcklqdq(C, 2, 0);
      EmitPclmulqdq(C, 2, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[0], B[0]));
    }
    // 2. punpckhqdq xmm2, xmm0; pclmulqdq xmm2, xmm1, 0x10 -> clmul(CVal[1], B[1])
    {
      fextl::vector<uint8_t> C;
      EmitPunpckhqdq(C, 2, 0);
      EmitPclmulqdq(C, 2, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(CVal[1], B[1]));
    }
    // 3. movlhps xmm2, xmm0; pclmulqdq xmm2, xmm1, 0x01 -> clmul(A[0], B[0])
    {
      fextl::vector<uint8_t> C;
      EmitMovlhps(C, 2, 0);
      EmitPclmulqdq(C, 2, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[0], B[0]));
    }
    // 4. movhlps xmm2, xmm0; pclmulqdq xmm2, xmm1, 0x10 -> clmul(A[1], B[1])
    {
      fextl::vector<uint8_t> C;
      EmitMovhlps(C, 2, 0);
      EmitPclmulqdq(C, 2, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[1], B[1]));
    }
    // 5. pslldq xmm2, 8; pclmulqdq xmm2, xmm1, 0x01 -> clmul(CVal[0], B[0])
    {
      fextl::vector<uint8_t> C;
      EmitPslldq(C, 2, 8);
      EmitPclmulqdq(C, 2, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(CVal[0], B[0]));
    }
    // 6. psrldq xmm2, 8; pclmulqdq xmm2, xmm1, 0x10 -> clmul(CVal[1], B[1])
    {
      fextl::vector<uint8_t> C;
      EmitPsrldq(C, 2, 8);
      EmitPclmulqdq(C, 2, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(CVal[1], B[1]));
    }
    // 7. pshufd xmm2, xmm0, 0x1e; pclmulqdq xmm2, xmm1, 0x10 -> clmul(A[1], B[1])
    {
      fextl::vector<uint8_t> C;
      EmitPshufd(C, 2, 0, 0x1E);
      EmitPclmulqdq(C, 2, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(2, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[1], B[1]));
    }
    // 8. Negative overwrite guard: xmm0 overwritten after movlhps xmm3, xmm0 before pclmulqdq xmm3, xmm1, 0x01
    {
      fextl::vector<uint8_t> C;
      EmitMovlhps(C, 3, 0);
      EmitPxor(C, 0, 4);
      EmitPclmulqdq(C, 3, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(3, CVal);
      Env.SetXMM64(4, Mask);
      Env.Run();
      CHECK(Env.GetXMM64(3) == RefClmul64(A[0], B[0]));
    }
    // 9. Negative overwrite guard: xmm0 overwritten after pshufd xmm3, xmm0, 0x0e before pclmulqdq xmm3, xmm1, 0x10
    {
      fextl::vector<uint8_t> C;
      EmitPshufd(C, 3, 0, 0x0E);
      EmitPxor(C, 0, 4);
      EmitPclmulqdq(C, 3, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(3, CVal);
      Env.SetXMM64(4, Mask);
      Env.Run();
      CHECK(Env.GetXMM64(3) == RefClmul64(A[1], B[1]));
    }
    // 10. VEX 3-op vpunpckhqdq / vpslldq 8 / vpsrldq 8 opposite-lane unwraps
    {
      fextl::vector<uint8_t> C;
      EmitVpunpckhqdq(C, false, 2, 0, 3);
      EmitVpclmulqdq(C, false, 2, 2, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.SetXMM64(3, CVal);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[1], B[1]));
    }
    {
      fextl::vector<uint8_t> C;
      EmitVpslldq(C, false, 2, 0, 8);
      EmitVpclmulqdq(C, false, 2, 2, 1, 0x01);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[0], B[0]));
    }
    {
      fextl::vector<uint8_t> C;
      EmitVpsrldq(C, false, 2, 0, 8);
      EmitVpclmulqdq(C, false, 2, 2, 1, 0x10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM64(0, A);
      Env.SetXMM64(1, B);
      Env.Run();
      CHECK(Env.GetXMM64(2) == RefClmul64(A[1], B[1]));
    }
  }
}

// ============================================================================
// 9. Round-3 VEX Ping-Pong AES-128/256, AESIMC(0), AESKEYGENASSIST(0, 0xFF), State==PreXor
// ============================================================================

TEST_CASE("VEX ping-pong AES-128/256 fusion, AESIMC(0), AESKEYGENASSIST(0, 0xff), and State==PreXor", "[CryptoEncryptionArm64Opt][AES]["
                                                                                                      "R3]") {
  // 5-round 3-op VEX ping-pong AES-128 chain
  fextl::vector<uint8_t> PingPong128;
  EmitVpxor(PingPong128, false, 1, 0, 8);
  EmitVaesEnc(PingPong128, false, 0, 1, 9);
  EmitVaesEnc(PingPong128, false, 1, 0, 10);
  EmitVaesEnc(PingPong128, false, 0, 1, 11);
  EmitVaesEnc(PingPong128, false, 1, 0, 12);
  EmitVaesEncLast(PingPong128, false, 0, 1, 13);
  EmitRet(PingPong128);

  // 256-bit VEX ping-pong whitening + round
  fextl::vector<uint8_t> PingPong256;
  EmitVpxor(PingPong256, true, 1, 0, 8);
  EmitVaesEnc(PingPong256, true, 0, 1, 9);
  EmitVaesEncLast(PingPong256, true, 1, 0, 10);
  EmitRet(PingPong256);

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    // 5-round VEX ping-pong AES-128: dead vpxor + all 3 intermediate round eors elided
    // (only live Round-4 xmm1 eor + final Round-5 xmm0 eor remain before ret!).
    {
      const auto& Lines = Env.CompileDisasm(PingPong128);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonicBeforeRet(Lines, "aese") == 5);
      CHECK(CountMnemonicBeforeRet(Lines, "aesmc") == 4);
      CHECK(CountMnemonicBeforeRet(Lines, "eor") == 2);
    }
    // 256-bit VEX ping-pong whitening: both low and high dead vpxors eliminated
    // (4 eors total: 2 for live Round-1 ymm0 + 2 for final Round-2 ymm1, down from 6).
    {
      const auto& Lines = Env.CompileDisasm(PingPong256);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonicBeforeRet(Lines, "aese") == 4);
      CHECK(CountMnemonicBeforeRet(Lines, "aesmc") == 2);
      CHECK(CountMnemonicBeforeRet(Lines, "eor") == 4);
    }
    // aesimc(0) -> zero-folded with 0 aesimc instructions
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 0);
      EmitAesImc(C, 1, 0);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "aesimc") == 0);
    }
    // aeskeygenassist(0, 0xff) -> 0 aese, 0 tbl
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 0);
      EmitAesKeyGenAssist(C, 1, 0, 0xFF);
      EmitRet(C);
      const auto& Lines = Env.CompileDisasm(C);
      INFO(FormatDisasm(Lines));
      CHECK(CountMnemonic(Lines, "aese") == 0);
      CHECK(CountMnemonic(Lines, "tbl") == 0);
    }
  }
#endif

  TestEnv Env(false);
  if (!Env.Features.SupportsAES) {
    return;
  }

  const std::array<uint8_t, 16> Plain = {0x32, 0x43, 0xF6, 0xA8, 0x88, 0x5A, 0x30, 0x8D, 0x31, 0x31, 0x98, 0xA2, 0xE0, 0x37, 0x07, 0x34};
  const std::array<uint8_t, 16> PlainHi = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF};
  const std::array<std::array<uint8_t, 16>, 6> RK = {{
    {0x2B, 0x7E, 0x15, 0x16, 0x28, 0xAE, 0xD2, 0xA6, 0xAB, 0xF7, 0x15, 0x88, 0x09, 0xCF, 0x4F, 0x3C},
    {0xA0, 0xFA, 0xFE, 0x17, 0x88, 0x54, 0x2C, 0xB1, 0x23, 0xA3, 0x39, 0x39, 0x2A, 0x6C, 0x76, 0x05},
    {0xF2, 0xC2, 0x95, 0xF2, 0x7A, 0x96, 0xB9, 0x43, 0x59, 0x35, 0x80, 0x7A, 0x73, 0x59, 0xF6, 0x7F},
    {0x3D, 0x80, 0x47, 0x7D, 0x47, 0x16, 0xFE, 0x3E, 0x1E, 0x23, 0x7E, 0x44, 0x6D, 0x7A, 0x88, 0x3B},
    {0xEF, 0x44, 0xA5, 0x41, 0xA8, 0x52, 0x5B, 0x7F, 0xB6, 0x71, 0x25, 0x3B, 0xDB, 0x0B, 0xAD, 0x00},
    {0xD4, 0xD1, 0xC6, 0xF8, 0x7C, 0x83, 0x9D, 0x87, 0xCA, 0xF2, 0xB8, 0xBC, 0x11, 0xF9, 0x15, 0xBC},
  }};
  const std::array<uint8_t, 16> Zero16 {};

  // Single-instruction reference helpers
  fextl::vector<uint8_t> RefEnc;
  EmitAesEnc(RefEnc, 0, 1);
  EmitRet(RefEnc);
  fextl::vector<uint8_t> RefEncLast;
  EmitAesEncLast(RefEncLast, 0, 1);
  EmitRet(RefEncLast);

  auto StepEnc = [&](std::array<uint8_t, 16> S, std::array<uint8_t, 16> K) {
    Env.LoadCode(RefEnc);
    Env.SetXMM(0, S);
    Env.SetXMM(1, K);
    Env.Run();
    return Env.GetXMM(0);
  };
  auto StepEncLast = [&](std::array<uint8_t, 16> S, std::array<uint8_t, 16> K) {
    Env.LoadCode(RefEncLast);
    Env.SetXMM(0, S);
    Env.SetXMM(1, K);
    Env.Run();
    return Env.GetXMM(0);
  };

  SECTION("5-round VEX ping-pong AES-128 preserves exact final xmm0, live xmm1, and zeroed upper YMM") {
    std::array<uint8_t, 16> S {};
    for (int i = 0; i < 16; ++i) {
      S[i] = static_cast<uint8_t>(Plain[i] ^ RK[0][i]);
    }
    S = StepEnc(S, RK[1]);
    S = StepEnc(S, RK[2]);
    S = StepEnc(S, RK[3]);
    const auto ExpXmm1 = StepEnc(S, RK[4]);
    const auto ExpXmm0 = StepEncLast(ExpXmm1, RK[5]);

    Env.LoadCode(PingPong128);
    std::array<uint8_t, 32> Y0 {}, Y1 {};
    std::memcpy(Y0.data(), Plain.data(), 16);
    std::memset(Y0.data() + 16, 0xAB, 16);
    std::memset(Y1.data(), 0xCD, 32);
    Env.SetYMM(0, Y0);
    Env.SetYMM(1, Y1);
    for (int i = 0; i < 6; ++i) {
      Env.SetXMM(8 + i, RK[i]);
    }
    Env.Run();

    const auto GotY0 = Env.GetYMM(0);
    const auto GotY1 = Env.GetYMM(1);
    CHECK(std::memcmp(GotY0.data(), ExpXmm0.data(), 16) == 0);
    CHECK(std::memcmp(GotY0.data() + 16, Zero16.data(), 16) == 0);
    CHECK(std::memcmp(GotY1.data(), ExpXmm1.data(), 16) == 0);
    CHECK(std::memcmp(GotY1.data() + 16, Zero16.data(), 16) == 0);
  }

  SECTION("Negative VEX ping-pong: Key==DestXMM alias and live intermediate DestXMM read") {
    // 1. Key == DestXMM: `vpxor xmm1, xmm0, xmm8; vaesenc xmm0, xmm1, xmm9; vaesenc xmm1, xmm0, xmm1`
    {
      std::array<uint8_t, 16> Whiten {};
      for (int i = 0; i < 16; ++i) {
        Whiten[i] = static_cast<uint8_t>(Plain[i] ^ RK[0][i]);
      }
      const auto R1 = StepEnc(Whiten, RK[1]);
      const auto R2 = StepEnc(R1, Whiten);

      fextl::vector<uint8_t> C;
      EmitVpxor(C, false, 1, 0, 8);
      EmitVaesEnc(C, false, 0, 1, 9);
      EmitVaesEnc(C, false, 1, 0, 1);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, Plain);
      Env.SetXMM(8, RK[0]);
      Env.SetXMM(9, RK[1]);
      Env.Run();
      CHECK(Env.GetXMM(0) == R1);
      CHECK(Env.GetXMM(1) == R2);
    }

    // 2. Intermediate read of xmm1 (`movdqa xmm7, xmm1`) must prevent dead vpxor elision
    {
      std::array<uint8_t, 16> Whiten {};
      for (int i = 0; i < 16; ++i) {
        Whiten[i] = static_cast<uint8_t>(Plain[i] ^ RK[0][i]);
      }
      const auto R1 = StepEnc(Whiten, RK[1]);
      const auto R2 = StepEnc(R1, RK[2]);

      fextl::vector<uint8_t> C;
      EmitVpxor(C, false, 1, 0, 8);
      EmitVaesEnc(C, false, 0, 1, 9);
      EmitMovdqa(C, 7, 1);
      EmitVaesEnc(C, false, 1, 0, 10);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, Plain);
      Env.SetXMM(8, RK[0]);
      Env.SetXMM(9, RK[1]);
      Env.SetXMM(10, RK[2]);
      Env.Run();
      CHECK(Env.GetXMM(7) == Whiten);
      CHECK(Env.GetXMM(0) == R1);
      CHECK(Env.GetXMM(1) == R2);
    }
  }

  SECTION("256-bit VEX ping-pong AES whitening exact low and high lane execution") {
    std::array<uint8_t, 16> LoW {}, HiW {};
    for (int i = 0; i < 16; ++i) {
      LoW[i] = static_cast<uint8_t>(Plain[i] ^ RK[0][i]);
      HiW[i] = static_cast<uint8_t>(PlainHi[i] ^ RK[3][i]);
    }
    const auto LoR1 = StepEnc(LoW, RK[1]);
    const auto HiR1 = StepEnc(HiW, RK[4]);
    const auto LoR2 = StepEncLast(LoR1, RK[2]);
    const auto HiR2 = StepEncLast(HiR1, RK[5]);

    std::array<uint8_t, 32> YPlain {}, YK0 {}, YK1 {}, YK2 {};
    std::memcpy(YPlain.data(), Plain.data(), 16);
    std::memcpy(YPlain.data() + 16, PlainHi.data(), 16);
    std::memcpy(YK0.data(), RK[0].data(), 16);
    std::memcpy(YK0.data() + 16, RK[3].data(), 16);
    std::memcpy(YK1.data(), RK[1].data(), 16);
    std::memcpy(YK1.data() + 16, RK[4].data(), 16);
    std::memcpy(YK2.data(), RK[2].data(), 16);
    std::memcpy(YK2.data() + 16, RK[5].data(), 16);

    Env.LoadCode(PingPong256);
    Env.SetYMM(0, YPlain);
    Env.SetYMM(8, YK0);
    Env.SetYMM(9, YK1);
    Env.SetYMM(10, YK2);
    Env.Run();

    const auto GotY0 = Env.GetYMM(0);
    const auto GotY1 = Env.GetYMM(1);
    CHECK(std::memcmp(GotY0.data(), LoR1.data(), 16) == 0);
    CHECK(std::memcmp(GotY0.data() + 16, HiR1.data(), 16) == 0);
    CHECK(std::memcmp(GotY1.data(), LoR2.data(), 16) == 0);
    CHECK(std::memcmp(GotY1.data() + 16, HiR2.data(), 16) == 0);
  }

  SECTION("AESIMC(0), AESKEYGENASSIST(0, 0x00/0xFF/0x1B), and EmitAESRound State==PreXor") {
    // aesimc(0) == 0
    {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 0);
      EmitAesImc(C, 1, 0);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(1, Plain);
      Env.Run();
      CHECK(Env.GetXMM(1) == Zero16);
    }
    // aeskeygenassist(0, Rcon) -> {0x63636363, 0x63636363^Rcon, 0x63636363, 0x63636363^Rcon}
    for (uint8_t Rcon : {uint8_t {0x00}, uint8_t {0xFF}, uint8_t {0x1B}}) {
      fextl::vector<uint8_t> C;
      EmitPxor(C, 0, 0);
      EmitAesKeyGenAssist(C, 1, 0, Rcon);
      EmitRet(C);
      Env.LoadCode(C);
      Env.Run();
      const uint32_t S0 = 0x63636363U;
      const uint32_t S1 = 0x63636363U ^ Rcon;
      CHECK(Env.GetXMM32(1) == std::array<uint32_t, 4> {S0, S1, S0, S1});
    }
    // State == PreXor in EmitAESRound: `aesenc xmm0, xmm0; aesenc xmm0, xmm1`
    // Round 1 produces R1 = AESEnc(Plain, Plain), which fuses PreXor=Plain into Round 2 ->
    // Wait: `aesenc xmm0, xmm0` sets Key=xmm0; next `aesenc xmm0, xmm1` has State=R1 != PreXor.
    // To hit State == PreXor directly in EmitAESRound: `pxor xmm0, xmm0`? No, `aesenc xmm0, xmm1`
    // where prior op was `pxor xmm0, xmm0` is already folded in Crypto.cpp; hitting State == PreXor
    // when State is non-zero: `pxor xmm0, xmm0` bypassed via `movdqa xmm2, xmm0; pxor xmm0, xmm2; aesenc xmm0, xmm1`
    // (`pxor xmm0, xmm2` produces VXor(xmm0, xmm0) -> State == PreXor!).
    {
      const auto ExpZeroEnc = StepEnc(Zero16, RK[1]);
      fextl::vector<uint8_t> C;
      EmitMovdqa(C, 2, 0);
      EmitPxor(C, 0, 2);
      EmitAesEnc(C, 0, 1);
      EmitRet(C);
      Env.LoadCode(C);
      Env.SetXMM(0, Plain);
      Env.SetXMM(1, RK[1]);
      Env.Run();
      CHECK(Env.GetXMM(0) == ExpZeroEnc);
    }
  }
}

// ============================================================================
// 10. Round-3 PassManager CFG-edge requirement gating & AVXHighPromotion equivalence
// ============================================================================

TEST_CASE("PassManager AVXHighPromotion CFG-edge gating preserves self-loop promotion and straight-line output", "[CryptoEncryptionArm64Opt"
                                                                                                                 "][PassManager][R3]") {
  // Single-block AVX2 self-loop:
  //   loop: vpaddd ymm0, ymm0, ymm1 (c5 fd fe c1)
  //         dec rcx                 (48 ff c9)
  //         jnz loop                (75 f7)
  //         ret                     (c3)
  const fextl::vector<uint8_t> Avx2SelfLoop = {
    0xC5, 0xFD, 0xFE, 0xC1, 0x48, 0xFF, 0xC9, 0x75, 0xF7, 0xC3,
  };

  // Straight-line single-block AVX2 (no CFG edge -> PassManager skips AVXHighPromotion):
  //   vpaddd ymm0, ymm0, ymm1 (c5 fd fe c1)
  //   vpxor  ymm0, ymm0, ymm2 (c5 fd ef c2)
  //   ret                     (c3)
  const fextl::vector<uint8_t> Avx2Straight = {
    0xC5, 0xFD, 0xFE, 0xC1, 0xC5, 0xFD, 0xEF, 0xC2, 0xC3,
  };

#ifdef VIXL_DISASSEMBLER
  {
    TestEnv Env(true, true);
    const auto& LoopLines = Env.CompileDisasm(Avx2SelfLoop);
    INFO(FormatDisasm(LoopLines));
    // AVXHighPromotion must STILL run on a single-block self-loop (BlockCount == 1, HasCFGEdge == true)
    // and promote ymm0/ymm1 high halves out of the loop body (at most 1 ldp/ldr + 1 str before ret epilogue).
    CHECK(CountMnemonicBeforeRet(LoopLines, "ldr") <= 2);
    CHECK(CountMnemonicBeforeRet(LoopLines, "str") <= 1);
  }
#endif

  TestEnv Env(false);
  SECTION("Straight-line and single-block self-loop AVX2 produce exact 256-bit results") {
    const std::array<uint64_t, 4> Y0 = {0x0000000200000001ULL, 0x0000000400000003ULL, 0x0000000600000005ULL, 0x0000000800000007ULL};
    const std::array<uint64_t, 4> Y1 = {0x0000000100000001ULL, 0x0000000100000001ULL, 0x0000000200000002ULL, 0x0000000300000003ULL};
    const std::array<uint64_t, 4> Y2 = {0x1111111122222222ULL, 0x3333333344444444ULL, 0x5555555566666666ULL, 0x7777777788888888ULL};

    Env.LoadCode(Avx2SelfLoop);
    Env.SetYMM64(0, Y0);
    Env.SetYMM64(1, Y1);
    Env.SetGPR(FEXCore::X86State::REG_RCX, 10);
    Env.Run();
    const auto GotLoop = Env.GetYMM64(0);
    CHECK(GotLoop[0] == 0x0000000C0000000BULL);
    CHECK(GotLoop[1] == 0x0000000E0000000DULL);
    CHECK(GotLoop[2] == 0x0000001A00000019ULL);
    CHECK(GotLoop[3] == 0x0000002600000025ULL);

    Env.LoadCode(Avx2Straight);
    Env.SetYMM64(0, Y0);
    Env.SetYMM64(1, Y1);
    Env.SetYMM64(2, Y2);
    Env.Run();
    const auto GotStraight = Env.GetYMM64(0);
    CHECK(GotStraight[0] == (0x0000000300000002ULL ^ Y2[0]));
    CHECK(GotStraight[1] == (0x0000000500000004ULL ^ Y2[1]));
    CHECK(GotStraight[2] == (0x0000000800000007ULL ^ Y2[2]));
    CHECK(GotStraight[3] == (0x0000000B0000000AULL ^ Y2[3]));
  }
}
