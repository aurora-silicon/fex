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
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#ifdef VIXL_SIMULATOR
#include <aarch64/decoder-aarch64.h>
#include <aarch64/simulator-aarch64.h>
#include <csetjmp>
#include <csignal>
#endif

#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <sys/mman.h>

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

uint64_t LoadElemFromMem(const uint8_t* Ptr, uint32_t ElemBytes) {
  uint64_t Val = 0;
  std::memcpy(&Val, Ptr, ElemBytes);
  return Val;
}

void StoreElemToMem(uint8_t* Ptr, uint32_t ElemBytes, uint64_t Val) {
  std::memcpy(Ptr, &Val, ElemBytes);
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
  if ((((UA ^ UB ^ Res) & 0x10ULL) != 0)) {
    Flags |= RFLAGS_AF;
  }
  return Flags;
}

struct OracleResult {
  uint64_t RDI;
  uint64_t RSI;
  uint64_t RCX;
  uint64_t ArithFlags;
};

OracleResult RefRepScas(uint32_t ElemBytes, bool REPE, bool Backward, bool Addr32, uint64_t RAX, uint64_t RDI, uint64_t RCX,
                        uint64_t InitArithFlags) {
  OracleResult Out {RDI, 0, RCX, InitArithFlags & RFLAGS_ARITH_MASK};
  uint64_t Count = Addr32 ? (RCX & 0xFFFF'FFFFULL) : RCX;
  if (Count == 0) {
    return Out;
  }

  uint64_t Ptr = Addr32 ? (RDI & 0xFFFF'FFFFULL) : RDI;
  const int64_t Step = Backward ? -static_cast<int64_t>(ElemBytes) : static_cast<int64_t>(ElemBytes);

  while (Count != 0) {
    const uint64_t MemVal = LoadElemFromMem(reinterpret_cast<const uint8_t*>(Ptr), ElemBytes);
    Out.ArithFlags = CalcSubFlags(ElemBytes, RAX, MemVal);
    Ptr = Addr32 ? ((Ptr + Step) & 0xFFFF'FFFFULL) : (Ptr + Step);
    --Count;
    const bool ZF = (Out.ArithFlags & RFLAGS_ZF) != 0;
    if (REPE ? !ZF : ZF) {
      break;
    }
  }

  Out.RDI = Ptr;
  Out.RCX = Count;
  return Out;
}

OracleResult RefRepCmps(uint32_t ElemBytes, bool REPE, bool Backward, bool Addr32, uint64_t RDI, uint64_t RSI, uint64_t RCX,
                        uint64_t InitArithFlags, uint64_t SrcSegBase = 0) {
  OracleResult Out {RDI, RSI, RCX, InitArithFlags & RFLAGS_ARITH_MASK};
  uint64_t Count = Addr32 ? (RCX & 0xFFFF'FFFFULL) : RCX;
  if (Count == 0) {
    return Out;
  }

  uint64_t DstPtr = Addr32 ? (RDI & 0xFFFF'FFFFULL) : RDI;
  uint64_t SrcPtr = Addr32 ? (RSI & 0xFFFF'FFFFULL) : RSI;
  const int64_t Step = Backward ? -static_cast<int64_t>(ElemBytes) : static_cast<int64_t>(ElemBytes);

  while (Count != 0) {
    const uint64_t DstVal = LoadElemFromMem(reinterpret_cast<const uint8_t*>(DstPtr), ElemBytes);
    const uint64_t SrcVal = LoadElemFromMem(reinterpret_cast<const uint8_t*>(SrcPtr + SrcSegBase), ElemBytes);
    Out.ArithFlags = CalcSubFlags(ElemBytes, SrcVal, DstVal);
    DstPtr = Addr32 ? ((DstPtr + Step) & 0xFFFF'FFFFULL) : (DstPtr + Step);
    SrcPtr = Addr32 ? ((SrcPtr + Step) & 0xFFFF'FFFFULL) : (SrcPtr + Step);
    --Count;
    const bool ZF = (Out.ArithFlags & RFLAGS_ZF) != 0;
    if (REPE ? !ZF : ZF) {
      break;
    }
  }

  Out.RDI = DstPtr;
  Out.RSI = SrcPtr;
  Out.RCX = Count;
  return Out;
}

// x86-64 code builders.
void AppendPushR10Popfq(fextl::vector<uint8_t>& Out) {
  // push r10; popfq
  Out.insert(Out.end(), {0x41, 0x52, 0x9D});
}

void AppendPushfqPopR11(fextl::vector<uint8_t>& Out) {
  // pushfq; pop r11
  Out.insert(Out.end(), {0x9C, 0x41, 0x5B});
}

void AppendRepScas(fextl::vector<uint8_t>& Out, uint32_t ElemBytes, bool REPE, bool Addr32 = false) {
  if (Addr32) {
    Out.push_back(0x67);
  }
  Out.push_back(REPE ? 0xF3 : 0xF2);
  if (ElemBytes == 2) {
    Out.push_back(0x66);
  } else if (ElemBytes == 8) {
    Out.push_back(0x48);
  }
  Out.push_back(ElemBytes == 1 ? 0xAE : 0xAF);
}

void AppendRepCmps(fextl::vector<uint8_t>& Out, uint32_t ElemBytes, bool REPE, bool Addr32 = false, uint8_t SegPrefix = 0) {
  if (Addr32) {
    Out.push_back(0x67);
  }
  if (SegPrefix != 0) {
    Out.push_back(SegPrefix); // 0x64 = FS:, 0x65 = GS:
  }
  Out.push_back(REPE ? 0xF3 : 0xF2);
  if (ElemBytes == 2) {
    Out.push_back(0x66);
  } else if (ElemBytes == 8) {
    Out.push_back(0x48);
  }
  Out.push_back(ElemBytes == 1 ? 0xA6 : 0xA7);
}

struct RepScanEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};

  static constexpr size_t PageSize = 4096;
  // Layout (12 pages = 48 KiB):
  //   Page 0: Code
  //   Page 1: Stack
  //   Page 2: GuardBeforeA (PROT_NONE)
  //   Page 3..5: BufA (3 contiguous mapped pages = 12 KiB)
  //   Page 6: GuardAfterA (PROT_NONE)
  //   Page 7: GuardBeforeB (PROT_NONE)
  //   Page 8..10: BufB (3 contiguous mapped pages = 12 KiB)
  //   Page 11: GuardAfterB (PROT_NONE)
  static constexpr size_t TotalMemSize = PageSize * 12;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'5678ULL;

  explicit RepScanEnv(bool TSOEnabled = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, TSOEnabled ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(!TSOEnabled);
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

    REQUIRE(mprotect(GuardBeforeA(), PageSize, PROT_NONE) == 0);
    REQUIRE(mprotect(GuardAfterA(), PageSize, PROT_NONE) == 0);
    REQUIRE(mprotect(GuardBeforeB(), PageSize, PROT_NONE) == 0);
    REQUIRE(mprotect(GuardAfterB(), PageSize, PROT_NONE) == 0);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~RepScanEnv() {
    if (Mem && Mem != MAP_FAILED) {
      mprotect(GuardBeforeA(), PageSize, PROT_READ | PROT_WRITE);
      mprotect(GuardAfterA(), PageSize, PROT_READ | PROT_WRITE);
      mprotect(GuardBeforeB(), PageSize, PROT_READ | PROT_WRITE);
      mprotect(GuardAfterB(), PageSize, PROT_READ | PROT_WRITE);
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
  uint8_t* StackTop() const {
    return Mem + PageSize + 2048;
  }
  uint8_t* GuardBeforeA() const {
    return Mem + PageSize * 2;
  }
  uint8_t* BufA() const {
    return Mem + PageSize * 3;
  }
  uint8_t* GuardAfterA() const {
    return Mem + PageSize * 6;
  }
  uint8_t* GuardBeforeB() const {
    return Mem + PageSize * 7;
  }
  uint8_t* BufB() const {
    return Mem + PageSize * 8;
  }
  uint8_t* GuardAfterB() const {
    return Mem + PageSize * 11;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= PageSize);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  FEXCore::Context::ContextImpl::CompileCodeResult Compile(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 256) {
    LoadCode(Bytes);
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, CodeRIP(), MaxInst, false, false);
    return Impl()->CompileCode(Thread, CodeRIP(), MaxInst);
  }

  void RunLoadedGuest(uint64_t RAX, uint64_t RDI, uint64_t RSI, uint64_t RCX, uint64_t InitRFLAGS) {
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = RAX;
    Frame->State.gregs[FEXCore::X86State::REG_RDI] = RDI;
    Frame->State.gregs[FEXCore::X86State::REG_RSI] = RSI;
    Frame->State.gregs[FEXCore::X86State::REG_RCX] = RCX;
    Frame->State.gregs[FEXCore::X86State::REG_R10] = InitRFLAGS | 0x202ULL;
    Frame->State.gregs[FEXCore::X86State::REG_R11] = 0;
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

class DynamicInsnCounter final : public vixl::aarch64::DecoderVisitor {
public:
  uint64_t Count = 0;
  void Visit(vixl::aarch64::Metadata*, const vixl::aarch64::Instruction*) override {
    ++Count;
  }
};

struct SimExecResult {
  bool Faulted = false;
  uint64_t DynamicInsns = 0;
  uintptr_t FaultPC = 0;
  uint64_t RDI = 0;
  uint64_t RSI = 0;
  uint64_t RCX = 0;
  uint32_t NZCV = 0;
};

// Executes a single compiled block directly on a standalone VIXL Simulator, counting dynamic ARM64 instructions
// and capturing exact architectural SRA register + NZCV state on completion or SIGSEGV fault.
SimExecResult RunCompiledOnVixlSim(RepScanEnv& Env, const FEXCore::Context::ContextImpl::CompileCodeResult& Res, uint64_t RAX,
                                   uint64_t RDI, uint64_t RSI, uint64_t RCX, bool Backward, uint32_t InitNZCV = 0xA000'0000U) {
  REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
  const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();

  vixl::aarch64::Decoder Decoder;
  DynamicInsnCounter Counter;
  Decoder.AppendVisitor(&Counter);
  vixl::aarch64::Simulator Sim(&Decoder);

  auto* Frame = Env.Thread->CurrentFrame;
  auto* SP = reinterpret_cast<uint64_t*>(Env.StackTop());
  *SP = RepScanEnv::SentinelStopRIP;
  Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
  Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] = Backward ? 0xFF : 0x01;
  Frame->State.rip = Env.CodeRIP();

  Sim.WriteXRegister(28, reinterpret_cast<uintptr_t>(Frame));
  Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RSP], reinterpret_cast<uintptr_t>(SP));
  Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RAX], RAX);
  Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RDI], RDI);
  Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RSI], RSI);
  Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RCX], RCX);
  Sim.ReadNzcv().SetRawValue(InitNZCV);
  Sim.WriteXRegister(30, reinterpret_cast<uintptr_t>(vixl::aarch64::Simulator::kEndOfSimAddress));

  // Step instructions directly while PC stays within the compiled block (main body + cold stubs + exit thunk).
  // Stopping the instant PC exits [BlockStart, BlockEnd) avoids needing Dispatcher/L1 runtime infrastructure
  // while counting exact dynamic ARM64 instructions executed by the compiled block.
  const uintptr_t BlockStart = reinterpret_cast<uintptr_t>(Res.CompiledCode.BlockBegin);
  const uintptr_t BlockEnd = BlockStart + Res.CompiledCode.Size;
  const uint8_t* EntryPtr = Res.CompiledCode.EntryPoints.at(Env.CodeRIP());
  Sim.WritePc(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPtr));

  SimExecResult Out {};
  {
    ScopedSegvCatcher Guard;
    if (sigsetjmp(g_FaultJmp, 1) == 0) {
      g_InFaultTest = 1;
      while (true) {
        const uintptr_t PC = reinterpret_cast<uintptr_t>(Sim.ReadPc());
        if (PC < BlockStart || PC >= BlockEnd) {
          break;
        }
        Sim.ExecuteInstruction();
      }
      g_InFaultTest = 0;
    } else {
      Out.Faulted = true;
      Out.FaultPC = reinterpret_cast<uintptr_t>(Sim.ReadPc());
    }
  }

  Out.DynamicInsns = Counter.Count;
  Out.RDI = Sim.ReadXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RDI]);
  Out.RSI = Sim.ReadXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RSI]);
  Out.RCX = Sim.ReadXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RCX]);
  Out.NZCV = Sim.ReadNzcv().GetRawValue();
  return Out;
}
#endif

} // namespace

TEST_CASE("RepScan - Zero count leaves memory untouched (PROT_NONE) and all 6 x86 flags intact") {
  RepScanEnv Env;

  constexpr std::array<uint64_t, 6> FlagPatterns = {
    0x000ULL,
    RFLAGS_ARITH_MASK,
    RFLAGS_CF | RFLAGS_PF | RFLAGS_ZF,
    RFLAGS_AF | RFLAGS_SF | RFLAGS_OF,
    RFLAGS_CF | RFLAGS_OF,
    RFLAGS_PF | RFLAGS_AF | RFLAGS_SF,
  };

  for (const bool IsCmps : {false, true}) {
    for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
      for (const bool REPE : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        if (IsCmps) {
          AppendRepCmps(Code, ElemBytes, REPE);
        } else {
          AppendRepScas(Code, ElemBytes, REPE);
        }
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        for (const bool Backward : {false, true}) {
          for (const uint64_t Pat : FlagPatterns) {
            const uint64_t InitRDI = reinterpret_cast<uint64_t>(Env.GuardAfterA());
            const uint64_t InitRSI = reinterpret_cast<uint64_t>(Env.GuardAfterB());
            const uint64_t InitFlags = Pat | (Backward ? RFLAGS_DF : 0ULL);

            Env.RunLoadedGuest(0x1234'5678'9ABC'DEF0ULL, InitRDI, InitRSI, 0, InitFlags);

            const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
            INFO("ZeroCount IsCmps=" << IsCmps << " ElemBytes=" << ElemBytes << " REPE=" << REPE << " Backward=" << Backward << " Pat=0x"
                                     << std::hex << Pat);
            REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == InitRDI);
            REQUIRE(Gregs[FEXCore::X86State::REG_RSI] == InitRSI);
            REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == 0);
            REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Pat);
          }
        }
      }
    }
  }
}

TEST_CASE("RepScan - Exhaustive SCAS matrix (all widths, REPE/REPNE, DF=0/1, all lengths/lanes, upper RAX garbage, all 6 flags)") {
  RepScanEnv Env;

  // Values chosen to exercise CF, ZF, SF, OF, PF, AF across 8/16/32/64-bit subtractions.
  constexpr std::array<uint64_t, 5> DiffValues = {
    0x0000'0000'0000'0000ULL,
    0x8000'0000'8000'8080ULL,
    0x7FFF'FFFF'7FFF'7F7FULL,
    0x0000'0000'0000'0010ULL,
    0xFFFF'FFFF'FFFF'FFFFULL,
  };
  constexpr uint64_t NeedleBase = 0xDEAD'BEEF'5A3C'1F29ULL;
  constexpr uint64_t FillBase = 0xCAFE'BABE'A5C3'E0D6ULL;
  constexpr std::array<size_t, 16> Lengths = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 260};

  for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    const size_t Lanes = 16 / ElemBytes;
    for (const bool REPE : {false, true}) {
      fextl::vector<uint8_t> Code;
      AppendPushR10Popfq(Code);
      AppendRepScas(Code, ElemBytes, REPE);
      AppendPushfqPopR11(Code);
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      for (const bool Backward : {false, true}) {
        for (const size_t Len : Lengths) {
          // Build candidate stop positions: none (exhaust), first, every lane in chunk 0 & chunk 1, last.
          fextl::vector<size_t> StopPositions;
          StopPositions.push_back(Len); // exhaust (no trigger)
          StopPositions.push_back(0);
          if (Len > 1) {
            StopPositions.push_back(Len - 1);
          }
          for (size_t k = 1; k < Lanes && k < Len; ++k) {
            StopPositions.push_back(k);
          }
          if (Len > Lanes) {
            StopPositions.push_back(Lanes);
            if (Len > Lanes + Lanes - 1) {
              StopPositions.push_back(Lanes + Lanes - 1);
            }
          }

          for (size_t StopIdx : StopPositions) {
            const uint64_t RAX = (0xBEEF'CAFE'0000'0000ULL ^ NeedleBase); // non-zero upper garbage for 8/16/32-bit
            const uint64_t BgVal = REPE ? RAX : FillBase;
            const uint64_t StopVal = REPE ? DiffValues[StopIdx % DiffValues.size()] : RAX;

            uint8_t* Base = Env.BufA() + 1024 + (Len % 15);
            for (size_t i = 0; i < Len; ++i) {
              StoreElemToMem(Base + i * ElemBytes, ElemBytes, BgVal);
            }
            if (StopIdx < Len) {
              const size_t MemIdx = Backward ? (Len - 1 - StopIdx) : StopIdx;
              StoreElemToMem(Base + MemIdx * ElemBytes, ElemBytes, StopVal);
            } else {
              // Vary the final compared element on exhaustion to stress all 6 flags.
              const size_t LastMemIdx = Backward ? 0 : (Len - 1);
              if (!REPE) {
                StoreElemToMem(Base + LastMemIdx * ElemBytes, ElemBytes, DiffValues[Len % DiffValues.size()]);
              }
            }

            const uint64_t InitRDI = reinterpret_cast<uint64_t>(Backward ? (Base + (Len - 1) * ElemBytes) : Base);
            const uint64_t InitFlags = (Backward ? RFLAGS_DF : 0ULL) | 0x8D5ULL;
            const auto Expected = RefRepScas(ElemBytes, REPE, Backward, false, RAX, InitRDI, Len, InitFlags);

            Env.RunLoadedGuest(RAX, InitRDI, 0, Len, InitFlags);

            const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
            INFO("SCAS ElemBytes=" << ElemBytes << " REPE=" << REPE << " Backward=" << Backward << " Len=" << Len << " StopIdx=" << StopIdx);
            REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
            REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
            REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
          }
        }
      }
    }
  }
}

TEST_CASE("RepScan - Exhaustive CMPS matrix (all widths, REPE/REPNE, DF=0/1, all lengths/lanes, all 6 flags)") {
  RepScanEnv Env;

  constexpr std::array<uint64_t, 6> SrcVals = {
    0x0000'0000'0000'0000ULL,
    0x8000'0000'8000'8080ULL,
    0x7FFF'FFFF'7FFF'7F7FULL,
    0x0000'0000'0000'0010ULL,
    0x0000'0000'0000'0001ULL,
    0xFFFF'FFFF'FFFF'FFFFULL,
  };
  constexpr std::array<uint64_t, 6> DstVals = {
    0x0000'0000'0000'0001ULL,
    0x0000'0000'0000'0001ULL,
    0xFFFF'FFFF'FFFF'FFFFULL,
    0x0000'0000'0000'0001ULL,
    0x8000'0000'8000'8080ULL,
    0x7FFF'FFFF'7FFF'7F7FULL,
  };
  constexpr std::array<size_t, 15> Lengths = {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 258};

  for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    const size_t Lanes = 16 / ElemBytes;
    for (const bool REPE : {false, true}) {
      fextl::vector<uint8_t> Code;
      AppendPushR10Popfq(Code);
      AppendRepCmps(Code, ElemBytes, REPE);
      AppendPushfqPopR11(Code);
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      for (const bool Backward : {false, true}) {
        for (const size_t Len : Lengths) {
          fextl::vector<size_t> StopPositions;
          StopPositions.push_back(Len); // exhaust
          StopPositions.push_back(0);
          if (Len > 1) {
            StopPositions.push_back(Len - 1);
          }
          for (size_t k = 1; k < Lanes && k < Len; ++k) {
            StopPositions.push_back(k);
          }
          if (Len > Lanes) {
            StopPositions.push_back(Lanes);
            if (Len > Lanes + Lanes - 1) {
              StopPositions.push_back(Lanes + Lanes - 1);
            }
          }

          for (size_t StopIdx : StopPositions) {
            uint8_t* DstBase = Env.BufA() + 1024 + (Len % 13);
            uint8_t* SrcBase = Env.BufB() + 1024 + ((Len * 3) % 15);
            for (size_t i = 0; i < Len; ++i) {
              const uint64_t V = 0x1122'3344'5566'7788ULL ^ (i * 0x0101'0101'0101'0101ULL);
              StoreElemToMem(DstBase + i * ElemBytes, ElemBytes, V);
              StoreElemToMem(SrcBase + i * ElemBytes, ElemBytes, REPE ? V : (V ^ 0xFFULL));
            }
            if (StopIdx < Len) {
              const size_t MemIdx = Backward ? (Len - 1 - StopIdx) : StopIdx;
              if (REPE) {
                const size_t p = StopIdx % SrcVals.size();
                StoreElemToMem(SrcBase + MemIdx * ElemBytes, ElemBytes, SrcVals[p]);
                StoreElemToMem(DstBase + MemIdx * ElemBytes, ElemBytes, DstVals[p]);
              } else {
                const uint64_t MatchVal = 0xABCD'EF01'2345'6789ULL;
                StoreElemToMem(SrcBase + MemIdx * ElemBytes, ElemBytes, MatchVal);
                StoreElemToMem(DstBase + MemIdx * ElemBytes, ElemBytes, MatchVal);
              }
            } else if (!REPE) {
              // Vary final mismatching pair on exhaustion to stress all 6 flags.
              const size_t LastMemIdx = Backward ? 0 : (Len - 1);
              const size_t p = Len % SrcVals.size();
              StoreElemToMem(SrcBase + LastMemIdx * ElemBytes, ElemBytes, SrcVals[p]);
              StoreElemToMem(DstBase + LastMemIdx * ElemBytes, ElemBytes, DstVals[p]);
            }

            const uint64_t InitRDI = reinterpret_cast<uint64_t>(Backward ? (DstBase + (Len - 1) * ElemBytes) : DstBase);
            const uint64_t InitRSI = reinterpret_cast<uint64_t>(Backward ? (SrcBase + (Len - 1) * ElemBytes) : SrcBase);
            const uint64_t InitFlags = (Backward ? RFLAGS_DF : 0ULL) | 0x8D5ULL;
            const auto Expected = RefRepCmps(ElemBytes, REPE, Backward, false, InitRDI, InitRSI, Len, InitFlags);

            Env.RunLoadedGuest(0, InitRDI, InitRSI, Len, InitFlags);

            const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
            INFO("CMPS ElemBytes=" << ElemBytes << " REPE=" << REPE << " Backward=" << Backward << " Len=" << Len << " StopIdx=" << StopIdx);
            REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
            REQUIRE(Gregs[FEXCore::X86State::REG_RSI] == Expected.RSI);
            REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
            REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
          }
        }
      }
    }
  }
}

TEST_CASE("RepScan - Huge RCX (UINT64_MAX strlen pattern, 2^63, 2^32) and known-constant DF (cld/std)") {
  RepScanEnv Env;

  constexpr std::array<uint64_t, 3> HugeCounts = {
    UINT64_MAX,
    0x8000'0000'0000'0000ULL,
    0x0000'0001'0000'0001ULL,
  };

  for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    // Test dynamic DF, inline cld (0xFC), and inline std (0xFD).
    for (const int ConstDF : {0, 1, -1}) {
      for (const bool IsCmps : {false, true}) {
        for (const bool REPE : {false, true}) {
          fextl::vector<uint8_t> Code;
          AppendPushR10Popfq(Code);
          if (ConstDF == 1) {
            Code.push_back(0xFC); // cld
          } else if (ConstDF == -1) {
            Code.push_back(0xFD); // std
          }
          if (IsCmps) {
            AppendRepCmps(Code, ElemBytes, REPE);
          } else {
            AppendRepScas(Code, ElemBytes, REPE);
          }
          AppendPushfqPopR11(Code);
          Code.push_back(0xC3);
          Env.LoadCode(Code);

          const bool Backward = (ConstDF == -1);
          for (const uint64_t RCX : HugeCounts) {
            for (const size_t StopIdx : {0UL, 7UL, 15UL, 16UL, 17UL, 73UL}) {
              const size_t TotalElems = StopIdx + 1;
              uint8_t* A = Env.BufA() + 2048;
              uint8_t* B = Env.BufB() + 2048;
              const uint64_t RAX = 0x1122'3344'5566'7700ULL;
              for (size_t i = 0; i < TotalElems; ++i) {
                if (IsCmps) {
                  StoreElemToMem(A + i * ElemBytes, ElemBytes, 0x3333'3333'3333'3333ULL);
                  StoreElemToMem(B + i * ElemBytes, ElemBytes, REPE ? 0x3333'3333'3333'3333ULL : 0x4444'4444'4444'4444ULL);
                } else {
                  StoreElemToMem(A + i * ElemBytes, ElemBytes, REPE ? RAX : 0x5555'5555'5555'5555ULL);
                }
              }
              const size_t StopMemIdx = Backward ? 0 : StopIdx;
              if (IsCmps) {
                StoreElemToMem(B + StopMemIdx * ElemBytes, ElemBytes, REPE ? 0x9999'9999'9999'9999ULL : 0x3333'3333'3333'3333ULL);
              } else {
                StoreElemToMem(A + StopMemIdx * ElemBytes, ElemBytes, REPE ? 0x9999'9999'9999'9999ULL : RAX);
              }

              const uint64_t InitRDI = reinterpret_cast<uint64_t>(Backward ? (A + StopIdx * ElemBytes) : A);
              const uint64_t InitRSI = reinterpret_cast<uint64_t>(Backward ? (B + StopIdx * ElemBytes) : B);
              // Pass inverted DF in R10 when ConstDF != 0 to ensure cld/std overrides it properly.
              const uint64_t InitFlags = (ConstDF == 0 ? (Backward ? RFLAGS_DF : 0ULL) : (Backward ? 0ULL : RFLAGS_DF));
              const auto Expected = IsCmps ? RefRepCmps(ElemBytes, REPE, Backward, false, InitRDI, InitRSI, RCX, InitFlags)
                                           : RefRepScas(ElemBytes, REPE, Backward, false, RAX, InitRDI, RCX, InitFlags);

              Env.RunLoadedGuest(RAX, InitRDI, InitRSI, RCX, InitFlags);

              const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
              REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
              if (IsCmps) {
                REQUIRE(Gregs[FEXCore::X86State::REG_RSI] == Expected.RSI);
              }
              REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
              REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("RepScan - 4 KiB guard-page safety & multi-page unaligned crossing (SCAS & CMPS, all widths)") {
  RepScanEnv Env;

  constexpr std::array<size_t, 16> TailDistances = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 4123};

  for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
    for (const bool REPE : {false, true}) {
      // 1) SCAS ending right at GuardAfterA (aligned AND unaligned), with huge RCX = UINT64_MAX!
      {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendRepScas(Code, ElemBytes, REPE);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        for (const size_t DistBytes : TailDistances) {
          if (DistBytes < ElemBytes) {
            continue;
          }
          // Place buffer at GuardAfterA - DistBytes; put stopping element at the very last valid element before GuardAfterA!
          const size_t NumElems = DistBytes / ElemBytes;
          uint8_t* Start = Env.GuardAfterA() - DistBytes;
          const uint64_t RAX = 0xAA55'1234'5678'9A00ULL;
          for (size_t i = 0; i < NumElems; ++i) {
            StoreElemToMem(Start + i * ElemBytes, ElemBytes, REPE ? RAX : 0x7777'7777'7777'7777ULL);
          }
          StoreElemToMem(Start + (NumElems - 1) * ElemBytes, ElemBytes, REPE ? 0x1357'9BDF'2468'ACE0ULL : RAX);

          for (const uint64_t RCX : {uint64_t(NumElems), uint64_t(0xFFFF'FFFFULL), UINT64_MAX}) {
            const uint64_t InitRDI = reinterpret_cast<uint64_t>(Start);
            const auto Expected = RefRepScas(ElemBytes, REPE, false, false, RAX, InitRDI, RCX, 0);

            Env.RunLoadedGuest(RAX, InitRDI, 0, RCX, 0);

            const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
            INFO("SCAS GuardPage ElemBytes=" << ElemBytes << " REPE=" << REPE << " DistBytes=" << DistBytes << " RCX=0x" << std::hex << RCX);
            REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
            REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
            REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
          }
        }
      }

      // 2) CMPS with Dst near GuardAfterA, Src near GuardAfterB, and BOTH crossing multiple pages at misaligned offsets!
      {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendRepCmps(Code, ElemBytes, REPE);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        for (const size_t DistBytes : TailDistances) {
          if (DistBytes < ElemBytes) {
            continue;
          }
          const size_t NumElems = DistBytes / ElemBytes;

          // Subcase A: Dst ends right at GuardAfterA, Src is in the middle of BufB (different page offset).
          // Subcase B: Src ends right at GuardAfterB, Dst is in the middle of BufA.
          // Subcase C: Both Dst and Src end right at their guard pages (offset skew = 0 and offset skew = 3).
          const std::array<std::pair<uint8_t*, uint8_t*>, 4> Pairs = {{
            {Env.GuardAfterA() - DistBytes, Env.BufB() + 137},
            {Env.BufA() + 211, Env.GuardAfterB() - DistBytes},
            {Env.GuardAfterA() - DistBytes, Env.GuardAfterB() - DistBytes},
            {Env.GuardAfterA() - DistBytes, Env.GuardAfterB() - DistBytes - std::min<size_t>(5, Env.PageSize - 1)},
          }};

          for (const auto& [DstStart, SrcStart] : Pairs) {
            if (DstStart < Env.BufA() || SrcStart < Env.BufB()) {
              continue;
            }
            for (size_t i = 0; i < NumElems; ++i) {
              const uint64_t V = 0x2244'6688'AAC0'EE11ULL + i;
              StoreElemToMem(DstStart + i * ElemBytes, ElemBytes, V);
              StoreElemToMem(SrcStart + i * ElemBytes, ElemBytes, REPE ? V : (V ^ 0xFFULL));
            }
            const size_t Last = NumElems - 1;
            if (REPE) {
              StoreElemToMem(SrcStart + Last * ElemBytes, ElemBytes, 0x0123'4567'89AB'CDEFULL);
              StoreElemToMem(DstStart + Last * ElemBytes, ElemBytes, 0xFEDC'BA98'7654'3210ULL);
            } else {
              StoreElemToMem(SrcStart + Last * ElemBytes, ElemBytes, 0x55AA'55AA'55AA'55AAULL);
              StoreElemToMem(DstStart + Last * ElemBytes, ElemBytes, 0x55AA'55AA'55AA'55AAULL);
            }

            for (const uint64_t RCX : {uint64_t(NumElems), UINT64_MAX}) {
              const uint64_t InitRDI = reinterpret_cast<uint64_t>(DstStart);
              const uint64_t InitRSI = reinterpret_cast<uint64_t>(SrcStart);
              const auto Expected = RefRepCmps(ElemBytes, REPE, false, false, InitRDI, InitRSI, RCX, 0);

              Env.RunLoadedGuest(0, InitRDI, InitRSI, RCX, 0);

              const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
              INFO("CMPS GuardPage ElemBytes=" << ElemBytes << " REPE=" << REPE << " DistBytes=" << DistBytes << " RCX=0x" << std::hex << RCX);
              REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
              REQUIRE(Gregs[FEXCore::X86State::REG_RSI] == Expected.RSI);
              REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
              REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
            }
          }
        }
      }
    }
  }

  // Multi-page (2.5 pages = 10 KiB+) unaligned crossing for both SCAS and CMPS, with BOTH exhaustion and late match.
  {
    fextl::vector<uint8_t> CodeScas;
    AppendPushR10Popfq(CodeScas);
    AppendRepScas(CodeScas, 1, false);
    AppendPushfqPopR11(CodeScas);
    CodeScas.push_back(0xC3);
    Env.LoadCode(CodeScas);

    uint8_t* Start = Env.BufA() + 4096 - 11; // starts in PageBridgeScalar, crosses 2 full pages into page 3!
    const size_t Len = 4096 * 2 + 7;
    std::memset(Start, 0x41, Len);
    const auto ExpExhaust = RefRepScas(1, false, false, false, 0x00, reinterpret_cast<uint64_t>(Start), Len, 0);
    Env.RunLoadedGuest(0x00, reinterpret_cast<uint64_t>(Start), 0, Len, 0);
    REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] == ExpExhaust.RDI);
    REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == 0);
    REQUIRE((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == ExpExhaust.ArithFlags);

    // Now place a match in the middle of page 3 and scan with RCX = UINT64_MAX.
    Start[Len - 1] = 0x00;
    const auto ExpMatch = RefRepScas(1, false, false, false, 0x00, reinterpret_cast<uint64_t>(Start), UINT64_MAX, 0);
    Env.RunLoadedGuest(0x00, reinterpret_cast<uint64_t>(Start), 0, UINT64_MAX, 0);
    REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] == ExpMatch.RDI);
    REQUIRE(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] == ExpMatch.RCX);
    REQUIRE((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == ExpMatch.ArithFlags);
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("RepScan - Fault atomicity and mid-scan architectural state on PROT_NONE pages") {
  RepScanEnv Env;

  // 1) SCAS faulting on load 0 (chunk 0 in vector stub): RDI, RCX, and NZCV must be 100% untouched.
  {
    fextl::vector<uint8_t> Code;
    AppendRepScas(Code, 1, false);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    const uint64_t Guard = reinterpret_cast<uint64_t>(Env.GuardAfterA());
    const uint32_t InitNZCV = 0x9000'0000U;
    auto Out = RunCompiledOnVixlSim(Env, Res, 0x00, Guard, 0, 64, false, InitNZCV);
    REQUIRE(Out.Faulted);
    CHECK(Out.FaultPC >= reinterpret_cast<uintptr_t>(Res.CompiledCode.BlockBegin));
    CHECK(Out.FaultPC < reinterpret_cast<uintptr_t>(Res.CompiledCode.BlockBegin) + Res.CompiledCode.Size);
    CHECK(Out.RDI == Guard);
    CHECK(Out.RCX == 64);
    CHECK(Out.NZCV == InitNZCV);
  }

  // 2) CMPS faulting on [RSI] at chunk 0: RDI MUST NOT have been advanced, RCX and NZCV untouched!
  {
    fextl::vector<uint8_t> Code;
    AppendRepCmps(Code, 1, true);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    const uint64_t Mapped = reinterpret_cast<uint64_t>(Env.BufA());
    const uint64_t Guard = reinterpret_cast<uint64_t>(Env.GuardAfterB());
    const uint32_t InitNZCV = 0x6000'0000U;
    auto Out = RunCompiledOnVixlSim(Env, Res, 0, Mapped, Guard, 64, false, InitNZCV);
    REQUIRE(Out.Faulted);
    CHECK(Out.RDI == Mapped);
    CHECK(Out.RSI == Guard);
    CHECK(Out.RCX == 64);
    CHECK(Out.NZCV == InitNZCV);
  }

  // 3) SCAS crossing from mapped page (32B before guard) into PROT_NONE: faults at exact GuardAfterA, RCX = 100 - 32 = 68.
  {
    fextl::vector<uint8_t> Code;
    AppendRepScas(Code, 1, false);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    uint8_t* Start = Env.GuardAfterA() - 32;
    std::memset(Start, 0x55, 32);
    auto Out = RunCompiledOnVixlSim(Env, Res, 0x00, reinterpret_cast<uint64_t>(Start), 0, 100, false);
    REQUIRE(Out.Faulted);
    CHECK(Out.RDI == reinterpret_cast<uint64_t>(Env.GuardAfterA()));
    CHECK(Out.RCX == 68);
  }

  // 4) SCAS crossing via PageBridgeScalar (5B before guard) into PROT_NONE: faults at exact GuardAfterA, RCX = 100 - 5 = 95.
  {
    fextl::vector<uint8_t> Code;
    AppendRepScas(Code, 1, false);
    Code.push_back(0xC3);
    auto Res = Env.Compile(Code);
    uint8_t* Start = Env.GuardAfterA() - 5;
    std::memset(Start, 0x55, 5);
    auto Out = RunCompiledOnVixlSim(Env, Res, 0x00, reinterpret_cast<uint64_t>(Start), 0, 100, false);
    REQUIRE(Out.Faulted);
    CHECK(Out.RDI == reinterpret_cast<uint64_t>(Env.GuardAfterA()));
    CHECK(Out.RCX == 95);
  }
}
#endif

TEST_CASE("RepScan - addr32 prefix, FS/GS segment override on CMPS, and TSO fallback path") {
  // 1) FS:/GS: segment override on CMPS.
  {
    RepScanEnv Env;
    for (const uint8_t SegPrefix : {uint8_t(0x64), uint8_t(0x65)}) {
      fextl::vector<uint8_t> Code;
      AppendPushR10Popfq(Code);
      AppendRepCmps(Code, 1, true, false, SegPrefix);
      AppendPushfqPopR11(Code);
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      uint8_t* Dst = Env.BufA() + 64;
      uint8_t* SrcBase = Env.BufB();
      const uint64_t SrcOff = 128;
      std::memset(Dst, 0x42, 40);
      std::memset(SrcBase + SrcOff, 0x42, 40);
      SrcBase[SrcOff + 25] = 0x99;

      auto& State = Env.Thread->CurrentFrame->State;
      if (SegPrefix == 0x64) {
        State.fs_cached = reinterpret_cast<uint64_t>(SrcBase);
      } else {
        State.gs_cached = reinterpret_cast<uint64_t>(SrcBase);
      }

      const auto Expected = RefRepCmps(1, true, false, false, reinterpret_cast<uint64_t>(Dst), SrcOff, 40, 0,
                                       reinterpret_cast<uint64_t>(SrcBase));
      Env.RunLoadedGuest(0, reinterpret_cast<uint64_t>(Dst), SrcOff, 40, 0);

      REQUIRE(State.gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
      REQUIRE(State.gregs[FEXCore::X86State::REG_RSI] == Expected.RSI);
      REQUIRE(State.gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
      REQUIRE((State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
    }
  }

  // 2) addr32 prefix (0x67): 32-bit ECX == 0 (with non-zero upper 32 bits!) must do nothing; non-zero ECX zero-extends RCX/RDI/RSI.
  {
    RepScanEnv Env;
    // Map a low-32-bit buffer portable across x86-64 and ARM64 Linux so addr32 pointers fit in 32 bits.
    void* LowMem = MAP_FAILED;
    {
      int HintFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_32BIT
      HintFlags |= MAP_32BIT;
#endif
      for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x1000'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
        void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), 4096, PROT_READ | PROT_WRITE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (FixedPtr != MAP_FAILED) {
          if ((reinterpret_cast<uintptr_t>(FixedPtr) >> 32) == 0) {
            LowMem = FixedPtr;
            break;
          }
          munmap(FixedPtr, 4096);
        }
#endif
        void* Ptr = mmap(reinterpret_cast<void*>(Hint), 4096, PROT_READ | PROT_WRITE, HintFlags, -1, 0);
        if (Ptr != MAP_FAILED) {
          if ((reinterpret_cast<uintptr_t>(Ptr) >> 32) == 0) {
            LowMem = Ptr;
            break;
          }
          munmap(Ptr, 4096);
        }
      }
    }
    if (LowMem != MAP_FAILED && (reinterpret_cast<uintptr_t>(LowMem) >> 32) == 0) {
      auto* Low = static_cast<uint8_t*>(LowMem);
      std::memset(Low, 0x33, 64);
      Low[19] = 0x77;

      // Zero ECX with non-zero upper 32 bits in RCX -> must NOT execute or clear upper RCX/RDI!
      {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendRepScas(Code, 1, false, /*Addr32=*/true);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        const uint64_t InitRDI = 0xDEAD'BEEF'0000'0000ULL | reinterpret_cast<uint64_t>(Low);
        const uint64_t InitRCX = 0xCAFE'0000'0000'0000ULL;
        Env.RunLoadedGuest(0x77, InitRDI, 0, InitRCX, RFLAGS_CF | RFLAGS_OF);
        const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
        REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == InitRDI);
        REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == InitRCX);
        REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == (RFLAGS_CF | RFLAGS_OF));

        // Non-zero ECX with upper garbage -> scans 20 bytes and zero-extends RDI/RCX!
        const uint64_t InitRCX2 = 0xCAFE'0000'0000'0040ULL;
        const auto Expected = RefRepScas(1, false, false, true, 0x77, InitRDI, InitRCX2, 0);
        Env.RunLoadedGuest(0x77, InitRDI, 0, InitRCX2, 0);
        REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
        REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
        REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
      }

      munmap(LowMem, 4096);
    }
  }

  // 3) TSOEnabled=true fallback path (verifies deferred-flag scalar IR loop for SCAS and CMPS).
  {
    RepScanEnv Env(/*TSOEnabled=*/true);
    for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
      for (const bool REPE : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        AppendRepScas(Code, ElemBytes, REPE);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        uint8_t* Buf = Env.BufA() + 512;
        const uint64_t RAX = 0xF00D'0000'1234'5678ULL;
        const size_t Len = 25;
        for (size_t i = 0; i < Len; ++i) {
          StoreElemToMem(Buf + i * ElemBytes, ElemBytes, REPE ? RAX : 0x1111'1111'1111'1111ULL);
        }
        StoreElemToMem(Buf + 17 * ElemBytes, ElemBytes, REPE ? 0x8000'0000'8000'8080ULL : RAX);

        const uint64_t InitRDI = reinterpret_cast<uint64_t>(Buf);
        const auto Expected = RefRepScas(ElemBytes, REPE, false, false, RAX, InitRDI, Len, 0);
        Env.RunLoadedGuest(RAX, InitRDI, 0, Len, 0);

        const auto& Gregs = Env.Thread->CurrentFrame->State.gregs;
        REQUIRE(Gregs[FEXCore::X86State::REG_RDI] == Expected.RDI);
        REQUIRE(Gregs[FEXCore::X86State::REG_RCX] == Expected.RCX);
        REQUIRE((Gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Expected.ArithFlags);
      }
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("RepScan - VIXL dynamic ARM64 instruction count speedup (AdvSIMD vs scalar fallback)") {
  struct BenchSpec {
    const char* Name;
    bool IsCmps;
    uint32_t ElemBytes;
    bool REPE;
  };
  constexpr std::array<BenchSpec, 5> Specs = {{
    {"repnz scasb", false, 1, false},
    {"repz  scasb", false, 1, true},
    {"repnz scasw", false, 2, false},
    {"repz  cmpsb", true, 1, true},
    {"repz  cmpsd", true, 4, true},
  }};
  constexpr std::array<size_t, 6> ByteLens = {8, 15, 64, 256, 1024, 4096};
  std::array<std::array<uint64_t, ByteLens.size()>, Specs.size()> VecInsns {};
  std::array<std::array<uint64_t, ByteLens.size()>, Specs.size()> ScalarInsns {};

  auto MeasureAll = [&](bool TSOEnabled, auto& OutTable) {
    RepScanEnv Env(TSOEnabled);
    for (size_t s = 0; s < Specs.size(); ++s) {
      const auto& Spec = Specs[s];
      fextl::vector<uint8_t> Code;
      if (Spec.IsCmps) {
        AppendRepCmps(Code, Spec.ElemBytes, Spec.REPE);
      } else {
        AppendRepScas(Code, Spec.ElemBytes, Spec.REPE);
      }
      Code.push_back(0xC3);
      auto Res = Env.Compile(Code, /*MaxInst=*/1);

      for (size_t b = 0; b < ByteLens.size(); ++b) {
        const size_t Bytes = ByteLens[b];
        const size_t Count = Bytes / Spec.ElemBytes;
        std::memset(Env.BufA(), Spec.REPE ? 0x42 : 0x41, Bytes);
        std::memset(Env.BufB(), 0x42, Bytes);
        const uint64_t RAX = 0x4242'4242'4242'4242ULL;
        const auto Out = RunCompiledOnVixlSim(Env, Res, RAX, reinterpret_cast<uint64_t>(Env.BufA()),
                                              reinterpret_cast<uint64_t>(Env.BufB()), Count, false);
        REQUIRE(!Out.Faulted);
        REQUIRE(Out.RCX == 0);
        OutTable[s][b] = Out.DynamicInsns;
      }
    }
  };

  MeasureAll(/*TSOEnabled=*/false, VecInsns);
  MeasureAll(/*TSOEnabled=*/true, ScalarInsns);

  for (size_t s = 0; s < Specs.size(); ++s) {
    const auto& Spec = Specs[s];
    for (size_t b = 0; b < ByteLens.size(); ++b) {
      const size_t Bytes = ByteLens[b];
      const size_t Count = Bytes / Spec.ElemBytes;
      std::printf("[RepScan VIXL] %-11s %4zuB (%4zu elems): scalar=%6llu  advsimd=%5llu  speedup=%.2fx\n", Spec.Name, Bytes, Count,
                  static_cast<unsigned long long>(ScalarInsns[s][b]), static_cast<unsigned long long>(VecInsns[s][b]),
                  static_cast<double>(ScalarInsns[s][b]) / static_cast<double>(VecInsns[s][b]));
      if (Bytes >= 16) {
        CHECK(VecInsns[s][b] < ScalarInsns[s][b]);
      } else {
        CHECK(VecInsns[s][b] <= ScalarInsns[s][b] + 4);
      }
      if (Bytes == 4096 && Spec.ElemBytes == 1) {
        CHECK(ScalarInsns[s][b] >= VecInsns[s][b] * 8);
      }
    }
  }
}

#endif
