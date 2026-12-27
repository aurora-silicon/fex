// SPDX-License-Identifier: MIT
#include "Disassembly.h"
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/IR/IREmitter.h"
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
#include <FEXCore/Utils/SignalScopeGuards.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/string.h>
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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
constexpr uint64_t RFLAGS_CF = 1ULL << 0;
constexpr uint64_t RFLAGS_PF = 1ULL << 2;
constexpr uint64_t RFLAGS_AF = 1ULL << 4;
constexpr uint64_t RFLAGS_ZF = 1ULL << 6;
constexpr uint64_t RFLAGS_SF = 1ULL << 7;
constexpr uint64_t RFLAGS_OF = 1ULL << 11;
constexpr uint64_t RFLAGS_ARITH_MASK = RFLAGS_CF | RFLAGS_PF | RFLAGS_AF | RFLAGS_ZF | RFLAGS_SF | RFLAGS_OF;
#endif

class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class TestSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  uint64_t ExecBase {};
  uint64_t ExecSize {};
  bool ExecWritable {true};
  bool ExecHotSMC {false};
  uint64_t TableBase {};
  uint64_t TableSize {};
  bool TableReadOnly {false};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (ExecSize != 0 && Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, ExecWritable, ExecHotSMC};
    }
    return {0, UINT64_MAX, ExecWritable, ExecHotSMC};
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    if (Size == 0 || Address + Size < Address) {
      return false;
    }
    const bool InTable = TableReadOnly && Address >= TableBase && Address + Size <= TableBase + TableSize;
    const bool InCode = !ExecWritable && ExecSize != 0 && Address >= ExecBase && Address + Size <= ExecBase + ExecSize;
    if (!InTable && !InCode) {
      return false;
    }
    if (SameImageSection) {
      *SameImageSection = true;
    }
    return true;
  }
};

struct TestEnvOptions {
  bool CaptureDisasm {false};
  bool HotSMC {false};
  bool ReadOnlySwitch {false};
  bool ForExecution {false};
  std::optional<bool> DisableVixlIndirectCalls {};
  std::function<void()> ConfigureConfig {};
  std::function<void(FEXCore::HostFeatures&)> ConfigureFeatures {};
};

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
bool HostCanExecuteAtomics() {
#ifdef VIXL_SIMULATOR
  return true;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool Supported = FEX::FetchHostFeatures(true).SupportsAtomics;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}

bool HostCanExecuteCSSC() {
#ifdef VIXL_SIMULATOR
  return true;
#else
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  const bool Supported = FEX::FetchHostFeatures(true).SupportsCSSC;
  FEXCore::Config::Shutdown();
  return Supported;
#endif
}
#endif

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TestSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;

  // Layout (12 host pages):
  //   Page 0: Code
  //   Page 1: Stack + StopRIP (kept outside Code page so InvalidateCode never evicts StopRIP)
  //   Page 2: GuardBeforeA (PROT_NONE)
  //   Page 3..5: BufA (3 contiguous mapped host pages, >= 12 KiB)
  //   Page 6: GuardAfterA (PROT_NONE)
  //   Page 7: GuardBeforeB (PROT_NONE)
  //   Page 8..10: BufB (3 contiguous mapped host pages, >= 12 KiB)
  //   Page 11: GuardAfterB (PROT_NONE)
  static constexpr size_t GuestPageSize = 4096;
  size_t HostPageSize {};
  size_t TotalMemSize {};
  uint64_t StopRIP {};

  explicit TestEnv(const TestEnvOptions& Opts = {}) {
    HostPageSize = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    REQUIRE(HostPageSize >= GuestPageSize);
    TotalMemSize = HostPageSize * 12;

    if (Opts.CaptureDisasm) {
      Capture.emplace();
    }

    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
    if (Opts.CaptureDisasm) {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
#ifdef VIXL_SIMULATOR
    const bool DisableIndirect = Opts.DisableVixlIndirectCalls.value_or(!Opts.ForExecution);
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, DisableIndirect ? "1" : "0");
#else
    (void)Opts.ForExecution;
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, Opts.DisableVixlIndirectCalls.value_or(true) ? "1" : "0");
#endif
    if (Opts.ConfigureConfig) {
      Opts.ConfigureConfig();
    }

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    if (Opts.ConfigureFeatures) {
      Opts.ConfigureFeatures(HostFeatures);
    }

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CTX->SetHardwareTSOSupport(true);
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
    std::memset(Mem, 0xCC, HostPageSize);
    std::memset(Mem + HostPageSize, 0, TotalMemSize - HostPageSize);

    REQUIRE(mprotect(GuardBeforeA(), HostPageSize, PROT_NONE) == 0);
    REQUIRE(mprotect(GuardAfterA(), HostPageSize, PROT_NONE) == 0);
    REQUIRE(mprotect(GuardBeforeB(), HostPageSize, PROT_NONE) == 0);
    REQUIRE(mprotect(GuardAfterB(), HostPageSize, PROT_NONE) == 0);

    SyscallHandler.ExecBase = CodeRIP();
    SyscallHandler.ExecSize = HostPageSize;
    SyscallHandler.ExecHotSMC = Opts.HotSMC;
    SyscallHandler.ExecWritable = Opts.HotSMC || !Opts.ReadOnlySwitch;
    SyscallHandler.TableBase = reinterpret_cast<uint64_t>(BufA());
    SyscallHandler.TableSize = HostPageSize;
    SyscallHandler.TableReadOnly = Opts.ReadOnlySwitch;

    StopRIP = reinterpret_cast<uint64_t>(Mem + HostPageSize * 2 - 64);
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    REQUIRE(SigCfg.ThreadStopHandlerAddressSpillSRA != 0);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~TestEnv() {
    if (Mem && Mem != MAP_FAILED) {
      mprotect(GuardBeforeA(), HostPageSize, PROT_READ | PROT_WRITE);
      mprotect(GuardAfterA(), HostPageSize, PROT_READ | PROT_WRITE);
      mprotect(GuardBeforeB(), HostPageSize, PROT_READ | PROT_WRITE);
      mprotect(GuardAfterB(), HostPageSize, PROT_READ | PROT_WRITE);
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
    Capture.reset();
    FEXCore::Config::Shutdown();
  }

  TestEnv(const TestEnv&) = delete;
  TestEnv& operator=(const TestEnv&) = delete;

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t CodeRIP(size_t Offset = 0) const {
    return reinterpret_cast<uint64_t>(Mem + Offset);
  }
  uint8_t* CodePtr(size_t Offset = 0) const {
    return Mem + Offset;
  }
  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(Mem + HostPageSize + HostPageSize / 2);
  }
  uint8_t* GuardBeforeA() const {
    return Mem + HostPageSize * 2;
  }
  uint8_t* BufA() const {
    return Mem + HostPageSize * 3;
  }
  size_t BufSize() const {
    return HostPageSize * 3;
  }
  uint8_t* GuardAfterA() const {
    return Mem + HostPageSize * 6;
  }
  uint8_t* GuardBeforeB() const {
    return Mem + HostPageSize * 7;
  }
  uint8_t* BufB() const {
    return Mem + HostPageSize * 8;
  }
  uint8_t* GuardAfterB() const {
    return Mem + HostPageSize * 11;
  }

  void InvalidateCode() {
    auto CodeInvalidationlk = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), HostPageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), HostPageSize);
  }

  void LoadCode(const fextl::vector<uint8_t>& Bytes) {
    REQUIRE(Bytes.size() <= HostPageSize);
    InvalidateCode();
    std::memset(Mem, 0xCC, HostPageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
  }

  fextl::vector<fextl::string> CompileDisasm(const fextl::vector<uint8_t>& Bytes, uint64_t MaxInst = 0) {
    REQUIRE(Capture.has_value());
    LoadCode(Bytes);
    Capture->Compile(*CTX, Thread, CodeRIP(), MaxInst);
    return Capture->Lines;
  }

  fextl::vector<fextl::string> EmitDirectIRDisasm(FEXCore::IR::IREmitter& IREmit, uint64_t EntryAddr, uint64_t GuestSize = 16) {
    REQUIRE(Capture.has_value());
    Capture->Lines.clear();
    auto View = IREmit.ViewIR();
    auto& DebugData = Thread->CPUBackend->GetDebugData();
    DebugData.GuestOpcodes.clear();
    DebugData.GuestOpcodes.push_back({0, 0});
    auto Compiled = Thread->CPUBackend->EmitJITCode(EntryAddr, GuestSize, false, &View, &DebugData, false);
    REQUIRE(Compiled.BlockBegin != nullptr);
    Thread->CPUBackend->Recycle(std::move(Compiled));
    return Capture->Lines;
  }

  void RunGuest(uint64_t EntryOffset = 0) {
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = CodeRIP(EntryOffset);
    CTX->ExecuteThread(Thread);
  }
};

void EmitU32(fextl::vector<uint8_t>& Out, uint32_t V) {
  Out.push_back(static_cast<uint8_t>(V & 0xFF));
  Out.push_back(static_cast<uint8_t>((V >> 8) & 0xFF));
  Out.push_back(static_cast<uint8_t>((V >> 16) & 0xFF));
  Out.push_back(static_cast<uint8_t>((V >> 24) & 0xFF));
}

void EmitRel32At(uint8_t* Buf, size_t DispOff, size_t NextOff, size_t TargetOff) {
  const int32_t Disp = static_cast<int32_t>(static_cast<int64_t>(TargetOff) - static_cast<int64_t>(NextOff));
  std::memcpy(Buf + DispOff, &Disp, sizeof(Disp));
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
void AppendPushR10Popfq(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x41, 0x52, 0x9D});
}

void AppendPushfqPopR11(fextl::vector<uint8_t>& Out) {
  Out.insert(Out.end(), {0x9C, 0x41, 0x5B});
}
#endif

void AppendRepScas(fextl::vector<uint8_t>& Out, uint32_t ElemBytes, bool REPE) {
  Out.push_back(REPE ? 0xF3 : 0xF2);
  if (ElemBytes == 2) {
    Out.push_back(0x66);
  } else if (ElemBytes == 8) {
    Out.push_back(0x48);
  }
  Out.push_back(ElemBytes == 1 ? 0xAE : 0xAF);
}

void AppendRepCmps(fextl::vector<uint8_t>& Out, uint32_t ElemBytes, bool REPE) {
  Out.push_back(REPE ? 0xF3 : 0xF2);
  if (ElemBytes == 2) {
    Out.push_back(0x66);
  } else if (ElemBytes == 8) {
    Out.push_back(0x48);
  }
  Out.push_back(ElemBytes == 1 ? 0xA6 : 0xA7);
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
uint64_t LoadElem(const uint8_t* Ptr, uint32_t ElemBytes) {
  uint64_t Val = 0;
  std::memcpy(&Val, Ptr, ElemBytes);
  return Val;
}

void StoreElem(uint8_t* Ptr, uint32_t ElemBytes, uint64_t Val) {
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
  if (((UA ^ UB ^ Res) & 0x10ULL) != 0) {
    Flags |= RFLAGS_AF;
  }
  return Flags;
}

struct ScanOracle {
  uint64_t RDI;
  uint64_t RSI;
  uint64_t RCX;
  uint64_t Flags;
};

ScanOracle RefRepScasFwd(uint32_t ElemBytes, bool REPE, uint64_t RAX, uint64_t RDI, uint64_t RCX, uint64_t InitFlags) {
  ScanOracle Out {RDI, 0, RCX, InitFlags & RFLAGS_ARITH_MASK};
  while (Out.RCX != 0) {
    const uint64_t MemVal = LoadElem(reinterpret_cast<const uint8_t*>(Out.RDI), ElemBytes);
    Out.Flags = CalcSubFlags(ElemBytes, RAX, MemVal);
    Out.RDI += ElemBytes;
    --Out.RCX;
    const bool ZF = (Out.Flags & RFLAGS_ZF) != 0;
    if (REPE ? !ZF : ZF) {
      break;
    }
  }
  return Out;
}

ScanOracle RefRepCmpsFwd(uint32_t ElemBytes, bool REPE, uint64_t RDI, uint64_t RSI, uint64_t RCX, uint64_t InitFlags) {
  ScanOracle Out {RDI, RSI, RCX, InitFlags & RFLAGS_ARITH_MASK};
  while (Out.RCX != 0) {
    const uint64_t DstVal = LoadElem(reinterpret_cast<const uint8_t*>(Out.RDI), ElemBytes);
    const uint64_t SrcVal = LoadElem(reinterpret_cast<const uint8_t*>(Out.RSI), ElemBytes);
    Out.Flags = CalcSubFlags(ElemBytes, SrcVal, DstVal);
    Out.RDI += ElemBytes;
    Out.RSI += ElemBytes;
    --Out.RCX;
    const bool ZF = (Out.Flags & RFLAGS_ZF) != 0;
    if (REPE ? !ZF : ZF) {
      break;
    }
  }
  return Out;
}
#endif

#ifdef VIXL_SIMULATOR
sigjmp_buf g_FaultJmpBuf {};
volatile sig_atomic_t g_FaultJmpArmed = 0;

void FaultSignalHandler(int) {
  if (g_FaultJmpArmed) {
    g_FaultJmpArmed = 0;
    siglongjmp(g_FaultJmpBuf, 1);
  }
  _exit(128 + SIGSEGV);
}
#endif

} // namespace

// ============================================================================
// 1. AtomicOps.cpp — Disassembly & Execution Tests
// ============================================================================

TEST_CASE("AtomicOps - LSE AtomicFetchNeg drops TMP4 copy and CAS/CASPair drop redundant moves", "[BranchAtomicMiscArm64Opt][AtomicOps]") {
  RequireDisassembly();

  TestEnv Env({
    .CaptureDisasm = true,
    .ConfigureFeatures =
      [](FEXCore::HostFeatures& HF) {
        HF.SupportsAtomics = true;
        HF.SupportsFlagM = true;
      },
  });

  SECTION("LSE lock neg byte/word/dword/qword uses 4-insn neg+casal+add+cbnz loop without TMP4 copy") {
    const std::array<fextl::vector<uint8_t>, 4> LockNegs {{
      {0xF0, 0xF6, 0x1F, 0xC3},       // lock neg byte ptr [rdi]; ret
      {0x66, 0xF0, 0xF7, 0x1F, 0xC3}, // lock neg word ptr [rdi]; ret
      {0xF0, 0xF7, 0x1F, 0xC3},       // lock neg dword ptr [rdi]; ret
      {0xF0, 0x48, 0xF7, 0x1F, 0xC3}, // lock neg qword ptr [rdi]; ret
    }};
    for (const auto& Code : LockNegs) {
      const auto Lines = Env.CompileDisasm(Code);
      const auto NegIdx = FindFirstContaining(Lines, "neg ");
      const auto CasalIdx = FindFirstContaining(Lines, "casal");
      const auto CbnzIdx = FindFirstContaining(Lines, "cbnz ");
      REQUIRE((NegIdx && CasalIdx && CbnzIdx));
      CHECK(*CasalIdx == *NegIdx + 1);
      CHECK(*CbnzIdx == *CasalIdx + 2);
      CHECK(Lines[*CasalIdx + 1].find("add ") != std::string::npos);
      for (size_t i = *NegIdx; i <= *CbnzIdx; ++i) {
        CHECK(Lines[i].find("mov w3,") == std::string::npos);
        CHECK(Lines[i].find("mov x3,") == std::string::npos);
      }
    }
  }

  SECTION("LSE lock cmpxchg with Dst==Expected aliasing Addr or Desired emits direct single casal") {
    const std::array<fextl::vector<uint8_t>, 3> AliasedCas {{
      {0xF0, 0x48, 0x0F, 0xB1, 0x08, 0xC3}, // lock cmpxchg [rax], rcx; ret (Dst==Expected==Addr)
      {0xF0, 0x48, 0x0F, 0xB1, 0x07, 0xC3}, // lock cmpxchg [rdi], rax; ret (Dst==Expected==Desired)
      {0xF0, 0x48, 0x0F, 0xB1, 0x00, 0xC3}, // lock cmpxchg [rax], rax; ret (Dst==Expected==Addr==Desired)
    }};
    for (const auto& Code : AliasedCas) {
      const auto Lines = Env.CompileDisasm(Code);
      const auto CasalIdx = FindFirstContaining(Lines, "casal ");
      REQUIRE(CasalIdx.has_value());
      // Must operate directly on RAX (x4) without bouncing through TMP2 (x1).
      CHECK(Lines[*CasalIdx].find("casal x4,") != std::string::npos);
      CHECK(CountContaining(Lines, "mov x1, x4") == 0);
      CHECK(CountContaining(Lines, "mov x4, x1") == 0);
    }

    // 32-bit direct IR CAS where Dst == Expected == Addr: emits direct `casal w4, w5, [x4]`.
    {
      using namespace FEXCore::IR;
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      const FEXCore::IR::PhysicalRegister RegX4 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RAX};
      const FEXCore::IR::PhysicalRegister RegX5 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RDX};
      auto Cas = IREmit._CAS(OpSize::i32Bit, OrderedNodeWrapper::FromImmediate(RegX4.Raw), OrderedNodeWrapper::FromImmediate(RegX5.Raw),
                             OrderedNodeWrapper::FromImmediate(RegX4.Raw));
      Cas.Node->Reg = RegX4.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "casal w4, w5, [x4]") == 1);
      CHECK(CountContaining(Lines, "mov w1, w4") == 0);
      CHECK(CountContaining(Lines, "mov w4, w1") == 0);
    }
  }

  SECTION("LSE CASPair with CaspalDst0 == Expected1 emits 2 moves (non-swap) or 3 moves (swap) instead of 4") {
    using namespace FEXCore::IR;
    for (const bool IsSwap : {false, true}) {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      // Fixed SRA registers: RAX=x4, RDX=x5, RBX=x6, RCX=x7, RSI=x10, RDI=x11.
      // CaspalDst0=x4 (even), CaspalDst1=x5 (odd); Desired0=x6 (even), Desired1=x7 (odd).
      // Set Expected1=x4 to trigger CaspalDst0 == Expected1.
      const FEXCore::IR::PhysicalRegister RegX4 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RAX};
      const FEXCore::IR::PhysicalRegister RegX5 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RDX};
      const FEXCore::IR::PhysicalRegister RegX6 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RBX};
      const FEXCore::IR::PhysicalRegister RegX7 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RCX};
      const FEXCore::IR::PhysicalRegister RegX10 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RSI};
      const FEXCore::IR::PhysicalRegister RegX11 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RDI};

      auto* CasNode = IREmit
                        ._CASPair(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(IsSwap ? RegX5.Raw : RegX10.Raw),
                                  OrderedNodeWrapper::FromImmediate(RegX4.Raw), OrderedNodeWrapper::FromImmediate(RegX6.Raw),
                                  OrderedNodeWrapper::FromImmediate(RegX7.Raw), OrderedNodeWrapper::FromImmediate(RegX11.Raw),
                                  OrderedNodeWrapper::FromImmediate(RegX4.Raw), OrderedNodeWrapper::FromImmediate(RegX5.Raw))
                        .Node;
      (void)CasNode;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      const auto CaspalIdx = FindFirstContaining(Lines, "caspal ");
      REQUIRE(CaspalIdx.has_value());
      size_t PreMovCount = 0;
      for (size_t i = 0; i < *CaspalIdx; ++i) {
        if (Lines[i].find("mov x") != std::string::npos) {
          ++PreMovCount;
        }
      }
      CHECK(PreMovCount == (IsSwap ? 3U : 2U));
      if (!IsSwap) {
        CHECK(CountContaining(Lines, "mov x2,") == 0);
        CHECK(CountContaining(Lines, "mov x3,") == 0);
      } else {
        CHECK(CountContaining(Lines, "mov x3,") == 0);
      }
    }
  }
}

TEST_CASE("AtomicOps - ARMv8.0 LL/SC loads directly into Dst without trailing mov or ubfm", "[BranchAtomicMiscArm64Opt][AtomicOps]") {
  RequireDisassembly();

  TestEnv Env({
    .CaptureDisasm = true,
    .ConfigureFeatures =
      [](FEXCore::HostFeatures& HF) {
        HF.SupportsAtomics = false;
        HF.SupportsFlagM = false;
      },
  });

  // Non-aliased LL/SC ops: ldaxr targets Dst directly, zero trailing mov/ubfm after cbnz.
  const std::array<fextl::vector<uint8_t>, 7> NonAliasedOps {{
    {0x86, 0x0F, 0xC3},                   // xchg byte [rdi], cl; ret (AtomicSwap i8)
    {0xF0, 0x48, 0x0F, 0xC1, 0x0F, 0xC3}, // lock xadd [rdi], rcx; ret (AtomicFetchAdd i64)
    {0xF0, 0x48, 0x29, 0x0F, 0xC3},       // lock sub [rdi], rcx; ret (AtomicFetchSub i64)
    {0xF0, 0x48, 0x21, 0x0F, 0xC3},       // lock and [rdi], rcx; ret (AtomicFetchAnd i64)
    {0xF0, 0x48, 0x09, 0x0F, 0xC3},       // lock or  [rdi], rcx; ret (AtomicFetchOr i64)
    {0xF0, 0x48, 0x31, 0x0F, 0xC3},       // lock xor [rdi], rcx; ret (AtomicFetchXor i64)
    {0xF0, 0x48, 0xF7, 0x1F, 0xC3},       // lock neg [rdi]; ret      (AtomicFetchNeg i64)
  }};
  for (const auto& Code : NonAliasedOps) {
    const auto Lines = Env.CompileDisasm(Code);
    const auto LdaxrIdx = FindFirstContaining(Lines, "ldaxr");
    const auto CbnzIdx = FindFirstContaining(Lines, "cbnz ");
    REQUIRE((LdaxrIdx && CbnzIdx));
    CHECK(Lines[*LdaxrIdx].find("ldaxr x1,") == std::string::npos);
    CHECK(Lines[*LdaxrIdx].find("ldaxrb w1,") == std::string::npos);
    CHECK(CountContaining(Lines, "ubfm ") == 0);
    if (*CbnzIdx + 1 < Lines.size()) {
      CHECK(Lines[*CbnzIdx + 1].find(", x1") == std::string::npos);
      CHECK(Lines[*CbnzIdx + 1].find(", w1") == std::string::npos);
    }
  }

  // Aliased xchg byte [rdi], dil emits zero ubfm; direct IR aliased AtomicSwap uses TMP2 + mov (never ubfm).
  const auto AliasedGuestLines = Env.CompileDisasm({0x40, 0x86, 0x3F, 0xC3});
  CHECK(CountContaining(AliasedGuestLines, "ubfm ") == 0);
  {
    using namespace FEXCore::IR;
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto Block = IREmit.CreateCodeNode();
    IREmit.SetCurrentCodeBlock(Block);
    Header.first->Blocks = IREmit.WrapNode(Block);

    const FEXCore::IR::PhysicalRegister RegX11 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RDI};
    auto Swap = IREmit._AtomicSwap(OpSize::i8Bit, OrderedNodeWrapper::FromImmediate(RegX11.Raw), OrderedNodeWrapper::FromImmediate(RegX11.Raw));
    Swap.Node->Reg = RegX11.Raw;
    IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());
    Header.first->PostRA = true;

    const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
    CHECK(CountContaining(Lines, "ldaxrb w1, [x11]") == 1);
    CHECK(CountContaining(Lines, "mov w11, w1") == 1);
    CHECK(CountContaining(Lines, "ubfm ") == 0);
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("AtomicOps - Execution verification for LSE and LL/SC atomic optimizations", "[BranchAtomicMiscArm64Opt][AtomicOps]") {
  for (const bool SupportsAtomics : {true, false}) {
    if (SupportsAtomics && !HostCanExecuteAtomics()) {
      continue;
    }
    TestEnv Env({
      .CaptureDisasm = false,
      .ForExecution = true,
      .ConfigureFeatures = [SupportsAtomics](FEXCore::HostFeatures& HF) { HF.SupportsAtomics = SupportsAtomics; },
    });

    // 1. lock neg across all 4 widths (non-aliased [rdi] and aliased [rax]).
    struct NegCase {
      uint32_t Size;
      fextl::vector<uint8_t> Code;
      bool AddrInRax;
    };
    const std::array<NegCase, 5> NegCases {{
      {1, {0xF0, 0xF6, 0x1F, 0x9C, 0x41, 0x5B, 0xC3}, false},       // lock neg byte [rdi]
      {2, {0x66, 0xF0, 0xF7, 0x1F, 0x9C, 0x41, 0x5B, 0xC3}, false}, // lock neg word [rdi]
      {4, {0xF0, 0xF7, 0x1F, 0x9C, 0x41, 0x5B, 0xC3}, false},       // lock neg dword [rdi]
      {8, {0xF0, 0x48, 0xF7, 0x1F, 0x9C, 0x41, 0x5B, 0xC3}, false}, // lock neg qword [rdi]
      {8, {0xF0, 0x48, 0xF7, 0x18, 0x9C, 0x41, 0x5B, 0xC3}, true},  // lock neg qword [rax]
    }};

    const std::array<uint64_t, 6> TestVals {0ULL, 1ULL, 0x7FULL, 0x8000ULL, 0x8000'0000ULL, 0x8000'0000'0000'0000ULL};
    for (const auto& NC : NegCases) {
      Env.LoadCode(NC.Code);
      for (const uint64_t V : TestVals) {
        auto* Slot = Env.BufA() + 64;
        std::memset(Slot, 0xAA, 16);
        StoreElem(Slot, NC.Size, V);
        auto* Frame = Env.Thread->CurrentFrame;
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Slot);
        Frame->State.gregs[FEXCore::X86State::REG_RAX] = reinterpret_cast<uint64_t>(Slot);
        Env.RunGuest();

        const uint64_t Mask = NC.Size == 8 ? ~0ULL : ((1ULL << (NC.Size * 8)) - 1ULL);
        const uint64_t Expected = (0ULL - (V & Mask)) & Mask;
        const uint64_t ExpFlags = CalcSubFlags(NC.Size, 0ULL, V);
        CHECK(LoadElem(Slot, NC.Size) == Expected);
        CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == ExpFlags);
      }
    }

    // 2. Aliased lock cmpxchg [rax], rcx (Dst==Expected==Addr) and [rdi], rax (Dst==Expected==Desired)
    {
      // lock cmpxchg qword [rax], rcx; pushfq; pop r11; ret
      Env.LoadCode({0xF0, 0x48, 0x0F, 0xB1, 0x08, 0x9C, 0x41, 0x5B, 0xC3});
      auto* Slot = Env.BufA() + 128;
      const uint64_t SlotAddr = reinterpret_cast<uint64_t>(Slot);
      // Match case: *Slot == SlotAddr -> writes RCX, returns SlotAddr in RAX, ZF=1.
      StoreElem(Slot, 8, SlotAddr);
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = SlotAddr;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0xCAFE'BABE'DEAD'BEEFULL;
      Env.RunGuest();
      CHECK(LoadElem(Slot, 8) == 0xCAFE'BABE'DEAD'BEEFULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == SlotAddr);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ZF) == RFLAGS_ZF);

      // Mismatch case: *Slot != SlotAddr -> memory unchanged, returns *Slot in RAX, ZF=0.
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = SlotAddr;
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0x1111'2222'3333'4444ULL;
      Env.RunGuest();
      CHECK(LoadElem(Slot, 8) == 0xCAFE'BABE'DEAD'BEEFULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0xCAFE'BABE'DEAD'BEEFULL);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ZF) == 0);
    }

    {
      // lock cmpxchg qword [rdi], rax; pushfq; pop r11; ret
      Env.LoadCode({0xF0, 0x48, 0x0F, 0xB1, 0x07, 0x9C, 0x41, 0x5B, 0xC3});
      auto* Slot = Env.BufA() + 144;
      StoreElem(Slot, 8, 0x1234'5678'9ABC'DEF0ULL);
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Slot);
      Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0x0000'0000'1111'2222ULL;
      Env.RunGuest();
      CHECK(LoadElem(Slot, 8) == 0x1234'5678'9ABC'DEF0ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x1234'5678'9ABC'DEF0ULL);
      CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ZF) == 0);
    }

    // 3. LL/SC & LSE xchg / xadd / lock and / lock or / lock xor / lock sub
    {
      // xchg byte [rdi], cl; ret (upper bytes of RCX must stay intact; loaded byte zero-extended in CL)
      Env.LoadCode({0x86, 0x0F, 0xC3});
      auto* Slot = Env.BufA() + 160;
      *Slot = 0xAB;
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Slot);
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0x1234'5678'9ABC'DE55ULL;
      Env.RunGuest();
      CHECK(*Slot == 0x55);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 0x1234'5678'9ABC'DEABULL);
    }

    {
      // lock xadd qword [rdi], rcx; ret
      Env.LoadCode({0xF0, 0x48, 0x0F, 0xC1, 0x0F, 0xC3});
      auto* Slot = Env.BufA() + 176;
      StoreElem(Slot, 8, 1000ULL);
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Slot);
      Frame->State.gregs[FEXCore::X86State::REG_RCX] = 234ULL;
      Env.RunGuest();
      CHECK(LoadElem(Slot, 8) == 1234ULL);
      CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == 1000ULL);
    }
  }
}
#endif

// ============================================================================
// 2. BranchOps.cpp — ValidateCode, EmitFloatFlags (APFLG), SwitchJump
// ============================================================================

TEST_CASE("BranchOps - ValidateCode pairs 8B loads with ldp, rebases at 512B, and folds immediate/zero CRCs", "[BranchAtomicMiscArm64Opt]["
                                                                                                              "BranchOps]") {
  RequireDisassembly();

  TestEnv Env({
    .CaptureDisasm = true,
    .HotSMC = true,
  });

  SECTION("Hot-SMC block of 560 bytes emits ldp pairs and 512-byte base rebase") {
    fextl::vector<uint8_t> Code;
    // 559 NOPs + ret = 560 bytes (35 full 16B pairs -> crosses 512B offset once).
    Code.assign(559, 0x90);
    Code.push_back(0xC3);

    const auto Lines = Env.CompileDisasm(Code, 600);
    CHECK(CountContaining(Lines, "ldp x1, x2, [x3") >= 32);
    CHECK(CountContaining(Lines, "add x3, x3, #0x200 (512)") >= 1);
    CHECK(CountContaining(Lines, "crc32x ") >= 64);
  }

  SECTION("Direct IR ValidateCode with CRC==0 and IsImmAddSub(CRC/-CRC) elides LoadConstant") {
    using namespace FEXCore::IR;
    struct CrcCase {
      uint32_t CRC;
      const char* ExpectedSubOrAdd;
      bool ExpectMovConst;
    };
    const std::array<CrcCase, 4> Cases {{
      {0U, nullptr, false},
      {0x123U, "sub w0, w0, #0x123", false},
      {static_cast<uint32_t>(-0x123), "add w0, w0, #0x123", false},
      {0x1234'5678U, "sub w0, w0, w1", true},
    }};
    for (const auto& C : Cases) {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      IREmit._ValidateCode(0, 32, C.CRC, IREmit.Invalid());
      // Exercise an exit target whose embedded address disassembles as "sub w0, w0, #0x10".
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineConstant(0x51004000), BranchHint::None, IREmit.Invalid(), IREmit.Invalid());
      Header.first->PostRA = true;

      // ValidateCode ends at the mismatch branch. The exit thunk contains address data, including the linker pointer.
      auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP(), 32);
      const auto Branch = FindFirstContaining(Lines, "cbnz w0,");
      REQUIRE(Branch.has_value());
      Lines.resize(*Branch);
      CHECK(CountContaining(Lines, "ldp x1, x2, [x3") == 2);
      CHECK(CountContaining(Lines, "crc32x ") == 4);
      if (C.ExpectedSubOrAdd) {
        CHECK(CountContaining(Lines, C.ExpectedSubOrAdd) == 1);
      } else {
        REQUIRE_FALSE(Lines.empty());
        CHECK(Lines.back().starts_with("crc32x w0,"));
        CHECK(CountContaining(Lines, "sub w0,") == 0);
        CHECK(CountContaining(Lines, "add w0,") == 0);
      }
      if (!C.ExpectMovConst) {
        CHECK(CountContaining(Lines, "movz w1,") == 0);
        CHECK(CountContaining(Lines, "mov w1, #") == 0);
      } else {
        CHECK(CountContaining(Lines, "movz w1,") + CountContaining(Lines, "mov w1, #") >= 1);
      }
    }
  }
}

TEST_CASE("BranchOps - EmitFloatFlags APFLG FGE and FLEU eliminate axflag and mrs nzcv", "[BranchAtomicMiscArm64Opt][BranchOps]") {
  RequireDisassembly();

  TestEnv Env({
    .CaptureDisasm = true,
    .ConfigureFeatures =
      [](FEXCore::HostFeatures& HF) {
        HF.SupportsFlagM = true;
        HF.SupportsFlagM2 = true;
        HF.SupportsAPFLG = true;
      },
  });

  // ucomiss xmm0, xmm1; jcc +15 -> B2_hot; B1_cold reads ZF, CF, PF (triggers Flags == 2 APFLG).
  auto MakeFloatBranch = [](uint8_t JccOpcode) -> fextl::vector<uint8_t> {
    return {
      0x0F,      0x2E, 0xC1,             // ucomiss xmm0, xmm1
      JccOpcode, 0x0F,                   // jcc +15 -> B2_hot
      0x0F,      0x94, 0xC0,             // sete al
      0x0F,      0x92, 0xC1,             // setb cl
      0x0F,      0x9A, 0xC2,             // setp dl
      0xBE,      0x00, 0x00, 0x00, 0x00, // mov esi, 0
      0xC3,                              // ret
      0xBE,      0x01, 0x00, 0x00, 0x00, // mov esi, 1
      0x48,      0x85, 0xFF,             // test rdi, rdi (kills flags on hot path)
      0xC3,                              // ret
    };
  };

  // ja (0x77, FGT) inverted -> cold stub emits EmitFloatFlags(FLEU, 2).
  {
    const auto Lines = Env.CompileDisasm(MakeFloatBranch(0x77));
    CHECK(CountContaining(Lines, "axflag") == 0);
    CHECK(CountContaining(Lines, "mrs x0, nzcv") == 0);
    CHECK(CountContaining(Lines, "csinv x0, x0, xzr, ne") == 1);
    CHECK(CountContaining(Lines, "rmif x0, #62, #nZCv") == 1);
  }

  // jb (0x72, FLU) inverted -> cold stub emits EmitFloatFlags(FGE, 2).
  {
    const auto Lines = Env.CompileDisasm(MakeFloatBranch(0x72));
    CHECK(CountContaining(Lines, "axflag") == 0);
    CHECK(CountContaining(Lines, "mrs x0, nzcv") == 0);
    CHECK(CountContaining(Lines, "rmif x0, #62, #nZcv") == 1);
  }
}

TEST_CASE("BranchOps - SwitchJump simplifies sparse, uniform, 2-way 4-case, and trailing-fallback switches", "[BranchAtomicMiscArm64Opt]["
                                                                                                             "BranchOps]") {
  RequireDisassembly();

  TestEnv Env({
    .CaptureDisasm = true,
    .ReadOnlySwitch = true,
    .ForExecution = true,
  });

  // Build x86-64 Idiom 2a jump table:
  //   cmp eax, Count-1; ja Default; lea rcx, [rip + disp -> Table]; jmp qword ptr [rcx + rax*8]
  auto BuildAndCompileSwitch = [&](const std::vector<size_t>& CaseOffsets, size_t DefaultOff) -> fextl::vector<fextl::string> {
    REQUIRE(CaseOffsets.size() >= 2);
    REQUIRE(CaseOffsets.size() <= 64);
    for (size_t i = 0; i < CaseOffsets.size(); ++i) {
      const uint64_t Target = Env.CodeRIP(CaseOffsets[i]);
      std::memcpy(Env.BufA() + i * 8, &Target, 8);
    }

    fextl::vector<uint8_t> Code(0x400, 0xCC);
    auto WriteStub = [&](size_t Off, uint32_t RetVal) {
      Code[Off + 0] = 0xB8;
      std::memcpy(Code.data() + Off + 1, &RetVal, 4);
      Code[Off + 5] = 0xC3;
    };
    WriteStub(0x100, 0x1111); // Target A
    WriteStub(0x120, 0x2222); // Target B
    WriteStub(0x140, 0x3333); // Target C
    WriteStub(0x160, 0x4444); // Target D
    WriteStub(0x180, 0x5555); // Target E
    WriteStub(DefaultOff, 0xDEAD);

    fextl::vector<uint8_t> Entry;
    // cmp eax, Count - 1
    Entry.insert(Entry.end(), {0x83, 0xF8, static_cast<uint8_t>(CaseOffsets.size() - 1)});
    // ja DefaultOff
    Entry.insert(Entry.end(), {0x0F, 0x87});
    const size_t JaDisp = Entry.size();
    EmitU32(Entry, 0);
    const size_t AfterJa = Entry.size();
    // mov rcx, imm64(TableAddr)
    Entry.insert(Entry.end(), {0x48, 0xB9});
    const uint64_t TableAddr = reinterpret_cast<uint64_t>(Env.BufA());
    for (int b = 0; b < 8; ++b) {
      Entry.push_back(static_cast<uint8_t>((TableAddr >> (b * 8)) & 0xFF));
    }
    // jmp qword ptr [rcx + rax*8]
    Entry.insert(Entry.end(), {0xFF, 0x24, 0xC1});

    std::memcpy(Code.data(), Entry.data(), Entry.size());
    EmitRel32At(Code.data(), JaDisp, AfterJa, DefaultOff);

    return Env.CompileDisasm(Code);
  };

  constexpr size_t A = 0x100;
  constexpr size_t B = 0x120;
  constexpr size_t Def = 0x200;

  SECTION("Uniform 4-case [A, A, A, A] uses lsr #2 + cbz with zero indirect br") {
    const auto Lines = BuildAndCompileSwitch({A, A, A, A}, Def);
    CHECK(CountContaining(Lines, "br x0") == 0);
    CHECK(CountContaining(Lines, "lsr x0, x4, #2") + CountContaining(Lines, "lsr w0, w4, #2") == 1);
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    for (uint64_t i = 0; i < 8; ++i) {
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = i;
      Env.RunGuest();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (i < 4 ? 0x1111ULL : 0xDEADULL));
    }
#endif
  }

  SECTION("Two-way 4-case [A, A, B, B] uses lsr #2 + cbnz + tbz #1 with zero indirect br") {
    const auto Lines = BuildAndCompileSwitch({A, A, B, B}, Def);
    CHECK(CountContaining(Lines, "br x0") == 0);
    CHECK(CountContaining(Lines, "tbz w4, #1,") + CountContaining(Lines, "tbz x4, #1,") == 1);
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    const std::array<uint64_t, 6> Expected {0x1111, 0x1111, 0x2222, 0x2222, 0xDEAD, 0xDEAD};
    for (uint64_t i = 0; i < Expected.size(); ++i) {
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = i;
      Env.RunGuest();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[i]);
    }
#endif
  }

  SECTION("Sparse 6-case [Def, A, B, B, Def, Def] uses direct branches + collapsed pair with zero br") {
    const auto Lines = BuildAndCompileSwitch({Def, A, B, B, Def, Def}, Def);
    CHECK(CountContaining(Lines, "br x0") == 0);
    CHECK(CountContaining(Lines, "lsr x0, x0, #1") + CountContaining(Lines, "lsr w0, w0, #1") >= 1);
#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
    const std::array<uint64_t, 8> Expected {0xDEAD, 0x1111, 0x2222, 0x2222, 0xDEAD, 0xDEAD, 0xDEAD, 0xDEAD};
    for (uint64_t i = 0; i < Expected.size(); ++i) {
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = i;
      Env.RunGuest();
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[i]);
    }
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFFULL;
    Env.RunGuest();
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xDEADULL);
#endif
  }

  SECTION("9-case switch with 1 trailing FallbackBlock trims trampoline table from Pow2=16 down to Pow2=8") {
    using namespace FEXCore::IR;
    FEXCore::Utils::PooledAllocatorMalloc Allocator;
    IREmitter IREmit(Allocator, false);
    IREmit.ReownOrClaimBuffer();
    auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
    auto EntryBlock = IREmit.CreateCodeNode().Node;
    Header.first->Blocks = IREmit.WrapNode(EntryBlock);
    Ref PrevBlock = EntryBlock;
    std::array<Ref, 8> CaseBlocks {};
    for (auto& Blk : CaseBlocks) {
      Blk = IREmit.CreateCodeNode().Node;
      IREmit.LinkCodeBlocks(PrevBlock, Blk);
      PrevBlock = Blk;
    }
    auto FallbackBlock = IREmit.CreateCodeNode().Node;
    IREmit.LinkCodeBlocks(PrevBlock, FallbackBlock);

    std::array<OrderedNodeWrapper, 9> Wrappers {
      IREmit.WrapNode(CaseBlocks[0]), IREmit.WrapNode(CaseBlocks[1]), IREmit.WrapNode(CaseBlocks[2]),
      IREmit.WrapNode(CaseBlocks[3]), IREmit.WrapNode(CaseBlocks[4]), IREmit.WrapNode(CaseBlocks[5]),
      IREmit.WrapNode(CaseBlocks[6]), IREmit.WrapNode(CaseBlocks[7]), IREmit.WrapNode(FallbackBlock),
    };
    const uint32_t TableOffset = IREmit.AllocateSwitchJumpTable(Wrappers);
    const FEXCore::IR::PhysicalRegister RegX4 {FEXCore::IR::RegClass::GPRFixed, FEXCore::X86State::REG_RAX};

    IREmit.SetCurrentCodeBlock(EntryBlock);
    IREmit._SwitchJump(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(RegX4.Raw), IREmit.WrapNode(FallbackBlock), TableOffset, 9);

    auto EmitLeafBlock = [&](Ref Blk, int64_t RipOff) {
      IREmit.SetCurrentCodeBlock(Blk);
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, RipOff), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
    };
    for (size_t i = 0; i < CaseBlocks.size(); ++i) {
      EmitLeafBlock(CaseBlocks[i], static_cast<int64_t>((i + 1) * 0x10));
    }
    EmitLeafBlock(FallbackBlock, 0x200);
    Header.first->PostRA = true;

    const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
    const auto AdrIdx = FindFirstContaining(Lines, "adr x0,");
    REQUIRE(AdrIdx.has_value());
    REQUIRE(*AdrIdx + 2 < Lines.size());
    CHECK(Lines[*AdrIdx + 2].find("br x0") != std::string::npos);
    CHECK(CountContaining(Lines, "lsr x0, x4, #3") == 1);
    CHECK(CountContaining(Lines, "lsr x0, x4, #4") == 0);
  }
}

// ============================================================================
// 3. MiscOps.cpp — ProcessorID & SetRoundingMode
// ============================================================================

TEST_CASE("MiscOps - ProcessorID uses post-index ldp and SetRoundingMode folds inline constant MXCSR", "[BranchAtomicMiscArm64Opt]["
                                                                                                       "MiscOps]") {
  RequireDisassembly();

  SECTION("ProcessorID (!SupportsCPUIndexInTPIDRRO) merges ldp + add sp into post-index ldp") {
    TestEnv Env({
      .CaptureDisasm = true,
      .ConfigureFeatures = [](FEXCore::HostFeatures& HF) { HF.SupportsCPUIndexInTPIDRRO = false; },
    });
    // rdtscp; ret
    const auto Lines = Env.CompileDisasm({0x0F, 0x01, 0xF9, 0xC3});
    CHECK(CountContaining(Lines, "ldp w0, w1, [sp], #16") == 1);
    CHECK(CountContaining(Lines, "add sp, sp, #0x10") == 0);
  }

  SECTION("SetRoundingMode with SetDAZ=true and inline-constant RoundMode/MXCSR drops rbit/bfxil") {
    TestEnv Env({
      .CaptureDisasm = true,
      .ConfigureFeatures = [](FEXCore::HostFeatures& HF) { HF.SupportsAFP = true; },
    });
    using namespace FEXCore::IR;
    for (uint64_t RMode = 0; RMode < 8; ++RMode) {
      for (const bool DAZ : {false, true}) {
        FEXCore::Utils::PooledAllocatorMalloc Allocator;
        IREmitter IREmit(Allocator, false);
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
        auto Block = IREmit.CreateCodeNode();
        IREmit.SetCurrentCodeBlock(Block);
        Header.first->Blocks = IREmit.WrapNode(Block);

        auto RModeConst = IREmit._InlineConstant(RMode);
        auto MxcsrConst = IREmit._InlineConstant((RMode << 13) | (DAZ ? (1ULL << 6) : 0ULL));
        IREmit._SetRoundingMode(RModeConst, true, MxcsrConst);
        IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                             IREmit.Invalid());
        Header.first->PostRA = true;

        const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
        CHECK(CountContaining(Lines, "rbit ") == 0);
        CHECK(CountContaining(Lines, "and w2, w") >= 1);
        if (RMode == 0 && !DAZ) {
          CHECK(CountContaining(Lines, "eor w") == 0);
          CHECK(CountContaining(Lines, "bfxil w2, w0, #0, #1") == 1);
        }
      }
    }
  }
}

// ============================================================================
// 4. RepScanOps.cpp — Disassembly & Execution (Non-CSSC + CSSC)
// ============================================================================

TEST_CASE("RepScanOps - Disassembly verifies CSSC umin/umax/ctz, uminv 32B scan, 32B zero-skip, and scaled loads", "[BranchAtomicMiscArm64O"
                                                                                                                   "pt][RepScanOps]") {
  RequireDisassembly();

  for (const bool SupportsCSSC : {false, true}) {
    TestEnv Env({
      .CaptureDisasm = true,
      .ConfigureFeatures =
        [SupportsCSSC](FEXCore::HostFeatures& HF) {
          HF.SupportsCSSC = SupportsCSSC;
          HF.HasSlowVectorPairLoads = false;
        },
    });

    // 1. strlen pattern: cld; mov rcx, -1; xor eax, eax; repnz scasb; ret -> 64B unrolled ldp x2 + 3x umin + uminv (0 reloads)
    {
      fextl::vector<uint8_t> Code {0xFC, 0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF, 0x31, 0xC0};
      AppendRepScas(Code, 1, /*REPE=*/false);
      Code.push_back(0xC3);
      const auto Lines = Env.CompileDisasm(Code);
      CHECK(CountContaining(Lines, "ldp q0, q1, [x") == 1);
      CHECK(CountContaining(Lines, "ldp q2, q3, [x") >= 2); // VecLoop64 [Addr, #32] + Try32FromRem [Addr, #0]
      CHECK(CountContaining(Lines, ", #32]") == 1);
      CHECK(CountContaining(Lines, "uminv b4, v4.16b") == 2); // VecLoop64 + Try32FromRem
      CHECK(CountContaining(Lines, "#0x40 (64)") == 1);
      CHECK(CountContaining(Lines, "ldr q0, [x") == 0); // zero Found reloads!
      CHECK(CountContaining(Lines, "lsr x3, x0, #9") == 0);
      CHECK(CountContaining(Lines, "umin x2, x2, x0") == (SupportsCSSC ? 1U : 0U));
      CHECK(CountContaining(Lines, "ctz x0, x0") == (SupportsCSSC ? 1U : 0U));
      CHECK(CountContaining(Lines, "rbit x0, x0") == (SupportsCSSC ? 0U : 1U));
      CHECK(CountContaining(Lines, "ccmp ") >= 2); // inline scalar + PageBridgeScalar
    }

    // 2. zero-skip: cld; mov rcx, -1; xor eax, eax; repz scasb; ret -> 64B unrolled ldp x2 + 3x orr + umaxp (0 reloads)
    {
      fextl::vector<uint8_t> Code {0xFC, 0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF, 0x31, 0xC0};
      AppendRepScas(Code, 1, /*REPE=*/true);
      Code.push_back(0xC3);
      const auto Lines = Env.CompileDisasm(Code);
      CHECK(CountContaining(Lines, "ldp q0, q1, [x") == 1);
      CHECK(CountContaining(Lines, "ldp q2, q3, [x") >= 2);
      CHECK(CountContaining(Lines, ", #32]") == 1);
      CHECK(CountContaining(Lines, "orr v4.16b, v0.16b, v1.16b") == 1);
      CHECK(CountContaining(Lines, "orr v5.16b, v2.16b, v3.16b") == 1);
      CHECK(CountContaining(Lines, "umaxp v4.4s, v4.4s, v4.4s") == 2); // VecLoop64 + Try32FromRem
      CHECK(CountContaining(Lines, "#0x40 (64)") == 1);
      CHECK(CountContaining(Lines, "ldr q0, [x") == 0); // zero Found reloads!
      CHECK(CountContaining(Lines, "ldrb w") >= 3);     // inline + indexed Found + bridge
      CHECK(CountContaining(Lines, "umin x2, x2, x0") == (SupportsCSSC ? 1U : 0U));
      CHECK(CountContaining(Lines, "ctz x0, x0") == (SupportsCSSC ? 1U : 0U));
    }

    // 3. non-zero REPE: cld; repz scasd; ret -> 64B unrolled ldp x2 + 4x eor + 3x orr + umaxp + scaled ldr [base, idx, lsl #2]
    {
      fextl::vector<uint8_t> Code {0xFC};
      AppendRepScas(Code, 4, /*REPE=*/true);
      Code.push_back(0xC3);
      const auto Lines = Env.CompileDisasm(Code);
      CHECK(CountContaining(Lines, "ldp q0, q1, [x") == 1);
      CHECK(CountContaining(Lines, "ldp q2, q3, [x") >= 2);
      CHECK(CountContaining(Lines, ", #32]") == 1);
      CHECK(CountContaining(Lines, "eor v0.16b, v0.16b, v6.16b") == 1);
      CHECK(CountContaining(Lines, "eor v1.16b, v1.16b, v6.16b") == 1);
      CHECK(CountContaining(Lines, "umaxp v4.4s, v4.4s, v4.4s") == 2); // VecLoop64 + Try32FromRem
      CHECK(CountContaining(Lines, "cmeq v1.4s, v1.4s, v6.4s") == 1);  // Try16
      CHECK(CountContaining(Lines, "#0x40 (64)") == 1);
      CHECK(CountContaining(Lines, ", lsl #2]") >= 1);
      CHECK(CountContaining(Lines, "ctz x0, x0") == (SupportsCSSC ? 1U : 0U));
    }

    // 4. non-zero REPNZ: cld; repnz scasb; ret -> 64B unrolled ldp x2 + 4x cmeq + 3x orr + umaxp
    {
      fextl::vector<uint8_t> Code {0xFC};
      AppendRepScas(Code, 1, /*REPE=*/false);
      Code.push_back(0xC3);
      const auto Lines = Env.CompileDisasm(Code);
      CHECK(CountContaining(Lines, "ldp q0, q1, [x") == 1);
      CHECK(CountContaining(Lines, ", #32]") == 1);
      CHECK(CountContaining(Lines, "cmeq v0.16b, v0.16b, v6.16b") == 1);
      CHECK(CountContaining(Lines, "cmeq v3.16b, v3.16b, v6.16b") >= 1);
      CHECK(CountContaining(Lines, "umaxp v4.4s, v4.4s, v4.4s") == 2);
      CHECK(CountContaining(Lines, "#0x40 (64)") == 1);
    }

    // 5. repz cmpsq & repnz cmpsb: 64B unrolled 4x ldp + 4x eor/cmeq + CSSC umax+umin+ctz + dual scaled ldr
    {
      fextl::vector<uint8_t> Code {0xFC};
      AppendRepCmps(Code, 8, /*REPE=*/true);
      Code.push_back(0xC3);
      const auto Lines = Env.CompileDisasm(Code);
      CHECK(CountContaining(Lines, "ldp q0, q1, [x") == 1);
      CHECK(CountContaining(Lines, "ldp q2, q3, [x") >= 2);
      CHECK(CountContaining(Lines, ", #32]") == 2); // DstAddr #32 + SrcAddr #32
      CHECK(CountContaining(Lines, "eor v0.16b, v0.16b, v4.16b") == 1);
      CHECK(CountContaining(Lines, "umaxp v4.4s, v4.4s, v4.4s") == 2);
      CHECK(CountContaining(Lines, "#0x40 (64)") == 2); // DstAddr + SrcAddr
      CHECK(CountContaining(Lines, "lsr x3, x0, #9") == 0);
      CHECK(CountContaining(Lines, "umax x1, x3, x1") == (SupportsCSSC ? 1U : 0U));
      CHECK(CountContaining(Lines, "umin x2, x2, x0") == (SupportsCSSC ? 1U : 0U));
      CHECK(CountContaining(Lines, "ctz x0, x0") == (SupportsCSSC ? 1U : 0U));
      CHECK(CountContaining(Lines, ", lsl #3]") >= 2);
    }
    {
      fextl::vector<uint8_t> Code {0xFC};
      AppendRepCmps(Code, 1, /*REPE=*/false);
      Code.push_back(0xC3);
      const auto Lines = Env.CompileDisasm(Code);
      CHECK(CountContaining(Lines, ", #32]") == 2);
      CHECK(CountContaining(Lines, "cmeq v0.16b, v0.16b, v4.16b") == 1);
      CHECK(CountContaining(Lines, "umaxp v4.4s, v4.4s, v4.4s") == 2);
      CHECK(CountContaining(Lines, "#0x40 (64)") == 2);
    }

    // 6. Negative test: when pinned FPRs consume dynamic FPR pool (< 4 free), cleanly fall back to 32B/16B.
    {
      using namespace FEXCore::IR;
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      Block.first->NumPinnedFPRs = 12; // Leaves only 2 of 14 dynamic FPRs unpinned (< 4 needed for 64B).
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      const PhysicalRegister RegRDI {RegClass::GPRFixed, FEXCore::X86State::REG_RDI};
      const PhysicalRegister RegRCX {RegClass::GPRFixed, FEXCore::X86State::REG_RCX};
      const PhysicalRegister RegLast {RegClass::GPR, 0};
      auto Val = IREmit._InlineConstant(0);
      auto Dir = IREmit._InlineConstant(1);
      IREmit._RepScas(OpSize::i8Bit, /*REPE=*/false, IREmit.WrapNode(Val), OrderedNodeWrapper::FromImmediate(RegRDI.Raw),
                      OrderedNodeWrapper::FromImmediate(RegRCX.Raw), IREmit.WrapNode(Dir), OrderedNodeWrapper::FromImmediate(RegLast.Raw));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "uminv b0, v0.16b") == 1); // 32B fallback
      CHECK(CountContaining(Lines, ", #32]") == 0);
      CHECK(CountContaining(Lines, "#0x40 (64)") == 0);
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("RepScanOps - Differential execution across CSSC/non-CSSC, 32B zero-scan/zero-skip, page bridges, and guard pages", "[BranchAtomi"
                                                                                                                              "cMiscArm64Op"
                                                                                                                              "t]["
                                                                                                                              "RepScanOps"
                                                                                                                              "]") {
  for (const bool SupportsCSSC : {false, true}) {
    if (SupportsCSSC && !HostCanExecuteCSSC()) {
      continue;
    }
    TestEnv Env({
      .CaptureDisasm = false,
      .ForExecution = true,
      .ConfigureFeatures = [SupportsCSSC](FEXCore::HostFeatures& HF) { HF.SupportsCSSC = SupportsCSSC; },
    });

    // 1. RepScas: zero-scan (32B uminv), zero-skip (32B orr+umaxp), non-zero REPE (cmeq+shrn+fmov+mvn), non-zero REPNZ.
    for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
      for (const bool REPE : {false, true}) {
        for (const bool ZeroConst : {false, true}) {
          fextl::vector<uint8_t> Code;
          AppendPushR10Popfq(Code);
          Code.push_back(0xFC); // cld
          if (ZeroConst) {
            Code.insert(Code.end(), {0x31, 0xC0}); // xor eax, eax
          }
          AppendRepScas(Code, ElemBytes, REPE);
          AppendPushfqPopR11(Code);
          Code.push_back(0xC3);
          Env.LoadCode(Code);

          const uint64_t Needle = ZeroConst ? 0ULL : (0x5A5A'5A5A'5A5A'5A5AULL);
          const uint64_t Other = ZeroConst ? 0x3333'3333'3333'3333ULL : 0x7E7E'7E7E'7E7E'7E7EULL;
          const uint64_t Fill = REPE ? Needle : Other;
          const uint64_t Stop = REPE ? Other : Needle;

          // Sweep offsets near the 4 KiB guest page boundary (exercising PageBridgeScalar, Try16, Try32FromRem, and VecLoop64)
          // and stop positions hitting chunks 0..3, remainder chunks, and multi-64B cross-page runs.
          const std::array<size_t, 6> StartOffsets {0,
                                                    TestEnv::GuestPageSize - 80,
                                                    TestEnv::GuestPageSize - 48,
                                                    TestEnv::GuestPageSize - 33,
                                                    TestEnv::GuestPageSize - 17,
                                                    TestEnv::GuestPageSize - 7};
          const std::array<size_t, 12> StopIdxList {0, 1, 15, 16, 31, 32, 47, 48, 63, 64, 95, 193};

          for (const size_t StartOff : StartOffsets) {
            const size_t MaxElems = (Env.BufSize() - StartOff) / ElemBytes;
            const size_t Count = std::min<size_t>(MaxElems, 224);
            if (Count == 0) {
              continue;
            }
            for (const size_t StopIdx : StopIdxList) {
              uint8_t* Base = Env.BufA() + StartOff;
              for (size_t i = 0; i < Count; ++i) {
                StoreElem(Base + i * ElemBytes, ElemBytes, Fill);
              }
              if (StopIdx < Count) {
                StoreElem(Base + StopIdx * ElemBytes, ElemBytes, Stop);
              }

              const uint64_t TestRCX = (StopIdx < Count && (StopIdx & 1) == 0) ? ~0ULL : Count;
              const uint64_t InitFlags = RFLAGS_CF | RFLAGS_OF;
              const auto Ref = RefRepScasFwd(ElemBytes, REPE, Needle, reinterpret_cast<uint64_t>(Base), TestRCX, InitFlags);

              auto* Frame = Env.Thread->CurrentFrame;
              Frame->State.gregs[FEXCore::X86State::REG_RAX] = Needle;
              Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Base);
              Frame->State.gregs[FEXCore::X86State::REG_RCX] = TestRCX;
              Frame->State.gregs[FEXCore::X86State::REG_R10] = InitFlags;
              Env.RunGuest();

              CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == Ref.RDI);
              CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Ref.RCX);
              CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Ref.Flags);
            }
          }

          // Guard-page safety across 64B + 16B/32B/48B tails flush with GuardAfterA (PROT_NONE).
          for (const size_t TailBytes : {size_t {96}, size_t {144}, size_t {160}, size_t {176}}) {
            uint8_t* FlushBase = Env.GuardAfterA() - TailBytes;
            const size_t TailElems = TailBytes / ElemBytes;
            for (size_t i = 0; i < TailElems; ++i) {
              StoreElem(FlushBase + i * ElemBytes, ElemBytes, Fill);
            }
            StoreElem(FlushBase + (TailElems - 1) * ElemBytes, ElemBytes, Stop);

            const auto Ref = RefRepScasFwd(ElemBytes, REPE, Needle, reinterpret_cast<uint64_t>(FlushBase), ~0ULL, 0);
            auto* Frame = Env.Thread->CurrentFrame;
            Frame->State.gregs[FEXCore::X86State::REG_RAX] = Needle;
            Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(FlushBase);
            Frame->State.gregs[FEXCore::X86State::REG_RCX] = ~0ULL;
            Frame->State.gregs[FEXCore::X86State::REG_R10] = 0;
            Env.RunGuest();
            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == Ref.RDI);
            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Ref.RCX);
            CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Ref.Flags);
          }
        }
      }
    }

    // 2. RepCmps: all 4 widths, REPE & REPNZ, misaligned page-crossing pairs + guard pages.
    for (const uint32_t ElemBytes : {1U, 2U, 4U, 8U}) {
      for (const bool REPE : {false, true}) {
        fextl::vector<uint8_t> Code;
        AppendPushR10Popfq(Code);
        Code.push_back(0xFC); // cld
        AppendRepCmps(Code, ElemBytes, REPE);
        AppendPushfqPopR11(Code);
        Code.push_back(0xC3);
        Env.LoadCode(Code);

        const std::array<std::pair<size_t, size_t>, 5> OffPairs {{
          {0, 0},
          {TestEnv::GuestPageSize - 80, TestEnv::GuestPageSize - 112},
          {TestEnv::GuestPageSize - 15, TestEnv::GuestPageSize - 33},
          {TestEnv::GuestPageSize - 32, TestEnv::GuestPageSize - 7},
          {TestEnv::GuestPageSize - 16, TestEnv::GuestPageSize - 16},
        }};
        for (const auto [DstOff, SrcOff] : OffPairs) {
          const size_t Count = 192 / ElemBytes + 5;
          uint8_t* DstBase = Env.BufA() + DstOff;
          uint8_t* SrcBase = Env.BufB() + SrcOff;
          for (const size_t StopIdx : {size_t {0}, size_t {1}, size_t {15 / ElemBytes}, size_t {16 / ElemBytes}, size_t {32 / ElemBytes},
                                       size_t {48 / ElemBytes}, size_t {63 / ElemBytes}, size_t {64 / ElemBytes}, Count / 2, Count - 1, Count}) {
            for (size_t i = 0; i < Count; ++i) {
              const uint64_t ValA = 0x1010'1010'1010'1010ULL + i;
              const uint64_t ValB = REPE ? ValA : (ValA ^ 0x55ULL);
              StoreElem(DstBase + i * ElemBytes, ElemBytes, ValA);
              StoreElem(SrcBase + i * ElemBytes, ElemBytes, ValB);
            }
            if (StopIdx < Count) {
              const uint64_t ValA = LoadElem(DstBase + StopIdx * ElemBytes, ElemBytes);
              StoreElem(SrcBase + StopIdx * ElemBytes, ElemBytes, REPE ? (ValA ^ 0x01ULL) : ValA);
            }

            const uint64_t TestRCX = (StopIdx < Count) ? ~0ULL : Count;
            const auto Ref =
              RefRepCmpsFwd(ElemBytes, REPE, reinterpret_cast<uint64_t>(DstBase), reinterpret_cast<uint64_t>(SrcBase), TestRCX, RFLAGS_OF);

            auto* Frame = Env.Thread->CurrentFrame;
            Frame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(DstBase);
            Frame->State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(SrcBase);
            Frame->State.gregs[FEXCore::X86State::REG_RCX] = TestRCX;
            Frame->State.gregs[FEXCore::X86State::REG_R10] = RFLAGS_OF;
            Env.RunGuest();

            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == Ref.RDI);
            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == Ref.RSI);
            CHECK(Frame->State.gregs[FEXCore::X86State::REG_RCX] == Ref.RCX);
            CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == Ref.Flags);
          }
        }
      }
    }

#ifdef VIXL_SIMULATOR
    // 3. Fault-atomicity on chunk 0: PROT_NONE fault leaves RDI, RSI, RCX, and NZCV 100% untouched.
    {
      fextl::vector<uint8_t> Code {0xFC, 0xB8, 0x00, 0x00, 0x00, 0x00}; // cld; mov eax, 0 (preserves flags)
      AppendRepScas(Code, 1, /*REPE=*/true);                            // 32B zero-skip
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.CodeRIP(), 64, false, false);
      auto Compiled = Env.Impl()->CompileCode(Env.Thread, Env.CodeRIP(), 64);
      REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
      const uint8_t* EntryPtr = Compiled.CompiledCode.EntryPoints.at(Env.CodeRIP());

      vixl::aarch64::Decoder Decoder;
      vixl::aarch64::Simulator Sim(&Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate());
      Sim.DisableGCSCheck();

      const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
      const uint32_t RdiReg = SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RDI];
      const uint32_t RcxReg = SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RCX];
      const uint64_t FaultAddr = reinterpret_cast<uint64_t>(Env.GuardAfterA());
      const uint64_t InitRCX = 128;

      Sim.WriteXRegister(28, reinterpret_cast<int64_t>(Env.Thread->CurrentFrame));
      Sim.WriteXRegister(RdiReg, static_cast<int64_t>(FaultAddr));
      Sim.WriteXRegister(RcxReg, static_cast<int64_t>(InitRCX));
      Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RAX], 0);
      Sim.ReadNzcv().SetFlags(0b1010); // N=1, Z=0, C=1, V=0

      struct sigaction NewAct {}, OldAct {};
      NewAct.sa_handler = FaultSignalHandler;
      sigemptyset(&NewAct.sa_mask);
      REQUIRE(sigaction(SIGSEGV, &NewAct, &OldAct) == 0);

      bool Faulted = false;
      if (sigsetjmp(g_FaultJmpBuf, 1) == 0) {
        g_FaultJmpArmed = 1;
        Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPtr));
        g_FaultJmpArmed = 0;
      } else {
        Faulted = true;
      }
      REQUIRE(sigaction(SIGSEGV, &OldAct, nullptr) == 0);

      CHECK(Faulted);
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(RdiReg)) == FaultAddr);
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(RcxReg)) == InitRCX);
      CHECK(Sim.ReadNzcv().GetFlags() == 0b1010U);
    }

    // 4. Fault-atomicity on 64B RepCmps chunk 0: SrcAddr unmapped while DstAddr mapped leaves RDI/RSI/RCX/NZCV untouched.
    {
      fextl::vector<uint8_t> Code {0xFC}; // cld
      AppendRepCmps(Code, 1, /*REPE=*/true);
      Code.push_back(0xC3);
      Env.LoadCode(Code);

      Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.CodeRIP(), 64, false, false);
      auto Compiled = Env.Impl()->CompileCode(Env.Thread, Env.CodeRIP(), 64);
      REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
      const uint8_t* EntryPtr = Compiled.CompiledCode.EntryPoints.at(Env.CodeRIP());

      vixl::aarch64::Decoder Decoder;
      vixl::aarch64::Simulator Sim(&Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate());
      Sim.DisableGCSCheck();

      const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
      const uint32_t RdiReg = SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RDI];
      const uint32_t RsiReg = SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RSI];
      const uint32_t RcxReg = SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RCX];
      const uint64_t ValidDst = reinterpret_cast<uint64_t>(Env.BufA());
      const uint64_t FaultSrc = reinterpret_cast<uint64_t>(Env.GuardAfterB());
      const uint64_t InitRCX = 256;

      Sim.WriteXRegister(28, reinterpret_cast<int64_t>(Env.Thread->CurrentFrame));
      Sim.WriteXRegister(RdiReg, static_cast<int64_t>(ValidDst));
      Sim.WriteXRegister(RsiReg, static_cast<int64_t>(FaultSrc));
      Sim.WriteXRegister(RcxReg, static_cast<int64_t>(InitRCX));
      Sim.ReadNzcv().SetFlags(0b0101);

      struct sigaction NewAct {}, OldAct {};
      NewAct.sa_handler = FaultSignalHandler;
      sigemptyset(&NewAct.sa_mask);
      REQUIRE(sigaction(SIGSEGV, &NewAct, &OldAct) == 0);

      bool Faulted = false;
      if (sigsetjmp(g_FaultJmpBuf, 1) == 0) {
        g_FaultJmpArmed = 1;
        Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPtr));
        g_FaultJmpArmed = 0;
      } else {
        Faulted = true;
      }
      REQUIRE(sigaction(SIGSEGV, &OldAct, nullptr) == 0);

      CHECK(Faulted);
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(RdiReg)) == ValidDst);
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(RsiReg)) == FaultSrc);
      CHECK(static_cast<uint64_t>(Sim.ReadXRegister(RcxReg)) == InitRCX);
      CHECK(Sim.ReadNzcv().GetFlags() == 0b0101U);
    }
#endif
  }
}

// ============================================================================
// 5. Round-2 MiscOps (WFET, Rounding Chain Fusion + LazyAFP, RDRAND)
// ============================================================================

TEST_CASE("MiscOps R2 - WFET bitfield scale/imm12, rounding chain fusion, LazyAFP elision, and RDRAND spill pruning", "[BranchAtomicMiscArm"
                                                                                                                      "64Opt][MiscOps]") {
  RequireDisassembly();

  SECTION("WFET fuses TSCScale shift into ubfx+bfi / ubfx and uses imm12 cmp/add for Apple Silicon TSCScale=6 and 32") {
    for (const uint64_t Scale : {0ULL, 6ULL, 32ULL}) {
      CAPTURE(Scale);
      TestEnv Env({
        .CaptureDisasm = true,
        .ConfigureFeatures =
          [](FEXCore::HostFeatures& HF) {
            HF.SupportsWFXT = true;
            HF.SupportsECV = true;
          },
      });
      Env.Impl()->Config.TSCScale = Scale;

      // tpause rcx; ret (66 0F AE F1 C3)
      const auto Lines = Env.CompileDisasm({0x66, 0x0F, 0xAE, 0xF1, 0xC3});
      REQUIRE(CountContaining(Lines, "wfet ") >= 1);
      if (Scale == 6ULL) {
        CHECK(CountContaining(Lines, "ubfx x0, x4, #6, #26") == 1);
        CHECK(CountContaining(Lines, "bfi x0, x5, #26, #32") == 1);
        CHECK(CountContaining(Lines, "lsr x0, x0, #6") == 0);
        CHECK(CountContaining(Lines, "cmp x2, #0x61a (1562)") == 1);
        CHECK(CountContaining(Lines, "add x0, x1, #0x61a (1562)") == 1);
        CHECK(CountContaining(Lines, "mov x3, #0x61a") == 0);
      } else if (Scale == 32ULL) {
        CHECK(CountContaining(Lines, "ubfx x0, x5, #0, #32") == 1);
        CHECK(CountContaining(Lines, "bfi ") == 0);
        CHECK(CountContaining(Lines, "lsr x0, x0, #32") == 0);
        CHECK(CountContaining(Lines, "cmp x2, #0x1 (1)") == 1);
        CHECK(CountContaining(Lines, "add x0, x1, #0x1 (1)") == 1);
      } else {
        CHECK(CountContaining(Lines, "bfi x0, x5, #32, #32") == 1);
        CHECK(CountContaining(Lines, "cmp x2, x3") == 1);
      }
    }
  }

  SECTION("Chained vcvtps2ph (modes 0..3, 128-bit and 256-bit AVX128) fuses PopRoundingMode+PushRoundingMode to 1 pair of msr fpcr") {
    TestEnv Env({
      .CaptureDisasm = true,
      .ConfigureFeatures =
        [](FEXCore::HostFeatures& HF) {
          HF.ProcessFeatures.SupportsAVX = true;
          HF.ProcessFeatures.SupportsSVE256 = false;
          HF.ProcessFeatures.SupportsSVE128 = false;
        },
    });

    for (const uint8_t Imm : {0U, 1U, 2U, 3U}) {
      CAPTURE(Imm);
      // 4x vcvtps2ph xmm{0,2,4,6}, xmm{1,3,5,7}, Imm; ret
      const fextl::vector<uint8_t> Chain128 {
        0xC4, 0xE3, 0x79, 0x1D, 0xC8, Imm, // vcvtps2ph xmm0, xmm1, Imm
        0xC4, 0xE3, 0x79, 0x1D, 0xDA, Imm, // vcvtps2ph xmm2, xmm3, Imm
        0xC4, 0xE3, 0x79, 0x1D, 0xEC, Imm, // vcvtps2ph xmm4, xmm5, Imm
        0xC4, 0xE3, 0x79, 0x1D, 0xFE, Imm, // vcvtps2ph xmm6, xmm7, Imm
        0xC3,
      };
      const auto Lines = Env.CompileDisasm(Chain128);
      CHECK(CountContaining(Lines, "fcvtn ") == 4);
      CHECK(CountContaining(Lines, "mrs ") == 1);
      CHECK(CountContaining(Lines, "msr fpcr,") == 2);
    }

    // 4x 256-bit AVX128 vcvtps2ph xmm{0,2,4,6}, ymm{1,3,5,7}, 3; ret
    {
      const fextl::vector<uint8_t> Chain256 {
        0xC4, 0xE3, 0x7D, 0x1D, 0xC8, 0x03, // vcvtps2ph xmm0, ymm1, 3
        0xC4, 0xE3, 0x7D, 0x1D, 0xDA, 0x03, // vcvtps2ph xmm2, ymm3, 3
        0xC4, 0xE3, 0x7D, 0x1D, 0xEC, 0x03, // vcvtps2ph xmm4, ymm5, 3
        0xC4, 0xE3, 0x7D, 0x1D, 0xFE, 0x03, // vcvtps2ph xmm6, ymm7, 3
        0xC3,
      };
      const auto Lines = Env.CompileDisasm(Chain256);
      CHECK(CountContaining(Lines, "fcvtn ") == 4);
      CHECK(CountContaining(Lines, "fcvtn2 ") == 4);
      CHECK(CountContaining(Lines, "mrs ") == 1);
      CHECK(CountContaining(Lines, "msr fpcr,") == 2);
    }

    // Negative cases: MUST NOT fuse across faulting memory load, FP op, or mismatched rounding mode.
    {
      // vcvtps2ph xmm0, xmm1, 3; mov eax, [rdi]; vcvtps2ph xmm2, xmm3, 3; ret
      const auto FaultSep = Env.CompileDisasm({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x03, 0x8B, 0x07, 0xC4, 0xE3, 0x79, 0x1D, 0xDA, 0x03, 0xC3});
      CHECK(CountContaining(FaultSep, "msr fpcr,") == 4);

      // vcvtps2ph xmm0, xmm1, 3; addss xmm4, xmm5; vcvtps2ph xmm2, xmm3, 3; ret
      const auto FpSep =
        Env.CompileDisasm({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x03, 0xF3, 0x0F, 0x58, 0xE5, 0xC4, 0xE3, 0x79, 0x1D, 0xDA, 0x03, 0xC3});
      CHECK(CountContaining(FpSep, "msr fpcr,") == 4);

      // vcvtps2ph xmm0, xmm1, 3; vcvtps2ph xmm2, xmm3, 0; ret (different rounding modes)
      const auto DiffMode = Env.CompileDisasm({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x03, 0xC4, 0xE3, 0x79, 0x1D, 0xDA, 0x00, 0xC3});
      CHECK(CountContaining(DiffMode, "msr fpcr,") == 4);
    }

    // Direct-IR negative cases for FindPairedPushBefore(): OP_MEMCPY (OutDstAddress / OutSrcAddress)
    // and OP_PUSHTWO (in-place Addr) writing SavedReg between PushRoundingMode and PopRoundingMode
    // MUST block pairing and chaining fusion.
    {
      using namespace FEXCore::IR;
      const PhysicalRegister DynX20 {RegClass::GPR, 0};
      const PhysicalRegister DynX21 {RegClass::GPR, 1};
      const PhysicalRegister FixRDI {RegClass::GPRFixed, FEXCore::X86State::REG_RDI};
      const PhysicalRegister FixRSI {RegClass::GPRFixed, FEXCore::X86State::REG_RSI};
      const PhysicalRegister FixRCX {RegClass::GPRFixed, FEXCore::X86State::REG_RCX};
      const PhysicalRegister FixRAX {RegClass::GPRFixed, FEXCore::X86State::REG_RAX};

      auto RunClobberCase = [&](int Kind) {
        FEXCore::Utils::PooledAllocatorMalloc Allocator;
        IREmitter IREmit(Allocator, false);
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
        auto Block = IREmit.CreateCodeNode();
        IREmit.SetCurrentCodeBlock(Block);
        Header.first->Blocks = IREmit.WrapNode(Block);

        auto Push1 = IREmit._PushRoundingMode(3);
        Push1.Node->Reg = DynX20.Raw;
        if (Kind == 0) {
          // OP_MEMCPY writes SavedReg via OutDstAddress.
          auto Dir = IREmit._InlineConstant(1);
          auto Len = IREmit._InlineConstant(8);
          IREmit._MemCpy(false, OpSize::i8Bit, OrderedNodeWrapper::FromImmediate(FixRDI.Raw), OrderedNodeWrapper::FromImmediate(FixRSI.Raw),
                         IREmit.WrapNode(Len), IREmit.WrapNode(Dir), OrderedNodeWrapper::FromImmediate(DynX20.Raw),
                         OrderedNodeWrapper::FromImmediate(DynX21.Raw));
        } else if (Kind == 1) {
          // OP_MEMCPY writes SavedReg via OutSrcAddress.
          auto Dir = IREmit._InlineConstant(1);
          auto Len = IREmit._InlineConstant(8);
          IREmit._MemCpy(false, OpSize::i8Bit, OrderedNodeWrapper::FromImmediate(FixRDI.Raw), OrderedNodeWrapper::FromImmediate(FixRSI.Raw),
                         IREmit.WrapNode(Len), IREmit.WrapNode(Dir), OrderedNodeWrapper::FromImmediate(DynX21.Raw),
                         OrderedNodeWrapper::FromImmediate(DynX20.Raw));
        } else {
          // OP_PUSHTWO mutates SavedReg in-place via pre-indexed stp on Addr.
          IREmit._PushTwo(OpSize::i64Bit, OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(FixRAX.Raw),
                          OrderedNodeWrapper::FromImmediate(FixRCX.Raw), OrderedNodeWrapper::FromImmediate(DynX20.Raw));
        }
        IREmit._PopRoundingMode(OrderedNodeWrapper::FromImmediate(DynX20.Raw));
        auto Push2 = IREmit._PushRoundingMode(3);
        Push2.Node->Reg = DynX21.Raw;
        IREmit._PopRoundingMode(OrderedNodeWrapper::FromImmediate(DynX21.Raw));
        IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                             IREmit.Invalid());
        Header.first->PostRA = true;
        return Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      };

      for (int Kind : {0, 1, 2}) {
        CAPTURE(Kind);
        const auto Lines = RunClobberCase(Kind);
        CHECK(CountContaining(Lines, "msr fpcr,") == 4);
      }
    }
  }

  SECTION("LazyAFP inline PopRoundingMode elides redundant AFPActive double-store when paired with PushRoundingMode") {
    TestEnv Env({
      .CaptureDisasm = true,
      .ConfigureFeatures =
        [](FEXCore::HostFeatures& HF) {
          HF.SupportsAFP = true;
          HF.ProcessFeatures.LazyAFP = true;
        },
    });
    const auto StoreTok = fextl::fmt::format("strb w0, [x28, #{}]", offsetof(FEXCore::Core::CpuStateFrame, AFPActive));
    // 2x vcvtps2ph xmm{0,2}, xmm{1,3}, 3; ret
    const auto Lines = Env.CompileDisasm({0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x03, 0xC4, 0xE3, 0x79, 0x1D, 0xDA, 0x03, 0xC3});
    CHECK(CountContaining(Lines, "msr fpcr,") == 3); // 1 cold LazyAFP enable + 1 push + 1 pop
    // Only the single cold LazyAFP enable stub writes AFPActive (zero inline PopRoundingMode strb).
    CHECK(CountContaining(Lines, StoreTok) == 1);
  }

  SECTION("RDRAND software fallback prunes PushDynamicRegs/PopDynamicRegs, NZCV, FPCR, and callee-saved static GPRs") {
    TestEnv Env({
      .CaptureDisasm = true,
      .ConfigureConfig = []() { FEXCore::Config::Set(FEXCore::Config::CONFIG_SOFTWARERNG, "1"); },
      .ConfigureFeatures =
        [](FEXCore::HostFeatures& HF) {
          HF.SupportsRAND = false;
          HF.SupportsAFP = true;
        },
    });
    Env.Impl()->HostRNGAvailable = true;

    // rdrand rax; ret (48 0F C7 F0 C3)
    const auto Lines = Env.CompileDisasm({0x48, 0x0F, 0xC7, 0xF0, 0xC3});
    CHECK(CountContaining(Lines, "blr x1") == 1);
    CHECK(CountContaining(Lines, "mrs x") == 0);         // zero mrs nzcv, zero mrs fpcr
    CHECK(CountContaining(Lines, "msr fpcr,") == 0);     // zero FPCR write
    CHECK(CountContaining(Lines, "msr nzcv,") == 0);     // zero NZCV restore
    CHECK(CountContaining(Lines, "stp x18, x30,") == 0); // PushDynamicRegs skipped
    CHECK(CountContaining(Lines, "ldp x18, x30,") == 0); // PopDynamicRegs skipped
    CHECK(CountContaining(Lines, "str x19,") == 0);      // callee-saved static GPR x19 not spilled
    CHECK(CountContaining(Lines, "stp x19, x29,") == 0); // only x29 spilled (not x19)

    // Negative test: live caller-saved dynamic GPR (r30) across OP_RDRAND MUST emit PushDynamicRegs/PopDynamicRegs.
    {
      using namespace FEXCore::IR;
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      // On Linux x64, GeneralRegisters[5] == r30 (caller-saved dynamic GPR).
      const PhysicalRegister DynCallerSaved {RegClass::GPR, 5};
      const PhysicalRegister DynDest {RegClass::GPR, 0};
      const PhysicalRegister FixedRAX {RegClass::GPRFixed, FEXCore::X86State::REG_RAX};
      auto ConstNode = IREmit._Constant(0x1234);
      ConstNode.Node->Reg = DynCallerSaved.Raw;
      auto Rdr = IREmit._RDRAND(false);
      Rdr.Node->Reg = DynDest.Raw;
      auto Sum =
        IREmit._Add(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynDest.Raw), OrderedNodeWrapper::FromImmediate(DynCallerSaved.Raw));
      Sum.Node->Reg = FixedRAX.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto LiveLines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(LiveLines, "stp x18, x30,") == 1);
      CHECK(CountContaining(LiveLines, "ldp x18, x30,") == 1);
    }
  }
}

#ifdef VIXL_SIMULATOR
TEST_CASE("MiscOps R2 - VIXL simulated chained vcvtps2ph (modes 0..3) and RDRAND software fallback", "[BranchAtomicMiscArm64Opt]["
                                                                                                     "MiscOps]") {
  // 1. Simulated 4x chained vcvtps2ph: verify FPCR write count, observed RMode at every fcvtn, and restored FPCR/NZCV.
  {
    class RoundingChainSim final : public vixl::aarch64::Simulator {
    public:
      explicit RoundingChainSim(vixl::aarch64::Decoder* Decoder)
        : vixl::aarch64::Simulator(Decoder, stdout, vixl::aarch64::SimStack(256 * 1024).Allocate()) {
        DisableGCSCheck();
      }

      uint64_t SimFPCR {};
      uint32_t FpcrWrites {};
      bool ExitedViaIndirectBranch {};
      std::vector<uint64_t> ObservedAtFcvtn;

      void Visit(vixl::aarch64::Metadata* metadata, const vixl::aarch64::Instruction* instr) override {
        const uint32_t Bits = instr->GetInstructionBits();
        if ((Bits & 0xFFFF'FFE0U) == 0xD53B'4400U) { // mrs xRt, fpcr
          WriteXRegister(Bits & 0x1FU, static_cast<int64_t>(SimFPCR));
          return;
        }
        if ((Bits & 0xFFFF'FFE0U) == 0xD51B'4400U) { // msr fpcr, xRt
          SimFPCR = static_cast<uint64_t>(ReadXRegister(Bits & 0x1FU));
          ++FpcrWrites;
          return;
        }
        if ((Bits & 0xBFFF'FC00U) == 0x0E21'6800U) { // fcvtn / fcvtn2
          ObservedAtFcvtn.push_back(SimFPCR);
        }
        if ((Bits & 0xFFFF'FC1FU) == 0xD61F'0000U) { // br xRn (block exit)
          ExitedViaIndirectBranch = true;
          WritePc(vixl::aarch64::Simulator::kEndOfSimAddress);
          return;
        }
        vixl::aarch64::Simulator::Visit(metadata, instr);
      }
    };

    TestEnv Env({
      .CaptureDisasm = false,
      .ForExecution = true,
      .DisableVixlIndirectCalls = true,
      .ConfigureFeatures =
        [](FEXCore::HostFeatures& HF) {
          HF.SupportsAFP = true;
          HF.ProcessFeatures.LazyAFP = true;
          HF.ProcessFeatures.SupportsAVX = true;
          HF.ProcessFeatures.SupportsSVE256 = false;
          HF.ProcessFeatures.SupportsSVE128 = false;
        },
    });

    constexpr std::array<uint32_t, 4> X86ToArmRMode {0U, 2U, 1U, 3U};
    vixl::aarch64::Decoder Decoder;
    RoundingChainSim Sim(&Decoder);

    auto RunChainCase = [&](const fextl::vector<uint8_t>& Bytes, uint8_t Imm, size_t ExpectedFcvtns) {
      Env.LoadCode(Bytes);
      Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.CodeRIP(), 64, false, false);
      auto Compiled = Env.Impl()->CompileCode(Env.Thread, Env.CodeRIP(), 64);
      REQUIRE(Compiled.CompiledCode.BlockBegin != nullptr);
      const uint8_t* EntryPtr = Compiled.CompiledCode.EntryPoints.at(Env.CodeRIP());

      for (uint32_t StartArmMode = 0; StartArmMode < 4; ++StartArmMode) {
        CAPTURE(Imm, StartArmMode, ExpectedFcvtns);
        const uint64_t StartFPCR = 0x0200'0006ULL | (static_cast<uint64_t>(StartArmMode) << 22);
        const uint64_t ExpectedFcvtnFPCR = 0x0200'0006ULL | (static_cast<uint64_t>(X86ToArmRMode[Imm]) << 22);

        auto* Frame = Env.Thread->CurrentFrame;
        Frame->AFPActive = 1;
        auto* StackPtr = reinterpret_cast<uint64_t*>(Env.StackTop() - 16);
        *StackPtr = Env.StopRIP;
        const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();

        Sim.SimFPCR = StartFPCR;
        Sim.FpcrWrites = 0;
        Sim.ExitedViaIndirectBranch = false;
        Sim.ObservedAtFcvtn.clear();
        Sim.WriteXRegister(28, reinterpret_cast<int64_t>(Frame));
        Sim.WriteXRegister(29, static_cast<int64_t>(Frame->State.callret_sp));
        Sim.WriteXRegister(SigCfg.SRAGPRMapping[FEXCore::X86State::REG_RSP], reinterpret_cast<int64_t>(StackPtr));
        Sim.ReadNzcv().SetN(1);
        Sim.ReadNzcv().SetZ(0);
        Sim.ReadNzcv().SetC(0);
        Sim.ReadNzcv().SetV(1);

        Sim.RunFrom(reinterpret_cast<const vixl::aarch64::Instruction*>(EntryPtr));
        REQUIRE(Sim.ExitedViaIndirectBranch);

        REQUIRE(Sim.ObservedAtFcvtn.size() == ExpectedFcvtns);
        for (const uint64_t Obs : Sim.ObservedAtFcvtn) {
          CHECK(Obs == ExpectedFcvtnFPCR);
        }
        CHECK(Sim.SimFPCR == StartFPCR);
        CHECK(Frame->AFPActive != 0);
        CHECK(Sim.ReadNzcv().GetN() == 1U);
        CHECK(Sim.ReadNzcv().GetZ() == 0U);
        CHECK(Sim.ReadNzcv().GetC() == 0U);
        CHECK(Sim.ReadNzcv().GetV() == 1U);
        const bool Match = (StartArmMode == X86ToArmRMode[Imm]);
        const uint32_t ExpectedWrites = (Imm == 3U) ? 2U : (Match ? 0U : 2U);
        CHECK(Sim.FpcrWrites == ExpectedWrites);
      }
    };

    for (const uint8_t Imm : {0U, 1U, 2U, 3U}) {
      const fextl::vector<uint8_t> Chain128 {
        0xC4, 0xE3, 0x79, 0x1D, 0xC8, Imm,  0xC4, 0xE3, 0x79, 0x1D, 0xDA, Imm,  0xC4,
        0xE3, 0x79, 0x1D, 0xEC, Imm,  0xC4, 0xE3, 0x79, 0x1D, 0xFE, Imm,  0x0F, 0x0B, // ud2
      };
      RunChainCase(Chain128, Imm, 4);

      const fextl::vector<uint8_t> Chain256 {
        0xC4, 0xE3, 0x7D, 0x1D, 0xC8, Imm,  0xC4, 0xE3, 0x7D, 0x1D, 0xDA, Imm,  0xC4,
        0xE3, 0x7D, 0x1D, 0xEC, Imm,  0xC4, 0xE3, 0x7D, 0x1D, 0xFE, Imm,  0x0F, 0x0B, // ud2
      };
      RunChainCase(Chain256, Imm, 8);
    }
  }

  // 2. Execution verification for RDRAND software fallback (preserves callee-saved GPRs & XMM, sets CF=1, clears OF/SF/ZF/AF/PF).
  {
    TestEnv Env({
      .CaptureDisasm = false,
      .ForExecution = true,
      .ConfigureConfig = []() { FEXCore::Config::Set(FEXCore::Config::CONFIG_SOFTWARERNG, "1"); },
      .ConfigureFeatures =
        [](FEXCore::HostFeatures& HF) {
          HF.SupportsRAND = false;
          HF.SupportsFlagM = true;
        },
    });
    Env.Impl()->HostRNGAvailable = true;

    // rdrand rax; pushfq; pop r11; ret
    Env.LoadCode({0x48, 0x0F, 0xC7, 0xF0, 0x9C, 0x41, 0x5B, 0xC3});
    auto* Frame = Env.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0xCAFE'BABE'DEAD'BEEFULL;
    Frame->State.gregs[FEXCore::X86State::REG_R14] = 0x1122'3344'5566'7788ULL;
    Frame->State.gregs[FEXCore::X86State::REG_R15] = 0x99AA'BBCC'DDEE'FF00ULL;
    Frame->State.xmm.sse.data[0][0] = 0x1234'5678'9ABC'DEF0ULL;
    Frame->State.xmm.sse.data[0][1] = 0x0FED'CBA9'8765'4321ULL;
    Env.RunGuest();

    CHECK((Frame->State.gregs[FEXCore::X86State::REG_R11] & RFLAGS_ARITH_MASK) == RFLAGS_CF);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_RBX] == 0xCAFE'BABE'DEAD'BEEFULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R14] == 0x1122'3344'5566'7788ULL);
    CHECK(Frame->State.gregs[FEXCore::X86State::REG_R15] == 0x99AA'BBCC'DDEE'FF00ULL);
    CHECK(Frame->State.xmm.sse.data[0][0] == 0x1234'5678'9ABC'DEF0ULL);
    CHECK(Frame->State.xmm.sse.data[0][1] == 0x0FED'CBA9'8765'4321ULL);
  }
}
#endif

// ============================================================================
// 6. Round-2 AtomicOps (CAS/CASPair dead-Expected & aliasing, FetchSub/And const)
// ============================================================================

TEST_CASE("AtomicOps R2 - LSE CAS/CASPair dead-Expected/aliasing, AtomicFetchSub/And const folding, and AtomicFetchNeg dead-Dst", "[BranchA"
                                                                                                                                  "tomicMis"
                                                                                                                                  "cArm64Op"
                                                                                                                                  "t]["
                                                                                                                                  "AtomicOp"
                                                                                                                                  "s]") {
  RequireDisassembly();

  TestEnv Env({
    .CaptureDisasm = true,
    .ConfigureFeatures =
      [](FEXCore::HostFeatures& HF) {
        HF.SupportsAtomics = true;
        HF.SupportsFlagM = true;
      },
  });

  using namespace FEXCore::IR;
  const PhysicalRegister DynX20 {RegClass::GPR, 0};                               // x20
  const PhysicalRegister DynX21 {RegClass::GPR, 1};                               // x21
  const PhysicalRegister DynX22 {RegClass::GPR, 2};                               // x22
  const PhysicalRegister DynX23 {RegClass::GPR, 3};                               // x23
  const PhysicalRegister FixRAX {RegClass::GPRFixed, FEXCore::X86State::REG_RAX}; // x4
  const PhysicalRegister FixRDX {RegClass::GPRFixed, FEXCore::X86State::REG_RDX}; // x5
  const PhysicalRegister FixRBX {RegClass::GPRFixed, FEXCore::X86State::REG_RBX}; // x6
  const PhysicalRegister FixRCX {RegClass::GPRFixed, FEXCore::X86State::REG_RCX}; // x7
  const PhysicalRegister FixRDI {RegClass::GPRFixed, FEXCore::X86State::REG_RDI}; // x11

  SECTION("LSE CAS executes in place in dead Expected when Dst aliases Addr or is dead, and preserves live Expected") {
    // 1. Dst == Addr (x11), Expected dead dynamic GPR (x20) -> casal x20, x7, [x11]; mov x11, x20 (2 insns, 0 TMP2 moves!)
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto Cas = IREmit._CAS(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRCX.Raw),
                             OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      Cas.Node->Reg = FixRDI.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "casal x20, x7, [x11]") == 1);
      CHECK(CountContaining(Lines, "mov x11, x20") == 1);
      CHECK(CountContaining(Lines, "mov x1,") == 0);
    }

    // 2. Both Expected (x20) and Dst (x21) dead dynamic GPRs -> single casal x20, x7, [x11] (1 insn!)
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto Cas = IREmit._CAS(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRCX.Raw),
                             OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      Cas.Node->Reg = DynX21.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "casal x20, x7, [x11]") == 1);
      CHECK(CountContaining(Lines, "mov x21,") == 0);
      CHECK(CountContaining(Lines, "mov x1,") == 0);
    }

    // 3. Negative: Expected (x20) LIVE after CAS and Dst == Addr (x11) -> MUST bounce through TMP2 (x1) without clobbering x20!
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto Cas = IREmit._CAS(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRCX.Raw),
                             OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      Cas.Node->Reg = FixRDI.Raw;
      auto Use = IREmit._Add(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      Use.Node->Reg = FixRAX.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "mov x1, x20") == 1);
      CHECK(CountContaining(Lines, "casal x1, x7, [x11]") == 1);
      CHECK(CountContaining(Lines, "mov x11, x1") == 1);
    }
  }

  SECTION("LSE CASPair avoids clobbering aliased Addr/Desired and runs in place in dead Expected pair when Dst is non-pair") {
    // 1. Aliasing safety: Dst=x20:x21 (even-odd pair), MemSrc=x20 (aliases Dst0!), Expected=x4:x5 -> MUST NOT clobber x20 before caspal!
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      IREmit._CASPair(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(FixRAX.Raw), OrderedNodeWrapper::FromImmediate(FixRDX.Raw),
                      OrderedNodeWrapper::FromImmediate(FixRBX.Raw), OrderedNodeWrapper::FromImmediate(FixRCX.Raw),
                      OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(DynX20.Raw),
                      OrderedNodeWrapper::FromImmediate(DynX21.Raw));
      auto Use = IREmit._Add(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(DynX21.Raw));
      Use.Node->Reg = FixRAX.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      const auto CaspalIdx = FindFirstContaining(Lines, "caspal x2, x3, x6, x7, [x20]");
      REQUIRE(CaspalIdx.has_value());
      for (size_t i = 0; i < *CaspalIdx; ++i) {
        CHECK(Lines[i].find("mov x20,") == std::string::npos);
      }
      CHECK(CountContaining(Lines, "mov x20, x2") == 1);
      CHECK(CountContaining(Lines, "mov x21, x3") == 1);
    }

    // 2. Non-pair Dst (x4:x6), dead even-odd Expected (x20:x21), pair Desired (x22:x23) -> 0 pre-moves!
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      IREmit._CASPair(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(DynX21.Raw),
                      OrderedNodeWrapper::FromImmediate(DynX22.Raw), OrderedNodeWrapper::FromImmediate(DynX23.Raw),
                      OrderedNodeWrapper::FromImmediate(FixRDI.Raw), OrderedNodeWrapper::FromImmediate(FixRAX.Raw),
                      OrderedNodeWrapper::FromImmediate(FixRBX.Raw));
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      const auto CaspalIdx = FindFirstContaining(Lines, "caspal x20, x21, x22, x23, [x11]");
      REQUIRE(CaspalIdx.has_value());
      CHECK(*CaspalIdx == 0); // zero pre-moves!
      CHECK(CountContaining(Lines, "mov x4, x20") == 1);
      CHECK(CountContaining(Lines, "mov x6, x21") == 1);
    }
  }

  SECTION("LSE AtomicFetchSub(0), AtomicFetchAnd(~0) drop neg/mvn while preserving Acquire-Release non-XZR Dst, and AtomicFetchNeg skips "
          "dead mov") {
    // 1. AtomicFetchSub(0) -> single ldaddal wzr, w21, [x11] (no neg)
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto C0 = IREmit._Constant(0);
      C0.Node->Reg = DynX20.Raw;
      auto Sub =
        IREmit._AtomicFetchSub(OpSize::i32Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      Sub.Node->Reg = DynX21.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "neg ") == 0);
      CHECK(CountContaining(Lines, "ldaddal wzr, w21, [x11]") == 1);
    }

    // 2. AtomicFetchAnd(0) keeps ldclral (no swpal) to preserve main's zero-and LSE lowering invariant
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto C0 = IREmit._Constant(0);
      C0.Node->Reg = DynX20.Raw;
      auto And =
        IREmit._AtomicFetchAnd(OpSize::i32Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      And.Node->Reg = DynX21.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "swpal") == 0);
      CHECK(CountContaining(Lines, "ldclral w1, w21, [x11]") == 1);
    }

    // 3. AtomicFetchAnd(0xFFFF for i16) -> single ldclralh wzr, w21, [x11] (no mvn)
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto CAll = IREmit._Constant(0xFFFFULL);
      CAll.Node->Reg = DynX20.Raw;
      auto And =
        IREmit._AtomicFetchAnd(OpSize::i16Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw), OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
      And.Node->Reg = DynX21.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "mvn ") == 0);
      CHECK(CountContaining(Lines, "ldclralh wzr, w21, [x11]") == 1);
    }

    // 4. AtomicFetchNeg with Dst == Addr (dead dynamic GPR x20) drops trailing mov x20, x1
    {
      FEXCore::Utils::PooledAllocatorMalloc Allocator;
      IREmitter IREmit(Allocator, false);
      IREmit.ReownOrClaimBuffer();
      auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
      auto Block = IREmit.CreateCodeNode();
      IREmit.SetCurrentCodeBlock(Block);
      Header.first->Blocks = IREmit.WrapNode(Block);

      auto Neg = IREmit._AtomicFetchNeg(OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw));
      Neg.Node->Reg = DynX20.Raw;
      IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                           IREmit.Invalid());
      Header.first->PostRA = true;

      const auto Lines = Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      CHECK(CountContaining(Lines, "casal x1, x2, [x20]") == 1);
      CHECK(CountContaining(Lines, "mov x20, x1") == 0);
    }

    // 5. Negative cases for FindPrecedingConstValue(): intervening OP_MEMCPY (OutDstAddress /
    // OutSrcAddress) or OP_PUSHTWO (in-place Addr) clobbering the constant dynamic GPR MUST
    // prevent AtomicFetchAnd/AtomicFetchSub from folding to swpal/ldclral/ldaddal wzr.
    {
      const PhysicalRegister FixRSI {RegClass::GPRFixed, FEXCore::X86State::REG_RSI};
      const PhysicalRegister FixRCX {RegClass::GPRFixed, FEXCore::X86State::REG_RCX};
      const PhysicalRegister FixRAX {RegClass::GPRFixed, FEXCore::X86State::REG_RAX};

      auto EmitClobberedAtomic = [&](int ClobberKind, bool IsSub, uint64_t ConstVal) {
        FEXCore::Utils::PooledAllocatorMalloc Allocator;
        IREmitter IREmit(Allocator, false);
        IREmit.ReownOrClaimBuffer();
        auto Header = IREmit._IRHeader(IREmit.Invalid(), 0x10000, 0, 0, 0, 0);
        auto Block = IREmit.CreateCodeNode();
        IREmit.SetCurrentCodeBlock(Block);
        Header.first->Blocks = IREmit.WrapNode(Block);

        auto C = IREmit._Constant(static_cast<int64_t>(ConstVal));
        C.Node->Reg = DynX20.Raw;
        if (ClobberKind == 0) {
          // OP_MEMCPY writes DynX20 via OutDstAddress.
          auto Dir = IREmit._InlineConstant(1);
          auto Len = IREmit._InlineConstant(8);
          IREmit._MemCpy(false, OpSize::i8Bit, OrderedNodeWrapper::FromImmediate(FixRDI.Raw), OrderedNodeWrapper::FromImmediate(FixRSI.Raw),
                         IREmit.WrapNode(Len), IREmit.WrapNode(Dir), OrderedNodeWrapper::FromImmediate(DynX20.Raw),
                         OrderedNodeWrapper::FromImmediate(DynX22.Raw));
        } else if (ClobberKind == 1) {
          // OP_MEMCPY writes DynX20 via OutSrcAddress.
          auto Dir = IREmit._InlineConstant(1);
          auto Len = IREmit._InlineConstant(8);
          IREmit._MemCpy(false, OpSize::i8Bit, OrderedNodeWrapper::FromImmediate(FixRDI.Raw), OrderedNodeWrapper::FromImmediate(FixRSI.Raw),
                         IREmit.WrapNode(Len), IREmit.WrapNode(Dir), OrderedNodeWrapper::FromImmediate(DynX22.Raw),
                         OrderedNodeWrapper::FromImmediate(DynX20.Raw));
        } else {
          // OP_PUSHTWO mutates DynX20 in-place via pre-indexed stp on Addr.
          IREmit._PushTwo(OpSize::i64Bit, OpSize::i64Bit, OrderedNodeWrapper::FromImmediate(FixRAX.Raw),
                          OrderedNodeWrapper::FromImmediate(FixRCX.Raw), OrderedNodeWrapper::FromImmediate(DynX20.Raw));
        }
        if (IsSub) {
          auto Sub = IREmit._AtomicFetchSub(OpSize::i32Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw),
                                            OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
          Sub.Node->Reg = DynX21.Raw;
        } else {
          auto And = IREmit._AtomicFetchAnd(OpSize::i32Bit, OrderedNodeWrapper::FromImmediate(DynX20.Raw),
                                            OrderedNodeWrapper::FromImmediate(FixRDI.Raw));
          And.Node->Reg = DynX21.Raw;
        }
        IREmit._ExitFunction(OpSize::i64Bit, IREmit._InlineEntrypointOffset(OpSize::i64Bit, 0), BranchHint::None, IREmit.Invalid(),
                             IREmit.Invalid());
        Header.first->PostRA = true;
        return Env.EmitDirectIRDisasm(IREmit, Env.CodeRIP());
      };

      for (int ClobberKind : {0, 1, 2}) {
        CAPTURE(ClobberKind);
        // OP_CONSTANT(0) -> clobber -> AtomicFetchSub MUST keep neg + ldaddal (no ldaddal wzr).
        const auto SubLines = EmitClobberedAtomic(ClobberKind, /*IsSub=*/true, 0ULL);
        CHECK(CountContaining(SubLines, "neg w1, w20") == 1);
        CHECK(CountContaining(SubLines, "ldaddal wzr,") == 0);

        // OP_CONSTANT(0) -> clobber -> AtomicFetchAnd MUST keep mvn + ldclral (no swpal wzr).
        const auto And0Lines = EmitClobberedAtomic(ClobberKind, /*IsSub=*/false, 0ULL);
        CHECK(CountContaining(And0Lines, "mvn w1, w20") == 1);
        CHECK(CountContaining(And0Lines, "swpal wzr,") == 0);

        // OP_CONSTANT(~0) -> clobber -> AtomicFetchAnd MUST keep mvn + ldclral (no ldclral wzr).
        const auto AndAllLines = EmitClobberedAtomic(ClobberKind, /*IsSub=*/false, ~0ULL);
        CHECK(CountContaining(AndAllLines, "mvn w1, w20") == 1);
        CHECK(CountContaining(AndAllLines, "ldclral wzr,") == 0);
      }
    }
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("AtomicOps R2 - Simulated execution of LSE CAS/CASPair and constant AtomicFetchSub/And/Neg", "[BranchAtomicMiscArm64Opt]["
                                                                                                       "AtomicOps]") {
  if (!HostCanExecuteAtomics()) {
    SKIP("Host lacks LSE atomics");
  }

  TestEnv Env({
    .CaptureDisasm = false,
    .ForExecution = true,
    .ConfigureFeatures = [](FEXCore::HostFeatures& HF) { HF.SupportsAtomics = true; },
  });

  // 1. lock cmpxchg16b [rdi] (hit and miss)
  {
    // F0 48 0F C7 0F = lock cmpxchg16b [rdi]; 0F 94 C1 = sete cl; C3 = ret
    const fextl::vector<uint8_t> Code {0xF0, 0x48, 0x0F, 0xC7, 0x0F, 0x0F, 0x94, 0xC1, 0xC3};
    auto* Slot = reinterpret_cast<uint64_t*>(Env.BufA());
    Slot[0] = 0x1111'2222'3333'4444ULL;
    Slot[1] = 0x5555'6666'7777'8888ULL;

    Env.LoadCode(Code);
    // Hit case: RDX:RAX matches Slot[1]:Slot[0], replaced by RCX:RBX.
    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Slot);
    State.gregs[FEXCore::X86State::REG_RAX] = Slot[0];
    State.gregs[FEXCore::X86State::REG_RDX] = Slot[1];
    State.gregs[FEXCore::X86State::REG_RBX] = 0xAAAA'BBBB'CCCC'DDDDULL;
    State.gregs[FEXCore::X86State::REG_RCX] = 0x9999'8888'7777'6666ULL;
    Env.RunGuest();
    CHECK(Slot[0] == 0xAAAA'BBBB'CCCC'DDDDULL);
    CHECK(Slot[1] == 0x9999'8888'7777'6666ULL);
    CHECK((State.gregs[FEXCore::X86State::REG_RCX] & 0xFFU) == 1U);

    // Miss case: RDX:RAX differs, returns current Slot[1]:Slot[0] and clears ZF.
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Slot);
    State.gregs[FEXCore::X86State::REG_RAX] = 0x1234ULL;
    State.gregs[FEXCore::X86State::REG_RDX] = 0x5678ULL;
    State.gregs[FEXCore::X86State::REG_RBX] = 0xDEAD'BEEFULL;
    State.gregs[FEXCore::X86State::REG_RCX] = 0xCAFE'BABEULL;
    Env.RunGuest();
    CHECK(Slot[0] == 0xAAAA'BBBB'CCCC'DDDDULL);
    CHECK(Slot[1] == 0x9999'8888'7777'6666ULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RAX] == 0xAAAA'BBBB'CCCC'DDDDULL);
    CHECK(State.gregs[FEXCore::X86State::REG_RDX] == 0x9999'8888'7777'6666ULL);
    CHECK((State.gregs[FEXCore::X86State::REG_RCX] & 0xFFU) == 0U);
  }

  // 2. lock sub [rdi], rcx(0); lock and [rsi], rcx(0); lock and [rdx], rcx(-1); lock neg [r8]
  {
    const fextl::vector<uint8_t> Code {
      0x31, 0xC9,                               // xor ecx, ecx
      0xF0, 0x48, 0x29, 0x0F,                   // lock sub [rdi], rcx
      0x0F, 0x94, 0xC0,                         // sete al  (ZF from sub 0)
      0xF0, 0x48, 0x21, 0x0E,                   // lock and [rsi], rcx (clears [rsi] to 0)
      0x0F, 0x94, 0xC3,                         // sete bl  (ZF=1)
      0x48, 0xC7, 0xC1, 0xFF, 0xFF, 0xFF, 0xFF, // mov rcx, -1
      0xF0, 0x48, 0x21, 0x0A,                   // lock and [rdx], rcx (preserves [rdx])
      0x0F, 0x94, 0xC1,                         // sete cl  (ZF=0 for nonzero [rdx])
      0xF0, 0x49, 0xF7, 0x18,                   // lock neg qword ptr [r8]
      0x31, 0xD2,                               // xor edx, edx (kills flags from lock neg)
      0xC3,                                     // ret
    };
    auto* Slots = reinterpret_cast<uint64_t*>(Env.BufA());
    Slots[0] = 0x1234'5678'9ABC'DEF0ULL;
    Slots[1] = 0xDEAD'BEEF'CAFE'BABEULL;
    Slots[2] = 0x0102'0304'0506'0708ULL;
    Slots[3] = 42ULL;

    Env.LoadCode(Code);
    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(&Slots[0]);
    State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(&Slots[1]);
    State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(&Slots[2]);
    State.gregs[FEXCore::X86State::REG_R8] = reinterpret_cast<uint64_t>(&Slots[3]);
    Env.RunGuest();

    CHECK(Slots[0] == 0x1234'5678'9ABC'DEF0ULL);
    CHECK((State.gregs[FEXCore::X86State::REG_RAX] & 0xFFU) == 0U);
    CHECK(Slots[1] == 0ULL);
    CHECK((State.gregs[FEXCore::X86State::REG_RBX] & 0xFFU) == 1U);
    CHECK(Slots[2] == 0x0102'0304'0506'0708ULL);
    CHECK((State.gregs[FEXCore::X86State::REG_RCX] & 0xFFU) == 0U);
    CHECK(Slots[3] == static_cast<uint64_t>(-42LL));
  }
}
#endif
#endif
