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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <sys/mman.h>

namespace {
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

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
    if (ExecSize != 0 && Address >= ExecBase && Address < ExecBase + ExecSize) {
      return {ExecBase, ExecSize, false, false};
    }
    return {0, UINT64_MAX, false, false};
  }

  bool IsGuestRangeReadOnly(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t Size, uint64_t, bool* SameImageSection) override {
    if (Size == 0 || Address + Size < Address || ExecSize == 0) {
      return false;
    }
    if (Address >= ExecBase && Address + Size <= ExecBase + ExecSize) {
      if (SameImageSection) {
        *SameImageSection = true;
      }
      return true;
    }
    return false;
  }
};

struct BranchMoveTestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  TestSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Mem {};
  void* OwnedCallRetStack {};
  std::optional<DisasmCapture> Capture;

  static constexpr size_t PageSize = 4096;
  static constexpr size_t TotalMemSize = PageSize * 2;

  uint64_t StopRIP() const {
    return CodeRIP() + PageSize - 16;
  }

  explicit BranchMoveTestEnv(bool EnableDisasm = false, bool IsInstCountCIMode = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    if (EnableDisasm) {
      Capture.emplace();
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISASSEMBLE,
                           fextl::fmt::format("{}", static_cast<uint64_t>(FEXCore::Config::Disassemble::BLOCKS)));
    }
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableDisasm ? "1" : "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.SupportsFlagM = true;
    HostFeatures.SupportsFlagM2 = true;
    HostFeatures.SupportsCSSC = false;
    HostFeatures.IsInstCountCI = IsInstCountCIMode;

    Mem = static_cast<uint8_t*>(FEXCore::Allocator::mmap(nullptr, TotalMemSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, PageSize);
    std::memset(Mem + PageSize, 0, PageSize);

    SyscallHandler.ExecBase = reinterpret_cast<uint64_t>(Mem);
    SyscallHandler.ExecSize = PageSize;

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

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~BranchMoveTestEnv() {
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

  uint8_t* DataPage() const {
    return Mem + PageSize;
  }

  uint8_t* StackTop() const {
    return Mem + PageSize + 2048;
  }

  void InvalidateCodePage() {
    auto Lock = FEXCore::GuardSignalDeferringSection(CTX->GetCodeInvalidationMutex(), Thread);
    CTX->InvalidateCodeBuffersCodeRange(CodeRIP(), PageSize);
    CTX->InvalidateThreadCachedCodeRange(Thread, CodeRIP(), PageSize);
  }

  void LoadCode(std::span<const uint8_t> Bytes) {
    REQUIRE(Bytes.size() <= PageSize - 32);
    InvalidateCodePage();
    std::memset(Mem, 0xCC, PageSize);
    std::memcpy(Mem, Bytes.data(), Bytes.size());
    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP(), {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  fextl::vector<fextl::string> CompileHotDisasm(std::span<const uint8_t> BytesWithRet, uint64_t InstCount) {
    REQUIRE(Capture.has_value());
    REQUIRE(!BytesWithRet.empty());
    REQUIRE(BytesWithRet.back() == 0xC3);
    LoadCode(BytesWithRet.first(BytesWithRet.size() - 1));
    Capture->Compile(*CTX, Thread, CodeRIP(), InstCount);
    const auto EndIdx = FindFirstContaining(Capture->Lines, "udf #0x420f");
    REQUIRE(EndIdx.has_value());
    return fextl::vector<fextl::string>(Capture->Lines.begin(), Capture->Lines.begin() + *EndIdx);
  }

  fextl::vector<fextl::string> CompileMultiblockDisasm(std::span<const uint8_t> Bytes) {
    REQUIRE(Capture.has_value());
    LoadCode(Bytes);
    Capture->Compile(*CTX, Thread, CodeRIP(), 0);
    return Capture->Lines;
  }

  void ResetState() {
    auto& State = Thread->CurrentFrame->State;
    std::memset(State.gregs, 0, sizeof(State.gregs));
    State.flags[FEXCore::X86State::RFLAG_CF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_PF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_AF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_ZF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_SF_RAW_LOC] = 0;
    State.flags[FEXCore::X86State::RFLAG_OF_RAW_LOC] = 0;
  }

  void RunGuest(std::span<const uint8_t> Bytes) {
    LoadCode(Bytes);
    auto* Frame = Thread->CurrentFrame;
    auto* SP = reinterpret_cast<uint64_t*>(StackTop());
    *SP = StopRIP();
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(SP);
    Frame->State.rip = CodeRIP();
    CTX->ExecuteThread(Thread);
  }
};

// x86-64 test snippets (assembled with nasm):
// Upper32Zero tracking
constexpr std::array<uint8_t, 5> kUpper32MoveChain = {0x89, 0xc8, 0x89, 0xc2, 0xc3};
constexpr std::array<uint8_t, 5> kUpper32AfterALU = {0x01, 0xc8, 0x89, 0xc2, 0xc3};
constexpr std::array<uint8_t, 5> kUpper32SelfMoveElision = {0x01, 0xc8, 0x89, 0xc0, 0xc3};
constexpr std::array<uint8_t, 7> kUpper32PartialWritePreserves = {0x89, 0xc8, 0x88, 0xd0, 0x89, 0xc6, 0xc3};
constexpr std::array<uint8_t, 6> kUpper32NegativeDirtyGuard = {0x48, 0x89, 0xc8, 0x89, 0xc2, 0xc3};
constexpr std::array<uint8_t, 7> kUpper32XchgOrderingGuard = {0xbb, 0x44, 0x33, 0x22, 0x11, 0x93, 0xc3};
constexpr std::array<uint8_t, 5> kUpper32Movsxd32 = {0x89, 0xc8, 0x63, 0xd0, 0xc3};
constexpr std::array<uint8_t, 3> kMovsxd32Dirty = {0x63, 0xd0, 0xc3};

// CMOVcc constant folding and self-CMOV elision
constexpr std::array<uint8_t, 9> kCmovDestZero64 = {0x31, 0xc0, 0x39, 0xd1, 0x48, 0x0f, 0x46, 0xc6, 0xc3};
constexpr std::array<uint8_t, 9> kCmovSrcZero64 = {0x31, 0xf6, 0x39, 0xd1, 0x48, 0x0f, 0x44, 0xc6, 0xc3};
constexpr std::array<uint8_t, 12> kCmovDestOne64 = {0xb8, 0x01, 0x00, 0x00, 0x00, 0x39, 0xd1, 0x48, 0x0f, 0x4f, 0xc6, 0xc3};
constexpr std::array<uint8_t, 11> kCmovSrcOne32 = {0xbe, 0x01, 0x00, 0x00, 0x00, 0x39, 0xd1, 0x0f, 0x4c, 0xc6, 0xc3};
constexpr std::array<uint8_t, 14> kCmovDestAllOnes64 = {0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, 0x39, 0xd1, 0x48, 0x0f, 0x45, 0xc6, 0xc3};
constexpr std::array<uint8_t, 16> kCmovBothZeroOne64 = {0x31, 0xc0, 0xbe, 0x01, 0x00, 0x00, 0x00, 0x39,
                                                        0xd1, 0x48, 0x0f, 0x44, 0xc6, 0x31, 0xf6, 0xc3};
constexpr std::array<uint8_t, 19> kCmovBothOneZero64 = {0xb8, 0x01, 0x00, 0x00, 0x00, 0x31, 0xf6, 0x39, 0xd1, 0x48,
                                                        0x0f, 0x44, 0xc6, 0xbe, 0x02, 0x00, 0x00, 0x00, 0xc3};
constexpr std::array<uint8_t, 18> kCmovBothZeroNegOne64 = {0x31, 0xc0, 0x48, 0xc7, 0xc6, 0xff, 0xff, 0xff, 0xff,
                                                           0x39, 0xd1, 0x48, 0x0f, 0x4c, 0xc6, 0x31, 0xf6, 0xc3};
constexpr std::array<uint8_t, 21> kCmovPairOneNegOne64 = {0xb8, 0x01, 0x00, 0x00, 0x00, 0x48, 0xc7, 0xc6, 0xff, 0xff, 0xff,
                                                          0xff, 0x39, 0xd1, 0x48, 0x0f, 0x44, 0xc6, 0x31, 0xf6, 0xc3};
constexpr std::array<uint8_t, 18> kCmovSameConst32 = {0xb8, 0x01, 0x00, 0x00, 0x00, 0xbe, 0x01, 0x00, 0x00,
                                                      0x00, 0x39, 0xd1, 0x0f, 0x44, 0xc6, 0x31, 0xf6, 0xc3};
constexpr std::array<uint8_t, 19> kCmovSameConst64 = {0xb8, 0x01, 0x00, 0x00, 0x00, 0xbe, 0x01, 0x00, 0x00, 0x00,
                                                      0x39, 0xd1, 0x48, 0x0f, 0x44, 0xc6, 0x31, 0xf6, 0xc3};
constexpr std::array<uint8_t, 12> kCmov16DestZero = {0xb8, 0x00, 0x00, 0x34, 0x12, 0x39, 0xd1, 0x66, 0x0f, 0x44, 0xc6, 0xc3};
// Negative/edge guards for CMOV dead-const-store elimination:
// xor eax, eax; mov r8d, eax; cmp ecx, edx; cmovbe rax, rsi; ret (must preserve r8 = 0)
constexpr std::array<uint8_t, 12> kCmovDestZeroReadBefore = {0x31, 0xc0, 0x41, 0x89, 0xc0, 0x39, 0xd1, 0x48, 0x0f, 0x46, 0xc6, 0xc3};
// xor eax, eax; mov r8d, [rdi]; cmp ecx, edx; cmovbe rax, rsi; ret (intervening mem load blocks dead-store elim)
constexpr std::array<uint8_t, 12> kCmovDestZeroMemBetween = {0x31, 0xc0, 0x44, 0x8b, 0x07, 0x39, 0xd1, 0x48, 0x0f, 0x46, 0xc6, 0xc3};
// xor eax, eax; cmove rax, rsi; ret (live ZF=1 from xor eax, eax)
constexpr std::array<uint8_t, 7> kCmovDestZeroLiveXorFlags = {0x31, 0xc0, 0x48, 0x0f, 0x44, 0xc6, 0xc3};
// mov rax, 0x100000001; mov esi, 1; cmp ecx, edx; cmove eax, esi; ret (same low32 const, dirty upper32)
constexpr std::array<uint8_t, 21> kCmovSameConst32DirtyUpper = {0x48, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xbe,
                                                                0x01, 0x00, 0x00, 0x00, 0x39, 0xd1, 0x0f, 0x44, 0xc6, 0xc3};
constexpr std::array<uint8_t, 7> kCmovSelf64 = {0x39, 0xd1, 0x48, 0x0f, 0x44, 0xc0, 0xc3};
constexpr std::array<uint8_t, 6> kCmovSelf32 = {0x39, 0xd1, 0x0f, 0x44, 0xc0, 0xc3};
constexpr std::array<uint8_t, 8> kCmovSelf32After32 = {0x01, 0xc8, 0x39, 0xd1, 0x0f, 0x44, 0xc0, 0xc3};
constexpr std::array<uint8_t, 7> kCmovSelf16 = {0x39, 0xd1, 0x66, 0x0f, 0x44, 0xc0, 0xc3};

// jecxz and 32-bit loop
constexpr std::array<uint8_t, 15> kJecxz32 = {0x67, 0xe3, 0x06, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3};
constexpr std::array<uint8_t, 9> kLoop32 = {0x31, 0xc0, 0x83, 0xc0, 0x01, 0x67, 0xe2, 0xfa, 0xc3};

// SIB intra-block constant folding
constexpr std::array<uint8_t, 9> kSibZeroIndex = {0x45, 0x31, 0xc0, 0x42, 0x8b, 0x44, 0xc3, 0x10, 0xc3};
constexpr std::array<uint8_t, 10> kSibSmallConstIndex = {0xb8, 0x04, 0x00, 0x00, 0x00, 0x8b, 0x54, 0xc3, 0x10, 0xc3};
constexpr std::array<uint8_t, 9> kSibZeroBaseScale1 = {0x45, 0x31, 0xc0, 0x41, 0x8b, 0x44, 0x18, 0x10, 0xc3};

// 17..24-bit LEA displacement split
constexpr std::array<uint8_t, 8> kLeaPos24 = {0x48, 0x8d, 0x83, 0x45, 0x23, 0x01, 0x00, 0xc3};
constexpr std::array<uint8_t, 8> kLeaNeg24 = {0x48, 0x8d, 0x83, 0xbb, 0xdc, 0xfe, 0xff, 0xc3};
constexpr std::array<uint8_t, 7> kLea32Pos24 = {0x8d, 0x83, 0x45, 0x23, 0x01, 0x00, 0xc3};
constexpr std::array<uint8_t, 8> kLeaNegMovnEdge1 = {0x48, 0x8d, 0x83, 0xff, 0xff, 0xfe, 0xff, 0xc3};
constexpr std::array<uint8_t, 8> kLeaNegMovnEdge2 = {0x48, 0x8d, 0x83, 0xfe, 0xff, 0xfe, 0xff, 0xc3};

// 3-case read-only switch jump table (value + flag preservation)
constexpr std::array<uint8_t, 60> kSwitch3Case = {
  0x83, 0xf8, 0x02, 0x77, 0x22, 0x48, 0x8d, 0x15, 0x24, 0x00, 0x00, 0x00, 0x48, 0x63, 0x0c, 0x82, 0x48, 0x01, 0xd1, 0xff,
  0xe1, 0xb8, 0x64, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0xc8, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x2c, 0x01, 0x00, 0x00, 0xc3, 0xb8,
  0xe7, 0x03, 0x00, 0x00, 0xc3, 0x90, 0x90, 0x90, 0xe5, 0xff, 0xff, 0xff, 0xeb, 0xff, 0xff, 0xff, 0xf1, 0xff, 0xff, 0xff,
};
constexpr std::array<uint8_t, 64> kSwitch3CaseFlags = {
  0x83, 0xf8, 0x02, 0x77, 0x28, 0x48, 0x8d, 0x15, 0x28, 0x00, 0x00, 0x00, 0x48, 0x63, 0x0c, 0x82, 0x48, 0x01, 0xd1, 0x45, 0x39, 0xc8,
  0xff, 0xe1, 0x0f, 0x9c, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3, 0x0f, 0x94, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3, 0x0f, 0x9f, 0xc0, 0x0f, 0xb6, 0xc0,
  0xc3, 0xb8, 0xe7, 0x03, 0x00, 0x00, 0xc3, 0x90, 0xe4, 0xff, 0xff, 0xff, 0xeb, 0xff, 0xff, 0xff, 0xf2, 0xff, 0xff, 0xff,
};
} // namespace

TEST_CASE("Upper32Zero 32-bit move elision, partial writes, and dirty-upper guards execute accurately", "[HotBlockBranchMove]") {
  BranchMoveTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;

  // Move chain after 32-bit write
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xAAAA'BBBB'0000'0000ULL;
  Regs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'1234'5678ULL;
  Regs[FEXCore::X86State::REG_RDX] = 0xCCCC'DDDD'9999'9999ULL;
  Env.RunGuest(kUpper32MoveChain);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 0x1234'5678ULL);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == 0x1234'5678ULL);

  // Move after 32-bit ALU with wraparound
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xDEAD'0000'FFFF'FFFFULL;
  Regs[FEXCore::X86State::REG_RCX] = 0xBEEF'0000'0000'0002ULL;
  Regs[FEXCore::X86State::REG_RDX] = 0xFFFF'FFFF'FFFF'FFFFULL;
  Env.RunGuest(kUpper32AfterALU);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 1ULL);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == 1ULL);

  // Self-move after 32-bit ALU
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xDEAD'0000'8000'0005ULL;
  Regs[FEXCore::X86State::REG_RCX] = 0xBEEF'0000'0000'0003ULL;
  Env.RunGuest(kUpper32SelfMoveElision);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 0x8000'0008ULL);

  // Partial 8-bit write preserves Upper32Zero
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xFFFF'FFFF'FFFF'FFFFULL;
  Regs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'1234'5600ULL;
  Regs[FEXCore::X86State::REG_RDX] = 0xCAFE'BABE'7777'77ABULL;
  Regs[FEXCore::X86State::REG_RSI] = 0xFFFF'FFFF'0000'0000ULL;
  Env.RunGuest(kUpper32PartialWritePreserves);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 0x1234'56ABULL);
  CHECK(Regs[FEXCore::X86State::REG_RSI] == 0x1234'56ABULL);

  // Negative guard: 64-bit write clears Upper32Zero so subsequent 32-bit move MUST zero-extend
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'1234'5678ULL;
  Regs[FEXCore::X86State::REG_RDX] = 0xFFFF'FFFF'FFFF'FFFFULL;
  Env.RunGuest(kUpper32NegativeDirtyGuard);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 0xDEAD'BEEF'1234'5678ULL);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == 0x0000'0000'1234'5678ULL);

  // Upper32ZeroSince ordering guard: xchg eax, ebx where RAX starts dirty and RBX is clean
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xCAFE'BABE'5566'7788ULL;
  Env.RunGuest(kUpper32XchgOrderingGuard);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 0x0000'0000'1122'3344ULL);
  CHECK(Regs[FEXCore::X86State::REG_RBX] == 0x0000'0000'5566'7788ULL);

  // 32-bit movsxd without REX.W (both clean and dirty upper 32)
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'8000'0001ULL;
  Regs[FEXCore::X86State::REG_RDX] = 0xFFFF'FFFF'FFFF'FFFFULL;
  Env.RunGuest(kUpper32Movsxd32);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == 0x0000'0000'8000'0001ULL);

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'8000'0001ULL;
  Regs[FEXCore::X86State::REG_RDX] = 0xFFFF'FFFF'FFFF'FFFFULL;
  Env.RunGuest(kMovsxd32Dirty);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == 0x0000'0000'8000'0001ULL);
}

TEST_CASE("CMOVcc constant folding and self-CMOV elision execute accurately", "[HotBlockBranchMove]") {
  BranchMoveTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;
  constexpr uint64_t ValA = 0x1122'3344'5566'7788ULL;
  constexpr uint64_t ValB = 0x99AA'BBCC'DDEE'FF01ULL;

  // Dest = 0, cmovbe rax, rsi
  for (const auto [C, D, ExpectTaken] : std::array<std::tuple<uint32_t, uint32_t, bool>, 3> {{
         {3, 5, true},
         {5, 5, true},
         {6, 5, false},
       }}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = C;
    Regs[FEXCore::X86State::REG_RDX] = D;
    Regs[FEXCore::X86State::REG_RSI] = ValB;
    Env.RunGuest(kCmovDestZero64);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? ValB : 0ULL));
  }

  // Src = 0, cmove rax, rsi
  for (const auto [C, D, ExpectTaken] : std::array<std::tuple<uint32_t, uint32_t, bool>, 2> {{{7, 7, true}, {7, 8, false}}}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = ValA;
    Regs[FEXCore::X86State::REG_RCX] = C;
    Regs[FEXCore::X86State::REG_RDX] = D;
    Env.RunGuest(kCmovSrcZero64);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? 0ULL : ValA));
  }

  // Dest = 1, cmovg rax, rsi
  for (const auto [C, D, ExpectTaken] : std::array<std::tuple<int32_t, int32_t, bool>, 3> {{{5, 3, true}, {5, 5, false}, {-2, 1, false}}}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = static_cast<uint32_t>(C);
    Regs[FEXCore::X86State::REG_RDX] = static_cast<uint32_t>(D);
    Regs[FEXCore::X86State::REG_RSI] = ValB;
    Env.RunGuest(kCmovDestOne64);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? ValB : 1ULL));
  }

  // Src = 1, 32-bit cmovl eax, esi (must zero-extend upper 32 of RAX even when false)
  for (const auto [C, D, ExpectTaken] : std::array<std::tuple<int32_t, int32_t, bool>, 2> {{{-5, 2, true}, {5, 2, false}}}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = ValA;
    Regs[FEXCore::X86State::REG_RCX] = static_cast<uint32_t>(C);
    Regs[FEXCore::X86State::REG_RDX] = static_cast<uint32_t>(D);
    Env.RunGuest(kCmovSrcOne32);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? 1ULL : static_cast<uint64_t>(static_cast<uint32_t>(ValA))));
  }

  // Dest = -1, cmovne rax, rsi
  for (const auto [C, D, ExpectTaken] : std::array<std::tuple<uint32_t, uint32_t, bool>, 2> {{{1, 2, true}, {2, 2, false}}}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = C;
    Regs[FEXCore::X86State::REG_RDX] = D;
    Regs[FEXCore::X86State::REG_RSI] = ValB;
    Env.RunGuest(kCmovDestAllOnes64);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? ValB : ~0ULL));
  }

  // Dual constant pairs: (0, 1), (1, 0), (0, -1), (1, -1), and (1, 1)
  for (const auto [C, D, Eq, Lt] : std::array<std::tuple<int32_t, int32_t, bool, bool>, 3> {{
         {4, 4, true, false},
         {-1, 2, false, true},
         {5, 2, false, false},
       }}) {
    auto RunPair = [&](std::span<const uint8_t> Code) {
      Env.ResetState();
      Regs[FEXCore::X86State::REG_RCX] = static_cast<uint32_t>(C);
      Regs[FEXCore::X86State::REG_RDX] = static_cast<uint32_t>(D);
      Env.RunGuest(Code);
      return Regs[FEXCore::X86State::REG_RAX];
    };
    CHECK(RunPair(kCmovBothZeroOne64) == (Eq ? 1ULL : 0ULL));
    CHECK(RunPair(kCmovBothOneZero64) == (Eq ? 0ULL : 1ULL));
    CHECK(RunPair(kCmovBothZeroNegOne64) == (Lt ? ~0ULL : 0ULL));
    CHECK(RunPair(kCmovPairOneNegOne64) == (Eq ? ~0ULL : 1ULL));
    CHECK(RunPair(kCmovSameConst32) == 1ULL);
    CHECK(RunPair(kCmovSameConst64) == 1ULL);
  }

  // 16-bit CMOV with Dest low16 == 0 preserves upper bits [63:16]
  for (const auto [C, D, ExpectTaken] : std::array<std::tuple<uint32_t, uint32_t, bool>, 2> {{{3, 3, true}, {3, 4, false}}}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RCX] = C;
    Regs[FEXCore::X86State::REG_RDX] = D;
    Regs[FEXCore::X86State::REG_RSI] = 0xDEAD'BEEF'0000'ABCDULL;
    Env.RunGuest(kCmov16DestZero);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == (ExpectTaken ? 0x1234'ABCDULL : 0x1234'0000ULL));
  }

  // CMOV dead-const-store safety guards:
  // 1. Intervening read of RAX must still observe 0
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = ValA;
  Regs[FEXCore::X86State::REG_R8] = ValA;
  Regs[FEXCore::X86State::REG_RCX] = 3;
  Regs[FEXCore::X86State::REG_RDX] = 5;
  Regs[FEXCore::X86State::REG_RSI] = ValB;
  Env.RunGuest(kCmovDestZeroReadBefore);
  CHECK(Regs[FEXCore::X86State::REG_R8] == 0ULL);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == ValB);

  // 2. Intervening memory load still executes properly and preserves RAX result
  {
    constexpr uint32_t MemVal = 0x55AA'1234U;
    std::memcpy(Env.DataPage() + 0x40, &MemVal, sizeof(MemVal));
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(Env.DataPage() + 0x40);
    Regs[FEXCore::X86State::REG_RCX] = 6;
    Regs[FEXCore::X86State::REG_RDX] = 5;
    Regs[FEXCore::X86State::REG_RSI] = ValB;
    Env.RunGuest(kCmovDestZeroMemBetween);
    CHECK(Regs[FEXCore::X86State::REG_R8] == MemVal);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 0ULL);
  }

  // 3. Live ZF=1 from xor eax, eax directly into cmove rax, rsi
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = ValA;
  Regs[FEXCore::X86State::REG_RSI] = ValB;
  Env.RunGuest(kCmovDestZeroLiveXorFlags);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == ValB);

  // 4. Same-constant 32-bit CMOV with dirty upper 32 bits must still zero-extend
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RCX] = 1;
  Regs[FEXCore::X86State::REG_RDX] = 2;
  Env.RunGuest(kCmovSameConst32DirtyUpper);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 1ULL);

  // Self-CMOV: 64-bit no-op, 32-bit zero-extend even when false, 16-bit no-op
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = ValA;
  Regs[FEXCore::X86State::REG_RCX] = 1;
  Regs[FEXCore::X86State::REG_RDX] = 2;
  Env.RunGuest(kCmovSelf64);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == ValA);

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = ValA;
  Regs[FEXCore::X86State::REG_RCX] = 1;
  Regs[FEXCore::X86State::REG_RDX] = 2;
  Env.RunGuest(kCmovSelf32);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<uint32_t>(ValA)));

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = 0xDEAD'0000'0000'0010ULL;
  Regs[FEXCore::X86State::REG_RCX] = 5;
  Regs[FEXCore::X86State::REG_RDX] = 9;
  Env.RunGuest(kCmovSelf32After32);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 0x15ULL);

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RAX] = ValA;
  Regs[FEXCore::X86State::REG_RCX] = 1;
  Regs[FEXCore::X86State::REG_RDX] = 2;
  Env.RunGuest(kCmovSelf16);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == ValA);
}

TEST_CASE("jecxz, 32-bit loop, SIB constant folding, 24-bit LEA split, and 3-case SwitchJump execute accurately",
          "[HotBlockBranchMove]") {
  BranchMoveTestEnv Env;
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;

  // jecxz: high-32 dirty with low-32 zero MUST branch; low-32 non-zero MUST fall through
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'0000'0000ULL;
  Env.RunGuest(kJecxz32);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 2ULL);

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RCX] = 0x0000'0000'0000'0001ULL;
  Env.RunGuest(kJecxz32);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 1ULL);

  // addr32 loop with dirty upper 32 of RCX
  Env.ResetState();
  Regs[FEXCore::X86State::REG_RCX] = 0xDEAD'BEEF'0000'0005ULL;
  Env.RunGuest(kLoop32);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == 5ULL);
  CHECK(Regs[FEXCore::X86State::REG_RCX] == 0ULL);

  // SIB constant-zero index, small-constant index, and constant-zero base with scale=1
  constexpr uint32_t Val10 = 0x1357'9BDFU;
  constexpr uint32_t Val30 = 0x2468'ACE0U;
  std::memcpy(Env.DataPage() + 0x10, &Val10, sizeof(Val10));
  std::memcpy(Env.DataPage() + 0x30, &Val30, sizeof(Val30));

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Env.DataPage());
  Env.RunGuest(kSibZeroIndex);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == Val10);

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Env.DataPage());
  Env.RunGuest(kSibSmallConstIndex);
  CHECK(Regs[FEXCore::X86State::REG_RDX] == Val30);

  Env.ResetState();
  Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Env.DataPage());
  Env.RunGuest(kSibZeroBaseScale1);
  CHECK(Regs[FEXCore::X86State::REG_RAX] == Val10);

  // 17..24-bit LEA displacements (positive, negative, 32-bit dest, movn edge)
  for (const uint64_t Base : {0x0000'0000'0010'0000ULL, 0xFFFF'FFFF'FFFF'0000ULL, 0x0000'0000'0000'0005ULL}) {
    auto RunLea = [&](std::span<const uint8_t> Code) {
      Env.ResetState();
      Regs[FEXCore::X86State::REG_RBX] = Base;
      Env.RunGuest(Code);
      return Regs[FEXCore::X86State::REG_RAX];
    };
    CHECK(RunLea(kLeaPos24) == Base + 0x12345ULL);
    CHECK(RunLea(kLeaNeg24) == Base - 0x12345ULL);
    CHECK(RunLea(kLea32Pos24) == static_cast<uint64_t>(static_cast<uint32_t>(Base + 0x12345ULL)));
    CHECK(RunLea(kLeaNegMovnEdge1) == Base - 0x10001ULL);
    CHECK(RunLea(kLeaNegMovnEdge2) == Base - 0x10002ULL);
  }

  // 3-case SwitchJump execution (cases 0, 1, 2, out-of-range)
  for (const auto [Idx, Expected] : std::array<std::pair<uint64_t, uint64_t>, 5> {{
         {0ULL, 100ULL},
         {1ULL, 200ULL},
         {2ULL, 300ULL},
         {3ULL, 999ULL},
         {0xFFFF'FFFFULL, 999ULL},
       }}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = Idx;
    Env.RunGuest(kSwitch3Case);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == Expected);
  }

  // 3-case SwitchJump flag preservation across direct branch chain
  for (const auto [Idx, R8, R9, Expected] : std::array<std::tuple<uint64_t, int32_t, int32_t, uint64_t>, 6> {{
         {0ULL, -5, 2, 1ULL},
         {0ULL, 5, 2, 0ULL},
         {1ULL, 7, 7, 1ULL},
         {1ULL, 7, 8, 0ULL},
         {2ULL, 9, 3, 1ULL},
         {2ULL, 3, 9, 0ULL},
       }}) {
    Env.ResetState();
    Regs[FEXCore::X86State::REG_RAX] = Idx;
    Regs[FEXCore::X86State::REG_R8] = static_cast<uint32_t>(R8);
    Regs[FEXCore::X86State::REG_R9] = static_cast<uint32_t>(R9);
    Env.RunGuest(kSwitch3CaseFlags);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == Expected);
  }
}

TEST_CASE("Disassembly verifies Upper32Zero 64-bit moves, CMOV folding, jecxz/loop, SIB consts, and 3-case SwitchJump",
          "[HotBlockBranchMove]") {
  RequireDisassembly();

  {
    BranchMoveTestEnv Env(true, true);

    // Upper32Zero turns 1-cycle `mov w5, w4` into 0-cycle `mov x5, x4`
    const auto MoveChain = Env.CompileHotDisasm(kUpper32MoveChain, 2);
    CHECK(CountContaining(MoveChain, "mov x5, x4") == 1);
    CHECK(CountContaining(MoveChain, "mov w5, w4") == 0);

    const auto AfterALU = Env.CompileHotDisasm(kUpper32AfterALU, 2);
    CHECK(CountContaining(AfterALU, "mov x5, x4") == 1);
    CHECK(CountContaining(AfterALU, "mov w5, w4") == 0);

    // Self-move after 32-bit ALU is completely elided
    const auto SelfElided = Env.CompileHotDisasm(kUpper32SelfMoveElision, 2);
    CHECK(CountContaining(SelfElided, "mov w4, w4") == 0);

    // Partial 8-bit write preserves Upper32Zero (RSI is x10)
    const auto PartialPreserved = Env.CompileHotDisasm(kUpper32PartialWritePreserves, 3);
    CHECK(CountContaining(PartialPreserved, "mov x10, x4") == 1);
    CHECK(CountContaining(PartialPreserved, "mov w10, x4") == 0);
    CHECK(CountContaining(PartialPreserved, "mov w10, w4") == 0);

    // Negative guard: 64-bit write forces 32-bit zext `mov w5, w4`
    const auto DirtyGuard = Env.CompileHotDisasm(kUpper32NegativeDirtyGuard, 2);
    CHECK(CountContaining(DirtyGuard, "mov w5, w4") == 1);

    // 32-bit movsxd after 32-bit write uses 0-cycle `mov x5, x4`
    const auto Movsxd32 = Env.CompileHotDisasm(kUpper32Movsxd32, 2);
    CHECK(CountContaining(Movsxd32, "mov x5, x4") == 1);
    CHECK(CountContaining(Movsxd32, "mov w5, w4") == 0);

    // CMOV constant folding + dead Dest constant store elimination (RSI is x10)
    const auto DestZero = Env.CompileHotDisasm(kCmovDestZero64, 3);
    CHECK(CountContaining(DestZero, "csel x4, x10, xzr, ls") == 1);
    CHECK(CountContaining(DestZero, "mov w4, #0x0") == 0);

    const auto DestZeroMem = Env.CompileHotDisasm(kCmovDestZeroMemBetween, 4);
    CHECK(CountContaining(DestZeroMem, "csel x4, x10, xzr, ls") == 1);
    CHECK(CountContaining(DestZeroMem, "mov w4, #0x0") == 1);

    const auto SrcZero = Env.CompileHotDisasm(kCmovSrcZero64, 3);
    CHECK(CountContaining(SrcZero, "csel x4, x4, xzr, ne") == 1);

    const auto DestOne = Env.CompileHotDisasm(kCmovDestOne64, 3);
    CHECK(CountContaining(DestOne, "csinc x4, x10, xzr, gt") == 1);
    CHECK(CountContaining(DestOne, "mov w4, #0x1") == 0);

    const auto SrcOne = Env.CompileHotDisasm(kCmovSrcOne32, 3);
    CHECK(CountContaining(SrcOne, "csinc w4, w4, wzr, ge") == 1);

    const auto DestAllOnes = Env.CompileHotDisasm(kCmovDestAllOnes64, 3);
    CHECK(CountContaining(DestAllOnes, "csinv x4, x10, xzr, ne") == 1);
    CHECK(CountContaining(DestAllOnes, "mov x4, #0xffffffffffffffff") == 0);

    const auto Both01 = Env.CompileHotDisasm(kCmovBothZeroOne64, 4);
    CHECK(CountContaining(Both01, "cset x4, eq") == 1);
    CHECK(CountContaining(Both01, "mov w4, #0x0") == 0);

    const auto Both10 = Env.CompileHotDisasm(kCmovBothOneZero64, 4);
    CHECK(CountContaining(Both10, "cset x4, ne") == 1);
    CHECK(CountContaining(Both10, "mov w4, #0x1") == 0);

    const auto Both0M1 = Env.CompileHotDisasm(kCmovBothZeroNegOne64, 4);
    CHECK(CountContaining(Both0M1, "csetm x4, lt") == 1);
    CHECK(CountContaining(Both0M1, "mov w4, #0x0") == 0);

    // Self-CMOV: zero csel
    CHECK(CountContaining(Env.CompileHotDisasm(kCmovSelf64, 2), "csel") == 0);
    CHECK(CountContaining(Env.CompileHotDisasm(kCmovSelf32, 2), "csel") == 0);
    CHECK(CountContaining(Env.CompileHotDisasm(kCmovSelf32After32, 3), "mov w4, w4") == 0);
    CHECK(CountContaining(Env.CompileHotDisasm(kCmovSelf16, 2), "csel") == 0);

    // SIB constant folding: single immediate ldr, zero shifted add
    const auto SibZeroIdx = Env.CompileHotDisasm(kSibZeroIndex, 2);
    CHECK(CountContaining(SibZeroIdx, "ldr w4, [x6, #16]") == 1);
    CHECK(CountContaining(SibZeroIdx, "lsl #3") == 0);

    const auto SibSmallConst = Env.CompileHotDisasm(kSibSmallConstIndex, 2);
    CHECK(CountContaining(SibSmallConst, "ldr w5, [x6, #48]") == 1);
    CHECK(CountContaining(SibSmallConst, "lsl #3") == 0);

    const auto SibZeroBase = Env.CompileHotDisasm(kSibZeroBaseScale1, 2);
    CHECK(CountContaining(SibZeroBase, "ldr w4, [x6, #16]") == 1);
    CHECK(CountContaining(SibZeroBase, "add ") == 0);

  }

  // Multiblock branch/loop/switch disassembly checks
  {
    BranchMoveTestEnv Env(true, false);

    // jecxz: single cbz w7, zero redundant mov w20, w7
    const auto JecxzLines = Env.CompileMultiblockDisasm(kJecxz32);
    CHECK(CountContaining(JecxzLines, "cbz w7,") == 1);
    CHECK(CountContaining(JecxzLines, "mov w20, w7") == 0);

    // addr32 loop: sub w7, w7, #1 + cbnz w7, zero redundant mov w20, w7
    const auto LoopLines = Env.CompileMultiblockDisasm(kLoop32);
    CHECK(CountContaining(LoopLines, "sub w7, w7, #0x1") == 1);
    CHECK(CountContaining(LoopLines, "cbnz w7,") == 1);
    CHECK(CountContaining(LoopLines, "mov w20, w7") == 0);

    // 3-case SwitchJump: direct cbz / sub #1 / cbz / sub #2 / cbz chain, zero indirect br x0
    const auto SwitchLines = Env.CompileMultiblockDisasm(kSwitch3Case);
    CHECK(CountContaining(SwitchLines, "cbz x4,") == 1);
    CHECK(CountContaining(SwitchLines, "sub x0, x4, #0x1") == 1);
    CHECK(CountContaining(SwitchLines, "sub x0, x4, #0x2") == 1);
    CHECK(CountContaining(SwitchLines, "br x0") == 0);
  }
}
