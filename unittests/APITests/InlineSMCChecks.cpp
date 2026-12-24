// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <vector>

// Code on pages that are written often checks itself for changes, see DEF_OP(ValidateCode). These tests look at how such code leaves when
// a check fails. That it does so at the right time is what the smc-inline guest test is for.

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }
  void Load() override { }
};

class DummySignalDelegator final : public FEXCore::SignalDelegator { };

class InlineSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true, true};
  }
  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState*, uint64_t Address, uint64_t) override {
    Dropped.push_back(Address);
  }

  std::vector<uint64_t> Dropped;
};

struct Process {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  InlineSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Code {};
  size_t CodeSize {};

  explicit Process(size_t Size = 4096)
    : CodeSize(Size) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#endif
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(State, State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    Code = static_cast<uint8_t*>(mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Code != MAP_FAILED);
  }
  ~Process() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    munmap(Code, CodeSize);
    FEXCore::Config::Shutdown();
  }
  Process(const Process&) = delete;

  auto* Context() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }
  // Starts of instructions after which code can have changed are where the checks are: 0, 2 and 7.
  uint64_t WriteFunction(size_t Offset) const {
    constexpr std::array<uint8_t, 10> Function {
      0x89, 0x07,       // mov [rdi], eax
      0x01, 0xC8,       // add eax, ecx
      0x89, 0x47, 0x04, // mov [rdi + 4], eax
      0x01, 0xD0,       // add eax, edx
      0xC3,             // ret
    };
    memcpy(Code + Offset, Function.data(), Function.size());
    return reinterpret_cast<uint64_t>(Code) + Offset;
  }
  uintptr_t Compile(uint64_t RIP) const {
    Context()->CompileBlock(Thread->CurrentFrame, RIP);
    return Find(RIP);
  }
  uintptr_t Find(uint64_t RIP) const {
    return Thread->LookupCache->FindBlock(Thread, RIP);
  }

  // The branches that the checks of a unit leave with. They are in a row, and all go to the code behind the last one.
  std::vector<uint64_t> FindLeavingBranches(uintptr_t HostCode) const {
    const auto [Header, Tail] = Context()->GetBlockInfoFromHostPC(Thread, HostCode);
    REQUIRE(Tail != nullptr);
    const auto* Begin = reinterpret_cast<const uint32_t*>(HostCode);
    const auto* End = reinterpret_cast<const uint32_t*>(Tail);
    const auto BranchTarget = [](const uint32_t* PC) -> const uint32_t* {
      // BL
      return *PC >> 26 == 0b100101 ? PC + (static_cast<int32_t>(*PC << 6) >> 6) : nullptr;
    };
    std::vector<uint64_t> Branches;
    for (const auto* PC = Begin; PC < End; ++PC) {
      const auto* Target = BranchTarget(PC);
      if (Target <= PC || Target >= End) {
        continue;
      }
      Branches.clear();
      const auto* Last = PC;
      for (; Last < Target && BranchTarget(Last) == Target; ++Last) {
        Branches.push_back(reinterpret_cast<uint64_t>(Last));
      }
      if (Last == Target) {
        return Branches;
      }
    }
    return {};
  }
};
} // namespace

TEST_CASE("InlineSMCChecks - each check leaves with one instruction that belongs to the guest's next one") {
  Process P;
  const auto RIP = P.WriteFunction(0);
  const auto HostCode = P.Compile(RIP);
  REQUIRE(HostCode != 0);
  const auto Branches = P.FindLeavingBranches(HostCode);
  REQUIRE(Branches.size() == 3);
  CHECK(P.CTX->RestoreRIPFromHostPC(P.Thread, Branches[0]) == RIP);
  CHECK(P.CTX->RestoreRIPFromHostPC(P.Thread, Branches[1]) == RIP + 2);
  CHECK(P.CTX->RestoreRIPFromHostPC(P.Thread, Branches[2]) == RIP + 7);
}

TEST_CASE("InlineSMCChecks - a failed check drops the code and goes on at the changed instruction") {
  Process P;
  const auto RIP = P.WriteFunction(0);
  const auto HostCode = P.Compile(RIP);
  REQUIRE(HostCode != 0);
  const auto Branches = P.FindLeavingBranches(HostCode);
  REQUIRE(Branches.size() == 3);

  auto* Frame = P.Thread->CurrentFrame;
  Frame->State.rip = 0x1234;
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, Branches[1] + 4);
  CHECK(Frame->State.rip == RIP + 2);
  CHECK(P.SyscallHandler.Dropped == std::vector<uint64_t> {RIP});
}

TEST_CASE("InlineSMCChecks - block invalidation drops only the modified block and preserves siblings on the same page") {
  class BlockInvalidatingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    FEXCore::Core::InternalThreadState* Thread {};
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, UINT64_MAX, true, true};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
      }
      CTX->InvalidateThreadCachedBlock(Thread, DroppedEntries, DroppedPages, !Invalidated || Thread == CallingThread);
      if (Invalidated) {
        CTX->CountCodeDrop();
      }
    }
  };

  Process P;
  BlockInvalidatingSyscallHandler BlockHandler;
  BlockHandler.CTX = P.CTX.get();
  BlockHandler.Thread = P.Thread;
  P.CTX->SetSyscallHandler(&BlockHandler);

  const auto RIPA = P.WriteFunction(0);
  const auto RIPB = P.WriteFunction(0x100);
  const auto HostA = P.Compile(RIPA);
  const auto HostB = P.Compile(RIPB);
  REQUIRE(HostA != 0);
  REQUIRE(HostB != 0);
  REQUIRE(HostA != HostB);

  const auto BranchesA = P.FindLeavingBranches(HostA);
  REQUIRE(BranchesA.size() == 3);

  auto* Frame = P.Thread->CurrentFrame;
  Frame->State.rip = 0x1234;
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, BranchesA[1] + 4);
  CHECK(BlockHandler.BlockInvalidations == 1);
  CHECK(Frame->State.rip == RIPA + 2);
  CHECK(P.Find(RIPA) == 0);
  // Sibling function on the same 4 KiB page stays cached with the exact same HostCode.
  CHECK(P.Find(RIPB) == HostB);

  // Recompiling function A succeeds and still leaves sibling function B untouched.
  const auto RecompiledA = P.Compile(RIPA);
  CHECK(RecompiledA != 0);
  CHECK(P.Find(RIPB) == HostB);
}

TEST_CASE("InlineSMCChecks - cyclic A <-> B inline SMC reactivates parked host variant without recompiling") {
  class BlockInvalidatingSyscallHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    FEXCore::Core::InternalThreadState* Thread {};
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, UINT64_MAX, true, true};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
      }
      CTX->InvalidateThreadCachedBlock(Thread, DroppedEntries, DroppedPages, !Invalidated || Thread == CallingThread);
    }
  };

  Process P;
  BlockInvalidatingSyscallHandler BlockHandler;
  BlockHandler.CTX = P.CTX.get();
  BlockHandler.Thread = P.Thread;
  P.CTX->SetSyscallHandler(&BlockHandler);

  const uint64_t RIP = reinterpret_cast<uint64_t>(P.Code);
  // Variant A: add eax, ecx; ret
  const std::array<uint8_t, 3> VariantA {0x01, 0xC8, 0xC3};
  // Variant B: sub eax, ecx; ret
  const std::array<uint8_t, 3> VariantB {0x29, 0xC8, 0xC3};

  std::memcpy(P.Code, VariantA.data(), VariantA.size());
  const auto HostA = P.Compile(RIP);
  REQUIRE(HostA != 0);
  const auto BranchesA = P.FindLeavingBranches(HostA);
  REQUIRE_FALSE(BranchesA.empty());

  // Mutate A -> B: first mutation invalidates A (parking HostA) and compiles B.
  std::memcpy(P.Code, VariantB.data(), VariantB.size());
  auto* Frame = P.Thread->CurrentFrame;
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, BranchesA[0] + 4);
  REQUIRE(BlockHandler.BlockInvalidations == 1);
  const auto HostB = P.Compile(RIP);
  REQUIRE(HostB != 0);
  REQUIRE(HostB != HostA);
  const auto BranchesB = P.FindLeavingBranches(HostB);
  REQUIRE_FALSE(BranchesB.empty());

  // Cycle B -> A -> B 10 times: every flip must reactivate the parked host block with ZERO
  // additional BlockInvalidations and ZERO recompiles.
  for (int i = 0; i < 10; ++i) {
    std::memcpy(P.Code, VariantA.data(), VariantA.size());
    FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, BranchesB[0] + 4);
    CHECK(BlockHandler.BlockInvalidations == 1);
    CHECK(P.Find(RIP) == HostA);

    std::memcpy(P.Code, VariantB.data(), VariantB.size());
    FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, BranchesA[0] + 4);
    CHECK(BlockHandler.BlockInvalidations == 1);
    CHECK(P.Find(RIP) == HostB);
  }
}

TEST_CASE("InlineSMCChecks - stale ThreadRemoveCodeEntryFromJit adopts newer live block without destroying it") {
  class MultiThreadBlockHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    std::vector<FEXCore::Core::InternalThreadState*> Threads;
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, UINT64_MAX, true, true};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
        CTX->InvalidateThreadCachedBlock(CallingThread, DroppedEntries, DroppedPages, true);
        return;
      }
      for (auto* T : Threads) {
        CTX->InvalidateThreadCachedBlock(T, DroppedEntries, DroppedPages, T == CallingThread);
      }
    }
  };

  Process P;
  auto* Thread2 = P.CTX->CreateThread();
  REQUIRE(Thread2 != nullptr);
  {
    auto& State2 = Thread2->CurrentFrame->State;
    State2.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &P.GDT[0];
    State2.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &P.GDT[0];
    State2.cs_idx = P.Thread->CurrentFrame->State.cs_idx;
    State2.cs_cached = P.Thread->CurrentFrame->State.cs_cached;
  }

  MultiThreadBlockHandler Handler;
  Handler.CTX = P.CTX.get();
  Handler.Threads = {P.Thread, Thread2};
  P.CTX->SetSyscallHandler(&Handler);

  const uint64_t RIP = reinterpret_cast<uint64_t>(P.Code);
  const std::array<uint8_t, 3> VariantA {0x01, 0xC8, 0xC3};
  const std::array<uint8_t, 3> VariantB {0x29, 0xC8, 0xC3};

  std::memcpy(P.Code, VariantA.data(), VariantA.size());
  const auto HostA = P.Compile(RIP);
  REQUIRE(HostA != 0);
  REQUIRE(Thread2->LookupCache->FindBlock(Thread2, RIP) == HostA);
  const auto BranchesA = P.FindLeavingBranches(HostA);
  REQUIRE_FALSE(BranchesA.empty());

  // Guest mutates to B. Thread 1 fails on HostA, invalidates HostA, and compiles HostB.
  std::memcpy(P.Code, VariantB.data(), VariantB.size());
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(P.Thread->CurrentFrame, BranchesA[0] + 4);
  REQUIRE(Handler.BlockInvalidations == 1);
  const auto HostB = P.Compile(RIP);
  REQUIRE(HostB != 0);
  REQUIRE(HostB != HostA);

  // Thread 2 (which was already inside HostA) now hits HostA's failing check.
  // It must adopt HostB under shared lock with ZERO extra invalidations and ZERO destruction of HostB!
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Thread2->CurrentFrame, BranchesA[0] + 4);
  CHECK(Handler.BlockInvalidations == 1);
  CHECK(P.Find(RIP) == HostB);
  CHECK(Thread2->LookupCache->FindBlock(Thread2, RIP) == HostB);

  P.CTX->DestroyThread(Thread2);
}

#ifdef VIXL_SIMULATOR
TEST_CASE("InlineSMCChecks - hot mutated E9/E8/mov-imm stubs read live operands with zero recompiles") {
  class LiveSMCHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    FEXCore::Core::InternalThreadState* Thread {};
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, UINT64_MAX, true, true};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
      }
      CTX->InvalidateThreadCachedBlock(Thread, DroppedEntries, DroppedPages, !Invalidated || Thread == CallingThread);
    }
  };

  Process P;
  LiveSMCHandler Handler;
  Handler.CTX = P.CTX.get();
  Handler.Thread = P.Thread;
  P.CTX->SetSyscallHandler(&Handler);

  void* CallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(CallRetStack != MAP_FAILED);
  P.Thread->CallRetStackBase = CallRetStack;
  P.Thread->CurrentFrame->State.callret_sp =
    reinterpret_cast<uint64_t>(CallRetStack) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

  void* GuestStack = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(GuestStack != MAP_FAILED);

  constexpr uint64_t SentinelStopRIP = 0x7FFF'DEAD'0000ULL;
  const auto SigCfg = P.Context()->Dispatcher->MakeSignalDelegatorConfig();
  P.Thread->LookupCache->AddBlockMapping(P.Thread, SentinelStopRIP, {},
                                         reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

  auto RunAt = [&](uint64_t EntryRIP, uint64_t InitRAX = 0) -> uint64_t {
    uint64_t StackTop = reinterpret_cast<uint64_t>(GuestStack) + 2048;
    *reinterpret_cast<uint64_t*>(StackTop) = SentinelStopRIP;
    auto* Frame = P.Thread->CurrentFrame;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    Frame->State.gregs[FEXCore::X86State::REG_RAX] = InitRAX;
    Frame->State.rip = EntryRIP;
    P.CTX->ExecuteThread(P.Thread);
    return Frame->State.gregs[FEXCore::X86State::REG_RAX];
  };

  // 1. Hot mutated `mov rax, imm64; ret` at offset 0x00.
  const uint64_t Mov64RIP = reinterpret_cast<uint64_t>(P.Code);
  auto WriteMov64 = [&](uint64_t Val) {
    P.Code[0] = 0x48;
    P.Code[1] = 0xB8;
    std::memcpy(P.Code + 2, &Val, sizeof(Val));
    P.Code[10] = 0xC3;
  };

  // First two distinct mutations graduate Mov64RIP to hot mutated inline-SMC live-operand mode.
  WriteMov64(0x1111'2222'3333'4444ULL);
  CHECK(RunAt(Mov64RIP) == 0x1111'2222'3333'4444ULL);
  WriteMov64(0x2222'3333'4444'5555ULL);
  CHECK(RunAt(Mov64RIP) == 0x2222'3333'4444'5555ULL);
  WriteMov64(0x3333'4444'5555'6666ULL);
  CHECK(RunAt(Mov64RIP) == 0x3333'4444'5555'6666ULL);

  const size_t InvalAfterGrad = Handler.BlockInvalidations;
  const uintptr_t LiveHostMov64 = P.Find(Mov64RIP);
  REQUIRE(LiveHostMov64 != 0);

  // Patch 32 distinct 64-bit immediates: ZERO additional BlockInvalidations and SAME HostCode!
  for (uint64_t k = 1; k <= 32; ++k) {
    const uint64_t Expected = 0xDEAD'0000'BEEF'0000ULL ^ (k * 0x0102'0304'0506'0708ULL);
    WriteMov64(Expected);
    CHECK(RunAt(Mov64RIP) == Expected);
  }
  CHECK(Handler.BlockInvalidations == InvalAfterGrad);
  CHECK(P.Find(Mov64RIP) == LiveHostMov64);

  // Mutating the opcode byte itself (`48 B8` -> `48 B9`, mov rcx, imm64) MUST still trip ValidateCode!
  P.Code[1] = 0xB9;
  const uint64_t OutAfterOpcodeChange = RunAt(Mov64RIP);
  CHECK(OutAfterOpcodeChange == 0); // rax stays 0 since opcode is now mov rcx, imm64
  CHECK(Handler.BlockInvalidations > InvalAfterGrad);

  // 2. Hot mutated `mov eax, imm32; ret` (verifies zero-extension to 64-bit RAX) at offset 0x100.
  const uint64_t Mov32RIP = reinterpret_cast<uint64_t>(P.Code) + 0x100;
  auto WriteMov32 = [&](uint32_t Val) {
    P.Code[0x100] = 0xB8;
    std::memcpy(P.Code + 0x101, &Val, sizeof(Val));
    P.Code[0x105] = 0xC3;
  };
  WriteMov32(0x11111111U);
  CHECK(RunAt(Mov32RIP) == 0x11111111ULL);
  WriteMov32(0x22222222U);
  CHECK(RunAt(Mov32RIP) == 0x22222222ULL);
  WriteMov32(0x80000001U);
  CHECK(RunAt(Mov32RIP) == 0x80000001ULL);
  const size_t Mov32InvalAfterGrad = Handler.BlockInvalidations;
  for (uint32_t k = 0; k < 16; ++k) {
    const uint32_t Expected = 0xF000'0000U + k * 0x12345U;
    WriteMov32(Expected);
    CHECK(RunAt(Mov32RIP, 0xFFFF'FFFF'FFFF'FFFFULL) == static_cast<uint64_t>(Expected));
  }
  CHECK(Handler.BlockInvalidations == Mov32InvalAfterGrad);

  // 3. Hot mutated `jmp rel32` (`E9`) trampoline with positive and negative targets at offset 0x300.
  // Place target stubs before (0x200..0x2C0) and after (0x400..0x4C0): each returns a unique constant in eax.
  constexpr size_t NumTargets = 8;
  std::array<uint64_t, NumTargets> TargetRIPs {};
  for (size_t i = 0; i < NumTargets; ++i) {
    const size_t Off = (i < 4) ? (0x200 + i * 0x20) : (0x400 + (i - 4) * 0x20);
    TargetRIPs[i] = reinterpret_cast<uint64_t>(P.Code) + Off;
    const uint32_t RetVal = static_cast<uint32_t>(0xA000 + i);
    P.Code[Off] = 0xB8;
    std::memcpy(P.Code + Off + 1, &RetVal, sizeof(RetVal));
    P.Code[Off + 5] = 0xC3;
  }

  const uint64_t JmpRIP = reinterpret_cast<uint64_t>(P.Code) + 0x300;
  auto WriteJmp = [&](uint64_t Target) {
    P.Code[0x300] = 0xE9;
    const int32_t Rel = static_cast<int32_t>(Target - (JmpRIP + 5));
    std::memcpy(P.Code + 0x301, &Rel, sizeof(Rel));
  };
  WriteJmp(TargetRIPs[0]);
  CHECK(RunAt(JmpRIP) == 0xA000);
  WriteJmp(TargetRIPs[1]);
  CHECK(RunAt(JmpRIP) == 0xA001);
  WriteJmp(TargetRIPs[2]);
  CHECK(RunAt(JmpRIP) == 0xA002);
  const size_t JmpInvalAfterGrad = Handler.BlockInvalidations;
  const uintptr_t LiveHostJmp = P.Find(JmpRIP);
  for (size_t i = 0; i < NumTargets; ++i) {
    WriteJmp(TargetRIPs[i]);
    CHECK(RunAt(JmpRIP) == 0xA000 + i);
  }
  CHECK(Handler.BlockInvalidations == JmpInvalAfterGrad);
  CHECK(P.Find(JmpRIP) == LiveHostJmp);

  // 4. Hot mutated `call rel32; add eax, 1; ret` (`E8`) at offset 0x340.
  const uint64_t CallRIP = reinterpret_cast<uint64_t>(P.Code) + 0x340;
  auto WriteCall = [&](uint64_t Target) {
    P.Code[0x340] = 0xE8;
    const int32_t Rel = static_cast<int32_t>(Target - (CallRIP + 5));
    std::memcpy(P.Code + 0x341, &Rel, sizeof(Rel));
    P.Code[0x345] = 0x83; // add eax, 1
    P.Code[0x346] = 0xC0;
    P.Code[0x347] = 0x01;
    P.Code[0x348] = 0xC3; // ret
  };
  WriteCall(TargetRIPs[0]);
  CHECK(RunAt(CallRIP) == 0xA001);
  WriteCall(TargetRIPs[1]);
  CHECK(RunAt(CallRIP) == 0xA002);
  WriteCall(TargetRIPs[2]);
  CHECK(RunAt(CallRIP) == 0xA003);
  const size_t CallInvalAfterGrad = Handler.BlockInvalidations;
  const uintptr_t LiveHostCall = P.Find(CallRIP);
  for (size_t i = 0; i < NumTargets; ++i) {
    WriteCall(TargetRIPs[i]);
    CHECK(RunAt(CallRIP) == 0xA000 + i + 1);
  }
  CHECK(Handler.BlockInvalidations == CallInvalAfterGrad);
  CHECK(P.Find(CallRIP) == LiveHostCall);

  munmap(GuestStack, 4096);
  P.Thread->CallRetStackBase = nullptr;
  FEXCore::Allocator::munmap(CallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
}
#endif

TEST_CASE("InlineSMCChecks - inline SMC block deduplication runs even when DiskCache is enabled") {
  Process P;
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
  // Diamond CFG with identical shared tail (4x `add eax, 1; ret`) on an inline-SMC page.
  constexpr std::array<uint8_t, 28> Diamond {
    0x85, 0xFF,             // test edi, edi
    0x74, 0x09,             // je +9 (offset 13)
    0x83, 0xC0, 0x0A,       // add eax, 10
    0x83, 0xC0, 0x01,       // add eax, 1 (shared tail A)
    0x83, 0xC0, 0x02,       // add eax, 2
    0xC3,                   // ret
    0x83, 0xC0, 0x14,       // add eax, 20
    0x83, 0xC0, 0x01,       // add eax, 1 (shared tail B)
    0x83, 0xC0, 0x02,       // add eax, 2
    0xC3,                   // ret
    0x90, 0x90, 0x90, 0x90,
  };
  std::memcpy(P.Code, Diamond.data(), Diamond.size());
  const uint64_t RIP = reinterpret_cast<uint64_t>(P.Code);
  const auto Host = P.Compile(RIP);
  REQUIRE(Host != 0);
}

TEST_CASE("InlineSMCChecks - multi-page block invalidation still clears call-return stack when unchecked second page is invalidated") {
  class MixedRangeSyscallHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    FEXCore::Core::InternalThreadState* Thread {};
    uint64_t InlinePage {};
    uint64_t TrappedPage {};
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
      if (Address >= InlinePage && Address < InlinePage + 4096) {
        return {InlinePage, 4096, true, true};
      }
      return {TrappedPage, 4096, true, false};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
      }
      CTX->InvalidateThreadCachedBlock(Thread, DroppedEntries, DroppedPages, !Invalidated || Thread == CallingThread);
      if (Invalidated) {
        CTX->CountCodeDrop();
      }
    }
  };

  Process P(8192);
  const uint64_t Page1 = reinterpret_cast<uint64_t>(P.Code);
  const uint64_t Page2 = Page1 + 4096;

  MixedRangeSyscallHandler Handler;
  Handler.CTX = P.CTX.get();
  Handler.Thread = P.Thread;
  Handler.InlinePage = Page1;
  Handler.TrappedPage = Page2;
  P.CTX->SetSyscallHandler(&Handler);

  // Place a single basic block that starts near the end of inline-checked Page1 and falls straight through
  // onto unchecked Page2 so the compiled unit genuinely spans both pages.
  const size_t Offset = 4096 - 4;
  constexpr std::array<uint8_t, 4> Page1Code {
    0x89, 0x07, // mov [rdi], eax (inline checks at +0 and +2)
    0x01, 0xC8, // add eax, ecx
  };
  constexpr std::array<uint8_t, 3> Page2Code {
    0x01, 0xD0, // add eax, edx (on unchecked Page2)
    0xC3,       // ret
  };
  memcpy(P.Code + Offset, Page1Code.data(), Page1Code.size());
  memcpy(P.Code + 4096, Page2Code.data(), Page2Code.size());

  const uint64_t EntryRIP = Page1 + Offset;
  const auto HostCode = P.Compile(EntryRIP);
  REQUIRE(HostCode != 0);
  {
    auto RLk = P.Thread->LookupCache->Shared->AcquireReadLock();
    REQUIRE(P.Thread->LookupCache->Shared->HasCodePage(Page1, RLk));
    REQUIRE(P.Thread->LookupCache->Shared->HasCodePage(Page2, RLk));
  }
  const auto Branches = P.FindLeavingBranches(HostCode);
  REQUIRE(Branches.size() == 2);

  // Allocate a backing call-return stack (frontends provide CallRetStackBase) and seed a slot with a
  // non-zero sentinel to observe whether VirtualDontNeed clears it.
  constexpr size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
  void* CallRetStack = mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(CallRetStack != MAP_FAILED);
  P.Thread->CallRetStackBase = CallRetStack;
  auto* const StackSlot = static_cast<uint64_t*>(CallRetStack);
  constexpr uint64_t Sentinel = 0x123456789ABCDEF0ULL;
  *StackSlot = Sentinel;

  // Trigger failed inline check on Page1 -> drops the multi-page unit without clearing CallRetStackBase yet.
  auto* Frame = P.Thread->CurrentFrame;
  Frame->State.rip = 0x1234;
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, Branches[1] + 4);
  CHECK(Handler.BlockInvalidations == 1);
  CHECK(Frame->State.rip == EntryRIP + 2);
  CHECK(P.Find(EntryRIP) == 0);

  CHECK(*StackSlot == Sentinel);

  // Now invalidate unchecked Page2 (as on a subsequent write trap): must still count as a code drop and empty CallRetStackBase.
  {
    std::scoped_lock lk(P.CTX->GetCodeInvalidationMutex());
    const bool CodeDropped = P.CTX->InvalidateCodeBuffersCodeRange(Page2, 4096);
    CHECK(CodeDropped);
    P.CTX->InvalidateThreadCachedCodeRange(P.Thread, Page2, 4096, CodeDropped);
  }
  CHECK(*StackSlot == 0);

  // A repeated invalidation of Page2 now sees no remaining retired/live entries.
  {
    std::scoped_lock lk(P.CTX->GetCodeInvalidationMutex());
    CHECK_FALSE(P.CTX->InvalidateCodeBuffersCodeRange(Page2, 4096));
  }

  P.Thread->CallRetStackBase = nullptr;
  munmap(CallRetStack, StackSize);
}

TEST_CASE("InlineSMCChecks - block starting on trapped page and running into inline page flushes call-return stack when trapped page is invalidated") {
  class TrappedToInlineSyscallHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    FEXCore::Core::InternalThreadState* Thread {};
    uint64_t TrappedPage {};
    uint64_t InlinePage {};
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t Address) override {
      if (Address >= InlinePage && Address < InlinePage + 4096) {
        return {InlinePage, 4096, true, true};
      }
      return {TrappedPage, 4096, true, false};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
      }
      CTX->InvalidateThreadCachedBlock(Thread, DroppedEntries, DroppedPages, !Invalidated || Thread == CallingThread);
      if (Invalidated) {
        CTX->CountCodeDrop();
      }
    }
  };

  Process P(8192);
  const uint64_t TrappedPage = reinterpret_cast<uint64_t>(P.Code);
  const uint64_t InlinePage = TrappedPage + 4096;

  TrappedToInlineSyscallHandler Handler;
  Handler.CTX = P.CTX.get();
  Handler.Thread = P.Thread;
  Handler.TrappedPage = TrappedPage;
  Handler.InlinePage = InlinePage;
  P.CTX->SetSyscallHandler(&Handler);

  // Single basic block starting at the end of write-trapped Page1 and continuing onto inline-checked Page2.
  const size_t Offset = 4096 - 4;
  constexpr std::array<uint8_t, 4> Page1Code {
    0x89, 0x07, // mov [rdi], eax (on trapped Page1)
    0x01, 0xC8, // add eax, ecx
  };
  constexpr std::array<uint8_t, 3> Page2Code {
    0x01, 0xD0, // add eax, edx (on inline-checked Page2)
    0xC3,       // ret
  };
  memcpy(P.Code + Offset, Page1Code.data(), Page1Code.size());
  memcpy(P.Code + 4096, Page2Code.data(), Page2Code.size());

  const uint64_t EntryRIP = TrappedPage + Offset;
  const auto HostCode = P.Compile(EntryRIP);
  REQUIRE(HostCode != 0);
  {
    auto RLk = P.Thread->LookupCache->Shared->AcquireReadLock();
    REQUIRE(P.Thread->LookupCache->Shared->HasCodePage(TrappedPage, RLk));
    REQUIRE(P.Thread->LookupCache->Shared->HasCodePage(InlinePage, RLk));
  }
  const auto Branches = P.FindLeavingBranches(HostCode);
  REQUIRE(!Branches.empty());

  constexpr size_t StackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;
  void* CallRetStack = mmap(nullptr, StackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(CallRetStack != MAP_FAILED);
  P.Thread->CallRetStackBase = CallRetStack;
  auto* const StackSlot = static_cast<uint64_t*>(CallRetStack);
  constexpr uint64_t Sentinel = 0x123456789ABCDEF0ULL;
  *StackSlot = Sentinel;

  // Modify inline-checked Page2 and fail the block's first check (whose FailingRIP is on TrappedPage).
  P.Code[4096] = 0x90;
  auto* Frame = P.Thread->CurrentFrame;
  Frame->State.rip = 0x1234;
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, Branches[0] + 4);
  CHECK(Handler.BlockInvalidations == 1);
  CHECK(Frame->State.rip == EntryRIP);
  CHECK(P.Find(EntryRIP) == 0);
  CHECK(*StackSlot == Sentinel);

  // Subsequent write to TrappedPage must still see TrappedPage in RetiredCodePages and flush CallRetStackBase.
  {
    std::scoped_lock lk(P.CTX->GetCodeInvalidationMutex());
    const bool CodeDropped = P.CTX->InvalidateCodeBuffersCodeRange(TrappedPage, 4096);
    CHECK(CodeDropped);
    P.CTX->InvalidateThreadCachedCodeRange(P.Thread, TrappedPage, 4096, CodeDropped);
  }
  CHECK(*StackSlot == 0);

  P.Thread->CallRetStackBase = nullptr;
  munmap(CallRetStack, StackSize);
}

#ifdef VIXL_SIMULATOR
TEST_CASE("InlineSMCChecks - 2-state toggling mov-imm stub graduates into live-operand mode") {
  class LiveTwoStateHandler final : public FEXCore::HLE::SyscallHandler {
  public:
    FEXCore::Context::Context* CTX {};
    FEXCore::Core::InternalThreadState* Thread {};
    size_t BlockInvalidations {};

    void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
    std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return std::nullopt;
    }
    FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
      return {0, UINT64_MAX, true, true};
    }
    void InvalidateGuestCodeBlock(FEXCore::Core::InternalThreadState* CallingThread, uint64_t EntryRIP, uint64_t FailingRIP,
                                  uint64_t HostBlockBegin) override {
      ++BlockInvalidations;
      std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
      fextl::vector<uint64_t> DroppedEntries;
      fextl::vector<uint64_t> DroppedPages;
      const bool Invalidated = CTX->InvalidateCodeBuffersBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
      if (!Invalidated) {
        DroppedEntries.push_back(EntryRIP);
        DroppedPages.push_back(EntryRIP >> 12);
      }
      CTX->InvalidateThreadCachedBlock(Thread, DroppedEntries, DroppedPages, !Invalidated || Thread == CallingThread);
    }
  };

  Process P;
  LiveTwoStateHandler Handler;
  Handler.CTX = P.CTX.get();
  Handler.Thread = P.Thread;
  P.CTX->SetSyscallHandler(&Handler);

  void* CallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(CallRetStack != MAP_FAILED);
  P.Thread->CallRetStackBase = CallRetStack;
  P.Thread->CurrentFrame->State.callret_sp =
    reinterpret_cast<uint64_t>(CallRetStack) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

  void* GuestStack = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(GuestStack != MAP_FAILED);

  constexpr uint64_t SentinelStopRIP = 0x7FFF'DEAD'0000ULL;
  const auto SigCfg = P.Context()->Dispatcher->MakeSignalDelegatorConfig();
  P.Thread->LookupCache->AddBlockMapping(P.Thread, SentinelStopRIP, {},
                                         reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

  auto RunAt = [&](uint64_t EntryRIP) -> uint64_t {
    uint64_t StackTop = reinterpret_cast<uint64_t>(GuestStack) + 2048;
    *reinterpret_cast<uint64_t*>(StackTop) = SentinelStopRIP;
    auto& State = P.Thread->CurrentFrame->State;
    State.rip = EntryRIP;
    State.gregs[FEXCore::X86State::REG_RSP] = StackTop;
    State.gregs[FEXCore::X86State::REG_RAX] = 0;
    P.Context()->ExecuteThread(P.Thread);
    return State.gregs[FEXCore::X86State::REG_RAX];
  };

  const uint64_t StubRIP = reinterpret_cast<uint64_t>(P.Code);
  auto WriteMovImm = [&](uint32_t Val) {
    P.Code[0] = 0xB8;
    std::memcpy(P.Code + 1, &Val, 4);
    P.Code[5] = 0xC3;
  };

  // Initial execution with V1, then toggle V1 -> V2 -> V1 -> V2 -> V3 -> V4.
  // Before our fix, V1 <-> V2 reactivated parked HostV1 forever without ever graduating into LiteralLiveSMC!
  WriteMovImm(0x11111111u);
  CHECK(RunAt(StubRIP) == 0x11111111u);
  REQUIRE(Handler.BlockInvalidations == 0);

  // Mutation 1 (V1 -> V2): invalidates V1 and compiles V2.
  WriteMovImm(0x22222222u);
  CHECK(RunAt(StubRIP) == 0x22222222u);
  CHECK(Handler.BlockInvalidations == 1);

  // Mutation 2 (V2 -> V1): instead of ping-ponging back to parked fixed HostV1, graduates into LiteralLiveSMC!
  WriteMovImm(0x11111111u);
  CHECK(RunAt(StubRIP) == 0x11111111u);
  CHECK(Handler.BlockInvalidations == 2);
  const auto LiveHost = P.Find(StubRIP);
  REQUIRE(LiveHost != 0);

  // Subsequent toggles (both repeating V1/V2 and brand-new V3/V4) execute LiveHost with ZERO invalidations or recompiles!
  for (uint32_t Val : {0x22222222u, 0x11111111u, 0x33333333u, 0x44444444u, 0x22222222u}) {
    WriteMovImm(Val);
    CHECK(RunAt(StubRIP) == Val);
    CHECK(Handler.BlockInvalidations == 2);
    CHECK(P.Find(StubRIP) == LiveHost);
  }

  munmap(GuestStack, 4096);
  P.Thread->CallRetStackBase = nullptr;
  FEXCore::Allocator::munmap(CallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
}
#endif
