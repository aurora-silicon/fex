// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/OpcodeDispatcher.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/Threads.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <latch>
#include <optional>
#include <pthread.h>
#include <shared_mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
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

  // Mutate the instruction checked by BranchesA[1] (add eax, ecx -> sub eax, ecx) so the parked
  // SMC variant for the original bytes does not match when recompiling RIPA below.
  P.Code[2] = 0x29;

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
  CHECK(RecompiledA != HostA);
  CHECK(P.Find(RIPB) == HostB);

  // A late return into the already-invalidated HostA takes the shared-lock local fast path:
  // it does NOT invoke SyscallHandler::InvalidateGuestCodeBlock and preserves RecompiledA in L1/L2.
  Frame->State.rip = 0x5678;
  FEXCore::Context::ContextImpl::ThreadRemoveCodeEntryFromJit(Frame, BranchesA[1] + 4);
  CHECK(BlockHandler.BlockInvalidations == 1);
  CHECK(Frame->State.rip == RIPA + 2);
  CHECK(P.Thread->LookupCache->LookupL1(RIPA) == RecompiledA);
  CHECK(P.Find(RIPA) == RecompiledA);
  CHECK(P.Find(RIPB) == HostB);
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

  // A subsequent write to TrappedPage must still count as a code drop and flush CallRetStackBase.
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

namespace {
class LiveSMCExecSyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  FEXCore::Context::Context* CTX {};
  FEXCore::Core::InternalThreadState* Thread {};
  bool InlineSMC {true};
  size_t BlockInvalidations {};
  size_t RangeInvalidations {};

  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true, InlineSMC};
  }
  void InvalidateGuestCodeRange(FEXCore::Core::InternalThreadState*, uint64_t Start, uint64_t Length) override {
    ++RangeInvalidations;
    std::scoped_lock lk(CTX->GetCodeInvalidationMutex());
    const bool Dropped = CTX->InvalidateCodeBuffersCodeRange(Start, Length);
    CTX->InvalidateThreadCachedCodeRange(Thread, Start, Length, Dropped);
    if (Dropped) {
      CTX->CountCodeDrop();
    }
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

class LiveSMCPThread final : public FEXCore::Threads::Thread {
public:
  pthread_t Handle {};
  bool Joinable = true;
  bool joinable() override {
    return Joinable;
  }
  bool join(void** Ret) override {
    Joinable = false;
    return pthread_join(Handle, Ret) == 0;
  }
  bool detach() override {
    Joinable = false;
    return pthread_detach(Handle) == 0;
  }
  bool IsSelf() override {
    return pthread_equal(Handle, pthread_self());
  }
};

fextl::unique_ptr<FEXCore::Threads::Thread> CreateLiveSMCPThread(FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags, const char*) {
  auto T = fextl::make_unique<LiveSMCPThread>();
  REQUIRE(pthread_create(&T->Handle, nullptr, Func, Arg) == 0);
  return T;
}

struct LiveSMCExecEnv {
  static constexpr size_t PageSize = 4096;
  static constexpr size_t CodePages = 2;
  static constexpr size_t DataPages = 2;
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFE'DEAD'BEE0ULL;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  LiveSMCExecSyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  void* OwnedCallRetStack {};
  uint8_t* Mem {};
  std::filesystem::path TempDiskCacheDir;

  explicit LiveSMCExecEnv(bool EnableDiskCacheAnon = false, bool InlineSMC = true, int32_t HotCount = 0) {
    FEXCore::Threads::Thread::SetInternalPointers({.CreateThread = CreateLiveSMCPThread, .CleanupAfterFork = [] {}});
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, std::to_string(HotCount).c_str());
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif
    if (EnableDiskCacheAnon) {
      TempDiskCacheDir = std::filesystem::temp_directory_path() /
                         ("fex-live-smc-dc-" + std::to_string(getpid()) + "-" +
                          std::to_string(reinterpret_cast<uintptr_t>(this)));
      std::filesystem::create_directories(TempDiskCacheDir);
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEANONCACHING, "1");
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, (TempDiskCacheDir.string() + "/").c_str());
    } else {
      FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    }

    SyscallHandler.InlineSMC = InlineSMC;
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Thread = CTX->CreateThread();
    SyscallHandler.CTX = CTX.get();
    SyscallHandler.Thread = Thread;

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

    OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(OwnedCallRetStack != MAP_FAILED);
    Thread->CallRetStackBase = OwnedCallRetStack;
    Frame->State.callret_sp =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    Mem = static_cast<uint8_t*>(
      FEXCore::Allocator::mmap(nullptr, (CodePages + DataPages) * PageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Mem != MAP_FAILED);
    std::memset(Mem, 0xCC, CodePages * PageSize);
    std::memset(Mem + CodePages * PageSize, 0, DataPages * PageSize);

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {},
                                         reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  }

  ~LiveSMCExecEnv() {
    if (Mem && Mem != MAP_FAILED) {
      FEXCore::Allocator::munmap(Mem, (CodePages + DataPages) * PageSize);
    }
    if (Thread) {
      Thread->CallRetStackBase = nullptr;
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
    if (!TempDiskCacheDir.empty()) {
      std::error_code EC;
      std::filesystem::remove_all(TempDiskCacheDir, EC);
    }
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }
  uint8_t* Code() const {
    return Mem;
  }
  uint64_t RIP(size_t Offset) const {
    return reinterpret_cast<uint64_t>(Mem + Offset);
  }
  uint64_t StackTop() const {
    return reinterpret_cast<uint64_t>(Mem + (CodePages + DataPages) * PageSize - 0x200);
  }
  uint8_t* ScratchData() const {
    return Mem + CodePages * PageSize + 0x100;
  }
  void WriteBytes(size_t Offset, std::initializer_list<uint8_t> Bytes) const {
    std::memcpy(Mem + Offset, Bytes.begin(), Bytes.size());
  }
  void WriteU32(size_t Offset, uint32_t Val) const {
    std::memcpy(Mem + Offset, &Val, sizeof(Val));
  }
  void WriteI32(size_t Offset, int32_t Val) const {
    std::memcpy(Mem + Offset, &Val, sizeof(Val));
  }
  void WriteU64(size_t Offset, uint64_t Val) const {
    std::memcpy(Mem + Offset, &Val, sizeof(Val));
  }
  uintptr_t Find(uint64_t Addr) const {
    return Thread->LookupCache->FindBlock(Thread, Addr);
  }
  void MarkHot(size_t Offset) const {
    auto* Tracker = Impl()->GetHotSMCTracker();
    for (unsigned i = 0; i < FEXCore::HotSMCMutationTracker::HOT_THRESHOLD; ++i) {
      Tracker->RecordMutation(RIP(Offset));
    }
    REQUIRE(Thread->LookupCache->Shared->IsHotMutatedSMCRIP(RIP(Offset)));
  }
  void RunAt(size_t Offset) const {
    auto* Frame = Thread->CurrentFrame;
    const uint64_t SP = StackTop();
    *reinterpret_cast<uint64_t*>(SP) = SentinelStopRIP;
    Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    Frame->State.callret_sp =
      reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    Frame->State.rip = RIP(Offset);
    CTX->ExecuteThread(Thread);
  }
};
} // namespace

TEST_CASE("InlineSMCChecks - AllowInlineSMCDedup deduplicates non-entry blocks even with DiskCacheAnonCaching enabled") {
  // With DiskCache + DiskCacheAnonCaching enabled, inline-SMC units are never stored in DiskCache,
  // so non-entry blocks already compiled must be deduplicated instead of re-decoded into the unit.
  {
    LiveSMCExecEnv Env(/*EnableDiskCacheAnon=*/true, /*InlineSMC=*/true, /*HotCount=*/0);
    // Block B at +0x100: add eax, 7; ret
    Env.WriteBytes(0x100, {0x83, 0xC0, 0x07, 0xC3});
    // Block A at +0x000: add eax, 1; jmp +0x100 (rel32 = 0x100 - 8 = 0xF8)
    Env.WriteBytes(0x000, {0x83, 0xC0, 0x01, 0xE9, 0xF8, 0x00, 0x00, 0x00});

    Env.Impl()->CompileBlock(Env.Thread->CurrentFrame, Env.RIP(0x100));
    REQUIRE(Env.Find(Env.RIP(0x100)) != 0);

    Env.Impl()->CompileBlock(Env.Thread->CurrentFrame, Env.RIP(0x000));
    REQUIRE(Env.Find(Env.RIP(0x000)) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded != nullptr);
    CHECK(Decoded->Blocks.size() == 1);
  }

  // Control: on a non-inline-SMC page with DiskCacheAnonCaching enabled, DiskCache keeps non-entry blocks in the unit.
  {
    LiveSMCExecEnv Env(/*EnableDiskCacheAnon=*/true, /*InlineSMC=*/false, /*HotCount=*/0);
    Env.WriteBytes(0x100, {0x83, 0xC0, 0x07, 0xC3});
    Env.WriteBytes(0x000, {0x83, 0xC0, 0x01, 0xE9, 0xF8, 0x00, 0x00, 0x00});

    Env.Impl()->CompileBlock(Env.Thread->CurrentFrame, Env.RIP(0x100));
    REQUIRE(Env.Find(Env.RIP(0x100)) != 0);

    Env.Impl()->CompileBlock(Env.Thread->CurrentFrame, Env.RIP(0x000));
    REQUIRE(Env.Find(Env.RIP(0x000)) != 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded != nullptr);
    CHECK(Decoded->Blocks.size() == 2);
  }
}

#if defined(ARCHITECTURE_arm64) || defined(VIXL_SIMULATOR)
TEST_CASE("InlineSMCChecks - LiteralLiveSMC 0xE9 rel32 graduates from 2-state toggle and handles forward/backward targets") {
  LiveSMCExecEnv Env;
  // Targets before AND after stub at +0x200 so negative and positive rel32 are both exercised.
  const std::array<size_t, 5> Targets {0x100, 0x140, 0x180, 0x260, 0x2A0};
  for (size_t i = 0; i < Targets.size(); ++i) {
    // mov eax, (0x10 + i); ret
    Env.WriteBytes(Targets[i], {0xB8, static_cast<uint8_t>(0x10 + i), 0x00, 0x00, 0x00, 0xC3});
  }

  constexpr size_t StubOff = 0x200;
  const auto PatchJmp = [&](size_t TargetOff) {
    Env.Code()[StubOff] = 0xE9;
    Env.WriteI32(StubOff + 1, static_cast<int32_t>(static_cast<int64_t>(TargetOff) - static_cast<int64_t>(StubOff + 5)));
  };

  // Toggle between 2 states: A -> B -> A triggers graduation to LiteralLiveSMC on mutation #2.
  PatchJmp(Targets[0]);
  Env.RunAt(StubOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x10);

  PatchJmp(Targets[1]);
  Env.RunAt(StubOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x11);

  PatchJmp(Targets[0]);
  Env.RunAt(StubOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x10);
  REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(StubOff)));

  const uintptr_t GraduatedHost = Env.Find(Env.RIP(StubOff));
  REQUIRE(GraduatedHost != 0);
  const size_t InvalAfterGrad = Env.SyscallHandler.BlockInvalidations;

  // Now patch across all 5 forward and negative backward targets: zero invalidations, identical HostCode!
  for (size_t i = 0; i < Targets.size(); ++i) {
    PatchJmp(Targets[i]);
    Env.RunAt(StubOff);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x10 + i);
    CHECK(Env.SyscallHandler.BlockInvalidations == InvalAfterGrad);
    CHECK(Env.Find(Env.RIP(StubOff)) == GraduatedHost);
  }
}

TEST_CASE("InlineSMCChecks - LiteralLiveSMC 0xE8 rel32 pushes exact return address and stops before TinyLeafInline") {
  LiveSMCExecEnv Env;
  // Callees before and after stub at +0x200: mov rbx, [rsp]; mov eax, tag; ret
  const std::array<size_t, 3> Callees {0x100, 0x260, 0x2A0};
  for (size_t i = 0; i < Callees.size(); ++i) {
    Env.WriteBytes(Callees[i], {
                                 0x48, 0x8B, 0x1C, 0x24,                         // mov rbx, [rsp]
                                 0xB8, static_cast<uint8_t>(0x30 + i), 0, 0, 0,  // mov eax, 0x30 + i
                                 0xC3,                                           // ret
                               });
  }

  // Stub at +0x200: call rel32; add eax, 0x100; ret
  constexpr size_t StubOff = 0x200;
  Env.WriteBytes(StubOff + 5, {0x05, 0x00, 0x01, 0x00, 0x00, 0xC3});
  const auto PatchCall = [&](int32_t Rel) {
    Env.Code()[StubOff] = 0xE8;
    Env.WriteI32(StubOff + 1, Rel);
  };
  const auto RelTo = [&](size_t TargetOff) {
    return static_cast<int32_t>(static_cast<int64_t>(TargetOff) - static_cast<int64_t>(StubOff + 5));
  };

  PatchCall(RelTo(Callees[0]));
  Env.RunAt(StubOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x130);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == Env.RIP(StubOff + 5));

  PatchCall(RelTo(Callees[1]));
  Env.RunAt(StubOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x131);

  PatchCall(RelTo(Callees[2]));
  Env.RunAt(StubOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x132);
  REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(StubOff)));

  const uintptr_t GraduatedHost = Env.Find(Env.RIP(StubOff));
  const size_t InvalAfterGrad = Env.SyscallHandler.BlockInvalidations;

  // Verify InstCanContinue() returned false: the entry block must contain only the single CALL instruction.
  Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.RIP(StubOff), 64, false, false);
  Env.Thread->FrontendDecoder->DecodeLoop(reinterpret_cast<const uint8_t*>(Env.RIP(StubOff)), 0);
  const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
  REQUIRE(Decoded != nullptr);
  REQUIRE(!Decoded->Blocks.empty());
  CHECK(Decoded->Blocks[0].NumInstructions == 1);

  // Patch backward (negative rel32) and forward: zero invalidations and exact return address on stack.
  for (size_t i = 0; i < Callees.size(); ++i) {
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
    PatchCall(RelTo(Callees[i]));
    Env.RunAt(StubOff);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x130 + i);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] == Env.RIP(StubOff + 5));
    CHECK(Env.SyscallHandler.BlockInvalidations == InvalAfterGrad);
    CHECK(Env.Find(Env.RIP(StubOff)) == GraduatedHost);
  }
}

TEST_CASE("InlineSMCChecks - LiteralLiveSMC 0xB8..0xBF mov r32/r64 and 0x68 push imm32") {
  // Also enable DiskCacheAnonCaching to verify DetectDataMasks' LiteralPatchable does not block mov r64, imm64 graduation.
  LiveSMCExecEnv Env(/*EnableDiskCacheAnon=*/true, /*InlineSMC=*/true, /*HotCount=*/0);

  // 1) 0xB8 mov eax, imm32 (zero-extends into 64-bit RAX even when bit 31 is set)
  constexpr size_t Mov32Off = 0x100;
  Env.WriteBytes(Mov32Off, {0xB8, 0, 0, 0, 0, 0xC3});
  const std::array<uint32_t, 5> Imm32Vals {0x11111111U, 0x22222222U, 0x80001234U, 0xFFFFFEDCU, 0x00000007U};
  uintptr_t GradHost32 = 0;
  size_t Inval32 = 0;
  for (size_t i = 0; i < Imm32Vals.size(); ++i) {
    Env.WriteU32(Mov32Off + 1, Imm32Vals[i]);
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF00000000ULL;
    Env.RunAt(Mov32Off);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Imm32Vals[i]));
    if (i == 2) {
      REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Mov32Off)));
      GradHost32 = Env.Find(Env.RIP(Mov32Off));
      Inval32 = Env.SyscallHandler.BlockInvalidations;
    } else if (i > 2) {
      CHECK(Env.Find(Env.RIP(Mov32Off)) == GradHost32);
      CHECK(Env.SyscallHandler.BlockInvalidations == Inval32);
    }
  }

  // 2) REX.W + REX.B 0xBC mov r12, imm64 (49 BC imm64; mov rax, r12; ret)
  constexpr size_t Mov64Off = 0x140;
  Env.WriteBytes(Mov64Off, {0x49, 0xBC, 0, 0, 0, 0, 0, 0, 0, 0, 0x4C, 0x89, 0xE0, 0xC3});
  const std::array<uint64_t, 5> Imm64Vals {
    0x0123456789ABCDEFULL, 0xFEDCBA9876543210ULL, 0x8000000000000001ULL, 0x00007FFF12345678ULL, 0xFFFFFFFFFFFFFFFFULL,
  };
  uintptr_t GradHost64 = 0;
  size_t Inval64 = 0;
  for (size_t i = 0; i < Imm64Vals.size(); ++i) {
    Env.WriteU64(Mov64Off + 2, Imm64Vals[i]);
    Env.RunAt(Mov64Off);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Imm64Vals[i]);
    if (i == 2) {
      REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Mov64Off)));
      GradHost64 = Env.Find(Env.RIP(Mov64Off));
      Inval64 = Env.SyscallHandler.BlockInvalidations;
    } else if (i > 2) {
      CHECK(Env.Find(Env.RIP(Mov64Off)) == GradHost64);
      CHECK(Env.SyscallHandler.BlockInvalidations == Inval64);
    }
  }

  // 3) 0x68 push imm32; pop rax; ret (sign-extends imm32 to 64 bits)
  constexpr size_t PushOff = 0x180;
  Env.WriteBytes(PushOff, {0x68, 0, 0, 0, 0, 0x58, 0xC3});
  const std::array<int32_t, 5> PushVals {0x00012345, -1, static_cast<int32_t>(0xFFFF8001U), INT32_MIN, 0x7FFFFFFF};
  uintptr_t GradHostPush = 0;
  size_t InvalPush = 0;
  for (size_t i = 0; i < PushVals.size(); ++i) {
    Env.WriteI32(PushOff + 1, PushVals[i]);
    Env.RunAt(PushOff);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<int64_t>(PushVals[i])));
    if (i == 2) {
      REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(PushOff)));
      GradHostPush = Env.Find(Env.RIP(PushOff));
      InvalPush = Env.SyscallHandler.BlockInvalidations;
    } else if (i > 2) {
      CHECK(Env.Find(Env.RIP(PushOff)) == GradHostPush);
      CHECK(Env.SyscallHandler.BlockInvalidations == InvalPush);
    }
  }
}

TEST_CASE("InlineSMCChecks - LiteralLiveSMC 0xEB rel8 and 0x0F 80..8F jcc rel32 including parity and RFLAGS preservation") {
  LiveSMCExecEnv Env;

  // Targets around +0x200: mov eax, tag; pushfq; pop rdx; ret
  const std::array<size_t, 4> Targets {0x1D0, 0x1E0, 0x220, 0x240};
  for (size_t i = 0; i < Targets.size(); ++i) {
    Env.WriteBytes(Targets[i], {0xB8, static_cast<uint8_t>(0x50 + i), 0, 0, 0, 0x9C, 0x5A, 0xC3});
  }

  // 1) 0xEB jmp rel8 (forward and backward signed int8_t)
  constexpr size_t Jmp8Off = 0x200;
  uintptr_t GradHostEB = 0;
  size_t InvalEB = 0;
  for (size_t i = 0; i < Targets.size(); ++i) {
    Env.Code()[Jmp8Off] = 0xEB;
    Env.Code()[Jmp8Off + 1] =
      static_cast<uint8_t>(static_cast<int8_t>(static_cast<int64_t>(Targets[i]) - static_cast<int64_t>(Jmp8Off + 2)));
    Env.RunAt(Jmp8Off);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x50 + i);
    if (i == 2) {
      REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Jmp8Off)));
      GradHostEB = Env.Find(Env.RIP(Jmp8Off));
      InvalEB = Env.SyscallHandler.BlockInvalidations;
    } else if (i > 2) {
      CHECK(Env.Find(Env.RIP(Jmp8Off)) == GradHostEB);
      CHECK(Env.SyscallHandler.BlockInvalidations == InvalEB);
    }
  }

  // 2) 0x0F 82 JB rel32 (tests inverted CF after cmp rdi, rsi; fallthrough sets eax=0x99; pushfq; pop rdx; ret)
  constexpr size_t JbOff = 0x300;
  // cmp rdi, rsi (48 39 F7); jb rel32 (0F 82 rel32); mov eax, 0x99; pushfq; pop rdx; ret
  Env.WriteBytes(JbOff, {0x48, 0x39, 0xF7, 0x0F, 0x82, 0, 0, 0, 0, 0xB8, 0x99, 0, 0, 0, 0x9C, 0x5A, 0xC3});
  const auto PatchJb = [&](size_t TargetOff) {
    Env.WriteI32(JbOff + 5, static_cast<int32_t>(static_cast<int64_t>(TargetOff) - static_cast<int64_t>(JbOff + 9)));
  };
  // Graduate JB across 3 targets
  for (size_t i = 0; i < 3; ++i) {
    PatchJb(Targets[i]);
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 2; // 1 < 2 -> CF=1 -> taken
    Env.RunAt(JbOff);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x50 + i);
  }
  REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(JbOff)));
  const uintptr_t GradHostJB = Env.Find(Env.RIP(JbOff));
  const size_t InvalJB = Env.SyscallHandler.BlockInvalidations;

  // Test backward negative rel32 taken & not-taken with zero invalidations
  PatchJb(Targets[0]); // negative rel32 (0x1D0 - 0x309)
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 2;
  Env.RunAt(JbOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x50);
  CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] & 1ULL) == 1ULL); // CF preserved

  PatchJb(Targets[3]);
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 5;
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 2; // 5 >= 2 -> CF=0 -> fallthrough
  Env.RunAt(JbOff);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x99);
  CHECK((Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX] & 1ULL) == 0ULL); // CF preserved
  CHECK(Env.Find(Env.RIP(JbOff)) == GradHostJB);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalJB);

  // 3) 0x0F 8A JP rel32 and 0x0F 8B JNP rel32: test BOTH integer parity and RFLAGS preservation (CF/ZF/SF/OF/PF)!
  for (uint8_t Op2 : {uint8_t {0x8A}, uint8_t {0x8B}}) {
    const size_t StubOff = Op2 == 0x8A ? 0x380 : 0x400;
    // cmp rdi, rsi (sets CF/ZF/SF/OF/PF from rdi - rsi); j(n)p rel32; mov eax, 0xAA; pushfq; pop rdx; ret
    Env.WriteBytes(StubOff, {0x48, 0x39, 0xF7, 0x0F, Op2, 0, 0, 0, 0, 0xB8, 0xAA, 0, 0, 0, 0x9C, 0x5A, 0xC3});
    const auto PatchJpp = [&](size_t TargetOff) {
      Env.WriteI32(StubOff + 5, static_cast<int32_t>(static_cast<int64_t>(TargetOff) - static_cast<int64_t>(StubOff + 9)));
    };
    // Graduate across 3 target values
    for (size_t i = 0; i < 3; ++i) {
      PatchJpp(Targets[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 3;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 0; // diff=3 (2 bits -> PF=1)
      Env.RunAt(StubOff);
    }
    REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(StubOff)));
    const uintptr_t GradHost = Env.Find(Env.RIP(StubOff));
    const size_t InvalCount = Env.SyscallHandler.BlockInvalidations;

    // Even parity (0x00 - 0xFD = -0xFD = 0x...03: CF=1, SF=1, ZF=0, PF=1)
    PatchJpp(Targets[0]);
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 0;
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 0xFD;
    Env.RunAt(StubOff);
    const bool ExpectTakenEven = (Op2 == 0x8A);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (ExpectTakenEven ? 0x50ULL : 0xAAULL));
    const uint64_t FlagsEven = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
    CHECK((FlagsEven & 0x01ULL) == 0x01ULL); // CF=1 preserved
    CHECK((FlagsEven & 0x04ULL) == 0x04ULL); // PF=1 preserved
    CHECK((FlagsEven & 0x40ULL) == 0x00ULL); // ZF=0 preserved
    CHECK((FlagsEven & 0x80ULL) == 0x80ULL); // SF=1 preserved

    // Odd parity (0x01 - 0x00 = 1: CF=0, SF=0, ZF=0, PF=0)
    PatchJpp(Targets[3]);
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 0;
    Env.RunAt(StubOff);
    const bool ExpectTakenOdd = (Op2 == 0x8B);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (ExpectTakenOdd ? 0x53ULL : 0xAAULL));
    const uint64_t FlagsOdd = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
    CHECK((FlagsOdd & 0x01ULL) == 0x00ULL); // CF=0 preserved
    CHECK((FlagsOdd & 0x04ULL) == 0x00ULL); // PF=0 preserved
    CHECK((FlagsOdd & 0x40ULL) == 0x00ULL); // ZF=0 preserved
    CHECK((FlagsOdd & 0x80ULL) == 0x00ULL); // SF=0 preserved

    CHECK(Env.Find(Env.RIP(StubOff)) == GradHost);
    CHECK(Env.SyscallHandler.BlockInvalidations == InvalCount);
  }
}

TEST_CASE("InlineSMCChecks - LiteralLiveSMC 0xC7 /0 mov r/m32/64, imm32 and 0x81 /0..7 ALU (plus LOCK exclusion)") {
  LiveSMCExecEnv Env;
  auto* const MemSlot = reinterpret_cast<uint64_t*>(Env.ScratchData());

  // 1) 0xC7 /0 mov eax, imm32 (zero-extends even for negative imm32)
  {
    constexpr size_t Off = 0x100;
    Env.WriteBytes(Off, {0xC7, 0xC0, 0, 0, 0, 0, 0xC3});
    const std::array<uint32_t, 4> Vals {0x11111111U, 0x22222222U, 0x8000ABCDU, 0xFFFF0001U};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Vals.size(); ++i) {
      Env.WriteU32(Off + 2, Vals[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xCAFEBABE00000000ULL;
      Env.RunAt(Off);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(Vals[i]));
      if (i == 2) {
        REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
        GradHost = Env.Find(Env.RIP(Off));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 2) REX.W 0xC7 /0 mov rax, imm32 (sign-extends negative imm32 to 64 bits)
  {
    constexpr size_t Off = 0x120;
    Env.WriteBytes(Off, {0x48, 0xC7, 0xC0, 0, 0, 0, 0, 0xC3});
    const std::array<int32_t, 4> Vals {1, 2, static_cast<int32_t>(0x8000ABCDU), 0x7FFF1234};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Vals.size(); ++i) {
      Env.WriteI32(Off + 3, Vals[i]);
      Env.RunAt(Off);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<int64_t>(Vals[i])));
      if (i == 2) {
        REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
        GradHost = Env.Find(Env.RIP(Off));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 3) 0xC7 /0 memory destinations: dword [rdi] and qword [rdi]
  {
    constexpr size_t Off32 = 0x140;
    Env.WriteBytes(Off32, {0xC7, 0x07, 0, 0, 0, 0, 0xC3});
    const std::array<uint32_t, 4> Vals {0x10U, 0x20U, 0x800055AAU, 0xFEDCBA98U};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Vals.size(); ++i) {
      *MemSlot = 0x1122334455667788ULL;
      Env.WriteU32(Off32 + 2, Vals[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(MemSlot);
      Env.RunAt(Off32);
      CHECK(*MemSlot == (0x1122334400000000ULL | Vals[i]));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off32));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off32)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t Off64 = 0x160;
    Env.WriteBytes(Off64, {0x48, 0xC7, 0x07, 0, 0, 0, 0, 0xC3});
    for (size_t i = 0; i < Vals.size(); ++i) {
      *MemSlot = 0;
      Env.WriteU32(Off64 + 3, Vals[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(MemSlot);
      Env.RunAt(Off64);
      CHECK(*MemSlot == static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Vals[i]))));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off64));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off64)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 4) REX.W 0x81 /0..7 (ADD/OR/ADC/SBB/AND/SUB/XOR/CMP) on RAX with negative & positive imm32
  for (uint8_t RegOp = 0; RegOp < 8; ++RegOp) {
    const size_t Off = 0x200 + RegOp * 0x20;
    // stc (for ADC/SBB carry-in=1 when RSI!=0; clc otherwise -> test rsi, rsi; jz +1; stc)
    // Simpler: clc (F8) or stc (F9) controlled via byte 0? No, keep byte 0 immutable!
    // Use: bt rsi, 0 (48 0F BA E6 00) to set CF = rsi & 1; then 48 81 (0xC0 | RegOp<<3) imm32; pushfq; pop rdx; ret
    Env.WriteBytes(Off, {0x48, 0x0F, 0xBA, 0xE6, 0x00, 0x48, 0x81, static_cast<uint8_t>(0xC0 | (RegOp << 3)), 0, 0, 0, 0, 0x9C, 0x5A, 0xC3});
    const std::array<int32_t, 5> Imms {1, 2, -4095, static_cast<int32_t>(0x80000005U), 0x12345678};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Imms.size(); ++i) {
      Env.WriteI32(Off + 8, Imms[i]);
      const uint64_t InA = 0x00000002'00000100ULL;
      const uint64_t CFIn = (i & 1U);
      const uint64_t Imm64 = static_cast<uint64_t>(static_cast<int64_t>(Imms[i]));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = InA;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = CFIn;
      Env.RunAt(Off);

      uint64_t Expected = InA;
      switch (RegOp) {
      case 0: Expected = InA + Imm64; break;          // ADD
      case 1: Expected = InA | Imm64; break;          // OR
      case 2: Expected = InA + Imm64 + CFIn; break;   // ADC
      case 3: Expected = InA - Imm64 - CFIn; break;   // SBB
      case 4: Expected = InA & Imm64; break;          // AND
      case 5: Expected = InA - Imm64; break;          // SUB
      case 6: Expected = InA ^ Imm64; break;          // XOR
      case 7: Expected = InA; break;                  // CMP (RAX unchanged)
      }
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected);
      if (RegOp == 7) {
        // Verify CMP ZF and CF
        const uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
        CHECK(((Flags >> 6) & 1ULL) == (InA == Imm64 ? 1ULL : 0ULL));
        CHECK((Flags & 1ULL) == (InA < Imm64 ? 1ULL : 0ULL));
      }

      if (i == 2) {
        REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
        GradHost = Env.Find(Env.RIP(Off));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 5) 32-bit 0x81 /0 (add eax, imm32 zero-extends upper 32b) + memory 48 81 07 (add qword [rdi], imm32)
  {
    constexpr size_t Off = 0x320;
    Env.WriteBytes(Off, {0x81, 0xC0, 0, 0, 0, 0, 0xC3});
    const std::array<uint32_t, 4> Vals {1U, 2U, 0x80000010U, 0x00000020U};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Vals.size(); ++i) {
      Env.WriteU32(Off + 2, Vals[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEADBEEF00000005ULL;
      Env.RunAt(Off);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == static_cast<uint64_t>(static_cast<uint32_t>(5U + Vals[i])));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t OffMem = 0x340;
    Env.WriteBytes(OffMem, {0x48, 0x81, 0x07, 0, 0, 0, 0, 0xC3});
    const std::array<int32_t, 4> MemVals {10, 20, -50, -1000};
    for (size_t i = 0; i < MemVals.size(); ++i) {
      *MemSlot = 0x100000000ULL;
      Env.WriteI32(OffMem + 3, MemVals[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(MemSlot);
      Env.RunAt(OffMem);
      CHECK(*MemSlot == (0x100000000ULL + static_cast<uint64_t>(static_cast<int64_t>(MemVals[i]))));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(OffMem));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(OffMem)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 6) LOCK 0x81 /0 (F0 81 07 imm32: lock add dword [rdi], imm32) must NOT become LiteralLiveSMC.
  {
    constexpr size_t LockOff = 0x360;
    Env.WriteBytes(LockOff, {0xF0, 0x81, 0x07, 0, 0, 0, 0, 0xC3});
    const std::array<uint32_t, 4> LockVals {1U, 2U, 3U, 4U};
    uintptr_t PrevHost = 0;
    for (size_t i = 0; i < LockVals.size(); ++i) {
      *MemSlot = 100;
      Env.WriteU32(LockOff + 3, LockVals[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(MemSlot);
      Env.RunAt(LockOff);
      CHECK(*MemSlot == 100 + LockVals[i]);
      const uintptr_t CurHost = Env.Find(Env.RIP(LockOff));
      CHECK(CurHost != PrevHost);
      PrevHost = CurHost;
    }
    // Check decoded ValidateSize equals full InstSize (7 bytes) even after hot mutation.
    REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(LockOff)));
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.RIP(LockOff), 64, false, false);
    Env.Thread->FrontendDecoder->DecodeLoop(reinterpret_cast<const uint8_t*>(Env.RIP(LockOff)), 0);
    const auto* Decoded = Env.Thread->FrontendDecoder->GetDecodedBlockInfo();
    REQUIRE(Decoded != nullptr);
    CHECK_FALSE(Decoded->HasLiveSMCCandidate);
    CHECK(Decoded->Blocks[0].DecodedInstructions[0].ValidateSize == Decoded->Blocks[0].DecodedInstructions[0].InstSize);
  }
}

TEST_CASE("InlineSMCChecks - SMCVariants reuses 4 toggling opcode states with zero recompiles and preserves InlineSMC/Used==0") {
  LiveSMCExecEnv Env;
  constexpr size_t Off = 0x100;
  // 4 distinct non-immediate opcode variants at the exact same RIP:
  // 0: add eax, ecx; ret (01 C8 C3)
  // 1: sub eax, ecx; ret (29 C8 C3)
  // 2: xor eax, ecx; ret (31 C8 C3)
  // 3: or  eax, ecx; ret (09 C8 C3)
  const std::array<uint8_t, 4> Ops {0x01, 0x29, 0x31, 0x09};
  const std::array<uint64_t, 4> Expected {0x30 + 0x15, 0x30 - 0x15, 0x30 ^ 0x15, 0x30 | 0x15};
  std::array<uintptr_t, 4> CompiledHosts {};

  // Warm all 4 states once (each compiles a fresh variant and parks the previous one).
  for (size_t s = 0; s < 4; ++s) {
    Env.WriteBytes(Off, {Ops[s], 0xC8, 0xC3});
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x30;
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 0x15;
    Env.RunAt(Off);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[s]);
    CompiledHosts[s] = Env.Find(Env.RIP(Off));
    REQUIRE(CompiledHosts[s] != 0);
  }

  const size_t InvalBeforeToggle = Env.SyscallHandler.BlockInvalidations;

  // Toggle repeatedly across all 4 states: every toggle must reactivate the parked variant in place
  // with ZERO new invalidations and ZERO recompilations!
  for (int Round = 0; Round < 3; ++Round) {
    for (size_t s = 0; s < 4; ++s) {
      Env.WriteBytes(Off, {Ops[s], 0xC8, 0xC3});
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x30;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RCX] = 0x15;
      Env.RunAt(Off);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[s]);
      CHECK(Env.Find(Env.RIP(Off)) == CompiledHosts[s]);
      CHECK(Env.SyscallHandler.BlockInvalidations == InvalBeforeToggle);

      // Mandatory Fix 1 check: reactivated variant MUST stay BlockOrigin::InlineSMC with Used == 0.
      auto* Shared = Env.Thread->LookupCache->Shared;
      {
        auto RLk = Shared->AcquireReadLock();
        const auto* Entry = Shared->FindBlock(Env.RIP(Off), RLk);
        REQUIRE(Entry != nullptr);
        CHECK(Entry->Used == 0);
        auto RecIt = Shared->Blocks.find(Entry->BlockBegin);
        REQUIRE(RecIt != Shared->Blocks.end());
        CHECK(RecIt->second.Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);
      }
    }
  }

  // Verify SurvivorSearch excludes the reactivated InlineSMC variant.
  FEXCore::GuestToHostMap::SurvivorSearch Search {*Env.Thread->LookupCache->Shared, 0x10000};
  Search.Run([](auto&& Step) { return Step(); });
  CHECK(Search.NumFound() == 0);
}

TEST_CASE("InlineSMCChecks - ReuseRetiredBlock validates retired InlineSMC live bytes and skips mutated blocks") {
  LiveSMCExecEnv Env;
  constexpr size_t OffA = 0x100;
  constexpr size_t OffB = 0x140;
  constexpr size_t OffC = 0x180;

  // Two distinct single-entry InlineSMC functions (recorded ValidateSpans): mov eax, imm32; ret
  Env.WriteBytes(OffA, {0xB8, 0x11, 0x00, 0x00, 0x00, 0xC3});
  Env.WriteBytes(OffB, {0xB8, 0x22, 0x00, 0x00, 0x00, 0xC3});
  // Multi-block InlineSMC function (empty ValidateSpans): test edi, edi; jz +6; mov eax, 0x33; ret; mov eax, 0x44; ret
  Env.WriteBytes(OffC, {0x85, 0xFF, 0x74, 0x06, 0xB8, 0x33, 0x00, 0x00, 0x00, 0xC3, 0xB8, 0x44, 0x00, 0x00, 0x00, 0xC3});

  Env.RunAt(OffA);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x11);
  Env.RunAt(OffB);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x22);
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
  Env.RunAt(OffC);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x33);

  // Confirm OffC compiled as a span-less multi-block InlineSMC unit while OffA/OffB recorded spans.
  {
    auto* Shared = Env.Thread->LookupCache->Shared;
    auto RLk = Shared->AcquireReadLock();
    const auto* EntryC = Shared->FindBlock(Env.RIP(OffC), RLk);
    REQUIRE(EntryC != nullptr);
    auto RecC = Shared->Blocks.find(EntryC->BlockBegin);
    REQUIRE(RecC != Shared->Blocks.end());
    CHECK(RecC->second.Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);
    CHECK(RecC->second.ValidateSpans.empty());
  }

  // Retire generation 1 into ReuseSource and move Thread onto the fresh generation 2 buffer.
  const auto OldBuffer = Env.Impl()->GetLatest();
  (void)Env.Impl()->StartLargerCodeBuffer(OldBuffer);
  Env.Impl()->RetireOldCodeBuffers();
  REQUIRE(Env.Impl()->GetLatest() != OldBuffer);
  {
    std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
    Env.Thread->CPUBackend->UpdateCodeBuffer();
  }
  const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
  Env.Thread->LookupCache->AddBlockMapping(Env.Thread, LiveSMCExecEnv::SentinelStopRIP, {},
                                           reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  REQUIRE(Env.Find(Env.RIP(OffA)) == 0);
  REQUIRE(Env.Find(Env.RIP(OffB)) == 0);
  REQUIRE(Env.Find(Env.RIP(OffC)) == 0);

  // Mutate OffA before reuse; leave OffB (spanned) and OffC (span-less multi-block) untouched.
  Env.WriteU32(OffA + 1, 0x99U);

  {
    std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
    // Stale retired InlineSMC block at OffA must NOT be copied into the new CodeBuffer.
    CHECK(Env.Impl()->ReuseRetiredBlock(Env.Thread, Env.RIP(OffA)) == 0);
    // Unmodified spanned retired InlineSMC block at OffB MUST still be reused cleanly.
    const uintptr_t ReusedB = Env.Impl()->ReuseRetiredBlock(Env.Thread, Env.RIP(OffB));
    CHECK(ReusedB != 0);
    // Unmodified span-less multi-block retired InlineSMC unit at OffC MUST also be reused cleanly.
    const uintptr_t ReusedC = Env.Impl()->ReuseRetiredBlock(Env.Thread, Env.RIP(OffC));
    CHECK(ReusedC != 0);
  }

  CHECK(Env.Find(Env.RIP(OffA)) == 0);
  CHECK(Env.Find(Env.RIP(OffB)) != 0);
  CHECK(Env.Find(Env.RIP(OffC)) != 0);
  {
    auto* Shared = Env.Thread->LookupCache->Shared;
    auto RLk = Shared->AcquireReadLock();
    const auto* EntryB = Shared->FindBlock(Env.RIP(OffB), RLk);
    REQUIRE(EntryB != nullptr);
    CHECK(EntryB->Used == 0);
    auto RecB = Shared->Blocks.find(EntryB->BlockBegin);
    REQUIRE(RecB != Shared->Blocks.end());
    CHECK(RecB->second.Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);

    const auto* EntryC = Shared->FindBlock(Env.RIP(OffC), RLk);
    REQUIRE(EntryC != nullptr);
    CHECK(EntryC->Used == 0);
    auto RecC = Shared->Blocks.find(EntryC->BlockBegin);
    REQUIRE(RecC != Shared->Blocks.end());
    CHECK(RecC->second.Origin == FEXCore::GuestToHostMap::BlockOrigin::InlineSMC);
    CHECK(RecC->second.ValidateSpans.empty());
  }

  // Running OffA compiles the live bytes directly with ZERO wasted ValidateCode failure / invalidation;
  // running OffB and OffC execute the reused retired blocks cleanly.
  const size_t InvalsBefore = Env.SyscallHandler.BlockInvalidations;
  Env.RunAt(OffA);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x99);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalsBefore);

  Env.RunAt(OffB);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x22);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalsBefore);

  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
  Env.RunAt(OffC);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x33);
  Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 0;
  Env.RunAt(OffC);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x44);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalsBefore);
}

TEST_CASE("InlineSMCChecks - TryInvalidateInlineSMCBlockLocal runs under shared lock and sibling thread recovers cleanly") {
  LiveSMCExecEnv Env;
  constexpr size_t OffA = 0x100;
  constexpr size_t OffB = 0x140;

  // Create a second thread sharing the same Context and CodeBuffer to test concurrent L1/L2 recovery.
  auto* Thread2 = Env.CTX->CreateThread();
  auto* Frame2 = Thread2->CurrentFrame;
  Frame2->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &Env.GDT[0];
  Frame2->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &Env.GDT[0];
  Frame2->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
  Frame2->State.cs_cached = Env.Thread->CurrentFrame->State.cs_cached;
  void* CallRetStack2 = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(CallRetStack2 != MAP_FAILED);
  Thread2->CallRetStackBase = CallRetStack2;
  const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
  Thread2->LookupCache->AddBlockMapping(Thread2, LiveSMCExecEnv::SentinelStopRIP, {},
                                        reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));

  auto RunOnThread = [&](FEXCore::Core::InternalThreadState* T, size_t Offset, uint64_t StackAddr) {
    auto* F = T->CurrentFrame;
    *reinterpret_cast<uint64_t*>(StackAddr) = LiveSMCExecEnv::SentinelStopRIP;
    F->State.gregs[FEXCore::X86State::REG_RSP] = StackAddr;
    F->State.callret_sp = reinterpret_cast<uint64_t>(T->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
    F->State.rip = Env.RIP(Offset);
    Env.CTX->ExecuteThread(T);
  };

  Env.WriteBytes(OffA, {0xB8, 0x31, 0x00, 0x00, 0x00, 0xC3});
  Env.WriteBytes(OffB, {0xB8, 0x42, 0x00, 0x00, 0x00, 0xC3});

  // Both Thread1 and Thread2 execute and cache HostA (and Thread1 caches sibling HostB on the same page).
  Env.RunAt(OffA);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x31);
  Env.RunAt(OffB);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x42);
  RunOnThread(Thread2, OffA, Env.StackTop() - 0x400);
  CHECK(Frame2->State.gregs[FEXCore::X86State::REG_RAX] == 0x31);

  const uintptr_t HostA = Env.Find(Env.RIP(OffA));
  const uintptr_t HostB = Env.Find(Env.RIP(OffB));
  REQUIRE(HostA != 0);
  REQUIRE(HostB != 0);
  uint64_t BlockBeginA = 0;
  {
    auto RLk = Env.Thread->LookupCache->Shared->AcquireReadLock();
    const auto* EntryA = Env.Thread->LookupCache->Shared->FindBlock(Env.RIP(OffA), RLk);
    REQUIRE(EntryA != nullptr);
    BlockBeginA = EntryA->BlockBegin;
  }
  REQUIRE(BlockBeginA != 0);

  // Mutate OffA's guest bytes, then hold shared_lock(CodeInvalidationMutex) on a concurrent helper thread
  // while invoking TryInvalidateInlineSMCBlockLocal on Thread1. Any attempt to take exclusive
  // CodeInvalidationMutex would deadlock against the helper thread's held shared_lock.
  Env.WriteU32(OffA + 1, 0x77U);

  std::latch SharedHeld {1};
  std::latch ReleaseShared {1};
  std::thread SharedLockHolder([&]() {
    std::shared_lock SharedLk(Env.CTX->GetCodeInvalidationMutex());
    SharedHeld.count_down();
    ReleaseShared.wait();
  });
  SharedHeld.wait();

  const bool FastInvalidated = Env.CTX->TryInvalidateInlineSMCBlockLocal(Env.Thread, Env.RIP(OffA), Env.RIP(OffA), BlockBeginA);
  ReleaseShared.count_down();
  SharedLockHolder.join();

  CHECK(FastInvalidated);
  CHECK(Env.Find(Env.RIP(OffA)) == 0);
  CHECK(Env.Thread->LookupCache->LookupL1(Env.RIP(OffA)) == 0);
  CHECK(Env.Find(Env.RIP(OffB)) == HostB);
  CHECK(Env.Thread->LookupCache->Shared->TotalSMCVariantsAtomic.load(std::memory_order_acquire) >= 1);

  // Thread1 compiles and runs the mutated code at OffA.
  const size_t InvalsBefore = Env.SyscallHandler.BlockInvalidations;
  Env.RunAt(OffA);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x77);
  const uintptr_t NewHostA = Env.Find(Env.RIP(OffA));
  REQUIRE(NewHostA != 0);
  CHECK(NewHostA != HostA);

  // Thread2 still had stale HostA in its own L1/L2 cache; entering it triggers ValidateCode failure ->
  // TryReuseLiveOrVariantSMC adopts NewHostA under shared_lock with ZERO exclusive BlockInvalidations!
  CHECK(Thread2->LookupCache->LookupL1(Env.RIP(OffA)) == HostA);
  RunOnThread(Thread2, OffA, Env.StackTop() - 0x400);
  CHECK(Frame2->State.gregs[FEXCore::X86State::REG_RAX] == 0x77);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalsBefore);
  CHECK(Thread2->LookupCache->LookupL1(Env.RIP(OffA)) == NewHostA);

  Thread2->CallRetStackBase = nullptr;
  Env.CTX->DestroyThread(Thread2);
  FEXCore::Allocator::munmap(CallRetStack2, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
}

TEST_CASE("InlineSMCChecks - acquire one live field before validating its instruction") {
  using namespace FEXCore::IR;
  LiveSMCExecEnv Env;
  // Ordinary guest data loads can be relaxed here. Code fields still need an explicit acquire.
  Env.CTX->SetHardwareTSOSupport(true);

  constexpr size_t Off = 0x100;
  Env.MarkHot(Off);
  auto Check = [&](std::initializer_list<uint8_t> Bytes, uint8_t Width, bool RMW = false) {
    CAPTURE(Bytes);
    const auto RIP = Env.RIP(Off);
    const bool Aligned = (RIP + 1 + Bytes.size() - Width) % Width == 0;
    Env.WriteBytes(Off, {0x90}); // A preceding check must not absorb the live instruction.
    Env.WriteBytes(Off + 1, Bytes);
    Env.WriteBytes(Off + 1 + Bytes.size(), {0xC3});
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, RIP, 0);
    auto Result = Env.Impl()->GenerateIR(Env.Thread, RIP, false, 0);
    REQUIRE(Result.IRView.has_value());
    REQUIRE(Result.UsedLiveSMC);
    const auto& IR = *Result.IRView;
    unsigned FieldLoads = 0, Acquires = 0, Checks = 0, DataLoads = 0, Stores = 0;
    for (auto [Block, Header] : IR.GetBlocks()) {
      for (auto [Node, Op] : IR.GetCode(Block)) {
        if (Op->Op == OP_VALIDATECODE) {
          const auto* Validate = Op->C<IROp_ValidateCode>();
          if (Validate->GuestEntryOffset > 1) {
            break; // RET
          }
          if (Validate->GuestEntryOffset == 1) {
            CHECK(Acquires == 1);
            CHECK(Validate->CodeLength == Bytes.size() - Width);
            ++Checks;
          }
        } else if (Op->Op == OP_LOADMEMTSO || Op->Op == OP_LOADMEM || Op->Op == OP_LOADMEMSIGNED) {
          if (Checks) {
            ++DataLoads;
            continue;
          }
          // The optimizer can fold the displacement's sign extension into the unaligned load.
          const auto LoadSize = Op->Op == OP_LOADMEMSIGNED ? Op->C<IROp_LoadMemSigned>()->LoadSize : Op->Size;
          CHECK(LoadSize == SizeToOpSize(Width));
          CHECK((Op->Op == OP_LOADMEMTSO) == Aligned);
          ++FieldLoads;
          Acquires += Op->Op == OP_LOADMEMTSO;
        } else if (Op->Op == OP_FENCE) {
          CHECK(FieldLoads == 1);
          CHECK(Checks == 0);
          CHECK(Op->C<IROp_Fence>()->Fence == FenceType::Load);
          ++Acquires;
        } else if (Op->Op == OP_STOREMEM) {
          CHECK(Checks == 1);
          ++Stores;
        }
      }
      break; // Only the entry block contains the instruction under test.
    }
    Env.Thread->OpDispatcher->DelayedDisownBuffer();
    CHECK(FieldLoads == 1);
    CHECK(Acquires == 1);
    CHECK(Checks == 1);
    CHECK(DataLoads == (RMW ? 1 : 0));
    CHECK(Stores == (RMW ? 1 : 0));
  };

  SECTION("immediates and relative branches") {
    Check({0x6A, 1}, 1);                            // push imm8
    Check({0x68, 1, 0, 0, 0}, 4);                   // push imm32
    Check({0xE8, 1, 0, 0, 0}, 4);                   // call rel32
    Check({0xE9, 1, 0, 0, 0}, 4);                   // jmp rel32
    Check({0xEB, 1}, 1);                            // jmp rel8
    Check({0x0F, 0x85, 1, 0, 0, 0}, 4);             // jne rel32
    Check({0x75, 0x10}, 1);                         // jne rel8
    Check({0x80, 0xC0, 1}, 1);                      // add al, imm8
    Check({0x83, 0xC0, 1}, 1);                      // add eax, imm8
    Check({0x04, 1}, 1);                            // add al, imm8
    Check({0x05, 1, 0, 0, 0}, 4);                   // add eax, imm32
    Check({0xA8, 1}, 1);                            // test al, imm8
    Check({0xA9, 1, 0, 0, 0}, 4);                   // test eax, imm32
    Check({0xF6, 0xC0, 1}, 1);                      // test al, imm8
    Check({0xF7, 0xC0, 1, 0, 0, 0}, 4);             // test eax, imm32
    Check({0x81, 0xC0, 1, 0, 0, 0}, 4);             // add eax, imm32
    Check({0xC7, 0xC0, 1, 0, 0, 0}, 4);             // mov eax, imm32
    Check({0xB0, 1}, 1);                            // mov al, imm8
    Check({0xC6, 0xC0, 1}, 1);                      // mov al, imm8
    Check({0x6B, 0xC0, 1}, 1);                      // imul eax, eax, imm8
    Check({0x69, 0xC0, 1, 0, 0, 0}, 4);             // imul eax, eax, imm32
    Check({0x48, 0xB8, 1, 0, 0, 0, 0, 0, 0, 0}, 8); // mov rax, imm64
  }
  SECTION("read-modify-write uses the same displacement for the load and store") {
    Check({0x01, 0x83, 0, 1, 0, 0}, 4, true);       // add [rbx+disp32], eax
    Check({0x01, 0x43, 8}, 1, true);                // add [rbx+disp8], eax
    Check({0x01, 0x84, 0x8B, 0, 1, 0, 0}, 4, true); // add [rbx+rcx*4+disp32], eax
    Check({0x01, 0x44, 0x8B, 8}, 1, true);          // add [rbx+rcx*4+disp8], eax
    Check({0x01, 0x05, 0, 1, 0, 0}, 4, true);       // add [rip+disp32], eax
  }
}

TEST_CASE("InlineSMCChecks - adjacent live instructions keep separate values and addresses") {
  LiveSMCExecEnv Env;
  constexpr size_t Off = 0x100;
  Env.MarkHot(Off);
  // add eax, 1; add [rbx+disp32], eax; add [rbx+disp8], eax; ret
  Env.WriteBytes(Off, {0x83, 0xC0, 1, 0x01, 0x83, 0, 1, 0, 0, 0x01, 0x43, 4, 0xC3});
  auto* Data = reinterpret_cast<uint32_t*>(Env.ScratchData());
  auto& Regs = Env.Thread->CurrentFrame->State.gregs;
  Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Data);
  Regs[FEXCore::X86State::REG_RAX] = 10;
  Data[0x100 / 4] = 100;
  Data[0x200 / 4] = 200;
  Env.RunAt(Off);
  CHECK(Data[0x100 / 4] == 111);
  CHECK(Data[1] == 11);
  const auto Host = Env.Find(Env.RIP(Off));
  REQUIRE(Host != 0);

  Env.Mem[Off + 2] = 2;
  Env.WriteI32(Off + 5, 0x200);
  Env.Mem[Off + 11] = 8;
  Regs[FEXCore::X86State::REG_RAX] = 10;
  Env.RunAt(Off);
  CHECK(Env.Find(Env.RIP(Off)) == Host);
  CHECK(Data[0x100 / 4] == 111);
  CHECK(Data[0x200 / 4] == 212);
  CHECK(Data[1] == 11);
  CHECK(Data[2] == 12);
}

TEST_CASE("InlineSMCChecks - full JIT buffer preserves hot RIPs until an explicit cache clear") {
  LiveSMCExecEnv Env;
  constexpr size_t Off = 0x100;
  const auto RIP = Env.RIP(Off);
  Env.MarkHot(Off);
  Env.WriteBytes(Off, {0x83, 0xC0, 1, 0xC3}); // add eax, 1; ret

  // Make the next JIT allocation fail, taking ClearCodeCache(Thread) inside the allocation retry loop.
  const auto Old = Env.Impl()->GetLatest();
  REQUIRE(Old->AtomicAllocateBuffer(Old->UsableSize() - Old->AllocatedSpaceUsed()).BufferAllocationOffset);
  Env.Impl()->CompileBlock(Env.Thread->CurrentFrame, RIP);
  const auto Next = Env.Impl()->GetLatest();
  REQUIRE(Next != Old);
  REQUIRE(Env.Find(RIP) != 0);
  CHECK(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(RIP));

  Env.CTX->ClearCodeCache(Env.Thread, false);
  CHECK(Env.Impl()->GetLatest() == Next);
  CHECK(Env.Thread->LookupCache->Shared->GetSMCMutationCount(RIP) == 0);
}

TEST_CASE("InlineSMCChecks - HotSMCMutationTracker persists LiveSMC graduation across CodeBuffer turnovers and prunes static variants") {
  LiveSMCExecEnv Env;
  constexpr size_t Off = 0x100;
  // mov eax, imm32; ret
  Env.WriteBytes(Off, {0xB8, 0, 0, 0, 0, 0xC3});

  // 1) Graduate Off in generation 1 (i == 0, 1 static; i == 2 compiles LiteralLiveSMC).
  const std::array<uint32_t, 3> WarmVals {0x11U, 0x22U, 0x33U};
  for (size_t i = 0; i < WarmVals.size(); ++i) {
    Env.WriteU32(Off + 1, WarmVals[i]);
    Env.RunAt(Off);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == WarmVals[i]);
  }
  REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
  // Obsolete parked static variants for Off must have been pruned immediately upon LiveSMC graduation.
  {
    auto RLk = Env.Thread->LookupCache->Shared->AcquireReadLock();
    CHECK_FALSE(Env.Thread->LookupCache->Shared->SMCVariants.contains(Env.RIP(Off)));
  }

  auto DoTurnover = [&]() {
    const auto OldBuffer = Env.Impl()->GetLatest();
    (void)Env.Impl()->StartLargerCodeBuffer(OldBuffer);
    Env.Impl()->RetireOldCodeBuffers();
    REQUIRE(Env.Impl()->GetLatest() != OldBuffer);
    {
      std::shared_lock lk(Env.CTX->GetCodeInvalidationMutex());
      Env.Thread->CPUBackend->UpdateCodeBuffer();
    }
    const auto SigCfg = Env.Impl()->Dispatcher->MakeSignalDelegatorConfig();
    Env.Thread->LookupCache->AddBlockMapping(Env.Thread, LiveSMCExecEnv::SentinelStopRIP, {},
                                             reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
  };

  // 2) Single CodeBuffer turnover: generation 2 reuses the graduated LiveSMC block from ReuseSource
  //    AND continues live-loading mutated immediates with ZERO invalidations!
  DoTurnover();
  CHECK(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
  const size_t InvalsGen2 = Env.SyscallHandler.BlockInvalidations;
  Env.WriteU32(Off + 1, 0x44U);
  Env.RunAt(Off);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x44U);
  const uintptr_t Gen2Host = Env.Find(Env.RIP(Off));
  REQUIRE(Gen2Host != 0);
  Env.WriteU32(Off + 1, 0x55U);
  Env.RunAt(Off);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x55U);
  CHECK(Env.Find(Env.RIP(Off)) == Gen2Host);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalsGen2);

  // 3) Double CodeBuffer turnover without touching Off in between (so ReuseSource is empty for Off):
  //    generation 4 compiles Off fresh, sees IsHotMutatedSMCRIP == true from the persistent tracker,
  //    and compiles LiteralLiveSMC IMMEDIATELY on compile #1 -> zero invalidations on mutation!
  DoTurnover();
  DoTurnover();
  REQUIRE(Env.Find(Env.RIP(Off)) == 0);
  CHECK(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));

  const size_t InvalsGen4 = Env.SyscallHandler.BlockInvalidations;
  Env.WriteU32(Off + 1, 0x66U);
  Env.RunAt(Off);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x66U);
  const uintptr_t Gen4Host = Env.Find(Env.RIP(Off));
  REQUIRE(Gen4Host != 0);

  Env.WriteU32(Off + 1, 0x77U);
  Env.RunAt(Off);
  CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0x77U);
  CHECK(Env.Find(Env.RIP(Off)) == Gen4Host);
  CHECK(Env.SyscallHandler.BlockInvalidations == InvalsGen4);

  // 4) Range invalidation (simulating munmap/mprotect) purges the persistent tracker for that page.
  Env.SyscallHandler.InvalidateGuestCodeRange(Env.Thread, Env.RIP(Off) & FEXCore::Utils::FEX_PAGE_MASK, LiveSMCExecEnv::PageSize);
  CHECK_FALSE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
}

TEST_CASE("InlineSMCChecks - expanded LiteralLiveSMC covers Jcc rel8, imm8/acc ALU, TEST, PUSH imm8, MOV8, and IMUL imm") {
  LiveSMCExecEnv Env;
  auto* MemSlot = reinterpret_cast<uint64_t*>(Env.Mem + LiveSMCExecEnv::CodePages * LiveSMCExecEnv::PageSize);

  // 1) Short Jcc rel8 (0x74 JE, 0x7A JP, 0x7B JNP) with forward + backward rel8 and RFLAGS preservation
  {
    constexpr size_t TargetA = 0x80; // mov eax, 0xA1; ret
    constexpr size_t TargetB = 0x90; // mov eax, 0xB2; ret
    constexpr size_t TargetC = 0xF0; // mov eax, 0xC3; ret
    constexpr size_t TargetD = 0x100; // mov eax, 0xD4; ret
    Env.WriteBytes(TargetA, {0xB8, 0xA1, 0, 0, 0, 0xC3});
    Env.WriteBytes(TargetB, {0xB8, 0xB2, 0, 0, 0, 0xC3});
    Env.WriteBytes(TargetC, {0xB8, 0xC3, 0, 0, 0, 0xC3});
    Env.WriteBytes(TargetD, {0xB8, 0xD4, 0, 0, 0, 0xC3});

    // At 0xB0: test edi, edi; je rel8; mov eax, 0xEE; ret
    // test edi, edi (85 FF) = 2B; je rel8 (74 xx) = 2B -> NextPC = 0xB4
    constexpr size_t StubJE = 0xB0;
    Env.WriteBytes(StubJE, {0x85, 0xFF, 0x74, 0x00, 0xB8, 0xEE, 0, 0, 0, 0xC3});
    const std::array<size_t, 4> Targets {TargetA, TargetB, TargetC, TargetD};
    const std::array<uint64_t, 4> Expected {0xA1, 0xB2, 0xC3, 0xD4};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Targets.size(); ++i) {
      const auto Rel8 = static_cast<int8_t>(static_cast<intptr_t>(Targets[i]) - static_cast<intptr_t>(StubJE + 4));
      Env.Mem[StubJE + 3] = static_cast<uint8_t>(Rel8);
      // Taken path (edi == 0 -> ZF == 1)
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 0;
      Env.RunAt(StubJE);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[i]);
      // Not-taken path (edi == 1 -> ZF == 0)
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 1;
      Env.RunAt(StubJE);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xEE);

      if (i == 2) {
        REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(StubJE)));
        GradHost = Env.Find(Env.RIP(StubJE));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubJE)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    // JP rel8 (0x7A): test dil, dil (40 84 FF -> 3B); jp rel8 (7A xx -> 2B); mov eax, 0xFF; ret
    constexpr size_t StubJP = 0xD0;
    Env.WriteBytes(StubJP, {0x40, 0x84, 0xFF, 0x7A, 0x00, 0xB8, 0xFF, 0, 0, 0, 0xC3});
    for (size_t i = 0; i < Targets.size(); ++i) {
      const auto Rel8 = static_cast<int8_t>(static_cast<intptr_t>(Targets[i]) - static_cast<intptr_t>(StubJP + 5));
      Env.Mem[StubJP + 4] = static_cast<uint8_t>(Rel8);
      // 0x03 has even parity (2 set bits) -> JP taken
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 0x03;
      Env.RunAt(StubJP);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[i]);
      // 0x01 has odd parity (1 set bit) -> JP not taken
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 0x01;
      Env.RunAt(StubJP);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == 0xFF);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubJP));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubJP)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 2) REX.W 0x83 /0..7 (ADD/OR/ADC/SBB/AND/SUB/XOR/CMP r64, sign-extended imm8)
  for (uint8_t RegOp = 0; RegOp < 8; ++RegOp) {
    const size_t Off = 0x200 + RegOp * 0x20;
    // bt rsi, 0 (48 0F BA E6 00); 48 83 (0xC0 | RegOp<<3) imm8; pushfq; pop rdx; ret
    Env.WriteBytes(Off, {0x48, 0x0F, 0xBA, 0xE6, 0x00, 0x48, 0x83, static_cast<uint8_t>(0xC0 | (RegOp << 3)), 0, 0x9C, 0x5A, 0xC3});
    const std::array<int8_t, 5> Imms {1, 2, -1, -120, 42};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Imms.size(); ++i) {
      Env.Mem[Off + 8] = static_cast<uint8_t>(Imms[i]);
      const uint64_t InA = 0x00000002'00000100ULL;
      const uint64_t CFIn = (i & 1U);
      const uint64_t Imm64 = static_cast<uint64_t>(static_cast<int64_t>(Imms[i]));
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = InA;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = CFIn;
      Env.RunAt(Off);

      uint64_t Expected = InA;
      switch (RegOp) {
      case 0: Expected = InA + Imm64; break;
      case 1: Expected = InA | Imm64; break;
      case 2: Expected = InA + Imm64 + CFIn; break;
      case 3: Expected = InA - Imm64 - CFIn; break;
      case 4: Expected = InA & Imm64; break;
      case 5: Expected = InA - Imm64; break;
      case 6: Expected = InA ^ Imm64; break;
      case 7: Expected = InA; break;
      }
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected);
      if (RegOp == 7) {
        const uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
        CHECK(((Flags >> 6) & 1ULL) == (InA == Imm64 ? 1ULL : 0ULL));
        CHECK((Flags & 1ULL) == (InA < Imm64 ? 1ULL : 0ULL));
      }
      if (i == 2) {
        REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));
        GradHost = Env.Find(Env.RIP(Off));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 3) 0x80 /0 (add al, imm8) + 0x05 (add rax, imm32) + 0x3C (cmp al, imm8)
  {
    constexpr size_t Off80 = 0x320;
    Env.WriteBytes(Off80, {0x80, 0xC0, 0, 0xC3}); // add al, imm8; ret
    const std::array<uint8_t, 4> Vals8 {1, 2, 0xF0, 0x7F};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Vals8.size(); ++i) {
      Env.Mem[Off80 + 2] = Vals8[i];
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x1122334455667710ULL;
      Env.RunAt(Off80);
      const uint8_t ExpectedLo = static_cast<uint8_t>(0x10U + Vals8[i]);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (0x1122334455667700ULL | ExpectedLo));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off80));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off80)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t Off05 = 0x340;
    Env.WriteBytes(Off05, {0x48, 0x05, 0, 0, 0, 0, 0xC3}); // add rax, imm32; ret
    const std::array<int32_t, 4> Vals32 {1, 2, -100, 0x123456};
    for (size_t i = 0; i < Vals32.size(); ++i) {
      Env.WriteI32(Off05 + 2, Vals32[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x2'0000'0000ULL;
      Env.RunAt(Off05);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] ==
            (0x2'0000'0000ULL + static_cast<uint64_t>(static_cast<int64_t>(Vals32[i]))));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off05));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off05)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t Off3C = 0x360;
    Env.WriteBytes(Off3C, {0x3C, 0, 0x9C, 0x5A, 0xC3}); // cmp al, imm8; pushfq; pop rdx; ret
    const std::array<uint8_t, 4> CmpVals {0x10, 0x20, 0x42, 0x99};
    for (size_t i = 0; i < CmpVals.size(); ++i) {
      Env.Mem[Off3C + 1] = CmpVals[i];
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x42;
      Env.RunAt(Off3C);
      const uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
      CHECK(((Flags >> 6) & 1ULL) == (CmpVals[i] == 0x42 ? 1ULL : 0ULL));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off3C));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off3C)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 4) TEST imm: 0xA8 (test al, imm8), 0xA9 (test rax, imm32), 0xF6 /0 (test bl, imm8), 0xF7 /0 (test rbx, imm32)
  {
    constexpr size_t OffA8 = 0x380;
    Env.WriteBytes(OffA8, {0xA8, 0, 0x9C, 0x5A, 0xC3});
    constexpr size_t OffF7 = 0x3A0;
    Env.WriteBytes(OffF7, {0x48, 0xF7, 0xC3, 0, 0, 0, 0, 0x9C, 0x5A, 0xC3}); // test rbx, imm32; pushfq; pop rdx; ret

    const std::array<uint8_t, 4> Masks8 {0x01, 0x02, 0x04, 0x80};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Masks8.size(); ++i) {
      Env.Mem[OffA8 + 1] = Masks8[i];
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0x84;
      Env.RunAt(OffA8);
      const uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
      CHECK(((Flags >> 6) & 1ULL) == ((0x84U & Masks8[i]) == 0 ? 1ULL : 0ULL));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(OffA8));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(OffA8)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    const std::array<int32_t, 4> Masks32 {0x01, 0x02, static_cast<int32_t>(0x80000000U), 0x10};
    for (size_t i = 0; i < Masks32.size(); ++i) {
      Env.WriteI32(OffF7 + 3, Masks32[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RBX] = 0x1'0000'0010ULL;
      Env.RunAt(OffF7);
      const uint64_t Flags = Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDX];
      const uint64_t Res = 0x1'0000'0010ULL & static_cast<uint64_t>(static_cast<int64_t>(Masks32[i]));
      CHECK(((Flags >> 6) & 1ULL) == (Res == 0 ? 1ULL : 0ULL));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(OffF7));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(OffF7)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 5) PUSH imm8 (0x6A), MOV r8, imm8 (0xB0), MOV byte [rdi], imm8 (0xC6 /0), IMUL imm32/imm8 (0x69 / 0x6B)
  {
    constexpr size_t OffPush = 0x3C0;
    Env.WriteBytes(OffPush, {0x6A, 0, 0x58, 0xC3}); // push imm8; pop rax; ret
    const std::array<int8_t, 4> PushVals {1, 2, -5, 127};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < PushVals.size(); ++i) {
      Env.Mem[OffPush + 1] = static_cast<uint8_t>(PushVals[i]);
      Env.RunAt(OffPush);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] ==
            static_cast<uint64_t>(static_cast<int64_t>(PushVals[i])));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(OffPush));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(OffPush)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t OffMov8 = 0x3E0;
    Env.WriteBytes(OffMov8, {0xB0, 0, 0xC3}); // mov al, imm8; ret
    const std::array<uint8_t, 4> Mov8Vals {0x11, 0x22, 0xAB, 0xFE};
    for (size_t i = 0; i < Mov8Vals.size(); ++i) {
      Env.Mem[OffMov8 + 1] = Mov8Vals[i];
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xCAFEBABE12345600ULL;
      Env.RunAt(OffMov8);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == (0xCAFEBABE12345600ULL | Mov8Vals[i]));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(OffMov8));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(OffMov8)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t OffC6 = 0x400;
    Env.WriteBytes(OffC6, {0xC6, 0x07, 0, 0xC3}); // mov byte [rdi], imm8; ret
    for (size_t i = 0; i < Mov8Vals.size(); ++i) {
      *MemSlot = 0x1122334455667700ULL;
      Env.Mem[OffC6 + 2] = Mov8Vals[i];
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(MemSlot);
      Env.RunAt(OffC6);
      CHECK(*MemSlot == (0x1122334455667700ULL | Mov8Vals[i]));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(OffC6));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(OffC6)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t Off69 = 0x420;
    Env.WriteBytes(Off69, {0x48, 0x69, 0xC7, 0, 0, 0, 0, 0xC3}); // imul rax, rdi, imm32; ret
    const std::array<int32_t, 4> Mul32 {3, 5, -7, 1000};
    for (size_t i = 0; i < Mul32.size(); ++i) {
      Env.WriteI32(Off69 + 3, Mul32[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 11;
      Env.RunAt(Off69);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] ==
            static_cast<uint64_t>(11LL * static_cast<int64_t>(Mul32[i])));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off69));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off69)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    constexpr size_t Off6B = 0x440;
    Env.WriteBytes(Off6B, {0x48, 0x6B, 0xC7, 0, 0xC3}); // imul rax, rdi, imm8; ret
    const std::array<int8_t, 4> Mul8 {2, 4, -9, 13};
    for (size_t i = 0; i < Mul8.size(); ++i) {
      Env.Mem[Off6B + 3] = static_cast<uint8_t>(Mul8[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = 7;
      Env.RunAt(Off6B);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] ==
            static_cast<uint64_t>(7LL * static_cast<int64_t>(Mul8[i])));
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(Off6B));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(Off6B)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    // LOCK 0x83 /0 (F0 83 07 imm8: lock add dword [rdi], imm8) must NOT graduate to LiteralLiveSMC.
    constexpr size_t OffLock83 = 0x460;
    Env.WriteBytes(OffLock83, {0xF0, 0x83, 0x07, 0, 0xC3});
    uintptr_t PrevHost = 0;
    for (uint8_t v = 1; v <= 4; ++v) {
      *MemSlot = 50;
      Env.Mem[OffLock83 + 3] = v;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = reinterpret_cast<uint64_t>(MemSlot);
      Env.RunAt(OffLock83);
      CHECK(*MemSlot == 50U + v);
      const uintptr_t CurHost = Env.Find(Env.RIP(OffLock83));
      CHECK(CurHost != PrevHost);
      PrevHost = CurHost;
    }
  }
}

TEST_CASE("InlineSMCChecks - LiveSMCDisp covers RIP-relative JMP/CALL/LEA/MOV, GPRIndirect disp8/disp32, and SIB displacements") {
  LiveSMCExecEnv Env;
  auto* DataBase = Env.Mem + LiveSMCExecEnv::CodePages * LiveSMCExecEnv::PageSize;

  // Prepare 4 target functions on code page 1 (offsets 0x1000..0x1030) and a pointer table on data page.
  constexpr size_t FnBase = 0x1000;
  const std::array<uint32_t, 4> FnVals {0x1111U, 0x2222U, 0x3333U, 0x4444U};
  auto* PtrTable = reinterpret_cast<uint64_t*>(DataBase + 0x100);
  for (size_t i = 0; i < 4; ++i) {
    const size_t FnOff = FnBase + i * 0x10;
    Env.WriteBytes(FnOff, {0xB8, 0, 0, 0, 0, 0xC3}); // mov eax, imm32; ret
    Env.WriteU32(FnOff + 1, FnVals[i]);
    PtrTable[i] = Env.RIP(FnOff);
  }
  // Also place one pointer slot BEFORE code page 1 (in data? No, place a table in code page 0 at 0x600 for negative disp32 from 0x800!).
  auto* NegPtrTable = reinterpret_cast<uint64_t*>(Env.Mem + 0x600);
  for (size_t i = 0; i < 4; ++i) {
    NegPtrTable[i] = Env.RIP(FnBase + i * 0x10);
  }

  // 1) FF 25 disp32 (jmp qword [rip + disp32]) with both positive and negative disp32
  {
    constexpr size_t StubOff = 0x800;
    Env.WriteBytes(StubOff, {0xFF, 0x25, 0, 0, 0, 0}); // 6 bytes; NextPC = StubOff + 6
    const std::array<uint64_t, 5> Slots {
      reinterpret_cast<uint64_t>(&PtrTable[0]),
      reinterpret_cast<uint64_t>(&PtrTable[1]),
      reinterpret_cast<uint64_t>(&NegPtrTable[2]), // negative disp32!
      reinterpret_cast<uint64_t>(&PtrTable[3]),
      reinterpret_cast<uint64_t>(&NegPtrTable[0]), // negative disp32!
    };
    const std::array<uint64_t, 5> Expected {0x1111, 0x2222, 0x3333, 0x4444, 0x1111};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Slots.size(); ++i) {
      const auto Disp = static_cast<int32_t>(static_cast<int64_t>(Slots[i]) - static_cast<int64_t>(Env.RIP(StubOff + 6)));
      Env.WriteI32(StubOff + 2, Disp);
      Env.RunAt(StubOff);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected[i]);
      if (i == 2) {
        REQUIRE(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(StubOff)));
        GradHost = Env.Find(Env.RIP(StubOff));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubOff)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 2) FF 15 disp32 (call qword [rip + disp32]; add eax, 1; ret)
  {
    constexpr size_t StubOff = 0x820;
    Env.WriteBytes(StubOff, {0xFF, 0x15, 0, 0, 0, 0, 0x83, 0xC0, 0x01, 0xC3});
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < 4; ++i) {
      const auto Disp =
        static_cast<int32_t>(static_cast<int64_t>(reinterpret_cast<uint64_t>(&PtrTable[i])) - static_cast<int64_t>(Env.RIP(StubOff + 6)));
      Env.WriteI32(StubOff + 2, Disp);
      Env.RunAt(StubOff);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == FnVals[i] + 1);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubOff));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubOff)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 3) 48 8D 05 disp32 (lea rax, [rip + disp32]) + 48 8B 05 disp32 (mov rax, [rip + disp32])
  {
    constexpr size_t StubLea = 0x840;
    Env.WriteBytes(StubLea, {0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3});
    const std::array<int32_t, 4> Disps {0x100, 0x200, -0x120, 0x1234};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Disps.size(); ++i) {
      Env.WriteI32(StubLea + 3, Disps[i]);
      Env.RunAt(StubLea);
      const uint64_t Expected = static_cast<uint64_t>(static_cast<int64_t>(Env.RIP(StubLea + 7)) + Disps[i]);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Expected);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubLea));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubLea)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    auto* ValSlots = reinterpret_cast<uint64_t*>(DataBase + 0x200);
    for (size_t i = 0; i < 4; ++i) {
      ValSlots[i] = 0xABCD0000ULL + i;
    }
    constexpr size_t StubMovRip = 0x860;
    Env.WriteBytes(StubMovRip, {0x48, 0x8B, 0x05, 0, 0, 0, 0, 0xC3});
    for (size_t i = 0; i < 4; ++i) {
      const auto Disp =
        static_cast<int32_t>(static_cast<int64_t>(reinterpret_cast<uint64_t>(&ValSlots[i])) - static_cast<int64_t>(Env.RIP(StubMovRip + 7)));
      Env.WriteI32(StubMovRip + 3, Disp);
      Env.RunAt(StubMovRip);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ValSlots[i]);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubMovRip));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubMovRip)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }
  }

  // 4) GPRIndirect disp8/disp32 loads & stores + SIB disp8/disp32 loads (negative & positive offsets)
  {
    auto* Arr = reinterpret_cast<uint64_t*>(DataBase + 0x400);
    for (int k = -8; k < 32; ++k) {
      Arr[k + 8] = 0x55AA0000ULL + static_cast<uint64_t>(k + 8);
    }
    const uint64_t ArrMid = reinterpret_cast<uint64_t>(&Arr[8]); // allows negative offsets down to -64 bytes

    // mov rax, [rdi + disp8]; ret (48 8B 47 disp8 C3)
    constexpr size_t StubDisp8 = 0x880;
    Env.WriteBytes(StubDisp8, {0x48, 0x8B, 0x47, 0, 0xC3});
    const std::array<int8_t, 4> Offs8 {0, 8, -16, 24};
    uintptr_t GradHost = 0;
    size_t Invals = 0;
    for (size_t i = 0; i < Offs8.size(); ++i) {
      Env.Mem[StubDisp8 + 3] = static_cast<uint8_t>(Offs8[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = ArrMid;
      Env.RunAt(StubDisp8);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Arr[8 + Offs8[i] / 8]);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubDisp8));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubDisp8)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    // mov [rdi + disp8], rax; ret (48 89 47 disp8 C3)
    constexpr size_t StubStore8 = 0x8A0;
    Env.WriteBytes(StubStore8, {0x48, 0x89, 0x47, 0, 0xC3});
    for (size_t i = 0; i < Offs8.size(); ++i) {
      Env.Mem[StubStore8 + 3] = static_cast<uint8_t>(Offs8[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = ArrMid;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD0000ULL + i;
      Env.RunAt(StubStore8);
      CHECK(Arr[8 + Offs8[i] / 8] == 0xDEAD0000ULL + i);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubStore8));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubStore8)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    // mov rax, [rdi + disp32]; ret (48 8B 87 disp32 C3)
    constexpr size_t StubDisp32 = 0x8C0;
    Env.WriteBytes(StubDisp32, {0x48, 0x8B, 0x87, 0, 0, 0, 0, 0xC3});
    const std::array<int32_t, 4> Offs32 {0, 8, -24, 64};
    for (size_t i = 0; i < Offs32.size(); ++i) {
      Env.WriteI32(StubDisp32 + 3, Offs32[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = ArrMid;
      Env.RunAt(StubDisp32);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Arr[8 + Offs32[i] / 8]);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubDisp32));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubDisp32)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    // SIB disp32: mov rax, [rdi + rsi*8 + disp32]; ret (48 8B 84 F7 disp32 C3)
    constexpr size_t StubSib32 = 0x8E0;
    Env.WriteBytes(StubSib32, {0x48, 0x8B, 0x84, 0xF7, 0, 0, 0, 0, 0xC3});
    for (size_t i = 0; i < Offs32.size(); ++i) {
      Env.WriteI32(StubSib32 + 4, Offs32[i]);
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = ArrMid;
      Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSI] = 2;
      Env.RunAt(StubSib32);
      CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == Arr[8 + 2 + Offs32[i] / 8]);
      if (i == 2) {
        GradHost = Env.Find(Env.RIP(StubSib32));
        Invals = Env.SyscallHandler.BlockInvalidations;
      } else if (i > 2) {
        CHECK(Env.Find(Env.RIP(StubSib32)) == GradHost);
        CHECK(Env.SyscallHandler.BlockInvalidations == Invals);
      }
    }

    // Opcode mutation safety check: changing opcode of graduated StubDisp8 (48 8B 47 -> 48 8D 47 lea!)
    // MUST still trip ValidateCode and recompile cleanly!
    const uintptr_t PreOpcodeHost = Env.Find(Env.RIP(StubDisp8));
    Env.Mem[StubDisp8 + 1] = 0x8D; // mov -> lea
    Env.Mem[StubDisp8 + 3] = 0x10;
    Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RDI] = ArrMid;
    Env.RunAt(StubDisp8);
    CHECK(Env.Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RAX] == ArrMid + 0x10);
    CHECK(Env.Find(Env.RIP(StubDisp8)) != PreOpcodeHost);
  }
}

TEST_CASE("InlineSMCChecks - RCL/RCR by CL on memory operands stay static and compile cleanly when displacements mutate") {
  LiveSMCExecEnv Env;
  auto* DataBase = Env.Mem + LiveSMCExecEnv::CodePages * LiveSMCExecEnv::PageSize;
  uint8_t* Buf = DataBase + 0x400; // Room for negative and positive displacements around Buf.

  const auto ExpectedRotateCarry = [](uint64_t Val, uint8_t WidthBits, uint8_t CountByte, bool IsRight, bool CFIn) -> std::pair<uint64_t, bool> {
    const uint64_t Mask = WidthBits == 64 ? ~0ULL : ((1ULL << WidthBits) - 1ULL);
    Val &= Mask;
    const uint32_t CountMask = WidthBits == 64 ? 0x3FU : 0x1FU;
    const uint32_t Eff = (CountByte & CountMask) % (WidthBits + 1U);
    bool CF = CFIn;
    for (uint32_t i = 0; i < Eff; ++i) {
      if (IsRight) {
        const bool NewCF = (Val & 1ULL) != 0;
        Val = (Val >> 1) | (static_cast<uint64_t>(CF ? 1ULL : 0ULL) << (WidthBits - 1U));
        CF = NewCF;
      } else {
        const bool NewCF = ((Val >> (WidthBits - 1U)) & 1ULL) != 0;
        Val = ((Val << 1) | (CF ? 1ULL : 0ULL)) & Mask;
        CF = NewCF;
      }
    }
    return {Val, CF};
  };

  struct Case {
    const char* Name;
    std::vector<uint8_t> Inst;
    size_t DispOffset;
    uint8_t DispWidth;
    uint8_t WidthBits;
    bool IsRight;
    bool UsesSIB;
    bool IsRIPRel;
  };

  const auto RunCases = [&](const std::vector<Case>& Cases) {
    constexpr std::array<int32_t, 5> Disps8 {0, 8, -8, 16, 24};
    constexpr std::array<int32_t, 5> Disps32 {0, 0x180, -0x180, 0x100, 0x200};
    constexpr std::array<uint8_t, 5> Counts {1, 3, 5, 0, 11};
    constexpr std::array<uint64_t, 5> Seeds {
      0x1234'5678'9ABC'DEF1ULL, 0xFEDC'BA98'7654'3210ULL, 0x8000'0001'8000'0001ULL, 0x55AA'33CC'0F0F'F0F0ULL, 0x0123'4567'89AB'CDEFULL,
    };

    for (size_t CaseIdx = 0; CaseIdx < Cases.size(); ++CaseIdx) {
      const auto& C = Cases[CaseIdx];
      CAPTURE(C.Name);
      const size_t Off = 0x100 + CaseIdx * 0x40;

      // Emit: bt rsi, 0 (48 0F BA E6 00); <RCL/RCR>; pushfq; pop rdx; ret
      constexpr std::array<uint8_t, 5> Prefix {0x48, 0x0F, 0xBA, 0xE6, 0x00};
      constexpr std::array<uint8_t, 3> Suffix {0x9C, 0x5A, 0xC3};
      std::memcpy(Env.Mem + Off, Prefix.data(), Prefix.size());
      std::memcpy(Env.Mem + Off + Prefix.size(), C.Inst.data(), C.Inst.size());
      std::memcpy(Env.Mem + Off + Prefix.size() + C.Inst.size(), Suffix.data(), Suffix.size());

      const size_t DispPos = Off + Prefix.size() + C.DispOffset;
      const uint64_t InstNextRIP = Env.RIP(Off + Prefix.size() + C.Inst.size());

      auto RunIteration = [&](size_t i) {
        const int32_t Disp = C.DispWidth == 4 ? Disps32[i] : Disps8[i];
        const int32_t RelDisp = C.IsRIPRel ? static_cast<int32_t>(reinterpret_cast<int64_t>(Buf + Disp) - static_cast<int64_t>(InstNextRIP)) : Disp;
        if (C.DispWidth == 1) {
          Env.Mem[DispPos] = static_cast<uint8_t>(static_cast<int8_t>(RelDisp));
        } else {
          Env.WriteI32(DispPos, RelDisp);
        }

        const uint8_t CL = Counts[i];
        const bool CFIn = (i & 1U) != 0;
        uint8_t* TargetPtr = C.IsRIPRel ? (Buf + Disp) : (Buf + (C.UsesSIB ? static_cast<ptrdiff_t>(CL) * 8 : 0) + Disp);

        const uint64_t Seed = Seeds[i];
        const uint8_t WidthBytes = C.WidthBits / 8;
        std::memcpy(TargetPtr, &Seed, WidthBytes);

        auto& Regs = Env.Thread->CurrentFrame->State.gregs;
        Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Buf);
        Regs[FEXCore::X86State::REG_RCX] = CL;
        Regs[FEXCore::X86State::REG_RSI] = CFIn ? 1ULL : 0ULL;
        Regs[FEXCore::X86State::REG_RDX] = 0;

        Env.RunAt(Off);

        uint64_t Actual = 0;
        std::memcpy(&Actual, TargetPtr, WidthBytes);
        const auto [ExpectedVal, ExpectedCF] = ExpectedRotateCarry(Seed, C.WidthBits, CL, C.IsRight, CFIn);
        CHECK(Actual == ExpectedVal);
        CHECK((Regs[FEXCore::X86State::REG_RDX] & 1ULL) == (ExpectedCF ? 1ULL : 0ULL));
      };

      // 1) Mutate displacement repeatedly without MarkHot: RIP becomes hot-mutated naturally,
      //    yet RCL/RCR by CL must stay static and never crash in ConstrainedRAPass.
      for (size_t i = 0; i < Counts.size(); ++i) {
        RunIteration(i);
      }
      CHECK(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(Off)));

      // 2) Even if the RIP is already marked hot (e.g. another live instruction in the same block),
      //    GenerateIR must not mark RCL/RCR by CL as live, and compiling + executing must succeed.
      Env.MarkHot(Off);
      Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.RIP(Off), 0);
      auto IRRes = Env.Impl()->GenerateIR(Env.Thread, Env.RIP(Off), false, 0);
      REQUIRE(IRRes.IRView.has_value());
      CHECK_FALSE(IRRes.HasLiveSMCCandidate);
      CHECK_FALSE(IRRes.UsedLiveSMC);
      Env.Thread->OpDispatcher->DelayedDisownBuffer();

      // Force a fresh compile at the now-hot RIP and execute again.
      Env.SyscallHandler.InvalidateGuestCodeRange(Env.Thread, Env.RIP(Off) & FEXCore::Utils::FEX_PAGE_MASK, LiveSMCExecEnv::PageSize);
      Env.MarkHot(Off);
      RunIteration(1);
      RunIteration(4);
    }
  };

  SECTION("D2 /2") {
    RunCases({
      {"D2 /2 disp8 [rbx+disp8]", {0xD2, 0x53, 0x00}, 2, 1, 8, false, false, false},
      {"D2 /2 SIB disp8 [rbx+rcx*8+disp8]", {0xD2, 0x54, 0xCB, 0x00}, 3, 1, 8, false, true, false},
      {"D2 /2 disp32 [rbx+disp32]", {0xD2, 0x93, 0, 0, 0, 0}, 2, 4, 8, false, false, false},
    });
  }

  SECTION("D2 /3") {
    RunCases({
      {"D2 /3 disp8 [rbx+disp8]", {0xD2, 0x5B, 0x00}, 2, 1, 8, true, false, false},
      {"D2 /3 SIB disp8 [rbx+rcx*8+disp8]", {0xD2, 0x5C, 0xCB, 0x00}, 3, 1, 8, true, true, false},
      {"D2 /3 SIB disp32 [rbx+rcx*8+disp32]", {0xD2, 0x9C, 0xCB, 0, 0, 0, 0}, 3, 4, 8, true, true, false},
    });
  }

  SECTION("D3 /2") {
    RunCases({
      {"D3 /2 disp8 [rbx+disp8] (d3 53 00)", {0xD3, 0x53, 0x00}, 2, 1, 32, false, false, false},
      {"D3 /2 SIB disp8 [rbx+rcx*8+disp8]", {0xD3, 0x54, 0xCB, 0x00}, 3, 1, 32, false, true, false},
      {"D3 /2 disp32 [rbx+disp32]", {0xD3, 0x93, 0, 0, 0, 0}, 2, 4, 32, false, false, false},
      {"REX.W D3 /2 disp32 [rbx+disp32]", {0x48, 0xD3, 0x93, 0, 0, 0, 0}, 3, 4, 64, false, false, false},
    });
  }

  SECTION("D3 /3") {
    RunCases({
      {"D3 /3 SIB disp8 [rbx+rcx*8+disp8] (d3 5c cb 00)", {0xD3, 0x5C, 0xCB, 0x00}, 3, 1, 32, true, true, false},
      {"D3 /3 disp8 [rbx+disp8]", {0xD3, 0x5B, 0x00}, 2, 1, 32, true, false, false},
      {"D3 /3 SIB disp32 [rbx+rcx*8+disp32]", {0xD3, 0x9C, 0xCB, 0, 0, 0, 0}, 3, 4, 32, true, true, false},
      {"REX.W D3 /3 RIP disp32 [rip+disp32]", {0x48, 0xD3, 0x1D, 0, 0, 0, 0}, 3, 4, 64, true, false, true},
    });
  }

  // Direct standalone reproducers from review at block entry: d3 5c cb 00 and d3 53 00.
  SECTION("standalone d3 5c cb 00 and d3 53 00") {
    constexpr size_t OffCaller = 0x4E0;
    // bt rsi, 0; call r8; pushfq; pop rdx; ret
    Env.WriteBytes(OffCaller, {0x48, 0x0F, 0xBA, 0xE6, 0x00, 0x41, 0xFF, 0xD0, 0x9C, 0x5A, 0xC3});

    constexpr size_t OffRcr = 0x500;
    Env.WriteBytes(OffRcr, {0xD3, 0x5C, 0xCB, 0x00, 0xC3}); // rcr dword [rbx+rcx*8+disp8], cl; ret
    for (size_t i = 0; i < 4; ++i) {
      const int8_t D = static_cast<int8_t>(i * 4);
      Env.Mem[OffRcr + 3] = static_cast<uint8_t>(D);
      uint32_t* Slot = reinterpret_cast<uint32_t*>(Buf + 2 * 8 + D);
      const uint32_t Seed = 0x12345678U + static_cast<uint32_t>(i);
      *Slot = Seed;
      auto& Regs = Env.Thread->CurrentFrame->State.gregs;
      Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Buf);
      Regs[FEXCore::X86State::REG_RCX] = 2;
      Regs[FEXCore::X86State::REG_RSI] = 1;
      Regs[FEXCore::X86State::REG_RDX] = 0;
      Regs[FEXCore::X86State::REG_R8] = Env.RIP(OffRcr);
      Env.RunAt(OffCaller);
      const auto [ExpectedVal, ExpectedCF] = ExpectedRotateCarry(Seed, 32, 2, true, true);
      CHECK(*Slot == static_cast<uint32_t>(ExpectedVal));
      CHECK((Regs[FEXCore::X86State::REG_RDX] & 1ULL) == (ExpectedCF ? 1ULL : 0ULL));
    }
    CHECK(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(OffRcr)));
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.RIP(OffRcr), 0);
    auto RcrIR = Env.Impl()->GenerateIR(Env.Thread, Env.RIP(OffRcr), false, 0);
    REQUIRE(RcrIR.IRView.has_value());
    CHECK_FALSE(RcrIR.HasLiveSMCCandidate);
    CHECK_FALSE(RcrIR.UsedLiveSMC);
    Env.Thread->OpDispatcher->DelayedDisownBuffer();

    constexpr size_t OffRcl = 0x520;
    Env.WriteBytes(OffRcl, {0xD3, 0x53, 0x00, 0xC3}); // rcl dword [rbx+disp8], cl; ret
    for (size_t i = 0; i < 4; ++i) {
      const int8_t D = static_cast<int8_t>(i * 4);
      Env.Mem[OffRcl + 2] = static_cast<uint8_t>(D);
      uint32_t* Slot = reinterpret_cast<uint32_t*>(Buf + D);
      const uint32_t Seed = 0x87654321U + static_cast<uint32_t>(i);
      *Slot = Seed;
      auto& Regs = Env.Thread->CurrentFrame->State.gregs;
      Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Buf);
      Regs[FEXCore::X86State::REG_RCX] = 3;
      Regs[FEXCore::X86State::REG_RSI] = 1;
      Regs[FEXCore::X86State::REG_RDX] = 0;
      Regs[FEXCore::X86State::REG_R8] = Env.RIP(OffRcl);
      Env.RunAt(OffCaller);
      const auto [ExpectedVal, ExpectedCF] = ExpectedRotateCarry(Seed, 32, 3, false, true);
      CHECK(*Slot == static_cast<uint32_t>(ExpectedVal));
      CHECK((Regs[FEXCore::X86State::REG_RDX] & 1ULL) == (ExpectedCF ? 1ULL : 0ULL));
    }
    CHECK(Env.Thread->LookupCache->Shared->IsHotMutatedSMCRIP(Env.RIP(OffRcl)));
    Env.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Env.Thread, Env.RIP(OffRcl), 0);
    auto RclIR = Env.Impl()->GenerateIR(Env.Thread, Env.RIP(OffRcl), false, 0);
    REQUIRE(RclIR.IRView.has_value());
    CHECK_FALSE(RclIR.HasLiveSMCCandidate);
    CHECK_FALSE(RclIR.UsedLiveSMC);
    Env.Thread->OpDispatcher->DelayedDisownBuffer();
  }

  // Mixed hot block: live-SMC add eax, imm8 followed by static rcr dword [rbx+rcx*8+disp8], cl.
  SECTION("mixed hot block") {
    constexpr size_t OffMix = 0x540;
    // add eax, imm8 (83 C0 01); bt rsi, 0 (48 0F BA E6 00); rcr dword [rbx+rcx*8+4], cl (D3 5C CB 04); pushfq; pop rdx; ret
    Env.WriteBytes(OffMix, {0x83, 0xC0, 0x01, 0x48, 0x0F, 0xBA, 0xE6, 0x00, 0xD3, 0x5C, 0xCB, 0x04, 0x9C, 0x5A, 0xC3});
    Env.MarkHot(OffMix);

    uint32_t* Slot = reinterpret_cast<uint32_t*>(Buf + 3 * 8 + 4);
    *Slot = 0xCAFEBABEU;
    auto& Regs = Env.Thread->CurrentFrame->State.gregs;
    Regs[FEXCore::X86State::REG_RAX] = 10;
    Regs[FEXCore::X86State::REG_RBX] = reinterpret_cast<uint64_t>(Buf);
    Regs[FEXCore::X86State::REG_RCX] = 3;
    Regs[FEXCore::X86State::REG_RSI] = 1;
    Env.RunAt(OffMix);
    const uintptr_t MixHost = Env.Find(Env.RIP(OffMix));
    REQUIRE(MixHost != 0);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 11);
    const auto [Exp1, ExpCF1] = ExpectedRotateCarry(0xCAFEBABEU, 32, 3, true, true);
    CHECK(*Slot == static_cast<uint32_t>(Exp1));
    CHECK((Regs[FEXCore::X86State::REG_RDX] & 1ULL) == (ExpCF1 ? 1ULL : 0ULL));

    // Mutate only the live imm8 of `add eax, imm8`: reuses MixHost with zero invalidation.
    Env.Mem[OffMix + 2] = 0x07;
    *Slot = 0x13579BDFU;
    Regs[FEXCore::X86State::REG_RAX] = 20;
    Regs[FEXCore::X86State::REG_RSI] = 0;
    Env.RunAt(OffMix);
    CHECK(Env.Find(Env.RIP(OffMix)) == MixHost);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 27);
    const auto [Exp2, ExpCF2] = ExpectedRotateCarry(0x13579BDFU, 32, 3, true, false);
    CHECK(*Slot == static_cast<uint32_t>(Exp2));
    CHECK((Regs[FEXCore::X86State::REG_RDX] & 1ULL) == (ExpCF2 ? 1ULL : 0ULL));

    // Mutate the static RCR disp8 (4 -> 8): triggers validation failure and clean recompile.
    Env.Mem[OffMix + 11] = 0x08;
    uint32_t* Slot2 = reinterpret_cast<uint32_t*>(Buf + 3 * 8 + 8);
    *Slot2 = 0x2468ACE0U;
    Regs[FEXCore::X86State::REG_RAX] = 30;
    Regs[FEXCore::X86State::REG_RSI] = 1;
    Env.RunAt(OffMix);
    CHECK(Env.Find(Env.RIP(OffMix)) != MixHost);
    CHECK(Regs[FEXCore::X86State::REG_RAX] == 37);
    const auto [Exp3, ExpCF3] = ExpectedRotateCarry(0x2468ACE0U, 32, 3, true, true);
    CHECK(*Slot2 == static_cast<uint32_t>(Exp3));
    CHECK((Regs[FEXCore::X86State::REG_RDX] & 1ULL) == (ExpCF3 ? 1ULL : 0ULL));
  }
}
#endif
