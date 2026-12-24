// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/HLE/SyscallHandler.h>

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
