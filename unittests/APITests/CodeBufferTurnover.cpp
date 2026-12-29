// SPDX-License-Identifier: MIT
// The whole move to a new code buffer, while other threads change code, run out of space or fork at any point of it.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/SignalScopeGuards.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using FEXCore::GuestToHostMap;
using FEXCore::Context::ExitFunctionLinkData;
using FEXCore::CPU::CodeBuffer;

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

// A process with a code buffer full of fake blocks, which never run. A quarter of them is hot: a thread has looked them up again.
struct Process {
  static constexpr size_t NumBlocks = 40000;
  static constexpr size_t BlockSize = 256;
  static constexpr size_t NumExits = 2;
  static constexpr size_t BufferSize = 16 * 1024 * 1024;
  static constexpr size_t CallRetStackSize = FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE;

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Context::ContextImpl* Impl {};
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  fextl::shared_ptr<CodeBuffer> Old;

  // Four blocks per guest page. All blocks of a page are hot, or none.
  static uint64_t Guest(size_t Block) {
    return 0x1'0000'0000 + Block * 0x400;
  }
  static uint64_t Page(size_t Block) {
    return Guest(Block) & ~0xFFFULL;
  }
  static bool IsHot(size_t Block) {
    return Block / 4 % 4 == 0;
  }
  // The exits of hot blocks lead to hot blocks, and the others to others.
  static size_t ExitTarget(size_t Block, size_t Exit) {
    size_t Target = (Exit ? Block * 7 + 16 : Block + 16) % NumBlocks;
    while (IsHot(Target) != IsHot(Block)) {
      Target = (Target + 1) % NumBlocks;
    }
    return Target;
  }
  // Where the parts of an exit are in its block
  static constexpr uint64_t CallerOffset(size_t Exit) {
    return 64 + Exit * 16;
  }
  static constexpr uint64_t ThunkOffset(size_t Exit) {
    return 160 + Exit * 40;
  }
  static ExitFunctionLinkData* RecordOf(uint64_t Host, size_t Exit) {
    return reinterpret_cast<ExitFunctionLinkData*>(Host + ThunkOffset(Exit) + 0x10);
  }
  static constexpr uint64_t EntryOffset = 16;

  // Where an exit leads to: host code, or 0 for the linker
  static uint64_t LinkedTo(const ExitFunctionLinkData* Record) {
    const auto Thunk = reinterpret_cast<uint64_t>(Record) - 0x10;
    const auto Caller = Thunk + Record->CallerOffset;
    const auto Branch = *reinterpret_cast<const uint32_t*>(Caller);
    CHECK(Branch >> 26 == 0b000101);
    const auto Target = Caller + (static_cast<int64_t>(static_cast<int32_t>(Branch << 6)) >> 4);
    if (Target != Thunk) {
      return Target;
    }
    return *reinterpret_cast<const uint32_t*>(Thunk) == 0x1400'0002 ? 0 : Record->HostCode;
  }

  auto SharedLock() {
    return FEXCore::GuardSignalDeferringSection<std::shared_lock>(CTX->GetCodeInvalidationMutex(), Thread);
  }

  // With FirstTrigger, that is the first link, see AddTrigger.
  explicit Process(ExitFunctionLinkData* FirstTrigger = nullptr) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_INITIALCODEBUFFERSIZE, std::to_string(BufferSize));
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    Thread->CallRetStackBase = mmap(nullptr, CallRetStackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(Thread->CallRetStackBase != MAP_FAILED);

    Old = Impl->GetLatest();
    auto& Map = *Old->LookupCache;
    std::vector<uint64_t> Hosts(NumBlocks);
    for (size_t i = 0; i < NumBlocks; ++i) {
      auto* Host = Old->AtomicAllocateBuffer(BlockSize).BufferAllocationOffset;
      REQUIRE(Host != nullptr);
      memset(Host, 0, BlockSize);
      Hosts[i] = reinterpret_cast<uint64_t>(Host);
      const std::array<uint64_t, 1> Pages {Page(i)};
      const std::array<uint64_t, 1> Entries {Guest(i)};
      auto lk = Map.AcquireWriteLock();
      Map.AddBlockMapping(Guest(i), Pages, Host + EntryOffset, lk, Hosts[i]);
      Map.AddBlockExecutableRange(Entries, Page(i), 0x1000, lk);
      Map.AddBlockRecord(Hosts[i], BlockSize, Entries, lk);
      Old->MarkBlockStart(Host);
    }
    if (FirstTrigger) {
      AddTrigger(FirstTrigger);
    }
    for (size_t i = 0; i < NumBlocks; ++i) {
      std::lock_guard lk(Map.BlockLinksLock);
      for (size_t Exit = 0; Exit < NumExits; ++Exit) {
        auto* Record = RecordOf(Hosts[i], Exit);
        const auto Target = ExitTarget(i, Exit);
        Record->GuestRIP = Guest(Target);
        Record->CallerOffset = static_cast<int64_t>(CallerOffset(Exit)) - static_cast<int64_t>(ThunkOffset(Exit));
        // The callsite branches to the jump thunk, and that to the linker.
        *reinterpret_cast<uint32_t*>(Hosts[i] + CallerOffset(Exit)) = 0x1400'0000 + (ThunkOffset(Exit) - CallerOffset(Exit)) / 4;
        *reinterpret_cast<uint32_t*>(Hosts[i] + ThunkOffset(Exit)) = 0x1400'0002;
        REQUIRE(FEXCore::CPU::Arm64JITCore::LinkCarriedExit(Map, Record, nullptr, Hosts[Target] + EntryOffset));
      }
    }
    auto lk = SharedLock();
    for (size_t i = 0; i < NumBlocks; ++i) {
      if (IsHot(i)) {
        REQUIRE(Thread->LookupCache->FindBlock(Thread, Guest(i)) == Hosts[i] + EntryOffset);
      }
    }
  }

  ~Process() {
    Old.reset();
    munmap(std::exchange(Thread->CallRetStackBase, nullptr), CallRetStackSize);
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  // Has the old code buffer nearly fill up, and asks for the move
  void FillUp() {
    REQUIRE(Old->AtomicAllocateBuffer(Old->UsableSize() / 8 * 7 - Old->AllocatedSpaceUsed()).BufferAllocationOffset);
    Impl->RequestNextIfNearlyFull(*Old);
    REQUIRE(Impl->RetirePending.exchange(false));
  }

  // Moves to the next code buffer, while another thread takes CodeInvalidationMutex again and again, as one that changes code does. Work
  // gets how often it has had it before. Returns how often it got it.
  size_t MoveWhile(auto&& Work) {
    std::atomic<bool> Done {}, Started {};
    size_t Count {};
    std::thread Other([&] {
      while (!Done) {
        Work(Count++);
        Started = true;
        std::this_thread::sleep_for(std::chrono::microseconds(20));
      }
    });
    while (!Started) {
      std::this_thread::yield();
    }
    Impl->RetireOldCodeBuffers();
    Done = true;
    Other.join();
    return Count;
  }

  // What the thread that moves does when it first undoes a link that was added with AddTrigger, in the old code or in a copy of it
  static inline std::function<void()> OnUndo;

  // Record belongs to no real exit, and nothing is written there.
  void AddTrigger(ExitFunctionLinkData* Record) {
    auto& Map = *Old->LookupCache;
    std::lock_guard lk(Map.BlockLinksLock);
    Map.AddBlockLinkLocked(0, Record, [](ExitFunctionLinkData*) -> void* {
      if (const auto Work = std::exchange(OnUndo, nullptr)) {
        Work();
      }
      return nullptr;
    });
  }

  // For OnUndo: another thread does Work right after this step of the move, before the next one. Work has to take CodeInvalidationMutex
  // exclusively at once. This step holds it shared, and once the other thread waits for it, nobody else gets it first.
  std::thread DoAfterThisStep(auto&& Work) {
    auto& Mutex = CTX->GetCodeInvalidationMutex();
    std::thread Other(Work);
    while (Mutex.try_lock_shared()) {
      Mutex.unlock_shared();
      std::this_thread::yield();
    }
    return Other;
  }

  // Returns what is wrong after the move, if the code of the pages in Dropped was changed meanwhile. If it was Cut short, blocks can be
  // missing, and exits without a link.
  std::string FindMistake(const std::vector<bool>& Dropped, bool Cut = false) {
    const auto New = Impl->GetLatest();
    if (New == Old || !Old->Retired || New->Retired || New->UsableSize() != 2 * BufferSize) {
      return "not in the next code buffer";
    }
    auto& Map = *New->LookupCache;
    auto& OldMap = *Old->LookupCache;
    if (Map.CarryPending || !OldMap.BlockLinks->Empty() || OldMap.ReuseBlocksLinked || OldMap.LinkedExits) {
      return "not done";
    }

    auto lk = Map.AcquireReadLock();
    const auto HostOf = [&](size_t Block) -> uint64_t {
      const auto* Entry = Map.FindBlock(Guest(Block), lk);
      return Entry ? Entry->HostCode : 0;
    };
    for (size_t i = 0; i < NumBlocks; ++i) {
      const auto Host = HostOf(i);
      const bool Expected = IsHot(i) && !Dropped[i / 4];
      if ((Host != 0) != Expected && !(Cut && !Host)) {
        return "block " + std::to_string(i) + (Host ? " is there" : " is missing");
      }
      if (OldMap.ReuseBlockList.contains(Guest(i)) == Dropped[i / 4]) {
        return "block " + std::to_string(i) + (Dropped[i / 4] ? " can be reused" : " can't be reused");
      }
      if (!Host) {
        continue;
      }
      if (New->FindBlockStart(Host) != Host - EntryOffset || (!Cut && Map.GetCarriedSnapshot()->Entries.at(Guest(i)).HostCode != Host)) {
        return "block " + std::to_string(i) + " isn't listed";
      }
      for (size_t Exit = 0; Exit < NumExits; ++Exit) {
        const auto* Record = RecordOf(Host - EntryOffset, Exit);
        const auto Target = ExitTarget(i, Exit);
        const auto Linked = LinkedTo(Record);
        if (Record->GuestRIP != Guest(Target) || (Linked != HostOf(Target) && !(Cut && !Linked))) {
          return "block " + std::to_string(i) + " leads to the wrong code";
        }
        if (Map.BlockLinks->Contains(Guest(Target), Record) != (Linked != 0)) {
          return "a link of block " + std::to_string(i) + " isn't recorded";
        }
      }
    }
    for (auto& [Begin, Block] : OldMap.ReuseBlocks) {
      for (size_t Exit = 0; Exit < NumExits; ++Exit) {
        if (LinkedTo(RecordOf(Begin, Exit))) {
          return "an old block is still linked";
        }
      }
    }
    return {};
  }
};
} // namespace

TEST_CASE("CodeBufferTurnover - threads go on in the old code buffer until the next one has their blocks") {
  Process P;
  auto& OldMap = *P.Old->LookupCache;
  // Two hot blocks. The move copies one in the first step and the other in the last one, and undoes a link in each copy.
  for (const size_t Block : {size_t {0}, Process::NumBlocks - 16}) {
    REQUIRE(Process::IsHot(Block));
    const auto Host = OldMap.FindBlock(Process::Guest(Block), OldMap.AcquireReadLock())->HostCode - Process::EntryOffset;
    P.AddTrigger(reinterpret_cast<ExitFunctionLinkData*>(Host + 128));
  }

  P.Impl->RequestNextIfNearlyFull(*P.Old);
  CHECK_FALSE(P.Impl->RetirePending);
  P.FillUp();
  // Asking once is enough.
  P.Impl->RequestNextIfNearlyFull(*P.Old);
  CHECK_FALSE(P.Impl->RetirePending);

  const auto HostInOld = [&] {
    auto Lock = P.SharedLock();
    return P.Thread->LookupCache->FindBlock(P.Thread, Process::Guest(0));
  }();
  // Another thread asks for its turn during the first of these steps. It has to get it before the last one.
  bool LastCopied {}, InTime {};
  std::thread Other;
  Process::OnUndo = [&] {
    Process::OnUndo = [&] { LastCopied = true; };
    Other = P.DoAfterThisStep([&] {
      std::unique_lock lk(P.CTX->GetCodeInvalidationMutex());
      // Also no thread is sent back to look up its code meanwhile.
      InTime = !LastCopied && P.Impl->GetLatest() == P.Old && !P.Old->Retired;
    });
  };
  P.Impl->RetireOldCodeBuffers();
  if (Other.joinable()) {
    Other.join();
  }
  CHECK(LastCopied);
  CHECK(InTime);
  CHECK(P.FindMistake(std::vector<bool>(Process::NumBlocks / 4)) == "");

  auto Lock = P.SharedLock();
  P.Thread->CPUBackend->LeaveRetiredCodeBuffer();
  const auto Host = P.Thread->LookupCache->FindBlock(P.Thread, Process::Guest(0));
  CHECK(Host != 0);
  CHECK(Host != HostInOld);
}

TEST_CASE("CodeBufferTurnover - the move doesn't list the links while a thread is linking an exit") {
  Process P;
  auto& OldMap = *P.Old->LookupCache;
  P.FillUp();
  std::thread Mover;
  {
    // As a thread that links an exit does
    auto lk = OldMap.AcquireReadLock();
    Mover = std::thread([&] { P.Impl->RetireOldCodeBuffers(); });
    while (!OldMap.HasWaitingWriters()) {
      std::this_thread::yield();
    }
    CHECK_FALSE(OldMap.LinksFrozen.load());
  }
  Mover.join();
  CHECK(P.FindMistake(std::vector<bool>(Process::NumBlocks / 4)) == "");
}

TEST_CASE("CodeBufferTurnover - code that threads change during the move isn't in the next code buffer") {
  Process P;
  P.FillUp();
  std::vector<bool> Dropped(Process::NumBlocks / 4);
  uint32_t Random = 1;
  P.MoveWhile([&](size_t) {
    std::unique_lock lk(P.CTX->GetCodeInvalidationMutex());
    Random = Random * 1103515245 + 12345;
    // Mostly hot code
    size_t Block = Random % Process::NumBlocks;
    if (Random & 0x1000'0000) {
      Block &= ~size_t {15};
    }
    if (!Dropped[Block / 4]) {
      CHECK(P.CTX->InvalidateCodeBuffersCodeRange(Process::Guest(Block), 1));
      Dropped[Block / 4] = true;
    }
  });
  CHECK(P.FindMistake(Dropped) == "");
}

TEST_CASE("CodeBufferTurnover - a thread that runs out of space during the move goes on in the next code buffer") {
  for (const size_t When : {0, 2, 10, 30}) {
    CAPTURE(When);
    Process P;
    P.FillUp();
    fextl::shared_ptr<CodeBuffer> New;
    P.MoveWhile([&](size_t Count) {
      std::shared_lock lk(P.CTX->GetCodeInvalidationMutex());
      if (Count == When && P.Impl->GetLatest() == P.Old) {
        New = P.Impl->StartLargerCodeBuffer(P.Old);
        CHECK(New->LookupCache->CarryPending);
        CHECK(P.Impl->GetLatest() == New);
      }
    });
    CHECK((!New || P.Impl->GetLatest() == New));
    CHECK(P.FindMistake(std::vector<bool>(Process::NumBlocks / 4)) == "");
  }
}

TEST_CASE("CodeBufferTurnover - the old code buffer is full when the move is about to start") {
  Process P;
  P.FillUp();
  std::unique_lock lk(P.CTX->GetCodeInvalidationMutex());
  std::thread Mover([&] { P.Impl->RetireOldCodeBuffers(); });
  // It waits for the lock then.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const auto New = P.Impl->StartLargerCodeBuffer(P.Old);
  lk.unlock();
  Mover.join();
  CHECK_FALSE(New->LookupCache->LinksFrozen.load());
  CHECK(P.FindMistake(std::vector<bool>(Process::NumBlocks / 4)) == "");
}

TEST_CASE("CodeBufferTurnover - a thread gets its old blocks back before the move is done with the links") {
  // Threads ask for them right after the move, when the first links are severed, or all of them, but the mover isn't done yet. The links
  // are severed in the order in which they were added.
  for (const bool First : {true, false}) {
    CAPTURE(First);
    // Not hot, so these stay in the old code buffer. Their exits lead to others that aren't severed first.
    constexpr std::array<size_t, 2> Blocks {20004, 20005};
    ExitFunctionLinkData NoExit {};
    Process P {First ? &NoExit : nullptr};
    if (!First) {
      P.AddTrigger(&NoExit);
    }
    auto& OldMap = *P.Old->LookupCache;
    P.FillUp();

    std::array<uint64_t, 2> OldHosts {}, Hosts {};
    for (size_t i = 0; i < Blocks.size(); ++i) {
      REQUIRE_FALSE(Process::IsHot(Blocks[i]));
      OldHosts[i] = OldMap.FindBlock(Process::Guest(Blocks[i]), OldMap.AcquireReadLock())->HostCode;
    }

    bool Unfinished {};
    size_t NumLinked {};
    std::thread Asker;
    Process::OnUndo = [&] {
      Asker = P.DoAfterThisStep([&] {
        std::unique_lock lk(P.CTX->GetCodeInvalidationMutex());
        Unfinished = OldMap.ReuseBlocksLinked;
        for (auto Host : OldHosts) {
          for (size_t Exit = 0; Exit < Process::NumExits; ++Exit) {
            NumLinked += Process::LinkedTo(Process::RecordOf(Host - Process::EntryOffset, Exit)) != 0;
          }
        }
        // As in CompileBlock. If this finds nothing, the block is compiled again.
        P.Thread->CPUBackend->LeaveRetiredCodeBuffer();
        for (size_t i = 0; i < Blocks.size(); ++i) {
          Hosts[i] = P.Impl->ReuseRetiredBlock(P.Thread, Process::Guest(Blocks[i]));
        }
      });
    };
    P.Impl->RetireOldCodeBuffers();
    if (Asker.joinable()) {
      Asker.join();
    }
    CHECK(Unfinished);
    CHECK(NumLinked == (First ? Blocks.size() * Process::NumExits : 0));

    const auto New = P.Impl->GetLatest();
    auto& Map = *New->LookupCache;
    for (size_t i = 0; i < Blocks.size(); ++i) {
      CAPTURE(i);
      REQUIRE(Hosts[i] != 0);
      CHECK(New->FindBlockStart(Hosts[i]) == Hosts[i] - Process::EntryOffset);
      const auto* Entry = Map.FindBlock(Process::Guest(Blocks[i]), Map.AcquireReadLock());
      REQUIRE(Entry);
      CHECK(Entry->HostCode == Hosts[i]);
      for (size_t Exit = 0; Exit < Process::NumExits; ++Exit) {
        const auto* Record = Process::RecordOf(Hosts[i] - Process::EntryOffset, Exit);
        CHECK(Record->GuestRIP == Process::Guest(Process::ExitTarget(Blocks[i], Exit)));
        CHECK(Process::LinkedTo(Record) == 0);
      }
    }
    CHECK(OldMap.BlockLinks->Empty());
    CHECK_FALSE(OldMap.ReuseBlocksLinked);
    CHECK_FALSE(OldMap.LinkedExits);
  }
}

namespace {
// How often a test does its move again if the other thread has had too few turns
constexpr size_t MaxTries = 10;

// Forks, has the child go on with the move, and returns its exit status. If it was Cut short, see FindMistake.
int ForkAndMove(Process& P, bool Cut) {
  P.CTX->LockBeforeFork(P.Thread);
  const pid_t Child = ::fork();
  if (Child == 0) {
    ::alarm(60);
  }
  P.CTX->UnlockAfterFork(P.Thread, Child == 0);
  if (Child == 0) {
    std::string Mistake;
    if (P.Old->LookupCache->LinkedExits && !P.Old->LookupCache->LinksFrozen) {
      Mistake = "the list of links stays, but the child can add others";
    }
    // What the next compile does
    P.Impl->RequestNextIfNearlyFull(*P.Impl->GetLatest());
    if (P.Impl->RetirePending.exchange(false)) {
      P.Impl->RetireOldCodeBuffers();
    }
    Mistake += P.FindMistake(std::vector<bool>(Process::NumBlocks / 4), Cut);
    (void)!::write(STDERR_FILENO, Mistake.data(), Mistake.size());
    ::_exit(!Mistake.empty());
  }
  int Status = -1;
  return Child > 0 && ::waitpid(Child, &Status, 0) == Child ? Status : -1;
}

// Forks after the other thread has had its turn When times. With Full, a thread has run out of space right before. Returns false if the
// move was done before the other thread got there.
bool ForkDuringMove(size_t When, bool Full) {
  CAPTURE(When, Full);
  Process P;
  P.FillUp();
  int Status = -1;
  const auto NumTurns = P.MoveWhile([&](size_t Count) {
    if (Count != When) {
      std::unique_lock lk(P.CTX->GetCodeInvalidationMutex());
      return;
    }
    if (Full) {
      std::shared_lock lk(P.CTX->GetCodeInvalidationMutex());
      P.Impl->StartLargerCodeBuffer(P.Old);
    }
    // If threads use the new code buffer already, the child doesn't copy the rest at once, but takes it from the old one when it runs.
    Status = ForkAndMove(P, Full && When);
  });
  CHECK(P.FindMistake(std::vector<bool>(Process::NumBlocks / 4)) == "");
  if (NumTurns <= When) {
    return false;
  }
  CHECK(Status == 0);
  return true;
}

// On a busy machine, the other thread can get too few turns. Whether a move lets others in at all is tested above.
void ForkDuringMoves(bool Full) {
  for (const size_t When : {0, 1, 5, 20, 40}) {
    size_t Try = 0;
    while (Try < MaxTries && !ForkDuringMove(When, Full)) {
      ++Try;
    }
    if (Try == MaxTries) {
      WARN("Too few turns in each of " << MaxTries << " moves, so there was no fork after " << When);
    }
  }
}
} // namespace

TEST_CASE("CodeBufferTurnover - a child that was forked during the move can do it as well") {
  ForkDuringMoves(false);
}

TEST_CASE("CodeBufferTurnover - a child that was forked while blocks are copied") {
  Process P;
  auto& OldMap = *P.Old->LookupCache;
  // In a hot block, in front of its exits, so that the copy of this block starts it
  const auto Host = OldMap.FindBlock(Process::Guest(0), OldMap.AcquireReadLock())->HostCode - Process::EntryOffset;
  P.AddTrigger(reinterpret_cast<ExitFunctionLinkData*>(Host + 128));
  P.FillUp();

  bool Listed {};
  int Status = -1;
  std::thread Forker;
  Process::OnUndo = [&] {
    // Only this thread changes it.
    Listed = OldMap.LinkedExits.has_value();
    Forker = P.DoAfterThisStep([&] { Status = ForkAndMove(P, false); });
  };
  P.Impl->RetireOldCodeBuffers();
  if (Forker.joinable()) {
    Forker.join();
  }
  CHECK(Listed);
  CHECK(Status == 0);
  CHECK(P.FindMistake(std::vector<bool>(Process::NumBlocks / 4)) == "");
}

TEST_CASE("CodeBufferTurnover - a child that was forked after the early switch to the next code buffer") {
  ForkDuringMoves(true);
}
