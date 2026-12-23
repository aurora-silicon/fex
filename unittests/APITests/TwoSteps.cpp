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
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) {}
  void Load() override {}
};

class DummySignalDelegator final : public FEXCore::SignalDelegator {};

class DummySyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override {}
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
};

// A process with guest code made of many small functions.
struct Process {
  static constexpr uint32_t Limit = FEXCore::Context::ContextImpl::MaxCountedUnits;
  static constexpr uint32_t NumFunctions = 3 * Limit;
  static constexpr size_t Stride = 16;
  // test edi, edi; jz Zero; mov eax, 1; ret; Zero: mov eax, 2; ret
  static constexpr uint8_t Function[Stride] = {0x85, 0xFF, 0x74, 0x06, 0xB8, 1, 0, 0, 0, 0xC3, 0xB8, 2, 0, 0, 0, 0xC3};
  static constexpr uint64_t NotZero = 4, Zero = 10;

  // One thread of the guest
  struct GuestThread {
    FEXCore::Context::Context* CTX;
    FEXCore::Core::InternalThreadState* Thread;
    FEXCore::Core::CPUState::gdt_segment GDT[32] {};

    explicit GuestThread(FEXCore::Context::Context* CTX)
      : CTX {CTX}
      , Thread {CTX->CreateThread()} {
      auto* Frame = Thread->CurrentFrame;
      Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
      Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
      Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
      auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
      FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
      FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
      CSGDT->L = 1;
      Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);
    }
    ~GuestThread() {
      CTX->DestroyThread(Thread);
    }
    GuestThread(const GuestThread&) = delete;

    auto Find(uint64_t RIP) const {
      return Thread->LookupCache->FindSharedBlock(RIP);
    }
    // What an entry to code without a translation does. Returns whether the new unit counts its entries.
    bool CompilesCounted(uint64_t RIP) const {
      static_cast<FEXCore::Context::ContextImpl*>(CTX)->CompileBlock(Thread->CurrentFrame, RIP);
      return Find(RIP).Counted;
    }
    // What an entry does once the count is used up
    uintptr_t CompileHot(uint64_t RIP) const {
      return static_cast<FEXCore::Context::ContextImpl*>(CTX)->CompileHotBlock(Thread->CurrentFrame, RIP);
    }
  };

  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  uint8_t* Code {};

  explicit Process(int32_t HotCount = 30, bool L2 = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MONOHACKS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLEL2CACHE, L2 ? "0" : "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HOTCOUNT, std::to_string(HotCount).c_str());
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());

    Code = static_cast<uint8_t*>(mmap(nullptr, NumFunctions * Stride, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Code != MAP_FAILED);
    for (uint32_t i = 0; i < NumFunctions; ++i) {
      memcpy(Code + i * Stride, Function, Stride);
    }
  }
  ~Process() {
    CTX.reset();
    munmap(Code, NumFunctions * Stride);
    FEXCore::Config::Shutdown();
  }

  uint64_t RIP(uint32_t Index) const {
    return reinterpret_cast<uint64_t>(Code) + Index * Stride;
  }
};
} // namespace

TEST_CASE("TwoSteps - a block that is entered often is translated again with the function around it") {
  Process P;
  Process::GuestThread T {P.CTX.get()};
  const auto Start = P.RIP(0), Zero = Start + Process::Zero, NotZero = Start + Process::NotZero;

  CHECK(T.CompilesCounted(Start));
  CHECK(T.Find(Zero).HostCode == 0);
  CHECK(T.CompilesCounted(Zero));
  const auto OldStart = T.Find(Start).HostCode, OldZero = T.Find(Zero).HostCode;

  // The unit starts where the function does, and can be entered at the block that used up its count.
  const auto HotZero = T.CompileHot(Zero);
  CHECK(HotZero != 0);
  CHECK(HotZero != OldZero);
  CHECK(T.Find(Zero).HostCode == HotZero);
  CHECK_FALSE(T.Find(Zero).Counted);
  CHECK(T.Find(Start).HostCode != OldStart);
  CHECK_FALSE(T.Find(Start).Counted);
  CHECK(T.Find(NotZero).HostCode == 0);
  // It is carried into the next code buffer.
  {
    auto& Shared = *T.Thread->LookupCache->Shared;
    CHECK(Shared.FindBlock(Zero, Shared.AcquireReadLock())->Used);
  }

  // A thread that still had the old code gets here later. Nothing is translated once more.
  CHECK(T.CompileHot(Zero) == HotZero);
  CHECK(T.CompileHot(Start) == T.Find(Start).HostCode);
}

TEST_CASE("TwoSteps - only the second step has the cases of a switch") {
  // cmp edi, 3; ja Default; lea rax, [rip + Table]; movsxd rdx, [rax + rdi * 4]; add rax, rdx; jmp rax
  // Four cases: mov eax, IMM; ret
  // Default: ret
  constexpr uint8_t Function[] = {0x83, 0xFF, 0x03, 0x77, 0x28, 0x48, 0x8D, 0x05, 0x24, 0, 0,    0, 0x48, 0x63, 0x14, 0xB8,
                                  0x48, 0x01, 0xD0, 0xFF, 0xE0, 0xB8, 0,    0,    0,    0, 0xC3, 0xB8, 1,    0,    0,    0,
                                  0xC3, 0xB8, 2,    0,    0,    0,    0xC3, 0xB8, 3,    0, 0,    0, 0xC3, 0xC3};
  constexpr int32_t Jump = 5, Cases = 21, CaseSize = 6, Table = 48;
  constexpr int32_t Distances[] = {Cases - Table, Cases + CaseSize - Table, Cases + 2 * CaseSize - Table, Cases + 3 * CaseSize - Table};
  Process P;
  Process::GuestThread T {P.CTX.get()};
  const auto Start = P.RIP(0);
  memcpy(reinterpret_cast<void*>(Start), Function, sizeof(Function));
  memcpy(reinterpret_cast<void*>(Start + Table), Distances, sizeof(Distances));

  CHECK(T.CompilesCounted(Start));
  CHECK(T.CompilesCounted(Start + Jump));
  for (uint64_t i = 0; i < std::size(Distances); ++i) {
    CHECK(T.Find(Start + Cases + i * CaseSize).HostCode == 0);
  }

  CHECK(T.CompileHot(Start + Jump) != 0);
  CHECK_FALSE(T.Find(Start).Counted);
  for (uint64_t i = 0; i < std::size(Distances); ++i) {
    const auto Case = T.Find(Start + Cases + i * CaseSize);
    CHECK(Case.HostCode != 0);
    CHECK_FALSE(Case.Counted);
  }
}

TEST_CASE("TwoSteps - the second step replaces code in L2, but adds none") {
  using FEXCore::LookupCache;
  Process P {30, true};
  Process::GuestThread T {P.CTX.get()};
  auto& Cache = *T.Thread->LookupCache;
  const auto L2Page = [&](uint64_t RIP) {
    const auto Pages = reinterpret_cast<const LookupCache::LookupCacheEntry* const*>(Cache.GetPagePointer());
    return Pages[(RIP & (Cache.GetVirtualMemorySize() - 1)) >> 12];
  };
  const auto RIP = P.RIP(0);
  CHECK(T.CompilesCounted(RIP));
  CHECK(L2Page(RIP) == nullptr);
  const auto Other = P.RIP(1);
  CHECK(T.CompilesCounted(Other));
  CHECK(T.CompileHot(Other) != 0);
  CHECK(L2Page(RIP) == nullptr);

  // A lookup that misses in L1 puts the code of the first step into L2.
  Cache.ClearThreadLocalCaches(Cache.AcquireWriteLock());
  const auto Old = Cache.FindBlock(T.Thread, RIP);
  REQUIRE(L2Page(RIP) != nullptr);
  const auto& Entry = L2Page(RIP)[RIP & 0xFFF];
  CHECK(Entry.GuestCode == RIP);
  CHECK(Entry.HostCode == Old);

  const auto New = T.CompileHot(RIP);
  CHECK(New != Old);
  CHECK(Entry.GuestCode == RIP);
  CHECK(Entry.HostCode == New);
}

TEST_CASE("TwoSteps - code that is gone when its count is used up starts again with the first step") {
  Process P;
  Process::GuestThread T {P.CTX.get()};
  CHECK(T.CompilesCounted(P.RIP(0)));
  {
    auto Lock = FEXCore::GuardSignalDeferringSection(P.CTX->GetCodeInvalidationMutex(), T.Thread);
    P.CTX->InvalidateCodeBuffersCodeRange(P.RIP(0), Process::Stride);
    P.CTX->InvalidateThreadCachedCodeRange(T.Thread, P.RIP(0), Process::Stride);
  }
  CHECK(T.Find(P.RIP(0)).HostCode == 0);
  CHECK(T.CompileHot(P.RIP(0)) != 0);
  CHECK(T.Find(P.RIP(0)).Counted);
}

TEST_CASE("TwoSteps - code that only one thread still has when its count is used up isn't run again") {
  Process P;
  Process::GuestThread T {P.CTX.get()};
  auto& Cache = *T.Thread->LookupCache;
  const auto RIP = P.RIP(0);
  CHECK(T.CompilesCounted(RIP));
  const auto Old = Cache.FindBlock(T.Thread, RIP);
  // What another thread does that finds the code changed, if it leaves the caches of this one alone
  Cache.Shared->Erase(RIP, Cache.AcquireWriteLock());
  REQUIRE(Cache.FindBlock(T.Thread, RIP) == Old);

  // Each entry would get here once more if this returned the old code.
  const auto New = T.CompileHot(RIP);
  CHECK(New != 0);
  CHECK(New != Old);
  CHECK(Cache.FindBlock(T.Thread, RIP) == New);
  CHECK(T.Find(RIP).HostCode == New);
}

TEST_CASE("TwoSteps - a counted unit that is late leaves the code of the other thread in place") {
  constexpr uintptr_t Whole = 0x1000, Late = 0x2000;
  Process P;
  Process::GuestThread T {P.CTX.get()}, Other {P.CTX.get()};
  auto& Cache = *T.Thread->LookupCache;
  const std::array<uint64_t, 1> Entries {P.RIP(0)};
  // The other thread's unit has code from two pages, the late one only from the first.
  const std::array<uint64_t, 2> Pages {P.RIP(0) & ~0xFFFULL, (P.RIP(0) & ~0xFFFULL) + 0x1000};
  {
    auto Lock = Cache.AcquireWriteLock();
    for (const auto Page : Pages) {
      Cache.AddBlockExecutableRange(Entries, Page, 0x1000, Lock);
    }
    Other.Thread->LookupCache->AddBlockMapping(Entries[0], Pages, reinterpret_cast<void*>(Whole), Lock, Whole);
    CHECK(Cache.AddBlockMapping(Entries[0], std::span(Pages).first(1), reinterpret_cast<void*>(Late), Lock, 0, true) == Whole);
  }
  CHECK(Cache.FindBlock(T.Thread, Entries[0]) == Whole);
  CHECK_FALSE(T.Find(Entries[0]).Counted);

  // Code on the second page changes.
  auto Lock = FEXCore::GuardSignalDeferringSection(P.CTX->GetCodeInvalidationMutex(), T.Thread);
  P.CTX->InvalidateCodeBuffersCodeRange(Pages[1], 0x1000);
  P.CTX->InvalidateThreadCachedCodeRange(T.Thread, Pages[1], 0x1000);
  CHECK(Cache.FindBlock(T.Thread, Entries[0]) == 0);
}

TEST_CASE("TwoSteps - a block that starts inside of the function's first instruction") {
  // jmp to the second byte, or cmp eax, IMM; jnz to the second byte. From there: inc eax; dec edi; jnz to the inc; ret
  constexpr uint8_t Functions[][8] = {
    {0xEB, 0xFF, 0xC0, 0xFF, 0xCF, 0x75, 0xFA, 0xC3},
    {0x3D, 0xFF, 0xC0, 0xFF, 0xCF, 0x75, 0xFA, 0xC3},
  };
  for (const bool Mono : {false, true}) {
    for (const auto& Function : Functions) {
      Process P;
      Process::GuestThread T {P.CTX.get()};
      const auto Start = P.RIP(0), Loop = Start + 1;
      memcpy(reinterpret_cast<void*>(Start), Function, sizeof(Function));
      CHECK(T.CompilesCounted(Start));
      if (Mono) {
        // Now code that is missing gets a unit from the start of its function at once.
        P.CTX->MarkMonoDetected();
        CHECK_FALSE(T.CompilesCounted(Loop));
      } else {
        CHECK(T.CompilesCounted(Loop));
        CHECK(T.CompileHot(Loop) != 0);
      }
      for (const auto RIP : {Start, Loop}) {
        CHECK(T.Find(RIP).HostCode != 0);
        CHECK_FALSE(T.Find(RIP).Counted);
      }
    }
  }
}

TEST_CASE("TwoSteps - HotCount=0 translates everything at once") {
  Process P {0};
  Process::GuestThread T {P.CTX.get()};
  CHECK_FALSE(T.CompilesCounted(P.RIP(0)));
  CHECK(T.Find(P.RIP(0)).HostCode != 0);
}

TEST_CASE("TwoSteps - once Mono is loaded, new code is translated as a whole at once") {
  Process P;
  Process::GuestThread T {P.CTX.get()};
  CHECK(T.CompilesCounted(P.RIP(0)));
  CHECK(T.CompilesCounted(P.RIP(1)));
  P.CTX->MarkMonoDetected();

  CHECK_FALSE(T.CompilesCounted(P.RIP(2)));
  CHECK(T.Find(P.RIP(2)).HostCode != 0);

  // Units that count already stay until their second step, or until code that is missing in their function gets a unit from its start.
  CHECK(T.Find(P.RIP(0)).Counted);
  CHECK(T.CompileHot(P.RIP(0)) != 0);
  CHECK_FALSE(T.Find(P.RIP(0)).Counted);
  CHECK_FALSE(T.CompilesCounted(P.RIP(1) + Process::Zero));
  CHECK_FALSE(T.Find(P.RIP(1)).Counted);
}

TEST_CASE("TwoSteps - HotCount below 0 is the same as 0") {
  Process P {-1};
  Process::GuestThread T {P.CTX.get()};
  CHECK_FALSE(T.CompilesCounted(P.RIP(0)));
  CHECK(T.Find(P.RIP(0)).HostCode != 0);
}

TEST_CASE("TwoSteps - a process stops counting after a number of units, and a forked child starts anew") {
  Process P;
  Process::GuestThread T {P.CTX.get()};
  uint32_t Counted {};
  for (uint32_t i = 0; i < Process::Limit; ++i) {
    Counted += T.CompilesCounted(P.RIP(i));
  }
  CHECK(Counted == Process::Limit);
  CHECK_FALSE(T.CompilesCounted(P.RIP(Process::Limit)));
  CHECK(T.Find(P.RIP(Process::Limit)).HostCode != 0);
  // Units that count already still get their second step, and that makes no room for new ones.
  CHECK(T.CompileHot(P.RIP(0)) != 0);
  CHECK_FALSE(T.Find(P.RIP(0)).Counted);
  CHECK_FALSE(T.CompilesCounted(P.RIP(Process::Limit + 1)));

  // Code that is missing in a function that began with the first step gets a unit from the start of the function, not one from the middle.
  const auto Start = P.RIP(1), Zero = Start + Process::Zero;
  CHECK(T.Find(Start).Counted);
  CHECK_FALSE(T.CompilesCounted(Zero));
  CHECK(T.Find(Zero).HostCode != 0);
  CHECK(T.Find(Start).HostCode != 0);
  CHECK_FALSE(T.Find(Start).Counted);

  // Another thread of the process has no count of its own.
  {
    Process::GuestThread Other {P.CTX.get()};
    CHECK_FALSE(Other.CompilesCounted(P.RIP(Process::Limit + 2)));
  }

  P.CTX->LockBeforeFork(T.Thread);
  const pid_t Child = ::fork();
  if (Child == 0) {
    ::alarm(10);
  }
  P.CTX->UnlockAfterFork(T.Thread, Child == 0);
  if (Child == 0) {
    ::_exit(T.CompilesCounted(P.RIP(Process::Limit + 3)) ? 0 : 1);
  }
  REQUIRE(Child > 0);
  int Status {};
  REQUIRE(::waitpid(Child, &Status, 0) == Child);
  CHECK(Status == 0);
  CHECK_FALSE(T.CompilesCounted(P.RIP(Process::Limit + 3)));
}

TEST_CASE("TwoSteps - threads share the limit") {
  constexpr uint32_t NumThreads = 4;
  Process P;
  std::vector<std::unique_ptr<Process::GuestThread>> Guests;
  for (uint32_t i = 0; i < NumThreads; ++i) {
    Guests.push_back(std::make_unique<Process::GuestThread>(P.CTX.get()));
  }
  std::atomic<uint32_t> Next {}, Counted {};
  std::vector<std::thread> Threads;
  for (auto& Guest : Guests) {
    Threads.emplace_back([&] {
      for (uint32_t i; (i = Next++) < 2 * Process::Limit;) {
        Counted += Guest->CompilesCounted(P.RIP(i));
      }
    });
  }
  for (auto& Thread : Threads) {
    Thread.join();
  }
  // Each of the others can be on its last one when the limit is reached.
  CHECK(Counted >= Process::Limit);
  CHECK(Counted < Process::Limit + NumThreads);
}
