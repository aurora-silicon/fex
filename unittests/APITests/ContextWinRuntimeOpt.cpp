// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"
#include "Windows/Common/HotSMCPageTracker.h"
#include "Windows/Common/SharedMutex.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <optional>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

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
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, false};
  }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
};
} // namespace

TEST_CASE("EntryCompileLocks and SharedMutex 128B cache-line isolation", "[ContextWinRuntimeOpt]") {
  static_assert(alignof(FEXCore::Context::ContextImpl::PaddedEntryCompileLock) == 128);
  static_assert(sizeof(FEXCore::Context::ContextImpl::PaddedEntryCompileLock) == 128);
  static_assert(alignof(FEX::Windows::SharedMutex) >= 128);

  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();

  auto Ctx = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(Ctx.get());
  for (size_t i = 0; i < 8; ++i) {
    const auto Addr = reinterpret_cast<uintptr_t>(&Impl->EntryCompileLocks[i].Lock);
    CHECK(Addr % 128 == 0);
    if (i > 0) {
      const auto PrevAddr = reinterpret_cast<uintptr_t>(&Impl->EntryCompileLocks[i - 1].Lock);
      CHECK(Addr - PrevAddr == 128);
    }
  }

  Ctx.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("HotSMCPageTracker sparse mask and ClearRange stress parity", "[ContextWinRuntimeOpt]") {
  FEX::Windows::HotSMCPageTracker Tracker;
  constexpr uint64_t PageSize = 0x1000;
  constexpr uint64_t Window = 500;

  // Sparse insertions across distant sets, then huge ClearRange covering a subset.
  constexpr uint64_t Base = 0x1000'0000ULL;
  const std::array<uint64_t, 5> Pages {
    Base + 0 * PageSize, Base + 17 * PageSize, Base + 512 * PageSize, Base + 9999 * PageSize, Base + 50000 * PageSize,
  };

  for (size_t i = 0; i < Pages.size(); ++i) {
    REQUIRE_FALSE(Tracker.RecordFault(Pages[i], 10 + i, Window));
  }
  REQUIRE(Tracker.GetActiveEntries() == Pages.size());

  // Large ClearRange spanning [Base + 16 pages, Base + 20000 pages) removes pages[1..3].
  Tracker.ClearRange(Base + 16 * PageSize, Base + 20000 * PageSize);
  REQUIRE(Tracker.GetActiveEntries() == 2);

  // Pages[0] and Pages[4] survived and promote on 2nd fault; Pages[2] was cleared.
  REQUIRE(Tracker.RecordFault(Pages[0], 100, Window));
  REQUIRE(Tracker.RecordFault(Pages[4], 101, Window));
  REQUIRE(Tracker.GetActiveEntries() == 0);
  REQUIRE_FALSE(Tracker.RecordFault(Pages[2], 102, Window));
  REQUIRE(Tracker.GetActiveEntries() == 1);

  // Clear() resets sparse mask and allows clean re-insertion.
  Tracker.Clear();
  REQUIRE(Tracker.GetActiveEntries() == 0);
  REQUIRE_FALSE(Tracker.RecordFault(Pages[2], 110, Window));
  REQUIRE(Tracker.RecordFault(Pages[2], 120, Window));
  REQUIRE(Tracker.GetActiveEntries() == 0);

  // Randomized stress over a single colliding set and scattered sets to ensure ActiveEntries
  // and per-set non-empty mask stay 100% consistent across promotions, evictions, and clears.
  uint64_t Rng = 0x9E3779B97F4A7C15ULL;
  auto NextRand = [&]() -> uint64_t {
    Rng ^= Rng >> 12;
    Rng ^= Rng << 25;
    Rng ^= Rng >> 27;
    return Rng * 0x2545F4914F6CDD1DULL;
  };

  uint64_t Now = 1000;
  for (size_t Step = 0; Step < 4000; ++Step) {
    const uint64_t Op = NextRand() % 20;
    if (Op == 0) {
      Tracker.Clear();
      REQUIRE(Tracker.GetActiveEntries() == 0);
    } else if (Op <= 2) {
      const uint64_t StartPage = Base + (NextRand() % 2048) * PageSize;
      const uint64_t LenPages = 1 + (NextRand() % 600);
      Tracker.ClearRange(StartPage, StartPage + LenPages * PageSize);
    } else {
      const uint64_t Page = Base + (NextRand() % 2048) * PageSize;
      Now += 1 + (NextRand() % 5);
      (void)Tracker.RecordFault(Page, Now, Window);
    }
  }
  Tracker.Clear();
  REQUIRE(Tracker.GetActiveEntries() == 0);
}

TEST_CASE("Contiguous AVX XMM round-trip, fast-path RIP/FPCR/EFLAGS, and pre-lock L3 hit", "[ContextWinRuntimeOpt]") {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  auto Features = FEX::FetchHostFeatures(true);
  // Exercise Apple Silicon non-SVE256 AVX register layout (contiguous xmm.sse.data + avx_high).
  Features.ProcessFeatures.SupportsAVX = true;
  Features.ProcessFeatures.SupportsSVE256 = false;
  auto Ctx = FEXCore::Context::Context::CreateNewContext(Features);
  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(Ctx.get());
  Ctx->SetSignalDelegator(&SignalDelegation);
  Ctx->SetSyscallHandler(&SyscallHandler);
  REQUIRE(Ctx->InitCore());

  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  auto InitThreadGDT = [&](FEXCore::Core::InternalThreadState* T) {
    auto* Frame = T->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);
  };

  auto* Thread = Ctx->CreateThread();
  REQUIRE(Thread != nullptr);
  InitThreadGDT(Thread);

  // 1. Contiguous AVX XMM + YMM-high round-trip via SetXMMRegistersFromState / ReconstructXMMRegisters.
  std::array<__uint128_t, 16> InLo {};
  std::array<__uint128_t, 16> InHi {};
  for (size_t i = 0; i < 16; ++i) {
    auto* LoBytes = reinterpret_cast<uint8_t*>(&InLo[i]);
    auto* HiBytes = reinterpret_cast<uint8_t*>(&InHi[i]);
    for (size_t b = 0; b < 16; ++b) {
      LoBytes[b] = static_cast<uint8_t>(i * 17 + b + 1);
      HiBytes[b] = static_cast<uint8_t>(0xA0 + i * 13 + b);
    }
  }
  Ctx->SetXMMRegistersFromState(Thread, InLo.data(), InHi.data());
  std::array<__uint128_t, 16> OutLo {};
  std::array<__uint128_t, 16> OutHi {};
  Ctx->ReconstructXMMRegisters(Thread, OutLo.data(), OutHi.data());
  CHECK(std::memcmp(InLo.data(), OutLo.data(), sizeof(InLo)) == 0);
  CHECK(std::memcmp(InHi.data(), OutHi.data(), sizeof(InHi)) == 0);

  // SSE-only (null AVX high) round-trip.
  std::array<__uint128_t, 16> OutLoOnly {};
  Ctx->ReconstructXMMRegisters(Thread, OutLoOnly.data(), nullptr);
  CHECK(std::memcmp(InLo.data(), OutLoOnly.data(), sizeof(InLo)) == 0);

  // 2. Compile a simple x86-64 block (add rax, rbx; xor rcx, rdx; ret) and verify fast-path
  //    state queries (HasPendingState, RestoreFPCRFromHostPC, ReconstructCompactedEFLAGS, RestoreRIPFromHostPC)
  //    plus pre-lock L3 cache hits after L1 flush across multiple threads.
  void* GuestMem = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(GuestMem != MAP_FAILED);
  const std::array<uint8_t, 7> Code {
    0x48, 0x01, 0xD8, // add rax, rbx
    0x48, 0x31, 0xD1, // xor rcx, rdx
    0xC3,             // ret
  };
  std::memcpy(GuestMem, Code.data(), Code.size());
  const uint64_t GuestRIP = reinterpret_cast<uint64_t>(GuestMem);

  const uint64_t HostEntry = Impl->CompileBlock(Thread->CurrentFrame, GuestRIP);
  REQUIRE(HostEntry != 0);

  // Fast-path queries on compiled block entry PC.
  CHECK(Ctx->RestoreRIPFromHostPC(Thread, HostEntry) == GuestRIP);
  CHECK_FALSE(Ctx->HasPendingState(Thread, HostEntry));
  constexpr uint64_t TestFPCR = 0x0000'0000'0100'0000ULL;
  CHECK(Ctx->RestoreFPCRFromHostPC(Thread, HostEntry, TestFPCR) == TestFPCR);
  const std::array<uint64_t, 32> ZeroGPRs {};
  const uint32_t EFlags = Ctx->ReconstructCompactedEFLAGS(Thread, HostEntry, ZeroGPRs.data(), 0);
  CHECK((EFlags & (1U << 1)) != 0); // Reserved bit 1 always set

  // Flush Thread's L1 cache while keeping L3 populated, then verify CompileBlock hits pre-lock L3 fast path
  // and returns the exact same host entry pointer across concurrent worker threads.
  const size_t NumL1Sets = Thread->LookupCache->GetScaledL1PointerMask() / sizeof(FEXCore::LookupCache::L1Set) + 1;
  FEXCore::LookupCache::ClearL1Table(reinterpret_cast<FEXCore::LookupCache::L1Set*>(Thread->LookupCache->GetL1Pointer()), NumL1Sets);
  CHECK(Thread->LookupCache->LookupL1(GuestRIP) == 0);
  CHECK(Impl->CompileBlock(Thread->CurrentFrame, GuestRIP) == HostEntry);
  CHECK(Thread->LookupCache->LookupL1(GuestRIP) == HostEntry);

  constexpr unsigned NumWorkers = 4;
  std::vector<FEXCore::Core::InternalThreadState*> WorkerThreads(NumWorkers);
  for (unsigned i = 0; i < NumWorkers; ++i) {
    WorkerThreads[i] = Ctx->CreateThread();
    REQUIRE(WorkerThreads[i] != nullptr);
    InitThreadGDT(WorkerThreads[i]);
  }
  std::atomic<bool> Go {false};
  std::array<uint64_t, NumWorkers> WorkerResults {};
  std::vector<std::thread> Threads;
  Threads.reserve(NumWorkers);
  for (unsigned i = 0; i < NumWorkers; ++i) {
    Threads.emplace_back([&, i] {
      while (!Go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      WorkerResults[i] = Impl->CompileBlock(WorkerThreads[i]->CurrentFrame, GuestRIP);
    });
  }
  Go.store(true, std::memory_order_release);
  for (auto& T : Threads) {
    T.join();
  }
  for (unsigned i = 0; i < NumWorkers; ++i) {
    CHECK(WorkerResults[i] == HostEntry);
    Ctx->DestroyThread(WorkerThreads[i]);
  }

  munmap(GuestMem, 0x1000);
  Ctx->DestroyThread(Thread);
  Ctx.reset();
  FEXCore::Config::Shutdown();
}

TEST_CASE("HotSMCPageTracker 8-way SetOccupiedMask eviction and hole reuse", "[ContextWinRuntimeOpt]") {
  FEX::Windows::HotSMCPageTracker Tracker;
  constexpr uint64_t PageSize = 0x1000;
  constexpr uint64_t Window = 100;
  // All addresses map to SetIdx == 0 because GetSetIndex computes
  // (PageIndex ^ (PageIndex >> 10) ^ (PageIndex >> 20)) & 1023, and ((k << 10) | k)
  // cancels bits [9:0] identically to 0 for k in [1, 1023].
  auto SameSetPage = [](uint64_t k) -> uint64_t {
    const uint64_t PageIdx = (k << 10) | k;
    return PageIdx * PageSize;
  };

  // Fill all 8 ways of set 0: k == 1 expires at tick 115 (115 - 10 = 105 > 100),
  // while k == 2..8 stay fresh within Window (timestamps 50..56).
  REQUIRE_FALSE(Tracker.RecordFault(SameSetPage(1), 10, Window));
  for (uint64_t k = 2; k <= 8; ++k) {
    REQUIRE_FALSE(Tracker.RecordFault(SameSetPage(k), 48 + k, Window));
  }
  REQUIRE(Tracker.GetActiveEntries() == 8);

  // 9th distinct page in set 0 must deterministically evict the expired entry (k == 1).
  REQUIRE_FALSE(Tracker.RecordFault(SameSetPage(9), 115, Window));
  REQUIRE(Tracker.GetActiveEntries() == 8);

  // Clear two middle pages (k == 4 and k == 6), creating non-contiguous holes in SetOccupiedMask.
  Tracker.ClearRange(SameSetPage(4), SameSetPage(4) + PageSize);
  Tracker.ClearRange(SameSetPage(6), SameSetPage(6) + PageSize);
  REQUIRE(Tracker.GetActiveEntries() == 6);

  // Inserting two new pages reuses the two freed bitmask ways without evicting any live entry.
  REQUIRE_FALSE(Tracker.RecordFault(SameSetPage(10), 116, Window));
  REQUIRE_FALSE(Tracker.RecordFault(SameSetPage(11), 117, Window));
  REQUIRE(Tracker.GetActiveEntries() == 8);

  // Every surviving live entry (k == 2, 3, 5, 7, 8, 9, 10, 11) must promote on its 2nd fault
  // and cleanly clear its SetOccupiedMask bit + NonEmptySetsMask when the set empties.
  for (uint64_t k : {2ULL, 3ULL, 5ULL, 7ULL, 8ULL, 9ULL, 10ULL, 11ULL}) {
    REQUIRE(Tracker.RecordFault(SameSetPage(k), 120, Window));
  }
  REQUIRE(Tracker.GetActiveEntries() == 0);

  // Re-inserting k == 1 after eviction/drain starts fresh (count == 1, no stale promotion).
  REQUIRE_FALSE(Tracker.RecordFault(SameSetPage(1), 125, Window));
  REQUIRE(Tracker.GetActiveEntries() == 1);
  REQUIRE(Tracker.RecordFault(SameSetPage(1), 126, Window));
  REQUIRE(Tracker.GetActiveEntries() == 0);
}

TEST_CASE("CompletedEpoch cold compile, SingleCodeBufferLookupCache, and EmptyCallRetStack states", "[ContextWinRuntimeOpt]") {
  FEXCore::Config::Shutdown();
  FEXCore::Config::Initialize();
  FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
  FEXCore::Config::ReloadMetaLayer();
  FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
  FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "0");

  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  auto Ctx = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
  auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(Ctx.get());
  Ctx->SetSignalDelegator(&SignalDelegation);
  Ctx->SetSyscallHandler(&SyscallHandler);
  REQUIRE(Ctx->InitCore());

  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  auto InitThreadGDT = [&](FEXCore::Core::InternalThreadState* T) {
    auto* Frame = T->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);
  };

  auto* Thread = Ctx->CreateThread();
  REQUIRE(Thread != nullptr);
  InitThreadGDT(Thread);

  // 1. SingleCodeBufferLookupCache tracks the sole live shared code buffer.
  CHECK(Impl->GetSingleCodeBufferLookupCache() != nullptr);

  // 2. Uncontended cold compile advances the target stripe's CompletedEpoch exactly once,
  //    and concurrent multi-thread cold compile of distinct & shared RIPs produces consistent entries.
  auto SumCompletedEpochs = [&]() -> uint64_t {
    uint64_t Total = 0;
    for (const auto& Stripe : Impl->EntryCompileLocks) {
      Total += Stripe.CompletedEpoch.load(std::memory_order_acquire);
    }
    return Total;
  };
  void* GuestMem = mmap(nullptr, 0x2000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(GuestMem != MAP_FAILED);
  constexpr size_t NumStubs = 32;
  constexpr size_t StubStride = 64;
  for (size_t s = 0; s < NumStubs; ++s) {
    uint8_t* P = static_cast<uint8_t*>(GuestMem) + s * StubStride;
    // mov eax, imm32; ret
    P[0] = 0xB8;
    const uint32_t Val = static_cast<uint32_t>(0x1000 + s);
    std::memcpy(P + 1, &Val, sizeof(Val));
    P[5] = 0xC3;
  }

  const uint64_t Rip0 = reinterpret_cast<uint64_t>(GuestMem);
  const uint64_t EpochBefore = SumCompletedEpochs();
  const uint64_t Host0 = Impl->CompileBlock(Thread->CurrentFrame, Rip0);
  REQUIRE(Host0 != 0);
  CHECK(SumCompletedEpochs() == EpochBefore + 1);

  // Re-compiling an already cached RIP (L1 hit or L3 hit) must NOT bump CompletedEpoch.
  CHECK(Impl->CompileBlock(Thread->CurrentFrame, Rip0) == Host0);
  CHECK(SumCompletedEpochs() == EpochBefore + 1);

  // Concurrent workers race to compile the same set of cold RIPs.
  constexpr unsigned NumWorkers = 4;
  std::vector<FEXCore::Core::InternalThreadState*> Workers(NumWorkers);
  for (unsigned i = 0; i < NumWorkers; ++i) {
    Workers[i] = Ctx->CreateThread();
    REQUIRE(Workers[i] != nullptr);
    InitThreadGDT(Workers[i]);
  }
  std::array<std::array<uint64_t, NumStubs>, NumWorkers> Compiled {};
  std::atomic<bool> Start {false};
  std::vector<std::thread> Pool;
  Pool.reserve(NumWorkers);
  for (unsigned w = 0; w < NumWorkers; ++w) {
    Pool.emplace_back([&, w] {
      while (!Start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (size_t s = 1; s < NumStubs; ++s) {
        const uint64_t Rip = reinterpret_cast<uint64_t>(GuestMem) + s * StubStride;
        Compiled[w][s] = Impl->CompileBlock(Workers[w]->CurrentFrame, Rip);
      }
    });
  }
  Start.store(true, std::memory_order_release);
  for (auto& T : Pool) {
    T.join();
  }
  for (size_t s = 1; s < NumStubs; ++s) {
    REQUIRE(Compiled[0][s] != 0);
    for (unsigned w = 1; w < NumWorkers; ++w) {
      CHECK(Compiled[w][s] == Compiled[0][s]);
    }
  }
  for (unsigned i = 0; i < NumWorkers; ++i) {
    Ctx->DestroyThread(Workers[i]);
  }

  // 3. EmptyCallRetStack fast-path state transitions without clobbering CALLRET_EMPTY or active JIT state.
  void* CallRetMem =
    mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(CallRetMem != MAP_FAILED);
  auto* PrevCallRetBase = Thread->CallRetStackBase;
  Thread->CallRetStackBase = static_cast<decltype(Thread->CallRetStackBase)>(CallRetMem);
  auto* Sentinel = static_cast<volatile uint64_t*>(CallRetMem);

  // CALLRET_EMPTY: must skip VirtualDontNeed and leave CALLRET_EMPTY untouched.
  *Sentinel = 0xCAFEBABE12345678ULL;
  Thread->CurrentFrame->State.callret_use = FEXCore::Core::CPUState::CALLRET_EMPTY;
  Impl->EmptyCallRetStack(Thread);
  CHECK(Thread->CurrentFrame->State.callret_use == FEXCore::Core::CPUState::CALLRET_EMPTY);
  CHECK(*Sentinel == 0xCAFEBABE12345678ULL);

  // CALLRET_LEFT: must transition to CALLRET_EMPTY and drop stack pages via VirtualDontNeed.
  *Sentinel = 0xDEADBEEF87654321ULL;
  Thread->CurrentFrame->State.callret_use = FEXCore::Core::CPUState::CALLRET_LEFT;
  Impl->EmptyCallRetStack(Thread);
  CHECK(Thread->CurrentFrame->State.callret_use == FEXCore::Core::CPUState::CALLRET_EMPTY);
  CHECK(*Sentinel == 0ULL);

  // Active JIT thread (neither CALLRET_EMPTY nor CALLRET_LEFT): must NOT overwrite callret_use,
  // while still clearing CallRetStack pages.
  constexpr uint64_t ActiveMarker = 0x0000'7FFF'1234'0000ULL;
  *Sentinel = 0x1122334455667788ULL;
  Thread->CurrentFrame->State.callret_use = ActiveMarker;
  Impl->EmptyCallRetStack(Thread);
  CHECK(Thread->CurrentFrame->State.callret_use == ActiveMarker);
  CHECK(*Sentinel == 0ULL);

  Thread->CallRetStackBase = PrevCallRetBase;
  munmap(CallRetMem, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  munmap(GuestMem, 0x2000);
  Ctx->DestroyThread(Thread);
  Ctx.reset();
  FEXCore::Config::Shutdown();
}
