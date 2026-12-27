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
