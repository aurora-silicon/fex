// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/SignalScopeGuards.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <shared_mutex>
#include <utility>

using FEXCore::GuestToHostMap;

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
    return {0, UINT64_MAX, true};
  }
};

// A thread whose caches move between generations made of fake host code, which never runs.
struct MoveEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  GuestToHostMap* OrigShared {};
  static constexpr uint64_t Page = 0x10000;
  static constexpr uint64_t A = Page, B = Page + 0x10;

  MoveEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    CTX = FEXCore::Context::Context::CreateNewContext(FEX::FetchHostFeatures(true));
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);
    OrigShared = Thread->LookupCache->Shared;
  }

  ~MoveEnv() {
    Thread->LookupCache->Shared = OrigShared;
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  static void Add(GuestToHostMap& Map, uint64_t Guest, uint64_t Host) {
    auto lk = Map.AcquireWriteLock();
    const std::array Pages {Page};
    const std::array Entries {Guest};
    Map.AddBlockMapping(Guest, Pages, reinterpret_cast<void*>(Host), lk);
    Map.AddBlockExecutableRange(Entries, Page, 0x1000, lk);
  }

  auto SharedLock() {
    return FEXCore::GuardSignalDeferringSection<std::shared_lock>(CTX->GetCodeInvalidationMutex(), Thread);
  }

  // Runs Guest from Map once, which caches it in the thread's L1
  void Run(GuestToHostMap& Map, uint64_t Guest) {
    Thread->LookupCache->Shared = &Map;
    auto lk = SharedLock();
    REQUIRE(Thread->LookupCache->FindBlock(Thread, Guest));
  }

  void Move(GuestToHostMap& Map) {
    auto lk = SharedLock();
    Thread->LookupCache->MoveToGuestToHostMap(Map);
  }

  // What the thread's L1 holds for Guest: the lookup finds nothing past it
  uint64_t Cached(uint64_t Guest) {
    GuestToHostMap Empty;
    auto* Prev = std::exchange(Thread->LookupCache->Shared, &Empty);
    uint64_t Host;
    {
      auto lk = SharedLock();
      Host = Thread->LookupCache->FindBlock(Thread, Guest);
    }
    Thread->LookupCache->Shared = Prev;
    return Host;
  }
};
} // namespace

TEST_CASE("CodeBufferMove - moving keeps the entries the new generation has, pointed at its code") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  MoveEnv::Add(Old, MoveEnv::B, 0x2000);
  MoveEnv::Add(New, MoveEnv::A, 0x5000);
  Env.Run(Old, MoveEnv::A);
  Env.Run(Old, MoveEnv::B);
  CHECK(Env.Cached(MoveEnv::A) == 0x1000);

  Env.Move(New);
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
  CHECK(Env.Cached(MoveEnv::B) == 0);
  // The thread ran A, so the next turnover carries it on
  CHECK(New.FindBlock(MoveEnv::A, New.AcquireReadLock())->Used);
}

TEST_CASE("CodeBufferMove - entries of a retired generation come back from the new one") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  MoveEnv::Add(New, MoveEnv::A, 0x5000);
  Env.Run(Old, MoveEnv::A);
  {
    // As RetireOldCodeBuffers does
    auto lk = FEXCore::GuardSignalDeferringSection(Env.CTX->GetCodeInvalidationMutex(), Env.Thread);
    Env.Thread->LookupCache->InvalidateAllCachedCode();
  }
  CHECK(Env.Cached(MoveEnv::A) == 0);

  Env.Move(New);
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
}

TEST_CASE("CodeBufferMove - entries waiting for carried blocks come back once they are there") {
  MoveEnv Env;
  GuestToHostMap Old, New;
  MoveEnv::Add(Old, MoveEnv::A, 0x1000);
  MoveEnv::Add(Old, MoveEnv::B, 0x2000);
  MoveEnv::Add(New, MoveEnv::A, 0x5000);
  New.CarryPending = true;
  Env.Run(Old, MoveEnv::A);
  Env.Run(Old, MoveEnv::B);

  Env.Move(New);
  CHECK(Env.Cached(MoveEnv::A) == 0x5000);
  CHECK(Env.Cached(MoveEnv::B) == 0);

  MoveEnv::Add(New, MoveEnv::B, 0x6000);
  {
    auto lk = Env.SharedLock();
    Env.Thread->LookupCache->RetargetCarriedCode();
  }
  CHECK(Env.Cached(MoveEnv::B) == 0);

  New.CarryPending = false;
  {
    auto lk = Env.SharedLock();
    Env.Thread->LookupCache->RetargetCarriedCode();
  }
  CHECK(Env.Cached(MoveEnv::B) == 0x6000);
}
