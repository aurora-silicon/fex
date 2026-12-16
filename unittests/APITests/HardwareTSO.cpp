// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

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

struct TSOInsnCounts {
  size_t SoftwareTSO {}; // ldapur / stlur / ldar / stlr / dmb
};

bool IsSoftwareTSOInsn(uint32_t W) {
  // LDAPUR (32/64-bit, RCPC2): size=1x, 011001, 01, 0, imm9, 00, Rn, Rt => (W & 0xBFE00C00) == 0x99400000
  if ((W & 0xBFE00C00U) == 0x99400000U) {
    return true;
  }
  // STLUR (32/64-bit, RCPC2): size=1x, 011001, 00, 0, imm9, 00, Rn, Rt => (W & 0xBFE00C00) == 0x99000000
  if ((W & 0xBFE00C00U) == 0x99000000U) {
    return true;
  }
  // LDAR / LDAPR (32/64-bit): 1x 001000 11 0 11111 1 11111 Rn Rt / 1x 111000 101 11111 1100 00 Rn Rt
  if ((W & 0xBFFFFC00U) == 0x88DFFC00U || (W & 0xBFFFFC00U) == 0xB8BFC000U) {
    return true;
  }
  // STLR (32/64-bit): 1x 001000 10 0 11111 1 11111 Rn Rt
  if ((W & 0xBFFFFC00U) == 0x889FFC00U) {
    return true;
  }
  // DMB: 11010101 00 000011 0011 CRm 101 11111
  if ((W & 0xFFFFF0FFU) == 0xD50330BFU) {
    return true;
  }
  return false;
}

TSOInsnCounts CountSoftwareTSO(const FEXCore::CPU::CPUBackend::CompiledCode& Code, uint64_t GuestRIP) {
  REQUIRE(Code.BlockBegin != nullptr);
  REQUIRE(Code.EntryPoints.contains(GuestRIP));
  const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Code.BlockBegin);
  const uint8_t* EntryPtr = Code.EntryPoints.at(GuestRIP);
  const uint8_t* CodeEnd = Code.BlockBegin + Header->OffsetToBlockTail;
  REQUIRE(CodeEnd > EntryPtr);

  const uint32_t* Insns = reinterpret_cast<const uint32_t*>(EntryPtr);
  const size_t Count = static_cast<size_t>(CodeEnd - EntryPtr) / 4;
  TSOInsnCounts Res {};
  for (size_t i = 0; i < Count; ++i) {
    if (IsSoftwareTSOInsn(Insns[i])) {
      ++Res.SoftwareTSO;
    }
  }
  return Res;
}

struct HardwareTSOEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodePage {};

  HardwareTSOEnv(bool EnableHardwareTSO, bool EnableMonoHacks) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MONOHACKS, EnableMonoHacks ? "1" : "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.IsInstCountCI = false;
    HostFeatures.SupportsRCPC = true;
    HostFeatures.SupportsTSOImm9 = true;
    HostFeatures.SupportsHardwareTSO = EnableHardwareTSO;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    CHECK(CTX->IsHardwareTSOSupported() == EnableHardwareTSO);

    if (EnableMonoHacks) {
      CTX->MarkMonoDetected();
    }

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

    CodePage = static_cast<uint8_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(CodePage != MAP_FAILED);
  }

  ~HardwareTSOEnv() {
    if (CodePage && CodePage != MAP_FAILED) {
      munmap(CodePage, 4096);
    }
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  FEXCore::CPU::CPUBackend::CompiledCode Compile(const fextl::vector<uint8_t>& Bytes) {
    memcpy(CodePage, Bytes.data(), Bytes.size());
    const uint64_t GuestRIP = reinterpret_cast<uint64_t>(CodePage);
    auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 64, false, false);
    auto Res = Impl->CompileCode(Thread, GuestRIP, 64);
    REQUIRE(Res.CompiledCode.BlockBegin != nullptr);
    return Res.CompiledCode;
  }
};
} // namespace

TEST_CASE("HardwareTSO - HostFeaturesHash includes SupportsHardwareTSO") {
  FEXCore::HostFeatures Base {};
  Base.SupportsHardwareTSO = false;

  FEXCore::HostFeatures WithHWTSO = Base;
  WithHWTSO.SupportsHardwareTSO = true;

  const auto BaseHash = Base.HashForCaching();
  const auto HWTSOHash = WithHWTSO.HashForCaching();

  CHECK(BaseHash.HostFeaturesHash != HWTSOHash.HostFeaturesHash);
  CHECK(std::memcmp(&BaseHash.ProcessFeaturesHash, &HWTSOHash.ProcessFeaturesHash, sizeof(BaseHash.ProcessFeaturesHash)) == 0);
}

TEST_CASE("HardwareTSO - VolatileMetadata ForceEnabled does not override HW-TSO") {
  // mov eax, [rdi + 0x10]; mov [rdi + 0x18], eax; ret
  const fextl::vector<uint8_t> GuestBytes = {
    0x8B, 0x47, 0x10,
    0x89, 0x47, 0x18,
    0xC3,
  };

  // Without HW-TSO: VolatileMetadata ForceEnabled must emit software TSO barriers.
  {
    HardwareTSOEnv Env(false, false);
    const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodePage);
    FEXCore::IntervalList<uint64_t> ValidRanges;
    ValidRanges.Insert({Base, Base + 4096});
    fextl::set<uint64_t> VolatileInsts = {Base, Base + 3};
    {
      std::unique_lock lk(Env.CTX->GetCodeInvalidationMutex());
      Env.CTX->AddForceTSOInformation(ValidRanges, std::move(VolatileInsts));
    }

    const auto Code = Env.Compile(GuestBytes);
    const auto Counts = CountSoftwareTSO(Code, Base);
    CHECK(Counts.SoftwareTSO >= 2);
  }

  // With HW-TSO: VolatileMetadata ForceEnabled must NOT emit software TSO barriers.
  {
    HardwareTSOEnv Env(true, false);
    const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodePage);
    FEXCore::IntervalList<uint64_t> ValidRanges;
    ValidRanges.Insert({Base, Base + 4096});
    fextl::set<uint64_t> VolatileInsts = {Base, Base + 3};
    {
      std::unique_lock lk(Env.CTX->GetCodeInvalidationMutex());
      Env.CTX->AddForceTSOInformation(ValidRanges, std::move(VolatileInsts));
    }

    const auto Code = Env.Compile(GuestBytes);
    const auto Counts = CountSoftwareTSO(Code, Base);
    CHECK(Counts.SoftwareTSO == 0);
  }
}

TEST_CASE("HardwareTSO - MonoHacks FLAG_FORCE_TSO does not override HW-TSO") {
  // Unity ringbuffer displacements (0x80 / 0x84):
  // mov eax, [rdi + 0x80]; mov [rdi + 0x84], eax; ret
  const fextl::vector<uint8_t> GuestBytes = {
    0x8B, 0x87, 0x80, 0x00, 0x00, 0x00,
    0x89, 0x87, 0x84, 0x00, 0x00, 0x00,
    0xC3,
  };

  // Without HW-TSO: MonoHacks forces TSO on 0x80/0x84 displacements.
  {
    HardwareTSOEnv Env(false, true);
    const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodePage);
    const auto Code = Env.Compile(GuestBytes);
    const auto Counts = CountSoftwareTSO(Code, Base);
    CHECK(Counts.SoftwareTSO >= 2);
  }

  // With HW-TSO: MonoHacks must NOT emit software TSO barriers.
  {
    HardwareTSOEnv Env(true, true);
    const uint64_t Base = reinterpret_cast<uint64_t>(Env.CodePage);
    const auto Code = Env.Compile(GuestBytes);
    const auto Counts = CountSoftwareTSO(Code, Base);
    CHECK(Counts.SoftwareTSO == 0);
  }
}

namespace {
class SimpleTestThread final : public FEXCore::Threads::Thread {
public:
  SimpleTestThread(FEXCore::Threads::ThreadFunc Func, void* Arg) {
    Joinable = pthread_create(&Handle, nullptr, Func, Arg) == 0;
  }
  ~SimpleTestThread() override {
    if (Joinable) {
      pthread_join(Handle, nullptr);
    }
  }
  bool joinable() override {
    return Joinable;
  }
  bool join(void** ret) override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_join(Handle, ret) == 0;
  }
  bool detach() override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_detach(Handle) == 0;
  }
  bool IsSelf() override {
    return Joinable && pthread_equal(pthread_self(), Handle) != 0;
  }

private:
  pthread_t Handle {};
  bool Joinable {};
};
} // namespace

TEST_CASE("HardwareTSO - SetHardwareTSOSupport keeps DiskCache machine bucket in agreement") {
  std::string Template = (std::filesystem::temp_directory_path() / "fex-hwtso-cache-XXXXXX").string();
  char* Made = mkdtemp(Template.data());
  REQUIRE(Made != nullptr);
  const std::filesystem::path TempDir = Made;

  FEXCore::Threads::Thread::SetInternalPointers({
    .CreateThread = [](FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags,
                       const char*) -> fextl::unique_ptr<FEXCore::Threads::Thread> {
      return fextl::make_unique<SimpleTestThread>(Func, Arg);
    },
    .CleanupAfterFork = []() {},
  });

  auto MakeBucket = [&](bool InitialHWTSO, bool ToggleBeforeInit, bool ToggleAfterInit) -> uint64_t {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, TempDir.string() + "/");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPRUNESTALEENTRIES, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.SupportsHardwareTSO = InitialHWTSO;
    auto CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    DummySignalDelegator SignalDelegation;
    DummySyscallHandler SyscallHandler;
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    if (ToggleBeforeInit) {
      CTX->SetHardwareTSOSupport(true);
    }
    REQUIRE(CTX->InitCore());
    if (ToggleAfterInit) {
      CTX->SetHardwareTSOSupport(true);
    }
    auto* Impl = static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
    const uint64_t MachineBucket = Impl->DiskCache.GetBucketHash().high64;
    CHECK(Impl->DiskCache.IsWritingDiskCache());
    CTX.reset();
    FEXCore::Config::Shutdown();
    return MachineBucket;
  };

  const uint64_t SoftBucket = MakeBucket(false, false, false);
  const uint64_t DirectHWBucket = MakeBucket(true, false, false);
  const uint64_t RetryBeforeInitBucket = MakeBucket(false, true, false);
  const uint64_t RetryAfterInitBucket = MakeBucket(false, false, true);

  CHECK(SoftBucket != DirectHWBucket);
  CHECK(RetryBeforeInitBucket == DirectHWBucket);
  CHECK(RetryAfterInitBucket == DirectHWBucket);

  std::error_code EC;
  std::filesystem::remove_all(TempDir, EC);
}
