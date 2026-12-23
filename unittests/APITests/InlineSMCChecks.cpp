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

  Process() {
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

    Code = static_cast<uint8_t*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Code != MAP_FAILED);
  }
  ~Process() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    munmap(Code, 4096);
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
