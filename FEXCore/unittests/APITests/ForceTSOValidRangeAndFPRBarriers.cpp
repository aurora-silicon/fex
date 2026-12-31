// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/IntervalList.h>
#include <FEXCore/fextl/set.h>

#include <aarch64/decoder-aarch64.h>
#include <aarch64/disasm-aarch64.h>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string_view>

namespace {
class SignalDelegator final : public FEXCore::SignalDelegator { };

class SyscallHandler final : public FEXCore::HLE::SyscallHandler {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }
  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }
};

struct ForceTSOTestContext {
  SignalDelegator Signals;
  SyscallHandler Syscalls;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};

  ForceTSOTestContext() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");

    FEXCore::HostFeatures Features {};
    Features.SupportsTSOImm9 = true;
    Features.SupportsRCPC = true;
    Features.SupportsHardwareTSO = false;
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetHardwareTSOSupport(false);
    CTX->SetSignalDelegator(&Signals);
    CTX->SetSyscallHandler(&Syscalls);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread);

    using CPUState = FEXCore::Core::CPUState;
    static CPUState::gdt_segment GDT[32] {};
    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    State.cs_idx = CPUState::DEFAULT_USER_CS << 3;
    CPUState::GetSegmentFromIndex(State, State.cs_idx)->L = 1;
  }

  ~ForceTSOTestContext() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  struct BarrierCounts {
    unsigned AcquireLoads {};
    unsigned ReleaseStores {};
    unsigned DmbIshld {};
    unsigned DmbIsh {};
  };

  BarrierCounts CompileAndCount(const uint8_t* Code, size_t Len) {
    const auto RIP = reinterpret_cast<uintptr_t>(Code);
    CTX->CompileRIPCount(Thread, RIP, Len);
    const auto HostPC = Thread->LookupCache->FindBlock(Thread, RIP);
    REQUIRE(HostPC != 0);
    const auto Block = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->GetBlockInfoFromHostPC(Thread, HostPC);
    REQUIRE(Block.InlineTail != nullptr);

    vixl::aarch64::Disassembler Disasm;
    vixl::aarch64::Decoder Decoder;
    Decoder.AppendVisitor(&Disasm);
    BarrierCounts Counts {};
    for (auto PC = HostPC; PC < reinterpret_cast<uintptr_t>(Block.InlineTail); PC += 4) {
      Decoder.Decode(reinterpret_cast<const vixl::aarch64::Instruction*>(PC));
      const std::string_view Inst = Disasm.GetOutput();
      Counts.AcquireLoads += Inst.starts_with("ldapr") || Inst.starts_with("ldapur") || Inst.starts_with("ldar");
      Counts.ReleaseStores += Inst.starts_with("stlr") || Inst.starts_with("stlur");
      Counts.DmbIshld += (Inst == "dmb ishld");
      Counts.DmbIsh += (Inst == "dmb ish");
    }
    return Counts;
  }
};
} // namespace

TEST_CASE_METHOD(ForceTSOTestContext,
                 "ForceTSOValidRange disables SW-TSO on zero-volatile blocks and emits FPR half-barriers on ForceEnabled", "[ForceTSO]") {
  alignas(4096) std::array<uint8_t, 4096> Code {};

  // Block 0 (outside ForceTSOValidRanges): mov eax, [rdi]; mov [rsi], eax; ud2
  constexpr uint8_t GPRLoadStore[] = {0x8b, 0x07, 0x89, 0x06, 0x0f, 0x0b};
  // Block 1 (inside ForceTSOValidRanges, zero volatile instructions): mov eax, [rdi]; mov [rsi], eax; ud2
  // Block 2 (inside ForceTSOValidRanges, explicit volatile SSE load+store): movaps xmm0, [rdi]; movaps [rsi], xmm0; ud2
  constexpr uint8_t SSELoadStore[] = {0x0f, 0x28, 0x07, 0x0f, 0x29, 0x06, 0x0f, 0x0b};

  uint8_t* OutsideBlock = Code.data() + 0;
  uint8_t* ValidRangeZeroVolBlock = Code.data() + 64;
  uint8_t* ValidRangeVolSSEBlock = Code.data() + 128;

  std::memcpy(OutsideBlock, GPRLoadStore, sizeof(GPRLoadStore));
  std::memcpy(ValidRangeZeroVolBlock, GPRLoadStore, sizeof(GPRLoadStore));
  std::memcpy(ValidRangeVolSSEBlock, SSELoadStore, sizeof(SSELoadStore));

  // Register ForceTSOValidRanges covering [Code+64, Code+256) with empty ForceTSOInstructions first.
  {
    std::unique_lock Lock {CTX->GetCodeInvalidationMutex()};
    FEXCore::IntervalList<uint64_t> ValidRanges;
    ValidRanges.Insert({reinterpret_cast<uint64_t>(ValidRangeZeroVolBlock), reinterpret_cast<uint64_t>(Code.data() + 256)});
    fextl::set<uint64_t> EmptyVol {};
    CTX->AddForceTSOInformation(ValidRanges, std::move(EmptyVol));
  }

  // Outside valid range: software TSO remains active.
  const auto OutsideCounts = CompileAndCount(OutsideBlock, sizeof(GPRLoadStore));
  CHECK(OutsideCounts.AcquireLoads >= 1);
  CHECK(OutsideCounts.ReleaseStores >= 1);

  // Inside valid range with zero volatile instructions (even when ForceTSOInstructions is empty): ForceDisabled.
  const auto ZeroVolCounts = CompileAndCount(ValidRangeZeroVolBlock, sizeof(GPRLoadStore));
  CHECK(ZeroVolCounts.AcquireLoads == 0);
  CHECK(ZeroVolCounts.ReleaseStores == 0);

  // Now register explicit volatile SSE load & store inside the valid range while VectorTSOEnabled == false.
  {
    std::unique_lock Lock {CTX->GetCodeInvalidationMutex()};
    FEXCore::IntervalList<uint64_t> ValidRanges;
    fextl::set<uint64_t> VolInsts;
    VolInsts.insert(reinterpret_cast<uint64_t>(ValidRangeVolSSEBlock));     // movaps xmm0, [rdi]
    VolInsts.insert(reinterpret_cast<uint64_t>(ValidRangeVolSSEBlock + 3)); // movaps [rsi], xmm0
    CTX->AddForceTSOInformation(ValidRanges, std::move(VolInsts));
  }

  const auto VolSSECounts = CompileAndCount(ValidRangeVolSSEBlock, sizeof(SSELoadStore));
  CHECK(VolSSECounts.DmbIshld >= 1);
  CHECK(VolSSECounts.DmbIsh >= 1);
}
