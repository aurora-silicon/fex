// SPDX-License-Identifier: MIT
// While a loop keeps the upper halves of YMM registers in host registers, the context is out of date. Checks that the state
// reconstruction helpers know where the values are for the whole loop, and only there.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/memory.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sys/mman.h>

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

constexpr size_t CodeSize = 4096;

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Code {};

  TestEnv() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");

    // AVX with 128-bit host vectors.
    auto HostFeatures = FEX::FetchHostFeatures(true);
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;

    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto& State = Thread->CurrentFrame->State;
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CS = FEXCore::Core::CPUState::GetSegmentFromIndex(State, State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CS, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CS, 0xF'FFFFU);
    CS->L = 1;
    CS->D = 0;
    State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CS);

    Code = static_cast<uint8_t*>(::mmap(nullptr, CodeSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Code != MAP_FAILED);
    std::memset(Code, 0xCC, CodeSize);
  }

  ~TestEnv() {
    ::munmap(Code, CodeSize);
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }

  struct HostCode {
    uint64_t Begin, End;
  };

  HostCode Compile(std::initializer_list<uint8_t> Bytes) {
    std::memcpy(Code, Bytes.begin(), Bytes.size());
    CTX->CompileRIP(Thread, reinterpret_cast<uint64_t>(Code));
    const uint64_t Entry = Thread->LookupCache->FindBlock(Thread, reinterpret_cast<uint64_t>(Code));
    REQUIRE(Entry != 0);
    const auto [Header, Tail] = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->GetBlockInfoFromHostPC(Thread, Entry);
    REQUIRE(Tail != nullptr);
    return {Entry, reinterpret_cast<uint64_t>(Tail)};
  }

  uint64_t GuestOffset(uint64_t HostPC) {
    return CTX->RestoreRIPFromHostPC(Thread, HostPC) - reinterpret_cast<uint64_t>(Code);
  }
};

using Vector = std::array<uint64_t, 2>;
using HostVectors = std::array<__uint128_t, 32>;

Vector HostValue(uint32_t i) {
  return {0x1000 + i, 0x2000 + i};
}

Vector GuestValue(uint32_t i) {
  return {0x3000 + i, 0x4000 + i};
}

// Which of the guest's upper halves come out of the host registers at HostPC, and out of which one.
std::array<int, 16> Spill(TestEnv& Env, uint64_t HostPC) {
  HostVectors Host;
  for (uint32_t i = 0; i < Host.size(); ++i) {
    const auto Value = HostValue(i);
    std::memcpy(&Host[i], &Value, sizeof(Value));
  }

  auto& High = Env.Thread->CurrentFrame->State.avx_high;
  for (uint32_t i = 0; i < 16; ++i) {
    const auto Value = GuestValue(i);
    std::memcpy(&High[i][0], &Value, sizeof(Value));
  }

  Env.CTX->SpillPinnedVectorState(Env.Thread, HostPC, Host.data());

  std::array<int, 16> Result;
  Result.fill(-1);
  for (uint32_t i = 0; i < 16; ++i) {
    Vector Value;
    std::memcpy(&Value, &High[i][0], sizeof(Value));
    if (Value == GuestValue(i)) {
      continue;
    }
    for (uint32_t j = 0; j < Host.size(); ++j) {
      if (Value == HostValue(j)) {
        Result[i] = j;
      }
    }
    CHECK(Result[i] != -1);
  }
  return Result;
}
} // namespace

TEST_CASE("PinnedVectorState - the upper halves come from host registers in the whole loop and nowhere else") {
  TestEnv Env;
  const auto Host = Env.Compile({
    0xc5, 0xfd, 0x6f, 0x0e,       // 0:  vmovdqa ymm1, [rsi]
    0xc5, 0xfd, 0xd4, 0x04, 0x07, // 4:  vpaddq ymm0, ymm0, [rdi + rax]
    0xc5, 0xfd, 0xd4, 0xc1,       // 9:  vpaddq ymm0, ymm0, ymm1
    0x48, 0x83, 0xc0, 0x20,       // 13: add rax, 32
    0x48, 0x39, 0xd0,             // 17: cmp rax, rdx
    0x75, 0xee,                   // 20: jne 4
    0xc5, 0xfd, 0x7f, 0x01,       // 22: vmovdqa [rcx], ymm0
    0xc3,                         // 26: ret
  });

  std::array<int, 16> None;
  None.fill(-1);

  uint32_t InLoop {}, Before {}, After {};
  std::array<int, 16> LoopRegisters {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    const auto Registers = Spill(Env, PC);
    // The offset of the last instruction that can fault.
    const auto Offset = Env.GuestOffset(PC);
    CAPTURE(PC - Host.Begin, Offset, InLoop);

    if (Registers == None) {
      if (InLoop) {
        // What the loop leaves behind is stored before the next instruction starts.
        CHECK(Offset >= 4);
        ++After;
      } else {
        CHECK(Offset == 0);
        ++Before;
      }
      continue;
    }

    CHECK((Offset == 4 || Offset == 20));
    // It is a single range.
    CHECK(After == 0);
    if (InLoop++ == 0) {
      LoopRegisters = Registers;
    }
    CHECK(Registers == LoopRegisters);
  }

  CHECK(Before > 0);
  CHECK(InLoop > 0);
  CHECK(After > 0);

  // Two different host registers that don't have a guest register's lower half in them.
  CHECK(LoopRegisters[0] != -1);
  CHECK(LoopRegisters[1] != -1);
  CHECK(LoopRegisters[0] < 16);
  CHECK(LoopRegisters[1] < 16);
  CHECK(LoopRegisters[0] != LoopRegisters[1]);
  for (uint32_t i = 2; i < 16; ++i) {
    CHECK(LoopRegisters[i] == -1);
  }
}

TEST_CASE("PinnedVectorState - filling writes back to the registers that spilling reads") {
  TestEnv Env;
  const auto Host = Env.Compile({
    0xc5, 0xfd, 0xd4,
    0xc1, // 0: vpaddq ymm0, ymm0, ymm1
    0xc5, 0xf5, 0xef,
    0xc8, // 4: vpxor ymm1, ymm1, ymm0
    0xff,
    0xc9, // 8: dec ecx
    0x75,
    0xf4, // 10: jne 0
    0xc3, // 12: ret
  });

  uint32_t InLoop {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    const auto Registers = Spill(Env, PC);

    HostVectors Vectors;
    std::memset(Vectors.data(), 0xAB, sizeof(Vectors));
    HostVectors Expected = Vectors;
    auto& High = Env.Thread->CurrentFrame->State.avx_high;
    for (uint32_t i = 0; i < 16; ++i) {
      const auto Value = GuestValue(i);
      std::memcpy(&High[i][0], &Value, sizeof(Value));
      if (Registers[i] != -1) {
        std::memcpy(&Expected[Registers[i]], &Value, sizeof(Value));
        ++InLoop;
      }
    }

    Env.CTX->FillPinnedVectorState(Env.Thread, PC, Vectors.data());
    CHECK(std::memcmp(Vectors.data(), Expected.data(), sizeof(Vectors)) == 0);
  }
  CHECK(InLoop > 0);

  // Outside of the JIT there is nothing to do.
  std::array<int, 16> None;
  None.fill(-1);
  CHECK(Spill(Env, 0) == None);
}
