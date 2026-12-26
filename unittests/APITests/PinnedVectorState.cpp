// SPDX-License-Identifier: MIT
// While a loop keeps the upper halves of YMM registers in host registers, the context is out of date. Checks that the state
// reconstruction helpers know where the values are for the whole loop, and only there.
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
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

constexpr size_t CodeSize = 4096;

struct TestEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* Code {};
  void* OwnedCallRetStack {};
  static constexpr uint64_t SentinelStopRIP = 0x0000'7FFF'DEAD'0000ULL;

  explicit TestEnv(bool Is64BitMode = true, bool LazyAFP = false, bool EnableExecution = false) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64BitMode ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, EnableExecution ? "0" : "1");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    // AVX with 128-bit host vectors.
    auto HostFeatures = FEX::FetchHostFeatures(Is64BitMode);
    HostFeatures.ProcessFeatures.SupportsAVX = true;
    HostFeatures.ProcessFeatures.SupportsSVE128 = false;
    HostFeatures.ProcessFeatures.SupportsSVE256 = false;
    if (LazyAFP) {
      HostFeatures.SupportsAFP = true;
      HostFeatures.ProcessFeatures.LazyAFP = true;
    }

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
    CS->L = Is64BitMode ? 1 : 0;
    CS->D = Is64BitMode ? 0 : 1;
    State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CS);

    if (EnableExecution) {
      if (!Thread->CallRetStackBase) {
        OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE,
                                                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(OwnedCallRetStack != MAP_FAILED);
        Thread->CallRetStackBase = OwnedCallRetStack;
      }
      State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;
      const auto SigCfg = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->Dispatcher->MakeSignalDelegatorConfig();
      Thread->LookupCache->AddBlockMapping(Thread, SentinelStopRIP, {}, reinterpret_cast<void*>(SigCfg.ThreadStopHandlerAddressSpillSRA));
    }

    void* MapHint = Is64BitMode ? nullptr : reinterpret_cast<void*>(0x20000000ULL);
    int MapFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_32BIT
    if (!Is64BitMode) {
      MapFlags |= MAP_32BIT;
    }
#endif
    Code = static_cast<uint8_t*>(::mmap(MapHint, CodeSize, PROT_READ | PROT_WRITE, MapFlags, -1, 0));
    REQUIRE(Code != MAP_FAILED);
    if (!Is64BitMode) {
      REQUIRE(reinterpret_cast<uintptr_t>(Code) + CodeSize <= 0x1'0000'0000ULL);
    }
    std::memset(Code, 0xCC, CodeSize);
  }

  ~TestEnv() {
    ::munmap(Code, CodeSize);
    CTX->DestroyThread(Thread);
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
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

  uint32_t InLoop {}, Before {}, After {}, PinnedRanges {};
  bool PrevPinned = false;
  std::array<int, 16> LoopRegisters {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    const auto Registers = Spill(Env, PC);
    // The offset of the last instruction that can fault.
    const auto Offset = Env.GuestOffset(PC);
    CAPTURE(PC - Host.Begin, Offset, InLoop, PinnedRanges);

    if (Registers == None) {
      PrevPinned = false;
      if (InLoop) {
        // What the loop leaves behind is stored before the next instruction starts.
        CHECK(Offset >= 4);
        ++After;
      } else {
        // Preheader (offset 0) and any unroll guard (offset 4) precede the pinned loop body.
        CHECK((Offset == 0 || Offset == 4));
        ++Before;
      }
      continue;
    }

    CHECK((Offset == 4 || Offset == 20));
    if (!PrevPinned) {
      ++PinnedRanges;
      PrevPinned = true;
    }
    // One pinned range (1x loop) or two (unrolled body + epilogue loop).
    CHECK(PinnedRanges <= 2);
    if (InLoop++ == 0) {
      LoopRegisters = Registers;
    }
    CHECK(Registers == LoopRegisters);
  }

  CHECK(Before > 0);
  CHECK(InLoop > 0);
  CHECK(After > 0);
  CHECK(PinnedRanges >= 1);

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
    0xc5,
    0xfd,
    0xd4,
    0xc1, // 0: vpaddq ymm0, ymm0, ymm1
    0xc5,
    0xf5,
    0xef,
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

TEST_CASE("PinnedVectorState - out-of-line divide-error stub inside a pinned loop preserves pinned range") {
  TestEnv Env;
  // Loop accumulating ymm0 and executing idiv ecx (offset 8) which emits an out-of-line hlt #0 stub.
  const auto Host = Env.Compile({
    0xc5,
    0xfd,
    0xd4,
    0xc1, // 0:  vpaddq ymm0, ymm0, ymm1
    0xc5,
    0xf5,
    0xef,
    0xc8, // 4:  vpxor ymm1, ymm1, ymm0
    0xf7,
    0xf9, // 8:  idiv ecx
    0x85,
    0xc0, // 10: test eax, eax
    0x75,
    0xf2, // 12: jne 0
    0xc3, // 14: ret
  });

  constexpr uint32_t Arm64Hlt0 = 0xD4400000U;
  std::array<int, 16> None;
  None.fill(-1);

  std::array<int, 16> LoopRegisters = None;
  uint32_t FoundHlt {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    uint32_t Insn {};
    std::memcpy(&Insn, reinterpret_cast<const void*>(PC), sizeof(Insn));
    const auto Registers = Spill(Env, PC);
    if (Registers != None && LoopRegisters == None) {
      LoopRegisters = Registers;
    }
    if (Insn == Arm64Hlt0) {
      ++FoundHlt;
      CHECK(Env.GuestOffset(PC) == 8);
      CHECK(Registers != None);
      CHECK(Registers == LoopRegisters);
      CHECK(Registers[0] != -1);
      CHECK(Registers[1] != -1);
    }
  }
  REQUIRE(LoopRegisters != None);
  CHECK(FoundHlt >= 1);
}

TEST_CASE("PinnedVectorState - cold AFP and op stubs inside a pinned loop preserve pinned range") {
  TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/true);
  // Loop with pinned ymm0/ymm1, vaddsd (triggers LazyAFP cold stub writing FPCR), and vldmxcsr [rdi] (triggers SetRoundingMode op stub).
  const auto Host = Env.Compile({
    0xc5, 0xfd, 0xd4, 0xc1, // 0:  vpaddq ymm0, ymm0, ymm1
    0xc5, 0xf5, 0xef, 0xc8, // 4:  vpxor ymm1, ymm1, ymm0
    0xc5, 0xeb, 0x58, 0xd3, // 8:  vaddsd xmm2, xmm2, xmm3
    0xc5, 0xf8, 0xae, 0x17, // 12: vldmxcsr [rdi]
    0xff, 0xc9,             // 16: dec ecx
    0x75, 0xec,             // 18: jne 0
    0xc3,                   // 20: ret
  });

  // ARM64 `msr fpcr, xN`: opcode 0xD51B4400 | Rt (mask 0xFFFFFFE0).
  constexpr uint32_t MsrFpcrMask = 0xFFFFFFE0U;
  constexpr uint32_t MsrFpcrMatch = 0xD51B4400U;
  std::array<int, 16> None;
  None.fill(-1);

  std::array<int, 16> LoopRegisters = None;
  uint32_t CoveredMsrFpcr {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    uint32_t Insn {};
    std::memcpy(&Insn, reinterpret_cast<const void*>(PC), sizeof(Insn));
    const auto Registers = Spill(Env, PC);
    if (Registers != None && LoopRegisters == None) {
      LoopRegisters = Registers;
    }
    if ((Insn & MsrFpcrMask) == MsrFpcrMatch) {
      CAPTURE(PC - Host.Begin, Insn);
      CHECK(Registers != None);
      CHECK(Registers == LoopRegisters);
      ++CoveredMsrFpcr;
    }
  }
  REQUIRE(LoopRegisters != None);
  // Expect at least both the LazyAFP enable stub and the SetRoundingMode op stub to emit msr fpcr under the loop's pinned range.
  CHECK(CoveredMsrFpcr >= 2);
}

TEST_CASE("PinnedVectorState - 32-bit mode pins upper halves into high dynamic FPRs cleanly") {
  TestEnv Env(/*Is64BitMode=*/false);
  const auto Host = Env.Compile({
    0xc5,
    0xfd,
    0xd4,
    0xc1, // 0:  vpaddq ymm0, ymm0, ymm1
    0xc5,
    0xf5,
    0xef,
    0xc8, // 4:  vpxor ymm1, ymm1, ymm0
    0x49, // 8:  dec ecx (32-bit encoding)
    0x75,
    0xf5, // 9:  jne 0
    0xc3, // 11: ret
  });

  std::array<int, 16> None;
  None.fill(-1);
  std::array<int, 16> LoopRegisters = None;
  uint32_t InLoop {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    const auto Registers = Spill(Env, PC);
    if (Registers != None) {
      if (InLoop++ == 0) {
        LoopRegisters = Registers;
      }
      CHECK(Registers == LoopRegisters);
    }
  }
  REQUIRE(InLoop > 0);
  // In 32-bit mode, static FPRs are v16..v23 and pinned dynamic FPRs are allocated from the end of RAFPR (v31, v30, ...).
  CHECK(LoopRegisters[0] >= 24);
  CHECK(LoopRegisters[1] >= 24);
  CHECK(LoopRegisters[0] != LoopRegisters[1]);
  for (uint32_t i = 2; i < 16; ++i) {
    CHECK(LoopRegisters[i] == -1);
  }
}

TEST_CASE("PinnedVectorState - acyclic multi-block diamond tracks pinned upper halves and faulting branch loads") {
  TestEnv Env;
  // Acyclic two-diamond AVX2 function with a faulting load (vmovdqu ymm2, [rsi] at offset 8) inside a pinned branch.
  const auto Host = Env.Compile({
    0xc5, 0xfd, 0xd4, 0xc1, // 0:  vpaddq ymm0, ymm0, ymm1
    0x85, 0xff,             // 4:  test edi, edi
    0x74, 0x0c,             // 6:  jz 20
    0xc5, 0xfe, 0x6f, 0x16, // 8:  vmovdqu ymm2, [rsi]
    0xc5, 0xfd, 0xd4, 0xc2, // 12: vpaddq ymm0, ymm0, ymm2
    0xc5, 0xf5, 0xef, 0xc8, // 16: vpxor ymm1, ymm1, ymm0
    0xc5, 0xfd, 0xd4, 0xc1, // 20: vpaddq ymm0, ymm0, ymm1
    0x85, 0xd2,             // 24: test edx, edx
    0x74, 0x08,             // 26: jz 36
    0xc5, 0xfd, 0xd4, 0xc1, // 28: vpaddq ymm0, ymm0, ymm1
    0xc5, 0xf5, 0xef, 0xc8, // 32: vpxor ymm1, ymm1, ymm0
    0xc5, 0xfe, 0x7f, 0x01, // 36: vmovdqu [rcx], ymm0
    0xc3,                   // 40: ret
  });

  std::array<int, 16> None;
  None.fill(-1);

  std::array<int, 16> RegionRegisters = None;
  uint32_t EntryUnpinned {}, PinnedCount {}, FaultLoadCovered {}, FaultStoreCovered {}, ExitUnpinned {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    const auto Registers = Spill(Env, PC);
    const auto Offset = Env.GuestOffset(PC);
    CAPTURE(PC - Host.Begin, Offset);

    // FillPinnedVectorState must be the exact inverse of SpillPinnedVectorState at every host PC.
    HostVectors Vectors;
    std::memset(Vectors.data(), 0x5A, sizeof(Vectors));
    HostVectors Expected = Vectors;
    auto& High = Env.Thread->CurrentFrame->State.avx_high;
    for (uint32_t i = 0; i < 16; ++i) {
      const auto Value = GuestValue(i);
      std::memcpy(&High[i][0], &Value, sizeof(Value));
      if (Registers[i] != -1) {
        std::memcpy(&Expected[Registers[i]], &Value, sizeof(Value));
      }
    }
    Env.CTX->FillPinnedVectorState(Env.Thread, PC, Vectors.data());
    CHECK(std::memcmp(Vectors.data(), Expected.data(), sizeof(Vectors)) == 0);

    if (Registers == None) {
      if (Offset == 0 && PinnedCount == 0) {
        ++EntryUnpinned;
      } else if (Offset >= 40) {
        ++ExitUnpinned;
      }
      continue;
    }

    if (PinnedCount++ == 0) {
      RegionRegisters = Registers;
    }
    CHECK(Registers == RegionRegisters);
    // Epilogue store (offset 36: vmovdqu [rcx], ymm0) joins the pinned range via tail-splitting; ret (offset 40) stays unpinned.
    CHECK(Offset < 40);
    if (Offset == 8) {
      ++FaultLoadCovered;
    } else if (Offset == 36) {
      ++FaultStoreCovered;
    }
  }

  CHECK(EntryUnpinned > 0);
  CHECK(PinnedCount > 0);
  CHECK(FaultLoadCovered > 0);
  CHECK(FaultStoreCovered > 0);
  CHECK(ExitUnpinned > 0);

  REQUIRE(RegionRegisters != None);
  CHECK(RegionRegisters[0] != -1);
  CHECK(RegionRegisters[1] != -1);
  CHECK(RegionRegisters[0] < 16);
  CHECK(RegionRegisters[1] < 16);
  CHECK(RegionRegisters[0] != RegionRegisters[1]);
  for (uint32_t i = 2; i < 16; ++i) {
    CHECK(RegionRegisters[i] == -1);
  }
}

TEST_CASE("PinnedVectorState - acyclic diamond exiting to vzeroupper keeps pinned ranges before clear") {
  TestEnv Env;
  const auto Host = Env.Compile({
    0xc5, 0xfd, 0xd4, 0xc1, // 0:  vpaddq ymm0, ymm0, ymm1
    0x85, 0xff,             // 4:  test edi, edi
    0x74, 0x0a,             // 6:  jz 18
    0xc5, 0xfd, 0xd4, 0xc2, // 8:  vpaddq ymm0, ymm0, ymm2
    0xc5, 0xfe, 0x7f, 0x01, // 12: vmovdqu [rcx], ymm0
    0xeb, 0x08,             // 16: jmp 26
    0xc5, 0xfd, 0xef, 0xc2, // 18: vpxor ymm0, ymm0, ymm2
    0xc5, 0xfe, 0x7f, 0x01, // 22: vmovdqu [rcx], ymm0
    0xc5, 0xf8, 0x77,       // 26: vzeroupper
    0xc3,                   // 29: ret
  });

  std::array<int, 16> None;
  None.fill(-1);
  std::array<int, 16> RegionRegisters = None;
  uint32_t PinnedCount {}, AfterVZeroUpper {};
  for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
    const auto Registers = Spill(Env, PC);
    const auto Offset = Env.GuestOffset(PC);
    if (Registers != None) {
      if (PinnedCount++ == 0) {
        RegionRegisters = Registers;
      }
      CHECK(Registers == RegionRegisters);
      CHECK(Offset < 26);
    } else if (Offset >= 26) {
      ++AfterVZeroUpper;
    }
  }
  CHECK(PinnedCount > 0);
  CHECK(AfterVZeroUpper > 0);
  CHECK(RegionRegisters[0] != -1);
  CHECK(RegionRegisters[0] < 16);
}

TEST_CASE("PinnedVectorState - acyclic multi-block diamonds execute identically across all branch paths") {
  using Ymm = std::array<uint64_t, 4>;

  auto SetYmm = [](FEXCore::Core::CPUState& State, uint32_t Reg, const Ymm& Val) {
    State.xmm.sse.data[Reg][0] = Val[0];
    State.xmm.sse.data[Reg][1] = Val[1];
    State.avx_high[Reg][0] = Val[2];
    State.avx_high[Reg][1] = Val[3];
  };

  auto GetYmm = [](const FEXCore::Core::CPUState& State, uint32_t Reg) -> Ymm {
    return {State.xmm.sse.data[Reg][0], State.xmm.sse.data[Reg][1], State.avx_high[Reg][0], State.avx_high[Reg][1]};
  };

  auto AddQ = [](const Ymm& A, const Ymm& B) -> Ymm {
    return {A[0] + B[0], A[1] + B[1], A[2] + B[2], A[3] + B[3]};
  };
  auto XorQ = [](const Ymm& A, const Ymm& B) -> Ymm {
    return {A[0] ^ B[0], A[1] ^ B[1], A[2] ^ B[2], A[3] ^ B[3]};
  };

  SECTION("Two-diamond AVX2 execution preserves low and high 128-bit lanes across all 4 paths") {
    TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/false, /*EnableExecution=*/true);
    const std::array<uint8_t, 41> Bytes = {
      0xc5, 0xfd, 0xd4, 0xc1, // vpaddq ymm0, ymm0, ymm1
      0x85, 0xff,             // test edi, edi
      0x74, 0x0c,             // jz .else
      0xc5, 0xfe, 0x6f, 0x16, // vmovdqu ymm2, [rsi]
      0xc5, 0xfd, 0xd4, 0xc2, // vpaddq ymm0, ymm0, ymm2
      0xc5, 0xf5, 0xef, 0xc8, // vpxor ymm1, ymm1, ymm0
      0xc5, 0xfd, 0xd4, 0xc1, // .else: vpaddq ymm0, ymm0, ymm1
      0x85, 0xd2,             // test edx, edx
      0x74, 0x08,             // jz .done
      0xc5, 0xfd, 0xd4, 0xc1, // vpaddq ymm0, ymm0, ymm1
      0xc5, 0xf5, 0xef, 0xc8, // vpxor ymm1, ymm1, ymm0
      0xc5, 0xfe, 0x7f, 0x01, // .done: vmovdqu [rcx], ymm0
      0xc3,                   // ret
    };
    std::memcpy(Env.Code, Bytes.data(), Bytes.size());

    alignas(32) Ymm MemIn = {0x1111'2222'3333'4444ULL, 0x5555'6666'7777'8888ULL, 0x9999'AAAA'BBBB'CCCCULL, 0xDDDD'EEEE'FFFF'0001ULL};
    alignas(32) Ymm MemOut {};
    alignas(16) std::array<uint64_t, 32> GuestStack {};

    for (uint32_t Edi : {0U, 1U}) {
      for (uint32_t Edx : {0U, 1U}) {
        CAPTURE(Edi, Edx);
        const Ymm Init0 = {0x0102'0304'0506'0708ULL, 0x1112'1314'1516'1718ULL, 0x2122'2324'2526'2728ULL, 0x3132'3334'3536'3738ULL};
        const Ymm Init1 = {0x0010'0020'0030'0040ULL, 0x0050'0060'0070'0080ULL, 0x0090'00A0'00B0'00C0ULL, 0x00D0'00E0'00F0'0100ULL};
        MemOut = {};
        GuestStack[16] = TestEnv::SentinelStopRIP;

        auto& State = Env.Thread->CurrentFrame->State;
        State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&GuestStack[16]);
        State.gregs[FEXCore::X86State::REG_RDI] = Edi;
        State.gregs[FEXCore::X86State::REG_RDX] = Edx;
        State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(MemIn.data());
        State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(MemOut.data());
        SetYmm(State, 0, Init0);
        SetYmm(State, 1, Init1);
        State.rip = reinterpret_cast<uint64_t>(Env.Code);

        Env.CTX->ExecuteThread(Env.Thread);

        Ymm Exp0 = AddQ(Init0, Init1);
        Ymm Exp1 = Init1;
        if (Edi != 0) {
          Exp0 = AddQ(Exp0, MemIn);
          Exp1 = XorQ(Exp1, Exp0);
        }
        Exp0 = AddQ(Exp0, Exp1);
        if (Edx != 0) {
          Exp0 = AddQ(Exp0, Exp1);
          Exp1 = XorQ(Exp1, Exp0);
        }

        CHECK(GetYmm(State, 0) == Exp0);
        CHECK(GetYmm(State, 1) == Exp1);
        CHECK(MemOut == Exp0);
      }
    }
  }

  SECTION("Post-vzeroupper acyclic diamond zeroes upper halves via ZeroIn across all 4 paths") {
    TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/false, /*EnableExecution=*/true);
    const std::array<uint8_t, 34> Bytes = {
      0xc5, 0xf8, 0x77,       // vzeroupper
      0x85, 0xff,             // test edi, edi
      0x74, 0x06,             // jz .arm_b
      0xc5, 0xfd, 0xd4, 0x06, // vpaddq ymm0, ymm0, [rsi]
      0xeb, 0x04,             // jmp .mid
      0xc5, 0xfd, 0xef, 0x06, // .arm_b: vpxor ymm0, ymm0, [rsi]
      0xc5, 0xfd, 0xd4, 0x06, // .mid: vpaddq ymm0, ymm0, [rsi]
      0x85, 0xd2,             // test edx, edx
      0x74, 0x04,             // jz .done
      0xc5, 0xfd, 0xef, 0x06, // vpxor ymm0, ymm0, [rsi]
      0xc5, 0xfe, 0x7f, 0x01, // .done: vmovdqu [rcx], ymm0
      0xc3,                   // ret
    };
    std::memcpy(Env.Code, Bytes.data(), Bytes.size());

    alignas(32) Ymm MemIn = {0x0001'0002'0003'0004ULL, 0x0005'0006'0007'0008ULL, 0x1020'3040'5060'7080ULL, 0x90A0'B0C0'D0E0'F000ULL};
    alignas(32) Ymm MemOut {};
    alignas(16) std::array<uint64_t, 32> GuestStack {};

    for (uint32_t Edi : {0U, 1U}) {
      for (uint32_t Edx : {0U, 1U}) {
        CAPTURE(Edi, Edx);
        const Ymm SeedGarbage = {0x1111'0000'0000'0001ULL, 0x2222'0000'0000'0002ULL, 0xDEAD'BEEF'CAFE'BABEULL, 0xFACE'FEED'BAAD'F00DULL};
        MemOut = {};
        GuestStack[16] = TestEnv::SentinelStopRIP;

        auto& State = Env.Thread->CurrentFrame->State;
        State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&GuestStack[16]);
        State.gregs[FEXCore::X86State::REG_RDI] = Edi;
        State.gregs[FEXCore::X86State::REG_RDX] = Edx;
        State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(MemIn.data());
        State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(MemOut.data());
        SetYmm(State, 0, SeedGarbage);
        State.rip = reinterpret_cast<uint64_t>(Env.Code);

        Env.CTX->ExecuteThread(Env.Thread);

        // vzeroupper cleared upper 128 bits of ymm0 before the diamond started.
        Ymm Exp0 = {SeedGarbage[0], SeedGarbage[1], 0, 0};
        Exp0 = Edi != 0 ? AddQ(Exp0, MemIn) : XorQ(Exp0, MemIn);
        Exp0 = AddQ(Exp0, MemIn);
        if (Edx != 0) {
          Exp0 = XorQ(Exp0, MemIn);
        }

        CHECK(GetYmm(State, 0) == Exp0);
        CHECK(MemOut == Exp0);
      }
    }
  }

  SECTION("2-block if early-out ending in vzeroupper + ret pins epilogue and executes identically") {
    const std::initializer_list<uint8_t> Bytes = {
      0xc5, 0xfe, 0x6f, 0x06, // 0:  vmovdqu ymm0, [rsi]
      0x85, 0xff,             // 4:  test edi, edi
      0x75, 0x04,             // 6:  jnz 12
      0xc5, 0xf8, 0x77,       // 8:  vzeroupper
      0xc3,                   // 11: ret
      0xc5, 0xfd, 0xd4, 0x02, // 12: vpaddq ymm0, ymm0, [rdx]
      0xc5, 0xfe, 0x7f, 0x01, // 16: vmovdqu [rcx], ymm0
      0xc5, 0xf8, 0x77,       // 20: vzeroupper
      0xc3,                   // 23: ret
    };

    // Verify pinned range covers entry load (0) and epilogue store (16), while vzeroupper/ret stay unpinned.
    {
      TestEnv Env;
      const auto Host = Env.Compile(Bytes);
      std::array<int, 16> None;
      None.fill(-1);
      std::array<int, 16> RegionRegisters = None;
      uint32_t EpiloguePinned {}, EarlyRetUnpinned {}, LateRetUnpinned {};
      for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
        const auto Registers = Spill(Env, PC);
        const auto Offset = Env.GuestOffset(PC);
        if (Registers != None) {
          if (RegionRegisters == None) {
            RegionRegisters = Registers;
          }
          CHECK(Registers == RegionRegisters);
          CHECK(Offset != 8);
          CHECK(Offset != 11);
          CHECK(Offset != 20);
          CHECK(Offset != 23);
          if (Offset == 12 || Offset == 16) {
            ++EpiloguePinned;
          }
        } else {
          if (Offset == 8 || Offset == 11) {
            ++EarlyRetUnpinned;
          } else if (Offset == 23) {
            ++LateRetUnpinned;
          }
        }
      }
      CHECK(RegionRegisters[0] != -1);
      CHECK(EpiloguePinned > 0);
      CHECK(EarlyRetUnpinned > 0);
      CHECK(LateRetUnpinned > 0);
    }

    // Verify VIXL execution for both cond = 0 and cond = 1.
    TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/false, /*EnableExecution=*/true);
    std::memcpy(Env.Code, Bytes.begin(), Bytes.size());
    alignas(32) Ymm InA = {0x0102'0304'0506'0708ULL, 0x1112'1314'1516'1718ULL, 0x2122'2324'2526'2728ULL, 0x3132'3334'3536'3738ULL};
    alignas(32) Ymm InB = {0x0011'0022'0033'0044ULL, 0x0055'0066'0077'0088ULL, 0x0099'00AA'00BB'00CCULL, 0x00DD'00EE'00FF'0100ULL};
    alignas(32) Ymm MemOut {};
    alignas(16) std::array<uint64_t, 32> GuestStack {};

    for (uint32_t Edi : {0U, 1U}) {
      CAPTURE(Edi);
      MemOut = {0xAA, 0xBB, 0xCC, 0xDD};
      GuestStack[16] = TestEnv::SentinelStopRIP;
      auto& State = Env.Thread->CurrentFrame->State;
      State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&GuestStack[16]);
      State.gregs[FEXCore::X86State::REG_RDI] = Edi;
      State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(InA.data());
      State.gregs[FEXCore::X86State::REG_RDX] = reinterpret_cast<uint64_t>(InB.data());
      State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(MemOut.data());
      SetYmm(State, 0, {0, 0, 0xDEAD'BEEFULL, 0xCAFE'BABEULL});
      State.rip = reinterpret_cast<uint64_t>(Env.Code);

      Env.CTX->ExecuteThread(Env.Thread);

      const Ymm ExpSum = AddQ(InA, InB);
      if (Edi == 0) {
        CHECK(MemOut == Ymm {0xAA, 0xBB, 0xCC, 0xDD});
        CHECK(GetYmm(State, 0) == Ymm {InA[0], InA[1], 0, 0});
      } else {
        CHECK(MemOut == ExpSum);
        CHECK(GetYmm(State, 0) == Ymm {ExpSum[0], ExpSum[1], 0, 0});
      }
    }
  }

  SECTION("4-block diamond ending in Merge(AVX2 + vzeroupper + ret) pins Merge and executes identically") {
    const std::initializer_list<uint8_t> Bytes = {
      0xc5, 0xfd, 0xd4, 0xc1, // 0:  vpaddq ymm0, ymm0, ymm1
      0x85, 0xff,             // 4:  test edi, edi
      0x74, 0x06,             // 6:  je 14
      0xc5, 0xfd, 0xd4, 0xc2, // 8:  vpaddq ymm0, ymm0, ymm2
      0xeb, 0x04,             // 12: jmp 18
      0xc5, 0xfd, 0xef, 0xc2, // 14: vpxor ymm0, ymm0, ymm2
      0xc5, 0xfd, 0xd4, 0xc1, // 18: vpaddq ymm0, ymm0, ymm1
      0xc5, 0xfe, 0x7f, 0x01, // 22: vmovdqu [rcx], ymm0
      0xc5, 0xf8, 0x77,       // 26: vzeroupper
      0xc3,                   // 29: ret
    };

    {
      TestEnv Env;
      const auto Host = Env.Compile(Bytes);
      std::array<int, 16> None;
      None.fill(-1);
      std::array<int, 16> RegionRegisters = None;
      uint32_t MergePinned {}, RetUnpinned {};
      for (uint64_t PC = Host.Begin; PC < Host.End; PC += 4) {
        const auto Registers = Spill(Env, PC);
        const auto Offset = Env.GuestOffset(PC);
        if (Registers != None) {
          if (RegionRegisters == None) {
            RegionRegisters = Registers;
          }
          CHECK(Registers == RegionRegisters);
          CHECK(Offset < 26);
          if (Offset == 18 || Offset == 22) {
            ++MergePinned;
          }
        } else if (Offset >= 29) {
          ++RetUnpinned;
        }
      }
      CHECK(RegionRegisters[0] != -1);
      CHECK(MergePinned > 0);
      CHECK(RetUnpinned > 0);
    }

    TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/false, /*EnableExecution=*/true);
    std::memcpy(Env.Code, Bytes.begin(), Bytes.size());
    alignas(32) Ymm MemOut {};
    alignas(16) std::array<uint64_t, 32> GuestStack {};

    for (uint32_t Edi : {0U, 1U}) {
      CAPTURE(Edi);
      const Ymm Init0 = {0x10, 0x20, 0x30, 0x40};
      const Ymm Init1 = {0x01, 0x02, 0x03, 0x04};
      const Ymm Init2 = {0x100, 0x200, 0x300, 0x400};
      MemOut = {};
      GuestStack[16] = TestEnv::SentinelStopRIP;
      auto& State = Env.Thread->CurrentFrame->State;
      State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&GuestStack[16]);
      State.gregs[FEXCore::X86State::REG_RDI] = Edi;
      State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(MemOut.data());
      SetYmm(State, 0, Init0);
      SetYmm(State, 1, Init1);
      SetYmm(State, 2, Init2);
      State.rip = reinterpret_cast<uint64_t>(Env.Code);

      Env.CTX->ExecuteThread(Env.Thread);

      Ymm Exp = AddQ(Init0, Init1);
      Exp = Edi != 0 ? AddQ(Exp, Init2) : XorQ(Exp, Init2);
      Exp = AddQ(Exp, Init1);
      CHECK(MemOut == Exp);
      CHECK(GetYmm(State, 0) == Ymm {Exp[0], Exp[1], 0, 0});
    }
  }

  SECTION("Loop-entry UseZeroIn with vxorps preheader initializes high lanes to zero across iterations") {
    TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/false, /*EnableExecution=*/true);
    const std::array<uint8_t, 17> Bytes = {
      0xc5, 0xf8, 0x57, 0xc0, // 0:  vxorps xmm0, xmm0, xmm0
      0xc5, 0xfd, 0xd4, 0x06, // 4:  vpaddq ymm0, ymm0, [rsi]
      0xff, 0xcf,             // 8:  dec edi
      0x75, 0xf8,             // 10: jnz 4
      0xc5, 0xfe, 0x7f, 0x01, // 12: vmovdqu [rcx], ymm0
      0xc3,                   // 16: ret
    };
    std::memcpy(Env.Code, Bytes.begin(), Bytes.size());

    alignas(32) Ymm Step = {0x0000'0001'0000'0002ULL, 0x0000'0003'0000'0004ULL, 0x0000'0010'0000'0020ULL, 0x0000'0030'0000'0040ULL};
    alignas(32) Ymm MemOut {};
    alignas(16) std::array<uint64_t, 32> GuestStack {};

    for (uint32_t Iters : {1U, 3U, 8U}) {
      CAPTURE(Iters);
      MemOut = {};
      GuestStack[16] = TestEnv::SentinelStopRIP;
      auto& State = Env.Thread->CurrentFrame->State;
      State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&GuestStack[16]);
      State.gregs[FEXCore::X86State::REG_RDI] = Iters;
      State.gregs[FEXCore::X86State::REG_RSI] = reinterpret_cast<uint64_t>(Step.data());
      State.gregs[FEXCore::X86State::REG_RCX] = reinterpret_cast<uint64_t>(MemOut.data());
      SetYmm(State, 0, {0xFFFFULL, 0xEEEEULL, 0xDEAD'BEEF'CAFE'BABEULL, 0xFACE'FEED'BAAD'F00DULL});
      State.rip = reinterpret_cast<uint64_t>(Env.Code);

      Env.CTX->ExecuteThread(Env.Thread);

      const Ymm Exp = {Step[0] * Iters, Step[1] * Iters, Step[2] * Iters, Step[3] * Iters};
      CHECK(MemOut == Exp);
      CHECK(GetYmm(State, 0) == Exp);
    }
  }

  SECTION("Consecutive promoted loops preserve cleared upper half of ymm0 across header clear") {
    TestEnv Env(/*Is64BitMode=*/true, /*LazyAFP=*/false, /*EnableExecution=*/true);
    const std::array<uint8_t, 44> Bytes = {
      0xb9, 0x03, 0x00, 0x00, 0x00, // 0x00: mov ecx, 3
      0xc5, 0xfd, 0xfe, 0xc9,       // 0x05: vpaddd ymm1, ymm0, ymm1
      0xc5, 0xe9, 0xf8, 0xc1,       // 0x09: vpsubb xmm0, xmm2, xmm1 (clears ymm0 upper half)
      0xff, 0xc9,                   // 0x0d: dec ecx
      0x75, 0xf4,                   // 0x0f: jne 0x05
      0xba, 0x02, 0x00, 0x00, 0x00, // 0x11: mov edx, 2
      0xb9, 0x02, 0x00, 0x00, 0x00, // 0x16: mov ecx, 2
      0xc5, 0xf5, 0xdb, 0xc1,       // 0x1b: vpand ymm0, ymm1, ymm1
      0xff, 0xc9,                   // 0x1f: dec ecx
      0x75, 0xf8,                   // 0x21: jne 0x1b
      0xc5, 0xf9, 0xef, 0xc0,       // 0x23: vpxor xmm0, xmm0, xmm0
      0xff, 0xca,                   // 0x27: dec edx
      0x75, 0xeb,                   // 0x29: jne 0x16
      0xc3,                         // 0x2b: ret
    };
    std::memcpy(Env.Code, Bytes.begin(), Bytes.size());

    alignas(16) std::array<uint64_t, 32> GuestStack {};
    GuestStack[16] = TestEnv::SentinelStopRIP;
    auto& State = Env.Thread->CurrentFrame->State;
    State.gregs[FEXCore::X86State::REG_RSP] = reinterpret_cast<uint64_t>(&GuestStack[16]);
    SetYmm(State, 0, {0x0001000200030004ULL, 0x0005000600070008ULL, 0x000003f7000003f6ULL, 0x000003f9000003f8ULL});
    SetYmm(State, 1, {0x0011001200130014ULL, 0x0015001600170018ULL, 0x0019001a001b001cULL, 0x001d001e001f0020ULL});
    SetYmm(State, 2, {0x0021002200230024ULL, 0x0025002600270028ULL, 0x0029002a002b002cULL, 0x002d002e002f0030ULL});
    State.rip = reinterpret_cast<uint64_t>(Env.Code);

    Env.CTX->ExecuteThread(Env.Thread);

    CHECK(GetYmm(State, 0) == Ymm {0, 0, 0, 0});
  }
}
