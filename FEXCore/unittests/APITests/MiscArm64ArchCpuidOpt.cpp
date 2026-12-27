// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>

#include <aarch64/decoder-aarch64.h>
#include <aarch64/disasm-aarch64.h>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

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

struct TestContext {
  SignalDelegator Signals;
  SyscallHandler Syscalls;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  FEXCore::Core::InternalThreadState* Thread {};

  TestContext() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_HIDEHYBRID, "0");
    FEXCore::HostFeatures Features {};
    Features.SupportsAFP = true;
    Features.ProcessFeatures.LazyAFP = true;
    Features.ProcessFeatures.SupportsAVX = true;
    Features.CPUMIDRs = {0x410fd030, 0x610f0250, 0xff0ffff0};
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&Signals);
    CTX->SetSyscallHandler(&Syscalls);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread);
  }
  ~TestContext() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};
} // namespace

TEST_CASE_METHOD(TestContext, "VCVTPS2PH restores FPCR without republishing lazy AFP state", "[MiscArm64ArchCpuidOpt]") {
  using CPUState = FEXCore::Core::CPUState;
  CPUState::gdt_segment GDT[32] {};
  auto& State = Thread->CurrentFrame->State;
  State.segment_arrays[CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
  State.cs_idx = CPUState::DEFAULT_USER_CS << 3;
  CPUState::GetSegmentFromIndex(State, State.cs_idx)->L = 1;

  alignas(4096) std::array<uint8_t, 4096> Code {};
  vixl::aarch64::Disassembler Disasm;
  vixl::aarch64::Decoder Decoder;
  Decoder.AppendVisitor(&Disasm);
  for (uint8_t Mode : {0, 1, 2}) {
    for (uint8_t Width : {0x79, 0x7d}) {
      CAPTURE(unsigned(Mode), unsigned(Width));
      // Two conversions with the same rounding mode share one push/pop pair.
      const uint8_t Guest[] = {0xc4, 0xe3, Width, 0x1d, 0xc8, Mode, 0xc4, 0xe3, Width, 0x1d, 0xda, Mode, 0x0f, 0x0b};
      auto* Start = Code.data() + (Mode * 2 + (Width == 0x7d)) * 32;
      std::memcpy(Start, Guest, sizeof(Guest));
      const auto RIP = reinterpret_cast<uintptr_t>(Start);
      CTX->CompileRIPCount(Thread, RIP, 3);
      const auto HostPC = Thread->LookupCache->FindBlock(Thread, RIP);
      REQUIRE(HostPC);
      const auto Block = static_cast<FEXCore::Context::ContextImpl*>(CTX.get())->GetBlockInfoFromHostPC(Thread, HostPC);
      REQUIRE(Block.InlineTail);
      unsigned Conversions {}, UpperConversions {}, Writes {}, Stores {};
      for (auto PC = HostPC; PC < reinterpret_cast<uintptr_t>(Block.InlineTail); PC += 4) {
        Decoder.Decode(reinterpret_cast<const vixl::aarch64::Instruction*>(PC));
        const std::string_view Inst = Disasm.GetOutput();
        Conversions += Inst.starts_with("fcvtn ");
        UpperConversions += Inst.starts_with("fcvtn2 ");
        Writes += Inst.starts_with("msr fpcr,");
        // STRB Wt, [x28, #AFPActive]. Only the lazy enable stub should publish it.
        constexpr uint32_t StoreAFP = 0x39000000U | (offsetof(FEXCore::Core::CpuStateFrame, AFPActive) << 10) | (28 << 5);
        Stores += (*reinterpret_cast<const uint32_t*>(PC) & ~31U) == StoreAFP;
      }
      CHECK(Conversions == 2);
      CHECK(UpperConversions == (Width == 0x7d ? 2 : 0));
      CHECK(Writes == 3);
      CHECK(Stores == 1);
    }
  }
}

#ifdef ARCHITECTURE_arm64
TEST_CASE_METHOD(TestContext, "CPUID returns zero-padded brand leaves for each logical processor", "[MiscArm64ArchCpuidOpt]") {
  constexpr std::array Names {"Cortex-A53", "Apple Firestorm (M1 Pro)", "Unknown ARM CPU"};
  for (uint32_t CPU : {0U, 1U, 2U, 3U, 4U, UINT32_MAX}) {
    CAPTURE(CPU);
    const char* Name = Names[CPU % Names.size()];
    std::array<char, 48> Expected {};
    std::memcpy(Expected.data(), Name, std::strlen(Name));
    for (uint32_t Index = 0; Index != 3; ++Index) {
      CAPTURE(Index);
      const auto Result = CTX->RunCPUIDFunctionName(0x80000002U + Index, UINT32_MAX, CPU);
      static_assert(sizeof(Result) == 16);
      CHECK(std::memcmp(&Result, Expected.data() + Index * sizeof(Result), sizeof(Result)) == 0);
    }
  }
}

TEST_CASE_METHOD(TestContext, "Unaligned LSE operations preserve neighbours and return the old operand", "[MiscArm64ArchCpuidOpt]") {
  using namespace FEXCore::ArchHelpers::Arm64;
  for (bool JIT : {false, true}) {
    for (unsigned LogSize : {1U, 2U, 3U}) {
      const size_t Size = 1U << LogSize;
      for (unsigned Op : {0U, 1U, 2U, 3U, 8U}) {
        for (unsigned Offset = 1; Offset < 16; ++Offset) {
          if (Offset % Size == 0) {
            continue;
          }
          for (unsigned Reg : {0U, 2U, 3U, 31U}) {
            CAPTURE(JIT, Size, Op, Offset, Reg);
            alignas(64) std::array<uint8_t, 32> Bytes;
            for (size_t i = 0; i < Bytes.size(); ++i) {
              Bytes[i] = 0xf3 + i * 37;
            }
            auto Expected = Bytes;
            uint64_t Old {};
            std::memcpy(&Old, Bytes.data() + Offset, Size);
            std::array<uint64_t, 32> GPRs {};
            GPRs[1] = reinterpret_cast<uintptr_t>(Bytes.data() + Offset);
            GPRs[2] = 0xdeadbeefcafef00dULL;
            GPRs[31] = UINT64_MAX;
            const unsigned Src = Reg == 3 ? 31 : 2;
            const uint64_t Arg = Src == 31 ? 0 : GPRs[Src];
            uint64_t New {};
            switch (Op) {
            case 0: New = Old + Arg; break;
            case 1: New = Old & ~Arg; break;
            case 2: New = Old ^ Arg; break;
            case 3: New = Old | Arg; break;
            case 8: New = Arg; break;
            }
            std::memcpy(Expected.data() + Offset, &New, Size);
            auto ExpectedGPRs = GPRs;
            if (Reg != 31) {
              ExpectedGPRs[Reg] = Old;
            }
            const uint32_t Instr = (LogSize << 30) | 0x38e00020U | (Src << 16) | (Op << 12) | Reg;
            EmulatedAtomicState State {};
            REQUIRE(HandleUnalignedAccess(Thread, UnalignedHandlerType::HalfBarrier, reinterpret_cast<uintptr_t>(&Instr), GPRs.data(),
                                          State, JIT) == 4);
            CHECK(Bytes == Expected);
            CHECK(GPRs == ExpectedGPRs);
            CHECK(State.Address == GPRs[1]);
            CHECK_FALSE(State.IsLocked);
            CHECK(State.Half.Size == 0);
          }
        }
      }
    }
  }
}

TEST_CASE_METHOD(TestContext, "LDAPR takes the load path and CASAL and CASPAL check expected bytes", "[MiscArm64ArchCpuidOpt]") {
  using namespace FEXCore::ArchHelpers::Arm64;
  alignas(16) std::array<uint8_t, 16> Data {0xaa, 1, 2, 3, 4, 0xbb};
  std::array<uint64_t, 32> GPRs {};
  GPRs[1] = reinterpret_cast<uintptr_t>(Data.data() + 1);
  auto Run = [&](uint32_t Instr, bool JIT) {
    EmulatedAtomicState State {};
    REQUIRE(HandleUnalignedAccess(Thread, UnalignedHandlerType::HalfBarrier, reinterpret_cast<uintptr_t>(&Instr), GPRs.data(), State, JIT) == 4);
  };
  Thread->ExclusiveStore.Size = 0;
  Run(0xb8bfc020, false); // ldapr w0, [x1]
  CHECK(Thread->ExclusiveStore.Size == 0);
  CHECK(GPRs[0] == 0x04030201);
  Run(0x885ffc20, false); // ldaxr w0, [x1]
  CHECK(Thread->ExclusiveStore.Size == 4);
  GPRs[3] = 0x12345678;
  Run(0x8802fc23, false); // stlxr w2, w3, [x1]
  CHECK(GPRs[2] == 0);
  CHECK(Thread->ExclusiveStore.Size == 0);
  Run(0x88dffc24, false); // ldar w4, [x1]
  CHECK(GPRs[4] == GPRs[3]);
  Run(0x889ffc20, false); // stlr w0, [x1]
  CHECK(GPRs[0] == 0x04030201);
  for (bool JIT : {false, true}) {
    GPRs[2] = 0;
    GPRs[3] = 0x08070605;
    Run(0x88e2fc23, JIT); // casal w2, w3, [x1]
    CHECK(GPRs[2] == 0x04030201);
    CHECK(Data[1] == 1);
    Run(0x88e2fc23, JIT);
    CHECK(GPRs[2] == 0x04030201);
    CHECK(Data[1] == 5);
    CHECK(Data[4] == 8);
    CHECK(Data[0] == 0xaa);
    CHECK(Data[5] == 0xbb);
    GPRs[2] = GPRs[3];
    GPRs[3] = GPRs[0];
    Run(0x88e2fc23, JIT);

    GPRs[2] = 0;
    GPRs[3] = 0;
    GPRs[4] = 0x76543210;
    GPRs[5] = 0xfedcba98;
    Run(0x0862fc24, JIT); // caspal w2, w3, w4, w5, [x1]
    CHECK(GPRs[2] == 0x04030201);
    CHECK(GPRs[3] == 0xbb);
    Run(0x0862fc24, JIT);
    CHECK(Data[1] == 0x10);
    CHECK(Data[8] == 0xfe);
    CHECK(Data[0] == 0xaa);
    CHECK(Data[9] == 0);
    std::swap(GPRs[2], GPRs[4]);
    std::swap(GPRs[3], GPRs[5]);
    Run(0x0862fc24, JIT);
  }
}
#endif
