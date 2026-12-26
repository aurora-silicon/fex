// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/LookupCache.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/fextl/vector.h>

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
    return {0, UINT64_MAX, false};
  }
};

struct TestContext {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};

  explicit TestContext(bool EnableAPFLG) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");

    auto Features = FEX::FetchHostFeatures(true);
    Features.SupportsAPFLG = EnableAPFLG;
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
  }

  ~TestContext() {
    CTX->DestroyThread(Thread);
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
void* MapLow32BitMemory(size_t Size) {
  int HintFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_32BIT
  HintFlags |= MAP_32BIT;
#endif
  for (uint64_t Hint = 0x2000'0000ULL; Hint <= 0xE000'0000ULL; Hint += 0x1000'0000ULL) {
#ifdef MAP_FIXED_NOREPLACE
    void* FixedPtr = mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (FixedPtr != MAP_FAILED) {
      const uint64_t Addr = reinterpret_cast<uint64_t>(FixedPtr);
      if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
        return FixedPtr;
      }
      munmap(FixedPtr, Size);
    }
#endif
    void* Ptr = mmap(reinterpret_cast<void*>(Hint), Size, PROT_READ | PROT_WRITE, HintFlags, -1, 0);
    if (Ptr == MAP_FAILED) {
      continue;
    }
    const uint64_t Addr = reinterpret_cast<uint64_t>(Ptr);
    if (Addr != 0 && Addr + Size <= 0x1'0000'0000ULL) {
      return Ptr;
    }
    munmap(Ptr, Size);
  }
  return MAP_FAILED;
}

struct JitFlagsEnv {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  DummySignalDelegator SignalDelegation;
  DummySyscallHandler SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};
  uint8_t* CodeMem {};
  uint8_t* DataMem {};
  void* OwnedCallRetStack {};
  uint64_t StopRIP {};
  uint64_t StopHandlerAddr {};
  bool Is64Bit {true};
  static constexpr size_t CodeSize = 16 * 1024;
  static constexpr size_t DataSize = 4096;

  JitFlagsEnv(bool Is64Bit_, bool EnableFlagM, bool EnableAPFLG)
    : Is64Bit(Is64Bit_) {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, Is64Bit ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLETELEMETRY, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_TSOENABLED, "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_VECTORTSOENABLED, "0");
#ifdef VIXL_SIMULATOR
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "0");
#else
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISABLE_VIXL_INDIRECT_RUNTIME_CALLS, "1");
#endif

    auto Features = FEX::FetchHostFeatures(Is64Bit);
    Features.IsInstCountCI = false;
    Features.SupportsFlagM = EnableFlagM;
    Features.SupportsFlagM2 = EnableFlagM;
    Features.SupportsAPFLG = EnableAPFLG;
    Features.ProcessFeatures.SupportsSVE128 = false;
    Features.ProcessFeatures.SupportsSVE256 = false;

    auto AllocBuf = [this](size_t Size) -> uint8_t* {
      void* Ptr = Is64Bit ? mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) : MapLow32BitMemory(Size);
      REQUIRE(Ptr != MAP_FAILED);
      if (!Is64Bit) {
        REQUIRE(reinterpret_cast<uint64_t>(Ptr) + Size <= 0x1'0000'0000ULL);
      }
      return static_cast<uint8_t*>(Ptr);
    };

    CodeMem = AllocBuf(CodeSize);
    DataMem = AllocBuf(DataSize);
    std::memset(CodeMem, 0xCC, CodeSize);
    std::memset(DataMem, 0, DataSize);

    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    CTX->SetSignalDelegator(&SignalDelegation);
    CTX->SetSyscallHandler(&SyscallHandler);
    REQUIRE(CTX->InitCore());
    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = GDT;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = GDT;
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CSGDT = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CSGDT, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CSGDT, 0xF'FFFFU);
    CSGDT->L = Is64Bit ? 1 : 0;
    CSGDT->D = Is64Bit ? 0 : 1;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CSGDT);

    if (!Thread->CallRetStackBase) {
      OwnedCallRetStack = FEXCore::Allocator::mmap(nullptr, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE, PROT_READ | PROT_WRITE,
                                                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      REQUIRE(OwnedCallRetStack != MAP_FAILED);
      Thread->CallRetStackBase = OwnedCallRetStack;
    }
    Frame->State.callret_sp = reinterpret_cast<uint64_t>(Thread->CallRetStackBase) + FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE / 2;

    const auto SigCfg = Impl()->Dispatcher->MakeSignalDelegatorConfig();
    StopHandlerAddr = SigCfg.ThreadStopHandlerAddressSpillSRA;
    StopRIP = reinterpret_cast<uint64_t>(CodeMem + CodeSize - 16);
    Thread->LookupCache->AddBlockMapping(Thread, StopRIP, {}, reinterpret_cast<void*>(StopHandlerAddr));
  }

  ~JitFlagsEnv() {
    if (Thread) {
      if (OwnedCallRetStack && Thread->CallRetStackBase == OwnedCallRetStack) {
        Thread->CallRetStackBase = nullptr;
      }
      CTX->DestroyThread(Thread);
    }
    if (OwnedCallRetStack && OwnedCallRetStack != MAP_FAILED) {
      FEXCore::Allocator::munmap(OwnedCallRetStack, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
    }
    CTX.reset();
    if (CodeMem && CodeMem != MAP_FAILED) {
      munmap(CodeMem, CodeSize);
    }
    if (DataMem && DataMem != MAP_FAILED) {
      munmap(DataMem, DataSize);
    }
    FEXCore::Config::Shutdown();
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  uint64_t EmitSlot(size_t SlotIdx, std::initializer_list<uint8_t> Bytes) {
    constexpr size_t Stride = 64;
    REQUIRE((SlotIdx + 1) * Stride < CodeSize - 64);
    uint8_t* Dst = CodeMem + SlotIdx * Stride;
    std::memset(Dst, 0xCC, Stride);
    std::memcpy(Dst, Bytes.begin(), Bytes.size());
    return reinterpret_cast<uint64_t>(Dst);
  }

  uint64_t PrepareStack(size_t Offset = 2048) {
    uint64_t SP = reinterpret_cast<uint64_t>(DataMem + Offset);
    if (Is64Bit) {
      *reinterpret_cast<uint64_t*>(SP) = StopRIP;
    } else {
      *reinterpret_cast<uint32_t*>(SP) = static_cast<uint32_t>(StopRIP);
    }
    Thread->CurrentFrame->State.gregs[FEXCore::X86State::REG_RSP] = SP;
    return SP;
  }
};

constexpr uint32_t kArchAllNoTF =
  (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_RESERVED_LOC) |
  (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC) |
  (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_IF_LOC) | (1U << FEXCore::X86State::RFLAG_DF_RAW_LOC) |
  (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC) | (3U << FEXCore::X86State::RFLAG_IOPL_LOC) | (1U << FEXCore::X86State::RFLAG_NT_LOC) |
  (1U << FEXCore::X86State::RFLAG_RF_LOC) | (1U << FEXCore::X86State::RFLAG_VM_LOC) | (1U << FEXCore::X86State::RFLAG_AC_LOC) |
  (1U << FEXCore::X86State::RFLAG_VIF_LOC) | (1U << FEXCore::X86State::RFLAG_VIP_LOC) | (1U << FEXCore::X86State::RFLAG_ID_LOC);
static_assert(kArchAllNoTF == 0x003F7ED7U);

// VIXL simulator and non-Apple ARM64 CPUs do not implement Apple's proprietary NZCV[27:26] APFLG bits.
// Execute APFLG JIT tests whenever the host actually supports hardware APFLG; compile-only coverage
// still validates all 4 (FlagM x APFLG) combinations everywhere.
fextl::vector<bool> ExecutableAPFLGModes() {
  fextl::vector<bool> Modes {false};
#if !defined(VIXL_SIMULATOR) && defined(_M_ARM_64)
  if (FEX::FetchHostFeatures(true).SupportsAPFLG) {
    Modes.push_back(true);
  }
#endif
  return Modes;
}
#endif
} // namespace

TEST_CASE("Default CPUState initializes IF=1, DF=+1, and ReconstructCompactedEFLAGS=0x202") {
  for (bool EnableAPFLG : {false, true}) {
    DYNAMIC_SECTION("SupportsAPFLG=" << EnableAPFLG) {
      TestContext Env(EnableAPFLG);
      auto* Frame = Env.Thread->CurrentFrame;

      CHECK(Frame->State.GetPackedMiscFlags() == (1U << FEXCore::X86State::RFLAG_IF_LOC));
      CHECK(Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] == 1);
      CHECK(Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] == 0);
      CHECK(Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) == 0x202U);
    }
  }
}

TEST_CASE("ReconstructCompactedEFLAGS does not leak RFLAG_NZCV_LOC or upper flag byte bits") {
  for (bool EnableAPFLG : {false, true}) {
    DYNAMIC_SECTION("SupportsAPFLG=" << EnableAPFLG) {
      TestContext Env(EnableAPFLG);
      auto* Frame = Env.Thread->CurrentFrame;

      // Populate valid x86 flags including CF, PF, AF, ZF, SF, DF, OF, IOPL, NT, AC, and ID.
      constexpr uint32_t InputEFLAGS =
        (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_RESERVED_LOC) |
        (1U << FEXCore::X86State::RFLAG_PF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_AF_RAW_LOC) |
        (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_IF_LOC) |
        (1U << FEXCore::X86State::RFLAG_DF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC) | (3U << FEXCore::X86State::RFLAG_IOPL_LOC) |
        (1U << FEXCore::X86State::RFLAG_NT_LOC) | (1U << FEXCore::X86State::RFLAG_AC_LOC) | (1U << FEXCore::X86State::RFLAG_ID_LOC);

      Env.CTX->SetFlagsFromCompactedEFLAGS(Env.Thread, InputEFLAGS);

      // Verify Packed_NZCV in flags[24..27] is non-zero (especially byte 27 with N/Z/V/APFLG bits).
      uint32_t PackedNZCV {};
      memcpy(&PackedNZCV, &Frame->State.flags[FEXCore::X86State::RFLAG_NZCV_LOC], sizeof(PackedNZCV));
      REQUIRE(PackedNZCV != 0);

      // Inject garbage into every bit outside RFLAG_MISC_MASK and into upper TF bits to verify strict masking.
      Frame->State.SetPackedMiscFlags(Frame->State.GetPackedMiscFlags() | ~FEXCore::X86State::RFLAG_MISC_MASK);
      Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] |= 0xFEU;

      const uint32_t Reconstructed = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
      CHECK((Reconstructed & 0xFFC00000U) == 0);
      CHECK(Reconstructed == InputEFLAGS);
    }
  }
}

TEST_CASE("SetFlagsFromCompactedEFLAGS stops at RFLAG_ID_LOC and ignores bits 22..31") {
  for (bool EnableAPFLG : {false, true}) {
    DYNAMIC_SECTION("SupportsAPFLG=" << EnableAPFLG) {
      TestContext Env(EnableAPFLG);
      auto* Frame = Env.Thread->CurrentFrame;

      // Clear reserved slots 22..23 and 28..31 before setting EFLAGS with all high bits set.
      Frame->State.flags[22] = 0;
      Frame->State.flags[23] = 0;
      for (size_t i = 28; i < FEXCore::Core::CPUState::NUM_EFLAG_BITS; ++i) {
        Frame->State.flags[i] = 0;
      }

      Env.CTX->SetFlagsFromCompactedEFLAGS(Env.Thread, 0xFFFF'FFFFU);

      CHECK(Frame->State.flags[22] == 0);
      CHECK(Frame->State.flags[23] == 0);
      for (size_t i = 28; i < FEXCore::Core::CPUState::NUM_EFLAG_BITS; ++i) {
        CHECK(Frame->State.flags[i] == 0);
      }

      const uint32_t Reconstructed = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
      CHECK((Reconstructed & 0xFFC00000U) == 0);
      CHECK((Reconstructed & 0x00008028U) == 0); // Reserved-0 bits 3, 5, 15 must read 0.
      CHECK(Reconstructed == (0x003F7ED7U | (1U << FEXCore::X86State::RFLAG_TF_RAW_LOC)));

      // Verify clearing RF in packed misc leaves all other misc flags intact.
      Frame->State.SetPackedMiscFlags(Frame->State.GetPackedMiscFlags() & ~(1U << FEXCore::X86State::RFLAG_RF_LOC));
      const uint32_t AfterRFClear = Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0);
      CHECK(AfterRFClear == ((0x003F7ED7U | (1U << FEXCore::X86State::RFLAG_TF_RAW_LOC)) & ~(1U << FEXCore::X86State::RFLAG_RF_LOC)));
    }
  }
}

#if defined(VIXL_SIMULATOR) || defined(_M_ARM_64)
TEST_CASE("JIT pushfq/popfq round-trip, flag effects, and DF +/-1 conversion") {
  for (bool EnableFlagM : {false, true}) {
    for (bool EnableAPFLG : ExecutableAPFLGModes()) {
      DYNAMIC_SECTION("FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
        JitFlagsEnv Env(true, EnableFlagM, EnableAPFLG);
        auto* Frame = Env.Thread->CurrentFrame;

        // Slot 0: push rdi; popfq; pushfq; pop rax; ret
        const uint64_t RoundTripRIP = Env.EmitSlot(0, {0x57, 0x9D, 0x9C, 0x58, 0xC3});

        // Slot 1: push r8; popfq; setc al; setp cl; setz dl; sets bl; seto r9b; movsb; ret
        const uint64_t CheckRIP = Env.EmitSlot(1, {
                                                    0x41, 0x50,             // push r8
                                                    0x9D,                   // popfq
                                                    0x0F, 0x92, 0xC0,       // setc al
                                                    0x0F, 0x9A, 0xC1,       // setp cl
                                                    0x0F, 0x94, 0xC2,       // setz dl
                                                    0x0F, 0x98, 0xC3,       // sets bl
                                                    0x41, 0x0F, 0x90, 0xC1, // seto r9b
                                                    0xA4,                   // movsb
                                                    0xC3,                   // ret
                                                  });

        auto RunRoundTrip = [&](uint64_t Input) -> uint64_t {
          Env.PrepareStack();
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = Input;
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0xDEAD'BEEF'CAFE'BABEULL;
          Frame->State.rip = RoundTripRIP;
          Env.CTX->ExecuteThread(Env.Thread);
          return Frame->State.gregs[FEXCore::X86State::REG_RAX];
        };

        // Zero input must synthesize RES1 (bit 1) and force IF (bit 9).
        CHECK(RunRoundTrip(0) == 0x202ULL);
        CHECK(Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) == 0x202U);

        // All bits set (except TF=0) must mask out reserved bits 3, 5, 15, and 22..63.
        const uint64_t AllNoTFInput = ~uint64_t {1ULL << FEXCore::X86State::RFLAG_TF_RAW_LOC};
        CHECK(RunRoundTrip(AllNoTFInput) == kArchAllNoTF);
        CHECK(Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) == kArchAllNoTF);

        // Single-bit isolation across every writable architectural EFLAGS bit (except TF).
        constexpr std::array<uint32_t, 16> WritableBits {{
          FEXCore::X86State::RFLAG_CF_RAW_LOC,
          FEXCore::X86State::RFLAG_PF_RAW_LOC,
          FEXCore::X86State::RFLAG_AF_RAW_LOC,
          FEXCore::X86State::RFLAG_ZF_RAW_LOC,
          FEXCore::X86State::RFLAG_SF_RAW_LOC,
          FEXCore::X86State::RFLAG_DF_RAW_LOC,
          FEXCore::X86State::RFLAG_OF_RAW_LOC,
          FEXCore::X86State::RFLAG_IOPL_LOC,
          FEXCore::X86State::RFLAG_IOPL_LOC + 1,
          FEXCore::X86State::RFLAG_NT_LOC,
          FEXCore::X86State::RFLAG_RF_LOC,
          FEXCore::X86State::RFLAG_VM_LOC,
          FEXCore::X86State::RFLAG_AC_LOC,
          FEXCore::X86State::RFLAG_VIF_LOC,
          FEXCore::X86State::RFLAG_VIP_LOC,
          FEXCore::X86State::RFLAG_ID_LOC,
        }};

        for (uint32_t Bit : WritableBits) {
          const uint64_t Expected = 0x202ULL | (1ULL << Bit);
          CHECK(RunRoundTrip(1ULL << Bit) == Expected);
          CHECK(Env.CTX->ReconstructCompactedEFLAGS(Env.Thread, 0, nullptr, 0) == Expected);
        }

        // Verify live arithmetic flags (CF/PF/ZF/SF/OF) and DF (+/-1) via setcc + movsb.
        const uint64_t SrcAddr = reinterpret_cast<uint64_t>(Env.DataMem + 256);
        const uint64_t DstAddr = reinterpret_cast<uint64_t>(Env.DataMem + 512);
        Env.DataMem[256] = 0x5A;

        for (uint32_t Pattern : {0x0000U, 0x08D5U, 0x0401U, 0x04C4U, 0x0840U}) {
          Env.PrepareStack();
          Env.DataMem[512] = 0x00;
          Frame->State.gregs[FEXCore::X86State::REG_RAX] = 0;
          Frame->State.gregs[FEXCore::X86State::REG_RCX] = 0;
          Frame->State.gregs[FEXCore::X86State::REG_RDX] = 0;
          Frame->State.gregs[FEXCore::X86State::REG_RBX] = 0;
          Frame->State.gregs[FEXCore::X86State::REG_RSI] = SrcAddr;
          Frame->State.gregs[FEXCore::X86State::REG_R8] = Pattern;
          Frame->State.gregs[FEXCore::X86State::REG_R9] = 0;
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = DstAddr;
          Frame->State.rip = CheckRIP;
          Env.CTX->ExecuteThread(Env.Thread);

          const bool DF = (Pattern & (1U << FEXCore::X86State::RFLAG_DF_RAW_LOC)) != 0;
          CHECK((Frame->State.gregs[FEXCore::X86State::REG_RAX] & 0xFF) == ((Pattern >> FEXCore::X86State::RFLAG_CF_RAW_LOC) & 1));
          CHECK((Frame->State.gregs[FEXCore::X86State::REG_RCX] & 0xFF) == ((Pattern >> FEXCore::X86State::RFLAG_PF_RAW_LOC) & 1));
          CHECK((Frame->State.gregs[FEXCore::X86State::REG_RDX] & 0xFF) == ((Pattern >> FEXCore::X86State::RFLAG_ZF_RAW_LOC) & 1));
          CHECK((Frame->State.gregs[FEXCore::X86State::REG_RBX] & 0xFF) == ((Pattern >> FEXCore::X86State::RFLAG_SF_RAW_LOC) & 1));
          CHECK((Frame->State.gregs[FEXCore::X86State::REG_R9] & 0xFF) == ((Pattern >> FEXCore::X86State::RFLAG_OF_RAW_LOC) & 1));
          CHECK(Env.DataMem[512] == 0x5A);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RSI] == (DF ? SrcAddr - 1 : SrcAddr + 1));
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDI] == (DF ? DstAddr - 1 : DstAddr + 1));
          CHECK(Frame->State.flags[FEXCore::X86State::RFLAG_DF_RAW_LOC] == (DF ? 0xFFU : 1U));
        }
      }
    }
  }
}

TEST_CASE("JIT o16 popf preserves upper EFLAGS bits 16..21 and o16 pushf writes 16 bits") {
  for (bool EnableFlagM : {false, true}) {
    for (bool EnableAPFLG : ExecutableAPFLGModes()) {
      DYNAMIC_SECTION("FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
        JitFlagsEnv Env(true, EnableFlagM, EnableAPFLG);
        auto* Frame = Env.Thread->CurrentFrame;

        // Slot 0: push rdi; popfq; sub rsp, 2; mov word [rsp], si; o16 popf; pushfq; pop rax; o16 pushf; movzx rdx, word [rsp]; add rsp, 2; ret
        const uint64_t TestRIP = Env.EmitSlot(0, {
                                                   0x57,                         // push rdi
                                                   0x9D,                         // popfq
                                                   0x48, 0x83, 0xEC, 0x02,       // sub rsp, 2
                                                   0x66, 0x89, 0x34, 0x24,       // mov word [rsp], si
                                                   0x66, 0x9D,                   // o16 popf
                                                   0x9C,                         // pushfq
                                                   0x58,                         // pop rax
                                                   0x66, 0x9C,                   // o16 pushf
                                                   0x48, 0x0F, 0xB7, 0x14, 0x24, // movzx rdx, word [rsp]
                                                   0x48, 0x83, 0xC4, 0x02,       // add rsp, 2
                                                   0xC3,                         // ret
                                                 });

        // Case 1: Set all upper bits 16..21 and all low bits, then o16 popf 0x0000 -> upper bits 16..21 preserved!
        Env.PrepareStack();
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = kArchAllNoTF;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x0000;
        Frame->State.rip = TestRIP;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x003F0202ULL);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 0x0202ULL);

        // Case 2: Set ID|AC (0x00240000), then o16 popf 0xFEFF (TF=0, reserved bits 3/5/15 set) -> ID|AC preserved, reserved cleared!
        Env.PrepareStack();
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = (1ULL << FEXCore::X86State::RFLAG_ID_LOC) | (1ULL << FEXCore::X86State::RFLAG_AC_LOC);
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0xFEFF;
        Frame->State.rip = TestRIP;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RAX] == 0x00247ED7ULL);
        CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == 0x7ED7ULL);
      }
    }
  }
}

TEST_CASE("JIT TF multi-bit preservation on popfq and zero TF-to-IF bleed on pushfq") {
  for (bool EnableFlagM : {false, true}) {
    DYNAMIC_SECTION("FlagM=" << EnableFlagM) {
      JitFlagsEnv Env(true, EnableFlagM, false);
      auto* Frame = Env.Thread->CurrentFrame;
      Frame->Pointers.GuestSignal_SIGTRAP = Env.StopHandlerAddr;

      // Slot 0: pushfq; nop; ret
      const uint64_t PushfRIP = Env.EmitSlot(0, {0x9C, 0x90, 0xC3});
      // Slot 1: popfq; nop; ret
      const uint64_t PopfRIP = Env.EmitSlot(1, {0x9D, 0x90, 0xC3});
      const uint64_t PopfNopRIP = PopfRIP + 1;
      const uint64_t PopfRetRIP = PopfRIP + 2;

      // 1. pushfq with flags[TF]=0b11 (entered via 0b01 -> EmitTFCheck sets 0b11) and IF=0 must NOT bleed TF bit 1 into IF (bit 9).
      {
        const uint64_t SP = Env.PrepareStack();
        Frame->State.SetPackedMiscFlags(0); // IF=0 specifically to catch any bit-1 bleed from flags[TF]
        Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0b01;
        Frame->SynchronousFaultData = {};
        Frame->State.rip = PushfRIP;
        Env.CTX->ExecuteThread(Env.Thread);

        CHECK(Frame->SynchronousFaultData.Signal == FEXCore::Core::FAULT_SIGTRAP);
        CHECK(Frame->State.rip == PushfRIP + 1);
        const uint64_t PushedFlags = *reinterpret_cast<uint64_t*>(SP - 8);
        CHECK((PushedFlags & (1ULL << FEXCore::X86State::RFLAG_TF_RAW_LOC)) != 0);
        CHECK((PushedFlags & (1ULL << FEXCore::X86State::RFLAG_IF_LOC)) == 0);
      }

      // 2. popfq setting TF=1 from TF=0: executes next instruction (nop), then traps at ret with flags[TF]=0b01.
      {
        const uint64_t SP = Env.PrepareStack();
        *reinterpret_cast<uint64_t*>(SP - 8) = 0x202ULL | (1ULL << FEXCore::X86State::RFLAG_TF_RAW_LOC);
        Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP - 8;
        Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0b00;
        Frame->SynchronousFaultData = {};
        Frame->State.rip = PopfRIP;
        Env.CTX->ExecuteThread(Env.Thread);

        CHECK(Frame->SynchronousFaultData.Signal == FEXCore::Core::FAULT_SIGTRAP);
        CHECK(Frame->State.rip == PopfRetRIP);
        CHECK(Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] == 0b01);
      }

      // 3. popfq with TF=1 while TF is already active (0b01 -> EmitTFCheck sets 0b11 -> popfq preserves bit 1): traps at nop with flags[TF]=0b01.
      {
        const uint64_t SP = Env.PrepareStack();
        *reinterpret_cast<uint64_t*>(SP - 8) = 0x202ULL | (1ULL << FEXCore::X86State::RFLAG_TF_RAW_LOC);
        Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP - 8;
        Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0b01;
        Frame->SynchronousFaultData = {};
        Frame->State.rip = PopfRIP;
        Env.CTX->ExecuteThread(Env.Thread);

        CHECK(Frame->SynchronousFaultData.Signal == FEXCore::Core::FAULT_SIGTRAP);
        CHECK(Frame->State.rip == PopfNopRIP);
        CHECK(Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] == 0b01);
      }

      // 4. popfq clearing TF=0 while TF is active (0b01 -> EmitTFCheck sets 0b11 -> popfq sets 0b10): pending trap fires at nop with flags[TF]=0b00.
      {
        const uint64_t SP = Env.PrepareStack();
        *reinterpret_cast<uint64_t*>(SP - 8) = 0x202ULL;
        Frame->State.gregs[FEXCore::X86State::REG_RSP] = SP - 8;
        Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] = 0b01;
        Frame->SynchronousFaultData = {};
        Frame->State.rip = PopfRIP;
        Env.CTX->ExecuteThread(Env.Thread);

        CHECK(Frame->SynchronousFaultData.Signal == FEXCore::Core::FAULT_SIGTRAP);
        CHECK(Frame->State.rip == PopfNopRIP);
        CHECK(Frame->State.flags[FEXCore::X86State::RFLAG_TF_RAW_LOC] == 0b00);
      }
    }
  }
}

TEST_CASE("JIT LAHF/SAHF round-trip preserves OF, DF, and packed misc EFLAGS") {
  for (bool EnableFlagM : {false, true}) {
    for (bool EnableAPFLG : ExecutableAPFLGModes()) {
      DYNAMIC_SECTION("FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
        JitFlagsEnv Env(true, EnableFlagM, EnableAPFLG);
        auto* Frame = Env.Thread->CurrentFrame;

        // push rdi; popfq; mov rax, rsi; sahf; mov eax, 0; lahf; pushfq; pop rdx; ret
        const uint64_t CleanRIP = Env.EmitSlot(0, {
                                                    0x57, // push rdi
                                                    0x9D, // popfq
                                                    0x48,
                                                    0x89,
                                                    0xF0, // mov rax, rsi
                                                    0x9E, // sahf
                                                    0xB8,
                                                    0x00,
                                                    0x00,
                                                    0x00,
                                                    0x00, // mov eax, 0 (does not modify flags)
                                                    0x9F, // lahf
                                                    0x9C, // pushfq
                                                    0x5A, // pop rdx
                                                    0xC3, // ret
                                                  });

        constexpr uint64_t UpperInit = (1ULL << FEXCore::X86State::RFLAG_OF_RAW_LOC) | (1ULL << FEXCore::X86State::RFLAG_DF_RAW_LOC) |
                                       (3ULL << FEXCore::X86State::RFLAG_IOPL_LOC) | (1ULL << FEXCore::X86State::RFLAG_NT_LOC) |
                                       (1ULL << FEXCore::X86State::RFLAG_AC_LOC) | (1ULL << FEXCore::X86State::RFLAG_ID_LOC);

        for (uint32_t AHVal : {0x00U, 0xFFU, 0xD5U, 0x81U, 0x44U, 0x10U}) {
          Env.PrepareStack();
          Frame->State.gregs[FEXCore::X86State::REG_RDI] = UpperInit;
          Frame->State.gregs[FEXCore::X86State::REG_RSI] = static_cast<uint64_t>(AHVal) << 8;
          Frame->State.rip = CleanRIP;
          Env.CTX->ExecuteThread(Env.Thread);

          const uint32_t ExpectedLow8 = (AHVal & 0xD5U) | 0x02U;
          CHECK(((Frame->State.gregs[FEXCore::X86State::REG_RAX] >> 8) & 0xFFU) == ExpectedLow8);
          CHECK(Frame->State.gregs[FEXCore::X86State::REG_RDX] == (UpperInit | 0x200ULL | ExpectedLow8));
        }
      }
    }
  }
}

TEST_CASE("JIT 32-bit pushfd/popfd and o16 popf preserve upper bits") {
  for (bool EnableFlagM : {false, true}) {
    for (bool EnableAPFLG : ExecutableAPFLGModes()) {
      DYNAMIC_SECTION("FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
        JitFlagsEnv Env(false, EnableFlagM, EnableAPFLG);
        auto* Frame = Env.Thread->CurrentFrame;

        // 32-bit: push edi; popfd; sub esp, 2; mov word [esp], si; o16 popf; pushfd; pop eax; ret
        const uint64_t Test32RIP = Env.EmitSlot(0, {
                                                     0x57, // push edi
                                                     0x9D, // popfd
                                                     0x83,
                                                     0xEC,
                                                     0x02, // sub esp, 2
                                                     0x66,
                                                     0x89,
                                                     0x34,
                                                     0x24, // mov word [esp], si
                                                     0x66,
                                                     0x9D, // o16 popf
                                                     0x9C, // pushfd
                                                     0x58, // pop eax
                                                     0xC3, // ret
                                                   });

        Env.PrepareStack();
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = kArchAllNoTF;
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x0000;
        Frame->State.rip = Test32RIP;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(static_cast<uint32_t>(Frame->State.gregs[FEXCore::X86State::REG_RAX]) == 0x003F0202U);

        Env.PrepareStack();
        Frame->State.gregs[FEXCore::X86State::REG_RDI] = (1U << FEXCore::X86State::RFLAG_ID_LOC) | (1U << FEXCore::X86State::RFLAG_AC_LOC);
        Frame->State.gregs[FEXCore::X86State::REG_RSI] = 0x7ED7;
        Frame->State.rip = Test32RIP;
        Env.CTX->ExecuteThread(Env.Thread);
        CHECK(static_cast<uint32_t>(Frame->State.gregs[FEXCore::X86State::REG_RAX]) == 0x00247ED7U);
      }
    }
  }
}

TEST_CASE("JIT compiles pushf/popf/o16 popf/lahf/sahf cleanly for all FlagM x APFLG combinations") {
  for (bool Is64Bit : {true, false}) {
    for (bool EnableFlagM : {false, true}) {
      for (bool EnableAPFLG : {false, true}) {
        DYNAMIC_SECTION("Is64Bit=" << Is64Bit << " FlagM=" << EnableFlagM << " APFLG=" << EnableAPFLG) {
          JitFlagsEnv Env(Is64Bit, EnableFlagM, EnableAPFLG);
          const uint64_t PushfRIP = Env.EmitSlot(0, {0x9C, 0xC3});
          const uint64_t PopfRIP = Env.EmitSlot(1, {0x9D, 0xC3});
          const uint64_t Pushf16RIP = Env.EmitSlot(2, {0x66, 0x9C, 0xC3});
          const uint64_t Popf16RIP = Env.EmitSlot(3, {0x66, 0x9D, 0xC3});
          const uint64_t LahfSahfRIP = Env.EmitSlot(4, {0x9E, 0x9F, 0xC3});

          for (uint64_t RIP : {PushfRIP, PopfRIP, Pushf16RIP, Popf16RIP, LahfSahfRIP}) {
            Env.CTX->CompileRIPCount(Env.Thread, RIP, 0);
            CHECK(Env.Thread->LookupCache->FindBlock(Env.Thread, RIP) != 0);
          }
        }
      }
    }
  }
}
#endif
