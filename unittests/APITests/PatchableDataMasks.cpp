// SPDX-License-Identifier: MIT
#include "Common/HostFeatures.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Utils/crc32.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CodeCache.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <pthread.h>
#include <span>
#include <unistd.h>

namespace {

uint64_t DecodeLogicalImm64(uint32_t Insn) {
  const uint32_t N = (Insn >> 22) & 1U;
  const uint32_t ImmR = (Insn >> 16) & 0x3FU;
  const uint32_t ImmS = (Insn >> 10) & 0x3FU;
  const uint32_t Combined = (N << 6) | (~ImmS & 0x3FU);

  int Len = 6;
  while (Len > 0 && ((Combined >> Len) & 1U) == 0) {
    --Len;
  }
  REQUIRE(Len >= 1);

  const uint32_t ESize = 1U << Len;
  const uint32_t Levels = ESize - 1U;
  const uint32_t S = ImmS & Levels;
  const uint32_t R = ImmR & Levels;
  const uint64_t WElement = (S + 1U == 64U) ? ~0ULL : ((1ULL << (S + 1U)) - 1ULL);
  uint64_t Rotated = R == 0 ? WElement : ((WElement >> R) | (WElement << (ESize - R)));
  if (ESize < 64U) {
    Rotated &= (1ULL << ESize) - 1ULL;
  }

  uint64_t Result = 0;
  for (uint32_t Shift = 0; Shift < 64U; Shift += ESize) {
    Result |= Rotated << Shift;
  }
  return Result;
}

uint64_t EvalPatchableSlot(std::span<const uint32_t> Insns, uint8_t ExpectedRegIdx) {
  bool Defined = false;
  uint64_t RegValue = 0xDEADBEEFCAFEBABEULL;

  for (uint32_t Insn : Insns) {
    if (Insn == 0xD503201FU) { // nop
      continue;
    }

    const uint8_t Rd = static_cast<uint8_t>(Insn & 0x1FU);
    REQUIRE(Rd == ExpectedRegIdx);

    if ((Insn & 0xFF800000U) == 0xD2800000U) { // movz xD, #imm16, lsl #(hw*16)
      const uint32_t HW = (Insn >> 21) & 3U;
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      RegValue = Imm16 << (HW * 16U);
      Defined = true;
    } else if ((Insn & 0xFF800000U) == 0x92800000U) { // movn xD, #imm16, lsl #(hw*16)
      const uint32_t HW = (Insn >> 21) & 3U;
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      RegValue = ~(Imm16 << (HW * 16U));
      Defined = true;
    } else if ((Insn & 0xFF800000U) == 0xF2800000U) { // movk xD, #imm16, lsl #(hw*16)
      REQUIRE(Defined);
      const uint32_t HW = (Insn >> 21) & 3U;
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      RegValue = (RegValue & ~(0xFFFFULL << (HW * 16U))) | (Imm16 << (HW * 16U));
    } else if ((Insn & 0xFF8003E0U) == 0xB20003E0U) { // orr xD, xzr, #imm
      RegValue = DecodeLogicalImm64(Insn);
      Defined = true;
    } else {
      FAIL("Unexpected ARM64 instruction emitted by LoadPatchableConstant");
    }
  }

  REQUIRE(Defined);
  return RegValue;
}

class TestSyscallHandler final : public FEXCore::HLE::SyscallHandler, public FEXCore::Allocator::FEXAllocOperators {
public:
  void HandleSyscall(FEXCore::Core::CpuStateFrame*) override { }

  FEXCore::HLE::ExecutableRangeInfo QueryGuestExecutableRange(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return {0, UINT64_MAX, true};
  }

  std::optional<FEXCore::ExecutableFileSectionInfo> LookupExecutableFileSection(FEXCore::Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
};

class TestSignalDelegator final : public FEXCore::SignalDelegator, public FEXCore::Allocator::FEXAllocOperators { };

class EmptyConfigLayer final : public FEXCore::Config::Layer {
public:
  explicit EmptyConfigLayer(FEXCore::Config::LayerType Type)
    : FEXCore::Config::Layer(Type) { }
  void Load() override { }
};

class TestThread final : public FEXCore::Threads::Thread, public FEXCore::Allocator::FEXAllocOperators {
public:
  TestThread(FEXCore::Threads::ThreadFunc Func, void* Arg) {
    Joinable = pthread_create(&Handle, nullptr, Func, Arg) == 0;
  }

  ~TestThread() override {
    if (Joinable) {
      pthread_join(Handle, nullptr);
    }
  }

  bool joinable() override {
    return Joinable;
  }

  bool join(void** Ret) override {
    if (!Joinable) {
      return false;
    }
    Joinable = false;
    return pthread_join(Handle, Ret) == 0;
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

struct DiskCacheTestHarness {
  std::filesystem::path TempDir;
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  fextl::unique_ptr<TestSignalDelegator> SignalDelegator;
  fextl::unique_ptr<TestSyscallHandler> SyscallHandler;
  FEXCore::Core::InternalThreadState* Thread {};
  FEXCore::Core::CPUState::gdt_segment GDT[32] {};

  explicit DiskCacheTestHarness(bool AnonCaching = true, bool EnableMonoHacks = false) {
    std::string Template = (std::filesystem::temp_directory_path() / "fex-patchable-test-XXXXXX").string();
    char* Made = mkdtemp(Template.data());
    REQUIRE(Made != nullptr);
    TempDir = Made;

    LogMan::Throw::InstallHandler([](const char* Message) { fprintf(stderr, "FEX ASSERT: %s\n", Message); });
    LogMan::Msg::InstallHandler([](LogMan::DebugLevels Level, const char* Message) {
      if (Level <= LogMan::ERROR) {
        fprintf(stderr, "FEX [%s]: %s\n", LogMan::DebugLevelStr(Level), Message);
      }
    });
    FEXCore::Threads::Thread::SetInternalPointers({
      .CreateThread = [](FEXCore::Threads::ThreadFunc Func, void* Arg, FEXCore::Threads::Flags,
                         const char*) -> fextl::unique_ptr<FEXCore::Threads::Thread> { return fextl::make_unique<TestThread>(Func, Arg); },
      .CleanupAfterFork = []() { },
    });
    FEXCore::Config::Initialize();
    FEXCore::Config::Load();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyConfigLayer>(FEXCore::Config::LayerType::LAYER_MAIN));
    FEXCore::Config::ReloadMetaLayer();
    FEXCore::Config::Set(FEXCore::Config::CONFIG_IS64BIT_MODE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MULTIBLOCK, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHE, "1");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEANONCACHING, AnonCaching ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_MONOHACKS, EnableMonoHacks ? "1" : "0");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPATH, TempDir.string() + "/");
    FEXCore::Config::Set(FEXCore::Config::CONFIG_DISKCACHEPRUNESTALEENTRIES, "0");

    auto HostFeatures = FEX::FetchHostFeatures(true);
    CTX = FEXCore::Context::Context::CreateNewContext(HostFeatures);
    SignalDelegator = fextl::make_unique<TestSignalDelegator>();
    SyscallHandler = fextl::make_unique<TestSyscallHandler>();
    CTX->SetSignalDelegator(SignalDelegator.get());
    CTX->SetSyscallHandler(SyscallHandler.get());
    REQUIRE(CTX->InitCore());
    if (EnableMonoHacks) {
      CTX->MarkMonoDetected();
    }

    Thread = CTX->CreateThread();
    REQUIRE(Thread != nullptr);

    auto* Frame = Thread->CurrentFrame;
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &GDT[0];
    Frame->State.segment_arrays[FEXCore::Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &GDT[0];
    Frame->State.cs_idx = FEXCore::Core::CPUState::DEFAULT_USER_CS << 3;
    auto* CS = FEXCore::Core::CPUState::GetSegmentFromIndex(Frame->State, Frame->State.cs_idx);
    FEXCore::Core::CPUState::SetGDTBase(CS, 0);
    FEXCore::Core::CPUState::SetGDTLimit(CS, 0xF'FFFFU);
    CS->L = 1;
    CS->D = 0;
    Frame->State.cs_cached = FEXCore::Core::CPUState::CalculateGDTBase(*CS);
  }

  ~DiskCacheTestHarness() {
    if (Thread) {
      CTX->DestroyThread(Thread);
    }
    CTX.reset();
    FEXCore::Config::Shutdown();
    std::error_code EC;
    std::filesystem::remove_all(TempDir, EC);
  }

  FEXCore::Context::ContextImpl* Impl() const {
    return static_cast<FEXCore::Context::ContextImpl*>(CTX.get());
  }

  struct DecodeResult {
    fextl::vector<FEXCore::Frontend::Decoder::DataMask> Masks;
    bool FirstInstLiteralPatchable {};
    bool FirstInstGPRIndirectPatchable {};
    bool FirstInstSIBPatchable {};
    bool FirstInstRIPPatchable {};
  };

  DecodeResult DecodeSingleWithRet(std::span<const uint8_t> InstBytes, bool IsFileBacked) {
    fextl::vector<uint8_t> Code(InstBytes.begin(), InstBytes.end());
    Code.push_back(0xC3); // ret

    const uint64_t PC = reinterpret_cast<uint64_t>(Code.data());
    auto* Decoder = Thread->FrontendDecoder.get();
    Decoder->SetupDecodeInstructionsAtEntry(Thread, PC, 16, false, IsFileBacked);
    Decoder->DecodeLoop(Code.data());

    const auto* Info = Decoder->GetDecodedBlockInfo();
    REQUIRE(Info != nullptr);
    REQUIRE(Info->Blocks.size() == 1);
    const auto& Block = Info->Blocks[0];
    REQUIRE(Block.NumInstructions == 2);

    const auto& Inst = Block.DecodedInstructions[0];
    DecodeResult Res {};
    Res.Masks = Block.DataMasks;
    auto CheckOp = [&](const FEXCore::X86Tables::DecodedOperand& Op) {
      if (Op.IsLiteralPatchable()) {
        Res.FirstInstLiteralPatchable = true;
      }
      if (Op.IsGPRIndirect() && Op.Data.GPRIndirect.PatchableDisp) {
        Res.FirstInstGPRIndirectPatchable = true;
      }
      if (Op.IsSIB() && Op.Data.SIB.PatchableDisp) {
        Res.FirstInstSIBPatchable = true;
      }
      if (Op.IsRIPRelative() && Op.Data.RIPLiteral.PatchableDisp) {
        Res.FirstInstRIPPatchable = true;
      }
    };
    CheckOp(Inst.Dest);
    for (const auto& Src : Inst.Src) {
      CheckOp(Src);
    }

    Decoder->DelayedDisownBuffer();
    return Res;
  }
};

} // namespace

TEST_CASE("Arm64Emitter::LoadPatchableConstant exact sizes and values") {
  DiskCacheTestHarness Harness;
  std::array<uint32_t, 16> CodeBuf {};
  FEXCore::CPU::Arm64Emitter Emitter(Harness.Impl(), CodeBuf.data(), CodeBuf.size() * sizeof(uint32_t));
  const auto TestReg = ARMEmitter::Reg::r11;

  auto VerifyEmit = [&](uint64_t Value, uint8_t MaxInsns) {
    CodeBuf.fill(0xFFFFFFFFU);
    Emitter.SetCursorOffset(0);
    Emitter.LoadPatchableConstant(TestReg, Value, MaxInsns);
    REQUIRE(Emitter.GetCursorOffset() == static_cast<size_t>(MaxInsns) * 4U);
    const uint64_t Decoded = EvalPatchableSlot(std::span<const uint32_t>(CodeBuf.data(), MaxInsns), TestReg.Idx());
    CHECK(Decoded == Value);
  };

  SECTION("8-bit and 16-bit signed values in 1 instruction") {
    REQUIRE(FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, 1) == 1);
    REQUIRE(FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, 2) == 1);

    const std::array<int64_t, 11> Values = {
      0, 1, -1, 42, -42, 127, -128, 32767, -32768, 0xFFFF, -0x10000,
    };
    for (int64_t Val : Values) {
      const uint64_t UVal = static_cast<uint64_t>(Val);
      CHECK(FEXCore::CPU::Arm64Emitter::CanLoadPatchableConstant(UVal, 1));
      VerifyEmit(UVal, 1);
    }
    CHECK(FEXCore::CPU::Arm64Emitter::SignExtendPatchableData(0xFFULL, 1) == static_cast<uint64_t>(int64_t {-1}));
    CHECK(FEXCore::CPU::Arm64Emitter::SignExtendPatchableData(0x8000ULL, 2) == static_cast<uint64_t>(int64_t {-32768}));
  }

  SECTION("32-bit signed data and unsigned CRC values in 2 instructions") {
    REQUIRE(FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, 4) == 2);
    REQUIRE(FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE, 4) == 2);

    const std::array<uint64_t, 16> Values = {
      0ULL,
      1ULL,
      0xFFFFULL,
      0x10000ULL,
      0x12345678ULL,
      0x7FFF'FFFFULL,
      0x8000'0000ULL,
      0xFFFF'0000ULL,
      0xFFFF'FFFFULL,
      static_cast<uint64_t>(int64_t {-1}),
      static_cast<uint64_t>(int64_t {-0xFFFF}),
      static_cast<uint64_t>(int64_t {-0x10000}),
      static_cast<uint64_t>(int64_t {-0x12345}),
      static_cast<uint64_t>(int64_t {std::numeric_limits<int32_t>::min()}),
      static_cast<uint64_t>(int64_t {std::numeric_limits<int32_t>::min() + 0xFFFF}),
      0xFFFF'FFFF'8765'4321ULL,
    };
    for (uint64_t UVal : Values) {
      CHECK(FEXCore::CPU::Arm64Emitter::CanLoadPatchableConstant(UVal, 2));
      VerifyEmit(UVal, 2);
    }
    CHECK(FEXCore::CPU::Arm64Emitter::SignExtendPatchableData(0x80000000ULL, 4) ==
          static_cast<uint64_t>(int64_t {std::numeric_limits<int32_t>::min()}));
  }

  SECTION("48-bit canonical RIP values in 3 instructions") {
    constexpr uint8_t ExpectedRIPInsns = 3;
    constexpr auto RIPMoveType = FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE;
    REQUIRE(FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(RIPMoveType, 4) == ExpectedRIPInsns);

    const std::array<uint64_t, 8> Values = {
      0x0000'0000'0040'1000ULL,
      0x0000'7FFF'1234'5678ULL,
      0x0000'FFFF'FFFF'F000ULL,
      0xFFFF'FFFF'FF60'0000ULL,
      0xFFFF'8000'1234'5678ULL,
      0xFFFF'FFFF'FFFF'FFFFULL,
      0ULL,
      0x0000'1234'0000'5678ULL,
    };
    for (uint64_t UVal : Values) {
      CHECK(FEXCore::CPU::Arm64Emitter::CanLoadPatchableConstant(UVal, 3));
      VerifyEmit(UVal, 3);
    }
    CHECK_FALSE(FEXCore::CPU::Arm64Emitter::CanLoadPatchableConstant(0x0123'4567'89AB'CDEFULL, 3));
  }

  SECTION("64-bit values in 4 instructions") {
    REQUIRE(FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE, 8) == 4);

    const std::array<uint64_t, 10> Values = {
      0ULL,
      ~0ULL,
      static_cast<uint64_t>(std::numeric_limits<int64_t>::min()),
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
      0x0123'4567'89AB'CDEFULL,
      0xFEDC'BA98'7654'3210ULL,
      0xFFFF'FFFF'0123'FFFFULL,
      0x5555'5555'5555'5555ULL,
      0x0001'0002'0003'0004ULL,
      0xFFFE'FFFD'FFFC'FFFBULL,
    };
    for (uint64_t UVal : Values) {
      CHECK(FEXCore::CPU::Arm64Emitter::CanLoadPatchableConstant(UVal, 4));
      VerifyEmit(UVal, 4);
    }
  }

  SECTION("ApplyPackedCodeRelocations patches compact slots with live guest bytes") {
    alignas(8) std::array<uint8_t, 16> GuestBytes {};
    const int32_t LiveDisp = -0x23456;
    const uint64_t LiveImm64 = 0x1122'3344'5566'7788ULL;
    const int8_t LiveImm8 = -17;
    std::memcpy(&GuestBytes[0], &LiveImm8, 1);
    std::memcpy(&GuestBytes[4], &LiveDisp, 4);
    std::memcpy(&GuestBytes[8], &LiveImm64, 8);

    // Layout: [0]=1-insn data(1B), [4]=2-insn data(4B), [12]=4-insn data(8B),
    //         [28]=2-insn crc(4B), [36]=RIPInsns rip(4B)
    constexpr auto RIPMoveType = FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE;
    const uint8_t RIPInsns = FEXCore::CPU::Arm64Emitter::GetPatchableMoveInsns(RIPMoveType, 4);
    fextl::vector<uint32_t> HostCode(9U + RIPInsns, 0xD503201FU);

    std::array<FEXCore::DiskCache::BlobSmallRelocation, 5> Relocs {};
    Relocs[0].Offset = 0;
    Relocs[0].Type = static_cast<uint8_t>(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE);
    Relocs[0].PatchableData = {.RegisterIndex = 5, .ValueSize = 1, .SiteOffset = 0};

    Relocs[1].Offset = 4;
    Relocs[1].Type = static_cast<uint8_t>(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE);
    Relocs[1].PatchableData = {.RegisterIndex = 6, .ValueSize = 4, .SiteOffset = 4};

    Relocs[2].Offset = 12;
    Relocs[2].Type = static_cast<uint8_t>(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_DATA_MOVE);
    Relocs[2].PatchableData = {.RegisterIndex = 7, .ValueSize = 8, .SiteOffset = 8};

    Relocs[3].Offset = 28;
    Relocs[3].Type = static_cast<uint8_t>(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_CRC_MOVE);
    Relocs[3].PatchableData = {.RegisterIndex = 8, .ValueSize = 4, .SiteOffset = 4};

    Relocs[4].Offset = 36;
    Relocs[4].Type = static_cast<uint8_t>(FEXCore::CPU::RelocationTypes::RELOC_GUEST_PATCHABLE_RIP_MOVE);
    Relocs[4].PatchableData = {.RegisterIndex = 9, .ValueSize = 4, .SiteOffset = 4};

    const uint64_t GuestBase = reinterpret_cast<uint64_t>(GuestBytes.data());
    REQUIRE(Harness.Impl()->CodeCache.ApplyPackedCodeRelocations(GuestBase, std::as_writable_bytes(std::span(HostCode)), Relocs, {}));

    CHECK(EvalPatchableSlot(std::span<const uint32_t>(&HostCode[0], 1), 5) == static_cast<uint64_t>(int64_t {LiveImm8}));
    CHECK(EvalPatchableSlot(std::span<const uint32_t>(&HostCode[1], 2), 6) == static_cast<uint64_t>(int64_t {LiveDisp}));
    CHECK(EvalPatchableSlot(std::span<const uint32_t>(&HostCode[3], 4), 7) == LiveImm64);
    CHECK(EvalPatchableSlot(std::span<const uint32_t>(&HostCode[7], 2), 8) == FEXCore::Utils::crc32(&GuestBytes[4], 4));
    const uint64_t ExpectedRIPTarget = GuestBase + 4ULL + 4ULL + static_cast<uint64_t>(int64_t {LiveDisp});
    CHECK(EvalPatchableSlot(std::span<const uint32_t>(&HostCode[9], RIPInsns), 9) == ExpectedRIPTarget);
  }
}

TEST_CASE("Frontend::Decoder::DetectDataMasks filtering heuristics") {
  SECTION("cmp *, imm8 masked only for anonymous mappings when MonoHacks are active") {
    // cmp al, 0x42 (0x80 /7)
    const std::array<uint8_t, 3> CmpImm8_80 = {0x80, 0xF8, 0x42};
    // cmp rax, 0x42 (0x83 /7)
    const std::array<uint8_t, 4> CmpImm8_83 = {0x48, 0x83, 0xF8, 0x42};

    // Without MonoHacks: neither anonymous nor file-backed masks cmp imm8.
    {
      DiskCacheTestHarness Harness(true, false);
      REQUIRE(Harness.Impl()->DiskCache.IsReadingDiskCache());
      REQUIRE(Harness.Impl()->DiskCache.IsWritingDiskCache());
      CHECK(Harness.DecodeSingleWithRet(CmpImm8_80, false).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(CmpImm8_80, true).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(CmpImm8_83, false).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(CmpImm8_83, true).Masks.empty());
    }

    // With MonoHacks active: anonymous mappings mask cmp imm8, file-backed do not.
    {
      DiskCacheTestHarness Harness(true, true);
      auto Anon80 = Harness.DecodeSingleWithRet(CmpImm8_80, false);
      CHECK(Anon80.Masks.size() == 1);
      CHECK(Anon80.FirstInstLiteralPatchable);

      auto File80 = Harness.DecodeSingleWithRet(CmpImm8_80, true);
      CHECK(File80.Masks.empty());
      CHECK_FALSE(File80.FirstInstLiteralPatchable);

      auto Anon83 = Harness.DecodeSingleWithRet(CmpImm8_83, false);
      CHECK(Anon83.Masks.size() == 1);
      CHECK(Anon83.FirstInstLiteralPatchable);

      auto File83 = Harness.DecodeSingleWithRet(CmpImm8_83, true);
      CHECK(File83.Masks.empty());
      CHECK_FALSE(File83.FirstInstLiteralPatchable);
    }
  }

  SECTION("64-bit mode exempts imm32 and GPR/SIB disp32 for both anonymous and file-backed while keeping imm64 and RIP-relative masked") {
    DiskCacheTestHarness Harness(true, false);
    REQUIRE(Harness.Impl()->DiskCache.IsReadingDiskCache());
    REQUIRE(Harness.Impl()->DiskCache.IsWritingDiskCache());

    // Small and large imm32 (including float 1.0f = 0x3f800000 and INT32_MIN) are exempted in 64-bit mode.
    const std::array<uint8_t, 7> SubRspSmall = {0x48, 0x81, 0xEC, 0x00, 0x01, 0x00, 0x00};
    const std::array<uint8_t, 7> SubRspLarge = {0x48, 0x81, 0xEC, 0x00, 0x00, 0x01, 0x00};
    const std::array<uint8_t, 6> CmpEaxInt32Min = {0x81, 0xF8, 0x00, 0x00, 0x00, 0x80};
    const std::array<uint8_t, 10> MovFloat1 = {0xC7, 0x87, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F};
    // Small signed imm64 in (-0x10000, +0x10000) is exempted; large imm64 is masked.
    const std::array<uint8_t, 10> MovRaxNeg100 = {0x48, 0xB8, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    const std::array<uint8_t, 10> MovImm64 = {0x48, 0xB8, 0x78, 0x56, 0x34, 0x12, 0xFF, 0x7F, 0x00, 0x00};
    // GPRIndirect and SIB disp32 are exempted in 64-bit mode.
    const std::array<uint8_t, 6> GPRLarge = {0x8B, 0x85, 0x00, 0x00, 0x02, 0x00};
    const std::array<uint8_t, 7> SIBLarge = {0x8B, 0x84, 0xCC, 0x00, 0x00, 0x02, 0x00};
    const std::array<uint8_t, 7> SIBNoBaseLarge = {0x8B, 0x04, 0xCD, 0x00, 0x00, 0x02, 0x00};
    // RIP-relative MUST ALWAYS be masked even for tiny displacements (when caching is active).
    const std::array<uint8_t, 6> RIPPosSmall = {0x8B, 0x05, 0x10, 0x00, 0x00, 0x00};
    const std::array<uint8_t, 6> RIPNegSmall = {0x8B, 0x05, 0xF0, 0xFF, 0xFF, 0xFF};

    for (bool IsFileBacked : {false, true}) {
      CHECK(Harness.DecodeSingleWithRet(SubRspSmall, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(SubRspLarge, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(CmpEaxInt32Min, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(MovFloat1, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(MovRaxNeg100, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(GPRLarge, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(SIBLarge, IsFileBacked).Masks.empty());
      CHECK(Harness.DecodeSingleWithRet(SIBNoBaseLarge, IsFileBacked).Masks.empty());

      auto Imm64Res = Harness.DecodeSingleWithRet(MovImm64, IsFileBacked);
      CHECK(Imm64Res.Masks.size() == 1);
      CHECK(Imm64Res.FirstInstLiteralPatchable);

      auto RIPPosRes = Harness.DecodeSingleWithRet(RIPPosSmall, IsFileBacked);
      CHECK(RIPPosRes.Masks.size() == 1);
      CHECK(RIPPosRes.FirstInstRIPPatchable);

      auto RIPNegRes = Harness.DecodeSingleWithRet(RIPNegSmall, IsFileBacked);
      CHECK(RIPNegRes.Masks.size() == 1);
      CHECK(RIPNegRes.FirstInstRIPPatchable);
    }
  }

  SECTION("Anonymous 64-bit non-cached code (DiskCacheAnonCaching=0) skips DetectDataMasks completely") {
    DiskCacheTestHarness Harness(/*AnonCaching=*/false, /*EnableMonoHacks=*/true);
    REQUIRE(Harness.Impl()->DiskCache.IsReadingDiskCache());
    REQUIRE(Harness.Impl()->DiskCache.IsWritingDiskCache());
    REQUIRE_FALSE(Harness.Impl()->DiskCache.IsAnonCachingEnabled());

    const std::array<uint8_t, 10> MovImm64 = {0x48, 0xB8, 0x78, 0x56, 0x34, 0x12, 0xFF, 0x7F, 0x00, 0x00};
    const std::array<uint8_t, 6> RIPPosSmall = {0x8B, 0x05, 0x10, 0x00, 0x00, 0x00};
    const std::array<uint8_t, 3> CmpImm8_80 = {0x80, 0xF8, 0x42};

    // Anonymous non-cached code: ZERO masks for imm64, RIP-relative, and cmp imm8!
    CHECK(Harness.DecodeSingleWithRet(MovImm64, false).Masks.empty());
    CHECK(Harness.DecodeSingleWithRet(RIPPosSmall, false).Masks.empty());
    CHECK(Harness.DecodeSingleWithRet(CmpImm8_80, false).Masks.empty());

    // File-backed code in the same process still gets masks as expected.
    CHECK(Harness.DecodeSingleWithRet(MovImm64, true).FirstInstLiteralPatchable);
    CHECK(Harness.DecodeSingleWithRet(RIPPosSmall, true).FirstInstRIPPatchable);
  }
}

TEST_CASE("File-backed repeated imm32 stores emit zero nops and reuse constant") {
  DiskCacheTestHarness Harness;
  REQUIRE(Harness.Impl()->RequiresRelocatableConstants());

  SECTION("Back-to-back 64-bit 0x3f800000 stores emit zero nops and a single movz on HW-TSO (file-backed and anonymous)") {
    Harness.CTX->SetHardwareTSOSupport(true);
    // mov dword [rdi + 440], 0x3f800000; mov dword [rdi + 444], 0x3f800000; ret
    std::array<uint8_t, 21> Code = {
      0xC7, 0x87, 0xB8, 0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F,
      0xC7, 0x87, 0xBC, 0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F,
      0xC3,
    };
    const uint64_t PC = reinterpret_cast<uint64_t>(Code.data());
    for (bool IsFileBacked : {false, true}) {
      Harness.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Harness.Thread, PC, 64, false, IsFileBacked);
      auto Live = Harness.Impl()->CompileCode(Harness.Thread, PC, 64);
      REQUIRE(Live.CompiledCode.BlockBegin != nullptr);
      REQUIRE(Live.CompiledCode.EntryPoints.contains(PC));

      const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Live.CompiledCode.BlockBegin);
      const uint8_t* EntryPtr = Live.CompiledCode.EntryPoints.at(PC);
      const uint8_t* CodeEnd = Live.CompiledCode.BlockBegin + Header->OffsetToBlockTail;
      REQUIRE(CodeEnd > EntryPtr);

      const uint32_t* Insns = reinterpret_cast<const uint32_t*>(EntryPtr);
      const size_t Count = static_cast<size_t>(CodeEnd - EntryPtr) / 4;
      size_t NopCount = 0;
      size_t FloatConstMovCount = 0;
      for (size_t i = 0; i < Count; ++i) {
        if (Insns[i] == 0xD503201FU) {
          ++NopCount;
        }
        // movz w/x?, #0x3f80, lsl #16 -> bits [30:21] = 0b1010010101 (0x52A / 0xD2A), imm16 = 0x3f80
        if ((Insns[i] & 0x7FF00000U) == 0x52A00000U && ((Insns[i] >> 5) & 0xFFFFU) == 0x3F80U) {
          ++FloatConstMovCount;
        }
      }
      CHECK(NopCount == 0);
      CHECK(FloatConstMovCount == 1);
    }
  }
}

TEST_CASE("DiskCache store, reload, and bit-identical patching with compact slots") {
  DiskCacheTestHarness Harness(/*AnonCaching=*/true, /*EnableMonoHacks=*/true);
  REQUIRE(Harness.Impl()->DiskCache.IsReadingDiskCache());
  REQUIRE(Harness.Impl()->DiskCache.IsWritingDiskCache());

  // Guest block exercising 64-bit anonymous patchable relocation sizes (all values live at ret):
  //   [0..6]   sub rsp, 0x20000            (4B imm32 exempted in 64-bit mode)
  //   [7..12]  mov eax, [rbp - 0x20000]    (4B disp32 exempted in 64-bit mode)
  //   [13..22] mov rdx, 0x00007fff12345678 (8B imm64 -> 4-insn DATA_MOVE)
  //   [23..28] mov ecx, [rip + 0x20]       (4B RIP disp32 -> 3-insn RIP_MOVE)
  //   [29..31] cmp al, 0x42                (1B imm8, anon + MonoHacks -> 1-insn DATA_MOVE; flags live at ret)
  //   [32]     ret
  std::array<uint8_t, 34> Guest1 = {
    0x48, 0x81, 0xEC, 0x00, 0x00, 0x02, 0x00,                   // sub rsp, 0x20000
    0x8B, 0x85, 0x00, 0x00, 0xFE, 0xFF,                         // mov eax, [rbp - 0x20000]
    0x48, 0xBA, 0x78, 0x56, 0x34, 0x12, 0xFF, 0x7F, 0x00, 0x00, // mov rdx, 0x00007fff12345678
    0x8B, 0x0D, 0x20, 0x00, 0x00, 0x00,                         // mov ecx, [rip + 0x20]
    0x80, 0xF8, 0x42,                                           // cmp al, 0x42
    0xC3, 0x90,
  };

  // Same instruction skeleton at a different address with mutated masked constants (imm64, RIP disp32, Mono cmp imm8).
  std::array<uint8_t, 34> Guest2 = {
    0x48, 0x81, 0xEC, 0x00, 0x00, 0x02, 0x00,                   // sub rsp, 0x20000
    0x8B, 0x85, 0x00, 0x00, 0xFE, 0xFF,                         // mov eax, [rbp - 0x20000]
    0x48, 0xBA, 0x21, 0x43, 0x65, 0x87, 0xFE, 0x7F, 0x00, 0x00, // mov rdx, 0x00007ffe87654321
    0x8B, 0x0D, 0xE0, 0xFF, 0xFF, 0xFF,                         // mov ecx, [rip - 0x20]
    0x80, 0xF8, 0x81,                                           // cmp al, -127 (0x81)
    0xC3, 0x90,
  };

  // Compile Guest1 to populate the DiskCache.
  const uint64_t PC1 = reinterpret_cast<uint64_t>(Guest1.data());
  REQUIRE(Harness.Impl()->CompileBlock(Harness.Thread->CurrentFrame, PC1, 500) != 0);

  // Look up Guest2 (different address + mutated masked fields) and verify cache hit.
  const uint64_t PC2 = reinterpret_cast<uint64_t>(Guest2.data());
  Harness.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Harness.Thread, PC2, 500, true, false);
  std::optional<uint64_t> Key2;
  auto Hit = [&] {
    std::shared_lock Lock(Harness.Impl()->GetCodeInvalidationMutex());
    return Harness.Impl()->DiskCache.Lookup(Harness.Thread, std::nullopt, PC2, Key2);
  }();
  Harness.Thread->FrontendDecoder->DelayedDisownBuffer();
  REQUIRE(Hit.has_value());
  REQUIRE(Hit->HostCode.size() > 0);

  // Live-compile Guest2 and verify the re-patched cached host code matches live JIT code bit-for-bit.
  Harness.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Harness.Thread, PC2, 500, true, false);
  auto Live = Harness.Impl()->CompileCode(Harness.Thread, PC2, 500);
  REQUIRE(Live.CompiledCode.BlockBegin != nullptr);
  REQUIRE(Hit->HostCode.size() == Live.CompiledCode.Size);
  CHECK(std::memcmp(Hit->HostCode.data(), Live.CompiledCode.BlockBegin, Live.CompiledCode.Size) == 0);
}

TEST_CASE("Anonymous 64-bit non-cached code restores multiblock deduplication under DiskCache") {
  DiskCacheTestHarness Harness(/*AnonCaching=*/false, /*EnableMonoHacks=*/false);
  REQUIRE(Harness.Impl()->DiskCache.IsReadingDiskCache());
  REQUIRE(Harness.Impl()->DiskCache.IsWritingDiskCache());
  REQUIRE_FALSE(Harness.Impl()->DiskCache.IsAnonCachingEnabled());

  // Layout:
  //   [0..4]  jmp +5 (to offset 10)
  //   [5..9]  nops
  //   [10..13] add eax, 1; ret
  std::array<uint8_t, 16> Guest = {
    0xE9, 0x05, 0x00, 0x00, 0x00, // jmp +5 -> offset 10
    0x90, 0x90, 0x90, 0x90, 0x90,
    0x83, 0xC0, 0x01,             // add eax, 1
    0xC3,                         // ret
    0x90, 0x90,
  };

  const uint64_t EntryPC = reinterpret_cast<uint64_t>(Guest.data());
  const uint64_t TailPC = EntryPC + 10;

  // Compile TailPC first so it is registered in Thread->LookupCache.
  REQUIRE(Harness.Impl()->CompileBlock(Harness.Thread->CurrentFrame, TailPC, 64) != 0);

  // Now decode EntryPC as anonymous non-cached code: TailPC is already translated,
  // so multiblock decoding must deduplicate and emit only the 1 entry block!
  Harness.Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Harness.Thread, EntryPC, 64, false, /*IsFileBacked=*/false);
  Harness.Thread->FrontendDecoder->DecodeLoop(Guest.data());
  const auto* Info = Harness.Thread->FrontendDecoder->GetDecodedBlockInfo();
  REQUIRE(Info != nullptr);
  CHECK(Info->Blocks.size() == 1);
  CHECK(Info->Blocks[0].Entry == EntryPC);
  Harness.Thread->FrontendDecoder->DelayedDisownBuffer();
}
