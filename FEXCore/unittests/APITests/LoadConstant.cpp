// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/set.h>

#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <sys/mman.h>
#include <utility>

namespace {
class EmptyLayer final : public FEXCore::Config::Layer {
public:
  EmptyLayer()
    : FEXCore::Config::Layer(FEXCore::Config::LayerType::LAYER_MAIN) { }

  void Load() override { }
};

class TestLoadConstantEmitter final : public FEXCore::CPU::Arm64Emitter {
public:
  explicit TestLoadConstantEmitter(FEXCore::Context::ContextImpl* ctx)
    : Arm64Emitter(ctx) {
    Buf = reinterpret_cast<uint8_t*>(mmap(nullptr, BufSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    REQUIRE(Buf != MAP_FAILED);
    SetBuffer(Buf, BufSize);
  }

  ~TestLoadConstantEmitter() {
    if (Buf && Buf != MAP_FAILED) {
      munmap(Buf, BufSize);
    }
  }

  std::span<const uint32_t> EmitLoadConstant(ARMEmitter::Size s, ARMEmitter::Register Reg, uint64_t Constant,
                                             PadType Pad = PadType::NOPAD, int MaxBytes = 0) {
    SetCursorOffset(0);
    LoadConstant(s, Reg, Constant, Pad, MaxBytes);
    const size_t Bytes = GetCursorOffset();
    REQUIRE((Bytes & 3U) == 0);
    return {reinterpret_cast<const uint32_t*>(Buf), Bytes / sizeof(uint32_t)};
  }

private:
  static constexpr size_t BufSize = 64 * 1024;
  uint8_t* Buf {};
};

struct EmitterScope {
  fextl::unique_ptr<FEXCore::Context::Context> CTX;
  std::unique_ptr<TestLoadConstantEmitter> Emitter;

  EmitterScope() {
    FEXCore::Config::Shutdown();
    FEXCore::Config::Initialize();
    FEXCore::Config::AddLayer(fextl::make_unique<EmptyLayer>());
    FEXCore::Config::Load();

    FEXCore::HostFeatures Features {};
    CTX = FEXCore::Context::Context::CreateNewContext(Features);
    REQUIRE(CTX != nullptr);
    Emitter = std::make_unique<TestLoadConstantEmitter>(static_cast<FEXCore::Context::ContextImpl*>(CTX.get()));
  }

  ~EmitterScope() {
    Emitter.reset();
    CTX.reset();
    FEXCore::Config::Shutdown();
  }
};

uint64_t DecodeLogicalImm(uint32_t Insn, bool Is64Bit) {
  const uint32_t N = (Insn >> 22) & 1U;
  const uint32_t ImmR = (Insn >> 16) & 0x3FU;
  const uint32_t ImmS = (Insn >> 10) & 0x3FU;
  const uint32_t Combined = (N << 6) | (~ImmS & 0x3FU);

  int Len = 6;
  while (Len > 0 && ((Combined >> Len) & 1U) == 0) {
    --Len;
  }
  REQUIRE(Len >= 1);
  if (!Is64Bit) {
    REQUIRE(N == 0);
    REQUIRE(Len <= 5);
  }

  const uint32_t ESize = 1U << Len;
  const uint32_t Levels = ESize - 1U;
  const uint32_t S = ImmS & Levels;
  const uint32_t R = ImmR & Levels;
  const uint64_t WElement = (S + 1U == 64U) ? ~0ULL : ((1ULL << (S + 1U)) - 1ULL);
  uint64_t Rotated = R == 0 ? WElement : ((WElement >> R) | (WElement << (ESize - R)));
  if (ESize < 64U) {
    Rotated &= (1ULL << ESize) - 1ULL;
  }

  const uint32_t Width = Is64Bit ? 64U : 32U;
  uint64_t Result = 0;
  for (uint32_t Shift = 0; Shift < Width; Shift += ESize) {
    Result |= Rotated << Shift;
  }
  return Result;
}

uint64_t EvalLoadConstantInsns(std::span<const uint32_t> Insns, uint8_t ExpectedRegIdx) {
  bool Defined = false;
  uint64_t RegValue = 0xDEADBEEFCAFEBABEULL;

  for (uint32_t Insn : Insns) {
    if (Insn == 0xD503201FU) { // nop
      continue;
    }

    const uint8_t Rd = static_cast<uint8_t>(Insn & 0x1FU);
    REQUIRE(Rd == ExpectedRegIdx);

    const bool Is64Bit = (Insn >> 31) != 0;
    const uint32_t OpcodeNoSF = Insn & 0x7F800000U;

    if (OpcodeNoSF == 0x52800000U) { // movz
      const uint32_t HW = (Insn >> 21) & 3U;
      REQUIRE((Is64Bit || HW < 2U));
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      RegValue = Imm16 << (HW * 16U);
      Defined = true;
    } else if (OpcodeNoSF == 0x12800000U) { // movn
      const uint32_t HW = (Insn >> 21) & 3U;
      REQUIRE((Is64Bit || HW < 2U));
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      RegValue = ~(Imm16 << (HW * 16U));
      if (!Is64Bit) {
        RegValue &= 0xFFFF'FFFFULL;
      }
      Defined = true;
    } else if (OpcodeNoSF == 0x72800000U) { // movk
      REQUIRE(Defined);
      const uint32_t HW = (Insn >> 21) & 3U;
      REQUIRE((Is64Bit || HW < 2U));
      const uint64_t Imm16 = (Insn >> 5) & 0xFFFFU;
      RegValue = (RegValue & ~(0xFFFFULL << (HW * 16U))) | (Imm16 << (HW * 16U));
      if (!Is64Bit) {
        RegValue &= 0xFFFF'FFFFULL;
      }
    } else if ((Insn & 0x7F8003E0U) == 0x320003E0U) { // orr rd, zr, #imm
      RegValue = DecodeLogicalImm(Insn, Is64Bit);
      Defined = true;
    } else {
      FAIL("Unexpected ARM64 instruction emitted by LoadConstant");
    }
  }

  REQUIRE(Defined);
  return RegValue;
}
} // namespace

TEST_CASE("Arm64Emitter::LoadConstant emits optimal instruction counts across all tiers") {
  EmitterScope Scope;
  const auto Reg = ARMEmitter::Reg::r4;

  struct Case {
    ARMEmitter::Size Size;
    uint64_t Value;
    size_t ExpectedInsns;
  };

  constexpr Case Cases[] = {
    // 1-instruction: movz / movn (including shifted) / orr
    {ARMEmitter::Size::i64Bit, 0x0000000000000000ULL, 1},
    {ARMEmitter::Size::i64Bit, 0xFFFFFFFFFFFFFFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0x000000007F7FFFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0x00000000FF7FFFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0x000000001234FFFFULL, 1},
    {ARMEmitter::Size::i32Bit, 0x1234FFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0xFFFFFFFF1234FFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0xFFFF1234FFFFFFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0x7FEFFFFFFFFFFFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0xFFEFFFFFFFFFFFFFULL, 1},
    {ARMEmitter::Size::i64Bit, 0x0101010101010101ULL, 1},

    // 2-instruction: movz+movk / general movn+movk / orr+movk
    {ARMEmitter::Size::i64Bit, 0xFFFF1234FFFF5678ULL, 2},
    {ARMEmitter::Size::i64Bit, 0x1234FFFF5678FFFFULL, 2},
    {ARMEmitter::Size::i64Bit, 0x0000FFFFFFFF1234ULL, 2},
    {ARMEmitter::Size::i64Bit, 0x7FFFFFFFFFFF1234ULL, 2},
    {ARMEmitter::Size::i64Bit, 0x0101010101010100ULL, 2},
    {ARMEmitter::Size::i64Bit, 0x8080808080801234ULL, 2},
    {ARMEmitter::Size::i64Bit, 0x123400007FFFFFFFULL, 2},

    // 3-instruction: movn+2*movk / orr+2*movk
    {ARMEmitter::Size::i64Bit, 0xFFFF123456789ABCULL, 3},
    {ARMEmitter::Size::i64Bit, 0x1234FFFF56789ABCULL, 3},
    {ARMEmitter::Size::i64Bit, 0x7FFFFFFF12345678ULL, 3},
    {ARMEmitter::Size::i64Bit, 0xFF00123400FF5678ULL, 3},
    {ARMEmitter::Size::i64Bit, 0x0101010112345678ULL, 3},
    {ARMEmitter::Size::i64Bit, 0x5555123455559ABCULL, 3},

    // 4-instruction fallback
    {ARMEmitter::Size::i64Bit, 0x123456789ABCDEF1ULL, 4},
  };

  for (const auto& C : Cases) {
    const auto Insns = Scope.Emitter->EmitLoadConstant(C.Size, Reg, C.Value);
    CHECK(Insns.size() == C.ExpectedInsns);
    const uint64_t Expected = C.Size == ARMEmitter::Size::i64Bit ? C.Value : (C.Value & 0xFFFF'FFFFULL);
    CHECK(EvalLoadConstantInsns(Insns, Reg.Idx()) == Expected);
  }
}

TEST_CASE("Arm64Emitter::LoadConstant NOPPad matches exact Segment count for all MaxBytes") {
  EmitterScope Scope;
  const auto Reg = ARMEmitter::Reg::r5;

  // 32-bit DOPAD must always emit exactly 2 instructions (8 bytes), including movn and orr paths.
  for (uint64_t V : {0ULL, 0xFFFF1234ULL, 0x1234FFFFULL, 0x00FF00FFULL, 0xFFFFFFFFULL, 0x12345678ULL}) {
    const auto Insns = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i32Bit, Reg, V, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 0);
    REQUIRE(Insns.size() == 2);
    CHECK(EvalLoadConstantInsns(Insns, Reg.Idx()) == (V & 0xFFFF'FFFFULL));
  }

  // 64-bit DOPAD with MaxBytes = 2, 4, 6, 8 must emit exactly MaxBytes/2 instructions without over-padding.
  {
    const auto Insns2 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, 0x1234ULL, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 2);
    REQUIRE(Insns2.size() == 1);
    CHECK(EvalLoadConstantInsns(Insns2, Reg.Idx()) == 0x1234ULL);
  }
  for (uint64_t V : {0x0ULL, 0x0000FFFFULL, 0xFFFF0000ULL, 0xFFFFFFFFULL, 0x00FF00FFULL, 0x12345678ULL}) {
    const auto Insns4 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, V, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 4);
    REQUIRE(Insns4.size() == 2);
    CHECK(EvalLoadConstantInsns(Insns4, Reg.Idx()) == V);
  }
  for (uint64_t V : {0x0000FFFF'FFFF'FFFFULL, 0x00007FFF'FFFF'1234ULL, 0x00001234'5678'9ABCULL}) {
    const auto Insns6 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, V, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 6);
    REQUIRE(Insns6.size() == 3);
    CHECK(EvalLoadConstantInsns(Insns6, Reg.Idx()) == V);
  }
  for (uint64_t V : {0ULL, 0xFFFFFFFF'FFFF1234ULL, 0x7FEFFFFF'FFFFFFFFULL, 0x01010101'01010100ULL, 0xFFFF1234'56789ABCULL, 0x12345678'9ABCDEF1ULL}) {
    const auto Insns8 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, V, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 8);
    REQUIRE(Insns8.size() == 4);
    CHECK(EvalLoadConstantInsns(Insns8, Reg.Idx()) == V);
  }
}

TEST_CASE("Arm64Emitter::LoadConstant fuzz equivalence across structured and random constants") {
  EmitterScope Scope;
  const auto Reg = ARMEmitter::Reg::r6;
  std::mt19937_64 Rng(0x5EED1234CAFEBABEULL);

  for (size_t Iter = 0; Iter < 4000; ++Iter) {
    uint64_t Val = Rng();
    // Bias half the iterations toward structured chunks (0x0000, 0xFFFF, repeated bytes/halves).
    if ((Iter & 1U) == 0) {
      static constexpr uint16_t Pool[8] = {0x0000, 0xFFFF, 0x0101, 0x8080, 0x7FFF, 0x00FF, 0xFF00, 0x5555};
      Val = 0;
      for (int c = 0; c < 4; ++c) {
        const uint16_t Part = ((Rng() & 3U) == 0) ? static_cast<uint16_t>(Rng()) : Pool[Rng() & 7U];
        Val |= static_cast<uint64_t>(Part) << (c * 16);
      }
    }

    const auto Insns64 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, Val);
    REQUIRE(Insns64.size() >= 1);
    REQUIRE(Insns64.size() <= 4);
    REQUIRE(EvalLoadConstantInsns(Insns64, Reg.Idx()) == Val);

    const uint32_t Val32 = static_cast<uint32_t>(Val);
    const auto Insns32 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i32Bit, Reg, Val32);
    REQUIRE(Insns32.size() >= 1);
    REQUIRE(Insns32.size() <= 2);
    REQUIRE(EvalLoadConstantInsns(Insns32, Reg.Idx()) == Val32);
  }
}

TEST_CASE("Arm64Emitter::LoadConstant finds every orr + movk") {
  EmitterScope Scope;
  const auto Reg = ARMEmitter::Reg::r7;

  // All 64-bit logical immediates.
  fextl::set<uint64_t> LogicalImms;
  for (uint32_t ESize = 2; ESize <= 64; ESize *= 2) {
    for (uint32_t Ones = 1; Ones < ESize; ++Ones) {
      uint64_t Value = 0;
      for (uint32_t Bit = 0; Bit < 64; ++Bit) {
        Value |= static_cast<uint64_t>(Bit % ESize < Ones) << Bit;
      }
      for (uint32_t Rotate = 0; Rotate < ESize; ++Rotate) {
        LogicalImms.insert(std::rotr(Value, Rotate));
      }
    }
  }
  REQUIRE(LogicalImms.size() == 5334);

  // Tries everything. The first one found counts, in the order of LoadConstant.
  auto Find = [&](uint64_t Value) -> std::pair<uint64_t, int> {
    for (int i = 0; i < 4; ++i) {
      const uint64_t Opposite = (Value >> ((i ^ 2) * 16)) & 0xFFFF;
      for (uint64_t Part : {uint64_t {0}, uint64_t {0xFFFF}, Opposite}) {
        const uint64_t Candidate = (Value & ~(0xFFFFULL << (i * 16))) | (Part << (i * 16));
        if (LogicalImms.contains(Candidate)) {
          return {Candidate, i};
        }
      }
    }
    return {0, -1};
  };

  size_t Found = 0;
  size_t Wrong = 0;
  auto Test = [&](uint64_t Value) {
    int NonZero = 0;
    int NonOnes = 0;
    for (int i = 0; i < 4; ++i) {
      NonZero += static_cast<uint16_t>(Value >> (i * 16)) != 0;
      NonOnes += static_cast<uint16_t>(Value >> (i * 16)) != 0xFFFF;
    }
    if (NonZero < 3 || NonOnes < 3 || LogicalImms.contains(Value)) {
      // Found without a search.
      return;
    }

    const auto Insns = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, Value);
    const auto [Base, Chunk] = Find(Value);
    if (Chunk < 0) {
      Wrong += Insns.size() <= 2;
      return;
    }
    ++Found;
    const uint32_t Movk = 0xF2800000U | (Chunk << 21) | (static_cast<uint32_t>((Value >> (Chunk * 16)) & 0xFFFF) << 5) | Reg.Idx();
    Wrong += Insns.size() != 2 || (Insns[0] & 0xFF8003FFU) != (0xB20003E0U | Reg.Idx()) || DecodeLogicalImm(Insns[0], true) != Base ||
             Insns[1] != Movk;
  };

  std::mt19937_64 Rng(0xC0FFEE);
  for (uint64_t Imm : LogicalImms) {
    for (int i = 0; i < 4; ++i) {
      const uint64_t Cleared = Imm & ~(0xFFFFULL << (i * 16));
      for (uint64_t Part : {uint64_t {0}, uint64_t {0xFFFF}, uint64_t {0x1234}, Rng() & 0xFFFF}) {
        Test(Cleared | (Part << (i * 16)));
      }
    }
  }
  CHECK(Found > 10000);

  // Values like guest addresses, and random ones.
  for (int i = 0; i < 20000; ++i) {
    Test(0x5555'0000'0000ULL | (Rng() & 0xFFFF'FFFF));
    Test(0x7F00'0000'0000ULL | (Rng() & 0xFF'FFFF'FFFF));
    Test(Rng());
  }
  CHECK(Wrong == 0);
}
