// SPDX-License-Identifier: MIT
#include "Interface/Context/Context.h"
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/fextl/memory.h>

#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <cstdint>
#include <memory>
#include <random>
#include <span>
#include <sys/mman.h>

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
    } else if (OpcodeNoSF == 0x12000000U || OpcodeNoSF == 0x32000000U || OpcodeNoSF == 0x52000000U) {
      // Logical immediate: and (0x12000000), orr (0x32000000), eor (0x52000000)
      const uint8_t Rn = static_cast<uint8_t>((Insn >> 5) & 0x1FU);
      uint64_t Lhs = 0;
      if (Rn == 31U) {
        Lhs = 0;
      } else {
        REQUIRE(Rn == ExpectedRegIdx);
        REQUIRE(Defined);
        Lhs = RegValue;
      }
      const uint64_t Imm = DecodeLogicalImm(Insn, Is64Bit);
      if (OpcodeNoSF == 0x12000000U) {
        RegValue = Lhs & Imm;
      } else if (OpcodeNoSF == 0x32000000U) {
        RegValue = Lhs | Imm;
      } else {
        RegValue = Lhs ^ Imm;
      }
      if (!Is64Bit) {
        RegValue &= 0xFFFF'FFFFULL;
      }
      Defined = true;
    } else if ((Insn & 0x7F200000U) == 0x0A000000U || (Insn & 0x7F200000U) == 0x2A000000U || (Insn & 0x7F200000U) == 0x4A000000U) {
      // Logical shifted register: and (0x0A), orr (0x2A), eor (0x4A) with N=0
      const uint8_t Rn = static_cast<uint8_t>((Insn >> 5) & 0x1FU);
      const uint8_t Rm = static_cast<uint8_t>((Insn >> 16) & 0x1FU);
      const uint32_t ShiftType = (Insn >> 22) & 3U;
      const uint32_t ShiftAmt = (Insn >> 10) & 0x3FU;
      REQUIRE(Defined);
      REQUIRE(Rn == ExpectedRegIdx);
      REQUIRE(Rm == ExpectedRegIdx);
      REQUIRE((Is64Bit || ShiftAmt < 32U));
      uint64_t Shifted = Is64Bit ? RegValue : (RegValue & 0xFFFF'FFFFULL);
      if (ShiftAmt != 0) {
        if (ShiftType == 0U) { // LSL
          Shifted = Shifted << ShiftAmt;
        } else if (ShiftType == 1U) { // LSR
          Shifted = Shifted >> ShiftAmt;
        } else if (ShiftType == 2U) { // ASR
          if (Is64Bit) {
            Shifted = static_cast<uint64_t>(static_cast<int64_t>(Shifted) >> ShiftAmt);
          } else {
            Shifted = static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(Shifted)) >> ShiftAmt);
          }
        } else { // ROR
          if (Is64Bit) {
            Shifted = std::rotr(Shifted, static_cast<int>(ShiftAmt));
          } else {
            Shifted = std::rotr(static_cast<uint32_t>(Shifted), static_cast<int>(ShiftAmt));
          }
        }
      }
      if (!Is64Bit) {
        Shifted &= 0xFFFF'FFFFULL;
      }
      const uint32_t ShiftedOp = Insn & 0x7F200000U;
      if (ShiftedOp == 0x0A000000U) {
        RegValue = RegValue & Shifted;
      } else if (ShiftedOp == 0x2A000000U) {
        RegValue = RegValue | Shifted;
      } else {
        RegValue = RegValue ^ Shifted;
      }
      if (!Is64Bit) {
        RegValue &= 0xFFFF'FFFFULL;
      }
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

TEST_CASE("Arm64Emitter::LoadConstant Tier-2 shifted self-ORR/two-logical-imm and Tier-3 doubling shift") {
  EmitterScope Scope;
  const auto Reg = ARMEmitter::Reg::r7;

  struct Case {
    uint64_t Value;
    size_t ExpectedInsns;
  };

  constexpr Case Cases[] = {
    // Tier-2 shifted self-ORR / inverted ROR AND (previously 3 or 4 insns -> 2 insns)
    {0x0012'3400'0000'1234ULL, 2}, // movz #0x1234 + orr lsl #40
    {0x1234'0000'0123'4000ULL, 2}, // movz #0x1234, lsl #48 + orr lsr #36
    {0x0000'000A'BCD0'ABCDULL, 2}, // movz #0xABCD + orr lsl #20 (3 non-zero chunks via LSL)
    {0xFFED'CBFF'FFFF'EDCBULL, 2}, // movn #0x1234 + and ror #24 (inverted shifted self-copy)
    {0x0000'5678'0005'6780ULL, 2}, // movz #0x5678, lsl #32 + orr lsr #28

    // Tier-2 two-logical-immediate: two circular bit-runs (4 bit transitions -> orr + orr)
    {0x000F'FF00'00FF'F000ULL, 2}, // 4 non-zero chunks, non-wrapped 2 runs
    {0xF000'0FFF'F000'000FULL, 2}, // 4 non-zero chunks, wrapped run + inner run
    {0x7FFF'FFFF'0000'0001ULL, 2},
    {0x8000'0000'7FFF'0000ULL, 2},
    {0xFFF0'0000'000F'F00FULL, 2},

    // Tier-2 two-logical-immediate: periodic AND / ORR / EOR
    {0x0000'00FF'00FF'00FFULL, 2}, // 0x00FF00FF... & mask
    {0x00FF'00FF'0000'00FFULL, 2}, // 0x00FF00FF... & wrapped mask
    {0x0000'8080'8080'8080ULL, 2}, // 0x80808080... & mask
    {0x0000'7FFF'7FFF'7FFFULL, 2}, // 0x7FFF7FFF... & mask
    {0x5555'5555'0000'5555ULL, 2}, // 0x55555555... & wrapped mask
    {0x00FF'0000'FF00'00FFULL, 2}, // PDEP/PEXT mask: 0x00FF00FF... ^ 0x000000FFFFFF0000
    {0x5A5A'5A5A'5A5A'5A5AULL, 2}, // 0x5555... ^ 0x0F0F...
    {0x0101'FEFE'FEFE'0101ULL, 2}, // 0x0101... ^ 0x0000FFFFFFFF0000
    {0x01FF'FFFF'0101'0101ULL, 2}, // 0x0101... | 0x00FFFFFF00000000

    // Tier-3 doubling shift ORR/AND (previously 4 insns -> 3 insns)
    {0x0924'9249'2492'4924ULL, 3}, // PDEP/PEXT 3-bit mask: movz #0x4924 + orr lsl #15 + orr lsl #30
    {0x1249'2492'4924'9249ULL, 3}, // PDEP/PEXT 3-bit mask: movz #0x9249 + orr lsl #15 + orr lsl #30
    {0x30C3'0C30'C30C'30C3ULL, 3}, // PDEP/PEXT 6-bit mask: movz #0x30c3 + orr lsl #18 + orr lsl #36
    {0x1234'1234'1234'1234ULL, 3}, // 4x repeated 16-bit splat: movz + orr lsl #16 + orr lsl #32
    {0xEDCB'EDCB'EDCB'EDCBULL, 3}, // inverted 4x splat
    {0xF6DB'6DB6'DB6D'B6DBULL, 3}, // ~0x0924924924924924: movn + 2*and ror
  };

  for (const auto& C : Cases) {
    CAPTURE(C.Value);
    const auto Insns = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, C.Value);
    CHECK(Insns.size() <= C.ExpectedInsns);
    CHECK(EvalLoadConstantInsns(Insns, Reg.Idx()) == C.Value);

    const auto Padded = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, C.Value, FEXCore::CPU::Arm64Emitter::PadType::DOPAD, 8);
    REQUIRE(Padded.size() == 4);
    CHECK(EvalLoadConstantInsns(Padded, Reg.Idx()) == C.Value);
  }
}

TEST_CASE("Arm64Emitter::LoadConstant matches VIXL IsImmLogical on all valid 64-bit logical immediates and pointers") {
  EmitterScope Scope;
  const auto Reg = ARMEmitter::Reg::r8;

  // Exhaustively enumerate all 5,334 valid 64-bit ARM64 logical immediates and test them
  // plus single-bit perturbations, 48-bit Windows user-space pointers, and periodic combinations.
  size_t ValidCount = 0;
  for (uint32_t E = 2; E <= 64; E <<= 1) {
    for (uint32_t Ones = 1; Ones < E; ++Ones) {
      const uint64_t BaseElem = (Ones == 64U) ? ~0ULL : ((1ULL << Ones) - 1ULL);
      for (uint32_t Rot = 0; Rot < E; ++Rot) {
        uint64_t Rotated = (Rot == 0) ? BaseElem : ((BaseElem >> Rot) | (BaseElem << (E - Rot)));
        if (E < 64U) {
          Rotated &= (1ULL << E) - 1ULL;
        }
        uint64_t Val = 0;
        for (uint32_t Shift = 0; Shift < 64; Shift += E) {
          Val |= Rotated << Shift;
        }
        REQUIRE(ARMEmitter::Emitter::IsImmLogical(Val, 64));
        ++ValidCount;

        // Every valid 64-bit logical immediate must materialize in 1 instruction.
        const auto Insns1 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, Val);
        REQUIRE(Insns1.size() == 1);
        REQUIRE(EvalLoadConstantInsns(Insns1, Reg.Idx()) == Val);

        // Single-bit flip on a valid logical immediate must materialize in <= 2 instructions (e.g. orr + eor).
        const uint64_t Flipped = Val ^ (1ULL << ((E + Ones + Rot) & 63U));
        if (Flipped != 0 && Flipped != ~0ULL) {
          const auto Insns2 = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, Flipped);
          REQUIRE(Insns2.size() <= 2);
          REQUIRE(EvalLoadConstantInsns(Insns2, Reg.Idx()) == Flipped);
        }
      }
    }
  }
  REQUIRE(ValidCount == 5334);

  // Fuzz 48-bit Windows user-space pointers (0x00000001_4xxxxxxx / 0x00007FFx_xxxxxxxx) and structured masks.
  std::mt19937_64 Rng(0xA5A5F0F012345678ULL);
  for (size_t i = 0; i < 10000; ++i) {
    uint64_t Val = 0;
    if ((i & 3U) == 0) {
      Val = 0x0000'0001'4000'0000ULL | (Rng() & 0x0000'0000'3FFF'FFFFULL);
    } else if ((i & 3U) == 1) {
      Val = 0x0000'7FF0'0000'0000ULL | (Rng() & 0x0000'000F'FFFF'FFFFULL);
    } else if ((i & 3U) == 2) {
      const uint8_t b = static_cast<uint8_t>(Rng());
      Val = (static_cast<uint64_t>(b) * 0x0101'0101'0101'0101ULL) ^ (Rng() & 0xFFFF'0000'0000'FFFFULL);
    } else {
      Val = Rng();
    }
    const auto Insns = Scope.Emitter->EmitLoadConstant(ARMEmitter::Size::i64Bit, Reg, Val);
    REQUIRE(Insns.size() >= 1);
    REQUIRE(Insns.size() <= 4);
    REQUIRE(EvalLoadConstantInsns(Insns, Reg.Idx()) == Val);
  }
}
