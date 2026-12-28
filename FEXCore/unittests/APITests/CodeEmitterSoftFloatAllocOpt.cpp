// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <CodeEmitter/Buffer.h>
#include <CodeEmitter/Emitter.h>
#include "Common/SoftFloat.h"
#include "Common/X87Math.h"
#include "Utils/Allocator/FlexBitSet.h"
#include "Utils/Allocator/IntrusiveArenaAllocator.h"
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

namespace {

template<typename T, bool WantUnset>
typename FEXCore::FlexBitSet<T>::BitsetScanResults
ReferenceForwardScan(const FEXCore::FlexBitSet<T>& Bits, size_t BeginningElement, size_t ElementCount, size_t ElementsInSet) {
  if (ElementCount == 0 || ElementCount > ElementsInSet) {
    return {~0ULL, false};
  }
  bool FoundHole {};
  const size_t FinalElement = ElementsInSet - ElementCount;
  for (size_t CurrentElement = BeginningElement; CurrentElement <= FinalElement;) {
    size_t Remaining = ElementCount;
    while (Remaining) {
      if (Bits.Get(CurrentElement + Remaining - 1) == WantUnset) {
        break;
      }
      --Remaining;
    }
    if (Remaining) {
      if (Remaining != ElementCount) {
        FoundHole = true;
      }
      if (FinalElement - CurrentElement < Remaining) {
        break;
      }
      CurrentElement += Remaining;
    } else {
      return {CurrentElement, FoundHole};
    }
  }
  return {~0ULL, FoundHole};
}

template<typename T, bool WantUnset>
typename FEXCore::FlexBitSet<T>::BitsetScanResults
ReferenceBackwardScan(const FEXCore::FlexBitSet<T>& Bits, size_t BeginningElement, size_t ElementCount, size_t MinimumElement) {
  if (ElementCount == 0 || BeginningElement < MinimumElement || (BeginningElement - MinimumElement) < (ElementCount - 1)) {
    return {~0ULL, false};
  }
  bool FoundHole {};
  const size_t FinalElement = MinimumElement + ElementCount - 1;
  for (size_t CurrentPage = BeginningElement; CurrentPage >= FinalElement;) {
    size_t Remaining = ElementCount;
    while (Remaining) {
      if (Bits.Get(CurrentPage - Remaining + 1) == WantUnset) {
        break;
      }
      --Remaining;
    }
    if (Remaining) {
      if (Remaining != ElementCount) {
        FoundHole = true;
      }
      if (CurrentPage - FinalElement < Remaining) {
        break;
      }
      CurrentPage -= Remaining;
    } else {
      return {CurrentPage - ElementCount + 1, FoundHole};
    }
  }
  return {~0ULL, FoundHole};
}

template<typename T>
void CheckFlexBitSetParityForType() {
  constexpr size_t MaxBits = 320;
  constexpr size_t NumWords = (MaxBits + sizeof(T) * 8 - 1) / (sizeof(T) * 8);
  alignas(uint64_t) T Storage[NumWords] {};
  auto* Bits = reinterpret_cast<FEXCore::FlexBitSet<T>*>(Storage);

  std::mt19937_64 Rng(0x142A5A5AULL ^ sizeof(T));

  auto VerifyAllQueries = [&](size_t ElementsInSet) {
    const std::array<size_t, 12> Counts = {0, 1, 2, 3, 4, 7, 8, 9, 16, 33, 64, 65};
    const std::array<size_t, 7> Starts = {0, 1, 7, 8, 63, 64, ElementsInSet > 1 ? ElementsInSet - 1 : 0};
    for (size_t Count : Counts) {
      for (size_t Start : Starts) {
        if (Start <= ElementsInSet) {
          const auto GotF1 = Bits->template ForwardScanForRange<true>(Start, Count, ElementsInSet);
          const auto RefF1 = ReferenceForwardScan<T, true>(*Bits, Start, Count, ElementsInSet);
          REQUIRE(GotF1.FoundElement == RefF1.FoundElement);
          REQUIRE(GotF1.FoundHole == RefF1.FoundHole);

          const auto GotF0 = Bits->template ForwardScanForRange<false>(Start, Count, ElementsInSet);
          const auto RefF0 = ReferenceForwardScan<T, false>(*Bits, Start, Count, ElementsInSet);
          REQUIRE(GotF0.FoundElement == RefF0.FoundElement);
          REQUIRE(GotF0.FoundHole == RefF0.FoundHole);
        }

        const size_t Begin = ElementsInSet > 0 ? std::min(Start, ElementsInSet - 1) : 0;
        const size_t MinElem = Begin > 13 ? (Begin % 11) : 0;
        if (ElementsInSet > 0) {
          const auto GotB1 = Bits->template BackwardScanForRange<true>(Begin, Count, MinElem);
          const auto RefB1 = ReferenceBackwardScan<T, true>(*Bits, Begin, Count, MinElem);
          REQUIRE(GotB1.FoundElement == RefB1.FoundElement);
          REQUIRE(GotB1.FoundHole == RefB1.FoundHole);

          const auto GotB0 = Bits->template BackwardScanForRange<false>(Begin, Count, MinElem);
          const auto RefB0 = ReferenceBackwardScan<T, false>(*Bits, Begin, Count, MinElem);
          REQUIRE(GotB0.FoundElement == RefB0.FoundElement);
          REQUIRE(GotB0.FoundHole == RefB0.FoundHole);
        }
      }
    }
  };

  // Pattern 1: all zeros and all ones across non-multiple-of-word sizes.
  for (size_t Size : {size_t {1}, size_t {7}, size_t {64}, size_t {65}, size_t {130}, size_t {259}, MaxBits}) {
    std::memset(Storage, 0x00, sizeof(Storage));
    VerifyAllQueries(Size);
    std::memset(Storage, 0xFF, sizeof(Storage));
    VerifyAllQueries(Size);
  }

  // Pattern 2: long blocked runs followed by small holes (exercises all-blocked-word skip).
  std::memset(Storage, 0xFF, sizeof(Storage));
  Bits->Clear(0);
  Bits->Clear(1);
  Bits->Clear(2);
  Bits->Clear(3);
  Bits->Clear(131);
  Bits->Clear(132);
  Bits->Clear(250);
  Bits->Clear(251);
  Bits->Clear(252);
  Bits->Clear(253);
  Bits->Clear(254);
  VerifyAllQueries(260);
  VerifyAllQueries(255);

  // Pattern 3: dense and sparse random bitmaps.
  for (int Trial = 0; Trial < 24; ++Trial) {
    for (size_t w = 0; w < NumWords; ++w) {
      uint64_t Val = Rng();
      if (Trial % 3 == 0) {
        Val |= Rng(); // ~75% blocked
      } else if (Trial % 3 == 1) {
        Val &= Rng(); // ~25% blocked
      }
      if (Trial % 4 == 0 && (w == 1 || w == 2)) {
        Val = ~0ULL; // force contiguous all-blocked words
      }
      Storage[w] = static_cast<T>(Val);
    }
    VerifyAllQueries(259);
    VerifyAllQueries(MaxBits);
  }

  // TestAndSet / TestAndClear single-word round-trip across word boundaries.
  std::memset(Storage, 0, sizeof(Storage));
  for (size_t Idx : {size_t {0}, size_t {1}, size_t {7}, size_t {8}, size_t {63}, size_t {64}, size_t {127}, size_t {255}}) {
    CHECK_FALSE(Bits->TestAndSet(Idx));
    CHECK(Bits->Get(Idx));
    CHECK(Bits->TestAndSet(Idx));
    CHECK(Bits->TestAndClear(Idx));
    CHECK_FALSE(Bits->Get(Idx));
    CHECK_FALSE(Bits->TestAndClear(Idx));
  }
}

struct MoveOnlyObj {
  std::unique_ptr<int> Value;
  explicit MoveOnlyObj(std::unique_ptr<int> V)
    : Value(std::move(V)) {}
};

bool ExactEqual(const X80SoftFloat& a, const X80SoftFloat& b) {
  return a.Significand == b.Significand && a.Top.Raw == b.Top.Raw;
}

} // namespace

TEST_CASE("CodeEmitter - Buffer dcn, Align, EmitString, and CTR sentinel") {
  alignas(16) uint8_t Raw[128] {};
  ARMEmitter::Buffer Buf(Raw, sizeof(Raw));

  Buf.dc32(0x11223344U);
  Buf.dc32(0x55667788U);
  Buf.dc64(0x0102030405060708ULL);
  Buf.dc8(0xAAU);
  Buf.Align(8);
  Buf.dc16(0xBEEFU);
  Buf.Align(4);
  Buf.EmitString("FEX!");

  CHECK(Buf.GetCursorOffset() == 32);

  uint32_t W0 {}, W1 {};
  uint64_t Q2 {};
  uint16_t H3 {};
  std::memcpy(&W0, Raw + 0, 4);
  std::memcpy(&W1, Raw + 4, 4);
  std::memcpy(&Q2, Raw + 8, 8);
  std::memcpy(&H3, Raw + 24, 2);

  CHECK(W0 == 0x11223344U);
  CHECK(W1 == 0x55667788U);
  CHECK(Q2 == 0x0102030405060708ULL);
  CHECK(Raw[16] == 0xAAU);
  for (size_t i = 17; i < 24; ++i) {
    CHECK(Raw[i] == 0);
  }
  CHECK(H3 == 0xBEEFU);
  CHECK(Raw[26] == 0);
  CHECK(Raw[27] == 0);
  CHECK(std::memcmp(Raw + 28, "FEX!", 4) == 0);

  // Bit 63 sentinel used by cached CTR_EL0 must not affect ComputeICacheMaintenancePlan.
  const uint64_t CTR = (4ULL) | (4ULL << 16) | (1ULL << 28);
  const auto PlanRaw = ARMEmitter::Detail::ComputeICacheMaintenancePlan(CTR, 0x100020, 32);
  const auto PlanTagged = ARMEmitter::Detail::ComputeICacheMaintenancePlan(CTR | (1ULL << 63), 0x100020, 32);
  CHECK(PlanRaw.DStart == PlanTagged.DStart);
  CHECK(PlanRaw.IStart == PlanTagged.IStart);
  CHECK(PlanRaw.End == PlanTagged.End);
  CHECK(PlanRaw.DLineSize == PlanTagged.DLineSize);
  CHECK(PlanRaw.ILineSize == PlanTagged.ILineSize);
  CHECK(PlanRaw.NeedsDClean == PlanTagged.NeedsDClean);
  CHECK(PlanRaw.NeedsIInval == PlanTagged.NeedsIInval);
}

TEST_CASE("CodeEmitter - ForwardLabel inline storage, overflow, copy/move, and Bind range checks") {
  STATIC_CHECK(ARMEmitter::ForwardLabel::InlineCapacity == 3);
  STATIC_CHECK(sizeof(ARMEmitter::BiDirectionalLabel) <= 64);

  // IsImmAddSub exact boundary checks.
  STATIC_CHECK(ARMEmitter::IsImmAddSub(0));
  STATIC_CHECK(ARMEmitter::IsImmAddSub(1));
  STATIC_CHECK(ARMEmitter::IsImmAddSub(0xFFFULL));
  STATIC_CHECK(ARMEmitter::IsImmAddSub(0x1000ULL));
  STATIC_CHECK_FALSE(ARMEmitter::IsImmAddSub(0x1001ULL));
  STATIC_CHECK(ARMEmitter::IsImmAddSub(0xFFF000ULL));
  STATIC_CHECK_FALSE(ARMEmitter::IsImmAddSub(0xFFF001ULL));
  STATIC_CHECK_FALSE(ARMEmitter::IsImmAddSub(0x1000000ULL));
  STATIC_CHECK_FALSE(ARMEmitter::IsImmAddSub(UINT64_MAX));

  alignas(16) uint8_t Code[4096] {};
  ARMEmitter::Emitter Emit(Code, sizeof(Code));

  // Inline capacities 0, 1, 2, 3 must never allocate into ForwardLabel::Insts.
  for (uint32_t NumRefs = 0; NumRefs <= 8; ++NumRefs) {
    Emit.SetCursorOffset(0);
    ARMEmitter::ForwardLabel Target;
    std::vector<size_t> BranchOffsets;
    for (uint32_t i = 0; i < NumRefs; ++i) {
      BranchOffsets.push_back(Emit.GetCursorOffset());
      if (i % 3 == 0) {
        CHECK(Emit.b(&Target) == ARMEmitter::BranchEncodeSucceeded::Success);
      } else if (i % 3 == 1) {
        CHECK(Emit.b(ARMEmitter::Condition::CC_EQ, &Target) == ARMEmitter::BranchEncodeSucceeded::Success);
      } else {
        CHECK(Emit.tbz(ARMEmitter::XReg::x0, 3, &Target) == ARMEmitter::BranchEncodeSucceeded::Success);
      }
      Emit.nop();
    }

    if (NumRefs <= ARMEmitter::ForwardLabel::InlineCapacity) {
      CHECK(Target.InlineCount == NumRefs);
      CHECK(Target.Insts.empty());
    } else {
      CHECK(Target.InlineCount == ARMEmitter::ForwardLabel::InlineCapacity);
      CHECK(Target.Insts.size() == NumRefs - ARMEmitter::ForwardLabel::InlineCapacity);
    }

    const size_t TargetOffset = Emit.GetCursorOffset();
    CHECK(Emit.Bind(&Target));

    for (uint32_t i = 0; i < NumRefs; ++i) {
      uint32_t Inst {};
      std::memcpy(&Inst, Code + BranchOffsets[i], 4);
      const int64_t ExpectedWords = static_cast<int64_t>(TargetOffset - BranchOffsets[i]) / 4;
      if (i % 3 == 0) {
        CHECK((Inst & 0x3FF'FFFFU) == static_cast<uint32_t>(ExpectedWords));
      } else if (i % 3 == 1) {
        CHECK(((Inst >> 5) & 0x7'FFFFU) == static_cast<uint32_t>(ExpectedWords));
      } else {
        CHECK(((Inst >> 5) & 0x3FFFU) == static_cast<uint32_t>(ExpectedWords));
      }
    }
  }

  // Copy and move semantics for inline + overflowed ForwardLabel, plus BiDirectionalLabel::Reset.
  {
    Emit.SetCursorOffset(0);
    ARMEmitter::BiDirectionalLabel Bi;
    for (int i = 0; i < 5; ++i) {
      CHECK(Emit.b(&Bi.Forward) == ARMEmitter::BranchEncodeSucceeded::Success);
    }
    ARMEmitter::ForwardLabel Copied(Bi.Forward);
    CHECK(Copied.InlineCount == 3);
    CHECK(Copied.Insts.size() == 2);

    ARMEmitter::ForwardLabel Moved(std::move(Copied));
    CHECK(Copied.InlineCount == 0);
    CHECK(Moved.InlineCount == 3);
    CHECK(Moved.Insts.size() == 2);

    CHECK(Emit.Bind(&Bi));
    CHECK(Bi.Backward.Location == Code + 20);
    Bi.Reset();
    CHECK(Bi.Backward.Location == nullptr);
    CHECK(Bi.Forward.InlineCount == 0);
    CHECK(Bi.Forward.Insts.empty());
  }

  // Range and alignment rejection in Bind(const ForwardLabel::Reference*).
  {
    uint32_t DummyInst = 0x14000000U;
    uint8_t* Loc = reinterpret_cast<uint8_t*>(&DummyInst);

    // Unaligned target must fail for B, BC, TEST_BRANCH.
    ARMEmitter::Emitter UnalignedEmit(Loc + 2, 16);
    const ARMEmitter::ForwardLabel::Reference RefB {.Location = Loc, .Type = ARMEmitter::ForwardLabel::InstType::B};
    const ARMEmitter::ForwardLabel::Reference RefBC {.Location = Loc, .Type = ARMEmitter::ForwardLabel::InstType::BC};
    const ARMEmitter::ForwardLabel::Reference RefTBZ {.Location = Loc, .Type = ARMEmitter::ForwardLabel::InstType::TEST_BRANCH};
    CHECK_FALSE(UnalignedEmit.Bind(&RefB));
    CHECK_FALSE(UnalignedEmit.Bind(&RefBC));
    CHECK_FALSE(UnalignedEmit.Bind(&RefTBZ));

    // Exact out-of-range offsets must fail.
    ARMEmitter::Emitter TooFarTBZ(Loc + 32768, 16);
    CHECK_FALSE(TooFarTBZ.Bind(&RefTBZ));

    ARMEmitter::Emitter MaxPosTBZ(Loc + 32764, 16);
    CHECK(MaxPosTBZ.Bind(&RefTBZ));
  }
}

TEST_CASE("FlexBitSet - Word-level scan exact parity against reference oracle") {
  CheckFlexBitSetParityForType<uint8_t>();
  CheckFlexBitSetParityForType<uint16_t>();
  CheckFlexBitSetParityForType<uint32_t>();
  CheckFlexBitSetParityForType<uint64_t>();
}

#ifndef _WIN32
TEST_CASE("FlexBitSet - uint64_t guard-page OOB safety") {
  const size_t PageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const size_t TotalSize = PageSize * 3;
  void* Ptr = ::mmap(nullptr, TotalSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  void* Middle = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Ptr) + PageSize);
  REQUIRE(::mprotect(Middle, PageSize, PROT_READ | PROT_WRITE) == 0);

  auto* Bits = reinterpret_cast<FEXCore::FlexBitSet<uint64_t>*>(Middle);
  const size_t NumElements = PageSize * 8;

  std::memset(Middle, 0xFF, PageSize);
  CHECK(Bits->ForwardScanForRange<true>(0, 1, NumElements).FoundElement == ~0ULL);
  CHECK(Bits->ForwardScanForRange<true>(0, 65, NumElements).FoundElement == ~0ULL);
  CHECK(Bits->BackwardScanForRange<true>(NumElements - 1, 1, 0).FoundElement == ~0ULL);
  CHECK(Bits->BackwardScanForRange<true>(NumElements - 1, 65, 0).FoundElement == ~0ULL);

  Bits->Clear(NumElements - 1);
  CHECK(Bits->ForwardScanForRange<true>(0, 1, NumElements).FoundElement == NumElements - 1);
  // Count=4 divides PageSize*8, so the last window lands directly on the cleared tail bit.
  const auto TailHole = Bits->ForwardScanForRange<true>(0, 4, NumElements);
  CHECK(TailHole.FoundElement == ~0ULL);
  CHECK(TailHole.FoundHole);

  std::memset(Middle, 0xFF, PageSize);
  Bits->Clear(0);
  CHECK(Bits->BackwardScanForRange<true>(NumElements - 1, 1, 0).FoundElement == 0);
  const auto HeadHole = Bits->BackwardScanForRange<true>(NumElements - 1, 4, 0);
  CHECK(HeadHole.FoundElement == ~0ULL);
  CHECK(HeadHole.FoundHole);

  REQUIRE(::munmap(Ptr, TotalSize) == 0);
}
#endif

TEST_CASE("IntrusiveArenaAllocator - Alignment fast path, forwarding, and overflow safety") {
  alignas(64) uint8_t ArenaBuf[4096] {};
  auto* Arena = new (ArenaBuf) Alloc::ForwardOnlyIntrusiveArenaAllocator(ArenaBuf, sizeof(ArenaBuf));

  for (size_t Align : {size_t {1}, size_t {2}, size_t {4}, size_t {8}, size_t {16}, size_t {32}, size_t {64}, size_t {3}, size_t {12}}) {
    void* P = Arena->allocate(17, Align);
    REQUIRE(P != nullptr);
    const size_t Offset = static_cast<size_t>(reinterpret_cast<uintptr_t>(P) - reinterpret_cast<uintptr_t>(ArenaBuf));
    CHECK((Offset % Align) == 0);
  }

  // Move-only argument forwarding through new_construct.
  auto* Obj = Arena->new_construct<MoveOnlyObj>(std::make_unique<int>(42));
  REQUIRE(Obj != nullptr);
  REQUIRE(Obj->Value != nullptr);
  CHECK(*Obj->Value == 42);
  Obj->~MoveOnlyObj();

  // Exhaustion and arithmetic overflow must return nullptr without corrupting LastAllocation.
  // Use an opaque uintptr_t barrier because libstdc++ annotates memory_resource::allocate returns_nonnull.
  auto AllocAddr = [&](size_t Bytes, size_t Align) -> uintptr_t {
    uintptr_t Addr = reinterpret_cast<uintptr_t>(Arena->allocate(Bytes, Align));
    __asm__("" : "+r"(Addr));
    return Addr;
  };
  const size_t Before = Arena->AmountAllocated();
  CHECK(AllocAddr(sizeof(ArenaBuf), 16) == 0);
  CHECK(AllocAddr(std::numeric_limits<size_t>::max() - 16, 16) == 0);
  CHECK(AllocAddr(16, size_t {1} << 20) == 0);
  CHECK(Arena->AmountAllocated() == Before);
}

TEST_CASE("SoftFloat - ToVector zero-extension and integer conversion bit-exactness") {
  // Default constructor must produce all-zero bit pattern.
  X80SoftFloat Def;
  CHECK(Def.Significand == 0);
  CHECK(Def.Top.Raw == 0);

  // ToVector must copy the 10 bytes and zero bytes [10..15].
  const std::array<X80SoftFloat, 5> Samples = {
    X80SoftFloat(0, 0, 0),
    X80SoftFloat(1, 0x3FFF, 0x8000'0000'0000'0000ULL),
    X80SoftFloat(0, 0x7FFF, 0xFFFF'FFFF'FFFF'FFFFULL),
    X80SoftFloat(1, 0x0000, 0x0000'0000'0000'0001ULL),
    X80SoftFloat(0, 0x4005, 0xA5A5'5A5A'1234'5678ULL),
  };

  for (const auto& Sample : Samples) {
    const FEXCore::VectorRegType Vec = Sample.ToVector();
    alignas(16) uint8_t Bytes[16] {};
    std::memcpy(Bytes, &Vec, 16);
    CHECK(std::memcmp(Bytes, &Sample, 10) == 0);
    for (size_t i = 10; i < 16; ++i) {
      CHECK(Bytes[i] == 0);
    }
    const X80SoftFloat Back(Vec);
    CHECK(ExactEqual(Back, Sample));
  }

  // Exact bit-for-bit parity with SoftFloat's i32_to_extF80 and ui64_to_extF80.
  const std::array<int32_t, 12> I32Cases = {
    0, 1, -1, 2, -2, 127, -128, INT16_MIN, INT16_MAX, INT32_MIN, INT32_MAX, -123456789,
  };
  for (int32_t V : I32Cases) {
    const X80SoftFloat Fast(V);
    const X80SoftFloat Ref(i32_to_extF80(V));
    CHECK(ExactEqual(Fast, Ref));
  }

  const std::array<uint64_t, 9> U64Cases = {
    0ULL, 1ULL, 2ULL, 0xFFFF'FFFFULL, 0x1'0000'0000ULL, (1ULL << 63) - 1, 1ULL << 63, UINT64_MAX - 1, UINT64_MAX,
  };
  for (uint64_t V : U64Cases) {
    X80SoftFloat Fast;
    Fast = V;
    const X80SoftFloat Ref(ui64_to_extF80(V));
    CHECK(ExactEqual(Fast, Ref));
  }
}

TEST_CASE("X87Math - Estrin polynomials, unified paths, and multi-step FPREM exactness") {
  softfloat_state State {};
  State.roundingMode = softfloat_round_near_even;
  State.detectTininess = softfloat_tininess_afterRounding;
  State.roundingPrecision = 80;

  // Test FPREM across both Distance <= 32 (branchless single step) and Distance > 32 (58-bit reciprocal loop).
  const std::array<int32_t, 10> Distances = {0, 1, 7, 31, 32, 33, 57, 58, 59, 512};
  const std::array<uint64_t, 6> Divisors = {
    1ULL << 63, (1ULL << 63) + 1, 0xC90F'DAA2'2168'C235ULL, 0xFFFF'FFFF'FFFF'FFFFULL, 0x8000'0000'FFFF'FFFFULL, 0xB504'F333'F9DE'6484ULL,
  };

  for (int32_t Dist : Distances) {
    for (uint64_t YSig : Divisors) {
      for (bool Nearest : {false, true}) {
        const X80SoftFloat X(0, static_cast<uint16_t>(0x3FFF + Dist), 0xFEDC'BA98'7654'3211ULL);
        const X80SoftFloat Y(0, 0x3FFF, YSig);

        X80SoftFloat FastRes {};
        uint64_t FastQ {};
        REQUIRE(FEXCore::X87Math::FPREM(&FastRes, &FastQ, X, Y, Nearest));

        // Independent bit-by-bit reference remainder and low 64 bits of quotient.
        uint64_t RefRem = X.Significand;
        uint64_t RefQ = 0;
        if (RefRem >= Y.Significand) {
          RefRem -= Y.Significand;
          RefQ = 1;
        }
        for (int32_t i = 0; i < Dist; ++i) {
          const bool Top = (RefRem >> 63) != 0;
          RefRem <<= 1;
          RefQ <<= 1;
          if (Top || RefRem >= Y.Significand) {
            RefRem -= Y.Significand;
            RefQ |= 1;
          }
        }
        bool RefSign = false;
        if (Nearest) {
          const uint64_t Other = Y.Significand - RefRem;
          if (RefRem > Other || (RefRem == Other && (RefQ & 1))) {
            RefRem = Other;
            ++RefQ;
            RefSign = true;
          }
        }
        X80SoftFloat RefRes(RefSign, 0, 0);
        if (RefRem != 0) {
          const int Shift = std::countl_zero(RefRem);
          RefRes = X80SoftFloat(RefSign, static_cast<uint16_t>(0x3FFF - Shift), RefRem << Shift);
        }

        CHECK(FastQ == RefQ);
        CHECK(ExactEqual(FastRes, RefRes));
      }
    }
  }

  // Test FSIN, FCOS, FSINCOS, FPTAN, F2XM1, FYL2X, FYL2XP1, FPATAN on tricky edge cases
  // (h.Index == 0, NearOne, exact 1/64ths, small & large angles, all rounding modes).
  const std::array<uint16_t, 4> FCWs = {0x037F, 0x077F, 0x0B7F, 0x0F7F};
  const std::array<uint8_t, 4> Modes = {
    softfloat_round_near_even,
    softfloat_round_min,
    softfloat_round_max,
    softfloat_round_minMag,
  };

  auto CheckTrigAndExp = [&](const X80SoftFloat& X) {
    for (size_t m = 0; m < 4; ++m) {
      State.roundingMode = Modes[m];
      const uint16_t FCW = FCWs[m];

      // FSIN + FCOS vs FSINCOS consistency and cephes_128bit reference.
      FEXCore::X87Math::Unrounded USin {}, UCos {}, UBothSin {}, UBothCos {};
      if (FEXCore::X87Math::FSINOrFCOS(&USin, X, 0) && FEXCore::X87Math::FSINOrFCOS(&UCos, X, 1)) {
        REQUIRE(FEXCore::X87Math::FSINCOS(&UBothSin, &UBothCos, X));
        X80SoftFloat RSin {}, RCos {}, RBSin {}, RBCos {};
        if (FEXCore::X87Math::Round(&RSin, FCW, USin)) {
          REQUIRE(FEXCore::X87Math::Round(&RBSin, FCW, UBothSin));
          CHECK(ExactEqual(RSin, RBSin));
          const X80SoftFloat RefSin = X80SoftFloat::FSIN(&State, X);
          CHECK(ExactEqual(RSin, RefSin));
        }
        if (FEXCore::X87Math::Round(&RCos, FCW, UCos)) {
          REQUIRE(FEXCore::X87Math::Round(&RBCos, FCW, UBothCos));
          CHECK(ExactEqual(RCos, RBCos));
          const X80SoftFloat RefCos = X80SoftFloat::FCOS(&State, X);
          CHECK(ExactEqual(RCos, RefCos));
        }
      }

      FEXCore::X87Math::Unrounded UTan {};
      if (FEXCore::X87Math::FPTAN(&UTan, X)) {
        X80SoftFloat RTan {};
        if (FEXCore::X87Math::Round(&RTan, FCW, UTan)) {
          const X80SoftFloat RefTan = X80SoftFloat::FTAN(&State, X);
          CHECK(ExactEqual(RTan, RefTan));
        }
      }
    }
  };

  // Angles spanning h.Index == 0 (near 0, pi/2, pi), negative exponents, and large exponents.
  const std::array<X80SoftFloat, 6> Angles = {
    X80SoftFloat(0, 0x3FF0, 0x8000'0000'0000'0001ULL), // very small, h.Index == 0
    X80SoftFloat(0, 0x3FFE, 0x921F'B544'42D1'8469ULL), // ~0.57
    X80SoftFloat(0, 0x4003, 0xB392'1FB5'4442'D185ULL), // ~22.4
    X80SoftFloat(1, 0x3FFD, 0xD413'CCCF'E779'9211ULL), // ~-0.41
    X80SoftFloat(0, 0x3FFC, 0x8000'0000'0000'0000ULL), // 0.125
    X80SoftFloat(0, 0x4010, 0xA1B2'C3D4'E5F6'0719ULL), // large angle
  };
  for (const auto& A : Angles) {
    CheckTrigAndExp(A);
  }

  // Angles within ~2^-65 of pi/2 and -pi require >113 bits to round |cos|/|sin| away from 1.0 under
  // directed rounding (beyond float128_t/cephes_128bit precision). Verify exact 80-bit directed rounding
  // and FSIN/FCOS vs FSINCOS consistency on both.
  {
    const X80SoftFloat NearHalfPi(0, 0x3FFF, 0xC90F'DAA2'2168'C235ULL);
    const X80SoftFloat NearNegPi(1, 0x4000, 0xC90F'DAA2'2168'C235ULL);
    const X80SoftFloat One(0, 0x3FFF, 0x8000'0000'0000'0000ULL);
    const X80SoftFloat JustBelowOne(0, 0x3FFE, 0xFFFF'FFFF'FFFF'FFFFULL);
    const X80SoftFloat NegOne(1, 0x3FFF, 0x8000'0000'0000'0000ULL);
    const X80SoftFloat JustAboveNegOne(1, 0x3FFE, 0xFFFF'FFFF'FFFF'FFFFULL);

    for (size_t m = 0; m < 4; ++m) {
      const uint16_t FCW = FCWs[m];
      FEXCore::X87Math::Unrounded USin {}, UCos {}, UBothSin {}, UBothCos {};
      X80SoftFloat RSin {}, RCos {}, RBSin {}, RBCos {};

      REQUIRE(FEXCore::X87Math::FSINOrFCOS(&USin, NearHalfPi, 0));
      REQUIRE(FEXCore::X87Math::FSINCOS(&UBothSin, &UBothCos, NearHalfPi));
      REQUIRE(FEXCore::X87Math::Round(&RSin, FCW, USin));
      REQUIRE(FEXCore::X87Math::Round(&RBSin, FCW, UBothSin));
      CHECK(ExactEqual(RSin, RBSin));
      CHECK(ExactEqual(RSin, (m == 1 || m == 3) ? JustBelowOne : One));

      REQUIRE(FEXCore::X87Math::FSINOrFCOS(&UCos, NearNegPi, 1));
      REQUIRE(FEXCore::X87Math::FSINCOS(&UBothSin, &UBothCos, NearNegPi));
      REQUIRE(FEXCore::X87Math::Round(&RCos, FCW, UCos));
      REQUIRE(FEXCore::X87Math::Round(&RBCos, FCW, UBothCos));
      CHECK(ExactEqual(RCos, RBCos));
      CHECK(ExactEqual(RCos, (m == 2 || m == 3) ? JustAboveNegOne : NegOne));
    }
  }

  // F2XM1, FYL2X, FYL2XP1, FPATAN parity across all 4 rounding modes.
  const std::array<X80SoftFloat, 5> ExpInputs = {
    X80SoftFloat(0, 0x3FF5, 0x9123'4567'89AB'CDEFULL), // x.Exponent < -7
    X80SoftFloat(1, 0x3FF5, 0x9123'4567'89AB'CDEFULL), // negative x.Exponent < -7
    X80SoftFloat(0, 0x3FFD, 0x8000'0000'0000'0000ULL), // exact 1/4 (h == 0)
    X80SoftFloat(0, 0x3FFE, 0xC345'6789'ABCD'EF01ULL), // general table-reduced
    X80SoftFloat(1, 0x3FFE, 0xE765'4321'FEDC'BA99ULL), // negative table-reduced
  };
  for (const auto& X : ExpInputs) {
    for (size_t m = 0; m < 4; ++m) {
      State.roundingMode = Modes[m];
      FEXCore::X87Math::Unrounded U {};
      REQUIRE(FEXCore::X87Math::F2XM1(&U, X));
      X80SoftFloat R {};
      if (FEXCore::X87Math::Round(&R, FCWs[m], U)) {
        CHECK(ExactEqual(R, X80SoftFloat::F2XM1(&State, X)));
      }
    }
  }

  const X80SoftFloat YVal(0, 0x4001, 0xB234'5678'9ABC'DEF1ULL);
  const std::array<X80SoftFloat, 4> LogInputs = {
    X80SoftFloat(0, 0x3FFF, 0x8000'0000'0000'0007ULL), // NearOne positive r
    X80SoftFloat(0, 0x3FFE, 0xFFFF'FFFF'FFFF'FFF1ULL), // NearOne negative r
    X80SoftFloat(0, 0x4004, 0xC123'4567'89AB'CDEFULL), // General > 1
    X80SoftFloat(0, 0x3FF0, 0x9876'5432'10FE'DCBAULL), // General < 1
  };
  for (const auto& X : LogInputs) {
    for (size_t m = 0; m < 4; ++m) {
      State.roundingMode = Modes[m];
      FEXCore::X87Math::Unrounded U {};
      REQUIRE(FEXCore::X87Math::FYL2X(&U, X, YVal));
      X80SoftFloat R {};
      if (FEXCore::X87Math::Round(&R, FCWs[m], U)) {
        CHECK(ExactEqual(R, X80SoftFloat::FYL2X(&State, X, YVal)));
      }
    }
  }

  // FPATAN across Distance < 8 (Index != 0), Distance == 7 (Index == 0), Distance > 21, and all 4 quadrants.
  const std::array<std::pair<X80SoftFloat, X80SoftFloat>, 6> AtanPairs = {{
    {X80SoftFloat(0, 0x3FFF, 0x9123'4567'89AB'CDEFULL), X80SoftFloat(0, 0x3FFF, 0xD123'4567'89AB'CDEFULL)},
    {X80SoftFloat(1, 0x3FFD, 0xC000'0000'0000'0000ULL), X80SoftFloat(1, 0x3FFF, 0x8000'0000'0000'0000ULL)}, // exact Index
    {X80SoftFloat(0, 0x3FF8, 0x8123'4567'89AB'CDEFULL), X80SoftFloat(0, 0x3FFF, 0xF123'4567'89AB'CDEFULL)}, // Distance == 7, Index == 0
    {X80SoftFloat(1, 0x3FF0, 0xA123'4567'89AB'CDEFULL), X80SoftFloat(1, 0x3FFF, 0xC123'4567'89AB'CDEFULL)}, // Q3 small ratio
    {X80SoftFloat(0, 0x3FE0, 0x9876'5432'10FE'DCBAULL), X80SoftFloat(0, 0x3FFF, 0x8765'4321'FEDC'BA98ULL)}, // Distance > 21
    {X80SoftFloat(0, 0x4005, 0xE123'4567'89AB'CDEFULL), X80SoftFloat(1, 0x3FFF, 0x9123'4567'89AB'CDEFULL)}, // Swap + neg x
  }};
  for (const auto& [Y, X] : AtanPairs) {
    for (size_t m = 0; m < 4; ++m) {
      State.roundingMode = Modes[m];
      FEXCore::X87Math::Unrounded U {};
      REQUIRE(FEXCore::X87Math::FPATAN(&U, Y, X));
      X80SoftFloat R {};
      if (FEXCore::X87Math::Round(&R, FCWs[m], U)) {
        CHECK(ExactEqual(R, X80SoftFloat::FATAN(&State, Y, X)));
      }
    }
  }
}
