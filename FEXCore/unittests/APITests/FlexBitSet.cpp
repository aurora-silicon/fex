// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "Utils/Allocator/FlexBitSet.h"
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <sys/mman.h>
#include <utility>
#include <vector>

TEST_CASE("FlexBitSet - Sizing") {
  // Ensure that FlexBitSet sizing is correct.

  // Size of zero shouldn't take any space.
  CHECK(FEXCore::FlexBitSet<uint8_t>::SizeInBytes(0) == 0);
  CHECK(FEXCore::FlexBitSet<uint16_t>::SizeInBytes(0) == 0);
  CHECK(FEXCore::FlexBitSet<uint32_t>::SizeInBytes(0) == 0);
  CHECK(FEXCore::FlexBitSet<uint64_t>::SizeInBytes(0) == 0);

  CHECK(FEXCore::FlexBitSet<uint8_t>::SizeInBits(0) == 0);
  CHECK(FEXCore::FlexBitSet<uint16_t>::SizeInBits(0) == 0);
  CHECK(FEXCore::FlexBitSet<uint32_t>::SizeInBits(0) == 0);
  CHECK(FEXCore::FlexBitSet<uint64_t>::SizeInBits(0) == 0);

  // Size of 1 should take one sizeof(ElementSize) size
  CHECK(FEXCore::FlexBitSet<uint8_t>::SizeInBytes(1) == sizeof(uint8_t));
  CHECK(FEXCore::FlexBitSet<uint16_t>::SizeInBytes(1) == sizeof(uint16_t));
  CHECK(FEXCore::FlexBitSet<uint32_t>::SizeInBytes(1) == sizeof(uint32_t));
  CHECK(FEXCore::FlexBitSet<uint64_t>::SizeInBytes(1) == sizeof(uint64_t));

  CHECK(FEXCore::FlexBitSet<uint8_t>::SizeInBits(1) == sizeof(uint8_t) * 8);
  CHECK(FEXCore::FlexBitSet<uint16_t>::SizeInBits(1) == sizeof(uint16_t) * 8);
  CHECK(FEXCore::FlexBitSet<uint32_t>::SizeInBits(1) == sizeof(uint32_t) * 8);
  CHECK(FEXCore::FlexBitSet<uint64_t>::SizeInBits(1) == sizeof(uint64_t) * 8);

  // Size of `sizeof(ElementSize) * 8` should take one sizeof(ElementSize) size
  CHECK(FEXCore::FlexBitSet<uint8_t>::SizeInBytes(sizeof(uint8_t) * 8) == sizeof(uint8_t));
  CHECK(FEXCore::FlexBitSet<uint16_t>::SizeInBytes(sizeof(uint16_t) * 8) == sizeof(uint16_t));
  CHECK(FEXCore::FlexBitSet<uint32_t>::SizeInBytes(sizeof(uint32_t) * 8) == sizeof(uint32_t));
  CHECK(FEXCore::FlexBitSet<uint64_t>::SizeInBytes(sizeof(uint64_t) * 8) == sizeof(uint64_t));

  CHECK(FEXCore::FlexBitSet<uint8_t>::SizeInBits(sizeof(uint8_t) * 8) == sizeof(uint8_t) * 8);
  CHECK(FEXCore::FlexBitSet<uint16_t>::SizeInBits(sizeof(uint16_t) * 8) == sizeof(uint16_t) * 8);
  CHECK(FEXCore::FlexBitSet<uint32_t>::SizeInBits(sizeof(uint32_t) * 8) == sizeof(uint32_t) * 8);
  CHECK(FEXCore::FlexBitSet<uint64_t>::SizeInBits(sizeof(uint64_t) * 8) == sizeof(uint64_t) * 8);
}

TEST_CASE("FlexBitSet - Limit") {
  // Ensure that the FlexBitSet doesn't read past the limits, and returns correct indexes.
  const size_t PageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const auto Size = PageSize * 3;
  auto Ptr = mmap(nullptr, Size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  auto PtrMiddle = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Ptr) + PageSize);
  REQUIRE(mprotect(PtrMiddle, PageSize, PROT_READ | PROT_WRITE) != -1);

  using ElementType = uint8_t;
  const size_t NumElements = PageSize * 8;
  auto FlexBit = reinterpret_cast<FEXCore::FlexBitSet<ElementType>*>(PtrMiddle);

  for (size_t i = 0; i < NumElements; ++i) {
    auto Result = FlexBit->ForwardScanForRange<true>(i, 1, NumElements);
    CHECK(Result.FoundElement == i);
  }

  for (size_t i = 0; i < NumElements; ++i) {
    auto Result = FlexBit->BackwardScanForRange<true>(i, 1, 0);
    CHECK(Result.FoundElement == i);
  }

  REQUIRE(munmap(Ptr, Size) == 0);
}

TEST_CASE("FlexBitSet - ForwardScanForRange boundary and OOB safety") {
  const size_t PageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const auto Size = PageSize * 3;
  auto Ptr = mmap(nullptr, Size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  auto PtrMiddle = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Ptr) + PageSize);
  REQUIRE(mprotect(PtrMiddle, PageSize, PROT_READ | PROT_WRITE) != -1);

  using ElementType = uint8_t;
  const size_t NumElements = PageSize * 8;
  auto FlexBit = reinterpret_cast<FEXCore::FlexBitSet<ElementType>*>(PtrMiddle);

  // Fill every bit so ForwardScanForRange reaches the very end next to the trailing PROT_NONE guard page.
  memset(PtrMiddle, 0xFF, PageSize);

  auto FullSingle = FlexBit->ForwardScanForRange<true>(0, 1, NumElements);
  CHECK(FullSingle.FoundElement == ~0ULL);
  CHECK(!FullSingle.FoundHole);

  auto FullAtEnd = FlexBit->ForwardScanForRange<true>(NumElements - 1, 1, NumElements);
  CHECK(FullAtEnd.FoundElement == ~0ULL);
  CHECK(!FullAtEnd.FoundHole);

  auto FullMulti = FlexBit->ForwardScanForRange<true>(NumElements - 4, 4, NumElements);
  CHECK(FullMulti.FoundElement == ~0ULL);
  CHECK(!FullMulti.FoundHole);

  // Clear only the very last bit; a 1-element scan finds it, a 2-element scan reports a hole and does not read OOB.
  FlexBit->Clear(NumElements - 1);
  auto LastOnly = FlexBit->ForwardScanForRange<true>(0, 1, NumElements);
  CHECK(LastOnly.FoundElement == NumElements - 1);
  CHECK(!LastOnly.FoundHole);

  auto LastTooSmall = FlexBit->ForwardScanForRange<true>(0, 2, NumElements);
  CHECK(LastTooSmall.FoundElement == ~0ULL);
  CHECK(LastTooSmall.FoundHole);

  // Degenerate bounds must not underflow or touch OOB memory.
  CHECK(FlexBit->ForwardScanForRange<true>(0, 0, NumElements).FoundElement == ~0ULL);
  CHECK(FlexBit->ForwardScanForRange<true>(0, NumElements + 1, NumElements).FoundElement == ~0ULL);
  CHECK(FlexBit->ForwardScanForRange<true>(NumElements, 1, NumElements).FoundElement == ~0ULL);

  // WantUnset == false on an all-zero set must also stop at NumElements - 1.
  memset(PtrMiddle, 0x00, PageSize);
  auto EmptySetScan = FlexBit->ForwardScanForRange<false>(0, 1, NumElements);
  CHECK(EmptySetScan.FoundElement == ~0ULL);
  CHECK(!EmptySetScan.FoundHole);

  REQUIRE(munmap(Ptr, Size) == 0);
}

TEST_CASE("FlexBitSet - BackwardScanForRange boundary and zero underflow") {
  const size_t PageSize = std::max<size_t>(FEXCore::Allocator::GetHostPageSize(), FEXCore::Utils::FEX_PAGE_SIZE);
  const auto Size = PageSize * 3;
  auto Ptr = mmap(nullptr, Size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  REQUIRE(Ptr != MAP_FAILED);
  auto PtrMiddle = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(Ptr) + PageSize);
  REQUIRE(mprotect(PtrMiddle, PageSize, PROT_READ | PROT_WRITE) != -1);

  using ElementType = uint8_t;
  const size_t NumElements = PageSize * 8;
  auto FlexBit = reinterpret_cast<FEXCore::FlexBitSet<ElementType>*>(PtrMiddle);

  // Fill every bit so BackwardScanForRange reaches index 0 next to the leading PROT_NONE guard page.
  memset(PtrMiddle, 0xFF, PageSize);

  auto FullAtZero = FlexBit->BackwardScanForRange<true>(0, 1, 0);
  CHECK(FullAtZero.FoundElement == ~0ULL);
  CHECK(!FullAtZero.FoundHole);

  auto FullMultiZero = FlexBit->BackwardScanForRange<true>(3, 4, 0);
  CHECK(FullMultiZero.FoundElement == ~0ULL);
  CHECK(!FullMultiZero.FoundHole);

  auto FullNonZeroMin = FlexBit->BackwardScanForRange<true>(5, 3, 2);
  CHECK(FullNonZeroMin.FoundElement == ~0ULL);
  CHECK(!FullNonZeroMin.FoundHole);

  // Clear bit 0 only: 4-element scan hits a hole without underflowing; 1-element scan finds bit 0.
  FlexBit->Clear(0);
  auto HoleAtZero = FlexBit->BackwardScanForRange<true>(3, 4, 0);
  CHECK(HoleAtZero.FoundElement == ~0ULL);
  CHECK(HoleAtZero.FoundHole);

  auto SingleAtZero = FlexBit->BackwardScanForRange<true>(3, 1, 0);
  CHECK(SingleAtZero.FoundElement == 0);
  CHECK(!SingleAtZero.FoundHole);

  // Clear bits 0..3 with bit 4 still set: scanning from 4 for length 4 steps past bit 4 and finds [0..3].
  FlexBit->Clear(1);
  FlexBit->Clear(2);
  FlexBit->Clear(3);
  auto FitAtZero = FlexBit->BackwardScanForRange<true>(4, 4, 0);
  CHECK(FitAtZero.FoundElement == 0);
  CHECK(FitAtZero.FoundHole);

  // Degenerate bounds must not underflow.
  CHECK(FlexBit->BackwardScanForRange<true>(0, 0, 0).FoundElement == ~0ULL);
  CHECK(FlexBit->BackwardScanForRange<true>(1, 1, 2).FoundElement == ~0ULL);
  CHECK(FlexBit->BackwardScanForRange<true>(2, 4, 0).FoundElement == ~0ULL);
  CHECK(FlexBit->BackwardScanForRange<true>(NumElements - 1, NumElements + 1, 0).FoundElement == ~0ULL);

  REQUIRE(munmap(Ptr, Size) == 0);
}

TEST_CASE("FlexBitSet - MemSet sets exact element count") {
  alignas(uint64_t) uint64_t Storage[2] {};
  auto* Bits = reinterpret_cast<FEXCore::FlexBitSet<uint64_t>*>(Storage);

  Bits->MemSet(0);
  CHECK(Storage[0] == 0ULL);
  CHECK(Storage[1] == 0ULL);

  Bits->MemSet(2);
  CHECK(Storage[0] == 0x3ULL);
  CHECK(Storage[1] == 0ULL);

  Bits->MemClear(128);
  Bits->MemSet(64);
  CHECK(Storage[0] == ~0ULL);
  CHECK(Storage[1] == 0ULL);

  Bits->MemClear(128);
  Bits->MemSet(65);
  CHECK(Storage[0] == ~0ULL);
  CHECK(Storage[1] == 0x1ULL);
}

namespace {
// Straightforward versions that look at one element at a time.
template<bool WantUnset>
std::pair<size_t, bool> SimpleBackwardScan(const std::vector<bool>& Bits, size_t Beginning, size_t Count, size_t Minimum) {
  bool FoundHole {};
  for (size_t End = Beginning + 1; End >= Minimum + Count;) {
    size_t Blocked = End - Count;
    while (Blocked < End && Bits[Blocked] != WantUnset) {
      ++Blocked;
    }
    if (Blocked == End) {
      return {End - Count, FoundHole};
    }
    FoundHole |= Blocked != End - Count;
    End = Blocked;
  }
  return {~0ULL, FoundHole};
}

template<bool WantUnset>
std::pair<size_t, bool> SimpleForwardScan(const std::vector<bool>& Bits, size_t Beginning, size_t Count) {
  bool FoundHole {};
  for (size_t Begin = Beginning; Begin + Count <= Bits.size();) {
    size_t BlockedEnd = Begin + Count;
    while (BlockedEnd > Begin && Bits[BlockedEnd - 1] != WantUnset) {
      --BlockedEnd;
    }
    if (BlockedEnd == Begin) {
      return {Begin, FoundHole};
    }
    FoundHole |= BlockedEnd != Begin + Count;
    Begin = BlockedEnd;
  }
  return {~0ULL, FoundHole};
}

// Counts the differences between the scans of the set and the simple ones.
template<typename ElementType>
size_t CompareScans(FEXCore::FlexBitSet<ElementType>* Set, const std::vector<bool>& Bits, size_t Beginning, size_t Count, size_t Minimum) {
  const auto Differs = [](auto Result, std::pair<size_t, bool> Expected) -> size_t {
    return Result.FoundElement != Expected.first || Result.FoundHole != Expected.second;
  };
  return Differs(Set->template ForwardScanForRange<true>(Beginning, Count, Bits.size()), SimpleForwardScan<true>(Bits, Beginning, Count)) +
         Differs(Set->template ForwardScanForRange<false>(Beginning, Count, Bits.size()), SimpleForwardScan<false>(Bits, Beginning, Count)) +
         Differs(Set->template BackwardScanForRange<true>(Beginning, Count, Minimum), SimpleBackwardScan<true>(Bits, Beginning, Count, Minimum)) +
         Differs(Set->template BackwardScanForRange<false>(Beginning, Count, Minimum), SimpleBackwardScan<false>(Bits, Beginning, Count, Minimum));
}

template<typename ElementType>
void CompareRandomRanges(size_t NumElements) {
  using SetType = FEXCore::FlexBitSet<ElementType>;
  std::mt19937 Random {1};
  const auto Below = [&](size_t Limit) {
    return static_cast<size_t>(Random() % Limit);
  };

  // The bits behind the last element are set and have to stay like that.
  std::vector<ElementType> Storage(SetType::SizeInBytes(NumElements) / sizeof(ElementType), static_cast<ElementType>(~ElementType {}));
  auto* Set = reinterpret_cast<SetType*>(Storage.data());
  CHECK(Set->TestAndClearRange(0, NumElements) == NumElements);
  std::vector<bool> Bits(NumElements);
  size_t Mismatches {};

  for (size_t Round = 0; Round < 10'000; ++Round) {
    // Short ranges are more frequent than long ones. Many start and end in the same ElementType.
    const size_t Start = Below(NumElements);
    const size_t Length = 1 + Below(std::min(NumElements - Start, size_t {1} << Below(10)));
    const bool Value = Below(2);
    size_t Changed {};
    for (size_t i = Start; i < Start + Length; ++i) {
      Changed += Bits[i] != Value;
      Bits[i] = Value;
    }
    Mismatches += (Value ? Set->TestAndSetRange(Start, Length) : Set->TestAndClearRange(Start, Length)) != Changed;
    for (size_t i = 0; i < SetType::SizeInBits(NumElements); ++i) {
      Mismatches += Set->Get(i) != (i >= NumElements || Bits[i]);
    }

    const size_t Beginning = Below(NumElements);
    const size_t Count = 1 + Below(size_t {1} << Below(9));
    Mismatches += CompareScans(Set, Bits, Beginning, Count, Below(Beginning + 1));
  }
  CHECK(Mismatches == 0);
}

template<typename ElementType>
void CompareSingleHoles() {
  constexpr size_t NumElements = 130;
  std::vector<ElementType> Storage(FEXCore::FlexBitSet<ElementType>::SizeInBytes(NumElements) / sizeof(ElementType));
  auto* Set = reinterpret_cast<FEXCore::FlexBitSet<ElementType>*>(Storage.data());
  size_t Mismatches {};

  for (size_t Begin = 0; Begin < NumElements; ++Begin) {
    for (size_t End = Begin + 1; End <= NumElements; ++End) {
      std::vector<bool> Bits(NumElements, true);
      std::fill(Bits.begin() + Begin, Bits.begin() + End, false);
      Set->TestAndSetRange(0, NumElements);
      Mismatches += Set->TestAndClearRange(Begin, End - Begin) != End - Begin;
      for (const size_t Count : {1, 2, 7, 8, 9, 63, 64, 65}) {
        Mismatches += CompareScans(Set, Bits, 0, Count, 0) + CompareScans(Set, Bits, NumElements - 1, Count, 0);
      }
    }
  }
  CHECK(Mismatches == 0);
}
} // namespace

TEST_CASE("FlexBitSet - Ranges match single elements") {
  // The last ElementType is full, lacks one element, or has only one.
  for (const size_t NumElements : {512, 511, 449}) {
    CompareRandomRanges<uint8_t>(NumElements);
    CompareRandomRanges<uint16_t>(NumElements);
    CompareRandomRanges<uint32_t>(NumElements);
    CompareRandomRanges<uint64_t>(NumElements);
  }
}

TEST_CASE("FlexBitSet - Every place and size of a hole") {
  CompareSingleHoles<uint8_t>();
  CompareSingleHoles<uint64_t>();
}
