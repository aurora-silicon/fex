// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "Utils/Allocator/FlexBitSet.h"
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <cstring>
#include <sys/mman.h>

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
