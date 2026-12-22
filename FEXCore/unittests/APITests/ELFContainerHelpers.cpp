// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/ELFContainerHelpers.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

using namespace FEXCore::Utils::ELFContainer;

TEST_CASE("ELFContainerHelpers: range and table bounds reject overflow and accept stripped ELFs", "[ELFContainer]") {
  REQUIRE(CheckRange(64, 0, 64));
  REQUIRE(CheckRange(64, 64, 0));
  REQUIRE_FALSE(CheckRange(64, 65, 0));
  REQUIRE_FALSE(CheckRange(64, 32, 33));
  REQUIRE_FALSE(CheckRange(64, std::numeric_limits<uint64_t>::max(), 1));

  // Stripped ELF: e_shnum == 0 with e_shentsize == 0 is valid per ELF spec.
  REQUIRE(ValidateTableRange(64, 0, 0, 0, 64));
  REQUIRE(ValidateTableRange(64, 9999, 0, 0, 64));

  // Non-empty table must match expected entry size and fit in file without overflow.
  REQUIRE(ValidateTableRange(256, 64, 3, 64, 64));
  REQUIRE_FALSE(ValidateTableRange(256, 64, 4, 64, 64));
  REQUIRE_FALSE(ValidateTableRange(256, 64, 1, 32, 64));
  REQUIRE_FALSE(ValidateTableRange(256, 64, 1, 0, 64));
  REQUIRE_FALSE(ValidateTableRange(256, 0, std::numeric_limits<uint64_t>::max() / 64 + 1, 64, 64));
}

TEST_CASE("ELFContainerHelpers: section entry count rejects zero entsize and OOB sections", "[ELFContainer]") {
  // Zero or undersized sh_entsize must return 0 instead of triggering SIGFPE or OOB reads.
  REQUIRE(ComputeSectionEntryCount(1024, 64, 128, 0, 16) == 0);
  REQUIRE(ComputeSectionEntryCount(1024, 64, 128, 8, 16) == 0);
  REQUIRE(ComputeSectionEntryCount(1024, 960, 128, 16, 16) == 0);
  REQUIRE(ComputeSectionEntryCount(1024, 64, 128, 16, 16) == 8);
  REQUIRE(ComputeSectionEntryCount(1024, 64, 130, 16, 16) == 8);
}

TEST_CASE("ELFContainerHelpers: ReadBoundedCString enforces bounds and NUL termination", "[ELFContainer]") {
  const char Buf[] = {'\0', 'a', 'b', 'c', '\0', 'x', 'y', 'z'};
  REQUIRE(ReadBoundedCString(nullptr, sizeof(Buf), 0, sizeof(Buf), 0) == nullptr);
  REQUIRE(ReadBoundedCString(Buf, sizeof(Buf), 0, 5, 1) != nullptr);
  REQUIRE(std::string_view(ReadBoundedCString(Buf, sizeof(Buf), 0, 5, 1)) == "abc");

  // Unterminated tail ("xyz") must be rejected rather than over-reading.
  REQUIRE(ReadBoundedCString(Buf, sizeof(Buf), 0, sizeof(Buf), 5) == nullptr);
  // Offset past table size or table past file size must be rejected.
  REQUIRE(ReadBoundedCString(Buf, sizeof(Buf), 0, 5, 5) == nullptr);
  REQUIRE(ReadBoundedCString(Buf, sizeof(Buf), 4, 10, 0) == nullptr);
}

TEST_CASE("ELFContainerHelpers: ParseEhFrameHdrFdeCount rejects truncated and negative/huge counts", "[ELFContainer]") {
  std::array<char, 28> Good {};
  Good[0] = 1;
  Good[1] = 0x1B;
  Good[2] = 0x03;
  Good[3] = 0x3B;
  const uint32_t Two = 2;
  std::memcpy(Good.data() + 8, &Two, sizeof(Two));

  uint32_t OutCount = 99;
  REQUIRE(ParseEhFrameHdrFdeCount(Good.data(), Good.size(), 0, Good.size(), OutCount));
  REQUIRE(OutCount == 2);

  // Truncated section (12 + 2*8 = 28 > 27) must fail.
  REQUIRE_FALSE(ParseEhFrameHdrFdeCount(Good.data(), Good.size(), 0, 27, OutCount));
  REQUIRE_FALSE(ParseEhFrameHdrFdeCount(Good.data(), 10, 0, 10, OutCount));

  // Negative signed int32_t (0xFFFFFFFFU) must be rejected instead of reserving ~4B entries.
  const uint32_t NegOne = 0xFFFFFFFFU;
  std::memcpy(Good.data() + 8, &NegOne, sizeof(NegOne));
  REQUIRE_FALSE(ParseEhFrameHdrFdeCount(Good.data(), Good.size(), 0, Good.size(), OutCount));
}

TEST_CASE("ELFContainerHelpers: SymbolContainsAddress handles below-min and exclusive end", "[ELFContainer]") {
  // Query below symbol start must return false.
  REQUIRE_FALSE(SymbolContainsAddress(0x1000, 0x100, 0x0FFF));
  // Half-open [0x1000, 0x1100).
  REQUIRE(SymbolContainsAddress(0x1000, 0x100, 0x1000));
  REQUIRE(SymbolContainsAddress(0x1000, 0x100, 0x10FF));
  REQUIRE_FALSE(SymbolContainsAddress(0x1000, 0x100, 0x1100));
  // Zero-sized symbol matches only its exact start address.
  REQUIRE(SymbolContainsAddress(0x2000, 0, 0x2000));
  REQUIRE_FALSE(SymbolContainsAddress(0x2000, 0, 0x2001));
}

TEST_CASE("ELFContainerHelpers: CalculatePhysMemorySpan avoids underflow on empty PT_LOAD", "[ELFContainer]") {
  uint64_t OutMin = 0, OutBRK = 0, OutMax = 0, OutSize = 0;

  // No non-empty segments (MinPhysAddr == ~0ULL).
  CalculatePhysMemorySpan(~0ULL, 0, 4096, 0x1000, OutMin, OutBRK, OutMax, OutSize);
  REQUIRE(OutMin == 0);
  REQUIRE(OutBRK == 0);
  REQUIRE(OutMax == 0x1000);
  REQUIRE(OutSize == 0x1000);

  // Normal layout: [0x400000, 0x401234) -> aligned BRK at 0x402000, + 0x10000.
  CalculatePhysMemorySpan(0x400000, 0x401234, 4096, 0x10000, OutMin, OutBRK, OutMax, OutSize);
  REQUIRE(OutMin == 0x400000);
  REQUIRE(OutBRK == 0x402000);
  REQUIRE(OutMax == 0x412000);
  REQUIRE(OutSize == 0x12000);
}
