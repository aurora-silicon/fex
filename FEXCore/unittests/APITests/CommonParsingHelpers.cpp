// SPDX-License-Identifier: MIT
#include <catch2/catch_test_macros.hpp>

#include <FEXCore/Utils/CommonParsingHelpers.h>
#include <FEXCore/Utils/WildcardMatcher.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

using namespace FEXCore::Utils::CommonParsing;

TEST_CASE("ParseHexU64 respects string_view bounds without NUL termination", "[CommonParsing]") {
  // Non-NUL-terminated slice followed immediately by hex digits 'FFFF'.
  const char Buf[] = {'0', 'x', '1', '0', '0', '0', 'F', 'F', 'F', 'F'};
  const std::string_view Slice(Buf, 6); // "0x1000"

  uint64_t Val = 0;
  REQUIRE(ParseHexU64(Slice, Val));
  CHECK(Val == 0x1000ULL);

  // Plain hex without 0x prefix, also non-NUL-terminated.
  const std::string_view PlainSlice(Buf + 2, 4); // "1000"
  REQUIRE(ParseHexU64(PlainSlice, Val));
  CHECK(Val == 0x1000ULL);

  // Uppercase 0X prefix and max uint64_t.
  REQUIRE(ParseHexU64("0XFFFFFFFFFFFFFFFF", Val));
  CHECK(Val == std::numeric_limits<uint64_t>::max());

  // Reject empty, bare prefix, trailing garbage, whitespace, sign, and overflow.
  CHECK_FALSE(ParseHexU64("", Val));
  CHECK_FALSE(ParseHexU64("0x", Val));
  CHECK_FALSE(ParseHexU64("0X", Val));
  CHECK_FALSE(ParseHexU64("0x100g", Val));
  CHECK_FALSE(ParseHexU64(" 0x10", Val));
  CHECK_FALSE(ParseHexU64("-0x10", Val));
  CHECK_FALSE(ParseHexU64("+0x10", Val));
  CHECK_FALSE(ParseHexU64("0x10000000000000000", Val));
}

TEST_CASE("ParseHexRange enforces bounds, separator, and ordering", "[CommonParsing]") {
  // Non-NUL-terminated slice followed by extra hex digits must not read past end.
  const char Raw[] = "0x100-0x200FFFF";
  const std::string_view Slice(Raw, 11); // "0x100-0x200"

  uint64_t Begin = 0;
  uint64_t End = 0;
  REQUIRE(ParseHexRange(Slice, Begin, End));
  CHECK(Begin == 0x100ULL);
  CHECK(End == 0x200ULL);

  // Reject missing '-', empty side, inverted or empty range, overflow, and trailing junk.
  CHECK_FALSE(ParseHexRange("0x1000", Begin, End));
  CHECK_FALSE(ParseHexRange("-0x1000", Begin, End));
  CHECK_FALSE(ParseHexRange("0x1000-", Begin, End));
  CHECK_FALSE(ParseHexRange("0x2000-0x1000", Begin, End));
  CHECK_FALSE(ParseHexRange("0x1000-0x1000", Begin, End));
  CHECK_FALSE(ParseHexRange("0x0-0x1000xyz", Begin, End));
  CHECK_FALSE(ParseHexRange("0x0-0x10000000000000000", Begin, End));
}

TEST_CASE("ComputeVolatileInstAddress and TranslateVolatileRange prevent wraparound", "[CommonParsing]") {
  uint64_t Addr = 0;
  REQUIRE(ComputeVolatileInstAddress(0x10000, 0x20000, 0x1234, Addr));
  CHECK(Addr == 0x11234ULL);

  // Boundary and overflow wraparound cases must be rejected.
  CHECK_FALSE(ComputeVolatileInstAddress(0x10000, 0x20000, 0x10000, Addr));
  CHECK_FALSE(ComputeVolatileInstAddress(0x10000, 0x20000, std::numeric_limits<uint64_t>::max() - 0x8000, Addr));
  CHECK_FALSE(ComputeVolatileInstAddress(0x20000, 0x10000, 0x10, Addr));

  uint64_t OutBegin = 0;
  uint64_t OutEnd = 0;
  // Range ending exactly at FileOffsetEnd must be accepted.
  REQUIRE(TranslateVolatileRange(0x400000, 0x410000, 0x1000, 0x5000, 0x2000, 0x5000, OutBegin, OutEnd));
  CHECK(OutBegin == 0x401000ULL);
  CHECK(OutEnd == 0x404000ULL);

  // Out-of-bounds / inverted / wrapping ranges must be rejected.
  CHECK_FALSE(TranslateVolatileRange(0x400000, 0x410000, 0x1000, 0x5000, 0x500, 0x2000, OutBegin, OutEnd));
  CHECK_FALSE(TranslateVolatileRange(0x400000, 0x410000, 0x1000, 0x5000, 0x2000, 0x5001, OutBegin, OutEnd));
  CHECK_FALSE(TranslateVolatileRange(0x400000, 0x402000, 0x1000, 0x5000, 0x1000, 0x4000, OutBegin, OutEnd));
  CHECK_FALSE(TranslateVolatileRange(0x400000, 0x410000, 0x1000, 0x5000, 0x3000, 0x2000, OutBegin, OutEnd));
}

TEST_CASE("FormatCpuSysfsPath never overflows buffer", "[CommonParsing]") {
  // Exact size of "/sys/devices/system/cpu/cpu4294967295" is 37 bytes + 1 NUL = 38.
  char ExactBuf[38];
  std::memset(ExactBuf, 'X', sizeof(ExactBuf));
  REQUIRE(FormatCpuSysfsPath(ExactBuf, sizeof(ExactBuf), std::numeric_limits<uint32_t>::max()));
  CHECK(std::string_view(ExactBuf) == "/sys/devices/system/cpu/cpu4294967295");

  // Buffer of 37 bytes (the old buggy max_parse_size without +1) must fail cleanly instead of writing OOB.
  char TooSmall[37];
  CHECK_FALSE(FormatCpuSysfsPath(TooSmall, sizeof(TooSmall), std::numeric_limits<uint32_t>::max()));
  CHECK(FormatCpuSysfsPath(TooSmall, sizeof(TooSmall), 0));
  CHECK(std::string_view(TooSmall) == "/sys/devices/system/cpu/cpu0");
}

TEST_CASE("Wildcard::Matches avoids exponential backtracking and stack overflow", "[CommonParsing]") {
  using FEXCore::Utils::Wildcard::Matches;

  // Adversarial multi-star non-matching pattern that caused exponential O(2^N) blowup recursively.
  std::string Pattern;
  for (int i = 0; i < 30; ++i) {
    Pattern += "*a";
  }
  Pattern += "*b";
  const std::string Text(80, 'a');

  const auto Start = std::chrono::steady_clock::now();
  CHECK_FALSE(Matches(Pattern, Text));
  const auto ElapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - Start).count();
  CHECK(ElapsedMs < 500);

  // Matching long input must not overflow stack.
  const std::string LongText(20000, 'x');
  CHECK(Matches("*xxx*", LongText));
  CHECK(Matches(LongText, LongText));
  CHECK_FALSE(Matches("*xxxy", LongText));
  CHECK(Matches("*****", ""));
  CHECK(Matches("a**b**c", "a123b456c"));
}
