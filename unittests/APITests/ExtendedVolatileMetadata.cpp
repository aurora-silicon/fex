// SPDX-License-Identifier: MIT
#include <catch2/catch_all.hpp>
#include "Common/VolatileMetadata.h"

TEST_CASE("Basic - Empty") {
  const auto String = "";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.empty());
}

TEST_CASE("Basic - Empty - modules") {
  const auto String = ":::::";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.empty());
}

TEST_CASE("Basic - Single") {
  const auto String = "hl2_linux";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 1);

  REQUIRE(Result.contains("hl2_linux"));
  CHECK(Result.at("hl2_linux").ModuleTSODisabled == true);
  CHECK(Result.at("hl2_linux").VolatileInstructions.empty());
  CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty());
}

TEST_CASE("Basic - Multiple") {
  const auto String = "hl2_linux:DeckJob";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 2);

  REQUIRE(Result.contains("hl2_linux"));
  CHECK(Result.at("hl2_linux").ModuleTSODisabled == true);
  CHECK(Result.at("hl2_linux").VolatileInstructions.empty());
  CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty());

  REQUIRE(Result.contains("DeckJob"));
  CHECK(Result.at("DeckJob").ModuleTSODisabled == true);
  CHECK(Result.at("DeckJob").VolatileInstructions.empty());
  CHECK(Result.at("DeckJob").VolatileValidRanges.Empty());
}

TEST_CASE("Basic - Single plus empty") {
  const auto String = "hl2_linux:::::";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 1);
  REQUIRE(Result.contains("hl2_linux"));
  CHECK(Result.at("hl2_linux").ModuleTSODisabled == true);
  CHECK(Result.at("hl2_linux").VolatileInstructions.empty());
  CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty());
}

static inline bool ContainsRange(std::pair<uint64_t, uint64_t> Range, const std::vector<std::pair<uint64_t, uint64_t>>& ValidRanges) {
  return std::ranges::find(ValidRanges, Range) != ValidRanges.end();
}

TEST_CASE("Basic - Single - offset") {
  const auto String = "hl2_linux;0x0-0x1000";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 1);

  REQUIRE(Result.contains("hl2_linux"));
  CHECK(Result.at("hl2_linux").ModuleTSODisabled == false);
  CHECK(Result.at("hl2_linux").VolatileInstructions.empty());
  CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty() == false);

  const std::vector<std::pair<uint64_t, uint64_t>> ValidRanges = {
    {0, 0x1000},
  };

  for (auto it : Result.at("hl2_linux").VolatileValidRanges) {
    CHECK(ContainsRange(std::make_pair(it.Offset, it.End), ValidRanges));
  }
}

TEST_CASE("Basic - Single - offset x2") {
  const auto String = "hl2_linux;0x0-0x1000,0x2000-0x3000";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 1);
  REQUIRE(Result.contains("hl2_linux"));
  CHECK(Result.at("hl2_linux").ModuleTSODisabled == false);
  CHECK(Result.at("hl2_linux").VolatileInstructions.empty());
  CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty() == false);

  const std::vector<std::pair<uint64_t, uint64_t>> ValidRanges = {
    {0, 0x1000},
    {0x2000, 0x3000},
  };

  for (auto it : Result.at("hl2_linux").VolatileValidRanges) {
    CHECK(ContainsRange(std::make_pair(it.Offset, it.End), ValidRanges));
  }
}

TEST_CASE("Basic - Single - offset plus instruction") {
  const auto String = "hl2_linux;0x0-0x1000;0x1,0x2,0x3";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 1);
  REQUIRE(Result.contains("hl2_linux"));
  CHECK(Result.at("hl2_linux").ModuleTSODisabled == false);
  CHECK(Result.at("hl2_linux").VolatileInstructions.empty() == false);
  CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty() == false);

  const std::vector<std::pair<uint64_t, uint64_t>> ValidRanges = {
    {0, 0x1000},
  };

  const std::vector<uint64_t> ValidInsts = {
    1,
    2,
    3,
  };

  for (auto it : Result.at("hl2_linux").VolatileValidRanges) {
    CHECK(ContainsRange(std::make_pair(it.Offset, it.End), ValidRanges));
  }

  for (auto it : Result.at("hl2_linux").VolatileInstructions) {
    CHECK_THAT(ValidInsts, Catch::Matchers::Contains(it));
  }
}

TEST_CASE("Basic - Double - offset") {
  const auto String = "hl2_linux;0x0-0x1000:DeckJob;0x2000-0x3000";
  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(String);
  REQUIRE(Result.size() == 2);

  {
    REQUIRE(Result.contains("hl2_linux"));
    CHECK(Result.at("hl2_linux").ModuleTSODisabled == false);
    CHECK(Result.at("hl2_linux").VolatileInstructions.empty());
    CHECK(Result.at("hl2_linux").VolatileValidRanges.Empty() == false);

    const std::vector<std::pair<uint64_t, uint64_t>> ValidRanges = {
      {0, 0x1000},
    };

    for (auto it : Result.at("hl2_linux").VolatileValidRanges) {
      CHECK(ContainsRange(std::make_pair(it.Offset, it.End), ValidRanges));
    }
  }

  {
    REQUIRE(Result.contains("DeckJob"));
    CHECK(Result.at("DeckJob").ModuleTSODisabled == false);
    CHECK(Result.at("DeckJob").VolatileInstructions.empty());
    CHECK(Result.at("DeckJob").VolatileValidRanges.Empty() == false);

    const std::vector<std::pair<uint64_t, uint64_t>> ValidRanges = {
      {0x2000, 0x3000},
    };

    for (auto it : Result.at("DeckJob").VolatileValidRanges) {
      CHECK(ContainsRange(std::make_pair(it.Offset, it.End), ValidRanges));
    }
  }
}

TEST_CASE("Bounds - Non-NUL-terminated slice and malformed descriptors") {
  // Slice ends before "FFFF": must parse [0x0, 0x1000) and [0x42], not read past string_view end.
  const std::string Backing = "mod;0x0-0x1000;0x42FFFF";
  const std::string_view Slice(Backing.data(), Backing.size() - 4); // "mod;0x0-0x1000;0x42"

  const auto Result = FEX::VolatileMetadata::ParseExtendedVolatileMetadata(Slice);
  REQUIRE(Result.size() == 1);
  REQUIRE(Result.contains("mod"));
  CHECK(Result.at("mod").ModuleTSODisabled == false);

  std::vector<std::pair<uint64_t, uint64_t>> GotRanges;
  for (auto it : Result.at("mod").VolatileValidRanges) {
    GotRanges.emplace_back(it.Offset, it.End);
  }
  REQUIRE(GotRanges.size() == 1);
  CHECK(GotRanges[0] == std::make_pair<uint64_t, uint64_t>(0x0, 0x1000));

  REQUIRE(Result.at("mod").VolatileInstructions.size() == 1);
  CHECK(Result.at("mod").VolatileInstructions.contains(0x42));

  // Malformed range (missing '-', inverted range, bad hex) must be ignored safely without OOB read.
  const auto Malformed = FEX::VolatileMetadata::ParseExtendedVolatileMetadata("badmod;0x1000,0x2000-0x1000,0x3000-0x4000;xyz,0x10");
  REQUIRE(Malformed.contains("badmod"));
  std::vector<std::pair<uint64_t, uint64_t>> GoodRanges;
  for (auto it : Malformed.at("badmod").VolatileValidRanges) {
    GoodRanges.emplace_back(it.Offset, it.End);
  }
  REQUIRE(GoodRanges.size() == 1);
  CHECK(GoodRanges[0] == std::make_pair<uint64_t, uint64_t>(0x3000, 0x4000));
  REQUIRE(Malformed.at("badmod").VolatileInstructions.size() == 1);
  CHECK(Malformed.at("badmod").VolatileInstructions.contains(0x10));
}

TEST_CASE("ApplyFEXExtendedVolatileMetadata handles overflow and FileOffsetEnd boundary") {
  FEX::VolatileMetadata::ExtendedVolatileMetadata Meta {};
  Meta.ModuleTSODisabled = false;
  Meta.VolatileInstructions.insert(0x100);
  // Overflowing offset that wraps Base + Offset below EndAddress on naive addition.
  Meta.VolatileInstructions.insert(~0ULL - 0x8000ULL);
  Meta.VolatileValidRanges.Insert({0x1000, 0x4000});

  fextl::set<uint64_t> OutInsts;
  FEXCore::IntervalList<uint64_t> OutRanges;
  FEX::VolatileMetadata::ApplyFEXExtendedVolatileMetadata(Meta, OutInsts, OutRanges, 0x10000, 0x20000, 0x1000, 0x4000);

  // Only valid 0x100 instruction is kept, and the valid range ending at FileOffsetEnd is still applied.
  CHECK(OutInsts.size() == 1);
  CHECK(OutInsts.contains(0x10100));

  std::vector<std::pair<uint64_t, uint64_t>> Ranges;
  for (auto it : OutRanges) {
    Ranges.emplace_back(it.Offset, it.End);
  }
  REQUIRE(Ranges.size() == 1);
  CHECK(Ranges[0] == std::make_pair<uint64_t, uint64_t>(0x10000, 0x13000));
}
