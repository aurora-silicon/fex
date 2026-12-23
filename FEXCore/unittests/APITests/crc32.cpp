// SPDX-License-Identifier: MIT
#include <catch2/catch_all.hpp>

#include "Interface/Core/Frontend.h"
#include "Utils/crc32.h"

TEST_CASE("Simple") {
  uint32_t data = 0x41424344U;
  CHECK(FEXCore::Utils::crc32(&data, sizeof(data)) == 0xa53ea072);
}

TEST_CASE("Append") {
  uint8_t Data[200];
  for (size_t i = 0; i < sizeof(Data); ++i) {
    Data[i] = static_cast<uint8_t>(i * 37 + 11);
  }

  // Every split point, including the sizes the arm64 path handles 8, 4, 2 and 1 bytes at a time.
  const auto Whole = FEXCore::Utils::crc32(Data, sizeof(Data));
  for (size_t Split = 0; Split <= sizeof(Data); ++Split) {
    const auto A = FEXCore::Utils::crc32(Data, Split);
    const auto B = FEXCore::Utils::crc32(Data + Split, sizeof(Data) - Split);
    CHECK(FEXCore::Utils::crc32_append(A, B, sizeof(Data) - Split) == Whole);
  }
}

TEST_CASE("Short") {
  uint8_t Data[16];
  for (size_t i = 0; i < sizeof(Data); ++i) {
    Data[i] = static_cast<uint8_t>(i * 37 + 11);
  }

  // What follows after the size must not matter.
  for (size_t Size = 1; Size <= sizeof(Data); ++Size) {
    CHECK(FEXCore::Utils::crc32_short(Data, Size) == FEXCore::Utils::crc32(Data, Size));
  }
}

TEST_CASE("Range with an instruction longer than the decoder's copy") {
  // A 3-byte instruction followed by a 34-byte FEX thunk. The decoder keeps up to MAX_INST_SIZE bytes of an instruction, so the
  // thunk's InstCRC is the 0 sentinel and its CRC has to come from the guest bytes.
  uint8_t Code[37];
  for (size_t i = 0; i < sizeof(Code); ++i) {
    Code[i] = static_cast<uint8_t>(i * 29 + 3);
  }
  FEXCore::X86Tables::DecodedInst Prefix {};
  Prefix.ValidateSize = 3;
  Prefix.InstCRC = FEXCore::Utils::crc32(Code, 3);
  FEXCore::X86Tables::DecodedInst Thunk {};
  Thunk.ValidateSize = 34;
  Thunk.InstCRC = 0;

  using FEXCore::Frontend::Decoder;
  const auto Range = FEXCore::Utils::crc32_append(Decoder::InstructionCRC(Prefix, Code), Decoder::InstructionCRC(Thunk, Code + 3), 34);
  CHECK(Range == FEXCore::Utils::crc32(Code, sizeof(Code)));
}
