// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/CPUBackend.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <span>

// The instructions before the first BR or RET. The JIT puts addresses after a block's exit, and an address can look like any
// instruction.
inline std::span<const uint32_t> InstructionsUntilExit(std::span<const uint32_t> Insns) {
  // BR and RET: 1101011 0 0 x 0 11111 000000 Rn 00000
  const auto Exit = std::ranges::find_if(Insns, [](uint32_t W) { return (W & 0xFFBFFC1FU) == 0xD61F0000U; });
  REQUIRE(Exit != Insns.end());
  return Insns.first(Exit - Insns.begin());
}

inline std::span<const uint32_t> InstructionsUntilExit(const FEXCore::CPU::CPUBackend::CompiledCode& Code, uint64_t GuestRIP) {
  REQUIRE(Code.BlockBegin != nullptr);
  REQUIRE(Code.EntryPoints.contains(GuestRIP));
  const auto* Header = reinterpret_cast<const FEXCore::CPU::CPUBackend::JITCodeHeader*>(Code.BlockBegin);
  const uint8_t* EntryPtr = Code.EntryPoints.at(GuestRIP);
  const uint8_t* CodeEnd = Code.BlockBegin + Header->OffsetToBlockTail;
  REQUIRE(CodeEnd > EntryPtr);
  return InstructionsUntilExit({reinterpret_cast<const uint32_t*>(EntryPtr), static_cast<size_t>(CodeEnd - EntryPtr) / 4});
}
