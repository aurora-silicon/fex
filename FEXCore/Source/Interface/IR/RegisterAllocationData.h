// SPDX-License-Identifier: MIT
#pragma once

#include "IR.h"
#include <cstdint>
#include <type_traits>

namespace FEXCore::IR {

union PhysicalRegister {
  uint8_t Raw;
  struct {
    // 32 maximum physical registers
    uint8_t Reg : 5;
    // 8 Maximum classes
    uint8_t Class : 3;
  };

  constexpr bool operator==(const PhysicalRegister& Other) const noexcept {
    return Raw == Other.Raw;
  }

  constexpr PhysicalRegister(RegClass Class, uint8_t Reg) noexcept
    : Raw(static_cast<uint8_t>((static_cast<uint8_t>(Class) << 5) | (Reg & 0x1FU))) { }

  PhysicalRegister(OrderedNodeWrapper Arg) noexcept
    : Raw(static_cast<uint8_t>(Arg.GetImmediate())) { }

  PhysicalRegister(Ref Node) noexcept
    : Raw(Node->Reg) { }

  static constexpr PhysicalRegister FromRaw(uint8_t Raw) noexcept {
    return PhysicalRegister(RawTag {}, Raw);
  }

  constexpr RegClass AsRegClass() const noexcept {
    return RegClass {static_cast<uint8_t>(Raw >> 5)};
  }

  static constexpr PhysicalRegister Invalid() noexcept {
    return PhysicalRegister(RawTag {}, 0);
  }

  constexpr bool IsInvalid() const noexcept {
    static_assert(uint8_t(RegClass::Invalid) == 0);
    return Raw == 0;
  }

private:
  struct RawTag { };
  constexpr PhysicalRegister(RawTag, uint8_t Raw_) noexcept
    : Raw(Raw_) { }
};

static_assert(sizeof(PhysicalRegister) == 1);
static_assert(std::is_trivially_copyable_v<PhysicalRegister>);
static_assert(PhysicalRegister::Invalid().IsInvalid());
static_assert(PhysicalRegister::Invalid().Raw == 0);

// Inside a loop, the last dynamic FPRs can be set aside to hold the upper halves of guest YMM registers. IROp_CodeBlock says how
// many are for each block. Accesses use FPRFixed registers directly after the static ones (16 in 64-bit mode, 8 in 32-bit mode):
// GetPinnedFPRBase() is the last dynamic FPR, GetPinnedFPRBase() + 1 the one before it, and so on.
constexpr uint32_t GetPinnedFPRBase(bool Is64BitMode) {
  return Is64BitMode ? 16 : 8;
}
constexpr uint32_t MaxPinnedFPRs = 8;

// The number of dynamic FPRs that every register layout has at least, and how many of them always stay dynamic. The latter has
// to be enough for all operands of any operation.
constexpr uint32_t MinDynamicFPRs = 14;
constexpr uint32_t MinUnpinnedFPRs = 6;
static_assert(MinUnpinnedFPRs + MaxPinnedFPRs <= MinDynamicFPRs);

} // namespace FEXCore::IR
