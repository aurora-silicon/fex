// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

#include "Interface/Core/Interpreter/Fallbacks/FallbackOpHandler.h"
#include "Interface/IR/IR.h"
#include "Common/VectorRegType.h"

namespace FEXCore::CPU {

// PCMPXSTRX control byte fields
enum class AggregationOp {
  EqualAny = 0b00,
  Ranges = 0b01,
  EqualEach = 0b10,
  EqualOrdered = 0b11,
};

enum class SourceData {
  U8,
  U16,
  S8,
  S16,
};

enum class Polarity {
  Positive,
  Negative,
  PositiveMasked,
  NegativeMasked,
};

// The dispatcher normally lowers PCMP*STR* inline. Both reference handlers return
// IntRes2 in the low bits and SF/ZF/CF/OF in NZCV order. The caller selects the
// index or mask format (imm8[6]) and clears AF and PF.
template<>
struct OpHandlers<IR::OP_VPCMPESTRX> {
  FEXCORE_PRESERVE_ALL_ATTR static uint32_t handle(uint64_t RAX, uint64_t RDX, VectorRegType LHS, VectorRegType RHS, uint16_t Control);
};

template<>
struct OpHandlers<IR::OP_VPCMPISTRX> {
  FEXCORE_PRESERVE_ALL_ATTR static uint32_t handle(VectorRegType LHS, VectorRegType RHS, uint16_t Control);
};

} // namespace FEXCore::CPU
