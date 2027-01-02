// SPDX-License-Identifier: MIT
#include <FEXCore/Core/CoreState.h>

#include "Interface/Core/Interpreter/InterpreterOps.h"
#include "Interface/Core/Interpreter/Fallbacks/F80Fallbacks.h"
#include "Interface/Core/Interpreter/Fallbacks/VectorFallbacks.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace FEXCore::CPU {

namespace {
  struct CompactFallbackEntry {
    uint8_t ABI;
    uint8_t Index;
  };

  constexpr uint8_t kFallbackNone = 0xFF;
  constexpr uint8_t kFallbackSizeDispatched = 0xFE;

  static_assert(static_cast<uint32_t>(FABI_UNKNOWN) < kFallbackSizeDispatched, "FallbackABI fits in uint8_t");
  static_assert(static_cast<uint32_t>(Core::OPINDEX_MAX) < kFallbackSizeDispatched, "FallbackHandlerIndex fits in uint8_t");

  constexpr std::pair<IR::IROps, CompactFallbackEntry> kFallbackEntries[] = {
    // Size-dispatched F80 ops
    {IR::OP_F80CVTTO, {0, kFallbackSizeDispatched}},
    {IR::OP_F80CVT, {0, kFallbackSizeDispatched}},
    {IR::OP_F80CVTINT, {0, kFallbackSizeDispatched}},
    {IR::OP_F80CVTTOINT, {0, kFallbackSizeDispatched}},

    // Compare
    {IR::OP_F80CMP, {static_cast<uint8_t>(FABI_I64_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80CMP)}},

    // Unary F80
    {IR::OP_F80ROUND, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80ROUND)}},
    {IR::OP_F80F2XM1, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80F2XM1)}},
    {IR::OP_F80TAN, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80TAN)}},
    {IR::OP_F80SQRT, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80SQRT)}},
    {IR::OP_F80SIN, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80SIN)}},
    {IR::OP_F80COS, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80COS)}},
    {IR::OP_F80SINCOS, {static_cast<uint8_t>(FABI_F80x2_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80SINCOS)}},
    {IR::OP_F80XTRACT_EXP, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80XTRACT_EXP)}},
    {IR::OP_F80XTRACT_SIG, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80XTRACT_SIG)}},
    {IR::OP_F80BCDSTORE, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80BCDSTORE)}},
    {IR::OP_F80BCDLOAD, {static_cast<uint8_t>(FABI_F80_I16_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80BCDLOAD)}},

    // Binary F80
    {IR::OP_F80ADD, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80ADD)}},
    {IR::OP_F80SUB, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80SUB)}},
    {IR::OP_F80MUL, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80MUL)}},
    {IR::OP_F80DIV, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80DIV)}},
    {IR::OP_F80FYL2X, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80FYL2X)}},
    {IR::OP_F80FYL2XP1, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80FYL2XP1)}},
    {IR::OP_F80ATAN, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80ATAN)}},
    {IR::OP_F80FPREM1, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80FPREM1)}},
    {IR::OP_F80FPREM, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80FPREM)}},
    {IR::OP_F80SCALE, {static_cast<uint8_t>(FABI_F80_I16_F80_F80_PTR), static_cast<uint8_t>(Core::OPINDEX_F80SCALE)}},

    // Double Precision Unary
    {IR::OP_F64F2XM1, {static_cast<uint8_t>(FABI_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64F2XM1)}},
    {IR::OP_F64TAN, {static_cast<uint8_t>(FABI_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64TAN)}},
    {IR::OP_F64SIN, {static_cast<uint8_t>(FABI_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64SIN)}},
    {IR::OP_F64COS, {static_cast<uint8_t>(FABI_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64COS)}},
    {IR::OP_F64SINCOS, {static_cast<uint8_t>(FABI_F64x2_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64SINCOS)}},

    // Double Precision Binary
    {IR::OP_F64FYL2X, {static_cast<uint8_t>(FABI_F64_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64FYL2X)}},
    {IR::OP_F64FYL2XP1, {static_cast<uint8_t>(FABI_F64_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64FYL2XP1)}},
    {IR::OP_F64ATAN, {static_cast<uint8_t>(FABI_F64_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64ATAN)}},
    {IR::OP_F64FPREM1, {static_cast<uint8_t>(FABI_F64_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64FPREM1)}},
    {IR::OP_F64FPREM, {static_cast<uint8_t>(FABI_F64_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64FPREM)}},
    {IR::OP_F64SCALE, {static_cast<uint8_t>(FABI_F64_F64_F64_PTR), static_cast<uint8_t>(Core::OPINDEX_F64SCALE)}},

    // SSE4.2 Fallbacks
    {IR::OP_VPCMPESTRX, {static_cast<uint8_t>(FABI_I32_I64_I64_V128_V128_I16), static_cast<uint8_t>(Core::OPINDEX_VPCMPESTRX)}},
    {IR::OP_VPCMPISTRX, {static_cast<uint8_t>(FABI_I32_V128_V128_I16), static_cast<uint8_t>(Core::OPINDEX_VPCMPISTRX)}},
  };

  consteval uint32_t ComputeMinFallbackOp() {
    uint32_t MinOp = static_cast<uint32_t>(kFallbackEntries[0].first);
    for (const auto& [Op, _] : kFallbackEntries) {
      MinOp = std::min(MinOp, static_cast<uint32_t>(Op));
    }
    return MinOp;
  }

  consteval uint32_t ComputeMaxFallbackOp() {
    uint32_t MaxOp = static_cast<uint32_t>(kFallbackEntries[0].first);
    for (const auto& [Op, _] : kFallbackEntries) {
      MaxOp = std::max(MaxOp, static_cast<uint32_t>(Op));
    }
    return MaxOp;
  }

  constexpr uint32_t kMinFallbackOp = ComputeMinFallbackOp();
  constexpr uint32_t kFallbackTableSize = ComputeMaxFallbackOp() - kMinFallbackOp + 1;

  consteval std::array<CompactFallbackEntry, kFallbackTableSize> BuildFallbackTable() {
    std::array<CompactFallbackEntry, kFallbackTableSize> Table {};
    for (auto& Slot : Table) {
      Slot = {0, kFallbackNone};
    }
    for (const auto& [Op, Entry] : kFallbackEntries) {
      Table[static_cast<uint32_t>(Op) - kMinFallbackOp] = Entry;
    }
    return Table;
  }

  constexpr auto kFallbackTable = BuildFallbackTable();

  [[gnu::noinline, gnu::cold]] static bool LogUnhandledFallbackSize(IR::OpSize OpSize) {
    LogMan::Msg::DFmt("Unhandled size: {}", OpSize);
    return false;
  }
} // namespace

void InterpreterOps::FillFallbackIndexPointers(Core::FallbackABIInfo* Info, uint64_t* ABIHandlers) {
  Info[Core::OPINDEX_F80CVTTO_4] = {ABIHandlers[FABI_F80_I16_F32_PTR],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTTO>::handle4)};
  Info[Core::OPINDEX_F80CVTTO_8] = {ABIHandlers[FABI_F80_I16_F64_PTR],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTTO>::handle8)};
  Info[Core::OPINDEX_F80CVT_4] = {ABIHandlers[FABI_F32_I16_F80_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVT>::handle4)};
  Info[Core::OPINDEX_F80CVT_8] = {ABIHandlers[FABI_F64_I16_F80_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVT>::handle8)};
  Info[Core::OPINDEX_F80CVTINT_2] = {ABIHandlers[FABI_I16_I16_F80_PTR],
                                     reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTINT>::handle2)};
  Info[Core::OPINDEX_F80CVTINT_4] = {ABIHandlers[FABI_I32_I16_F80_PTR],
                                     reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTINT>::handle4)};
  Info[Core::OPINDEX_F80CVTINT_8] = {ABIHandlers[FABI_I64_I16_F80_PTR],
                                     reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTINT>::handle8)};
  Info[Core::OPINDEX_F80CVTINT_TRUNC2] = {ABIHandlers[FABI_I16_I16_F80_PTR],
                                          reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTINT>::handle2t)};
  Info[Core::OPINDEX_F80CVTINT_TRUNC4] = {ABIHandlers[FABI_I32_I16_F80_PTR],
                                          reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTINT>::handle4t)};
  Info[Core::OPINDEX_F80CVTINT_TRUNC8] = {ABIHandlers[FABI_I64_I16_F80_PTR],
                                          reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTINT>::handle8t)};
  Info[Core::OPINDEX_F80CMP] = {ABIHandlers[FABI_I64_I16_F80_F80_PTR],
                                reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CMP>::handle)};
  Info[Core::OPINDEX_F80CVTTOINT_2] = {ABIHandlers[FABI_F80_I16_I16_PTR],
                                       reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTTOINT>::handle2)};
  Info[Core::OPINDEX_F80CVTTOINT_4] = {ABIHandlers[FABI_F80_I16_I32_PTR],
                                       reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80CVTTOINT>::handle4)};

  // Unary
  Info[Core::OPINDEX_F80ROUND] = {ABIHandlers[FABI_F80_I16_F80_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80ROUND>::handle)};
  Info[Core::OPINDEX_F80F2XM1] = {ABIHandlers[FABI_F80_I16_F80_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80F2XM1>::handle)};
  Info[Core::OPINDEX_F80TAN] = {ABIHandlers[FABI_F80_I16_F80_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80TAN>::handle)};
  Info[Core::OPINDEX_F80SQRT] = {ABIHandlers[FABI_F80_I16_F80_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80SQRT>::handle)};
  Info[Core::OPINDEX_F80SIN] = {ABIHandlers[FABI_F80_I16_F80_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80SIN>::handle)};
  Info[Core::OPINDEX_F80COS] = {ABIHandlers[FABI_F80_I16_F80_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80COS>::handle)};
  Info[Core::OPINDEX_F80SINCOS] = {ABIHandlers[FABI_F80x2_I16_F80_PTR],
                                   reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80SINCOS>::handle)};
  Info[Core::OPINDEX_F80XTRACT_EXP] = {ABIHandlers[FABI_F80_I16_F80_PTR],
                                       reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80XTRACT_EXP>::handle)};
  Info[Core::OPINDEX_F80XTRACT_SIG] = {ABIHandlers[FABI_F80_I16_F80_PTR],
                                       reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80XTRACT_SIG>::handle)};
  Info[Core::OPINDEX_F80BCDSTORE] = {ABIHandlers[FABI_F80_I16_F80_PTR],
                                     reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80BCDSTORE>::handle)};
  Info[Core::OPINDEX_F80BCDLOAD] = {ABIHandlers[FABI_F80_I16_F80_PTR],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80BCDLOAD>::handle)};

  // Binary
  Info[Core::OPINDEX_F80ADD] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80ADD>::handle)};
  Info[Core::OPINDEX_F80SUB] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80SUB>::handle)};
  Info[Core::OPINDEX_F80MUL] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80MUL>::handle)};
  Info[Core::OPINDEX_F80DIV] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80DIV>::handle)};
  Info[Core::OPINDEX_F80FYL2X] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80FYL2X>::handle)};
  Info[Core::OPINDEX_F80FYL2XP1] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80FYL2XP1>::handle)};
  Info[Core::OPINDEX_F80ATAN] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                 reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80ATAN>::handle)};
  Info[Core::OPINDEX_F80FPREM1] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                   reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80FPREM1>::handle)};
  Info[Core::OPINDEX_F80FPREM] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80FPREM>::handle)};
  Info[Core::OPINDEX_F80SCALE] = {ABIHandlers[FABI_F80_I16_F80_F80_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F80SCALE>::handle)};

  // Double Precision Unary
  Info[Core::OPINDEX_F64SIN] = {ABIHandlers[FABI_F64_F64_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64SIN>::handle)};
  Info[Core::OPINDEX_F64COS] = {ABIHandlers[FABI_F64_F64_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64COS>::handle)};
  Info[Core::OPINDEX_F64SINCOS] = {ABIHandlers[FABI_F64x2_F64_PTR],
                                   reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64SINCOS>::handle)};
  Info[Core::OPINDEX_F64TAN] = {ABIHandlers[FABI_F64_F64_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64TAN>::handle)};
  Info[Core::OPINDEX_F64F2XM1] = {ABIHandlers[FABI_F64_F64_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64F2XM1>::handle)};

  // Double Precision Binary
  Info[Core::OPINDEX_F64ATAN] = {ABIHandlers[FABI_F64_F64_F64_PTR], reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64ATAN>::handle)};
  Info[Core::OPINDEX_F64FPREM] = {ABIHandlers[FABI_F64_F64_F64_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64FPREM>::handle)};
  Info[Core::OPINDEX_F64FPREM1] = {ABIHandlers[FABI_F64_F64_F64_PTR],
                                   reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64FPREM1>::handle)};
  Info[Core::OPINDEX_F64FYL2X] = {ABIHandlers[FABI_F64_F64_F64_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64FYL2X>::handle)};
  Info[Core::OPINDEX_F64FYL2XP1] = {ABIHandlers[FABI_F64_F64_F64_PTR],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64FYL2XP1>::handle)};
  Info[Core::OPINDEX_F64SCALE] = {ABIHandlers[FABI_F64_F64_F64_PTR],
                                  reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_F64SCALE>::handle)};

  // SSE4.2 string instructions
  // NOTE: Currently unused. See VectorFallbacks.h.
  Info[Core::OPINDEX_VPCMPESTRX] = {ABIHandlers[FABI_I32_I64_I64_V128_V128_I16],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_VPCMPESTRX>::handle)};
  Info[Core::OPINDEX_VPCMPISTRX] = {ABIHandlers[FABI_I32_V128_V128_I16],
                                    reinterpret_cast<uint64_t>(&FEXCore::CPU::OpHandlers<IR::OP_VPCMPISTRX>::handle)};
}

bool InterpreterOps::GetFallbackHandler(const IR::IROp_Header* IROp, FallbackInfo* Info) {
  const uint32_t Offset = static_cast<uint32_t>(IROp->Op) - kMinFallbackOp;
  if (Offset >= kFallbackTableSize) {
    return false;
  }

  const CompactFallbackEntry Entry = kFallbackTable[Offset];
  if (Entry.Index < kFallbackSizeDispatched) [[likely]] {
    *Info = {static_cast<FallbackABI>(Entry.ABI), static_cast<Core::FallbackHandlerIndex>(Entry.Index)};
    return true;
  }

  if (Entry.Index == kFallbackNone) {
    return false;
  }

  const auto OpSize = IROp->Size;
  switch (IROp->Op) {
  case IR::OP_F80CVTTO: {
    const auto Op = IROp->C<IR::IROp_F80CVTTo>();
    switch (Op->SrcSize) {
    case IR::OpSize::i32Bit: *Info = {FABI_F80_I16_F32_PTR, Core::OPINDEX_F80CVTTO_4}; return true;
    case IR::OpSize::i64Bit: *Info = {FABI_F80_I16_F64_PTR, Core::OPINDEX_F80CVTTO_8}; return true;
    default: return LogUnhandledFallbackSize(OpSize);
    }
  }
  case IR::OP_F80CVT: {
    switch (OpSize) {
    case IR::OpSize::i32Bit: *Info = {FABI_F32_I16_F80_PTR, Core::OPINDEX_F80CVT_4}; return true;
    case IR::OpSize::i64Bit: *Info = {FABI_F64_I16_F80_PTR, Core::OPINDEX_F80CVT_8}; return true;
    default: return LogUnhandledFallbackSize(OpSize);
    }
  }
  case IR::OP_F80CVTINT: {
    const auto Op = IROp->C<IR::IROp_F80CVTInt>();
    switch (OpSize) {
    case IR::OpSize::i16Bit:
      *Info = {FABI_I16_I16_F80_PTR, Op->Truncate ? Core::OPINDEX_F80CVTINT_TRUNC2 : Core::OPINDEX_F80CVTINT_2};
      return true;
    case IR::OpSize::i32Bit:
      *Info = {FABI_I32_I16_F80_PTR, Op->Truncate ? Core::OPINDEX_F80CVTINT_TRUNC4 : Core::OPINDEX_F80CVTINT_4};
      return true;
    case IR::OpSize::i64Bit:
      *Info = {FABI_I64_I16_F80_PTR, Op->Truncate ? Core::OPINDEX_F80CVTINT_TRUNC8 : Core::OPINDEX_F80CVTINT_8};
      return true;
    default: return LogUnhandledFallbackSize(OpSize);
    }
  }
  case IR::OP_F80CVTTOINT: {
    const auto Op = IROp->C<IR::IROp_F80CVTToInt>();
    switch (Op->SrcSize) {
    case IR::OpSize::i16Bit: *Info = {FABI_F80_I16_I16_PTR, Core::OPINDEX_F80CVTTOINT_2}; return true;
    case IR::OpSize::i32Bit: *Info = {FABI_F80_I16_I32_PTR, Core::OPINDEX_F80CVTTOINT_4}; return true;
    default: return LogUnhandledFallbackSize(OpSize);
    }
  }
  default: return false;
  }
}


} // namespace FEXCore::CPU
