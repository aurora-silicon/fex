// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Folds constant operands on ARM64 LSE atomic ops (Sub->Add, And->CLR, zero->InlineConstant)
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>

#include <algorithm>
#include <cstdint>

namespace FEXCore::IR {

namespace {

constexpr uint64_t SizeMask(OpSize Size) {
  switch (Size) {
  case OpSize::i8Bit: return 0xFFULL;
  case OpSize::i16Bit: return 0xFFFFULL;
  case OpSize::i32Bit: return 0xFFFFFFFFULL;
  case OpSize::i64Bit: return ~0ULL;
  default: return ~0ULL;
  }
}

uint32_t EstimateLoadConstantCost64(uint64_t Value) {
  if (Value == 0) {
    return 1;
  }
  uint32_t NonZeroChunks = 0;
  uint32_t NonAllOnesChunks = 0;
  for (unsigned Shift = 0; Shift < 64; Shift += 16) {
    const uint16_t Chunk = static_cast<uint16_t>((Value >> Shift) & 0xFFFFU);
    if (Chunk != 0) {
      ++NonZeroChunks;
    }
    if (Chunk != 0xFFFFU) {
      ++NonAllOnesChunks;
    }
  }
  uint32_t Cost = std::min(NonZeroChunks, NonAllOnesChunks);
  if (Cost <= 1) {
    return 1;
  }
  if (ARMEmitter::Emitter::IsImmLogical(Value, 64)) {
    return 1;
  }
  return Cost;
}

// Choose the cheapest 64-bit representation whose low bits match Value at Size.
uint64_t PickCheapestConstRepr(uint64_t Value, OpSize Size, uint32_t& OutCost) {
  const uint64_t Masked = Value & SizeMask(Size);
  if (Size == OpSize::i32Bit) {
    const uint64_t SignExt = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Masked)));
    const uint32_t ZeroCost = EstimateLoadConstantCost64(Masked);
    const uint32_t SignCost = EstimateLoadConstantCost64(SignExt);
    if (SignCost < ZeroCost) {
      OutCost = SignCost;
      return SignExt;
    }
    OutCost = ZeroCost;
    return Masked;
  }
  OutCost = EstimateLoadConstantCost64(Masked);
  return Masked;
}

class AtomicConstantFoldPass final : public Pass {
public:
  void Run(IREmitter* IREmit) override {
    FEXCORE_PROFILE_SCOPED("PassManager::AtomicConstantFold");

    auto CurrentIR = IREmit->ViewIR();
    if (!CurrentIR.GetHeader()->HasAtomicFetch) {
      return;
    }

    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      IREmit->SetCurrentCodeBlock(BlockNode);

      for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
        const auto OpCode = IROp->Op;
        if (OpCode != OP_ATOMICFETCHSUB && OpCode != OP_ATOMICFETCHAND && OpCode != OP_ATOMICFETCHADD && OpCode != OP_ATOMICFETCHCLR &&
            OpCode != OP_ATOMICFETCHOR && OpCode != OP_ATOMICFETCHXOR && OpCode != OP_ATOMICSWAP) {
          continue;
        }

        const OpSize Size = IROp->Size;
        if (Size != OpSize::i8Bit && Size != OpSize::i16Bit && Size != OpSize::i32Bit && Size != OpSize::i64Bit) {
          continue;
        }

        auto* ValNode = CurrentIR.GetNode(IROp->Args[0]);
        auto* ValHeader = CurrentIR.GetOp<IROp_Header>(ValNode);
        if (ValHeader->Op != OP_CONSTANT) {
          continue;
        }

        const uint64_t OrigConst = ValHeader->C<IROp_Constant>()->Constant;
        const uint64_t Mask = SizeMask(Size);
        const bool SingleUse = ValNode->GetUses() == 1;

        if (OpCode == OP_ATOMICFETCHSUB || OpCode == OP_ATOMICFETCHAND) {
          const bool IsSub = (OpCode == OP_ATOMICFETCHSUB);
          const uint64_t TransformedLow = IsSub ? ((0ULL - OrigConst) & Mask) : ((~OrigConst) & Mask);
          const IROps NewOp = IsSub ? OP_ATOMICFETCHADD : OP_ATOMICFETCHCLR;

          if (TransformedLow == 0) {
            // AtomicFetchSub(0) -> AtomicFetchAdd(zr) and AtomicFetchAnd(~0) -> AtomicFetchCLR(zr).
            // Always saves neg/mvn (1 inst), plus constant materialization when single-use.
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Zero = IREmit->_InlineConstant(0);
            IROp->Op = NewOp;
            IREmit->ReplaceNodeArgument(CodeNode, 0, Zero);
            if (ValNode->GetUses() == 0) {
              IREmit->Remove(ValNode);
            }
            continue;
          }

          if (!SingleUse) {
            // Original constant stays live for another user; replacing neg/mvn with a new mov is break-even.
            continue;
          }

          const uint32_t OldCost = EstimateLoadConstantCost64(OrigConst) + 1;
          uint32_t NewCost = 0;
          const uint64_t NewConst = PickCheapestConstRepr(TransformedLow, Size, NewCost);
          if (NewCost < OldCost) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewConstNode = IREmit->_Constant(NewConst);
            IROp->Op = NewOp;
            IREmit->ReplaceNodeArgument(CodeNode, 0, NewConstNode);
            if (ValNode->GetUses() == 0) {
              IREmit->Remove(ValNode);
            }
          }
        } else {
          // AtomicFetch{Add,CLR,Or,Xor} / AtomicSwap with an effective zero constant can use wzr/xzr directly.
          if ((OrigConst & Mask) == 0) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Zero = IREmit->_InlineConstant(0);
            IREmit->ReplaceNodeArgument(CodeNode, 0, Zero);
            if (ValNode->GetUses() == 0) {
              IREmit->Remove(ValNode);
            }
          }
        }
      }
    }
  }
};

} // namespace

fextl::unique_ptr<Pass> CreateAtomicConstantFoldPass() {
  return fextl::make_unique<AtomicConstantFoldPass>();
}

} // namespace FEXCore::IR
