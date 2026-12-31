// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/fextl/vector.h>

#include <array>
#include <cstdint>

namespace FEXCore::CPU {

// Decides which blocks of a multiblock start with FEAT_AFP already enabled, when it is enabled on demand (LazyAFP).
//
// Without this, the first floating-point operation of a loop checks CpuStateFrame::AFPActive in every iteration. A block in
// EnsuredAtEntry has no check of its own. Instead every jump to it must make sure of it, see Arm64JITCore::EnsureAFPForTarget.
// That code generation tracks the real state, so a wrong guess in ClassifyLazyAFP costs a check and is never incorrect.
//
// A check only moves to the end of a block if every way on from there needs it, or behind a conditional jump, to the path that
// falls through. So no path gets more checks than before.
struct LazyAFPAnalysis {
  enum class Effect : uint8_t {
    None,
    Needs,    ///< Needs AFP and leaves it enabled
    Disables, ///< Calls out of the JIT, which disables AFP
  };

  // Packed into IROp_CodeBlock::LazyAFPEffect by RegisterAllocationPass:
  //   bits [1:0]: First non-None Effect
  //   bits [3:2]: Last  non-None Effect
  //   bit  7:     1 when populated by RA (0 falls back to scanning ops)
  static constexpr uint8_t PopulatedBit = 0x80U;

  static constexpr uint8_t PackBlockEffect(uint8_t First, uint8_t Last) {
    return static_cast<uint8_t>(PopulatedBit | (First & 3U) | ((Last & 3U) << 2));
  }

  struct BlockInfo {
    Effect First;
    Effect Last;
    bool CanAssume;
    bool NeededAtEntry;
    bool NeededAtExit;
    bool HasFallthrough;
    uint16_t NumSuccs;
    uint32_t SuccBegin; ///< When HasFallthrough is true, the last successor is the fallthrough target
  };

  fextl::vector<uint8_t> EnsuredAtEntry;
  fextl::vector<BlockInfo> Blocks;
  fextl::vector<uint32_t> SuccTargets;
};

constexpr LazyAFPAnalysis::Effect ClassifyLazyAFP(IR::IROps Op) {
  using namespace FEXCore::IR;
  switch (Op) {
  case OP_FCMP:
  case OP_FLOAT_F64TOIWITHMODE:
  case OP_FLOAT_FTOF:
  case OP_FLOAT_FROMGPR_S:
  case OP_PUSHROUNDINGMODE:
  case OP_VBFCVTN:
  case OP_VBFCVTN2:
  case OP_VECTOR_F64TOI32:
  case OP_VECTOR_FTOF:
  case OP_VECTOR_FTOFINTERLEAVED:
  case OP_VECTOR_FTOI:
  case OP_VECTOR_FTOISIZED:
  case OP_VECTOR_STOF:
  case OP_VFABS:
  case OP_VFADD:
  case OP_VFADDP:
  case OP_VFADDSCALARINSERT:
  case OP_VFADDV:
  case OP_VFCADD:
  case OP_VFCMPEQ:
  case OP_VFCMPGT:
  case OP_VFCMPLE:
  case OP_VFCMPLT:
  case OP_VFCMPNEQ:
  case OP_VFCMPORD:
  case OP_VFCMPSCALARINSERT:
  case OP_VFCMPUNO:
  case OP_VFCVTL2:
  case OP_VFCVTN2:
  case OP_VFDIV:
  case OP_VFDIVSCALARINSERT:
  case OP_VFMAX:
  case OP_VFMAXSCALARINSERT:
  case OP_VFMIN:
  case OP_VFMINSCALARINSERT:
  case OP_VFMLA:
  case OP_VFMLAELEMENT:
  case OP_VFMLASCALARINSERT:
  case OP_VFMLS:
  case OP_VFMLSELEMENT:
  case OP_VFMLSSCALARINSERT:
  case OP_VFMUL:
  case OP_VFMULELEMENT:
  case OP_VFMULSCALARINSERT:
  case OP_VFNEG:
  case OP_VFNMLA:
  case OP_VFNMLAELEMENT:
  case OP_VFNMLASCALARINSERT:
  case OP_VFNMLS:
  case OP_VFNMLSELEMENT:
  case OP_VFNMLSSCALARINSERT:
  case OP_VFRECP:
  case OP_VFRECPPRECISION:
  case OP_VFRECPSCALARINSERT:
  case OP_VFRSQRT:
  case OP_VFRSQRTPRECISION:
  case OP_VFRSQRTSCALARINSERT:
  case OP_VFSQRT:
  case OP_VFSQRTSCALARINSERT:
  case OP_VFSUB:
  case OP_VFSUBSCALARINSERT:
  case OP_VFTOFSCALARINSERT:
  case OP_VFTOISCALARINSERT:
  case OP_VSTOFGPRINSERT:
  case OP_VSTOFVECTORINSERT: return LazyAFPAnalysis::Effect::Needs;
  // The widening helpers use integer bit operations and preserve the JIT's FPCR and AFPActive.
  // Keep this in sync with ClobbersAFP in Op_Unhandled. Narrowing can still call out.
  case OP_F80CVTTO:
  case OP_F80CVTTOINT: return LazyAFPAnalysis::Effect::None;
  // RNDR/RNDRRS leave FPCR alone. The integer software fallback also skips
  // the FPCR spill and refill in Op_RDRAND, preserving AFPActive on both paths.
  case OP_RDRAND: return LazyAFPAnalysis::Effect::None;
  case OP_BREAK:
  case OP_CALLBACKRETURN:
  case OP_CPUID:
  case OP_EXITFUNCTION:
  case OP_F64ATAN:
  case OP_F64COS:
  case OP_F64F2XM1:
  case OP_F64FPREM:
  case OP_F64FPREM1:
  case OP_F64FYL2X:
  case OP_F64FYL2XP1:
  case OP_F64SCALE:
  case OP_F64SIN:
  case OP_F64SINCOS:
  case OP_F64TAN:
  case OP_F80ADD:
  case OP_F80ATAN:
  case OP_F80BCDLOAD:
  case OP_F80BCDSTORE:
  case OP_F80CMP:
  case OP_F80COS:
  case OP_F80CVT:
  case OP_F80CVTINT:
  case OP_F80DIV:
  case OP_F80F2XM1:
  case OP_F80FPREM:
  case OP_F80FPREM1:
  case OP_F80FYL2X:
  case OP_F80FYL2XP1:
  case OP_F80MUL:
  case OP_F80ROUND:
  case OP_F80SCALE:
  case OP_F80SIN:
  case OP_F80SINCOS:
  case OP_F80SQRT:
  case OP_F80SUB:
  case OP_F80TAN:
  case OP_F80XTRACT_EXP:
  case OP_F80XTRACT_SIG:
  case OP_MONOBACKPATCHERWRITE:
  // OP_POPROUNDINGMODE is intentionally Effect::None: it only restores FPCR saved by a dominating
  // OP_PUSHROUNDINGMODE (which calls EnsureAFPActive() before reading FPCR) and never calls out of JIT.
  case OP_PRINT:
  case OP_PRINTMSG:
  case OP_PROCESSORID:
  case OP_SYSCALL:
  case OP_THUNK:
  case OP_VPCMPESTRX:
  case OP_VPCMPISTRX:
  case OP_XGETBV: return LazyAFPAnalysis::Effect::Disables;
  default: return LazyAFPAnalysis::Effect::None;
  }
}

// The effects of all ops, and whether an op ends a block with a jump.
struct LazyAFPOp {
  LazyAFPAnalysis::Effect Effect;
  bool IsJump;
};

inline constexpr auto LazyAFPOps = [] {
  std::array<LazyAFPOp, IR::OP_LAST + 1> Ret {};
  for (size_t Op = 0; Op < Ret.size(); ++Op) {
    Ret[Op] = {.Effect = ClassifyLazyAFP(IR::IROps(Op)), .IsJump = Op == IR::OP_JUMP || Op == IR::OP_CONDJUMP || Op == IR::OP_SWITCHJUMP};
  }
  return Ret;
}();

// CanAssume(ID) is false for blocks that can be entered, or resumed, with AFP disabled.
// IsCondJumpInverted(BlockID, Jump) is true when CondJump emits FalseBlock as taken and TrueBlock as fallthrough.
template<typename F, typename InvertPred>
inline void AnalyzeLazyAFP(const IR::IRListView& IR, F&& CanAssume, InvertPred&& IsCondJumpInverted, LazyAFPAnalysis& Out) {
  using Effect = LazyAFPAnalysis::Effect;
  if (!IR.GetHeader()->HasLazyAFPOps) {
    Out.EnsuredAtEntry.clear();
    return;
  }

  const uint32_t BlockCount = IR.GetHeader()->BlockCount;
  auto& Blocks = Out.Blocks;
  Blocks.assign(BlockCount, LazyAFPAnalysis::BlockInfo {});
  Out.SuccTargets.clear();
  if (Out.SuccTargets.capacity() < BlockCount * 2) {
    Out.SuccTargets.reserve(BlockCount * 2);
  }

  auto BlockID = [&IR](IR::OrderedNodeWrapper Block) {
    return IR.GetOp<IR::IROp_CodeBlock>(Block)->ID;
  };

  bool AnyFirstNeeds = false;
  bool AnyCanAssume = false;
  for (auto [BlockNode, BlockHeader] : IR.GetBlocks()) {
    const auto* BlockOp = BlockHeader->template C<IR::IROp_CodeBlock>();
    auto& Block = Blocks[BlockOp->ID];
    Block.CanAssume = !BlockOp->EntryPoint && BlockOp->ID != 0 && CanAssume(BlockOp->ID);
    AnyCanAssume |= Block.CanAssume;
    auto RecordJump = [&](const IR::IROp_Header* ExitOp) {
      if (ExitOp->Op == IR::OP_JUMP) {
        Block.SuccBegin = static_cast<uint32_t>(Out.SuccTargets.size());
        Out.SuccTargets.push_back(BlockID(ExitOp->template C<IR::IROp_Jump>()->TargetBlock));
        Block.NumSuccs = 1;
        Block.HasFallthrough = true;
      } else if (ExitOp->Op == IR::OP_CONDJUMP) {
        const auto* Jump = ExitOp->template C<IR::IROp_CondJump>();
        const uint32_t TrueID = BlockID(Jump->TrueBlock);
        const uint32_t FalseID = BlockID(Jump->FalseBlock);
        Block.SuccBegin = static_cast<uint32_t>(Out.SuccTargets.size());
        if (TrueID == FalseID) {
          Out.SuccTargets.push_back(FalseID);
          Block.NumSuccs = 1;
        } else {
          const bool Inverted = IsCondJumpInverted(BlockOp->ID, Jump);
          Out.SuccTargets.push_back(Inverted ? FalseID : TrueID);
          Out.SuccTargets.push_back(Inverted ? TrueID : FalseID);
          Block.NumSuccs = 2;
        }
        Block.HasFallthrough = true;
      } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
        const auto* Jump = ExitOp->template C<IR::IROp_SwitchJump>();
        Block.SuccBegin = static_cast<uint32_t>(Out.SuccTargets.size());
        Out.SuccTargets.push_back(BlockID(Jump->FallbackBlock));
        for (const auto Target : IR.GetSwitchJumpTargets(Jump)) {
          Out.SuccTargets.push_back(BlockID(Target));
        }
        Block.NumSuccs = static_cast<uint16_t>(1 + Jump->Count);
        Block.HasFallthrough = false;
      }
    };

    const uint8_t Packed = BlockOp->LazyAFPEffect;
    if (Packed & LazyAFPAnalysis::PopulatedBit) {
      Block.First = static_cast<Effect>(Packed & 3U);
      Block.Last = static_cast<Effect>((Packed >> 2) & 3U);
      if (BlockOp->Last != BlockOp->Begin) {
        auto CodeLast = IR.at(BlockOp->Last);
        if (CodeLast().Header->Op == IR::OP_ENDBLOCK) {
          --CodeLast;
        }
        auto [ExitNode, ExitOp] = CodeLast();
        RecordJump(ExitOp);
      }
    } else {
      for (auto [CodeNode, IROp] : IR.GetCode(BlockNode)) {
        const auto Op = LazyAFPOps[IROp->Op];
        auto Eff = Op.Effect;
        // Packed 64/128-bit NEON fcvtzs writes all lanes without FPCR.AH/NEP dependence;
        // retain Effect::Needs for scalar-in-vector (FPCR.NEP=1) and unverified SVE256 forms.
        if (IROp->Op == IR::OP_VECTOR_FTOZS && (IROp->Size == IROp->ElementSize || IROp->Size == IR::OpSize::i256Bit)) {
          Eff = Effect::Needs;
        }
        if (Eff != Effect::None) {
          Block.First = Block.First == Effect::None ? Eff : Block.First;
          Block.Last = Eff;
        } else if (Op.IsJump) {
          RecordJump(IROp);
        }
      }
    }

    if (Block.First == Effect::Needs) {
      Block.NeededAtEntry = true;
      AnyFirstNeeds = true;
    }
  }

  // If no block is eligible to assume AFP at entry (including all single-block compilations),
  // EnsuredAtEntry is guaranteed all-zero; skip all three fixed-point passes.
  if (!AnyCanAssume) {
    Out.EnsuredAtEntry.assign(BlockCount, 0);
    return;
  }

  // Is it needed on every path from here, before anything disables it?
  // First compute the least fixed point of blocks that can reach a Needs op before anything
  // disables AFP, then compute the greatest fixed point within that reachable set. This keeps
  // hoisting across loops that eventually reach FP while ensuring exitless pure-integer cycles
  // never vacuously keep NeededAtEntry=true and hoist AFP checks onto non-FP paths.
  if (AnyFirstNeeds) {
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (uint32_t ID = BlockCount; ID-- > 0;) {
        auto& Block = Blocks[ID];
        if (Block.NeededAtEntry || Block.First != Effect::None) {
          continue;
        }
        for (uint32_t i = 0; i < Block.NumSuccs; ++i) {
          const auto& Succ = Blocks[Out.SuccTargets[Block.SuccBegin + i]];
          if (Succ.CanAssume && Succ.NeededAtEntry) {
            Block.NeededAtEntry = true;
            Changed = true;
            break;
          }
        }
      }
    }

    // Only Effect::None blocks currently marked NeededAtEntry can transition true -> false.
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (uint32_t ID = BlockCount; ID-- > 0;) {
        auto& Block = Blocks[ID];
        if (Block.First != Effect::None || !Block.NeededAtEntry) {
          continue;
        }
        bool AllNeeded = Block.NumSuccs != 0;
        for (uint32_t i = 0; i < Block.NumSuccs; ++i) {
          const auto& Succ = Blocks[Out.SuccTargets[Block.SuccBegin + i]];
          if (!Succ.CanAssume || !Succ.NeededAtEntry) {
            AllNeeded = false;
            break;
          }
        }
        if (!AllNeeded) {
          Block.NeededAtEntry = false;
          Changed = true;
        }
      }
    }

    for (uint32_t ID = 0; ID < BlockCount; ++ID) {
      auto& Block = Blocks[ID];
      if (Block.NumSuccs == 0) {
        continue;
      }
      bool AllNeeded = true;
      for (uint32_t i = 0; i < Block.NumSuccs; ++i) {
        const auto& Succ = Blocks[Out.SuccTargets[Block.SuccBegin + i]];
        if (!Succ.CanAssume || !Succ.NeededAtEntry) {
          AllNeeded = false;
          break;
        }
      }
      Block.NeededAtExit = AllNeeded;
    }
  }

  // A block can assume it if each block before it leaves it enabled, or may enable it on the way.
  Out.EnsuredAtEntry.resize(BlockCount);
  for (uint32_t ID = 0; ID < BlockCount; ++ID) {
    Out.EnsuredAtEntry[ID] = Blocks[ID].CanAssume;
  }
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (uint32_t ID = 0; ID < BlockCount; ++ID) {
      const auto& Block = Blocks[ID];
      const bool EnabledAtExit = Block.Last == Effect::None ? Out.EnsuredAtEntry[ID] != 0 : Block.Last == Effect::Needs;
      if (EnabledAtExit || Block.NeededAtExit) {
        continue;
      }
      for (uint32_t i = 0; i < Block.NumSuccs; ++i) {
        const uint32_t Succ = Out.SuccTargets[Block.SuccBegin + i];
        const bool FallsThrough = Block.HasFallthrough && (i + 1 == Block.NumSuccs);
        if (FallsThrough && Blocks[Succ].NeededAtEntry) {
          continue;
        }
        Changed |= Out.EnsuredAtEntry[Succ] != 0;
        Out.EnsuredAtEntry[Succ] = 0;
      }
    }
  }
}

template<typename F>
inline void AnalyzeLazyAFP(const IR::IRListView& IR, F&& CanAssume, LazyAFPAnalysis& Out) {
  AnalyzeLazyAFP(IR, std::forward<F>(CanAssume), [](uint32_t, const IR::IROp_CondJump*) { return false; }, Out);
}

} // namespace FEXCore::CPU
