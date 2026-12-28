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
#include "Interface/IR/RegisterAllocationData.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace FEXCore::IR {

namespace {

  static_assert(sizeof(IROp_AtomicFetchAnd) == sizeof(IROp_AtomicFetchCLR) &&
                offsetof(IROp_AtomicFetchAnd, Value) == offsetof(IROp_AtomicFetchCLR, Value) &&
                offsetof(IROp_AtomicFetchAnd, Addr) == offsetof(IROp_AtomicFetchCLR, Addr));
  static_assert(sizeof(IROp_AtomicFetchSub) == sizeof(IROp_AtomicFetchAdd) &&
                offsetof(IROp_AtomicFetchSub, Value) == offsetof(IROp_AtomicFetchAdd, Value) &&
                offsetof(IROp_AtomicFetchSub, Addr) == offsetof(IROp_AtomicFetchAdd, Addr));

  constexpr size_t MaxSRAGPRs = 16;
  constexpr uint32_t MaxAlgebraicFoldDist = 32;
  constexpr uint32_t MaxNonSRAAlgebraicFoldDist = 8;

  constexpr uint64_t SizeMask(OpSize Size) {
    switch (Size) {
    case OpSize::i8Bit: return 0xFFULL;
    case OpSize::i16Bit: return 0xFFFFULL;
    case OpSize::i32Bit: return 0xFFFFFFFFULL;
    case OpSize::i64Bit: return ~0ULL;
    default: return ~0ULL;
    }
  }

  constexpr OpSize SmallestOpSizeForBits(uint32_t Bits) {
    if (Bits <= 8) {
      return OpSize::i8Bit;
    }
    if (Bits <= 16) {
      return OpSize::i16Bit;
    }
    if (Bits <= 32) {
      return OpSize::i32Bit;
    }
    return OpSize::i64Bit;
  }

  // Matches Arm64Emitter::LoadConstant(i64Bit, ..., NOPAD), which narrows to 32-bit
  // movz/movn/orr whenever the upper 32 bits are zero.
  uint32_t EstimateLoadConstantCost64(uint64_t Value) {
    if (Value == 0) {
      return 1;
    }
    const bool Is32Bit = (Value >> 32) == 0;
    const unsigned UpperBound = Is32Bit ? 2U : 4U;
    uint32_t NonZeroChunks = 0;
    uint32_t NonAllOnesChunks = 0;
    for (unsigned i = 0; i < UpperBound; ++i) {
      const uint16_t Chunk = static_cast<uint16_t>((Value >> (i * 16U)) & 0xFFFFU);
      if (Chunk != 0) {
        ++NonZeroChunks;
      }
      if (Chunk != 0xFFFFU) {
        ++NonAllOnesChunks;
      }
    }
    const uint32_t Cost = std::min(NonZeroChunks, NonAllOnesChunks);
    if (Cost <= 1) {
      return 1;
    }
    if (ARMEmitter::Emitter::IsImmLogical(Value, Is32Bit ? 32 : 64)) {
      return 1;
    }
    return Cost;
  }

  // Choose the cheapest 64-bit representation whose low bits match Value at Size.
  // For Size < i64Bit, Masked has upper 32 bits == 0 so LoadConstant uses 32-bit
  // encoding, which is always <= any 64-bit encoding matching the low bits.
  uint64_t PickCheapestConstRepr(uint64_t Value, OpSize Size, uint32_t& OutCost) {
    const uint64_t Masked = Value & SizeMask(Size);
    OutCost = EstimateLoadConstantCost64(Masked);
    return Masked;
  }

  constexpr bool IsMaterializedALUOp(IROps Op) {
    switch (Op) {
    case OP_BFE:
    case OP_SBFE:
    case OP_BFI:
    case OP_BFXIL:
    case OP_NOT:
    case OP_NEG:
    case OP_ADD:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_SUB:
    case OP_ANDN:
    case OP_MUL:
    case OP_UMUL:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_ROR:
    case OP_ADDSHIFT:
    case OP_SUBSHIFT:
    case OP_ANDSHIFT:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR: return true;
    default: return false;
    }
  }

  bool TryApplyShift(uint64_t Val, uint32_t Bits, ShiftType Shift, uint8_t ShiftAmount, uint64_t& OutVal) {
    if (ShiftAmount >= Bits) {
      return false;
    }
    const bool Is32 = (Bits == 32);
    switch (Shift) {
    case ShiftType::LSL:
      OutVal = Is32 ? static_cast<uint64_t>(static_cast<uint32_t>(Val) << ShiftAmount) : (Val << ShiftAmount);
      return true;
    case ShiftType::LSR:
      OutVal = Is32 ? static_cast<uint64_t>(static_cast<uint32_t>(Val) >> ShiftAmount) : (Val >> ShiftAmount);
      return true;
    case ShiftType::ASR:
      OutVal = Is32 ? static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(static_cast<uint32_t>(Val)) >> ShiftAmount)) :
                      static_cast<uint64_t>(static_cast<int64_t>(Val) >> ShiftAmount);
      return true;
    case ShiftType::ROR:
      OutVal = Is32 ? static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(Val), static_cast<int>(ShiftAmount))) :
                      std::rotr(Val, static_cast<int>(ShiftAmount));
      return true;
    default: return false;
    }
  }

  bool TryGetConstValue(const IRListView& CurrentIR, OrderedNodeWrapper Arg, uint64_t& OutVal) {
    if (Arg.IsInvalid() || Arg.IsImmediate()) {
      return false;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Arg);
    if (H->Op == OP_CONSTANT) {
      OutVal = H->C<IROp_Constant>()->Constant;
      return true;
    }
    if (H->Op == OP_INLINECONSTANT) {
      OutVal = H->C<IROp_InlineConstant>()->Constant;
      return true;
    }
    return false;
  }

  bool IsSRAGPRLoad(const IROp_Header* Op, uint32_t& OutReg) {
    if (Op->Op != OP_LOADREGISTER) {
      return false;
    }
    const auto* LoadOp = Op->C<IROp_LoadRegister>();
    if ((LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed) && LoadOp->Reg < MaxSRAGPRs) {
      OutReg = LoadOp->Reg;
      return true;
    }
    return false;
  }

  bool IsSRAGPRStore(Ref Node, const IROp_Header* Op, uint32_t& OutReg) {
    if (Op->Op != OP_STOREREGISTER) {
      return false;
    }
    const auto Phys = PhysicalRegister(Node);
    if ((Phys.AsRegClass() == RegClass::GPRFixed || Phys.AsRegClass() == RegClass::GPR) && Phys.Reg < MaxSRAGPRs) {
      OutReg = Phys.Reg;
      return true;
    }
    return false;
  }

  constexpr bool PreservesSRAState(IROps Op) {
    if (!IR::HasSideEffects_[Op]) {
      return true;
    }
    switch (Op) {
    case OP_DUMMY:
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_GUESTOPCODE:
    case OP_INVALIDATEFLAGS:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_LOADCONTEXTPAIR:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTPAIR:
    case OP_STORECONTEXTINDEXED:
    case OP_SPILLREGISTER:
    case OP_RMWHANDLE:
    case OP_STOREMEM:
    case OP_STOREMEMTSO:
    case OP_STOREMEMPAIR:
    case OP_PUSH:
    case OP_POP:
    case OP_POPTWO:
    case OP_FENCE:
    case OP_CAS:
    case OP_CASPAIR:
    case OP_ATOMICSWAP:
    case OP_ATOMICFETCHADD:
    case OP_ATOMICFETCHSUB:
    case OP_ATOMICFETCHAND:
    case OP_ATOMICFETCHCLR:
    case OP_ATOMICFETCHOR:
    case OP_ATOMICFETCHXOR:
    case OP_ATOMICFETCHNEG:
    case OP_ADDWITHFLAGS:
    case OP_ADDNZCV:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_CMPPAIRZ:
    case OP_SUBWITHFLAGS:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_SETSMALLNZV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_FCMP:
    case OP_PREFETCH: return true;
    default: return false;
    }
  }

  class AtomicConstantFoldPass final : public Pass {
  public:
    void Run(IREmitter* IREmit) override {
      FEXCORE_PROFILE_SCOPED("PassManager::AtomicConstantFold");

      auto CurrentIR = IREmit->ViewIR();
      if (!CurrentIR.GetHeader()->HasAtomicFetch) {
        return;
      }

      const size_t SSACount = CurrentIR.GetSSACount();
      if (Nodes.size() < SSACount + 64) {
        Nodes.resize(SSACount + 64);
      }

      for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
        IREmit->SetCurrentCodeBlock(BlockNode);

        ++BlockStamp;
        if (BlockStamp == 0) {
          std::fill(Nodes.begin(), Nodes.end(), NodeTrack {});
          BlockStamp = 1;
        }

        std::array<uint32_t, MaxSRAGPRs> GPRVersion {};
        std::array<Ref, MaxSRAGPRs> GPRBackingNode {};
        std::array<OpSize, MaxSRAGPRs> GPRBackingSize {};
        std::array<Ref, MaxSRAGPRs> LatestSRALoad {};
        std::array<OpSize, MaxSRAGPRs> LatestSRALoadSize {};
        std::array<bool, MaxSRAGPRs> GPRHasConst {};
        std::array<uint64_t, MaxSRAGPRs> GPRConstVal {};
        std::array<OpSize, MaxSRAGPRs> GPRConstSize {};
        uint32_t NextVer = 1;

        auto InvalidateAllSRA = [&]() {
          for (size_t r = 0; r < MaxSRAGPRs; ++r) {
            GPRVersion[r] = NextVer++;
            GPRBackingNode[r] = nullptr;
            GPRBackingSize[r] = OpSize::iInvalid;
            LatestSRALoad[r] = nullptr;
            LatestSRALoadSize[r] = OpSize::iInvalid;
            GPRHasConst[r] = false;
            GPRConstVal[r] = 0;
            GPRConstSize[r] = OpSize::iInvalid;
          }
        };
        InvalidateAllSRA();

        PendingFolds.clear();
        PendingShrinks.clear();
        uint32_t OpIdx = 0;

        // AtomicConstantFoldPass runs after RFCE with no subsequent DCE pass; recursively
        // prune dead single-use pure producer chains when an atomic operand is folded away.
        auto RemoveDeadPureChain = [&](auto&& Self, Ref Node, unsigned Depth) -> void {
          if (!Node || Depth >= 6 || Node->GetUses() != 0) {
            return;
          }
          const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
          const auto Op = H->Op;
          if (IR::HasSideEffects_[Op] || IR::KeepUnused_[Op] || IR::CanFault_[Op] || Op == OP_INLINECONSTANT ||
              Op == OP_INLINEENTRYPOINTOFFSET || Op == OP_ALLOCATEGPR || Op == OP_ALLOCATEFPR || Op == OP_ALLOCATEGPRAFTER) {
            return;
          }
          std::array<Ref, 4> Children {};
          size_t NumChildren = 0;
          const int NumArgs = std::min<int>(IR::GetRAArgs(Op), 4);
          for (int k = 0; k < NumArgs; ++k) {
            const auto Arg = H->Args[k];
            if (Arg.IsInvalid() || Arg.IsImmediate()) {
              continue;
            }
            Ref Child = CurrentIR.GetNode(Arg);
            bool Dup = false;
            for (size_t c = 0; c < NumChildren; ++c) {
              if (Children[c] == Child) {
                Dup = true;
                break;
              }
            }
            if (!Dup) {
              Children[NumChildren++] = Child;
            }
          }
          IREmit->Remove(Node);
          for (size_t c = 0; c < NumChildren; ++c) {
            Self(Self, Children[c], Depth + 1);
          }
        };

        auto RemoveDeadChain = [&](Ref Node) {
          RemoveDeadPureChain(RemoveDeadPureChain, Node, 0);
        };

        // Estimates the ARM64 instruction count of the pure producer DAG that becomes dead once
        // ConsumedUses of Root are replaced. Never counts side-effecting ops, SRA loads, or Copy.
        auto EstimateDeadPureChainCost = [&](Ref Root, uint32_t ConsumedUses) -> uint32_t {
          if (!Root || ConsumedUses == 0 || Root->GetUses() != ConsumedUses) {
            return 0;
          }
          std::array<Ref, 8> Visited {};
          size_t NumVisited = 0;

          auto Walk = [&](auto&& Self, Ref Node, unsigned Depth) -> uint32_t {
            if (!Node || Depth >= 6 || NumVisited >= Visited.size()) {
              return 0;
            }
            for (size_t i = 0; i < NumVisited; ++i) {
              if (Visited[i] == Node) {
                return 0;
              }
            }
            const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
            const auto Op = H->Op;
            if (IR::HasSideEffects_[Op] || IR::KeepUnused_[Op] || IR::CanFault_[Op] || Op == OP_INLINECONSTANT || Op == OP_INLINEENTRYPOINTOFFSET ||
                Op == OP_LOADREGISTER || Op == OP_ALLOCATEGPR || Op == OP_ALLOCATEFPR || Op == OP_ALLOCATEGPRAFTER) {
              return 0;
            }
            Visited[NumVisited++] = Node;

            if (Op == OP_CONSTANT) {
              return EstimateLoadConstantCost64(H->C<IROp_Constant>()->Constant);
            }

            uint32_t Cost = 0;
            if (IsMaterializedALUOp(Op)) {
              Cost = 1;
            } else if (Op != OP_COPY) {
              return 0;
            }

            std::array<Ref, 4> Children {};
            std::array<uint32_t, 4> ChildRefs {};
            size_t NumChildren = 0;
            const int NumArgs = std::min<int>(IR::GetRAArgs(Op), 4);
            for (int k = 0; k < NumArgs; ++k) {
              const auto Arg = H->Args[k];
              if (Arg.IsInvalid() || Arg.IsImmediate()) {
                continue;
              }
              Ref Child = CurrentIR.GetNode(Arg);
              size_t Found = NumChildren;
              for (size_t c = 0; c < NumChildren; ++c) {
                if (Children[c] == Child) {
                  Found = c;
                  break;
                }
              }
              if (Found == NumChildren) {
                Children[NumChildren] = Child;
                ChildRefs[NumChildren] = 1;
                ++NumChildren;
              } else {
                ++ChildRefs[Found];
              }
            }
            for (size_t c = 0; c < NumChildren; ++c) {
              if (Children[c]->GetUses() == ChildRefs[c]) {
                Cost += Self(Self, Children[c], Depth + 1);
              }
            }
            return Cost;
          };

          return Walk(Walk, Root, 0);
        };

        auto TryFoldDerivedConstToConstant = [&](Ref AtomicNode, uint8_t ArgIdx, Ref ValNode, OpSize Size, uint64_t ConstVal) -> bool {
          const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
          uint32_t DummyReg = 0;
          if (ValH->Op == OP_CONSTANT || ValH->Op == OP_INLINECONSTANT || IsSRAGPRLoad(ValH, DummyReg)) {
            return false;
          }
          const uint32_t OldCost = EstimateDeadPureChainCost(ValNode, 1);
          if (OldCost <= 1) {
            return false;
          }
          uint32_t NewCost = 0;
          const uint64_t NewConst = PickCheapestConstRepr(ConstVal, Size, NewCost);
          if (NewCost >= OldCost) {
            return false;
          }
          IREmit->SetWriteCursorBefore(AtomicNode);
          Ref NewConstNode = IREmit->_Constant(NewConst);
          IREmit->ReplaceNodeArgument(AtomicNode, ArgIdx, NewConstNode);
          RemoveDeadChain(ValNode);
          return true;
        };

        auto TryResolveConstArg = [&](auto&& Self, OrderedNodeWrapper Arg, OpSize ReqSize, uint64_t& OutVal, unsigned Depth) -> bool {
          if (Depth >= 6 || Arg.IsInvalid() || Arg.IsImmediate()) {
            return false;
          }
          if (TryGetConstValue(CurrentIR, Arg, OutVal)) {
            return true;
          }
          Ref Cur = CurrentIR.GetNode(Arg);
          const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
          const uint32_t ID = CurrentIR.GetID(Cur).Value;

          uint32_t LoadReg = 0;
          if (IsSRAGPRLoad(H, LoadReg)) {
            if (H->Size >= ReqSize && ID < Nodes.size() && Nodes[ID].Stamp == BlockStamp && Nodes[ID].HasConst && Nodes[ID].ConstSize >= ReqSize) {
              OutVal = Nodes[ID].ConstVal;
              return true;
            }
            return false;
          }

          if (H->Size < ReqSize) {
            return false;
          }

          if (H->Op == OP_COPY) {
            return Self(Self, H->C<IROp_Copy>()->Source, ReqSize, OutVal, Depth + 1);
          }

          if (H->Op == OP_BFE) {
            const auto* Bfe = H->C<IROp_Bfe>();
            if (Bfe->Width == 0 || static_cast<uint32_t>(Bfe->lsb) + Bfe->Width > 64) {
              return false;
            }
            uint64_t SrcVal = 0;
            if (!Self(Self, Bfe->Src, SmallestOpSizeForBits(static_cast<uint32_t>(Bfe->lsb) + Bfe->Width), SrcVal, Depth + 1)) {
              return false;
            }
            const uint64_t WidthMask = (Bfe->Width == 64) ? ~0ULL : ((1ULL << Bfe->Width) - 1ULL);
            OutVal = (SrcVal >> Bfe->lsb) & WidthMask;
            return true;
          }

          if (H->Op == OP_SBFE) {
            const auto* Sbfe = H->C<IROp_Sbfe>();
            if (Sbfe->Width == 0 || static_cast<uint32_t>(Sbfe->lsb) + Sbfe->Width > 64) {
              return false;
            }
            uint64_t SrcVal = 0;
            if (!Self(Self, Sbfe->Src, SmallestOpSizeForBits(static_cast<uint32_t>(Sbfe->lsb) + Sbfe->Width), SrcVal, Depth + 1)) {
              return false;
            }
            const uint64_t Shifted = SrcVal >> Sbfe->lsb;
            if (Sbfe->Width == 64) {
              OutVal = Shifted;
            } else {
              const unsigned Shift = 64U - Sbfe->Width;
              OutVal = static_cast<uint64_t>(static_cast<int64_t>(Shifted << Shift) >> Shift);
            }
            return true;
          }

          if (H->Op == OP_NOT) {
            uint64_t SrcVal = 0;
            if (!Self(Self, H->C<IROp_Not>()->Src, ReqSize, SrcVal, Depth + 1)) {
              return false;
            }
            OutVal = ~SrcVal;
            return true;
          }

          if (H->Op == OP_NEG && H->C<IROp_Neg>()->Cond == CondClass::AL) {
            uint64_t SrcVal = 0;
            if (!Self(Self, H->C<IROp_Neg>()->Src, ReqSize, SrcVal, Depth + 1)) {
              return false;
            }
            OutVal = 0ULL - SrcVal;
            return true;
          }

          if (H->Op == OP_XOR || H->Op == OP_SUB || H->Op == OP_SUBWITHFLAGS || H->Op == OP_ANDN || H->Op == OP_ANDNWITHFLAGS) {
            if (!H->Args[0].IsInvalid() && H->Args[0] == H->Args[1]) {
              OutVal = 0;
              return true;
            }
            uint64_t A = 0;
            uint64_t B = 0;
            if (Self(Self, H->Args[0], ReqSize, A, Depth + 1) && Self(Self, H->Args[1], ReqSize, B, Depth + 1)) {
              if (H->Op == OP_XOR) {
                OutVal = A ^ B;
              } else if (H->Op == OP_SUB || H->Op == OP_SUBWITHFLAGS) {
                OutVal = A - B;
              } else {
                OutVal = A & ~B;
              }
              return true;
            }
            return false;
          }

          if (H->Op == OP_ADD || H->Op == OP_ADDWITHFLAGS || H->Op == OP_MUL || H->Op == OP_UMUL) {
            uint64_t A = 0;
            uint64_t B = 0;
            if (Self(Self, H->Args[0], ReqSize, A, Depth + 1) && Self(Self, H->Args[1], ReqSize, B, Depth + 1)) {
              OutVal = (H->Op == OP_ADD || H->Op == OP_ADDWITHFLAGS) ? (A + B) : (A * B);
              return true;
            }
            return false;
          }

          if (H->Op == OP_AND || H->Op == OP_ANDWITHFLAGS) {
            const uint64_t ReqMask = SizeMask(ReqSize);
            uint64_t A = 0;
            uint64_t B = 0;
            const bool HasA = Self(Self, H->Args[0], ReqSize, A, Depth + 1);
            if (HasA && (A & ReqMask) == 0) {
              OutVal = 0;
              return true;
            }
            const bool HasB = Self(Self, H->Args[1], ReqSize, B, Depth + 1);
            if (HasB && (B & ReqMask) == 0) {
              OutVal = 0;
              return true;
            }
            if (HasA && HasB) {
              OutVal = A & B;
              return true;
            }
            return false;
          }

          if (H->Op == OP_OR) {
            const uint64_t ReqMask = SizeMask(ReqSize);
            uint64_t A = 0;
            uint64_t B = 0;
            const bool HasA = Self(Self, H->Args[0], ReqSize, A, Depth + 1);
            if (HasA && (A & ReqMask) == ReqMask) {
              OutVal = ~0ULL;
              return true;
            }
            const bool HasB = Self(Self, H->Args[1], ReqSize, B, Depth + 1);
            if (HasB && (B & ReqMask) == ReqMask) {
              OutVal = ~0ULL;
              return true;
            }
            if (HasA && HasB) {
              OutVal = A | B;
              return true;
            }
            return false;
          }

          if (H->Size == OpSize::i32Bit || H->Size == OpSize::i64Bit) {
            const bool Is32 = (H->Size == OpSize::i32Bit);
            const uint32_t Bits = Is32 ? 32U : 64U;

            if (H->Op == OP_LSHL || H->Op == OP_LSHR || H->Op == OP_ASHR || H->Op == OP_ROR) {
              uint64_t Val = 0;
              uint64_t ShiftVal = 0;
              const OpSize ValReqSize = (H->Op == OP_LSHL) ? ReqSize : H->Size;
              if (Self(Self, H->Args[0], ValReqSize, Val, Depth + 1) && Self(Self, H->Args[1], OpSize::i8Bit, ShiftVal, Depth + 1)) {
                const uint8_t Amt = static_cast<uint8_t>(ShiftVal & (Bits - 1U));
                const ShiftType Kind = (H->Op == OP_LSHL) ? ShiftType::LSL :
                                       (H->Op == OP_LSHR) ? ShiftType::LSR :
                                       (H->Op == OP_ASHR) ? ShiftType::ASR :
                                                            ShiftType::ROR;
                return TryApplyShift(Val, Bits, Kind, Amt, OutVal);
              }
              return false;
            }

            if (H->Op == OP_BFI) {
              const auto* Bfi = H->C<IROp_Bfi>();
              if (Bfi->Width == 0 || static_cast<uint32_t>(Bfi->lsb) + Bfi->Width > Bits) {
                return false;
              }
              uint64_t DestVal = 0;
              uint64_t SrcVal = 0;
              if (Self(Self, Bfi->Dest, H->Size, DestVal, Depth + 1) && Self(Self, Bfi->Src, H->Size, SrcVal, Depth + 1)) {
                const uint64_t WMask = (Bfi->Width == 64) ? ~0ULL : ((1ULL << Bfi->Width) - 1ULL);
                const uint64_t Res = (DestVal & ~(WMask << Bfi->lsb)) | ((SrcVal & WMask) << Bfi->lsb);
                OutVal = Res & SizeMask(H->Size);
                return true;
              }
              return false;
            }

            if (H->Op == OP_BFXIL) {
              const auto* Bfxil = H->C<IROp_Bfxil>();
              if (Bfxil->Width == 0 || static_cast<uint32_t>(Bfxil->lsb) + Bfxil->Width > Bits) {
                return false;
              }
              uint64_t DestVal = 0;
              uint64_t SrcVal = 0;
              if (Self(Self, Bfxil->Dest, H->Size, DestVal, Depth + 1) && Self(Self, Bfxil->Src, H->Size, SrcVal, Depth + 1)) {
                const uint64_t WMask = (Bfxil->Width == 64) ? ~0ULL : ((1ULL << Bfxil->Width) - 1ULL);
                const uint64_t Res = (DestVal & ~WMask) | ((SrcVal >> Bfxil->lsb) & WMask);
                OutVal = Res & SizeMask(H->Size);
                return true;
              }
              return false;
            }

            if (H->Op == OP_ADDSHIFT || H->Op == OP_SUBSHIFT || H->Op == OP_ANDSHIFT || H->Op == OP_XORSHIFT || H->Op == OP_XORNSHIFT) {
              ShiftType Shift {};
              uint8_t ShiftAmount = 0;
              if (H->Op == OP_ADDSHIFT) {
                const auto* Op = H->C<IROp_AddShift>();
                Shift = Op->Shift;
                ShiftAmount = Op->ShiftAmount;
                if (Shift == ShiftType::ROR) {
                  return false;
                }
              } else if (H->Op == OP_SUBSHIFT) {
                const auto* Op = H->C<IROp_SubShift>();
                Shift = Op->Shift;
                ShiftAmount = Op->ShiftAmount;
                if (Shift == ShiftType::ROR) {
                  return false;
                }
              } else if (H->Op == OP_ANDSHIFT) {
                const auto* Op = H->C<IROp_AndShift>();
                Shift = Op->Shift;
                ShiftAmount = Op->ShiftAmount;
              } else if (H->Op == OP_XORSHIFT) {
                const auto* Op = H->C<IROp_XorShift>();
                Shift = Op->Shift;
                ShiftAmount = Op->ShiftAmount;
              } else {
                const auto* Op = H->C<IROp_XornShift>();
                Shift = Op->Shift;
                ShiftAmount = Op->ShiftAmount;
              }
              if (ShiftAmount >= Bits) {
                return false;
              }

              uint64_t A = 0;
              const bool HasA = Self(Self, H->Args[0], H->Size, A, Depth + 1);
              if (H->Op == OP_ANDSHIFT && HasA && (A & SizeMask(ReqSize)) == 0) {
                OutVal = 0;
                return true;
              }
              uint64_t B = 0;
              if (!Self(Self, H->Args[1], H->Size, B, Depth + 1)) {
                return false;
              }
              uint64_t ShiftedB = 0;
              if (!TryApplyShift(B, Bits, Shift, ShiftAmount, ShiftedB)) {
                return false;
              }
              if (H->Op == OP_ANDSHIFT && (ShiftedB & SizeMask(ReqSize)) == 0) {
                OutVal = 0;
                return true;
              }
              if (!HasA) {
                return false;
              }
              if (H->Op == OP_ADDSHIFT) {
                OutVal = (A + ShiftedB) & SizeMask(H->Size);
              } else if (H->Op == OP_SUBSHIFT) {
                OutVal = (A - ShiftedB) & SizeMask(H->Size);
              } else if (H->Op == OP_ANDSHIFT) {
                OutVal = (A & ShiftedB) & SizeMask(H->Size);
              } else if (H->Op == OP_XORSHIFT) {
                OutVal = (A ^ ShiftedB) & SizeMask(H->Size);
              } else {
                OutVal = (A ^ ~ShiftedB) & SizeMask(H->Size);
              }
              return true;
            }

            if (H->Op == OP_ORLSHL || H->Op == OP_ORLSHR || H->Op == OP_ORNROR) {
              const uint8_t BitShift = (H->Op == OP_ORLSHL) ? H->C<IROp_Orlshl>()->BitShift :
                                       (H->Op == OP_ORLSHR) ? H->C<IROp_Orlshr>()->BitShift :
                                                              H->C<IROp_Ornror>()->BitShift;
              if (BitShift >= Bits) {
                return false;
              }
              uint64_t A = 0;
              uint64_t B = 0;
              if (!Self(Self, H->Args[0], H->Size, A, Depth + 1) || !Self(Self, H->Args[1], H->Size, B, Depth + 1)) {
                return false;
              }
              if (H->Op == OP_ORLSHR && Is32 && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate() &&
                  CurrentIR.GetOp<IROp_Header>(H->Args[1])->Op == OP_INLINECONSTANT && B > 0xFFFF'FFFFULL) {
                return false;
              }
              const ShiftType Kind = (H->Op == OP_ORLSHL) ? ShiftType::LSL : (H->Op == OP_ORLSHR) ? ShiftType::LSR : ShiftType::ROR;
              uint64_t ShiftedB = 0;
              if (!TryApplyShift(B, Bits, Kind, BitShift, ShiftedB)) {
                return false;
              }
              OutVal = (H->Op == OP_ORNROR) ? ((A | ~ShiftedB) & SizeMask(H->Size)) : ((A | ShiftedB) & SizeMask(H->Size));
              return true;
            }
          }

          return false;
        };

        auto TryResolveConstValue = [&](OrderedNodeWrapper Arg, OpSize ReqSize, uint64_t& OutVal) -> bool {
          return TryResolveConstArg(TryResolveConstArg, Arg, ReqSize, OutVal, 0);
        };

        auto TryResolveAlgebraicOperand = [&](Ref StartNode, IROps OpCode, OpSize Size, uint32_t CurOpIdx, Ref& OutInnerNode,
                                              bool& OutInnerIsLiveSRA, uint32_t& OutSRAReg, OpSize& OutSRASize) -> bool {
          const uint32_t SizeBits = IR::OpSizeAsBits(Size);
          const uint64_t Mask = SizeMask(Size);
          Ref Cur = StartNode;

          // Peel LoadRegister (if backed by a same-block StoreRegister), Copy, and wide low-bit Bfe/Sbfe.
          for (unsigned Depth = 0; Depth < 6 && Cur != nullptr; ++Depth) {
            const auto* H = CurrentIR.GetOp<IROp_Header>(Cur);
            const uint32_t ID = CurrentIR.GetID(Cur).Value;

            if (H->Op == OP_COPY && H->Size >= Size) {
              const auto Src = H->C<IROp_Copy>()->Source;
              if (Src.IsInvalid() || Src.IsImmediate()) {
                return false;
              }
              Cur = CurrentIR.GetNode(Src);
              continue;
            }
            if (H->Op == OP_BFE && H->Size >= Size) {
              const auto* Bfe = H->C<IROp_Bfe>();
              if (Bfe->lsb == 0 && Bfe->Width >= SizeBits && !Bfe->Src.IsInvalid() && !Bfe->Src.IsImmediate()) {
                Cur = CurrentIR.GetNode(Bfe->Src);
                continue;
              }
            }
            if (H->Op == OP_SBFE && H->Size >= Size) {
              const auto* Sbfe = H->C<IROp_Sbfe>();
              if (Sbfe->lsb == 0 && Sbfe->Width >= SizeBits && !Sbfe->Src.IsInvalid() && !Sbfe->Src.IsImmediate()) {
                Cur = CurrentIR.GetNode(Sbfe->Src);
                continue;
              }
            }
            uint32_t LoadReg = 0;
            if (IsSRAGPRLoad(H, LoadReg) && H->Size >= Size && ID < Nodes.size() && Nodes[ID].Stamp == BlockStamp &&
                Nodes[ID].BackingNode != nullptr && Nodes[ID].BackingSize >= Size) {
              Cur = Nodes[ID].BackingNode;
              continue;
            }

            Ref CandidateInner = nullptr;
            if (OpCode == OP_ATOMICFETCHAND) {
              if (H->Op == OP_NOT && H->Size >= Size) {
                const auto Src = H->C<IROp_Not>()->Src;
                if (!Src.IsInvalid() && !Src.IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(Src);
                }
              } else if (H->Op == OP_XOR && H->Size >= Size) {
                uint64_t C = 0;
                if (TryResolveConstValue(H->Args[1], Size, C) && (C & Mask) == Mask && !H->Args[0].IsInvalid() && !H->Args[0].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[0]);
                } else if (
                  TryResolveConstValue(H->Args[0], Size, C) && (C & Mask) == Mask && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[1]);
                }
              } else if ((H->Op == OP_ANDN || H->Op == OP_ANDNWITHFLAGS) && H->Size >= Size) {
                uint64_t C = 0;
                if (TryResolveConstValue(H->Args[0], Size, C) && (C & Mask) == Mask && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[1]);
                }
              } else if (H->Op == OP_ORNROR && H->Size >= Size && H->C<IROp_Ornror>()->BitShift == 0) {
                uint64_t C = 0;
                if (TryResolveConstValue(H->Args[0], Size, C) && (C & Mask) == 0 && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[1]);
                }
              }
            } else if (OpCode == OP_ATOMICFETCHSUB) {
              if (H->Op == OP_NEG && H->Size >= Size && H->C<IROp_Neg>()->Cond == CondClass::AL) {
                const auto Src = H->C<IROp_Neg>()->Src;
                if (!Src.IsInvalid() && !Src.IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(Src);
                }
              } else if ((H->Op == OP_SUB || H->Op == OP_SUBWITHFLAGS) && H->Size >= Size) {
                uint64_t C = 0;
                if (TryResolveConstValue(H->Args[0], Size, C) && (C & Mask) == 0 && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[1]);
                }
              }
            }

            if (!CandidateInner) {
              return false;
            }

            // Resolve CandidateInner through Copy, wide low-bit Bfe/Sbfe, and SRA BackingNodes
            // until we reach either an unmodified live SRA GPR or a recent same-block non-SRA SSA def.
            Ref InnerCur = CandidateInner;
            for (unsigned InnerDepth = 0; InnerDepth < 4 && InnerCur != nullptr; ++InnerDepth) {
              const auto* InnerH = CurrentIR.GetOp<IROp_Header>(InnerCur);
              if (InnerH->Op == OP_INLINECONSTANT || InnerH->Op == OP_INLINEENTRYPOINTOFFSET) {
                return false;
              }
              if (InnerH->Op == OP_COPY && InnerH->Size >= Size) {
                const auto Src = InnerH->C<IROp_Copy>()->Source;
                if (Src.IsInvalid() || Src.IsImmediate()) {
                  return false;
                }
                InnerCur = CurrentIR.GetNode(Src);
                continue;
              }
              if (InnerH->Op == OP_BFE && InnerH->Size >= Size) {
                const auto* Bfe = InnerH->C<IROp_Bfe>();
                if (Bfe->lsb == 0 && Bfe->Width >= SizeBits && !Bfe->Src.IsInvalid() && !Bfe->Src.IsImmediate()) {
                  InnerCur = CurrentIR.GetNode(Bfe->Src);
                  continue;
                }
              }
              if (InnerH->Op == OP_SBFE && InnerH->Size >= Size) {
                const auto* Sbfe = InnerH->C<IROp_Sbfe>();
                if (Sbfe->lsb == 0 && Sbfe->Width >= SizeBits && !Sbfe->Src.IsInvalid() && !Sbfe->Src.IsImmediate()) {
                  InnerCur = CurrentIR.GetNode(Sbfe->Src);
                  continue;
                }
              }

              uint32_t InnerReg = 0;
              const uint32_t InnerID = CurrentIR.GetID(InnerCur).Value;
              if (IsSRAGPRLoad(InnerH, InnerReg)) {
                if (InnerID >= Nodes.size() || Nodes[InnerID].Stamp != BlockStamp) {
                  return false;
                }
                if (Nodes[InnerID].SRAVersion == GPRVersion[InnerReg] && InnerH->Size >= Size) {
                  // An earlier atomic fold can unlink the latest load without changing the register version.
                  if (LatestSRALoad[InnerReg] && LatestSRALoad[InnerReg]->GetUses() != 0 && LatestSRALoadSize[InnerReg] >= Size) {
                    const uint32_t LatestID = CurrentIR.GetID(LatestSRALoad[InnerReg]).Value;
                    if (LatestID < Nodes.size() && Nodes[LatestID].Stamp == BlockStamp && (CurOpIdx - Nodes[LatestID].OpIdx) <= MaxAlgebraicFoldDist) {
                      OutInnerNode = LatestSRALoad[InnerReg];
                      OutInnerIsLiveSRA = false;
                      return true;
                    }
                  }
                  OutInnerNode = InnerCur;
                  OutInnerIsLiveSRA = true;
                  OutSRAReg = InnerReg;
                  OutSRASize = InnerH->Size;
                  return true;
                }
                if (Nodes[InnerID].BackingNode != nullptr && Nodes[InnerID].BackingSize >= Size) {
                  InnerCur = Nodes[InnerID].BackingNode;
                  continue;
                }
                return false;
              }

              if (InnerID < Nodes.size() && Nodes[InnerID].Stamp == BlockStamp && (CurOpIdx - Nodes[InnerID].OpIdx) <= MaxNonSRAAlgebraicFoldDist) {
                OutInnerNode = InnerCur;
                OutInnerIsLiveSRA = false;
                return true;
              }
              return false;
            }
            return false;
          }
          return false;
        };

        auto TryBypassSingleUseExtract = [&](Ref AtomicNode, uint8_t ArgIdx, OpSize Size, uint32_t CurOpIdx) -> bool {
          if (Size >= OpSize::i64Bit) {
            return false;
          }
          const auto* AtomicOp = CurrentIR.GetOp<IROp_Header>(AtomicNode);
          const auto Arg = AtomicOp->Args[ArgIdx];
          if (Arg.IsInvalid() || Arg.IsImmediate()) {
            return false;
          }
          Ref ValNode = CurrentIR.GetNode(Arg);
          if (ValNode->GetUses() != 1) {
            return false;
          }
          const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (ValH->Size < Size) {
            return false;
          }
          const uint32_t SizeBits = IR::OpSizeAsBits(Size);
          OrderedNodeWrapper SrcWrap {};
          if (ValH->Op == OP_BFE) {
            const auto* Bfe = ValH->C<IROp_Bfe>();
            if (Bfe->lsb != 0 || Bfe->Width < SizeBits) {
              return false;
            }
            SrcWrap = Bfe->Src;
          } else if (ValH->Op == OP_SBFE) {
            const auto* Sbfe = ValH->C<IROp_Sbfe>();
            if (Sbfe->lsb != 0 || Sbfe->Width < SizeBits) {
              return false;
            }
            SrcWrap = Sbfe->Src;
          } else {
            return false;
          }
          if (SrcWrap.IsInvalid() || SrcWrap.IsImmediate()) {
            return false;
          }
          Ref SrcNode = CurrentIR.GetNode(SrcWrap);
          const auto* SrcH = CurrentIR.GetOp<IROp_Header>(SrcNode);
          if (SrcH->Op == OP_INLINECONSTANT || SrcH->Op == OP_INLINEENTRYPOINTOFFSET) {
            return false;
          }
          const uint32_t SrcID = CurrentIR.GetID(SrcNode).Value;
          if (SrcID >= Nodes.size() || Nodes[SrcID].Stamp != BlockStamp) {
            return false;
          }
          uint32_t SrcReg = 0;
          if (IsSRAGPRLoad(SrcH, SrcReg)) {
            if (Nodes[SrcID].SRAVersion != GPRVersion[SrcReg] || SrcH->Size < Size) {
              return false;
            }
            if ((CurOpIdx - Nodes[SrcID].OpIdx) > MaxAlgebraicFoldDist) {
              return false;
            }
          } else if ((CurOpIdx - Nodes[SrcID].OpIdx) > MaxNonSRAAlgebraicFoldDist) {
            return false;
          }

          IREmit->ReplaceNodeArgument(AtomicNode, ArgIdx, SrcNode);
          RemoveDeadChain(ValNode);
          return true;
        };

        for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
          const uint32_t CurOpIdx = OpIdx++;
          const uint32_t CodeID = CurrentIR.GetID(CodeNode).Value;
          if (CodeID >= Nodes.size()) {
            Nodes.resize(CodeID + 64);
          }
          Nodes[CodeID] = NodeTrack {.Stamp = BlockStamp, .OpIdx = CurOpIdx};

          const auto OpCode = IROp->Op;
          uint32_t Reg = 0;
          if (IsSRAGPRLoad(IROp, Reg)) {
            Nodes[CodeID].SRAReg = Reg;
            Nodes[CodeID].SRAVersion = GPRVersion[Reg];
            Nodes[CodeID].BackingNode = GPRBackingNode[Reg];
            Nodes[CodeID].BackingSize = GPRBackingSize[Reg];
            if (GPRHasConst[Reg] && GPRConstSize[Reg] != OpSize::iInvalid) {
              Nodes[CodeID].HasConst = true;
              Nodes[CodeID].ConstVal = GPRConstVal[Reg];
              Nodes[CodeID].ConstSize = std::min(IROp->Size, GPRConstSize[Reg]);
            }
            LatestSRALoad[Reg] = CodeNode;
            LatestSRALoadSize[Reg] = IROp->Size;
            continue;
          }

          if (IsSRAGPRStore(CodeNode, IROp, Reg)) {
            const auto* StoreOp = IROp->C<IROp_StoreRegister>();
            Ref StoreVal = (!StoreOp->Value.IsInvalid() && !StoreOp->Value.IsImmediate()) ? CurrentIR.GetNode(StoreOp->Value) : nullptr;
            Ref Backing = nullptr;
            OpSize BackingSz = OpSize::iInvalid;
            bool HasConst = false;
            uint64_t ConstVal = 0;
            OpSize ConstSz = OpSize::iInvalid;

            if (StoreVal != nullptr && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
              const auto* ValH = CurrentIR.GetOp<IROp_Header>(StoreVal);
              uint32_t SrcReg = 0;
              if (TryResolveConstValue(StoreOp->Value, IROp->Size, ConstVal)) {
                HasConst = true;
                ConstVal &= SizeMask(IROp->Size);
                ConstSz = IROp->Size;
              }
              if (IsSRAGPRLoad(ValH, SrcReg)) {
                const uint32_t ValID = CurrentIR.GetID(StoreVal).Value;
                if (ValID < Nodes.size() && Nodes[ValID].Stamp == BlockStamp && Nodes[ValID].SRAVersion == GPRVersion[SrcReg]) {
                  if (GPRBackingNode[SrcReg] != nullptr && GPRBackingSize[SrcReg] >= IROp->Size) {
                    Backing = GPRBackingNode[SrcReg];
                    BackingSz = IROp->Size;
                  } else if (ValH->Size >= IROp->Size) {
                    Backing = StoreVal;
                    BackingSz = IROp->Size;
                  }
                }
              } else if (ValH->Op != OP_CONSTANT && ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET) {
                Backing = StoreVal;
                BackingSz = IROp->Size;
              }
            }

            GPRVersion[Reg] = NextVer++;
            GPRBackingNode[Reg] = Backing;
            GPRBackingSize[Reg] = BackingSz;
            LatestSRALoad[Reg] = nullptr;
            LatestSRALoadSize[Reg] = OpSize::iInvalid;
            GPRHasConst[Reg] = HasConst;
            GPRConstVal[Reg] = ConstVal;
            GPRConstSize[Reg] = ConstSz;
            continue;
          }

          if (!PreservesSRAState(OpCode)) {
            InvalidateAllSRA();
            continue;
          }

          auto TryOptimizeCASOperand = [&](uint8_t ArgIdx, OpSize ElemSize) {
            if (IROp->Args[ArgIdx].IsInvalid() || IROp->Args[ArgIdx].IsImmediate()) {
              return;
            }
            Ref ArgNode = CurrentIR.GetNode(IROp->Args[ArgIdx]);
            const auto* ArgH = CurrentIR.GetOp<IROp_Header>(ArgNode);
            if (ArgH->Op == OP_CONSTANT) {
              if (ElemSize < OpSize::i64Bit) {
                PendingShrinks.push_back(PendingConstShrink {
                  .AtomicNode = CodeNode,
                  .ArgIdx = ArgIdx,
                  .OrigValNode = ArgNode,
                  .Size = ElemSize,
                  .OpIdx = CurOpIdx,
                  .OrigConst = static_cast<uint64_t>(ArgH->C<IROp_Constant>()->Constant),
                });
              }
              return;
            }
            uint32_t DummyReg = 0;
            uint64_t DerivedConst = 0;
            if (!IsSRAGPRLoad(ArgH, DummyReg) && TryResolveConstValue(IROp->Args[ArgIdx], ElemSize, DerivedConst) &&
                TryFoldDerivedConstToConstant(CodeNode, ArgIdx, ArgNode, ElemSize, DerivedConst)) {
              return;
            }
            if (ElemSize < OpSize::i64Bit) {
              TryBypassSingleUseExtract(CodeNode, ArgIdx, ElemSize, CurOpIdx);
            }
          };

          // OP_CASPAIR uses 32-bit caspal/ldaxp/stlxp when ElementSize == i32Bit (64-bit when i64Bit),
          // reading ExpectedLo/ExpectedHi/DesiredLo/DesiredHi from Args[0..3].
          if (OpCode == OP_CASPAIR) {
            if (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) {
              for (uint8_t ArgIdx = 0; ArgIdx < 4; ++ArgIdx) {
                TryOptimizeCASOperand(ArgIdx, IROp->ElementSize);
              }
            }
            continue;
          }

          const OpSize Size = IROp->Size;
          if (Size != OpSize::i8Bit && Size != OpSize::i16Bit && Size != OpSize::i32Bit && Size != OpSize::i64Bit) {
            continue;
          }

          // OP_CAS uses GetReg (never InlineConstant(0)), so fold dead constant ALU chains,
          // shrink narrow wide constants, or bypass redundant single-use narrow extracts on Expected (0) / Desired (1).
          if (OpCode == OP_CAS) {
            for (uint8_t ArgIdx = 0; ArgIdx < 2; ++ArgIdx) {
              TryOptimizeCASOperand(ArgIdx, Size);
            }
            continue;
          }

          if (OpCode != OP_ATOMICFETCHSUB && OpCode != OP_ATOMICFETCHAND && OpCode != OP_ATOMICFETCHADD && OpCode != OP_ATOMICFETCHCLR &&
              OpCode != OP_ATOMICFETCHOR && OpCode != OP_ATOMICFETCHXOR && OpCode != OP_ATOMICSWAP) {
            continue;
          }

          auto* ValNode = CurrentIR.GetNode(IROp->Args[0]);
          auto* ValHeader = CurrentIR.GetOp<IROp_Header>(ValNode);
          const uint64_t Mask = SizeMask(Size);

          auto HandleKnownConst = [&](bool IsDirectConst, uint64_t OrigConst) {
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
                RemoveDeadChain(ValNode);
                return;
              }

              // Defer constant materialization fold until end of block so multiple atomics sharing
              // the same Constant (or same known constant value) share one transformed Constant when profitable.
              PendingFolds.push_back(PendingConstFold {
                .AtomicNode = CodeNode,
                .AtomicOp = IROp,
                .OrigValNode = ValNode,
                .IsDirectConst = IsDirectConst,
                .OrigOp = OpCode,
                .Size = Size,
                .OrigConst = OrigConst,
                .OpIdx = CurOpIdx,
              });
            } else {
              // AtomicFetch{Add,CLR,Or,Xor} / AtomicSwap with an effective zero constant can use wzr/xzr directly.
              if ((OrigConst & Mask) == 0) {
                if (ValHeader->Op == OP_INLINECONSTANT && ValHeader->C<IROp_InlineConstant>()->Constant == 0) {
                  return;
                }
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref Zero = IREmit->_InlineConstant(0);
                IREmit->ReplaceNodeArgument(CodeNode, 0, Zero);
                RemoveDeadChain(ValNode);
              } else if (IsDirectConst && Size < OpSize::i64Bit) {
                // Defer narrow-constant shrinking to end of block so multi-use constants shared
                // solely by narrow atomics also shrink cleanly into a single cheaper Constant.
                PendingShrinks.push_back(PendingConstShrink {
                  .AtomicNode = CodeNode,
                  .ArgIdx = 0,
                  .OrigValNode = ValNode,
                  .Size = Size,
                  .OpIdx = CurOpIdx,
                  .OrigConst = OrigConst,
                });
              } else if (!IsDirectConst) {
                // Fold dead single-use pure ALU chains producing a known constant (e.g. Lshl(1, 5),
                // Or(c1, c2), Bfi/AddShift) into one cheaper Constant.
                TryFoldDerivedConstToConstant(CodeNode, 0, ValNode, Size, OrigConst);
              }
            }
          };

          // 1. Direct Constant or direct SRA LoadRegister holding a known Constant.
          if (ValHeader->Op == OP_CONSTANT) {
            HandleKnownConst(true, ValHeader->C<IROp_Constant>()->Constant);
            continue;
          }
          {
            uint32_t ValReg = 0;
            const uint32_t ValID = CurrentIR.GetID(ValNode).Value;
            if (IsSRAGPRLoad(ValHeader, ValReg) && ValHeader->Size >= Size && ValID < Nodes.size() && Nodes[ValID].Stamp == BlockStamp &&
                Nodes[ValID].HasConst && Nodes[ValID].ConstSize >= Size) {
              HandleKnownConst(false, Nodes[ValID].ConstVal);
              continue;
            }
          }

          // 2. Algebraic folding (before derived constant resolution so reusing a live register
          // beats materializing a fresh constant and preserves Not(LoadRegister) -> CLR(LoadRegister)):
          //   AtomicFetchAnd(Not(x) | Xor(x, ~0) | Andn(~0, x) | Ornror(0, x, 0), Addr) -> AtomicFetchCLR(x, Addr)
          //   AtomicFetchSub(Neg(x) | Sub(0, x), Addr)                                  -> AtomicFetchAdd(x, Addr)
          if (OpCode == OP_ATOMICFETCHAND || OpCode == OP_ATOMICFETCHSUB) {
            Ref InnerNode = nullptr;
            bool InnerIsLiveSRA = false;
            uint32_t InnerSRAReg = 0;
            OpSize InnerSRASize = OpSize::iInvalid;
            if (TryResolveAlgebraicOperand(ValNode, OpCode, Size, CurOpIdx, InnerNode, InnerIsLiveSRA, InnerSRAReg, InnerSRASize)) {
              const IROps NewOp = (OpCode == OP_ATOMICFETCHAND) ? OP_ATOMICFETCHCLR : OP_ATOMICFETCHADD;
              Ref Replacement = InnerNode;
              if (InnerIsLiveSRA) {
                IREmit->SetWriteCursorBefore(CodeNode);
                Replacement = IREmit->_LoadRegister(InnerSRAReg, RegClass::GPR, InnerSRASize).Node;
              }
              IROp->Op = NewOp;
              IREmit->ReplaceNodeArgument(CodeNode, 0, Replacement);
              RemoveDeadChain(ValNode);
              // If stripping Not/Neg exposed a non-SRA derived constant chain (e.g. Not(Lshl(1, 5))
              // -> AtomicFetchCLR(Lshl(1, 5))), finish folding it into InlineConstant(0) or one Constant.
              if (!InnerIsLiveSRA) {
                const auto* RepH = CurrentIR.GetOp<IROp_Header>(Replacement);
                uint32_t RepReg = 0;
                if (!IsSRAGPRLoad(RepH, RepReg)) {
                  if (RepH->Op == OP_CONSTANT) {
                    const uint64_t RepConst = RepH->C<IROp_Constant>()->Constant;
                    if ((RepConst & Mask) == 0) {
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref Zero = IREmit->_InlineConstant(0);
                      IREmit->ReplaceNodeArgument(CodeNode, 0, Zero);
                      RemoveDeadChain(Replacement);
                    } else if (Size < OpSize::i64Bit) {
                      PendingShrinks.push_back(PendingConstShrink {
                        .AtomicNode = CodeNode,
                        .ArgIdx = 0,
                        .OrigValNode = Replacement,
                        .Size = Size,
                        .OpIdx = CurOpIdx,
                        .OrigConst = RepConst,
                      });
                    }
                  } else {
                    uint64_t RepConst = 0;
                    if (TryResolveConstValue(IROp->Args[0], Size, RepConst)) {
                      if ((RepConst & Mask) == 0) {
                        IREmit->SetWriteCursorBefore(CodeNode);
                        Ref Zero = IREmit->_InlineConstant(0);
                        IREmit->ReplaceNodeArgument(CodeNode, 0, Zero);
                        RemoveDeadChain(Replacement);
                      } else {
                        TryFoldDerivedConstToConstant(CodeNode, 0, Replacement, Size, RepConst);
                      }
                    }
                  }
                }
              }
              continue;
            }
          }

          // 3. Derived constant expressions (Copy/Bfe/Sbfe/Not/Neg/Xor(x,x)/Sub(x,x)/Andn(x,x)).
          uint64_t DerivedConst = 0;
          if (TryResolveConstValue(IROp->Args[0], Size, DerivedConst)) {
            HandleKnownConst(false, DerivedConst);
            continue;
          }

          // 4. Redundant single-use narrow extract (Bfe/Sbfe with lsb=0, Width >= SizeBits).
          TryBypassSingleUseExtract(CodeNode, 0, Size, CurOpIdx);
        }

        // Process deferred AtomicFetchSub / AtomicFetchAnd constant folds.
        for (size_t i = 0; i < PendingFolds.size(); ++i) {
          if (PendingFolds[i].AtomicNode == nullptr) {
            continue;
          }
          const auto& First = PendingFolds[i];
          const bool IsDirect = First.IsDirectConst;
          const bool IsSub = (First.OrigOp == OP_ATOMICFETCHSUB);
          const IROps NewOp = IsSub ? OP_ATOMICFETCHADD : OP_ATOMICFETCHCLR;

          // For direct constants, merge across widths when every use of OrigValNode is this same
          // atomic op; otherwise group by exact (OrigValNode, OrigOp, Size) or (OrigConst & Mask).
          bool MergeAllSizes = false;
          if (IsDirect) {
            uint32_t SameOpCount = 0;
            for (size_t j = i; j < PendingFolds.size(); ++j) {
              const auto& Cand = PendingFolds[j];
              if (Cand.AtomicNode != nullptr && Cand.IsDirectConst && Cand.OrigValNode == First.OrigValNode && Cand.OrigOp == First.OrigOp) {
                ++SameOpCount;
              }
            }
            MergeAllSizes = (SameOpCount == First.OrigValNode->GetUses());
          }

          const uint64_t FirstMask = SizeMask(First.Size);
          const uint64_t FirstMasked = First.OrigConst & FirstMask;

          auto MatchesGroup = [&](const PendingConstFold& Cand) -> bool {
            if (Cand.AtomicNode == nullptr || Cand.OrigOp != First.OrigOp) {
              return false;
            }
            if (IsDirect) {
              return Cand.IsDirectConst && Cand.OrigValNode == First.OrigValNode && (MergeAllSizes || Cand.Size == First.Size);
            }
            return !Cand.IsDirectConst && Cand.Size == First.Size && (Cand.OrigConst & FirstMask) == FirstMasked &&
                   (Cand.OpIdx - First.OpIdx) <= MaxAlgebraicFoldDist;
          };

          uint32_t GroupCount = 0;
          OpSize MaxSize = First.Size;
          bool SameOrigVal = true;
          for (size_t j = i; j < PendingFolds.size(); ++j) {
            if (MatchesGroup(PendingFolds[j])) {
              ++GroupCount;
              if (PendingFolds[j].Size > MaxSize) {
                MaxSize = PendingFolds[j].Size;
              }
              if (PendingFolds[j].OrigValNode != First.OrigValNode) {
                SameOrigVal = false;
              }
            }
          }

          const uint64_t GroupMask = SizeMask(MaxSize);
          const uint64_t TransformedLow = IsSub ? ((0ULL - First.OrigConst) & GroupMask) : ((~First.OrigConst) & GroupMask);

          uint32_t OldCost = GroupCount;
          if (IsDirect && GroupCount == First.OrigValNode->GetUses()) {
            OldCost = EstimateLoadConstantCost64(First.OrigConst) + GroupCount;
          } else if (!IsDirect && SameOrigVal && First.OrigValNode != nullptr) {
            OldCost = GroupCount + EstimateDeadPureChainCost(First.OrigValNode, GroupCount);
          }

          uint32_t NewCost = 0;
          const uint64_t NewConst = PickCheapestConstRepr(TransformedLow, MaxSize, NewCost);

          if (NewCost < OldCost) {
            // PendingFolds is populated only by the forward walk, so First is the earliest use.
            IREmit->SetWriteCursorBefore(First.AtomicNode);
            Ref NewConstNode = IREmit->_Constant(NewConst);
            for (size_t j = i; j < PendingFolds.size(); ++j) {
              if (MatchesGroup(PendingFolds[j])) {
                Ref DeadVal = PendingFolds[j].OrigValNode;
                PendingFolds[j].AtomicOp->Op = NewOp;
                IREmit->ReplaceNodeArgument(PendingFolds[j].AtomicNode, 0, NewConstNode);
                PendingFolds[j].AtomicNode = nullptr;
                RemoveDeadChain(DeadVal);
              }
            }
          } else {
            for (size_t j = i; j < PendingFolds.size(); ++j) {
              if (MatchesGroup(PendingFolds[j])) {
                if (PendingFolds[j].IsDirectConst && PendingFolds[j].Size < OpSize::i64Bit) {
                  PendingShrinks.push_back(PendingConstShrink {
                    .AtomicNode = PendingFolds[j].AtomicNode,
                    .ArgIdx = 0,
                    .OrigValNode = PendingFolds[j].OrigValNode,
                    .Size = PendingFolds[j].Size,
                    .OpIdx = PendingFolds[j].OpIdx,
                    .OrigConst = PendingFolds[j].OrigConst,
                  });
                }
                PendingFolds[j].AtomicNode = nullptr;
              }
            }
          }
        }

        // Process deferred narrow constant shrinks: when every remaining use of a wide 64-bit
        // Constant is a narrow atomic / CAS operand in this block, replace all of them with one
        // cheaper Constant preserving the low bits up to MaxSize (< i64Bit).
        for (size_t i = 0; i < PendingShrinks.size(); ++i) {
          if (PendingShrinks[i].AtomicNode == nullptr) {
            continue;
          }
          const auto& First = PendingShrinks[i];
          Ref OrigVal = First.OrigValNode;
          // Unfolded Sub/And uses were appended after the forward walk and may precede First.
          const auto* Earliest = &First;
          uint32_t GroupCount = 1;
          OpSize MaxSize = First.Size;
          for (size_t j = i + 1; j < PendingShrinks.size(); ++j) {
            const auto& Cand = PendingShrinks[j];
            if (Cand.AtomicNode != nullptr && Cand.OrigValNode == OrigVal) {
              ++GroupCount;
              MaxSize = std::max(MaxSize, Cand.Size);
              if (Cand.OpIdx < Earliest->OpIdx) {
                Earliest = &Cand;
              }
            }
          }

          if (GroupCount == OrigVal->GetUses()) {
            const uint32_t OldCost = EstimateLoadConstantCost64(First.OrigConst);
            uint32_t NewCost = 0;
            const uint64_t NewConst = PickCheapestConstRepr(First.OrigConst, MaxSize, NewCost);
            if (NewCost < OldCost) {
              IREmit->SetWriteCursorBefore(Earliest->AtomicNode);
              Ref NewConstNode = IREmit->_Constant(NewConst);
              for (size_t j = i; j < PendingShrinks.size(); ++j) {
                if (PendingShrinks[j].AtomicNode != nullptr && PendingShrinks[j].OrigValNode == OrigVal) {
                  IREmit->ReplaceNodeArgument(PendingShrinks[j].AtomicNode, PendingShrinks[j].ArgIdx, NewConstNode);
                  PendingShrinks[j].AtomicNode = nullptr;
                }
              }
              RemoveDeadChain(OrigVal);
              continue;
            }
          }

          for (size_t j = i; j < PendingShrinks.size(); ++j) {
            if (PendingShrinks[j].AtomicNode != nullptr && PendingShrinks[j].OrigValNode == OrigVal) {
              PendingShrinks[j].AtomicNode = nullptr;
            }
          }
        }
      }
    }

  private:
    struct NodeTrack {
      uint32_t Stamp {0};
      uint32_t OpIdx {0};
      uint32_t SRAReg {MaxSRAGPRs};
      uint32_t SRAVersion {0};
      Ref BackingNode {nullptr};
      OpSize BackingSize {OpSize::iInvalid};
      bool HasConst {false};
      uint64_t ConstVal {0};
      OpSize ConstSize {OpSize::iInvalid};
    };

    struct PendingConstFold {
      Ref AtomicNode {nullptr};
      IROp_Header* AtomicOp {nullptr};
      Ref OrigValNode {nullptr};
      bool IsDirectConst {false};
      IROps OrigOp {OP_DUMMY};
      OpSize Size {OpSize::iInvalid};
      uint64_t OrigConst {0};
      uint32_t OpIdx {0};
    };

    struct PendingConstShrink {
      Ref AtomicNode {nullptr};
      uint8_t ArgIdx {0};
      Ref OrigValNode {nullptr};
      OpSize Size {OpSize::iInvalid};
      uint32_t OpIdx {0};
      uint64_t OrigConst {0};
    };

    uint32_t BlockStamp {0};
    fextl::vector<NodeTrack> Nodes;
    fextl::vector<PendingConstFold> PendingFolds;
    fextl::vector<PendingConstShrink> PendingShrinks;
  };

} // namespace

fextl::unique_ptr<Pass> CreateAtomicConstantFoldPass() {
  return fextl::make_unique<AtomicConstantFoldPass>();
}

} // namespace FEXCore::IR
