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
    if ((Value >> 32) == 0 && ARMEmitter::Emitter::IsImmLogical(Value, 32)) {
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
          }
        };
        InvalidateAllSRA();

        PendingFolds.clear();
        uint32_t OpIdx = 0;

        auto TryResolveAlgebraicOperand = [&](Ref StartNode, IROps OpCode, OpSize Size, uint32_t CurOpIdx, Ref& OutInnerNode,
                                              bool& OutInnerIsLiveSRA, uint32_t& OutSRAReg, OpSize& OutSRASize) -> bool {
          const uint32_t SizeBits = IR::OpSizeAsBits(Size);
          const uint64_t Mask = SizeMask(Size);
          Ref Cur = StartNode;

          // Peel LoadRegister (if backed by a same-block StoreRegister), Copy, and wide low-bit Bfe.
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
                if (TryGetConstValue(CurrentIR, H->Args[1], C) && (C & Mask) == Mask && !H->Args[0].IsInvalid() && !H->Args[0].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[0]);
                } else if (
                  TryGetConstValue(CurrentIR, H->Args[0], C) && (C & Mask) == Mask && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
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
                if (TryGetConstValue(CurrentIR, H->Args[0], C) && (C & Mask) == 0 && !H->Args[1].IsInvalid() && !H->Args[1].IsImmediate()) {
                  CandidateInner = CurrentIR.GetNode(H->Args[1]);
                }
              }
            }

            if (!CandidateInner) {
              return false;
            }

            // Resolve CandidateInner through Copy, wide low-bit Bfe, and SRA BackingNodes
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

            if (StoreVal != nullptr && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
              const auto* ValH = CurrentIR.GetOp<IROp_Header>(StoreVal);
              uint32_t SrcReg = 0;
              if (TryGetConstValue(CurrentIR, StoreOp->Value, ConstVal)) {
                HasConst = true;
              } else if (IsSRAGPRLoad(ValH, SrcReg)) {
                const uint32_t ValID = CurrentIR.GetID(StoreVal).Value;
                if (ValID < Nodes.size() && Nodes[ValID].Stamp == BlockStamp && Nodes[ValID].SRAVersion == GPRVersion[SrcReg]) {
                  if (GPRHasConst[SrcReg] && ValH->Size >= IROp->Size) {
                    HasConst = true;
                    ConstVal = GPRConstVal[SrcReg];
                  }
                  if (GPRBackingNode[SrcReg] != nullptr && GPRBackingSize[SrcReg] >= IROp->Size) {
                    Backing = GPRBackingNode[SrcReg];
                    BackingSz = IROp->Size;
                  } else if (ValH->Size >= IROp->Size) {
                    Backing = StoreVal;
                    BackingSz = IROp->Size;
                  }
                }
              } else if (ValH->Op != OP_INLINECONSTANT && ValH->Op != OP_INLINEENTRYPOINTOFFSET) {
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
            continue;
          }

          if (!PreservesSRAState(OpCode)) {
            InvalidateAllSRA();
            continue;
          }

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
          const uint64_t Mask = SizeMask(Size);

          // Check whether ValNode is a direct Constant or an SRA LoadRegister holding a known Constant.
          bool IsDirectConst = (ValHeader->Op == OP_CONSTANT);
          bool IsSRAConst = false;
          uint64_t OrigConst = 0;
          if (IsDirectConst) {
            OrigConst = ValHeader->C<IROp_Constant>()->Constant;
          } else {
            uint32_t ValReg = 0;
            if (IsSRAGPRLoad(ValHeader, ValReg) && ValHeader->Size >= Size && GPRHasConst[ValReg]) {
              const uint32_t ValID = CurrentIR.GetID(ValNode).Value;
              if (ValID < Nodes.size() && Nodes[ValID].Stamp == BlockStamp && Nodes[ValID].SRAVersion == GPRVersion[ValReg]) {
                IsSRAConst = true;
                OrigConst = GPRConstVal[ValReg];
              }
            }
          }

          if (IsDirectConst || IsSRAConst) {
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
                if (ValNode->GetUses() == 0 && !IR::HasSideEffects_[ValHeader->Op]) {
                  IREmit->Remove(ValNode);
                }
                continue;
              }

              // Defer constant materialization fold until end of block so multiple atomics sharing
              // the same Constant (or same known SRA constant) share one transformed Constant when profitable.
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
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref Zero = IREmit->_InlineConstant(0);
                IREmit->ReplaceNodeArgument(CodeNode, 0, Zero);
                if (ValNode->GetUses() == 0 && !IR::HasSideEffects_[ValHeader->Op]) {
                  IREmit->Remove(ValNode);
                }
              } else if (IsDirectConst && ValNode->GetUses() == 1 && Size < OpSize::i64Bit) {
                // Shrink overly wide 64-bit constant representations whose upper bits are ignored at Size.
                const uint32_t OldCost = EstimateLoadConstantCost64(OrigConst);
                uint32_t NewCost = 0;
                const uint64_t NewConst = PickCheapestConstRepr(OrigConst, Size, NewCost);
                if (NewCost < OldCost) {
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref NewConstNode = IREmit->_Constant(NewConst);
                  IREmit->ReplaceNodeArgument(CodeNode, 0, NewConstNode);
                  if (ValNode->GetUses() == 0) {
                    IREmit->Remove(ValNode);
                  }
                }
              }
            }
            continue;
          }

          // Algebraic folding:
          //   AtomicFetchAnd(Not(x) | Xor(x, ~0), Addr) -> AtomicFetchCLR(x, Addr)
          //   AtomicFetchSub(Neg(x) | Sub(0, x),  Addr) -> AtomicFetchAdd(x, Addr)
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
              if (ValNode->GetUses() == 0 && !IR::HasSideEffects_[ValHeader->Op]) {
                IREmit->Remove(ValNode);
              }
            }
          }
        }

        // Process deferred AtomicFetchSub / AtomicFetchAnd constant folds, grouping by
        // (OrigValNode, OrigOp, Size) for direct constants or (OrigConst & Mask, OrigOp, Size) for SRA constants.
        for (size_t i = 0; i < PendingFolds.size(); ++i) {
          if (PendingFolds[i].AtomicNode == nullptr) {
            continue;
          }
          const auto& First = PendingFolds[i];
          const bool IsDirect = First.IsDirectConst;
          const bool IsSub = (First.OrigOp == OP_ATOMICFETCHSUB);
          const uint64_t Mask = SizeMask(First.Size);
          const uint64_t FirstMasked = First.OrigConst & Mask;
          const uint64_t TransformedLow = IsSub ? ((0ULL - First.OrigConst) & Mask) : ((~First.OrigConst) & Mask);
          const IROps NewOp = IsSub ? OP_ATOMICFETCHADD : OP_ATOMICFETCHCLR;

          auto MatchesGroup = [&](const PendingConstFold& Cand) -> bool {
            if (Cand.AtomicNode == nullptr || Cand.OrigOp != First.OrigOp || Cand.Size != First.Size) {
              return false;
            }
            if (IsDirect) {
              return Cand.IsDirectConst && Cand.OrigValNode == First.OrigValNode;
            }
            return !Cand.IsDirectConst && (Cand.OrigConst & Mask) == FirstMasked && (Cand.OpIdx - First.OpIdx) <= MaxAlgebraicFoldDist;
          };

          uint32_t GroupCount = 1;
          for (size_t j = i + 1; j < PendingFolds.size(); ++j) {
            if (MatchesGroup(PendingFolds[j])) {
              ++GroupCount;
            }
          }

          const uint32_t TotalUses = IsDirect ? First.OrigValNode->GetUses() : 0;
          const uint32_t OldConstCost = IsDirect ? EstimateLoadConstantCost64(First.OrigConst) : 0;
          const uint32_t OldCost = (IsDirect && GroupCount == TotalUses) ? (OldConstCost + GroupCount) : GroupCount;
          uint32_t NewCost = 0;
          const uint64_t NewConst = PickCheapestConstRepr(TransformedLow, First.Size, NewCost);

          if (NewCost < OldCost) {
            IREmit->SetWriteCursorBefore(First.AtomicNode);
            Ref NewConstNode = IREmit->_Constant(NewConst);
            for (size_t j = i; j < PendingFolds.size(); ++j) {
              if (MatchesGroup(PendingFolds[j])) {
                Ref DeadVal = PendingFolds[j].OrigValNode;
                PendingFolds[j].AtomicOp->Op = NewOp;
                IREmit->ReplaceNodeArgument(PendingFolds[j].AtomicNode, 0, NewConstNode);
                PendingFolds[j].AtomicNode = nullptr;
                if (DeadVal && DeadVal->GetUses() == 0 && !IR::HasSideEffects_[CurrentIR.GetOp<IROp_Header>(DeadVal)->Op]) {
                  IREmit->Remove(DeadVal);
                }
              }
            }
          } else {
            for (size_t j = i; j < PendingFolds.size(); ++j) {
              if (MatchesGroup(PendingFolds[j])) {
                PendingFolds[j].AtomicNode = nullptr;
              }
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

    uint32_t BlockStamp {0};
    fextl::vector<NodeTrack> Nodes;
    fextl::vector<PendingConstFold> PendingFolds;
  };

} // namespace

fextl::unique_ptr<Pass> CreateAtomicConstantFoldPass() {
  return fextl::make_unique<AtomicConstantFoldPass>();
}

} // namespace FEXCore::IR
