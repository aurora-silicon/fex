// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/CompilerDefs.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

// Flag bit flags
#define FLAG_V (1U << 0)
#define FLAG_C (1U << 1)
#define FLAG_Z (1U << 2)
#define FLAG_N (1U << 3)
#define FLAG_P (1U << 4)
#define FLAG_A (1U << 5)

#define FLAG_ZCV (FLAG_Z | FLAG_C | FLAG_V)
#define FLAG_NZCV (FLAG_N | FLAG_ZCV)
#define FLAG_ALL (FLAG_NZCV | FLAG_A | FLAG_P)

namespace FEXCore::IR {

struct FlagInfoUnpacked {
  // Set of flags read by the instruction.
  unsigned Read;

  // Set of flags written by the instruction. Happens AFTER the reads.
  unsigned Write;

  // If true, the instruction can be be eliminated if its flag writes can all be
  // eliminated.
  bool CanEliminate;

  // If set, the opcode can be replaced with Replacement if its flag writes can
  // all be eliminated, or ReplacementNoWrite if its register write can be
  // eliminated.
  IROps Replacement;
  IROps ReplacementNoWrite;

  // Needs speical handling
  bool Special;
};

struct FlagInfo {
  uint64_t Raw;

  static constexpr struct FlagInfo Pack(struct FlagInfoUnpacked F) {
    uint64_t R = F.Read | (F.Write << 8) | (F.CanEliminate << 16) | (((uint64_t)F.Replacement) << 32) |
                 ((uint64_t)F.ReplacementNoWrite << 48) | (F.Special ? (1ull << 63) : 0);
    return {.Raw = R};
  }

  bool Trivial() const {
    return Raw == 0;
  }

  unsigned Read() const {
    return Bits(0, 8);
  }

  unsigned Write() const {
    return Bits(8, 8);
  }

  bool CanEliminate() const {
    return Bits(16, 1);
  }

  bool Special() const {
    return Bits(63, 1);
  }

  IROps Replacement() const {
    return (IROps)Bits(32, 16);
  }

  IROps ReplacementNoWrite() const {
    return (IROps)Bits(48, 16);
  }

private:
  unsigned Bits(unsigned Start, unsigned Count) const {
    return (Raw >> Start) & ((1u << Count) - 1);
  }
};

class WorklistRing {
public:
  void Clear() {
    Head = 0;
    Count = 0;
  }

  void Reserve(uint32_t MinCapacity) {
    if (MinCapacity <= Storage.size()) {
      return;
    }
    const uint32_t NewCap = std::max<uint32_t>(16U, std::bit_ceil(MinCapacity));
    GrowTo(NewCap);
  }

  bool Empty() const {
    return Count == 0;
  }

  uint32_t Size() const {
    return Count;
  }

  void PushBack(uint32_t Val) {
    if (Count == Storage.size()) {
      Grow();
    }
    Storage[(Head + Count) & Mask] = Val;
    ++Count;
  }

  void PushFront(uint32_t Val) {
    if (Count == Storage.size()) {
      Grow();
    }
    Head = (Head - 1U) & Mask;
    Storage[Head] = Val;
    ++Count;
  }

  uint32_t Back() const {
    return Storage[(Head + Count - 1U) & Mask];
  }

  uint32_t PopBack() {
    --Count;
    return Storage[(Head + Count) & Mask];
  }

private:
  void Grow() {
    const uint32_t NewCap = Storage.empty() ? 16U : static_cast<uint32_t>(Storage.size() * 2U);
    GrowTo(NewCap);
  }

  void GrowTo(uint32_t NewCap) {
    const uint32_t OldCap = static_cast<uint32_t>(Storage.size());
    Storage.resize(NewCap);
    if (Count == 0) {
      Head = 0;
    } else if (Count > OldCap - Head) {
      const uint32_t TailLen = OldCap - Head;
      const uint32_t WrappedLen = Count - TailLen;
      std::copy_n(Storage.data(), WrappedLen, Storage.data() + OldCap);
    }
    Mask = NewCap - 1U;
  }

  fextl::vector<uint32_t> Storage;
  uint32_t Head = 0;
  uint32_t Count = 0;
  uint32_t Mask = 0;
};

struct PredEdge {
  uint32_t Pred;
  uint32_t Next;
};

struct BlockInfo {
  Ref Node;
  uint32_t PredHead;
  uint32_t PredCount;
  uint8_t Flags;
  bool InWorklist;
};

struct ControlFlowGraph {
  static constexpr uint32_t InvalidEdge = UINT32_MAX;

  fextl::vector<BlockInfo> BlockMap;
  fextl::vector<PredEdge> PredEdges;

  void Init(WorklistRing& Worklist, uint32_t BlockCount) {
    BlockMap.resize(BlockCount);
    PredEdges.clear();
    Worklist.Clear();
    Worklist.Reserve(BlockCount);

    for (uint32_t ID = 0; ID < BlockCount; ++ID) {
      // Add the block with conservative flags and already in the worklist.
      BlockMap[ID] = {
        .Node = nullptr,
        .PredHead = InvalidEdge,
        .PredCount = 0,
        .Flags = FLAG_ALL,
        .InWorklist = true,
      };
      Worklist.PushBack(ID);
    }
  }

  void InitSingleBlock(Ref BlockNode) {
    BlockMap.resize(1);
    PredEdges.clear();
    BlockMap[0] = {
      .Node = BlockNode,
      .PredHead = InvalidEdge,
      .PredCount = 0,
      .Flags = FLAG_ALL,
      .InWorklist = false,
    };
  }

  BlockInfo* Get(uint32_t Block) {
    return &BlockMap[Block];
  }

  BlockInfo* Get(const IROp_CodeBlock* Block) {
    return &BlockMap[Block->ID];
  }

  BlockInfo* Get(const IRListView& IR, OrderedNodeWrapper Block) {
    return Get(IR.GetOp<IR::IROp_CodeBlock>(Block));
  }

  void RecordEdge(const IRListView& IR, uint32_t From, OrderedNodeWrapper To) {
    auto* Info = Get(IR, To);
    const uint32_t EdgeIdx = static_cast<uint32_t>(PredEdges.size());
    PredEdges.push_back({.Pred = From, .Next = Info->PredHead});
    Info->PredHead = EdgeIdx;
    ++Info->PredCount;
  }

  template<typename Fn>
  void ForEachPredecessor(const BlockInfo* Info, Fn&& Callback) const {
    for (uint32_t Edge = Info->PredHead; Edge != InvalidEdge; Edge = PredEdges[Edge].Next) {
      Callback(PredEdges[Edge].Pred);
    }
  }

  void AddWorklist(WorklistRing& Worklist, uint32_t Block) {
    auto* Info = Get(Block);
    if (!Info->InWorklist) {
      Info->InWorklist = true;
      Worklist.PushFront(Block);
    }
  }
};

// Per-node state of one ProcessBlock call in SolveFromNothingLive, valid where
// Gen == Run (values are block local). Seen/NeedPA collect the RMIF/BFE users
// of each LoadNZCV. A dry run tracks removals in Uses instead of the IR.
struct APFLGScratch {
  fextl::vector<uint32_t> Gen;
  fextl::vector<uint32_t> Uses;
  fextl::vector<uint32_t> Seen;
  fextl::vector<uint8_t> NeedPA;
  uint32_t Run = 0;
  // A kept StoreAPFLG writes back PF/AF its block read, before an in-unit branch.
  bool WriteBack = false;
};

class DeadFlagCalculationEliminination final : public FEXCore::IR::Pass {
public:
  explicit DeadFlagCalculationEliminination(bool APFLG, bool CSSC = false, bool SHA3 = false, bool AFP = false, bool SVE256 = false)
    : APFLG {APFLG}
    , CSSC {CSSC}
    , SHA3 {SHA3}
    , AFP {AFP}
    , SVE256 {SVE256} { }

  void Run(IREmitter* IREmit) override;

private:
  template<bool kAPFLG>
  [[gnu::always_inline]] FlagInfo Classify(IROp_Header* Node);
  unsigned FlagsForCondClassType(CondClass Cond);
  template<bool kDryRun>
  [[gnu::always_inline]] bool EliminateDeadCode(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp);
  template<bool kAPFLG>
  Ref PromoteNarrowSubNZCV(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint32_t LiveFlags);
  void FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode);
  template<bool kAPFLG>
  void FoldNegImmAddSub(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint32_t LiveFlags);
  void SinkCarryInvert(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void FoldCSSC(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void FindFoldCandidates(IRListView& CurrentIR);
  void FoldVectorBitwise(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldScalarZeroInsert(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldBitwiseExtrAndBitfield(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldShiftedALU(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldSignExtendAndNarrowBfe(IREmitter* IREmit, IRListView& CurrentIR);
  CondClass X86ToArmFloatCond(CondClass X86);
  // kSolve: SolveFromNothingLive, which also narrows LoadNZCV reads and, with
  // kDryRun, computes the result without changing the IR (APFLG only).
  template<bool kAPFLG, bool kSolve, bool kDryRun>
  bool ProcessBlock(IREmitter* IREmit, IRListView& CurrentIR, Ref Block, ControlFlowGraph& CFG);
  void SolveFromNothingLive(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  bool IsPFAFWriteBack(IRListView& CurrentIR, IROp_Header* IROp);
  void OptimizeParity(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);

  // Apple APFLG: x86 PF/AF are host NZCV bits 26/27, which every host flag
  // write also writes (computing or clobbering them).
  const bool APFLG;
  const bool CSSC;
  const bool SHA3;
  const bool AFP;
  const bool SVE256;
  [[gnu::always_inline]] FlagInfo ClassifyAPFLG(IROp_Header* IROp, FlagInfo Info);
  FlagInfo ClassifySpecial(IROp_Header* IROp);

  ControlFlowGraph CFG;
  WorklistRing Worklist;
  // FoldCandidate bits per block ID, see FindFoldCandidates
  fextl::vector<uint8_t> BlockCandidates;
  APFLGScratch Scratch;
  struct CSSCScratchData {
    fextl::vector<uint32_t> DeadStamp;
    fextl::vector<uint32_t> CanonStamp;
    fextl::vector<Ref> CanonOf;
    uint32_t Gen = 0;
  };
  CSSCScratchData CSSCScratch;
  struct VecBitwiseScratch {
    fextl::vector<uint32_t> Stamp;
    fextl::vector<uint32_t> RemovedStamp;
    fextl::vector<uint8_t> StoreKilled;
    fextl::vector<uint32_t> StoreReads;
    fextl::vector<Ref> CanonOf;
    fextl::vector<Ref> LoadVal;
    fextl::vector<Ref> LoadStore;
    fextl::vector<Ref> DeferredDeadLoads;
    uint32_t Gen = 0;
  };
  VecBitwiseScratch VecScratch;
  struct ScalarZeroScratchData {
    fextl::vector<uint32_t> Stamp;
    fextl::vector<uint8_t> ZeroAbove;
    fextl::vector<uint8_t> LoadReg;
    fextl::vector<Ref> LoadZeroStore;
    uint32_t Gen = 0;
  };
  ScalarZeroScratchData ScalarZeroScratch;
  struct ShiftLoadScratchData {
    fextl::vector<uint32_t> Stamp;
    fextl::vector<uint32_t> RegVersion;
    uint32_t Gen = 0;
  };
  ShiftLoadScratchData ShiftLoadScratch;
  [[gnu::always_inline]] void Touch(uint32_t ID, Ref Node);
  template<bool kDryRun>
  [[gnu::always_inline]] uint32_t Uses(IRListView& CurrentIR, Ref Node);
  template<bool kDryRun>
  [[gnu::always_inline]] void RemoveNode(IREmitter* IREmit, IRListView& CurrentIR, Ref Node, IROp_Header* IROp);
  void NoteLoadNZCVUses(IRListView& CurrentIR, IROp_Header* IROp);
};

unsigned DeadFlagCalculationEliminination::FlagsForCondClassType(CondClass Cond) {
  switch (Cond) {
  case CondClass::AL: return 0;

  case CondClass::MI:
  case CondClass::PL: return FLAG_N;

  case CondClass::EQ:
  case CondClass::NEQ: return FLAG_Z;

  case CondClass::UGE:
  case CondClass::ULT: return FLAG_C;

  case CondClass::VS:
  case CondClass::VC:
  case CondClass::FU:
  case CondClass::FNU: return FLAG_V;

  case CondClass::UGT:
  case CondClass::ULE: return FLAG_Z | FLAG_C;

  case CondClass::SGE:
  case CondClass::SLT:
  case CondClass::FLU:
  case CondClass::FGE: return FLAG_N | FLAG_V;

  case CondClass::SGT:
  case CondClass::SLE:
  case CondClass::FLEU:
  case CondClass::FGT: return FLAG_N | FLAG_Z | FLAG_V;

  default: LOGMAN_THROW_A_FMT(false, "unknown cond class type"); return FLAG_NZCV;
  }
}

static constexpr FlagInfo ClassifyConst(IROps Op) {
  switch (Op) {
  case OP_ANDWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_AND,
      .ReplacementNoWrite = OP_TESTNZ,
    });

  case OP_ADDWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_ADD,
      .ReplacementNoWrite = OP_ADDNZCV,
    });

  case OP_SUBWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_SUB,
      .ReplacementNoWrite = OP_SUBNZCV,
    });

  case OP_ADCWITHFLAGS:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .Replacement = OP_ADC,
      .ReplacementNoWrite = OP_ADCNZCV,
    });

  case OP_ADCZEROWITHFLAGS:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .Replacement = OP_ADCZERO,
    });

  case OP_SBBWITHFLAGS:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .Replacement = OP_SBB,
      .ReplacementNoWrite = OP_SBBNZCV,
    });

  case OP_SHIFTFLAGS:
    // _ShiftFlags conditionally sets NZCV+PF, which we model here as a
    // read-modify-write. Logically, it also conditionally makes AF undefined,
    // which we model by omitting AF from both Read and Write sets (since
    // "cond ? AF : undef" may be optimized to "AF").
    return FlagInfo::Pack({
      .Read = FLAG_NZCV | FLAG_P,
      .Write = FLAG_NZCV | FLAG_P,
      .CanEliminate = true,
    });

  case OP_ROTATEFLAGS:
    // _RotateFlags conditionally sets CV, again modeled as RMW.
    return FlagInfo::Pack({
      .Read = FLAG_C | FLAG_V,
      .Write = FLAG_C | FLAG_V,
      .CanEliminate = true,
    });

  case OP_RDRAND: return FlagInfo::Pack({.Write = FLAG_NZCV});

  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_TESTNZ:
  case OP_FCMP:
  case OP_STORENZCV:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });

  case OP_AXFLAG:
    // Per the Arm spec, axflag reads Z/V/C but not N. It writes all flags.
    return FlagInfo::Pack({
      .Read = FLAG_ZCV,
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });

  case OP_CMPPAIRZ:
    return FlagInfo::Pack({
      .Write = FLAG_Z,
      .CanEliminate = true,
    });

  case OP_CARRYINVERT:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_C,
      .CanEliminate = true,
    });

  case OP_SETSMALLNZV:
    return FlagInfo::Pack({
      .Write = FLAG_N | FLAG_Z | FLAG_V,
      .CanEliminate = true,
    });

  case OP_LOADNZCV:
  case OP_LOADNZCVONLY: return FlagInfo::Pack({.Read = FLAG_NZCV});

  case OP_ADC:
  case OP_ADCZERO:
  case OP_SBB: return FlagInfo::Pack({.Read = FLAG_C});

  case OP_ADCNZCV:
  case OP_SBBNZCV:
    return FlagInfo::Pack({
      .Read = FLAG_C,
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });

  case OP_LOADPF: return FlagInfo::Pack({.Read = FLAG_P});
  case OP_LOADAF: return FlagInfo::Pack({.Read = FLAG_A});
  case OP_STOREPF: return FlagInfo::Pack({.Write = FLAG_P, .CanEliminate = true});
  case OP_STOREAF: return FlagInfo::Pack({.Write = FLAG_A, .CanEliminate = true});

  case OP_NZCVSELECT:
  case OP_NZCVSELECTV:
  case OP_NZCVSELECTINCREMENT:
  case OP_NEG:
  case OP_CONDJUMP:
  case OP_CONDSUBNZCV:
  case OP_CONDADDNZCV:
  case OP_RMIFNZCV:
  case OP_STOREAPFLG:
  case OP_INVALIDATEFLAGS: return FlagInfo::Pack({.Special = true});

  case OP_APFLGFROMCOMPARE:
    // Writes only PF/AF and keeps NZCV, so it goes when they are dead.
    return FlagInfo::Pack({
      .Write = FLAG_P | FLAG_A,
      .CanEliminate = true,
    });
  default: return FlagInfo::Pack({});
  }
}

constexpr auto FlagInfos = [] {
  std::array<FlagInfo, OP_LAST> ret = {};

  for (unsigned i = 0; i < OP_LAST; ++i) {
    ret[i] = ClassifyConst(IROps(i));
  }

  return ret;
}();

FlagInfo DeadFlagCalculationEliminination::ClassifyAPFLG(IROp_Header* IROp, FlagInfo Info) {
  unsigned Read = Info.Read();
  unsigned Write = Info.Write();

  switch (IROp->Op) {
  case OP_RMIFNZCV:
  case OP_CARRYINVERT:
  case OP_ROTATEFLAGS:
  case OP_CMPPAIRZ:
    // RMIF/CFINV keep bits 26/27; CmpPairZ restores them.
    return Info;

  case OP_LOADNZCV: Read |= FLAG_P | FLAG_A; break;

  case OP_CONDADDNZCV:
  case OP_CONDSUBNZCV:
  case OP_SHIFTFLAGS:
    // Conditionally computes PF/AF, else keeps them.
    Read |= FLAG_P | FLAG_A;
    Write |= FLAG_P | FLAG_A;
    break;

  default:
    if (Write & FLAG_NZCV) {
      Write |= FLAG_P | FLAG_A;
    }
    break;
  }

  if (Read == Info.Read() && Write == Info.Write()) {
    return Info;
  }

  return FlagInfo::Pack({
    .Read = Read,
    .Write = Write,
    .CanEliminate = Info.CanEliminate(),
    .Replacement = Info.Replacement(),
    .ReplacementNoWrite = Info.ReplacementNoWrite(),
  });
}

template<bool kAPFLG>
FlagInfo DeadFlagCalculationEliminination::Classify(IROp_Header* IROp) {
  FlagInfo Info = FlagInfos[IROp->Op];
  if (!Info.Special()) {
    return kAPFLG ? ClassifyAPFLG(IROp, Info) : Info;
  }

  Info = ClassifySpecial(IROp);
  return kAPFLG ? ClassifyAPFLG(IROp, Info) : Info;
}

FlagInfo DeadFlagCalculationEliminination::ClassifySpecial(IROp_Header* IROp) {
  switch (IROp->Op) {
  case OP_NZCVSELECT:
  case OP_NZCVSELECTINCREMENT: {
    auto Op = IROp->C<IR::IROp_NZCVSelect>();
    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_NZCVSELECTV: {
    auto Op = IROp->C<IR::IROp_NZCVSelectV>();
    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_NEG: {
    auto Op = IROp->C<IR::IROp_Neg>();
    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_CONDJUMP: {
    auto Op = IROp->C<IR::IROp_CondJump>();
    if (!Op->FromNZCV) {
      return FlagInfo::Pack({});
    }

    return FlagInfo::Pack({.Read = FlagsForCondClassType(Op->Cond)});
  }

  case OP_CONDSUBNZCV:
  case OP_CONDADDNZCV: {
    auto Op = IROp->C<IR::IROp_CondAddNZCV>();
    return FlagInfo::Pack({
      .Read = FlagsForCondClassType(Op->Cond),
      .Write = FLAG_NZCV,
      .CanEliminate = true,
    });
  }

  case OP_RMIFNZCV: {
    auto Op = IROp->C<IR::IROp_RmifNZCV>();

    static_assert(FLAG_N == (1 << 3), "rmif mask lines up with our bits");
    static_assert(FLAG_Z == (1 << 2), "rmif mask lines up with our bits");
    static_assert(FLAG_C == (1 << 1), "rmif mask lines up with our bits");
    static_assert(FLAG_V == (1 << 0), "rmif mask lines up with our bits");

    return FlagInfo::Pack({
      .Write = Op->Mask,
      .CanEliminate = true,
    });
  }

  case OP_INVALIDATEFLAGS: {
    auto Op = IROp->C<IR::IROp_InvalidateFlags>();
    unsigned Flags = 0;

    // TODO: Make this translation less silly
    if (Op->Flags & (1u << X86State::RFLAG_SF_RAW_LOC)) {
      Flags |= FLAG_N;
    }

    if (Op->Flags & (1u << X86State::RFLAG_ZF_RAW_LOC)) {
      Flags |= FLAG_Z;
    }

    if (Op->Flags & (1u << X86State::RFLAG_CF_RAW_LOC)) {
      Flags |= FLAG_C;
    }

    if (Op->Flags & (1u << X86State::RFLAG_OF_RAW_LOC)) {
      Flags |= FLAG_V;
    }

    if (Op->Flags & (1u << X86State::RFLAG_PF_RAW_LOC)) {
      Flags |= FLAG_P;
    }

    if (Op->Flags & (1u << X86State::RFLAG_AF_RAW_LOC)) {
      Flags |= FLAG_A;
    }

    // The mental model of InvalidateFlags is writing undefined values to all
    // of the selected flags, allowing the write-after-write optimizations to
    // optimize invalidate-after-write for free.
    return FlagInfo::Pack({
      .Write = Flags,
      .CanEliminate = true,
    });
  }

  case OP_STOREAPFLG: {
    // Writes only PF/AF and keeps NZCV, so it goes when they are dead.
    auto Op = IROp->C<IR::IROp_StoreAPFLG>();
    return FlagInfo::Pack({
      .Write = ((Op->Mask & 1) ? FLAG_P : 0u) | ((Op->Mask & 2) ? FLAG_A : 0u),
      .CanEliminate = true,
    });
  }

  default: LOGMAN_THROW_A_FMT(false, "invalid special op"); FEX_UNREACHABLE;
  }

  FEX_UNREACHABLE;
}

// General purpose dead code elimination. Returns whether flag handling should
// be skipped (because it was removed or could not possibly affect flags).
template<bool kDryRun>
bool DeadFlagCalculationEliminination::EliminateDeadCode(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp) {
  // Can't remove anything used or with side effects.
  if (Uses<kDryRun>(CurrentIR, CodeNode) > 0 || IR::HasSideEffects(IROp->Op)) {
    return false;
  }

  RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
  return true;
}

void DeadFlagCalculationEliminination::Touch(uint32_t ID, Ref Node) {
  if (Scratch.Gen[ID] != Scratch.Run) {
    Scratch.Gen[ID] = Scratch.Run;
    Scratch.Uses[ID] = Node->GetUses();
    Scratch.Seen[ID] = 0;
    Scratch.NeedPA[ID] = 0;
  }
}

template<bool kDryRun>
uint32_t DeadFlagCalculationEliminination::Uses(IRListView& CurrentIR, Ref Node) {
  if constexpr (kDryRun) {
    const auto ID = CurrentIR.GetID(Node).Value;
    Touch(ID, Node);
    return Scratch.Uses[ID];
  }

  return Node->GetUses();
}

template<bool kDryRun>
void DeadFlagCalculationEliminination::RemoveNode(IREmitter* IREmit, IRListView& CurrentIR, Ref Node, IROp_Header* IROp) {
  if constexpr (!kDryRun) {
    IREmit->Remove(Node);
    return;
  }

  // Dry run: drop the uses of the arguments, as Remove would.
  const uint8_t NumArgs = IR::GetArgs(IROp->Op);
  for (uint8_t i = 0; i < NumArgs; ++i) {
    if (IROp->Args[i].IsInvalid() || IROp->Args[i].IsImmediate()) {
      continue;
    }
    const auto ID = IROp->Args[i].ID().Value;
    Touch(ID, CurrentIR.GetNode(IROp->Args[i]));
    if (Scratch.Uses[ID] > 0) {
      --Scratch.Uses[ID];
    }
  }
}

// PF/AF bits (FLAG_P/FLAG_A) of its source that an RMIF/BFE/SBFE reads.
static unsigned APFLGBitsUsed(IROp_Header* User) {
  constexpr unsigned PFBit = 26;
  constexpr unsigned AFBit = 27;
  auto Covers = [](unsigned Lo, unsigned Hi, unsigned Bit) {
    return Lo <= Bit && Bit < Hi;
  };

  switch (User->Op) {
  case OP_RMIFNZCV: {
    auto Op = User->C<IR::IROp_RmifNZCV>();
    unsigned Bits = 0;
    for (unsigned i = 0; i < 4; ++i) {
      if (Op->Mask & (1u << i)) {
        const unsigned SrcBit = (i + Op->Rotate) & 63;
        Bits |= SrcBit == PFBit ? FLAG_P : SrcBit == AFBit ? FLAG_A : 0;
      }
    }
    return Bits;
  }
  case OP_BFE:
  case OP_SBFE: {
    // Same field layout for both.
    auto Op = User->C<IR::IROp_Bfe>();
    const unsigned Lo = Op->lsb, Hi = Op->lsb + Op->Width;
    return (Covers(Lo, Hi, PFBit) ? FLAG_P : 0u) | (Covers(Lo, Hi, AFBit) ? FLAG_A : 0u);
  }
  default: return FLAG_P | FLAG_A;
  }
}

void DeadFlagCalculationEliminination::NoteLoadNZCVUses(IRListView& CurrentIR, IROp_Header* IROp) {
  // Called for RMIF/BFE/SBFE only. Any other user of a LoadNZCV leaves its use
  // count above Seen, which keeps the PF/AF read.
  auto Src = IROp->Args[0];
  if (CurrentIR.GetOp<IROp_Header>(Src)->Op != OP_LOADNZCV) {
    return;
  }

  const auto ID = Src.ID().Value;
  Touch(ID, CurrentIR.GetNode(Src));
  ++Scratch.Seen[ID];
  Scratch.NeedPA[ID] |= APFLGBitsUsed(IROp);
}

CondClass DeadFlagCalculationEliminination::X86ToArmFloatCond(CondClass X86) {
  // Table of x86 condition codes that map to arm64 condition codes, in the
  // sense that fcmp+axflag+branch(x86) is equivalent to fcmp+branch(arm).
  //
  // E would be "equal or unordered", no condition code.
  // G would be "greater than or less than", no condition code.
  //
  // SF/OF conditions are trivial and therefore shouldn't actually be generated
  switch (X86) {
  case CondClass::UGE /* A  */: return CondClass::FGE /* GE */;
  case CondClass::UGT /* AE */: return CondClass::FGT /* GT */;
  case CondClass::ULT /* B  */: return CondClass::SLT /* LT */;
  case CondClass::ULE /* BE */: return CondClass::SLE /* LE */;
  case CondClass::SLE /* LE */: return CondClass::SLE /* LE */;
  default: return CondClass::AL;
  }
}

static bool IsZeroExtendedTo(IRListView& CurrentIR, OrderedNodeWrapper Arg, uint32_t Bits) {
  const uint64_t Mask = (1ULL << Bits) - 1;
  const auto* Header = CurrentIR.GetOp<IROp_Header>(Arg);

  switch (Header->Op) {
  case OP_LOADMEM: {
    const auto* Op = Header->C<IR::IROp_LoadMem>();
    return Op->Class == RegClass::GPR && (Header->Size == OpSize::i8Bit || (Bits >= 16 && Header->Size == OpSize::i16Bit));
  }
  case OP_LOADMEMTSO: {
    const auto* Op = Header->C<IR::IROp_LoadMemTSO>();
    return Op->Class == RegClass::GPR && (Header->Size == OpSize::i8Bit || (Bits >= 16 && Header->Size == OpSize::i16Bit));
  }
  case OP_CONSTANT: return Header->C<IR::IROp_Constant>()->Constant <= Mask;
  case OP_INLINECONSTANT: return Header->C<IR::IROp_InlineConstant>()->Constant <= Mask;
  case OP_BFE: return Header->C<IR::IROp_Bfe>()->Width <= Bits;
  case OP_AND:
  case OP_ANDWITHFLAGS: {
    if (Header->Size < OpSize::i32Bit) {
      return false;
    }
    for (unsigned i = 0; i < 2; ++i) {
      const auto* Src = CurrentIR.GetOp<IROp_Header>(Header->Args[i]);
      if (Src->Op == OP_INLINECONSTANT && Src->C<IR::IROp_InlineConstant>()->Constant <= Mask) {
        return true;
      }
      if (Src->Op == OP_CONSTANT && Src->C<IR::IROp_Constant>()->Constant <= Mask) {
        return true;
      }
    }
    return false;
  }
  default: return false;
  }
}

static bool SameCompareOperand(IRListView& CurrentIR, OrderedNodeWrapper OpArg, OrderedNodeWrapper FixArg) {
  if (OpArg == FixArg) {
    return true;
  }
  const auto* OpHeader = CurrentIR.GetOp<IROp_Header>(OpArg);
  const auto* FixHeader = CurrentIR.GetOp<IROp_Header>(FixArg);
  return OpHeader->Op == OP_INLINECONSTANT && OpHeader->C<IR::IROp_InlineConstant>()->Constant == 0 && FixHeader->Op == OP_CONSTANT &&
         FixHeader->C<IR::IROp_Constant>()->Constant == 0;
}

static Ref FindPairedAPFLGFromCompare(IRListView& CurrentIR, Ref CodeNode, IROp_Header* CmpOp, bool IsAdd) {
  const auto NextWrap = CodeNode->Header.Next;
  if (NextWrap.IsInvalid()) {
    return nullptr;
  }
  const auto* NextHeader = CurrentIR.GetOp<IROp_Header>(NextWrap);
  if (NextHeader->Op != OP_APFLGFROMCOMPARE) {
    return nullptr;
  }
  const auto* FixOp = NextHeader->C<IR::IROp_APFLGFromCompare>();
  if (FixOp->IsAdd != IsAdd) {
    return nullptr;
  }
  if (!SameCompareOperand(CurrentIR, CmpOp->Args[0], FixOp->Src1) || !SameCompareOperand(CurrentIR, CmpOp->Args[1], FixOp->Src2)) {
    return nullptr;
  }
  return CurrentIR.GetNode(NextWrap);
}

template<bool kAPFLG>
Ref DeadFlagCalculationEliminination::PromoteNarrowSubNZCV(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp,
                                                           uint32_t LiveFlags) {
  if (IROp->Size != OpSize::i8Bit && IROp->Size != OpSize::i16Bit) {
    return nullptr;
  }

  const uint32_t Bits = IR::OpSizeAsBits(IROp->Size);
  const uint64_t Mask = (1ULL << Bits) - 1;
  Ref PairedAPFLG = kAPFLG ? FindPairedAPFLGFromCompare(CurrentIR, CodeNode, IROp, false) : nullptr;

  const auto* Src1Header = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
  const auto* Src2Header = CurrentIR.GetOp<IROp_Header>(IROp->Args[1]);
  const bool Src1IsRealGPR = Src1Header->Op != OP_INLINECONSTANT && Src1Header->Op != OP_INLINEENTRYPOINTOFFSET;
  const bool Src1Zext = IsZeroExtendedTo(CurrentIR, IROp->Args[0], Bits);
  const bool Src2Zext = IsZeroExtendedTo(CurrentIR, IROp->Args[1], Bits);

  bool CanInlineSrc2Imm = false;
  uint64_t MaskedSrc2Imm = 0;
  if (Src1IsRealGPR && (Src2Header->Op == OP_CONSTANT || Src2Header->Op == OP_INLINECONSTANT)) {
    MaskedSrc2Imm =
      (Src2Header->Op == OP_CONSTANT ? Src2Header->C<IR::IROp_Constant>()->Constant : Src2Header->C<IR::IROp_InlineConstant>()->Constant) & Mask;
    CanInlineSrc2Imm = ARMEmitter::IsImmAddSub(MaskedSrc2Imm);
  }

  if (LiveFlags & (FLAG_N | FLAG_V)) {
    // A 32-bit compare of zero-extended values gets N and V wrong, except V of
    // a compare with zero, which never overflows.
    if (!CanInlineSrc2Imm || MaskedSrc2Imm != 0) {
      return nullptr;
    }

    if (LiveFlags & FLAG_N) {
      IREmit->SetWriteCursorBefore(CodeNode);

      if (!PairedAPFLG) {
        // Shift the sign bit in place and compare that with zero.
        if (Src2Header->Op != OP_INLINECONSTANT) {
          Ref Zero = IREmit->_InlineConstant(0);
          IREmit->ReplaceNodeArgument(CodeNode, 1, Zero);
        }
        return nullptr;
      }

      // PF/AF are live too, and need the unshifted value. That compare has
      // everything but N, which is the top bit of the narrow value.
      Ref Src1Node = CurrentIR.GetNode(IROp->Args[0]);
      if (!Src1Zext) {
        Src1Node = IREmit->_Bfe(OpSize::i32Bit, Bits, 0, Src1Node);
      }
      Ref Zero = IREmit->_InlineConstant(0);
      IROp->Size = OpSize::i32Bit;
      IREmit->ReplaceNodeArgument(CodeNode, 0, Src1Node);
      IREmit->ReplaceNodeArgument(CodeNode, 1, Zero);
      IREmit->SetWriteCursor(CodeNode);
      IREmit->_RmifNZCV(Src1Node, Bits - 4, FLAG_N);
      IREmit->Remove(PairedAPFLG);
      return PairedAPFLG;
    }
  }

  // Case 1: Src1 is already zero-extended and Src2 is either zero-extended or
  // an inlinable narrow immediate. Unshifted 32-bit cmp computes identical Z, C
  // (CFInverted = true) and Apple APFLG PF/AF.
  if (Src1Zext && (Src2Zext || CanInlineSrc2Imm)) {
    IROp->Size = OpSize::i32Bit;
    if (CanInlineSrc2Imm) {
      IREmit->SetWriteCursorBefore(CodeNode);
      Ref NewImm = IREmit->_InlineConstant(MaskedSrc2Imm);
      IREmit->ReplaceNodeArgument(CodeNode, 1, NewImm);
    }
    if (PairedAPFLG) {
      IREmit->Remove(PairedAPFLG);
      return PairedAPFLG;
    }
    return nullptr;
  }

  // Case 2: Unextended real GPR compared against an inlinable narrow immediate
  // (e.g. cmp cl, 1; cmovbe). Emit explicit zero-extension + 32-bit cmp #imm
  // only when it strictly reduces instructions (either eliminating the
  // materialized constant or deleting a live paired APFLGFromCompare).
  if (Src1IsRealGPR && CanInlineSrc2Imm) {
    Ref Src2Node = CurrentIR.GetNode(IROp->Args[1]);
    const uint32_t EffectiveSrc2Uses = Src2Node->GetUses() - (PairedAPFLG ? 1U : 0U);
    if (EffectiveSrc2Uses == 1 || PairedAPFLG) {
      Ref Src1Node = CurrentIR.GetNode(IROp->Args[0]);
      IREmit->SetWriteCursorBefore(CodeNode);
      Ref ZextSrc1 = IREmit->_Bfe(OpSize::i32Bit, Bits, 0, Src1Node);
      Ref NewImm = IREmit->_InlineConstant(MaskedSrc2Imm);
      IROp->Size = OpSize::i32Bit;
      IREmit->ReplaceNodeArgument(CodeNode, 0, ZextSrc1);
      IREmit->ReplaceNodeArgument(CodeNode, 1, NewImm);
      if (PairedAPFLG) {
        IREmit->Remove(PairedAPFLG);
        return PairedAPFLG;
      }
    }
  }
  return nullptr;
}

void DeadFlagCalculationEliminination::SinkCarryInvert(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  // When an uninverted flag producer (e.g. ADD, TEST, 8/16-bit logical) feeds a CondJump
  // where FLAG_C is live on ONLY ONE successor edge (commonly the cold exit of a loop or
  // far-branch exit block), FlushRegisterCache emits OP_CARRYINVERT (`cfinv`) right before
  // the branch on the hot path. Sink `cfinv` into the single non-entry, single-predecessor
  // successor block that actually needs FLAG_C so the hot path executes zero `cfinv` ops.
  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op != IR::OP_CONDJUMP) {
      continue;
    }

    auto* CondOp = ExitOp->CW<IR::IROp_CondJump>();
    bool FlipCarryCond = false;
    if (CondOp->FromNZCV) {
      if (CondOp->Cond == CondClass::ULE || CondOp->Cond == CondClass::UGT) {
        continue;
      }
      FlipCarryCond = (CondOp->Cond == CondClass::ULT || CondOp->Cond == CondClass::UGE);
    }

    const bool TrueLiveC = (CFG.Get(CurrentIR, CondOp->TrueBlock)->Flags & FLAG_C) != 0;
    const bool FalseLiveC = (CFG.Get(CurrentIR, CondOp->FalseBlock)->Flags & FLAG_C) != 0;
    if (TrueLiveC == FalseLiveC) {
      continue;
    }

    const OrderedNodeWrapper LiveTargetWrap = TrueLiveC ? CondOp->TrueBlock : CondOp->FalseBlock;
    auto* LiveTargetInfo = CFG.Get(CurrentIR, LiveTargetWrap);
    const auto* LiveTargetBlock = CurrentIR.GetOp<IR::IROp_CodeBlock>(LiveTargetWrap);
    if (LiveTargetBlock->ID == BlockIROp->ID || LiveTargetBlock->EntryPoint || LiveTargetInfo->PredCount != 1) {
      continue;
    }

    auto PrevWrap = ExitNode->Header.Previous;
    Ref CarryInvNode = nullptr;
    while (!PrevWrap.IsInvalid()) {
      Ref Node = CurrentIR.GetNode(PrevWrap);
      const auto PrevOp = CurrentIR.GetOp<IR::IROp_Header>(Node)->Op;
      if (PrevOp == OP_CARRYINVERT) {
        CarryInvNode = Node;
        break;
      }
      if (PrevOp == OP_STOREREGISTER || PrevOp == OP_STOREPF || PrevOp == OP_STOREAF || PrevOp == OP_STOREAPFLG ||
          PrevOp == OP_INVALIDATEFLAGS || PrevOp == OP_GUESTOPCODE || PrevOp == OP_INLINECONSTANT) {
        PrevWrap = Node->Header.Previous;
        continue;
      }
      break;
    }

    if (!CarryInvNode) {
      continue;
    }

    if (FlipCarryCond) {
      CondOp->Cond = (CondOp->Cond == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
    }
    IREmit->Remove(CarryInvNode);
    IREmit->SetWriteCursor(CurrentIR.GetNode(LiveTargetBlock->Begin));
    IREmit->_CarryInvert();
  }
}

void DeadFlagCalculationEliminination::FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode) {
  // Skip past metadata and register/flag spills at the end -- they don't touch
  // NZCV or mutate SSA operands. Note: Jcc sets SideEffects=true so Core.cpp
  // emits OP_GUESTOPCODE before CondJump, and TESTOp emits OP_INVALIDATEFLAGS.
  auto PrevWrap = CodeNode->Header.Previous;
  while (true) {
    const auto PrevOp = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap)->Op;
    if (PrevOp == OP_STOREREGISTER || PrevOp == OP_STOREPF || PrevOp == OP_STOREAF || PrevOp == OP_GUESTOPCODE || PrevOp == OP_INVALIDATEFLAGS) {
      PrevWrap = CurrentIR.GetNode(PrevWrap)->Header.Previous;
      continue;
    }
    break;
  }

  auto IsGPRNode = [&](OrderedNodeWrapper Wrap) -> bool {
    const auto ArgOp = CurrentIR.GetOp<IR::IROp_Header>(Wrap)->Op;
    return ArgOp != OP_INLINECONSTANT && ArgOp != OP_INLINEENTRYPOINTOFFSET;
  };

  auto TryGetConst = [&](OrderedNodeWrapper Wrap, uint64_t& Value) -> bool {
    const auto Header = CurrentIR.GetOp<IR::IROp_Header>(Wrap);
    if (Header->Op == OP_INLINECONSTANT) {
      Value = Header->C<IR::IROp_InlineConstant>()->Constant;
      return true;
    }
    if (Header->Op == OP_CONSTANT) {
      Value = Header->C<IR::IROp_Constant>()->Constant;
      return true;
    }
    return false;
  };

  auto TryMatchSingleBitConst = [&](OrderedNodeWrapper Arg0, OrderedNodeWrapper Arg1, uint32_t Width, Ref& OutVal, Ref& OutConst,
                                    uint32_t& OutBit) -> bool {
    const uint64_t Mask = Width == 64 ? ~0ULL : ((1ULL << Width) - 1);
    uint64_t ConstVal {};
    if (TryGetConst(Arg1, ConstVal) && IsGPRNode(Arg0)) {
      const uint64_t Masked = ConstVal & Mask;
      if (std::has_single_bit(Masked)) {
        OutVal = CurrentIR.GetNode(Arg0);
        OutConst = CurrentIR.GetNode(Arg1);
        OutBit = std::countr_zero(Masked);
        return true;
      }
    } else if (TryGetConst(Arg0, ConstVal) && IsGPRNode(Arg1)) {
      const uint64_t Masked = ConstVal & Mask;
      if (std::has_single_bit(Masked)) {
        OutVal = CurrentIR.GetNode(Arg1);
        OutConst = CurrentIR.GetNode(Arg0);
        OutBit = std::countr_zero(Masked);
        return true;
      }
    }
    return false;
  };

  auto FoldToBitTest = [&](Ref ValNode, uint32_t Bit, bool BranchIfSet) {
    IREmit->SetWriteCursorBefore(CodeNode);
    Ref BitConst = IREmit->_InlineConstant(Bit);
    IREmit->ReplaceNodeArgument(CodeNode, 0, ValNode);
    IREmit->ReplaceNodeArgument(CodeNode, 1, BitConst);
    Op->FromNZCV = false;
    Op->Cond = BranchIfSet ? CondClass::TSTNZ : CondClass::TSTZ;
    Op->CompareSize = OpSize::iInvalid;
  };

  auto RemoveIfDeadConst = [&](Ref ConstNode) {
    if (ConstNode && CurrentIR.GetOp<IR::IROp_Header>(ConstNode)->Op == OP_CONSTANT && ConstNode->GetUses() == 0) {
      IREmit->Remove(ConstNode);
    }
  };

  auto TryMatchZeroCompareBitExtract = [&](Ref FirstNode, uint32_t CompareWidth, Ref& OutVal, Ref& OutConst, uint32_t& OutBit) -> bool {
    if (FirstNode->GetUses() != 1) {
      return false;
    }
    const auto* FirstOp = CurrentIR.GetOp<IR::IROp_Header>(FirstNode);
    if (FirstOp->Size < OpSize::i32Bit || FirstOp->Size > OpSize::i64Bit) {
      return false;
    }
    const uint32_t FirstWidth = IR::OpSizeAsBits(FirstOp->Size);
    if (FirstOp->Op == OP_AND) {
      return TryMatchSingleBitConst(FirstOp->Args[0], FirstOp->Args[1], std::min(FirstWidth, CompareWidth), OutVal, OutConst, OutBit);
    }
    if (FirstOp->Op == OP_BFE) {
      const auto* Bfe = FirstOp->C<IR::IROp_Bfe>();
      if (Bfe->Width == 1 && Bfe->lsb < FirstWidth && IsGPRNode(Bfe->Src)) {
        OutVal = CurrentIR.GetNode(Bfe->Src);
        OutConst = nullptr;
        OutBit = Bfe->lsb;
        return true;
      }
    }
    if (FirstOp->Op == OP_LSHR) {
      uint64_t ShiftAmt {};
      if (TryGetConst(FirstOp->Args[1], ShiftAmt) && ShiftAmt == FirstWidth - 1 && IsGPRNode(FirstOp->Args[0])) {
        OutVal = CurrentIR.GetNode(FirstOp->Args[0]);
        OutConst = CurrentIR.GetNode(FirstOp->Args[1]);
        OutBit = static_cast<uint32_t>(ShiftAmt);
        return true;
      }
    }
    return false;
  };

  // Peel single-use bit-positioning ops (BFE, LSHR, LSHL) feeding a bit-test branch.
  std::array<Ref, 4> DeadNodes {};
  uint32_t DeadNodeCount = 0;
  std::array<Ref, 4> PossibleDeadConsts {};
  uint32_t DeadConstCount = 0;

  auto PushDeadNode = [&](Ref Node) {
    if (Node && DeadNodeCount < DeadNodes.size()) {
      DeadNodes[DeadNodeCount++] = Node;
    }
  };
  auto PushDeadConst = [&](Ref Node) {
    if (!Node || DeadConstCount >= PossibleDeadConsts.size()) {
      return;
    }
    for (uint32_t i = 0; i < DeadConstCount; ++i) {
      if (PossibleDeadConsts[i] == Node) {
        return;
      }
    }
    PossibleDeadConsts[DeadConstCount++] = Node;
  };

  auto PeelBitTestSource = [&](Ref& ValNode, uint32_t& Bit) {
    while (DeadNodeCount < DeadNodes.size() && ValNode && ValNode->GetUses() == 1) {
      const auto* ValOp = CurrentIR.GetOp<IR::IROp_Header>(ValNode);
      if (ValOp->Size < OpSize::i32Bit || ValOp->Size > OpSize::i64Bit) {
        break;
      }
      const uint32_t ValWidth = IR::OpSizeAsBits(ValOp->Size);
      if (ValOp->Op == OP_BFE) {
        const auto* Bfe = ValOp->C<IR::IROp_Bfe>();
        if (Bit < Bfe->Width && Bfe->lsb + Bit < ValWidth && IsGPRNode(Bfe->Src)) {
          PushDeadNode(ValNode);
          ValNode = CurrentIR.GetNode(Bfe->Src);
          Bit += Bfe->lsb;
          continue;
        }
      } else if (ValOp->Op == OP_LSHR) {
        uint64_t ShiftAmt {};
        if (TryGetConst(ValOp->Args[1], ShiftAmt) && ShiftAmt < ValWidth && Bit + ShiftAmt < ValWidth && IsGPRNode(ValOp->Args[0])) {
          PushDeadNode(ValNode);
          PushDeadConst(CurrentIR.GetNode(ValOp->Args[1]));
          ValNode = CurrentIR.GetNode(ValOp->Args[0]);
          Bit += static_cast<uint32_t>(ShiftAmt);
          continue;
        }
      } else if (ValOp->Op == OP_LSHL) {
        uint64_t ShiftAmt {};
        if (TryGetConst(ValOp->Args[1], ShiftAmt) && ShiftAmt <= Bit && Bit < ValWidth && IsGPRNode(ValOp->Args[0])) {
          PushDeadNode(ValNode);
          PushDeadConst(CurrentIR.GetNode(ValOp->Args[1]));
          ValNode = CurrentIR.GetNode(ValOp->Args[0]);
          Bit -= static_cast<uint32_t>(ShiftAmt);
          continue;
        }
      }
      break;
    }
  };

  if (!Op->FromNZCV) {
    if ((Op->Cond == CondClass::EQ || Op->Cond == CondClass::NEQ) && Op->CompareSize >= OpSize::i32Bit && Op->CompareSize <= OpSize::i64Bit) {
      uint64_t ZeroVal {};
      if (IsGPRNode(Op->Cmp1) && TryGetConst(Op->Cmp2, ZeroVal) && ZeroVal == 0) {
        Ref FirstNode = CurrentIR.GetNode(Op->Cmp1);
        Ref ValNode {};
        Ref ConstNode {};
        uint32_t Bit {};
        if (TryMatchZeroCompareBitExtract(FirstNode, IR::OpSizeAsBits(Op->CompareSize), ValNode, ConstNode, Bit)) {
          PushDeadNode(FirstNode);
          PushDeadConst(ConstNode);
          PushDeadConst(CurrentIR.GetNode(Op->Cmp2));
          PeelBitTestSource(ValNode, Bit);
          FoldToBitTest(ValNode, Bit, Op->Cond == CondClass::NEQ);
          for (uint32_t i = 0; i < DeadNodeCount; ++i) {
            IREmit->Remove(DeadNodes[i]);
          }
          for (uint32_t i = 0; i < DeadConstCount; ++i) {
            RemoveIfDeadConst(PossibleDeadConsts[i]);
          }
        }
      }
    } else if (Op->Cond == CondClass::TSTZ || Op->Cond == CondClass::TSTNZ) {
      uint64_t BitVal {};
      if (IsGPRNode(Op->Cmp1) && TryGetConst(Op->Cmp2, BitVal) && BitVal < 64) {
        Ref ValNode = CurrentIR.GetNode(Op->Cmp1);
        uint32_t Bit = static_cast<uint32_t>(BitVal);
        PeelBitTestSource(ValNode, Bit);
        if (DeadNodeCount > 0) {
          FoldToBitTest(ValNode, Bit, Op->Cond == CondClass::TSTNZ);
          for (uint32_t i = 0; i < DeadNodeCount; ++i) {
            IREmit->Remove(DeadNodes[i]);
          }
          for (uint32_t i = 0; i < DeadConstCount; ++i) {
            RemoveIfDeadConst(PossibleDeadConsts[i]);
          }
        }
      }
    }
    return;
  }

  auto Prev = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap);
  if (Prev->Op == OP_AXFLAG) {
    // Pattern match a branch fed by AXFLAG.
    CondClass ArmCond = X86ToArmFloatCond(Op->Cond);
    if (ArmCond == CondClass::AL) {
      return;
    }

    Op->Cond = ArmCond;
  } else if (Prev->Op == OP_TESTNZ || Prev->Op == OP_TESTZ) {
    if (Prev->Size < OpSize::i8Bit || Prev->Size > OpSize::i64Bit) {
      return;
    }

    const uint32_t Width = IR::OpSizeAsBits(Prev->Size);
    if (Op->Cond == CondClass::EQ || Op->Cond == CondClass::NEQ) {
      Ref ValNode {};
      Ref ConstNode {};
      uint32_t Bit {};
      if (!TryMatchSingleBitConst(Prev->Args[0], Prev->Args[1], Width, ValNode, ConstNode, Bit)) {
        return;
      }

      PushDeadConst(ConstNode);
      PeelBitTestSource(ValNode, Bit);
      FoldToBitTest(ValNode, Bit, Op->Cond == CondClass::NEQ);
    } else if (Prev->Op == OP_TESTNZ &&
               (Op->Cond == CondClass::MI || Op->Cond == CondClass::PL || Op->Cond == CondClass::SLT || Op->Cond == CondClass::SGE)) {
      // TestNZ sets N to bit (Width - 1) of (Src1 & Src2) and clears V.
      // Self-test (x & x) or a constant mask with the sign bit set tests bit (Width - 1) of x.
      const uint32_t SignBit = Width - 1;
      const uint64_t SignMask = 1ULL << SignBit;
      Ref ValNode {};
      uint64_t ConstVal {};
      if (Prev->Args[0] == Prev->Args[1] && IsGPRNode(Prev->Args[0])) {
        ValNode = CurrentIR.GetNode(Prev->Args[0]);
      } else if (TryGetConst(Prev->Args[1], ConstVal) && (ConstVal & SignMask) != 0 && IsGPRNode(Prev->Args[0])) {
        ValNode = CurrentIR.GetNode(Prev->Args[0]);
        PushDeadConst(CurrentIR.GetNode(Prev->Args[1]));
      } else if (TryGetConst(Prev->Args[0], ConstVal) && (ConstVal & SignMask) != 0 && IsGPRNode(Prev->Args[1])) {
        ValNode = CurrentIR.GetNode(Prev->Args[1]);
        PushDeadConst(CurrentIR.GetNode(Prev->Args[0]));
      } else {
        return;
      }

      uint32_t Bit = SignBit;
      PeelBitTestSource(ValNode, Bit);
      const bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
      FoldToBitTest(ValNode, Bit, BranchIfSet);
    } else {
      return;
    }
  } else if (Prev->Op == OP_SUBNZCV) {
    if (Prev->Size < OpSize::i32Bit || Prev->Size > OpSize::i64Bit) {
      return;
    }

    auto FirstArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[0]);
    auto SecondArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[1]);
    if (FirstArg->Op == OP_INLINECONSTANT || SecondArg->Op != OP_INLINECONSTANT || SecondArg->C<IR::IROp_InlineConstant>()->Constant != 0) {
      return;
    }

    if (!IsGPRNode(Prev->Args[0])) {
      return;
    }

    if (Op->Cond == CondClass::NEQ || Op->Cond == CondClass::EQ) {
      Ref FirstNode = CurrentIR.GetNode(Prev->Args[0]);
      Ref ValNode {};
      Ref ConstNode {};
      uint32_t Bit {};
      if (TryMatchZeroCompareBitExtract(FirstNode, IR::OpSizeAsBits(Prev->Size), ValNode, ConstNode, Bit)) {
        PushDeadNode(FirstNode);
        PushDeadConst(ConstNode);
        PeelBitTestSource(ValNode, Bit);
        FoldToBitTest(ValNode, Bit, Op->Cond == CondClass::NEQ);
      } else {
        // We've matched. Fold the compare into branch.
        IREmit->ReplaceNodeArgument(CodeNode, 0, FirstNode);
        IREmit->ReplaceNodeArgument(CodeNode, 1, CurrentIR.GetNode(Prev->Args[1]));
        Op->FromNZCV = false;
        Op->CompareSize = Prev->Size;
      }
    } else if (Op->Cond == CondClass::MI || Op->Cond == CondClass::PL || Op->Cond == CondClass::SLT || Op->Cond == CondClass::SGE) {
      // x - 0 sets N to bit (Width - 1) of x and clears V.
      Ref ValNode = CurrentIR.GetNode(Prev->Args[0]);
      uint32_t Bit = IR::OpSizeAsBits(Prev->Size) - 1;
      PeelBitTestSource(ValNode, Bit);
      const bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
      FoldToBitTest(ValNode, Bit, BranchIfSet);
    } else {
      return;
    }
  } else {
    return;
  }

  // The compare/test/axflag sets flags but does not write registers. Flags are
  // dead after the jump. The jump does not read flags anymore.  There is no
  // intervening instruction. Therefore the compare is dead.
  IREmit->Remove(CurrentIR.GetNode(PrevWrap));
  for (uint32_t i = 0; i < DeadNodeCount; ++i) {
    IREmit->Remove(DeadNodes[i]);
  }
  for (uint32_t i = 0; i < DeadConstCount; ++i) {
    RemoveIfDeadConst(PossibleDeadConsts[i]);
  }
}

template<bool kAPFLG>
void DeadFlagCalculationEliminination::FoldNegImmAddSub(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp,
                                                        uint32_t LiveFlags) {
  if (IROp->Size < OpSize::i32Bit) {
    return;
  }

  IROps FlippedOp;
  bool IsNonFlagOp = false;
  switch (IROp->Op) {
  case OP_ADD:
    FlippedOp = OP_SUB;
    IsNonFlagOp = true;
    break;
  case OP_SUB:
    FlippedOp = OP_ADD;
    IsNonFlagOp = true;
    break;
  case OP_ADDWITHFLAGS: FlippedOp = OP_SUBWITHFLAGS; break;
  case OP_SUBWITHFLAGS: FlippedOp = OP_ADDWITHFLAGS; break;
  case OP_ADDNZCV: FlippedOp = OP_SUBNZCV; break;
  case OP_SUBNZCV: FlippedOp = OP_ADDNZCV; break;
  default: return;
  }

  // ALUOps.cpp requires Src1 to be a real GPR when Src2 is an inline constant.
  const auto Src1Op = CurrentIR.GetOp<IROp_Header>(IROp->Args[0])->Op;
  if (Src1Op == OP_INLINECONSTANT || Src1Op == OP_INLINEENTRYPOINTOFFSET) {
    return;
  }

  const auto Src2Header = CurrentIR.GetOp<IROp_Header>(IROp->Args[1]);
  if (Src2Header->Op != OP_CONSTANT) {
    return;
  }

  const uint64_t Val = Src2Header->C<IR::IROp_Constant>()->Constant;
  const int64_t SignedVal = IROp->Size == OpSize::i32Bit ? static_cast<int64_t>(static_cast<int32_t>(Val)) : static_cast<int64_t>(Val);
  if (SignedVal >= 0) {
    return;
  }

  const uint64_t AbsVal = 0ULL - static_cast<uint64_t>(SignedVal);
  if (!ARMEmitter::IsImmAddSub(AbsVal)) {
    return;
  }

  // Flipping ADD/SUB with a negative immediate preserves NZCV and PF, but changes
  // hardware AF unless the low 4 bits of the immediate are zero (no nibble carry/borrow).
  if (!IsNonFlagOp && kAPFLG && (LiveFlags & FLAG_A) && (AbsVal & 0xF) != 0) {
    return;
  }

  IROp->Op = FlippedOp;
  IREmit->SetWriteCursorBefore(CodeNode);
  Ref NewImm = IREmit->_InlineConstant(AbsVal);
  IREmit->ReplaceNodeArgument(CodeNode, 1, NewImm);
}

void DeadFlagCalculationEliminination::FoldCSSC(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  const uint32_t OrigSSACount = CurrentIR.GetSSACount();
  const unsigned LiveHostFlags = FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0);

  auto IsGPRNode = [&](OrderedNodeWrapper Wrap) -> bool {
    if (Wrap.IsInvalid()) {
      return false;
    }
    const auto* Op = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (Op->Op == OP_INLINECONSTANT || Op->Op == OP_INLINEENTRYPOINTOFFSET) {
      return false;
    }
    const auto Class = IR::GetRegClass(Op->Op);
    if (Class == RegClass::GPR || Class == RegClass::GPRFixed) {
      return true;
    }
    if (Class == RegClass::Complex) {
      RegClass SubClass = RegClass::Invalid;
      switch (Op->Op) {
      case OP_LOADCONTEXT: SubClass = Op->C<IROp_LoadContext>()->Class; break;
      case OP_LOADREGISTER: SubClass = Op->C<IROp_LoadRegister>()->Class; break;
      case OP_LOADCONTEXTINDEXED: SubClass = Op->C<IROp_LoadContextIndexed>()->Class; break;
      case OP_LOADMEM:
      case OP_LOADMEMTSO: SubClass = Op->C<IROp_LoadMem>()->Class; break;
      case OP_FILLREGISTER: SubClass = Op->C<IROp_FillRegister>()->Class; break;
      default: break;
      }
      return SubClass == RegClass::GPR || SubClass == RegClass::GPRFixed;
    }
    return false;
  };

  auto MatchMinMaxCond = [](CondClass Cond, bool Direct, bool AllowSigned, bool AllowUnsigned, bool AllowSignBitAsSigned) -> IROps {
    switch (Cond) {
    case CondClass::MI:
      if (!AllowSignBitAsSigned) {
        return OP_DUMMY;
      }
      [[fallthrough]];
    case CondClass::SLT:
    case CondClass::SLE:
      if (!AllowSigned) {
        return OP_DUMMY;
      }
      return Direct ? OP_SMIN : OP_SMAX;
    case CondClass::PL:
      if (!AllowSignBitAsSigned) {
        return OP_DUMMY;
      }
      [[fallthrough]];
    case CondClass::SGT:
    case CondClass::SGE:
      if (!AllowSigned) {
        return OP_DUMMY;
      }
      return Direct ? OP_SMAX : OP_SMIN;
    case CondClass::ULT:
    case CondClass::ULE:
      if (!AllowUnsigned) {
        return OP_DUMMY;
      }
      return Direct ? OP_UMIN : OP_UMAX;
    case CondClass::UGT:
    case CondClass::UGE:
      if (!AllowUnsigned) {
        return OP_DUMMY;
      }
      return Direct ? OP_UMAX : OP_UMIN;
    default: return OP_DUMMY;
    }
  };

  auto FitsMinMaxImm = [](IROps MinMaxOp, OpSize Size, uint64_t Val) -> bool {
    if (MinMaxOp == OP_SMIN || MinMaxOp == OP_SMAX) {
      const int64_t S = Size == OpSize::i32Bit ? static_cast<int32_t>(Val) : static_cast<int64_t>(Val);
      return S >= -128 && S <= 127;
    }
    const uint64_t U = Size == OpSize::i32Bit ? static_cast<uint32_t>(Val) : Val;
    return U <= 255;
  };

  auto EmitMinMax = [&](IROps MinMaxOp, OpSize Size, Ref Src1, Ref Src2) -> Ref {
    switch (MinMaxOp) {
    case OP_SMIN: return IREmit->_SMin(Size, Src1, Src2);
    case OP_SMAX: return IREmit->_SMax(Size, Src1, Src2);
    case OP_UMIN: return IREmit->_UMin(Size, Src1, Src2);
    case OP_UMAX: return IREmit->_UMax(Size, Src1, Src2);
    default: FEX_UNREACHABLE;
    }
  };

  auto RemoveIfDeadPure = [&](Ref Node) {
    if (!Node || Node->GetUses() != 0) {
      return;
    }
    const auto Op = CurrentIR.GetOp<IROp_Header>(Node)->Op;
    if (Op == OP_LOADREGISTER || Op == OP_CONSTANT || Op == OP_BFE || Op == OP_COPY) {
      IREmit->Remove(Node);
    }
  };

  if (CSSCScratch.DeadStamp.size() < OrigSSACount) {
    CSSCScratch.DeadStamp.resize(OrigSSACount, 0);
    CSSCScratch.CanonStamp.resize(OrigSSACount, 0);
    CSSCScratch.CanonOf.resize(OrigSSACount, nullptr);
  }
  if (++CSSCScratch.Gen == 0) {
    std::fill(CSSCScratch.DeadStamp.begin(), CSSCScratch.DeadStamp.end(), 0);
    std::fill(CSSCScratch.CanonStamp.begin(), CSSCScratch.CanonStamp.end(), 0);
    CSSCScratch.Gen = 1;
  }
  const uint32_t Gen = CSSCScratch.Gen;

  auto LookupCanon = [&](Ref Node) -> Ref {
    if (!Node) {
      return nullptr;
    }
    const uint32_t ID = CurrentIR.GetID(Node).Value;
    if (ID < OrigSSACount && CSSCScratch.CanonStamp[ID] == Gen && CSSCScratch.CanonOf[ID] != nullptr) {
      return CSSCScratch.CanonOf[ID];
    }
    return Node;
  };

  auto Strip32 = [&](Ref Node) -> Ref {
    Node = LookupCanon(Node);
    while (Node) {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_BFE) {
        const auto* Bfe = H->C<IROp_Bfe>();
        if (Bfe->lsb == 0 && Bfe->Width == 32) {
          Node = LookupCanon(CurrentIR.GetNode(Bfe->Src));
          continue;
        }
      }
      break;
    }
    return Node;
  };

  auto MaskForSize = [](OpSize Size, uint64_t Val) -> uint64_t {
    return Size == OpSize::i32Bit ? static_cast<uint32_t>(Val) : Val;
  };

  auto TryGetConst = [&](OrderedNodeWrapper Wrap, OpSize Size, uint64_t& Out) -> bool {
    if (Wrap.IsInvalid()) {
      return false;
    }
    const auto* RawOp = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (RawOp->Op == OP_INLINECONSTANT) {
      Out = MaskForSize(Size, RawOp->C<IROp_InlineConstant>()->Constant);
      return true;
    }
    Ref Node = Size == OpSize::i32Bit ? Strip32(CurrentIR.GetNode(Wrap)) : LookupCanon(CurrentIR.GetNode(Wrap));
    if (!Node) {
      return false;
    }
    const auto* Op = CurrentIR.GetOp<IROp_Header>(Node);
    if (Op->Op == OP_INLINECONSTANT) {
      Out = MaskForSize(Size, Op->C<IROp_InlineConstant>()->Constant);
      return true;
    }
    if (Op->Op == OP_CONSTANT) {
      Out = MaskForSize(Size, Op->C<IROp_Constant>()->Constant);
      return true;
    }
    return false;
  };

  auto SameVal = [&](OrderedNodeWrapper A, OrderedNodeWrapper B, OpSize Size) -> bool {
    uint64_t CA {}, CB {};
    const bool IsCA = TryGetConst(A, Size, CA);
    const bool IsCB = TryGetConst(B, Size, CB);
    if (IsCA || IsCB) {
      return IsCA && IsCB && CA == CB;
    }
    Ref NA = Size == OpSize::i32Bit ? Strip32(CurrentIR.GetNode(A)) : LookupCanon(CurrentIR.GetNode(A));
    Ref NB = Size == OpSize::i32Bit ? Strip32(CurrentIR.GetNode(B)) : LookupCanon(CurrentIR.GetNode(B));
    return NA != nullptr && NA == NB;
  };

  auto MatchesConst = [&](OrderedNodeWrapper A, OpSize Size, uint64_t Expected) -> bool {
    uint64_t CA {};
    return TryGetConst(A, Size, CA) && CA == MaskForSize(Size, Expected);
  };

  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    // Step 1: Backward flag-liveness scan to identify OP_NZCVSELECT nodes whose
    // host flags are completely dead after the select.
    bool HasCandidate = false;
    uint32_t FlagsRead = FLAG_ALL;
    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op == IR::OP_CONDJUMP) {
      auto Op = ExitOp->C<IR::IROp_CondJump>();
      FlagsRead = CFG.Get(CurrentIR, Op->TrueBlock)->Flags | CFG.Get(CurrentIR, Op->FalseBlock)->Flags;
    } else if (ExitOp->Op == IR::OP_JUMP) {
      FlagsRead = CFG.Get(CurrentIR, ExitOp->Args[0])->Flags;
    }

    auto Scan = CodeLast;
    while (true) {
      auto [CodeNode, IROp] = Scan();
      if (IROp->Op == OP_SELECT) {
        HasCandidate = true;
      } else if (IROp->Op == OP_NZCVSELECT) {
        const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
        if (ID < OrigSSACount && (FlagsRead & LiveHostFlags) == 0) {
          CSSCScratch.DeadStamp[ID] = Gen;
          HasCandidate = true;
        }
      }

      const FlagInfo Info = APFLG ? Classify<true>(IROp) : Classify<false>(IROp);
      if (!Info.Trivial()) {
        FlagsRead &= ~Info.Write();
        FlagsRead |= Info.Read();
      }

      if (Scan == CodeBegin) {
        break;
      }
      --Scan;
    }

    if (!HasCandidate) {
      continue;
    }

    // Step 2: Forward pass tracking canonical GPRFixed values and the latest
    // untouched flag producer within this block.
    std::array<Ref, 32> RegValue {};
    std::array<Ref, 32> RegStore {};
    std::array<uint32_t, 32> RegStoreReads {};
    std::array<Ref, 32> RegStoreLastRead {};
    std::array<Ref, 32> RegPrevStore {};
    std::array<uint32_t, 32> RegPrevStoreReads {};
    std::array<Ref, 32> RegPrevStoreLastRead {};
    Ref LastFlagNode = nullptr;

    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
      if (ID >= OrigSSACount) {
        continue;
      }

      const IROps OpCode = IROp->Op;

      if (OpCode == OP_GUESTOPCODE || OpCode == OP_INLINECONSTANT || OpCode == OP_INVALIDATEFLAGS) {
        continue;
      }

      if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if ((LoadOp->Class == RegClass::GPRFixed || LoadOp->Class == RegClass::GPR) && LoadOp->Reg < 32) {
          CSSCScratch.CanonStamp[ID] = Gen;
          if (RegValue[LoadOp->Reg] != nullptr) {
            CSSCScratch.CanonOf[ID] = RegValue[LoadOp->Reg];
          } else {
            RegValue[LoadOp->Reg] = CodeNode;
            CSSCScratch.CanonOf[ID] = CodeNode;
          }
          if (RegStore[LoadOp->Reg] != nullptr) {
            ++RegStoreReads[LoadOp->Reg];
            RegStoreLastRead[LoadOp->Reg] = CodeNode;
          }
        }
        continue;
      }

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if ((Phys.AsRegClass() == RegClass::GPRFixed || Phys.AsRegClass() == RegClass::GPR) && Phys.Reg < 32) {
          Ref Stored = CurrentIR.GetNode(IROp->Args[0]);
          RegValue[Phys.Reg] = LookupCanon(Stored);
          RegPrevStore[Phys.Reg] = RegStore[Phys.Reg];
          RegPrevStoreReads[Phys.Reg] = RegStoreReads[Phys.Reg];
          RegPrevStoreLastRead[Phys.Reg] = RegStoreLastRead[Phys.Reg];
          RegStore[Phys.Reg] = CodeNode;
          RegStoreReads[Phys.Reg] = 0;
          RegStoreLastRead[Phys.Reg] = nullptr;
        }
        continue;
      }

      if (OpCode == OP_COPY) {
        CSSCScratch.CanonStamp[ID] = Gen;
        CSSCScratch.CanonOf[ID] = LookupCanon(CurrentIR.GetNode(IROp->Args[0]));
        continue;
      }

      if (OpCode == OP_SELECT) {
        LastFlagNode = nullptr;
        const auto* SelOp = IROp->C<IROp_Select>();
        const OpSize Size = IROp->Size;
        if (SelOp->CompareSize == Size && (Size == OpSize::i32Bit || Size == OpSize::i64Bit) && IsGPRNode(SelOp->Cmp1)) {
          const bool Direct = SameVal(SelOp->TrueVal, SelOp->Cmp1, Size) && SameVal(SelOp->FalseVal, SelOp->Cmp2, Size);
          const bool Swapped = !Direct && SameVal(SelOp->TrueVal, SelOp->Cmp2, Size) && SameVal(SelOp->FalseVal, SelOp->Cmp1, Size);
          if (Direct || Swapped) {
            uint64_t Cmp2Const {};
            const bool Cmp2IsConst = TryGetConst(SelOp->Cmp2, Size, Cmp2Const);
            const IROps MinMaxOp = MatchMinMaxCond(SelOp->Cond, Direct, true, true, Cmp2IsConst && Cmp2Const == 0);
            if (MinMaxOp != OP_DUMMY) {
              Ref RegArg = CurrentIR.GetNode(Direct ? SelOp->TrueVal : SelOp->FalseVal);
              Ref OtherArg = CurrentIR.GetNode(Direct ? SelOp->FalseVal : SelOp->TrueVal);
              if (IsGPRNode(Direct ? SelOp->TrueVal : SelOp->FalseVal)) {
                const bool UseImm = Cmp2IsConst && FitsMinMaxImm(MinMaxOp, Size, Cmp2Const);
                if (UseImm || IsGPRNode(Direct ? SelOp->FalseVal : SelOp->TrueVal)) {
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref Src2 = UseImm ? static_cast<Ref>(IREmit->_InlineConstant(Cmp2Const)) : OtherArg;
                  Ref NewNode = EmitMinMax(MinMaxOp, Size, RegArg, Src2);
                  IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                  IREmit->Remove(CodeNode);
                  RemoveIfDeadPure(OtherArg);
                }
              }
            }
          }
        }
        continue;
      }

      if (OpCode == OP_NZCVSELECT) {
        Ref FlagNode = LastFlagNode;
        LastFlagNode = nullptr;

        const OpSize Size = IROp->Size;
        if (CSSCScratch.DeadStamp[ID] != Gen || !FlagNode || (Size != OpSize::i32Bit && Size != OpSize::i64Bit)) {
          continue;
        }

        const auto* SelOp = IROp->C<IROp_NZCVSelect>();
        const auto* FlagOp = CurrentIR.GetOp<IROp_Header>(FlagNode);
        if (FlagOp->Size != Size) {
          continue;
        }

        // Pattern A: CMP/TEST + CMOVcc -> SMin / SMax / UMin / UMax
        if (FlagOp->Op == OP_SUBNZCV || FlagOp->Op == OP_ADDNZCV || FlagOp->Op == OP_TESTNZ) {
          bool ValidCmp = false;
          OrderedNodeWrapper Cmp1 = FlagOp->Args[0];
          OrderedNodeWrapper Cmp2 = FlagOp->Args[1];
          bool Cmp2IsConst = false;
          uint64_t Cmp2Const = 0;
          bool AllowSigned = true;
          bool AllowUnsigned = false;
          bool AllowSignBitAsSigned = false;

          if (FlagOp->Op == OP_SUBNZCV && IsGPRNode(Cmp1)) {
            ValidCmp = true;
            AllowUnsigned = true;
            Cmp2IsConst = TryGetConst(Cmp2, Size, Cmp2Const);
            AllowSignBitAsSigned = Cmp2IsConst && Cmp2Const == 0;
          } else if (FlagOp->Op == OP_ADDNZCV && IsGPRNode(Cmp1)) {
            uint64_t AddImm {};
            if (TryGetConst(Cmp2, Size, AddImm) && AddImm >= 1 && AddImm <= 128) {
              // SubWithFlags lowers `cmp a, -K` (1 <= K <= 128) to `adds a, #K`.
              // For signed comparisons (N, Z, V only), `a + K < 0` iff `a < -K`.
              ValidCmp = true;
              AllowUnsigned = false;
              Cmp2IsConst = true;
              Cmp2Const = MaskForSize(Size, static_cast<uint64_t>(-static_cast<int64_t>(AddImm)));
            }
          } else if (FlagOp->Op == OP_TESTNZ && IsGPRNode(Cmp1) && SameVal(Cmp1, Cmp2, Size)) {
            // Self-test `test a, a` sets N/Z from `a` and clears V, matching `cmp a, 0` for signed conditions.
            ValidCmp = true;
            AllowUnsigned = false;
            Cmp2IsConst = true;
            Cmp2Const = 0;
            AllowSignBitAsSigned = true;
          }

          if (ValidCmp) {
            const bool Direct = SameVal(SelOp->TrueVal, Cmp1, Size) &&
                                (Cmp2IsConst ? MatchesConst(SelOp->FalseVal, Size, Cmp2Const) : SameVal(SelOp->FalseVal, Cmp2, Size));
            const bool Swapped = !Direct && SameVal(SelOp->FalseVal, Cmp1, Size) &&
                                 (Cmp2IsConst ? MatchesConst(SelOp->TrueVal, Size, Cmp2Const) : SameVal(SelOp->TrueVal, Cmp2, Size));

            if (Direct || Swapped) {
              const IROps MinMaxOp = MatchMinMaxCond(SelOp->Cond, Direct, AllowSigned, AllowUnsigned, AllowSignBitAsSigned);
              const OrderedNodeWrapper RegWrap = Direct ? SelOp->TrueVal : SelOp->FalseVal;
              const OrderedNodeWrapper OtherWrap = Direct ? SelOp->FalseVal : SelOp->TrueVal;
              if (MinMaxOp != OP_DUMMY && IsGPRNode(RegWrap)) {
                Ref RegArg = CurrentIR.GetNode(RegWrap);
                Ref OtherArg = CurrentIR.GetNode(OtherWrap);
                const bool UseImm = Cmp2IsConst && FitsMinMaxImm(MinMaxOp, Size, Cmp2Const);
                if (UseImm || IsGPRNode(OtherWrap)) {
                  Ref CmpArg0 = CurrentIR.GetNode(FlagOp->Args[0]);
                  Ref CmpArg1 = CurrentIR.GetNode(FlagOp->Args[1]);
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref Src2 = UseImm ? static_cast<Ref>(IREmit->_InlineConstant(Cmp2Const)) : OtherArg;
                  Ref NewNode = EmitMinMax(MinMaxOp, Size, RegArg, Src2);
                  IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                  IREmit->Remove(CodeNode);
                  IREmit->Remove(FlagNode);
                  if (UseImm) {
                    RemoveIfDeadPure(OtherArg);
                  }
                  RemoveIfDeadPure(CmpArg0);
                  if (CmpArg1 != CmpArg0) {
                    RemoveIfDeadPure(CmpArg1);
                  }
                  continue;
                }
              }
            }
          }
        }

        // Pattern B: NEG (SubWithFlags(0, X)) + CMOVcc -> Abs(X)
        if (FlagOp->Op == OP_SUBWITHFLAGS && FlagNode->GetUses() == 1 && MatchesConst(FlagOp->Args[0], Size, 0) &&
            IsGPRNode(FlagOp->Args[1])) {
          const OrderedNodeWrapper XWrap = FlagOp->Args[1];

          auto IsFlagNodeVal = [&](OrderedNodeWrapper W) -> bool {
            Ref N = Size == OpSize::i32Bit ? Strip32(CurrentIR.GetNode(W)) : LookupCanon(CurrentIR.GetNode(W));
            return N == FlagNode;
          };

          const bool OrigIsTrue = SameVal(SelOp->TrueVal, XWrap, Size) && IsFlagNodeVal(SelOp->FalseVal);
          const bool OrigIsFalse = !OrigIsTrue && SameVal(SelOp->FalseVal, XWrap, Size) && IsFlagNodeVal(SelOp->TrueVal);
          bool CondMatchesAbs = false;
          if (OrigIsTrue) {
            CondMatchesAbs = SelOp->Cond == CondClass::MI || SelOp->Cond == CondClass::SLT || SelOp->Cond == CondClass::SLE;
          } else if (OrigIsFalse) {
            CondMatchesAbs = SelOp->Cond == CondClass::PL || SelOp->Cond == CondClass::SGE || SelOp->Cond == CondClass::SGT;
          }

          if (CondMatchesAbs) {
            const OrderedNodeWrapper OrigWrap = OrigIsTrue ? SelOp->TrueVal : SelOp->FalseVal;
            const OrderedNodeWrapper NegWrap = OrigIsTrue ? SelOp->FalseVal : SelOp->TrueVal;
            if (IsGPRNode(OrigWrap) && IsGPRNode(NegWrap)) {
              Ref OrigArg = CurrentIR.GetNode(OrigWrap);
              Ref NegArg = CurrentIR.GetNode(NegWrap);

              // Subcase B1: Direct SSA use of SubWithFlags by NZCVSelect.
              if (NegArg == FlagNode) {
                Ref ZeroArg = CurrentIR.GetNode(FlagOp->Args[0]);
                Ref SrcXArg = CurrentIR.GetNode(FlagOp->Args[1]);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref AbsNode = IREmit->_Abs(Size, OrigArg);
                IREmit->ReplaceUsesWithAfter(CodeNode, AbsNode, CurrentIR.at(CodeNode));
                IREmit->Remove(CodeNode);
                IREmit->Remove(FlagNode);
                RemoveIfDeadPure(ZeroArg);
                RemoveIfDeadPure(SrcXArg);
                continue;
              }

              // Subcase B2: NEG stored into GPRFixed R, immediately reloaded by CMOV,
              // and CMOV's result is immediately stored back to the same GPRFixed R
              // with no intervening reads of R or potentially-faulting side effects.
              const auto* NegArgOp = CurrentIR.GetOp<IROp_Header>(NegArg);
              if (NegArgOp->Op == OP_LOADREGISTER && NegArg->GetUses() == 1 && !CodeNode->Header.Next.IsInvalid()) {
                const auto* NegLoadOp = NegArgOp->C<IROp_LoadRegister>();
                if ((NegLoadOp->Class == RegClass::GPRFixed || NegLoadOp->Class == RegClass::GPR) && NegLoadOp->Reg < 32) {
                  const uint8_t R = NegLoadOp->Reg;
                  Ref St1 = RegStore[R];
                  Ref NextNode = CurrentIR.GetNode(CodeNode->Header.Next);
                  const auto* NextOp = CurrentIR.GetOp<IROp_Header>(NextNode);
                  if (St1 && RegStoreReads[R] == 1 && CurrentIR.GetNode(CurrentIR.GetOp<IROp_Header>(St1)->Args[0]) == FlagNode &&
                      NextOp->Op == OP_STOREREGISTER &&
                      (PhysicalRegister(NextNode).AsRegClass() == RegClass::GPRFixed ||
                       PhysicalRegister(NextNode).AsRegClass() == RegClass::GPR) &&
                      PhysicalRegister(NextNode).Reg == R &&
                      CurrentIR.GetNode(NextOp->Args[0]) == CodeNode) {
                    Ref ZeroArg = CurrentIR.GetNode(FlagOp->Args[0]);
                    Ref NegSrc = CurrentIR.GetNode(FlagOp->Args[1]);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref AbsNode = IREmit->_Abs(Size, OrigArg);
                    IREmit->ReplaceUsesWithAfter(CodeNode, AbsNode, CurrentIR.at(CodeNode));
                    IREmit->Remove(CodeNode);
                    IREmit->Remove(NegArg);
                    IREmit->Remove(St1);
                    IREmit->Remove(FlagNode);
                    RemoveIfDeadPure(ZeroArg);

                    // If NEG read R from an immediately preceding mov R, orig (St0)
                    // whose only consumer was NEG, remove that now-dead store as well.
                    const auto* NegSrcOp = CurrentIR.GetOp<IROp_Header>(NegSrc);
                    if (NegSrc->GetUses() == 0 && NegSrcOp->Op == OP_LOADREGISTER &&
                        NegSrcOp->C<IROp_LoadRegister>()->Class == NegLoadOp->Class &&
                        NegSrcOp->C<IROp_LoadRegister>()->Reg == R) {
                      IREmit->Remove(NegSrc);
                      if (Ref St0 = RegPrevStore[R]; St0 && RegPrevStoreReads[R] == 1 && RegPrevStoreLastRead[R] == NegSrc) {
                        Ref St0Src = CurrentIR.GetNode(CurrentIR.GetOp<IROp_Header>(St0)->Args[0]);
                        IREmit->Remove(St0);
                        if (St0Src->GetUses() == 0) {
                          const auto* St0SrcOp = CurrentIR.GetOp<IROp_Header>(St0Src);
                          Ref InnerSrc = nullptr;
                          if (St0SrcOp->Op == OP_BFE || St0SrcOp->Op == OP_COPY) {
                            InnerSrc = CurrentIR.GetNode(St0SrcOp->Args[0]);
                          }
                          RemoveIfDeadPure(St0Src);
                          RemoveIfDeadPure(InnerSrc);
                        }
                      }
                    } else {
                      RemoveIfDeadPure(NegSrc);
                    }

                    RegStore[R] = nullptr;
                    RegStoreReads[R] = 0;
                    RegStoreLastRead[R] = nullptr;
                    RegPrevStore[R] = nullptr;
                    RegPrevStoreReads[R] = 0;
                    RegPrevStoreLastRead[R] = nullptr;
                    continue;
                  }
                }
              }
            }
          }
        }
        continue;
      }

      // Update flag-producer tracking and conservatively invalidate across
      // side-effecting or flag-reading instructions.
      const FlagInfo Info = APFLG ? Classify<true>(IROp) : Classify<false>(IROp);
      if ((Info.Read() & LiveHostFlags) != 0) {
        LastFlagNode = nullptr;
      }
      if ((Info.Write() & LiveHostFlags) != 0) {
        if (OpCode == OP_SUBNZCV || OpCode == OP_ADDNZCV || OpCode == OP_TESTNZ || OpCode == OP_SUBWITHFLAGS) {
          LastFlagNode = CodeNode;
        } else {
          LastFlagNode = nullptr;
        }
      }

      if (IR::HasSideEffects(OpCode) && OpCode != OP_SUBNZCV && OpCode != OP_ADDNZCV && OpCode != OP_TESTNZ &&
          OpCode != OP_SUBWITHFLAGS && OpCode != OP_STOREPF && OpCode != OP_STOREAF) {
        LastFlagNode = nullptr;
        RegValue.fill(nullptr);
        RegStore.fill(nullptr);
        RegStoreReads.fill(0);
        RegStoreLastRead.fill(nullptr);
        RegPrevStore.fill(nullptr);
        RegPrevStoreReads.fill(0);
        RegPrevStoreLastRead.fill(nullptr);
      }
    }
  }
}

// The folds below each walk all IR, but most blocks have nothing for them to change. One walk finds the blocks that do.
// Each bit stands for ops that its fold can't do anything without. All values are local to a block, so an op in another block
// never counts. A fold that learns a new pattern has to add the ops that the pattern needs here.
enum FoldCandidate : uint8_t {
  // FoldVectorBitwise: an or/xor, a broadcast element to multiply by, a multiply to accumulate, an inversion, or a compare that
  // may be with zero.
  FOLD_VECTOR_BITWISE = 1U << 0,
  // FoldScalarZeroInsert: an insert into a vector, or a zero vector whose store can die.
  FOLD_SCALAR_ZERO_INSERT = 1U << 1,
  // FoldBitwiseExtrAndBitfield: a left or logical right shift, or an inversion, that feeds another op.
  FOLD_BITFIELD = 1U << 2,
  // FoldShiftedALU: a shift, or an addition of a value to itself, that feeds another op.
  FOLD_SHIFTED_ALU = 1U << 3,
  // FoldSignExtendAndNarrowBfe: a bitfield extract.
  FOLD_BFE = 1U << 4,
};

constexpr auto FoldCandidates = [] {
  std::array<uint8_t, OP_LAST + 1> Ret {};
  for (auto Op : {OP_VOR, OP_VXOR, OP_VDUPELEMENT, OP_VMUL, OP_VMULELEMENT, OP_VNOT, OP_VCMPEQ, OP_VCMPGT}) {
    Ret[Op] |= FOLD_VECTOR_BITWISE;
  }
  for (auto Op : {OP_LOADNAMEDVECTORCONSTANT, OP_VECTORIMM, OP_VINSELEMENT, OP_VSTOFGPRINSERT, OP_VSTOFVECTORINSERT, OP_VFADDSCALARINSERT,
                  OP_VFSUBSCALARINSERT, OP_VFMULSCALARINSERT, OP_VFDIVSCALARINSERT, OP_VFSQRTSCALARINSERT, OP_VFTOFSCALARINSERT}) {
    Ret[Op] |= FOLD_SCALAR_ZERO_INSERT;
  }
  for (auto Op : {OP_LSHL, OP_LSHR, OP_NOT}) {
    // FoldBitwiseExtrAndBitfield makes bitfield extracts, which FoldSignExtendAndNarrowBfe then looks at.
    Ret[Op] |= FOLD_BITFIELD | FOLD_BFE;
  }
  for (auto Op : {OP_LSHL, OP_LSHR, OP_ASHR, OP_ROR}) {
    Ret[Op] |= FOLD_SHIFTED_ALU;
  }
  for (auto Op : {OP_BFE, OP_SBFE}) {
    Ret[Op] |= FOLD_BFE;
  }
  return Ret;
}();

void DeadFlagCalculationEliminination::FindFoldCandidates(IRListView& CurrentIR) {
  BlockCandidates.assign(CurrentIR.GetHeader()->BlockCount, 0);

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    uint8_t Found = 0;
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      Found |= FoldCandidates[IROp->Op];

      if (IROp->Op == OP_ADD && !(Found & FOLD_SHIFTED_ALU)) {
        // x + x is x << 1. MatchShiftOp takes the same value twice, or two loads of one register.
        const auto Src1 = IROp->Args[0];
        const auto Src2 = IROp->Args[1];
        if (Src1 == Src2 ||
            (CurrentIR.GetOp<IROp_Header>(Src2)->Op == OP_LOADREGISTER && CurrentIR.GetOp<IROp_Header>(Src1)->Op == OP_LOADREGISTER)) {
          Found |= FOLD_SHIFTED_ALU;
        }
      }
    }
    BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] = Found;
  }
}

void DeadFlagCalculationEliminination::FoldVectorBitwise(IREmitter* IREmit, IRListView& CurrentIR) {
  const uint32_t OrigSSACount = CurrentIR.GetSSACount();
  if (VecScratch.Stamp.size() < OrigSSACount) {
    VecScratch.Stamp.resize(OrigSSACount, 0);
    VecScratch.StoreKilled.resize(OrigSSACount, 0);
    VecScratch.StoreReads.resize(OrigSSACount, 0);
    VecScratch.CanonOf.resize(OrigSSACount, nullptr);
    VecScratch.LoadVal.resize(OrigSSACount, nullptr);
    VecScratch.LoadStore.resize(OrigSSACount, nullptr);
  }
  if (VecScratch.RemovedStamp.size() < OrigSSACount) {
    VecScratch.RemovedStamp.resize(OrigSSACount, 0);
  }

  auto IsAvxHighOffset = [](uint32_t Offset, uint32_t Bytes) -> bool {
    constexpr uint32_t AvxHighStart = offsetof(Core::CPUState, avx_high);
    constexpr uint32_t AvxHighEnd = AvxHighStart + sizeof(Core::CPUState::avx_high);
    return Offset >= AvxHighStart && Offset < AvxHighEnd && Bytes <= AvxHighEnd - Offset;
  };

  // True if IROp cannot fault, exit the block, or read/write architectural FPRFixed regs
  // outside explicit OP_LOADREGISTER / OP_STOREREGISTER.
  // OP_GUESTOPCODE (emitted at fault boundaries) and memory-reading ops lacking the
  // SideEffects flag (OP_VBROADCASTFROMMEM, OP_LOADMEMX87SVEOPTPREDICATE) are barriers.
  auto IsSafeIntervening = [&](IROp_Header* IROp) -> bool {
    const IROps Op = IROp->Op;
    if (Op == OP_GUESTOPCODE || Op == OP_VBROADCASTFROMMEM || Op == OP_LOADMEMX87SVEOPTPREDICATE) {
      return false;
    }
    if (!IR::HasSideEffects(Op)) {
      return true;
    }
    switch (Op) {
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_INVALIDATEFLAGS:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SUBWITHFLAGS:
    case OP_ADDWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV: return true;
    case OP_STORECONTEXT: {
      const auto* CtxOp = IROp->C<IROp_StoreContext>();
      return IsAvxHighOffset(CtxOp->Offset, IR::OpSizeAsBits(IROp->Size) / 8);
    }
    case OP_STORECONTEXTPAIR: {
      const auto* CtxOp = IROp->C<IROp_StoreContextPair>();
      return IsAvxHighOffset(CtxOp->Offset, 2 * (IR::OpSizeAsBits(IROp->Size) / 8));
    }
    default: return false;
    }
  };

  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    if (!(BlockCandidates[BlockIROp->ID] & FOLD_VECTOR_BITWISE)) {
      continue;
    }

    auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    if (++VecScratch.Gen == 0) {
      std::fill(VecScratch.Stamp.begin(), VecScratch.Stamp.end(), 0);
      std::fill(VecScratch.RemovedStamp.begin(), VecScratch.RemovedStamp.end(), 0);
      VecScratch.Gen = 1;
    }
    const uint32_t Gen = VecScratch.Gen;

    // Step 1: Backward scan to check if this block has any vector candidates
    // and to mark FPR StoreRegister nodes that are overwritten before any fault
    // or block exit along with their exact intra-block LoadRegister read count.
    bool HasCandidate = false;
    bool HasMultiply = false;
    bool HasIntAddSub = false;
    bool HasNotConsumer = false;
    bool HasZeroCmpConsumer = false;
    uint32_t KilledMask = 0;
    std::array<OpSize, 32> KilledSize {};
    std::array<uint32_t, 32> ReadsAfter {};

    auto IsZeroVectorProducer = [](const IROp_Header* H) -> bool {
      if (H->Op == OP_LOADNAMEDVECTORCONSTANT) {
        return H->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
      }
      if (H->Op == OP_VECTORIMM) {
        return H->C<IROp_VectorImm>()->Immediate == 0;
      }
      return false;
    };

    auto Scan = CodeLast;
    while (true) {
      auto [CodeNode, IROp] = Scan();
      const IROps OpCode = IROp->Op;
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;

      if (OpCode == OP_VOR || OpCode == OP_VXOR || (HasMultiply && OpCode == OP_VDUPELEMENT) ||
          (HasIntAddSub && (OpCode == OP_VMUL || OpCode == OP_VMULELEMENT)) || (HasNotConsumer && OpCode == OP_VNOT) ||
          (HasZeroCmpConsumer && IsZeroVectorProducer(IROp))) {
        HasCandidate = true;
      }
      HasMultiply |=
        OpCode == OP_VFMUL || OpCode == OP_VFMLA || OpCode == OP_VFNMLA || OpCode == OP_VFMLS || OpCode == OP_VFNMLS || OpCode == OP_VMUL;
      HasIntAddSub |= (OpCode == OP_VADD || OpCode == OP_VSUB) && IROp->Size == OpSize::i128Bit &&
                      (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit);
      HasNotConsumer |= OpCode == OP_VAND || OpCode == OP_VOR || OpCode == OP_VBSL || OpCode == OP_VNOT;
      HasZeroCmpConsumer |= (OpCode == OP_VCMPEQ || OpCode == OP_VCMPGT) && IROp->Size == OpSize::i128Bit;

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if ((Phys.AsRegClass() == RegClass::FPRFixed || Phys.AsRegClass() == RegClass::FPR) && Phys.Reg < 32) {
          if (ID < OrigSSACount) {
            const bool Killed = (KilledMask & (1U << Phys.Reg)) != 0 && IROp->Size <= KilledSize[Phys.Reg];
            VecScratch.StoreKilled[ID] = Killed ? 1 : 0;
            VecScratch.StoreReads[ID] = ReadsAfter[Phys.Reg];
          }
          KilledMask |= (1U << Phys.Reg);
          KilledSize[Phys.Reg] = IROp->Size;
          ReadsAfter[Phys.Reg] = 0;
        }
      } else if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if ((LoadOp->Class == RegClass::FPRFixed || LoadOp->Class == RegClass::FPR) && LoadOp->Reg < 32) {
          ++ReadsAfter[LoadOp->Reg];
        }
      } else if (!IsSafeIntervening(IROp)) {
        KilledMask = 0;
        ReadsAfter.fill(0);
      }

      if (Scan == CodeBegin) {
        break;
      }
      --Scan;
    }

    if (!HasCandidate) {
      continue;
    }

    // Step 2: Forward scan tracking local FPR values and canonical equivalences,
    // folding both direct-SSA and killed-FPR-register chains.
    struct FPRSlot {
      Ref Val = nullptr;
      Ref Store = nullptr;
      OpSize Size = OpSize::iInvalid;
    };
    std::array<FPRSlot, 32> Slots {};

    auto MarkLocal = [&](Ref Node) {
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      if (NodeID >= VecScratch.Stamp.size()) {
        const size_t NewSize = std::max<size_t>(VecScratch.Stamp.size() * 2, static_cast<size_t>(NodeID) + 16);
        VecScratch.Stamp.resize(NewSize, 0);
        VecScratch.StoreKilled.resize(NewSize, 0);
        VecScratch.StoreReads.resize(NewSize, 0);
        VecScratch.CanonOf.resize(NewSize, nullptr);
        VecScratch.LoadVal.resize(NewSize, nullptr);
        VecScratch.LoadStore.resize(NewSize, nullptr);
      }
      VecScratch.Stamp[NodeID] = Gen;
      VecScratch.CanonOf[NodeID] = Node;
      VecScratch.LoadVal[NodeID] = nullptr;
      VecScratch.LoadStore[NodeID] = nullptr;
    };

    auto LookupCanon = [&](Ref Node) -> Ref {
      const uint32_t ID = CurrentIR.GetID(Node).Value;
      if (ID < VecScratch.Stamp.size() && VecScratch.Stamp[ID] == Gen && VecScratch.CanonOf[ID] != nullptr) {
        return VecScratch.CanonOf[ID];
      }
      return Node;
    };

    auto SameVal = [&](OrderedNodeWrapper A, OrderedNodeWrapper B) -> bool {
      if (A == B) {
        return true;
      }
      if (A.IsInvalid() || B.IsInvalid() || A.IsImmediate() || B.IsImmediate()) {
        return false;
      }
      return LookupCanon(CurrentIR.GetNode(A)) == LookupCanon(CurrentIR.GetNode(B));
    };

    struct MatchedInner {
      Ref OpNode = nullptr;
      IROp_Header* Op = nullptr;
      Ref LoadNode = nullptr;
      Ref StoreNode = nullptr;
    };

    auto MatchLocalSingleUse = [&](OrderedNodeWrapper Wrap, IROps ExpectedOp, OpSize Size, MatchedInner& Out) -> bool {
      if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
        return false;
      }
      const uint32_t ID = Wrap.ID().Value;
      if (ID >= VecScratch.Stamp.size() || VecScratch.Stamp[ID] != Gen) {
        return false;
      }
      Ref Node = CurrentIR.GetNode(Wrap);
      if (Node->GetUses() != 1) {
        return false;
      }
      IROp_Header* Header = CurrentIR.GetOp<IROp_Header>(Wrap);
      if (Header->Op == ExpectedOp && Header->Size == Size) {
        Out = {.OpNode = Node, .Op = Header, .LoadNode = nullptr, .StoreNode = nullptr};
        return true;
      }
      if (Header->Op == OP_LOADREGISTER && Header->Size == Size && VecScratch.LoadStore[ID] != nullptr) {
        Ref StoreNode = VecScratch.LoadStore[ID];
        Ref ValNode = VecScratch.LoadVal[ID];
        const uint32_t SID = CurrentIR.GetID(StoreNode).Value;
        const uint32_t VID = CurrentIR.GetID(ValNode).Value;
        if (SID < VecScratch.StoreKilled.size() && VecScratch.StoreKilled[SID] == 1 && VecScratch.StoreReads[SID] == 1 &&
            VID < VecScratch.Stamp.size() && VecScratch.Stamp[VID] == Gen && ValNode->GetUses() == 1) {
          IROp_Header* ValOp = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (ValOp->Op == ExpectedOp && ValOp->Size == Size) {
            Out = {.OpNode = ValNode, .Op = ValOp, .LoadNode = Node, .StoreNode = StoreNode};
            return true;
          }
        }
      }
      return false;
    };

    auto RemoveOnce = [&](Ref Node) -> bool {
      if (!Node) {
        return false;
      }
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      if (NodeID >= VecScratch.RemovedStamp.size()) {
        VecScratch.RemovedStamp.resize(std::max<size_t>(VecScratch.RemovedStamp.size() * 2, static_cast<size_t>(NodeID) + 16), 0);
      }
      if (VecScratch.RemovedStamp[NodeID] == Gen) {
        return false;
      }
      VecScratch.RemovedStamp[NodeID] = Gen;
      IREmit->Remove(Node);
      return true;
    };

    auto TryRemoveDead = [&](Ref Node) {
      if (Node && Node->GetUses() == 0) {
        RemoveOnce(Node);
      }
    };

    auto RemoveStore = [&](Ref StoreNode) {
      for (auto& Slot : Slots) {
        if (Slot.Store == StoreNode) {
          Slot = {};
        }
      }
      RemoveOnce(StoreNode);
    };

    auto RemoveInner = [&](const MatchedInner& M) {
      if (M.LoadNode) {
        TryRemoveDead(M.LoadNode);
      }
      if (M.StoreNode) {
        RemoveStore(M.StoreNode);
      }
      TryRemoveDead(M.OpNode);
    };

    auto MatchLocalZeroVector = [&](OrderedNodeWrapper Wrap, OpSize Size, MatchedInner& Out, bool& OutSingleUse) -> bool {
      Out = {};
      OutSingleUse = false;
      if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
        return false;
      }
      const uint32_t ID = Wrap.ID().Value;
      if (ID >= VecScratch.Stamp.size() || VecScratch.Stamp[ID] != Gen) {
        return false;
      }
      Ref Node = CurrentIR.GetNode(Wrap);
      IROp_Header* Header = CurrentIR.GetOp<IROp_Header>(Wrap);
      if (Header->Size == Size && IsZeroVectorProducer(Header)) {
        Out = {.OpNode = Node, .Op = Header, .LoadNode = nullptr, .StoreNode = nullptr};
        OutSingleUse = Node->GetUses() == 1;
        return true;
      }
      if (Header->Op == OP_LOADREGISTER && Header->Size == Size && VecScratch.LoadVal[ID] != nullptr) {
        Ref ValNode = VecScratch.LoadVal[ID];
        const uint32_t VID = CurrentIR.GetID(ValNode).Value;
        if (VID < VecScratch.Stamp.size() && VecScratch.Stamp[VID] == Gen) {
          IROp_Header* ValOp = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (ValOp->Size == Size && IsZeroVectorProducer(ValOp)) {
            Ref StoreNode = VecScratch.LoadStore[ID];
            Out = {.OpNode = ValNode, .Op = ValOp, .LoadNode = Node, .StoreNode = StoreNode};
            if (StoreNode != nullptr && Node->GetUses() == 1 && ValNode->GetUses() == 1) {
              const uint32_t SID = CurrentIR.GetID(StoreNode).Value;
              OutSingleUse = SID < VecScratch.StoreKilled.size() && VecScratch.StoreKilled[SID] == 1 && VecScratch.StoreReads[SID] == 1;
            }
            return true;
          }
        }
      }
      return false;
    };

    VecScratch.DeferredDeadLoads.clear();
    auto RemoveDeadLoads = [&](OrderedNodeWrapper A, OrderedNodeWrapper B) {
      auto DeferCleanup = [&](OrderedNodeWrapper W) {
        if (W.IsInvalid() || W.IsImmediate()) {
          return;
        }
        Ref N = CurrentIR.GetNode(W);
        const uint32_t NID = CurrentIR.GetID(N).Value;
        if (NID < VecScratch.RemovedStamp.size() && VecScratch.RemovedStamp[NID] == Gen) {
          return;
        }
        if (CurrentIR.GetOp<IROp_Header>(N)->Op == OP_LOADREGISTER &&
            std::find(VecScratch.DeferredDeadLoads.begin(), VecScratch.DeferredDeadLoads.end(), N) ==
              VecScratch.DeferredDeadLoads.end()) {
          VecScratch.DeferredDeadLoads.push_back(N);
        }
      };
      DeferCleanup(A);
      if (B != A) {
        DeferCleanup(B);
      }
    };

    auto It = CodeBegin;
    const auto End = CurrentIR.at(BlockIROp->Last);

    while (It != End) {
      auto Next = It;
      ++Next;

      auto [CodeNode, IROp] = It();
      const IROps OpCode = IROp->Op;
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;

      if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if ((LoadOp->Class == RegClass::FPRFixed || LoadOp->Class == RegClass::FPR) && LoadOp->Reg < 32 && ID < OrigSSACount) {
          VecScratch.Stamp[ID] = Gen;
          const auto& Slot = Slots[LoadOp->Reg];
          if (Slot.Val != nullptr && Slot.Size == IROp->Size) {
            VecScratch.CanonOf[ID] = LookupCanon(Slot.Val);
            VecScratch.LoadVal[ID] = Slot.Val;
            VecScratch.LoadStore[ID] = Slot.Store;
          } else {
            Slots[LoadOp->Reg] = {.Val = CodeNode, .Store = nullptr, .Size = IROp->Size};
            VecScratch.CanonOf[ID] = CodeNode;
            VecScratch.LoadVal[ID] = nullptr;
            VecScratch.LoadStore[ID] = nullptr;
          }
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if ((Phys.AsRegClass() == RegClass::FPRFixed || Phys.AsRegClass() == RegClass::FPR) && Phys.Reg < 32) {
          Ref Stored = CurrentIR.GetNode(IROp->Args[0]);
          Slots[Phys.Reg] = {.Val = Stored, .Store = CodeNode, .Size = IROp->Size};
        }
        It = Next;
        continue;
      }

      if (!IsSafeIntervening(IROp)) {
        Slots.fill({});
        It = Next;
        continue;
      }

      if (IsZeroVectorProducer(IROp) || OpCode == OP_VANDN || OpCode == OP_VDUPELEMENT || OpCode == OP_VMULELEMENT) {
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      // AdvSIMD 128-bit zero-compare folding:
      //   VCMPEQ(A, 0) / VCMPEQ(0, A) -> VCMPEQZ(A) (cmeq Vd, Vn, #0)
      //   VCMPGT(A, 0)                -> VCMPGTZ(A) (cmgt Vd, Vn, #0)
      //   VCMPGT(0, A)                -> VCMPLTZ(A) (cmlt Vd, Vn, #0)
      if ((OpCode == OP_VCMPEQ || OpCode == OP_VCMPGT) && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit ||
           IROp->ElementSize == OpSize::i64Bit)) {
        if (OpCode == OP_VCMPEQ && SameVal(IROp->Args[0], IROp->Args[1])) {
          // Track self-equality all-ones mask (pcmpeq x, x) for VXor -> VNot folding.
          MarkLocal(CodeNode);
          It = Next;
          continue;
        }
        MatchedInner ZeroM {};
        bool ZeroSingleUse = false;
        Ref Replacement = nullptr;
        if (OpCode == OP_VCMPEQ) {
          if (MatchLocalZeroVector(IROp->Args[1], OpSize::i128Bit, ZeroM, ZeroSingleUse)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Replacement = IREmit->_VCMPEQZ(OpSize::i128Bit, IROp->ElementSize, CurrentIR.GetNode(IROp->Args[0]));
          } else if (MatchLocalZeroVector(IROp->Args[0], OpSize::i128Bit, ZeroM, ZeroSingleUse)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Replacement = IREmit->_VCMPEQZ(OpSize::i128Bit, IROp->ElementSize, CurrentIR.GetNode(IROp->Args[1]));
          }
        } else {
          if (MatchLocalZeroVector(IROp->Args[1], OpSize::i128Bit, ZeroM, ZeroSingleUse)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Replacement = IREmit->_VCMPGTZ(OpSize::i128Bit, IROp->ElementSize, CurrentIR.GetNode(IROp->Args[0]));
          } else if (MatchLocalZeroVector(IROp->Args[0], OpSize::i128Bit, ZeroM, ZeroSingleUse)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Replacement = IREmit->_VCMPLTZ(OpSize::i128Bit, IROp->ElementSize, CurrentIR.GetNode(IROp->Args[1]));
          }
        }
        if (Replacement) {
          IREmit->ReplaceUsesWithAfter(CodeNode, Replacement, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          if (ZeroSingleUse) {
            RemoveInner(ZeroM);
          } else if (ZeroM.LoadNode) {
            TryRemoveDead(ZeroM.LoadNode);
          }
          It = Next;
          continue;
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_VNOT) {
        MatchedInner InnerNot {};
        if (MatchLocalSingleUse(IROp->Args[0], OP_VNOT, IROp->Size, InnerNot)) {
          Ref Orig = CurrentIR.GetNode(InnerNot.Op->Args[0]);
          if (CurrentIR.GetOp<IROp_Header>(Orig)->Size == IROp->Size) {
            IREmit->ReplaceUsesWithAfter(CodeNode, Orig, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            RemoveInner(InnerNot);
            It = Next;
            continue;
          }
        }
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (OpCode == OP_VAND) {
        const OpSize Size = IROp->Size;
        if (Size == OpSize::i64Bit || Size == OpSize::i128Bit || Size == OpSize::i256Bit) {
          auto TryFoldAndNot = [&](OrderedNodeWrapper NotWrap, OrderedNodeWrapper OtherWrap) -> bool {
            MatchedInner NotM {};
            if (SameVal(NotWrap, OtherWrap) || !MatchLocalSingleUse(NotWrap, OP_VNOT, Size, NotM)) {
              return false;
            }
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewNode = IREmit->_VAndn(Size, CurrentIR.GetNode(OtherWrap), CurrentIR.GetNode(NotM.Op->Args[0]));
            IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            RemoveInner(NotM);
            MarkLocal(NewNode);
            return true;
          };
          if (TryFoldAndNot(IROp->Args[0], IROp->Args[1]) || TryFoldAndNot(IROp->Args[1], IROp->Args[0])) {
            It = Next;
            continue;
          }
        }
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (OpCode == OP_VBSL) {
        const OpSize Size = IROp->Size;
        MatchedInner NotM {};
        if ((Size == OpSize::i64Bit || Size == OpSize::i128Bit || Size == OpSize::i256Bit) &&
            MatchLocalSingleUse(IROp->Args[0], OP_VNOT, Size, NotM)) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewNode =
            IREmit->_VBSL(Size, CurrentIR.GetNode(NotM.Op->Args[0]), CurrentIR.GetNode(IROp->Args[2]), CurrentIR.GetNode(IROp->Args[1]));
          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(NotM);
          It = Next;
          continue;
        }
        It = Next;
        continue;
      }

      // AArch64 can read one element of the second multiplicand directly. Keep FP operand
      // order (NaN selection) and never contract separate guest FP multiply/add instructions.
      const bool IsFMA = OpCode == OP_VFMLA || OpCode == OP_VFNMLA || OpCode == OP_VFMLS || OpCode == OP_VFNMLS;
      if ((OpCode == OP_VFMUL || IsFMA || OpCode == OP_VMUL) && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i32Bit || (OpCode != OP_VMUL && IROp->ElementSize == OpSize::i64Bit))) {
        Ref FoldedNode = nullptr;
        auto TryFoldElement = [&](unsigned LaneArg) {
          MatchedInner Dup {};
          if (!MatchLocalSingleUse(IROp->Args[LaneArg], OP_VDUPELEMENT, OpSize::i128Bit, Dup) || Dup.Op->ElementSize != IROp->ElementSize) {
            return false;
          }
          const auto* Broadcast = Dup.Op->C<IROp_VDupElement>();
          const auto Index = Broadcast->Index;
          if (Index >= 16 / OpSizeToSize(IROp->ElementSize)) {
            return false;
          }

          Ref Vector = CurrentIR.GetNode(IROp->Args[1 - LaneArg]);
          Ref Source = CurrentIR.GetNode(Broadcast->Vector);
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Result;
          if (OpCode == OP_VFMLA) {
            Result = IREmit->_VFMLAElement(IROp->ElementSize, Vector, Source, CurrentIR.GetNode(IROp->Args[2]), Index);
          } else if (OpCode == OP_VFNMLA) {
            Result = IREmit->_VFNMLAElement(IROp->ElementSize, Vector, Source, CurrentIR.GetNode(IROp->Args[2]), Index);
          } else if (OpCode == OP_VFMLS) {
            Result = IREmit->_VFMLSElement(IROp->ElementSize, Vector, Source, CurrentIR.GetNode(IROp->Args[2]), Index);
          } else if (OpCode == OP_VFNMLS) {
            Result = IREmit->_VFNMLSElement(IROp->ElementSize, Vector, Source, CurrentIR.GetNode(IROp->Args[2]), Index);
          } else if (OpCode == OP_VFMUL) {
            Result = IREmit->_VFMulElement(IROp->ElementSize, Vector, Source, Index);
          } else {
            Result = IREmit->_VMulElement(Vector, Source, Index);
          }
          IREmit->ReplaceUsesWithAfter(CodeNode, Result, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(Dup);
          FoldedNode = Result;
          return true;
        };
        if (!TryFoldElement(1) && OpCode == OP_VMUL) {
          TryFoldElement(0);
        }
        if (OpCode == OP_VMUL) {
          MarkLocal(FoldedNode ? FoldedNode : CodeNode);
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_VMUL && IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit)) {
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      // Fold single-use integer vector multiply into ARM64 MLA/MLS (and 32-bit element-indexed variants).
      // Wrapping integer arithmetic mod 2^N is exact, so combining multiply and add/sub preserves semantics.
      if ((OpCode == OP_VADD || OpCode == OP_VSUB) && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit)) {
        auto TryFoldIntMul = [&](unsigned MulArg) -> bool {
          MatchedInner Mul {};
          bool IsElem = false;
          if (IROp->ElementSize == OpSize::i32Bit && MatchLocalSingleUse(IROp->Args[MulArg], OP_VMULELEMENT, OpSize::i128Bit, Mul)) {
            IsElem = true;
          } else if (!MatchLocalSingleUse(IROp->Args[MulArg], OP_VMUL, OpSize::i128Bit, Mul) || Mul.Op->ElementSize != IROp->ElementSize) {
            return false;
          }

          Ref Addend = CurrentIR.GetNode(IROp->Args[1 - MulArg]);
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Result;
          if (IsElem) {
            const auto* MulElem = Mul.Op->C<IROp_VMulElement>();
            Ref Vector1 = CurrentIR.GetNode(MulElem->Vector1);
            Ref Vector2 = CurrentIR.GetNode(MulElem->Vector2);
            Result = OpCode == OP_VADD ? IREmit->_VMLAElement(Vector1, Vector2, Addend, MulElem->Index) :
                                         IREmit->_VMLSElement(Vector1, Vector2, Addend, MulElem->Index);
          } else {
            const auto* MulOp = Mul.Op->C<IROp_VMul>();
            Ref Vector1 = CurrentIR.GetNode(MulOp->Vector1);
            Ref Vector2 = CurrentIR.GetNode(MulOp->Vector2);
            Result = OpCode == OP_VADD ? IREmit->_VMLA(IROp->ElementSize, Vector1, Vector2, Addend) :
                                         IREmit->_VMLS(IROp->ElementSize, Vector1, Vector2, Addend);
          }
          IREmit->ReplaceUsesWithAfter(CodeNode, Result, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(Mul);
          return true;
        };

        // VSub(Addend, Product) = Addend - Product is non-commutative: only Args[1] can be the product.
        // For VAdd, prefer folding Args[1] first so Args[0] (typically the SSE/AVX destination) stays Addend.
        if (!TryFoldIntMul(1) && OpCode == OP_VADD) {
          TryFoldIntMul(0);
        }
        It = Next;
        continue;
      }

      if (OpCode != OP_VOR && OpCode != OP_VXOR) {
        It = Next;
        continue;
      }

      const OpSize Size = IROp->Size;
      const bool ValidVBSLSize = Size == OpSize::i64Bit || Size == OpSize::i128Bit || Size == OpSize::i256Bit;
      const OrderedNodeWrapper Arg0 = IROp->Args[0];
      const OrderedNodeWrapper Arg1 = IROp->Args[1];

      bool Folded = false;

      // Pattern 1 (all ARM64): VOr/VXor(VAnd(A, M), VAndn(B, M)) -> VBSL(M, A, B)
      // (A & M) and (B & ~M) have disjoint bit positions, so OR and XOR are identical.
      if (ValidVBSLSize) {
        auto TryMatchAndAndn = [&](OrderedNodeWrapper AndWrap, OrderedNodeWrapper AndnWrap) -> bool {
          MatchedInner AndM {}, AndnM {};
          if (!MatchLocalSingleUse(AndWrap, OP_VAND, Size, AndM) ||
              !MatchLocalSingleUse(AndnWrap, OP_VANDN, Size, AndnM)) {
            return false;
          }
          // VAndn(Vector1, Vector2) = Vector1 & ~Vector2
          const OrderedNodeWrapper FalseWrap = AndnM.Op->Args[0];
          const OrderedNodeWrapper MaskWrap = AndnM.Op->Args[1];
          OrderedNodeWrapper TrueWrap {};
          OrderedNodeWrapper AndMaskWrap {};
          if (SameVal(AndM.Op->Args[0], MaskWrap)) {
            AndMaskWrap = AndM.Op->Args[0];
            TrueWrap = AndM.Op->Args[1];
          } else if (SameVal(AndM.Op->Args[1], MaskWrap)) {
            AndMaskWrap = AndM.Op->Args[1];
            TrueWrap = AndM.Op->Args[0];
          } else {
            return false;
          }

          Ref MaskNode = LookupCanon(CurrentIR.GetNode(MaskWrap));
          Ref OldMaskA = CurrentIR.GetNode(AndMaskWrap);
          Ref OldMaskB = CurrentIR.GetNode(MaskWrap);
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewNode = IREmit->_VBSL(Size, MaskNode, CurrentIR.GetNode(TrueWrap), CurrentIR.GetNode(FalseWrap));
          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(AndM);
          RemoveInner(AndnM);
          auto CleanupDeadMaskLoad = [&](Ref OldMask) {
            if (OldMask == MaskNode || CurrentIR.GetOp<IROp_Header>(OldMask)->Op != OP_LOADREGISTER || OldMask->GetUses() != 0) {
              return;
            }
            if (!RemoveOnce(OldMask)) {
              return;
            }
            const uint32_t OldID = CurrentIR.GetID(OldMask).Value;
            if (OldID < OrigSSACount && VecScratch.Stamp[OldID] == Gen && VecScratch.LoadStore[OldID] != nullptr) {
              Ref CopyStore = VecScratch.LoadStore[OldID];
              const uint32_t CSID = CurrentIR.GetID(CopyStore).Value;
              if (CopyStore != AndM.StoreNode && CopyStore != AndnM.StoreNode && CSID < OrigSSACount &&
                  VecScratch.StoreKilled[CSID] == 1 && VecScratch.StoreReads[CSID] == 1) {
                RemoveStore(CopyStore);
              }
            }
          };
          CleanupDeadMaskLoad(OldMaskA);
          if (OldMaskB != OldMaskA) {
            CleanupDeadMaskLoad(OldMaskB);
          }
          return true;
        };

        Folded = TryMatchAndAndn(Arg0, Arg1) || TryMatchAndAndn(Arg1, Arg0);
      }

      // Pattern 2 (all ARM64):
      //   VXor(VAnd(VXor(A, B), M), B)  -> VBSL(M, A, B)
      //   VXor(VAndn(VXor(A, B), M), B) -> VBSL(M, B, A)
      if (!Folded && OpCode == OP_VXOR && ValidVBSLSize) {
        auto TryMatchXorMaskXor = [&](OrderedNodeWrapper MaskOpWrap, OrderedNodeWrapper BaseWrap) -> bool {
          MatchedInner MaskOpM {};
          bool InvertedMask = false;
          if (MatchLocalSingleUse(MaskOpWrap, OP_VAND, Size, MaskOpM)) {
            InvertedMask = false;
          } else if (MatchLocalSingleUse(MaskOpWrap, OP_VANDN, Size, MaskOpM)) {
            InvertedMask = true;
          } else {
            return false;
          }

          auto TryWithXorAndMask = [&](OrderedNodeWrapper XorWrap, OrderedNodeWrapper MaskWrap) -> bool {
            MatchedInner XorM {};
            if (!MatchLocalSingleUse(XorWrap, OP_VXOR, Size, XorM)) {
              return false;
            }
            OrderedNodeWrapper AltWrap {};
            OrderedNodeWrapper XorBaseWrap {};
            if (SameVal(XorM.Op->Args[0], BaseWrap)) {
              XorBaseWrap = XorM.Op->Args[0];
              AltWrap = XorM.Op->Args[1];
            } else if (SameVal(XorM.Op->Args[1], BaseWrap)) {
              XorBaseWrap = XorM.Op->Args[1];
              AltWrap = XorM.Op->Args[0];
            } else {
              return false;
            }

            Ref BaseNode = LookupCanon(CurrentIR.GetNode(BaseWrap));
            Ref OldBaseOuter = CurrentIR.GetNode(BaseWrap);
            Ref OldBaseInner = CurrentIR.GetNode(XorBaseWrap);
            Ref AltNode = CurrentIR.GetNode(AltWrap);
            Ref TrueNode = InvertedMask ? BaseNode : AltNode;
            Ref FalseNode = InvertedMask ? AltNode : BaseNode;
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewNode = IREmit->_VBSL(Size, CurrentIR.GetNode(MaskWrap), TrueNode, FalseNode);
            IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            RemoveInner(MaskOpM);
            RemoveInner(XorM);
            if (OldBaseOuter != BaseNode && CurrentIR.GetOp<IROp_Header>(OldBaseOuter)->Op == OP_LOADREGISTER) {
              TryRemoveDead(OldBaseOuter);
            }
            if (OldBaseInner != BaseNode && OldBaseInner != OldBaseOuter &&
                CurrentIR.GetOp<IROp_Header>(OldBaseInner)->Op == OP_LOADREGISTER) {
              TryRemoveDead(OldBaseInner);
            }
            return true;
          };

          if (InvertedMask) {
            // VAndn(Vector1, Vector2) = Vector1 & ~Vector2 (not commutative)
            return TryWithXorAndMask(MaskOpM.Op->Args[0], MaskOpM.Op->Args[1]);
          }
          return TryWithXorAndMask(MaskOpM.Op->Args[0], MaskOpM.Op->Args[1]) ||
                 TryWithXorAndMask(MaskOpM.Op->Args[1], MaskOpM.Op->Args[0]);
        };

        Folded = TryMatchXorMaskXor(Arg0, Arg1) || TryMatchXorMaskXor(Arg1, Arg0);
      }

      // Pattern 2b (AdvSIMD 64/128-bit): VOr(B, VNot(A)) -> VOrn(B, A) (orn)
      if (!Folded && OpCode == OP_VOR && (Size == OpSize::i64Bit || Size == OpSize::i128Bit)) {
        auto TryFoldOrNot = [&](OrderedNodeWrapper NotWrap, OrderedNodeWrapper OtherWrap) -> bool {
          MatchedInner NotM {};
          if (SameVal(NotWrap, OtherWrap) || !MatchLocalSingleUse(NotWrap, OP_VNOT, Size, NotM)) {
            return false;
          }
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewNode = IREmit->_VOrn(Size, CurrentIR.GetNode(OtherWrap), CurrentIR.GetNode(NotM.Op->Args[0]));
          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(NotM);
          return true;
        };

        Folded = TryFoldOrNot(Arg0, Arg1) || TryFoldOrNot(Arg1, Arg0);
      }

      // Pattern 2c (AdvSIMD 128-bit): VXor(A, VCMPEQ(X, X)) -> VNot(A) (mvn)
      if (!Folded && OpCode == OP_VXOR && Size == OpSize::i128Bit) {
        auto TryFoldXorAllOnes = [&](OrderedNodeWrapper OnesWrap, OrderedNodeWrapper OtherWrap) -> bool {
          MatchedInner EqM {};
          if (SameVal(OnesWrap, OtherWrap) || !MatchLocalSingleUse(OnesWrap, OP_VCMPEQ, Size, EqM) ||
              !SameVal(EqM.Op->Args[0], EqM.Op->Args[1])) {
            return false;
          }
          const OrderedNodeWrapper EqArg0 = EqM.Op->Args[0];
          const OrderedNodeWrapper EqArg1 = EqM.Op->Args[1];
          MatchedInner InnerNot {};
          if (MatchLocalSingleUse(OtherWrap, OP_VNOT, Size, InnerNot)) {
            Ref Orig = CurrentIR.GetNode(InnerNot.Op->Args[0]);
            if (CurrentIR.GetOp<IROp_Header>(Orig)->Size == Size) {
              IREmit->ReplaceUsesWithAfter(CodeNode, Orig, CurrentIR.at(CodeNode));
              RemoveOnce(CodeNode);
              RemoveInner(EqM);
              RemoveInner(InnerNot);
              RemoveDeadLoads(EqArg0, EqArg1);
              return true;
            }
          }
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewNode = IREmit->_VNot(Size, CurrentIR.GetNode(OtherWrap));
          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(EqM);
          RemoveDeadLoads(EqArg0, EqArg1);
          MarkLocal(NewNode);
          return true;
        };

        Folded = TryFoldXorAllOnes(Arg0, Arg1) || TryFoldXorAllOnes(Arg1, Arg0);
      }

      // Pattern 3 (FEAT_SHA3, 128-bit): VXor(A, VAndn(B, C)) -> VBcax(A, B, C)
      if (!Folded && SHA3 && OpCode == OP_VXOR && Size == OpSize::i128Bit) {
        auto TryMatchBcax = [&](OrderedNodeWrapper AndnWrap, OrderedNodeWrapper OtherWrap) -> bool {
          MatchedInner AndnM {};
          if (!MatchLocalSingleUse(AndnWrap, OP_VANDN, Size, AndnM)) {
            return false;
          }
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewNode =
            IREmit->_VBcax(Size, CurrentIR.GetNode(OtherWrap), CurrentIR.GetNode(AndnM.Op->Args[0]), CurrentIR.GetNode(AndnM.Op->Args[1]));
          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(AndnM);
          return true;
        };

        Folded = TryMatchBcax(Arg0, Arg1) || TryMatchBcax(Arg1, Arg0);
      }

      // Pattern 4 (FEAT_SHA3, 128-bit): VXor(VXor(A, B), C) -> VEor3(A, B, C)
      if (!Folded && SHA3 && OpCode == OP_VXOR && Size == OpSize::i128Bit) {
        auto TryMatchEor3 = [&](OrderedNodeWrapper XorWrap, OrderedNodeWrapper OtherWrap) -> bool {
          MatchedInner XorM {};
          if (!MatchLocalSingleUse(XorWrap, OP_VXOR, Size, XorM)) {
            return false;
          }
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewNode =
            IREmit->_VEor3(Size, CurrentIR.GetNode(XorM.Op->Args[0]), CurrentIR.GetNode(XorM.Op->Args[1]), CurrentIR.GetNode(OtherWrap));
          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveInner(XorM);
          return true;
        };

        Folded = TryMatchEor3(Arg0, Arg1) || TryMatchEor3(Arg1, Arg0);
      }

      if (!Folded && OpCode == OP_VXOR && ID < OrigSSACount) {
        VecScratch.Stamp[ID] = Gen;
        VecScratch.CanonOf[ID] = CodeNode;
        VecScratch.LoadVal[ID] = nullptr;
        VecScratch.LoadStore[ID] = nullptr;
      }

      It = Next;
    }

    for (Ref N : VecScratch.DeferredDeadLoads) {
      TryRemoveDead(N);
    }
  }
}

/**
 * @brief This pass removes dead code locally.
 */
template<bool kAPFLG, bool kSolve, bool kDryRun>
bool DeadFlagCalculationEliminination::ProcessBlock(IREmitter* IREmit, IRListView& CurrentIR, Ref Block, ControlFlowGraph& CFG) {
  uint32_t FlagsRead = FLAG_ALL;

  // Reverse iteration is not yet working with the iterators
  auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);

  // We grab these nodes this way so we can iterate easily
  auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
  auto CodeLast = CurrentIR.at(BlockIROp->Last);

  // Advance past EndBlock to get at the exit.
  --CodeLast;

  if (kSolve && ++Scratch.Run == 0) {
    std::fill(Scratch.Gen.begin(), Scratch.Gen.end(), 0);
    Scratch.Run = 1;
  }

  // Initialize the FlagsRead mask according to the exit instruction.
  auto [ExitNode, ExitOp] = CodeLast();
  if (ExitOp->Op == IR::OP_CONDJUMP) {
    auto Op = ExitOp->C<IR::IROp_CondJump>();
    FlagsRead = CFG.Get(CurrentIR, Op->TrueBlock)->Flags | CFG.Get(CurrentIR, Op->FalseBlock)->Flags;
  } else if (ExitOp->Op == IR::OP_JUMP) {
    FlagsRead = CFG.Get(CurrentIR, ExitOp->Args[0])->Flags;
  }

  // Track the PF/AF liveness consumed by the most recently kept
  // APFLGFromCompare so removing it when promoting its paired narrow compare
  // restores that liveness for subsequent rewrites (e.g. FoldNegImmAddSub).
  Ref LastKeptAPFLG = nullptr;
  uint32_t LastKeptAPFLGLivePA = 0;

  // Iterate the block in reverse
  while (true) {
    auto [CodeNode, IROp] = CodeLast();

    // Optimizing flags can cause earlier flag reads to become dead but dead
    // flag reads should not impede optimiation of earlier dead flag writes.
    // We must DCE as we go to ensure we converge in a single iteration.
    if (!EliminateDeadCode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp)) {
      // Optimiation algorithm: For each flag written...
      //
      //  If the flag has a later read (per FlagsRead), remove the flag from
      //  FlagsRead, since the reader is covered by this write.
      //
      //  Else, there is no later read, so remove the flag write (if we can).
      //  This is the active part of the optimization.
      //
      // Then, add each flag read to FlagsRead.
      //
      // This order is important: instructions that read-modify-write flags
      // (like adcs) first read flags, then write flags. Since we're iterating
      // the block backwards, that means we handle the write first.
      struct FlagInfo Info = Classify<kAPFLG>(IROp);

      // APFLG: these keep PF/AF when their condition fails, and PF/AF feed
      // only their own PF/AF, so they read PF/AF only if those are needed later.
      if (kAPFLG && !(FlagsRead & (FLAG_P | FLAG_A)) && (IROp->Op == OP_CONDADDNZCV || IROp->Op == OP_CONDSUBNZCV || IROp->Op == OP_SHIFTFLAGS)) {
        Info = FlagInfo::Pack({
          .Read = Info.Read() & ~(FLAG_P | FLAG_A),
          .Write = Info.Write(),
          .CanEliminate = Info.CanEliminate(),
          .Replacement = Info.Replacement(),
          .ReplacementNoWrite = Info.ReplacementNoWrite(),
        });
      }

      // APFLG: a LoadNZCV whose sole live user is an immediate BFE extracting
      // only bits 26/27 (PF/AF) does not read N/Z/C/V.
      bool NarrowedLoadNZCV = false;
      if (kAPFLG && IROp->Op == OP_LOADNZCV && Uses<kDryRun>(CurrentIR, CodeNode) == 1) {
        const auto NextWrap = CodeNode->Header.Next;
        if (!NextWrap.IsInvalid()) {
          Ref NextNode = CurrentIR.GetNode(NextWrap);
          const auto* NextHeader = CurrentIR.GetOp<IROp_Header>(NextNode);
          if (NextHeader->Op == OP_BFE && Uses<kDryRun>(CurrentIR, NextNode) > 0) {
            const auto* Bfe = NextHeader->C<IR::IROp_Bfe>();
            if (Bfe->Src.ID() == CurrentIR.GetID(CodeNode) && Bfe->lsb >= 26 && (Bfe->lsb + Bfe->Width) <= 28) {
              const unsigned Lo = Bfe->lsb;
              const unsigned Hi = Bfe->lsb + Bfe->Width;
              const unsigned ReadPA = ((Lo <= 26 && 26 < Hi) ? FLAG_P : 0U) | ((Lo <= 27 && 27 < Hi) ? FLAG_A : 0U);
              Info = FlagInfo::Pack({.Read = ReadPA});
              NarrowedLoadNZCV = true;
            }
          }
        }
      }

      // APFLG: a LoadNZCV reads PF/AF only for users of bits 26/27, such as
      // the PF/AF a following ADCX/ADOX keeps. RMIF #28 reads bits 28-31.
      if (kSolve && !NarrowedLoadNZCV && IROp->Op == OP_LOADNZCV) {
        const auto ID = CurrentIR.GetID(CodeNode).Value;
        Touch(ID, CodeNode);
        if (Scratch.Seen[ID] == Uses<kDryRun>(CurrentIR, CodeNode)) {
          Info = FlagInfo::Pack({.Read = FLAG_NZCV | Scratch.NeedPA[ID]});
          if (!kDryRun && !Scratch.NeedPA[ID]) {
            IROp->Op = OP_LOADNZCVONLY;
          }
        }
      }

      const uint32_t PreFlagsRead = FlagsRead;
      uint32_t LiveFlags = PreFlagsRead;
      bool Eliminated = false;
      if (!Info.Trivial()) {
        if ((FlagsRead & Info.Write()) == 0) {
          if constexpr (kAPFLG && !kDryRun) {
            // If all NZCV flags are dead after a narrow compare/add but its
            // paired APFLGFromCompare survived (only PF/AF live), an unshifted
            // 32-bit cmp/cmn computes PF/AF directly without mrs+rmif.
            if ((IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV) && IROp->Size < OpSize::i32Bit && Uses<kDryRun>(CurrentIR, CodeNode) == 0) {
              const bool IsAdd = IROp->Op == OP_ADDNZCV;
              if (Ref PairedAPFLG = FindPairedAPFLGFromCompare(CurrentIR, CodeNode, IROp, IsAdd)) {
                const uint32_t Bits = IR::OpSizeAsBits(IROp->Size);
                const uint64_t Mask = (1ULL << Bits) - 1;
                const auto* Src1Header = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
                const auto* Src2Header = CurrentIR.GetOp<IROp_Header>(IROp->Args[1]);
                const bool Src1IsRealGPR = Src1Header->Op != OP_INLINECONSTANT && Src1Header->Op != OP_INLINEENTRYPOINTOFFSET;
                IROp->Size = OpSize::i32Bit;
                if (Src1IsRealGPR && Src2Header->Op == OP_CONSTANT) {
                  const uint64_t MaskedImm = Src2Header->C<IR::IROp_Constant>()->Constant & Mask;
                  if (ARMEmitter::IsImmAddSub(MaskedImm)) {
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref NewImm = IREmit->_InlineConstant(MaskedImm);
                    IREmit->ReplaceNodeArgument(CodeNode, 1, NewImm);
                  }
                }
                IREmit->Remove(PairedAPFLG);
                LiveFlags |= (PairedAPFLG == LastKeptAPFLG) ? LastKeptAPFLGLivePA : (FLAG_P | FLAG_A);
                if (PairedAPFLG == LastKeptAPFLG) {
                  LastKeptAPFLG = nullptr;
                  LastKeptAPFLGLivePA = 0;
                }
              } else {
                RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                Eliminated = true;
              }
            } else if ((Info.CanEliminate() || Info.Replacement()) && Uses<kDryRun>(CurrentIR, CodeNode) == 0) {
              RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
              Eliminated = true;
            } else if (Info.Replacement()) {
              IROp->Op = Info.Replacement();
            }
          } else if ((Info.CanEliminate() || Info.Replacement()) && Uses<kDryRun>(CurrentIR, CodeNode) == 0) {
            RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
            Eliminated = true;
          } else if (Info.Replacement() && !kDryRun) {
            IROp->Op = Info.Replacement();
          }
        } else if (Info.ReplacementNoWrite() && CodeNode->GetUses() == 0 && !kDryRun) {
          IROp->Op = Info.ReplacementNoWrite();
        }

        // If we don't care about the sign or carry, we can optimize testnz.
        // Carry is inverted between testz and testnz so we check that too. Note
        // this flag is outside of the if, since the TestNZ might result from
        // optimizing AndWithFlags, and we need to converge locally in a single
        // iteration.
        if (IROp->Op == OP_TESTNZ && IROp->Size < OpSize::i32Bit && !(FlagsRead & (FLAG_N | FLAG_C)) && !kDryRun) {
          IROp->Op = OP_TESTZ;
        }

        if constexpr (!kDryRun) {
          if (!Eliminated && IROp->Op == OP_SUBNZCV && IROp->Size < OpSize::i32Bit) {
            if (Ref RemovedAPFLG = PromoteNarrowSubNZCV<kAPFLG>(IREmit, CurrentIR, CodeNode, IROp, PreFlagsRead)) {
              LiveFlags |= (RemovedAPFLG == LastKeptAPFLG) ? LastKeptAPFLGLivePA : (FLAG_P | FLAG_A);
              if (RemovedAPFLG == LastKeptAPFLG) {
                LastKeptAPFLG = nullptr;
                LastKeptAPFLGLivePA = 0;
              }
            }
          }
        }

        if constexpr (kAPFLG && !kDryRun) {
          if (!Eliminated && IROp->Op == OP_APFLGFROMCOMPARE) {
            LastKeptAPFLG = CodeNode;
            LastKeptAPFLGLivePA = PreFlagsRead & (FLAG_P | FLAG_A);
          }
        }

        FlagsRead &= ~Info.Write();

        // If we eliminated the instruction, we eliminate its read too. This
        // check is required to ensure the pass converges locally in a single
        // iteration.
        if (!Eliminated) {
          FlagsRead |= Info.Read();
        }
      }

      if constexpr (!kDryRun) {
        if (!Eliminated) {
          FoldNegImmAddSub<kAPFLG>(IREmit, CurrentIR, CodeNode, IROp, LiveFlags);
        }
      }

      if (kSolve && !Eliminated && (IROp->Op == OP_RMIFNZCV || IROp->Op == OP_BFE || IROp->Op == OP_SBFE)) {
        NoteLoadNZCVUses(CurrentIR, IROp);
      } else if (kAPFLG && !kSolve && !Eliminated && IROp->Op == OP_STOREAPFLG && (ExitOp->Op == OP_JUMP || ExitOp->Op == OP_CONDJUMP)) {
        Scratch.WriteBack |= IsPFAFWriteBack(CurrentIR, IROp);
      }
    }

    // Iterate in reverse
    if (CodeLast == CodeBegin) {
      break;
    }
    --CodeLast;
  }

  // For the purposes of global propagation, the content of our progress doesn't
  // matter -- only the difference in our final FlagsRead contributes to changes
  // in the predecessors.
  uint32_t OldFlagsRead = CFG.Get(BlockIROp->ID)->Flags;
  CFG.Get(BlockIROp->ID)->Flags = FlagsRead;
  return (OldFlagsRead != FlagsRead);
}

void DeadFlagCalculationEliminination::OptimizeParity(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  // Mapping for flags inside this pass.
  const uint8_t PARTIAL = 0;
  const uint8_t FULL = 1;

  // Initialize conservatively: all blocks need full parity. This initialization
  // matters for proper handling of backedges.
  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    auto ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    CFG.Get(ID)->Flags = FULL;
  }

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    const auto* Info = CFG.Get(ID);
    bool Full = false;

    if (Info->PredCount == 0 || BlockHeader->C<IROp_CodeBlock>()->EntryPoint) {
      // Conservatively assume there was full parity before the start block, and before any block that can also be entered from
      // outside the multiblock: its predecessors here don't set PF on that path.
      Full = true;
    } else {
      // If any predecessor needs full parity at the end, we need full parity.
      CFG.ForEachPredecessor(Info, [&](uint32_t Pred) { Full |= (CFG.Get(Pred)->Flags == FULL); });
    }

    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      if (IROp->Op == OP_STOREPF) {
        auto Op = IROp->C<IR::IROp_StorePF>();
        auto Generator = CurrentIR.GetOp<IR::IROp_Header>(Op->Value);

        // Determine if we only write 0/1 to the parity flag.
        Full = true;
        if (Generator->Op == OP_NZCVSELECT) {
          auto C0 = CurrentIR.GetOp<IR::IROp_Header>(Generator->Args[0]);
          auto C1 = CurrentIR.GetOp<IR::IROp_Header>(Generator->Args[1]);
          if (C0->Op == C1->Op && C0->Op == OP_INLINECONSTANT) {
            auto IC0 = CurrentIR.GetOp<IR::IROp_InlineConstant>(Generator->Args[0]);
            auto IC1 = CurrentIR.GetOp<IR::IROp_InlineConstant>(Generator->Args[1]);

            // We need the full 8 if the constant has upper bits set.
            Full = (IC0->Constant | IC1->Constant) & ~1;
          }
        }
      } else if (IROp->Op == OP_PARITY && !Full) {
        // Eliminate parity calculations if it's only 1-bit.
        auto Parity = IROp->C<IROp_Parity>();
        Ref Value = CurrentIR.GetNode(Parity->Raw);

        if (Parity->Invert) {
          IREmit->SetWriteCursor(CodeNode);
          Value = IREmit->_Xor(OpSize::i32Bit, Value, IREmit->_InlineConstant(1));
        }

        IREmit->ReplaceUsesWithAfter(CodeNode, Value, CurrentIR.at(CodeNode));
        IREmit->Remove(CodeNode);
      }
    }

    // Record our final state for our successors to read.
    CFG.Get(ID)->Flags = Full ? FULL : PARTIAL;
  }
}

// Whether a StoreAPFLG writes back the PF/AF that a LoadNZCV of its block
// read, the pattern SolveFromNothingLive can remove from loops.
bool DeadFlagCalculationEliminination::IsPFAFWriteBack(IRListView& CurrentIR, IROp_Header* IROp) {
  auto IsLoadedBit = [&](OrderedNodeWrapper Arg, unsigned Bit) {
    auto Op = CurrentIR.GetOp<IROp_Header>(Arg);
    if (Op->Op != OP_BFE) {
      return false;
    }
    auto Bfe = Op->C<IR::IROp_Bfe>();
    return Bfe->Width == 1 && Bfe->lsb == Bit && CurrentIR.GetOp<IROp_Header>(Bfe->Src)->Op == OP_LOADNZCV;
  };

  auto Op = IROp->C<IR::IROp_StoreAPFLG>();
  return (!(Op->Mask & 1) || IsLoadedBit(Op->PF, 26)) && (!(Op->Mask & 2) || IsLoadedBit(Op->AF, 27));
}

void DeadFlagCalculationEliminination::SolveFromNothingLive(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  // The worklist above starts from "all flags live", so flags that only go
  // around a loop stay live: ADCX/ADOX keep PF/AF, and each block then writes
  // back the PF/AF the next one reads. Solve again starting from "nothing
  // live", without changing the IR, then apply the result. Unit exits still
  // read every flag. This also counts a LoadNZCV as reading PF/AF only for
  // RMIF/BFE users of bits 26/27, so the PF/AF that ADCX/ADOX keep do not
  // count as read when they are dead afterwards.
  const auto Count = CurrentIR.GetSSACount();
  if (Scratch.Gen.size() < Count) {
    Scratch.Gen.resize(Count);
    Scratch.Uses.resize(Count);
    Scratch.Seen.resize(Count);
    Scratch.NeedPA.resize(Count);
  }

  const uint32_t BlockCount = static_cast<uint32_t>(CFG.BlockMap.size());
  Worklist.Clear();
  Worklist.Reserve(BlockCount);
  for (uint32_t ID = 0; ID < BlockCount; ++ID) {
    CFG.BlockMap[ID].Flags = 0;
    CFG.BlockMap[ID].InWorklist = true;
    Worklist.PushBack(ID);
  }

  while (!Worklist.Empty()) {
    const uint32_t Block = Worklist.PopBack();
    auto* Info = CFG.Get(Block);
    Info->InWorklist = false;

    if (ProcessBlock<true, true, true>(IREmit, CurrentIR, Info->Node, CFG)) {
      CFG.ForEachPredecessor(Info, [&](uint32_t Pred) { CFG.AddWorklist(Worklist, Pred); });
    }
  }

  for (uint32_t ID = 0; ID < BlockCount; ++ID) {
    ProcessBlock<true, true, false>(IREmit, CurrentIR, CFG.BlockMap[ID].Node, CFG);
  }
}

void DeadFlagCalculationEliminination::FoldBitwiseExtrAndBitfield(IREmitter* IREmit, IRListView& CurrentIR) {
  auto IsGPRNode = [&](OrderedNodeWrapper Wrap) -> bool {
    const auto ArgOp = CurrentIR.GetOp<IR::IROp_Header>(Wrap)->Op;
    return ArgOp != OP_INLINECONSTANT && ArgOp != OP_INLINEENTRYPOINTOFFSET;
  };

  auto IsGPRClass = [](RegClass Class) -> bool {
    return Class == RegClass::GPRFixed || Class == RegClass::GPR;
  };

  auto MaskForSize = [](OpSize Size, uint64_t Val) -> uint64_t {
    return Size == OpSize::i32Bit ? (Val & 0xFFFFFFFFULL) : Val;
  };

  auto TryGetConst = [&](OrderedNodeWrapper Wrap, OpSize Size, uint64_t& OutVal, Ref& OutConstNode) -> bool {
    const auto* H = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (H->Op == OP_INLINECONSTANT) {
      OutVal = MaskForSize(Size, H->C<IROp_InlineConstant>()->Constant);
      OutConstNode = nullptr;
      return true;
    }
    if (H->Op == OP_CONSTANT) {
      OutVal = MaskForSize(Size, H->C<IROp_Constant>()->Constant);
      OutConstNode = CurrentIR.GetNode(Wrap);
      return true;
    }
    return false;
  };

  auto TryGetInlineShiftAmt = [&](OrderedNodeWrapper Wrap, OpSize Size, uint8_t& OutAmt) -> bool {
    const auto* H = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (H->Op != OP_INLINECONSTANT) {
      return false;
    }
    const uint64_t Amt = H->C<IROp_InlineConstant>()->Constant;
    if (Amt == 0 || Amt >= IR::OpSizeAsBits(Size)) {
      return false;
    }
    OutAmt = static_cast<uint8_t>(Amt);
    return true;
  };

  auto RemoveIfDeadConst = [&](Ref ConstNode) {
    if (ConstNode && CurrentIR.GetOp<IROp_Header>(ConstNode)->Op == OP_CONSTANT && ConstNode->GetUses() == 0) {
      IREmit->Remove(ConstNode);
    }
  };

  auto IsPureNonFaultingSideEffect = [](IROps ScanOp) -> bool {
    switch (ScanOp) {
    case OP_LOADCONTEXT:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_SUBWITHFLAGS:
    case OP_ADDWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_SUBNZCV:
    case OP_ADDNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_STOREAPFLG: return true;
    default: return false;
    }
  };

  auto IsRegKilledAfter = [&](Ref AfterNode, OrderedNodeWrapper BlockLast, uint8_t Reg, OpSize StoreSize) -> bool {
    auto ScanWrap = AfterNode->Header.Next;
    for (uint32_t Steps = 0; Steps < 24 && !ScanWrap.IsInvalid() && ScanWrap != BlockLast; ++Steps) {
      Ref ScanNode = CurrentIR.GetNode(ScanWrap);
      const auto* H = CurrentIR.GetOp<IROp_Header>(ScanNode);
      ScanWrap = ScanNode->Header.Next;

      const auto ScanOp = H->Op;
      if (ScanOp == OP_INLINECONSTANT || ScanOp == OP_INVALIDATEFLAGS) {
        continue;
      }
      if (ScanOp == OP_GUESTOPCODE || ScanOp == OP_VBROADCASTFROMMEM || ScanOp == OP_LOADMEMX87SVEOPTPREDICATE) {
        return false;
      }
      if (ScanOp == OP_LOADREGISTER) {
        const auto* LoadOp = H->C<IROp_LoadRegister>();
        if (IsGPRClass(LoadOp->Class) && LoadOp->Reg == Reg) {
          return false;
        }
        continue;
      }
      if (ScanOp == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(ScanNode);
        if (IsGPRClass(Phys.AsRegClass()) && Phys.Reg == Reg) {
          return H->Size == StoreSize;
        }
        continue;
      }
      if (IR::HasSideEffects(ScanOp) && !IsPureNonFaultingSideEffect(ScanOp)) {
        return false;
      }
    }
    return false;
  };

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & FOLD_BITFIELD)) {
      continue;
    }

    const OrderedNodeWrapper BlockLast = BlockHeader->C<IROp_CodeBlock>()->Last;
    // Bit R is set while RegStore[R] is a candidate. The arrays below are only valid for those registers, which makes dropping
    // all of them cheap: that happens at every instruction that can fault.
    uint32_t PendingStores = 0;
    std::array<Ref, 32> RegStore;
    std::array<uint32_t, 32> RegStoreReads;
    std::array<Ref, 32> RegStoreLoad;
    std::array<uint8_t, 32> RegStoreSrcReg;

    auto ClearRegStore = [&](uint8_t R) {
      PendingStores &= ~(1U << R);
    };

    auto InvalidateAllRegStores = [&]() {
      PendingStores = 0;
    };

    struct ResolvedProducer {
      Ref Producer {};
      Ref DeadLoad {};
      Ref DeadStore {};
      uint8_t DeadReg {};
    };

    auto ResolveProducer = [&](OrderedNodeWrapper CandWrap, Ref CodeNode, ResolvedProducer& Out) -> bool {
      Out = {};
      Ref CandNode = CurrentIR.GetNode(CandWrap);
      if (CandNode->GetUses() != 1) {
        return false;
      }
      const auto* CandHeader = CurrentIR.GetOp<IROp_Header>(CandWrap);
      if (CandHeader->Op != OP_LOADREGISTER) {
        Out.Producer = CandNode;
        return true;
      }

      const auto* LoadOp = CandHeader->C<IROp_LoadRegister>();
      if (!IsGPRClass(LoadOp->Class) || LoadOp->Reg >= 32) {
        return false;
      }
      const uint8_t R = LoadOp->Reg;
      if (!(PendingStores & (1U << R)) || RegStoreReads[R] != 1 || RegStoreLoad[R] != CandNode) {
        return false;
      }
      Ref St1 = RegStore[R];
      const auto* St1Header = CurrentIR.GetOp<IROp_Header>(St1);
      if (!IsGPRClass(PhysicalRegister(St1).AsRegClass())) {
        return false;
      }
      Ref ProdNode = CurrentIR.GetNode(St1Header->Args[0]);
      if (ProdNode->GetUses() != 1) {
        return false;
      }
      if (!IsRegKilledAfter(CodeNode, BlockLast, R, St1Header->Size)) {
        return false;
      }

      Out.Producer = ProdNode;
      Out.DeadLoad = CandNode;
      Out.DeadStore = St1;
      Out.DeadReg = R;
      return true;
    };

    auto RemoveProducer = [&](const ResolvedProducer& P) {
      if (P.DeadLoad) {
        IREmit->Remove(P.DeadLoad);
        IREmit->Remove(P.DeadStore);
        ClearRegStore(P.DeadReg);
      }
      IREmit->Remove(P.Producer);
    };

    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;

      const auto Op = IROp->Op;
      if (Op == OP_INLINECONSTANT || Op == OP_INVALIDATEFLAGS) {
        continue;
      }

      if (Op == OP_GUESTOPCODE || Op == OP_VBROADCASTFROMMEM || Op == OP_LOADMEMX87SVEOPTPREDICATE) {
        InvalidateAllRegStores();
        continue;
      }

      if (Op == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsGPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
          if (PendingStores & (1U << LoadOp->Reg)) {
            if (++RegStoreReads[LoadOp->Reg] == 1) {
              RegStoreLoad[LoadOp->Reg] = CodeNode;
            } else {
              RegStoreLoad[LoadOp->Reg] = nullptr;
            }
          }
        }
        continue;
      }

      if (Op == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsGPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          const uint8_t W = Phys.Reg;
          for (uint32_t Pending = PendingStores; Pending; Pending &= Pending - 1) {
            const uint8_t r = static_cast<uint8_t>(std::countr_zero(Pending));
            if (RegStoreSrcReg[r] == W) {
              ClearRegStore(r);
            }
          }

          PendingStores |= 1U << W;
          RegStore[W] = CodeNode;
          RegStoreReads[W] = 0;
          RegStoreLoad[W] = nullptr;
          RegStoreSrcReg[W] = 0xFF;

          const auto* ValHeader = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
          const auto ValOp = ValHeader->Op;
          OrderedNodeWrapper TrackedSrc {};
          if (ValOp == OP_LSHL || ValOp == OP_LSHR || ValOp == OP_ASHR || ValOp == OP_ROR || ValOp == OP_NOT) {
            TrackedSrc = ValHeader->Args[0];
          } else if (ValOp == OP_AND) {
            uint64_t DummyMask {};
            Ref DummyConst {};
            if (TryGetConst(ValHeader->Args[1], ValHeader->Size, DummyMask, DummyConst)) {
              TrackedSrc = ValHeader->Args[0];
            } else if (TryGetConst(ValHeader->Args[0], ValHeader->Size, DummyMask, DummyConst)) {
              TrackedSrc = ValHeader->Args[1];
            }
          }
          if (!TrackedSrc.IsInvalid()) {
            const auto* SrcHeader = CurrentIR.GetOp<IROp_Header>(TrackedSrc);
            if (SrcHeader->Op == OP_LOADREGISTER) {
              const auto* SrcLoad = SrcHeader->C<IROp_LoadRegister>();
              if (IsGPRClass(SrcLoad->Class) && SrcLoad->Reg < 32) {
                RegStoreSrcReg[W] = static_cast<uint8_t>(SrcLoad->Reg);
              }
            }
          }
        }
        continue;
      }

      const OpSize Size = IROp->Size;
      if (Size == OpSize::i32Bit || Size == OpSize::i64Bit) {
        const uint32_t Bits = IR::OpSizeAsBits(Size);

        // 1) Bitfield extract from shift-left + shift-right (ubfx/sbfx) or mask + shift-right (ubfx).
        if (Op == OP_LSHR || Op == OP_ASHR) {
          uint8_t ShiftAmt = 0;
          if (TryGetInlineShiftAmt(IROp->Args[1], Size, ShiftAmt)) {
            ResolvedProducer Prod;
            if (ResolveProducer(IROp->Args[0], CodeNode, Prod)) {
              const auto* ProdHeader = CurrentIR.GetOp<IROp_Header>(Prod.Producer);
              if (ProdHeader->Size == Size && ProdHeader->Op == OP_LSHL) {
                uint8_t LeftAmt = 0;
                if (IsGPRNode(ProdHeader->Args[0]) && TryGetInlineShiftAmt(ProdHeader->Args[1], Size, LeftAmt) && LeftAmt <= ShiftAmt) {
                  Ref SrcNode = CurrentIR.GetNode(ProdHeader->Args[0]);
                  const uint8_t Width = static_cast<uint8_t>(Bits - ShiftAmt);
                  const uint8_t Lsb = static_cast<uint8_t>(ShiftAmt - LeftAmt);
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref NewOp = (Op == OP_LSHR) ? IREmit->_Bfe(Size, Width, Lsb, SrcNode) : IREmit->_Sbfe(Size, Width, Lsb, SrcNode);
                  if (CodeNode->GetUses() != 0) {
                    IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
                  }
                  IREmit->Remove(CodeNode);
                  RemoveProducer(Prod);
                  continue;
                }
              } else if (Op == OP_LSHR && ProdHeader->Size == Size && ProdHeader->Op == OP_AND) {
                uint64_t Mask = 0;
                Ref AndConstNode = nullptr;
                OrderedNodeWrapper AndSrc {};
                if (IsGPRNode(ProdHeader->Args[0]) && TryGetConst(ProdHeader->Args[1], Size, Mask, AndConstNode)) {
                  AndSrc = ProdHeader->Args[0];
                } else if (IsGPRNode(ProdHeader->Args[1]) && TryGetConst(ProdHeader->Args[0], Size, Mask, AndConstNode)) {
                  AndSrc = ProdHeader->Args[1];
                }
                if (!AndSrc.IsInvalid()) {
                  const uint64_t ShiftedMask = Mask >> ShiftAmt;
                  if (ShiftedMask != 0 && (ShiftedMask & (ShiftedMask + 1)) == 0) {
                    const uint8_t Width = static_cast<uint8_t>(std::countr_one(ShiftedMask));
                    Ref SrcNode = CurrentIR.GetNode(AndSrc);
                    IREmit->SetWriteCursorBefore(CodeNode);
                    Ref NewOp = IREmit->_Bfe(Size, Width, ShiftAmt, SrcNode);
                    if (CodeNode->GetUses() != 0) {
                      IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
                    }
                    IREmit->Remove(CodeNode);
                    RemoveProducer(Prod);
                    RemoveIfDeadConst(AndConstNode);
                    continue;
                  }
                }
              }
            }
          }
        }

        // 2) Bitfield extract from shift-right + contiguous low-bit mask (ubfx).
        if (Op == OP_AND) {
          const uint64_t SizeMask = (Size == OpSize::i32Bit) ? 0xFFFFFFFFULL : ~0ULL;
          auto TryFoldShrAnd = [&](OrderedNodeWrapper ShiftWrap, OrderedNodeWrapper ConstWrap) -> bool {
            uint64_t Mask = 0;
            Ref ConstNode = nullptr;
            if (!TryGetConst(ConstWrap, Size, Mask, ConstNode) || Mask == 0) {
              return false;
            }
            uint32_t MaskWidth = 0;
            if (Mask == SizeMask) {
              MaskWidth = Bits;
            } else if ((Mask & (Mask + 1)) == 0) {
              MaskWidth = static_cast<uint32_t>(std::countr_one(Mask));
            } else {
              return false;
            }

            ResolvedProducer Prod;
            if (!ResolveProducer(ShiftWrap, CodeNode, Prod) || !Prod.DeadStore) {
              return false;
            }
            const auto* ProdHeader = CurrentIR.GetOp<IROp_Header>(Prod.Producer);
            uint8_t Lsb = 0;
            if (ProdHeader->Op != OP_LSHR || ProdHeader->Size != Size || !IsGPRNode(ProdHeader->Args[0]) ||
                !TryGetInlineShiftAmt(ProdHeader->Args[1], Size, Lsb)) {
              return false;
            }

            const uint8_t Width = static_cast<uint8_t>(std::min<uint32_t>(MaskWidth, Bits - Lsb));
            Ref SrcNode = CurrentIR.GetNode(ProdHeader->Args[0]);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewOp = IREmit->_Bfe(Size, Width, Lsb, SrcNode);
            if (CodeNode->GetUses() != 0) {
              IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
            }
            IREmit->Remove(CodeNode);
            RemoveProducer(Prod);
            RemoveIfDeadConst(ConstNode);
            return true;
          };

          if (TryFoldShrAnd(IROp->Args[0], IROp->Args[1]) || TryFoldShrAnd(IROp->Args[1], IROp->Args[0])) {
            continue;
          }
        }

        // 3) Complement shift combine (Lshl(Upper, k) |/^/+ Lshr(Lower, N-k) -> Extr(Upper, Lower, N-k)).
        if (Op == OP_OR || Op == OP_XOR || Op == OP_ADD) {
          const OrderedNodeWrapper Src1 = IROp->Args[0];
          const OrderedNodeWrapper Src2 = IROp->Args[1];
          if (IsGPRNode(Src1) && IsGPRNode(Src2) && Src1 != Src2) {
            ResolvedProducer P1, P2;
            if (ResolveProducer(Src1, CodeNode, P1) && ResolveProducer(Src2, CodeNode, P2) && P1.Producer != P2.Producer &&
                (!P1.DeadStore || !P2.DeadStore || P1.DeadReg != P2.DeadReg)) {
              auto TryExtrOrder = [&](const ResolvedProducer& LeftP, const ResolvedProducer& RightP) -> bool {
                const auto* LH = CurrentIR.GetOp<IROp_Header>(LeftP.Producer);
                const auto* RH = CurrentIR.GetOp<IROp_Header>(RightP.Producer);
                uint8_t LeftAmt = 0;
                uint8_t RightAmt = 0;
                if (LH->Op != OP_LSHL || RH->Op != OP_LSHR || LH->Size != Size || RH->Size != Size) {
                  return false;
                }
                if (!IsGPRNode(LH->Args[0]) || !IsGPRNode(RH->Args[0])) {
                  return false;
                }
                if (!TryGetInlineShiftAmt(LH->Args[1], Size, LeftAmt) || !TryGetInlineShiftAmt(RH->Args[1], Size, RightAmt)) {
                  return false;
                }
                if (static_cast<uint32_t>(LeftAmt) + static_cast<uint32_t>(RightAmt) != Bits) {
                  return false;
                }

                Ref UpperNode = CurrentIR.GetNode(LH->Args[0]);
                Ref LowerNode = CurrentIR.GetNode(RH->Args[0]);
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NewOp = IREmit->_Extr(Size, UpperNode, LowerNode, RightAmt);
                if (CodeNode->GetUses() != 0) {
                  IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
                }
                IREmit->Remove(CodeNode);
                RemoveProducer(LeftP);
                RemoveProducer(RightP);
                return true;
              };

              if (TryExtrOrder(P1, P2) || TryExtrOrder(P2, P1)) {
                continue;
              }
            }
          }
        }

        // 4) Inverted-operand bitwise ops: AND(A, ~B) -> bic, OR(A, ~B) -> orn, XOR(A, ~B) -> eon.
        if (Op == OP_AND || Op == OP_OR || Op == OP_XOR) {
          const OrderedNodeWrapper Src1 = IROp->Args[0];
          const OrderedNodeWrapper Src2 = IROp->Args[1];
          if (IsGPRNode(Src1) && IsGPRNode(Src2) && Src1 != Src2) {
            auto TryFoldNot = [&](OrderedNodeWrapper NotWrap, OrderedNodeWrapper OtherWrap) -> bool {
              ResolvedProducer Prod;
              if (!ResolveProducer(NotWrap, CodeNode, Prod)) {
                return false;
              }
              const auto* ProdHeader = CurrentIR.GetOp<IROp_Header>(Prod.Producer);
              if (ProdHeader->Op != OP_NOT || ProdHeader->Size != Size || !IsGPRNode(ProdHeader->Args[0])) {
                return false;
              }

              Ref OtherNode = CurrentIR.GetNode(OtherWrap);
              Ref NotSrcNode = CurrentIR.GetNode(ProdHeader->Args[0]);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewOp = nullptr;
              if (Op == OP_AND) {
                NewOp = IREmit->_Andn(Size, OtherNode, NotSrcNode);
              } else if (Op == OP_OR) {
                NewOp = IREmit->_Ornror(Size, OtherNode, NotSrcNode, 0);
              } else {
                NewOp = IREmit->_XornShift(Size, OtherNode, NotSrcNode, ShiftType::LSL, 0);
              }

              if (CodeNode->GetUses() != 0) {
                IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
              }
              IREmit->Remove(CodeNode);
              RemoveProducer(Prod);
              return true;
            };

            if (TryFoldNot(Src2, Src1) || TryFoldNot(Src1, Src2)) {
              continue;
            }
          }
        }
      }

      if (IR::HasSideEffects(Op) && Op != OP_LOADCONTEXT && Op != OP_STOREPF && Op != OP_STOREAF) {
        InvalidateAllRegStores();
      }
    }
  }
}

void DeadFlagCalculationEliminination::FoldScalarZeroInsert(IREmitter* IREmit, IRListView& CurrentIR) {
  const uint32_t OrigSSACount = CurrentIR.GetSSACount();
  if (ScalarZeroScratch.Stamp.size() < OrigSSACount) {
    ScalarZeroScratch.Stamp.resize(OrigSSACount, 0);
    ScalarZeroScratch.ZeroAbove.resize(OrigSSACount, 128);
    ScalarZeroScratch.LoadReg.resize(OrigSSACount, 0xFF);
    ScalarZeroScratch.LoadZeroStore.resize(OrigSSACount, nullptr);
  }

  auto IsZeroVectorOp = [](const IROp_Header* H) -> bool {
    if (H->Op == OP_LOADNAMEDVECTORCONSTANT) {
      return H->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
    }
    if (H->Op == OP_VECTORIMM) {
      return H->C<IROp_VectorImm>()->Immediate == 0;
    }
    return false;
  };

  auto IsFPRClass = [](RegClass Class) -> bool {
    return Class == RegClass::FPRFixed || Class == RegClass::FPR;
  };

  // Safe ops that do not implicitly clobber guest FPRs outside explicit StoreRegister.
  auto PreservesFPRRegs = [](IROps Op) -> bool {
    if (!IR::HasSideEffects(Op)) {
      return true;
    }
    switch (Op) {
    case OP_BEGINBLOCK:
    case OP_ENDBLOCK:
    case OP_GUESTOPCODE:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_LOADMEM:
    case OP_LOADMEMSIGNED:
    case OP_LOADMEMPAIR:
    case OP_LOADMEMTSO:
    case OP_STOREMEM:
    case OP_STOREMEMPAIR:
    case OP_STOREMEMTSO:
    case OP_VLOADNONTEMPORAL:
    case OP_VSTORENONTEMPORAL:
    case OP_VSTORENONTEMPORALPAIR:
    case OP_PUSH:
    case OP_PUSHTWO:
    case OP_POP:
    case OP_POPTWO:
    case OP_PREFETCH:
    case OP_FENCE:
    case OP_LOADCONTEXT:
    case OP_LOADCONTEXTINDEXED:
    case OP_LOADCONTEXTPAIR:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_INVALIDATEFLAGS:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_SHIFTFLAGS:
    case OP_ROTATEFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CONDADDNZCV:
    case OP_CONDSUBNZCV:
    case OP_SETSMALLNZV:
    case OP_AXFLAG:
    case OP_CMPPAIRZ:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_FCMP:
    case OP_JUMP:
    case OP_CONDJUMP:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTINDEXED:
    case OP_STORECONTEXTPAIR:
      // Context stores write CPUState fields (e.g. AVX high-128), not architectural XMM/V registers.
      return true;
    default: return false;
    }
  };

  // Strict non-faulting ops across which an unread dead VZero StoreRegister can be eliminated.
  auto IsNonFaultingForZeroStore = [](IROps Op) -> bool {
    if (Op == OP_GUESTOPCODE || Op == OP_VBROADCASTFROMMEM || Op == OP_LOADMEMX87SVEOPTPREDICATE) {
      return false;
    }
    if (!IR::HasSideEffects(Op)) {
      return true;
    }
    switch (Op) {
    case OP_BEGINBLOCK:
    case OP_INLINECONSTANT:
    case OP_INLINEENTRYPOINTOFFSET:
    case OP_LOADREGISTER:
    case OP_STOREREGISTER:
    case OP_LOADCONTEXT:
    case OP_STOREPF:
    case OP_STOREAF:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_APFLGFROMCOMPARE:
    case OP_INVALIDATEFLAGS:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ADDNZCV:
    case OP_SUBNZCV:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_SETSMALLNZV:
    case OP_AXFLAG:
    case OP_CMPPAIRZ:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_FCMP: return true;
    default: return false;
    }
  };

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & FOLD_SCALAR_ZERO_INSERT)) {
      continue;
    }

    if (++ScalarZeroScratch.Gen == 0) {
      std::fill(ScalarZeroScratch.Stamp.begin(), ScalarZeroScratch.Stamp.end(), 0);
      ScalarZeroScratch.Gen = 1;
    }
    const uint32_t Gen = ScalarZeroScratch.Gen;

    auto EnsureSlot = [&](uint32_t ID) {
      if (ID >= ScalarZeroScratch.Stamp.size()) {
        const size_t NewSize = std::max<size_t>(ScalarZeroScratch.Stamp.size() * 2, static_cast<size_t>(ID) + 16);
        ScalarZeroScratch.Stamp.resize(NewSize, 0);
        ScalarZeroScratch.ZeroAbove.resize(NewSize, 128);
        ScalarZeroScratch.LoadReg.resize(NewSize, 0xFF);
        ScalarZeroScratch.LoadZeroStore.resize(NewSize, nullptr);
      }
    };

    auto SetZeroAbove = [&](Ref Node, uint8_t Bits, uint8_t LoadedReg = 0xFF, Ref LoadedZeroStore = nullptr) {
      const uint32_t ID = CurrentIR.GetID(Node).Value;
      EnsureSlot(ID);
      ScalarZeroScratch.Stamp[ID] = Gen;
      ScalarZeroScratch.ZeroAbove[ID] = Bits;
      ScalarZeroScratch.LoadReg[ID] = LoadedReg;
      ScalarZeroScratch.LoadZeroStore[ID] = LoadedZeroStore;
    };

    auto GetZeroAbove = [&](OrderedNodeWrapper Wrap) -> uint8_t {
      if (Wrap.IsInvalid()) {
        return 128;
      }
      const uint32_t ID = Wrap.ID().Value;
      if (ID < ScalarZeroScratch.Stamp.size() && ScalarZeroScratch.Stamp[ID] == Gen) {
        return ScalarZeroScratch.ZeroAbove[ID];
      }
      return 128;
    };

    std::array<uint8_t, 32> RegZeroAbove {};
    RegZeroAbove.fill(128);
    std::array<Ref, 32> RegZeroStore {};
    std::array<uint32_t, 32> RegZeroStoreReads {};
    std::array<bool, 32> RegZeroStoreNoFault {};

    auto ClearZeroStore = [&](uint8_t R) {
      RegZeroStore[R] = nullptr;
      RegZeroStoreReads[R] = 0;
      RegZeroStoreNoFault[R] = false;
    };

    auto CleanupDeadLoadOrZero = [&](Ref Node) {
      if (!Node || Node->GetUses() != 0) {
        return;
      }
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op == OP_LOADREGISTER) {
        const uint32_t ID = CurrentIR.GetID(Node).Value;
        if (ID < ScalarZeroScratch.Stamp.size() && ScalarZeroScratch.Stamp[ID] == Gen) {
          const uint8_t R = ScalarZeroScratch.LoadReg[ID];
          const Ref ZeroStore = ScalarZeroScratch.LoadZeroStore[ID];
          if (R < 32 && ZeroStore != nullptr && ZeroStore == RegZeroStore[R] && RegZeroStoreReads[R] > 0) {
            --RegZeroStoreReads[R];
          }
        }
        IREmit->Remove(Node);
      } else if (IsZeroVectorOp(H)) {
        IREmit->Remove(Node);
      }
    };

    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;

      const IROps Op = IROp->Op;
      if (!IsNonFaultingForZeroStore(Op)) {
        RegZeroStoreNoFault.fill(false);
      }

      if (Op == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsFPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
          const uint8_t R = static_cast<uint8_t>(LoadOp->Reg);
          if (RegZeroStore[R] != nullptr) {
            ++RegZeroStoreReads[R];
          }
          SetZeroAbove(CodeNode, RegZeroAbove[R], R, RegZeroStore[R]);
        }
        continue;
      }

      if (Op == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsFPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          const uint8_t R = static_cast<uint8_t>(Phys.Reg);
          // If an earlier VZero StoreRegister to R had all its loads eliminated
          // and no potentially-faulting op intervened, it is completely dead.
          if (RegZeroStore[R] != nullptr && RegZeroStoreReads[R] == 0 && RegZeroStoreNoFault[R]) {
            Ref OldStore = RegZeroStore[R];
            Ref OldVal = CurrentIR.GetNode(CurrentIR.GetOp<IROp_Header>(OldStore)->Args[0]);
            IREmit->Remove(OldStore);
            if (OldVal && OldVal->GetUses() == 0 && IsZeroVectorOp(CurrentIR.GetOp<IROp_Header>(OldVal))) {
              IREmit->Remove(OldVal);
            }
          }
          ClearZeroStore(R);

          if (IROp->Size == OpSize::i128Bit) {
            const uint8_t Bits = GetZeroAbove(IROp->Args[0]);
            RegZeroAbove[R] = Bits;
            const auto* ValHdr = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
            if (IsZeroVectorOp(ValHdr)) {
              RegZeroStore[R] = CodeNode;
              RegZeroStoreReads[R] = 0;
              RegZeroStoreNoFault[R] = true;
            }
          } else {
            RegZeroAbove[R] = 128;
          }
        }
        continue;
      }

      if (IsZeroVectorOp(IROp)) {
        SetZeroAbove(CodeNode, 0);
        continue;
      }

      if (Op == OP_LOADMEM || Op == OP_LOADMEMTSO) {
        const auto Class = Op == OP_LOADMEM ? IROp->C<IROp_LoadMem>()->Class : IROp->C<IROp_LoadMemTSO>()->Class;
        if (Class == RegClass::FPR) {
          if (IROp->Size <= OpSize::i32Bit) {
            SetZeroAbove(CodeNode, 32);
          } else if (IROp->Size == OpSize::i64Bit) {
            SetZeroAbove(CodeNode, 64);
          }
        }
        continue;
      }

      if (Op == OP_VCASTFROMGPR) {
        // FMOV (general->SIMD) unconditionally zeroes bits [127:esize], even under FEAT_AFP.
        if (IROp->ElementSize <= OpSize::i32Bit) {
          SetZeroAbove(CodeNode, 32);
        } else if (IROp->ElementSize == OpSize::i64Bit) {
          SetZeroAbove(CodeNode, 64);
        }
        continue;
      }

      if (Op == OP_FLOAT_FROMGPR_S ||
          (Op == OP_VECTOR_STOF && IROp->Size == IROp->ElementSize && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit))) {
        // Under FEAT_AFP (FPCR.NEP == 1), scalar SCVTF merges [127:esize] from Vd rather than zeroing.
        if (!AFP) {
          if (IROp->ElementSize <= OpSize::i32Bit) {
            SetZeroAbove(CodeNode, 32);
          } else if (IROp->ElementSize == OpSize::i64Bit) {
            SetZeroAbove(CodeNode, 64);
          }
        }
        continue;
      }

      if (Op == OP_FLOAT_FTOF) {
        // Under FEAT_AFP (FPCR.NEP == 1), 1-input scalar FCVT merges [127:esize] from Vd, not Vn.
        if (!AFP) {
          const uint8_t DstBits = IROp->ElementSize <= OpSize::i32Bit ? 32 : (IROp->ElementSize == OpSize::i64Bit ? 64 : 128);
          if (DstBits < 128) {
            SetZeroAbove(CodeNode, DstBits);
          }
        }
        continue;
      }

      if (Op == OP_VFSQRT && IROp->Size == IROp->ElementSize && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
        // Under FEAT_AFP (FPCR.NEP == 1), 1-input scalar FSQRT merges [127:esize] from Vd, not Vn.
        if (!AFP) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          SetZeroAbove(CodeNode, ElemBits);
        }
        continue;
      }

      if ((Op == OP_VFADD || Op == OP_VFSUB || Op == OP_VFMUL || Op == OP_VFDIV) &&
          IROp->Size == IROp->ElementSize && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
        // Under FEAT_AFP, 2-input scalar FP ops copy [127:esize] from Vn (Args[0]).
        const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
        SetZeroAbove(CodeNode, AFP ? std::max<uint8_t>(ElemBits, GetZeroAbove(IROp->Args[0])) : ElemBits);
        continue;
      }

      if (Op == OP_VAND && IROp->Size == OpSize::i128Bit) {
        const uint8_t Bits = std::min(GetZeroAbove(IROp->Args[0]), GetZeroAbove(IROp->Args[1]));
        if (Bits < 128) {
          SetZeroAbove(CodeNode, Bits);
        }
        continue;
      }

      if ((Op == OP_VOR || Op == OP_VXOR) && IROp->Size == OpSize::i128Bit) {
        const uint8_t Bits =
          (Op == OP_VXOR && IROp->Args[0] == IROp->Args[1]) ? 0 : std::max(GetZeroAbove(IROp->Args[0]), GetZeroAbove(IROp->Args[1]));
        if (Bits < 128) {
          SetZeroAbove(CodeNode, Bits);
        }
        continue;
      }

      if (Op == OP_VINSELEMENT) {
        const auto* InsOp = IROp->C<IROp_VInsElement>();
        if (IROp->Size == OpSize::i128Bit && InsOp->DestIdx == 0 && InsOp->SrcIdx == 0 &&
            (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          const uint8_t DstZero = GetZeroAbove(InsOp->DestVector);
          const uint8_t SrcZero = GetZeroAbove(InsOp->SrcVector);
          if (DstZero <= ElemBits && SrcZero <= ElemBits) {
            Ref DestNode = CurrentIR.GetNode(InsOp->DestVector);
            Ref SrcNode = CurrentIR.GetNode(InsOp->SrcVector);
            IREmit->ReplaceUsesWithAfter(CodeNode, SrcNode, CurrentIR.at(CodeNode));
            IREmit->Remove(CodeNode);
            CleanupDeadLoadOrZero(DestNode);
            continue;
          }
          if (DstZero <= ElemBits) {
            SetZeroAbove(CodeNode, ElemBits);
          }
        }
        continue;
      }

      if (Op == OP_VSTOFGPRINSERT) {
        const auto* CvtOp = IROp->C<IROp_VSToFGPRInsert>();
        if (IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
            (CvtOp->SrcElementSize == OpSize::i32Bit || CvtOp->SrcElementSize == OpSize::i64Bit)) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          const uint8_t VecZero = GetZeroAbove(CvtOp->Vector);
          if (!AFP && VecZero <= ElemBits) {
            Ref VecNode = CurrentIR.GetNode(CvtOp->Vector);
            Ref SrcNode = CurrentIR.GetNode(CvtOp->Src);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewNode = IREmit->_Float_FromGPR_S(IROp->ElementSize, CvtOp->SrcElementSize, SrcNode);
            SetZeroAbove(NewNode, ElemBits);
            IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
            IREmit->Remove(CodeNode);
            CleanupDeadLoadOrZero(VecNode);
            continue;
          }
          if (VecZero <= ElemBits) {
            SetZeroAbove(CodeNode, ElemBits);
          }
        }
        continue;
      }

      if (Op == OP_VSTOFVECTORINSERT) {
        const auto* CvtOp = IROp->C<IROp_VSToFVectorInsert>();
        if (IROp->Size == OpSize::i128Bit && !CvtOp->HasTwoElements && IROp->ElementSize == CvtOp->SrcElementSize &&
            (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          const uint8_t Vec1Zero = GetZeroAbove(CvtOp->Vector1);
          if (!AFP && Vec1Zero <= ElemBits) {
            Ref Vec1Node = CurrentIR.GetNode(CvtOp->Vector1);
            Ref Vec2Node = CurrentIR.GetNode(CvtOp->Vector2);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewNode = IREmit->_Vector_SToF(IROp->ElementSize, IROp->ElementSize, Vec2Node);
            SetZeroAbove(NewNode, ElemBits);
            IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
            IREmit->Remove(CodeNode);
            CleanupDeadLoadOrZero(Vec1Node);
            continue;
          }
          if (Vec1Zero <= ElemBits) {
            SetZeroAbove(CodeNode, ElemBits);
          }
        }
        continue;
      }

      if (Op == OP_VFADDSCALARINSERT || Op == OP_VFSUBSCALARINSERT || Op == OP_VFMULSCALARINSERT || Op == OP_VFDIVSCALARINSERT ||
          Op == OP_VFSQRTSCALARINSERT || Op == OP_VFTOFSCALARINSERT) {
        if (IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
          const OpSize ElemSize = IROp->ElementSize;
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(ElemSize));
          const OrderedNodeWrapper Vec1Wrap = IROp->Args[0];
          const OrderedNodeWrapper Vec2Wrap = IROp->Args[1];
          const uint8_t Vec1Zero = GetZeroAbove(Vec1Wrap);

          if (!AFP && Vec1Zero <= ElemBits) {
            bool CanRewrite = true;
            OpSize SrcElemSize = ElemSize;
            if (Op == OP_VFTOFSCALARINSERT) {
              SrcElemSize = IROp->C<IROp_VFToFScalarInsert>()->SrcElementSize;
              CanRewrite = (SrcElemSize == OpSize::i32Bit || SrcElemSize == OpSize::i64Bit);
            }
            if (CanRewrite) {
              Ref Vec1Node = CurrentIR.GetNode(Vec1Wrap);
              Ref Vec2Node = CurrentIR.GetNode(Vec2Wrap);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewNode = nullptr;
              switch (Op) {
              case OP_VFADDSCALARINSERT: NewNode = IREmit->_VFAdd(ElemSize, ElemSize, Vec1Node, Vec2Node); break;
              case OP_VFSUBSCALARINSERT: NewNode = IREmit->_VFSub(ElemSize, ElemSize, Vec1Node, Vec2Node); break;
              case OP_VFMULSCALARINSERT: NewNode = IREmit->_VFMul(ElemSize, ElemSize, Vec1Node, Vec2Node); break;
              case OP_VFDIVSCALARINSERT: NewNode = IREmit->_VFDiv(ElemSize, ElemSize, Vec1Node, Vec2Node); break;
              case OP_VFSQRTSCALARINSERT: NewNode = IREmit->_VFSqrt(ElemSize, ElemSize, Vec2Node); break;
              case OP_VFTOFSCALARINSERT: NewNode = IREmit->_Float_FToF(ElemSize, SrcElemSize, Vec2Node); break;
              default: FEX_UNREACHABLE;
              }
              SetZeroAbove(NewNode, ElemBits);
              IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
              IREmit->Remove(CodeNode);
              if (Op == OP_VFSQRTSCALARINSERT || Op == OP_VFTOFSCALARINSERT) {
                CleanupDeadLoadOrZero(Vec1Node);
              }
              continue;
            }
          }

          if (Vec1Zero <= ElemBits) {
            SetZeroAbove(CodeNode, ElemBits);
          }
        }
        continue;
      }

      if (!PreservesFPRRegs(Op)) {
        RegZeroAbove.fill(128);
        RegZeroStore.fill(nullptr);
        RegZeroStoreReads.fill(0);
        RegZeroStoreNoFault.fill(false);
      }
    }
  }
}

void DeadFlagCalculationEliminination::FoldShiftedALU(IREmitter* IREmit, IRListView& CurrentIR) {
  const uint32_t OrigSSACount = CurrentIR.GetSSACount();
  if (ShiftLoadScratch.Stamp.size() < OrigSSACount) {
    ShiftLoadScratch.Stamp.resize(OrigSSACount, 0);
    ShiftLoadScratch.RegVersion.resize(OrigSSACount, 0);
  }

  auto IsGPRNode = [&](OrderedNodeWrapper Wrap) -> bool {
    const auto ArgOp = CurrentIR.GetOp<IR::IROp_Header>(Wrap)->Op;
    return ArgOp != OP_INLINECONSTANT && ArgOp != OP_INLINEENTRYPOINTOFFSET;
  };

  auto IsGPRClass = [](RegClass Class) -> bool {
    return Class == RegClass::GPRFixed || Class == RegClass::GPR;
  };

  uint32_t ShiftLoadGen = 0;

  auto MatchShiftOp = [&](OrderedNodeWrapper ShiftWrap, OpSize Size, bool AllowAsr, bool AllowRor, bool OnlyRor,
                          Ref& OutShiftNode, Ref& OutShiftInput, Ref& OutExtraDeadLoad, ShiftType& OutType, uint8_t& OutAmount) -> bool {
    OutExtraDeadLoad = nullptr;
    Ref ShiftNode = CurrentIR.GetNode(ShiftWrap);
    if (ShiftNode->GetUses() != 1) {
      return false;
    }
    const auto* ShiftHeader = CurrentIR.GetOp<IROp_Header>(ShiftWrap);
    if (ShiftHeader->Size != Size) {
      return false;
    }

    if (ShiftHeader->Op == OP_ADD) {
      if (OnlyRor) {
        return false;
      }
      const OrderedNodeWrapper ShiftSrc1 = ShiftHeader->Args[0];
      const OrderedNodeWrapper ShiftSrc2 = ShiftHeader->Args[1];
      if (!IsGPRNode(ShiftSrc1) || !IsGPRNode(ShiftSrc2)) {
        return false;
      }
      if (ShiftSrc1 != ShiftSrc2) {
        const auto* H1 = CurrentIR.GetOp<IROp_Header>(ShiftSrc1);
        const auto* H2 = CurrentIR.GetOp<IROp_Header>(ShiftSrc2);
        if (H1->Op != OP_LOADREGISTER || H2->Op != OP_LOADREGISTER || H1->Size != H2->Size) {
          return false;
        }
        const auto* L1 = H1->C<IROp_LoadRegister>();
        const auto* L2 = H2->C<IROp_LoadRegister>();
        if (!IsGPRClass(L1->Class) || L1->Class != L2->Class || L1->Reg != L2->Reg) {
          return false;
        }
        const uint32_t ID1 = ShiftSrc1.ID().Value;
        const uint32_t ID2 = ShiftSrc2.ID().Value;
        if (ID1 >= ShiftLoadScratch.Stamp.size() || ID2 >= ShiftLoadScratch.Stamp.size() ||
            ShiftLoadScratch.Stamp[ID1] != ShiftLoadGen || ShiftLoadScratch.Stamp[ID2] != ShiftLoadGen ||
            ShiftLoadScratch.RegVersion[ID1] != ShiftLoadScratch.RegVersion[ID2]) {
          return false;
        }
        OutExtraDeadLoad = CurrentIR.GetNode(ShiftSrc2);
      }
      OutShiftNode = ShiftNode;
      OutShiftInput = CurrentIR.GetNode(ShiftSrc1);
      OutType = ShiftType::LSL;
      OutAmount = 1;
      return true;
    }

    ShiftType Type;
    switch (ShiftHeader->Op) {
    case OP_LSHL:
      if (OnlyRor) {
        return false;
      }
      Type = ShiftType::LSL;
      break;
    case OP_LSHR:
      if (OnlyRor) {
        return false;
      }
      Type = ShiftType::LSR;
      break;
    case OP_ASHR:
      if (!AllowAsr) {
        return false;
      }
      Type = ShiftType::ASR;
      break;
    case OP_ROR:
      if (!AllowRor) {
        return false;
      }
      Type = ShiftType::ROR;
      break;
    default: return false;
    }

    const OrderedNodeWrapper ShiftSrc1 = ShiftHeader->Args[0];
    const OrderedNodeWrapper ShiftSrc2 = ShiftHeader->Args[1];
    if (!IsGPRNode(ShiftSrc1)) {
      return false;
    }
    const auto* AmtHeader = CurrentIR.GetOp<IROp_Header>(ShiftSrc2);
    if (AmtHeader->Op != OP_INLINECONSTANT) {
      return false;
    }
    const uint64_t Amount = AmtHeader->C<IR::IROp_InlineConstant>()->Constant;
    if (Amount >= IR::OpSizeAsBits(Size)) {
      return false;
    }

    OutShiftNode = ShiftNode;
    OutShiftInput = CurrentIR.GetNode(ShiftSrc1);
    OutType = Type;
    OutAmount = static_cast<uint8_t>(Amount);
    return true;
  };

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & FOLD_SHIFTED_ALU)) {
      continue;
    }

    if (++ShiftLoadScratch.Gen == 0) {
      std::fill(ShiftLoadScratch.Stamp.begin(), ShiftLoadScratch.Stamp.end(), 0);
      ShiftLoadScratch.Gen = 1;
    }
    ShiftLoadGen = ShiftLoadScratch.Gen;

    // Bit R is set while RegStore[R] is a candidate. The arrays below are only valid for those registers, which makes dropping
    // all of them cheap: that happens at every instruction that can fault.
    uint32_t PendingStores = 0;
    std::array<Ref, 32> RegStore;
    std::array<uint32_t, 32> RegStoreReads;
    std::array<Ref, 32> RegStoreLoad;
    std::array<uint8_t, 32> RegStoreSrcReg;
    std::array<uint32_t, 32> CurRegVersion {};
    uint32_t NextRegVersion = 1;

    auto BumpAllRegVersions = [&]() {
      const uint32_t V = NextRegVersion++;
      CurRegVersion.fill(V);
    };

    auto InvalidateAllRegStores = [&]() {
      PendingStores = 0;
    };

    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;

      const auto Op = IROp->Op;
      if (Op == OP_INLINECONSTANT || Op == OP_INVALIDATEFLAGS) {
        continue;
      }

      // OP_GUESTOPCODE precedes every guest instruction that may fault or exit
      // the block (including loads not marked HasSideEffects, such as
      // VBroadcastFromMem and LoadMemX87SVEOptPredicate). Never fold a shift
      // store across it.
      if (Op == OP_GUESTOPCODE || Op == OP_VBROADCASTFROMMEM || Op == OP_LOADMEMX87SVEOPTPREDICATE) {
        InvalidateAllRegStores();
        continue;
      }

      if (Op == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsGPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
          const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
          if (ID >= ShiftLoadScratch.Stamp.size()) {
            const size_t NewSize = std::max<size_t>(ShiftLoadScratch.Stamp.size() * 2, static_cast<size_t>(ID) + 16);
            ShiftLoadScratch.Stamp.resize(NewSize, 0);
            ShiftLoadScratch.RegVersion.resize(NewSize, 0);
          }
          ShiftLoadScratch.Stamp[ID] = ShiftLoadGen;
          ShiftLoadScratch.RegVersion[ID] = CurRegVersion[LoadOp->Reg];
          if (PendingStores & (1U << LoadOp->Reg)) {
            if (++RegStoreReads[LoadOp->Reg] == 1) {
              RegStoreLoad[LoadOp->Reg] = CodeNode;
            } else {
              RegStoreLoad[LoadOp->Reg] = nullptr;
            }
          }
        }
        continue;
      }

      if (Op == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsGPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          const uint8_t W = Phys.Reg;
          CurRegVersion[W] = NextRegVersion++;
          // Invalidate any pending shift store whose input register is now
          // overwritten so folding cannot extend that input past this store
          // and introduce an extra SRA copy.
          for (uint32_t Pending = PendingStores; Pending; Pending &= Pending - 1) {
            const uint32_t r = std::countr_zero(Pending);
            if (RegStoreSrcReg[r] == W) {
              PendingStores &= ~(1U << r);
            }
          }

          PendingStores |= 1U << W;
          RegStore[W] = CodeNode;
          RegStoreReads[W] = 0;
          RegStoreLoad[W] = nullptr;
          RegStoreSrcReg[W] = 0xFF;

          const auto* ValHeader = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
          if (ValHeader->Op == OP_LSHL || ValHeader->Op == OP_LSHR || ValHeader->Op == OP_ASHR || ValHeader->Op == OP_ROR ||
              ValHeader->Op == OP_ADD) {
            const auto* SrcHeader = CurrentIR.GetOp<IROp_Header>(ValHeader->Args[0]);
            if (SrcHeader->Op == OP_LOADREGISTER) {
              const auto* SrcLoad = SrcHeader->C<IROp_LoadRegister>();
              if (IsGPRClass(SrcLoad->Class) && SrcLoad->Reg < 32) {
                RegStoreSrcReg[W] = static_cast<uint8_t>(SrcLoad->Reg);
              }
            }
          }
        }
        continue;
      }

      const bool IsAddSub = (Op == OP_ADD || Op == OP_SUB);
      const bool IsAndXor = (Op == OP_AND || Op == OP_XOR);
      const bool IsOr = (Op == OP_OR);
      const bool IsOrnZero = (Op == OP_ORNROR && IROp->C<IROp_Ornror>()->BitShift == 0);
      const bool IsXornZero = (Op == OP_XORNSHIFT && IROp->C<IROp_XornShift>()->ShiftAmount == 0);

      if (IsAddSub || IsAndXor || IsOr || IsOrnZero || IsXornZero) {
        const OpSize Size = IROp->Size;
        if (Size == OpSize::i32Bit || Size == OpSize::i64Bit) {
          const OrderedNodeWrapper Src1 = IROp->Args[0];
          const OrderedNodeWrapper Src2 = IROp->Args[1];
          if (IsGPRNode(Src1) && IsGPRNode(Src2)) {
            const bool Commutative = (Op != OP_SUB && !IsOrnZero && !IsXornZero);
            const bool AllowAsr = !IsOr && !IsOrnZero;
            const bool AllowRor = IsAndXor || IsOrnZero || IsXornZero;
            const bool OnlyRor = IsOrnZero;

            auto TryMatchOperand = [&](OrderedNodeWrapper CandWrap, OrderedNodeWrapper OtherWrap,
                                       Ref& OutShiftNode, Ref& OutShiftInput, Ref& OutOther,
                                       Ref& OutDeadLoad, Ref& OutDeadStore, Ref& OutExtraDeadLoad, uint8_t& OutDeadReg,
                                       ShiftType& OutType, uint8_t& OutAmount) -> bool {
              if (CandWrap == OtherWrap) {
                return false;
              }

              // Case 1: Direct single-use SSA shift producer.
              if (MatchShiftOp(CandWrap, Size, AllowAsr, AllowRor, OnlyRor, OutShiftNode, OutShiftInput, OutExtraDeadLoad, OutType, OutAmount)) {
                OutOther = CurrentIR.GetNode(OtherWrap);
                OutDeadLoad = nullptr;
                OutDeadStore = nullptr;
                return true;
              }

              // Case 2: Shift stored into SRA GPR R, read once by this ALU op,
              // and immediately overwritten in R by this ALU op's StoreRegister
              // with no intervening faulting/side-effecting ops.
              Ref CandNode = CurrentIR.GetNode(CandWrap);
              const auto* CandHeader = CurrentIR.GetOp<IROp_Header>(CandWrap);
              if (CandHeader->Op != OP_LOADREGISTER || CandNode->GetUses() != 1) {
                return false;
              }
              const auto* LoadOp = CandHeader->C<IROp_LoadRegister>();
              if (!IsGPRClass(LoadOp->Class) || LoadOp->Reg >= 32) {
                return false;
              }
              const uint8_t R = LoadOp->Reg;
              if (!(PendingStores & (1U << R)) || RegStoreReads[R] != 1 || RegStoreLoad[R] != CandNode) {
                return false;
              }
              Ref St1 = RegStore[R];
              const auto* St1Header = CurrentIR.GetOp<IROp_Header>(St1);
              const auto St1Phys = PhysicalRegister(St1);
              if (!IsGPRClass(St1Phys.AsRegClass())) {
                return false;
              }

              // Locate the immediately following StoreRegister (skipping only
              // dead InlineConstant nodes left by earlier flag elimination).
              auto NextWrap = CodeNode->Header.Next;
              while (!NextWrap.IsInvalid()) {
                const auto* H = CurrentIR.GetOp<IROp_Header>(NextWrap);
                if (H->Op == OP_INLINECONSTANT && CurrentIR.GetNode(NextWrap)->GetUses() == 0) {
                  NextWrap = CurrentIR.GetNode(NextWrap)->Header.Next;
                  continue;
                }
                break;
              }
              if (NextWrap.IsInvalid()) {
                return false;
              }
              Ref NextNode = CurrentIR.GetNode(NextWrap);
              const auto* NextHeader = CurrentIR.GetOp<IROp_Header>(NextNode);
              if (NextHeader->Op != OP_STOREREGISTER) {
                return false;
              }
              const auto NextPhys = PhysicalRegister(NextNode);
              if (!IsGPRClass(NextPhys.AsRegClass()) || NextPhys.Reg != R ||
                  NextHeader->Size != St1Header->Size ||
                  CurrentIR.GetNode(NextHeader->Args[0]) != CodeNode) {
                return false;
              }

              if (!MatchShiftOp(St1Header->Args[0], Size, AllowAsr, AllowRor, OnlyRor, OutShiftNode, OutShiftInput, OutExtraDeadLoad, OutType, OutAmount)) {
                return false;
              }

              OutOther = CurrentIR.GetNode(OtherWrap);
              OutDeadLoad = CandNode;
              OutDeadStore = St1;
              OutDeadReg = R;
              return true;
            };

            Ref ShiftNode = nullptr;
            Ref ShiftInput = nullptr;
            Ref OtherNode = nullptr;
            Ref DeadLoad = nullptr;
            Ref DeadStore = nullptr;
            Ref ExtraDeadLoad = nullptr;
            uint8_t DeadReg = 0;
            ShiftType Type = ShiftType::LSL;
            uint8_t Amount = 0;

            bool Matched = TryMatchOperand(Src2, Src1, ShiftNode, ShiftInput, OtherNode,
                                           DeadLoad, DeadStore, ExtraDeadLoad, DeadReg, Type, Amount);
            if (!Matched && Commutative) {
              Matched = TryMatchOperand(Src1, Src2, ShiftNode, ShiftInput, OtherNode,
                                        DeadLoad, DeadStore, ExtraDeadLoad, DeadReg, Type, Amount);
            }

            if (Matched) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewOp = nullptr;
              switch (Op) {
              case OP_ADD: NewOp = IREmit->_AddShift(Size, OtherNode, ShiftInput, Type, Amount); break;
              case OP_SUB: NewOp = IREmit->_SubShift(Size, OtherNode, ShiftInput, Type, Amount); break;
              case OP_AND: NewOp = IREmit->_AndShift(Size, OtherNode, ShiftInput, Type, Amount); break;
              case OP_XOR: NewOp = IREmit->_XorShift(Size, OtherNode, ShiftInput, Type, Amount); break;
              case OP_OR:
                NewOp = (Type == ShiftType::LSL) ? IREmit->_Orlshl(Size, OtherNode, ShiftInput, Amount) :
                                                   IREmit->_Orlshr(Size, OtherNode, ShiftInput, Amount);
                break;
              case OP_ORNROR: NewOp = IREmit->_Ornror(Size, OtherNode, ShiftInput, Amount); break;
              case OP_XORNSHIFT: NewOp = IREmit->_XornShift(Size, OtherNode, ShiftInput, Type, Amount); break;
              default: FEX_UNREACHABLE;
              }

              if (CodeNode->GetUses() != 0) {
                IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
              }
              IREmit->Remove(CodeNode);
              if (DeadLoad) {
                IREmit->Remove(DeadLoad);
                IREmit->Remove(DeadStore);
                PendingStores &= ~(1U << DeadReg);
              }
              IREmit->Remove(ShiftNode);
              if (ExtraDeadLoad && ExtraDeadLoad->GetUses() == 0) {
                IREmit->Remove(ExtraDeadLoad);
              }
              continue;
            }
          }
        }
      }

      // Conservatively invalidate pending SRA shift stores across any
      // potentially faulting or state-observing side effect.
      if (IR::HasSideEffects(Op) && Op != OP_LOADCONTEXT && Op != OP_STOREPF && Op != OP_STOREAF) {
        InvalidateAllRegStores();
        BumpAllRegVersions();
      }
    }
  }
}

void DeadFlagCalculationEliminination::FoldSignExtendAndNarrowBfe(IREmitter* IREmit, IRListView& CurrentIR) {
  auto IsInlineConst = [&](OrderedNodeWrapper Arg) -> bool {
    return !Arg.IsInvalid() && CurrentIR.GetOp<IROp_Header>(Arg)->Op == OP_INLINECONSTANT;
  };

  auto AlreadyZeroExtends32Bit = [&](const IROp_Header* SrcOp) -> bool {
    if (SrcOp->Op == OP_LOADMEM || SrcOp->Op == OP_LOADMEMTSO) {
      const auto Class = SrcOp->Op == OP_LOADMEM ? SrcOp->C<IROp_LoadMem>()->Class : SrcOp->C<IROp_LoadMemTSO>()->Class;
      return Class == RegClass::GPR && SrcOp->Size <= OpSize::i32Bit;
    }
    if (SrcOp->Size != OpSize::i32Bit) {
      return false;
    }
    switch (SrcOp->Op) {
    case OP_ADD:
    case OP_ADDWITHFLAGS:
    case OP_SUB:
    case OP_SUBWITHFLAGS:
    case OP_MUL:
    case OP_UMUL:
    case OP_NEG:
    case OP_NOT:
    case OP_AND:
    case OP_ANDWITHFLAGS:
    case OP_OR:
    case OP_XOR:
    case OP_ANDN:
    case OP_ADDSHIFT:
    case OP_SUBSHIFT:
    case OP_ANDSHIFT:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_ROR:
    case OP_EXTR:
    case OP_REV:
    case OP_RBIT:
    case OP_COUNTLEADINGZEROES:
    case OP_FINDTRAILINGZEROES:
    case OP_FINDLSB:
    case OP_POPCOUNT:
    case OP_SMIN:
    case OP_SMAX:
    case OP_UMIN:
    case OP_UMAX:
    case OP_ABS:
    case OP_ADC:
    case OP_ADCWITHFLAGS:
    case OP_ADCZERO:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBB:
    case OP_SBBWITHFLAGS:
    case OP_NZCVSELECT:
    case OP_NZCVSELECTINCREMENT:
    case OP_BFE:
    case OP_SBFE: return true;
    default: return false;
    }
  };

  auto CanNarrowTo32Bit = [&](const IROp_Header* SrcOp) -> bool {
    switch (SrcOp->Op) {
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_UMUL:
    case OP_NEG:
    case OP_NOT:
      // 12-bit add/sub immediates, multiplies, and unary neg/not have identical encodings
      // at 32-bit and architecturally zero-extend bits 63..32 on ARM64.
      return true;
    case OP_ADDSHIFT: {
      const auto* Op = SrcOp->C<IROp_AddShift>();
      return Op->Shift == ShiftType::LSL && Op->ShiftAmount < 32;
    }
    case OP_SUBSHIFT: {
      const auto* Op = SrcOp->C<IROp_SubShift>();
      return Op->Shift == ShiftType::LSL && Op->ShiftAmount < 32;
    }
    case OP_ANDSHIFT: {
      const auto* Op = SrcOp->C<IROp_AndShift>();
      return Op->Shift == ShiftType::LSL && Op->ShiftAmount < 32;
    }
    case OP_XORSHIFT: {
      const auto* Op = SrcOp->C<IROp_XorShift>();
      return Op->Shift == ShiftType::LSL && Op->ShiftAmount < 32;
    }
    case OP_XORNSHIFT: {
      const auto* Op = SrcOp->C<IROp_XornShift>();
      return Op->Shift == ShiftType::LSL && Op->ShiftAmount < 32;
    }
    case OP_ORLSHL: {
      const auto* Op = SrcOp->C<IROp_Orlshl>();
      return Op->BitShift < 32 && !IsInlineConst(Op->Src2);
    }
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_ANDN:
      // Avoid 64-bit bitmask immediates that may not be valid 32-bit logical immediates.
      return !IsInlineConst(SrcOp->Args[1]);
    default: return false;
    }
  };

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & FOLD_BFE)) {
      continue;
    }

    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;

      if (IROp->Op == OP_SBFE) {
        const auto* Sbfe = IROp->C<IR::IROp_Sbfe>();
        if (Sbfe->lsb != 0) {
          continue;
        }

        Ref LoadNode = CurrentIR.GetNode(Sbfe->Src);
        if (LoadNode->GetUses() != 1) {
          continue;
        }

        const auto* LoadHeader = CurrentIR.GetOp<IROp_Header>(Sbfe->Src);
        if (LoadHeader->Op != OP_LOADMEM) {
          continue;
        }

        const auto* LoadOp = LoadHeader->C<IR::IROp_LoadMem>();
        if (LoadOp->Class != RegClass::GPR) {
          continue;
        }

        const OpSize LoadSize = LoadHeader->Size;
        const OpSize DestSize = IROp->Size;
        const bool SupportedSizes =
          (LoadSize == OpSize::i8Bit && (DestSize == OpSize::i16Bit || DestSize == OpSize::i32Bit || DestSize == OpSize::i64Bit)) ||
          (LoadSize == OpSize::i16Bit && (DestSize == OpSize::i32Bit || DestSize == OpSize::i64Bit)) ||
          (LoadSize == OpSize::i32Bit && DestSize == OpSize::i64Bit);
        if (!SupportedSizes || Sbfe->Width != IR::OpSizeAsBits(LoadSize)) {
          continue;
        }

        // Emit LoadMemSigned at LoadNode's original position so memory ordering
        // and faulting RIP / fault address semantics remain identical.
        Ref AddrNode = CurrentIR.GetNode(LoadOp->Addr);
        Ref OffsetNode = LoadOp->Offset.IsInvalid() ? IREmit->Invalid() : CurrentIR.GetNode(LoadOp->Offset);
        const OpSize Align = LoadOp->Align;
        const MemOffsetType OffsetType = LoadOp->OffsetType;
        const uint8_t OffsetScale = LoadOp->OffsetScale;

        IREmit->SetWriteCursorBefore(LoadNode);
        Ref NewLoad = IREmit->_LoadMemSigned(DestSize, LoadSize, AddrNode, OffsetNode, Align, OffsetType, OffsetScale);

        if (CodeNode->GetUses() != 0) {
          IREmit->ReplaceUsesWithAfter(CodeNode, NewLoad, CurrentIR.at(CodeNode));
        }
        IREmit->Remove(CodeNode);
        IREmit->Remove(LoadNode);
      } else if (IROp->Op == OP_BFE && IROp->Size == OpSize::i64Bit) {
        const auto* Bfe = IROp->C<IROp_Bfe>();
        if (Bfe->lsb != 0 || Bfe->Width != 32) {
          continue;
        }

        Ref SrcNode = CurrentIR.GetNode(Bfe->Src);
        IROp_Header* SrcOp = CurrentIR.GetOp<IROp_Header>(Bfe->Src);
        if (AlreadyZeroExtends32Bit(SrcOp)) {
          // Producer already wrote a zero-extended 32-bit GPR result on ARM64.
        } else if (SrcOp->Size == OpSize::i64Bit && SrcNode->GetUses() == 1 && CanNarrowTo32Bit(SrcOp)) {
          SrcOp->Size = OpSize::i32Bit;
          SrcOp->ElementSize = OpSize::i32Bit;
        } else {
          continue;
        }

        IREmit->ReplaceUsesWithAfter(CodeNode, SrcNode, CurrentIR.at(CodeNode));
        IREmit->Remove(CodeNode);
      }
    }
  }
}

void DeadFlagCalculationEliminination::Run(IREmitter* IREmit) {
  FEXCORE_PROFILE_SCOPED("PassManager::DFE");

  auto CurrentIR = IREmit->ViewIR();
  const uint32_t BlockCount = CurrentIR.GetHeader()->BlockCount;
  if (BlockCount == 0) {
    return;
  }

  Scratch.WriteBack = false;

  bool SingleBlockNoSelfEdge = false;
  if (BlockCount == 1) {
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      auto* Block = BlockHeader->C<IROp_CodeBlock>();
      auto CodeLast = CurrentIR.at(Block->Last);
      --CodeLast;
      auto [ExitNode, ExitOp] = CodeLast();
      if (Block->ID == 0 && ExitOp->Op != IR::OP_CONDJUMP && ExitOp->Op != IR::OP_JUMP) {
        SingleBlockNoSelfEdge = true;
        CFG.InitSingleBlock(BlockNode);
        if (APFLG) {
          ProcessBlock<true, false, false>(IREmit, CurrentIR, BlockNode, CFG);
        } else {
          ProcessBlock<false, false, false>(IREmit, CurrentIR, BlockNode, CFG);
        }
      }
      break;
    }
  }

  if (!SingleBlockNoSelfEdge) {
    // Initialize CFG
    CFG.Init(Worklist, BlockCount);

    // Gather CFG
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      auto Block = BlockHeader->C<IROp_CodeBlock>();
      auto CodeLast = CurrentIR.at(Block->Last);
      --CodeLast;
      auto [ExitNode, ExitOp] = CodeLast();
      if (ExitOp->Op == IR::OP_CONDJUMP) {
        auto Op = ExitOp->C<IR::IROp_CondJump>();

        CFG.RecordEdge(CurrentIR, Block->ID, Op->TrueBlock);
        CFG.RecordEdge(CurrentIR, Block->ID, Op->FalseBlock);
      } else if (ExitOp->Op == IR::OP_JUMP) {
        CFG.RecordEdge(CurrentIR, Block->ID, ExitOp->Args[0]);
      }

      CFG.Get(Block->ID)->Node = BlockNode;
    }

    // After processing a block, if we made progress, we must process its
    // predecessors to propagate globally. A block will be reprocessed only if
    // there is a loop backedge.
    while (!Worklist.Empty()) {
      const uint32_t Block = Worklist.PopBack();
      auto* Info = CFG.Get(Block);
      Info->InWorklist = false;

      if (APFLG ? ProcessBlock<true, false, false>(IREmit, CurrentIR, Info->Node, CFG) :
                  ProcessBlock<false, false, false>(IREmit, CurrentIR, Info->Node, CFG)) {
        CFG.ForEachPredecessor(Info, [&](uint32_t Pred) { CFG.AddWorklist(Worklist, Pred); });
      }
    }

    if (APFLG && Scratch.WriteBack && CFG.BlockMap.size() > 1) {
      CurrentIR = IREmit->ViewIR();
      SolveFromNothingLive(IREmit, CurrentIR, CFG);
    }
  }

  CurrentIR = IREmit->ViewIR();

  if (!SingleBlockNoSelfEdge) {
    SinkCarryInvert(IREmit, CurrentIR, CFG);

    // Fold compares into branches now that we're otherwise optimized. This needs
    // to run after eliminating carries etc and it needs the global flag metadata.
    // But it only needs to run once, we don't do it in the loop.
    for (auto [Block, _] : CurrentIR.GetBlocks()) {
      // Grab the jump
      auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
      auto CodeLast = CurrentIR.at(BlockIROp->Last);
      --CodeLast;

      auto [ExitNode, ExitOp] = CodeLast();
      if (ExitOp->Op == IR::OP_CONDJUMP) {
        auto Op = ExitOp->CW<IR::IROp_CondJump>();
        uint32_t FlagsOut = CFG.Get(CurrentIR, Op->TrueBlock)->Flags | CFG.Get(CurrentIR, Op->FalseBlock)->Flags;

        const unsigned LiveHostFlags = FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0);
        if (!Op->FromNZCV || (FlagsOut & LiveHostFlags) == 0) {
          FoldBranch(IREmit, CurrentIR, Op, ExitNode);
        }
      }
    }
  }

  if (CSSC) {
    FoldCSSC(IREmit, CurrentIR, CFG);
  }

  FindFoldCandidates(CurrentIR);
  FoldVectorBitwise(IREmit, CurrentIR);
  if (!SVE256) {
    FoldScalarZeroInsert(IREmit, CurrentIR);
  }
  FoldBitwiseExtrAndBitfield(IREmit, CurrentIR);
  FoldShiftedALU(IREmit, CurrentIR);
  FoldSignExtendAndNarrowBfe(IREmit, CurrentIR);

  // The parity optimization works on the deferred raw PF, which APFLG
  // replaces with NZCV bit 26.
  if (CurrentIR.GetHeader()->ReadsParity && !APFLG) {
    OptimizeParity(IREmit, CurrentIR, CFG);
  }
}

fextl::unique_ptr<Pass> CreateDeadFlagCalculationEliminination(bool APFLG, bool CSSC, bool SHA3, bool AFP, bool SVE256) {
  return fextl::make_unique<DeadFlagCalculationEliminination>(APFLG, CSSC, SHA3, AFP, SVE256);
}

} // namespace FEXCore::IR
