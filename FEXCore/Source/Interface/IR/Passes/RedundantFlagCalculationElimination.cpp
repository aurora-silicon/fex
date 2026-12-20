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
#include <FEXCore/fextl/deque.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>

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

struct BlockInfo {
  fextl::vector<uint32_t> Predecessors;
  Ref Node;
  uint8_t Flags;
  bool InWorklist;
};

struct ControlFlowGraph {
  fextl::vector<BlockInfo> BlockMap;
  IRListView& IR;

  void Init(fextl::deque<uint32_t>& Worklist, uint32_t BlockCount) {
    BlockMap.resize(BlockCount);

    for (unsigned ID = 0; ID < BlockCount; ++ID) {
      // Add the block with conservative flags and already in the worklist.
      auto Info = BlockInfo {{}, nullptr, FLAG_ALL, true};

      // Add some initial capacity
      Info.Predecessors.reserve(2);

      BlockMap[ID] = std::move(Info);
      Worklist.push_back(ID);
    }
  }

  BlockInfo* Get(uint32_t Block) {
    return &BlockMap[Block];
  }

  BlockInfo* Get(IROp_CodeBlock* Block) {
    return &BlockMap[Block->ID];
  }

  BlockInfo* Get(OrderedNodeWrapper Block) {
    return Get(IR.GetOp<IR::IROp_CodeBlock>(Block));
  }

  void RecordEdge(uint32_t From, OrderedNodeWrapper To) {
    auto Info = Get(To);
    Info->Predecessors.push_back(From);
  }

  void AddWorklist(fextl::deque<uint32_t>& Worklist, uint32_t Block) {
    auto Info = Get(Block);
    if (!Info->InWorklist) {
      Info->InWorklist = true;
      Worklist.push_front(Block);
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
  explicit DeadFlagCalculationEliminination(bool APFLG, bool CSSC = false, bool SHA3 = false)
    : APFLG {APFLG}
    , CSSC {CSSC}
    , SHA3 {SHA3} { }

  void Run(IREmitter* IREmit) override;

private:
  template<bool kAPFLG>
  [[gnu::always_inline]] FlagInfo Classify(IROp_Header* Node);
  unsigned FlagsForCondClassType(CondClass Cond);
  template<bool kDryRun>
  [[gnu::always_inline]] bool EliminateDeadCode(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp);
  template<bool kAPFLG>
  Ref PromoteNarrowSubNZCV(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp);
  void FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode);
  template<bool kAPFLG>
  void FoldNegImmAddSub(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint32_t LiveFlags);
  void SinkCarryInvert(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void FoldCSSC(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void FoldVectorBitwise(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldShiftedALU(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldSignExtendingLoads(IREmitter* IREmit, IRListView& CurrentIR);
  void Narrow32BitBfe(IREmitter* IREmit, IRListView& CurrentIR);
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
  [[gnu::always_inline]] FlagInfo ClassifyAPFLG(IROp_Header* IROp, FlagInfo Info);
  FlagInfo ClassifySpecial(IROp_Header* IROp);

  APFLGScratch Scratch;
  struct VecBitwiseScratch {
    fextl::vector<uint32_t> Stamp;
    fextl::vector<uint8_t> StoreKilled;
    fextl::vector<uint32_t> StoreReads;
    fextl::vector<Ref> CanonOf;
    fextl::vector<Ref> LoadVal;
    fextl::vector<Ref> LoadStore;
    uint32_t Gen = 0;
  };
  VecBitwiseScratch VecScratch;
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
Ref DeadFlagCalculationEliminination::PromoteNarrowSubNZCV(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp) {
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
  if (Src1IsRealGPR && Src2Header->Op == OP_CONSTANT) {
    MaskedSrc2Imm = Src2Header->C<IR::IROp_Constant>()->Constant & Mask;
    CanInlineSrc2Imm = ARMEmitter::IsImmAddSub(MaskedSrc2Imm);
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

    const bool TrueLiveC = (CFG.Get(CondOp->TrueBlock)->Flags & FLAG_C) != 0;
    const bool FalseLiveC = (CFG.Get(CondOp->FalseBlock)->Flags & FLAG_C) != 0;
    if (TrueLiveC == FalseLiveC) {
      continue;
    }

    const OrderedNodeWrapper LiveTargetWrap = TrueLiveC ? CondOp->TrueBlock : CondOp->FalseBlock;
    auto* LiveTargetInfo = CFG.Get(LiveTargetWrap);
    const auto* LiveTargetBlock = CurrentIR.GetOp<IR::IROp_CodeBlock>(LiveTargetWrap);
    if (LiveTargetBlock->ID == BlockIROp->ID || LiveTargetBlock->EntryPoint || LiveTargetInfo->Predecessors.size() != 1) {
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

  Ref ExtraDeadNode = nullptr;
  Ref PossibleDeadConst = nullptr;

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

      FoldToBitTest(ValNode, Bit, Op->Cond == CondClass::NEQ);
      PossibleDeadConst = ConstNode;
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
        PossibleDeadConst = CurrentIR.GetNode(Prev->Args[1]);
      } else if (TryGetConst(Prev->Args[0], ConstVal) && (ConstVal & SignMask) != 0 && IsGPRNode(Prev->Args[1])) {
        ValNode = CurrentIR.GetNode(Prev->Args[1]);
        PossibleDeadConst = CurrentIR.GetNode(Prev->Args[0]);
      } else {
        return;
      }

      const bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
      FoldToBitTest(ValNode, SignBit, BranchIfSet);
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
      auto FirstOp = CurrentIR.GetOp<IR::IROp_Header>(FirstNode);
      Ref ValNode {};
      Ref ConstNode {};
      uint32_t Bit {};
      if (FirstOp->Op == OP_AND && FirstNode->GetUses() == 1 && FirstOp->Size >= OpSize::i32Bit && FirstOp->Size <= OpSize::i64Bit &&
          TryMatchSingleBitConst(FirstOp->Args[0], FirstOp->Args[1],
                                 std::min(IR::OpSizeAsBits(FirstOp->Size), IR::OpSizeAsBits(Prev->Size)), ValNode, ConstNode, Bit)) {
        FoldToBitTest(ValNode, Bit, Op->Cond == CondClass::NEQ);
        ExtraDeadNode = FirstNode;
        PossibleDeadConst = ConstNode;
      } else {
        // We've matched. Fold the compare into branch.
        IREmit->ReplaceNodeArgument(CodeNode, 0, FirstNode);
        IREmit->ReplaceNodeArgument(CodeNode, 1, CurrentIR.GetNode(Prev->Args[1]));
        Op->FromNZCV = false;
        Op->CompareSize = Prev->Size;
      }
    } else if (Op->Cond == CondClass::MI || Op->Cond == CondClass::PL || Op->Cond == CondClass::SLT || Op->Cond == CondClass::SGE) {
      // x - 0 sets N to bit (Width - 1) of x and clears V.
      const uint32_t SignBit = IR::OpSizeAsBits(Prev->Size) - 1;
      const bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
      FoldToBitTest(CurrentIR.GetNode(Prev->Args[0]), SignBit, BranchIfSet);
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
  if (ExtraDeadNode) {
    IREmit->Remove(ExtraDeadNode);
  }
  RemoveIfDeadConst(PossibleDeadConst);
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

  fextl::vector<uint8_t> SelectFlagsDead(OrigSSACount, 0);
  fextl::vector<Ref> CanonOf(OrigSSACount, nullptr);

  auto LookupCanon = [&](Ref Node) -> Ref {
    if (!Node) {
      return nullptr;
    }
    const uint32_t ID = CurrentIR.GetID(Node).Value;
    if (ID < OrigSSACount && CanonOf[ID] != nullptr) {
      return CanonOf[ID];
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
      FlagsRead = CFG.Get(Op->TrueBlock)->Flags | CFG.Get(Op->FalseBlock)->Flags;
    } else if (ExitOp->Op == IR::OP_JUMP) {
      FlagsRead = CFG.Get(ExitOp->Args[0])->Flags;
    }

    auto Scan = CodeLast;
    while (true) {
      auto [CodeNode, IROp] = Scan();
      if (IROp->Op == OP_SELECT) {
        HasCandidate = true;
      } else if (IROp->Op == OP_NZCVSELECT) {
        const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
        if (ID < OrigSSACount && (FlagsRead & LiveHostFlags) == 0) {
          SelectFlagsDead[ID] = 1;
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
          if (RegValue[LoadOp->Reg] != nullptr) {
            CanonOf[ID] = RegValue[LoadOp->Reg];
          } else {
            RegValue[LoadOp->Reg] = CodeNode;
            CanonOf[ID] = CodeNode;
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
        CanonOf[ID] = LookupCanon(CurrentIR.GetNode(IROp->Args[0]));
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
        if (!SelectFlagsDead[ID] || !FlagNode || (Size != OpSize::i32Bit && Size != OpSize::i64Bit)) {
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

  auto TryRemoveDead = [&](Ref Node) {
    if (Node && Node->GetUses() == 0) {
      IREmit->Remove(Node);
    }
  };

  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    if (++VecScratch.Gen == 0) {
      std::fill(VecScratch.Stamp.begin(), VecScratch.Stamp.end(), 0);
      VecScratch.Gen = 1;
    }
    const uint32_t Gen = VecScratch.Gen;

    // Step 1: Backward scan to check if this block has any vector candidates
    // and to mark FPR StoreRegister nodes that are overwritten before any fault
    // or block exit along with their exact intra-block LoadRegister read count.
    bool HasCandidate = false;
    bool HasMultiply = false;
    uint32_t KilledMask = 0;
    std::array<OpSize, 32> KilledSize {};
    std::array<uint32_t, 32> ReadsAfter {};

    auto Scan = CodeLast;
    while (true) {
      auto [CodeNode, IROp] = Scan();
      const IROps OpCode = IROp->Op;
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;

      if (OpCode == OP_VOR || OpCode == OP_VXOR || (HasMultiply && OpCode == OP_VDUPELEMENT)) {
        HasCandidate = true;
      }
      HasMultiply |= OpCode == OP_VFMUL || OpCode == OP_VFMLA || OpCode == OP_VMUL;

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

    auto LookupCanon = [&](Ref Node) -> Ref {
      const uint32_t ID = CurrentIR.GetID(Node).Value;
      if (ID < OrigSSACount && VecScratch.Stamp[ID] == Gen && VecScratch.CanonOf[ID] != nullptr) {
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
      if (ID >= OrigSSACount || VecScratch.Stamp[ID] != Gen) {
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
        if (SID < OrigSSACount && VecScratch.StoreKilled[SID] == 1 && VecScratch.StoreReads[SID] == 1 &&
            VID < OrigSSACount && VecScratch.Stamp[VID] == Gen && ValNode->GetUses() == 1) {
          IROp_Header* ValOp = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (ValOp->Op == ExpectedOp && ValOp->Size == Size) {
            Out = {.OpNode = ValNode, .Op = ValOp, .LoadNode = Node, .StoreNode = StoreNode};
            return true;
          }
        }
      }
      return false;
    };

    auto RemoveStore = [&](Ref StoreNode) {
      for (auto& Slot : Slots) {
        if (Slot.Store == StoreNode) {
          Slot = {};
        }
      }
      IREmit->Remove(StoreNode);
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

      if (OpCode == OP_VAND || OpCode == OP_VANDN || OpCode == OP_VDUPELEMENT) {
        if (ID < OrigSSACount) {
          VecScratch.Stamp[ID] = Gen;
          VecScratch.CanonOf[ID] = CodeNode;
          VecScratch.LoadVal[ID] = nullptr;
          VecScratch.LoadStore[ID] = nullptr;
        }
        It = Next;
        continue;
      }

      // AArch64 can read one element of the second multiplicand directly. Keep FP operand
      // order (NaN selection) and never contract separate guest multiply/add instructions.
      if ((OpCode == OP_VFMUL || OpCode == OP_VFMLA || OpCode == OP_VMUL) && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i32Bit || (OpCode != OP_VMUL && IROp->ElementSize == OpSize::i64Bit))) {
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
          } else if (OpCode == OP_VFMUL) {
            Result = IREmit->_VFMulElement(IROp->ElementSize, Vector, Source, Index);
          } else {
            Result = IREmit->_VMulElement(Vector, Source, Index);
          }
          IREmit->ReplaceUsesWithAfter(CodeNode, Result, CurrentIR.at(CodeNode));
          IREmit->Remove(CodeNode);
          RemoveInner(Dup);
          return true;
        };
        if (!TryFoldElement(1) && OpCode == OP_VMUL) {
          TryFoldElement(0);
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
          IREmit->Remove(CodeNode);
          RemoveInner(AndM);
          RemoveInner(AndnM);
          auto CleanupDeadMaskLoad = [&](Ref OldMask) {
            if (OldMask == MaskNode || CurrentIR.GetOp<IROp_Header>(OldMask)->Op != OP_LOADREGISTER || OldMask->GetUses() != 0) {
              return;
            }
            const uint32_t OldID = CurrentIR.GetID(OldMask).Value;
            IREmit->Remove(OldMask);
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
            IREmit->Remove(CodeNode);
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
          IREmit->Remove(CodeNode);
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
          IREmit->Remove(CodeNode);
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
    FlagsRead = CFG.Get(Op->TrueBlock)->Flags | CFG.Get(Op->FalseBlock)->Flags;
  } else if (ExitOp->Op == IR::OP_JUMP) {
    FlagsRead = CFG.Get(ExitOp->Args[0])->Flags;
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
          if (!Eliminated && IROp->Op == OP_SUBNZCV && IROp->Size < OpSize::i32Bit && !(PreFlagsRead & (FLAG_N | FLAG_V))) {
            if (Ref RemovedAPFLG = PromoteNarrowSubNZCV<kAPFLG>(IREmit, CurrentIR, CodeNode, IROp)) {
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
    const auto& Predecessors = CFG.Get(ID)->Predecessors;
    bool Full = false;

    if (Predecessors.empty() || BlockHeader->C<IROp_CodeBlock>()->EntryPoint) {
      // Conservatively assume there was full parity before the start block, and before any block that can also be entered from
      // outside the multiblock: its predecessors here don't set PF on that path.
      Full = true;
    } else {
      // If any predecessor needs full parity at the end, we need full parity.
      for (auto Pred : Predecessors) {
        Full |= (CFG.Get(Pred)->Flags == FULL);
      }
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

  fextl::deque<uint32_t> Worklist;
  for (uint32_t ID = 0; ID < CFG.BlockMap.size(); ++ID) {
    CFG.BlockMap[ID].Flags = 0;
    CFG.BlockMap[ID].InWorklist = true;
    Worklist.push_back(ID);
  }

  for (; !Worklist.empty(); Worklist.pop_back()) {
    auto Block = Worklist.back();
    auto Info = CFG.Get(Block);
    Info->InWorklist = false;

    if (ProcessBlock<true, true, true>(IREmit, CurrentIR, Info->Node, CFG)) {
      for (auto Pred : Info->Predecessors) {
        CFG.AddWorklist(Worklist, Pred);
      }
    }
  }

  for (uint32_t ID = 0; ID < CFG.BlockMap.size(); ++ID) {
    ProcessBlock<true, true, false>(IREmit, CurrentIR, CFG.BlockMap[ID].Node, CFG);
  }
}

void DeadFlagCalculationEliminination::FoldShiftedALU(IREmitter* IREmit, IRListView& CurrentIR) {
  auto IsGPRNode = [&](OrderedNodeWrapper Wrap) -> bool {
    const auto ArgOp = CurrentIR.GetOp<IR::IROp_Header>(Wrap)->Op;
    return ArgOp != OP_INLINECONSTANT && ArgOp != OP_INLINEENTRYPOINTOFFSET;
  };

  auto IsGPRClass = [](RegClass Class) -> bool {
    return Class == RegClass::GPRFixed || Class == RegClass::GPR;
  };

  auto MatchShiftOp = [&](OrderedNodeWrapper ShiftWrap, OpSize Size, bool IsAndXor, bool IsOr,
                          Ref& OutShiftNode, Ref& OutShiftInput, ShiftType& OutType, uint8_t& OutAmount) -> bool {
    Ref ShiftNode = CurrentIR.GetNode(ShiftWrap);
    if (ShiftNode->GetUses() != 1) {
      return false;
    }
    const auto* ShiftHeader = CurrentIR.GetOp<IROp_Header>(ShiftWrap);
    if (ShiftHeader->Size != Size) {
      return false;
    }

    ShiftType Type;
    switch (ShiftHeader->Op) {
    case OP_LSHL: Type = ShiftType::LSL; break;
    case OP_LSHR: Type = ShiftType::LSR; break;
    case OP_ASHR:
      if (IsOr) {
        return false;
      }
      Type = ShiftType::ASR;
      break;
    case OP_ROR:
      if (!IsAndXor) {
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

  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    std::array<Ref, 32> RegStore {};
    std::array<uint32_t, 32> RegStoreReads {};
    std::array<Ref, 32> RegStoreLoad {};
    std::array<uint8_t, 32> RegStoreSrcReg {};
    RegStoreSrcReg.fill(0xFF);

    auto InvalidateAllRegStores = [&]() {
      RegStore.fill(nullptr);
      RegStoreReads.fill(0);
      RegStoreLoad.fill(nullptr);
      RegStoreSrcReg.fill(0xFF);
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
          if (RegStore[LoadOp->Reg] != nullptr) {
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
          // Invalidate any pending shift store whose input register is now
          // overwritten so folding cannot extend that input past this store
          // and introduce an extra SRA copy.
          for (uint8_t r = 0; r < 32; ++r) {
            if (r != W && RegStoreSrcReg[r] == W) {
              RegStore[r] = nullptr;
              RegStoreReads[r] = 0;
              RegStoreLoad[r] = nullptr;
              RegStoreSrcReg[r] = 0xFF;
            }
          }

          RegStore[W] = CodeNode;
          RegStoreReads[W] = 0;
          RegStoreLoad[W] = nullptr;
          RegStoreSrcReg[W] = 0xFF;

          const auto* ValHeader = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
          if (ValHeader->Op == OP_LSHL || ValHeader->Op == OP_LSHR || ValHeader->Op == OP_ASHR || ValHeader->Op == OP_ROR) {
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

      if (IsAddSub || IsAndXor || IsOr) {
        const OpSize Size = IROp->Size;
        if (Size == OpSize::i32Bit || Size == OpSize::i64Bit) {
          const OrderedNodeWrapper Src1 = IROp->Args[0];
          const OrderedNodeWrapper Src2 = IROp->Args[1];
          if (IsGPRNode(Src1) && IsGPRNode(Src2)) {
            const bool Commutative = (Op != OP_SUB);

            auto TryMatchOperand = [&](OrderedNodeWrapper CandWrap, OrderedNodeWrapper OtherWrap,
                                       Ref& OutShiftNode, Ref& OutShiftInput, Ref& OutOther,
                                       Ref& OutDeadLoad, Ref& OutDeadStore, uint8_t& OutDeadReg,
                                       ShiftType& OutType, uint8_t& OutAmount) -> bool {
              if (CandWrap == OtherWrap) {
                return false;
              }

              // Case 1: Direct single-use SSA shift producer.
              if (MatchShiftOp(CandWrap, Size, IsAndXor, IsOr, OutShiftNode, OutShiftInput, OutType, OutAmount)) {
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
              Ref St1 = RegStore[R];
              if (!St1 || RegStoreReads[R] != 1 || RegStoreLoad[R] != CandNode) {
                return false;
              }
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

              if (!MatchShiftOp(St1Header->Args[0], Size, IsAndXor, IsOr, OutShiftNode, OutShiftInput, OutType, OutAmount)) {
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
            uint8_t DeadReg = 0;
            ShiftType Type = ShiftType::LSL;
            uint8_t Amount = 0;

            bool Matched = TryMatchOperand(Src2, Src1, ShiftNode, ShiftInput, OtherNode,
                                           DeadLoad, DeadStore, DeadReg, Type, Amount);
            if (!Matched && Commutative) {
              Matched = TryMatchOperand(Src1, Src2, ShiftNode, ShiftInput, OtherNode,
                                        DeadLoad, DeadStore, DeadReg, Type, Amount);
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
              default: FEX_UNREACHABLE;
              }

              if (CodeNode->GetUses() != 0) {
                IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
              }
              IREmit->Remove(CodeNode);
              if (DeadLoad) {
                IREmit->Remove(DeadLoad);
                IREmit->Remove(DeadStore);
                RegStore[DeadReg] = nullptr;
                RegStoreReads[DeadReg] = 0;
                RegStoreLoad[DeadReg] = nullptr;
                RegStoreSrcReg[DeadReg] = 0xFF;
              }
              IREmit->Remove(ShiftNode);
              continue;
            }
          }
        }
      }

      // Conservatively invalidate pending SRA shift stores across any
      // potentially faulting or state-observing side effect.
      if (IR::HasSideEffects(Op) && Op != OP_LOADCONTEXT && Op != OP_STOREPF && Op != OP_STOREAF) {
        InvalidateAllRegStores();
      }
    }
  }
}

void DeadFlagCalculationEliminination::FoldSignExtendingLoads(IREmitter* IREmit, IRListView& CurrentIR) {
  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;

      if (IROp->Op != OP_SBFE) {
        continue;
      }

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
    }
  }
}

void DeadFlagCalculationEliminination::Run(IREmitter* IREmit) {
  FEXCORE_PROFILE_SCOPED("PassManager::DFE");

  auto CurrentIR = IREmit->ViewIR();
  fextl::deque<uint32_t> Worklist;

  Scratch.WriteBack = false;

  // Initialize CFG
  ControlFlowGraph CFG {.IR = CurrentIR};
  CFG.Init(Worklist, CurrentIR.GetHeader()->BlockCount);

  // Gather CFG
  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    auto Block = BlockHeader->C<IROp_CodeBlock>();
    auto CodeLast = CurrentIR.at(Block->Last);
    --CodeLast;
    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op == IR::OP_CONDJUMP) {
      auto Op = ExitOp->C<IR::IROp_CondJump>();

      CFG.RecordEdge(Block->ID, Op->TrueBlock);
      CFG.RecordEdge(Block->ID, Op->FalseBlock);
    } else if (ExitOp->Op == IR::OP_JUMP) {
      CFG.RecordEdge(Block->ID, ExitOp->Args[0]);
    }

    CFG.Get(Block->ID)->Node = BlockNode;
  }

  // After processing a block, if we made progress, we must process its
  // predecessors to propagate globally. A block will be reprocessed only if
  // there is a loop backedge.
  for (; !Worklist.empty(); Worklist.pop_back()) {
    auto Block = Worklist.back();
    auto Info = CFG.Get(Block);
    Info->InWorklist = false;

    if (APFLG ? ProcessBlock<true, false, false>(IREmit, CurrentIR, Info->Node, CFG) :
                ProcessBlock<false, false, false>(IREmit, CurrentIR, Info->Node, CFG)) {
      for (auto Pred : Info->Predecessors) {
        CFG.AddWorklist(Worklist, Pred);
      }
    }
  }

  if (APFLG && Scratch.WriteBack && CFG.BlockMap.size() > 1) {
    CurrentIR = IREmit->ViewIR();
    SolveFromNothingLive(IREmit, CurrentIR, CFG);
  }

  CurrentIR = IREmit->ViewIR();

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
      uint32_t FlagsOut = CFG.Get(Op->TrueBlock)->Flags | CFG.Get(Op->FalseBlock)->Flags;

      const unsigned LiveHostFlags = FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0);
      if ((FlagsOut & LiveHostFlags) == 0 && Op->FromNZCV) {
        FoldBranch(IREmit, CurrentIR, Op, ExitNode);
      }
    }
  }

  if (CSSC) {
    FoldCSSC(IREmit, CurrentIR, CFG);
  }

  FoldVectorBitwise(IREmit, CurrentIR);
  FoldShiftedALU(IREmit, CurrentIR);
  FoldSignExtendingLoads(IREmit, CurrentIR);
  Narrow32BitBfe(IREmit, CurrentIR);

  // The parity optimization works on the deferred raw PF, which APFLG
  // replaces with NZCV bit 26.
  if (CurrentIR.GetHeader()->ReadsParity && !APFLG) {
    OptimizeParity(IREmit, CurrentIR, CFG);
  }
}

void DeadFlagCalculationEliminination::Narrow32BitBfe(IREmitter* IREmit, IRListView& CurrentIR) {
  auto IsInlineConst = [&](OrderedNodeWrapper Arg) -> bool {
    return !Arg.IsInvalid() && CurrentIR.GetOp<IROp_Header>(Arg)->Op == OP_INLINECONSTANT;
  };

  auto CanNarrowTo32Bit = [&](const IROp_Header* SrcOp) -> bool {
    switch (SrcOp->Op) {
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_UMUL:
      // 12-bit add/sub immediates and register multiplies have identical encodings at 32-bit
      // and architecturally zero-extend bits 63..32 on ARM64.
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

  for (auto [BlockNode, _] : CurrentIR.GetBlocks()) {
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(BlockNode)) {
      if (IROp->Op != OP_BFE || IROp->Size != OpSize::i64Bit) {
        continue;
      }

      const auto* Bfe = IROp->C<IROp_Bfe>();
      if (Bfe->lsb != 0 || Bfe->Width != 32) {
        continue;
      }

      Ref SrcNode = CurrentIR.GetNode(Bfe->Src);
      IROp_Header* SrcOp = CurrentIR.GetOp<IROp_Header>(Bfe->Src);
      if (!CanNarrowTo32Bit(SrcOp)) {
        continue;
      }

      if (SrcOp->Size == OpSize::i64Bit) {
        if (SrcNode->GetUses() != 1) {
          continue;
        }
        SrcOp->Size = OpSize::i32Bit;
        SrcOp->ElementSize = OpSize::i32Bit;
      } else if (SrcOp->Size != OpSize::i32Bit) {
        continue;
      }

      IREmit->ReplaceUsesWithAfter(CodeNode, SrcNode, CurrentIR.at(CodeNode));
      IREmit->Remove(CodeNode);
    }
  }
}

fextl::unique_ptr<Pass> CreateDeadFlagCalculationEliminination(bool APFLG, bool CSSC, bool SHA3) {
  return fextl::make_unique<DeadFlagCalculationEliminination>(APFLG, CSSC, SHA3);
}

} // namespace FEXCore::IR
