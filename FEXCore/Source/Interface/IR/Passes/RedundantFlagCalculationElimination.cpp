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
#include <initializer_list>
#include <optional>
#include <utility>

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
  bool Seen;              ///< SinkCarryInvert has reached this block
  bool SeenAPFLG;         ///< SinkStoreAPFLG has reached this block
  bool IsCallReturnBlock; ///< Target of an in-unit CallReturnBlock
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
        .Seen = false,
        .SeenAPFLG = false,
        .IsCallReturnBlock = false,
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
      .Seen = false,
      .SeenAPFLG = false,
      .IsCallReturnBlock = false,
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
// of each LoadNZCV under APFLG. A dry run tracks removals in Uses instead of the IR.
struct APFLGScratch {
  fextl::vector<uint32_t> Gen;
  fextl::vector<uint32_t> Uses;
  fextl::vector<uint32_t> Seen;
  fextl::vector<uint8_t> NeedPA;
  uint32_t Run = 0;
  // A kept flag-preserving op (RmifNZCV, ShiftFlags, RotateFlags, CmpPairZ preserve,
  // CarryInvert, StoreNZCV, or APFLG StoreAPFLG/CondAdd/Sub) stays live before an
  // in-unit branch and could keep dead flags cycling around a loop.
  bool FlagCycleCandidate = false;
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
  std::optional<unsigned> FoldTestSelect(IREmitter* IREmit, IRListView& IR, Ref Test, IROp_Header* H, Ref Select, uint64_t& Candidates);
  template<bool kDryRun>
  [[gnu::always_inline]] bool EliminateDeadCode(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint8_t Traits);
  template<bool kAPFLG>
  Ref PromoteNarrowSubNZCV(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint32_t LiveFlags);
  void FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode);
  void FoldAXFlagConsumers(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph* CFGPtr);
  void SimplifySingleHalfVectorTests(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph* CFG);
  void SetFloatFlagsAfterBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode, uint32_t TrueFlags, uint32_t FalseFlags);
  template<bool kAPFLG>
  void FoldNegImmAddSub(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint32_t LiveFlags);
  void SinkCarryInvert(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void SinkStoreAPFLG(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void FoldCSSC(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG);
  void EliminateRedundantMaskShifts(IREmitter* IREmit, IRListView& CurrentIR, const ControlFlowGraph* CFG);
  void FoldVectorBitwise(IREmitter* IREmit, IRListView& CurrentIR);
  bool FoldScalarZeroInsert(IREmitter* IREmit, IRListView& CurrentIR, const ControlFlowGraph* CFG);
  void ForwardScalarInserts(IREmitter* IREmit);
  void LowerZeroAVXHighStores(IREmitter* IREmit);
  bool SolveZeroAboveAcrossBlocks(IRListView& CurrentIR, const ControlFlowGraph& CFG);
  bool FoldBitwiseExtrAndBitfield(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldShiftedALU(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldSignExtendAndNarrowBfe(IREmitter* IREmit, IRListView& CurrentIR);
  void FoldIntMulAdd(IREmitter* IREmit, IRListView& CurrentIR);
  CondClass X86ToArmFloatCond(CondClass X86);
  // kSolve: SolveFromNothingLive, which computes the least fixed point from
  // nothing live (and narrows APFLG LoadNZCV reads); with kDryRun, computes
  // the result without changing the IR.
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
  // BlockKinds per block ID, from the last time that ProcessBlock went through the block
  fextl::vector<uint64_t> BlockCandidates;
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
    fextl::vector<Ref> DeadZeroReadStore;
    fextl::vector<uint32_t> DeadZeroReadStoreGen;
    fextl::vector<Ref> CanonOf;
    fextl::vector<Ref> LoadVal;
    fextl::vector<Ref> LoadStore;
    fextl::vector<uint32_t> LoadWriteCount;
    fextl::vector<Ref> DeferredDeadLoads;
    uint32_t Gen = 0;
  };
  VecBitwiseScratch VecScratch;
  struct IntMulScratchData {
    fextl::vector<uint32_t> Stamp;
    fextl::vector<uint32_t> RemovedStamp;
    fextl::vector<uint8_t> StoreKilled;
    fextl::vector<uint32_t> StoreReads;
    fextl::vector<Ref> DeadZeroReadStore;
    fextl::vector<uint32_t> DeadZeroReadStoreGen;
    fextl::vector<Ref> LoadVal;
    fextl::vector<Ref> LoadStore;
    fextl::vector<uint32_t> LoadWriteCount;
    uint32_t Gen = 0;
  };
  IntMulScratchData IntMulScratch;
  struct ScalarZeroScratchData {
    fextl::vector<uint32_t> Stamp;
    fextl::vector<uint8_t> ZeroAbove;
    fextl::vector<uint8_t> LoadReg;
    fextl::vector<Ref> LoadZeroStore;
    uint32_t Gen = 0;
  };
  ScalarZeroScratchData ScalarZeroScratch;

  // Bits of each XMM register that can be nonzero: everything from bit N up is known to be zero, 128 means unknown.
  using ZeroAboveRegs = std::array<uint8_t, 32>;
  static constexpr uint8_t ZeroAboveUnknown = 128;

  // By value, so that the compiler sees no aliases and uses vector instructions.
  static ZeroAboveRegs MaxOfRegs(ZeroAboveRegs A, ZeroAboveRegs B) {
    for (size_t i = 0; i < A.size(); ++i) {
      A[i] = std::max(A[i], B[i]);
    }
    return A;
  }

  struct ZeroAboveFact {
    enum class Kind : uint8_t {
      LoadReg,    ///< Value[Dst] = Reg[R]
      StoreReg,   ///< Reg[R] = Value[A]
      UnknownReg, ///< Reg[R] = unknown
      UnknownAll, ///< Every register is unknown
      Const,      ///< Value[Dst] = Bits
      Max,        ///< Value[Dst] = max(Value[A], Value[B], Bits)
      Min,        ///< Value[Dst] = min(Value[A], Value[B])
    };
    Kind Op;
    uint8_t Reg;
    uint8_t Bits;
    uint32_t Dst;
    uint32_t A;
    uint32_t B;
  };
  struct ZeroAboveSolverData {
    fextl::vector<ZeroAboveFact> Facts;
    fextl::vector<uint32_t> FactEnd;
    fextl::vector<uint32_t> Order;
    fextl::vector<uint8_t> Value;
    fextl::vector<ZeroAboveRegs> In;
    fextl::vector<ZeroAboveRegs> Out;
  };
  ZeroAboveSolverData ZeroAboveSolver;

  // Whether any block has a scalar insert candidate.
  bool HasScalarInsert {};

  /// An x86 instruction that writes the low element of an XMM register and keeps the rest.
  struct ScalarInsertDef {
    Ref Insert;
    Ref Upper; ///< Supplies the bits above the element
    Ref Store; ///< The register write, if Insert is stored to an XMM register
    uint32_t Index;
    uint8_t Bits;
    bool KeepsOwnUpper;      ///< Upper is the register that Store writes
    bool AfterCopy;          ///< Comes right behind a register copy, which the JIT folds into the insert
    bool NeedsInsert;        ///< Something reads the whole register or needs the full vector
    bool HasLiveUpperRead;   ///< Some non-TrulyDead insert reads this def's upper bits
    bool HasDirectNonLowUse; ///< Direct SSA use (other than Store) reads > Bits or live upper bits
    bool Overwritten;        ///< Store != nullptr: next full write comes before any fault; pure SSA: true
    bool IsMultiInstOnAFP;   ///< Under FEAT_AFP, non-narrowed lowering emits > 1 instruction even when KeepsOwnUpper
    bool TrulyDead;          ///< Upper bits are strictly dead: no VInsElement needed and Upper is not required
    bool DeadForLiveSplit;   ///< KeepsOwnUpper + Overwritten + !NeedsInsert + !SVE256: Store can be dropped
    bool Split;              ///< Becomes a scalar operation (and an insert if !EliminateStore)
    bool SplitFromUpstream;  ///< Forwarded a LowAndUpper from an upstream split def
  };
  /// Producer -> consumer edge where To reads From's upper bits (and possibly low bits too).
  struct ScalarInsertUpperEdge {
    uint32_t From;
    uint32_t To;
    bool RequiresFullFrom; ///< To.Bits < From.Bits, or live FMA Upper == Addend match on FEAT_AFP
    bool IsDirect;         ///< Direct SSA use of From.Insert (not via LoadRegister)
    bool IsLowAndUpper;    ///< Consumer uses From as LowAndUpper via LoadRegister
  };
  /// An operand that only needs the low element, which Def provides.
  struct ScalarInsertUse {
    Ref User;
    uint32_t Def;
    uint32_t UserDef; ///< Consumer def index for LowAndUpper or AFP FMA Upper == Addend match
    uint8_t Arg;
    bool IsFMAAddendMatch; ///< On FEAT_AFP, User is FMA with Args[0] == Args[3] reading Def as Addend
  };
  struct ScalarInsertLoad {
    uint32_t Index;        ///< Zero if the node isn't an XMM register load
    uint32_t Def;          ///< The insert that wrote the register
  };
  struct ScalarInsertScratchData {
    fextl::vector<ScalarInsertDef> Defs;
    fextl::vector<ScalarInsertUse> Uses;
    fextl::vector<ScalarInsertUpperEdge> UpperEdges;
    fextl::vector<ScalarInsertLoad> LoadInfo;
    fextl::vector<uint32_t> NodeToDef;
    fextl::vector<Ref> Loads;
  };
  ScalarInsertScratchData ScalarInsertScratch;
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

  case OP_ANDNWITHFLAGS:
    return FlagInfo::Pack({
      .Write = FLAG_NZCV,
      .Replacement = OP_ANDN,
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
  case OP_ROTATEFLAGS: return FlagInfo::Pack({.Special = true});

  case OP_RDRAND: return FlagInfo::Pack({.Write = FLAG_NZCV});
  case OP_WFET: return FlagInfo::Pack({.Write = FLAG_ALL});

  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_SUBEXTNZCV:
  case OP_TESTNZ:
  case OP_TESTZ:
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

  case OP_CMPPAIRZ: return FlagInfo::Pack({.Special = true});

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

  // Can leave the unit
  case OP_VALIDATECODE: return FlagInfo::Pack({.Read = FLAG_ALL});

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
  std::array<FlagInfo, OP_LAST + 1> ret = {};

  for (unsigned i = 0; i < OP_LAST; ++i) {
    ret[i] = ClassifyConst(IROps(i));
  }

  return ret;
}();

// What the walks over all ops need to know about an op, so that the common ones cost one load and one test.
enum OpTrait : uint8_t {
  // FoldNegImmAddSub: an addition or subtraction.
  TRAIT_ADD_SUB = 1U << 0,
  // SolveZeroAboveAcrossBlocks: may write an XMM register, or a value whose upper bits can be known.
  TRAIT_ZERO_ABOVE = 1U << 1,
  // ProcessBlock: reads or writes flags, so that FlagInfos has something about it.
  TRAIT_FLAGS = 1U << 2,
  // EliminateDeadCode: has to stay even if nothing uses the result.
  TRAIT_SIDE_EFFECTS = 1U << 3,
};

static bool IsZeroVectorOp(const IROp_Header* H) {
  if (H->Op == OP_LOADNAMEDVECTORCONSTANT) {
    return H->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
  }
  if (H->Op == OP_VECTORIMM) {
    return H->C<IROp_VectorImm>()->Immediate == 0;
  }
  return false;
}

static bool IsScalarFMAInsert(IROps Op) {
  return Op == OP_VFMLASCALARINSERT || Op == OP_VFMLSSCALARINSERT || Op == OP_VFNMLASCALARINSERT || Op == OP_VFNMLSSCALARINSERT;
}

// Safe ops that do not implicitly clobber guest FPRs outside explicit StoreRegister.
static constexpr bool PreservesFPRRegs(IROps Op) {
  if (!IR::HasSideEffects_[Op]) {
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
  case OP_VLOADVECTORMASKEDPAIR:
  case OP_VLOADVECTORGATHERMASKEDPAIR:
  case OP_VSTOREVECTORMASKEDPAIR:
  case OP_PUSH:
  case OP_PUSHTWO:
  case OP_POP:
  case OP_POPTWO:
  case OP_REPSCAS:
  case OP_REPCMPS:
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
  case OP_ANDNWITHFLAGS:
  case OP_ADCWITHFLAGS:
  case OP_ADCZEROWITHFLAGS:
  case OP_SBBWITHFLAGS:
  case OP_SHIFTFLAGS:
  case OP_ROTATEFLAGS:
  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_SUBEXTNZCV:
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
  case OP_VSTRINGEQUALANY:
  case OP_VSTRINGRANGES:
  case OP_JUMP:
  case OP_CONDJUMP:
  case OP_SWITCHJUMP:
  case OP_STORECONTEXT:
  case OP_STORECONTEXTINDEXED:
  case OP_STORECONTEXTPAIR:
    // Context stores write CPUState fields (e.g. AVX high-128), not architectural XMM/V registers.
    return true;
  default: return false;
  }
}

constexpr auto OpTraits = [] {
  std::array<uint8_t, OP_LAST + 1> Ret {};
  for (auto Op : {OP_ADD, OP_SUB, OP_ADDWITHFLAGS, OP_SUBWITHFLAGS, OP_ADDNZCV, OP_SUBNZCV}) {
    Ret[Op] |= TRAIT_ADD_SUB;
  }
  for (size_t Op = 0; Op < Ret.size(); ++Op) {
    if (!PreservesFPRRegs(IROps(Op))) {
      Ret[Op] |= TRAIT_ZERO_ABOVE;
    }
    if (FlagInfos[Op].Raw != 0) {
      Ret[Op] |= TRAIT_FLAGS;
    }
    if (IR::HasSideEffects_[Op] || IR::KeepUnused_[Op]) {
      Ret[Op] |= TRAIT_SIDE_EFFECTS;
    }
  }
  for (auto Op : {OP_LOADREGISTER, OP_STOREREGISTER, OP_LOADNAMEDVECTORCONSTANT, OP_VECTORIMM, OP_LOADMEM, OP_LOADMEMTSO, OP_LOADCONTEXT,
                  OP_LOADCONTEXTINDEXED, OP_VCASTFROMGPR, OP_VINSGPR, OP_VMOV, OP_VFADDV, OP_VAND, OP_VANDN, OP_VOR, OP_VXOR, OP_VINSELEMENT,
                  OP_FCMP}) {
    Ret[Op] |= TRAIT_ZERO_ABOVE;
  }
  for (auto Op : {OP_VSTOFVECTORINSERT, OP_VSTOFGPRINSERT, OP_VFADDSCALARINSERT, OP_VFSUBSCALARINSERT, OP_VFMULSCALARINSERT,
                  OP_VFDIVSCALARINSERT, OP_VFMINSCALARINSERT, OP_VFMAXSCALARINSERT, OP_VFSQRTSCALARINSERT, OP_VFRSQRTSCALARINSERT,
                  OP_VFRECPSCALARINSERT, OP_VFTOFSCALARINSERT, OP_VFTOISCALARINSERT, OP_VFCMPSCALARINSERT, OP_VFMLASCALARINSERT,
                  OP_VFMLSSCALARINSERT, OP_VFNMLASCALARINSERT, OP_VFNMLSSCALARINSERT}) {
    Ret[Op] |= TRAIT_ZERO_ABOVE;
  }
  return Ret;
}();

// The folds below each walk all ops of a block, but most blocks have nothing for them to change. ProcessBlock sees every op anyway, so it
// finds the blocks that do.
//
// Nearly every pattern joins two ops: one makes a value, and a later one uses it. All values are local to a block, so both are in the same
// block, in this order. An op has the kinds of ops that patterns look for, and it wants the kinds that have to come after it in a pattern
// that starts with it. ProcessBlock goes backwards. When it reaches an op it already knows the kinds that come after it.
//
// A fold that learns a new pattern has to add the ops that the pattern needs here. The same goes for ops that come up between ProcessBlock
// and the fold. An op that goes away in between only costs a walk that finds nothing.
enum OpKind : uint32_t {
  // FoldVectorBitwise.
  KIND_VECTOR_LOGIC = 1U << 0,
  KIND_VECTOR_XOR = 1U << 1,
  KIND_VECTOR_NOT_USER = 1U << 2,
  KIND_VECTOR_MULTIPLY = 1U << 3,
  KIND_VECTOR_ADD_SUB = 1U << 4,
  KIND_VECTOR_COMPARE = 1U << 5,
  KIND_VECTOR_ZIP = 1U << 6,
  KIND_VECTOR_ZIP2 = 1U << 7,
  // FoldBitwiseExtrAndBitfield.
  KIND_SHIFT_LEFT = 1U << 8,
  KIND_SHIFT_RIGHT = 1U << 9,
  KIND_LOGICAL_SHIFT_RIGHT = 1U << 10,
  KIND_AND = 1U << 11,
  KIND_LOGIC = 1U << 12,
  // FoldShiftedALU: takes a shifted operand.
  KIND_SHIFT_USER = 1U << 13,
  // SinkCarryInvert.
  KIND_COND_JUMP = 1U << 14,

  // The rest counts on its own.
  // FoldScalarZeroInsert: an insert into a vector, or a zero that may be overwritten.
  KIND_SCALAR_ZERO_INSERT = 1U << 15,
  // FoldSignExtendAndNarrowBfe: a bitfield extract.
  KIND_BFE = 1U << 16,
  // FoldCSSC: an OP_SELECT (standalone) or OP_NZCVSELECT (needs a preceding flag producer).
  KIND_SELECT = 1U << 17,
  // SolveZeroAboveAcrossBlocks: an insert into a vector. Only the whole function's answer counts.
  KIND_SCALAR_INSERT = 1U << 18,
  // AtomicConstantFoldPass: an atomic operation. This is for the whole function too.
  KIND_ATOMIC_FETCH = 1U << 19,
  // EliminateRedundantMaskShifts: an arithmetic right shift that may sign-extend an already-formed lane mask.
  KIND_VECTOR_SSHR = 1U << 20,
  // FoldVectorBitwise: scalar unary dup bypass and extract through VInsElement.
  KIND_VECTOR_SCALAR_DUP = 1U << 21,
  KIND_VECTOR_EXTRACT = 1U << 22,
  // FoldCSSC: an OP_NZCVSELECT paired with a preceding SUBNZCV/ADDNZCV/TESTNZ/SUBWITHFLAGS.
  KIND_NZCV_SELECT = 1U << 23,
  // PartialRegisterBfiElimination: a Bfi/Bfxil/And or zero-offset Bfe/Sbfe candidate.
  KIND_PARTIAL_REG = 1U << 24,
  // SinkStoreAPFLG.
  KIND_COND_JUMP_APFLG = 1U << 25,
  // FoldIntMulAdd: scalar integer multiply-accumulate / widening multiply.
  KIND_INT_MUL = 1U << 26,
  // FoldAXFlagConsumers: NZCVSelect* or CondJump consuming AXFLAG.
  KIND_AXFLAG_CONSUMER = 1U << 27,
};

// What the ops of a block say about it: the kinds that it has in the lower half, and in the upper half the kinds that come after an op that
// wants them.
using BlockKinds = uint64_t;

constexpr BlockKinds Wanted(uint32_t Kinds) {
  return BlockKinds {Kinds} << 32;
}

// Adds an op in front of the ops that are in Kinds.
constexpr BlockKinds AddInFront(BlockKinds Kinds, BlockKinds Op) {
  return Kinds | (Op & (Kinds << 32 | UINT32_MAX));
}

constexpr BlockKinds FOLD_VECTOR_BITWISE =
  Wanted(KIND_VECTOR_LOGIC | KIND_VECTOR_XOR | KIND_VECTOR_NOT_USER | KIND_VECTOR_MULTIPLY | KIND_VECTOR_ADD_SUB | KIND_VECTOR_COMPARE |
         KIND_VECTOR_ZIP | KIND_VECTOR_ZIP2 | KIND_VECTOR_SCALAR_DUP | KIND_VECTOR_EXTRACT);
constexpr BlockKinds FOLD_BITFIELD = Wanted(KIND_SHIFT_LEFT | KIND_SHIFT_RIGHT | KIND_LOGICAL_SHIFT_RIGHT | KIND_AND | KIND_LOGIC);
constexpr BlockKinds FOLD_SHIFTED_ALU = Wanted(KIND_SHIFT_USER);
constexpr BlockKinds FOLD_CARRY_INVERT = Wanted(KIND_COND_JUMP);
constexpr BlockKinds FOLD_CSSC = KIND_SELECT | Wanted(KIND_NZCV_SELECT);
constexpr BlockKinds FOLD_BFE = KIND_BFE;
constexpr BlockKinds FOLD_STORE_APFLG = Wanted(KIND_COND_JUMP_APFLG);
constexpr BlockKinds FOLD_INT_MUL = KIND_INT_MUL;
constexpr BlockKinds FOLD_AXFLAG = Wanted(KIND_AXFLAG_CONSUMER);
// High bit in OpKinds signals that ProcessBlock should call ComputeCustomKind out-of-line.
constexpr BlockKinds KIND_CUSTOM = 1ULL << 63;

constexpr auto OpKinds = [] {
  std::array<BlockKinds, OP_LAST + 1> Ret {};
  auto Are = [&](std::initializer_list<IROps> Ops, uint32_t Kinds) {
    for (auto Op : Ops) {
      Ret[Op] |= Kinds;
    }
  };
  auto Want = [&](std::initializer_list<IROps> Ops, uint32_t Kinds) {
    for (auto Op : Ops) {
      Ret[Op] |= Wanted(Kinds);
    }
  };

  // Selects, absolute differences and three-way operations end in an or/xor. A select also has a VAND, but never without one of these.
  Are({OP_VOR, OP_VXOR}, KIND_VECTOR_LOGIC);
  Want({OP_VUQSUB, OP_VANDN, OP_VNOT, OP_VXOR, OP_VSHLI, OP_VUSHRI}, KIND_VECTOR_LOGIC);
  // An xor with a value that is equal to itself is an inversion.
  Are({OP_VXOR, OP_VANDN}, KIND_VECTOR_XOR);
  Want({OP_VCMPEQ}, KIND_VECTOR_XOR);
  // Inverted operands and negated zero-compares.
  Are({OP_VAND, OP_VBSL, OP_VNOT, OP_VANDN}, KIND_VECTOR_NOT_USER);
  Want({OP_VNOT, OP_VCMPEQZ}, KIND_VECTOR_NOT_USER);
  // Multiplies by one element.
  Are({OP_VFMUL, OP_VFMLA, OP_VFNMLA, OP_VFMLS, OP_VFNMLS, OP_VMUL}, KIND_VECTOR_MULTIPLY);
  Want({OP_VDUPELEMENT}, KIND_VECTOR_MULTIPLY);
  // Integer multiply-add and zero-operand vector add/sub folds. PMADDWD has a VSMULL2.
  Are({OP_VADD, OP_VSUB}, KIND_VECTOR_ADD_SUB);
  Want({OP_VMUL, OP_VMULELEMENT, OP_VSMULL2, OP_LOADNAMEDVECTORCONSTANT, OP_VECTORIMM}, KIND_VECTOR_ADD_SUB);
  // Compares with zero.
  Are({OP_VCMPEQ, OP_VCMPGT}, KIND_VECTOR_COMPARE);
  Want({OP_LOADNAMEDVECTORCONSTANT, OP_VECTORIMM}, KIND_VECTOR_COMPARE);
  // Interleaves that join the halves of products, or that narrow in three rounds.
  Are({OP_VZIP, OP_VZIP2}, KIND_VECTOR_ZIP);
  Want({OP_VMUL, OP_VUMULL, OP_VSMULL}, KIND_VECTOR_ZIP);
  Are({OP_VZIP2}, KIND_VECTOR_ZIP2);
  Want({OP_VZIP}, KIND_VECTOR_ZIP2);
  // Dead-upper VDupElement(0) feeding scalar unary op -> VDupElement(0),
  // 64-bit VDupElement over VExtr/VZip/VZip2 -> direct 32-bit VDupElement,
  // and VExtractToGPR through VInsElement.
  Are({OP_VDUPELEMENT}, KIND_VECTOR_SCALAR_DUP);
  Want({OP_VFRSQRTSCALARINSERT, OP_VFRECPSCALARINSERT, OP_VFSQRTSCALARINSERT, OP_VEXTR, OP_VZIP, OP_VZIP2}, KIND_VECTOR_SCALAR_DUP);
  Are({OP_VEXTRACTTOGPR}, KIND_VECTOR_EXTRACT);
  Want({OP_VINSELEMENT}, KIND_VECTOR_EXTRACT);
  Are({OP_VSSHRI}, KIND_VECTOR_SSHR);

  // Bitfield extracts (shift ops are gated on constant shift amounts via TRAIT_CUSTOM_KIND).
  Want({OP_AND}, KIND_LOGICAL_SHIFT_RIGHT);
  Are({OP_AND}, KIND_AND);
  Want({OP_BFE}, KIND_AND);
  // Inverted operands and FindMSB ^ (Bits - 1) -> CountLeadingZeroes.
  Are({OP_AND, OP_OR, OP_XOR}, KIND_LOGIC);
  Want({OP_NOT, OP_FINDMSB}, KIND_LOGIC);

  // An addition of a value to itself is a shift too, ProcessBlock looks at those.
  // Shift ops are gated on constant shift amounts via TRAIT_CUSTOM_KIND.
  Are({OP_ADD, OP_SUB, OP_AND, OP_OR, OP_XOR, OP_ORNROR, OP_XORNSHIFT}, KIND_SHIFT_USER);

  Are({OP_CONDJUMP}, KIND_COND_JUMP | KIND_COND_JUMP_APFLG | KIND_AXFLAG_CONSUMER);
  Want({OP_CARRYINVERT}, KIND_COND_JUMP);
  Want({OP_STOREAPFLG}, KIND_COND_JUMP_APFLG);
  Are({OP_NZCVSELECT, OP_NZCVSELECTV, OP_NZCVSELECTINCREMENT, OP_ADCZERO}, KIND_AXFLAG_CONSUMER);
  Want({OP_AXFLAG}, KIND_AXFLAG_CONSUMER);

  // FoldCSSC NZCVSelect needs a preceding flag producer in the same block.
  Want({OP_SUBNZCV, OP_ADDNZCV, OP_TESTNZ, OP_SUBWITHFLAGS}, KIND_NZCV_SELECT);

  Are({OP_ATOMICFETCHADD, OP_ATOMICFETCHSUB, OP_ATOMICFETCHAND, OP_ATOMICFETCHCLR, OP_ATOMICFETCHOR, OP_ATOMICFETCHXOR, OP_ATOMICSWAP},
      KIND_ATOMIC_FETCH);

  Are({OP_BFI, OP_BFXIL, OP_AND}, KIND_PARTIAL_REG);
  Are({OP_MUL, OP_UMUL, OP_SMULL, OP_UMULL}, KIND_INT_MUL);
  Are({OP_FCMP}, KIND_SCALAR_ZERO_INSERT | KIND_SCALAR_INSERT);

  for (auto Op : {OP_LOADNAMEDVECTORCONSTANT, OP_VECTORIMM, OP_VINSELEMENT, OP_VSTOFGPRINSERT, OP_VSTOFVECTORINSERT,
                  OP_VFADDSCALARINSERT, OP_VFSUBSCALARINSERT, OP_VFMULSCALARINSERT, OP_VFDIVSCALARINSERT, OP_VFSQRTSCALARINSERT,
                  OP_VFTOFSCALARINSERT, OP_VFMINSCALARINSERT, OP_VFMAXSCALARINSERT, OP_VFRECPSCALARINSERT, OP_VFRSQRTSCALARINSERT,
                  OP_VFTOISCALARINSERT, OP_VFCMPSCALARINSERT, OP_VFMLASCALARINSERT, OP_VFMLSSCALARINSERT, OP_VFNMLASCALARINSERT,
                  OP_VFNMLSSCALARINSERT, OP_BFE, OP_SBFE, OP_SELECT, OP_LSHL, OP_LSHR, OP_ASHR, OP_ROR}) {
    Ret[Op] |= KIND_CUSTOM;
  }
  return Ret;
}();

[[gnu::noinline]] static BlockKinds ComputeCustomKind(const IRListView& View, const IROp_Header* IROp, bool AFP) {
  const BlockKinds Base = OpKinds[IROp->Op] & ~KIND_CUSTOM;
  switch (IROp->Op) {
  case OP_LOADNAMEDVECTORCONSTANT:
  case OP_VECTORIMM:
    return Base | (IsZeroVectorOp(IROp) ? BlockKinds {KIND_SCALAR_ZERO_INSERT} : 0);
  case OP_VINSELEMENT: {
    const auto* Ins = IROp->C<IROp_VInsElement>();
    if (IROp->Size == OpSize::i128Bit && Ins->DestIdx == 0 && Ins->SrcIdx == 0 &&
        (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
      return Base | KIND_SCALAR_ZERO_INSERT | KIND_SCALAR_INSERT;
    }
    return Base;
  }
  case OP_VFMLASCALARINSERT:
  case OP_VFMLSSCALARINSERT:
  case OP_VFNMLASCALARINSERT:
  case OP_VFNMLSSCALARINSERT:
    if ((IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) &&
        (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
      return Base | KIND_SCALAR_INSERT | (IROp->Size == OpSize::i128Bit ? BlockKinds {KIND_SCALAR_ZERO_INSERT} : 0);
    }
    return Base;
  case OP_VSTOFVECTORINSERT:
    if (IROp->C<IROp_VSToFVectorInsert>()->HasTwoElements) {
      return Base;
    }
    [[fallthrough]];
  case OP_VSTOFGPRINSERT:
  case OP_VFSQRTSCALARINSERT:
  case OP_VFTOFSCALARINSERT:
  case OP_VFRECPSCALARINSERT:
  case OP_VFRSQRTSCALARINSERT:
  case OP_VFTOISCALARINSERT:
    if ((IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) &&
        (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
      return Base | KIND_SCALAR_INSERT | (!AFP && IROp->Size == OpSize::i128Bit ? BlockKinds {KIND_SCALAR_ZERO_INSERT} : 0);
    }
    return Base;
  case OP_VFCMPSCALARINSERT:
    if ((IROp->Size == OpSize::i128Bit || IROp->Size == OpSize::i256Bit) &&
        (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
      const auto CmpOp = IROp->C<IROp_VFCMPScalarInsert>()->Op;
      const bool AFPImprovable = CmpOp == FloatCompareOp::UNO || CmpOp == FloatCompareOp::NEQ || CmpOp == FloatCompareOp::ORD;
      if (!AFP || AFPImprovable || IROp->Size == OpSize::i256Bit) {
        return Base | KIND_SCALAR_INSERT | (!AFP && IROp->Size == OpSize::i128Bit ? BlockKinds {KIND_SCALAR_ZERO_INSERT} : 0);
      }
    }
    return Base;
  case OP_VFADDSCALARINSERT:
  case OP_VFSUBSCALARINSERT:
  case OP_VFMULSCALARINSERT:
  case OP_VFDIVSCALARINSERT:
  case OP_VFMINSCALARINSERT:
  case OP_VFMAXSCALARINSERT:
    if (((!AFP && IROp->Size == OpSize::i128Bit) || IROp->Size == OpSize::i256Bit) &&
        (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
      return Base | KIND_SCALAR_INSERT | (!AFP && IROp->Size == OpSize::i128Bit ? BlockKinds {KIND_SCALAR_ZERO_INSERT} : 0);
    }
    return Base;
  case OP_BFE: {
    BlockKinds Kind = Base;
    const auto* Bfe = IROp->C<IROp_Bfe>();
    if (Bfe->lsb == 0) {
      Kind |= KIND_PARTIAL_REG;
      if (IROp->Size == OpSize::i64Bit && Bfe->Width == 32) {
        const auto SrcOp = View.GetOp<IROp_Header>(Bfe->Src)->Op;
        if (SrcOp != OP_LOADREGISTER && SrcOp != OP_LOADCONTEXT && SrcOp != OP_CONSTANT && SrcOp != OP_INLINECONSTANT) {
          Kind |= KIND_BFE;
        }
      }
    }
    return Kind;
  }
  case OP_SBFE: {
    BlockKinds Kind = 0;
    const auto* Sbfe = IROp->C<IROp_Sbfe>();
    if (Sbfe->lsb == 0) {
      Kind = KIND_PARTIAL_REG;
      if ((Sbfe->Width == 8 || Sbfe->Width == 16 || Sbfe->Width == 32) &&
          View.GetOp<IROp_Header>(Sbfe->Src)->Op == OP_LOADMEM) {
        Kind |= KIND_BFE;
      }
    }
    return Kind;
  }
  case OP_SELECT:
    if ((IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) && IROp->C<IROp_Select>()->CompareSize == IROp->Size) {
      return KIND_SELECT;
    }
    return 0;
  case OP_LSHL:
  case OP_LSHR:
  case OP_ASHR:
  case OP_ROR: {
    if (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) {
      const auto* AmtH = View.GetOp<IROp_Header>(IROp->Args[1]);
      if (AmtH->Op == OP_INLINECONSTANT && AmtH->C<IROp_InlineConstant>()->Constant < IR::OpSizeAsBits(IROp->Size)) {
        switch (IROp->Op) {
        case OP_LSHL: return KIND_SHIFT_LEFT | Wanted(KIND_SHIFT_RIGHT | KIND_SHIFT_USER);
        case OP_LSHR: return KIND_SHIFT_RIGHT | KIND_LOGICAL_SHIFT_RIGHT | Wanted(KIND_AND | KIND_SHIFT_LEFT | KIND_SHIFT_USER);
        case OP_ASHR: return KIND_SHIFT_RIGHT | Wanted(KIND_SHIFT_USER);
        case OP_ROR: return Wanted(KIND_SHIFT_USER);
        default: break;
        }
      }
    }
    return 0;
  }
  default: return OpKinds[IROp->Op] & ~KIND_CUSTOM;
  }
}

FlagInfo DeadFlagCalculationEliminination::ClassifyAPFLG(IROp_Header* IROp, FlagInfo Info) {
  unsigned Read = Info.Read();
  unsigned Write = Info.Write();

  switch (IROp->Op) {
  case OP_RMIFNZCV:
  case OP_CARRYINVERT:
    // RMIF/CFINV keep bits 26/27.
    return Info;

  case OP_ROTATEFLAGS:
    // FlagM rmif keeps bits 26/27; PreserveOtherFlags is cleared only when P/A are dead.
    if (IROp->C<IR::IROp_RotateFlags>()->PreserveOtherFlags) {
      return Info;
    }
    Write |= FLAG_P | FLAG_A;
    break;

  case OP_CMPPAIRZ:
    // Bit 1 preserves APFLG bits 26/27 via the MSR restore path.
    // When bit 1 is clear, cmp+ccmp clobber P/A even when bit 0 restores N/C/V via RMIF.
    if (IROp->C<IR::IROp_CmpPairZ>()->PreserveMask & 0x2U) {
      return Info;
    }
    Write |= FLAG_P | FLAG_A;
    break;

  case OP_LOADNZCV: Read |= FLAG_P | FLAG_A; break;

  case OP_CONDADDNZCV:
  case OP_CONDSUBNZCV:
    // Conditionally computes PF/AF, else keeps them.
    Read |= FLAG_P | FLAG_A;
    Write |= FLAG_P | FLAG_A;
    break;

  case OP_SHIFTFLAGS:
    // Conditionally computes PF/AF via tst/APFLGTestNarrow when N/Z/P is live;
    // otherwise emits only rmif, preserving bits 26/27.
    if (IROp->C<IR::IROp_ShiftFlags>()->LiveFlags & (FLAG_N | FLAG_Z | FLAG_P)) {
      Read |= FLAG_P | FLAG_A;
      Write |= FLAG_NZCV | FLAG_P | FLAG_A;
    }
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

  case OP_CMPPAIRZ: {
    const auto* Op = IROp->C<IR::IROp_CmpPairZ>();
    return FlagInfo::Pack({
      .Write = (Op->PreserveMask & 0x1U) ? FLAG_Z : FLAG_NZCV,
      .CanEliminate = true,
    });
  }

  case OP_SHIFTFLAGS: {
    const auto* Op = IROp->C<IR::IROp_ShiftFlags>();
    const unsigned Live = Op->LiveFlags & (FLAG_NZCV | FLAG_P);
    return FlagInfo::Pack({
      .Read = Live,
      .Write = ((Live & FLAG_NZCV) ? FLAG_NZCV : 0U) | (Live & FLAG_P),
      .CanEliminate = true,
    });
  }

  case OP_ROTATEFLAGS: {
    const auto* Op = IROp->C<IR::IROp_RotateFlags>();
    const unsigned Live = Op->LiveFlags & (FLAG_C | FLAG_V);
    return FlagInfo::Pack({
      .Read = Live,
      .Write = Op->PreserveOtherFlags ? Live : FLAG_NZCV,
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
bool DeadFlagCalculationEliminination::EliminateDeadCode(IREmitter* IREmit, IRListView& CurrentIR, Ref CodeNode, IROp_Header* IROp, uint8_t Traits) {
  // Can't remove anything used or with side effects.
  if (Uses<kDryRun>(CurrentIR, CodeNode) > 0 || (Traits & TRAIT_SIDE_EFFECTS)) {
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

// PF/AF bits (FLAG_P/FLAG_A) of its source that an RMIF/BFE/SBFE/TESTNZ reads.
static unsigned APFLGBitsUsed(IRListView& CurrentIR, IROp_Header* User) {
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
  case OP_TESTNZ: {
    if (User->Size >= OpSize::i32Bit) {
      const auto* RHS = CurrentIR.GetOp<IROp_Header>(User->Args[1]);
      if (RHS->Op == OP_INLINECONSTANT) {
        const uint64_t C = RHS->C<IR::IROp_InlineConstant>()->Constant;
        return ((C & (1ULL << PFBit)) ? FLAG_P : 0u) | ((C & (1ULL << AFBit)) ? FLAG_A : 0u);
      }
    }
    return FLAG_P | FLAG_A;
  }
  default: return FLAG_P | FLAG_A;
  }
}

void DeadFlagCalculationEliminination::NoteLoadNZCVUses(IRListView& CurrentIR, IROp_Header* IROp) {
  // Called for RMIF/BFE/SBFE/TESTNZ only. Any other user of a LoadNZCV leaves
  // its use count above Seen, which keeps the PF/AF read.
  auto Src = IROp->Args[0];
  if (CurrentIR.GetOp<IROp_Header>(Src)->Op != OP_LOADNZCV) {
    return;
  }

  const auto ID = Src.ID().Value;
  Touch(ID, CurrentIR.GetNode(Src));
  ++Scratch.Seen[ID];
  Scratch.NeedPA[ID] |= APFLGBitsUsed(CurrentIR, IROp);
}

CondClass DeadFlagCalculationEliminination::X86ToArmFloatCond(CondClass X86) {
  // Table of x86 condition codes that map to arm64 condition codes, in the
  // sense that fcmp+axflag+branch(x86) is equivalent to fcmp+branch(arm).
  //
  // E would be "equal or unordered", no condition code.
  // G would be "greater than or less than", no condition code.
  //
  // SF and OF are 0 after a compare. So LE would be ZF, the same as E.
  switch (X86) {
  case CondClass::UGE /* AE */: return CondClass::FGE /* GE */;
  case CondClass::UGT /* A  */: return CondClass::FGT /* GT */;
  case CondClass::ULT /* B  */: return CondClass::FLU /* LT */;
  case CondClass::ULE /* BE */: return CondClass::FLEU /* LE */;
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
  case OP_CAS:
  case OP_ATOMICSWAP:
  case OP_ATOMICFETCHADD:
  case OP_ATOMICFETCHSUB:
  case OP_ATOMICFETCHAND:
  case OP_ATOMICFETCHCLR:
  case OP_ATOMICFETCHOR:
  case OP_ATOMICFETCHXOR: return Header->Size == OpSize::i8Bit || (Bits >= 16 && Header->Size == OpSize::i16Bit);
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
  case OP_ANDN:
  case OP_ANDNWITHFLAGS: {
    if (Header->Size < OpSize::i32Bit) {
      return false;
    }
    const auto* Src = CurrentIR.GetOp<IROp_Header>(Header->Args[0]);
    return (Src->Op == OP_INLINECONSTANT && Src->C<IR::IROp_InlineConstant>()->Constant <= Mask) ||
           (Src->Op == OP_CONSTANT && Src->C<IR::IROp_Constant>()->Constant <= Mask);
  }
  case OP_LSHR: {
    if (Header->Size != OpSize::i32Bit && Header->Size != OpSize::i64Bit) {
      return false;
    }
    const uint32_t OpBits = IR::OpSizeAsBits(Header->Size);
    const auto* Amt = CurrentIR.GetOp<IROp_Header>(Header->Args[1]);
    uint64_t Shift = 0;
    if (Amt->Op == OP_INLINECONSTANT) {
      Shift = Amt->C<IR::IROp_InlineConstant>()->Constant;
    } else if (Amt->Op == OP_CONSTANT) {
      Shift = Amt->C<IR::IROp_Constant>()->Constant;
    } else {
      return false;
    }
    Shift &= (OpBits - 1U);
    return Shift >= (OpBits - Bits);
  }
  case OP_NZCVSELECT: {
    if (Header->Size < OpSize::i32Bit) {
      return false;
    }
    auto ConstFits = [&](OrderedNodeWrapper W) -> bool {
      const auto* H = CurrentIR.GetOp<IROp_Header>(W);
      if (H->Op == OP_INLINECONSTANT) {
        return H->C<IR::IROp_InlineConstant>()->Constant <= Mask;
      }
      if (H->Op == OP_CONSTANT) {
        return H->C<IR::IROp_Constant>()->Constant <= Mask;
      }
      return false;
    };
    return ConstFits(Header->Args[0]) && ConstFits(Header->Args[1]);
  }
  case OP_POPCOUNT:
  case OP_COUNTLEADINGZEROES:
  case OP_FINDTRAILINGZEROES:
  case OP_FINDLSB:
  case OP_FINDMSB: return Bits >= 8;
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

// Strict non-faulting ops across which a register store that nothing reads can be eliminated.
static bool IsNonFaultingForDeadStore(IROps Op);

void DeadFlagCalculationEliminination::SinkCarryInvert(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  // When an uninverted flag producer (e.g. ADD, TEST, 8/16-bit logical) feeds a CondJump
  // where FLAG_C is live on ONLY ONE successor edge (commonly the cold exit of a loop or
  // far-branch exit block), FlushRegisterCache emits OP_CARRYINVERT (`cfinv`) right before
  // register flushes and the branch on the hot path. Sink `cfinv` into the non-entry
  // successor block when it has a single predecessor, or when all predecessors of a shared
  // cold exit block have matching sinkable trailing `cfinv` ops (zero new blocks/branches).
  auto FindTrailingCarryInvertIn = [&](Ref ExitNode) -> Ref {
    auto PrevWrap = ExitNode->Header.Previous;
    while (!PrevWrap.IsInvalid()) {
      Ref Node = CurrentIR.GetNode(PrevWrap);
      auto* PrevH = CurrentIR.GetOp<IR::IROp_Header>(Node);
      const auto PrevOp = PrevH->Op;
      if (PrevOp == OP_CARRYINVERT) {
        return Node;
      }
      if (PrevOp == OP_BEGINBLOCK) {
        break;
      }
      if (PrevOp == OP_GUESTOPCODE || PrevOp == OP_INLINECONSTANT || PrevOp == OP_CONSTANT) {
        PrevWrap = Node->Header.Previous;
        continue;
      }
      if (PrevOp == OP_INVALIDATEFLAGS) {
        if ((ClassifySpecial(PrevH).Write() & FLAG_C) == 0) {
          PrevWrap = Node->Header.Previous;
          continue;
        }
        break;
      }
      if (IsNonFaultingForDeadStore(PrevOp) && !IR::ImplicitFlagClobber(PrevOp)) {
        const FlagInfo PrevInfo = APFLG ? Classify<true>(PrevH) : Classify<false>(PrevH);
        if ((PrevInfo.Read() & FLAG_C) == 0 && (PrevInfo.Write() & FLAG_C) == 0) {
          PrevWrap = Node->Header.Previous;
          continue;
        }
      }
      break;
    }
    return nullptr;
  };

  auto TryMultiPredSink = [&](OrderedNodeWrapper TargetWrap, const BlockInfo* TargetInfo, const IR::IROp_CodeBlock* TargetBlock) {
    if (TargetInfo->PredCount <= 1 || TargetInfo->PredCount > 8) {
      return;
    }
    struct PredSink {
      Ref CarryInv;
      IR::IROp_CondJump* Cond;
    };
    std::array<PredSink, 8> PredSinks {};
    size_t NumPreds = 0;
    bool AllSinkable = true;

    for (uint32_t Edge = TargetInfo->PredHead; Edge != ControlFlowGraph::InvalidEdge; Edge = CFG.PredEdges[Edge].Next) {
      if (NumPreds >= PredSinks.size()) {
        AllSinkable = false;
        break;
      }
      const uint32_t PredID = CFG.PredEdges[Edge].Pred;
      if (PredID == TargetBlock->ID) {
        AllSinkable = false;
        break;
      }
      Ref PredBlockNode = CFG.BlockMap[PredID].Node;
      const auto* PredBlock = CurrentIR.GetOp<IR::IROp_CodeBlock>(PredBlockNode);
      auto PredLast = CurrentIR.at(PredBlock->Last);
      --PredLast;
      auto [PredExitNode, PredExitOp] = PredLast();

      IR::IROp_CondJump* PredFlipCond = nullptr;
      if (PredExitOp->Op == IR::OP_JUMP) {
        if (PredExitOp->C<IR::IROp_Jump>()->TargetBlock != TargetWrap) {
          AllSinkable = false;
          break;
        }
      } else if (PredExitOp->Op == IR::OP_CONDJUMP) {
        auto* PC = PredExitOp->CW<IR::IROp_CondJump>();
        const bool MatchesTrue = (PC->TrueBlock == TargetWrap);
        const bool MatchesFalse = (PC->FalseBlock == TargetWrap);
        if (MatchesTrue == MatchesFalse) {
          AllSinkable = false;
          break;
        }
        const OrderedNodeWrapper OtherWrap = MatchesTrue ? PC->FalseBlock : PC->TrueBlock;
        if ((CFG.Get(CurrentIR, OtherWrap)->Flags & FLAG_C) != 0) {
          AllSinkable = false;
          break;
        }
        if (PC->FromNZCV) {
          if (PC->Cond == CondClass::ULE || PC->Cond == CondClass::UGT) {
            AllSinkable = false;
            break;
          }
          if (PC->Cond == CondClass::ULT || PC->Cond == CondClass::UGE) {
            PredFlipCond = PC;
          }
        }
      } else {
        AllSinkable = false;
        break;
      }

      Ref PredCarryInv = FindTrailingCarryInvertIn(PredExitNode);
      if (!PredCarryInv) {
        AllSinkable = false;
        break;
      }
      for (size_t i = 0; i < NumPreds; ++i) {
        if (PredSinks[i].CarryInv == PredCarryInv) {
          AllSinkable = false;
          break;
        }
      }
      if (!AllSinkable) {
        break;
      }
      PredSinks[NumPreds++] = {.CarryInv = PredCarryInv, .Cond = PredFlipCond};
    }

    if (AllSinkable && NumPreds == TargetInfo->PredCount) {
      for (size_t i = 0; i < NumPreds; ++i) {
        if (PredSinks[i].Cond) {
          PredSinks[i].Cond->Cond = (PredSinks[i].Cond->Cond == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
        }
        IREmit->Remove(PredSinks[i].CarryInv);
      }
      auto OldCursor = IREmit->GetWriteCursor();
      IREmit->SetWriteCursor(CurrentIR.GetNode(TargetBlock->Begin));
      IREmit->_CarryInvert();
      IREmit->SetWriteCursor(OldCursor);
      BlockCandidates[TargetBlock->ID] |= FOLD_CARRY_INVERT;
    }
  };

  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    CFG.Get(BlockIROp)->Seen = true;
    if (!(BlockCandidates[BlockIROp->ID] & FOLD_CARRY_INVERT)) {
      continue;
    }

    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op == IR::OP_JUMP) {
      const OrderedNodeWrapper JumpTargetWrap = ExitOp->C<IR::IROp_Jump>()->TargetBlock;
      auto* JumpTargetInfo = CFG.Get(CurrentIR, JumpTargetWrap);
      const auto* JumpTargetBlock = CurrentIR.GetOp<IR::IROp_CodeBlock>(JumpTargetWrap);
      if ((JumpTargetInfo->Flags & FLAG_C) == 0 || JumpTargetBlock->ID == BlockIROp->ID || JumpTargetBlock->EntryPoint ||
          JumpTargetInfo->IsCallReturnBlock || JumpTargetInfo->Seen) {
        continue;
      }
      if (JumpTargetInfo->PredCount == 1) {
        if (Ref CarryInvNode = FindTrailingCarryInvertIn(ExitNode)) {
          IREmit->Remove(CarryInvNode);
          auto OldCursor = IREmit->GetWriteCursor();
          IREmit->SetWriteCursor(CurrentIR.GetNode(JumpTargetBlock->Begin));
          IREmit->_CarryInvert();
          IREmit->SetWriteCursor(OldCursor);
          BlockCandidates[JumpTargetBlock->ID] |= FOLD_CARRY_INVERT;
        }
      } else {
        TryMultiPredSink(JumpTargetWrap, JumpTargetInfo, JumpTargetBlock);
      }
      continue;
    }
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
    if (TrueLiveC && FalseLiveC) {
      continue;
    }

    if (!TrueLiveC && !FalseLiveC) {
      // Carry is dead on both outgoing edges: eliminate OP_CARRYINVERT directly by flipping ULT <-> UGE.
      if (!FlipCarryCond) {
        continue;
      }
      Ref CarryInvNode = FindTrailingCarryInvertIn(ExitNode);
      if (!CarryInvNode) {
        continue;
      }
      CondOp->Cond = (CondOp->Cond == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
      IREmit->Remove(CarryInvNode);
      continue;
    }

    const OrderedNodeWrapper LiveTargetWrap = TrueLiveC ? CondOp->TrueBlock : CondOp->FalseBlock;
    auto* LiveTargetInfo = CFG.Get(CurrentIR, LiveTargetWrap);
    const auto* LiveTargetBlock = CurrentIR.GetOp<IR::IROp_CodeBlock>(LiveTargetWrap);
    // The JIT looks for pending signals before the first operation of a block that a later one jumps back to. The signal handler sees the
    // carry there, and the block can be entered again with what the handler left.
    if (LiveTargetBlock->ID == BlockIROp->ID || LiveTargetBlock->EntryPoint || LiveTargetInfo->IsCallReturnBlock || LiveTargetInfo->Seen) {
      continue;
    }

    if (LiveTargetInfo->PredCount == 1) {
      Ref CarryInvNode = FindTrailingCarryInvertIn(ExitNode);
      if (!CarryInvNode) {
        continue;
      }

      if (FlipCarryCond) {
        CondOp->Cond = (CondOp->Cond == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
      }
      IREmit->Remove(CarryInvNode);
      auto OldCursor = IREmit->GetWriteCursor();
      IREmit->SetWriteCursor(CurrentIR.GetNode(LiveTargetBlock->Begin));
      IREmit->_CarryInvert();
      IREmit->SetWriteCursor(OldCursor);
      // It can go on from there.
      BlockCandidates[LiveTargetBlock->ID] |= FOLD_CARRY_INVERT;
      continue;
    }

    // Multi-predecessor shared cold exit: if EVERY predecessor of LiveTargetWrap has a
    // trailing CarryInvert that only needs to feed LiveTargetWrap, sink all of them into
    // LiveTargetWrap in one shot with zero new blocks or extra branches.
    TryMultiPredSink(LiveTargetWrap, LiveTargetInfo, LiveTargetBlock);
  }
}

// Strict non-faulting ops across which a register store that nothing reads can be eliminated.
static bool IsNonFaultingForDeadStore(IROps Op) {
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
  case OP_STORECONTEXT:
  case OP_STORECONTEXTPAIR:
  case OP_STOREPF:
  case OP_STOREAF:
  case OP_STORENZCV:
  case OP_STOREAPFLG:
  case OP_APFLGFROMCOMPARE:
  case OP_INVALIDATEFLAGS:
  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS:
  case OP_ANDWITHFLAGS:
  case OP_ANDNWITHFLAGS:
  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_SUBEXTNZCV:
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
}

void DeadFlagCalculationEliminination::SinkStoreAPFLG(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph& CFG) {
  // When an op with constant PF/AF (such as PCMP*STR*) feeds a CondJump whose
  // PF/AF are live on only ONE outgoing edge (e.g. cold exit to ret, while the
  // hot loop backedge overwrites all flags), sink StoreAPFLG out of the hot block
  // so the loop avoids `mrs nzcv; cmn/cmp; rmif` on every iteration.
  const uint32_t OrigBlockCount = static_cast<uint32_t>(CFG.BlockMap.size());
  Ref LastBlockNode = nullptr;
  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    LastBlockNode = Block;
  }
  if (!LastBlockNode) {
    return;
  }

  auto IsConstArg = [&](OrderedNodeWrapper Wrap, bool& IsInline, uint64_t& Val) -> bool {
    const auto* H = CurrentIR.GetOp<IR::IROp_Header>(Wrap);
    if (H->Op == OP_INLINECONSTANT) {
      IsInline = true;
      Val = H->C<IR::IROp_InlineConstant>()->Constant;
      return true;
    }
    if (H->Op == OP_CONSTANT) {
      IsInline = false;
      Val = H->C<IR::IROp_Constant>()->Constant;
      return true;
    }
    return false;
  };

  for (auto [Block, _] : CurrentIR.GetBlocks()) {
    auto BlockIROp = CurrentIR.GetOp<IR::IROp_CodeBlock>(Block);
    if (BlockIROp->ID >= OrigBlockCount) {
      continue;
    }
    CFG.Get(BlockIROp)->SeenAPFLG = true;
    if (!(BlockCandidates[BlockIROp->ID] & FOLD_STORE_APFLG)) {
      continue;
    }

    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    auto [ExitNode, ExitOp] = CodeLast();
    if (ExitOp->Op != IR::OP_CONDJUMP) {
      continue;
    }

    auto* CondOp = ExitOp->CW<IR::IROp_CondJump>();
    if (CondOp->TrueFloatFlags || CondOp->FalseFloatFlags) {
      continue;
    }

    auto PrevWrap = ExitNode->Header.Previous;
    Ref StoreNode = nullptr;
    while (!PrevWrap.IsInvalid()) {
      Ref Node = CurrentIR.GetNode(PrevWrap);
      const auto PrevOp = CurrentIR.GetOp<IR::IROp_Header>(Node)->Op;
      if (PrevOp == OP_STOREAPFLG) {
        StoreNode = Node;
        break;
      }
      if (PrevOp == OP_BEGINBLOCK) {
        break;
      }
      if (PrevOp == OP_GUESTOPCODE || PrevOp == OP_INLINECONSTANT || PrevOp == OP_CONSTANT || PrevOp == OP_INVALIDATEFLAGS ||
          (IsNonFaultingForDeadStore(PrevOp) && !IR::ImplicitFlagClobber(PrevOp) && FlagInfos[PrevOp].Trivial())) {
        PrevWrap = Node->Header.Previous;
        continue;
      }
      break;
    }

    if (!StoreNode) {
      continue;
    }

    const auto* StoreOp = CurrentIR.GetOp<IR::IROp_StoreAPFLG>(StoreNode);
    if ((StoreOp->Mask & ~3U) != 0 || StoreOp->Mask == 0) {
      continue;
    }

    const uint8_t WritePA = ((StoreOp->Mask & 1) ? FLAG_P : 0U) | ((StoreOp->Mask & 2) ? FLAG_A : 0U);
    const bool TrueLivePA = (CFG.Get(CurrentIR, CondOp->TrueBlock)->Flags & WritePA) != 0;
    const bool FalseLivePA = (CFG.Get(CurrentIR, CondOp->FalseBlock)->Flags & WritePA) != 0;
    if (TrueLivePA == FalseLivePA) {
      continue;
    }

    bool PFInline = false;
    uint64_t PFVal = 0;
    if ((StoreOp->Mask & 1) && !IsConstArg(StoreOp->PF, PFInline, PFVal)) {
      continue;
    }
    bool AFInline = false;
    uint64_t AFVal = 0;
    if ((StoreOp->Mask & 2) && !IsConstArg(StoreOp->AF, AFInline, AFVal)) {
      continue;
    }

    const bool LiveIsTrue = TrueLivePA;
    const OrderedNodeWrapper LiveTargetWrap = LiveIsTrue ? CondOp->TrueBlock : CondOp->FalseBlock;
    auto* LiveTargetInfo = CFG.Get(CurrentIR, LiveTargetWrap);
    const auto* LiveTargetBlock = CurrentIR.GetOp<IR::IROp_CodeBlock>(LiveTargetWrap);
    if (LiveTargetBlock->ID == BlockIROp->ID || LiveTargetBlock->EntryPoint || LiveTargetInfo->IsCallReturnBlock || LiveTargetInfo->SeenAPFLG) {
      continue;
    }

    const bool DirectSink = (LiveTargetInfo->PredCount == 1);
    const bool SplitColdTaken = !DirectSink && LiveIsTrue;
    const bool SplitColdLoopExit = !DirectSink && !LiveIsTrue && CFG.Get(CurrentIR, CondOp->TrueBlock)->SeenAPFLG;
    if (!DirectSink && !SplitColdTaken && !SplitColdLoopExit) {
      continue;
    }

    const uint8_t Mask = StoreOp->Mask;
    Ref OldPFNode = (Mask & 1) ? CurrentIR.GetNode(StoreOp->PF) : nullptr;
    Ref OldAFNode = (Mask & 2) ? CurrentIR.GetNode(StoreOp->AF) : nullptr;

    auto EmitSunkStore = [&]() {
      Ref NewPF = (Mask & 1) ? (PFInline ? IREmit->_InlineConstant(PFVal) : IREmit->_Constant(PFVal)) : IREmit->Invalid();
      Ref NewAF = (Mask & 2) ? (AFInline ? IREmit->_InlineConstant(AFVal) : IREmit->_Constant(AFVal)) : IREmit->Invalid();
      IREmit->_StoreAPFLG(NewPF, NewAF, Mask);
    };

    auto OldCursor = IREmit->GetWriteCursor();
    if (DirectSink) {
      IREmit->SetWriteCursor(CurrentIR.GetNode(LiveTargetBlock->Begin));
      EmitSunkStore();
      BlockCandidates[LiveTargetBlock->ID] |= FOLD_STORE_APFLG;
    } else {
      auto NewBlock = IREmit->CreateNewCodeBlockAfter(LastBlockNode);
      NewBlock.first->GuestEntryOffset = LiveTargetBlock->GuestEntryOffset;
      NewBlock.first->NumPinnedFPRs = LiveTargetBlock->NumPinnedFPRs;
      NewBlock.first->PinnedFPRSlots = LiveTargetBlock->PinnedFPRSlots;
      LastBlockNode = NewBlock.Node;

      IREmit->SetWriteCursor(IREmit->UnwrapNode(NewBlock.first->Begin));
      EmitSunkStore();
      IREmit->_Jump(CurrentIR.GetNode(LiveTargetWrap));

      if (LiveIsTrue) {
        IREmit->SetTrueJumpTarget(CondOp, NewBlock.Node);
      } else {
        IREmit->SetFalseJumpTarget(CondOp, NewBlock.Node);
      }
    }
    IREmit->SetWriteCursor(OldCursor);

    IREmit->Remove(StoreNode);
    if (OldPFNode && OldPFNode->GetUses() == 0) {
      IREmit->Remove(OldPFNode);
    }
    if (OldAFNode && OldAFNode != OldPFNode && OldAFNode->GetUses() == 0) {
      IREmit->Remove(OldAFNode);
    }
  }
}

// Compilers schedule register copies and arithmetic between a floating-point compare and its branch. AXFLAG can go if they leave
// the flags alone. They must not fault either, because the guest would see the flags as they are without AXFLAG.
//
// Finds AXFLAG from Wrap on backwards. With StoreAPFLG, PF and AF may be stored once in between, and that is returned as well.
static Ref FindAXFlag(const IRListView& CurrentIR, OrderedNodeWrapper Wrap, Ref* StoreAPFLG = nullptr) {
  constexpr uint32_t MaxAXFlagDistance = 16;
  for (uint32_t i = 0; i < MaxAXFlagDistance; ++i) {
    Ref Node = CurrentIR.GetNode(Wrap);
    const auto Op = CurrentIR.GetOp<IR::IROp_Header>(Node)->Op;
    if (Op == OP_AXFLAG) {
      return Node;
    }
    if (Op == OP_STOREAPFLG && StoreAPFLG && !*StoreAPFLG) {
      *StoreAPFLG = Node;
    } else if (Op != OP_GUESTOPCODE) {
      const bool WritesOnlyPFAF = Op == OP_STOREPF || Op == OP_STOREAF || Op == OP_INVALIDATEFLAGS;
      if (Op == OP_BEGINBLOCK || !IsNonFaultingForDeadStore(Op) || IR::ImplicitFlagClobber(Op) || (!FlagInfos[Op].Trivial() && !WritesOnlyPFAF)) {
        break;
      }
    }
    Wrap = Node->Header.Previous;
  }
  return nullptr;
}

// A branch on a COMISS whose flags are still needed behind it, usually because the unit ends there. With APFLG that takes AXFLAG and four
// more instructions, and the branch would wait for all of them. If it is mispredicted, as in sorting, that is a large part of its time.
//
// So branch on the raw flags of the FCMP. Each way that needs the x86 flags sets them after the branch, where some of them are known.
void DeadFlagCalculationEliminination::SetFloatFlagsAfterBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode,
                                                                uint32_t TrueFlags, uint32_t FalseFlags) {
  CondClass ArmCond {};
  switch (Op->Cond) {
  case CondClass::UGT: ArmCond = CondClass::FGT; break;
  case CondClass::UGE: ArmCond = CondClass::FGE; break;
  case CondClass::ULT: ArmCond = CondClass::FLU; break;
  case CondClass::ULE: ArmCond = CondClass::FLEU; break;
  default: return;
  }

  Ref Store {};
  Ref AXFlag = FindAXFlag(CurrentIR, CodeNode->Header.Previous, &Store);
  // Without FEAT_FlagM2, AXFLAG takes a register and is several instructions.
  if (!AXFlag || !CurrentIR.GetOp<IR::IROp_AXFlag>(AXFlag)->V_inv.IsInvalid()) {
    return;
  }

  Ref Ordered {};
  if (!Store) {
    // Only AXFLAG is saved. That isn't worth another jump on the taken way.
    if (TrueFlags) {
      return;
    }
  } else {
    // PF has to be the unordered flag of this compare, and AF zero.
    const auto* StoreOp = CurrentIR.GetOp<IR::IROp_StoreAPFLG>(Store);
    if (StoreOp->Mask != 7) {
      return;
    }
    const auto* Select = CurrentIR.GetOp<IR::IROp_Header>(StoreOp->PF);
    auto IsInlineConstant = [&](OrderedNodeWrapper Wrap, uint64_t Value) {
      const auto* Header = CurrentIR.GetOp<IR::IROp_Header>(Wrap);
      return Header->Op == OP_INLINECONSTANT && Header->C<IR::IROp_InlineConstant>()->Constant == Value;
    };
    if (Select->Op != OP_NZCVSELECT || Select->C<IR::IROp_NZCVSelect>()->Cond != CondClass::FNU || !IsInlineConstant(Select->Args[0], 1) ||
        !IsInlineConstant(Select->Args[1], 0) || !IsInlineConstant(StoreOp->AF, 0)) {
      return;
    }
    for (auto Wrap = AXFlag->Header.Previous; Wrap != StoreOp->PF; Wrap = CurrentIR.GetNode(Wrap)->Header.Previous) {
      const auto PrevOp = CurrentIR.GetOp<IR::IROp_Header>(Wrap)->Op;
      if (PrevOp != OP_NZCVSELECT && PrevOp != OP_INLINECONSTANT && PrevOp != OP_CONSTANT) {
        return;
      }
    }
    Ordered = CurrentIR.GetNode(StoreOp->PF);
  }

  auto Needed = [&](uint32_t Flags) -> uint8_t {
    if (Ordered && (Flags & (FLAG_P | FLAG_A))) {
      return 2;
    }
    return Flags ? 1 : 0;
  };
  Op->Cond = ArmCond;
  Op->TrueFloatFlags = Needed(TrueFlags);
  Op->FalseFloatFlags = Needed(FalseFlags);

  IREmit->Remove(AXFlag);
  if (Ordered) {
    IREmit->Remove(Store);
    // SETNP or CMOVNP may use it as well.
    if (Ordered->GetUses() == 0) {
      IREmit->Remove(Ordered);
    }
  }
}

static std::optional<CondClass> InvertNZCVCondClass(CondClass Cond) {
  switch (Cond) {
  case CondClass::EQ: return CondClass::NEQ;
  case CondClass::NEQ: return CondClass::EQ;
  case CondClass::UGE: return CondClass::ULT;
  case CondClass::ULT: return CondClass::UGE;
  case CondClass::MI: return CondClass::PL;
  case CondClass::PL: return CondClass::MI;
  case CondClass::VS: return CondClass::VC;
  case CondClass::VC: return CondClass::VS;
  case CondClass::UGT: return CondClass::ULE;
  case CondClass::ULE: return CondClass::UGT;
  case CondClass::SGE: return CondClass::SLT;
  case CondClass::SLT: return CondClass::SGE;
  case CondClass::SGT: return CondClass::SLE;
  case CondClass::SLE: return CondClass::SGT;
  case CondClass::FLU: return CondClass::FGE;
  case CondClass::FGE: return CondClass::FLU;
  case CondClass::FLEU: return CondClass::FGT;
  case CondClass::FGT: return CondClass::FLEU;
  case CondClass::FU: return CondClass::FNU;
  case CondClass::FNU: return CondClass::FU;
  default: return std::nullopt;
  }
}

// MUL/IMUL finish with CCMP zero, zero, #nzcV, <fits>. The true arm
// produces nZCv, so the last carry/overflow consumer can use <fits>
// directly. This includes the VC predicate used by doubling and negation.
static std::optional<CondClass> MultiplyCondition(const IROp_Header* H, CondClass Cond) {
  if (H->Op != OP_CONDSUBNZCV) {
    return std::nullopt;
  }
  const auto* Cmp = H->C<IROp_CondSubNZCV>();
  if (Cmp->Src1 != Cmp->Src2 || Cmp->FalseNZCV != 1 || (Cmp->Cond != CondClass::EQ && Cmp->Cond != CondClass::VC)) {
    return std::nullopt;
  }
  switch (Cond) {
  case CondClass::UGE:
  case CondClass::VC:
  case CondClass::FNU: return Cmp->Cond;
  case CondClass::ULT:
  case CondClass::VS:
  case CondClass::FU: return InvertNZCVCondClass(Cmp->Cond);
  default: return std::nullopt;
  }
}

static std::optional<uint64_t> FixedTestImmediate(const IRListView& IR, OrderedNodeWrapper Arg) {
  const auto* H = IR.GetOp<IROp_Header>(Arg);
  if (H->Op == OP_INLINECONSTANT) {
    return H->C<IROp_InlineConstant>()->Constant;
  }
  if (H->Op == OP_CONSTANT && H->C<IROp_Constant>()->Pad == ConstPad::NoPad) {
    return H->C<IROp_Constant>()->Constant;
  }
  return std::nullopt;
}

struct SignTest {
  uint32_t Bit;
  bool IfSet;
};

// Comparisons at the signed/unsigned boundary test a single bit. CMN x,
// #1 and CMP x, #-1 have identical signed flags.
static std::optional<SignTest> CompareSignBit(const IRListView& IR, const IROp_Header* H, CondClass Cond) {
  if ((H->Op != OP_SUBNZCV && H->Op != OP_ADDNZCV) || H->Size < OpSize::i8Bit || H->Size > OpSize::i64Bit) {
    return std::nullopt;
  }
  if (Cond == CondClass::EQ || Cond == CondClass::NEQ) {
    return std::nullopt;
  }
  const auto Immediate = FixedTestImmediate(IR, H->Args[1]);
  if (!Immediate) {
    return std::nullopt;
  }
  const uint32_t Bits = OpSizeAsBits(H->Size);
  const uint64_t Mask = ~0ULL >> (64 - Bits);
  const uint64_t Imm = *Immediate & Mask;
  if (Imm == (H->Op == OP_SUBNZCV ? Mask : 1) && (Cond == CondClass::SLE || Cond == CondClass::SGT)) {
    return SignTest {Bits - 1, Cond == CondClass::SLE};
  }
  if (H->Op != OP_SUBNZCV) {
    return std::nullopt;
  }

  // PromoteNarrowSubNZCV may have widened an unsigned compare to a
  // zero-extract and a 32-bit CMP. Its threshold still uses the narrow width.
  uint32_t Width = Bits;
  const auto* LHS = IR.GetOp<IROp_Header>(H->Args[0]);
  if (LHS->Op == OP_BFE) {
    Width = std::min<uint32_t>(Bits, LHS->C<IROp_Bfe>()->Width);
  }
  if (Width) {
    const uint64_t Sign = 1ULL << (Width - 1);
    if (Imm == Sign && (Cond == CondClass::UGE || Cond == CondClass::ULT)) {
      return SignTest {Width - 1, Cond == CondClass::UGE};
    }
    if (Imm == Sign - 1 && (Cond == CondClass::UGT || Cond == CondClass::ULE)) {
      return SignTest {Width - 1, Cond == CondClass::UGT};
    }
  }
  return std::nullopt;
}

void DeadFlagCalculationEliminination::FoldBranch(IREmitter* IREmit, IRListView& CurrentIR, IROp_CondJump* Op, Ref CodeNode) {
  // Skip past metadata and register/flag spills at the end -- they don't touch
  // NZCV or mutate SSA operands. Note: Jcc sets SideEffects=true so Core.cpp
  // emits OP_GUESTOPCODE before CondJump, and TESTOp emits OP_INVALIDATEFLAGS.
  auto SkipNonFlagOps = [&](OrderedNodeWrapper W) -> OrderedNodeWrapper {
    while (!W.IsInvalid()) {
      const auto WOp = CurrentIR.GetOp<IR::IROp_Header>(W)->Op;
      if (WOp == OP_STOREREGISTER || WOp == OP_STORECONTEXT || WOp == OP_STORECONTEXTPAIR || WOp == OP_STOREPF || WOp == OP_STOREAF ||
          WOp == OP_GUESTOPCODE || WOp == OP_INVALIDATEFLAGS || WOp == OP_INLINECONSTANT || WOp == OP_CONSTANT) {
        W = CurrentIR.GetNode(W)->Header.Previous;
        continue;
      }
      break;
    }
    return W;
  };
  auto PrevWrap = SkipNonFlagOps(CodeNode->Header.Previous);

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

  auto TryMatchZeroCompareBitExtract = [&](Ref FirstNode, uint32_t CompareWidth, Ref& OutVal, Ref& OutConst, uint32_t& OutBit,
                                           uint32_t ExpectedUses = 1) -> bool {
    if (FirstNode->GetUses() != ExpectedUses) {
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

  // Peel single-use bit-positioning ops (BFE, LSHR, LSHL, XOR, and single-lane movmskps) feeding a bit-test branch.
  std::array<Ref, 16> DeadNodes {};
  uint32_t DeadNodeCount = 0;
  std::array<Ref, 16> PossibleDeadConsts {};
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

  auto ResolveLocalGPRDef = [&](Ref Node) -> Ref {
    const auto* H = CurrentIR.GetOp<IR::IROp_Header>(Node);
    if (H->Op != OP_LOADREGISTER) {
      return Node;
    }
    const auto* LoadOp = H->C<IR::IROp_LoadRegister>();
    if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
      return nullptr;
    }
    const uint8_t Reg = LoadOp->Reg;
    auto Walk = Node->Header.Previous;
    for (uint32_t Steps = 0; Steps < 24 && !Walk.IsInvalid(); ++Steps) {
      Ref WNode = CurrentIR.GetNode(Walk);
      const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
      const IROps WOp = WH->Op;
      if (WOp == OP_BEGINBLOCK) {
        return nullptr;
      }
      if (WOp == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(WNode);
        if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
          return WH->Size >= OpSize::i32Bit ? CurrentIR.GetNode(WH->Args[0]) : nullptr;
        }
      } else if (!IsNonFaultingForDeadStore(WOp) && WOp != OP_GUESTOPCODE && WOp != OP_LOADMEM && WOp != OP_LOADMEMTSO &&
                 WOp != OP_STOREMEM && WOp != OP_STOREMEMTSO) {
        return nullptr;
      }
      Walk = WNode->Header.Previous;
    }
    return nullptr;
  };

  auto KnownZeroAbove = [&](auto& Self, Ref Node, uint32_t Bits, uint32_t Depth) -> bool {
    if (!Node || Depth > 3) {
      return false;
    }
    const auto* H = CurrentIR.GetOp<IR::IROp_Header>(Node);
    const uint64_t Mask = Bits >= 64 ? ~0ULL : ((1ULL << Bits) - 1);
    switch (H->Op) {
    case OP_LOADREGISTER: return Self(Self, ResolveLocalGPRDef(Node), Bits, Depth + 1);
    case OP_CONSTANT: return H->C<IR::IROp_Constant>()->Constant <= Mask;
    case OP_INLINECONSTANT: return H->C<IR::IROp_InlineConstant>()->Constant <= Mask;
    case OP_BFE: return H->C<IR::IROp_Bfe>()->Width <= Bits;
    case OP_LOADMEM: {
      const auto* OpM = H->C<IR::IROp_LoadMem>();
      return OpM->Class == RegClass::GPR && IR::OpSizeAsBits(H->Size) <= Bits;
    }
    case OP_LOADMEMTSO: {
      const auto* OpM = H->C<IR::IROp_LoadMemTSO>();
      return OpM->Class == RegClass::GPR && IR::OpSizeAsBits(H->Size) <= Bits;
    }
    case OP_AND:
    case OP_ANDWITHFLAGS: {
      if (H->Size < OpSize::i32Bit) {
        return false;
      }
      uint64_t C {};
      if ((TryGetConst(H->Args[0], C) && C <= Mask) || (TryGetConst(H->Args[1], C) && C <= Mask)) {
        return true;
      }
      return (IsGPRNode(H->Args[0]) && Self(Self, CurrentIR.GetNode(H->Args[0]), Bits, Depth + 1)) ||
             (IsGPRNode(H->Args[1]) && Self(Self, CurrentIR.GetNode(H->Args[1]), Bits, Depth + 1));
    }
    case OP_ANDN:
    case OP_ANDNWITHFLAGS: {
      if (H->Size < OpSize::i32Bit) {
        return false;
      }
      uint64_t C {};
      if (TryGetConst(H->Args[0], C) && C <= Mask) {
        return true;
      }
      return IsGPRNode(H->Args[0]) && Self(Self, CurrentIR.GetNode(H->Args[0]), Bits, Depth + 1);
    }
    case OP_LSHR: {
      if (H->Size != OpSize::i32Bit && H->Size != OpSize::i64Bit) {
        return false;
      }
      uint64_t S {};
      return TryGetConst(H->Args[1], S) && S < IR::OpSizeAsBits(H->Size) && (IR::OpSizeAsBits(H->Size) - S) <= Bits;
    }
    case OP_NZCVSELECT:
      return H->Size >= OpSize::i32Bit && Self(Self, CurrentIR.GetNode(H->Args[0]), Bits, Depth + 1) &&
             Self(Self, CurrentIR.GetNode(H->Args[1]), Bits, Depth + 1);
    default: return false;
    }
  };

  auto WouldEvictLoadReg = [&](Ref SrcNode, Ref StopNode) -> bool {
    const auto* H = CurrentIR.GetOp<IR::IROp_Header>(SrcNode);
    if (H->Op != OP_LOADREGISTER) {
      return false;
    }
    const auto* LoadOp = H->C<IR::IROp_LoadRegister>();
    if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
      return false;
    }
    const uint8_t Reg = LoadOp->Reg;
    auto Walk = StopNode->Header.Previous;
    for (uint32_t Steps = 0; Steps < 64 && !Walk.IsInvalid(); ++Steps) {
      Ref WNode = CurrentIR.GetNode(Walk);
      if (WNode == SrcNode) {
        return false;
      }
      const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
      if (WH->Op == OP_BEGINBLOCK) {
        return true;
      }
      if (WH->Op == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(WNode);
        if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
          return true;
        }
      }
      Walk = WNode->Header.Previous;
    }
    return true;
  };

  auto PeelBitTestSource = [&](Ref& ValNode, uint32_t& Bit, bool* BranchIfSet = nullptr) {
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
      } else if (ValOp->Op == OP_ORLSHR && ValOp->Size == OpSize::i64Bit && Bit >= 15 && Bit <= 18 &&
                 DeadNodeCount + 3 <= DeadNodes.size()) {
        // Peel single-lane test of VMovmskps pack chain:
        // Orlshr(30, A, A) where A = Orlshr(15, B, B) and B = And(Ext, 0x8000800080008000).
        const auto* Or30 = ValOp->C<IR::IROp_Orlshr>();
        if (Or30->BitShift == 30 && Or30->Src1 == Or30->Src2 && IsGPRNode(Or30->Src1)) {
          Ref Or15Node = CurrentIR.GetNode(Or30->Src1);
          const auto* Or15Hdr = CurrentIR.GetOp<IR::IROp_Header>(Or15Node);
          if (Or15Node->GetUses() == 2 && Or15Hdr->Op == OP_ORLSHR && Or15Hdr->Size == OpSize::i64Bit) {
            const auto* Or15 = Or15Hdr->C<IR::IROp_Orlshr>();
            if (Or15->BitShift == 15 && Or15->Src1 == Or15->Src2 && IsGPRNode(Or15->Src1)) {
              Ref AndNode = CurrentIR.GetNode(Or15->Src1);
              const auto* AndHdr = CurrentIR.GetOp<IR::IROp_Header>(AndNode);
              uint64_t MaskVal {};
              if (AndNode->GetUses() == 2 && AndHdr->Op == OP_AND && AndHdr->Size == OpSize::i64Bit &&
                  IsGPRNode(AndHdr->Args[0]) && TryGetConst(AndHdr->Args[1], MaskVal) && MaskVal == 0x8000800080008000ULL) {
                PushDeadNode(ValNode);
                PushDeadNode(Or15Node);
                PushDeadNode(AndNode);
                PushDeadConst(CurrentIR.GetNode(AndHdr->Args[1]));
                ValNode = CurrentIR.GetNode(AndHdr->Args[0]);
                Bit = 15U + 16U * (Bit - 15U);
                continue;
              }
            }
          }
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
      } else if (ValOp->Op == OP_XOR) {
        uint64_t MaskVal {};
        if (Bit < ValWidth && IsGPRNode(ValOp->Args[0]) && TryGetConst(ValOp->Args[1], MaskVal) &&
            (BranchIfSet != nullptr || (MaskVal & (1ULL << Bit)) == 0)) {
          Ref Inner = CurrentIR.GetNode(ValOp->Args[0]);
          if (!WouldEvictLoadReg(Inner, CodeNode)) {
            PushDeadNode(ValNode);
            PushDeadConst(CurrentIR.GetNode(ValOp->Args[1]));
            ValNode = Inner;
            if ((MaskVal & (1ULL << Bit)) != 0) {
              *BranchIfSet = !*BranchIfSet;
            }
            continue;
          }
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
          bool BranchIfSet = Op->Cond == CondClass::NEQ;
          PeelBitTestSource(ValNode, Bit, &BranchIfSet);
          FoldToBitTest(ValNode, Bit, BranchIfSet);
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
        bool BranchIfSet = Op->Cond == CondClass::TSTNZ;
        PeelBitTestSource(ValNode, Bit, &BranchIfSet);
        if (DeadNodeCount > 0) {
          FoldToBitTest(ValNode, Bit, BranchIfSet);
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

  if (const auto AXFlag = FindAXFlag(CurrentIR, PrevWrap)) {
    PrevWrap = CurrentIR.WrapNode(AXFlag);
  }

  // Peel a trailing carry-invert (FlagM OP_CARRYINVERT or non-FlagM StoreNZCV(Xor(LoadNZCV, 1<<29)))
  // feeding a carry branch (ULT/UGE, flipping the condition) or a non-C branch (leaving the condition
  // unchanged) so bit-test/compare/setcc folds see the underlying flag producer directly.
  CondClass JumpCond = Op->Cond;
  bool PeeledCarryInvert = false;
  const bool IsPureCarryCond = (JumpCond == CondClass::ULT || JumpCond == CondClass::UGE);
  const bool DoesNotReadCarry = (FlagsForCondClassType(JumpCond) & FLAG_C) == 0;
  if (IsPureCarryCond || DoesNotReadCarry) {
    const auto* P0 = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap);
    if (P0->Op == OP_CARRYINVERT) {
      PushDeadNode(CurrentIR.GetNode(PrevWrap));
      if (IsPureCarryCond) {
        JumpCond = (JumpCond == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
      }
      PeeledCarryInvert = true;
      PrevWrap = SkipNonFlagOps(CurrentIR.GetNode(PrevWrap)->Header.Previous);
    } else if (P0->Op == OP_STORENZCV && IsGPRNode(P0->Args[0])) {
      Ref StoreVal = CurrentIR.GetNode(P0->Args[0]);
      if (StoreVal->GetUses() == 1) {
        const auto* XorH = CurrentIR.GetOp<IR::IROp_Header>(StoreVal);
        uint64_t XorMask {};
        const bool MaskMatches = XorH->Op == OP_XOR && IsGPRNode(XorH->Args[0]) && TryGetConst(XorH->Args[1], XorMask) &&
                                 (IsPureCarryCond ? ((XorMask & (1ULL << 29)) != 0) : (XorMask == (1ULL << 29)));
        if (MaskMatches) {
          Ref LoadVal = CurrentIR.GetNode(XorH->Args[0]);
          const auto LoadOp = CurrentIR.GetOp<IR::IROp_Header>(LoadVal)->Op;
          if ((LoadOp == OP_LOADNZCV || LoadOp == OP_LOADNZCVONLY) && LoadVal->GetUses() == 1) {
            bool Clean = true;
            auto W = CurrentIR.GetNode(PrevWrap)->Header.Previous;
            while (!W.IsInvalid()) {
              Ref WNode = CurrentIR.GetNode(W);
              if (WNode == LoadVal) {
                break;
              }
              if (WNode != StoreVal && WNode != CurrentIR.GetNode(XorH->Args[1])) {
                const auto WOp = CurrentIR.GetOp<IR::IROp_Header>(WNode)->Op;
                if (WOp != OP_STOREREGISTER && WOp != OP_STORECONTEXT && WOp != OP_STORECONTEXTPAIR && WOp != OP_STOREPF && WOp != OP_STOREAF &&
                    WOp != OP_GUESTOPCODE && WOp != OP_INVALIDATEFLAGS && WOp != OP_INLINECONSTANT && WOp != OP_CONSTANT) {
                  Clean = false;
                  break;
                }
              }
              W = WNode->Header.Previous;
            }
            if (Clean && !W.IsInvalid()) {
              PushDeadNode(CurrentIR.GetNode(PrevWrap));
              PushDeadNode(StoreVal);
              PushDeadConst(CurrentIR.GetNode(XorH->Args[1]));
              PushDeadNode(LoadVal);
              if (IsPureCarryCond) {
                JumpCond = (JumpCond == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
              }
              PeeledCarryInvert = true;
              PrevWrap = SkipNonFlagOps(LoadVal->Header.Previous);
            }
          }
        }
      }
    }
  }

  auto ReturnWithoutFold = [&]() {
    if (PeeledCarryInvert) {
      Op->Cond = JumpCond;
      for (uint32_t i = 0; i < DeadNodeCount; ++i) {
        IREmit->Remove(DeadNodes[i]);
      }
      for (uint32_t i = 0; i < DeadConstCount; ++i) {
        RemoveIfDeadConst(PossibleDeadConsts[i]);
      }
    }
  };

  // Fuse Setcc -> [Bfi/Bfe/And/Xor/LoadRegister] -> (TestNZ|TestZ|SubNZCV) -> CondJump
  // directly into CondJump(FromNZCV=true, SelCond or Invert(SelCond)), bypassing the
  // materialized boolean and its test/compare on the branch critical path.
  auto TryFoldSetccBranch = [&]() -> bool {
    const auto* PrevH = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap);
    const bool IsTest = (PrevH->Op == OP_TESTNZ || PrevH->Op == OP_TESTZ);
    const bool IsSub = (PrevH->Op == OP_SUBNZCV);
    if (!IsTest && !IsSub) {
      return false;
    }
    if (PrevH->Size < OpSize::i8Bit || PrevH->Size > OpSize::i64Bit) {
      return false;
    }
    if (PrevH->Op == OP_TESTZ && JumpCond != CondClass::EQ && JumpCond != CondClass::NEQ) {
      return false;
    }

    const uint32_t Width = IR::OpSizeAsBits(PrevH->Size);
    const uint64_t WidthMask = Width == 64 ? ~0ULL : ((1ULL << Width) - 1);

    Ref ExprNode = nullptr;
    Ref ExtraConst = nullptr;
    uint64_t TestMask = WidthMask;
    uint64_t CmpConst = 0;
    bool ConstOnLeft = false;

    if (IsTest) {
      uint64_t C {};
      if (PrevH->Args[0] == PrevH->Args[1] && IsGPRNode(PrevH->Args[0])) {
        ExprNode = CurrentIR.GetNode(PrevH->Args[0]);
        TestMask = WidthMask;
      } else if (IsGPRNode(PrevH->Args[0]) && TryGetConst(PrevH->Args[1], C)) {
        ExprNode = CurrentIR.GetNode(PrevH->Args[0]);
        ExtraConst = CurrentIR.GetNode(PrevH->Args[1]);
        TestMask = C & WidthMask;
      } else if (IsGPRNode(PrevH->Args[1]) && TryGetConst(PrevH->Args[0], C)) {
        ExprNode = CurrentIR.GetNode(PrevH->Args[1]);
        ExtraConst = CurrentIR.GetNode(PrevH->Args[0]);
        TestMask = C & WidthMask;
      } else {
        return false;
      }
      if (TestMask == 0) {
        return false;
      }
    } else {
      uint64_t C {};
      if (IsGPRNode(PrevH->Args[0]) && TryGetConst(PrevH->Args[1], C)) {
        ExprNode = CurrentIR.GetNode(PrevH->Args[0]);
        ExtraConst = CurrentIR.GetNode(PrevH->Args[1]);
        CmpConst = C & WidthMask;
        ConstOnLeft = false;
      } else if (IsGPRNode(PrevH->Args[1]) && TryGetConst(PrevH->Args[0], C)) {
        ExprNode = CurrentIR.GetNode(PrevH->Args[1]);
        ExtraConst = CurrentIR.GetNode(PrevH->Args[0]);
        CmpConst = C & WidthMask;
        ConstOnLeft = true;
      } else {
        return false;
      }
    }

    enum class PeelKind : uint8_t {
      LoadReg,
      Bfe,
      Bfi,
      AndConst,
      XorConst,
    };
    struct PeelStep {
      PeelKind Kind;
      Ref Node;
      Ref AuxConst;
      Ref StoreNode;
      uint64_t Param0;
      uint8_t Width;
      uint8_t Lsb;
      uint8_t OpBits;
    };

    std::array<PeelStep, 8> Steps {};
    uint32_t StepCount = 0;
    uint64_t NeedMask = IsTest ? TestMask : WidthMask;
    Ref Cur = ExprNode;
    Ref SelNode = nullptr;

    auto ResolveLocalGPRDefMasked = [&](Ref Node, uint64_t& OutMask, Ref* OutStore, uint8_t* OutReg) -> Ref {
      if (OutStore) {
        *OutStore = nullptr;
      }
      if (OutReg) {
        *OutReg = 0;
      }
      const auto* H = CurrentIR.GetOp<IR::IROp_Header>(Node);
      if (H->Op != OP_LOADREGISTER) {
        OutMask = ~0ULL;
        return Node;
      }
      const auto* LoadOp = H->C<IR::IROp_LoadRegister>();
      if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
        return nullptr;
      }
      const uint8_t Reg = LoadOp->Reg;
      auto Walk = Node->Header.Previous;
      for (uint32_t StepIdx = 0; StepIdx < 24 && !Walk.IsInvalid(); ++StepIdx) {
        Ref WNode = CurrentIR.GetNode(Walk);
        const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
        const IROps WOp = WH->Op;
        if (WOp == OP_BEGINBLOCK) {
          return nullptr;
        }
        if (WOp == OP_STOREREGISTER) {
          const auto Phys = PhysicalRegister(WNode);
          if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
            if (WH->Size < OpSize::i32Bit) {
              return nullptr;
            }
            OutMask = (H->Size == OpSize::i32Bit || WH->Size == OpSize::i32Bit) ? 0xFFFF'FFFFULL : ~0ULL;
            if (OutStore) {
              *OutStore = WNode;
            }
            if (OutReg) {
              *OutReg = Reg;
            }
            return CurrentIR.GetNode(WH->Args[0]);
          }
        } else if (!IsNonFaultingForDeadStore(WOp) && WOp != OP_GUESTOPCODE && WOp != OP_LOADMEM && WOp != OP_LOADMEMTSO &&
                   WOp != OP_STOREMEM && WOp != OP_STOREMEMTSO) {
          return nullptr;
        }
        Walk = WNode->Header.Previous;
      }
      return nullptr;
    };

    while (Cur) {
      const auto* H = CurrentIR.GetOp<IR::IROp_Header>(Cur);
      if (H->Op == OP_NZCVSELECT || H->Op == OP_NZCVSELECTINCREMENT) {
        SelNode = Cur;
        break;
      }
      if (StepCount == Steps.size()) {
        return false;
      }
      if (H->Op == OP_LOADREGISTER) {
        uint64_t LoadMask = ~0ULL;
        Ref DefStore = nullptr;
        uint8_t DefReg = 0;
        Ref Def = ResolveLocalGPRDefMasked(Cur, LoadMask, &DefStore, &DefReg);
        if (!Def) {
          return false;
        }
        const uint64_t NextNeed = NeedMask & LoadMask;
        if (NextNeed == 0) {
          return false;
        }
        Steps[StepCount++] = {.Kind = PeelKind::LoadReg,
                              .Node = Cur,
                              .AuxConst = nullptr,
                              .StoreNode = DefStore,
                              .Param0 = 0,
                              .Width = 0,
                              .Lsb = DefReg,
                              .OpBits = static_cast<uint8_t>(LoadMask == ~0ULL ? 64 : 32)};
        NeedMask = NextNeed;
        Cur = Def;
      } else if (H->Op == OP_BFE) {
        if (H->Size != OpSize::i32Bit && H->Size != OpSize::i64Bit) {
          return false;
        }
        const auto* Bfe = H->C<IR::IROp_Bfe>();
        const uint32_t OpBits = IR::OpSizeAsBits(H->Size);
        if (Bfe->Width == 0 || Bfe->Width > OpBits || Bfe->lsb >= OpBits || Bfe->lsb + Bfe->Width > OpBits || !IsGPRNode(Bfe->Src)) {
          return false;
        }
        const uint64_t FieldMask = Bfe->Width == 64 ? ~0ULL : ((1ULL << Bfe->Width) - 1);
        const uint64_t NextNeed = (NeedMask & FieldMask) << Bfe->lsb;
        if (NextNeed == 0) {
          return false;
        }
        Steps[StepCount++] = {.Kind = PeelKind::Bfe,
                              .Node = Cur,
                              .AuxConst = nullptr,
                              .StoreNode = nullptr,
                              .Param0 = FieldMask,
                              .Width = Bfe->Width,
                              .Lsb = Bfe->lsb,
                              .OpBits = static_cast<uint8_t>(OpBits)};
        NeedMask = NextNeed;
        Cur = CurrentIR.GetNode(Bfe->Src);
      } else if (H->Op == OP_BFI) {
        if (H->Size != OpSize::i32Bit && H->Size != OpSize::i64Bit) {
          return false;
        }
        const auto* Bfi = H->C<IR::IROp_Bfi>();
        const uint32_t OpBits = IR::OpSizeAsBits(H->Size);
        if (Bfi->Width == 0 || Bfi->Width > OpBits || Bfi->lsb >= OpBits || Bfi->lsb + Bfi->Width > OpBits || !IsGPRNode(Bfi->Src)) {
          return false;
        }
        const uint64_t OpMask = OpBits == 64 ? ~0ULL : 0xFFFF'FFFFULL;
        const uint64_t FieldMask = Bfi->Width == 64 ? ~0ULL : ((1ULL << Bfi->Width) - 1);
        const uint64_t CoveredMask = FieldMask << Bfi->lsb;
        const uint64_t EffectiveNeed = NeedMask & OpMask;
        const uint64_t OutsideMask = EffectiveNeed & ~CoveredMask;
        uint64_t DestConst = 0;
        if (OutsideMask != 0) {
          if (!TryGetConst(Bfi->Dest, DestConst)) {
            uint64_t DestMask = ~0ULL;
            Ref DestDef = IsGPRNode(Bfi->Dest) ? ResolveLocalGPRDefMasked(CurrentIR.GetNode(Bfi->Dest), DestMask, nullptr, nullptr) : nullptr;
            if (!DestDef || !TryGetConst(CurrentIR.WrapNode(DestDef), DestConst)) {
              return false;
            }
            DestConst &= DestMask;
          }
        }
        const uint64_t NextNeed = (EffectiveNeed & CoveredMask) >> Bfi->lsb;
        if (NextNeed == 0) {
          return false;
        }
        Steps[StepCount++] = {.Kind = PeelKind::Bfi,
                              .Node = Cur,
                              .AuxConst = nullptr,
                              .StoreNode = nullptr,
                              .Param0 = DestConst & OpMask,
                              .Width = Bfi->Width,
                              .Lsb = Bfi->lsb,
                              .OpBits = static_cast<uint8_t>(OpBits)};
        NeedMask = NextNeed;
        Cur = CurrentIR.GetNode(Bfi->Src);
      } else if (H->Op == OP_AND || H->Op == OP_XOR) {
        if (H->Size != OpSize::i32Bit && H->Size != OpSize::i64Bit) {
          return false;
        }
        const uint32_t OpBits = IR::OpSizeAsBits(H->Size);
        const uint64_t OpMask = OpBits == 64 ? ~0ULL : 0xFFFF'FFFFULL;
        uint64_t C {};
        Ref OtherNode = nullptr;
        Ref ConstNode = nullptr;
        if (IsGPRNode(H->Args[0]) && TryGetConst(H->Args[1], C)) {
          OtherNode = CurrentIR.GetNode(H->Args[0]);
          ConstNode = CurrentIR.GetNode(H->Args[1]);
        } else if (IsGPRNode(H->Args[1]) && TryGetConst(H->Args[0], C)) {
          OtherNode = CurrentIR.GetNode(H->Args[1]);
          ConstNode = CurrentIR.GetNode(H->Args[0]);
        } else {
          return false;
        }
        const uint64_t MaskedC = C & OpMask;
        const uint64_t NextNeed = (H->Op == OP_AND) ? (NeedMask & MaskedC) : (NeedMask & OpMask);
        if (NextNeed == 0) {
          return false;
        }
        Steps[StepCount++] = {.Kind = (H->Op == OP_AND) ? PeelKind::AndConst : PeelKind::XorConst,
                              .Node = Cur,
                              .AuxConst = ConstNode,
                              .StoreNode = nullptr,
                              .Param0 = MaskedC,
                              .Width = 0,
                              .Lsb = 0,
                              .OpBits = static_cast<uint8_t>(OpBits)};
        NeedMask = NextNeed;
        Cur = OtherNode;
      } else {
        return false;
      }
    }

    if (!SelNode) {
      return false;
    }
    const auto* SelH = CurrentIR.GetOp<IR::IROp_Header>(SelNode);
    if (SelH->Size != OpSize::i32Bit && SelH->Size != OpSize::i64Bit) {
      return false;
    }
    const bool IsSelInc = (SelH->Op == OP_NZCVSELECTINCREMENT);
    const CondClass SelCond = IsSelInc ? SelH->C<IR::IROp_NZCVSelectIncrement>()->Cond : SelH->C<IR::IROp_NZCVSelect>()->Cond;
    const auto InvSelCond = InvertNZCVCondClass(SelCond);
    if (!InvSelCond.has_value()) {
      return false;
    }

    uint64_t CTrue {};
    uint64_t CFalse {};
    if (!TryGetConst(SelH->Args[0], CTrue) || !TryGetConst(SelH->Args[1], CFalse)) {
      return false;
    }
    const uint64_t SelMask = SelH->Size == OpSize::i32Bit ? 0xFFFF'FFFFULL : ~0ULL;
    CTrue &= SelMask;
    CFalse = (IsSelInc ? (CFalse + 1ULL) : CFalse) & SelMask;

    auto ApplySteps = [&](uint64_t V) -> uint64_t {
      for (uint32_t i = StepCount; i > 0; --i) {
        const auto& S = Steps[i - 1];
        const uint64_t OpMask = S.OpBits == 64 ? ~0ULL : 0xFFFF'FFFFULL;
        switch (S.Kind) {
        case PeelKind::LoadReg: V &= OpMask; break;
        case PeelKind::Bfe: V = ((V >> S.Lsb) & S.Param0) & OpMask; break;
        case PeelKind::Bfi: {
          const uint64_t FieldMask = S.Width == 64 ? ~0ULL : ((1ULL << S.Width) - 1);
          const uint64_t CoveredMask = FieldMask << S.Lsb;
          V = ((S.Param0 & ~CoveredMask) | ((V & FieldMask) << S.Lsb)) & OpMask;
          break;
        }
        case PeelKind::AndConst: V = (V & S.Param0) & OpMask; break;
        case PeelKind::XorConst: V = (V ^ S.Param0) & OpMask; break;
        }
      }
      return V;
    };

    auto EvalCond = [](bool N, bool Z, bool C, bool V, CondClass Cond, bool& Out) -> bool {
      switch (Cond) {
      case CondClass::EQ: Out = Z; return true;
      case CondClass::NEQ: Out = !Z; return true;
      case CondClass::UGE: Out = C; return true;
      case CondClass::ULT: Out = !C; return true;
      case CondClass::MI: Out = N; return true;
      case CondClass::PL: Out = !N; return true;
      case CondClass::VS:
      case CondClass::FU: Out = V; return true;
      case CondClass::VC:
      case CondClass::FNU: Out = !V; return true;
      case CondClass::UGT: Out = C && !Z; return true;
      case CondClass::ULE: Out = !C || Z; return true;
      case CondClass::SGE:
      case CondClass::FGE: Out = (N == V); return true;
      case CondClass::SLT:
      case CondClass::FLU: Out = (N != V); return true;
      case CondClass::SGT:
      case CondClass::FGT: Out = !Z && (N == V); return true;
      case CondClass::SLE:
      case CondClass::FLEU: Out = Z || (N != V); return true;
      default: return false;
      }
    };

    auto EvalPrev = [&](uint64_t Val, bool& OutTaken) -> bool {
      bool N = false, Z = false, C = false, V = false;
      if (IsTest) {
        const uint64_t Res = (Val & TestMask) & WidthMask;
        Z = (Res == 0);
        N = ((Res >> (Width - 1)) & 1ULL) != 0;
      } else {
        const uint64_t A = (ConstOnLeft ? CmpConst : Val) & WidthMask;
        const uint64_t B = (ConstOnLeft ? Val : CmpConst) & WidthMask;
        const uint64_t Diff = (A - B) & WidthMask;
        N = ((Diff >> (Width - 1)) & 1ULL) != 0;
        Z = (Diff == 0);
        C = (A >= B);
        V = ((((A ^ B) & (A ^ Diff)) >> (Width - 1)) & 1ULL) != 0;
      }
      return EvalCond(N, Z, C, V, JumpCond, OutTaken);
    };

    const uint64_t TVal = ApplySteps(CTrue);
    const uint64_t FVal = ApplySteps(CFalse);
    bool TakenIfTrue = false;
    bool TakenIfFalse = false;
    if (!EvalPrev(TVal, TakenIfTrue) || !EvalPrev(FVal, TakenIfFalse) || TakenIfTrue == TakenIfFalse) {
      return false;
    }

    // Verify that no intervening instruction between SelNode and PrevWrap clobbers SelCond's flags.
    const unsigned RequiredFlags = FlagsForCondClassType(SelCond);
    bool ReachedSel = false;
    auto Walk = CurrentIR.GetNode(PrevWrap)->Header.Previous;
    for (uint32_t Lim = 0; Lim < 64 && !Walk.IsInvalid(); ++Lim) {
      Ref WNode = CurrentIR.GetNode(Walk);
      if (WNode == SelNode) {
        ReachedSel = true;
        break;
      }
      auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
      const IROps WOp = WH->Op;
      if (WOp == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WOp)) {
        return false;
      }
      if (WOp == OP_GUESTOPCODE) {
        if (WH->C<IR::IROp_GuestOpcode>()->LeaveAtOnce) {
          return false;
        }
      } else if (!IsNonFaultingForDeadStore(WOp) && WOp != OP_LOADMEM && WOp != OP_LOADMEMTSO && WOp != OP_LOADMEMSIGNED &&
                 WOp != OP_STOREMEM && WOp != OP_STOREMEMTSO) {
        return false;
      }
      if (OpTraits[WOp] & TRAIT_FLAGS) {
        const FlagInfo WInfo = APFLG ? Classify<true>(WH) : Classify<false>(WH);
        if ((WInfo.Write() & RequiredFlags) != 0) {
          return false;
        }
      }
      Walk = WNode->Header.Previous;
    }
    if (!ReachedSel) {
      return false;
    }

    auto IsStoreDeadBeforeCondJump = [&](Ref StoreNode, uint8_t Reg, Ref IgnoreLoadNode) -> bool {
      auto Fwd = StoreNode->Header.Next;
      for (uint32_t FwdLim = 0; FwdLim < 64 && !Fwd.IsInvalid(); ++FwdLim) {
        Ref FNode = CurrentIR.GetNode(Fwd);
        if (FNode == CodeNode) {
          break;
        }
        if (FNode == IgnoreLoadNode) {
          Fwd = FNode->Header.Next;
          continue;
        }
        const auto* FH = CurrentIR.GetOp<IR::IROp_Header>(FNode);
        const IROps FOp = FH->Op;
        if (FOp == OP_LOADREGISTER) {
          const auto* FLoad = FH->C<IR::IROp_LoadRegister>();
          if ((FLoad->Class == RegClass::GPR || FLoad->Class == RegClass::GPRFixed) && FLoad->Reg == Reg) {
            return false;
          }
        } else if (FOp == OP_STOREREGISTER) {
          const auto Phys = PhysicalRegister(FNode);
          if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
            return FH->Size >= OpSize::i32Bit;
          }
        } else if (FOp == OP_GUESTOPCODE) {
          if (FH->C<IR::IROp_GuestOpcode>()->LeaveAtOnce) {
            return false;
          }
        } else if (FOp == OP_LOADCONTEXT || !IsNonFaultingForDeadStore(FOp) || IR::CanFault_[FOp]) {
          return false;
        }
        Fwd = FNode->Header.Next;
      }
      return false;
    };

    // Only fuse when removing PrevWrap strictly eliminates at least one materialized op
    // (the Select or a peeled Bfe/Bfi/And/Xor). When the boolean register stays live,
    // replacing an adjacent fused tst/cmp+b.cc or 1-insn cbnz/tbz with a distant non-fused
    // b.cc reading NZCV across intervening cset/bfxil/eor ops regresses branch throughput.
    bool WillEliminateMaterializedOp = false;
    uint32_t DeadUses = (IsTest && PrevH->Args[0] == PrevH->Args[1]) ? 2U : 1U;
    bool ChainAlive = true;
    for (uint32_t i = 0; i < StepCount && ChainAlive; ++i) {
      Ref StepNode = Steps[i].Node;
      if (!StepNode || StepNode->GetUses() != DeadUses) {
        ChainAlive = false;
        break;
      }
      const auto* StepH = CurrentIR.GetOp<IR::IROp_Header>(StepNode);
      if (OpTraits[StepH->Op] & TRAIT_SIDE_EFFECTS) {
        ChainAlive = false;
        break;
      }
      if (Steps[i].Kind == PeelKind::LoadReg) {
        if (!Steps[i].StoreNode || !IsStoreDeadBeforeCondJump(Steps[i].StoreNode, Steps[i].Lsb, StepNode)) {
          ChainAlive = false;
          break;
        }
        DeadUses = 1U;
      } else {
        WillEliminateMaterializedOp = true;
        break;
      }
    }
    if (!WillEliminateMaterializedOp && ChainAlive && SelNode->GetUses() == DeadUses && !(OpTraits[SelH->Op] & TRAIT_SIDE_EFFECTS)) {
      WillEliminateMaterializedOp = true;
    }
    if (!WillEliminateMaterializedOp) {
      return false;
    }

    // Commit flag-direct branch fusion and cascade removal of dead peeled ops.
    Op->Cond = TakenIfTrue ? SelCond : *InvSelCond;
    IREmit->Remove(CurrentIR.GetNode(PrevWrap));
    for (uint32_t i = 0; i < DeadNodeCount; ++i) {
      IREmit->Remove(DeadNodes[i]);
    }
    PushDeadConst(ExtraConst);

    for (uint32_t i = 0; i < StepCount; ++i) {
      Ref StepNode = Steps[i].Node;
      PushDeadConst(Steps[i].AuxConst);
      if (!StepNode || StepNode->GetUses() != 0) {
        continue;
      }
      const auto* StepH = CurrentIR.GetOp<IR::IROp_Header>(StepNode);
      if (OpTraits[StepH->Op] & TRAIT_SIDE_EFFECTS) {
        continue;
      }
      Ref ExtraDeadLoad = nullptr;
      if (Steps[i].Kind == PeelKind::Bfi) {
        Ref BfiDest = CurrentIR.GetNode(StepH->Args[0]);
        const auto BfiDestOp = CurrentIR.GetOp<IR::IROp_Header>(BfiDest)->Op;
        if (BfiDestOp == OP_CONSTANT) {
          PushDeadConst(BfiDest);
        } else if (BfiDestOp == OP_LOADREGISTER) {
          ExtraDeadLoad = BfiDest;
        }
      }
      IREmit->Remove(StepNode);
      if (Steps[i].Kind == PeelKind::LoadReg && Steps[i].StoreNode) {
        if (IsStoreDeadBeforeCondJump(Steps[i].StoreNode, Steps[i].Lsb, nullptr)) {
          IREmit->Remove(Steps[i].StoreNode);
        }
      }
      if (ExtraDeadLoad && ExtraDeadLoad->GetUses() == 0) {
        bool InLaterSteps = (ExtraDeadLoad == SelNode);
        for (uint32_t j = i + 1; j < StepCount && !InLaterSteps; ++j) {
          if (Steps[j].Node == ExtraDeadLoad) {
            InLaterSteps = true;
          }
        }
        if (!InLaterSteps) {
          IREmit->Remove(ExtraDeadLoad);
        }
      }
    }

    if (SelNode->GetUses() == 0 && !(OpTraits[SelH->Op] & TRAIT_SIDE_EFFECTS)) {
      PushDeadConst(CurrentIR.GetNode(SelH->Args[0]));
      PushDeadConst(CurrentIR.GetNode(SelH->Args[1]));
      IREmit->Remove(SelNode);
    }

    for (uint32_t i = 0; i < DeadConstCount; ++i) {
      RemoveIfDeadConst(PossibleDeadConsts[i]);
    }
    return true;
  };

  if (TryFoldSetccBranch()) {
    return;
  }

  auto Prev = CurrentIR.GetOp<IR::IROp_Header>(PrevWrap);
  if (auto Cond = MultiplyCondition(Prev, JumpCond)) {
    Op->Cond = *Cond;
  } else if (auto Sign = CompareSignBit(CurrentIR, Prev, JumpCond);
             Sign && IsGPRNode(Prev->Args[0]) && !WouldEvictLoadReg(CurrentIR.GetNode(Prev->Args[0]), CodeNode)) {
    Ref Value = CurrentIR.GetNode(Prev->Args[0]);
    PushDeadConst(CurrentIR.GetNode(Prev->Args[1]));
    PeelBitTestSource(Value, Sign->Bit, &Sign->IfSet);
    FoldToBitTest(Value, Sign->Bit, Sign->IfSet);
  } else if (Prev->Op == OP_AXFLAG) {
    // Pattern match a branch fed by AXFLAG.
    CondClass ArmCond = X86ToArmFloatCond(JumpCond);
    if (ArmCond == CondClass::AL) {
      ReturnWithoutFold();
      return;
    }

    Op->Cond = ArmCond;
    const auto* AXOp = Prev->C<IR::IROp_AXFlag>();
    if (!AXOp->V_inv.IsInvalid()) {
      Ref VInv = CurrentIR.GetNode(AXOp->V_inv);
      if (VInv->GetUses() == 1 && !(OpTraits[CurrentIR.GetOp<IR::IROp_Header>(VInv)->Op] & TRAIT_SIDE_EFFECTS)) {
        PushDeadNode(VInv);
      }
    }
  } else if (Prev->Op == OP_TESTNZ || Prev->Op == OP_TESTZ) {
    if (Prev->Size < OpSize::i8Bit || Prev->Size > OpSize::i64Bit) {
      ReturnWithoutFold();
      return;
    }

    const uint32_t Width = IR::OpSizeAsBits(Prev->Size);
    if (Op->Cond == CondClass::EQ || Op->Cond == CondClass::NEQ) {
      Ref ValNode {};
      Ref ConstNode {};
      uint32_t Bit {};
      if (TryMatchSingleBitConst(Prev->Args[0], Prev->Args[1], Width, ValNode, ConstNode, Bit)) {
        PushDeadConst(ConstNode);
        bool BranchIfSet = Op->Cond == CondClass::NEQ;
        PeelBitTestSource(ValNode, Bit, &BranchIfSet);
        FoldToBitTest(ValNode, Bit, BranchIfSet);
      } else if (Prev->Args[0] == Prev->Args[1] && IsGPRNode(Prev->Args[0]) && (Prev->Size == OpSize::i32Bit || Prev->Size == OpSize::i64Bit)) {
        // 32/64-bit self-test (e.g. tst w, w; b.eq/b.ne from ptest self-test or bsf/bsr).
        Ref FirstNode = CurrentIR.GetNode(Prev->Args[0]);
        if (TryMatchZeroCompareBitExtract(FirstNode, Width, ValNode, ConstNode, Bit, 2)) {
          PushDeadNode(FirstNode);
          PushDeadConst(ConstNode);
          bool BranchIfSet = Op->Cond == CondClass::NEQ;
          PeelBitTestSource(ValNode, Bit, &BranchIfSet);
          FoldToBitTest(ValNode, Bit, BranchIfSet);
        } else {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroConst = IREmit->_InlineConstant(0);
          IREmit->ReplaceNodeArgument(CodeNode, 0, FirstNode);
          IREmit->ReplaceNodeArgument(CodeNode, 1, ZeroConst);
          Op->FromNZCV = false;
          Op->CompareSize = Prev->Size;
        }
      } else if (Prev->Args[0] == Prev->Args[1] && IsGPRNode(Prev->Args[0]) && Prev->Size < OpSize::i32Bit) {
        // Narrow self-test (e.g. test al, al; jz/jnz) where upper bits [31:Width] are known zero
        // (optionally peeling a low-bit Bfi insertion whose low Width bits come from a zero-extended source).
        Ref OrigVal = CurrentIR.GetNode(Prev->Args[0]);
        Ref BranchVal = OrigVal;
        Ref Def = ResolveLocalGPRDef(BranchVal);
        bool PeeledBfi = false;
        if (Def) {
          const auto* DefH = CurrentIR.GetOp<IR::IROp_Header>(Def);
          if (DefH->Op == OP_BFI) {
            const auto* Bfi = DefH->C<IR::IROp_Bfi>();
            if (Bfi->lsb == 0 && Bfi->Width >= Width && IsGPRNode(Bfi->Src)) {
              BranchVal = CurrentIR.GetNode(Bfi->Src);
              Def = ResolveLocalGPRDef(BranchVal);
              PeeledBfi = true;
            }
          }
        }
        if (!Def || !KnownZeroAbove(KnownZeroAbove, Def, Width, 0)) {
          ReturnWithoutFold();
          return;
        }
        IREmit->SetWriteCursorBefore(CodeNode);
        Ref ZeroConst = IREmit->_InlineConstant(0);
        IREmit->ReplaceNodeArgument(CodeNode, 0, BranchVal);
        IREmit->ReplaceNodeArgument(CodeNode, 1, ZeroConst);
        Op->FromNZCV = false;
        Op->CompareSize = OpSize::i32Bit;
        if (PeeledBfi && OrigVal->GetUses() == 2 && CurrentIR.GetOp<IR::IROp_Header>(OrigVal)->Op == OP_LOADREGISTER) {
          // Both uses of OrigVal were the two arguments of the self-test about to be removed.
          PushDeadNode(OrigVal);
        }
      } else {
        ReturnWithoutFold();
        return;
      }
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
        ReturnWithoutFold();
        return;
      }

      uint32_t Bit = SignBit;
      bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
      PeelBitTestSource(ValNode, Bit, &BranchIfSet);
      FoldToBitTest(ValNode, Bit, BranchIfSet);
    } else {
      ReturnWithoutFold();
      return;
    }
  } else if (Prev->Op == OP_RMIFNZCV) {
    const auto* Rmif = Prev->C<IR::IROp_RmifNZCV>();
    if (!IsGPRNode(Rmif->Src)) {
      ReturnWithoutFold();
      return;
    }

    uint32_t FlagBit {};
    bool BranchIfSet {};
    switch (JumpCond) {
    case CondClass::EQ:
      FlagBit = 2;
      BranchIfSet = true;
      break;
    case CondClass::NEQ:
      FlagBit = 2;
      BranchIfSet = false;
      break;
    case CondClass::MI:
      FlagBit = 3;
      BranchIfSet = true;
      break;
    case CondClass::PL:
      FlagBit = 3;
      BranchIfSet = false;
      break;
    case CondClass::UGE:
      FlagBit = 1;
      BranchIfSet = true;
      break;
    case CondClass::ULT:
      FlagBit = 1;
      BranchIfSet = false;
      break;
    case CondClass::VS:
      FlagBit = 0;
      BranchIfSet = true;
      break;
    case CondClass::VC:
      FlagBit = 0;
      BranchIfSet = false;
      break;
    default: ReturnWithoutFold(); return;
    }

    if ((Rmif->Mask & (1U << FlagBit)) == 0) {
      ReturnWithoutFold();
      return;
    }

    Ref ValNode = CurrentIR.GetNode(Rmif->Src);
    uint32_t Bit = (Rmif->Rotate + FlagBit) & 63U;
    PeelBitTestSource(ValNode, Bit, &BranchIfSet);

    // Bit 63 of ((-X) | X) is 1 iff X != 0; fold `rmif` + `b.eq/b.ne` into `cbnz/cbz X`.
    bool FoldedZeroTest = false;
    if (Bit == 63) {
      const auto* ValOp = CurrentIR.GetOp<IR::IROp_Header>(ValNode);
      if (ValOp->Op == OP_OR && ValOp->Size == OpSize::i64Bit) {
        auto MatchNegSelf = [&](OrderedNodeWrapper NegWrap, OrderedNodeWrapper SelfWrap) -> Ref {
          if (!IsGPRNode(NegWrap) || !IsGPRNode(SelfWrap)) {
            return nullptr;
          }
          const auto* NegOp = CurrentIR.GetOp<IR::IROp_Header>(NegWrap);
          if (NegOp->Op == OP_NEG && NegOp->Size == OpSize::i64Bit && NegOp->C<IR::IROp_Neg>()->Cond == CondClass::AL && NegOp->Args[0] == SelfWrap) {
            return CurrentIR.GetNode(SelfWrap);
          }
          return nullptr;
        };
        Ref NegNode = nullptr;
        Ref XNode = MatchNegSelf(ValOp->Args[0], ValOp->Args[1]);
        if (XNode) {
          NegNode = CurrentIR.GetNode(ValOp->Args[0]);
        } else {
          XNode = MatchNegSelf(ValOp->Args[1], ValOp->Args[0]);
          if (XNode) {
            NegNode = CurrentIR.GetNode(ValOp->Args[1]);
          }
        }
        if (XNode) {
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroConst = IREmit->_InlineConstant(0);
          IREmit->ReplaceNodeArgument(CodeNode, 0, XNode);
          IREmit->ReplaceNodeArgument(CodeNode, 1, ZeroConst);
          Op->FromNZCV = false;
          Op->Cond = BranchIfSet ? CondClass::NEQ : CondClass::EQ;
          Op->CompareSize = OpSize::i64Bit;
          if (ValNode->GetUses() == 1 && DeadNodeCount < DeadNodes.size()) {
            PushDeadNode(ValNode);
            if (NegNode->GetUses() == 1 && DeadNodeCount < DeadNodes.size()) {
              PushDeadNode(NegNode);
            }
          }
          FoldedZeroTest = true;
        }
      }
    }

    if (!FoldedZeroTest) {
      FoldToBitTest(ValNode, Bit, BranchIfSet);
    }
  } else if (Prev->Op == OP_STORENZCV && (JumpCond == CondClass::UGE || JumpCond == CondClass::ULT)) {
    // Non-FlagM bit-test carry branch: StoreNZCV([Xor(..., 1<<29)] Bfi(1, 29, OldNZCV, BitSrc)) + b.hs/b.lo -> tbnz/tbz.
    if (!IsGPRNode(Prev->Args[0])) {
      ReturnWithoutFold();
      return;
    }
    bool BranchIfSet = JumpCond == CondClass::UGE;
    Ref Val = CurrentIR.GetNode(Prev->Args[0]);
    Ref XorNode = nullptr;
    Ref XorConst = nullptr;
    if (Val->GetUses() == 1) {
      const auto* ValH = CurrentIR.GetOp<IR::IROp_Header>(Val);
      uint64_t XorMask {};
      if (ValH->Op == OP_XOR && IsGPRNode(ValH->Args[0]) && TryGetConst(ValH->Args[1], XorMask)) {
        XorNode = Val;
        XorConst = CurrentIR.GetNode(ValH->Args[1]);
        if ((XorMask & (1ULL << 29)) != 0) {
          BranchIfSet = !BranchIfSet;
        }
        Val = CurrentIR.GetNode(ValH->Args[0]);
      }
    }

    if (Val->GetUses() != 1) {
      ReturnWithoutFold();
      return;
    }
    const auto* BfiH = CurrentIR.GetOp<IR::IROp_Header>(Val);
    if (BfiH->Op != OP_BFI) {
      ReturnWithoutFold();
      return;
    }
    const auto* Bfi = BfiH->C<IR::IROp_Bfi>();
    if (Bfi->Width != 1 || Bfi->lsb != 29 || Bfi->Dest == Bfi->Src || !IsGPRNode(Bfi->Src)) {
      ReturnWithoutFold();
      return;
    }
    Ref BitSrc = CurrentIR.GetNode(Bfi->Src);
    if (WouldEvictLoadReg(BitSrc, CodeNode)) {
      ReturnWithoutFold();
      return;
    }

    if (XorNode) {
      PushDeadNode(XorNode);
      PushDeadConst(XorConst);
    }
    PushDeadNode(Val);
    Ref OldNZCV = CurrentIR.GetNode(Bfi->Dest);
    const auto OldNZCVOp = CurrentIR.GetOp<IR::IROp_Header>(OldNZCV)->Op;
    if ((OldNZCVOp == OP_LOADNZCV || OldNZCVOp == OP_LOADNZCVONLY) && OldNZCV->GetUses() == 1) {
      PushDeadNode(OldNZCV);
    }

    uint32_t Bit = 0;
    PeelBitTestSource(BitSrc, Bit, &BranchIfSet);
    FoldToBitTest(BitSrc, Bit, BranchIfSet);
  } else if (Prev->Op == OP_CONDSUBNZCV && (JumpCond == CondClass::ULT || JumpCond == CondClass::UGE)) {
    // 16-bit (or Dst==Src) TZCNT/LZCNT carry-only branch:
    // SubNZCV(Res, Bits) + CondSubNZCV(Res, 0, NEQ, 0) + b.lo/b.hs -> SubNZCV(Res, Bits) + b.eq/b.ne.
    const auto* CS = Prev->C<IR::IROp_CondSubNZCV>();
    uint64_t C2 {};
    if (CS->Cond != CondClass::NEQ || CS->FalseNZCV != 0 || !IsGPRNode(CS->Src1) || !TryGetConst(CS->Src2, C2) || C2 != 0) {
      ReturnWithoutFold();
      return;
    }
    const auto* ResH = CurrentIR.GetOp<IR::IROp_Header>(CS->Src1);
    if ((ResH->Op != OP_FINDTRAILINGZEROES && ResH->Op != OP_COUNTLEADINGZEROES) || ResH->Size < OpSize::i16Bit || ResH->Size > OpSize::i64Bit) {
      ReturnWithoutFold();
      return;
    }
    const uint64_t ExpectedBits = IR::OpSizeAsBits(ResH->Size);
    bool MatchedSub = false;
    auto Walk = CurrentIR.GetNode(PrevWrap)->Header.Previous;
    for (uint32_t Steps = 0; Steps < 4 && !Walk.IsInvalid(); ++Steps) {
      Ref WNode = CurrentIR.GetNode(Walk);
      const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
      if (WH->Op == OP_INLINECONSTANT) {
        Walk = WNode->Header.Previous;
        continue;
      }
      uint64_t SubC2 {};
      if (WH->Op == OP_SUBNZCV && WH->Size == Prev->Size && WH->Args[0] == CS->Src1 && TryGetConst(WH->Args[1], SubC2) && SubC2 == ExpectedBits) {
        MatchedSub = true;
      }
      break;
    }
    if (!MatchedSub) {
      ReturnWithoutFold();
      return;
    }
    Op->Cond = (JumpCond == CondClass::ULT) ? CondClass::EQ : CondClass::NEQ;
  } else if (Prev->Op == OP_SUBNZCV) {
    if (Prev->Size < OpSize::i32Bit || Prev->Size > OpSize::i64Bit) {
      ReturnWithoutFold();
      return;
    }

    auto FirstArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[0]);
    auto SecondArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[1]);
    if (FirstArg->Op == OP_INLINECONSTANT && FirstArg->C<IR::IROp_InlineConstant>()->Constant == 0 && IsGPRNode(Prev->Args[1])) {
      // 0 - x sets Z iff x == 0 and C iff x == 0 (no borrow).
      if (JumpCond != CondClass::NEQ && JumpCond != CondClass::EQ && JumpCond != CondClass::ULT && JumpCond != CondClass::UGE) {
        ReturnWithoutFold();
        return;
      }
      const bool BranchIfNonZero = (JumpCond == CondClass::NEQ || JumpCond == CondClass::ULT);
      Ref ValArgNode = CurrentIR.GetNode(Prev->Args[1]);
      Ref ValNode {};
      Ref ConstNode {};
      uint32_t Bit {};
      if (TryMatchZeroCompareBitExtract(ValArgNode, IR::OpSizeAsBits(Prev->Size), ValNode, ConstNode, Bit)) {
        PushDeadNode(ValArgNode);
        PushDeadConst(ConstNode);
        bool BranchIfSet = BranchIfNonZero;
        PeelBitTestSource(ValNode, Bit, &BranchIfSet);
        FoldToBitTest(ValNode, Bit, BranchIfSet);
      } else {
        IREmit->ReplaceNodeArgument(CodeNode, 0, ValArgNode);
        IREmit->ReplaceNodeArgument(CodeNode, 1, CurrentIR.GetNode(Prev->Args[0]));
        Op->FromNZCV = false;
        Op->Cond = BranchIfNonZero ? CondClass::NEQ : CondClass::EQ;
        Op->CompareSize = Prev->Size;
      }
    } else if (FirstArg->Op != OP_INLINECONSTANT && SecondArg->Op == OP_INLINECONSTANT &&
               SecondArg->C<IR::IROp_InlineConstant>()->Constant == 1 && IsGPRNode(Prev->Args[0]) &&
               (JumpCond == CondClass::ULT || JumpCond == CondClass::UGE) && !WouldEvictLoadReg(CurrentIR.GetNode(Prev->Args[0]), CodeNode)) {
      // x - 1 sets C=0 (ULT) iff x == 0, C=1 (UGE) iff x != 0.
      const bool BranchIfNonZero = JumpCond == CondClass::UGE;
      Ref FirstNode = CurrentIR.GetNode(Prev->Args[0]);
      Ref ValNode {};
      Ref ConstNode {};
      uint32_t Bit {};
      if (TryMatchZeroCompareBitExtract(FirstNode, IR::OpSizeAsBits(Prev->Size), ValNode, ConstNode, Bit)) {
        PushDeadNode(FirstNode);
        PushDeadConst(ConstNode);
        bool BranchIfSet = BranchIfNonZero;
        PeelBitTestSource(ValNode, Bit, &BranchIfSet);
        FoldToBitTest(ValNode, Bit, BranchIfSet);
      } else {
        IREmit->SetWriteCursorBefore(CodeNode);
        Ref ZeroConst = IREmit->_InlineConstant(0);
        IREmit->ReplaceNodeArgument(CodeNode, 0, FirstNode);
        IREmit->ReplaceNodeArgument(CodeNode, 1, ZeroConst);
        Op->FromNZCV = false;
        Op->Cond = BranchIfNonZero ? CondClass::NEQ : CondClass::EQ;
        Op->CompareSize = Prev->Size;
      }
    } else if (FirstArg->Op != OP_INLINECONSTANT && SecondArg->Op == OP_INLINECONSTANT &&
               SecondArg->C<IR::IROp_InlineConstant>()->Constant == 0 && IsGPRNode(Prev->Args[0])) {
      if (Op->Cond == CondClass::NEQ || Op->Cond == CondClass::EQ || Op->Cond == CondClass::UGT || Op->Cond == CondClass::ULE) {
        const CondClass EffectiveCond = (Op->Cond == CondClass::EQ || Op->Cond == CondClass::ULE) ? CondClass::EQ : CondClass::NEQ;
        Ref FirstNode = CurrentIR.GetNode(Prev->Args[0]);
        const auto* FirstOp = CurrentIR.GetOp<IR::IROp_Header>(FirstNode);
        Ref ValNode {};
        Ref ConstNode {};
        uint32_t Bit {};
        if ((FirstOp->Op == OP_FINDTRAILINGZEROES || FirstOp->Op == OP_COUNTLEADINGZEROES) && FirstOp->Size >= OpSize::i16Bit &&
            FirstOp->Size <= OpSize::i64Bit && IsGPRNode(FirstOp->Args[0]) && !WouldEvictLoadReg(CurrentIR.GetNode(FirstOp->Args[0]), CodeNode)) {
          // tzcnt(x) == 0 iff bit 0 of x is set; lzcnt(x) == 0 iff MSB of x is set.
          Ref OrigSrc = CurrentIR.GetNode(FirstOp->Args[0]);
          uint32_t TestBit = (FirstOp->Op == OP_FINDTRAILINGZEROES) ? 0U : (IR::OpSizeAsBits(FirstOp->Size) - 1U);
          bool BranchIfSet = EffectiveCond == CondClass::EQ;
          if (FirstNode->GetUses() == 1) {
            PushDeadNode(FirstNode);
          }
          PeelBitTestSource(OrigSrc, TestBit, &BranchIfSet);
          FoldToBitTest(OrigSrc, TestBit, BranchIfSet);
        } else if (TryMatchZeroCompareBitExtract(FirstNode, IR::OpSizeAsBits(Prev->Size), ValNode, ConstNode, Bit)) {
          PushDeadNode(FirstNode);
          PushDeadConst(ConstNode);
          bool BranchIfSet = EffectiveCond == CondClass::NEQ;
          PeelBitTestSource(ValNode, Bit, &BranchIfSet);
          FoldToBitTest(ValNode, Bit, BranchIfSet);
        } else {
          // We've matched. Fold the compare into branch.
          IREmit->ReplaceNodeArgument(CodeNode, 0, FirstNode);
          IREmit->ReplaceNodeArgument(CodeNode, 1, CurrentIR.GetNode(Prev->Args[1]));
          Op->FromNZCV = false;
          Op->Cond = EffectiveCond;
          Op->CompareSize = Prev->Size;
        }
      } else if (Op->Cond == CondClass::MI || Op->Cond == CondClass::PL || Op->Cond == CondClass::SLT || Op->Cond == CondClass::SGE) {
        // x - 0 sets N to bit (Width - 1) of x and clears V.
        Ref ValNode = CurrentIR.GetNode(Prev->Args[0]);
        uint32_t Bit = IR::OpSizeAsBits(Prev->Size) - 1;
        bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
        PeelBitTestSource(ValNode, Bit, &BranchIfSet);
        FoldToBitTest(ValNode, Bit, BranchIfSet);
      } else {
        ReturnWithoutFold();
        return;
      }
    } else {
      ReturnWithoutFold();
      return;
    }
  } else if (Prev->Op == OP_ADDNZCV) {
    if (Prev->Size < OpSize::i32Bit || Prev->Size > OpSize::i64Bit) {
      ReturnWithoutFold();
      return;
    }

    auto FirstArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[0]);
    auto SecondArg = CurrentIR.GetOp<IR::IROp_Header>(Prev->Args[1]);
    if (FirstArg->Op != OP_INLINECONSTANT && SecondArg->Op == OP_INLINECONSTANT && SecondArg->C<IR::IROp_InlineConstant>()->Constant == 0 &&
        IsGPRNode(Prev->Args[0])) {
      // x + 0 sets Z iff x == 0, N = sign bit of x, C = 0, V = 0.
      if (Op->Cond == CondClass::NEQ || Op->Cond == CondClass::EQ) {
        Ref FirstNode = CurrentIR.GetNode(Prev->Args[0]);
        Ref ValNode {};
        Ref ConstNode {};
        uint32_t Bit {};
        if (TryMatchZeroCompareBitExtract(FirstNode, IR::OpSizeAsBits(Prev->Size), ValNode, ConstNode, Bit)) {
          PushDeadNode(FirstNode);
          PushDeadConst(ConstNode);
          bool BranchIfSet = Op->Cond == CondClass::NEQ;
          PeelBitTestSource(ValNode, Bit, &BranchIfSet);
          FoldToBitTest(ValNode, Bit, BranchIfSet);
        } else {
          IREmit->ReplaceNodeArgument(CodeNode, 0, FirstNode);
          IREmit->ReplaceNodeArgument(CodeNode, 1, CurrentIR.GetNode(Prev->Args[1]));
          Op->FromNZCV = false;
          Op->CompareSize = Prev->Size;
        }
      } else if (Op->Cond == CondClass::MI || Op->Cond == CondClass::PL || Op->Cond == CondClass::SLT || Op->Cond == CondClass::SGE) {
        Ref ValNode = CurrentIR.GetNode(Prev->Args[0]);
        uint32_t Bit = IR::OpSizeAsBits(Prev->Size) - 1;
        bool BranchIfSet = Op->Cond == CondClass::MI || Op->Cond == CondClass::SLT;
        PeelBitTestSource(ValNode, Bit, &BranchIfSet);
        FoldToBitTest(ValNode, Bit, BranchIfSet);
      } else {
        ReturnWithoutFold();
        return;
      }
    } else {
      ReturnWithoutFold();
      return;
    }
  } else {
    ReturnWithoutFold();
    return;
  }

  // The branch now tests an operand or uses the flags from before this
  // producer. Neither successor needs the flags it wrote.
  IREmit->Remove(CurrentIR.GetNode(PrevWrap));
  for (uint32_t i = 0; i < DeadNodeCount; ++i) {
    IREmit->Remove(DeadNodes[i]);
  }
  for (uint32_t i = 0; i < DeadConstCount; ++i) {
    RemoveIfDeadConst(PossibleDeadConsts[i]);
  }
}

void DeadFlagCalculationEliminination::FoldAXFlagConsumers(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph* CFGPtr) {
  // Eliminate OP_AXFLAG when every NZCV consumer fed by it in the block is an
  // NZCVSelect / NZCVSelectV / NZCVSelectIncrement / CondJump with an exact
  // raw-FCMP arm64 condition code (X86ToArmFloatCond != AL), no intervening op
  // can fault or clobber flags, and host NZCV flags are dead after the chain.
  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto* BlockIROp = BlockHeader->C<IR::IROp_CodeBlock>();
    if (BlockIROp->ID >= BlockCandidates.size() || !(BlockCandidates[BlockIROp->ID] & FOLD_AXFLAG)) {
      continue;
    }
    if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Begin == BlockIROp->Last) {
      continue;
    }

    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;
    auto [ExitNode, ExitOp] = CodeLast();

    uint32_t LiveFlags = FLAG_ALL;
    if (CFGPtr) {
      if (ExitOp->Op == OP_CONDJUMP) {
        const auto* CJ = ExitOp->C<IR::IROp_CondJump>();
        LiveFlags = CFGPtr->Get(CurrentIR, CJ->TrueBlock)->Flags | CFGPtr->Get(CurrentIR, CJ->FalseBlock)->Flags;
      } else if (ExitOp->Op == OP_JUMP) {
        LiveFlags = CFGPtr->Get(CurrentIR, ExitOp->Args[0])->Flags;
      } else if (ExitOp->Op == OP_SWITCHJUMP) {
        const auto* Sw = ExitOp->C<IR::IROp_SwitchJump>();
        LiveFlags = CFGPtr->Get(CurrentIR, Sw->FallbackBlock)->Flags;
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(Sw)) {
          LiveFlags |= CFGPtr->Get(CurrentIR, Target)->Flags;
        }
      }
    }

    bool ChainActive = false;
    std::array<Ref, 32> Consumers {};
    uint32_t ConsumerCount = 0;
    std::array<Ref, 16> DeadVInvs {};
    uint32_t DeadVInvCount = 0;

    auto ResetChain = [&]() {
      ChainActive = false;
      ConsumerCount = 0;
    };

    auto PushDeadVInv = [&](Ref VInv) {
      if (!VInv || DeadVInvCount >= DeadVInvs.size()) {
        return;
      }
      for (uint32_t i = 0; i < DeadVInvCount; ++i) {
        if (DeadVInvs[i] == VInv) {
          return;
        }
      }
      DeadVInvs[DeadVInvCount++] = VInv;
    };

    OrderedNodeWrapper CurWrap = CurrentIR.WrapNode(ExitNode);
    while (!CurWrap.IsInvalid()) {
      Ref CodeNode = CurrentIR.GetNode(CurWrap);
      const OrderedNodeWrapper PrevWrap = CodeNode->Header.Previous;
      auto* IROp = CurrentIR.GetOp<IR::IROp_Header>(CodeNode);
      const IROps Op = IROp->Op;
      if (Op == OP_BEGINBLOCK) {
        break;
      }

      if (Op == OP_AXFLAG) {
        if (ChainActive && ConsumerCount > 0 && (!APFLG || (LiveFlags & (FLAG_P | FLAG_A)) == 0)) {
          uint32_t RewrittenReads = 0;
          for (uint32_t i = 0; i < ConsumerCount; ++i) {
            auto* ConsOp = CurrentIR.GetOp<IR::IROp_Header>(Consumers[i]);
            CondClass NewCond {};
            switch (ConsOp->Op) {
            case OP_NZCVSELECT: {
              auto* Sel = ConsOp->CW<IR::IROp_NZCVSelect>();
              NewCond = X86ToArmFloatCond(Sel->Cond);
              Sel->Cond = NewCond;
              break;
            }
            case OP_NZCVSELECTV: {
              auto* Sel = ConsOp->CW<IR::IROp_NZCVSelectV>();
              NewCond = X86ToArmFloatCond(Sel->Cond);
              Sel->Cond = NewCond;
              break;
            }
            case OP_NZCVSELECTINCREMENT: {
              auto* Sel = ConsOp->CW<IR::IROp_NZCVSelectIncrement>();
              NewCond = X86ToArmFloatCond(Sel->Cond);
              Sel->Cond = NewCond;
              break;
            }
            case OP_CONDJUMP: {
              auto* CJ = ConsOp->CW<IR::IROp_CondJump>();
              NewCond = X86ToArmFloatCond(CJ->Cond);
              CJ->Cond = NewCond;
              break;
            }
            case OP_ADCZERO: {
              const auto* Adc = ConsOp->C<IR::IROp_AdcZero>();
              Ref Src1 = CurrentIR.GetNode(Adc->Src1);
              IREmit->SetWriteCursorBefore(Consumers[i]);
              Ref NewSel = IREmit->_NZCVSelectIncrement(ConsOp->Size, CondClass::FGE, Src1, Src1);
              IREmit->ReplaceUsesWithAfter(Consumers[i], NewSel, CurrentIR.at(Consumers[i]));
              IREmit->Remove(Consumers[i]);
              NewCond = CondClass::FGE;
              break;
            }
            default: FEX_UNREACHABLE;
            }
            RewrittenReads |= FlagsForCondClassType(NewCond);
          }

          const auto* AXOp = IROp->C<IR::IROp_AXFlag>();
          if (!AXOp->V_inv.IsInvalid()) {
            PushDeadVInv(CurrentIR.GetNode(AXOp->V_inv));
          }

          IREmit->Remove(CodeNode);
          LiveFlags = (LiveFlags & ~FLAG_NZCV) | RewrittenReads;
          ResetChain();
        } else {
          const FlagInfo Info = APFLG ? Classify<true>(IROp) : Classify<false>(IROp);
          LiveFlags = (LiveFlags & ~Info.Write()) | Info.Read();
          ResetChain();
        }
        CurWrap = PrevWrap;
        continue;
      }

      bool IsConsumer = false;
      CondClass ConsumerCond = CondClass::AL;
      bool CanMap = false;
      if (Op == OP_NZCVSELECT) {
        IsConsumer = true;
        ConsumerCond = IROp->C<IR::IROp_NZCVSelect>()->Cond;
        CanMap = X86ToArmFloatCond(ConsumerCond) != CondClass::AL;
      } else if (Op == OP_NZCVSELECTV) {
        IsConsumer = true;
        ConsumerCond = IROp->C<IR::IROp_NZCVSelectV>()->Cond;
        CanMap = X86ToArmFloatCond(ConsumerCond) != CondClass::AL;
      } else if (Op == OP_NZCVSELECTINCREMENT) {
        IsConsumer = true;
        ConsumerCond = IROp->C<IR::IROp_NZCVSelectIncrement>()->Cond;
        CanMap = X86ToArmFloatCond(ConsumerCond) != CondClass::AL;
      } else if (Op == OP_CONDJUMP) {
        const auto* CJ = IROp->C<IR::IROp_CondJump>();
        if (CJ->FromNZCV) {
          IsConsumer = true;
          ConsumerCond = CJ->Cond;
          CanMap = !CJ->TrueFloatFlags && !CJ->FalseFloatFlags && X86ToArmFloatCond(ConsumerCond) != CondClass::AL;
        }
      } else if (Op == OP_ADCZERO) {
        IsConsumer = true;
        ConsumerCond = CondClass::UGE;
        CanMap = (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit);
      }

      if (IsConsumer) {
        if (ConsumerCond == CondClass::AL) {
          if (Op == OP_CONDJUMP) {
            ResetChain();
          }
        } else {
          const unsigned ReadFlags = FlagsForCondClassType(ConsumerCond);
          if (CanMap && (ChainActive || (LiveFlags & FLAG_NZCV) == 0) && ConsumerCount < Consumers.size()) {
            ChainActive = true;
            Consumers[ConsumerCount++] = CodeNode;
          } else {
            ResetChain();
          }
          LiveFlags |= ReadFlags;
        }
        CurWrap = PrevWrap;
        continue;
      }

      if (Op == OP_STOREAPFLG) {
        const FlagInfo Info = APFLG ? Classify<true>(IROp) : Classify<false>(IROp);
        LiveFlags = (LiveFlags & ~Info.Write()) | Info.Read();
        // StoreAPFLG preserves NZCV bits 31..28 and cannot fault.
        CurWrap = PrevWrap;
        continue;
      }

      if (OpTraits[Op] & TRAIT_FLAGS) {
        const FlagInfo Info = APFLG ? Classify<true>(IROp) : Classify<false>(IROp);
        const bool WritesOnlyPFAF = (Op == OP_STOREPF || Op == OP_STOREAF || (Op == OP_INVALIDATEFLAGS && (Info.Write() & FLAG_NZCV) == 0));
        LiveFlags = (LiveFlags & ~Info.Write()) | Info.Read();
        if (!WritesOnlyPFAF) {
          ResetChain();
        }
      } else if (ChainActive) {
        const bool SafeGuestOp = (Op == OP_GUESTOPCODE && !IROp->C<IR::IROp_GuestOpcode>()->LeaveAtOnce);
        if (!SafeGuestOp && (!IsNonFaultingForDeadStore(Op) || IR::CanFault_[Op] || IR::ImplicitFlagClobber(Op))) {
          ResetChain();
        }
      }

      CurWrap = PrevWrap;
    }

    for (uint32_t i = 0; i < DeadVInvCount; ++i) {
      Ref VInv = DeadVInvs[i];
      if (VInv->GetUses() == 0 && !(OpTraits[CurrentIR.GetOp<IR::IROp_Header>(VInv)->Op] & TRAIT_SIDE_EFFECTS)) {
        IREmit->Remove(VInv);
      }
    }
  }
}

void DeadFlagCalculationEliminination::SimplifySingleHalfVectorTests(IREmitter* IREmit, IRListView& CurrentIR, ControlFlowGraph* CFGPtr) {
  auto TryGetInlineConst = [&](OrderedNodeWrapper Wrap, uint64_t& Out) -> bool {
    if (Wrap.IsInvalid()) {
      return false;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Wrap);
    if (H->Op == OP_INLINECONSTANT) {
      Out = static_cast<uint64_t>(H->C<IROp_InlineConstant>()->Constant);
      return true;
    }
    if (H->Op == OP_CONSTANT) {
      Out = static_cast<uint64_t>(H->C<IROp_Constant>()->Constant);
      return true;
    }
    return false;
  };

  // Recursively remove only dead, pure, non-faulting vector bitwise ops from a dead test half.
  auto RemoveDeadPureVectorALU = [&](auto& Self, Ref Node) -> void {
    if (!Node || Node->GetUses() != 0) {
      return;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
    switch (H->Op) {
    case OP_VAND:
    case OP_VANDN:
    case OP_VOR:
    case OP_VXOR:
    case OP_VNOT: {
      const uint8_t NumArgs = IR::GetArgs(H->Op);
      std::array<Ref, 2> Args {};
      uint8_t ArgCount = 0;
      for (uint8_t i = 0; i < NumArgs && i < Args.size(); ++i) {
        if (!H->Args[i].IsInvalid() && !H->Args[i].IsImmediate()) {
          Args[ArgCount++] = CurrentIR.GetNode(H->Args[i]);
        }
      }
      if (ArgCount == 2 && Args[1] == Args[0]) {
        ArgCount = 1;
      }
      IREmit->Remove(Node);
      for (uint8_t i = 0; i < ArgCount; ++i) {
        Self(Self, Args[i]);
      }
      break;
    }
    default: break;
    }
  };

  auto IsFlagNDeadAfter = [&](Ref AfterNode, Ref ExitNode, const IROp_Header* ExitOp) -> bool {
    for (OrderedNodeWrapper W = AfterNode->Header.Next; !W.IsInvalid();) {
      Ref N = CurrentIR.GetNode(W);
      auto* H = CurrentIR.GetOp<IROp_Header>(N);
      if (H->Op == OP_ENDBLOCK) {
        break;
      }
      const FlagInfo Info = APFLG ? Classify<true>(H) : Classify<false>(H);
      if (Info.Read() & FLAG_N) {
        return false;
      }
      if (Info.Write() & FLAG_N) {
        return true;
      }
      if (N == ExitNode) {
        break;
      }
      W = N->Header.Next;
    }
    if (!CFGPtr || !ExitOp) {
      return false;
    }
    if (ExitOp->Op == OP_CONDJUMP) {
      const auto* CJ = ExitOp->C<IROp_CondJump>();
      const uint32_t SuccFlags = CFGPtr->Get(CurrentIR, CJ->TrueBlock)->Flags | CFGPtr->Get(CurrentIR, CJ->FalseBlock)->Flags;
      return (SuccFlags & FLAG_N) == 0;
    }
    if (ExitOp->Op == OP_JUMP) {
      return (CFGPtr->Get(CurrentIR, ExitOp->Args[0])->Flags & FLAG_N) == 0;
    }
    if (ExitOp->Op == OP_SWITCHJUMP) {
      const auto* Sw = ExitOp->C<IROp_SwitchJump>();
      uint32_t SuccFlags = CFGPtr->Get(CurrentIR, Sw->FallbackBlock)->Flags;
      for (const auto Target : CurrentIR.GetSwitchJumpTargets(Sw)) {
        SuccFlags |= CFGPtr->Get(CurrentIR, Target)->Flags;
      }
      return (SuccFlags & FLAG_N) == 0;
    }
    return false;
  };

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    if (BlockOp->ID >= BlockCandidates.size() || !(BlockCandidates[BlockOp->ID] & KIND_VECTOR_EXTRACT)) {
      continue;
    }
    if (BlockOp->Begin.IsInvalid() || BlockOp->Last.IsInvalid() || BlockOp->Begin == BlockOp->Last) {
      continue;
    }

    auto ExitIt = CurrentIR.at(BlockOp->Last);
    --ExitIt;
    auto [ExitNode, ExitOp] = ExitIt();

    for (OrderedNodeWrapper CurWrap = BlockOp->Begin; !CurWrap.IsInvalid();) {
      Ref CodeNode = CurrentIR.GetNode(CurWrap);
      const OrderedNodeWrapper NextWrap = CodeNode->Header.Next;
      const auto* IROp = CurrentIR.GetOp<IROp_Header>(CodeNode);

      if (IROp->Op == OP_ENDBLOCK) {
        break;
      }

      if (IROp->Op != OP_VEXTRACTTOGPR || CodeNode->GetUses() == 0 || CodeNode->GetUses() > 4) {
        CurWrap = NextWrap;
        continue;
      }

      const auto* Ext = IROp->C<IROp_VExtractToGPR>();
      if (Ext->Index != 0) {
        CurWrap = NextWrap;
        continue;
      }

      // Pattern 1: Self-test PTEST/VPTEST folded into cbz/cbnz:
      // CondJump(EQ/NEQ, VExtractToGPR(i16, VUMaxV(i128, i16, Src), 0), 0)
      // -> VUMaxP(i128, i32, Src, Src) + VExtractToGPR(i64, ..., 0) + CondJump(EQ/NEQ, i64, ..., 0).
      // Replaces 5-6c horizontal umaxv.8h with 2c pairwise umaxp.4s.
      if (IROp->Size == OpSize::i16Bit && CodeNode->GetUses() == 1 && ExitOp->Op == OP_CONDJUMP) {
        auto* CJ = ExitOp->CW<IROp_CondJump>();
        uint64_t ZeroVal {};
        if (!CJ->FromNZCV && (CJ->Cond == CondClass::EQ || CJ->Cond == CondClass::NEQ) && CJ->Cmp1 == CurWrap &&
            TryGetInlineConst(CJ->Cmp2, ZeroVal) && ZeroVal == 0) {
          Ref MaxNode = CurrentIR.GetNode(Ext->Vector);
          const auto* MaxOp = CurrentIR.GetOp<IROp_Header>(MaxNode);
          if (MaxNode->GetUses() == 1 && MaxOp->Op == OP_VUMAXV && MaxOp->Size == OpSize::i128Bit && MaxOp->ElementSize == OpSize::i16Bit) {
            Ref SrcNode = CurrentIR.GetNode(MaxOp->C<IROp_VUMaxV>()->Vector);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewPair = IREmit->_VUMaxP(OpSize::i128Bit, OpSize::i32Bit, SrcNode, SrcNode);
            Ref NewGPR = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, NewPair, 0);
            IREmit->ReplaceNodeArgument(ExitNode, 0, NewGPR);
            CJ->CompareSize = OpSize::i64Bit;
            IREmit->Remove(CodeNode);
            IREmit->Remove(MaxNode);
            CurWrap = NextWrap;
            continue;
          }
        }
      }

      if (IROp->Size != OpSize::i64Bit) {
        CurWrap = NextWrap;
        continue;
      }

      // Match packed 2-half reduction feeding a single 64-bit SIMD->GPR crossing:
      //   PTest/VPTEST: VExtractToGPR(i64, VCMPTST(i32, R, R), 0), R = VUMaxP(i32, P, P), P = VUMaxP(i32, Test1, Test2)
      //   VTestPS:      VExtractToGPR(i64, R, 0),                  R = VUMaxP(i32, P, P), P = VUMaxP(i32, ZfVec, CfVec)
      //   VTestPD:      VExtractToGPR(i64, R, 0),                  R = VUMaxP(i32, P, P), P = VUnZip2(i32, ZfVec, CfVec)
      enum class PackKind : uint8_t {
        None,
        PTest,
        VTestPS,
        VTestPD,
      };
      PackKind Kind = PackKind::None;
      bool IsCanonicalPTestOrVTestPS = false;
      Ref NonZeroNode = nullptr;
      Ref ReducedNode = nullptr;
      Ref PairNode = nullptr;
      Ref LowHalf = nullptr;
      Ref HighHalf = nullptr;

      Ref VecNode = CurrentIR.GetNode(Ext->Vector);
      const auto* VecOp = CurrentIR.GetOp<IROp_Header>(VecNode);
      if (VecOp->Op == OP_VCMPTST && VecOp->Size == OpSize::i128Bit && VecOp->ElementSize == OpSize::i32Bit && VecNode->GetUses() == 1) {
        const auto* CmpTst = VecOp->C<IROp_VCMPTST>();
        if (CmpTst->Vector1 == CmpTst->Vector2) {
          Ref Red = CurrentIR.GetNode(CmpTst->Vector1);
          const auto* RedOp = CurrentIR.GetOp<IROp_Header>(Red);
          if (Red->GetUses() == 2 && RedOp->Op == OP_VUMAXP && RedOp->Size == OpSize::i128Bit && RedOp->ElementSize == OpSize::i32Bit) {
            const auto* RedMax = RedOp->C<IROp_VUMaxP>();
            if (RedMax->VectorLower == RedMax->VectorUpper) {
              Ref Pair = CurrentIR.GetNode(RedMax->VectorLower);
              const auto* PairOp = CurrentIR.GetOp<IROp_Header>(Pair);
              if (Pair->GetUses() == 2 && PairOp->Op == OP_VUMAXP && PairOp->Size == OpSize::i128Bit && PairOp->ElementSize == OpSize::i32Bit) {
                const auto* PairMax = PairOp->C<IROp_VUMaxP>();
                if (PairMax->VectorLower != PairMax->VectorUpper) {
                  Kind = PackKind::PTest;
                  NonZeroNode = VecNode;
                  ReducedNode = Red;
                  PairNode = Pair;
                  LowHalf = CurrentIR.GetNode(PairMax->VectorLower);
                  HighHalf = CurrentIR.GetNode(PairMax->VectorUpper);
                }
              }
            }
          }
        }
      } else if (VecOp->Op == OP_VUMAXP && VecOp->Size == OpSize::i128Bit && VecOp->ElementSize == OpSize::i32Bit && VecNode->GetUses() == 1) {
        const auto* RedMax = VecOp->C<IROp_VUMaxP>();
        if (RedMax->VectorLower == RedMax->VectorUpper) {
          Ref Pair = CurrentIR.GetNode(RedMax->VectorLower);
          const auto* PairOp = CurrentIR.GetOp<IROp_Header>(Pair);
          if (Pair->GetUses() == 2 && PairOp->Size == OpSize::i128Bit && PairOp->ElementSize == OpSize::i32Bit) {
            if (PairOp->Op == OP_VUMAXP) {
              const auto* PairMax = PairOp->C<IROp_VUMaxP>();
              if (PairMax->VectorLower != PairMax->VectorUpper) {
                Kind = PackKind::VTestPS;
                IsCanonicalPTestOrVTestPS = true;
                ReducedNode = VecNode;
                PairNode = Pair;
                LowHalf = CurrentIR.GetNode(PairMax->VectorLower);
                HighHalf = CurrentIR.GetNode(PairMax->VectorUpper);
              }
            } else if (PairOp->Op == OP_VUNZIP2) {
              const auto* PairUzp = PairOp->C<IROp_VUnZip2>();
              if (PairUzp->VectorLower != PairUzp->VectorUpper) {
                Kind = PackKind::VTestPD;
                ReducedNode = VecNode;
                PairNode = Pair;
                LowHalf = CurrentIR.GetNode(PairUzp->VectorLower);
                HighHalf = CurrentIR.GetNode(PairUzp->VectorUpper);
              }
            }
          }
        }
      }

      if (Kind == PackKind::None) {
        CurWrap = NextWrap;
        continue;
      }

      // Classify every use of CodeNode (`Both`) in this block to verify strictly one half is live.
      struct MatchedUse {
        enum class UseKind : uint8_t {
          CondJumpBit,
          TestNZ,
          RmifC,
          BfeC,
        };
        Ref Node;
        UseKind Kind;
      };
      std::array<MatchedUse, 4> Users {};
      uint32_t UserCount = 0;
      uint32_t TotalMatchedUses = 0;
      bool UsesLow = false;
      bool UsesHigh = false;
      bool MatchedPTestLow = false;
      bool MatchedVTestLow = false;
      bool HasUnmatched = false;

      const uint32_t ExpectedLowBit = (Kind == PackKind::PTest) ? 0U : 31U;
      const uint64_t ExpectedLowMask = 1ULL << ExpectedLowBit;
      const OpSize ExpectedTestSize = (Kind == PackKind::PTest) ? OpSize::i32Bit : OpSize::i64Bit;

      for (OrderedNodeWrapper W = NextWrap; !W.IsInvalid();) {
        Ref UNode = CurrentIR.GetNode(W);
        const auto* UOp = CurrentIR.GetOp<IROp_Header>(UNode);
        if (UOp->Op == OP_ENDBLOCK) {
          break;
        }
        const uint8_t NumArgs = IR::GetArgs(UOp->Op);
        uint32_t RefCount = 0;
        for (uint8_t i = 0; i < NumArgs; ++i) {
          if (UOp->Args[i] == CurWrap) {
            ++RefCount;
          }
        }
        if (RefCount > 0) {
          bool Matched = false;
          if (RefCount == 1 && UserCount < Users.size()) {
            if (UOp->Op == OP_CONDJUMP) {
              const auto* CJ = UOp->C<IROp_CondJump>();
              uint64_t Bit {};
              if (!CJ->FromNZCV && (CJ->Cond == CondClass::TSTZ || CJ->Cond == CondClass::TSTNZ) && CJ->Cmp1 == CurWrap &&
                  TryGetInlineConst(CJ->Cmp2, Bit)) {
                if (Bit == ExpectedLowBit) {
                  UsesLow = true;
                  if (IsCanonicalPTestOrVTestPS) {
                    MatchedVTestLow = true;
                  }
                  Users[UserCount++] = {UNode, MatchedUse::UseKind::CondJumpBit};
                  Matched = true;
                } else if (IsCanonicalPTestOrVTestPS && Bit == 0) {
                  UsesLow = true;
                  MatchedPTestLow = true;
                  Users[UserCount++] = {UNode, MatchedUse::UseKind::CondJumpBit};
                  Matched = true;
                } else if (Bit == 63) {
                  UsesHigh = true;
                  Users[UserCount++] = {UNode, MatchedUse::UseKind::CondJumpBit};
                  Matched = true;
                }
              }
            } else if (UOp->Op == OP_TESTNZ && UOp->Size == ExpectedTestSize) {
              uint64_t MaskVal {};
              const bool Arg0IsBoth = UOp->Args[0] == CurWrap && TryGetInlineConst(UOp->Args[1], MaskVal) && MaskVal == ExpectedLowMask;
              const bool Arg1IsBoth = UOp->Args[1] == CurWrap && TryGetInlineConst(UOp->Args[0], MaskVal) && MaskVal == ExpectedLowMask;
              if (Arg0IsBoth || Arg1IsBoth) {
                UsesLow = true;
                if (IsCanonicalPTestOrVTestPS) {
                  MatchedVTestLow = true;
                }
                Users[UserCount++] = {UNode, MatchedUse::UseKind::TestNZ};
                Matched = true;
              }
            } else if (IsCanonicalPTestOrVTestPS && UOp->Op == OP_TESTNZ && UOp->Size == OpSize::i32Bit) {
              uint64_t MaskVal {};
              const bool Arg0IsBoth = UOp->Args[0] == CurWrap && TryGetInlineConst(UOp->Args[1], MaskVal) && MaskVal == 1ULL;
              const bool Arg1IsBoth = UOp->Args[1] == CurWrap && TryGetInlineConst(UOp->Args[0], MaskVal) && MaskVal == 1ULL;
              if (Arg0IsBoth || Arg1IsBoth) {
                UsesLow = true;
                MatchedPTestLow = true;
                Users[UserCount++] = {UNode, MatchedUse::UseKind::TestNZ};
                Matched = true;
              }
            } else if (UOp->Op == OP_RMIFNZCV) {
              const auto* Rmif = UOp->C<IROp_RmifNZCV>();
              if (Rmif->Src == CurWrap && Rmif->Rotate == 62 && Rmif->Mask == FLAG_C) {
                UsesHigh = true;
                Users[UserCount++] = {UNode, MatchedUse::UseKind::RmifC};
                Matched = true;
              }
            } else if (UOp->Op == OP_BFE) {
              const auto* Bfe = UOp->C<IROp_Bfe>();
              if (Bfe->Src == CurWrap && Bfe->Width == 1 && Bfe->lsb == 63) {
                UsesHigh = true;
                Users[UserCount++] = {UNode, MatchedUse::UseKind::BfeC};
                Matched = true;
              }
            }
          }

          if (!Matched) {
            HasUnmatched = true;
            break;
          }
          TotalMatchedUses += RefCount;
        }
        W = UNode->Header.Next;
      }

      if (HasUnmatched || (MatchedPTestLow && MatchedVTestLow) || TotalMatchedUses != CodeNode->GetUses() || TotalMatchedUses == 0 ||
          (UsesLow == UsesHigh)) {
        CurWrap = NextWrap;
        continue;
      }

      if (MatchedPTestLow) {
        Kind = PackKind::PTest;
      }

      Ref LiveHalf = UsesLow ? LowHalf : HighHalf;
      Ref DeadHalf = UsesLow ? HighHalf : LowHalf;

      if (Kind == PackKind::PTest) {
        if (UserCount == 1 && Users[0].Kind == MatchedUse::UseKind::CondJumpBit) {
          // Single branch on ZF or CF: umaxp.4s + mov x + cbz/cbnz x.
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewPair = IREmit->_VUMaxP(OpSize::i128Bit, OpSize::i32Bit, LiveHalf, LiveHalf);
          Ref NewGPR = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, NewPair, 0);
          Ref ZeroConst = IREmit->_InlineConstant(0);
          auto* CJ = CurrentIR.GetOp<IROp_Header>(Users[0].Node)->CW<IROp_CondJump>();
          IREmit->ReplaceNodeArgument(Users[0].Node, 0, NewGPR);
          IREmit->ReplaceNodeArgument(Users[0].Node, 1, ZeroConst);
          CJ->Cond = (CJ->Cond == CondClass::TSTZ) ? CondClass::EQ : CondClass::NEQ;
          CJ->CompareSize = OpSize::i64Bit;
        } else if (UsesLow && UserCount == 1 && Users[0].Kind == MatchedUse::UseKind::TestNZ) {
          // Only ZF is live in NZCV (e.g. ptest; setz). Preserve SF=0 unless FLAG_N is proven dead.
          const bool FlagNDead = IsFlagNDeadAfter(Users[0].Node, ExitNode, ExitOp);
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewGPR {};
          OpSize NewTestSize {};
          if (FlagNDead) {
            Ref NewPair = IREmit->_VUMaxP(OpSize::i128Bit, OpSize::i32Bit, LiveHalf, LiveHalf);
            NewGPR = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, NewPair, 0);
            NewTestSize = OpSize::i64Bit;
          } else {
            Ref Max = IREmit->_VUMaxV(OpSize::i128Bit, OpSize::i16Bit, LiveHalf);
            NewGPR = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i16Bit, Max, 0);
            NewTestSize = OpSize::i32Bit;
          }
          auto* TestOp = CurrentIR.GetOp<IROp_Header>(Users[0].Node);
          TestOp->Size = NewTestSize;
          IREmit->ReplaceNodeArgument(Users[0].Node, 0, NewGPR);
          IREmit->ReplaceNodeArgument(Users[0].Node, 1, NewGPR);
        } else if (UsesHigh) {
          // Only CF is live in NZCV (e.g. ptest; setc): umaxv.4s + cmtst + mov w, remap bit 63 -> 31.
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Max = IREmit->_VUMaxV(OpSize::i128Bit, OpSize::i32Bit, LiveHalf);
          Ref NZ = IREmit->_VCMPTST(OpSize::i128Bit, OpSize::i32Bit, Max, Max);
          Ref NewGPR = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i32Bit, NZ, 0);
          for (uint32_t i = 0; i < UserCount; ++i) {
            Ref UNode = Users[i].Node;
            auto* UOp = CurrentIR.GetOp<IROp_Header>(UNode);
            if (Users[i].Kind == MatchedUse::UseKind::RmifC) {
              UOp->CW<IROp_RmifNZCV>()->Rotate = 30;
              IREmit->ReplaceNodeArgument(UNode, 0, NewGPR);
            } else if (Users[i].Kind == MatchedUse::UseKind::BfeC) {
              UOp->CW<IROp_Bfe>()->lsb = 31;
              IREmit->ReplaceNodeArgument(UNode, 0, NewGPR);
            } else if (Users[i].Kind == MatchedUse::UseKind::CondJumpBit) {
              IREmit->SetWriteCursorBefore(UNode);
              Ref Bit31 = IREmit->_InlineConstant(31);
              IREmit->ReplaceNodeArgument(UNode, 0, NewGPR);
              IREmit->ReplaceNodeArgument(UNode, 1, Bit31);
            }
          }
        } else {
          CurWrap = NextWrap;
          continue;
        }
      } else {
        // VTestPS / VTestPD: reduce LiveHalf alone to a 32-bit GPR with sign bit in bit 31 and bits [63:32] == 0.
        IREmit->SetWriteCursorBefore(CodeNode);
        Ref Max {};
        if (Kind == PackKind::VTestPS) {
          Max = IREmit->_VUMaxV(OpSize::i128Bit, OpSize::i32Bit, LiveHalf);
        } else {
          Ref Hi32 = IREmit->_VUnZip2(OpSize::i128Bit, OpSize::i32Bit, LiveHalf, LiveHalf);
          Max = IREmit->_VUMaxP(OpSize::i64Bit, OpSize::i32Bit, Hi32, Hi32);
        }
        Ref NewGPR = IREmit->_VExtractToGPR(OpSize::i128Bit, OpSize::i32Bit, Max, 0);

        for (uint32_t i = 0; i < UserCount; ++i) {
          Ref UNode = Users[i].Node;
          auto* UOp = CurrentIR.GetOp<IROp_Header>(UNode);
          switch (Users[i].Kind) {
          case MatchedUse::UseKind::CondJumpBit: {
            IREmit->ReplaceNodeArgument(UNode, 0, NewGPR);
            if (UsesHigh) {
              IREmit->SetWriteCursorBefore(UNode);
              Ref Bit31 = IREmit->_InlineConstant(31);
              IREmit->ReplaceNodeArgument(UNode, 1, Bit31);
            }
            break;
          }
          case MatchedUse::UseKind::TestNZ: {
            const uint8_t ArgIdx = (UOp->Args[0] == CurWrap) ? 0 : 1;
            IREmit->ReplaceNodeArgument(UNode, ArgIdx, NewGPR);
            break;
          }
          case MatchedUse::UseKind::RmifC: {
            UOp->CW<IROp_RmifNZCV>()->Rotate = 30;
            IREmit->ReplaceNodeArgument(UNode, 0, NewGPR);
            break;
          }
          case MatchedUse::UseKind::BfeC: {
            UOp->CW<IROp_Bfe>()->lsb = 31;
            IREmit->ReplaceNodeArgument(UNode, 0, NewGPR);
            break;
          }
          }
        }
      }

      IREmit->Remove(CodeNode);
      if (NonZeroNode) {
        IREmit->Remove(NonZeroNode);
      }
      IREmit->Remove(ReducedNode);
      IREmit->Remove(PairNode);
      RemoveDeadPureVectorALU(RemoveDeadPureVectorALU, DeadHalf);

      CurWrap = NextWrap;
    }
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
    const BlockKinds BlockKind = BlockCandidates[BlockIROp->ID];
    if (!(BlockKind & FOLD_CSSC)) {
      continue;
    }

    // Step 1: Backward flag-liveness scan to identify OP_NZCVSELECT nodes whose
    // host flags are completely dead after the select. Skip when only OP_SELECT
    // is present in this block.
    bool HasCandidate = (BlockKind & KIND_SELECT) != 0;
    if (BlockKind & Wanted(KIND_NZCV_SELECT)) {
      auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
      auto CodeLast = CurrentIR.at(BlockIROp->Last);
      --CodeLast;

      uint32_t FlagsRead = FLAG_ALL;
      auto [ExitNode, ExitOp] = CodeLast();
      if (ExitOp->Op == IR::OP_CONDJUMP) {
        auto Op = ExitOp->C<IR::IROp_CondJump>();
        FlagsRead = CFG.Get(CurrentIR, Op->TrueBlock)->Flags | CFG.Get(CurrentIR, Op->FalseBlock)->Flags;
      } else if (ExitOp->Op == IR::OP_JUMP) {
        FlagsRead = CFG.Get(CurrentIR, ExitOp->Args[0])->Flags;
      } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
        auto Op = ExitOp->C<IR::IROp_SwitchJump>();
        FlagsRead = CFG.Get(CurrentIR, Op->FallbackBlock)->Flags;
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(Op)) {
          FlagsRead |= CFG.Get(CurrentIR, Target)->Flags;
        }
      }

      auto Scan = CodeLast;
      while (true) {
        auto [CodeNode, IROp] = Scan();
        if (IROp->Op == OP_NZCVSELECT) {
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
    }

    if (!HasCandidate) {
      continue;
    }

    // Step 2: Forward pass tracking canonical GPRFixed values and the latest
    // untouched flag producer within this block. Validity bitmasks avoid
    // zeroing seven 32-entry arrays on every side-effecting instruction.
    uint32_t ValidRegValue = 0;
    uint32_t ValidRegStore = 0;
    uint32_t ValidRegPrevStore = 0;
    std::array<Ref, 32> RegValue;
    std::array<Ref, 32> RegStore;
    std::array<uint32_t, 32> RegStoreReads;
    std::array<Ref, 32> RegStoreLastRead;
    std::array<Ref, 32> RegPrevStore;
    std::array<uint32_t, 32> RegPrevStoreReads;
    std::array<Ref, 32> RegPrevStoreLastRead;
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
          const uint8_t R = LoadOp->Reg;
          const uint32_t Bit = 1U << R;
          CSSCScratch.CanonStamp[ID] = Gen;
          if (ValidRegValue & Bit) {
            CSSCScratch.CanonOf[ID] = RegValue[R];
          } else {
            ValidRegValue |= Bit;
            RegValue[R] = CodeNode;
            CSSCScratch.CanonOf[ID] = CodeNode;
          }
          if (ValidRegStore & Bit) {
            ++RegStoreReads[R];
            RegStoreLastRead[R] = CodeNode;
          }
        }
        continue;
      }

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if ((Phys.AsRegClass() == RegClass::GPRFixed || Phys.AsRegClass() == RegClass::GPR) && Phys.Reg < 32) {
          const uint8_t R = Phys.Reg;
          const uint32_t Bit = 1U << R;
          Ref Stored = CurrentIR.GetNode(IROp->Args[0]);
          ValidRegValue |= Bit;
          RegValue[R] = LookupCanon(Stored);
          if (ValidRegStore & Bit) {
            ValidRegPrevStore |= Bit;
            RegPrevStore[R] = RegStore[R];
            RegPrevStoreReads[R] = RegStoreReads[R];
            RegPrevStoreLastRead[R] = RegStoreLastRead[R];
          } else {
            ValidRegPrevStore &= ~Bit;
          }
          ValidRegStore |= Bit;
          RegStore[R] = CodeNode;
          RegStoreReads[R] = 0;
          RegStoreLastRead[R] = nullptr;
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
                  const uint32_t Bit = 1U << R;
                  Ref St1 = (ValidRegStore & Bit) ? RegStore[R] : nullptr;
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
                      if (Ref St0 = (ValidRegPrevStore & Bit) ? RegPrevStore[R] : nullptr;
                          St0 && RegPrevStoreReads[R] == 1 && RegPrevStoreLastRead[R] == NegSrc) {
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

                    ValidRegStore &= ~Bit;
                    ValidRegPrevStore &= ~Bit;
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
        ValidRegValue = 0;
        ValidRegStore = 0;
        ValidRegPrevStore = 0;
      }
    }
  }
}

void DeadFlagCalculationEliminination::EliminateRedundantMaskShifts(IREmitter* IREmit, IRListView& CurrentIR,
                                                                    const ControlFlowGraph* CFG) {
  auto LaneMaskForElem = [](OpSize ElemSize) -> uint8_t {
    switch (ElemSize) {
    case OpSize::i8Bit: return 0x1;
    case OpSize::i16Bit: return 0x3;
    case OpSize::i32Bit: return 0x7;
    case OpSize::i64Bit: return 0xF;
    default: return 0;
    }
  };
  auto RequiredBitForElem = [](OpSize ElemSize) -> uint8_t {
    switch (ElemSize) {
    case OpSize::i8Bit: return 0x1;
    case OpSize::i16Bit: return 0x2;
    case OpSize::i32Bit: return 0x4;
    case OpSize::i64Bit: return 0x8;
    default: return 0;
    }
  };
  auto IsSignExtendMaskShift = [](const IROp_Header* IROp) -> bool {
    if (IROp->Op != OP_VSSHRI || IROp->Size != OpSize::i128Bit) {
      return false;
    }
    const uint32_t Bits = IR::OpSizeAsBits(IROp->ElementSize);
    return (Bits == 8 || Bits == 16 || Bits == 32 || Bits == 64) && IROp->C<IROp_VSShrI>()->BitShift == Bits - 1;
  };

  bool HasSignExtShift = false;
  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & KIND_VECTOR_SSHR)) {
      continue;
    }
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      if (IsSignExtendMaskShift(IROp)) {
        HasSignExtShift = true;
        break;
      }
    }
    if (HasSignExtShift) {
      break;
    }
  }
  if (!HasSignExtShift) {
    return;
  }

  using MaskRegs = std::array<uint8_t, 32>;
  auto IsFPRClass = [](RegClass Class) {
    return Class == RegClass::FPR || Class == RegClass::FPRFixed;
  };
  auto IsZeroVectorOp = [](const IROp_Header* H) -> bool {
    if (H->Op == OP_LOADNAMEDVECTORCONSTANT) {
      return H->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
    }
    if (H->Op == OP_VECTORIMM) {
      return H->C<IROp_VectorImm>()->Immediate == 0;
    }
    return false;
  };
  auto ComputeMask = [&](const IROp_Header* IROp, const fextl::vector<uint8_t>& ValMask, const MaskRegs& Regs) -> uint8_t {
    const IROps Op = IROp->Op;
    if (Op == OP_LOADREGISTER) {
      const auto* LoadOp = IROp->C<IROp_LoadRegister>();
      if (IsFPRClass(LoadOp->Class) && LoadOp->Reg < 32 && IROp->Size == OpSize::i128Bit) {
        return Regs[LoadOp->Reg];
      }
      return 0;
    }
    if (IROp->Size != OpSize::i128Bit) {
      return 0;
    }
    if (IsZeroVectorOp(IROp)) {
      return 0xF;
    }
    switch (Op) {
    case OP_VCMPEQ:
    case OP_VCMPGT:
    case OP_VUCMPGT:
    case OP_VCMPEQZ:
    case OP_VCMPGTZ:
    case OP_VCMPLTZ:
    case OP_VFCMPEQ:
    case OP_VFCMPNEQ:
    case OP_VFCMPLT:
    case OP_VFCMPGT:
    case OP_VFCMPLE:
    case OP_VFCMPORD:
    case OP_VFCMPUNO: return LaneMaskForElem(IROp->ElementSize);
    case OP_VSSHRI: return IsSignExtendMaskShift(IROp) ? LaneMaskForElem(IROp->ElementSize) : 0;
    case OP_VNOT: {
      const uint32_t A = IROp->Args[0].ID().Value;
      return A < ValMask.size() ? ValMask[A] : 0;
    }
    case OP_VAND:
    case OP_VANDN:
    case OP_VOR:
    case OP_VXOR: {
      if (Op == OP_VXOR && IROp->Args[0] == IROp->Args[1]) {
        return 0xF;
      }
      const uint32_t A = IROp->Args[0].ID().Value;
      const uint32_t B = IROp->Args[1].ID().Value;
      return (A < ValMask.size() ? ValMask[A] : 0) & (B < ValMask.size() ? ValMask[B] : 0);
    }
    case OP_VBSL: {
      const uint32_t A = IROp->Args[0].ID().Value;
      const uint32_t B = IROp->Args[1].ID().Value;
      const uint32_t C = IROp->Args[2].ID().Value;
      return (A < ValMask.size() ? ValMask[A] : 0) & (B < ValMask.size() ? ValMask[B] : 0) & (C < ValMask.size() ? ValMask[C] : 0);
    }
    default: return 0;
    }
  };

  const uint32_t SSACount = CurrentIR.GetSSACount();
  fextl::vector<uint8_t> ValMask(SSACount, 0);
  fextl::vector<MaskRegs> In;
  fextl::vector<MaskRegs> Out;

  if (CFG) {
    const uint32_t BlockCount = CFG->BlockMap.size();
    MaskRegs AllMasks;
    AllMasks.fill(0xF);
    In.assign(BlockCount, AllMasks);
    Out.assign(BlockCount, AllMasks);
    for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
      const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
      if (BlockOp->ID == 0 || BlockOp->EntryPoint || CFG->BlockMap[BlockOp->ID].PredCount == 0) {
        In[BlockOp->ID].fill(0);
      }
    }

    constexpr uint32_t MaxRounds = 8;
    bool Changed = true;
    for (uint32_t Round = 0; Changed && Round < MaxRounds; ++Round) {
      Changed = false;
      for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
        const uint32_t ID = BlockHeader->C<IROp_CodeBlock>()->ID;
        MaskRegs Regs = In[ID];
        CFG->ForEachPredecessor(&CFG->BlockMap[ID], [&](uint32_t Pred) {
          for (size_t r = 0; r < 32; ++r) {
            Regs[r] &= Out[Pred][r];
          }
        });
        if (Round != 0 && Regs == In[ID]) {
          continue;
        }
        In[ID] = Regs;

        for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
          const uint32_t NodeID = CurrentIR.GetID(CodeNode).Value;
          if (IROp->Op == OP_STOREREGISTER) {
            const auto Phys = PhysicalRegister(CodeNode);
            if (IsFPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
              const uint32_t ValID = IROp->Args[0].ID().Value;
              Regs[Phys.Reg] = (IROp->Size == OpSize::i128Bit && ValID < ValMask.size()) ? ValMask[ValID] : 0;
            }
          } else if (!PreservesFPRRegs(IROp->Op)) {
            Regs.fill(0);
          } else if (NodeID < ValMask.size()) {
            ValMask[NodeID] = ComputeMask(IROp, ValMask, Regs);
          }
        }

        if (Regs != Out[ID]) {
          Out[ID] = Regs;
          Changed = true;
        }
      }
    }
    if (Changed) {
      // Did not converge within MaxRounds: conservatively reset entry states to 0.
      for (auto& R : In) {
        R.fill(0);
      }
    }
  }

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    const uint32_t BlockID = BlockHeader->C<IROp_CodeBlock>()->ID;
    if (!(BlockCandidates[BlockID] & KIND_VECTOR_SSHR)) {
      continue;
    }

    MaskRegs Regs {};
    if (CFG) {
      Regs = In[BlockID];
    }

    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;

      const uint32_t NodeID = CurrentIR.GetID(CodeNode).Value;
      if (IROp->Op == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsFPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          const uint32_t ValID = IROp->Args[0].ID().Value;
          Regs[Phys.Reg] = (IROp->Size == OpSize::i128Bit && ValID < ValMask.size()) ? ValMask[ValID] : 0;
        }
        continue;
      }
      if (!PreservesFPRRegs(IROp->Op)) {
        Regs.fill(0);
        continue;
      }

      if (IsSignExtendMaskShift(IROp)) {
        const OrderedNodeWrapper SrcWrap = IROp->Args[0];
        const uint32_t SrcID = SrcWrap.ID().Value;
        const uint8_t Need = RequiredBitForElem(IROp->ElementSize);
        if (SrcID < ValMask.size() && (ValMask[SrcID] & Need) != 0) {
          Ref SrcNode = CurrentIR.GetNode(SrcWrap);
          if (CurrentIR.GetOp<IROp_Header>(SrcNode)->Size == OpSize::i128Bit) {
            IREmit->ReplaceUsesWithAfter(CodeNode, SrcNode, CurrentIR.at(CodeNode));
            IREmit->Remove(CodeNode);
            continue;
          }
        }
      }

      if (NodeID < ValMask.size()) {
        ValMask[NodeID] = ComputeMask(IROp, ValMask, Regs);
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
    VecScratch.DeadZeroReadStore.resize(OrigSSACount, nullptr);
    VecScratch.DeadZeroReadStoreGen.resize(OrigSSACount, 0);
    VecScratch.CanonOf.resize(OrigSSACount, nullptr);
    VecScratch.LoadVal.resize(OrigSSACount, nullptr);
    VecScratch.LoadStore.resize(OrigSSACount, nullptr);
    VecScratch.LoadWriteCount.resize(OrigSSACount, 0);
  }
  if (VecScratch.RemovedStamp.size() < OrigSSACount) {
    VecScratch.RemovedStamp.resize(OrigSSACount, 0);
  }

  constexpr uint32_t AvxHighStart = offsetof(Core::CPUState, avx_high);
  constexpr uint32_t AvxHighEnd = AvxHighStart + sizeof(Core::CPUState::avx_high);

  auto IsAvxHighOffset = [](uint32_t Offset, uint32_t Bytes) -> bool {
    return Offset >= AvxHighStart && Offset < AvxHighEnd && Bytes <= AvxHighEnd - Offset;
  };

  auto GetAvxHighSlot = [](uint32_t Offset, OpSize Size, RegClass Class) -> uint32_t {
    if (Size == OpSize::i128Bit && (Class == RegClass::FPR || Class == RegClass::FPRFixed) && Offset >= AvxHighStart &&
        Offset + 16U <= AvxHighEnd && ((Offset - AvxHighStart) % 16U) == 0) {
      return 32U + (Offset - AvxHighStart) / 16U;
    }
    return 48U;
  };

  auto AvxHighOverlapMask = [](uint32_t Offset, uint32_t Bytes) -> uint64_t {
    if (Bytes == 0 || Offset >= AvxHighEnd || Offset + Bytes <= AvxHighStart) {
      return 0;
    }
    const uint32_t Start = Offset > AvxHighStart ? (Offset - AvxHighStart) / 16U : 0U;
    const uint32_t End = std::min<uint32_t>(16U, (Offset + Bytes - AvxHighStart + 15U) / 16U);
    uint64_t Mask = 0;
    for (uint32_t s = Start; s < End; ++s) {
      Mask |= 1ULL << (32U + s);
    }
    return Mask;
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
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_SUBWITHFLAGS:
    case OP_ADDWITHFLAGS:
    case OP_ANDWITHFLAGS:
    case OP_ANDNWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_VSTRINGEQUALANY:
    case OP_VSTRINGRANGES: return true;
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
      std::fill(VecScratch.DeadZeroReadStoreGen.begin(), VecScratch.DeadZeroReadStoreGen.end(), 0);
      VecScratch.Gen = 1;
    }
    const uint32_t Gen = VecScratch.Gen;

    // Step 1: Backward scan to check if this block has any vector candidates
    // and to mark FPR StoreRegister / avx_high StoreContext nodes that are overwritten
    // before any fault or block exit along with their exact intra-block read count.
    bool HasCandidate = false;
    bool HasMultiply = false;
    bool HasIntAddSub = false;
    bool HasAnyIntAddSub = false;
    bool HasNotConsumer = false;
    bool HasVAndnConsumer = false;
    bool HasZeroCmpConsumer = false;
    bool HasDup0Consumer = false;
    bool HasDup64Consumer = false;
    bool HasScalarUnaryForDup = false;
    bool HasExtractConsumer = false;
    uint32_t NumHalfZips = 0;
    bool HasWordZip = false;
    uint64_t KilledMask = 0;
    std::array<OpSize, 48> KilledSize {};
    std::array<uint32_t, 48> ReadsAfter {};

    auto RecordDeadZeroReadStore = [&](OrderedNodeWrapper ValWrap, Ref StoreNode) {
      if (ValWrap.IsInvalid() || ValWrap.IsImmediate()) {
        return;
      }
      const uint32_t ValID = ValWrap.ID().Value;
      if (ValID >= OrigSSACount) {
        return;
      }
      if (VecScratch.DeadZeroReadStoreGen[ValID] != Gen) {
        VecScratch.DeadZeroReadStoreGen[ValID] = Gen;
        VecScratch.DeadZeroReadStore[ValID] = StoreNode;
      } else {
        VecScratch.DeadZeroReadStore[ValID] = nullptr;
      }
    };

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
          (HasIntAddSub && (OpCode == OP_VMUL || OpCode == OP_VMULELEMENT || OpCode == OP_VSMULL2)) ||
          (HasAnyIntAddSub && IsZeroVectorProducer(IROp)) || (HasNotConsumer && (OpCode == OP_VNOT || OpCode == OP_VCMPEQZ)) ||
          (HasVAndnConsumer && OpCode == OP_VCMPEQ) || (HasZeroCmpConsumer && IsZeroVectorProducer(IROp)) ||
          (HasScalarUnaryForDup && OpCode == OP_VDUPELEMENT) || (HasExtractConsumer && OpCode == OP_VINSELEMENT) ||
          (HasDup64Consumer && (OpCode == OP_VEXTR || OpCode == OP_VZIP || OpCode == OP_VZIP2))) {
        HasCandidate = true;
      }
      HasScalarUnaryForDup |= HasDup0Consumer &&
                              (OpCode == OP_VFRSQRTSCALARINSERT || OpCode == OP_VFRECPSCALARINSERT || OpCode == OP_VFSQRTSCALARINSERT);
      HasDup0Consumer |= OpCode == OP_VDUPELEMENT && IROp->Size == OpSize::i128Bit && IROp->C<IROp_VDupElement>()->Index == 0;
      HasDup64Consumer |= OpCode == OP_VDUPELEMENT && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i64Bit;
      HasExtractConsumer |= OpCode == OP_VEXTRACTTOGPR && IROp->Size == OpSize::i128Bit;
      NumHalfZips += (OpCode == OP_VZIP || OpCode == OP_VZIP2) && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i16Bit;
      HasCandidate |= NumHalfZips != 0 && (OpCode == OP_VSMULH || OpCode == OP_VUMULH);
      HasCandidate |= NumHalfZips >= 5;
      HasCandidate |= HasWordZip && (OpCode == OP_VUMULL || OpCode == OP_VSMULL);
      HasWordZip |= OpCode == OP_VZIP && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit;
      HasMultiply |=
        OpCode == OP_VFMUL || OpCode == OP_VFMLA || OpCode == OP_VFNMLA || OpCode == OP_VFMLS || OpCode == OP_VFNMLS || OpCode == OP_VMUL;
      HasIntAddSub |= (OpCode == OP_VADD || OpCode == OP_VSUB) && IROp->Size == OpSize::i128Bit &&
                      (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit);
      HasAnyIntAddSub |= (OpCode == OP_VADD || OpCode == OP_VSUB) && IROp->Size == OpSize::i128Bit &&
                         (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit ||
                          IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit);
      HasNotConsumer |= OpCode == OP_VAND || OpCode == OP_VOR || OpCode == OP_VBSL || OpCode == OP_VNOT || OpCode == OP_VANDN;
      HasVAndnConsumer |= OpCode == OP_VANDN && IROp->Size == OpSize::i128Bit;
      HasZeroCmpConsumer |= (OpCode == OP_VCMPEQ || OpCode == OP_VCMPGT) && IROp->Size == OpSize::i128Bit;

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if ((Phys.AsRegClass() == RegClass::FPRFixed || Phys.AsRegClass() == RegClass::FPR) && Phys.Reg < 32) {
          const bool Killed = (KilledMask & (1ULL << Phys.Reg)) != 0 && IROp->Size <= KilledSize[Phys.Reg];
          const uint32_t Reads = ReadsAfter[Phys.Reg];
          if (ID < OrigSSACount) {
            VecScratch.StoreKilled[ID] = Killed ? 1 : 0;
            VecScratch.StoreReads[ID] = Reads;
          }
          if (Killed && Reads == 0) {
            RecordDeadZeroReadStore(IROp->Args[0], CodeNode);
          }
          KilledMask |= (1ULL << Phys.Reg);
          KilledSize[Phys.Reg] = IROp->Size;
          ReadsAfter[Phys.Reg] = 0;
        }
      } else if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if ((LoadOp->Class == RegClass::FPRFixed || LoadOp->Class == RegClass::FPR) && LoadOp->Reg < 32) {
          ++ReadsAfter[LoadOp->Reg];
        }
      } else if (OpCode == OP_STORECONTEXT) {
        const auto* CtxOp = IROp->C<IROp_StoreContext>();
        const uint32_t Slot = GetAvxHighSlot(CtxOp->Offset, IROp->Size, CtxOp->Class);
        if (Slot < 48) {
          const bool Killed = (KilledMask & (1ULL << Slot)) != 0 && IROp->Size <= KilledSize[Slot];
          const uint32_t Reads = ReadsAfter[Slot];
          if (ID < OrigSSACount) {
            VecScratch.StoreKilled[ID] = Killed ? 1 : 0;
            VecScratch.StoreReads[ID] = Reads;
          }
          if (Killed && Reads == 0) {
            RecordDeadZeroReadStore(CtxOp->Value, CodeNode);
          }
          KilledMask |= (1ULL << Slot);
          KilledSize[Slot] = IROp->Size;
          ReadsAfter[Slot] = 0;
        } else if (IsSafeIntervening(IROp)) {
          KilledMask &= ~AvxHighOverlapMask(CtxOp->Offset, IR::OpSizeAsBits(IROp->Size) / 8);
        } else {
          KilledMask = 0;
          ReadsAfter.fill(0);
        }
      } else if (OpCode == OP_STORECONTEXTPAIR) {
        const auto* CtxOp = IROp->C<IROp_StoreContextPair>();
        const uint32_t Bytes = 2U * (IR::OpSizeAsBits(IROp->Size) / 8U);
        if (IsAvxHighOffset(CtxOp->Offset, Bytes)) {
          if (((CtxOp->Offset - AvxHighStart) % 16U) == 0 && (Bytes % 16U) == 0) {
            const uint32_t First = 32U + (CtxOp->Offset - AvxHighStart) / 16U;
            const uint32_t Count = Bytes / 16U;
            for (uint32_t s = First; s < First + Count && s < 48U; ++s) {
              KilledMask |= (1ULL << s);
              KilledSize[s] = OpSize::i128Bit;
              ReadsAfter[s] = 0;
            }
          } else {
            KilledMask &= ~AvxHighOverlapMask(CtxOp->Offset, Bytes);
          }
        } else {
          KilledMask = 0;
          ReadsAfter.fill(0);
        }
      } else if (OpCode == OP_LOADCONTEXT) {
        const auto* LoadOp = IROp->C<IROp_LoadContext>();
        const uint32_t Slot = GetAvxHighSlot(LoadOp->Offset, IROp->Size, LoadOp->Class);
        if (Slot < 48) {
          ++ReadsAfter[Slot];
        } else {
          uint64_t Overlap = AvxHighOverlapMask(LoadOp->Offset, IR::OpSizeAsBits(IROp->Size) / 8);
          while (Overlap) {
            const uint32_t s = std::countr_zero(Overlap);
            ReadsAfter[s] += 2;
            Overlap &= Overlap - 1;
          }
        }
      } else if (OpCode == OP_LOADCONTEXTPAIR) {
        const auto* LoadOp = IROp->C<IROp_LoadContextPair>();
        uint64_t Overlap = AvxHighOverlapMask(LoadOp->Offset, 2U * (IR::OpSizeAsBits(IROp->Size) / 8U));
        while (Overlap) {
          const uint32_t s = std::countr_zero(Overlap);
          ReadsAfter[s] += 2;
          Overlap &= Overlap - 1;
        }
      } else if (OpCode == OP_LOADCONTEXTINDEXED) {
        const auto* LoadOp = IROp->C<IROp_LoadContextIndexed>();
        if (LoadOp->BaseOffset >= AvxHighStart && LoadOp->BaseOffset < AvxHighEnd) {
          KilledMask &= ~(((1ULL << 16) - 1ULL) << 32);
          for (uint32_t s = 32; s < 48; ++s) {
            ReadsAfter[s] += 2;
          }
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

    // Step 2: Forward scan tracking local FPR / avx_high values and canonical equivalences,
    // folding both direct-SSA and killed-FPR/avx_high-register chains.
    struct FPRSlot {
      Ref Val = nullptr;
      Ref Store = nullptr;
      OpSize Size = OpSize::iInvalid;
    };
    std::array<FPRSlot, 48> Slots {};
    std::array<uint32_t, 32> RegWriteCount {};
    std::array<Ref, 32> LastRegStore {};
    const auto End = CurrentIR.at(BlockIROp->Last);
    auto Next = CodeBegin;

    auto BumpAllRegWrites = [&]() {
      for (uint32_t r = 0; r < 32; ++r) {
        RegWriteCount[r] += 2;
        LastRegStore[r] = nullptr;
      }
    };

    auto IsRemoved = [&](Ref Node) -> bool {
      if (!Node) {
        return false;
      }
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      return NodeID < VecScratch.RemovedStamp.size() && VecScratch.RemovedStamp[NodeID] == Gen;
    };

    auto MarkLocal = [&](Ref Node) {
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      if (NodeID >= VecScratch.Stamp.size()) {
        const size_t NewSize = std::max<size_t>(VecScratch.Stamp.size() * 2, static_cast<size_t>(NodeID) + 16);
        VecScratch.Stamp.resize(NewSize, 0);
        VecScratch.StoreKilled.resize(NewSize, 0);
        VecScratch.StoreReads.resize(NewSize, 0);
        VecScratch.DeadZeroReadStore.resize(NewSize, nullptr);
        VecScratch.DeadZeroReadStoreGen.resize(NewSize, 0);
        VecScratch.CanonOf.resize(NewSize, nullptr);
        VecScratch.LoadVal.resize(NewSize, nullptr);
        VecScratch.LoadStore.resize(NewSize, nullptr);
        VecScratch.LoadWriteCount.resize(NewSize, 0);
      }
      VecScratch.Stamp[NodeID] = Gen;
      VecScratch.CanonOf[NodeID] = Node;
      VecScratch.LoadVal[NodeID] = nullptr;
      VecScratch.LoadStore[NodeID] = nullptr;
    };

    auto IsClobberedFPRSRAInput = [&](Ref Node, Ref AllowedStore) -> bool {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op != OP_LOADREGISTER) {
        return false;
      }
      const auto* LoadOp = H->C<IROp_LoadRegister>();
      if ((LoadOp->Class != RegClass::FPRFixed && LoadOp->Class != RegClass::FPR) || LoadOp->Reg >= 32) {
        return false;
      }
      const uint32_t NID = CurrentIR.GetID(Node).Value;
      if (NID >= VecScratch.Stamp.size() || VecScratch.Stamp[NID] != Gen) {
        return true;
      }
      const uint32_t CurWC = RegWriteCount[LoadOp->Reg];
      const uint32_t LoadWC = VecScratch.LoadWriteCount[NID];
      if (CurWC == LoadWC) {
        return false;
      }
      if (CurWC == LoadWC + 1 && AllowedStore != nullptr && LastRegStore[LoadOp->Reg] == AllowedStore) {
        return false;
      }
      return true;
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
      IROp_Header* Header = CurrentIR.GetOp<IROp_Header>(Wrap);
      if (Header->Op == ExpectedOp && Header->Size == Size) {
        if (Node->GetUses() == 1) {
          Out = {.OpNode = Node, .Op = Header, .LoadNode = nullptr, .StoreNode = nullptr};
          return true;
        }
        if (Node->GetUses() == 2 && ID < VecScratch.DeadZeroReadStoreGen.size() && VecScratch.DeadZeroReadStoreGen[ID] == Gen &&
            VecScratch.DeadZeroReadStore[ID] != nullptr && !IsRemoved(VecScratch.DeadZeroReadStore[ID])) {
          Out = {.OpNode = Node, .Op = Header, .LoadNode = nullptr, .StoreNode = VecScratch.DeadZeroReadStore[ID]};
          return true;
        }
        return false;
      }
      if (Node->GetUses() != 1) {
        return false;
      }
      if ((Header->Op == OP_LOADREGISTER || Header->Op == OP_LOADCONTEXT) && Header->Size == Size && VecScratch.LoadStore[ID] != nullptr) {
        Ref StoreNode = VecScratch.LoadStore[ID];
        Ref ValNode = VecScratch.LoadVal[ID];
        const uint32_t SID = CurrentIR.GetID(StoreNode).Value;
        const uint32_t VID = CurrentIR.GetID(ValNode).Value;
        if (!IsRemoved(StoreNode) && !IsRemoved(ValNode) && SID < VecScratch.StoreKilled.size() && VecScratch.StoreKilled[SID] == 1 &&
            VecScratch.StoreReads[SID] == 1 && VID < VecScratch.Stamp.size() && VecScratch.Stamp[VID] == Gen && ValNode->GetUses() == 1) {
          IROp_Header* ValOp = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (ValOp->Op == ExpectedOp && ValOp->Size == Size) {
            Out = {.OpNode = ValNode, .Op = ValOp, .LoadNode = Node, .StoreNode = StoreNode};
            return true;
          }
        }
      }
      return false;
    };

    auto MatchLocalAllOnes = [&](OrderedNodeWrapper Wrap, OpSize Size, MatchedInner& EqM, bool& SingleUseEq) -> bool {
      if (MatchLocalSingleUse(Wrap, OP_VCMPEQ, Size, EqM) && SameVal(EqM.Op->Args[0], EqM.Op->Args[1])) {
        SingleUseEq = true;
        return true;
      }
      if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
        return false;
      }
      Ref Canon = LookupCanon(CurrentIR.GetNode(Wrap));
      const uint32_t CID = CurrentIR.GetID(Canon).Value;
      if (CID < VecScratch.Stamp.size() && VecScratch.Stamp[CID] == Gen && !IsRemoved(Canon)) {
        IROp_Header* CH = CurrentIR.GetOp<IROp_Header>(Canon);
        if (CH->Op == OP_VCMPEQ && CH->Size == Size && SameVal(CH->Args[0], CH->Args[1])) {
          SingleUseEq = false;
          return true;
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
      if (Next != End) {
        auto [NextNode, _] = Next();
        if (NextNode == Node) {
          ++Next;
        }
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
      for (uint32_t r = 0; r < 32; ++r) {
        if (LastRegStore[r] == StoreNode) {
          --RegWriteCount[r];
          LastRegStore[r] = nullptr;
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
      if ((Header->Op == OP_LOADREGISTER || Header->Op == OP_LOADCONTEXT) && Header->Size == Size && VecScratch.LoadVal[ID] != nullptr) {
        Ref ValNode = VecScratch.LoadVal[ID];
        const uint32_t VID = CurrentIR.GetID(ValNode).Value;
        if (VID < VecScratch.Stamp.size() && VecScratch.Stamp[VID] == Gen) {
          IROp_Header* ValOp = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (ValOp->Size == Size && IsZeroVectorProducer(ValOp)) {
            Ref StoreNode = VecScratch.LoadStore[ID];
            Out = {.OpNode = ValNode, .Op = ValOp, .LoadNode = Node, .StoreNode = StoreNode};
            if (StoreNode != nullptr && !IsRemoved(StoreNode) && Node->GetUses() == 1 && ValNode->GetUses() == 1) {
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
        const IROps NOp = CurrentIR.GetOp<IROp_Header>(N)->Op;
        if ((NOp == OP_LOADREGISTER || NOp == OP_LOADCONTEXT) &&
            std::find(VecScratch.DeferredDeadLoads.begin(), VecScratch.DeferredDeadLoads.end(), N) == VecScratch.DeferredDeadLoads.end()) {
          VecScratch.DeferredDeadLoads.push_back(N);
        }
      };
      DeferCleanup(A);
      if (B != A) {
        DeferCleanup(B);
      }
    };

    // Removes a value without uses, and then the killed stores and the loads that only carried it here
    // from another guest instruction. Dead loads stay until the end of the block, because they can
    // still be the canonical node of a register value.
    auto Release = [&](auto& Self, Ref Node) -> void {
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      if (Node->GetUses() != 0 || NodeID >= VecScratch.Stamp.size() || VecScratch.Stamp[NodeID] != Gen) {
        return;
      }
      const auto* Header = CurrentIR.GetOp<IROp_Header>(Node);
      switch (Header->Op) {
      case OP_LOADREGISTER:
      case OP_LOADCONTEXT: {
        VecScratch.DeferredDeadLoads.push_back(Node);
        // Every load gives up its read of the store only once.
        Ref Store = std::exchange(VecScratch.LoadStore[NodeID], nullptr);
        if (!Store) {
          return;
        }
        const uint32_t StoreID = CurrentIR.GetID(Store).Value;
        if (StoreID < OrigSSACount && VecScratch.StoreKilled[StoreID] == 1 && VecScratch.StoreReads[StoreID] != 0 &&
            --VecScratch.StoreReads[StoreID] == 0) {
          Ref Stored = CurrentIR.GetNode(CurrentIR.GetOp<IROp_Header>(Store)->Args[0]);
          RemoveStore(Store);
          Self(Self, Stored);
        }
        return;
      }
      case OP_VMUL:
      case OP_VSMULH:
      case OP_VUMULH:
      case OP_VUQSUB:
      case OP_VEXTR:
      case OP_VZIP:
      case OP_VZIP2:
      case OP_VUMULL:
      case OP_VSMULL:
      case OP_VSMULL2:
      case OP_VADDP:
      case OP_VUNZIP:
      case OP_VTRN2:
      case OP_VINSELEMENT:
      case OP_VTBL1: {
        Ref Vector1 = CurrentIR.GetNode(Header->Args[0]);
        Ref Vector2 = CurrentIR.GetNode(Header->Args[1]);
        if (RemoveOnce(Node)) {
          Self(Self, Vector1);
          if (Vector2 != Vector1) {
            Self(Self, Vector2);
          }
        }
        return;
      }
      case OP_VUSHRI:
      case OP_VSSHRI:
      case OP_VDUPELEMENT: {
        Ref Vector = CurrentIR.GetNode(Header->Args[0]);
        if (RemoveOnce(Node)) {
          Self(Self, Vector);
        }
        return;
      }
      case OP_LOADNAMEDVECTORCONSTANT:
      case OP_VECTORIMM:
        if (IsZeroVectorProducer(Header)) {
          RemoveOnce(Node);
        }
        return;
      case OP_LOADNAMEDVECTORINDEXEDCONSTANT: RemoveOnce(Node); return;
      default: return;
      }
    };

    // True if the value goes away once its only reader is gone.
    auto DiesWithReader = [&](Ref Node) -> bool {
      if (Node->GetUses() != 1) {
        return false;
      }
      const IROps NodeOp = CurrentIR.GetOp<IROp_Header>(Node)->Op;
      if (NodeOp != OP_LOADREGISTER && NodeOp != OP_LOADCONTEXT) {
        return true;
      }
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      Ref Store = NodeID < VecScratch.Stamp.size() && VecScratch.Stamp[NodeID] == Gen ? VecScratch.LoadStore[NodeID] : nullptr;
      if (!Store) {
        return false;
      }
      const uint32_t StoreID = CurrentIR.GetID(Store).Value;
      return StoreID < OrigSSACount && VecScratch.StoreKilled[StoreID] == 1 && VecScratch.StoreReads[StoreID] == 1;
    };

    // The same for the operation behind it. A copy in another register can go away while the original stays.
    auto SourceDiesWithReader = [&](Ref Node) -> bool {
      while (DiesWithReader(Node)) {
        const IROps NodeOp = CurrentIR.GetOp<IROp_Header>(Node)->Op;
        if (NodeOp != OP_LOADREGISTER && NodeOp != OP_LOADCONTEXT) {
          return true;
        }
        Node = VecScratch.LoadVal[CurrentIR.GetID(Node).Value];
      }
      return false;
    };

    auto CanonOp = [&](OrderedNodeWrapper Arg) -> const IROp_Header* {
      return CurrentIR.GetOp<IROp_Header>(LookupCanon(CurrentIR.GetNode(Arg)));
    };

    // Returns x for a vector that starts with elements 0 and 2 of x.
    auto EvenWords = [&](OrderedNodeWrapper Arg) -> Ref {
      const auto* Header = CanonOp(Arg);
      if (Header->Size != OpSize::i128Bit) {
        return nullptr;
      }
      bool Match = false;
      switch (Header->Op) {
      case OP_VUNZIP: Match = Header->ElementSize == OpSize::i32Bit && SameVal(Header->Args[0], Header->Args[1]); break;
      case OP_VINSELEMENT: {
        // PSHUFD 0xE8.
        const auto* Insert = Header->C<IROp_VInsElement>();
        Match = Header->ElementSize == OpSize::i32Bit && Insert->DestIdx == 1 && Insert->SrcIdx == 2 && SameVal(Insert->DestVector, Insert->SrcVector);
        break;
      }
      case OP_VTBL1: {
        // Any other PSHUFD with 0b1000 for the low elements. There are 16 bytes per immediate in the table.
        const auto* Indices = CanonOp(Header->Args[1]);
        if (Indices->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
          const auto* Load = Indices->C<IROp_LoadNamedVectorIndexedConstant>();
          Match = Load->Constant == INDEXED_NAMED_VECTOR_PSHUFD && ((Load->Index / 16) & 0b1111) == 0b1000;
        }
        break;
      }
      default: break;
      }
      return Match ? LookupCanon(CurrentIR.GetNode(Header->Args[0])) : nullptr;
    };

    // Returns x for a vector with elements 1 and 3 of x in elements 0 and 2.
    auto OddWordsInPlace = [&](Ref Node) -> Ref {
      const auto* Header = CurrentIR.GetOp<IROp_Header>(Node);
      const bool Match = Header->Size == OpSize::i128Bit &&
                         ((Header->Op == OP_VUSHRI && Header->ElementSize == OpSize::i64Bit && Header->C<IROp_VUShrI>()->BitShift == 32) ||
                          (Header->Op == OP_VSSHRI && Header->ElementSize == OpSize::i64Bit && Header->C<IROp_VSShrI>()->BitShift == 32) ||
                          (Header->Op == OP_VTRN2 && Header->ElementSize == OpSize::i32Bit && SameVal(Header->Args[0], Header->Args[1])));
      return Match ? LookupCanon(CurrentIR.GetNode(Header->Args[0])) : nullptr;
    };

    // Replaces a node that joins two values, and removes what that leaves without a reader.
    auto ReplaceJoin = [&](Ref OldNode, Ref NewNode, Ref Value1, Ref Value2) {
      IREmit->ReplaceUsesWithAfter(OldNode, NewNode, CurrentIR.at(OldNode));
      RemoveOnce(OldNode);
      Release(Release, Value1);
      if (Value2 != Value1) {
        Release(Release, Value2);
      }
    };

    auto It = CodeBegin;

    while (It != End) {
      Next = It;
      ++Next;

      auto [CodeNode, IROp] = It();
      if (IsRemoved(CodeNode)) {
        It = Next;
        continue;
      }
      const IROps OpCode = IROp->Op;
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;

      if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if ((LoadOp->Class == RegClass::FPRFixed || LoadOp->Class == RegClass::FPR) && LoadOp->Reg < 32 && ID < OrigSSACount) {
          VecScratch.Stamp[ID] = Gen;
          VecScratch.LoadWriteCount[ID] = RegWriteCount[LoadOp->Reg];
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
          ++RegWriteCount[Phys.Reg];
          LastRegStore[Phys.Reg] = CodeNode;
          Ref Stored = CurrentIR.GetNode(IROp->Args[0]);
          Slots[Phys.Reg] = {.Val = Stored, .Store = CodeNode, .Size = IROp->Size};
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_LOADCONTEXT) {
        const auto* LoadOp = IROp->C<IROp_LoadContext>();
        const uint32_t SlotIdx = GetAvxHighSlot(LoadOp->Offset, IROp->Size, LoadOp->Class);
        if (SlotIdx < 48 && ID < OrigSSACount) {
          VecScratch.Stamp[ID] = Gen;
          const auto& Slot = Slots[SlotIdx];
          if (Slot.Val != nullptr && Slot.Size == IROp->Size) {
            VecScratch.CanonOf[ID] = LookupCanon(Slot.Val);
            VecScratch.LoadVal[ID] = Slot.Val;
            VecScratch.LoadStore[ID] = Slot.Store;
          } else {
            Slots[SlotIdx] = {.Val = CodeNode, .Store = nullptr, .Size = IROp->Size};
            VecScratch.CanonOf[ID] = CodeNode;
            VecScratch.LoadVal[ID] = nullptr;
            VecScratch.LoadStore[ID] = nullptr;
          }
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_STORECONTEXT) {
        const auto* CtxOp = IROp->C<IROp_StoreContext>();
        const uint32_t SlotIdx = GetAvxHighSlot(CtxOp->Offset, IROp->Size, CtxOp->Class);
        if (SlotIdx < 48) {
          Ref Stored = CurrentIR.GetNode(CtxOp->Value);
          Slots[SlotIdx] = {.Val = Stored, .Store = CodeNode, .Size = IROp->Size};
        } else if (IsSafeIntervening(IROp)) {
          uint64_t Overlap = AvxHighOverlapMask(CtxOp->Offset, IR::OpSizeAsBits(IROp->Size) / 8);
          while (Overlap) {
            Slots[std::countr_zero(Overlap)] = {};
            Overlap &= Overlap - 1;
          }
        } else {
          Slots.fill({});
          BumpAllRegWrites();
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_STORECONTEXTPAIR) {
        const auto* CtxOp = IROp->C<IROp_StoreContextPair>();
        if (IsSafeIntervening(IROp)) {
          uint64_t Overlap = AvxHighOverlapMask(CtxOp->Offset, 2U * (IR::OpSizeAsBits(IROp->Size) / 8U));
          while (Overlap) {
            Slots[std::countr_zero(Overlap)] = {};
            Overlap &= Overlap - 1;
          }
        } else {
          Slots.fill({});
          BumpAllRegWrites();
        }
        It = Next;
        continue;
      }

      if (!IsSafeIntervening(IROp)) {
        Slots.fill({});
        BumpAllRegWrites();
        It = Next;
        continue;
      }

      // SSE2 multiplies 32-bit elements with one PMULUDQ for elements 0 and 2 and one for elements 1 and 3. PSHUFD and
      // PUNPCKLDQ then join the low halves of the products. One MUL returns the same value.
      if (OpCode == OP_VZIP && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit) {
        Ref EvenNode = CurrentIR.GetNode(IROp->Args[0]);
        Ref OddNode = CurrentIR.GetNode(IROp->Args[1]);
        const auto IsWideProduct = [&](Ref Node) {
          const auto* Header = Node ? CurrentIR.GetOp<IROp_Header>(Node) : nullptr;
          return Header && (Header->Op == OP_VUMULL || Header->Op == OP_VSMULL) && Header->Size == OpSize::i128Bit &&
                 Header->ElementSize == OpSize::i64Bit;
        };
        Ref Even = EvenWords(IROp->Args[0]);
        Ref Odd = EvenWords(IROp->Args[1]);
        if (IsWideProduct(Even) && IsWideProduct(Odd) && (DiesWithReader(EvenNode) || DiesWithReader(OddNode))) {
          const auto* EvenOp = CurrentIR.GetOp<IROp_Header>(Even);
          const auto* OddOp = CurrentIR.GetOp<IROp_Header>(Odd);
          Ref Vector1 = EvenWords(EvenOp->Args[0]);
          Ref Vector2 = EvenWords(EvenOp->Args[1]);
          Ref Odd1 = EvenWords(OddOp->Args[0]);
          Ref Odd2 = EvenWords(OddOp->Args[1]);
          Odd1 = Odd1 ? OddWordsInPlace(Odd1) : nullptr;
          Odd2 = Odd2 ? OddWordsInPlace(Odd2) : nullptr;
          if (Vector1 && Vector2 && ((Vector1 == Odd1 && Vector2 == Odd2) || (Vector1 == Odd2 && Vector2 == Odd1))) {
            IREmit->SetWriteCursorBefore(CodeNode);
            ReplaceJoin(CodeNode, IREmit->_VMul(OpSize::i128Bit, OpSize::i32Bit, Vector1, Vector2), EvenNode, OddNode);
            It = Next;
            continue;
          }
        }
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (OpCode == OP_VUQSUB || OpCode == OP_VSMULH || OpCode == OP_VUMULH || OpCode == OP_VUMULL || OpCode == OP_VSMULL ||
          OpCode == OP_VSMULL2 || OpCode == OP_VADDP || OpCode == OP_VUNZIP || OpCode == OP_VTRN2 || OpCode == OP_VINSELEMENT ||
          OpCode == OP_VTBL1 || OpCode == OP_VSHLI || OpCode == OP_VUSHRI || OpCode == OP_VSSHRI || OpCode == OP_VCMPEQZ ||
          OpCode == OP_VEXTR ||
          OpCode == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      // PMULLW and PMULH(U)W return the two halves of 32-bit products, and PUNPCK(L|H)WD joins them.
      // That is how SSE2 code widens a 16-bit multiply, and one SMULL/UMULL returns the same value.
      if ((OpCode == OP_VZIP || OpCode == OP_VZIP2) && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i16Bit) {
        Ref LowNode = CurrentIR.GetNode(IROp->Args[0]);
        Ref HighNode = CurrentIR.GetNode(IROp->Args[1]);
        const auto* Low = CurrentIR.GetOp<IROp_Header>(LookupCanon(LowNode));
        const auto* High = CurrentIR.GetOp<IROp_Header>(LookupCanon(HighNode));
        const bool Signed = High->Op == OP_VSMULH;
        if (Low->Op == OP_VMUL && (Signed || High->Op == OP_VUMULH) && Low->Size == IROp->Size && High->Size == IROp->Size &&
            Low->ElementSize == IROp->ElementSize && High->ElementSize == IROp->ElementSize &&
            ((SameVal(Low->Args[0], High->Args[0]) && SameVal(Low->Args[1], High->Args[1])) ||
             (SameVal(Low->Args[0], High->Args[1]) && SameVal(Low->Args[1], High->Args[0])))) {
          Ref Vector1 = LookupCanon(CurrentIR.GetNode(Low->Args[0]));
          Ref Vector2 = LookupCanon(CurrentIR.GetNode(Low->Args[1]));
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref Product;
          if (OpCode == OP_VZIP) {
            Product = Signed ? IREmit->_VSMull(OpSize::i128Bit, OpSize::i16Bit, Vector1, Vector2) :
                               IREmit->_VUMull(OpSize::i128Bit, OpSize::i16Bit, Vector1, Vector2);
          } else {
            Product = Signed ? IREmit->_VSMull2(OpSize::i128Bit, OpSize::i16Bit, Vector1, Vector2) :
                               IREmit->_VUMull2(OpSize::i128Bit, OpSize::i16Bit, Vector1, Vector2);
          }
          ReplaceJoin(CodeNode, Product, LowNode, HighNode);
          It = Next;
          continue;
        }

        // Without SSSE3, compilers narrow eight 32-bit elements to 16 bits with three rounds of PUNPCKLWD and PUNPCKHWD.
        // Rounds one and two turn a0-a7 and b0-b7 into a0 a4 b0 b4 a1 a5 b1 b5 and a2 a6 b2 b6 a3 a7 b3 b7,
        // so the last round returns the even elements of both sources (VZip) or the odd ones (VZip2).
        const auto IsHalfZipPair = [](const IROp_Header* First, const IROp_Header* Second) {
          return First->Op == OP_VZIP && Second->Op == OP_VZIP2 && First->Size == OpSize::i128Bit && Second->Size == OpSize::i128Bit &&
                 First->ElementSize == OpSize::i16Bit && Second->ElementSize == OpSize::i16Bit;
        };
        if (IsHalfZipPair(Low, High) && SameVal(Low->Args[0], High->Args[0]) && SameVal(Low->Args[1], High->Args[1]) &&
            (DiesWithReader(LowNode) || DiesWithReader(HighNode))) {
          const auto* First = CurrentIR.GetOp<IROp_Header>(LookupCanon(CurrentIR.GetNode(Low->Args[0])));
          const auto* Second = CurrentIR.GetOp<IROp_Header>(LookupCanon(CurrentIR.GetNode(Low->Args[1])));
          if (IsHalfZipPair(First, Second) && SameVal(First->Args[0], Second->Args[0]) && SameVal(First->Args[1], Second->Args[1])) {
            Ref Vector1 = LookupCanon(CurrentIR.GetNode(First->Args[0]));
            Ref Vector2 = LookupCanon(CurrentIR.GetNode(First->Args[1]));
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Narrow;
            if (OpCode == OP_VZIP) {
              Narrow = IREmit->_VUnZip(OpSize::i128Bit, OpSize::i16Bit, Vector1, Vector2);
            } else {
              Narrow = IREmit->_VUnZip2(OpSize::i128Bit, OpSize::i16Bit, Vector1, Vector2);
            }
            ReplaceJoin(CodeNode, Narrow, LowNode, HighNode);
            It = Next;
            continue;
          }
        }

        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (OpCode == OP_VZIP2 && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit) {
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (OpCode == OP_VDUPELEMENT) {
        // Simplify 64-bit broadcasts through local 64-bit lane swaps (VExtr(x, x, 8 bytes))
        // and self-zips (VZip/VZip2(i32, x, x)) into direct 32-bit element broadcasts.
        // This collapses vpshufd(0xAF/0x05)+vmovddup/vunpckhpd chains and unlocks indexed FMA/mul.
        const auto* DupOp = IROp->C<IROp_VDupElement>();
        if (IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i64Bit && DupOp->Index < 2) {
          Ref Cur = CurrentIR.GetNode(DupOp->Vector);
          OpSize ElemSize = OpSize::i64Bit;
          uint8_t Lane = DupOp->Index;
          bool Simplified = false;
          Ref OrigInput = Cur;

          for (int Step = 0; Step < 4; ++Step) {
            const uint32_t CurID = CurrentIR.GetID(Cur).Value;
            if (CurID >= VecScratch.Stamp.size() || VecScratch.Stamp[CurID] != Gen) {
              break;
            }
            IROp_Header* CurOp = CurrentIR.GetOp<IROp_Header>(Cur);
            if (CurOp->Op == OP_LOADREGISTER && CurOp->Size == OpSize::i128Bit && VecScratch.LoadVal[CurID] != nullptr) {
              Ref Val = VecScratch.LoadVal[CurID];
              const uint32_t ValID = CurrentIR.GetID(Val).Value;
              if (ValID >= VecScratch.Stamp.size() || VecScratch.Stamp[ValID] != Gen) {
                break;
              }
              Cur = Val;
              CurOp = CurrentIR.GetOp<IROp_Header>(Cur);
            }

            if (CurOp->Op == OP_VEXTR && CurOp->Size == OpSize::i128Bit && ElemSize == OpSize::i64Bit) {
              const auto* Extr = CurOp->C<IROp_VExtr>();
              const uint32_t ByteOff = static_cast<uint32_t>(Extr->Index) * IR::OpSizeToSize(CurOp->ElementSize);
              if (ByteOff == 8 && SameVal(Extr->VectorLower, Extr->VectorUpper)) {
                Lane ^= 1;
                Cur = CurrentIR.GetNode(Extr->VectorLower);
                Simplified = true;
                continue;
              }
            } else if ((CurOp->Op == OP_VZIP || CurOp->Op == OP_VZIP2) && CurOp->Size == OpSize::i128Bit &&
                       CurOp->ElementSize == OpSize::i32Bit && ElemSize == OpSize::i64Bit) {
              if (SameVal(CurOp->Args[0], CurOp->Args[1])) {
                ElemSize = OpSize::i32Bit;
                Lane = static_cast<uint8_t>(Lane + (CurOp->Op == OP_VZIP2 ? 2 : 0));
                Cur = CurrentIR.GetNode(CurOp->Args[0]);
                Simplified = true;
                continue;
              }
            }
            break;
          }

          if (Simplified) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewDup = IREmit->_VDupElement(OpSize::i128Bit, ElemSize, LookupCanon(Cur), Lane);
            IREmit->ReplaceUsesWithAfter(CodeNode, NewDup, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            Release(Release, OrigInput);
            MarkLocal(NewDup);
            It = Next;
            continue;
          }
        }
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (IsZeroVectorProducer(IROp) || OpCode == OP_VMULELEMENT) {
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
          if (OpCode == OP_VCMPEQ) {
            MarkLocal(Replacement);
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
          if (CurrentIR.GetOp<IROp_Header>(Orig)->Size == IROp->Size && !IsClobberedFPRSRAInput(Orig, InnerNot.StoreNode)) {
            IREmit->ReplaceUsesWithAfter(CodeNode, Orig, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            RemoveInner(InnerNot);
            It = Next;
            continue;
          }
        }
        // VNot(VCMPEQZ(X)) -> VCMPTST(X, X) (1-insn cmtst vs cmeq #0 + mvn)
        if (IROp->Size == OpSize::i128Bit) {
          MatchedInner CmpEqZM {};
          if (MatchLocalSingleUse(IROp->Args[0], OP_VCMPEQZ, OpSize::i128Bit, CmpEqZM)) {
            const OpSize ElemSize = CmpEqZM.Op->ElementSize;
            if (ElemSize == OpSize::i8Bit || ElemSize == OpSize::i16Bit || ElemSize == OpSize::i32Bit || ElemSize == OpSize::i64Bit) {
              Ref Orig = CurrentIR.GetNode(CmpEqZM.Op->Args[0]);
              if (!IsClobberedFPRSRAInput(Orig, CmpEqZM.StoreNode)) {
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NewNode = IREmit->_VCMPTST(OpSize::i128Bit, ElemSize, Orig, Orig);
                IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                RemoveOnce(CodeNode);
                RemoveInner(CmpEqZM);
                It = Next;
                continue;
              }
            }
          }
        }
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      if (OpCode == OP_VANDN) {
        const OpSize Size = IROp->Size;
        if (Size == OpSize::i64Bit || Size == OpSize::i128Bit || Size == OpSize::i256Bit) {
          // VAndn(X, VNot(Y)) = X & ~(~Y) = X & Y -> VAnd(X, Y)
          MatchedInner NotM {};
          if (!SameVal(IROp->Args[0], IROp->Args[1]) && MatchLocalSingleUse(IROp->Args[1], OP_VNOT, Size, NotM)) {
            Ref Orig = CurrentIR.GetNode(NotM.Op->Args[0]);
            if (!IsClobberedFPRSRAInput(Orig, NotM.StoreNode)) {
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewNode = IREmit->_VAnd(Size, CurrentIR.GetNode(IROp->Args[0]), Orig);
              IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
              RemoveOnce(CodeNode);
              RemoveInner(NotM);
              MarkLocal(NewNode);
              It = Next;
              continue;
            }
          }
        }
        if (Size == OpSize::i128Bit) {
          // VAndn(VCMPEQ(Z, Z), Y) = ~0 & ~Y = ~Y -> VNot(Y) (or VCMPTST(X, X))
          MatchedInner EqM {};
          bool SingleUseEq = false;
          if (!SameVal(IROp->Args[0], IROp->Args[1]) && MatchLocalAllOnes(IROp->Args[0], Size, EqM, SingleUseEq)) {
            const OrderedNodeWrapper OnesWrap = IROp->Args[0];
            MatchedInner CmpEqZM {};
            if (MatchLocalSingleUse(IROp->Args[1], OP_VCMPEQZ, Size, CmpEqZM)) {
              const OpSize ElemSize = CmpEqZM.Op->ElementSize;
              Ref Orig = CurrentIR.GetNode(CmpEqZM.Op->Args[0]);
              if ((ElemSize == OpSize::i8Bit || ElemSize == OpSize::i16Bit || ElemSize == OpSize::i32Bit || ElemSize == OpSize::i64Bit) &&
                  !IsClobberedFPRSRAInput(Orig, CmpEqZM.StoreNode)) {
                const OrderedNodeWrapper EqArg0 = SingleUseEq ? EqM.Op->Args[0] : OrderedNodeWrapper {};
                const OrderedNodeWrapper EqArg1 = SingleUseEq ? EqM.Op->Args[1] : OrderedNodeWrapper {};
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref NewNode = IREmit->_VCMPTST(Size, ElemSize, Orig, Orig);
                IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                RemoveOnce(CodeNode);
                RemoveInner(CmpEqZM);
                if (SingleUseEq) {
                  RemoveInner(EqM);
                  RemoveDeadLoads(EqArg0, EqArg1);
                } else {
                  RemoveDeadLoads(OnesWrap, OnesWrap);
                }
                It = Next;
                continue;
              }
            }
            if (SingleUseEq) {
              const OrderedNodeWrapper EqArg0 = EqM.Op->Args[0];
              const OrderedNodeWrapper EqArg1 = EqM.Op->Args[1];
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewNode = IREmit->_VNot(Size, CurrentIR.GetNode(IROp->Args[1]));
              IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
              RemoveOnce(CodeNode);
              RemoveInner(EqM);
              RemoveDeadLoads(EqArg0, EqArg1);
              MarkLocal(NewNode);
              It = Next;
              continue;
            }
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

      // Cross-register 128-bit vector add/sub zero & self identities:
      //   VSub(X, X) -> 0, VSub(X, 0) -> X, VAdd(X, 0) / VAdd(0, X) -> X, VSub(0, X) -> VNeg(X).
      if ((OpCode == OP_VADD || OpCode == OP_VSUB) && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i8Bit || IROp->ElementSize == OpSize::i16Bit || IROp->ElementSize == OpSize::i32Bit ||
           IROp->ElementSize == OpSize::i64Bit)) {
        if (OpCode == OP_VSUB && SameVal(IROp->Args[0], IROp->Args[1])) {
          const OrderedNodeWrapper A0 = IROp->Args[0];
          const OrderedNodeWrapper A1 = IROp->Args[1];
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref ZeroVec = IREmit->_VectorImm(OpSize::i128Bit, OpSize::i8Bit, 0);
          IREmit->ReplaceUsesWithAfter(CodeNode, ZeroVec, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          RemoveDeadLoads(A0, A1);
          MarkLocal(ZeroVec);
          It = Next;
          continue;
        }
        MatchedInner ZeroM {};
        bool ZeroSingleUse = false;
        if (MatchLocalZeroVector(IROp->Args[1], OpSize::i128Bit, ZeroM, ZeroSingleUse)) {
          Ref Keep = CurrentIR.GetNode(IROp->Args[0]);
          if (CurrentIR.GetOp<IROp_Header>(Keep)->Size == OpSize::i128Bit) {
            IREmit->ReplaceUsesWithAfter(CodeNode, Keep, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            if (ZeroSingleUse) {
              RemoveInner(ZeroM);
            } else if (ZeroM.LoadNode) {
              TryRemoveDead(ZeroM.LoadNode);
            }
            It = Next;
            continue;
          }
        } else if (MatchLocalZeroVector(IROp->Args[0], OpSize::i128Bit, ZeroM, ZeroSingleUse)) {
          Ref Other = CurrentIR.GetNode(IROp->Args[1]);
          if (OpCode == OP_VADD && CurrentIR.GetOp<IROp_Header>(Other)->Size == OpSize::i128Bit) {
            IREmit->ReplaceUsesWithAfter(CodeNode, Other, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            if (ZeroSingleUse) {
              RemoveInner(ZeroM);
            } else if (ZeroM.LoadNode) {
              TryRemoveDead(ZeroM.LoadNode);
            }
            It = Next;
            continue;
          }
          if (OpCode == OP_VSUB) {
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref Neg = IREmit->_VNeg(OpSize::i128Bit, IROp->ElementSize, Other);
            IREmit->ReplaceUsesWithAfter(CodeNode, Neg, CurrentIR.at(CodeNode));
            RemoveOnce(CodeNode);
            if (ZeroSingleUse) {
              RemoveInner(ZeroM);
            } else if (ZeroM.LoadNode) {
              TryRemoveDead(ZeroM.LoadNode);
            }
            It = Next;
            continue;
          }
        }
      }

      // PMADDWD is SMULL and SMULL2, and an ADDP that joins neighboring products. Filters and transforms then add several such results.
      // Joining the products after the addition returns the same sums modulo 2^32. So SMLAL and SMLAL2 can add the products of
      // one PMADDWD to those of the other one, and only one ADDP is left.
      if (OpCode == OP_VADD && IROp->Size == OpSize::i128Bit && IROp->ElementSize == OpSize::i32Bit) {
        const auto IsWordOp = [](const IROp_Header* Header, IROps Op) {
          return Header->Op == Op && Header->Size == OpSize::i128Bit && Header->ElementSize == OpSize::i32Bit;
        };
        const auto TryFoldMultiplyAdd = [&](unsigned ProductArg) {
          Ref ProductNode = CurrentIR.GetNode(IROp->Args[ProductArg]);
          Ref SumNode = CurrentIR.GetNode(IROp->Args[1 - ProductArg]);
          const auto* Product = CurrentIR.GetOp<IROp_Header>(LookupCanon(ProductNode));
          const auto* Sum = CurrentIR.GetOp<IROp_Header>(LookupCanon(SumNode));
          if (!IsWordOp(Product, OP_VADDP) || !IsWordOp(Sum, OP_VADDP) || !SourceDiesWithReader(ProductNode)) {
            return false;
          }

          const auto* Low = CurrentIR.GetOp<IROp_Header>(Product->Args[0]);
          const auto* High = CurrentIR.GetOp<IROp_Header>(Product->Args[1]);
          const auto* SumLow = CurrentIR.GetOp<IROp_Header>(Sum->Args[0]);
          const auto* SumHigh = CurrentIR.GetOp<IROp_Header>(Sum->Args[1]);
          if (!IsWordOp(Low, OP_VSMULL) || !IsWordOp(High, OP_VSMULL2) || Low->Args[0] != High->Args[0] || Low->Args[1] != High->Args[1] ||
              !(IsWordOp(SumLow, OP_VSMULL) || IsWordOp(SumLow, OP_VSMLAL)) || !(IsWordOp(SumHigh, OP_VSMULL2) || IsWordOp(SumHigh, OP_VSMLAL2))) {
            return false;
          }

          // An earlier sum can still need the products.
          if (CurrentIR.GetNode(Product->Args[0])->GetUses() != 1 || CurrentIR.GetNode(Product->Args[1])->GetUses() != 1) {
            return false;
          }

          Ref Vector1 = CurrentIR.GetNode(Low->Args[0]);
          Ref Vector2 = CurrentIR.GetNode(Low->Args[1]);
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewLow = IREmit->_VSMLAL(OpSize::i16Bit, Vector1, Vector2, CurrentIR.GetNode(Sum->Args[0]));
          Ref NewHigh = IREmit->_VSMLAL2(OpSize::i16Bit, Vector1, Vector2, CurrentIR.GetNode(Sum->Args[1]));
          Ref NewNode = IREmit->_VAddP(OpSize::i128Bit, OpSize::i32Bit, NewLow, NewHigh);
          ReplaceJoin(CodeNode, NewNode, ProductNode, SumNode);
          // The next addition can continue the sum.
          MarkLocal(NewNode);
          return true;
        };
        if (TryFoldMultiplyAdd(1) || TryFoldMultiplyAdd(0)) {
          It = Next;
          continue;
        }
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
          Ref Result;
          if (IsElem) {
            const auto* MulElem = Mul.Op->C<IROp_VMulElement>();
            Ref Vector1 = CurrentIR.GetNode(MulElem->Vector1);
            Ref Vector2 = CurrentIR.GetNode(MulElem->Vector2);
            if (IsClobberedFPRSRAInput(Vector1, Mul.StoreNode) || IsClobberedFPRSRAInput(Vector2, Mul.StoreNode)) {
              return false;
            }
            IREmit->SetWriteCursorBefore(CodeNode);
            Result = OpCode == OP_VADD ? IREmit->_VMLAElement(Vector1, Vector2, Addend, MulElem->Index) :
                                         IREmit->_VMLSElement(Vector1, Vector2, Addend, MulElem->Index);
          } else {
            const auto* MulOp = Mul.Op->C<IROp_VMul>();
            Ref Vector1 = CurrentIR.GetNode(MulOp->Vector1);
            Ref Vector2 = CurrentIR.GetNode(MulOp->Vector2);
            if (IsClobberedFPRSRAInput(Vector1, Mul.StoreNode) || IsClobberedFPRSRAInput(Vector2, Mul.StoreNode)) {
              return false;
            }
            IREmit->SetWriteCursorBefore(CodeNode);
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

      if (OpCode == OP_VEXTRACTTOGPR && IROp->Size == OpSize::i128Bit) {
        auto* ExtOp = IROp->CW<IROp_VExtractToGPR>();
        Ref VecNode = CurrentIR.GetNode(ExtOp->Vector);
        Ref CanonVec = LookupCanon(VecNode);
        const auto* InsHeader = CurrentIR.GetOp<IROp_Header>(CanonVec);
        if (InsHeader->Op == OP_VINSELEMENT && InsHeader->Size == OpSize::i128Bit && InsHeader->ElementSize == IROp->ElementSize) {
          const auto* InsOp = InsHeader->C<IROp_VInsElement>();
          const bool FromSrc = ExtOp->Index == InsOp->DestIdx;
          Ref Target = LookupCanon(CurrentIR.GetNode(FromSrc ? InsOp->SrcVector : InsOp->DestVector));
          const uint8_t NewIdx = FromSrc ? InsOp->SrcIdx : ExtOp->Index;
          IREmit->ReplaceNodeArgument(CodeNode, 0, Target);
          ExtOp->Index = NewIdx;
          Release(Release, VecNode);
          It = Next;
          continue;
        }
      }

      if (OpCode == OP_VDUPELEMENT && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit) &&
          IROp->C<IROp_VDupElement>()->Index == 0) {
        MatchedInner ScalarM {};
        auto MatchScalar = [&](IROps ScalarOp) {
          return MatchLocalSingleUse(IROp->Args[0], ScalarOp, OpSize::i128Bit, ScalarM) &&
                 ScalarM.Op->ElementSize == IROp->ElementSize;
        };
        if (MatchScalar(OP_VFRSQRTSCALARINSERT) || MatchScalar(OP_VFRECPSCALARINSERT) || MatchScalar(OP_VFSQRTSCALARINSERT)) {
          const OrderedNodeWrapper V1Wrap = ScalarM.Op->Args[0];
          const OrderedNodeWrapper V2Wrap = ScalarM.Op->Args[1];
          if (SameVal(V1Wrap, V2Wrap)) {
            Ref V1Node = CurrentIR.GetNode(V1Wrap);
            Ref V2Node = CurrentIR.GetNode(V2Wrap);
            Ref CanonDup = LookupCanon(V1Node);
            const auto* DupHeader = CurrentIR.GetOp<IROp_Header>(CanonDup);
            if (DupHeader->Op == OP_VDUPELEMENT && DupHeader->Size == OpSize::i128Bit &&
                DupHeader->ElementSize == IROp->ElementSize && DupHeader->C<IROp_VDupElement>()->Index == 0) {
              const bool DupDies =
                (V1Node == CanonDup && CanonDup->GetUses() == (V1Node == V2Node ? 2U : 1U)) ||
                (V1Node != CanonDup && V1Node == V2Node && V1Node->GetUses() == 2 &&
                 CurrentIR.GetOp<IROp_Header>(V1Node)->Op == OP_LOADREGISTER &&
                 [&]() {
                   const uint32_t NID = CurrentIR.GetID(V1Node).Value;
                   Ref Store = NID < VecScratch.Stamp.size() && VecScratch.Stamp[NID] == Gen ? VecScratch.LoadStore[NID] : nullptr;
                   if (!Store) {
                     return false;
                   }
                   const uint32_t SID = CurrentIR.GetID(Store).Value;
                   return SID < OrigSSACount && VecScratch.StoreKilled[SID] == 1 && VecScratch.StoreReads[SID] == 1 &&
                          CanonDup->GetUses() == 1;
                 }());
              Ref SrcX = LookupCanon(CurrentIR.GetNode(DupHeader->Args[0]));
              if (DupDies && SrcX->GetUses() == 1) {
                IREmit->ReplaceNodeArgument(ScalarM.OpNode, 0, SrcX);
                IREmit->ReplaceNodeArgument(ScalarM.OpNode, 1, SrcX);
                Release(Release, V1Node);
                if (V2Node != V1Node) {
                  Release(Release, V2Node);
                }
              }
            }
          }
        }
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

      // Pattern 0 (128-bit): VOr/VXor(VUQSub(A, B), VUQSub(B, A)) -> VUABD(A, B)
      // SSE2 has no absolute difference. One of the saturated differences is always zero, so joining them returns it.
      if (Size == OpSize::i128Bit) {
        Ref Node0 = CurrentIR.GetNode(Arg0);
        Ref Node1 = CurrentIR.GetNode(Arg1);
        const auto* Sub0 = CurrentIR.GetOp<IROp_Header>(LookupCanon(Node0));
        const auto* Sub1 = CurrentIR.GetOp<IROp_Header>(LookupCanon(Node1));
        if (Sub0->Op == OP_VUQSUB && Sub1->Op == OP_VUQSUB && Sub0->Size == Size && Sub1->Size == Size &&
            Sub0->ElementSize == Sub1->ElementSize && SameVal(Sub0->Args[0], Sub1->Args[1]) && SameVal(Sub0->Args[1], Sub1->Args[0]) &&
            (DiesWithReader(Node0) || DiesWithReader(Node1))) {
          Ref Vector1 = LookupCanon(CurrentIR.GetNode(Sub0->Args[0]));
          Ref Vector2 = LookupCanon(CurrentIR.GetNode(Sub0->Args[1]));
          IREmit->SetWriteCursorBefore(CodeNode);
          ReplaceJoin(CodeNode, IREmit->_VUABD(Size, Sub0->ElementSize, Vector1, Vector2), Node0, Node1);
          It = Next;
          continue;
        }

        // Pattern 0b (128-bit): Half-element rotate/swap -> VRev32 (i16 in i32) / VRev64 (i32 in i64)
        //   VOr/VXor(VShlI(X, HalfBits), VUShrI(X, HalfBits)) -> rev32/rev64 (3 insns -> 1 insn)
        auto TryFoldHalfSwap = [&](const IROp_Header* ShlOp, const IROp_Header* ShrOp) -> bool {
          if (ShlOp->Op != OP_VSHLI || ShrOp->Op != OP_VUSHRI || ShlOp->Size != Size || ShrOp->Size != Size ||
              ShlOp->ElementSize != ShrOp->ElementSize || !SameVal(ShlOp->Args[0], ShrOp->Args[0]) ||
              !(DiesWithReader(Node0) || DiesWithReader(Node1))) {
            return false;
          }
          const OpSize ElemSize = ShlOp->ElementSize;
          const uint8_t ShlAmt = ShlOp->C<IROp_VShlI>()->BitShift;
          const uint8_t ShrAmt = ShrOp->C<IROp_VUShrI>()->BitShift;
          if (!((ElemSize == OpSize::i32Bit && ShlAmt == 16 && ShrAmt == 16) || (ElemSize == OpSize::i64Bit && ShlAmt == 32 && ShrAmt == 32))) {
            return false;
          }
          Ref Vector = LookupCanon(CurrentIR.GetNode(ShlOp->Args[0]));
          const auto GetDyingStore = [&](Ref N) -> Ref {
            if (!DiesWithReader(N)) {
              return nullptr;
            }
            const uint32_t NID = CurrentIR.GetID(N).Value;
            return NID < VecScratch.Stamp.size() && VecScratch.Stamp[NID] == Gen ? VecScratch.LoadStore[NID] : nullptr;
          };
          Ref DyingStore0 = GetDyingStore(Node0);
          Ref DyingStore1 = GetDyingStore(Node1);
          const bool InputSafe =
            !IsClobberedFPRSRAInput(Vector, DyingStore0) || (DyingStore1 != nullptr && !IsClobberedFPRSRAInput(Vector, DyingStore1));
          if (!InputSafe) {
            return false;
          }
          IREmit->SetWriteCursorBefore(CodeNode);
          Ref RevNode = (ElemSize == OpSize::i32Bit) ? Ref(IREmit->_VRev32(OpSize::i128Bit, OpSize::i16Bit, Vector)) :
                                                       Ref(IREmit->_VRev64(OpSize::i128Bit, OpSize::i32Bit, Vector));
          ReplaceJoin(CodeNode, RevNode, Node0, Node1);
          return true;
        };
        if (TryFoldHalfSwap(Sub0, Sub1) || TryFoldHalfSwap(Sub1, Sub0)) {
          It = Next;
          continue;
        }
      }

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

      // Pattern 2c (AdvSIMD 128-bit): VXor(A, VCMPEQ(X, X)) -> VNot(A) / VCMPTST / cancel VNot
      if (!Folded && OpCode == OP_VXOR && Size == OpSize::i128Bit) {
        auto TryFoldXorAllOnes = [&](OrderedNodeWrapper OnesWrap, OrderedNodeWrapper OtherWrap) -> bool {
          MatchedInner EqM {};
          bool SingleUseEq = false;
          if (SameVal(OnesWrap, OtherWrap) || !MatchLocalAllOnes(OnesWrap, Size, EqM, SingleUseEq)) {
            return false;
          }
          MatchedInner InnerNot {};
          if (MatchLocalSingleUse(OtherWrap, OP_VNOT, Size, InnerNot)) {
            Ref Orig = CurrentIR.GetNode(InnerNot.Op->Args[0]);
            if (CurrentIR.GetOp<IROp_Header>(Orig)->Size == Size && !IsClobberedFPRSRAInput(Orig, InnerNot.StoreNode)) {
              const OrderedNodeWrapper EqArg0 = SingleUseEq ? EqM.Op->Args[0] : OrderedNodeWrapper {};
              const OrderedNodeWrapper EqArg1 = SingleUseEq ? EqM.Op->Args[1] : OrderedNodeWrapper {};
              IREmit->ReplaceUsesWithAfter(CodeNode, Orig, CurrentIR.at(CodeNode));
              RemoveOnce(CodeNode);
              RemoveInner(InnerNot);
              if (SingleUseEq) {
                RemoveInner(EqM);
                RemoveDeadLoads(EqArg0, EqArg1);
              } else {
                RemoveDeadLoads(OnesWrap, OnesWrap);
              }
              return true;
            }
          }
          MatchedInner CmpEqZM {};
          if (MatchLocalSingleUse(OtherWrap, OP_VCMPEQZ, Size, CmpEqZM)) {
            const OpSize ElemSize = CmpEqZM.Op->ElementSize;
            Ref Orig = CurrentIR.GetNode(CmpEqZM.Op->Args[0]);
            if ((ElemSize == OpSize::i8Bit || ElemSize == OpSize::i16Bit || ElemSize == OpSize::i32Bit || ElemSize == OpSize::i64Bit) &&
                !IsClobberedFPRSRAInput(Orig, CmpEqZM.StoreNode)) {
              const OrderedNodeWrapper EqArg0 = SingleUseEq ? EqM.Op->Args[0] : OrderedNodeWrapper {};
              const OrderedNodeWrapper EqArg1 = SingleUseEq ? EqM.Op->Args[1] : OrderedNodeWrapper {};
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewNode = IREmit->_VCMPTST(Size, ElemSize, Orig, Orig);
              IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
              RemoveOnce(CodeNode);
              RemoveInner(CmpEqZM);
              if (SingleUseEq) {
                RemoveInner(EqM);
                RemoveDeadLoads(EqArg0, EqArg1);
              } else {
                RemoveDeadLoads(OnesWrap, OnesWrap);
              }
              return true;
            }
          }
          if (!SingleUseEq) {
            return false;
          }
          const OrderedNodeWrapper EqArg0 = EqM.Op->Args[0];
          const OrderedNodeWrapper EqArg1 = EqM.Op->Args[1];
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

// x + x is x << 1. FoldShiftedALU takes the same value twice, or two loads of one register.
static bool IsAddToItself(const IRListView& CurrentIR, const IROp_Header* IROp) {
  if (IROp->Args[0] == IROp->Args[1]) {
    return true;
  }
  const auto* Src1 = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
  const auto* Src2 = CurrentIR.GetOp<IROp_Header>(IROp->Args[1]);
  if (Src1->Op != OP_LOADREGISTER || Src2->Op != OP_LOADREGISTER) {
    return false;
  }
  const auto* Load1 = Src1->C<IROp_LoadRegister>();
  const auto* Load2 = Src2->C<IROp_LoadRegister>();
  return Load1->Class == Load2->Class && Load1->Reg == Load2->Reg;
}

static bool IsInlineValue(const IRListView& IR, OrderedNodeWrapper Arg, uint64_t Value) {
  const auto* H = IR.GetOp<IROp_Header>(Arg);
  return H->Op == OP_INLINECONSTANT && static_cast<uint64_t>(H->C<IROp_InlineConstant>()->Constant) == Value;
}

static bool IsSetcc(const IRListView& IR, const IROp_Header* H) {
  return H->Op == OP_NZCVSELECT && (H->Size == OpSize::i32Bit || H->Size == OpSize::i64Bit) && IsInlineValue(IR, H->Args[0], 1) &&
         IsInlineValue(IR, H->Args[1], 0);
}

static bool IsGPRReload(const IRListView& IR, Ref Load, Ref Store) {
  const auto* H = IR.GetOp<IROp_Header>(Load);
  if (H->Op != OP_LOADREGISTER || H->Size < OpSize::i32Bit) {
    return false;
  }
  const auto* L = H->C<IROp_LoadRegister>();
  const auto Reg = PhysicalRegister(Store);
  return (L->Class == RegClass::GPR || L->Class == RegClass::GPRFixed) &&
         (Reg.AsRegClass() == RegClass::GPRFixed || Reg.AsRegClass() == RegClass::GPR) && L->Reg == Reg.Reg;
}

// SETcc followed by MOVZX/MOVSX back into the same register. The byte is
// already 0 or 1. Require adjacent operations so the partial register cannot
// be observed by another load, fault, or side exit.
static void FoldSetccExtend(IREmitter* IREmit, IRListView& IR, Ref Select, ControlFlowGraph& CFG, const IROp_CodeBlock* Block) {
  auto It = IR.at(Select);
  ++It;
  Ref OldDest = nullptr;
  if (It().Header->Op == OP_LOADREGISTER) {
    OldDest = It().Node;
    ++It;
  }
  auto [Insert, IH] = It();
  if (IH->Op != OP_BFI || Insert->GetUses() != 1) {
    return;
  }
  const auto* Bfi = IH->C<IROp_Bfi>();
  if (Bfi->Width != 8 || Bfi->lsb != 0 || Bfi->Src != IR.WrapNode(Select) ||
      (OldDest && (Bfi->Dest != IR.WrapNode(OldDest) || OldDest->GetUses() != 1))) {
    return;
  }
  ++It;
  auto [Store, SH] = It();
  if (SH->Op != OP_STOREREGISTER || SH->Args[0] != IR.WrapNode(Insert) || Store->GetUses()) {
    return;
  }
  ++It;
  Ref Load = It().Node;
  if (!IsGPRReload(IR, Load, Store) || Load->GetUses() != 1) {
    return;
  }
  ++It;
  auto [Extend, EH] = It();
  if ((EH->Op != OP_BFE && EH->Op != OP_SBFE) || EH->Args[0] != IR.WrapNode(Load) || Extend->GetUses() != 1 ||
      (EH->Size != OpSize::i32Bit && EH->Size != OpSize::i64Bit)) {
    return;
  }
  if (EH->Op == OP_BFE ? (EH->C<IROp_Bfe>()->Width != 8 || EH->C<IROp_Bfe>()->lsb != 0) :
                         (EH->C<IROp_Sbfe>()->Width != 8 || EH->C<IROp_Sbfe>()->lsb != 0)) {
    return;
  }
  ++It;
  auto [FullStore, FH] = It();
  if (FH->Op != OP_STOREREGISTER || FH->Args[0] != IR.WrapNode(Extend) || FH->Size < OpSize::i32Bit ||
      PhysicalRegister(FullStore) != PhysicalRegister(Store)) {
    return;
  }

  // Defer terminal extensions on conditional arms to PartialRegisterBfiElimination.
  // It can drop the BFI while retaining the extension for branch spacing on tiny arms.
  ++It;
  auto Next = It;
  while (Next().Header->Op == OP_GUESTOPCODE) {
    ++Next;
  }
  if (Next().Header->Op == OP_JUMP && CFG.Get(Block)->PredCount == 1 && CFG.Get(IR, Next().Header->Args[0])->PredCount > 1) {
    const auto Pred = CFG.PredEdges[CFG.Get(Block)->PredHead].Pred;
    auto Last = IR.at(IR.GetOp<IROp_CodeBlock>(CFG.Get(Pred)->Node)->Last);
    --Last;
    if (Last().Header->Op == OP_CONDJUMP) {
      return;
    }
  }

  IREmit->ReplaceNodeArgument(FullStore, 0, Select);
  IREmit->Remove(Extend);
  IREmit->Remove(Load);
  IREmit->Remove(Store);
  IREmit->Remove(Insert);
  // This load was already visited by the backward walk. Leaving it dead
  // would force RA to copy the old register before the full overwrite.
  if (OldDest) {
    IREmit->Remove(OldDest);
  }

  // A dead-flags NEG of that boolean makes a full-width mask. Select
  // -1 directly at the NEG width, including W-register zero extension.
  Ref Reload = It().Node;
  if (Select->GetUses() != 1 || FullStore->GetUses() || !IsGPRReload(IR, Reload, FullStore) || Reload->GetUses() != 1) {
    return;
  }
  ++It;
  if (It().Header->Op == OP_INLINECONSTANT) {
    ++It;
  }
  auto [Neg, NH] = It();
  if (NH->Op != OP_SUB || !IsInlineValue(IR, NH->Args[0], 0) || NH->Args[1] != IR.WrapNode(Reload) || Neg->GetUses() != 1 ||
      (NH->Size != OpSize::i32Bit && NH->Size != OpSize::i64Bit)) {
    return;
  }
  ++It;
  auto [MaskStore, MH] = It();
  if (MH->Op != OP_STOREREGISTER || MH->Args[0] != IR.WrapNode(Neg) || MH->Size < NH->Size ||
      PhysicalRegister(MaskStore) != PhysicalRegister(FullStore)) {
    return;
  }
  auto* Sel = IR.GetOp<IROp_Header>(Select);
  Sel->Size = Sel->ElementSize = NH->Size;
  IREmit->SetWriteCursorBefore(Select);
  IREmit->ReplaceNodeArgument(Select, 0, IREmit->_InlineConstant(NH->Size == OpSize::i32Bit ? 0xFFFF'FFFFULL : ~0ULL));
  IREmit->ReplaceNodeArgument(MaskStore, 0, Select);
  IREmit->Remove(Neg);
  IREmit->Remove(Reload);
  IREmit->Remove(FullStore);
}

// Do not change flags across a fault, another flag consumer or a side exit.
static bool ReachesSelect(const IRListView& IR, Ref Test, Ref Select, bool AllowRegisterStores) {
  auto Walk = Test->Header.Next;
  for (unsigned I = 0; I < 8 && !Walk.IsInvalid(); ++I) {
    Ref Node = IR.GetNode(Walk);
    if (Node == Select) {
      return true;
    }
    const auto Op = IR.GetOp<IROp_Header>(Node)->Op;
    // The multiply result can be written back before its overflow
    // consumer. Forwarding only the condition keeps all GPR uses in place.
    if (Op != OP_INLINECONSTANT && Op != OP_CONSTANT && Op != OP_LOADREGISTER && !(AllowRegisterStores && Op == OP_STOREREGISTER)) {
      break;
    }
    Walk = Node->Header.Next;
  }
  return false;
}

// Match the low byte of a register immediately written by SETcc. The
// reloaded register's other bits are unknown, even if SETcc returned 0/1.
static std::optional<CondClass> MatchSetccByte(IRListView& IR, Ref Test, Ref Load) {
  auto It = IR.at(Test);
  --It;
  if (It().Node != Load || It().Header->Op != OP_LOADREGISTER) {
    return std::nullopt;
  }
  --It;
  if (It().Header->Op == OP_CONSTANT) {
    --It;
  }
  auto [Store, SH] = It();
  if (SH->Op != OP_STOREREGISTER || SH->Size < OpSize::i32Bit || !IsGPRReload(IR, Load, Store)) {
    return std::nullopt;
  }
  --It;
  auto [Insert, IH] = It();
  if (IH->Op != OP_BFI || SH->Args[0] != IR.WrapNode(Insert)) {
    return std::nullopt;
  }
  const auto* Bfi = IH->C<IROp_Bfi>();
  if (Bfi->Width != 8 || Bfi->lsb != 0) {
    return std::nullopt;
  }
  --It;
  if (It().Header->Op == OP_LOADREGISTER) {
    --It;
  }
  auto [Set, H] = It();
  if (Bfi->Src != IR.WrapNode(Set) || !IsSetcc(IR, H)) {
    return std::nullopt;
  }
  return H->C<IROp_NZCVSelect>()->Cond;
}

// Called after dead PF/AF users and unused ALU results have been removed.
// The returned mask replaces the test's flag demand in the backward walk.
std::optional<unsigned> DeadFlagCalculationEliminination::FoldTestSelect(IREmitter* IREmit, IRListView& IR, Ref Test, IROp_Header* H,
                                                                         Ref Select, uint64_t& Candidates) {
  if (!ReachesSelect(IR, Test, Select, H->Op == OP_CONDSUBNZCV) || H->Size < OpSize::i8Bit || H->Size > OpSize::i64Bit) {
    return std::nullopt;
  }
  auto* SelH = IR.GetOp<IROp_Header>(Select);
  auto* Sel = SelH->CW<IROp_NZCVSelect>();
  if (H->Op == OP_CONDSUBNZCV) {
    if (auto Cond = MultiplyCondition(H, Sel->Cond)) {
      Sel->Cond = *Cond;
      return FlagsForCondClassType(*Cond);
    }
    return std::nullopt;
  }
  const bool IsSub = H->Op == OP_SUBNZCV;
  const bool IsAdd = H->Op == OP_ADDNZCV;
  const bool SelfTest = !IsSub && !IsAdd && H->Args[0] == H->Args[1];
  const auto Immediate = FixedTestImmediate(IR, H->Args[1]);
  if ((IsSub || IsAdd) && !Immediate) {
    return std::nullopt;
  }
  const unsigned Bits = OpSizeAsBits(H->Size);
  const uint64_t Imm = Immediate.value_or(0) & (~0ULL >> (64 - Bits));
  Ref Src = IR.GetNode(H->Args[0]);
  const auto* SrcH = IR.GetOp<IROp_Header>(Src);
  if (SrcH->Op == OP_INLINECONSTANT || SrcH->Op == OP_INLINEENTRYPOINTOFFSET) {
    return std::nullopt;
  }

  // TST clears C and V. CMP against zero sets C and clears V. When
  // this select is the last flag reader, a constant condition can also
  // make an entire vector reduction (e.g. PTEST xmm0, xmm0) dead.
  if (Bits >= 32 && (H->Op == OP_TESTNZ || (IsSub && Imm == 0)) && (SelH->Size == OpSize::i32Bit || SelH->Size == OpSize::i64Bit)) {
    std::optional<bool> TakeTrue;
    switch (Sel->Cond) {
    case CondClass::UGE: TakeTrue = IsSub; break;
    case CondClass::ULT: TakeTrue = !IsSub; break;
    case CondClass::VS:
    case CondClass::FU: TakeTrue = false; break;
    case CondClass::VC:
    case CondClass::FNU: TakeTrue = true; break;
    default: break;
    }
    if (TakeTrue) {
      const auto Value = *TakeTrue ? Sel->TrueVal : Sel->FalseVal;
      const auto* ValueH = IR.GetOp<IROp_Header>(Value);
      Ref Result;
      IREmit->SetWriteCursorBefore(Select);
      if (ValueH->Op == OP_INLINECONSTANT) {
        const uint64_t C = ValueH->C<IROp_InlineConstant>()->Constant;
        Result = IREmit->_Constant(SelH->Size == OpSize::i32Bit ? static_cast<uint32_t>(C) : C);
      } else if (ValueH->Op == OP_LOADREGISTER) {
        // Even an untaken CMOVcc r32 clears the upper 32 bits.
        Result = IR.GetNode(Value);
        if (SelH->Size == OpSize::i32Bit) {
          Result = IREmit->_Bfe(OpSize::i64Bit, 32, 0, Result);
          // The backward walk has already passed the new extract.
          Candidates |= KIND_PARTIAL_REG;
        }
      } else {
        return std::nullopt;
      }
      IREmit->ReplaceUsesWithAfter(Select, Result, IR.at(Select));
      IREmit->Remove(Select);
      return 0;
    }
  }

  // Testing the byte or comparing it to 0/1 is exactly the original
  // condition or its inverse. Keep the SETcc itself if the byte is live.
  if (Bits == 8 && (SelfTest || (IsSub && Imm <= 1)) && (Sel->Cond == CondClass::EQ || Sel->Cond == CondClass::NEQ)) {
    if (auto Cond = MatchSetccByte(IR, Test, Src)) {
      if ((Sel->Cond == CondClass::EQ) != (IsSub && Imm == 1)) {
        Cond = InvertNZCVCondClass(*Cond);
      }
      if (Cond && *Cond != CondClass::AL) {
        Sel->Cond = *Cond;
        return FlagsForCondClassType(*Cond);
      }
    }
  }

  // TST of one bit followed by SETNE extracts that bit. Likewise the sign
  // of a self-test or a subtraction of zero (which cannot overflow).
  if ((SelH->Size != OpSize::i32Bit && SelH->Size != OpSize::i64Bit) || !IsInlineValue(IR, Sel->FalseVal, 0)) {
    return std::nullopt;
  }
  const bool Mask = IsInlineValue(IR, Sel->TrueVal, SelH->Size == OpSize::i32Bit ? 0xFFFF'FFFFULL : ~0ULL);
  if (!Mask && !IsSetcc(IR, SelH)) {
    return std::nullopt;
  }
  unsigned Bit;
  Ref Before = Test;
  if (auto Sign = CompareSignBit(IR, H, Sel->Cond); Sign && Sign->IfSet) {
    Bit = Sign->Bit;
  } else if (IsAdd) {
    return std::nullopt;
  } else if (Sel->Cond == CondClass::NEQ && !SelfTest && !IsSub && std::has_single_bit(Imm)) {
    // Keep the low-half test of a packed PTEST for SimplifySingleHalfVectorTests.
    // Extracting bit zero here would retain the dead carry reduction and CMTST.
    if (Imm == 1 && Bits == 32 && Src->GetUses() == 1 && SrcH->Op == OP_VEXTRACTTOGPR && SrcH->Size == OpSize::i64Bit) {
      const auto* Ext = SrcH->C<IROp_VExtractToGPR>();
      const auto* Cmp = IR.GetOp<IROp_Header>(Ext->Vector);
      const bool IsPackedPTest = (Cmp->Op == OP_VCMPTST && Cmp->ElementSize == OpSize::i32Bit && Cmp->Args[0] == Cmp->Args[1] &&
                                  IR.GetOp<IROp_Header>(Cmp->Args[0])->Op == OP_VUMAXP) ||
                                 (Cmp->Op == OP_VUMAXP && Cmp->ElementSize == OpSize::i32Bit && Cmp->Args[0] == Cmp->Args[1] &&
                                  IR.GetOp<IROp_Header>(Cmp->Args[0])->Op == OP_VUMAXP);
      if (Ext->Index == 0 && IsPackedPTest) {
        return std::nullopt;
      }
    }
    Bit = std::countr_zero(Imm);
  } else if (Sel->Cond == CondClass::NEQ && IsSub && Imm == 0 && SrcH->Op == OP_AND && Src->GetUses() == 1 && SrcH->Size == H->Size) {
    // Narrow TEST can arrive as CMP (x & mask), 0. Insert at the AND so
    // that a register source never needs to live across another write.
    const auto* AndMask = IR.GetOp<IROp_Header>(SrcH->Args[1]);
    const uint64_t BitsSet = AndMask->Op == OP_INLINECONSTANT ? AndMask->C<IROp_InlineConstant>()->Constant : 0;
    if (!std::has_single_bit(BitsSet)) {
      return std::nullopt;
    }
    Bit = std::countr_zero(BitsSet);
    Before = Src;
    Src = IR.GetNode(SrcH->Args[0]);
    if (Bit >= Bits || IR.GetOp<IROp_Header>(Src)->Op != OP_LOADREGISTER) {
      return std::nullopt;
    }
  } else if ((Sel->Cond == CondClass::MI || Sel->Cond == CondClass::SLT) && H->Op != OP_TESTZ && (SelfTest || (IsSub && Imm == 0))) {
    Bit = Bits - 1;
  } else {
    return std::nullopt;
  }
  // SBFX must extend to the result width. UBFX can use X for a high bit
  // because a one-bit unsigned result is zero-extended either way.
  if (Mask && Bit >= OpSizeAsBits(SelH->Size)) {
    return std::nullopt;
  }
  IREmit->SetWriteCursorBefore(Before);
  Ref Result = Mask ? IREmit->_Sbfe(SelH->Size, 1, Bit, Src).Node : IREmit->_Bfe(Bit >= 32 ? OpSize::i64Bit : SelH->Size, 1, Bit, Src).Node;
  IREmit->ReplaceUsesWithAfter(Select, Result, IR.at(Select));
  IREmit->Remove(Select);
  return 0;
}

/**
 * @brief This pass removes dead code locally.
 */
template<bool kAPFLG, bool kSolve, bool kDryRun>
bool DeadFlagCalculationEliminination::ProcessBlock(IREmitter* IREmit, IRListView& CurrentIR, Ref Block, ControlFlowGraph& CFG) {
  uint32_t FlagsRead = FLAG_ALL;

  // Reverse iteration is not yet working with the iterators
  IRListView View = CurrentIR;
  auto BlockIROp = View.GetOp<IR::IROp_CodeBlock>(Block);

  // We grab these nodes this way so we can iterate easily
  auto CodeBegin = View.at(BlockIROp->Begin);
  auto CodeLast = View.at(BlockIROp->Last);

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
  } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
    auto Op = ExitOp->C<IR::IROp_SwitchJump>();
    FlagsRead = CFG.Get(CurrentIR, Op->FallbackBlock)->Flags;
    for (const auto Target : CurrentIR.GetSwitchJumpTargets(Op)) {
      FlagsRead |= CFG.Get(CurrentIR, Target)->Flags;
    }
  }

  // Track the PF/AF liveness consumed by the most recently kept
  // APFLGFromCompare so removing it when promoting its paired narrow compare
  // restores that liveness for subsequent rewrites (e.g. FoldNegImmAddSub).
  Ref LastKeptAPFLG = nullptr;
  uint32_t LastKeptAPFLGLivePA = 0;

  // A select whose outgoing host flags are all dead. Recheck adjacency
  // after DCE before bypassing the test that feeds it.
  Ref LastSelect = nullptr;

  // About the ops that stay
  BlockKinds Candidates = 0;

  // Track single-user RMIF/BFE/TESTNZ consumers of LoadNZCV/LoadNZCVOnly during
  // the backwards walk so single-bit flag saves can be lowered to cset and
  // APFLG bit-26/27 reads stay narrowed even with intervening inline constants.
  struct TrackedLoadNZCV {
    Ref LoadNode;
    Ref UserNode;
    uint8_t EffectiveMask;
    uint8_t UserCount;
  };
  std::array<TrackedLoadNZCV, 8> LoadNZCVUsers {};
  size_t NumTrackedLoads = 0;

  auto RecordLoadNZCVUser = [&](Ref LoadNode, Ref UserNode, uint8_t EffectiveMask) {
    for (size_t i = 0; i < NumTrackedLoads; ++i) {
      if (LoadNZCVUsers[i].LoadNode == LoadNode) {
        if (LoadNZCVUsers[i].UserCount < 2) {
          ++LoadNZCVUsers[i].UserCount;
        }
        return;
      }
    }
    if (NumTrackedLoads < LoadNZCVUsers.size()) {
      LoadNZCVUsers[NumTrackedLoads++] = {
        .LoadNode = LoadNode,
        .UserNode = UserNode,
        .EffectiveMask = EffectiveMask,
        .UserCount = 1,
      };
    }
  };

  auto TakeTrackedLoadNZCV = [&](Ref LoadNode, TrackedLoadNZCV& Out) -> bool {
    for (size_t i = 0; i < NumTrackedLoads; ++i) {
      if (LoadNZCVUsers[i].LoadNode == LoadNode) {
        Out = LoadNZCVUsers[i];
        LoadNZCVUsers[i] = LoadNZCVUsers[--NumTrackedLoads];
        return true;
      }
    }
    return false;
  };

  auto IsGPRWrapLocal = [&](OrderedNodeWrapper W) -> bool {
    const auto Op = CurrentIR.GetOp<IR::IROp_Header>(W)->Op;
    return Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET;
  };

  auto TryInlineOrConstLocal = [&](OrderedNodeWrapper W, uint64_t& Out) -> bool {
    const auto* H = CurrentIR.GetOp<IR::IROp_Header>(W);
    if (H->Op == OP_INLINECONSTANT) {
      Out = H->C<IR::IROp_InlineConstant>()->Constant;
      return true;
    }
    if (H->Op == OP_CONSTANT) {
      Out = H->C<IR::IROp_Constant>()->Constant;
      return true;
    }
    return false;
  };

  // Iterate the block in reverse
  while (true) {
    auto [CodeNode, IROp] = CodeLast();

    // Optimizing flags can cause earlier flag reads to become dead but dead
    // flag reads should not impede optimiation of earlier dead flag writes.
    // We must DCE as we go to ensure we converge in a single iteration.
    //
    // Most of the ops that stay don't read or write flags, so there is nothing to classify. Only SolveFromNothingLive looks at two of them,
    // which can extract PF or AF from a LoadNZCV.
    const uint8_t Traits = OpTraits[IROp->Op];
    bool Eliminated = EliminateDeadCode<kDryRun>(IREmit, View, CodeNode, IROp, Traits);
    if (!Eliminated && ((Traits & (TRAIT_FLAGS | TRAIT_ADD_SUB)) || (kAPFLG && kSolve && (IROp->Op == OP_BFE || IROp->Op == OP_SBFE)))) {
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
      if (kAPFLG && !(FlagsRead & (FLAG_P | FLAG_A)) && (IROp->Op == OP_CONDADDNZCV || IROp->Op == OP_CONDSUBNZCV)) {
        Info = FlagInfo::Pack({
          .Read = Info.Read() & ~(FLAG_P | FLAG_A),
          .Write = Info.Write(),
          .CanEliminate = Info.CanEliminate(),
          .Replacement = Info.Replacement(),
          .ReplacementNoWrite = Info.ReplacementNoWrite(),
        });
      }

      // Narrow ShiftFlags and RotateFlags to only the live output flags.
      if (IROp->Op == OP_SHIFTFLAGS) {
        auto* Op = IROp->CW<IR::IROp_ShiftFlags>();
        uint32_t EffectiveLive = Op->LiveFlags & FlagsRead & (FLAG_NZCV | FLAG_P);
        if (!kAPFLG && Uses<kDryRun>(CurrentIR, CodeNode) > 0) {
          EffectiveLive |= FLAG_P;
        }
        if (EffectiveLive == 0) {
          Info = FlagInfo::Pack({.Write = 0, .CanEliminate = true});
        } else {
          if constexpr (!kDryRun) {
            Op->LiveFlags = static_cast<uint8_t>(EffectiveLive);
            // Free dead Src1/PFInput live ranges so RA avoids copies and dead LoadPF.
            if ((EffectiveLive & (FLAG_C | FLAG_V)) == 0 && Op->Src1 != Op->Result) {
              IREmit->ReplaceNodeArgument(CodeNode, IR::IROp_ShiftFlags::Src1_Index, CurrentIR.GetNode(Op->Result));
            }
            if (!kAPFLG && (EffectiveLive & FLAG_P) == 0 && Op->PFInput != Op->Result) {
              IREmit->ReplaceNodeArgument(CodeNode, IR::IROp_ShiftFlags::PFInput_Index, CurrentIR.GetNode(Op->Result));
            }
            // Skip redundant shift-count masking in ShiftFlags when Src2 is already known to fit in ShiftMask.
            if (Op->NeedMask && !Op->Src2.IsInvalid()) {
              const uint64_t ShiftMask = Op->Size == OpSize::i64Bit ? 0x3f : 0x1f;
              const uint32_t ShiftMaskBits = Op->Size == OpSize::i64Bit ? 6 : 5;
              const auto* Src2Op = CurrentIR.GetOp<IROp_Header>(Op->Src2);
              if (Src2Op->Op == OP_BFE && Src2Op->Size >= OpSize::i32Bit && Src2Op->C<IR::IROp_Bfe>()->Width <= ShiftMaskBits) {
                Op->NeedMask = false;
              } else if ((Src2Op->Op == OP_AND || Src2Op->Op == OP_ANDWITHFLAGS || Src2Op->Op == OP_ANDN || Src2Op->Op == OP_ANDNWITHFLAGS) &&
                         Src2Op->Size >= OpSize::i32Bit) {
                const unsigned NumMaskArgs = (Src2Op->Op == OP_ANDN || Src2Op->Op == OP_ANDNWITHFLAGS) ? 1U : 2U;
                for (unsigned i = 0; i < NumMaskArgs; ++i) {
                  const auto* Src = CurrentIR.GetOp<IROp_Header>(Src2Op->Args[i]);
                  uint64_t MaskConst {};
                  bool HasConst = false;
                  if (Src->Op == OP_INLINECONSTANT) {
                    MaskConst = Src->C<IR::IROp_InlineConstant>()->Constant;
                    HasConst = true;
                  } else if (Src->Op == OP_CONSTANT) {
                    MaskConst = Src->C<IR::IROp_Constant>()->Constant;
                    HasConst = true;
                  }
                  if (HasConst) {
                    if (Src2Op->Size == OpSize::i32Bit) {
                      MaskConst &= 0xFFFF'FFFFULL;
                    }
                    if ((MaskConst & ~ShiftMask) == 0) {
                      Op->NeedMask = false;
                      break;
                    }
                  }
                }
              }
            }
          }
          const bool NeedTest = (EffectiveLive & (FLAG_N | FLAG_Z)) != 0 || (kAPFLG && (EffectiveLive & FLAG_P) != 0);
          unsigned Read = EffectiveLive;
          unsigned Write = ((EffectiveLive & FLAG_NZCV) ? FLAG_NZCV : 0U) | (EffectiveLive & FLAG_P);
          if (kAPFLG && NeedTest) {
            Write |= FLAG_NZCV | FLAG_P | FLAG_A;
            Read |= (FlagsRead & (FLAG_P | FLAG_A));
          }
          Info = FlagInfo::Pack({
            .Read = Read,
            .Write = Write,
            .CanEliminate = true,
          });
        }
      } else if (IROp->Op == OP_ROTATEFLAGS) {
        auto* Op = IROp->CW<IR::IROp_RotateFlags>();
        const uint32_t EffectiveLive = Op->LiveFlags & FlagsRead & (FLAG_C | FLAG_V);
        if (EffectiveLive == 0) {
          Info = FlagInfo::Pack({.Write = 0, .CanEliminate = true});
        } else {
          constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0U);
          const bool PreserveOther = (FlagsRead & (HostFlags & ~EffectiveLive)) != 0;
          if constexpr (!kDryRun) {
            Op->LiveFlags = static_cast<uint8_t>(EffectiveLive);
            if (!PreserveOther) {
              Op->PreserveOtherFlags = false;
            }
          }
          Info = FlagInfo::Pack({
            .Read = EffectiveLive,
            .Write = PreserveOther ? EffectiveLive : HostFlags,
            .CanEliminate = true,
          });
        }
      }

      // Single-bit LoadNZCV/LoadNZCVOnly lowering (cset) and APFLG bit-26/27 narrowing.
      bool NarrowedLoadNZCV = false;
      if (IROp->Op == OP_LOADNZCV || IROp->Op == OP_LOADNZCVONLY) {
        TrackedLoadNZCV Tracked {};
        const bool HasTracked = TakeTrackedLoadNZCV(CodeNode, Tracked);
        if (HasTracked && Tracked.UserCount == 1 && Uses<kDryRun>(CurrentIR, CodeNode) == 1) {
          Ref UserNode = Tracked.UserNode;
          auto* UserOp = CurrentIR.GetOp<IROp_Header>(UserNode);
          auto MapNZCVBit = [](unsigned Bit, CondClass& OutCond, unsigned& OutFlag) -> bool {
            switch (Bit) {
            case 28:
              OutCond = CondClass::VS;
              OutFlag = FLAG_V;
              return true;
            case 29:
              OutCond = CondClass::UGE;
              OutFlag = FLAG_C;
              return true;
            case 30:
              OutCond = CondClass::EQ;
              OutFlag = FLAG_Z;
              return true;
            case 31:
              OutCond = CondClass::MI;
              OutFlag = FLAG_N;
              return true;
            default: return false;
            }
          };

          if (UserOp->Op == OP_RMIFNZCV && std::has_single_bit(Tracked.EffectiveMask)) {
            auto* Rmif = UserOp->CW<IR::IROp_RmifNZCV>();
            const unsigned DestBit = std::countr_zero(Tracked.EffectiveMask);
            const unsigned SrcBit = (Rmif->Rotate + DestBit) & 63U;
            CondClass Cond {};
            unsigned SingleFlag {};
            if (MapNZCVBit(SrcBit, Cond, SingleFlag)) {
              if constexpr (kDryRun) {
                Info = FlagInfo::Pack({.Read = SingleFlag});
                NarrowedLoadNZCV = true;
              } else {
                IREmit->SetWriteCursorBefore(CodeNode);
                Ref One = IREmit->_InlineConstant(1);
                Ref Zero = IREmit->_InlineConstant(0);
                Ref NewSel = IREmit->_NZCVSelect(OpSize::i32Bit, Cond, One, Zero);
                IREmit->ReplaceUsesWithAfter(CodeNode, NewSel, CurrentIR.at(CodeNode));
                Rmif->Rotate = static_cast<uint8_t>((64U - DestBit) & 63U);
                RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                Candidates |= KIND_AXFLAG_CONSUMER;
                Eliminated = true;
                NarrowedLoadNZCV = true;
              }
            }
          } else if (UserOp->Op == OP_BFE && Uses<kDryRun>(CurrentIR, UserNode) > 0) {
            const auto* Bfe = UserOp->C<IR::IROp_Bfe>();
            if (kAPFLG && Bfe->lsb >= 26 && (Bfe->lsb + Bfe->Width) <= 28) {
              const unsigned Lo = Bfe->lsb;
              const unsigned Hi = Bfe->lsb + Bfe->Width;
              const unsigned ReadPA = ((Lo <= 26 && 26 < Hi) ? FLAG_P : 0U) | ((Lo <= 27 && 27 < Hi) ? FLAG_A : 0U);
              Info = FlagInfo::Pack({.Read = ReadPA});
              NarrowedLoadNZCV = true;
            } else if (Bfe->Width == 1 && Bfe->lsb >= 28 && Bfe->lsb <= 31) {
              CondClass Cond {};
              unsigned SingleFlag {};
              if (MapNZCVBit(Bfe->lsb, Cond, SingleFlag)) {
                if constexpr (kDryRun) {
                  Info = FlagInfo::Pack({.Read = SingleFlag});
                  NarrowedLoadNZCV = true;
                } else {
                  const OpSize SelSize = (UserOp->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
                  IREmit->SetWriteCursorBefore(CodeNode);
                  Ref One = IREmit->_InlineConstant(1);
                  Ref Zero = IREmit->_InlineConstant(0);
                  Ref NewSel = IREmit->_NZCVSelect(SelSize, Cond, One, Zero);
                  IREmit->ReplaceUsesWithAfter(UserNode, NewSel, CurrentIR.at(UserNode));
                  IREmit->Remove(UserNode);
                  RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                  Candidates |= KIND_AXFLAG_CONSUMER;
                  Eliminated = true;
                  NarrowedLoadNZCV = true;
                }
              }
            }
          } else if (kAPFLG && UserOp->Op == OP_TESTNZ && UserOp->Size >= OpSize::i32Bit) {
            const auto* RHS = CurrentIR.GetOp<IROp_Header>(UserOp->Args[1]);
            if (RHS->Op == OP_INLINECONSTANT) {
              const uint64_t C = RHS->C<IR::IROp_InlineConstant>()->Constant;
              if (C != 0 && (C & ~((1ULL << 26) | (1ULL << 27))) == 0) {
                const unsigned ReadPA = ((C & (1ULL << 26)) ? FLAG_P : 0U) | ((C & (1ULL << 27)) ? FLAG_A : 0U);
                Info = FlagInfo::Pack({.Read = ReadPA});
                NarrowedLoadNZCV = true;
              }
            }
          }
        }
      }

      // APFLG: a LoadNZCV reads PF/AF only for users of bits 26/27, such as
      // the PF/AF a following ADCX/ADOX keeps. RMIF #28 reads bits 28-31.
      if (kAPFLG && kSolve && !NarrowedLoadNZCV && IROp->Op == OP_LOADNZCV) {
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

      // Dead-OF narrow FlagM INC/DEC sign-extension elimination:
      // OP_SETSMALLNZV(i8/i16, Add/Sub(i32, Sbfe(Bits, 0, RawDest), Src2)) only needs
      // sign-extension of RawDest to compute V = Res[Bits] ^ Res[Bits-1]. When V is dead
      // and every user of Result only observes bits [Bits-1:0], bypass the Sbfe (sxtb/sxth).
      if constexpr (!kDryRun) {
        if (!Eliminated && IROp->Op == OP_SETSMALLNZV && (PreFlagsRead & FLAG_V) == 0 &&
            (IROp->Size == OpSize::i8Bit || IROp->Size == OpSize::i16Bit) && IsGPRWrapLocal(IROp->Args[0])) {
          const uint32_t Bits = IR::OpSizeAsBits(IROp->Size);
          const OrderedNodeWrapper ResWrap = IROp->Args[0];
          Ref ResNode = CurrentIR.GetNode(ResWrap);
          const auto* ResH = CurrentIR.GetOp<IROp_Header>(ResNode);
          if ((ResH->Op == OP_ADD || ResH->Op == OP_SUB) && ResH->Size == OpSize::i32Bit && IsGPRWrapLocal(ResH->Args[0])) {
            const OrderedNodeWrapper SbfeWrap = ResH->Args[0];
            Ref SbfeNode = CurrentIR.GetNode(SbfeWrap);
            const auto* SbfeH = CurrentIR.GetOp<IROp_Header>(SbfeNode);
            if (SbfeH->Op == OP_SBFE && SbfeH->Size == OpSize::i32Bit) {
              const auto* Sbfe = SbfeH->C<IR::IROp_Sbfe>();
              if (Sbfe->Width == Bits && Sbfe->lsb == 0 && IsGPRWrapLocal(Sbfe->Src)) {
                Ref RawDestNode = CurrentIR.GetNode(Sbfe->Src);
                int RawGPR = -1;
                const auto* RawH = CurrentIR.GetOp<IROp_Header>(RawDestNode);
                if (RawH->Op == OP_LOADREGISTER) {
                  const auto* LoadOp = RawH->C<IR::IROp_LoadRegister>();
                  if ((LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed) && LoadOp->Reg < 32) {
                    RawGPR = LoadOp->Reg;
                  }
                }

                uint32_t MatchedResUses = 0;
                uint32_t MatchedSbfeUses = 0;
                bool AllSafe = true;
                bool RawClobbered = false;
                std::array<Ref, 4> StoreAFUsers {};
                uint32_t StoreAFCount = 0;

                for (OrderedNodeWrapper W = SbfeNode->Header.Next; !W.IsInvalid();) {
                  Ref UNode = CurrentIR.GetNode(W);
                  const auto* UOp = CurrentIR.GetOp<IROp_Header>(UNode);
                  if (UOp->Op == OP_ENDBLOCK) {
                    break;
                  }

                  if (RawGPR >= 0 && UOp->Op == OP_STOREREGISTER) {
                    const auto Phys = PhysicalRegister(UNode);
                    if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == RawGPR) {
                      RawClobbered = true;
                    }
                  }

                  const uint8_t NumArgs = IR::GetArgs(UOp->Op);
                  uint32_t ResRefs = 0;
                  uint32_t SbfeRefs = 0;
                  for (uint8_t i = 0; i < NumArgs; ++i) {
                    if (UOp->Args[i] == ResWrap) {
                      ++ResRefs;
                    }
                    if (UOp->Args[i] == SbfeWrap) {
                      ++SbfeRefs;
                    }
                  }

                  if (SbfeRefs > 0) {
                    if (RawClobbered) {
                      AllSafe = false;
                      break;
                    }
                    if (UNode == ResNode && SbfeRefs == 1 && UOp->Args[0] == SbfeWrap) {
                      MatchedSbfeUses += 1;
                    } else if (UOp->Op == OP_STOREAF && SbfeRefs == 1 && UOp->Args[0] == SbfeWrap && StoreAFCount < StoreAFUsers.size()) {
                      StoreAFUsers[StoreAFCount++] = UNode;
                      MatchedSbfeUses += 1;
                    } else {
                      AllSafe = false;
                      break;
                    }
                  }

                  if (ResRefs > 0) {
                    bool SafeResUser = false;
                    if (ResRefs == 1) {
                      if (UNode == CodeNode) {
                        SafeResUser = true;
                      } else if (UOp->Op == OP_STOREPF || UOp->Op == OP_PARITY) {
                        SafeResUser = UOp->Args[0] == ResWrap;
                      } else if (UOp->Op == OP_BFI) {
                        const auto* Bfi = UOp->C<IR::IROp_Bfi>();
                        SafeResUser = Bfi->Src == ResWrap && Bfi->Dest != ResWrap && Bfi->Width <= Bits;
                      } else if (UOp->Op == OP_BFXIL) {
                        const auto* Bfxil = UOp->C<IR::IROp_Bfxil>();
                        SafeResUser = Bfxil->Src == ResWrap && Bfxil->Dest != ResWrap && (Bfxil->lsb + Bfxil->Width) <= Bits;
                      } else if (UOp->Op == OP_BFE) {
                        const auto* Bfe = UOp->C<IR::IROp_Bfe>();
                        SafeResUser = Bfe->Src == ResWrap && (Bfe->lsb + Bfe->Width) <= Bits;
                      } else if (UOp->Op == OP_STOREMEM || UOp->Op == OP_STOREMEMTSO) {
                        SafeResUser = UOp->Args[0] == ResWrap && UOp->Size <= IROp->Size;
                      }
                    }
                    if (!SafeResUser) {
                      AllSafe = false;
                      break;
                    }
                    MatchedResUses += ResRefs;
                  }
                  W = UNode->Header.Next;
                }

                if (AllSafe && MatchedResUses == ResNode->GetUses() && MatchedSbfeUses == SbfeNode->GetUses()) {
                  IREmit->ReplaceNodeArgument(ResNode, 0, RawDestNode);
                  for (uint32_t i = 0; i < StoreAFCount; ++i) {
                    IREmit->ReplaceNodeArgument(StoreAFUsers[i], 0, RawDestNode);
                  }
                  IREmit->Remove(SbfeNode);
                }
              }
            }
          }
        }
      }

      if (!Eliminated && !Info.Trivial()) {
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

        if (IROp->Op == OP_CMPPAIRZ && !Eliminated && !kDryRun) {
          auto* Op = IROp->CW<IR::IROp_CmpPairZ>();
          uint8_t NewMask = (PreFlagsRead & (FLAG_N | FLAG_C | FLAG_V)) ? 0x1U : 0U;
          if constexpr (kAPFLG) {
            if (PreFlagsRead & (FLAG_P | FLAG_A)) {
              NewMask |= 0x2U;
            }
          }
          const uint8_t Masked = static_cast<uint8_t>(Op->PreserveMask & NewMask);
          if (Masked != Op->PreserveMask) {
            Op->PreserveMask = Masked;
            Info = Classify<kAPFLG>(IROp);
          }
        }

        // RmifNZCV dead-CF ADCX / dead-OF ADOX elimination + live-mask narrowing.
        if (IROp->Op == OP_RMIFNZCV && !Eliminated) {
          auto* Rmif = IROp->CW<IR::IROp_RmifNZCV>();
          const auto* RmifSrcH = CurrentIR.GetOp<IROp_Header>(Rmif->Src);
          const bool SrcIsLoadNZCV = RmifSrcH->Op == OP_LOADNZCV || RmifSrcH->Op == OP_LOADNZCVONLY;

          if constexpr (!kDryRun) {
            // If RmifNZCV restores every live NZCV flag directly from LoadNZCV (Rotate == 28),
            // try eliminating the entire flag-save/restore for dead-CF ADCX or dead-OF ADOX.
            if (SrcIsLoadNZCV && Rmif->Rotate == 28 && (PreFlagsRead & FLAG_NZCV & ~Rmif->Mask) == 0 &&
                (!kAPFLG || (PreFlagsRead & (FLAG_P | FLAG_A)) == 0)) {
              Ref LoadNode = CurrentIR.GetNode(Rmif->Src);
              Ref AdcNode = nullptr;
              Ref CondSub1 = nullptr;
              Ref CondSub2 = nullptr;
              bool SawCarryInvert = false;
              bool Safe = true;
              bool ReachedLoad = false;

              auto Walk = CodeNode->Header.Previous;
              for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                Ref WNode = CurrentIR.GetNode(Walk);
                if (WNode == LoadNode) {
                  ReachedLoad = true;
                  break;
                }
                const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                  Safe = false;
                  break;
                }
                if (WH->Op == OP_ADCWITHFLAGS || WH->Op == OP_ADC) {
                  if (AdcNode != nullptr || CondSub1 != nullptr) {
                    Safe = false;
                    break;
                  }
                  AdcNode = WNode;
                } else if (WH->Op == OP_CARRYINVERT) {
                  if (AdcNode == nullptr || CondSub1 != nullptr || (PreFlagsRead & FLAG_C) != 0) {
                    Safe = false;
                    break;
                  }
                  SawCarryInvert = true;
                } else if (WH->Op == OP_CONDSUBNZCV) {
                  if (AdcNode == nullptr) {
                    if (CondSub2 != nullptr || WNode->GetUses() != 0) {
                      Safe = false;
                      break;
                    }
                    CondSub2 = WNode;
                  } else {
                    const auto* CS = WH->C<IR::IROp_CondSubNZCV>();
                    uint64_t C0 {}, C1 {};
                    if (CondSub1 != nullptr || SawCarryInvert || (CS->Cond != CondClass::FU && CS->Cond != CondClass::VS) || CS->FalseNZCV != 0 ||
                        !TryInlineOrConstLocal(CS->Src1, C0) || C0 != 0 || !TryInlineOrConstLocal(CS->Src2, C1) || C1 != 0) {
                      Safe = false;
                      break;
                    }
                    CondSub1 = WNode;
                  }
                } else {
                  const FlagInfo WInfo = Classify<kAPFLG>(const_cast<IROp_Header*>(WH));
                  if (WInfo.Write() != 0 || WInfo.Read() != 0) {
                    Safe = false;
                    break;
                  }
                }
                Walk = WNode->Header.Previous;
              }

              if (Safe && ReachedLoad && AdcNode != nullptr) {
                auto* AdcH = CurrentIR.GetOp<IROp_Header>(AdcNode);
                if (CondSub1 == nullptr && CondSub2 == nullptr && (PreFlagsRead & FLAG_C) == 0) {
                  // Dead-CF ADCX with live preserved flags: downgrade AdcWithFlags -> Adc and drop RmifNZCV.
                  if (AdcH->Op == OP_ADCWITHFLAGS) {
                    AdcH->Op = OP_ADC;
                  }
                  RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                  Eliminated = true;
                } else if (CondSub1 != nullptr && !SawCarryInvert && (PreFlagsRead & FLAG_V) == 0 &&
                           (AdcH->Size == OpSize::i32Bit || AdcH->Size == OpSize::i64Bit) && IsGPRWrapLocal(AdcH->Args[0]) &&
                           IsGPRWrapLocal(AdcH->Args[1])) {
                  // Dead-OF ADOX with live preserved flags: lower to cinc(vs) + add and drop flag save/restore.
                  Ref SrcNode = CurrentIR.GetNode(AdcH->Args[0]);
                  Ref BeforeNode = CurrentIR.GetNode(AdcH->Args[1]);
                  IREmit->SetWriteCursorBefore(AdcNode);
                  Ref Inc = IREmit->_NZCVSelectIncrement(AdcH->Size, CondClass::FNU, BeforeNode, BeforeNode);
                  Ref Sum = IREmit->_Add(AdcH->Size, SrcNode, Inc);
                  IREmit->ReplaceUsesWithAfter(AdcNode, Sum, CurrentIR.at(AdcNode));
                  IREmit->Remove(AdcNode);
                  IREmit->Remove(CondSub1);
                  if (CondSub2) {
                    IREmit->Remove(CondSub2);
                  }
                  RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                  Eliminated = true;
                }
              }
            }
          }

          if (!Eliminated) {
            // General no-op flag save/restore elision (FlagM RmifNZCV):
            // If RmifNZCV restores flag bits from LoadNZCV (Rotate == 28) or a single-flag
            // NZCVSelect (e.g. INC/DEC preserving CF when NZV are dead and only CF is live),
            // and every intervening op writing any bit in Rmif->Mask has its flag writes dead
            // and can be downgraded to a non-flag op or eliminated, downgrade/eliminate them
            // and drop the redundant save/restore (or replace inverted-C cset+rmif with cfinv).
            if constexpr (!kDryRun) {
              bool IsIdentityRestore = false;
              bool IsInvertedCRestore = false;
              Ref SaveNode = nullptr;

              if (SrcIsLoadNZCV && Rmif->Rotate == 28) {
                IsIdentityRestore = true;
                SaveNode = CurrentIR.GetNode(Rmif->Src);
              } else if (std::has_single_bit(Rmif->Mask) && RmifSrcH->Op == OP_NZCVSELECT) {
                const unsigned DestBit = std::countr_zero(Rmif->Mask);
                if (((Rmif->Rotate + DestBit) & 63U) == 0) {
                  uint64_t C0 {}, C1 {};
                  if (TryInlineOrConstLocal(RmifSrcH->Args[0], C0) && TryInlineOrConstLocal(RmifSrcH->Args[1], C1) &&
                      ((C0 == 1 && C1 == 0) || (C0 == 0 && C1 == 1))) {
                    CondClass EffCond = RmifSrcH->C<IR::IROp_NZCVSelect>()->Cond;
                    if (C0 == 0 && C1 == 1) {
                      switch (EffCond) {
                      case CondClass::UGE: EffCond = CondClass::ULT; break;
                      case CondClass::ULT: EffCond = CondClass::UGE; break;
                      case CondClass::EQ: EffCond = CondClass::NEQ; break;
                      case CondClass::NEQ: EffCond = CondClass::EQ; break;
                      case CondClass::MI: EffCond = CondClass::PL; break;
                      case CondClass::PL: EffCond = CondClass::MI; break;
                      case CondClass::VS: EffCond = CondClass::VC; break;
                      case CondClass::VC: EffCond = CondClass::VS; break;
                      default: EffCond = CondClass::AL; break;
                      }
                    }
                    if ((Rmif->Mask == FLAG_C && EffCond == CondClass::UGE) || (Rmif->Mask == FLAG_V && EffCond == CondClass::VS) ||
                        (Rmif->Mask == FLAG_Z && EffCond == CondClass::EQ) || (Rmif->Mask == FLAG_N && EffCond == CondClass::MI)) {
                      IsIdentityRestore = true;
                      SaveNode = CurrentIR.GetNode(Rmif->Src);
                    } else if (Rmif->Mask == FLAG_C && EffCond == CondClass::ULT && CurrentIR.GetNode(Rmif->Src)->GetUses() == 1) {
                      IsInvertedCRestore = true;
                      SaveNode = CurrentIR.GetNode(Rmif->Src);
                    }
                  }
                }
              }

              if ((IsIdentityRestore || IsInvertedCRestore) && SaveNode) {
                uint32_t LocalLive = PreFlagsRead & ~Rmif->Mask;
                std::array<Ref, 8> ToDowngrade {};
                std::array<Ref, 8> ToEliminate {};
                size_t NumDowngrade = 0;
                size_t NumEliminate = 0;
                bool Safe = true;
                bool ReachedSave = false;

                auto Walk = CodeNode->Header.Previous;
                for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                  Ref WNode = CurrentIR.GetNode(Walk);
                  if (WNode == SaveNode) {
                    ReachedSave = true;
                    break;
                  }
                  auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                  if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                    Safe = false;
                    break;
                  }
                  const FlagInfo WInfo = Classify<kAPFLG>(WH);
                  if ((WInfo.Write() & Rmif->Mask) == 0) {
                    LocalLive &= ~WInfo.Write();
                    LocalLive |= WInfo.Read();
                  } else if ((LocalLive & WInfo.Write()) == 0) {
                    if (WH->Op == OP_INVALIDATEFLAGS) {
                      Safe = false;
                      break;
                    }
                    if (WInfo.Replacement() && NumDowngrade < ToDowngrade.size()) {
                      ToDowngrade[NumDowngrade++] = WNode;
                      LocalLive |= WInfo.Read();
                    } else if (WInfo.CanEliminate() && WNode->GetUses() == 0 && WH->Op != OP_SHIFTFLAGS && WH->Op != OP_ROTATEFLAGS &&
                               WH->Op != OP_CMPPAIRZ && NumEliminate < ToEliminate.size()) {
                      ToEliminate[NumEliminate++] = WNode;
                    } else {
                      Safe = false;
                      break;
                    }
                  } else {
                    Safe = false;
                    break;
                  }
                  Walk = WNode->Header.Previous;
                }

                if (Safe && ReachedSave) {
                  for (size_t i = 0; i < NumDowngrade; ++i) {
                    auto* DH = CurrentIR.GetOp<IROp_Header>(ToDowngrade[i]);
                    DH->Op = Classify<kAPFLG>(DH).Replacement();
                  }
                  for (size_t i = 0; i < NumEliminate; ++i) {
                    IREmit->Remove(ToEliminate[i]);
                  }
                  if (IsInvertedCRestore) {
                    // Replace cset(ULT) + rmif(63, C) with 1-insn cfinv; inserted right before
                    // CodeNode so the next backward iteration processes (and can cancel/fold) it.
                    IREmit->SetWriteCursorBefore(CodeNode);
                    IREmit->_CarryInvert();
                  }
                  RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                  Eliminated = true;
                }
              }
            }
          }

          if (!Eliminated) {
            const uint8_t NeededMask = static_cast<uint8_t>(Rmif->Mask & PreFlagsRead);
            if constexpr (!kDryRun) {
              if (NeededMask != Rmif->Mask && NeededMask != 0) {
                Rmif->Mask = NeededMask;
                Info = Classify<kAPFLG>(IROp);
              }
              // Dead-bit XorShift peeling on RMIF: if every bit selected by Rmif->Mask
              // lies strictly below ShiftAmount of an LSL XorShift(Base, Val, LSL, ShiftAmount),
              // the XOR cannot affect any live flag bit (e.g., dead-OF 64-bit RCR by 1).
              if (Rmif->Mask != 0 && IsGPRWrapLocal(Rmif->Src)) {
                Ref RmifSrcNode = CurrentIR.GetNode(Rmif->Src);
                const auto* XSHeader = CurrentIR.GetOp<IROp_Header>(RmifSrcNode);
                if (XSHeader->Op == OP_XORSHIFT && XSHeader->Size == OpSize::i64Bit) {
                  const auto* XS = XSHeader->C<IR::IROp_XorShift>();
                  if (XS->Shift == ShiftType::LSL && XS->ShiftAmount > 0 && IsGPRWrapLocal(XS->Src1)) {
                    bool AllBelowShift = true;
                    for (uint32_t b = 0; b < 4; ++b) {
                      if ((Rmif->Mask & (1U << b)) != 0 && (((Rmif->Rotate + b) & 63U) >= XS->ShiftAmount)) {
                        AllBelowShift = false;
                        break;
                      }
                    }
                    if (AllBelowShift) {
                      Ref BaseNode = CurrentIR.GetNode(XS->Src1);
                      bool BaseSafe = true;
                      const auto* BaseH = CurrentIR.GetOp<IROp_Header>(BaseNode);
                      if (BaseH->Op == OP_LOADREGISTER) {
                        const auto* LoadOp = BaseH->C<IR::IROp_LoadRegister>();
                        if ((LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed) && LoadOp->Reg < 32) {
                          for (OrderedNodeWrapper W = RmifSrcNode->Header.Next; !W.IsInvalid();) {
                            Ref WNode = CurrentIR.GetNode(W);
                            if (WNode == CodeNode) {
                              break;
                            }
                            const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                            if (WH->Op == OP_STOREREGISTER) {
                              const auto Phys = PhysicalRegister(WNode);
                              if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == LoadOp->Reg) {
                                BaseSafe = false;
                                break;
                              }
                            }
                            W = WNode->Header.Next;
                          }
                        }
                      }
                      if (BaseSafe) {
                        IREmit->ReplaceNodeArgument(CodeNode, 0, BaseNode);
                        if (RmifSrcNode->GetUses() == 0) {
                          IREmit->Remove(RmifSrcNode);
                        }
                      }
                    }
                  }
                }
              }
            }
            if (SrcIsLoadNZCV && NeededMask != 0) {
              RecordLoadNZCVUser(CurrentIR.GetNode(Rmif->Src), CodeNode, NeededMask);
            }
          }
        }

        // Non-FlagM partial-bit StoreNZCV precision & no-op flag save/restore elision:
        // 1) StoreNZCV(Bfi...(LoadNZCV(), ...)) with no intervening host-flag writes only
        //    effectively modifies the bits covered by the Bfi chain; if none of those bits
        //    are live in PreFlagsRead, StoreNZCV is a complete no-op (also monotonic in kDryRun,
        //    letting SolveFromNothingLive eliminate dead non-FlagM dec/inc CF saves in loops).
        // 2) StoreNZCV(Bfi(LoadNZCV(), OldCF, 29, 1)) where only FLAG_C is live and OldCF is
        //    identity-C NZCVSelect: downgrade intervening dead-NZV flag writers and drop the
        //    entire cset + mrs + bfi + msr sequence.
        if (IROp->Op == OP_STORENZCV && !Eliminated && IsGPRWrapLocal(IROp->Args[0])) {
          constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0U);
          auto BfiBitsToFlags = [](unsigned Lo, unsigned Width) -> uint32_t {
            const unsigned Hi = Lo + Width;
            uint32_t Mask = 0;
            if (Lo <= 28 && 28 < Hi) {
              Mask |= FLAG_V;
            }
            if (Lo <= 29 && 29 < Hi) {
              Mask |= FLAG_C;
            }
            if (Lo <= 30 && 30 < Hi) {
              Mask |= FLAG_Z;
            }
            if (Lo <= 31 && 31 < Hi) {
              Mask |= FLAG_N;
            }
            if constexpr (kAPFLG) {
              if (Lo <= 26 && 26 < Hi) {
                Mask |= FLAG_P;
              }
              if (Lo <= 27 && 27 < Hi) {
                Mask |= FLAG_A;
              }
            }
            return Mask;
          };

          Ref Cur = CurrentIR.GetNode(IROp->Args[0]);
          [[maybe_unused]] bool SingleUseChain = true;
          bool HasOuterXorC = false;
          if constexpr (!kDryRun) {
            const auto* OuterH = CurrentIR.GetOp<IROp_Header>(Cur);
            uint64_t XorMask {};
            if (OuterH->Op == OP_XOR && IsGPRWrapLocal(OuterH->Args[0]) && TryInlineOrConstLocal(OuterH->Args[1], XorMask) &&
                XorMask == (1ULL << 29)) {
              SingleUseChain = SingleUseChain && Cur->GetUses() == 1;
              HasOuterXorC = true;
              Cur = CurrentIR.GetNode(OuterH->Args[0]);
            }
          }

          uint32_t ModifiedMask = HasOuterXorC ? FLAG_C : 0U;
          Ref FirstBfiSrc = nullptr;
          unsigned BfiCount = 0;
          while (BfiCount < 4) {
            const auto* CurH = CurrentIR.GetOp<IROp_Header>(Cur);
            if (CurH->Op != OP_BFI) {
              break;
            }
            if constexpr (!kDryRun) {
              SingleUseChain = SingleUseChain && Cur->GetUses() == 1;
            }
            const auto* Bfi = CurH->C<IR::IROp_Bfi>();
            ModifiedMask |= BfiBitsToFlags(Bfi->lsb, Bfi->Width);
            if (BfiCount == 0 && Bfi->Width == 1 && Bfi->lsb == 29 && IsGPRWrapLocal(Bfi->Src)) {
              FirstBfiSrc = CurrentIR.GetNode(Bfi->Src);
            }
            if (!IsGPRWrapLocal(Bfi->Dest)) {
              Cur = nullptr;
              break;
            }
            Cur = CurrentIR.GetNode(Bfi->Dest);
            ++BfiCount;
          }

          auto TryDowngradeToSave = [&](Ref StopBefore, Ref SaveNode, uint32_t LiveAfterStore) -> bool {
            uint32_t LocalLive = LiveAfterStore & ~FLAG_C;
            std::array<Ref, 8> ToDowngrade {};
            std::array<Ref, 8> ToEliminate {};
            size_t NumDowngrade = 0;
            size_t NumEliminate = 0;
            bool Safe = true;
            bool ReachedSave = false;

            auto SWalk = StopBefore->Header.Previous;
            for (uint32_t Steps = 0; Steps < 16 && !SWalk.IsInvalid(); ++Steps) {
              Ref WNode = CurrentIR.GetNode(SWalk);
              if (WNode == SaveNode) {
                ReachedSave = true;
                break;
              }
              auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
              if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                Safe = false;
                break;
              }
              const FlagInfo WInfo = Classify<kAPFLG>(WH);
              if ((WInfo.Write() & FLAG_C) == 0) {
                LocalLive &= ~WInfo.Write();
                LocalLive |= WInfo.Read();
              } else if ((LocalLive & WInfo.Write()) == 0) {
                if (WH->Op == OP_INVALIDATEFLAGS) {
                  Safe = false;
                  break;
                }
                if (WInfo.Replacement() && NumDowngrade < ToDowngrade.size()) {
                  ToDowngrade[NumDowngrade++] = WNode;
                  LocalLive |= WInfo.Read();
                } else if (WInfo.CanEliminate() && WNode->GetUses() == 0 && WH->Op != OP_SHIFTFLAGS && WH->Op != OP_ROTATEFLAGS &&
                           WH->Op != OP_CMPPAIRZ && NumEliminate < ToEliminate.size()) {
                  ToEliminate[NumEliminate++] = WNode;
                } else {
                  Safe = false;
                  break;
                }
              } else {
                Safe = false;
                break;
              }
              SWalk = WNode->Header.Previous;
            }

            if (!Safe || !ReachedSave) {
              return false;
            }
            for (size_t i = 0; i < NumDowngrade; ++i) {
              auto* DH = CurrentIR.GetOp<IROp_Header>(ToDowngrade[i]);
              DH->Op = Classify<kAPFLG>(DH).Replacement();
            }
            for (size_t i = 0; i < NumEliminate; ++i) {
              IREmit->Remove(ToEliminate[i]);
            }
            return true;
          };

          auto MatchNZCVSelectC = [&](Ref SelNode, bool WantInverted) -> bool {
            const auto* SrcH = CurrentIR.GetOp<IROp_Header>(SelNode);
            if (SrcH->Op != OP_NZCVSELECT) {
              return false;
            }
            uint64_t C0 {}, C1 {};
            if (!TryInlineOrConstLocal(SrcH->Args[0], C0) || !TryInlineOrConstLocal(SrcH->Args[1], C1)) {
              return false;
            }
            const CondClass Cond = SrcH->C<IR::IROp_NZCVSelect>()->Cond;
            if (WantInverted) {
              return (Cond == CondClass::ULT && C0 == 1 && C1 == 0) || (Cond == CondClass::UGE && C0 == 0 && C1 == 1);
            }
            return (Cond == CondClass::UGE && C0 == 1 && C1 == 0) || (Cond == CondClass::ULT && C0 == 0 && C1 == 1);
          };

          auto ScanLoadToStore = [&](Ref StoreNode, Ref LoadNode, uint32_t& OutReads) -> bool {
            OutReads = 0;
            auto Walk = StoreNode->Header.Previous;
            for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
              Ref WNode = CurrentIR.GetNode(Walk);
              if (WNode == LoadNode) {
                return true;
              }
              auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
              const FlagInfo WInfo = Classify<kAPFLG>(WH);
              if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op) || (WInfo.Write() & HostFlags) != 0) {
                return false;
              }
              OutReads |= WInfo.Read();
              Walk = WNode->Header.Previous;
            }
            return false;
          };

          if (Cur && (BfiCount > 0 || HasOuterXorC)) {
            const auto RootOp = CurrentIR.GetOp<IROp_Header>(Cur)->Op;
            uint32_t ReadsAfterCur = 0;
            if ((RootOp == OP_LOADNZCV || RootOp == OP_LOADNZCVONLY) && ScanLoadToStore(CodeNode, Cur, ReadsAfterCur)) {
              if ((PreFlagsRead & ModifiedMask) == 0) {
                RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                Eliminated = true;
              } else if constexpr (!kDryRun) {
                const bool CurSingleUse = SingleUseChain && Cur->GetUses() == 1;
                const uint32_t LiveAtCur = PreFlagsRead | ReadsAfterCur;
                if (CurSingleUse && BfiCount == 1 && ModifiedMask == FLAG_C && FirstBfiSrc && (LiveAtCur & (HostFlags & ~FLAG_C)) == 0 &&
                    MatchNZCVSelectC(FirstBfiSrc, /*WantInverted=*/HasOuterXorC)) {
                  // Form A (identity Bfi OR fused Xor(Bfi(LoadNZCV, InvertedC, 29, 1), 1<<29)):
                  if (TryDowngradeToSave(Cur, FirstBfiSrc, LiveAtCur)) {
                    RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                    Eliminated = true;
                  }
                } else if (CurSingleUse && HasOuterXorC && BfiCount == 0 && (ReadsAfterCur & FLAG_C) == 0) {
                  // Non-FlagM CarryInvert `StoreNZCV(Xor(LoadNZCV, 1<<29))`:
                  // 1) Cancel back-to-back non-FlagM CarryInvert pairs (`cmc; cmc`).
                  // 2) Cancel against preceding `StoreNZCV(Bfi(LoadNZCV, InvertedC, 29, 1))`
                  //    when only FLAG_C is live at the earlier StoreNZCV (`add; inc; adc` on NoFlagM!).
                  uint32_t LiveBetween = LiveAtCur;
                  auto Walk = Cur->Header.Previous;
                  for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                    Ref WNode = CurrentIR.GetNode(Walk);
                    auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                    if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                      break;
                    }
                    if (WH->Op == OP_STORENZCV && IsGPRWrapLocal(WH->Args[0])) {
                      Ref WVal = CurrentIR.GetNode(WH->Args[0]);
                      const auto* WVH = CurrentIR.GetOp<IROp_Header>(WVal);
                      uint64_t WMask {};
                      uint32_t WReads = 0;
                      if (WVal->GetUses() == 1 && WVH->Op == OP_XOR && IsGPRWrapLocal(WVH->Args[0]) &&
                          TryInlineOrConstLocal(WVH->Args[1], WMask) && WMask == (1ULL << 29)) {
                        Ref WLoad = CurrentIR.GetNode(WVH->Args[0]);
                        const auto WLoadOp = CurrentIR.GetOp<IROp_Header>(WLoad)->Op;
                        if ((WLoadOp == OP_LOADNZCV || WLoadOp == OP_LOADNZCVONLY) && WLoad->GetUses() == 1 &&
                            ScanLoadToStore(WNode, WLoad, WReads)) {
                          IREmit->Remove(WNode);
                          RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                          Eliminated = true;
                        }
                      } else if (WVal->GetUses() == 1 && WVH->Op == OP_BFI) {
                        const auto* WBfi = WVH->C<IR::IROp_Bfi>();
                        if (WBfi->Width == 1 && WBfi->lsb == 29 && IsGPRWrapLocal(WBfi->Dest) && IsGPRWrapLocal(WBfi->Src)) {
                          Ref WLoad = CurrentIR.GetNode(WBfi->Dest);
                          Ref WSave = CurrentIR.GetNode(WBfi->Src);
                          const auto WLoadOp = CurrentIR.GetOp<IROp_Header>(WLoad)->Op;
                          if ((WLoadOp == OP_LOADNZCV || WLoadOp == OP_LOADNZCVONLY) && WLoad->GetUses() == 1 &&
                              ScanLoadToStore(WNode, WLoad, WReads)) {
                            const uint32_t LiveAtWLoad = LiveBetween | WReads;
                            if ((LiveAtWLoad & (HostFlags & ~FLAG_C)) == 0 && MatchNZCVSelectC(WSave, /*WantInverted=*/true) &&
                                TryDowngradeToSave(WLoad, WSave, LiveAtWLoad)) {
                              IREmit->Remove(WNode);
                              RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                              Eliminated = true;
                            }
                          }
                        }
                      }
                      break;
                    }
                    const FlagInfo WInfo = Classify<kAPFLG>(WH);
                    if ((WInfo.Read() & FLAG_C) != 0 || (WInfo.Write() & FLAG_C) != 0) {
                      break;
                    }
                    LiveBetween &= ~WInfo.Write();
                    LiveBetween |= WInfo.Read();
                    Walk = WNode->Header.Previous;
                  }
                }
              }
            }
          }
        }

        // Cancel back-to-back CarryInvert pairs (e.g. cmc; cmc or after dead-flag/save-restore cleanup).
        if constexpr (!kDryRun) {
          if (!Eliminated && IROp->Op == OP_CARRYINVERT) {
            auto Walk = CodeNode->Header.Previous;
            for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
              Ref WNode = CurrentIR.GetNode(Walk);
              auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
              if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                break;
              }
              if (WH->Op == OP_CARRYINVERT) {
                IREmit->Remove(WNode);
                RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                Eliminated = true;
                break;
              }
              const FlagInfo WInfo = Classify<kAPFLG>(WH);
              if ((WInfo.Read() & FLAG_C) != 0 || (WInfo.Write() & FLAG_C) != 0) {
                break;
              }
              Walk = WNode->Header.Previous;
            }
          }
        }

        // Fold dead-CF CarryInvert (or non-FlagM StoreNZCV(Xor(LoadNZCV, 1<<29))) into
        // ULT/UGE NZCVSelect, NZCVSelectIncrement, or Neg by flipping ULT <-> UGE.
        if constexpr (!kDryRun) {
          if (!Eliminated && (PreFlagsRead & FLAG_C) == 0 &&
              (IROp->Op == OP_NZCVSELECT || IROp->Op == OP_NZCVSELECTINCREMENT || IROp->Op == OP_NEG)) {
            CondClass* CondPtr = nullptr;
            if (IROp->Op == OP_NZCVSELECT) {
              CondPtr = &IROp->CW<IR::IROp_NZCVSelect>()->Cond;
            } else if (IROp->Op == OP_NZCVSELECTINCREMENT) {
              CondPtr = &IROp->CW<IR::IROp_NZCVSelectIncrement>()->Cond;
            } else {
              CondPtr = &IROp->CW<IR::IROp_Neg>()->Cond;
            }
            if (*CondPtr == CondClass::ULT || *CondPtr == CondClass::UGE) {
              constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0U);
              auto Walk = CodeNode->Header.Previous;
              for (uint32_t Steps = 0; Steps < 12 && !Walk.IsInvalid(); ++Steps) {
                Ref WNode = CurrentIR.GetNode(Walk);
                auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                  break;
                }
                if (WH->Op == OP_CARRYINVERT) {
                  *CondPtr = (*CondPtr == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
                  IREmit->Remove(WNode);
                  break;
                }
                if (WH->Op == OP_STORENZCV && (PreFlagsRead & HostFlags) == 0 && IsGPRWrapLocal(WH->Args[0])) {
                  Ref StoreVal = CurrentIR.GetNode(WH->Args[0]);
                  if (StoreVal->GetUses() == 1) {
                    const auto* XorH = CurrentIR.GetOp<IROp_Header>(StoreVal);
                    uint64_t XorMask {};
                    if (XorH->Op == OP_XOR && IsGPRWrapLocal(XorH->Args[0]) && TryInlineOrConstLocal(XorH->Args[1], XorMask) &&
                        XorMask == (1ULL << 29)) {
                      Ref LoadVal = CurrentIR.GetNode(XorH->Args[0]);
                      const auto LoadOp = CurrentIR.GetOp<IROp_Header>(LoadVal)->Op;
                      if ((LoadOp == OP_LOADNZCV || LoadOp == OP_LOADNZCVONLY) && LoadVal->GetUses() == 1) {
                        bool Clean = false;
                        auto LWalk = WNode->Header.Previous;
                        for (uint32_t LSteps = 0; LSteps < 8 && !LWalk.IsInvalid(); ++LSteps) {
                          Ref LNode = CurrentIR.GetNode(LWalk);
                          if (LNode == LoadVal) {
                            Clean = true;
                            break;
                          }
                          auto* LH = CurrentIR.GetOp<IROp_Header>(LNode);
                          if (LH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(LH->Op) || (Classify<kAPFLG>(LH).Write() & HostFlags) != 0) {
                            break;
                          }
                          LWalk = LNode->Header.Previous;
                        }
                        if (Clean) {
                          *CondPtr = (*CondPtr == CondClass::ULT) ? CondClass::UGE : CondClass::ULT;
                          IREmit->Remove(WNode);
                        }
                      }
                    }
                  }
                  break;
                }
                const FlagInfo WInfo = Classify<kAPFLG>(WH);
                if ((WInfo.Read() & FLAG_C) != 0 || (WInfo.Write() & FLAG_C) != 0) {
                  break;
                }
                Walk = WNode->Header.Previous;
              }
            }
          }
        }

        if constexpr (!kDryRun && !kSolve) {
          constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? FLAG_P | FLAG_A : 0U);
          if (!Eliminated && LastSelect &&
              (IROp->Op == OP_TESTNZ || IROp->Op == OP_TESTZ || IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV || IROp->Op == OP_CONDSUBNZCV)) {
            if (auto NewReads = FoldTestSelect(IREmit, CurrentIR, CodeNode, IROp, LastSelect, Candidates)) {
              FlagsRead = (FlagsRead & ~HostFlags) | *NewReads;
              IREmit->Remove(CodeNode);
              Eliminated = true;
            }
            LastSelect = nullptr;
          }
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

        if constexpr (!kDryRun && !kSolve) {
          // Redundant same-block compare/test elimination:
          // 1) TestNZ(Res, Res) / TestZ(Res, Res) / SubNZCV(Res, 0) / AddNZCV(Res, 0) right after
          //    Res = {Add,Sub,And,Andn,Adc,Sbb}WithFlags of the same 32/64-bit size when all live
          //    flags are already set identically by the preceding flag-setting ALU op.
          // 2) Duplicate identical SubNZCV / AddNZCV / TestNZ / TestZ with matching operands and
          //    no intervening write to any live flag.
          if (!Eliminated && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) &&
              (IROp->Op == OP_TESTNZ || IROp->Op == OP_TESTZ || IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV)) {
            constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0U);
            const uint32_t LiveNZCV = PreFlagsRead & HostFlags;
            const uint64_t SizeMask = (IROp->Size == OpSize::i32Bit) ? 0xFFFF'FFFFULL : ~0ULL;

            auto ResolveLocalStoreVal = [&](OrderedNodeWrapper Wrap) -> Ref {
              if (!IsGPRWrapLocal(Wrap)) {
                return nullptr;
              }
              Ref N = CurrentIR.GetNode(Wrap);
              const auto* NH = CurrentIR.GetOp<IROp_Header>(N);
              if (NH->Op != OP_LOADREGISTER) {
                return N;
              }
              const auto* LoadOp = NH->C<IR::IROp_LoadRegister>();
              if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
                return nullptr;
              }
              const uint8_t Reg = LoadOp->Reg;
              auto SWalk = N->Header.Previous;
              for (uint32_t SSteps = 0; SSteps < 16 && !SWalk.IsInvalid(); ++SSteps) {
                Ref WNode = CurrentIR.GetNode(SWalk);
                const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                if (WH->Op == OP_BEGINBLOCK || WH->Op == OP_STORECONTEXT || WH->Op == OP_STORECONTEXTPAIR) {
                  break;
                }
                if (WH->Op == OP_STOREREGISTER) {
                  const auto Phys = PhysicalRegister(WNode);
                  if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
                    return WH->Size >= IROp->Size ? CurrentIR.GetNode(WH->Args[0]) : nullptr;
                  }
                } else if (!IsNonFaultingForDeadStore(WH->Op) && WH->Op != OP_GUESTOPCODE && WH->Op != OP_LOADMEM &&
                           WH->Op != OP_LOADMEMTSO && WH->Op != OP_LOADMEMSIGNED && WH->Op != OP_STOREMEM && WH->Op != OP_STOREMEMTSO) {
                  break;
                }
                SWalk = WNode->Header.Previous;
              }
              return nullptr;
            };

            auto NoRegClobberBetween = [&](Ref LaterNode, Ref EarlierNode, uint8_t Reg) -> bool {
              auto SWalk = LaterNode->Header.Previous;
              for (uint32_t SSteps = 0; SSteps < 24 && !SWalk.IsInvalid(); ++SSteps) {
                Ref WNode = CurrentIR.GetNode(SWalk);
                if (WNode == EarlierNode) {
                  return true;
                }
                const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                if (WH->Op == OP_BEGINBLOCK || WH->Op == OP_STORECONTEXT || WH->Op == OP_STORECONTEXTPAIR || IR::ImplicitFlagClobber(WH->Op)) {
                  return false;
                }
                if (WH->Op == OP_STOREREGISTER) {
                  const auto Phys = PhysicalRegister(WNode);
                  if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
                    return false;
                  }
                }
                SWalk = WNode->Header.Previous;
              }
              return false;
            };

            // Case 1: Zero-test of a preceding same-size *WithFlags result.
            bool IsZeroTest = false;
            if ((IROp->Op == OP_TESTNZ || IROp->Op == OP_TESTZ) && IROp->Args[0] == IROp->Args[1] && IsGPRWrapLocal(IROp->Args[0])) {
              IsZeroTest = true;
            } else if ((IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV) && IsGPRWrapLocal(IROp->Args[0])) {
              uint64_t ZeroC {};
              if (TryInlineOrConstLocal(IROp->Args[1], ZeroC) && (ZeroC & SizeMask) == 0) {
                IsZeroTest = true;
              }
            }

            if (IsZeroTest) {
              Ref ValNode = ResolveLocalStoreVal(IROp->Args[0]);
              if (ValNode) {
                const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
                const bool IsAndFlags = (ValH->Op == OP_ANDWITHFLAGS || ValH->Op == OP_ANDNWITHFLAGS);
                const bool IsArithFlags =
                  (ValH->Op == OP_ADDWITHFLAGS || ValH->Op == OP_SUBWITHFLAGS || ValH->Op == OP_ADCWITHFLAGS || ValH->Op == OP_SBBWITHFLAGS);
                const bool FlagsCompat =
                  ValH->Size == IROp->Size && ((IsAndFlags && (IROp->Op == OP_TESTNZ || IROp->Op == OP_TESTZ)) ||
                                               ((IsAndFlags || IsArithFlags) && (LiveNZCV & (FLAG_C | FLAG_V | FLAG_A)) == 0));
                if (FlagsCompat) {
                  auto Walk = CodeNode->Header.Previous;
                  for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                    Ref WNode = CurrentIR.GetNode(Walk);
                    if (WNode == ValNode) {
                      RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                      break;
                    }
                    auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                    if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op) || (Classify<kAPFLG>(WH).Write() & LiveNZCV) != 0) {
                      break;
                    }
                    Walk = WNode->Header.Previous;
                  }
                }
              }
            }

            // Case 2: Duplicate identical compare/test with no intervening write to live flags.
            if (!Eliminated) {
              auto GetLoadReg = [&](OrderedNodeWrapper W, uint8_t& OutReg) -> bool {
                if (!IsGPRWrapLocal(W)) {
                  return false;
                }
                const auto* H = CurrentIR.GetOp<IROp_Header>(W);
                if (H->Op != OP_LOADREGISTER || H->Size < IROp->Size) {
                  return false;
                }
                const auto* LoadOp = H->C<IR::IROp_LoadRegister>();
                if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
                  return false;
                }
                OutReg = LoadOp->Reg;
                return true;
              };

              auto OperandsMatch = [&](OrderedNodeWrapper WArg, OrderedNodeWrapper CurArg) -> bool {
                if (WArg == CurArg) {
                  return true;
                }
                uint64_t C1 {}, C2 {};
                if (TryInlineOrConstLocal(WArg, C1) && TryInlineOrConstLocal(CurArg, C2)) {
                  return (C1 & SizeMask) == (C2 & SizeMask);
                }
                uint8_t R1 {}, R2 {};
                if (GetLoadReg(WArg, R1) && GetLoadReg(CurArg, R2) && R1 == R2 &&
                    NoRegClobberBetween(CurrentIR.GetNode(CurArg), CurrentIR.GetNode(WArg), R1)) {
                  return true;
                }
                if (GetLoadReg(CurArg, R2)) {
                  if (Ref Resolved = ResolveLocalStoreVal(CurArg); Resolved && CurrentIR.WrapNode(Resolved) == WArg) {
                    return true;
                  }
                }
                return false;
              };

              auto Walk = CodeNode->Header.Previous;
              for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                Ref WNode = CurrentIR.GetNode(Walk);
                auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                if (WH->Op == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WH->Op)) {
                  break;
                }
                if (WH->Size == IROp->Size) {
                  bool OpCompat = false;
                  bool Commutative = false;
                  if (IROp->Op == OP_SUBNZCV && (WH->Op == OP_SUBNZCV || WH->Op == OP_SUBWITHFLAGS)) {
                    OpCompat = true;
                  } else if (IROp->Op == OP_ADDNZCV && (WH->Op == OP_ADDNZCV || WH->Op == OP_ADDWITHFLAGS)) {
                    OpCompat = true;
                    Commutative = true;
                  } else if ((IROp->Op == OP_TESTNZ || IROp->Op == OP_TESTZ) &&
                             (WH->Op == OP_TESTNZ || WH->Op == OP_ANDWITHFLAGS || (IROp->Op == OP_TESTZ && WH->Op == OP_TESTZ))) {
                    OpCompat = true;
                    Commutative = true;
                  }
                  if (OpCompat) {
                    const bool Matched = (OperandsMatch(WH->Args[0], IROp->Args[0]) && OperandsMatch(WH->Args[1], IROp->Args[1])) ||
                                         (Commutative && OperandsMatch(WH->Args[0], IROp->Args[1]) && OperandsMatch(WH->Args[1], IROp->Args[0]));
                    if (Matched) {
                      RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                      break;
                    }
                  }
                }
                if ((Classify<kAPFLG>(WH).Write() & LiveNZCV) != 0) {
                  break;
                }
                Walk = WNode->Header.Previous;
              }
            }
          }

          // Strip redundant masking before TestNZ/TestZ: ((x & M2) & M) == (x & M) when (M2 & M) == M.
          if (!Eliminated && (IROp->Op == OP_TESTNZ || IROp->Op == OP_TESTZ) && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
            const uint64_t TestMask = IROp->Size == OpSize::i32Bit ? 0xFFFFFFFFULL : ~0ULL;
            uint64_t M {};
            bool HasM = false;
            const auto* RhsH = CurrentIR.GetOp<IR::IROp_Header>(IROp->Args[1]);
            if (RhsH->Op == OP_INLINECONSTANT) {
              M = RhsH->C<IR::IROp_InlineConstant>()->Constant & TestMask;
              HasM = true;
            } else if (RhsH->Op == OP_CONSTANT) {
              M = RhsH->C<IR::IROp_Constant>()->Constant & TestMask;
              HasM = true;
            }
            if (HasM && M != 0) {
              Ref LhsNode = CurrentIR.GetNode(IROp->Args[0]);
              const auto* LhsH = CurrentIR.GetOp<IR::IROp_Header>(LhsNode);
              if (LhsH->Op == OP_AND && LhsH->Size == IROp->Size) {
                const auto* AndRhsH = CurrentIR.GetOp<IR::IROp_Header>(LhsH->Args[1]);
                uint64_t M2 {};
                bool HasM2 = false;
                if (AndRhsH->Op == OP_INLINECONSTANT) {
                  M2 = AndRhsH->C<IR::IROp_InlineConstant>()->Constant & TestMask;
                  HasM2 = true;
                } else if (AndRhsH->Op == OP_CONSTANT) {
                  M2 = AndRhsH->C<IR::IROp_Constant>()->Constant & TestMask;
                  HasM2 = true;
                }
                const auto* AndLhsH = CurrentIR.GetOp<IR::IROp_Header>(LhsH->Args[0]);
                if (HasM2 && (M2 & M) == M && AndLhsH->Op != OP_INLINECONSTANT && AndLhsH->Op != OP_INLINEENTRYPOINTOFFSET) {
                  IREmit->ReplaceNodeArgument(CodeNode, 0, CurrentIR.GetNode(LhsH->Args[0]));
                }
              }
            }
          }

          // Helper to inspect whether OrigSrcNode (if LoadRegister) is overwritten by an intervening
          // StoreRegister between ProdNode and StopNode (and whether ProdNode->StopNode is safe to hoist across).
          auto AnalyzeSourceClobber = [&](Ref ProdNode, Ref OrigSrcNode, Ref StopNode, bool& OutReachedProd, bool& OutSafeToHoist,
                                          bool& OutClobberedAfterProd, bool& OutClobberedBeforeProd) {
            OutReachedProd = false;
            OutSafeToHoist = true;
            OutClobberedAfterProd = false;
            OutClobberedBeforeProd = false;
            int OrigGPR = -1;
            const auto* OrigH = CurrentIR.GetOp<IROp_Header>(OrigSrcNode);
            if (OrigH->Op == OP_LOADREGISTER) {
              const auto* LoadOp = OrigH->C<IR::IROp_LoadRegister>();
              if ((LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed) && LoadOp->Reg < 32) {
                OrigGPR = LoadOp->Reg;
              }
            }
            auto Walk = StopNode->Header.Previous;
            for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
              Ref WNode = CurrentIR.GetNode(Walk);
              if (WNode == ProdNode) {
                OutReachedProd = true;
                break;
              }
              const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
              if (WH->Op == OP_BEGINBLOCK) {
                OutSafeToHoist = false;
                break;
              }
              if (WH->Op == OP_STOREREGISTER) {
                if (OrigGPR >= 0) {
                  const auto Phys = PhysicalRegister(WNode);
                  if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == OrigGPR) {
                    OutClobberedAfterProd = true;
                  }
                }
              } else if (WH->Op != OP_INLINECONSTANT && WH->Op != OP_CONSTANT && WH->Op != OP_BFE && WH->Op != OP_BFXIL && WH->Op != OP_LOADREGISTER) {
                OutSafeToHoist = false;
              }
              Walk = WNode->Header.Previous;
            }
            if (!OutReachedProd) {
              OutSafeToHoist = false;
            }
            if (OrigGPR >= 0) {
              bool ReachedOrig = false;
              auto WalkOrig = ProdNode->Header.Previous;
              for (uint32_t Steps = 0; Steps < 16 && !WalkOrig.IsInvalid(); ++Steps) {
                Ref WNode = CurrentIR.GetNode(WalkOrig);
                if (WNode == OrigSrcNode) {
                  ReachedOrig = true;
                  break;
                }
                const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                if (WH->Op == OP_BEGINBLOCK) {
                  break;
                }
                if (WH->Op == OP_STOREREGISTER) {
                  const auto Phys = PhysicalRegister(WNode);
                  if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == OrigGPR) {
                    OutClobberedBeforeProd = true;
                    break;
                  }
                }
                WalkOrig = WNode->Header.Previous;
              }
              if (!ReachedOrig) {
                OutClobberedBeforeProd = true;
              }
            }
          };

          // BMI1 (BLSI / BLSR / BLSMSK) partial live-flag folding:
          // - BLSI: SubWithFlags(0, Src) + And(Src, Neg) + CondAddNZCV(Res, 0, NEQ, 0x6)
          //   * N & V dead -> delete CondAddNZCV (`negs` already gives exact Z and inverted C).
          //   * C dead     -> Sub(0, Src) + AndWithFlags(Src, Neg) (`neg + ands`).
          // - BLSR: SubWithFlags(Src, 1) + And(Sub, Src) + CondSubNZCV(Res, 0, UGE, 0x4)
          //   * Only C live -> delete CondSubNZCV (`subs #1` already gives exact inverted C).
          //   * C dead      -> Sub(Src, 1) + AndWithFlags(Sub, Src) (`sub #1 + ands`).
          // - BLSMSK: SubWithFlags(Src, 1) + Xor(Sub, Src) + CondSubNZCV(Res, 0, UGE, 0x8)
          //   * Only C live -> delete CondSubNZCV (`subs #1` already gives exact inverted C).
          //   * C dead      -> Sub(Src, 1) + SubNZCV(Res, 0) (breaks flag chain, enables cbz/tbz).
          if (!Eliminated && (IROp->Op == OP_CONDADDNZCV || IROp->Op == OP_CONDSUBNZCV) &&
              (!kAPFLG || (PreFlagsRead & (FLAG_P | FLAG_A)) == 0) && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
            const bool IsCondAdd = IROp->Op == OP_CONDADDNZCV;
            const CondClass Cond = IsCondAdd ? IROp->C<IR::IROp_CondAddNZCV>()->Cond : IROp->C<IR::IROp_CondSubNZCV>()->Cond;
            const uint8_t FalseNZCV = IsCondAdd ? IROp->C<IR::IROp_CondAddNZCV>()->FalseNZCV : IROp->C<IR::IROp_CondSubNZCV>()->FalseNZCV;
            const OrderedNodeWrapper Src1Wrap = IROp->Args[0];
            uint64_t C2 {};
            if (IsGPRWrapLocal(Src1Wrap) && TryInlineOrConstLocal(IROp->Args[1], C2) && C2 == 0) {
              Ref ResNode = CurrentIR.GetNode(Src1Wrap);
              auto* ResH = CurrentIR.GetOp<IROp_Header>(ResNode);
              const bool IsBLSI = IsCondAdd && Cond == CondClass::NEQ && FalseNZCV == 0x6 && ResH->Op == OP_AND;
              const bool IsBLSR = !IsCondAdd && Cond == CondClass::UGE && FalseNZCV == 0x4 && ResH->Op == OP_AND;
              const bool IsBLSMSK = !IsCondAdd && Cond == CondClass::UGE && FalseNZCV == 0x8 && ResH->Op == OP_XOR;
              if ((IsBLSI || IsBLSR || IsBLSMSK) && ResH->Size == IROp->Size && IsGPRWrapLocal(ResH->Args[0]) && IsGPRWrapLocal(ResH->Args[1])) {
                Ref SubNode = nullptr;
                IROp_Header* SubH = nullptr;
                for (unsigned ArgIdx = 0; ArgIdx < 2; ++ArgIdx) {
                  Ref CandNode = CurrentIR.GetNode(ResH->Args[ArgIdx]);
                  auto* CandH = CurrentIR.GetOp<IROp_Header>(CandNode);
                  const OrderedNodeWrapper OtherWrap = ResH->Args[1 - ArgIdx];
                  if (CandH->Op == OP_SUBWITHFLAGS && CandH->Size == IROp->Size) {
                    uint64_t SubC {};
                    if (IsBLSI && TryInlineOrConstLocal(CandH->Args[0], SubC) && SubC == 0 && CandH->Args[1] == OtherWrap) {
                      SubNode = CandNode;
                      SubH = CandH;
                      break;
                    }
                    if ((IsBLSR || IsBLSMSK) && CandH->Args[0] == OtherWrap && TryInlineOrConstLocal(CandH->Args[1], SubC) && SubC == 1) {
                      SubNode = CandNode;
                      SubH = CandH;
                      break;
                    }
                  }
                }

                if (SubNode) {
                  constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0U);
                  bool SeenRes = false;
                  bool SeenSub = false;
                  auto Walk = CodeNode->Header.Previous;
                  for (uint32_t Steps = 0; Steps < 10 && !Walk.IsInvalid(); ++Steps) {
                    Ref WNode = CurrentIR.GetNode(Walk);
                    if (WNode == SubNode) {
                      SeenSub = SeenRes;
                      break;
                    }
                    if (WNode == ResNode) {
                      SeenRes = true;
                      Walk = WNode->Header.Previous;
                      continue;
                    }
                    auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                    if (WH->Op == OP_BEGINBLOCK || IR::CanFault_[WH->Op] || IR::ImplicitFlagClobber(WH->Op)) {
                      break;
                    }
                    const FlagInfo WInfo = Classify<kAPFLG>(WH);
                    if (((WInfo.Read() | WInfo.Write()) & HostFlags) != 0) {
                      break;
                    }
                    Walk = WNode->Header.Previous;
                  }

                  if (SeenSub) {
                    if ((IsBLSI && ((PreFlagsRead & FLAG_NZCV) == FLAG_Z || (PreFlagsRead & FLAG_NZCV) == FLAG_C)) ||
                        ((IsBLSR || IsBLSMSK) && (PreFlagsRead & FLAG_NZCV) == FLAG_C)) {
                      RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                    } else if ((PreFlagsRead & FLAG_C) == 0) {
                      SubH->Op = OP_SUB;
                      if (IsBLSI || IsBLSR) {
                        ResH->Op = OP_ANDWITHFLAGS;
                        RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                        Eliminated = true;
                      } else {
                        IREmit->SetWriteCursorBefore(CodeNode);
                        Ref Zero = IREmit->_InlineConstant(0);
                        IREmit->_SubNZCV(IROp->Size, ResNode, Zero);
                        RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                        Eliminated = true;
                      }
                    }
                  }
                }
              }
            }
          }

          // Dead-CF And/Andn + SubNZCV/AddNZCV(Res, 0) fusion:
          // When CF (and APFLG AF) is dead, fuse `And/Andn` + `cmp/cmn Res, #0` into
          // `AndWithFlags`/`AndnWithFlags` (`ands`/`bics`), saving 1 instruction on all ARM64 CPUs.
          // If Res has no remaining GPR uses (e.g., dead PF), the backward walk automatically
          // downgrades `AndWithFlags` to `TestNZ` (`tst`).
          if (!Eliminated && (IROp->Op == OP_SUBNZCV || IROp->Op == OP_ADDNZCV) && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) &&
              (PreFlagsRead & FLAG_C) == 0 && (!kAPFLG || (PreFlagsRead & FLAG_A) == 0) && IsGPRWrapLocal(IROp->Args[0])) {
            uint64_t C2 {};
            if (TryInlineOrConstLocal(IROp->Args[1], C2) && C2 == 0) {
              Ref ResNode = CurrentIR.GetNode(IROp->Args[0]);
              auto* ResH = CurrentIR.GetOp<IROp_Header>(ResNode);
              const bool IsAnd = ResH->Op == OP_AND && ResH->Size == IROp->Size && IsGPRWrapLocal(ResH->Args[0]) &&
                                 (IsGPRWrapLocal(ResH->Args[1]) || CurrentIR.GetOp<IROp_Header>(ResH->Args[1])->Op == OP_INLINECONSTANT);
              const bool IsAndn =
                ResH->Op == OP_ANDN && ResH->Size == IROp->Size && IsGPRWrapLocal(ResH->Args[0]) && IsGPRWrapLocal(ResH->Args[1]);
              bool PreserveForPartialBfi = false;
              if (IsAnd && ResNode->GetUses() == 1) {
                uint64_t MaskVal {};
                const bool Arg0Const = TryInlineOrConstLocal(ResH->Args[0], MaskVal);
                const bool Arg1Const = TryInlineOrConstLocal(ResH->Args[1], MaskVal);
                if (Arg0Const != Arg1Const) {
                  const OrderedNodeWrapper OtherWrap = Arg1Const ? ResH->Args[0] : ResH->Args[1];
                  if (IsGPRWrapLocal(OtherWrap) && CurrentIR.GetOp<IROp_Header>(OtherWrap)->Op == OP_LSHR) {
                    PreserveForPartialBfi = true;
                  }
                }
              }
              if ((IsAnd || IsAndn) && !PreserveForPartialBfi) {
                constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0U);
                bool ReachedRes = false;
                auto Walk = CodeNode->Header.Previous;
                for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                  Ref WNode = CurrentIR.GetNode(Walk);
                  if (WNode == ResNode) {
                    ReachedRes = true;
                    break;
                  }
                  auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                  if (WH->Op == OP_BEGINBLOCK || IR::CanFault_[WH->Op] || IR::ImplicitFlagClobber(WH->Op)) {
                    break;
                  }
                  const FlagInfo WInfo = Classify<kAPFLG>(WH);
                  if (((WInfo.Read() | WInfo.Write()) & HostFlags) != 0) {
                    break;
                  }
                  Walk = WNode->Header.Previous;
                }
                if (ReachedRes) {
                  ResH->Op = IsAnd ? OP_ANDWITHFLAGS : OP_ANDNWITHFLAGS;
                  RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                  Eliminated = true;
                }
              }
            }
          }

          // TZCNT/LZCNT partial live-flag optimizations:
          // SubNZCV(Res, Bits) + CondSubNZCV(Res, 0, NEQ, 0) sets Z=(Res==0), C=(Res!=Bits), N=0, V=0.
          if (!Eliminated && IROp->Op == OP_CONDSUBNZCV && (!kAPFLG || (PreFlagsRead & (FLAG_P | FLAG_A)) == 0)) {
            const auto* CS = IROp->C<IR::IROp_CondSubNZCV>();
            uint64_t C2 {};
            if (CS->Cond == CondClass::NEQ && CS->FalseNZCV == 0 && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit) &&
                IsGPRWrapLocal(CS->Src1) && TryInlineOrConstLocal(CS->Src2, C2) && C2 == 0) {
              Ref ResNode = CurrentIR.GetNode(CS->Src1);
              const auto* ResH = CurrentIR.GetOp<IROp_Header>(ResNode);
              if ((ResH->Op == OP_FINDTRAILINGZEROES || ResH->Op == OP_COUNTLEADINGZEROES) && ResH->Size >= OpSize::i16Bit &&
                  ResH->Size <= OpSize::i64Bit) {
                const uint32_t Bits = IR::OpSizeAsBits(ResH->Size);
                const OpSize ExpectedOpSize = (ResH->Size == OpSize::i64Bit) ? OpSize::i64Bit : OpSize::i32Bit;
                if (IROp->Size == ExpectedOpSize) {
                  Ref SubNode = nullptr;
                  auto Walk = CodeNode->Header.Previous;
                  for (uint32_t Steps = 0; Steps < 4 && !Walk.IsInvalid(); ++Steps) {
                    Ref WNode = CurrentIR.GetNode(Walk);
                    const auto* WH = CurrentIR.GetOp<IROp_Header>(WNode);
                    if (WH->Op == OP_INLINECONSTANT) {
                      Walk = WNode->Header.Previous;
                      continue;
                    }
                    uint64_t SubC2 {};
                    if (WH->Op == OP_SUBNZCV && WH->Size == ExpectedOpSize && WH->Args[0] == CS->Src1 &&
                        TryInlineOrConstLocal(WH->Args[1], SubC2) && SubC2 == Bits) {
                      SubNode = WNode;
                    }
                    break;
                  }

                  if (SubNode) {
                    if ((PreFlagsRead & FLAG_C) == 0) {
                      // CF is dead: SubNZCV(Res, 0) sets identical N=0, Z=(Res==0), V=0 for all Res in [0, Bits].
                      IREmit->SetWriteCursorBefore(SubNode);
                      Ref Zero = IREmit->_InlineConstant(0);
                      IREmit->ReplaceNodeArgument(SubNode, 1, Zero);
                      RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                    } else if ((PreFlagsRead & FLAG_NZCV) == FLAG_C && ResH->Size >= OpSize::i32Bit && IsGPRWrapLocal(ResH->Args[0])) {
                      // Only CF is live: cmp OrigSrc, #1 sets C=(OrigSrc!=0) in parallel with rbit+clz/clz.
                      Ref OrigSrcNode = CurrentIR.GetNode(ResH->Args[0]);
                      bool ReachedProd {}, SafeToHoist {}, ClobberedAfter {}, ClobberedBefore {};
                      AnalyzeSourceClobber(ResNode, OrigSrcNode, SubNode, ReachedProd, SafeToHoist, ClobberedAfter, ClobberedBefore);
                      if (ReachedProd && !ClobberedBefore) {
                        if (!ClobberedAfter) {
                          auto* SubH = CurrentIR.GetOp<IROp_Header>(SubNode);
                          IREmit->SetWriteCursorBefore(SubNode);
                          Ref One = IREmit->_InlineConstant(1);
                          SubH->Size = ResH->Size;
                          IREmit->ReplaceNodeArgument(SubNode, 0, OrigSrcNode);
                          IREmit->ReplaceNodeArgument(SubNode, 1, One);
                          RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                          Eliminated = true;
                        } else if (SafeToHoist) {
                          IREmit->SetWriteCursorBefore(ResNode);
                          Ref One = IREmit->_InlineConstant(1);
                          IREmit->_SubNZCV(ResH->Size, OrigSrcNode, One);
                          IREmit->Remove(SubNode);
                          RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                          Eliminated = true;
                        }
                      }
                    }
                  }
                }
              }
            }
          }

          // POPCNT flag-source bypass: when SF (N) is dead, cmp OrigSrc, #0 sets identical Z, C=1, V=0
          // without stalling ~12 cycles on the AdvSIMD fmov+cnt+addv+umov round-trip.
          if (!Eliminated && IROp->Op == OP_SUBNZCV && (PreFlagsRead & FLAG_N) == 0 &&
              (!kAPFLG || (PreFlagsRead & (FLAG_P | FLAG_A)) == 0) && IROp->Size == OpSize::i32Bit && IsGPRWrapLocal(IROp->Args[0])) {
            uint64_t C2 {};
            if (TryInlineOrConstLocal(IROp->Args[1], C2) && C2 == 0) {
              Ref PopNode = CurrentIR.GetNode(IROp->Args[0]);
              const auto* PopH = CurrentIR.GetOp<IROp_Header>(PopNode);
              if (PopH->Op == OP_POPCOUNT && (PopH->Size == OpSize::i32Bit || PopH->Size == OpSize::i64Bit) && IsGPRWrapLocal(PopH->Args[0])) {
                Ref OrigSrcNode = CurrentIR.GetNode(PopH->Args[0]);
                bool ReachedProd {}, SafeToHoist {}, ClobberedAfter {}, ClobberedBefore {};
                AnalyzeSourceClobber(PopNode, OrigSrcNode, CodeNode, ReachedProd, SafeToHoist, ClobberedAfter, ClobberedBefore);
                if (ReachedProd && !ClobberedBefore) {
                  if (!ClobberedAfter) {
                    IROp->Size = PopH->Size;
                    IREmit->ReplaceNodeArgument(CodeNode, 0, OrigSrcNode);
                  } else if (SafeToHoist) {
                    // For Dst==Src, avoid hoisting across Popcount if SubNZCV directly feeds a CondJump
                    // that FoldBranch would fold into a 1-insn cbz/cbnz on the popcount result.
                    bool FeedsFoldableCondJump = false;
                    auto Fwd = CodeNode->Header.Next;
                    for (uint32_t Steps = 0; Steps < 10 && !Fwd.IsInvalid(); ++Steps) {
                      Ref FNode = CurrentIR.GetNode(Fwd);
                      const auto* FH = CurrentIR.GetOp<IROp_Header>(FNode);
                      if (FH->Op == OP_CONDJUMP) {
                        const auto* Jmp = FH->C<IR::IROp_CondJump>();
                        if (Jmp->FromNZCV && (Jmp->Cond == CondClass::EQ || Jmp->Cond == CondClass::NEQ || Jmp->Cond == CondClass::UGT ||
                                              Jmp->Cond == CondClass::ULE)) {
                          FeedsFoldableCondJump = true;
                        }
                        break;
                      }
                      if (FH->Op == OP_STOREREGISTER || FH->Op == OP_STOREPF || FH->Op == OP_STOREAF || FH->Op == OP_STOREAPFLG ||
                          FH->Op == OP_GUESTOPCODE || FH->Op == OP_INVALIDATEFLAGS || FH->Op == OP_INLINECONSTANT || FH->Op == OP_CONSTANT) {
                        Fwd = FNode->Header.Next;
                        continue;
                      }
                      break;
                    }
                    if (!FeedsFoldableCondJump) {
                      IREmit->SetWriteCursorBefore(PopNode);
                      Ref Zero = IREmit->_InlineConstant(0);
                      IREmit->_SubNZCV(PopH->Size, OrigSrcNode, Zero);
                      RemoveNode<false>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                    }
                  }
                }
              }
            }
          }

          if (!Eliminated && (IROp->Op == OP_NZCVSELECT || IROp->Op == OP_NZCVSELECTINCREMENT)) {
            const bool IsIncrement = IROp->Op == OP_NZCVSELECTINCREMENT;
            const CondClass SelCond = IsIncrement ? IROp->C<IR::IROp_NZCVSelectIncrement>()->Cond : IROp->C<IR::IROp_NZCVSelect>()->Cond;
            auto IsGPRWrap = [&](OrderedNodeWrapper W) -> bool {
              const auto Op = CurrentIR.GetOp<IR::IROp_Header>(W)->Op;
              return Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET;
            };
            auto TryInlineOrConst = [&](OrderedNodeWrapper W, uint64_t& Out) -> bool {
              const auto* H = CurrentIR.GetOp<IR::IROp_Header>(W);
              if (H->Op == OP_INLINECONSTANT) {
                Out = H->C<IR::IROp_InlineConstant>()->Constant;
                return true;
              }
              if (H->Op == OP_CONSTANT) {
                Out = H->C<IR::IROp_Constant>()->Constant;
                return true;
              }
              return false;
            };

            // 1) Dead-flag RmifNZCV(Src, Rotate, Mask) + NZCVSelect(UGE/ULT, 1/0, 0/1) -> And(Src, 1) or Bfe(1, Bit, Src).
            if (!IsIncrement && (SelCond == CondClass::UGE || SelCond == CondClass::ULT) &&
                (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
              uint64_t C0 {}, C1 {};
              if (TryInlineOrConst(IROp->Args[0], C0) && TryInlineOrConst(IROp->Args[1], C1) &&
                  ((SelCond == CondClass::UGE && C0 == 1 && C1 == 0) || (SelCond == CondClass::ULT && C0 == 0 && C1 == 1))) {
                auto Walk = CodeNode->Header.Previous;
                for (uint32_t Steps = 0; Steps < 8 && !Walk.IsInvalid(); ++Steps) {
                  Ref WNode = CurrentIR.GetNode(Walk);
                  const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
                  const IROps WOp = WH->Op;
                  if (WOp == OP_RMIFNZCV) {
                    const auto* Rmif = WH->C<IR::IROp_RmifNZCV>();
                    if ((Rmif->Mask & FLAG_C) != 0 && (PreFlagsRead & Rmif->Mask) == 0 && IsGPRWrap(Rmif->Src)) {
                      const uint32_t Bit = (Rmif->Rotate + 1U) & 63U;
                      Ref SrcNode = CurrentIR.GetNode(Rmif->Src);
                      IREmit->SetWriteCursorBefore(CodeNode);
                      Ref NewNode = (Bit == 0) ? IREmit->_And(IROp->Size, SrcNode, IREmit->_InlineConstant(1)) :
                                                 IREmit->_Bfe(Bit >= 32 ? OpSize::i64Bit : IROp->Size, 1, static_cast<uint8_t>(Bit), SrcNode);
                      IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                      RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                    }
                    break;
                  }
                  if (WOp == OP_STORENZCV && (PreFlagsRead & FLAG_NZCV) == 0 && IsGPRWrap(WH->Args[0])) {
                    Ref BfiNode = CurrentIR.GetNode(WH->Args[0]);
                    const auto* BfiH = CurrentIR.GetOp<IR::IROp_Header>(BfiNode);
                    if (BfiH->Op == OP_BFI) {
                      const auto* Bfi = BfiH->C<IR::IROp_Bfi>();
                      if (Bfi->Width == 1 && Bfi->lsb == 29 && Bfi->Dest != Bfi->Src && IsGPRWrap(Bfi->Src)) {
                        Ref SrcNode = CurrentIR.GetNode(Bfi->Src);
                        if (CurrentIR.GetOp<IR::IROp_Header>(SrcNode)->Op != OP_LOADREGISTER) {
                          IREmit->SetWriteCursorBefore(CodeNode);
                          Ref NewNode = IREmit->_And(IROp->Size, SrcNode, IREmit->_InlineConstant(1));
                          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                          RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                          Eliminated = true;
                        }
                      }
                    }
                    break;
                  }
                  if (WOp == OP_INLINECONSTANT || WOp == OP_CONSTANT || WOp == OP_LOADREGISTER || WOp == OP_STOREREGISTER ||
                      WOp == OP_STOREPF || WOp == OP_STOREAF || WOp == OP_STOREAPFLG || WOp == OP_GUESTOPCODE) {
                    Walk = WNode->Header.Previous;
                    continue;
                  }
                  if (WOp == OP_INVALIDATEFLAGS) {
                    const auto WInfo = Classify<kAPFLG>(const_cast<IROp_Header*>(WH));
                    if ((WInfo.Write() & FLAG_C) == 0) {
                      Walk = WNode->Header.Previous;
                      continue;
                    }
                  }
                  break;
                }
              }
            }

            // 2) Known-constant or known-non-zero self-test TestNZ/TestZ + NZCVSelect/NZCVSelectIncrement(EQ/NEQ).
            // Eliminates redundant tst + csel on BSR/BSF of (x | non_zero_const) and constant-tag FXAM checks.
            if (!Eliminated && (SelCond == CondClass::EQ || SelCond == CondClass::NEQ) &&
                (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
              auto IsKnownNonZero = [&](OrderedNodeWrapper Wrap, uint32_t TestBits) -> bool {
                const uint64_t TestMask = TestBits >= 64 ? ~0ULL : ((1ULL << TestBits) - 1);
                auto ResolveLocalReg = [&](OrderedNodeWrapper W) -> Ref {
                  Ref N = CurrentIR.GetNode(W);
                  const auto* NH = CurrentIR.GetOp<IR::IROp_Header>(N);
                  if (NH->Op != OP_LOADREGISTER) {
                    return N;
                  }
                  const auto* LoadOp = NH->C<IR::IROp_LoadRegister>();
                  if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
                    return nullptr;
                  }
                  const uint8_t Reg = LoadOp->Reg;
                  auto Walk = N->Header.Previous;
                  for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                    Ref WNode = CurrentIR.GetNode(Walk);
                    const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
                    if (WH->Op == OP_BEGINBLOCK) {
                      break;
                    }
                    if (WH->Op == OP_STOREREGISTER) {
                      const auto Phys = PhysicalRegister(WNode);
                      if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
                        return WH->Size >= OpSize::i32Bit ? CurrentIR.GetNode(WH->Args[0]) : nullptr;
                      }
                    } else if (!IsNonFaultingForDeadStore(WH->Op) && WH->Op != OP_GUESTOPCODE && WH->Op != OP_LOADMEM &&
                               WH->Op != OP_LOADMEMTSO && WH->Op != OP_STOREMEM && WH->Op != OP_STOREMEMTSO) {
                      break;
                    }
                    Walk = WNode->Header.Previous;
                  }
                  return nullptr;
                };
                Ref Node = ResolveLocalReg(Wrap);
                if (!Node) {
                  return false;
                }
                const auto* H = CurrentIR.GetOp<IR::IROp_Header>(Node);
                if (H->Op == OP_BFE) {
                  const auto* Bfe = H->C<IR::IROp_Bfe>();
                  if (Bfe->lsb == 0 && Bfe->Width >= TestBits) {
                    Node = CurrentIR.GetNode(Bfe->Src);
                    H = CurrentIR.GetOp<IR::IROp_Header>(Node);
                  }
                }
                if (H->Op == OP_CONSTANT || H->Op == OP_INLINECONSTANT) {
                  uint64_t C {};
                  return TryInlineOrConst(CurrentIR.WrapNode(Node), C) && (C & TestMask) != 0;
                }
                if (H->Op == OP_OR && (H->Size == OpSize::i32Bit || H->Size == OpSize::i64Bit)) {
                  const uint64_t OpMask = (H->Size == OpSize::i32Bit ? 0xFFFFFFFFULL : ~0ULL) & TestMask;
                  uint64_t C {};
                  return (TryInlineOrConst(H->Args[0], C) && (C & OpMask) != 0) ||
                         (TryInlineOrConst(H->Args[1], C) && (C & OpMask) != 0);
                }
                if (H->Op == OP_LSHL && (H->Size == OpSize::i32Bit || H->Size == OpSize::i64Bit)) {
                  const uint32_t OpBits = IR::OpSizeAsBits(H->Size);
                  const uint64_t OpMask = (H->Size == OpSize::i32Bit ? 0xFFFFFFFFULL : ~0ULL) & TestMask;
                  Ref BaseNode = ResolveLocalReg(H->Args[0]);
                  uint64_t C {};
                  if (BaseNode && TryInlineOrConst(CurrentIR.WrapNode(BaseNode), C)) {
                    uint64_t S {};
                    if (TryInlineOrConst(H->Args[1], S)) {
                      return S < OpBits && ((C << S) & OpMask) != 0;
                    }
                    // Variable shift masks S mod OpBits; if bit 0 of C is set, bit (S mod OpBits) is guaranteed set.
                    return TestBits >= OpBits && (C & 1ULL) != 0;
                  }
                }
                if (H->Op == OP_XOR && (H->Size == OpSize::i32Bit || H->Size == OpSize::i64Bit)) {
                  const uint64_t OpMask = H->Size == OpSize::i32Bit ? 0xFFFFFFFFULL : ~0ULL;
                  // BLSMSK pattern: x ^ (x - 1) always has bit 0 set (never zero at any width >= 1).
                  auto MatchesSub1Of = [&](OrderedNodeWrapper SubWrap, OrderedNodeWrapper OtherWrap) -> bool {
                    if (!IsGPRWrap(SubWrap) || !IsGPRWrap(OtherWrap)) {
                      return false;
                    }
                    const auto* SubH = CurrentIR.GetOp<IR::IROp_Header>(SubWrap);
                    if (SubH->Size != H->Size || SubH->Args[0] != OtherWrap) {
                      return false;
                    }
                    uint64_t SubC {};
                    if ((SubH->Op == OP_SUB || SubH->Op == OP_SUBWITHFLAGS) && TryInlineOrConst(SubH->Args[1], SubC) && SubC == 1) {
                      return true;
                    }
                    if ((SubH->Op == OP_ADD || SubH->Op == OP_ADDWITHFLAGS) && TryInlineOrConst(SubH->Args[1], SubC) && (SubC & OpMask) == OpMask) {
                      return true;
                    }
                    return false;
                  };
                  if (MatchesSub1Of(H->Args[0], H->Args[1]) || MatchesSub1Of(H->Args[1], H->Args[0])) {
                    return true;
                  }
                }
                return false;
              };

              auto Walk = CodeNode->Header.Previous;
              for (uint32_t Steps = 0; Steps < 8 && !Walk.IsInvalid(); ++Steps) {
                Ref WNode = CurrentIR.GetNode(Walk);
                const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
                const IROps WOp = WH->Op;
                if (WOp == OP_TESTNZ || WOp == OP_TESTZ) {
                  if (WH->Size >= OpSize::i8Bit && WH->Size <= OpSize::i64Bit) {
                    const uint32_t TestBits = IR::OpSizeAsBits(WH->Size);
                    const uint64_t TestMask = TestBits >= 64 ? ~0ULL : ((1ULL << TestBits) - 1);
                    bool KnownZ = false;
                    bool ZVal = false;
                    uint64_t A {}, B {};
                    if (TryInlineOrConst(WH->Args[0], A) && TryInlineOrConst(WH->Args[1], B)) {
                      KnownZ = true;
                      ZVal = ((A & B) & TestMask) == 0;
                    } else if (!IsIncrement && WH->Args[0] == WH->Args[1] && IsGPRWrap(WH->Args[0]) && IsKnownNonZero(WH->Args[0], TestBits)) {
                      KnownZ = true;
                      ZVal = false;
                    }
                    if (KnownZ) {
                      const bool CondTrue = (SelCond == CondClass::EQ) ? ZVal : !ZVal;
                      if (CondTrue || !IsIncrement) {
                        const OrderedNodeWrapper ChosenWrap = CondTrue ? IROp->Args[0] : IROp->Args[1];
                        if (IsGPRWrap(ChosenWrap)) {
                          Ref ChosenNode = CurrentIR.GetNode(ChosenWrap);
                          const auto* ChosenH = CurrentIR.GetOp<IR::IROp_Header>(ChosenNode);
                          const bool WidthSafe =
                            ChosenH->Size == IROp->Size ||
                            (IROp->Size == OpSize::i64Bit && (ChosenH->Op == OP_FINDMSB || ChosenH->Op == OP_FINDLSB ||
                                                              ChosenH->Op == OP_COUNTLEADINGZEROES || ChosenH->Op == OP_FINDTRAILINGZEROES));
                          if (WidthSafe) {
                            IREmit->ReplaceUsesWithAfter(CodeNode, ChosenNode, CurrentIR.at(CodeNode));
                            RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                            Eliminated = true;
                          }
                        } else {
                          uint64_t ConstVal {};
                          if (TryInlineOrConst(ChosenWrap, ConstVal)) {
                            const uint64_t ResVal = (IROp->Size == OpSize::i32Bit) ? static_cast<uint32_t>(ConstVal) : ConstVal;
                            IREmit->SetWriteCursorBefore(CodeNode);
                            Ref NewNode = IREmit->_Constant(ResVal);
                            IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                            RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                            Eliminated = true;
                          }
                        }
                      } else {
                        uint64_t ConstVal {};
                        if (TryInlineOrConst(IROp->Args[1], ConstVal)) {
                          const uint64_t ResVal = (IROp->Size == OpSize::i32Bit) ? static_cast<uint32_t>(ConstVal + 1) : (ConstVal + 1);
                          IREmit->SetWriteCursorBefore(CodeNode);
                          Ref NewNode = IREmit->_Constant(ResVal);
                          IREmit->ReplaceUsesWithAfter(CodeNode, NewNode, CurrentIR.at(CodeNode));
                          RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                          Eliminated = true;
                        }
                      }
                    }
                  }
                  break;
                }
                if (WOp == OP_INLINECONSTANT || WOp == OP_CONSTANT || WOp == OP_LOADREGISTER || WOp == OP_STOREPF || WOp == OP_STOREAF ||
                    WOp == OP_STOREAPFLG || WOp == OP_GUESTOPCODE || WOp == OP_NZCVSELECT || WOp == OP_NZCVSELECTINCREMENT) {
                  Walk = WNode->Header.Previous;
                  continue;
                }
                if (WOp == OP_INVALIDATEFLAGS) {
                  const auto WInfo = Classify<kAPFLG>(const_cast<IROp_Header*>(WH));
                  if ((WInfo.Write() & FLAG_Z) == 0) {
                    Walk = WNode->Header.Previous;
                    continue;
                  }
                }
                break;
              }
            }

            // 3) Zero-extended 32-bit equality select elimination:
            //    After 32-bit SubNZCV/SubWithFlags(A, B) or CmpPairZ(Lo1, Hi1, Lo2, Hi2):
            //    NZCVSelect(i64Bit, EQ, T, F)  -> F  when {T, F} match a 32-bit compared pair
            //    NZCVSelect(i64Bit, NEQ, T, F) -> T  and BOTH T and F are known zero in [63:32].
            //    Eliminates redundant upper-32-bit-preserving csels on 64-bit guest 32-bit CMPXCHG
            //    and CMPXCHG8B when RAX/RDX are already known zero-extended.
            if (!Eliminated && !IsIncrement && IROp->Size == OpSize::i64Bit && (SelCond == CondClass::EQ || SelCond == CondClass::NEQ)) {
              const OrderedNodeWrapper TrueWrap = IROp->Args[0];
              const OrderedNodeWrapper FalseWrap = IROp->Args[1];
              if (IsGPRWrap(TrueWrap) && IsGPRWrap(FalseWrap)) {
                auto StripZeroExt32 = [&](OrderedNodeWrapper W) -> OrderedNodeWrapper {
                  const auto* H = CurrentIR.GetOp<IR::IROp_Header>(W);
                  if (H->Op == OP_BFE) {
                    const auto* Bfe = H->C<IR::IROp_Bfe>();
                    if (Bfe->lsb == 0 && Bfe->Width == 32) {
                      return Bfe->Src;
                    }
                  }
                  return W;
                };
                auto Same32 = [&](OrderedNodeWrapper A, OrderedNodeWrapper B) -> bool {
                  return A == B || StripZeroExt32(A) == B || A == StripZeroExt32(B);
                };

                auto IsKnownZeroUpper32Op = [](const IROp_Header* H) -> bool {
                  switch (H->Op) {
                  case OP_CONSTANT: return H->C<IR::IROp_Constant>()->Constant <= 0xFFFF'FFFFULL;
                  case OP_INLINECONSTANT: return H->C<IR::IROp_InlineConstant>()->Constant <= 0xFFFF'FFFFULL;
                  case OP_BFE: return H->C<IR::IROp_Bfe>()->Width <= 32;
                  case OP_LOADMEM: return H->C<IR::IROp_LoadMem>()->Class == RegClass::GPR && H->Size <= OpSize::i32Bit;
                  case OP_LOADMEMTSO: return H->C<IR::IROp_LoadMemTSO>()->Class == RegClass::GPR && H->Size <= OpSize::i32Bit;
                  case OP_CAS:
                  case OP_ATOMICSWAP:
                  case OP_ATOMICFETCHADD:
                  case OP_ATOMICFETCHSUB:
                  case OP_ATOMICFETCHAND:
                  case OP_ATOMICFETCHCLR:
                  case OP_ATOMICFETCHOR:
                  case OP_ATOMICFETCHXOR: return H->Size <= OpSize::i32Bit;
                  case OP_ADD:
                  case OP_SUB:
                  case OP_ADDWITHFLAGS:
                  case OP_SUBWITHFLAGS:
                  case OP_ADC:
                  case OP_ADCWITHFLAGS:
                  case OP_ADCZERO:
                  case OP_ADCZEROWITHFLAGS:
                  case OP_SBB:
                  case OP_SBBWITHFLAGS:
                  case OP_AND:
                  case OP_ANDWITHFLAGS:
                  case OP_ANDN:
                  case OP_OR:
                  case OP_XOR:
                  case OP_LSHL:
                  case OP_LSHR:
                  case OP_ASHR:
                  case OP_ROR:
                  case OP_MUL:
                  case OP_UMUL:
                  case OP_MULADD:
                  case OP_MULSUB:
                  case OP_NOT:
                  case OP_NEG:
                  case OP_NZCVSELECT:
                  case OP_NZCVSELECTINCREMENT:
                  case OP_ADDSHIFT:
                  case OP_SUBSHIFT:
                  case OP_ANDSHIFT:
                  case OP_XORSHIFT:
                  case OP_XORNSHIFT:
                  case OP_ORLSHL:
                  case OP_ORLSHR:
                  case OP_ORNROR:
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
                  case OP_ABS: return H->Size == OpSize::i32Bit;
                  default: return false;
                  }
                };

                auto IsKnownZeroUpper32 = [&](OrderedNodeWrapper Wrap, Ref CmpNode, bool AllowCASPairOut) -> bool {
                  Ref CurNode = CurrentIR.GetNode(Wrap);
                  const auto* H = CurrentIR.GetOp<IR::IROp_Header>(CurNode);
                  if (IsKnownZeroUpper32Op(H)) {
                    return true;
                  }
                  if (AllowCASPairOut && (H->Op == OP_ALLOCATEGPR || H->Op == OP_ALLOCATEGPRAFTER)) {
                    auto CWalk = CmpNode->Header.Previous;
                    for (uint32_t CSteps = 0; CSteps < 4 && !CWalk.IsInvalid(); ++CSteps) {
                      Ref CNode = CurrentIR.GetNode(CWalk);
                      const auto* CH = CurrentIR.GetOp<IR::IROp_Header>(CNode);
                      if (CH->Op == OP_CASPAIR) {
                        const auto* Cas = CH->C<IR::IROp_CASPair>();
                        return CH->ElementSize == OpSize::i32Bit && (Cas->OutLo == Wrap || Cas->OutHi == Wrap);
                      }
                      if (CH->Op == OP_BEGINBLOCK || CH->Op == OP_DIV || CH->Op == OP_UDIV || CH->Op == OP_POP || CH->Op == OP_POPTWO ||
                          CH->Op == OP_LOADMEMPAIR || CH->Op == OP_REPSCAS || CH->Op == OP_REPCMPS || CH->Op == OP_MEMCPY) {
                        return false;
                      }
                      CWalk = CNode->Header.Previous;
                    }
                    return false;
                  }
                  if (H->Op != OP_LOADREGISTER) {
                    return false;
                  }
                  for (uint32_t Depth = 0; Depth < 3; ++Depth) {
                    const auto* LoadOp = H->C<IR::IROp_LoadRegister>();
                    if ((LoadOp->Class != RegClass::GPR && LoadOp->Class != RegClass::GPRFixed) || LoadOp->Reg >= 32) {
                      return false;
                    }
                    const uint8_t Reg = LoadOp->Reg;
                    Ref StoredNode = nullptr;
                    auto LWalk = CurNode->Header.Previous;
                    for (uint32_t LSteps = 0; LSteps < 32 && !LWalk.IsInvalid(); ++LSteps) {
                      Ref WNode = CurrentIR.GetNode(LWalk);
                      const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
                      if (WH->Op == OP_BEGINBLOCK) {
                        break;
                      }
                      if (WH->Op == OP_STOREREGISTER) {
                        const auto Phys = PhysicalRegister(WNode);
                        if ((Phys.AsRegClass() == RegClass::GPR || Phys.AsRegClass() == RegClass::GPRFixed) && Phys.Reg == Reg) {
                          StoredNode = CurrentIR.GetNode(WH->Args[0]);
                          break;
                        }
                      } else if (!IsNonFaultingForDeadStore(WH->Op) && WH->Op != OP_GUESTOPCODE && WH->Op != OP_LOADMEM &&
                                 WH->Op != OP_LOADMEMTSO && WH->Op != OP_LOADMEMSIGNED && WH->Op != OP_STOREMEM && WH->Op != OP_STOREMEMTSO &&
                                 WH->Op != OP_PUSH && WH->Op != OP_CAS && WH->Op != OP_CASPAIR && WH->Op != OP_ATOMICSWAP &&
                                 WH->Op != OP_ATOMICFETCHADD && WH->Op != OP_ATOMICFETCHSUB && WH->Op != OP_ATOMICFETCHAND &&
                                 WH->Op != OP_ATOMICFETCHCLR && WH->Op != OP_ATOMICFETCHOR && WH->Op != OP_ATOMICFETCHXOR) {
                        break;
                      }
                      LWalk = WNode->Header.Previous;
                    }
                    if (!StoredNode) {
                      return false;
                    }
                    CurNode = StoredNode;
                    H = CurrentIR.GetOp<IR::IROp_Header>(CurNode);
                    if (IsKnownZeroUpper32Op(H)) {
                      return true;
                    }
                    if (H->Op != OP_LOADREGISTER) {
                      return false;
                    }
                  }
                  return false;
                };

                auto Walk = CodeNode->Header.Previous;
                for (uint32_t Steps = 0; Steps < 16 && !Walk.IsInvalid(); ++Steps) {
                  Ref WNode = CurrentIR.GetNode(Walk);
                  const auto* WH = CurrentIR.GetOp<IR::IROp_Header>(WNode);
                  const IROps WOp = WH->Op;
                  if (WOp == OP_BEGINBLOCK || IR::ImplicitFlagClobber(WOp)) {
                    break;
                  }
                  bool MatchedPair = false;
                  bool FromCmpPairZ = false;
                  if ((WOp == OP_SUBNZCV || WOp == OP_SUBWITHFLAGS) && WH->Size == OpSize::i32Bit) {
                    MatchedPair = (Same32(WH->Args[0], TrueWrap) && Same32(WH->Args[1], FalseWrap)) ||
                                  (Same32(WH->Args[0], FalseWrap) && Same32(WH->Args[1], TrueWrap));
                  } else if (WOp == OP_CMPPAIRZ && WH->Size == OpSize::i32Bit) {
                    const auto* Cmp = WH->C<IR::IROp_CmpPairZ>();
                    MatchedPair = (Same32(Cmp->Src1Lo, TrueWrap) && Same32(Cmp->Src2Lo, FalseWrap)) ||
                                  (Same32(Cmp->Src1Lo, FalseWrap) && Same32(Cmp->Src2Lo, TrueWrap)) ||
                                  (Same32(Cmp->Src1Hi, TrueWrap) && Same32(Cmp->Src2Hi, FalseWrap)) ||
                                  (Same32(Cmp->Src1Hi, FalseWrap) && Same32(Cmp->Src2Hi, TrueWrap));
                    FromCmpPairZ = MatchedPair;
                  }
                  if (MatchedPair) {
                    if (IsKnownZeroUpper32(TrueWrap, WNode, FromCmpPairZ) && IsKnownZeroUpper32(FalseWrap, WNode, FromCmpPairZ)) {
                      // When ZF==1, TrueVal and FalseVal match in [31:0] and both are 0 in [63:32],
                      // so TrueVal == FalseVal as full 64-bit values; the select always produces the non-EQ arm.
                      Ref Replacement = CurrentIR.GetNode(SelCond == CondClass::EQ ? FalseWrap : TrueWrap);
                      IREmit->ReplaceUsesWithAfter(CodeNode, Replacement, CurrentIR.at(CodeNode));
                      RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                    }
                    break;
                  }
                  const FlagInfo WInfo = Classify<kAPFLG>(const_cast<IROp_Header*>(WH));
                  if ((WInfo.Write() & FLAG_Z) != 0) {
                    break;
                  }
                  Walk = WNode->Header.Previous;
                }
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

        if constexpr (!kDryRun) {
          if (!Eliminated && IROp->Op == OP_NZCVSELECT && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
            constexpr uint32_t LiveHostFlags = FLAG_NZCV | (kAPFLG ? (FLAG_P | FLAG_A) : 0);
            if ((PreFlagsRead & LiveHostFlags) == 0) {
              Candidates |= KIND_NZCV_SELECT;
            }
          }
        }

        if constexpr (!kDryRun) {
          // Fuse 32/64-bit 1-bit RCL pattern:
          //   CV  = XorShift(OpSize, D, D, LSR, 1)
          //   Res = Adc(OpSize, D, D)
          //   RmifNZCV(CV, Bits - 2, FLAG_C | FLAG_V)
          // into AdcWithFlags(OpSize, D, D) when N, Z (and APFLG P/A) are dead.
          // Setting Eliminated = true preserves FlagsRead unchanged so the preceding
          // AdcWithFlags sees the live C/V on the next step.
          if (!Eliminated && IROp->Op == OP_RMIFNZCV) {
            constexpr uint32_t ClobberedFlags = FLAG_N | FLAG_Z | (kAPFLG ? (FLAG_P | FLAG_A) : 0);
            const auto* Rmif = IROp->C<IR::IROp_RmifNZCV>();
            if (Rmif->Mask != 0 && (Rmif->Mask & ~(FLAG_C | FLAG_V)) == 0 && (PreFlagsRead & ClobberedFlags) == 0 &&
                !CodeNode->Header.Previous.IsInvalid()) {
              const auto* SrcOp = CurrentIR.GetOp<IR::IROp_Header>(Rmif->Src);
              if (SrcOp->Op == OP_XORSHIFT && (SrcOp->Size == OpSize::i32Bit || SrcOp->Size == OpSize::i64Bit)) {
                const auto* XorShift = SrcOp->C<IR::IROp_XorShift>();
                const uint32_t Bits = IR::OpSizeAsBits(SrcOp->Size);
                if (XorShift->Shift == ShiftType::LSR && XorShift->ShiftAmount == 1 && XorShift->Src1 == XorShift->Src2 &&
                    Rmif->Rotate == Bits - 2) {
                  Ref PrevNode = CurrentIR.GetNode(CodeNode->Header.Previous);
                  auto* PrevOp = CurrentIR.GetOp<IR::IROp_Header>(PrevNode);
                  if (PrevOp->Op == OP_ADC && PrevOp->Size == SrcOp->Size) {
                    const auto* AdcOp = PrevOp->C<IR::IROp_Adc>();
                    if (AdcOp->Src1 == XorShift->Src1 && AdcOp->Src2 == XorShift->Src1) {
                      PrevOp->Op = OP_ADCWITHFLAGS;
                      RemoveNode<kDryRun>(IREmit, CurrentIR, CodeNode, IROp);
                      Eliminated = true;
                    }
                  }
                }
              }
            }
          }
        }

        if constexpr (!kDryRun && !kSolve) {
          if (!Eliminated && IROp->Op == OP_NZCVSELECT && !IsQuick()) {
            if (IsSetcc(CurrentIR, IROp)) {
              FoldSetccExtend(IREmit, CurrentIR, CodeNode, CFG, BlockIROp);
            }
            constexpr uint32_t HostFlags = FLAG_NZCV | (kAPFLG ? FLAG_P | FLAG_A : 0U);
            LastSelect = (PreFlagsRead & HostFlags) == 0 ? CodeNode : nullptr;
          }
        }

        // If we eliminated the instruction, preserve FlagsRead unchanged (for
        // dead writes, FlagsRead & Info.Write() is already 0; for flag-save/restore
        // elision on ADCX/ADOX and 1-bit RCL adcs fusion, live flags pass through).
        if (!Eliminated) {
          FlagsRead &= ~Info.Write();
          FlagsRead |= Info.Read();
        }
      }

      if constexpr (!kDryRun) {
        if (!Eliminated && (OpTraits[IROp->Op] & TRAIT_ADD_SUB)) {
          FoldNegImmAddSub<kAPFLG>(IREmit, CurrentIR, CodeNode, IROp, LiveFlags);

          if (IROp->Op == OP_ADD && (Candidates & KIND_SHIFT_USER) && IsAddToItself(CurrentIR, IROp)) {
            Candidates |= FOLD_SHIFTED_ALU;
          }
        }
      }

      if (kAPFLG && !Eliminated && IROp->Op == OP_TESTNZ && IROp->Size >= OpSize::i32Bit) {
        const auto* Src1H = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
        if (Src1H->Op == OP_LOADNZCV) {
          RecordLoadNZCVUser(CurrentIR.GetNode(IROp->Args[0]), CodeNode, 0);
        }
      }

      if (kAPFLG && kSolve && !Eliminated && (IROp->Op == OP_RMIFNZCV || IROp->Op == OP_BFE || IROp->Op == OP_SBFE || IROp->Op == OP_TESTNZ)) {
        NoteLoadNZCVUses(CurrentIR, IROp);
      } else if (!kSolve && !Eliminated && (ExitOp->Op == OP_JUMP || ExitOp->Op == OP_CONDJUMP || ExitOp->Op == OP_SWITCHJUMP)) {
        if (IROp->Op == OP_RMIFNZCV || IROp->Op == OP_SHIFTFLAGS || IROp->Op == OP_ROTATEFLAGS || IROp->Op == OP_CARRYINVERT ||
            IROp->Op == OP_STORENZCV || (IROp->Op == OP_CMPPAIRZ && IROp->C<IR::IROp_CmpPairZ>()->PreserveMask != 0)) {
          Scratch.FlagCycleCandidate = true;
        } else if constexpr (kAPFLG) {
          if (IROp->Op == OP_STOREAPFLG) {
            Scratch.FlagCycleCandidate |= IsPFAFWriteBack(CurrentIR, IROp);
          } else if ((IROp->Op == OP_CONDADDNZCV || IROp->Op == OP_CONDSUBNZCV) && (FlagsRead & (FLAG_P | FLAG_A)) != 0) {
            Scratch.FlagCycleCandidate = true;
          }
        }
      }
    }

    // Track single-bit BFE users of LoadNZCV/LoadNZCVOnly even outside kSolve.
    if (!Eliminated && IROp->Op == OP_BFE) {
      const auto* BfeSrcH = CurrentIR.GetOp<IROp_Header>(IROp->Args[0]);
      if (BfeSrcH->Op == OP_LOADNZCV || BfeSrcH->Op == OP_LOADNZCVONLY) {
        RecordLoadNZCVUser(CurrentIR.GetNode(IROp->Args[0]), CodeNode, 0);
      }
    }

    // The code above can replace the op, so this has to come after it.
    if (!kDryRun && !Eliminated) {
      BlockKinds OpKindBits = OpKinds[IROp->Op];
      if (static_cast<int64_t>(OpKindBits) < 0) [[unlikely]] {
        OpKindBits = ComputeCustomKind(View, IROp, AFP);
      }
      Candidates = AddInFront(Candidates, OpKindBits);
    }

    // Iterate in reverse
    if (CodeLast == CodeBegin) {
      break;
    }
    --CodeLast;
  }

  if constexpr (!kDryRun) {
    BlockCandidates[BlockIROp->ID] = Candidates;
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
  // The worklist above starts from "all flags live" (greatest fixed point), so flags
  // preserved across a loop backedge stay artificially live forever even when nothing
  // reads them (e.g. INC/DEC preserving CF via cset+rmif or mrs+bfi+msr, variable
  // ShiftFlags/RotateFlags, CmpPairZ preserve masks, CarryInvert, or APFLG ADCX/ADOX
  // PF/AF write-backs). Solve again from "nothing live" (least fixed point) without
  // mutating the IR, then apply the tighter live-flag sets. Unit exits still read every
  // flag. Under APFLG, this also counts a LoadNZCV as reading PF/AF only for RMIF/BFE
  // users of bits 26/27.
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

  if (APFLG) {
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
  } else {
    while (!Worklist.Empty()) {
      const uint32_t Block = Worklist.PopBack();
      auto* Info = CFG.Get(Block);
      Info->InWorklist = false;

      if (ProcessBlock<false, true, true>(IREmit, CurrentIR, Info->Node, CFG)) {
        CFG.ForEachPredecessor(Info, [&](uint32_t Pred) { CFG.AddWorklist(Worklist, Pred); });
      }
    }

    for (uint32_t ID = 0; ID < BlockCount; ++ID) {
      ProcessBlock<false, true, false>(IREmit, CurrentIR, CFG.BlockMap[ID].Node, CFG);
    }
  }
}

bool DeadFlagCalculationEliminination::FoldBitwiseExtrAndBitfield(IREmitter* IREmit, IRListView& CurrentIR) {
  bool CreatedBfe = false;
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
    case OP_ANDNWITHFLAGS:
    case OP_SUBNZCV:
    case OP_SUBSHIFTNZCV:
    case OP_SUBEXTNZCV:
    case OP_ADDNZCV:
    case OP_TESTNZ:
    case OP_TESTZ:
    case OP_CARRYINVERT:
    case OP_RMIFNZCV:
    case OP_STORENZCV:
    case OP_STOREAPFLG:
    case OP_VSTRINGEQUALANY:
    case OP_VSTRINGRANGES: return true;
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
    const uint32_t BlockID = BlockHeader->C<IROp_CodeBlock>()->ID;
    if (!(BlockCandidates[BlockID] & FOLD_BITFIELD)) {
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
          if (ValOp == OP_LSHL || ValOp == OP_LSHR || ValOp == OP_ASHR || ValOp == OP_ROR || ValOp == OP_NOT || ValOp == OP_BFE ||
              ValOp == OP_FINDMSB) {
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
                  if (Lsb == 0) {
                    BlockCandidates[BlockID] |= KIND_PARTIAL_REG;
                    if ((Op == OP_LSHR && Size == OpSize::i64Bit && Width == 32) ||
                        (Op == OP_ASHR && (Width == 8 || Width == 16 || Width == 32))) {
                      BlockCandidates[BlockID] |= KIND_BFE;
                      CreatedBfe = true;
                    }
                  }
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
                    if (ShiftAmt == 0) {
                      BlockCandidates[BlockID] |= KIND_PARTIAL_REG;
                      if (Size == OpSize::i64Bit && Width == 32) {
                        BlockCandidates[BlockID] |= KIND_BFE;
                        CreatedBfe = true;
                      }
                    }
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

        // 2) Bitfield extract from shift-right + contiguous low-bit mask (ubfx),
        //    or narrowing an existing Bfe with a constant mask (e.g. vmovmskps + and reg8, 7 -> ubfx #15, #3).
        if (Op == OP_AND) {
          const uint64_t SizeMask = (Size == OpSize::i32Bit) ? 0xFFFFFFFFULL : ~0ULL;
          auto TryFoldShrOrBfeAnd = [&](OrderedNodeWrapper SrcWrap, OrderedNodeWrapper ConstWrap) -> bool {
            uint64_t Mask = 0;
            Ref ConstNode = nullptr;
            if (!TryGetConst(ConstWrap, Size, Mask, ConstNode) || Mask == 0) {
              return false;
            }

            ResolvedProducer Prod;
            if (!ResolveProducer(SrcWrap, CodeNode, Prod)) {
              return false;
            }
            const auto* ProdHeader = CurrentIR.GetOp<IROp_Header>(Prod.Producer);

            if (ProdHeader->Op == OP_BFE &&
                (ProdHeader->Size == Size || (Size == OpSize::i64Bit && ProdHeader->Size == OpSize::i32Bit)) &&
                IsGPRNode(ProdHeader->Args[0])) {
              const auto* Bfe = ProdHeader->C<IR::IROp_Bfe>();
              const uint64_t BfeMask = Bfe->Width >= 64 ? ~0ULL : ((1ULL << Bfe->Width) - 1);
              const uint64_t EffMask = Mask & BfeMask;
              if (EffMask == 0 || (EffMask & (EffMask + 1)) != 0) {
                return false;
              }
              const uint8_t NewWidth = static_cast<uint8_t>(std::countr_one(EffMask));
              Ref SrcNode = CurrentIR.GetNode(Bfe->Src);
              IREmit->SetWriteCursorBefore(CodeNode);
              Ref NewOp = IREmit->_Bfe(ProdHeader->Size, NewWidth, Bfe->lsb, SrcNode);
              if (CodeNode->GetUses() != 0) {
                IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
              }
              IREmit->Remove(CodeNode);
              RemoveProducer(Prod);
              RemoveIfDeadConst(ConstNode);
              return true;
            }

            if (!Prod.DeadStore) {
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

            uint8_t Lsb = 0;
            if (ProdHeader->Op != OP_LSHR || ProdHeader->Size != Size || !IsGPRNode(ProdHeader->Args[0]) ||
                !TryGetInlineShiftAmt(ProdHeader->Args[1], Size, Lsb)) {
              return false;
            }

            const uint8_t Width = static_cast<uint8_t>(std::min<uint32_t>(MaskWidth, Bits - Lsb));
            Ref SrcNode = CurrentIR.GetNode(ProdHeader->Args[0]);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewOp = IREmit->_Bfe(Size, Width, Lsb, SrcNode);
            if (Lsb == 0) {
              BlockCandidates[BlockID] |= KIND_PARTIAL_REG;
              if (Size == OpSize::i64Bit && Width == 32) {
                BlockCandidates[BlockID] |= KIND_BFE;
                CreatedBfe = true;
              }
            }
            if (CodeNode->GetUses() != 0) {
              IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
            }
            IREmit->Remove(CodeNode);
            RemoveProducer(Prod);
            RemoveIfDeadConst(ConstNode);
            return true;
          };

          if (TryFoldShrOrBfeAnd(IROp->Args[0], IROp->Args[1]) || TryFoldShrOrBfeAnd(IROp->Args[1], IROp->Args[0])) {
            continue;
          }
        }

        // 2b) Xor(FindMSB(Size, Src), Bits - 1) -> CountLeadingZeroes(Size, Src).
        // FindMSB lowers to clz + eor #(Bits - 1); xoring by (Bits - 1) cancels the eor for all inputs.
        if (Op == OP_XOR) {
          auto TryFoldFindMSBXor = [&](OrderedNodeWrapper SrcWrap, OrderedNodeWrapper ConstWrap) -> bool {
            uint64_t C = 0;
            Ref ConstNode = nullptr;
            if (!TryGetConst(ConstWrap, Size, C, ConstNode) || C != static_cast<uint64_t>(Bits - 1)) {
              return false;
            }
            ResolvedProducer Prod;
            if (!ResolveProducer(SrcWrap, CodeNode, Prod)) {
              return false;
            }
            const auto* ProdHeader = CurrentIR.GetOp<IROp_Header>(Prod.Producer);
            if (ProdHeader->Op != OP_FINDMSB || ProdHeader->Size != Size || !IsGPRNode(ProdHeader->Args[0])) {
              return false;
            }
            Ref SrcNode = CurrentIR.GetNode(ProdHeader->Args[0]);
            IREmit->SetWriteCursorBefore(CodeNode);
            Ref NewOp = IREmit->_CountLeadingZeroes(Size, SrcNode);
            if (CodeNode->GetUses() != 0) {
              IREmit->ReplaceUsesWithAfter(CodeNode, NewOp, CurrentIR.at(CodeNode));
            }
            IREmit->Remove(CodeNode);
            RemoveProducer(Prod);
            RemoveIfDeadConst(ConstNode);
            return true;
          };

          if (TryFoldFindMSBXor(IROp->Args[0], IROp->Args[1]) || TryFoldFindMSBXor(IROp->Args[1], IROp->Args[0])) {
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
  return CreatedBfe;
}

static bool IsFPRClass(RegClass Class) {
  return Class == RegClass::FPRFixed || Class == RegClass::FPR;
}

// Finds which upper bits of the XMM registers are zero at the start of each block, for FoldScalarZeroInsert.
//
// A loop that sums in a register clears it, or loads it with MOVSS, before the first iteration, and scalar instructions keep
// its upper bits as they are. So they are still zero at the start of every iteration.
//
// This starts from "everything is zero" and only ever raises a bound, until each block agrees with all of its predecessors.
// The result is then true by induction over the executed blocks. Blocks that can be entered from outside start as unknown.
// Returns false if there is nothing to find.
bool DeadFlagCalculationEliminination::SolveZeroAboveAcrossBlocks(IRListView& CurrentIR, const ControlFlowGraph& CFG) {
  using Kind = ZeroAboveFact::Kind;
  auto& Facts = ZeroAboveSolver.Facts;
  auto& FactEnd = ZeroAboveSolver.FactEnd;
  auto& Order = ZeroAboveSolver.Order;
  auto& Value = ZeroAboveSolver.Value;
  auto& In = ZeroAboveSolver.In;
  auto& Out = ZeroAboveSolver.Out;

  const uint32_t BlockCount = CFG.BlockMap.size();
  Facts.clear();
  Order.clear();
  FactEnd.assign(BlockCount, 0);

  bool HasInsert = false;
  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      const IROps Op = IROp->Op;
      if (!(OpTraits[Op] & TRAIT_ZERO_ABOVE)) {
        continue;
      }
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
      auto Add = [&](Kind Op, uint8_t Reg, uint8_t Bits, uint32_t A = 0, uint32_t B = 0) {
        Facts.push_back({.Op = Op, .Reg = Reg, .Bits = Bits, .Dst = ID, .A = A, .B = B});
      };
      const bool Is128Bit = IROp->Size == OpSize::i128Bit;
      const bool IsFloatElement = IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit;

      switch (Op) {
      case OP_LOADREGISTER: {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsFPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
          Add(Kind::LoadReg, LoadOp->Reg, 0);
        }
        break;
      }
      case OP_STOREREGISTER: {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsFPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          Add(Is128Bit ? Kind::StoreReg : Kind::UnknownReg, Phys.Reg, 0, IROp->Args[0].ID().Value);
        }
        break;
      }
      case OP_LOADNAMEDVECTORCONSTANT:
        if (IsZeroVectorOp(IROp)) {
          Add(Kind::Const, 0, 0);
        } else if (IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
          Add(Kind::Const, 0, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        }
        break;
      case OP_VECTORIMM:
        if (IsZeroVectorOp(IROp)) {
          Add(Kind::Const, 0, 0);
        }
        break;
      case OP_LOADMEM:
      case OP_LOADMEMTSO: {
        const auto Class = Op == OP_LOADMEM ? IROp->C<IROp_LoadMem>()->Class : IROp->C<IROp_LoadMemTSO>()->Class;
        if (Class == RegClass::FPR && IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
          Add(Kind::Const, 0, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        }
        break;
      }
      case OP_LOADCONTEXT:
      case OP_LOADCONTEXTINDEXED: {
        const auto Class = Op == OP_LOADCONTEXT ? IROp->C<IROp_LoadContext>()->Class : IROp->C<IROp_LoadContextIndexed>()->Class;
        if (Class == RegClass::FPR && IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
          Add(Kind::Const, 0, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        }
        break;
      }
      case OP_VCASTFROMGPR:
        if (IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i64Bit) {
          Add(Kind::Const, 0, IROp->ElementSize <= OpSize::i32Bit ? 32 : 64);
        }
        break;
      case OP_VINSGPR: {
        const auto* InsOp = IROp->C<IROp_VInsGPR>();
        if (Is128Bit && IsFloatElement && InsOp->DestIdx == 0) {
          const uint32_t Vector = InsOp->DestVector.ID().Value;
          Add(Kind::Max, 0, IR::OpSizeAsBits(IROp->ElementSize), Vector, Vector);
        }
        break;
      }
      case OP_VMOV:
        if (IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
          Add(Kind::Const, 0, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        }
        break;
      case OP_VFADDV:
        if (Is128Bit && IsFloatElement) {
          Add(Kind::Const, 0, IR::OpSizeAsBits(IROp->ElementSize));
        }
        break;
      case OP_VAND:
        if (Is128Bit) {
          Add(Kind::Min, 0, 0, IROp->Args[0].ID().Value, IROp->Args[1].ID().Value);
        }
        break;
      case OP_VANDN:
        // Vector1 & ~Vector2
        if (Is128Bit) {
          Add(Kind::Max, 0, 0, IROp->Args[0].ID().Value, IROp->Args[0].ID().Value);
        }
        break;
      case OP_VOR:
      case OP_VXOR:
        if (Is128Bit) {
          if (Op == OP_VXOR && IROp->Args[0] == IROp->Args[1]) {
            Add(Kind::Const, 0, 0);
          } else {
            Add(Kind::Max, 0, 0, IROp->Args[0].ID().Value, IROp->Args[1].ID().Value);
          }
        }
        break;
      case OP_VINSELEMENT: {
        const auto* InsOp = IROp->C<IROp_VInsElement>();
        if (Is128Bit && IsFloatElement && InsOp->DestIdx == 0) {
          HasInsert = true;
          const uint32_t Vector = InsOp->DestVector.ID().Value;
          Add(Kind::Max, 0, IR::OpSizeAsBits(IROp->ElementSize), Vector, Vector);
        }
        break;
      }
      case OP_VSTOFVECTORINSERT:
        if (IROp->C<IROp_VSToFVectorInsert>()->HasTwoElements) {
          break;
        }
        [[fallthrough]];
      case OP_VSTOFGPRINSERT:
      case OP_VFADDSCALARINSERT:
      case OP_VFSUBSCALARINSERT:
      case OP_VFMULSCALARINSERT:
      case OP_VFDIVSCALARINSERT:
      case OP_VFMINSCALARINSERT:
      case OP_VFMAXSCALARINSERT:
      case OP_VFSQRTSCALARINSERT:
      case OP_VFRSQRTSCALARINSERT:
      case OP_VFRECPSCALARINSERT:
      case OP_VFTOFSCALARINSERT:
      case OP_VFTOISCALARINSERT:
      case OP_VFCMPSCALARINSERT:
      case OP_VFMLASCALARINSERT:
      case OP_VFMLSSCALARINSERT:
      case OP_VFNMLASCALARINSERT:
      case OP_VFNMLSSCALARINSERT:
        // The first source supplies the bits above the element. With FEAT_AFP most of these are a single instruction already.
        if (Is128Bit && IsFloatElement) {
          HasInsert |= !AFP || IsScalarFMAInsert(Op);
          const uint32_t Upper = IROp->Args[0].ID().Value;
          Add(Kind::Max, 0, IR::OpSizeAsBits(IROp->ElementSize), Upper, Upper);
        }
        break;
      case OP_FCMP: HasInsert = true; break;
      // Doesn't preserve the registers.
      default: Add(Kind::UnknownAll, 0, 0); break;
      }
    }

    const uint32_t BlockID = BlockHeader->C<IROp_CodeBlock>()->ID;
    FactEnd[BlockID] = Facts.size();
    Order.push_back(BlockID);
  }

  if (!HasInsert) {
    return false;
  }

  // Values without a fact stay unknown.
  Value.assign(CurrentIR.GetSSACount(), ZeroAboveUnknown);
  ZeroAboveRegs Unknown;
  Unknown.fill(ZeroAboveUnknown);
  In.assign(BlockCount, ZeroAboveRegs {});
  Out.assign(BlockCount, ZeroAboveRegs {});
  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    const auto* BlockOp = BlockHeader->C<IROp_CodeBlock>();
    if (BlockOp->ID == 0 || BlockOp->EntryPoint || CFG.BlockMap[BlockOp->ID].PredCount == 0) {
      In[BlockOp->ID] = Unknown;
    }
  }

  // Nearly all code needs two or three rounds. The limit keeps the translation time of strange code in check.
  constexpr uint32_t MaxRounds = 8;
  bool Changed = true;
  for (uint32_t Round = 0; Changed; ++Round) {
    if (Round == MaxRounds) {
      return false;
    }
    Changed = false;

    uint32_t FactBegin = 0;
    for (const uint32_t BlockID : Order) {
      const uint32_t Begin = std::exchange(FactBegin, FactEnd[BlockID]);
      auto Regs = In[BlockID];
      CFG.ForEachPredecessor(&CFG.BlockMap[BlockID], [&](uint32_t Pred) { Regs = MaxOfRegs(Regs, Out[Pred]); });
      if (Round != 0 && Regs == In[BlockID]) {
        continue;
      }
      In[BlockID] = Regs;

      for (uint32_t i = Begin; i < FactEnd[BlockID]; ++i) {
        const auto& Fact = Facts[i];
        switch (Fact.Op) {
        case Kind::LoadReg: Value[Fact.Dst] = Regs[Fact.Reg]; break;
        case Kind::StoreReg: Regs[Fact.Reg] = Value[Fact.A]; break;
        case Kind::UnknownReg: Regs[Fact.Reg] = ZeroAboveUnknown; break;
        case Kind::UnknownAll: Regs = Unknown; break;
        case Kind::Const: Value[Fact.Dst] = Fact.Bits; break;
        case Kind::Max: Value[Fact.Dst] = std::max({Value[Fact.A], Value[Fact.B], Fact.Bits}); break;
        case Kind::Min: Value[Fact.Dst] = std::min(Value[Fact.A], Value[Fact.B]); break;
        }
      }

      if (Regs != Out[BlockID]) {
        Out[BlockID] = Regs;
        Changed = true;
      }
    }
  }

  return true;
}

// Without SVE256, standalone 128-bit zero stores to CPUState::avx_high (for example after RFCE folds a
// vector value to zero, or in single-block functions skipped by AVXHighPromotion) can be lowered to a
// 64-bit GPR StoreContextPair(0, 0) (`stp xzr, xzr`) so no zero vector needs to be materialized.
void DeadFlagCalculationEliminination::LowerZeroAVXHighStores(IREmitter* IREmit) {
  const auto CurrentIR = IREmit->ViewIR();
  static constexpr uint32_t HighStart = offsetof(Core::CPUState, avx_high);
  static constexpr uint32_t HighEnd = HighStart + sizeof(Core::CPUState::avx_high);
  constexpr uint32_t MaxGPRPairOffset = 504;

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    auto Code = CurrentIR.GetCode(Block);
    for (auto It = Code.begin(); It != Code.end();) {
      auto [CodeNode, IROp] = It();
      ++It;
      if (IROp->Op != OP_STORECONTEXT || IROp->Size != OpSize::i128Bit) {
        continue;
      }
      const auto* Op = IROp->C<IROp_StoreContext>();
      Ref Value = CurrentIR.GetNode(Op->Value);
      if (Op->Offset < HighStart || Op->Offset >= HighEnd || (Op->Offset % 8) != 0 || Op->Offset > MaxGPRPairOffset ||
          !IsZeroVectorOp(CurrentIR.GetOp<IROp_Header>(Value))) {
        continue;
      }
      IREmit->SetWriteCursorBefore(CodeNode);
      Ref Zero = IREmit->_Constant(0);
      Ref STP = IREmit->_StoreContextPair(OpSize::i64Bit, RegClass::GPR, Zero, Zero, Op->Offset);
      Ref InlineZero = IREmit->_InlineConstant(0);
      IREmit->ReplaceNodeArgument(STP, 0, InlineZero);
      IREmit->ReplaceNodeArgument(STP, 1, InlineZero);
      if (Zero->GetUses() == 0) {
        IREmit->Remove(Zero);
      }
      IREmit->Remove(CodeNode);
      if (Value->GetUses() == 0) {
        IREmit->Remove(Value);
      }
    }
  }
}

// Returns true if there are scalar inserts left that ForwardScalarInserts can improve.
bool DeadFlagCalculationEliminination::FoldScalarZeroInsert(IREmitter* IREmit, IRListView& CurrentIR, const ControlFlowGraph* CFG) {
  bool HasInsertLeft = false;
  const bool HasBlockEntryState = CFG && HasScalarInsert && SolveZeroAboveAcrossBlocks(CurrentIR, *CFG);

  const uint32_t OrigSSACount = CurrentIR.GetSSACount();
  if (ScalarZeroScratch.Stamp.size() < OrigSSACount) {
    ScalarZeroScratch.Stamp.resize(OrigSSACount, 0);
    ScalarZeroScratch.ZeroAbove.resize(OrigSSACount, 128);
    ScalarZeroScratch.LoadReg.resize(OrigSSACount, 0xFF);
    ScalarZeroScratch.LoadZeroStore.resize(OrigSSACount, nullptr);
  }

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & KIND_SCALAR_ZERO_INSERT)) {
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

    ZeroAboveRegs RegZeroAbove;
    if (HasBlockEntryState) {
      RegZeroAbove = ZeroAboveSolver.In[BlockHeader->C<IROp_CodeBlock>()->ID];
    } else {
      RegZeroAbove.fill(ZeroAboveUnknown);
    }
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
      if (!IsNonFaultingForDeadStore(Op)) {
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

      if (Op == OP_LOADNAMEDVECTORCONSTANT && IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
        SetZeroAbove(CodeNode, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        continue;
      }

      if (Op == OP_LOADMEM || Op == OP_LOADMEMTSO) {
        const auto Class = Op == OP_LOADMEM ? IROp->C<IROp_LoadMem>()->Class : IROp->C<IROp_LoadMemTSO>()->Class;
        if (Class == RegClass::FPR && IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
          SetZeroAbove(CodeNode, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        }
        continue;
      }

      if (Op == OP_LOADCONTEXT || Op == OP_LOADCONTEXTINDEXED) {
        const auto Class = Op == OP_LOADCONTEXT ? IROp->C<IROp_LoadContext>()->Class : IROp->C<IROp_LoadContextIndexed>()->Class;
        if (Class == RegClass::FPR && IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
          SetZeroAbove(CodeNode, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        }
        continue;
      }

      if (Op == OP_VCASTFROMGPR) {
        // FMOV (general->SIMD) unconditionally zeroes bits [127:esize], even under FEAT_AFP.
        if (IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i64Bit) {
          SetZeroAbove(CodeNode, IROp->ElementSize <= OpSize::i32Bit ? 32 : 64);
        }
        continue;
      }

      if (Op == OP_VMOV && IROp->Size >= OpSize::i8Bit && IROp->Size <= OpSize::i64Bit) {
        SetZeroAbove(CodeNode, IROp->Size <= OpSize::i32Bit ? 32 : 64);
        continue;
      }

      if (Op == OP_VINSGPR) {
        const auto* InsOp = IROp->C<IROp_VInsGPR>();
        if (IROp->Size == OpSize::i128Bit && InsOp->DestIdx == 0 && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          if (GetZeroAbove(InsOp->DestVector) <= ElemBits) {
            SetZeroAbove(CodeNode, ElemBits);
          }
        }
        continue;
      }

      if (Op == OP_VFADDV && IROp->Size == OpSize::i128Bit &&
          (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
        SetZeroAbove(CodeNode, static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize)));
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

      if (Op == OP_VANDN && IROp->Size == OpSize::i128Bit) {
        const uint8_t Bits = GetZeroAbove(IROp->Args[0]);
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

      if (Op == OP_FCMP) {
        const auto* CmpOp = IROp->C<IROp_FCmp>();
        if (CmpOp->ElementSize == OpSize::i32Bit || CmpOp->ElementSize == OpSize::i64Bit) {
          Ref Scalar2Node = CurrentIR.GetNode(CmpOp->Scalar2);
          if (CurrentIR.GetOp<IROp_Header>(Scalar2Node)->Op != OP_INLINECONSTANT && GetZeroAbove(CmpOp->Scalar2) == 0) {
            IREmit->SetWriteCursorBefore(CodeNode);
            IREmit->ReplaceNodeArgument(CodeNode, IROp_FCmp::Scalar2_Index, IREmit->_InlineConstant(0));
            CleanupDeadLoadOrZero(Scalar2Node);
          }
        }
        continue;
      }

      if (Op == OP_VINSELEMENT) {
        const auto* InsOp = IROp->C<IROp_VInsElement>();
        if (IROp->Size == OpSize::i128Bit && InsOp->DestIdx == 0 && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          const uint8_t DstZero = GetZeroAbove(InsOp->DestVector);
          if (InsOp->SrcIdx == 0 && DstZero <= ElemBits && GetZeroAbove(InsOp->SrcVector) <= ElemBits) {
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
          HasInsertLeft |= !AFP;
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
          HasInsertLeft |= !AFP;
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

          HasInsertLeft |= !AFP;
          if (Vec1Zero <= ElemBits) {
            SetZeroAbove(CodeNode, ElemBits);
          }
        }
        continue;
      }

      if (Op == OP_VFMINSCALARINSERT || Op == OP_VFMAXSCALARINSERT || Op == OP_VFRECPSCALARINSERT || Op == OP_VFRSQRTSCALARINSERT ||
          Op == OP_VFTOISCALARINSERT || Op == OP_VFCMPSCALARINSERT || IsScalarFMAInsert(Op)) {
        if (IROp->Size == OpSize::i128Bit && (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit)) {
          const uint8_t ElemBits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize));
          if (GetZeroAbove(IROp->Args[0]) <= ElemBits) {
            bool ScalarZeroesUpper = true;
            if (Op == OP_VFCMPSCALARINSERT) {
              // These two end in a 64-bit MVN, which would set bits [63:32] after a 32-bit compare.
              const auto Compare = IROp->C<IROp_VFCMPScalarInsert>()->Op;
              ScalarZeroesUpper = ElemBits == 64 || (Compare != FloatCompareOp::UNO && Compare != FloatCompareOp::NEQ);
            }
            if (!AFP && ScalarZeroesUpper) {
              // With the size of the element, the JIT leaves out the insert and the scalar operation zeroes the rest.
              IROp->Size = IROp->ElementSize;
              if ((Op == OP_VFRECPSCALARINSERT || Op == OP_VFRSQRTSCALARINSERT || Op == OP_VFTOISCALARINSERT || IsScalarFMAInsert(Op)) &&
                  IROp->Args[0] != IROp->Args[1]) {
                Ref OldUpper = CurrentIR.GetNode(IROp->Args[0]);
                IREmit->ReplaceNodeArgument(CodeNode, 0, CurrentIR.GetNode(IROp->Args[1]));
                CleanupDeadLoadOrZero(OldUpper);
              }
            } else if (AFP && IsScalarFMAInsert(Op) && IROp->Args[0] != IROp->Args[3] && GetZeroAbove(IROp->Args[3]) <= ElemBits) {
              // FMADD with FEAT_AFP merges into the addend, which is zero there as well. So the insert isn't necessary.
              Ref Upper = CurrentIR.GetNode(IROp->Args[0]);
              IREmit->ReplaceNodeArgument(CodeNode, 0, CurrentIR.GetNode(IROp->Args[3]));
              CleanupDeadLoadOrZero(Upper);
            }
            SetZeroAbove(CodeNode, ElemBits);
          }
          HasInsertLeft |= !AFP && IROp->Size == OpSize::i128Bit;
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

  return HasInsertLeft;
}

// Dead-upper elimination and scalar insert forwarding across !AFP, FEAT_AFP, and SVE256.
//
// 1. Dead-upper elimination (TrulyDead, all configurations including FEAT_AFP and SVE256):
//    When every consumer of a ScalarInsert only reads its low element (or is itself a TrulyDead
//    ScalarInsert) and any StoreRegister is overwritten before a potentially-faulting op, the upper
//    bits [127:esize] (or [255:esize] on SVE256) are strictly dead. Narrowing Size to ElementSize
//    (or rewriting VSToFGPRInsert to Float_FromGPR_S) emits 1 scalar instruction, drops dead Upper
//    operands (and dead anti-dependency zeroing stores), and eliminates VInsElement completely.
//
// 2. Live-chain forwarding/splitting (!SVE256):
//    Lets scalar instructions consume each other's scalar results directly instead of the merged
//    XMM register, deferring the single VInsElement to the end of the chain. On FEAT_AFP, live
//    splitting only starts from ops that emit > 1 instruction under FPCR.NEP == 1 (scalar FMA with
//    Upper != Addend and VFCMPScalarInsert UNO/NEQ/ORD) so 1-instruction AFP ops never regress.
void DeadFlagCalculationEliminination::ForwardScalarInserts(IREmitter* IREmit) {
  // A new view, because the pass before this one may have added nodes.
  auto CurrentIR = IREmit->ViewIR();
  constexpr uint32_t NoDef = ~0U;
  // A result that is used directly occupies a temporary register until then. Far uses read the guest register instead.
  constexpr uint32_t MaxDistance = 24;
  const OpSize FullSize = SVE256 ? OpSize::i256Bit : OpSize::i128Bit;

  auto& Defs = ScalarInsertScratch.Defs;
  auto& Uses = ScalarInsertScratch.Uses;
  auto& UpperEdges = ScalarInsertScratch.UpperEdges;
  auto& Loads = ScalarInsertScratch.Loads;
  auto& LoadInfo = ScalarInsertScratch.LoadInfo;
  auto& NodeToDef = ScalarInsertScratch.NodeToDef;

  enum class ArgKind { Low, Upper, LowAndUpper, NotAnInsert };

  // What the scalar inserts need of each operand.
  auto GetInsertArgKind = [](const IROp_Header* IROp, uint32_t Arg) {
    switch (IROp->Op) {
    case OP_VFADDSCALARINSERT:
    case OP_VFSUBSCALARINSERT:
    case OP_VFMULSCALARINSERT:
    case OP_VFDIVSCALARINSERT:
    case OP_VFMINSCALARINSERT:
    case OP_VFMAXSCALARINSERT:
    case OP_VFCMPSCALARINSERT: return Arg == 0 ? ArgKind::LowAndUpper : ArgKind::Low;
    case OP_VSTOFVECTORINSERT:
      if (IROp->C<IROp_VSToFVectorInsert>()->HasTwoElements) {
        return ArgKind::NotAnInsert;
      }
      return Arg == 0 ? ArgKind::Upper : ArgKind::Low;
    case OP_VSTOFGPRINSERT:
    case OP_VFSQRTSCALARINSERT:
    case OP_VFRSQRTSCALARINSERT:
    case OP_VFRECPSCALARINSERT:
    case OP_VFTOFSCALARINSERT:
    case OP_VFTOISCALARINSERT:
    case OP_VFMLASCALARINSERT:
    case OP_VFMLSSCALARINSERT:
    case OP_VFNMLASCALARINSERT:
    case OP_VFNMLSSCALARINSERT: return Arg == 0 ? ArgKind::Upper : ArgKind::Low;
    default: return ArgKind::NotAnInsert;
    }
  };

  auto IsMultiInstOnAFP = [](const IROp_Header* H) -> bool {
    if (IsScalarFMAInsert(H->Op)) {
      return H->Args[0] != H->Args[3];
    }
    if (H->Op == OP_VFCMPSCALARINSERT) {
      const auto Cmp = H->C<IROp_VFCMPScalarInsert>()->Op;
      return Cmp == FloatCompareOp::UNO || Cmp == FloatCompareOp::NEQ || Cmp == FloatCompareOp::ORD;
    }
    return false;
  };

  auto ClearZeroUpperBits = [](IROp_Header* IROp) {
    switch (IROp->Op) {
    case OP_VFADDSCALARINSERT: IROp->CW<IROp_VFAddScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFSUBSCALARINSERT: IROp->CW<IROp_VFSubScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFMULSCALARINSERT: IROp->CW<IROp_VFMulScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFDIVSCALARINSERT: IROp->CW<IROp_VFDivScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFMINSCALARINSERT: IROp->CW<IROp_VFMinScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFMAXSCALARINSERT: IROp->CW<IROp_VFMaxScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFSQRTSCALARINSERT: IROp->CW<IROp_VFSqrtScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFRSQRTSCALARINSERT: IROp->CW<IROp_VFRSqrtScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFRECPSCALARINSERT: IROp->CW<IROp_VFRecpScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFTOFSCALARINSERT: IROp->CW<IROp_VFToFScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VSTOFVECTORINSERT: IROp->CW<IROp_VSToFVectorInsert>()->ZeroUpperBits = false; break;
    case OP_VFTOISCALARINSERT: IROp->CW<IROp_VFToIScalarInsert>()->ZeroUpperBits = false; break;
    case OP_VFCMPSCALARINSERT: IROp->CW<IROp_VFCMPScalarInsert>()->ZeroUpperBits = false; break;
    default: break;
    }
  };

  // Everything that an operation reads of this operand is in its low bits. Returns their number, or 128.
  auto GetLowBits = [&](const IROp_Header* IROp, uint32_t Arg) -> uint32_t {
    OpSize Size = OpSize::i128Bit;
    switch (IROp->Op) {
    case OP_VFADD:
    case OP_VFSUB:
    case OP_VFMUL:
    case OP_VFDIV:
      // Under FEAT_AFP (FPCR.NEP == 1), 2-input scalar FP ops copy [127:esize] from Arg 0.
      if (!AFP || Arg != 0) {
        Size = IROp->Size;
      }
      break;
    case OP_VFSQRT:
    case OP_VECTOR_FTOI:
    case OP_VECTOR_STOF:
    case OP_FLOAT_F64TOIWITHMODE:
    case OP_VMOV: Size = IROp->Size; break;
    case OP_FCMP: Size = IROp->C<IROp_FCmp>()->ElementSize; break;
    case OP_FLOAT_FTOF: Size = IROp->C<IROp_Float_FToF>()->SrcElementSize; break;
    case OP_FLOAT_TOGPR_ZS: Size = IROp->C<IROp_Float_ToGPR_ZS>()->SrcElementSize; break;
    case OP_VFTOFSCALARINSERT: Size = IROp->C<IROp_VFToFScalarInsert>()->SrcElementSize; break;
    case OP_VSTOFVECTORINSERT:
      if (!IROp->C<IROp_VSToFVectorInsert>()->HasTwoElements) {
        Size = IROp->C<IROp_VSToFVectorInsert>()->SrcElementSize;
      }
      break;
    case OP_STOREMEM:
    case OP_STOREMEMTSO:
    case OP_STORECONTEXT:
    case OP_STORECONTEXTINDEXED:
      if (Arg == 0) {
        Size = IROp->Size;
      }
      break;
    case OP_STOREMEMPAIR:
    case OP_STORECONTEXTPAIR:
      if (Arg == 0 || Arg == 1) {
        Size = IROp->Size;
      }
      break;
    case OP_VEXTRACTTOGPR:
      if (IROp->C<IROp_VExtractToGPR>()->Index == 0) {
        Size = IROp->ElementSize;
      }
      break;
    case OP_VDUPELEMENT:
      if (IROp->C<IROp_VDupElement>()->Index == 0) {
        Size = IROp->ElementSize;
      }
      break;
    case OP_VINSELEMENT:
      if (Arg == 1 && IROp->C<IROp_VInsElement>()->SrcIdx == 0) {
        Size = IROp->ElementSize;
      }
      break;
    case OP_VZIP:
    case OP_VUMULL:
    case OP_VSMULL:
      if (IROp->Size == OpSize::i128Bit) {
        Size = OpSize::i64Bit;
      }
      break;
    default:
      if (GetInsertArgKind(IROp, Arg) != ArgKind::NotAnInsert) {
        Size = IROp->ElementSize;
      }
      break;
    }
    return (Size >= OpSize::i8Bit && Size <= OpSize::i64Bit) ? IR::OpSizeAsBits(Size) : 128;
  };

  const uint32_t SSACount = CurrentIR.GetSSACount();
  LoadInfo.assign(SSACount, {});
  NodeToDef.assign(SSACount, NoDef);
  uint32_t Index = 0;

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    if (!(BlockCandidates[BlockHeader->C<IROp_CodeBlock>()->ID] & KIND_SCALAR_INSERT)) {
      continue;
    }

    Defs.clear();
    Uses.clear();
    UpperEdges.clear();
    Loads.clear();
    std::array<uint32_t, 32> RegDef;
    RegDef.fill(NoDef);
    std::array<uint32_t, 32> RegStoreIndex {};
    // Registers with an insert that nothing which can fault has followed
    uint32_t NoFault = 0;
    // The register of a copy that is the previous operation
    uint32_t CopiedReg = NoDef;

    for (auto [CodeNode, IROp] : CurrentIR.GetCode(Block)) {
      const IROps Op = IROp->Op;
      ++Index;
      if (!IsNonFaultingForDeadStore(Op)) {
        NoFault = 0;
      }

      if (Op == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsFPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
          LoadInfo[CurrentIR.GetID(CodeNode).Value] = {.Index = Index, .Def = RegDef[LoadOp->Reg]};
          Loads.push_back(CodeNode);
        }
        continue;
      }

      const bool IsInsert = IROp->Size == FullSize && GetInsertArgKind(IROp, 0) != ArgKind::NotAnInsert &&
                            (IROp->ElementSize == OpSize::i32Bit || IROp->ElementSize == OpSize::i64Bit);
      const uint32_t CurDefIdx = static_cast<uint32_t>(Defs.size());
      const uint32_t NumArgs = IR::GetRAArgs(Op);
      for (uint32_t Arg = 0; Arg < NumArgs; ++Arg) {
        if (IROp->Args[Arg].IsInvalid()) {
          continue;
        }
        const uint32_t ArgID = IROp->Args[Arg].ID().Value;

        // Direct SSA use of a ScalarInsert node.
        if (ArgID < NodeToDef.size() && NodeToDef[ArgID] != NoDef) {
          const uint32_t FromDef = NodeToDef[ArgID];
          auto& Def = Defs[FromDef];
          // The single full-width StoreRegister is linked to Def.Store below.
          if (Op == OP_STOREREGISTER && Arg == 0 && IROp->Size == FullSize && Def.Store == nullptr) {
            const auto Phys = PhysicalRegister(CodeNode);
            if (IsFPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
              continue;
            }
          }
          const auto Kind = IsInsert ? GetInsertArgKind(IROp, Arg) : ArgKind::Low;
          if (Kind == ArgKind::Upper || Kind == ArgKind::LowAndUpper) {
            UpperEdges.push_back({
              .From = FromDef,
              .To = CurDefIdx,
              .RequiresFullFrom = IR::OpSizeAsBits(IROp->ElementSize) < Def.Bits,
              .IsDirect = true,
              .IsLowAndUpper = Kind == ArgKind::LowAndUpper,
            });
            if (Kind == ArgKind::Upper) {
              continue;
            }
          }
          if (GetLowBits(IROp, Arg) > Def.Bits) {
            Def.NeedsInsert = true;
            Def.HasDirectNonLowUse = true;
          }
          continue;
        }

        const auto& Load = LoadInfo[ArgID];
        if (Load.Index == 0 || Load.Def == NoDef) {
          continue;
        }

        auto& Def = Defs[Load.Def];
        const auto Kind = IsInsert ? GetInsertArgKind(IROp, Arg) : ArgKind::Low;
        if (Kind == ArgKind::Upper || Kind == ArgKind::LowAndUpper) {
          UpperEdges.push_back({
            .From = Load.Def,
            .To = CurDefIdx,
            .RequiresFullFrom = IR::OpSizeAsBits(IROp->ElementSize) < Def.Bits,
            .IsDirect = false,
            .IsLowAndUpper = Kind == ArgKind::LowAndUpper,
          });
          if (Kind == ArgKind::Upper) {
            continue;
          }
        }
        const bool IsFMAAddendMatch = AFP && IsInsert && IsScalarFMAInsert(Op) && Arg == 3 && IROp->Args[0] == IROp->Args[3];
        if (IsFMAAddendMatch) {
          UpperEdges.push_back({
            .From = Load.Def,
            .To = CurDefIdx,
            .RequiresFullFrom = true,
            .IsDirect = false,
            .IsLowAndUpper = false,
          });
        }
        if (GetLowBits(IROp, Arg) > Def.Bits || Index - Def.Index > MaxDistance) {
          Def.NeedsInsert = true;
          continue;
        }
        Uses.push_back({
          .User = CodeNode,
          .Def = Load.Def,
          .UserDef = (Kind == ArgKind::LowAndUpper || IsFMAAddendMatch) ? CurDefIdx : NoDef,
          .Arg = static_cast<uint8_t>(Arg),
          .IsFMAAddendMatch = IsFMAAddendMatch,
        });
      }

      if (IsInsert) {
        const Ref Upper = CurrentIR.GetNode(IROp->Args[0]);
        const auto* UpperOp = CurrentIR.GetOp<IROp_Header>(Upper);
        const uint32_t ID = CurrentIR.GetID(CodeNode).Value;
        NodeToDef[ID] = static_cast<uint32_t>(Defs.size());
        Defs.push_back({
          .Insert = CodeNode,
          .Upper = Upper,
          .Store = nullptr,
          .Index = Index,
          .Bits = static_cast<uint8_t>(IR::OpSizeAsBits(IROp->ElementSize)),
          .KeepsOwnUpper = false,
          .AfterCopy = UpperOp->Op == OP_LOADREGISTER && UpperOp->C<IROp_LoadRegister>()->Reg == CopiedReg,
          .NeedsInsert = false,
          .HasLiveUpperRead = false,
          .HasDirectNonLowUse = false,
          .Overwritten = true, // Pure-SSA def until bound to a StoreRegister
          .IsMultiInstOnAFP = IsMultiInstOnAFP(IROp),
          .TrulyDead = false,
          .DeadForLiveSplit = false,
          .Split = false,
          .SplitFromUpstream = false,
        });
      }
      CopiedReg = NoDef;

      if (Op == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (!IsFPRClass(Phys.AsRegClass()) || Phys.Reg >= 32) {
          continue;
        }
        const uint32_t R = Phys.Reg;
        if (IROp->Size == FullSize && RegDef[R] != NoDef && (NoFault & (1U << R))) {
          Defs[RegDef[R]].Overwritten = true;
        }
        RegDef[R] = NoDef;
        NoFault &= ~(1U << R);

        const Ref Value = CurrentIR.GetNode(IROp->Args[0]);
        const uint32_t ValueID = IROp->Args[0].ID().Value;
        const auto* ValueOp = CurrentIR.GetOp<IROp_Header>(Value);
        if (ValueID < NodeToDef.size() && NodeToDef[ValueID] != NoDef && IROp->Size == FullSize && Defs[NodeToDef[ValueID]].Store == nullptr) {
          const uint32_t DIdx = NodeToDef[ValueID];
          auto& Def = Defs[DIdx];
          const auto* UpperOp = CurrentIR.GetOp<IROp_Header>(Def.Upper);
          Def.Store = CodeNode;
          Def.Overwritten = false;
          Def.KeepsOwnUpper = UpperOp->Op == OP_LOADREGISTER && UpperOp->C<IROp_LoadRegister>()->Reg == R &&
                              LoadInfo[CurrentIR.GetID(Def.Upper).Value].Index > RegStoreIndex[R];
          RegDef[R] = DIdx;
          NoFault |= 1U << R;
        } else if (ValueOp->Op == OP_LOADREGISTER) {
          CopiedReg = R;
        }
        RegStoreIndex[R] = Index;
      } else if (!PreservesFPRRegs(Op)) {
        RegDef.fill(NoDef);
        RegStoreIndex.fill(Index);
      }
    }

    if (Defs.empty()) {
      continue;
    }

    // Backward pass: compute exact TrulyDead and DeadForLiveSplit, propagating live upper-bit requirements.
    // UpperEdges were appended in non-decreasing order of Edge.To.
    size_t EdgeIdx = UpperEdges.size();
    bool AnyCandidate = false;
    for (size_t i = Defs.size(); i-- > 0;) {
      auto& Def = Defs[i];
      Def.TrulyDead = Def.Overwritten && !Def.NeedsInsert && !Def.HasLiveUpperRead;
      Def.DeadForLiveSplit =
        !SVE256 && !Def.TrulyDead && Def.Store && Def.KeepsOwnUpper && Def.Overwritten && !Def.NeedsInsert && !Def.HasDirectNonLowUse;
      AnyCandidate |= Def.TrulyDead || Def.DeadForLiveSplit;

      while (EdgeIdx > 0 && UpperEdges[EdgeIdx - 1].To == i) {
        const auto& Edge = UpperEdges[--EdgeIdx];
        if (Def.TrulyDead) {
          continue;
        }
        auto& From = Defs[Edge.From];
        From.HasLiveUpperRead = true;
        if (Edge.RequiresFullFrom) {
          From.NeedsInsert = true;
        }
        if (Edge.IsDirect) {
          From.HasDirectNonLowUse = true;
          From.NeedsInsert = true;
        }
        if (Edge.IsLowAndUpper) {
          // A live LowAndUpper consumer must be able to receive a split without regressing.
          if (SVE256 || !Def.Store || Def.HasDirectNonLowUse || (AFP && !Def.KeepsOwnUpper && !Def.IsMultiInstOnAFP)) {
            From.NeedsInsert = true;
          }
        }
      }
    }

    // Costs no additional instruction: the insert goes into the register that has the upper bits already.
    auto CanSplit = [&](const ScalarInsertDef& Def) {
      return !SVE256 && Def.Store && Def.KeepsOwnUpper && !Def.AfterCopy && !Def.HasDirectNonLowUse;
    };

    if (!AnyCandidate && Uses.empty()) {
      continue;
    }

    auto ShouldEliminateStore = [&](const ScalarInsertDef& Def) {
      return Def.TrulyDead || (Def.DeadForLiveSplit && (!AFP || Def.IsMultiInstOnAFP || Def.SplitFromUpstream));
    };

    for (const auto& Use : Uses) {
      auto& Def = Defs[Use.Def];
      auto* UserDef = Use.UserDef != NoDef ? &Defs[Use.UserDef] : nullptr;
      if (Use.IsFMAAddendMatch) {
        // Under FEAT_AFP, never break Upper == Addend on a live FMA.
        if (!UserDef->TrulyDead) {
          continue;
        }
        if (!ShouldEliminateStore(Def) && !(CanSplit(Def) && (!AFP || Def.IsMultiInstOnAFP || Def.SplitFromUpstream))) {
          continue;
        }
        Def.Split = true;
        IREmit->ReplaceNodeArgument(Use.User, Use.Arg, Def.Insert);
        continue;
      }

      if (ShouldEliminateStore(Def)) {
        Def.Split = true;
        if (UserDef && !UserDef->TrulyDead) {
          UserDef->Split = true;
          UserDef->SplitFromUpstream = true;
        }
        IREmit->ReplaceNodeArgument(Use.User, Use.Arg, Def.Insert);
        continue;
      }

      if (!CanSplit(Def) || (AFP && !Def.IsMultiInstOnAFP && !Def.SplitFromUpstream)) {
        continue;
      }
      if (UserDef && !UserDef->TrulyDead) {
        if (!CanSplit(*UserDef) || (AFP && !UserDef->IsMultiInstOnAFP)) {
          continue;
        }
      }
      Def.Split = true;
      if (UserDef && !UserDef->TrulyDead) {
        UserDef->Split = true;
        UserDef->SplitFromUpstream = true;
      }
      IREmit->ReplaceNodeArgument(Use.User, Use.Arg, Def.Insert);
    }

    // Last first, so that inserts only used by a removed one are unused by then.
    for (size_t i = Defs.size(); i-- > 0;) {
      const auto& Def = Defs[i];
      const bool EliminateStore = ShouldEliminateStore(Def);
      if (!EliminateStore && !Def.Split) {
        continue;
      }

      auto* InsertOp = CurrentIR.GetOp<IROp_Header>(Def.Insert);
      const auto ElementSize = InsertOp->ElementSize;

      if (EliminateStore && Def.Store) {
        IREmit->Remove(Def.Store);
      }

      if (EliminateStore && Def.Insert->GetUses() == 0) {
        Ref OldUpper = CurrentIR.GetNode(InsertOp->Args[0]);
        IREmit->Remove(Def.Insert);
        if (OldUpper && OldUpper->GetUses() == 0 && IsZeroVectorOp(CurrentIR.GetOp<IROp_Header>(OldUpper))) {
          IREmit->Remove(OldUpper);
        }
        continue;
      }

      Ref ScalarNode = Def.Insert;
      if (InsertOp->Op == OP_VSTOFGPRINSERT) {
        const auto* CvtOp = InsertOp->C<IROp_VSToFGPRInsert>();
        Ref OldUpper = CurrentIR.GetNode(CvtOp->Vector);
        Ref SrcNode = CurrentIR.GetNode(CvtOp->Src);
        IREmit->SetWriteCursorBefore(Def.Insert);
        ScalarNode = IREmit->_Float_FromGPR_S(ElementSize, CvtOp->SrcElementSize, SrcNode);
        IREmit->ReplaceUsesWithAfter(Def.Insert, ScalarNode, CurrentIR.at(Def.Insert));
        IREmit->Remove(Def.Insert);
        if (EliminateStore && OldUpper && OldUpper->GetUses() == 0 && IsZeroVectorOp(CurrentIR.GetOp<IROp_Header>(OldUpper))) {
          IREmit->Remove(OldUpper);
        }
      } else {
        // With the size of the element, the JIT only emits the scalar operation. That doesn't need the upper bits.
        InsertOp->Size = ElementSize;
        ClearZeroUpperBits(InsertOp);
        if (GetInsertArgKind(InsertOp, 0) == ArgKind::Upper && InsertOp->Args[0] != InsertOp->Args[1]) {
          Ref OldUpper = CurrentIR.GetNode(InsertOp->Args[0]);
          IREmit->ReplaceNodeArgument(Def.Insert, 0, CurrentIR.GetNode(InsertOp->Args[1]));
          if (EliminateStore && OldUpper && OldUpper->GetUses() == 0 && IsZeroVectorOp(CurrentIR.GetOp<IROp_Header>(OldUpper))) {
            IREmit->Remove(OldUpper);
          }
        }
      }

      if (!EliminateStore) {
        IREmit->SetWriteCursor(ScalarNode);
        Ref Merged = IREmit->_VInsElement(OpSize::i128Bit, ElementSize, 0, 0, Def.Upper, ScalarNode);
        IREmit->ReplaceNodeArgument(Def.Store, 0, Merged);
      }
    }

    bool RemovedAnyLoad = false;
    for (Ref Load : Loads) {
      if (Load->GetUses() == 0) {
        IREmit->Remove(Load);
        RemovedAnyLoad = true;
      }
    }

    // If dropping dead Upper operands removed LoadRegisters, clean up any earlier full-width FPR
    // StoreRegister (such as anti-dependency `vxorps xmm0, xmm0, xmm0` before `vcvtsi2ss`) that
    // now has zero reads before a non-faulting full overwrite.
    if (RemovedAnyLoad) {
      std::array<Ref, 32> PendingStore {};
      auto Code = CurrentIR.GetCode(Block);
      for (auto It = Code.begin(); It != Code.end();) {
        auto [CodeNode, IROp] = It();
        ++It;
        const IROps Op = IROp->Op;
        if (!IsNonFaultingForDeadStore(Op)) {
          PendingStore.fill(nullptr);
        }
        if (Op == OP_LOADREGISTER) {
          const auto* LoadOp = IROp->C<IROp_LoadRegister>();
          if (IsFPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
            PendingStore[LoadOp->Reg] = nullptr;
          }
          continue;
        }
        if (Op == OP_STOREREGISTER) {
          const auto Phys = PhysicalRegister(CodeNode);
          if (IsFPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
            const uint32_t R = Phys.Reg;
            if (PendingStore[R] != nullptr && IROp->Size == FullSize) {
              Ref OldStore = PendingStore[R];
              Ref OldVal = CurrentIR.GetNode(CurrentIR.GetOp<IROp_Header>(OldStore)->Args[0]);
              IREmit->Remove(OldStore);
              if (OldVal && OldVal->GetUses() == 0) {
                const auto* OldValOp = CurrentIR.GetOp<IROp_Header>(OldVal);
                if (IsZeroVectorOp(OldValOp) || OldValOp->Op == OP_LOADREGISTER ||
                    (!IR::HasSideEffects(OldValOp->Op) && !IR::KeepUnused_[OldValOp->Op])) {
                  IREmit->Remove(OldVal);
                }
              }
            }
            PendingStore[R] = IROp->Size == FullSize ? CodeNode : nullptr;
          }
          continue;
        }
        if (!PreservesFPRRegs(Op)) {
          PendingStore.fill(nullptr);
        }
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
    std::array<uint32_t, 32> CurRegVersion;
    uint32_t BaseRegVersion = 0;
    uint32_t ValidVersionMask = 0;
    uint32_t NextRegVersion = 1;

    auto BumpAllRegVersions = [&]() {
      BaseRegVersion = NextRegVersion++;
      ValidVersionMask = 0;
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
          ShiftLoadScratch.RegVersion[ID] = (ValidVersionMask & (1U << LoadOp->Reg)) ? CurRegVersion[LoadOp->Reg] : BaseRegVersion;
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
          ValidVersionMask |= 1U << W;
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

static bool AlreadyZeroExtends32Bit(const IROp_Header* SrcOp) {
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
  case OP_MULADD:
  case OP_MULSUB:
  case OP_NEG:
  case OP_NOT:
  case OP_AND:
  case OP_ANDWITHFLAGS:
  case OP_OR:
  case OP_XOR:
  case OP_ANDN:
  case OP_ANDNWITHFLAGS:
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
}

void DeadFlagCalculationEliminination::FoldSignExtendAndNarrowBfe(IREmitter* IREmit, IRListView& CurrentIR) {
  auto IsInlineConst = [&](OrderedNodeWrapper Arg) -> bool {
    return !Arg.IsInvalid() && CurrentIR.GetOp<IROp_Header>(Arg)->Op == OP_INLINECONSTANT;
  };

  auto CanNarrowTo32Bit = [&](const IROp_Header* SrcOp) -> bool {
    switch (SrcOp->Op) {
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_UMUL:
    case OP_MULADD:
    case OP_MULSUB:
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
    case OP_LSHL: {
      const auto* AmtH = CurrentIR.GetOp<IROp_Header>(SrcOp->Args[1]);
      return AmtH->Op == OP_INLINECONSTANT && AmtH->C<IROp_InlineConstant>()->Constant < 32;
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

void DeadFlagCalculationEliminination::FoldIntMulAdd(IREmitter* IREmit, IRListView& CurrentIR) {
  const uint32_t OrigSSACount = CurrentIR.GetSSACount();
  auto EnsureScratchSize = [&](uint32_t MinSize) {
    if (MinSize <= IntMulScratch.Stamp.size()) {
      return;
    }
    const size_t NewSize = std::max<size_t>(IntMulScratch.Stamp.size() * 2, static_cast<size_t>(MinSize) + 16);
    IntMulScratch.Stamp.resize(NewSize, 0);
    IntMulScratch.StoreKilled.resize(NewSize, 0);
    IntMulScratch.StoreReads.resize(NewSize, 0);
    IntMulScratch.DeadZeroReadStore.resize(NewSize, nullptr);
    IntMulScratch.DeadZeroReadStoreGen.resize(NewSize, 0);
    IntMulScratch.LoadVal.resize(NewSize, nullptr);
    IntMulScratch.LoadStore.resize(NewSize, nullptr);
    IntMulScratch.LoadWriteCount.resize(NewSize, 0);
  };
  EnsureScratchSize(OrigSSACount);
  if (IntMulScratch.RemovedStamp.size() < OrigSSACount) {
    IntMulScratch.RemovedStamp.resize(OrigSSACount, 0);
  }

  auto IsGPRClass = [](RegClass Class) -> bool {
    return Class == RegClass::GPRFixed || Class == RegClass::GPR;
  };

  auto IsGPRNode = [&](OrderedNodeWrapper Wrap) -> bool {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return false;
    }
    const auto ArgOp = CurrentIR.GetOp<IROp_Header>(Wrap)->Op;
    return ArgOp != OP_INLINECONSTANT && ArgOp != OP_INLINEENTRYPOINTOFFSET;
  };

  auto IsInlineZero = [&](OrderedNodeWrapper Wrap) -> bool {
    if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
      return false;
    }
    const auto* H = CurrentIR.GetOp<IROp_Header>(Wrap);
    return H->Op == OP_INLINECONSTANT && H->C<IROp_InlineConstant>()->Constant == 0;
  };

  auto IsSafeInterveningGPR = [](IROp_Header* IROp) -> bool {
    const IROps Op = IROp->Op;
    if (Op == OP_GUESTOPCODE) {
      // GuestOpcode is zero-instruction metadata (e.g. emitted before LEA because of its
      // SIB operand). Any actual faulting or exiting op still acts as a barrier below.
      return !IROp->C<IROp_GuestOpcode>()->LeaveAtOnce;
    }
    if (Op == OP_VBROADCASTFROMMEM || Op == OP_LOADMEMX87SVEOPTPREDICATE || IR::CanFault_[Op]) {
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
    case OP_ANDNWITHFLAGS:
    case OP_ADCWITHFLAGS:
    case OP_SBBWITHFLAGS:
    case OP_ADCNZCV:
    case OP_SBBNZCV:
    case OP_CARRYINVERT:
    case OP_AXFLAG:
    case OP_RMIFNZCV:
    case OP_VSTRINGEQUALANY:
    case OP_VSTRINGRANGES:
    case OP_STORECONTEXT: {
      constexpr uint32_t GregsStart = offsetof(Core::CPUState, gregs);
      constexpr uint32_t GregsEnd = GregsStart + sizeof(Core::CPUState::gregs);
      const auto* CtxOp = IROp->C<IROp_StoreContext>();
      const uint32_t Bytes = IR::OpSizeAsBits(IROp->Size) / 8U;
      return CtxOp->Offset >= GregsEnd || CtxOp->Offset + Bytes <= GregsStart;
    }
    case OP_STORECONTEXTPAIR: {
      constexpr uint32_t GregsStart = offsetof(Core::CPUState, gregs);
      constexpr uint32_t GregsEnd = GregsStart + sizeof(Core::CPUState::gregs);
      const auto* CtxOp = IROp->C<IROp_StoreContextPair>();
      const uint32_t Bytes = 2U * (IR::OpSizeAsBits(IROp->Size) / 8U);
      return CtxOp->Offset >= GregsEnd || CtxOp->Offset + Bytes <= GregsStart;
    }
    default: return false;
    }
  };

  for (auto [Block, BlockHeader] : CurrentIR.GetBlocks()) {
    auto BlockIROp = BlockHeader->C<IROp_CodeBlock>();
    if (!(BlockCandidates[BlockIROp->ID] & FOLD_INT_MUL)) {
      continue;
    }

    auto CodeBegin = CurrentIR.at(BlockIROp->Begin);
    auto CodeLast = CurrentIR.at(BlockIROp->Last);
    --CodeLast;

    if (++IntMulScratch.Gen == 0) {
      std::fill(IntMulScratch.Stamp.begin(), IntMulScratch.Stamp.end(), 0);
      std::fill(IntMulScratch.RemovedStamp.begin(), IntMulScratch.RemovedStamp.end(), 0);
      std::fill(IntMulScratch.DeadZeroReadStoreGen.begin(), IntMulScratch.DeadZeroReadStoreGen.end(), 0);
      IntMulScratch.Gen = 1;
    }
    const uint32_t Gen = IntMulScratch.Gen;

    // Step 1: Backward scan to confirm an integer multiply exists in this block
    // and mark GPR StoreRegister nodes that are overwritten before any fault or
    // block exit along with their exact intra-block LoadRegister read count.
    bool HasCandidate = false;
    uint32_t KilledMask = 0;
    std::array<OpSize, 32> KilledSize {};
    std::array<uint32_t, 32> ReadsAfter {};

    auto Scan = CodeLast;
    while (true) {
      auto [CodeNode, IROp] = Scan();
      const IROps OpCode = IROp->Op;
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;

      if ((OpCode == OP_MUL || OpCode == OP_UMUL || OpCode == OP_SMULL || OpCode == OP_UMULL) &&
          (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
        HasCandidate = true;
      }

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsGPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          const bool Killed = (KilledMask & (1U << Phys.Reg)) != 0 && IROp->Size <= KilledSize[Phys.Reg];
          const uint32_t Reads = ReadsAfter[Phys.Reg];
          if (ID < OrigSSACount) {
            IntMulScratch.StoreKilled[ID] = Killed ? 1 : 0;
            IntMulScratch.StoreReads[ID] = Reads;
          }
          if (Killed && Reads == 0 && !IROp->Args[0].IsInvalid() && !IROp->Args[0].IsImmediate()) {
            const uint32_t ValID = IROp->Args[0].ID().Value;
            if (ValID < OrigSSACount) {
              if (IntMulScratch.DeadZeroReadStoreGen[ValID] != Gen) {
                IntMulScratch.DeadZeroReadStoreGen[ValID] = Gen;
                IntMulScratch.DeadZeroReadStore[ValID] = CodeNode;
              } else {
                IntMulScratch.DeadZeroReadStore[ValID] = nullptr;
              }
            }
          }
          KilledMask |= (1U << Phys.Reg);
          KilledSize[Phys.Reg] = IROp->Size;
          ReadsAfter[Phys.Reg] = 0;
        }
      } else if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsGPRClass(LoadOp->Class) && LoadOp->Reg < 32) {
          ++ReadsAfter[LoadOp->Reg];
        }
      } else if (!IsSafeInterveningGPR(IROp)) {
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

    // Step 2: Forward scan upgrading widening 32->64 multiplies to SMull/UMull
    // and folding single-use / killed-store multiplies into MulAdd/MulSub/SMulAddL/SMulSubL/UMulAddL/UMulSubL.
    struct GPRSlot {
      Ref Val = nullptr;
      Ref Store = nullptr;
      OpSize Size = OpSize::iInvalid;
    };
    std::array<GPRSlot, 32> Slots {};
    std::array<uint32_t, 32> RegWriteCount {};
    std::array<Ref, 32> LastRegStore {};
    const auto End = CurrentIR.at(BlockIROp->Last);
    auto Next = CodeBegin;

    auto BumpAllRegWrites = [&]() {
      for (uint32_t r = 0; r < 32; ++r) {
        RegWriteCount[r] += 2;
        LastRegStore[r] = nullptr;
      }
    };

    auto IsRemoved = [&](Ref Node) -> bool {
      if (!Node) {
        return false;
      }
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      return NodeID < IntMulScratch.RemovedStamp.size() && IntMulScratch.RemovedStamp[NodeID] == Gen;
    };

    auto MarkLocal = [&](Ref Node) {
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      EnsureScratchSize(NodeID + 1);
      IntMulScratch.Stamp[NodeID] = Gen;
      IntMulScratch.LoadVal[NodeID] = nullptr;
      IntMulScratch.LoadStore[NodeID] = nullptr;
    };

    auto RemoveOnce = [&](Ref Node) -> bool {
      if (!Node) {
        return false;
      }
      const uint32_t NodeID = CurrentIR.GetID(Node).Value;
      if (NodeID >= IntMulScratch.RemovedStamp.size()) {
        IntMulScratch.RemovedStamp.resize(std::max<size_t>(IntMulScratch.RemovedStamp.size() * 2, static_cast<size_t>(NodeID) + 16), 0);
      }
      if (IntMulScratch.RemovedStamp[NodeID] == Gen) {
        return false;
      }
      if (Next != End) {
        auto [NextNode, _] = Next();
        if (NextNode == Node) {
          ++Next;
        }
      }
      IntMulScratch.RemovedStamp[NodeID] = Gen;
      IREmit->Remove(Node);
      return true;
    };

    auto TryRemoveDead = [&](Ref Node) {
      if (Node && Node->GetUses() == 0) {
        RemoveOnce(Node);
      }
    };

    auto RemoveStore = [&](Ref StoreNode) {
      if (!StoreNode) {
        return;
      }
      for (auto& Slot : Slots) {
        if (Slot.Store == StoreNode) {
          Slot = {};
        }
      }
      for (uint32_t r = 0; r < 32; ++r) {
        if (LastRegStore[r] == StoreNode) {
          // StoreNode had no surviving reads after it and was the last write to r,
          // so removing it restores r's effective write count to before StoreNode.
          --RegWriteCount[r];
          LastRegStore[r] = nullptr;
        }
      }
      RemoveOnce(StoreNode);
    };

    auto IsClobberedSRAInput = [&](Ref Node, Ref AllowedStore) -> bool {
      const auto* H = CurrentIR.GetOp<IROp_Header>(Node);
      if (H->Op != OP_LOADREGISTER) {
        return false;
      }
      const auto* LoadOp = H->C<IROp_LoadRegister>();
      if (!IsGPRClass(LoadOp->Class) || LoadOp->Reg >= 32) {
        return false;
      }
      const uint32_t NID = CurrentIR.GetID(Node).Value;
      if (NID >= IntMulScratch.Stamp.size() || IntMulScratch.Stamp[NID] != Gen) {
        return true;
      }
      const uint32_t CurWC = RegWriteCount[LoadOp->Reg];
      const uint32_t LoadWC = IntMulScratch.LoadWriteCount[NID];
      if (CurWC == LoadWC) {
        return false;
      }
      if (CurWC == LoadWC + 1 && AllowedStore != nullptr && LastRegStore[LoadOp->Reg] == AllowedStore) {
        return false;
      }
      return true;
    };

    auto IsInherentExt32 = [](const IROp_Header* H, bool Signed) -> bool {
      if (Signed) {
        if (H->Op == OP_LOADMEMSIGNED && H->Size == OpSize::i64Bit && H->C<IROp_LoadMemSigned>()->LoadSize <= OpSize::i32Bit) {
          return true;
        }
        if (H->Op == OP_SBFE && H->Size == OpSize::i64Bit && H->C<IROp_Sbfe>()->Width <= 32) {
          return true;
        }
        if (H->Op == OP_CONSTANT) {
          const uint64_t Val = H->C<IROp_Constant>()->Constant;
          return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Val))) == Val;
        }
        return false;
      }
      if (AlreadyZeroExtends32Bit(H)) {
        return true;
      }
      if (H->Op == OP_BFE && H->Size == OpSize::i64Bit && H->C<IROp_Bfe>()->Width <= 32) {
        return true;
      }
      if (H->Op == OP_CONSTANT) {
        return (H->C<IROp_Constant>()->Constant >> 32) == 0;
      }
      return false;
    };

    struct Ext32Info {
      bool Valid = false;
      bool HasExplicitExt = false;
      bool CanUnwrap = false;
      Ref Arg = nullptr;
      Ref ExtNode = nullptr;
      Ref LoadNode = nullptr;
      Ref StoreNode = nullptr;
    };

    auto InspectExt32 = [&](OrderedNodeWrapper Wrap, bool Signed, uint32_t SameArgUses) -> Ext32Info {
      Ext32Info Info {};
      if (!IsGPRNode(Wrap)) {
        return Info;
      }
      Ref Node = CurrentIR.GetNode(Wrap);
      const auto* H = CurrentIR.GetOp<IROp_Header>(Wrap);
      const uint32_t ID = Wrap.ID().Value;

      auto MatchExplicitExt = [&](const IROp_Header* ExtH, OrderedNodeWrapper& OutInner) -> bool {
        if (Signed && ExtH->Op == OP_SBFE && ExtH->Size == OpSize::i64Bit) {
          const auto* Sbfe = ExtH->C<IROp_Sbfe>();
          if (Sbfe->lsb == 0 && Sbfe->Width == 32 && IsGPRNode(Sbfe->Src)) {
            OutInner = Sbfe->Src;
            return true;
          }
        } else if (!Signed && ExtH->Op == OP_BFE && ExtH->Size == OpSize::i64Bit) {
          const auto* Bfe = ExtH->C<IROp_Bfe>();
          if (Bfe->lsb == 0 && Bfe->Width == 32 && IsGPRNode(Bfe->Src)) {
            OutInner = Bfe->Src;
            return true;
          }
        }
        return false;
      };

      OrderedNodeWrapper InnerWrap {};
      if (MatchExplicitExt(H, InnerWrap)) {
        Info.Valid = true;
        Info.HasExplicitExt = true;
        Info.Arg = Node;
        Ref SrcNode = CurrentIR.GetNode(InnerWrap);
        if (Node->GetUses() == SameArgUses && !IsClobberedSRAInput(SrcNode, nullptr)) {
          Info.CanUnwrap = true;
          Info.Arg = SrcNode;
          Info.ExtNode = Node;
        } else if (Node->GetUses() == SameArgUses + 1 && ID < IntMulScratch.DeadZeroReadStoreGen.size() &&
                   IntMulScratch.DeadZeroReadStoreGen[ID] == Gen && IntMulScratch.DeadZeroReadStore[ID] != nullptr &&
                   !IsRemoved(IntMulScratch.DeadZeroReadStore[ID]) && !IsClobberedSRAInput(SrcNode, IntMulScratch.DeadZeroReadStore[ID])) {
          Info.CanUnwrap = true;
          Info.Arg = SrcNode;
          Info.ExtNode = Node;
          Info.StoreNode = IntMulScratch.DeadZeroReadStore[ID];
        }
        return Info;
      }

      if (H->Op == OP_LOADREGISTER && H->Size == OpSize::i64Bit && ID < IntMulScratch.Stamp.size() && IntMulScratch.Stamp[ID] == Gen &&
          IntMulScratch.LoadVal[ID] != nullptr) {
        Ref ValNode = IntMulScratch.LoadVal[ID];
        Ref StoreNode = IntMulScratch.LoadStore[ID];
        if (!IsRemoved(ValNode)) {
          const auto* ValH = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (MatchExplicitExt(ValH, InnerWrap)) {
            Info.Valid = true;
            Info.HasExplicitExt = true;
            Info.Arg = Node;
            Ref SrcNode = CurrentIR.GetNode(InnerWrap);
            if (StoreNode != nullptr && !IsRemoved(StoreNode)) {
              const uint32_t SID = CurrentIR.GetID(StoreNode).Value;
              if (SID < OrigSSACount && IntMulScratch.StoreKilled[SID] == 1 && IntMulScratch.StoreReads[SID] == 1 &&
                  Node->GetUses() == SameArgUses && ValNode->GetUses() == 1 && !IsClobberedSRAInput(SrcNode, StoreNode)) {
                Info.CanUnwrap = true;
                Info.Arg = SrcNode;
                Info.ExtNode = ValNode;
                Info.LoadNode = Node;
                Info.StoreNode = StoreNode;
              }
            }
            return Info;
          }
          if (IsInherentExt32(ValH, Signed)) {
            Info.Valid = true;
            Info.Arg = Node;
            return Info;
          }
        }
      }

      if (IsInherentExt32(H, Signed)) {
        Info.Valid = true;
        Info.Arg = Node;
      }
      return Info;
    };

    struct MatchedMul {
      Ref OpNode = nullptr;
      IROp_Header* Op = nullptr;
      Ref LoadNode = nullptr;
      Ref StoreNode = nullptr;
    };

    auto MatchMulOperand = [&](OrderedNodeWrapper Wrap, OpSize ConsumerSize, MatchedMul& Out) -> bool {
      if (Wrap.IsInvalid() || Wrap.IsImmediate()) {
        return false;
      }
      const uint32_t ID = Wrap.ID().Value;
      if (ID >= IntMulScratch.Stamp.size() || IntMulScratch.Stamp[ID] != Gen) {
        return false;
      }
      Ref Node = CurrentIR.GetNode(Wrap);
      IROp_Header* Header = CurrentIR.GetOp<IROp_Header>(Wrap);

      auto IsValidMulOp = [&](const IROp_Header* H) -> bool {
        if (H->Op != OP_MUL && H->Op != OP_UMUL && H->Op != OP_SMULL && H->Op != OP_UMULL) {
          return false;
        }
        if (ConsumerSize == OpSize::i64Bit) {
          if (H->Size != OpSize::i64Bit) {
            return false;
          }
        } else if (H->Size != OpSize::i32Bit && H->Size != OpSize::i64Bit) {
          return false;
        }
        return IsGPRNode(H->Args[0]) && IsGPRNode(H->Args[1]);
      };

      if (IsValidMulOp(Header)) {
        if (Node->GetUses() == 1) {
          if (IsClobberedSRAInput(CurrentIR.GetNode(Header->Args[0]), nullptr) || IsClobberedSRAInput(CurrentIR.GetNode(Header->Args[1]), nullptr)) {
            return false;
          }
          Out = {.OpNode = Node, .Op = Header, .LoadNode = nullptr, .StoreNode = nullptr};
          return true;
        }
        if (Node->GetUses() == 2 && ID < IntMulScratch.DeadZeroReadStoreGen.size() && IntMulScratch.DeadZeroReadStoreGen[ID] == Gen &&
            IntMulScratch.DeadZeroReadStore[ID] != nullptr && !IsRemoved(IntMulScratch.DeadZeroReadStore[ID])) {
          Ref DeadStore = IntMulScratch.DeadZeroReadStore[ID];
          if (IsClobberedSRAInput(CurrentIR.GetNode(Header->Args[0]), DeadStore) ||
              IsClobberedSRAInput(CurrentIR.GetNode(Header->Args[1]), DeadStore)) {
            return false;
          }
          Out = {.OpNode = Node, .Op = Header, .LoadNode = nullptr, .StoreNode = DeadStore};
          return true;
        }
        return false;
      }

      if (Header->Op == OP_LOADREGISTER && Header->Size >= ConsumerSize && Node->GetUses() == 1 && IntMulScratch.LoadStore[ID] != nullptr) {
        Ref StoreNode = IntMulScratch.LoadStore[ID];
        Ref ValNode = IntMulScratch.LoadVal[ID];
        if (IsRemoved(StoreNode) || IsRemoved(ValNode)) {
          return false;
        }
        const uint32_t SID = CurrentIR.GetID(StoreNode).Value;
        const uint32_t VID = CurrentIR.GetID(ValNode).Value;
        if (SID < OrigSSACount && IntMulScratch.StoreKilled[SID] == 1 && IntMulScratch.StoreReads[SID] == 1 &&
            VID < IntMulScratch.Stamp.size() && IntMulScratch.Stamp[VID] == Gen && ValNode->GetUses() == 1) {
          IROp_Header* ValOp = CurrentIR.GetOp<IROp_Header>(ValNode);
          if (IsValidMulOp(ValOp) && !IsClobberedSRAInput(CurrentIR.GetNode(ValOp->Args[0]), StoreNode) &&
              !IsClobberedSRAInput(CurrentIR.GetNode(ValOp->Args[1]), StoreNode)) {
            Out = {.OpNode = ValNode, .Op = ValOp, .LoadNode = Node, .StoreNode = StoreNode};
            return true;
          }
        }
      }
      return false;
    };

    auto It = CodeBegin;
    while (It != End) {
      Next = It;
      ++Next;

      auto [CodeNode, IROp] = It();
      if (IsRemoved(CodeNode)) {
        It = Next;
        continue;
      }

      const IROps OpCode = IROp->Op;
      const uint32_t ID = CurrentIR.GetID(CodeNode).Value;

      if (OpCode == OP_LOADREGISTER) {
        const auto* LoadOp = IROp->C<IROp_LoadRegister>();
        if (IsGPRClass(LoadOp->Class) && LoadOp->Reg < 32 && ID < OrigSSACount) {
          IntMulScratch.Stamp[ID] = Gen;
          IntMulScratch.LoadWriteCount[ID] = RegWriteCount[LoadOp->Reg];
          const auto& Slot = Slots[LoadOp->Reg];
          if (Slot.Val != nullptr && IROp->Size <= Slot.Size) {
            IntMulScratch.LoadVal[ID] = Slot.Val;
            IntMulScratch.LoadStore[ID] = Slot.Store;
          } else {
            IntMulScratch.LoadVal[ID] = nullptr;
            IntMulScratch.LoadStore[ID] = nullptr;
          }
        }
        It = Next;
        continue;
      }

      if (OpCode == OP_STOREREGISTER) {
        const auto Phys = PhysicalRegister(CodeNode);
        if (IsGPRClass(Phys.AsRegClass()) && Phys.Reg < 32) {
          ++RegWriteCount[Phys.Reg];
          LastRegStore[Phys.Reg] = CodeNode;
          Ref Stored = CurrentIR.GetNode(IROp->Args[0]);
          Slots[Phys.Reg] = {.Val = Stored, .Store = CodeNode, .Size = IROp->Size};
        }
        It = Next;
        continue;
      }

      if (!IsSafeInterveningGPR(IROp)) {
        Slots.fill({});
        BumpAllRegWrites();
        It = Next;
        continue;
      }

      if ((OpCode == OP_MUL || OpCode == OP_UMUL) && IROp->Size == OpSize::i64Bit) {
        const uint32_t SameUses = IROp->Args[0] == IROp->Args[1] ? 2U : 1U;
        auto TryUpgradeWidening = [&](bool Signed) -> bool {
          Ext32Info E0 = InspectExt32(IROp->Args[0], Signed, SameUses);
          if (!E0.Valid) {
            return false;
          }
          Ext32Info E1 = InspectExt32(IROp->Args[1], Signed, SameUses);
          if (!E1.Valid || (!E0.HasExplicitExt && !E1.HasExplicitExt)) {
            return false;
          }

          IREmit->SetWriteCursorBefore(CodeNode);
          Ref NewMul = Signed ? IREmit->_SMull(E0.Arg, E1.Arg) : IREmit->_UMull(E0.Arg, E1.Arg);
          IREmit->ReplaceUsesWithAfter(CodeNode, NewMul, CurrentIR.at(CodeNode));
          const uint32_t NewID = CurrentIR.GetID(NewMul).Value;
          MarkLocal(NewMul);
          if (ID < IntMulScratch.DeadZeroReadStoreGen.size() && IntMulScratch.DeadZeroReadStoreGen[ID] == Gen &&
              IntMulScratch.DeadZeroReadStore[ID] != nullptr) {
            IntMulScratch.DeadZeroReadStoreGen[NewID] = Gen;
            IntMulScratch.DeadZeroReadStore[NewID] = IntMulScratch.DeadZeroReadStore[ID];
          }
          RemoveOnce(CodeNode);

          auto CleanupExt = [&](const Ext32Info& E) {
            if (!E.CanUnwrap) {
              return;
            }
            if (E.LoadNode) {
              TryRemoveDead(E.LoadNode);
            }
            if (E.StoreNode) {
              RemoveStore(E.StoreNode);
            }
            TryRemoveDead(E.ExtNode);
          };
          CleanupExt(E0);
          if (E1.ExtNode != E0.ExtNode || E1.StoreNode != E0.StoreNode || E1.LoadNode != E0.LoadNode) {
            CleanupExt(E1);
          }
          return true;
        };

        if (!TryUpgradeWidening(true) && !TryUpgradeWidening(false)) {
          MarkLocal(CodeNode);
        }
        It = Next;
        continue;
      }

      if ((OpCode == OP_MUL || OpCode == OP_UMUL || OpCode == OP_SMULL || OpCode == OP_UMULL) &&
          (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
        MarkLocal(CodeNode);
        It = Next;
        continue;
      }

      const bool IsAdd = OpCode == OP_ADD;
      const bool IsSub = OpCode == OP_SUB;
      const bool IsUncondNeg = OpCode == OP_NEG && IROp->C<IROp_Neg>()->Cond == CondClass::AL;

      if ((IsAdd || IsSub || IsUncondNeg) && (IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit)) {
        const OpSize Size = IROp->Size;
        auto EmitFused = [&](const MatchedMul& M, Ref AccNode, bool IsSubtract, Ref OldZeroConst) {
          Ref Src1 = CurrentIR.GetNode(M.Op->Args[0]);
          Ref Src2 = CurrentIR.GetNode(M.Op->Args[1]);
          IREmit->SetWriteCursorBefore(CodeNode);
          if (!AccNode) {
            AccNode = IREmit->_InlineConstant(0);
          }
          Ref Result;
          if (Size == OpSize::i64Bit && M.Op->Op == OP_SMULL) {
            Result = IsSubtract ? IREmit->_SMulSubL(Src1, Src2, AccNode) : IREmit->_SMulAddL(Src1, Src2, AccNode);
          } else if (Size == OpSize::i64Bit && M.Op->Op == OP_UMULL) {
            Result = IsSubtract ? IREmit->_UMulSubL(Src1, Src2, AccNode) : IREmit->_UMulAddL(Src1, Src2, AccNode);
          } else {
            Result = IsSubtract ? IREmit->_MulSub(Size, Src1, Src2, AccNode) : IREmit->_MulAdd(Size, Src1, Src2, AccNode);
          }
          IREmit->ReplaceUsesWithAfter(CodeNode, Result, CurrentIR.at(CodeNode));
          RemoveOnce(CodeNode);
          if (M.LoadNode) {
            TryRemoveDead(M.LoadNode);
          }
          if (M.StoreNode) {
            RemoveStore(M.StoreNode);
          }
          TryRemoveDead(M.OpNode);
          if (OldZeroConst) {
            TryRemoveDead(OldZeroConst);
          }
        };

        if (IsUncondNeg) {
          MatchedMul M {};
          if (MatchMulOperand(IROp->Args[0], Size, M)) {
            EmitFused(M, nullptr, true, nullptr);
          }
        } else if (IsSub) {
          // Sub(Minuend, Product) = Minuend - Product is non-commutative: only Args[1] can be the product.
          const OrderedNodeWrapper MinuendWrap = IROp->Args[0];
          const bool ValidMinuend = IsGPRNode(MinuendWrap) || IsInlineZero(MinuendWrap);
          MatchedMul M {};
          if (ValidMinuend && MatchMulOperand(IROp->Args[1], Size, M)) {
            Ref MinuendNode = CurrentIR.GetNode(MinuendWrap);
            Ref OldZeroConst = nullptr;
            const auto* MinuendH = CurrentIR.GetOp<IROp_Header>(MinuendWrap);
            if (MinuendH->Op == OP_CONSTANT && MinuendH->C<IROp_Constant>()->Constant == 0) {
              OldZeroConst = MinuendNode;
              MinuendNode = nullptr;
            }
            EmitFused(M, MinuendNode, true, OldZeroConst);
          }
        } else {
          auto TryAddOperand = [&](unsigned MulArg) -> bool {
            const OrderedNodeWrapper AccWrap = IROp->Args[1 - MulArg];
            if (!IsGPRNode(AccWrap)) {
              return false;
            }
            MatchedMul M {};
            if (!MatchMulOperand(IROp->Args[MulArg], Size, M)) {
              return false;
            }
            EmitFused(M, CurrentIR.GetNode(AccWrap), false, nullptr);
            return true;
          };
          if (!TryAddOperand(1)) {
            TryAddOperand(0);
          }
        }
        It = Next;
        continue;
      }

      It = Next;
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

  Scratch.FlagCycleCandidate = false;
  BlockCandidates.assign(BlockCount, 0);

  // Dead flags are worth removing even from code that runs only once, as each op costs time in the passes after this one. The rest isn't.
  const bool Quick = IsQuick();
  bool SingleBlockNoSelfEdge = false;
  if (BlockCount == 1) {
    for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
      auto* Block = BlockHeader->C<IROp_CodeBlock>();
      auto CodeLast = CurrentIR.at(Block->Last);
      --CodeLast;
      auto [ExitNode, ExitOp] = CodeLast();
      if (Block->ID == 0 && ExitOp->Op != IR::OP_CONDJUMP && ExitOp->Op != IR::OP_JUMP && ExitOp->Op != IR::OP_SWITCHJUMP) {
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
      } else if (ExitOp->Op == IR::OP_SWITCHJUMP) {
        auto Op = ExitOp->C<IR::IROp_SwitchJump>();
        std::array<uint32_t, 65> RecordedTargets {};
        size_t RecordedCount = 0;
        auto RecordUniqueEdge = [&](OrderedNodeWrapper Target) {
          const uint32_t TargetID = CurrentIR.GetOp<IR::IROp_CodeBlock>(Target)->ID;
          for (size_t i = 0; i < RecordedCount; ++i) {
            if (RecordedTargets[i] == TargetID) {
              return;
            }
          }
          if (RecordedCount < RecordedTargets.size()) {
            RecordedTargets[RecordedCount++] = TargetID;
          }
          CFG.RecordEdge(CurrentIR, Block->ID, Target);
        };
        RecordUniqueEdge(Op->FallbackBlock);
        for (const auto Target : CurrentIR.GetSwitchJumpTargets(Op)) {
          RecordUniqueEdge(Target);
        }
      } else if (ExitOp->Op == IR::OP_EXITFUNCTION) {
        auto* ExitFn = ExitOp->C<IR::IROp_ExitFunction>();
        if (!ExitFn->CallReturnBlock.IsInvalid()) {
          CFG.Get(CurrentIR, ExitFn->CallReturnBlock)->IsCallReturnBlock = true;
        }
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
    if (Quick) {
      return;
    }

    if (Scratch.FlagCycleCandidate && CFG.BlockMap.size() > 1) {
      CurrentIR = IREmit->ViewIR();
      SolveFromNothingLive(IREmit, CurrentIR, CFG);
    }
  }

  if (Quick) {
    return;
  }

  CurrentIR = IREmit->ViewIR();

  BlockKinds AllCandidates = 0;
  for (const BlockKinds Candidates : BlockCandidates) {
    AllCandidates |= Candidates;
  }
  HasScalarInsert = AllCandidates & KIND_SCALAR_INSERT;
  CurrentIR.GetHeader()->HasAtomicFetch = (AllCandidates & KIND_ATOMIC_FETCH) != 0;

  if (!SingleBlockNoSelfEdge) {
    if (AllCandidates & FOLD_CARRY_INVERT) {
      SinkCarryInvert(IREmit, CurrentIR, CFG);
    }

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
        const uint32_t LiveHostFlags = FLAG_NZCV | (APFLG ? (FLAG_P | FLAG_A) : 0);
        const uint32_t TrueFlags = CFG.Get(CurrentIR, Op->TrueBlock)->Flags & LiveHostFlags;
        const uint32_t FalseFlags = CFG.Get(CurrentIR, Op->FalseBlock)->Flags & LiveHostFlags;
        if (!Op->FromNZCV || (TrueFlags | FalseFlags) == 0) {
          FoldBranch(IREmit, CurrentIR, Op, ExitNode);
        } else {
          SetFloatFlagsAfterBranch(IREmit, CurrentIR, Op, ExitNode, TrueFlags, FalseFlags);
        }
      }
    }
  }

  if (AllCandidates & FOLD_AXFLAG) {
    CurrentIR = IREmit->ViewIR();
    FoldAXFlagConsumers(IREmit, CurrentIR, SingleBlockNoSelfEdge ? nullptr : &CFG);
    CurrentIR = IREmit->ViewIR();
  }

  if (AllCandidates & KIND_VECTOR_EXTRACT) {
    SimplifySingleHalfVectorTests(IREmit, CurrentIR, SingleBlockNoSelfEdge ? nullptr : &CFG);
    CurrentIR = IREmit->ViewIR();
  }
  if (CSSC && (AllCandidates & FOLD_CSSC)) {
    FoldCSSC(IREmit, CurrentIR, CFG);
  }
  if (AllCandidates & KIND_VECTOR_SSHR) {
    EliminateRedundantMaskShifts(IREmit, CurrentIR, SingleBlockNoSelfEdge ? nullptr : &CFG);
  }
  if (AllCandidates & FOLD_VECTOR_BITWISE) {
    FoldVectorBitwise(IREmit, CurrentIR);
  }
  bool RunForwardScalarInserts = false;
  if (!SVE256 && (AllCandidates & KIND_SCALAR_ZERO_INSERT)) {
    // This has a table with all values, so it needs a view that includes the ones that the folds above have added.
    CurrentIR = IREmit->ViewIR();
    RunForwardScalarInserts = FoldScalarZeroInsert(IREmit, CurrentIR, SingleBlockNoSelfEdge ? nullptr : &CFG);
  }
  if (RunForwardScalarInserts || ((AFP || SVE256) && (AllCandidates & KIND_SCALAR_INSERT))) {
    ForwardScalarInserts(IREmit);
  }
  if (AllCandidates & FOLD_BITFIELD) {
    if (FoldBitwiseExtrAndBitfield(IREmit, CurrentIR)) {
      AllCandidates |= KIND_BFE;
    }
  }
  if (AllCandidates & FOLD_SHIFTED_ALU) {
    FoldShiftedALU(IREmit, CurrentIR);
  }
  if (AllCandidates & FOLD_BFE) {
    FoldSignExtendAndNarrowBfe(IREmit, CurrentIR);
  }
  if (AllCandidates & FOLD_INT_MUL) {
    CurrentIR = IREmit->ViewIR();
    FoldIntMulAdd(IREmit, CurrentIR);
  }

  // The parity optimization works on the deferred raw PF, which APFLG
  // replaces with NZCV bit 26.
  if (CurrentIR.GetHeader()->ReadsParity && !APFLG) {
    OptimizeParity(IREmit, CurrentIR, CFG);
  }

  if (!SVE256 && CurrentIR.GetHeader()->HasAVXHigh) {
    LowerZeroAVXHighStores(IREmit);
  }

  if (!SingleBlockNoSelfEdge && APFLG && (AllCandidates & FOLD_STORE_APFLG)) {
    CurrentIR = IREmit->ViewIR();
    SinkStoreAPFLG(IREmit, CurrentIR, CFG);
  }

  CurrentIR = IREmit->ViewIR();
  bool AnyPartialReg = false;
  for (auto [BlockNode, BlockHeader] : CurrentIR.GetBlocks()) {
    auto* Block = BlockHeader->CW<IROp_CodeBlock>();
    const bool HasCand = Block->ID < BlockCandidates.size() && (BlockCandidates[Block->ID] & KIND_PARTIAL_REG) != 0;
    Block->PartialRegFlags = HasCand ? 0x81U : 0x80U;
    AnyPartialReg |= HasCand;
  }
  CurrentIR.GetHeader()->HasPartialRegCandidate = AnyPartialReg;
}

fextl::unique_ptr<Pass> CreateDeadFlagCalculationEliminination(bool APFLG, bool CSSC, bool SHA3, bool AFP, bool SVE256) {
  return fextl::make_unique<DeadFlagCalculationEliminination>(APFLG, CSSC, SHA3, AFP, SVE256);
}

} // namespace FEXCore::IR
