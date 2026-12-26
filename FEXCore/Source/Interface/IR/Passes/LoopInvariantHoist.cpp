// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: General loop-invariant code motion and cross-block dynamic register pinning
$end_info$
*/

#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"

#include <CodeEmitter/Emitter.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/TypeDefines.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace FEXCore::IR {
namespace {
  // Maximum expression depth hoisted into a preheader.
  constexpr uint8_t MaxExprDepth = 16;
  // Cap per-loop pinned dynamic registers so preheaders stay compact and never starve inner/outer loops.
  constexpr uint32_t MaxPinnedGPRsPerLoop = 4;
  constexpr uint32_t MaxPinnedFPRsPerLoop = 8;

  uint64_t GetRegBit(PhysicalRegister Reg) {
    if (Reg.IsInvalid()) {
      return 0ULL;
    }
    switch (Reg.AsRegClass()) {
    case RegClass::GPR: return 1ULL << Reg.Reg;
    case RegClass::GPRFixed: return 1ULL << (31 - Reg.Reg);
    case RegClass::FPR: return 1ULL << (32 + Reg.Reg);
    case RegClass::FPRFixed: return 1ULL << (63 - Reg.Reg);
    default: return 0ULL;
    }
  }

  RegClass GetNodeRegClass(const IROp_Header* IROp) {
    const auto Class = IR::GetRegClass(IROp->Op);
    if (Class != RegClass::Complex) {
      return Class;
    }
    switch (IROp->Op) {
    case OP_LOADCONTEXT: return IROp->C<IROp_LoadContext>()->Class;
    case OP_LOADREGISTER: return IROp->C<IROp_LoadRegister>()->Class;
    case OP_LOADCONTEXTINDEXED: return IROp->C<IROp_LoadContextIndexed>()->Class;
    case OP_LOADMEM:
    case OP_LOADMEMTSO: return IROp->C<IROp_LoadMem>()->Class;
    case OP_FILLREGISTER: return IROp->C<IROp_FillRegister>()->Class;
    default: return RegClass::Invalid;
    }
  }

  bool IsValidDynamicArg(const IRListView& View, OrderedNodeWrapper Arg) {
    if (Arg.IsInvalid() || Arg.IsImmediate()) {
      return false;
    }
    const auto Op = View.GetOp<IROp_Header>(Arg)->Op;
    return Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET;
  }

  // Matches Arm64Emitter::LoadConstant (NoPad) instruction count tiers.
  uint32_t EstimateLoadConstantInsns(uint64_t Constant) {
    const bool Is64Bit = (Constant >> 32) != 0;
    const int UpperBound = Is64Bit ? 4 : 2;
    const uint64_t EffConstant = Is64Bit ? Constant : (Constant & 0xFFFF'FFFFULL);
    int NonZero = 0;
    int NonOnes = 0;
    for (int i = 0; i < UpperBound; ++i) {
      const uint16_t Part = static_cast<uint16_t>(EffConstant >> (i * 16));
      if (Part != 0) {
        ++NonZero;
      }
      if (Part != 0xFFFF) {
        ++NonOnes;
      }
    }
    if (NonZero <= 1 || NonOnes <= 1) {
      return 1;
    }
    if (ARMEmitter::Emitter::IsImmLogical(EffConstant, Is64Bit ? 64 : 32)) {
      return 1;
    }
    if (NonZero == 2 || NonOnes == 2) {
      return 2;
    }
    if (NonZero == 3 || NonOnes == 3) {
      return 3;
    }
    return 4;
  }

  // Operations that call out to host/runtime fallbacks or exit the block, clobbering
  // caller-saved dynamic registers across loop iterations.
  bool IsDisqualifyingClobberOp(IROps Op) {
    switch (Op) {
    case OP_THUNK:
    case OP_PRINT:
    case OP_PRINTMSG:
    case OP_RDRAND:
    case OP_MONOBACKPATCHERWRITE:
    case OP_XGETBV:
    case OP_PROCESSORID:
    case OP_VPCMPESTRX:
    case OP_VPCMPISTRX:
    case OP_SYSCALL:
    case OP_BREAK:
    case OP_CALLBACKRETURN:
    case OP_CPUID:
    case OP_F64ATAN:
    case OP_F64FPREM:
    case OP_F64FPREM1:
    case OP_F64SCALE:
    case OP_F64F2XM1:
    case OP_F64FYL2X:
    case OP_F64FYL2XP1:
    case OP_F64TAN:
    case OP_F64SIN:
    case OP_F64COS:
    case OP_F64SINCOS: return true;
    default:
      // All x87 F80 fallback / stack ops call C++ handlers or alias CPUState::mm.
      return Op >= OP_SYNCSTACKTOSLOW && Op <= OP_F80VBSLSTACK;
    }
  }

  // Strict allowlist of non-volatile guest context fields eligible for read-only LICM.
  // Explicitly excludes CPUState::avx_high (handled by AVXHighPromotion).
  bool IsSafeHoistableContextRange(uint32_t Offset, uint32_t ByteSize) {
    if (ByteSize == 0) {
      return false;
    }
    const uint32_t End = Offset + ByteSize;
    if (End < Offset) {
      return false;
    }

    using CPUState = FEXCore::Core::CPUState;
    constexpr uint32_t AvxHighBegin = offsetof(CPUState, avx_high);
    constexpr uint32_t AvxHighEnd = AvxHighBegin + sizeof(CPUState::avx_high);
    if (Offset < AvxHighEnd && AvxHighBegin < End) {
      return false;
    }

    auto Within = [&](uint32_t FieldBegin, uint32_t FieldSize) {
      return Offset >= FieldBegin && End <= FieldBegin + FieldSize;
    };

    return Within(offsetof(CPUState, fs_cached), sizeof(CPUState::fs_cached)) ||
           Within(offsetof(CPUState, gs_cached), sizeof(CPUState::gs_cached)) ||
           Within(offsetof(CPUState, es_cached), sizeof(CPUState::es_cached)) ||
           Within(offsetof(CPUState, cs_cached), sizeof(CPUState::cs_cached)) ||
           Within(offsetof(CPUState, ss_cached), sizeof(CPUState::ss_cached)) ||
           Within(offsetof(CPUState, ds_cached), sizeof(CPUState::ds_cached)) || Within(offsetof(CPUState, mm), sizeof(CPUState::mm));
  }

  // Strict allowlist of pure, non-flag-setting, non-AFP, non-faulting ops eligible for LICM.
  bool IsPureHoistableOp(const IROp_Header* IROp) {
    switch (IROp->Op) {
    case OP_ADD:
    case OP_SUB:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_ANDN:
    case OP_LSHL:
    case OP_LSHR:
    case OP_ASHR:
    case OP_ROR:
    case OP_MUL:
    case OP_UMUL:
    case OP_SMULL:
    case OP_UMULL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_SMULADDL:
    case OP_SMULSUBL:
    case OP_UMULADDL:
    case OP_UMULSUBL:
    case OP_NOT:
    case OP_BFE:
    case OP_SBFE:
    case OP_ADDSHIFT:
    case OP_SUBSHIFT:
    case OP_ANDSHIFT:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR:
    case OP_VDUPFROMGPR:
    case OP_VCASTFROMGPR:
    case OP_VLOADTWOGPRS:
    case OP_VINSGPR:
    case OP_VEXTRACTTOGPR:
    case OP_VDUPELEMENT:
    case OP_VAND:
    case OP_VOR:
    case OP_VXOR:
    case OP_VANDN:
    case OP_VORN:
    case OP_VNOT: return true;
    case OP_VBSL: return IROp->Size == OpSize::i64Bit || IROp->Size == OpSize::i128Bit;
    case OP_VMLA: return IROp->Size == OpSize::i128Bit;
    case OP_ABS:
    case OP_UMIN: return IROp->Size == OpSize::i32Bit || IROp->Size == OpSize::i64Bit;
    case OP_VCMPEQZ:
    case OP_VCMPEQ:
    case OP_VCMPGT:
    case OP_VCMPLTZ:
    case OP_VZIP:
      // 256-bit SVE integer comparisons touch NZCV; <= 128-bit AdvSIMD ops are pure.
      return IROp->Size != OpSize::i256Bit;
    case OP_VSHLI: return IROp->Size != OpSize::i256Bit && IROp->C<IROp_VShlI>()->BitShift > 0;
    case OP_VUSHRNI: return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i8Bit && IROp->ElementSize <= OpSize::i32Bit;
    case OP_VSXTL: return IROp->Size != OpSize::i256Bit && IROp->ElementSize >= OpSize::i16Bit && IROp->ElementSize <= OpSize::i64Bit;
    case OP_NEG:
      // Conditional OP_NEG reads NZCV; only unconditional Neg is pure.
      return IROp->C<IROp_Neg>()->Cond == CondClass::AL;
    default: return false;
    }
  }

  uint32_t PureOpCost(IROps Op) {
    switch (Op) {
    case OP_VLOADTWOGPRS:
    case OP_VMLA:
    case OP_MUL:
    case OP_UMUL:
    case OP_SMULL:
    case OP_UMULL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_SMULADDL:
    case OP_SMULSUBL:
    case OP_UMULADDL:
    case OP_UMULSUBL: return 2;
    default: return 1;
    }
  }
} // namespace

bool LoopInvariantHoister::Run(IREmitter* IREmit, const LoopInvariantHoistConfig& Config) {
  FEXCORE_PROFILE_SCOPED("PassManager::LICM");

  AnyHoisted = false;

  auto View = IREmit->ViewIR();
  uint32_t BlockCount = View.GetHeader()->BlockCount;
  if (BlockCount < 2 || (Config.NumDynamicGPRs <= 2 && Config.NumDynamicFPRs <= 2)) {
    return false;
  }

  // Fast acyclic pre-scan: avoid initializing CFG scratch vectors when no block
  // terminator targets a previously visited block (back-edge).
  if (BlockCount <= 64) {
    uint64_t SeenMask = 0ULL;
    bool FoundBackEdge = false;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      if (ID < 64) {
        SeenMask |= (1ULL << ID);
      }
      if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Last == BlockIROp->Begin) {
        continue;
      }
      auto It = View.at(BlockIROp->Last);
      auto [LastNode, LastOp] = It();
      if (LastOp->Op == OP_ENDBLOCK) {
        if (It == View.at(BlockIROp->Begin)) {
          continue;
        }
        --It;
      }
      auto [ExitNode, ExitOp] = It();
      if (ExitOp->Op == OP_JUMP) {
        const auto Target = ExitOp->C<IROp_Jump>()->TargetBlock;
        if (!Target.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(Target)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
      } else if (ExitOp->Op == OP_CONDJUMP) {
        const auto* CJ = ExitOp->C<IROp_CondJump>();
        if (!CJ->TrueBlock.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(CJ->TrueBlock)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
        if (!CJ->FalseBlock.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
      } else if (ExitOp->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = ExitOp->C<IROp_SwitchJump>();
        for (const auto Target : View.GetSwitchJumpTargets(SwitchOp)) {
          if (!Target.IsInvalid()) {
            const uint32_t Dst = View.GetOp<IROp_CodeBlock>(Target)->ID;
            if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
              FoundBackEdge = true;
              break;
            }
          }
        }
        if (!FoundBackEdge && !SwitchOp->FallbackBlock.IsInvalid()) {
          const uint32_t Dst = View.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID;
          if (Dst < 64 && (SeenMask & (1ULL << Dst))) {
            FoundBackEdge = true;
            break;
          }
        }
        if (FoundBackEdge) {
          break;
        }
      }
    }
    if (!FoundBackEdge) {
      return false;
    }
  }

  OrderedNode* LastBlockNode = nullptr;

  auto BuildCFG = [&]() -> bool {
    View = IREmit->ViewIR();
    BlockCount = View.GetHeader()->BlockCount;

    BlockNodes.assign(BlockCount, nullptr);
    BlockTerminators.assign(BlockCount, nullptr);
    BlockOrder.assign(BlockCount, ~0U);
    BlockEntryPoint.assign(BlockCount, 0);
    IsCallReturnBlock.assign(BlockCount, 0);
    SuccHead.assign(BlockCount, ~0U);
    SuccEdges.clear();
    PredHead.assign(BlockCount, ~0U);
    PredEdges.clear();
    BackEdges.clear();
    CandidateHeaders.clear();
    LastBlockNode = nullptr;

    uint32_t Order = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      BlockNodes[ID] = BlockNode;
      BlockOrder[ID] = Order++;
      BlockEntryPoint[ID] = BlockIROp->EntryPoint ? 1 : 0;
      LastBlockNode = BlockNode;
    }

    auto AddEdge = [&](uint32_t Src, uint32_t Dst) {
      if (Dst >= BlockCount || BlockNodes[Dst] == nullptr) {
        return;
      }
      for (uint32_t Edge = SuccHead[Src]; Edge != ~0U; Edge = SuccEdges[Edge].Next) {
        if (SuccEdges[Edge].Dst == Dst) {
          return;
        }
      }
      const uint32_t SuccIdx = static_cast<uint32_t>(SuccEdges.size());
      SuccEdges.push_back({Dst, SuccHead[Src]});
      SuccHead[Src] = SuccIdx;
      const uint32_t EdgeIdx = static_cast<uint32_t>(PredEdges.size());
      PredEdges.push_back({Src, PredHead[Dst]});
      PredHead[Dst] = EdgeIdx;

      if (BlockOrder[Dst] <= BlockOrder[Src]) {
        BackEdges.emplace_back(Src, Dst);
      }
    };

    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      const auto* BlockIROp = BlockHeader->C<IROp_CodeBlock>();
      const uint32_t ID = BlockIROp->ID;
      if (BlockIROp->Begin.IsInvalid() || BlockIROp->Last.IsInvalid() || BlockIROp->Last == BlockIROp->Begin) {
        continue;
      }

      auto It = View.at(BlockIROp->Last);
      auto [LastNode, LastOp] = It();
      if (LastOp->Op == OP_ENDBLOCK) {
        if (It == View.at(BlockIROp->Begin)) {
          continue;
        }
        --It;
      }
      auto [ExitNode, ExitOp] = It();
      BlockTerminators[ID] = ExitNode;

      if (ExitOp->Op == OP_JUMP) {
        const auto* Jump = ExitOp->C<IROp_Jump>();
        if (!Jump->TargetBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(Jump->TargetBlock)->ID);
        }
      } else if (ExitOp->Op == OP_CONDJUMP) {
        const auto* CondJump = ExitOp->C<IROp_CondJump>();
        if (!CondJump->TrueBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(CondJump->TrueBlock)->ID);
        }
        if (!CondJump->FalseBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(CondJump->FalseBlock)->ID);
        }
      } else if (ExitOp->Op == OP_SWITCHJUMP) {
        const auto* SwitchOp = ExitOp->C<IROp_SwitchJump>();
        for (const auto Target : View.GetSwitchJumpTargets(SwitchOp)) {
          if (!Target.IsInvalid()) {
            AddEdge(ID, View.GetOp<IROp_CodeBlock>(Target)->ID);
          }
        }
        if (!SwitchOp->FallbackBlock.IsInvalid()) {
          AddEdge(ID, View.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID);
        }
      } else if (ExitOp->Op == OP_EXITFUNCTION) {
        const auto* ExitFn = ExitOp->C<IROp_ExitFunction>();
        if (!ExitFn->CallReturnBlock.IsInvalid()) {
          const uint32_t RetID = View.GetOp<IROp_CodeBlock>(ExitFn->CallReturnBlock)->ID;
          if (RetID < BlockCount) {
            IsCallReturnBlock[RetID] = 1;
          }
        }
      }
    }

    return !BackEdges.empty();
  };

  if (!BuildCFG()) {
    return false;
  }

  // Compute natural loop for a candidate header on the current CFG and verify it is a
  // single-entry natural loop with no external entry points inside the loop body.
  auto DiscoverNaturalLoop = [&](uint32_t HeaderID) -> bool {
    if (HeaderID == 0 || HeaderID >= BlockCount || BlockNodes[HeaderID] == nullptr || BlockEntryPoint[HeaderID] || IsCallReturnBlock[HeaderID]) {
      return false;
    }

    if (InLoopStamp.size() < BlockCount) {
      InLoopStamp.resize(BlockCount, 0U);
    }
    ++CurrentLoopStamp;
    if (CurrentLoopStamp == 0) {
      std::fill(InLoopStamp.begin(), InLoopStamp.end(), 0U);
      CurrentLoopStamp = 1;
    }

    LoopBlocks.clear();
    WorkQueue.clear();
    OutsidePreds.clear();

    InLoopStamp[HeaderID] = CurrentLoopStamp;
    LoopBlocks.push_back(HeaderID);

    bool HasBackEdge = false;
    for (const auto& [Latch, Target] : BackEdges) {
      if (Target != HeaderID) {
        continue;
      }
      HasBackEdge = true;
      if (InLoopStamp[Latch] != CurrentLoopStamp) {
        InLoopStamp[Latch] = CurrentLoopStamp;
        LoopBlocks.push_back(Latch);
        WorkQueue.push_back(Latch);
      }
    }
    if (!HasBackEdge) {
      return false;
    }

    size_t Head = 0;
    while (Head < WorkQueue.size()) {
      const uint32_t Cur = WorkQueue[Head++];
      for (uint32_t Edge = PredHead[Cur]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
        const uint32_t Pred = PredEdges[Edge].Pred;
        if (InLoopStamp[Pred] != CurrentLoopStamp) {
          InLoopStamp[Pred] = CurrentLoopStamp;
          LoopBlocks.push_back(Pred);
          WorkQueue.push_back(Pred);
        }
      }
    }

    // Verify single entry: no block other than HeaderID may be an entry point or have a pred outside the loop.
    for (uint32_t B : LoopBlocks) {
      if (B == HeaderID) {
        continue;
      }
      if (B == 0 || BlockEntryPoint[B] || IsCallReturnBlock[B]) {
        return false;
      }
      for (uint32_t Edge = PredHead[B]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
        if (InLoopStamp[PredEdges[Edge].Pred] != CurrentLoopStamp) {
          return false;
        }
      }
    }

    // Verify HeaderID actually reaches every block in LoopBlocks inside LoopBlocks (and stays
    // inside LoopBlocks on at least one outgoing edge). Without this, an acyclic backward branch
    // from an unreachable or disconnected subgraph could pass the single-entry pred check even
    // though HeaderID never reaches it.
    if (ReachStamp.size() < BlockCount) {
      ReachStamp.resize(BlockCount, 0U);
    }
    ++CurrentReachStamp;
    if (CurrentReachStamp == 0) {
      std::fill(ReachStamp.begin(), ReachStamp.end(), 0U);
      CurrentReachStamp = 1;
    }
    WorkQueue.clear();
    ReachStamp[HeaderID] = CurrentReachStamp;
    WorkQueue.push_back(HeaderID);
    bool HeaderHasInLoopSucc = false;
    size_t ReachHead = 0;
    while (ReachHead < WorkQueue.size()) {
      const uint32_t Cur = WorkQueue[ReachHead++];
      for (uint32_t Edge = SuccHead[Cur]; Edge != ~0U; Edge = SuccEdges[Edge].Next) {
        const uint32_t Dst = SuccEdges[Edge].Dst;
        if (InLoopStamp[Dst] != CurrentLoopStamp) {
          continue;
        }
        if (Cur == HeaderID) {
          HeaderHasInLoopSucc = true;
        }
        if (ReachStamp[Dst] != CurrentReachStamp) {
          ReachStamp[Dst] = CurrentReachStamp;
          WorkQueue.push_back(Dst);
        }
      }
    }
    if (!HeaderHasInLoopSucc || WorkQueue.size() != LoopBlocks.size()) {
      return false;
    }

    for (uint32_t Edge = PredHead[HeaderID]; Edge != ~0U; Edge = PredEdges[Edge].Next) {
      const uint32_t Pred = PredEdges[Edge].Pred;
      if (InLoopStamp[Pred] != CurrentLoopStamp) {
        if (std::find(OutsidePreds.begin(), OutsidePreds.end(), Pred) == OutsidePreds.end()) {
          OutsidePreds.push_back(Pred);
        }
      }
    }

    return !OutsidePreds.empty();
  };

  // Deduplicate candidate headers and rank innermost-first by initial loop block count.
  RankedHeaders.clear();
  for (const auto& [Latch, Target] : BackEdges) {
    if (std::find(CandidateHeaders.begin(), CandidateHeaders.end(), Target) == CandidateHeaders.end()) {
      CandidateHeaders.push_back(Target);
    }
  }
  for (uint32_t HeaderID : CandidateHeaders) {
    if (DiscoverNaturalLoop(HeaderID)) {
      RankedHeaders.emplace_back(static_cast<uint32_t>(LoopBlocks.size()), HeaderID);
    }
  }
  if (RankedHeaders.empty()) {
    return false;
  }

  std::sort(RankedHeaders.begin(), RankedHeaders.end(), [](const auto& A, const auto& B) {
    if (A.first != B.first) {
      return A.first < B.first;
    }
    return A.second < B.second;
  });

  // Lazily initialize output buffers only when we have at least one valid natural loop.
  BlockReservedRegs.assign(BlockCount, 0ULL);
  BlockPrePinnedOutMask.assign(BlockCount, 0ULL);
  PrePinnedDefs.clear();
  RawBlockPins.clear();
  ROPageCache.clear();

  const auto* ROQuery = (Config.ReadOnlyQuery && Config.ReadOnlyQuery->IsEnabled()) ? Config.ReadOnlyQuery : nullptr;
  const uint64_t GuestEntry = (ROQuery && ROQuery->GuestEntry != 0) ? ROQuery->GuestEntry : View.GetHeader()->OriginalRIP;

  auto QueryROPage = [&](uint64_t PageBase, bool& OutSameImage) -> bool {
    OutSameImage = false;
    if (!ROQuery || PageBase == 0 || PageBase > UINT64_MAX - FEXCore::Utils::FEX_PAGE_SIZE) {
      return false;
    }
    for (const auto& Cached : ROPageCache) {
      if (Cached.PageBase == PageBase) {
        OutSameImage = Cached.SameImageSection;
        return Cached.IsRO;
      }
    }
    bool SameImg = false;
    const bool IsRO = ROQuery->IsRangeReadOnly(ROQuery->UserData, PageBase, FEXCore::Utils::FEX_PAGE_SIZE, GuestEntry, &SameImg);
    const bool EffectiveSameImg = IsRO && SameImg;
    ROPageCache.push_back({PageBase, IsRO, EffectiveSameImg});
    OutSameImage = EffectiveSameImg;
    return IsRO;
  };

  auto QueryRORange = [&](uint64_t Addr, uint8_t ByteSize, bool& OutAllSameImage) -> bool {
    OutAllSameImage = false;
    if (!ROQuery || ByteSize == 0 || Addr == 0 || Addr > UINT64_MAX - ByteSize) {
      return false;
    }
    const uint64_t FirstPage = Addr & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t LastPage = (Addr + ByteSize - 1U) & FEXCore::Utils::FEX_PAGE_MASK;
    if (FirstPage == 0 || LastPage > UINT64_MAX - FEXCore::Utils::FEX_PAGE_SIZE) {
      return false;
    }
    bool AllSame = true;
    for (uint64_t Page = FirstPage;; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      bool PageSame = false;
      if (!QueryROPage(Page, PageSame)) {
        return false;
      }
      AllSame &= PageSame;
      if (Page == LastPage) {
        break;
      }
    }
    OutAllSameImage = AllSame;
    return true;
  };

  auto RecordEmittedROPages = [&](uint64_t Addr, uint8_t ByteSize, bool AllSameImage) {
    if (!ROQuery || ByteSize == 0) {
      return;
    }
    if (ROQuery->OutHasCrossImageROPage && !AllSameImage) {
      *ROQuery->OutHasCrossImageROPage = true;
    }
    if (ROQuery->OutROCodePages) {
      const uint64_t FirstPage = Addr & FEXCore::Utils::FEX_PAGE_MASK;
      const uint64_t LastPage = (Addr + ByteSize - 1U) & FEXCore::Utils::FEX_PAGE_MASK;
      for (uint64_t Page = FirstPage;; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
        if (std::find(ROQuery->OutROCodePages->begin(), ROQuery->OutROCodePages->end(), Page) == ROQuery->OutROCodePages->end()) {
          ROQuery->OutROCodePages->push_back(Page);
        }
        if (Page == LastPage) {
          break;
        }
      }
    }
  };

  bool CFGDirty = false;

  for (const auto& [InitialSize, HeaderID] : RankedHeaders) {
    if (CFGDirty) {
      BuildCFG();
      CFGDirty = false;
      if (BlockReservedRegs.size() < BlockCount) {
        BlockReservedRegs.resize(BlockCount, 0ULL);
        BlockPrePinnedOutMask.resize(BlockCount, 0ULL);
      }
    }

    if (!DiscoverNaturalLoop(HeaderID)) {
      continue;
    }

    // Deterministic order for loop blocks: Header first, then sorted by BlockOrder.
    std::sort(LoopBlocks.begin(), LoopBlocks.end(), [&](uint32_t A, uint32_t B) {
      if (A == HeaderID) {
        return true;
      }
      if (B == HeaderID) {
        return false;
      }
      return BlockOrder[A] < BlockOrder[B];
    });

    View = IREmit->ViewIR();
    const uint32_t OldSSACount = static_cast<uint32_t>(View.GetSSACount());

    // Step 1: Scan all ops in the loop for disqualifying clobbers, SRA/context writes,
    // pair allocations, and already-reserved registers from nested inner loops.
    bool Disqualified = false;
    bool AllContextWritten = false;
    bool HasPairAllocGPR = false;
    uint64_t AlreadyReservedMask = 0ULL;
    uint32_t MaxLoopPinnedFPRs = 0;

    SRAWritesGPR.assign(32, 0);
    SRAWritesFPR.assign(32, 0);
    WrittenContextRanges.clear();

    for (uint32_t B : LoopBlocks) {
      AlreadyReservedMask |= BlockReservedRegs[B] | BlockPrePinnedOutMask[B];
      MaxLoopPinnedFPRs = std::max<uint32_t>(MaxLoopPinnedFPRs, View.GetOp<IROp_CodeBlock>(BlockNodes[B])->NumPinnedFPRs);
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const IROps Op = IROp->Op;
        if (IsDisqualifyingClobberOp(Op)) {
          Disqualified = true;
          break;
        }
        switch (Op) {
        case OP_STOREREGISTER: {
          const PhysicalRegister Reg(CodeNode);
          if (Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg < 32) {
            SRAWritesGPR[Reg.Reg] = 1;
          } else if (Reg.AsRegClass() == RegClass::FPRFixed && Reg.Reg < 32) {
            SRAWritesFPR[Reg.Reg] = 1;
          }
          break;
        }
        case OP_STOREPF:
          if (Config.FirstFlagReg < 32) {
            SRAWritesGPR[Config.FirstFlagReg] = 1;
          }
          break;
        case OP_STOREAF:
          if (Config.FirstFlagReg + 1 < 32) {
            SRAWritesGPR[Config.FirstFlagReg + 1] = 1;
          }
          break;
        case OP_STORECONTEXT: {
          const auto* Store = IROp->C<IROp_StoreContext>();
          const uint32_t Bytes = IR::OpSizeToSize(IROp->Size);
          WrittenContextRanges.push_back({Store->Offset, Store->Offset + Bytes});
          break;
        }
        case OP_STORECONTEXTPAIR: {
          const auto* Store = IROp->C<IROp_StoreContextPair>();
          const uint32_t Bytes = IR::OpSizeToSize(IROp->Size) * 2;
          WrittenContextRanges.push_back({Store->Offset, Store->Offset + Bytes});
          break;
        }
        case OP_STORECONTEXTINDEXED:
        case OP_CONTEXTCLEAR:
        case OP_FORMCONTEXTADDRESS: AllContextWritten = true; break;
        case OP_ALLOCATEGPR:
          if (IROp->C<IROp_AllocateGPR>()->ForPair) {
            HasPairAllocGPR = true;
          }
          break;
        case OP_ALLOCATEGPRAFTER: HasPairAllocGPR = true; break;
        default: break;
        }
      }
      if (Disqualified) {
        break;
      }
    }
    if (Disqualified) {
      continue;
    }

    // Step 2: Compute exact peak dynamic GPR and FPR pressure across every block in the loop,
    // including SRA eviction copies, 0-use dests, and already-reserved registers.
    if (LastUseIP.size() < OldSSACount) {
      LastUseIP.resize(OldSSACount, 0U);
    }

    uint32_t MaxFullPeakGPR = 0;
    uint32_t MaxFullPeakFPR = 0;

    for (uint32_t B : LoopBlocks) {
      BlockOps.clear();
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        BlockOps.push_back(CodeNode);
      }

      // Record last-use IP (1-based) for every operand used in block B.
      for (uint32_t IP = 1; IP <= BlockOps.size(); ++IP) {
        OrderedNode* CodeNode = BlockOps[IP - 1];
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (IsValidDynamicArg(View, Arg)) {
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID < OldSSACount) {
              LastUseIP[ArgID] = IP;
            }
          }
        }
      }

      std::array<uint32_t, 32> LiveSRAGPR {};
      std::array<uint32_t, 32> LiveSRAFPR {};

      uint32_t LiveGPR = 0;
      uint32_t LiveFPR = 0;
      uint32_t PeakGPR = 0;
      uint32_t PeakFPR = 0;

      // Track nodes that currently occupy a dynamic register in B (including evicted SRA loads).
      if (RemovedMark.size() < OldSSACount) {
        RemovedMark.resize(OldSSACount, 0);
      }

      for (uint32_t IP = 1; IP <= BlockOps.size(); ++IP) {
        OrderedNode* CodeNode = BlockOps[IP - 1];
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        const IROps Op = IROp->Op;

        if (Op == OP_GUESTOPCODE || Op == OP_INLINECONSTANT || Op == OP_INLINEENTRYPOINTOFFSET) {
          continue;
        }

        // Check SRA eviction before freeing killed sources (matches ConstrainedRAPass).
        if (Op == OP_LOADREGISTER || Op == OP_LOADPF || Op == OP_LOADAF || Op == OP_STOREREGISTER || Op == OP_STOREPF || Op == OP_STOREAF) {
          bool IsFPR = false;
          uint32_t RegIdx = 0;
          if (Op == OP_LOADREGISTER) {
            const auto* Load = IROp->C<IROp_LoadRegister>();
            IsFPR = Load->Class == RegClass::FPR;
            RegIdx = Load->Reg;
          } else if (Op == OP_STOREREGISTER) {
            const PhysicalRegister Reg(CodeNode);
            IsFPR = Reg.AsRegClass() == RegClass::FPRFixed;
            RegIdx = Reg.Reg;
          } else {
            IsFPR = false;
            RegIdx = Config.FirstFlagReg + ((Op == OP_LOADAF || Op == OP_STOREAF) ? 1U : 0U);
          }

          if (RegIdx < 32) {
            auto& Slot = IsFPR ? LiveSRAFPR[RegIdx] : LiveSRAGPR[RegIdx];
            const bool IsLoad = (Op == OP_LOADREGISTER || Op == OP_LOADPF || Op == OP_LOADAF);
            uint32_t ExpectedID = NodeID;
            if (!IsLoad && IsValidDynamicArg(View, IROp->Args[0])) {
              ExpectedID = IROp->Args[0].ID().Value;
            }
            if (Slot != 0 && Slot != ExpectedID && LastUseIP[Slot] >= IP) {
              // Evicted SRA load moves into a dynamic register until its last use.
              if (!RemovedMark[Slot]) {
                RemovedMark[Slot] = IsFPR ? 2 : 1;
                if (IsFPR) {
                  ++LiveFPR;
                  PeakFPR = std::max(PeakFPR, LiveFPR);
                } else {
                  ++LiveGPR;
                  PeakGPR = std::max(PeakGPR, LiveGPR);
                }
              }
              Slot = 0;
            }
            if (IsLoad) {
              if (LastUseIP[NodeID] > IP) {
                Slot = NodeID;
              }
              continue;
            }
          }
        }

        // Free sources killed at this instruction (deduplicated per instruction).
        const int NumArgs = IR::GetRAArgs(Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < OldSSACount && LastUseIP[ArgID] == IP) {
            LastUseIP[ArgID] = 0;
            if (RemovedMark[ArgID] == 1) {
              RemovedMark[ArgID] = 0;
              if (LiveGPR > 0) {
                --LiveGPR;
              }
            } else if (RemovedMark[ArgID] == 2) {
              RemovedMark[ArgID] = 0;
              if (LiveFPR > 0) {
                --LiveFPR;
              }
            }
          }
        }

        // Destination allocation (conservative: ignores SRA coalescing).
        if (IR::GetHasDest(Op) && PhysicalRegister(CodeNode).IsInvalid()) {
          const RegClass Class = GetNodeRegClass(IROp);
          if (Class == RegClass::GPR) {
            ++LiveGPR;
            PeakGPR = std::max(PeakGPR, LiveGPR);
            if (LastUseIP[NodeID] > IP) {
              RemovedMark[NodeID] = 1;
            } else if (CodeNode->GetUses() > 0) {
              // Used only inside this instruction or already dead; immediately freed.
              --LiveGPR;
            } else {
              // 0-use destination leaks its dynamic register for the rest of the block.
              RemovedMark[NodeID] = 1;
            }
          } else if (Class == RegClass::FPR) {
            ++LiveFPR;
            PeakFPR = std::max(PeakFPR, LiveFPR);
            if (LastUseIP[NodeID] > IP) {
              RemovedMark[NodeID] = 2;
            } else if (CodeNode->GetUses() > 0) {
              --LiveFPR;
            } else {
              RemovedMark[NodeID] = 2;
            }
          }
        }
      }

      // Clear LastUseIP and RemovedMark entries touched by this block.
      for (OrderedNode* CodeNode : BlockOps) {
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount) {
          LastUseIP[NodeID] = 0;
          RemovedMark[NodeID] = 0;
        }
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (IsValidDynamicArg(View, Arg)) {
            const uint32_t ArgID = Arg.ID().Value;
            if (ArgID < OldSSACount) {
              LastUseIP[ArgID] = 0;
              RemovedMark[ArgID] = 0;
            }
          }
        }
      }

      MaxFullPeakGPR = std::max(MaxFullPeakGPR, PeakGPR);
      MaxFullPeakFPR = std::max(MaxFullPeakFPR, PeakFPR);
    }

    // Dynamic FPRs [NumDynamicFPRs - MaxLoopPinnedFPRs, NumDynamicFPRs) are pinned by AVXHighPromotion.
    const uint32_t EffectiveDynamicFPRs = Config.NumDynamicFPRs > MaxLoopPinnedFPRs ? (Config.NumDynamicFPRs - MaxLoopPinnedFPRs) : 0U;

    const uint32_t UsedGPRMask = static_cast<uint32_t>(AlreadyReservedMask & ((1ULL << Config.NumDynamicGPRs) - 1ULL));
    const uint32_t UsedFPRMask = static_cast<uint32_t>((AlreadyReservedMask >> 32) & ((1ULL << EffectiveDynamicFPRs) - 1ULL));
    const uint32_t UsedGPRCount = static_cast<uint32_t>(std::popcount(UsedGPRMask));
    const uint32_t UsedFPRCount = static_cast<uint32_t>(std::popcount(UsedFPRMask));

    const uint32_t MinFreeGPRs = HasPairAllocGPR ? std::max(2U, Config.NumPairGPRs) : 2U;
    const uint32_t MinFreeFPRs = 2U;
    const uint32_t NeededGPRs = std::max(MaxFullPeakGPR + 1U, MinFreeGPRs) + UsedGPRCount;
    const uint32_t NeededFPRs = std::max(MaxFullPeakFPR + 1U, MinFreeFPRs) + UsedFPRCount;

    uint32_t FreeSlotsGPR = Config.NumDynamicGPRs > NeededGPRs ? std::min(Config.NumDynamicGPRs - NeededGPRs, MaxPinnedGPRsPerLoop) : 0U;
    uint32_t FreeSlotsFPR = EffectiveDynamicFPRs > NeededFPRs ? std::min(EffectiveDynamicFPRs - NeededFPRs, MaxPinnedFPRsPerLoop) : 0U;

    if (FreeSlotsGPR == 0 && FreeSlotsFPR == 0) {
      continue;
    }

    // Step 3: Value-number loop-invariant expressions across all blocks in the loop.
    // Guest memory loads (OP_LOADMEM / OP_LOADMEMSIGNED, never OP_LOADMEMTSO) are hoisted
    // only when their exact guest byte range is provably backed by mapped read-only pages
    // via ReadOnlyQuery (e.g. .rdata/.rodata constants and 32-bit absolute constants).
    ExprTable.clear();
    NodeToExpr.assign(OldSSACount, -1);

    auto InternExpr = [&](const ExprEntry& Key) -> int32_t {
      for (size_t i = 0; i < ExprTable.size(); ++i) {
        if (ExprTable[i].MatchesKey(Key)) {
          return static_cast<int32_t>(i);
        }
      }
      ExprTable.push_back(Key);
      return static_cast<int32_t>(ExprTable.size() - 1);
    };

    auto InternArg = [&](OrderedNodeWrapper Arg) -> int32_t {
      if (Arg.IsInvalid() || Arg.IsImmediate()) {
        return -1;
      }
      const uint32_t ArgID = Arg.ID().Value;
      const auto* ArgOp = View.GetOp<IROp_Header>(Arg);
      if (ArgOp->Op == OP_INLINECONSTANT) {
        ExprEntry E {};
        E.ExprKind = ExprEntry::Kind::InlineConst;
        E.Op = OP_INLINECONSTANT;
        E.Size = ArgOp->Size;
        E.ElementSize = ArgOp->ElementSize;
        E.Class = RegClass::Invalid;
        E.Imm0 = static_cast<uint64_t>(ArgOp->C<IROp_InlineConstant>()->Constant);
        E.Depth = 0;
        return InternExpr(E);
      }
      if (ArgID < OldSSACount) {
        return NodeToExpr[ArgID];
      }
      return -1;
    };

    auto ContextOverlapsWrite = [&](uint32_t Offset, uint32_t ByteSize) -> bool {
      if (AllContextWritten) {
        return true;
      }
      const uint32_t End = Offset + ByteSize;
      for (const auto& R : WrittenContextRanges) {
        if (Offset < R.End && R.Begin < End) {
          return true;
        }
      }
      return false;
    };

    auto TryEvalConstAddr = [&](auto& Self, int32_t ExprIdx, uint64_t& OutAddr) -> bool {
      if (ExprIdx < 0) {
        return false;
      }
      const auto& E = ExprTable[ExprIdx];
      switch (E.ExprKind) {
      case ExprEntry::Kind::InlineConst:
      case ExprEntry::Kind::Constant: OutAddr = E.Imm0; return true;
      case ExprEntry::Kind::EntrypointOffset: {
        uint64_t Val = GuestEntry + static_cast<uint64_t>(static_cast<int64_t>(E.Imm0));
        if (E.Size == OpSize::i32Bit) {
          Val &= 0xFFFF'FFFFULL;
        }
        OutAddr = Val;
        return true;
      }
      case ExprEntry::Kind::PureOp: {
        if (E.Op == OP_ADD || E.Op == OP_SUB) {
          uint64_t A = 0;
          uint64_t B = 0;
          if (!Self(Self, E.Child0, A) || !Self(Self, E.Child1, B)) {
            return false;
          }
          uint64_t Res = (E.Op == OP_ADD) ? (A + B) : (A - B);
          if (E.Size == OpSize::i32Bit) {
            Res &= 0xFFFF'FFFFULL;
          } else if (E.Size != OpSize::i64Bit) {
            return false;
          }
          OutAddr = Res;
          return true;
        }
        return false;
      }
      default: return false;
      }
    };

    auto AddSignedOffsetChecked = [](uint64_t Base, int64_t SignedOff, uint64_t& OutAddr) -> bool {
      if (SignedOff >= 0) {
        const uint64_t Pos = static_cast<uint64_t>(SignedOff);
        if (Base > UINT64_MAX - Pos) {
          return false;
        }
        OutAddr = Base + Pos;
        return true;
      }
      const uint64_t Neg = 0ULL - static_cast<uint64_t>(SignedOff);
      if (Base < Neg) {
        return false;
      }
      OutAddr = Base - Neg;
      return true;
    };

    auto TryEvalLoadGuestAddr = [&](int32_t AddrExpr, int32_t OffsetExpr, MemOffsetType OffsetType, uint8_t OffsetScale, uint8_t ByteSize,
                                    bool IsSVE256, uint64_t& OutGuestAddr) -> bool {
      uint64_t BaseAddr = 0;
      if (!TryEvalConstAddr(TryEvalConstAddr, AddrExpr, BaseAddr)) {
        return false;
      }
      if (OffsetExpr < 0) {
        OutGuestAddr = BaseAddr;
        return true;
      }
      uint64_t OffsetVal = 0;
      if (!TryEvalConstAddr(TryEvalConstAddr, OffsetExpr, OffsetVal)) {
        return false;
      }
      const bool IsInlineOffset = ExprTable[OffsetExpr].ExprKind == ExprEntry::Kind::InlineConst;
      if (IsInlineOffset) {
        // GenerateMemOperand adds inline offsets directly without multiplying by OffsetScale.
        if (OffsetScale != 1) {
          return false;
        }
        return AddSignedOffsetChecked(BaseAddr, static_cast<int64_t>(OffsetVal), OutGuestAddr);
      }

      if (IsSVE256) {
        if (OffsetScale != 1 || OffsetType != MemOffsetType::SXTX) {
          return false;
        }
      } else if (OffsetScale != 1 && OffsetScale != ByteSize) {
        return false;
      }

      const uint32_t Shift = std::countr_zero(static_cast<uint32_t>(OffsetScale));
      switch (OffsetType) {
      case MemOffsetType::UXTW: {
        const uint64_t Scaled = static_cast<uint64_t>(static_cast<uint32_t>(OffsetVal)) << Shift;
        if (BaseAddr > UINT64_MAX - Scaled) {
          return false;
        }
        OutGuestAddr = BaseAddr + Scaled;
        return true;
      }
      case MemOffsetType::SXTW: {
        const int64_t Ext = static_cast<int64_t>(static_cast<int32_t>(OffsetVal));
        const int64_t Scaled = static_cast<int64_t>(static_cast<uint64_t>(Ext) << Shift);
        if ((Scaled >> Shift) != Ext) {
          return false;
        }
        return AddSignedOffsetChecked(BaseAddr, Scaled, OutGuestAddr);
      }
      case MemOffsetType::SXTX: {
        const int64_t Ext = static_cast<int64_t>(OffsetVal);
        const int64_t Scaled = static_cast<int64_t>(static_cast<uint64_t>(Ext) << Shift);
        if ((Scaled >> Shift) != Ext) {
          return false;
        }
        return AddSignedOffsetChecked(BaseAddr, Scaled, OutGuestAddr);
      }
      default: return false;
      }
    };

    for (uint32_t B : LoopBlocks) {
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        const IROps Op = IROp->Op;

        // Skip ops that already have a pre-assigned register or no dest.
        if (!IR::GetHasDest(Op) || !PhysicalRegister(CodeNode).IsInvalid()) {
          continue;
        }

        if (Op == OP_LOADREGISTER) {
          const auto* Load = IROp->C<IROp_LoadRegister>();
          if (Load->Reg < 32) {
            const bool Written = (Load->Class == RegClass::FPR) ? (SRAWritesFPR[Load->Reg] != 0) : (SRAWritesGPR[Load->Reg] != 0);
            if (!Written && (Load->Class == RegClass::GPR || Load->Class == RegClass::FPR)) {
              ExprEntry E {};
              E.ExprKind = ExprEntry::Kind::SRALoad;
              E.Op = OP_LOADREGISTER;
              E.Size = IROp->Size;
              E.ElementSize = IROp->ElementSize;
              E.Class = Load->Class;
              E.Imm0 = Load->Reg;
              E.Depth = 0;
              E.Cost = 0;
              E.StandaloneEligible = false;
              NodeToExpr[NodeID] = InternExpr(E);
            }
          }
          continue;
        }

        if (Op == OP_ENTRYPOINTOFFSET) {
          const auto* EO = IROp->C<IROp_EntrypointOffset>();
          ExprEntry E {};
          E.ExprKind = ExprEntry::Kind::EntrypointOffset;
          E.Op = OP_ENTRYPOINTOFFSET;
          E.Size = IROp->Size;
          E.ElementSize = IROp->ElementSize;
          E.Class = RegClass::GPR;
          E.Imm0 = static_cast<uint64_t>(EO->Offset);
          E.Depth = 0;
          E.Cost = (IROp->Size == OpSize::i32Bit) ? 2U : 3U;
          E.StandaloneEligible = true;
          NodeToExpr[NodeID] = InternExpr(E);
          continue;
        }

        if (Op == OP_CONSTANT) {
          const auto* C = IROp->C<IROp_Constant>();
          if (C->Pad != ConstPad::NoPad) {
            continue;
          }
          const uint32_t Insns = EstimateLoadConstantInsns(static_cast<uint64_t>(C->Constant));
          ExprEntry E {};
          E.ExprKind = ExprEntry::Kind::Constant;
          E.Op = OP_CONSTANT;
          E.Size = IROp->Size;
          E.ElementSize = IROp->ElementSize;
          E.Class = RegClass::GPR;
          E.Imm0 = static_cast<uint64_t>(C->Constant);
          E.Imm1 = static_cast<uint64_t>(static_cast<uint32_t>(C->MaxBytes));
          E.Depth = 0;
          E.Cost = Insns;
          E.StandaloneEligible = (Insns >= 2U);
          NodeToExpr[NodeID] = InternExpr(E);
          continue;
        }

        if (Op == OP_VECTORIMM) {
          if (IROp->Size != OpSize::i256Bit) {
            const auto* VI = IROp->C<IROp_VectorImm>();
            ExprEntry E {};
            E.ExprKind = ExprEntry::Kind::VectorImm;
            E.Op = OP_VECTORIMM;
            E.Size = IROp->Size;
            E.ElementSize = IROp->ElementSize;
            E.Class = RegClass::FPR;
            E.Imm0 = VI->Immediate;
            E.Aux0 = VI->ShiftAmount;
            E.Aux1 = VI->Do64BitExpansion ? 1U : 0U;
            E.Depth = 0;
            E.Cost = 1U;
            E.StandaloneEligible = false;
            NodeToExpr[NodeID] = InternExpr(E);
          }
          continue;
        }

        if (Op == OP_LOADNAMEDVECTORCONSTANT) {
          const auto* NVC = IROp->C<IROp_LoadNamedVectorConstant>();
          if (NVC->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) {
            continue;
          }
          ExprEntry E {};
          E.ExprKind = ExprEntry::Kind::NamedVectorConst;
          E.Op = OP_LOADNAMEDVECTORCONSTANT;
          E.Size = IROp->Size;
          E.ElementSize = IROp->ElementSize;
          E.Class = RegClass::FPR;
          E.Imm0 = static_cast<uint64_t>(NVC->Constant);
          E.Depth = 0;
          E.Cost = 3U; // Literal-pool memory load; pinning eliminates L1 load every iter.
          E.StandaloneEligible = true;
          NodeToExpr[NodeID] = InternExpr(E);
          continue;
        }

        if (Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
          const auto* NVIC = IROp->C<IROp_LoadNamedVectorIndexedConstant>();
          ExprEntry E {};
          E.ExprKind = ExprEntry::Kind::NamedVectorIndexedConst;
          E.Op = OP_LOADNAMEDVECTORINDEXEDCONSTANT;
          E.Size = IROp->Size;
          E.ElementSize = IROp->ElementSize;
          E.Class = RegClass::FPR;
          E.Imm0 = static_cast<uint64_t>(NVIC->Constant);
          E.Imm1 = NVIC->Index;
          E.Depth = 0;
          E.Cost = 4U; // 2-insn dependent pointer chase (ldr ptr; ldr q, [ptr, #idx]).
          E.StandaloneEligible = true;
          NodeToExpr[NodeID] = InternExpr(E);
          continue;
        }

        if (Op == OP_LOADCONTEXT) {
          const auto* LC = IROp->C<IROp_LoadContext>();
          const uint32_t ByteSize = IR::OpSizeToSize(IROp->Size);
          if ((LC->Class == RegClass::GPR || LC->Class == RegClass::FPR) && IsSafeHoistableContextRange(LC->Offset, ByteSize) &&
              !ContextOverlapsWrite(LC->Offset, ByteSize)) {
            ExprEntry E {};
            E.ExprKind = ExprEntry::Kind::LoadContext;
            E.Op = OP_LOADCONTEXT;
            E.Size = IROp->Size;
            E.ElementSize = IROp->ElementSize;
            E.Class = LC->Class;
            E.Imm0 = LC->Offset;
            E.Depth = 0;
            E.Cost = 2U; // Context memory load from STATE.
            E.StandaloneEligible = true;
            NodeToExpr[NodeID] = InternExpr(E);
          }
          continue;
        }

        if (Op == OP_LOADMEM && ROQuery != nullptr) {
          const auto* LM = IROp->C<IROp_LoadMem>();
          const RegClass Class = LM->Class;
          const OpSize Size = IROp->Size;
          const bool ValidSize =
            (Class == RegClass::GPR && (Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit || Size == OpSize::i64Bit)) ||
            (Class == RegClass::FPR && (Size == OpSize::i8Bit || Size == OpSize::i16Bit || Size == OpSize::i32Bit ||
                                        Size == OpSize::i64Bit || Size == OpSize::i128Bit || Size == OpSize::i256Bit));
          if (ValidSize && LM->Align != OpSize::iInvalid) {
            const int32_t C0 = InternArg(LM->Addr);
            const bool HasOffset = !LM->Offset.IsInvalid();
            const int32_t C1 = HasOffset ? InternArg(LM->Offset) : -1;
            if (C0 >= 0 && (!HasOffset || C1 >= 0)) {
              const uint8_t ChildDepth = std::max(ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0});
              const uint8_t ByteSize = static_cast<uint8_t>(IR::OpSizeToSize(Size));
              uint64_t GuestAddr = 0;
              bool SameImageSection = false;
              if (ChildDepth + 1 <= MaxExprDepth &&
                  TryEvalLoadGuestAddr(C0, C1, LM->OffsetType, LM->OffsetScale, ByteSize, Size == OpSize::i256Bit, GuestAddr) &&
                  QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
                ExprEntry E {};
                E.ExprKind = ExprEntry::Kind::ReadOnlyLoadMem;
                E.Op = OP_LOADMEM;
                E.Size = Size;
                E.ElementSize = IROp->ElementSize;
                E.Class = Class;
                E.Aux0 = static_cast<uint8_t>(LM->Align);
                E.Aux1 = static_cast<uint8_t>(LM->OffsetType);
                E.Imm0 = LM->OffsetScale;
                E.Child0 = C0;
                E.Child1 = C1;
                E.Depth = static_cast<uint8_t>(ChildDepth + 1);
                E.ROGuestAddr = GuestAddr;
                E.ROByteSize = ByteSize;
                E.ROSameImageSection = SameImageSection;
                E.Cost = 4U + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U);
                E.StandaloneEligible = true;
                NodeToExpr[NodeID] = InternExpr(E);
              }
            }
          }
          continue;
        }

        if (Op == OP_LOADMEMSIGNED && ROQuery != nullptr) {
          const auto* LMS = IROp->C<IROp_LoadMemSigned>();
          const OpSize DestSize = IROp->Size;
          const OpSize LoadSize = LMS->LoadSize;
          const bool ValidDest = (DestSize == OpSize::i16Bit || DestSize == OpSize::i32Bit || DestSize == OpSize::i64Bit);
          const bool ValidLoad = (LoadSize == OpSize::i8Bit || LoadSize == OpSize::i16Bit || LoadSize == OpSize::i32Bit);
          if (ValidDest && ValidLoad && LMS->Align != OpSize::iInvalid) {
            const int32_t C0 = InternArg(LMS->Addr);
            const bool HasOffset = !LMS->Offset.IsInvalid();
            const int32_t C1 = HasOffset ? InternArg(LMS->Offset) : -1;
            if (C0 >= 0 && (!HasOffset || C1 >= 0)) {
              const uint8_t ChildDepth = std::max(ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0});
              const uint8_t ByteSize = static_cast<uint8_t>(IR::OpSizeToSize(LoadSize));
              uint64_t GuestAddr = 0;
              bool SameImageSection = false;
              if (ChildDepth + 1 <= MaxExprDepth && TryEvalLoadGuestAddr(C0, C1, LMS->OffsetType, LMS->OffsetScale, ByteSize, false, GuestAddr) &&
                  QueryRORange(GuestAddr, ByteSize, SameImageSection)) {
                ExprEntry E {};
                E.ExprKind = ExprEntry::Kind::ReadOnlyLoadMemSigned;
                E.Op = OP_LOADMEMSIGNED;
                E.Size = DestSize;
                E.ElementSize = IROp->ElementSize;
                E.Class = RegClass::GPR;
                E.Aux0 = static_cast<uint8_t>(LMS->Align);
                E.Aux1 = static_cast<uint8_t>(LMS->OffsetType);
                E.Imm0 = LMS->OffsetScale;
                E.Imm1 = static_cast<uint64_t>(LoadSize);
                E.Child0 = C0;
                E.Child1 = C1;
                E.Depth = static_cast<uint8_t>(ChildDepth + 1);
                E.ROGuestAddr = GuestAddr;
                E.ROByteSize = ByteSize;
                E.ROSameImageSection = SameImageSection;
                E.Cost = 4U + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U);
                E.StandaloneEligible = true;
                NodeToExpr[NodeID] = InternExpr(E);
              }
            }
          }
          continue;
        }

        if (IsPureHoistableOp(IROp)) {
          const int NumArgs = IR::GetRAArgs(Op);
          if (NumArgs < 1 || NumArgs > 3) {
            continue;
          }
          const int32_t C0 = InternArg(IROp->Args[0]);
          if (C0 < 0) {
            continue;
          }
          int32_t C1 = -1;
          if (NumArgs >= 2) {
            C1 = InternArg(IROp->Args[1]);
            if (C1 < 0) {
              continue;
            }
          }
          int32_t C2 = -1;
          if (NumArgs == 3) {
            C2 = InternArg(IROp->Args[2]);
            if (C2 < 0) {
              continue;
            }
          }
          const uint8_t ChildDepth =
            std::max({ExprTable[C0].Depth, C1 >= 0 ? ExprTable[C1].Depth : uint8_t {0}, C2 >= 0 ? ExprTable[C2].Depth : uint8_t {0}});
          if (ChildDepth + 1 > MaxExprDepth) {
            continue;
          }

          const RegClass Class = GetNodeRegClass(IROp);
          if (Class != RegClass::GPR && Class != RegClass::FPR) {
            continue;
          }

          ExprEntry E {};
          E.ExprKind = ExprEntry::Kind::PureOp;
          E.Op = Op;
          E.Size = IROp->Size;
          E.ElementSize = IROp->ElementSize;
          E.Class = Class;
          E.Child0 = C0;
          E.Child1 = C1;
          E.Child2 = C2;
          E.Depth = static_cast<uint8_t>(ChildDepth + 1);
          E.Cost = PureOpCost(Op) + ExprTable[C0].Cost + (C1 >= 0 ? ExprTable[C1].Cost : 0U) + (C2 >= 0 ? ExprTable[C2].Cost : 0U);
          E.StandaloneEligible = true;

          switch (Op) {
          case OP_BFE: {
            const auto* Bfe = IROp->C<IROp_Bfe>();
            E.Aux0 = Bfe->Width;
            E.Aux1 = Bfe->lsb;
            // 32-bit zero-extending Bfe of an SRA register is folded away for free by KillMove.
            if (Bfe->Width == 32 && Bfe->lsb == 0 && ExprTable[C0].ExprKind == ExprEntry::Kind::SRALoad) {
              E.StandaloneEligible = false;
            }
            break;
          }
          case OP_SBFE: {
            const auto* Sbfe = IROp->C<IROp_Sbfe>();
            E.Aux0 = Sbfe->Width;
            E.Aux1 = Sbfe->lsb;
            break;
          }
          case OP_ADDSHIFT:
          case OP_SUBSHIFT:
          case OP_ANDSHIFT:
          case OP_XORSHIFT:
          case OP_XORNSHIFT: {
            const auto* Sh = IROp->C<IROp_AddShift>();
            E.Aux0 = static_cast<uint8_t>(Sh->Shift);
            E.Aux1 = Sh->ShiftAmount;
            break;
          }
          case OP_ORLSHL:
          case OP_ORLSHR:
          case OP_ORNROR: {
            const auto* OrSh = IROp->C<IROp_Orlshl>();
            E.Aux0 = OrSh->BitShift;
            break;
          }
          case OP_VINSGPR: E.Aux0 = IROp->C<IROp_VInsGPR>()->DestIdx; break;
          case OP_VEXTRACTTOGPR: E.Aux0 = IROp->C<IROp_VExtractToGPR>()->Index; break;
          case OP_VDUPELEMENT: E.Aux0 = IROp->C<IROp_VDupElement>()->Index; break;
          case OP_VSHLI: E.Aux0 = IROp->C<IROp_VShlI>()->BitShift; break;
          case OP_VUSHRNI: E.Aux0 = IROp->C<IROp_VUShrNI>()->BitShift; break;
          default: break;
          }

          NodeToExpr[NodeID] = InternExpr(E);
        }
      }
    }

    if (ExprTable.empty()) {
      continue;
    }

    // Step 5: Compute frontier consumer statistics (non-standalone or non-invariant consumers).
    for (uint32_t B : LoopBlocks) {
      const bool IsHeader = (B == HeaderID);
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        const uint32_t UserID = View.GetID(CodeNode).Value;
        const int32_t UserExpr = NodeToExpr[UserID];
        const bool UserIsStandalone = (UserExpr >= 0 && ExprTable[UserExpr].StandaloneEligible);
        if (UserIsStandalone) {
          continue;
        }
        const bool IsStoreReg = (IROp->Op == OP_STOREREGISTER);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID >= OldSSACount) {
            continue;
          }
          const int32_t ArgExpr = NodeToExpr[ArgID];
          if (ArgExpr < 0) {
            continue;
          }
          auto& E = ExprTable[ArgExpr];
          E.HasExternalConsumer = true;
          if (IsHeader) {
            ++E.HeaderUses;
          } else {
            ++E.BodyUses;
          }
          if (!IsStoreReg) {
            ++E.NonStoreRegUses;
          }
        }
      }
    }

    // Step 6: Two-round frontier candidate selection & top-down dynamic register assignment.
    uint32_t AvailGPRMask = static_cast<uint32_t>(((1ULL << Config.NumDynamicGPRs) - 1ULL)) & ~UsedGPRMask;
    uint32_t AvailFPRMask = static_cast<uint32_t>(((1ULL << EffectiveDynamicFPRs) - 1ULL)) & ~UsedFPRMask;
    if (HasPairAllocGPR && Config.NumPairGPRs < 32) {
      // Never touch aligned pair registers [0, NumPairGPRs) when the loop has pair allocs.
      AvailGPRMask &= ~((1U << Config.NumPairGPRs) - 1U);
    }

    auto AllocTopReg = [&](RegClass Class) -> PhysicalRegister {
      if (Class == RegClass::GPR) {
        if (FreeSlotsGPR == 0 || AvailGPRMask == 0) {
          return PhysicalRegister::Invalid();
        }
        const uint32_t TopBit = 31U - static_cast<uint32_t>(std::countl_zero(AvailGPRMask));
        AvailGPRMask &= ~(1U << TopBit);
        --FreeSlotsGPR;
        return PhysicalRegister(RegClass::GPR, static_cast<uint8_t>(TopBit));
      }
      if (Class == RegClass::FPR) {
        if (FreeSlotsFPR == 0 || AvailFPRMask == 0) {
          return PhysicalRegister::Invalid();
        }
        const uint32_t TopBit = 31U - static_cast<uint32_t>(std::countl_zero(AvailFPRMask));
        AvailFPRMask &= ~(1U << TopBit);
        --FreeSlotsFPR;
        return PhysicalRegister(RegClass::FPR, static_cast<uint8_t>(TopBit));
      }
      return PhysicalRegister::Invalid();
    };

    auto ScoreExpr = [&](const ExprEntry& E) -> uint32_t {
      const uint32_t TotalUses = E.HeaderUses + E.BodyUses;
      if (TotalUses == 0 || !E.StandaloneEligible || !E.HasExternalConsumer) {
        return 0;
      }
      if (E.NonStoreRegUses == 0) {
        // Every use is StoreRegister: hoisting replaces Cost insns with a 1-insn mov per use.
        // Only hoist if Cost >= 2 (multi-insn constants, EntrypointOffset, memory/context loads,
        // or multi-op pure chains).
        if (E.Cost < 2) {
          return 0;
        }
      }
      const uint32_t WeightedUses = E.HeaderUses * 2U + E.BodyUses;
      const uint32_t EffectiveCost = (E.NonStoreRegUses == 0) ? (E.Cost - 1U) : E.Cost;
      return EffectiveCost * WeightedUses + (E.Depth > 0 ? 1U : 0U);
    };

    AdmittedExprs.clear();

    auto AdmitFrontierRound = [&]() {
      CandidateIndices.clear();
      for (uint32_t i = 0; i < ExprTable.size(); ++i) {
        const auto& E = ExprTable[i];
        if (!E.Admitted && ScoreExpr(E) > 0) {
          CandidateIndices.push_back(i);
        }
      }
      if (CandidateIndices.empty()) {
        return;
      }

      std::sort(CandidateIndices.begin(), CandidateIndices.end(), [&](uint32_t A, uint32_t B) {
        const uint32_t SA = ScoreExpr(ExprTable[A]);
        const uint32_t SB = ScoreExpr(ExprTable[B]);
        if (SA != SB) {
          return SA > SB;
        }
        if (ExprTable[A].Depth != ExprTable[B].Depth) {
          return ExprTable[A].Depth > ExprTable[B].Depth;
        }
        return A < B;
      });

      auto RemainingSlotsForClass = [&](RegClass Class) -> uint32_t {
        if (Class == RegClass::GPR) {
          return std::min(FreeSlotsGPR, static_cast<uint32_t>(std::popcount(AvailGPRMask)));
        }
        if (Class == RegClass::FPR) {
          return std::min(FreeSlotsFPR, static_cast<uint32_t>(std::popcount(AvailFPRMask)));
        }
        return 0U;
      };

      for (size_t Pos = 0; Pos < CandidateIndices.size(); ++Pos) {
        const uint32_t Idx = CandidateIndices[Pos];
        auto& E = ExprTable[Idx];
        if (E.Admitted) {
          continue;
        }
        if (RemainingSlotsForClass(E.Class) == 1U) {
          // Before spending the final slot of E.Class on a single frontier expression, check
          // whether a non-trivial shared child of the same register class (e.g. a shared
          // EntrypointOffset RIP anchor beneath >= 2 remaining unadmitted ReadOnlyLoadMems)
          // would otherwise be forced back inside the loop across remaining unhoisted loads.
          int32_t BestSharedChild = -1;
          uint32_t BestSharedBenefit = 0;
          auto CheckSharedChild = [&](int32_t ChildIdx) {
            if (ChildIdx < 0) {
              return;
            }
            const auto& C = ExprTable[ChildIdx];
            if (C.Admitted || !C.StandaloneEligible || C.Class != E.Class || C.Cost < 2) {
              return;
            }
            uint32_t SharedParents = 0;
            uint32_t SharedHeaderParents = 0;
            uint32_t SharedBodyParents = 0;
            for (size_t j = Pos; j < CandidateIndices.size(); ++j) {
              const auto& P = ExprTable[CandidateIndices[j]];
              if (P.Admitted || P.Class != E.Class) {
                continue;
              }
              if (P.Child0 == ChildIdx || P.Child1 == ChildIdx || P.Child2 == ChildIdx) {
                ++SharedParents;
                if (P.HeaderUses > 0) {
                  ++SharedHeaderParents;
                }
                if (P.BodyUses > 0) {
                  ++SharedBodyParents;
                }
              }
            }
            if (SharedParents < 2U) {
              return;
            }
            const uint32_t CBlocksWeighted = (SharedHeaderParents > 0 ? 2U : 0U) + SharedBodyParents;
            const uint32_t Benefit = C.Cost * CBlocksWeighted;
            if (Benefit > BestSharedBenefit) {
              BestSharedBenefit = Benefit;
              BestSharedChild = ChildIdx;
            }
          };
          for (size_t j = Pos; j < CandidateIndices.size(); ++j) {
            const auto& P = ExprTable[CandidateIndices[j]];
            if (P.Admitted || P.Class != E.Class) {
              continue;
            }
            CheckSharedChild(P.Child0);
            CheckSharedChild(P.Child1);
            CheckSharedChild(P.Child2);
          }
          if (BestSharedChild >= 0) {
            const uint32_t EWeightedUses = E.HeaderUses * 2U + E.BodyUses;
            const uint32_t EOwnInsts = (E.ExprKind == ExprEntry::Kind::ReadOnlyLoadMem || E.ExprKind == ExprEntry::Kind::ReadOnlyLoadMemSigned) ?
                                         1U :
                                         (E.Cost > ExprTable[BestSharedChild].Cost ? (E.Cost - ExprTable[BestSharedChild].Cost) : 1U);
            if (BestSharedBenefit >= EOwnInsts * EWeightedUses) {
              auto& C = ExprTable[BestSharedChild];
              const PhysicalRegister Reg = AllocTopReg(C.Class);
              if (!Reg.IsInvalid()) {
                C.Admitted = true;
                C.AssignedReg = Reg;
                AdmittedExprs.push_back(static_cast<uint32_t>(BestSharedChild));
                continue;
              }
            }
          }
        }
        const PhysicalRegister Reg = AllocTopReg(E.Class);
        if (!Reg.IsInvalid()) {
          E.Admitted = true;
          E.AssignedReg = Reg;
          AdmittedExprs.push_back(Idx);
        }
      }
    };

    AdmitFrontierRound();

    // Fallback round: if a standalone frontier expression was rejected (e.g. class budget full),
    // expose its invariant children (e.g. EntrypointOffset beneath an unadmitted FPR LoadMem).
    bool ExposedChild = false;
    for (size_t i = ExprTable.size(); i-- > 0;) {
      const auto& E = ExprTable[i];
      if (!E.StandaloneEligible || !E.HasExternalConsumer || E.Admitted) {
        continue;
      }
      auto ExposeChild = [&](int32_t ChildIdx) {
        if (ChildIdx < 0) {
          return;
        }
        auto& C = ExprTable[ChildIdx];
        if (C.Admitted) {
          return;
        }
        C.HasExternalConsumer = true;
        C.HeaderUses += E.HeaderUses;
        C.BodyUses += E.BodyUses;
        C.NonStoreRegUses += E.HeaderUses + E.BodyUses;
        if (C.StandaloneEligible) {
          ExposedChild = true;
        }
      };
      ExposeChild(E.Child0);
      ExposeChild(E.Child1);
      ExposeChild(E.Child2);
    }
    if (ExposedChild) {
      AdmitFrontierRound();
    }

    if (AdmittedExprs.empty()) {
      continue;
    }

    // Step 7: Select or synthesize a dedicated loop preheader.
    // Reuse a single outside predecessor directly only when it unconditionally jumps to Header,
    // has no prior reserved/pre-pinned registers, and has no 0-use register-allocating dest ops.
    uint32_t PreheaderID = ~0U;
    OrderedNode* PreheaderTerminator = nullptr;

    auto CanReusePreheader = [&](uint32_t PredID) -> bool {
      if (OutsidePreds.size() != 1 || PredID >= BlockCount || BlockNodes[PredID] == nullptr || BlockTerminators[PredID] == nullptr) {
        return false;
      }
      if (BlockReservedRegs[PredID] != 0ULL || BlockPrePinnedOutMask[PredID] != 0ULL) {
        return false;
      }
      const auto* PredBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[PredID]);
      const auto* HeaderBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[HeaderID]);
      if (PredBlockOp->NumPinnedFPRs != HeaderBlockOp->NumPinnedFPRs ||
          (PredBlockOp->PinnedFPRSlots != 0 && PredBlockOp->PinnedFPRSlots != HeaderBlockOp->PinnedFPRSlots)) {
        return false;
      }
      const auto* TermOp = View.GetOp<IROp_Header>(BlockTerminators[PredID]);
      if (TermOp->Op != OP_JUMP) {
        return false;
      }
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[PredID])) {
        if (IR::GetHasDest(IROp->Op) && PhysicalRegister(CodeNode).IsInvalid() && CodeNode->GetUses() == 0) {
          return false;
        }
      }
      return true;
    };

    if (CanReusePreheader(OutsidePreds[0])) {
      PreheaderID = OutsidePreds[0];
      PreheaderTerminator = BlockTerminators[PreheaderID];
    } else {
      // Create a fresh preheader block. If there is a single outside CondJump predecessor whose
      // fallthrough (FalseBlock) is Header immediately following it in block order, insert the
      // preheader between Pred and Header to preserve zero-branch fallthrough.
      OrderedNode* InsertAfterNode = LastBlockNode;
      if (OutsidePreds.size() == 1) {
        const uint32_t PredID = OutsidePreds[0];
        if (PredID < BlockCount && BlockTerminators[PredID] != nullptr) {
          const auto* TermOp = View.GetOp<IROp_Header>(BlockTerminators[PredID]);
          if (TermOp->Op == OP_CONDJUMP) {
            const auto* CJ = TermOp->C<IROp_CondJump>();
            const uint32_t FalseID = View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID;
            if (FalseID == HeaderID && BlockOrder[HeaderID] == BlockOrder[PredID] + 1U) {
              InsertAfterNode = BlockNodes[PredID];
            }
          }
        }
      }

      auto NewBlock = IREmit->CreateNewCodeBlockAfter(InsertAfterNode);
      const auto* HeaderBlockOp = View.GetOp<IROp_CodeBlock>(BlockNodes[HeaderID]);
      NewBlock.first->GuestEntryOffset = HeaderBlockOp->GuestEntryOffset;
      NewBlock.first->NumPinnedFPRs = HeaderBlockOp->NumPinnedFPRs;
      NewBlock.first->PinnedFPRSlots = HeaderBlockOp->PinnedFPRSlots;
      PreheaderID = NewBlock.first->ID;

      // Update LastBlockNode if we appended at the end.
      if (InsertAfterNode == LastBlockNode) {
        LastBlockNode = NewBlock.Node;
      }

      // Emit unconditional Jump(Header) inside NewBlock.
      auto OldCursor = IREmit->GetWriteCursor();
      IREmit->SetWriteCursor(IREmit->UnwrapNode(NewBlock.first->Begin));
      auto Jump = IREmit->_Jump(BlockNodes[HeaderID]);
      PreheaderTerminator = Jump.Node;
      IREmit->SetWriteCursor(OldCursor);

      View = IREmit->ViewIR();

      // Redirect every outside predecessor's edge to HeaderID -> NewBlock.
      for (uint32_t PredID : OutsidePreds) {
        OrderedNode* PredTerm = BlockTerminators[PredID];
        if (PredTerm == nullptr) {
          continue;
        }
        auto* TermOp = View.GetOp<IROp_Header>(PredTerm);
        if (TermOp->Op == OP_JUMP) {
          auto* JumpOp = TermOp->CW<IROp_Jump>();
          if (View.GetOp<IROp_CodeBlock>(JumpOp->TargetBlock)->ID == HeaderID) {
            IREmit->SetJumpTarget(JumpOp, NewBlock.Node);
          }
        } else if (TermOp->Op == OP_CONDJUMP) {
          auto* CJ = TermOp->CW<IROp_CondJump>();
          if (View.GetOp<IROp_CodeBlock>(CJ->TrueBlock)->ID == HeaderID) {
            IREmit->SetTrueJumpTarget(CJ, NewBlock.Node);
          }
          if (View.GetOp<IROp_CodeBlock>(CJ->FalseBlock)->ID == HeaderID) {
            IREmit->SetFalseJumpTarget(CJ, NewBlock.Node);
          }
        } else if (TermOp->Op == OP_SWITCHJUMP) {
          auto* SwitchOp = TermOp->CW<IROp_SwitchJump>();
          const auto Targets = View.GetSwitchJumpTargets(SwitchOp);
          for (uint16_t i = 0; i < SwitchOp->Count; ++i) {
            if (!Targets[i].IsInvalid() && View.GetOp<IROp_CodeBlock>(Targets[i])->ID == HeaderID) {
              IREmit->SetSwitchJumpTarget(SwitchOp, i, NewBlock.Node);
            }
          }
          if (!SwitchOp->FallbackBlock.IsInvalid() && View.GetOp<IROp_CodeBlock>(SwitchOp->FallbackBlock)->ID == HeaderID) {
            IREmit->SetSwitchJumpFallbackTarget(SwitchOp, NewBlock.Node);
          }
        }
      }

      if (BlockReservedRegs.size() <= PreheaderID) {
        BlockReservedRegs.resize(PreheaderID + 1, 0ULL);
        BlockPrePinnedOutMask.resize(PreheaderID + 1, 0ULL);
      }
      CFGDirty = true;
    }

    // Step 8: Emit admitted expressions (and any invariant dependencies) in Preheader right before PreheaderTerminator.
    auto SavedCursor = IREmit->GetWriteCursor();
    IREmit->SetWriteCursorBefore(PreheaderTerminator);

    auto CleanupUnusedTempConst = [&](int32_t ChildIdx, OrderedNode* ChildRef) {
      if (ChildIdx < 0 || !ChildRef) {
        return;
      }
      auto& Child = ExprTable[ChildIdx];
      if (!Child.Admitted && Child.ExprKind == ExprEntry::Kind::Constant && ChildRef->GetUses() == 0) {
        IREmit->Remove(ChildRef);
        Child.EmittedRef = nullptr;
      }
    };

    auto EmitExpr = [&](auto& Self, uint32_t Idx) -> OrderedNode* {
      auto& E = ExprTable[Idx];
      if (E.EmittedRef != nullptr) {
        return E.EmittedRef;
      }

      OrderedNode* C0 = (E.Child0 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child0)) : nullptr;
      OrderedNode* C1 = (E.Child1 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child1)) : nullptr;
      OrderedNode* C2 = (E.Child2 >= 0) ? Self(Self, static_cast<uint32_t>(E.Child2)) : nullptr;

      OrderedNode* Result = nullptr;

      switch (E.ExprKind) {
      case ExprEntry::Kind::InlineConst: Result = IREmit->_InlineConstant(static_cast<int64_t>(E.Imm0)).Node; break;
      case ExprEntry::Kind::SRALoad: {
        auto Pair = IREmit->_LoadRegister(static_cast<uint32_t>(E.Imm0), E.Class, E.Size);
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::EntrypointOffset: {
        auto Pair = IREmit->_EntrypointOffset(E.Size, static_cast<int64_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::Constant: {
        auto Pair = IREmit->_Constant(static_cast<int64_t>(E.Imm0), ConstPad::NoPad, static_cast<int32_t>(static_cast<uint32_t>(E.Imm1)));
        Pair.first->Header.Size = E.Size;
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::VectorImm: {
        auto Pair = IREmit->_VectorImm(E.Size, E.ElementSize, static_cast<uint8_t>(E.Imm0), E.Aux0, E.Aux1 != 0);
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::NamedVectorConst: {
        auto Pair = IREmit->_LoadNamedVectorConstant(E.Size, static_cast<NamedVectorConstant>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::NamedVectorIndexedConst: {
        auto Pair = IREmit->_LoadNamedVectorIndexedConstant(E.Size, static_cast<IndexNamedVectorConstant>(E.Imm0), static_cast<uint32_t>(E.Imm1));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::LoadContext: {
        auto Pair = IREmit->_LoadContext(E.Size, E.Class, static_cast<uint32_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        break;
      }
      case ExprEntry::Kind::ReadOnlyLoadMem: {
        auto Pair = IREmit->_LoadMem(E.Class, E.Size, C0, C1 ? C1 : IREmit->Invalid(), static_cast<OpSize>(E.Aux0),
                                     static_cast<MemOffsetType>(E.Aux1), static_cast<uint8_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::ReadOnlyLoadMemSigned: {
        auto Pair = IREmit->_LoadMemSigned(E.Size, static_cast<OpSize>(E.Imm1), C0, C1 ? C1 : IREmit->Invalid(),
                                           static_cast<OpSize>(E.Aux0), static_cast<MemOffsetType>(E.Aux1), static_cast<uint8_t>(E.Imm0));
        Pair.first->Header.ElementSize = E.ElementSize;
        Result = Pair.Node;
        RecordEmittedROPages(E.ROGuestAddr, E.ROByteSize, E.ROSameImageSection);
        break;
      }
      case ExprEntry::Kind::PureOp: {
        switch (E.Op) {
        case OP_ADD: Result = IREmit->_Add(E.Size, C0, C1).Node; break;
        case OP_SUB: Result = IREmit->_Sub(E.Size, C0, C1).Node; break;
        case OP_AND: Result = IREmit->_And(E.Size, C0, C1).Node; break;
        case OP_OR: Result = IREmit->_Or(E.Size, C0, C1).Node; break;
        case OP_XOR: Result = IREmit->_Xor(E.Size, C0, C1).Node; break;
        case OP_ANDN: Result = IREmit->_Andn(E.Size, C0, C1).Node; break;
        case OP_LSHL: Result = IREmit->_Lshl(E.Size, C0, C1).Node; break;
        case OP_LSHR: Result = IREmit->_Lshr(E.Size, C0, C1).Node; break;
        case OP_ASHR: Result = IREmit->_Ashr(E.Size, C0, C1).Node; break;
        case OP_ROR: Result = IREmit->_Ror(E.Size, C0, C1).Node; break;
        case OP_MUL: Result = IREmit->_Mul(E.Size, C0, C1).Node; break;
        case OP_UMUL: Result = IREmit->_UMul(E.Size, C0, C1).Node; break;
        case OP_SMULL: Result = IREmit->_SMull(C0, C1).Node; break;
        case OP_UMULL: Result = IREmit->_UMull(C0, C1).Node; break;
        case OP_MULADD: Result = IREmit->_MulAdd(E.Size, C0, C1, C2).Node; break;
        case OP_MULSUB: Result = IREmit->_MulSub(E.Size, C0, C1, C2).Node; break;
        case OP_SMULADDL: Result = IREmit->_SMulAddL(C0, C1, C2).Node; break;
        case OP_SMULSUBL: Result = IREmit->_SMulSubL(C0, C1, C2).Node; break;
        case OP_UMULADDL: Result = IREmit->_UMulAddL(C0, C1, C2).Node; break;
        case OP_UMULSUBL: Result = IREmit->_UMulSubL(C0, C1, C2).Node; break;
        case OP_NEG: Result = IREmit->_Neg(E.Size, C0, CondClass::AL).Node; break;
        case OP_NOT: Result = IREmit->_Not(E.Size, C0).Node; break;
        case OP_BFE: Result = IREmit->_Bfe(E.Size, E.Aux0, E.Aux1, C0).Node; break;
        case OP_SBFE: Result = IREmit->_Sbfe(E.Size, E.Aux0, E.Aux1, C0).Node; break;
        case OP_ADDSHIFT: Result = IREmit->_AddShift(E.Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_SUBSHIFT: Result = IREmit->_SubShift(E.Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_ANDSHIFT: Result = IREmit->_AndShift(E.Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_XORSHIFT: Result = IREmit->_XorShift(E.Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_XORNSHIFT: Result = IREmit->_XornShift(E.Size, C0, C1, static_cast<ShiftType>(E.Aux0), E.Aux1).Node; break;
        case OP_ORLSHL: Result = IREmit->_Orlshl(E.Size, C0, C1, E.Aux0).Node; break;
        case OP_ORLSHR: Result = IREmit->_Orlshr(E.Size, C0, C1, E.Aux0).Node; break;
        case OP_ORNROR: Result = IREmit->_Ornror(E.Size, C0, C1, E.Aux0).Node; break;
        case OP_VDUPFROMGPR: Result = IREmit->_VDupFromGPR(E.Size, E.ElementSize, C0).Node; break;
        case OP_VCASTFROMGPR: Result = IREmit->_VCastFromGPR(E.Size, E.ElementSize, C0).Node; break;
        case OP_VLOADTWOGPRS: Result = IREmit->_VLoadTwoGPRs(C0, C1).Node; break;
        case OP_VINSGPR: Result = IREmit->_VInsGPR(E.Size, E.ElementSize, E.Aux0, C0, C1).Node; break;
        case OP_VEXTRACTTOGPR: Result = IREmit->_VExtractToGPR(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VDUPELEMENT: Result = IREmit->_VDupElement(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VAND: Result = IREmit->_VAnd(E.Size, C0, C1).Node; break;
        case OP_VOR: Result = IREmit->_VOr(E.Size, C0, C1).Node; break;
        case OP_VXOR: Result = IREmit->_VXor(E.Size, C0, C1).Node; break;
        case OP_VANDN: Result = IREmit->_VAndn(E.Size, C0, C1).Node; break;
        case OP_VORN: Result = IREmit->_VOrn(E.Size, C0, C1).Node; break;
        case OP_VNOT: Result = IREmit->_VNot(E.Size, C0).Node; break;
        case OP_VBSL: Result = IREmit->_VBSL(E.Size, C0, C1, C2).Node; break;
        case OP_VMLA: Result = IREmit->_VMLA(E.ElementSize, C0, C1, C2).Node; break;
        case OP_ABS: Result = IREmit->_Abs(E.Size, C0).Node; break;
        case OP_UMIN: Result = IREmit->_UMin(E.Size, C0, C1).Node; break;
        case OP_VCMPEQZ: Result = IREmit->_VCMPEQZ(E.Size, E.ElementSize, C0).Node; break;
        case OP_VCMPEQ: Result = IREmit->_VCMPEQ(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VCMPGT: Result = IREmit->_VCMPGT(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VCMPLTZ: Result = IREmit->_VCMPLTZ(E.Size, E.ElementSize, C0).Node; break;
        case OP_VSHLI: Result = IREmit->_VShlI(E.Size, E.ElementSize, C0, E.Aux0).Node; break;
        case OP_VUSHRNI: Result = IREmit->_VUShrNI(E.Size, E.ElementSize << 1, C0, E.Aux0).Node; break;
        case OP_VZIP: Result = IREmit->_VZip(E.Size, E.ElementSize, C0, C1).Node; break;
        case OP_VSXTL: Result = IREmit->_VSXTL(E.Size, E.ElementSize >> 1, C0).Node; break;
        default: LOGMAN_MSG_A_FMT("Unhandled pure LICM op {}", IR::GetName(E.Op)); break;
        }
        break;
      }
      }

      CleanupUnusedTempConst(E.Child0, C0);
      CleanupUnusedTempConst(E.Child1, C1);
      CleanupUnusedTempConst(E.Child2, C2);

      E.EmittedRef = Result;

      if (Result != nullptr && E.ExprKind != ExprEntry::Kind::InlineConst) {
        const uint32_t NewID = IREmit->ViewIR().GetID(Result).Value;
        if (PrePinnedDefs.size() <= NewID) {
          PrePinnedDefs.resize(NewID + 1, 0);
        }
        if (E.Admitted) {
          Result->Reg = E.AssignedReg.Raw;
          Result->CurrentReg = E.AssignedReg.Raw;
          Result->FoundLastUse = 1;
          PrePinnedDefs[NewID] = 1;
          BlockPrePinnedOutMask[PreheaderID] |= GetRegBit(E.AssignedReg);
        } else {
          PrePinnedDefs[NewID] = 2;
        }
      }

      return Result;
    };

    for (uint32_t Idx : AdmittedExprs) {
      EmitExpr(EmitExpr, Idx);
    }
    IREmit->SetWriteCursor(SavedCursor);

    // Step 9: Rewrite loop uses to canonical pre-pinned defs and worklist-DCE dead ops in each loop block.
    View = IREmit->ViewIR();
    RemovedMark.assign(OldSSACount, 0);

    for (uint32_t B : LoopBlocks) {
      BlockOps.clear();
      for (auto [CodeNode, IROp] : View.GetCode(BlockNodes[B])) {
        BlockOps.push_back(CodeNode);
      }

      for (OrderedNode* CodeNode : BlockOps) {
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount && NodeToExpr[NodeID] >= 0 && ExprTable[NodeToExpr[NodeID]].Admitted) {
          continue;
        }
        const auto* IROp = View.GetOp<IROp_Header>(CodeNode);
        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int s = 0; s < NumArgs; ++s) {
          const auto Arg = IROp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < OldSSACount && NodeToExpr[ArgID] >= 0 && ExprTable[NodeToExpr[ArgID]].Admitted) {
            IREmit->ReplaceNodeArgument(CodeNode, static_cast<uint8_t>(s), ExprTable[NodeToExpr[ArgID]].EmittedRef);
          }
        }
      }

      // Seed DeadWorklist in reverse order so consumers are deleted before their producers.
      DeadWorklist.clear();
      for (size_t idx = BlockOps.size(); idx-- > 0;) {
        OrderedNode* CodeNode = BlockOps[idx];
        const uint32_t NodeID = View.GetID(CodeNode).Value;
        if (NodeID < OldSSACount && NodeToExpr[NodeID] >= 0 && ExprTable[NodeToExpr[NodeID]].Admitted) {
          DeadWorklist.push_back(CodeNode);
        }
      }

      while (!DeadWorklist.empty()) {
        OrderedNode* DeadNode = DeadWorklist.back();
        DeadWorklist.pop_back();

        const uint32_t DeadID = View.GetID(DeadNode).Value;
        if (DeadID >= OldSSACount || RemovedMark[DeadID] || DeadNode->GetUses() != 0) {
          continue;
        }

        // Snapshot operand nodes before Remove decrements their use counts.
        const auto* DeadOp = View.GetOp<IROp_Header>(DeadNode);
        const int NumArgs = IR::GetRAArgs(DeadOp->Op);
        OrderedNode* SavedArgs[4] {};
        uint8_t HadUses[4] {};
        int SavedCount = 0;
        for (int s = 0; s < NumArgs && s < 4; ++s) {
          const auto Arg = DeadOp->Args[s];
          if (!IsValidDynamicArg(View, Arg)) {
            continue;
          }
          const uint32_t ArgID = Arg.ID().Value;
          if (ArgID < OldSSACount && NodeToExpr[ArgID] >= 0 && ExprTable[NodeToExpr[ArgID]].ExprKind != ExprEntry::Kind::InlineConst &&
              !RemovedMark[ArgID]) {
            OrderedNode* ArgNode = View.GetNode(Arg);
            SavedArgs[SavedCount] = ArgNode;
            HadUses[SavedCount] = ArgNode->GetUses() > 0 ? 1 : 0;
            ++SavedCount;
          }
        }

        RemovedMark[DeadID] = 1;
        IREmit->Remove(DeadNode);

        for (int s = 0; s < SavedCount; ++s) {
          if (HadUses[s] && SavedArgs[s]->GetUses() == 0) {
            const uint32_t ArgID = View.GetID(SavedArgs[s]).Value;
            if (!RemovedMark[ArgID]) {
              DeadWorklist.push_back(SavedArgs[s]);
            }
          }
        }
      }
    }

    // Step 10: Record per-block reserved masks and pinned register bindings for every block in this loop.
    uint64_t LoopPinnedMask = 0ULL;
    for (uint32_t Idx : AdmittedExprs) {
      LoopPinnedMask |= GetRegBit(ExprTable[Idx].AssignedReg);
    }

    for (uint32_t B : LoopBlocks) {
      BlockReservedRegs[B] |= LoopPinnedMask;
      for (uint32_t Idx : AdmittedExprs) {
        RawBlockPins.push_back({B, {ExprTable[Idx].AssignedReg, ExprTable[Idx].EmittedRef}});
      }
    }

    AnyHoisted = true;
  }

  if (!AnyHoisted) {
    return false;
  }

  // Pack RawBlockPins into O(1)-indexed BlockPinSpans + PinnedEntries.
  const uint32_t FinalBlockCount = IREmit->ViewIR().GetHeader()->BlockCount;
  if (BlockReservedRegs.size() < FinalBlockCount) {
    BlockReservedRegs.resize(FinalBlockCount, 0ULL);
  }
  BlockPinSpans.assign(FinalBlockCount, BlockPinSpan {});
  TempBlockPinCounts.assign(FinalBlockCount, 0U);

  for (const auto& P : RawBlockPins) {
    if (P.BlockID < FinalBlockCount) {
      ++TempBlockPinCounts[P.BlockID];
    }
  }

  uint32_t RunningOffset = 0;
  for (uint32_t B = 0; B < FinalBlockCount; ++B) {
    BlockPinSpans[B].Offset = RunningOffset;
    BlockPinSpans[B].Count = TempBlockPinCounts[B];
    RunningOffset += TempBlockPinCounts[B];
    TempBlockPinCounts[B] = BlockPinSpans[B].Offset;
  }

  PinnedEntries.resize(RunningOffset);
  for (const auto& P : RawBlockPins) {
    if (P.BlockID < FinalBlockCount) {
      PinnedEntries[TempBlockPinCounts[P.BlockID]++] = P.Entry;
    }
  }

  return true;
}

} // namespace FEXCore::IR
