// SPDX-License-Identifier: MIT
#pragma once

#include "Interface/Core/Frontend.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/Core/Addressing.h"
#include "Interface/Context/Context.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/MathUtils.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fmt/format.h>
#include <optional>
#include <span>
#include <stddef.h>
#include <utility>

namespace FEXCore::IR {
enum class VectorCompareType {
  // SSE comparisons.
  EQ_OQ = 0,
  LT_OS = 1,
  LE_OS = 2,
  UNORD_Q = 3,
  NEQ_UQ = 4,
  NLT_US = 5,
  NLE_US = 6,
  ORD_Q = 7,
  // AVX-only comparisons.
  EQ_UQ = 8,
  NGE_US = 9,
  NGT_US = 10,
  FALSE_OQ = 11,
  NEQ_OQ = 12,
  GE_OS = 13,
  GT_OS = 14,
  TRUE_UQ = 15,
  EQ_OS = 16,
  LT_OQ = 17,
  LE_OQ = 18,
  UNORD_S = 19,
  NEQ_US = 20,
  NLT_UQ = 21,
  NLE_UQ = 22,
  ORD_S = 23,
  EQ_US = 24,
  NGE_UQ = 25,
  NGT_UQ = 26,
  FALSE_OS = 27,
  NEQ_OS = 28,
  GE_OQ = 29,
  GT_OQ = 30,
  TRUE_US = 31,
};

enum class MemoryAccessType {
  // Choose TSO or Non-TSO depending on access type
  DEFAULT,
  // TSO access behaviour
  TSO,
  // Non-TSO access behaviour
  NONTSO,
  // Non-temporal streaming
  STREAM,
};

enum class BTAction {
  BTNone,
  BTClear,
  BTSet,
  BTComplement,
};

enum class ForceTSOMode {
  NoOverride,
  ForceDisabled,
  ForceEnabled,
};

struct LoadSourceOptions {
  // Alignment of the load in bytes. iInvalid signifies opsize aligned.
  IR::OpSize Align = OpSize::iInvalid;

  // Whether or not to load the data if a memory access occurs.
  // If set to false, then the address that would have been loaded from
  // will be returned instead.
  //
  // Note: If returning the address, make sure to apply the segment offset
  //       after with AppendSegmentOffset().
  //
  bool LoadData = true;

  // Use to force a load even if the underlying type isn't loadable.
  bool ForceLoad = false;

  // Specifies the access type of the load.
  MemoryAccessType AccessType = MemoryAccessType::DEFAULT;

  // Whether or not a zero extend should clear the upper bits
  // in the register (e.g. an 8-bit load would clear the upper 24 bits
  // or 56 bits depending on the operating mode).
  // If true, no zero-extension occurs.
  bool AllowUpperGarbage = false;
};

struct DispatchTableEntry {
  uint16_t Op;
  uint8_t Count;
  X86Tables::OpDispatchPtr Ptr;
};

class OpDispatchBuilder final : public IREmitter {
  friend struct OpDispatchCacheTestAccess;

public:
  Ref GetNewJumpBlock(uint64_t RIP) {
    auto it = JumpTargets.find(RIP);
    LOGMAN_THROW_A_FMT(it != JumpTargets.end(), "Couldn't find block generated for 0x{:x}", RIP);
    return it->second.BlockEntry;
  }

  void SetNewBlockIfChanged(uint64_t RIP) {
    auto it = JumpTargets.find(RIP);
    if (it == JumpTargets.end()) {
      return;
    }

    it->second.HaveEmitted = true;

    if (CurrentCodeBlock->Wrapped(DualListData.ListBegin()).ID() == it->second.BlockEntry->Wrapped(DualListData.ListBegin()).ID()) {
      return;
    }

    // We have hit a RIP that is a jump target
    // Thus we need to end up in a new block
    SetCurrentCodeBlock(it->second.BlockEntry);
  }

  void StartNewBlock() {
    // If we loaded flags but didn't change them, invalidate the cached copy and move on.
    // Changes get stored out by CalculateDeferredFlags.
    DropLazyPFAF();
    CachedNZCV = nullptr;
    CFInverted = CFInvertedABI;
    FloatCompareRAX = nullptr;
    FloatCompareAH = nullptr;

    FlushRegisterCache();
    if (GuestInstruction.Mark != InstructionMark::NoInstruction) {
      GuestInstruction.Mark = InstructionMark::None;
    }

    // Start block in X87 state.
    // This is important to ensure that blocks always start with the same state independently of predecessors
    // which allows independent compilation of blocks.
    // Starting in the X87 state is better than starting in MMX state because
    // MMX state is more work to initialize.
    MMXState = MMXState_X87;

    // New block needs to reset segment telemetry.
    SegmentsNeedReadCheck = ~0U;

    // Need to clear any named constants that were cached.
    ClearCachedNamedConstants();

    CurrentBlockSwitchTable = nullptr;
    CapturedSwitchIndex = nullptr;
    CapturedSwitchBase = nullptr;
    CapturedSwitchBlock = nullptr;
    HasBlockDevirtualizedBranch = false;
    BlockDevirtualizedPC = 0;
    BlockDevirtualizedTarget = 0;
  }

  // The guest instructions of the block that is dispatched next, for decisions that depend on what follows.
  void SetGuestBlock(std::span<const X86Tables::DecodedInst> Instructions) {
    GuestBlock = Instructions;
  }

  void SetBlockSwitchTable(const FEXCore::Frontend::Decoder::SwitchJumpTable* Table) {
    CurrentBlockSwitchTable = Table;
    CapturedSwitchIndex = nullptr;
    CapturedSwitchBase = nullptr;
    CapturedSwitchBlock = nullptr;
  }

  void SetBlockDevirtualizedBranch(uint64_t BranchPC, uint64_t TargetRIP) {
    HasBlockDevirtualizedBranch = true;
    BlockDevirtualizedPC = BranchPC;
    BlockDevirtualizedTarget = TargetRIP;
  }

  void ClearBlockDevirtualizedBranch() {
    HasBlockDevirtualizedBranch = false;
    BlockDevirtualizedPC = 0;
    BlockDevirtualizedTarget = 0;
  }

  void CaptureSwitchOperands() {
    if (!CurrentBlockSwitchTable) {
      return;
    }
    if (CurrentBlockSwitchTable->IndexOverwrittenBeforeJmp) {
      CapturedSwitchIndex = LoadGPRRegister(CurrentBlockSwitchTable->IndexReg);
      CapturedSwitchBlock = CurrentCodeBlock;
    }
    if (CurrentBlockSwitchTable->GuardBaseReg != FEXCore::X86State::REG_INVALID && CurrentBlockSwitchTable->BaseOverwrittenBeforeJmp) {
      CapturedSwitchBase = LoadGPRRegister(CurrentBlockSwitchTable->GuardBaseReg);
      CapturedSwitchBlock = CurrentCodeBlock;
    }
  }

  IRPair<IROp_Jump> Jump() {
    FlushRegisterCache();
    return _Jump();
  }
  IRPair<IROp_Jump> Jump(Ref _TargetBlock) {
    FlushRegisterCache();
    return _Jump(_TargetBlock);
  }
  IRPair<IROp_CondJump> CondJump(Ref _Cmp1, Ref _Cmp2, Ref _TrueBlock, Ref _FalseBlock, CondClass _Cond = CondClass::NEQ,
                                 IR::OpSize _CompareSize = OpSize::iInvalid) {
    FlushRegisterCache();
    return _CondJump(_Cmp1, _Cmp2, _TrueBlock, _FalseBlock, _Cond, _CompareSize);
  }
  IRPair<IROp_CondJump> CondJump(Ref ssa0, CondClass cond = CondClass::NEQ) {
    FlushRegisterCache();
    return _CondJump(ssa0, cond);
  }
  IRPair<IROp_CondJump> CondJump(Ref ssa0, Ref ssa1, Ref ssa2, CondClass cond = CondClass::NEQ) {
    FlushRegisterCache();
    return _CondJump(ssa0, ssa1, ssa2, cond);
  }
  IRPair<IROp_CondJump> CondJumpNZCV(CondClass Cond) {
    FlushRegisterCache();
    return _CondJump(InvalidNode, InvalidNode, InvalidNode, InvalidNode, Cond, OpSize::iInvalid, true);
  }
  IRPair<IROp_CondJump> CondJumpBit(Ref Src, unsigned Bit, bool Set) {
    FlushRegisterCache();
    auto InlineConst = _InlineConstant(Bit);
    auto Cond = Set ? CondClass::TSTNZ : CondClass::TSTZ;
    return _CondJump(Src, InlineConst, InvalidNode, InvalidNode, Cond, OpSize::iInvalid, false);
  }
  IRPair<IROp_SwitchJump> SwitchJump(IR::OpSize Size, Ref Index, Ref FallbackBlock, uint32_t TableOffset, uint16_t Count) {
    FlushRegisterCache();
    return _SwitchJump(Size, Index, FallbackBlock, TableOffset, Count);
  }
  IRPair<IROp_ExitFunction> ExitFunction(Ref NewRIP, BranchHint Hint = BranchHint::None) {
    FlushRegisterCache();
    return _ExitFunction(GetOpSize(NewRIP), NewRIP, Hint, InvalidNode, InvalidNode);
  }
  IRPair<IROp_ExitFunction> ExitFunction(Ref NewRIP, BranchHint Hint, Ref CallReturnAddress, Ref CallReturnBlock,
                                         uint64_t PatchSiteAddress = 0, uint64_t PatchSiteSize = 0) {
    FlushRegisterCache();
    return _ExitFunction(GetOpSize(NewRIP), NewRIP, Hint, CallReturnAddress, CallReturnBlock, PatchSiteAddress, PatchSiteSize);
  }
  IRPair<IROp_Break> Break(BreakDefinition Reason, Ref RelocatedPC = nullptr) {
    FlushRegisterCache();
    if (!RelocatedPC) {
      RelocatedPC = Constant(0);
    }
    return _Break(Reason, RelocatedPC);
  }
  IRPair<IROp_Thunk> Thunk(Ref ArgPtr, SHA256Sum ThunkNameHash) {
    FlushRegisterCache();
    return _Thunk(ArgPtr, ThunkNameHash);
  }

  [[gnu::always_inline]] void FinishNonLastOp() {
    ++RegCache.Index;
    BlockSetRIP = false;
  }

  bool FinishOp(uint64_t NextRIP, bool LastOp) {
    ++RegCache.Index;

    // If we are switching to a new block and this current block has yet to set a RIP
    // Then we need to insert an unconditional jump from the current block to the one we are going to
    // This happens most frequently when an instruction jumps backwards to another location
    // eg:
    //
    //  nop dword [rax], eax
    // .label:
    //  rdi, 0x8
    //  cmp qword [rdi-8], 0
    //  jne .label
    if (LastOp && !BlockSetRIP) {
      auto it = JumpTargets.find(NextRIP);
      if (it == JumpTargets.end()) {

        const auto GPRSize = GetGPROpSize();
        // If we don't have a jump target to a new block then we have to leave
        // Set the RIP to the next instruction and leave
        ExitFunction(_InlineEntrypointOffset(GPRSize, NextRIP - Entry));
      } else if (it != JumpTargets.end()) {
        Jump(it->second.BlockEntry);
        return true;
      }
    }

    BlockSetRIP = false;

    return false;
  }

  void EmitInlinedLeafPushReturn(const FEXCore::X86Tables::DecodedOp& Op) {
    const auto GPRSize = GetGPROpSize();
    Push(GPRSize, GetRelocatedPC(Op));
  }

  void EmitInlinedLeafWriteReturn(const FEXCore::X86Tables::DecodedOp& Op) {
    const auto GPRSize = GetGPROpSize();
    auto SP = LoadGPRRegister(X86State::REG_RSP);
    auto Offset = Constant(-static_cast<int64_t>(IR::OpSizeToSize(GPRSize)));
    _StoreMem(RegClass::GPR, GPRSize, GetRelocatedPC(Op), SP, Offset, GPRSize, MemOffsetType::SXTX, 1);
  }

  void EmitInlinedLeafPopReturn() {
    const auto GPRSize = GetGPROpSize();
    auto SP = LoadGPRRegister(X86State::REG_RSP);
    StoreGPRRegister(X86State::REG_RSP, Add(GPRSize, SP, Constant(IR::OpSizeToSize(GPRSize))));
  }

  void EmitInlinedLeafJump(Ref TargetBlock) {
    Jump(TargetBlock);
  }

  void EmitInlinedLeafCondJump(const FEXCore::X86Tables::DecodedOp& Op, Ref TrueBlock, Ref FalseBlock) {
    const Ref FloatPF = FloatComparePF;

    // Calculate flags early before flushing block-local register/flag caches.
    CalculateDeferredFlags();
    FlushRegisterCache();

    IRPair<IR::IROp_CondJump> CondJump_;
    const auto OP = Op->OP & 0xF;
    if (const auto Cond = DecodeNZCVCondition(OP)) {
      CondJump_ = _CondJump(InvalidNode, InvalidNode, InvalidNode, InvalidNode, *Cond, OpSize::iInvalid, true);
    } else {
      LOGMAN_THROW_A_FMT(OP == 0xA || OP == 0xB, "only PF left");
      CondJump_ = FloatPF ? CondJumpBit(FloatPF, 9, OP == 0xA) : CondJumpBit(LoadPFRaw(false, false), 0, OP == 0xB);
    }

    SetTrueJumpTarget(CondJump_, TrueBlock);
    SetFalseJumpTarget(CondJump_, FalseBlock);
  }

  // Flag-preserving verified return for inlined memory-writing leaves whose stores are not
  // statically proven disjoint from [RSP, RSP + 8). Emits non-flag-setting Sub + cbnz to a cold
  // exit block; when LocalMemoryForwarding proves [RSP] still holds NextRIP, the entire check
  // folds away to an unconditional fallthrough jump to ContinueBlock.
  void EmitInlinedLeafVerifiedPopReturn(const FEXCore::X86Tables::DecodedOp& CallOp, int64_t RetPCOffset, Ref ContinueBlock) {
    const auto GPRSize = GetGPROpSize();
    FlushRegisterCache();
    StartGuestInstruction(RetPCOffset, true, /*LeaveAtOnce=*/true);

    auto SP = LoadGPRRegister(X86State::REG_RSP);
    auto PoppedRIP = _LoadMem(RegClass::GPR, GPRSize, SP, GPRSize);
    auto ExpectedNextRIP = GetRelocatedPC(CallOp);
    auto Diff = _Sub(GPRSize, PoppedRIP, ExpectedNextRIP);

    auto ColdMismatchBlock = CreateNewCodeBlockAtEnd();
    FlushRegisterCache();
    _CondJump(Diff, _InlineConstant(0), ColdMismatchBlock, ContinueBlock, CondClass::NEQ, GPRSize, false);

    // Cold mismatch path: guest code modified [RSP]. Reload target RIP, advance RSP += 8, and
    // exit without BranchHint::Return because CallRetStack was never pushed for the inlined CALL.
    SetCurrentCodeBlock(ColdMismatchBlock);
    StartNewBlock();
    StartGuestInstruction(RetPCOffset, true, /*LeaveAtOnce=*/true);
    auto ColdSP = LoadGPRRegister(X86State::REG_RSP);
    auto ColdRIP = _LoadMem(RegClass::GPR, GPRSize, ColdSP, GPRSize);
    StoreGPRRegister(X86State::REG_RSP, Add(GPRSize, ColdSP, Constant(IR::OpSizeToSize(GPRSize))));
    ExitFunction(ColdRIP, BranchHint::None);
  }

  static bool CanHaveSideEffects(const FEXCore::X86Tables::X86InstInfo* TableInfo, FEXCore::X86Tables::DecodedOp Op) {
    if (TableInfo && (TableInfo->Flags & (X86Tables::InstFlags::FLAGS_DEBUG_MEM_ACCESS | X86Tables::InstFlags::FLAGS_MEM_OFFSET |
                                          X86Tables::InstFlags::FLAGS_SETS_RIP | X86Tables::InstFlags::FLAGS_BLOCK_END))) {
      // If it is marked as having memory access then always say it has a side-effect.
      // Cooperative suspend interrupts can also be triggered at any back-edge, so RIP must be reconstructed.
      return true;
    }

    // This isn't guaranteed that all of these types will access memory, but be safe.
    constexpr uint32_t MemTypesMask =
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::GPRDirect)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::GPRIndirect)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::GPRIndirectRelocation)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::RIPRelative)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::RIPRelativeRelocation)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::SIB)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::SIBRelocation)) |
      (1U << FEXCore::ToUnderlying(X86Tables::DecodedOperand::OpType::LiteralLiveSMC));

    const uint32_t OpMask =
      (1U << FEXCore::ToUnderlying(Op->Dest.Type)) | (1U << FEXCore::ToUnderlying(Op->Src[0].Type)) |
      (1U << FEXCore::ToUnderlying(Op->Src[1].Type)) | (1U << FEXCore::ToUnderlying(Op->Src[2].Type));
    return (OpMask & MemTypesMask) != 0;
  }

  // Repeats a string instruction with 16-bit addresses. Element handles one element, and writes back SI and DI.
  template<typename F>
  void RepeatStringElement(F&& Element) {
    // Calculate flags early. because end of block
    CalculateDeferredFlags();

    auto EnterLoop = Jump();
    auto LoopStart = CreateNewCodeBlockAfter(GetCurrentBlock());
    SetJumpTarget(EnterLoop, LoopStart);
    SetCurrentCodeBlock(LoopStart);
    StartNewBlock();

    auto LeaveLoop = CondJump(LoadGPRRegister(X86State::REG_RCX, OpSize::i16Bit), CondClass::EQ);

    auto LoopBody = CreateNewCodeBlockAfter(LoopStart);
    SetFalseJumpTarget(LeaveLoop, LoopBody);
    SetCurrentCodeBlock(LoopBody);
    StartNewBlock();
    {
      Element();
      StoreStringCounter(Sub(OpSize::i32Bit, LoadGPRRegister(X86State::REG_RCX), 1), OpSize::i16Bit);
      Jump(LoopStart);
    }

    auto LoopEnd = CreateNewCodeBlockAfter(LoopBody);
    SetTrueJumpTarget(LeaveLoop, LoopEnd);
    SetCurrentCodeBlock(LoopEnd);
    StartNewBlock();
  }

  template<typename F>
  void ForeachDirection(F&& Routine) {
    // Load raw signed DF (+1 for forward, -1 for backward).
    // When DF is already a known constant in this block (e.g. after CLD/STD),
    // emit only the active direction and skip the branch + duplicate loop.
    Ref RawDF = LoadDF();
    uint64_t ConstDF {};
    if (IsValueConstant(WrapNode(RawDF), &ConstDF)) {
      Routine(static_cast<int64_t>(ConstDF) < 0 ? -1 : 1);
      return;
    }

    // Prepare to branch. Forward (DF=0 -> RawDF=+1, bit 63 == 0) is the hot
    // fallthrough path; only backward (DF=1 -> RawDF=-1, bit 63 == 1) branches.
    auto ForwardBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    auto BackwardBlock = CreateNewCodeBlockAfter(ForwardBlock);
    auto ExitBlock = CreateNewCodeBlockAfter(BackwardBlock);

    CondJump(RawDF, _InlineConstant(63), BackwardBlock, ForwardBlock, CondClass::TSTNZ);

    for (auto D = 0; D < 2; ++D) {
      SetCurrentCodeBlock(D ? BackwardBlock : ForwardBlock);
      StartNewBlock();
      {
        Routine(D ? -1 : 1);
        Jump(ExitBlock);
      }
    }

    SetCurrentCodeBlock(ExitBlock);
    StartNewBlock();
  }

  OpDispatchBuilder(FEXCore::Context::ContextImpl* ctx, FEXCore::Core::InternalThreadState* Thread);

  // Should only be called at the start of IR Emission.
  void ResetWorkingList();

  void ResetPerInstructionFlags() {
    HandledLock = false;
    MayHaveChangedCode = false;
    DecodeFailure = false;
    NeedsBlockEnd = false;
  }

  void ResetDecodeFailure() {
    NeedsBlockEnd = DecodeFailure = false;
  }
  bool HadDecodeFailure() const {
    return DecodeFailure;
  }
  bool NeedsBlockEnder() const {
    return NeedsBlockEnd;
  }

  void ResetHandledLock() {
    HandledLock = false;
  }

  // Set when an instruction emits an op after which guest code may differ: it writes guest memory, or it is a fence that
  // makes other threads' writes to code visible (SERIALIZE).
  void ResetCodeMayChange() {
    MayHaveChangedCode = false;
  }
  bool CodeMayHaveChanged() const {
    return MayHaveChangedCode;
  }
  bool HasHandledLock() const {
    return HandledLock;
  }

  void SetForceTSO(ForceTSOMode Mode) {
    ForceTSO = Mode;
  }
  ForceTSOMode GetForceTSO() const {
    return ForceTSO;
  }

  void SetDumpIR(bool DumpIR) {
    ShouldDump = DumpIR;
  }
  bool ShouldDumpIR() const {
    return ShouldDump;
  }

  void BeginFunction(uint64_t RIP, const fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks>* Blocks, uint32_t NumInstructions,
                     bool Is64BitMode, bool MonoBackpatcherBlock, bool AlwaysLeave = false);
  void Finalize();

  // Dispatch builder functions
#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

  /**
   * Binds a sequence of compile-time constants as arguments to another member function.
   * This allows to construct OpDispatchPtrs that are specialized for the given set of arguments.
   */
  template<auto Fn, auto... Args>
  void Bind(OpcodeArgs) {
    [[clang::noinline]] (this->*Fn)(Op, Args...);
  };

  void UnhandledOp(OpcodeArgs);
  void MOVGPROp(OpcodeArgs, uint32_t SrcIndex);
  void MOVGPRNTOp(OpcodeArgs);
  void MOVVectorAlignedOp(OpcodeArgs);
  void MOVVectorUnalignedOp(OpcodeArgs);
  void MOVVectorUnalignedNoNopOp(OpcodeArgs);
  void MOVVectorNTOp(OpcodeArgs, bool IsAVX);
  void ALURAXOp(OpcodeArgs, FEXCore::IR::IROps ALUIROp);
  void ALUOp(OpcodeArgs, FEXCore::IR::IROps ALUIROp, FEXCore::IR::IROps AtomicFetchOp, unsigned SrcIdx, bool DestRAX);
  void LSLOp(OpcodeArgs);
  void INTOp(OpcodeArgs);
  void SyscallOp(OpcodeArgs, bool IsSyscallInst);
  void ThunkOp(OpcodeArgs);
  void LEAOp(OpcodeArgs);
  void NOPOp(OpcodeArgs);
  void RETOp(OpcodeArgs);
  void IRETOp(OpcodeArgs);
  void CallbackReturnOp(OpcodeArgs);
  void SecondaryALUOp(OpcodeArgs);
  void ADCOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX);
  void SBBOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX);
  void SALCOp(OpcodeArgs);
  void PUSHOp(OpcodeArgs);
  void PUSHREGOp(OpcodeArgs);
  void PUSHAOp(OpcodeArgs);
  void PUSHSegmentOp(OpcodeArgs, uint32_t SegmentReg);
  void POPOp(OpcodeArgs);
  void POPAOp(OpcodeArgs);
  void POPSegmentOp(OpcodeArgs, uint32_t SegmentReg);
  void LEAVEOp(OpcodeArgs);
  void CALLOp(OpcodeArgs);
  void CALLAbsoluteOp(OpcodeArgs);
  void CondJUMPOp(OpcodeArgs);
  void CondJUMPRCXOp(OpcodeArgs);
  void LoopOp(OpcodeArgs);
  void JUMPOp(OpcodeArgs);
  void JUMPAbsoluteOp(OpcodeArgs);
  void JUMPFARIndirectOp(OpcodeArgs);
  void CALLFARIndirectOp(OpcodeArgs);
  void RETFARIndirectOp(OpcodeArgs);
  void TESTOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX);
  void ARPLOp(OpcodeArgs);
  void MOVSXDOp(OpcodeArgs);
  void MOVSXOp(OpcodeArgs);
  void MOVZXOp(OpcodeArgs);
  void CMPOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX);
  void SETccOp(OpcodeArgs);
  void CQOOp(OpcodeArgs);
  void CDQOp(OpcodeArgs);
  std::optional<Ref> XCHGOpImpl(OpcodeArgs, Ref Src);
  void XCHGOp(OpcodeArgs);
  void XCHGRAXOp(OpcodeArgs);
  void SAHFOp(OpcodeArgs);
  void LAHFOp(OpcodeArgs);
  void MOVSegOp(OpcodeArgs, bool ToSeg);
  void FLAGControlOp(OpcodeArgs);
  void MOVOffsetOp(OpcodeArgs);
  void CMOVOp(OpcodeArgs);
  void CPUIDOp(OpcodeArgs);
  void XGetBVOp(OpcodeArgs);
  uint32_t GetConstantShift(X86Tables::DecodedOp Op, bool Is1Bit);
  void SHLOp(OpcodeArgs);
  void SHLImmediateOp(OpcodeArgs, bool SHL1Bit);
  void SHROp(OpcodeArgs);
  void SHRImmediateOp(OpcodeArgs, bool SHR1Bit);
  void SHLDOp(OpcodeArgs);
  void SHLDImmediateOp(OpcodeArgs);
  void SHRDOp(OpcodeArgs);
  void SHRDImmediateOp(OpcodeArgs);
  void ASHROp(OpcodeArgs, bool IsImmediate, bool Is1Bit);
  void RotateOp(OpcodeArgs, bool Left, bool IsImmediate, bool Is1Bit);
  void RCROp1Bit(OpcodeArgs);
  void RCROp8x1Bit(OpcodeArgs);
  void RCROp(OpcodeArgs, bool UseRCX);
  void RCRSmallerOp(OpcodeArgs, bool UseRCX);
  void RCLOp1Bit(OpcodeArgs);
  void RCLOp(OpcodeArgs, bool UseRCX);
  void RCLSmallerOp(OpcodeArgs, bool UseRCX);

  void BTOp(OpcodeArgs, uint32_t SrcIndex, enum BTAction Action);

  void IMUL1SrcOp(OpcodeArgs);
  void IMUL2SrcOp(OpcodeArgs);
  void IMULOp(OpcodeArgs);
  void STOSOp(OpcodeArgs);
  void MOVSOp(OpcodeArgs);
  void CMPSOp(OpcodeArgs);
  void LODSOp(OpcodeArgs);
  void SCASOp(OpcodeArgs);
  void BSWAPOp(OpcodeArgs);
  void PUSHFOp(OpcodeArgs);
  void POPFOp(OpcodeArgs);

  struct CycleCounterPair {
    Ref CounterLow;
    Ref CounterHigh;
  };
  CycleCounterPair CycleCounter(bool SelfSynchronizingLoads);
  void RDTSCOp(OpcodeArgs);
  void INCOp(OpcodeArgs);
  void DECOp(OpcodeArgs);
  void NEGOp(OpcodeArgs);
  void Divide(OpcodeArgs, Ref Dividend, Ref Divisor, bool NarrowUpper, bool Signed);
  void DIVOp(OpcodeArgs);
  void IDIVOp(OpcodeArgs);
  void BSFOp(OpcodeArgs);
  void BSROp(OpcodeArgs);
  void CMPXCHGOp(OpcodeArgs);
  void CMPXCHGPairOp(OpcodeArgs);
  void MULOp(OpcodeArgs);
  void NOTOp(OpcodeArgs);
  void XADDOp(OpcodeArgs);
  void PopcountOp(OpcodeArgs);
  void DAAOp(OpcodeArgs);
  void DASOp(OpcodeArgs);
  void AAAOp(OpcodeArgs);
  void AASOp(OpcodeArgs);
  void AAMOp(OpcodeArgs);
  void AADOp(OpcodeArgs);
  void XLATOp(OpcodeArgs);
  void RDRANDOp(OpcodeArgs, bool Reseed);

  enum class Segment {
    FS,
    GS,
  };
  void ReadSegmentReg(OpcodeArgs, Segment Seg);
  void WriteSegmentReg(OpcodeArgs, Segment Seg);
  void EnterOp(OpcodeArgs);

  void SGDTOp(OpcodeArgs);
  void SIDTOp(OpcodeArgs);
  void SMSWOp(OpcodeArgs);
  void SLDTOp(OpcodeArgs);

  enum class VectorOpType {
    MMX,
    SSE,
    AVX,
  };
  // SSE
  void MOVLPOp(OpcodeArgs);
  void MOVHPDOp(OpcodeArgs);
  void MOVSDOp(OpcodeArgs);
  void MOVSSOp(OpcodeArgs);
  void VectorALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void VectorXOROp(OpcodeArgs);

  void VectorALUROp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void VectorUnaryOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void RSqrt3DNowOp(OpcodeArgs, bool Duplicate);
  void VectorUnaryDuplicateOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);

  void MOVQOp(OpcodeArgs, VectorOpType VectorType);
  void MOVQMMXOp(OpcodeArgs);
  void MOVMSKOp(OpcodeArgs, IR::OpSize ElementSize);
  void MOVMSKOpOne(OpcodeArgs);
  void PUNPCKLOp(OpcodeArgs, IR::OpSize ElementSize);
  void PUNPCKHOp(OpcodeArgs, IR::OpSize ElementSize);
  void PSHUFBOp(OpcodeArgs);
  Ref PShufWLane(IR::OpSize Size, FEXCore::IR::IndexNamedVectorConstant IndexConstant, bool LowLane, Ref IncomingLane, uint8_t Shuffle);
  void PSHUFWOp(OpcodeArgs, bool Low);
  void PSHUFW8ByteOp(OpcodeArgs);
  void PSHUFDOp(OpcodeArgs);
  void PSRLDOp(OpcodeArgs, IR::OpSize ElementSize);
  void PSRLI(OpcodeArgs, IR::OpSize ElementSize);
  void PSLLI(OpcodeArgs, IR::OpSize ElementSize);
  void PSLL(OpcodeArgs, IR::OpSize ElementSize);
  void PSRAOp(OpcodeArgs, IR::OpSize ElementSize);
  void PSRLDQ(OpcodeArgs);
  void PSLLDQ(OpcodeArgs);
  void PSRAIOp(OpcodeArgs, IR::OpSize ElementSize);
  void MOVDDUPOp(OpcodeArgs);
  void CVTFPR_To_GPR(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode);
  void Vector_CVT_Int_To_Float(OpcodeArgs, IR::OpSize SrcElementSize, bool Widen, bool IsAVX);
  void Vector_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize, bool IsAVX);
  void Vector_CVT_Float_To_Int(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode, bool IsAVX);
  void MMX_To_XMM_Vector_CVT_Int_To_Float(OpcodeArgs);
  void XMM_To_MMX_Vector_CVT_Float_To_Int(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode);
  void MASKMOVOp(OpcodeArgs);
  void MOVBetweenGPR_FPR(OpcodeArgs, VectorOpType VectorType);
  void TZCNT(OpcodeArgs);
  void LZCNT(OpcodeArgs);
  void VFCMPOp(OpcodeArgs, IR::OpSize ElementSize);
  void SHUFOp(OpcodeArgs, IR::OpSize ElementSize);
  void PINSROp(OpcodeArgs, IR::OpSize ElementSize);
  void InsertPSOp(OpcodeArgs);
  void PExtrOp(OpcodeArgs, IR::OpSize ElementSize);

  void PSIGN(OpcodeArgs, IR::OpSize ElementSize);
  void VPSIGN(OpcodeArgs, IR::OpSize ElementSize);

  // BMI1 Ops
  void ANDNBMIOp(OpcodeArgs);
  void BEXTRBMIOp(OpcodeArgs);
  void BLSIBMIOp(OpcodeArgs);
  void BLSMSKBMIOp(OpcodeArgs);
  void BLSRBMIOp(OpcodeArgs);

  // BMI2 Ops
  void BMI2Shift(OpcodeArgs);
  void BZHI(OpcodeArgs);
  void MULX(OpcodeArgs);
  Ref GetConstantGPR(const X86Tables::DecodedOperand& Operand, uint64_t& Value);
  void PDepExt(OpcodeArgs, bool Deposit);
  void PDEP(OpcodeArgs);
  void PEXT(OpcodeArgs);
  void RORX(OpcodeArgs);

  // ADX Ops
  void ADXOp(OpcodeArgs);

  // AVX Ops
  void AVXVectorXOROp(OpcodeArgs);

  void AVXVectorRound(OpcodeArgs, IR::OpSize ElementSize);

  void VectorScalarInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void AVXVectorScalarInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);

  void VectorScalarUnaryInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void AVXVectorScalarUnaryInsertALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);

  void InsertMMX_To_XMM_Vector_CVT_Int_To_Float(OpcodeArgs);
  void InsertCVTGPR_To_FPR(OpcodeArgs, IR::OpSize DstElementSize);
  void AVXInsertCVTGPR_To_FPR(OpcodeArgs, IR::OpSize DstElementSize);

  void InsertScalar_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize);
  void AVXInsertScalar_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize);

  RoundMode TranslateRoundType(uint8_t Mode);

  void InsertScalarRound(OpcodeArgs, IR::OpSize ElementSize);
  void AVXInsertScalarRound(OpcodeArgs, IR::OpSize ElementSize);

  void InsertScalarFCMPOp(OpcodeArgs, IR::OpSize ElementSize);
  void AVXInsertScalarFCMPOp(OpcodeArgs, IR::OpSize ElementSize);

  void AVXVFCMPOp(OpcodeArgs, IR::OpSize ElementSize);

  void VADDSUBPOp(OpcodeArgs, IR::OpSize ElementSize);

  void ClearRegCacheDefReferences(Ref Node);

  // The number of cached registers that have Node and are only stored at the end of the block, such as the upper halves of YMM registers.
  // GetUses doesn't count these.
  uint32_t CountDeferredUses(Ref Node) const;
  bool IsUnused(Ref Node) const {
    return Node->GetUses() == 0 && CountDeferredUses(Node) == 0;
  }
  bool HasSingleUse(Ref Node) const {
    return Node->GetUses() == 1 && CountDeferredUses(Node) == 0;
  }
  // If the register has a write that isn't stored yet, the caller has to store a new value.
  void DropCachedValue(uint32_t Index) {
    RegCache.Cached &= ~(1ull << Index);
    RegCache.Value[Index] = nullptr;
  }
  // True if the op can't fault, so no signal frame can show the registers there.
  static bool IsNonFaultingOp(IROps Op);
  bool OnlyNonFaultingOpsSince(Ref Start);
  // The same, and nothing after Start but OwnLoad reads the XMM register and nothing but OwnStore writes it.
  bool IsXMMUntouchedSince(Ref Start, int XMM, Ref OwnStore, Ref OwnLoad = nullptr);

  void RemoveIfUnused(Ref Node);
  // For operands, which can be any value and also the same one. These do nothing for a node that isn't a load of an XMM register.
  void RemoveLoadIfUnused(Ref Node);
  void RemoveLoadsIfUnused(Ref Node0, Ref Node1);
  Ref EmitFusedAESRound(IROps Kind, Ref State, Ref Key, int DestXMM, bool IsVEX, int SrcXMM = -1);
  Ref EmitFusedAESRoundHigh(IROps Kind, Ref State, Ref Key, int DestXMM);
  Ref EmitPCLMUL128(Ref Src1, Ref Src2, uint8_t Selector, int32_t Src1Index, int32_t Src2Index);

  void VAESDecOp(OpcodeArgs);
  void VAESDecLastOp(OpcodeArgs);
  void VAESEncOp(OpcodeArgs);
  void VAESEncLastOp(OpcodeArgs);

  void VANDNOp(OpcodeArgs);

  Ref VBLENDOpImpl(IR::OpSize VecSize, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint64_t Selector);
  void VBLENDPDOp(OpcodeArgs);
  void VPBLENDDOp(OpcodeArgs);
  void VPBLENDWOp(OpcodeArgs);

  void VBROADCASTOp(OpcodeArgs, IR::OpSize ElementSize);

  void VDPPOp(OpcodeArgs, IR::OpSize ElementSize);

  void VEXTRACT128Op(OpcodeArgs);

  void VHADDPOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void VHSUBPOp(OpcodeArgs, IR::OpSize ElementSize);

  void VINSERTOp(OpcodeArgs);
  void VINSERTPSOp(OpcodeArgs);

  void VMASKMOVOp(OpcodeArgs, IR::OpSize ElementSize, bool IsStore);

  void VMOVHPOp(OpcodeArgs);
  void VMOVLPOp(OpcodeArgs);

  void VMOVDDUPOp(OpcodeArgs);
  void VMOVSHDUPOp(OpcodeArgs, bool IsAVX);
  void VMOVSLDUPOp(OpcodeArgs, bool IsAVX);

  void VMOVSDOp(OpcodeArgs);
  void VMOVSSOp(OpcodeArgs);

  void VMOVAPS_VMOVAPDOp(OpcodeArgs);
  void VMOVUPS_VMOVUPDOp(OpcodeArgs);

  void VMPSADBWOp(OpcodeArgs);

  void VPACKSSOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPACKUSOp(OpcodeArgs, IR::OpSize ElementSize);

  void VPALIGNROp(OpcodeArgs);

  void VPCMPESTRIOp(OpcodeArgs, bool IsAVX);
  void VPCMPESTRMOp(OpcodeArgs, bool IsAVX);
  void VPCMPISTRIOp(OpcodeArgs, bool IsAVX);
  void VPCMPISTRMOp(OpcodeArgs, bool IsAVX);

  void VCVTPH2PSOp(OpcodeArgs);
  void VCVTPS2PHOp(OpcodeArgs);

  Ref VPERMDIndices(OpSize DstSize, Ref Indices, Ref IndexMask, Ref Repeating3210);
  void VPERM2Op(OpcodeArgs);
  void VPERMDOp(OpcodeArgs);
  void VPERMQOp(OpcodeArgs);

  void VPERMILImmOp(OpcodeArgs, IR::OpSize ElementSize);

  Ref VPERMILRegOpImpl(OpSize DstSize, IR::OpSize ElementSize, Ref Src, Ref Indices);
  void VPERMILRegOp(OpcodeArgs, IR::OpSize ElementSize);

  void VPHADDSWOp(OpcodeArgs);

  void VPHSUBOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPHSUBSWOp(OpcodeArgs);

  void VPINSRBWOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPINSRDQOp(OpcodeArgs);

  void VPMADDUBSWOp(OpcodeArgs);
  void VPMADDWDOp(OpcodeArgs);
  void VPDPBUSDOp(OpcodeArgs, bool Saturating);
  void VPDPWSSDOp(OpcodeArgs, bool Saturating);

  void VPMASKMOVOp(OpcodeArgs, bool IsStore);

  void VPMULHRSWOp(OpcodeArgs);
  void VPMULHWOp(OpcodeArgs, bool Signed);
  void VPMULLOp(OpcodeArgs, IR::OpSize ElementSize, bool Signed);

  void VPSADBWOp(OpcodeArgs);

  void VPSHUFBOp(OpcodeArgs);
  void VPSHUFWOp(OpcodeArgs, IR::OpSize ElementSize, bool Low);

  void VPSLLOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPSLLDQOp(OpcodeArgs);
  void VPSLLIOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPSLLVOp(OpcodeArgs);

  void VPSRAOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPSRAIOp(OpcodeArgs, IR::OpSize ElementSize);

  void VPSRAVDOp(OpcodeArgs);
  void VPSRLVOp(OpcodeArgs);

  void VPSRLDOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPSRLDQOp(OpcodeArgs);
  void VPSRLIOp(OpcodeArgs, IR::OpSize ElementSize);

  void VPUNPCKHOp(OpcodeArgs, IR::OpSize ElementSize);
  void VPUNPCKLOp(OpcodeArgs, IR::OpSize ElementSize);

  void VSHUFOp(OpcodeArgs, IR::OpSize ElementSize);

  void VTESTPOp(OpcodeArgs, IR::OpSize ElementSize);

  void VZEROOp(OpcodeArgs);

  // X87 Ops
  Ref ReconstructFSW_Helper(Ref T = nullptr);
  // Returns new x87 stack top from FSW.
  Ref ReconstructX87StateFromFSW_Helper(Ref FSW);
  void FLD(OpcodeArgs, IR::OpSize Width);
  void FLDFromStack(OpcodeArgs);
  void FLD_Const(OpcodeArgs, NamedVectorConstant K);

  void FBLD(OpcodeArgs);
  void FBSTP(OpcodeArgs);

  void FILD(OpcodeArgs);

  void FST(OpcodeArgs, IR::OpSize Width);
  void FSTToStack(OpcodeArgs);

  void FIST(OpcodeArgs, bool Truncate);

  // OpResult is used for Stack operations,
  // describes if the result of the operation is stored in ST(0) or ST(i),
  // where ST(i) is one of the arguments to the operation.
  enum class OpResult {
    RES_ST0,
    RES_STI,
  };

  void FADD(OpcodeArgs, IR::OpSize Width, bool Integer, OpResult ResInST0);
  void FDIV(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpResult ResInST0);
  void FMUL(OpcodeArgs, IR::OpSize Width, bool Integer, OpResult ResInST0);
  void FNCLEX(OpcodeArgs);
  void FNINIT(OpcodeArgs);
  void FSUB(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpResult ResInST0);
  void FTST(OpcodeArgs);
  void FXCH(OpcodeArgs);
  void X87EMMS(OpcodeArgs);
  void X87FCMOV(OpcodeArgs);
  void X87FFREE(OpcodeArgs);
  void X87FLDCW(OpcodeArgs);
  void X87FNSAVE(OpcodeArgs);
  void X87FNSTENV(OpcodeArgs);
  void X87FNSTSW(OpcodeArgs, bool DestRAX);
  void X87FRSTOR(OpcodeArgs);
  void X87FSTCW(OpcodeArgs);
  void X87FXAM(OpcodeArgs);
  void X87FXTRACT(OpcodeArgs);
  void X87FYL2X(OpcodeArgs, bool IsFYL2XP1);
  void X87LDENV(OpcodeArgs);
  void X87ModifySTP(OpcodeArgs, bool Inc);
  void X87OpHelper(OpcodeArgs, FEXCore::IR::IROps IROp, bool ZeroC2);
  void X87NOP(OpcodeArgs);

  enum class FCOMIFlags {
    FLAGS_X87,
    FLAGS_RFLAGS,
  };
  void FCOMI(OpcodeArgs, IR::OpSize Width, bool Integer, FCOMIFlags WhichFlags, bool PopTwice);

  // F64 X87 Ops
  void FADDF64(OpcodeArgs, IR::OpSize Width, bool Integer, OpResult ResInST0);
  void FBLDF64(OpcodeArgs);
  void FBSTPF64(OpcodeArgs);
  void FCOMIF64(OpcodeArgs, IR::OpSize width, bool Integer, FCOMIFlags whichflags, bool poptwice);
  void FDIVF64(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpResult ResInST0);
  void FILDF64(OpcodeArgs);
  void FISTF64(OpcodeArgs, bool Truncate);
  void FLDF64_Const(OpcodeArgs, uint64_t Num);
  void FLDF64(OpcodeArgs, IR::OpSize Width);
  void FMULF64(OpcodeArgs, IR::OpSize Width, bool Integer, OpResult ResInST0);
  void FSUBF64(OpcodeArgs, IR::OpSize Width, bool Integer, bool Reverse, OpResult ResInST0);
  void FTSTF64(OpcodeArgs);
  void X87FXTRACTF64(OpcodeArgs);

  void FXSaveOp(OpcodeArgs);
  void FXRStoreOp(OpcodeArgs);

  Ref XSaveBase(X86Tables::DecodedOp Op);
  void XSaveOp(OpcodeArgs);

  void PAlignrOp(OpcodeArgs);
  void UCOMISxOp(OpcodeArgs, IR::OpSize ElementSize);
  void LDMXCSR(OpcodeArgs);
  void STMXCSR(OpcodeArgs);

  void PACKUSOp(OpcodeArgs, IR::OpSize ElementSize);
  void PACKSSOp(OpcodeArgs, IR::OpSize ElementSize);

  void PMULLOp(OpcodeArgs, IR::OpSize ElementSize, bool Signed);

  void MOVQ2DQ(OpcodeArgs, bool ToXMM);

  void ADDSUBPOp(OpcodeArgs, IR::OpSize ElementSize);

  void PFNACCOp(OpcodeArgs);
  void PFPNACCOp(OpcodeArgs);
  void PSWAPDOp(OpcodeArgs);

  void VPFCMPOp(OpcodeArgs, uint8_t CompType);
  void PI2FWOp(OpcodeArgs);
  void PF2IWOp(OpcodeArgs);
  void PF2IDOp(OpcodeArgs);

  void PMULHRWOp(OpcodeArgs);

  void PMADDWD(OpcodeArgs);
  void PMADDUBSW(OpcodeArgs);

  void PMULHW(OpcodeArgs, bool Signed);
  void PMULHRSW(OpcodeArgs);

  void MOVBEOp(OpcodeArgs);
  void HSUBP(OpcodeArgs, IR::OpSize ElementSize);
  void PHSUB(OpcodeArgs, IR::OpSize ElementSize);

  void PHADDS(OpcodeArgs);
  void PHSUBS(OpcodeArgs);

  void CLWBOrTPause(OpcodeArgs);
  void CLFLUSHOPT(OpcodeArgs);
  void LoadFenceOrXRSTOR(OpcodeArgs);
  void MemFenceOrXSAVEOPT(OpcodeArgs);
  void StoreFenceOrCLFlush(OpcodeArgs);
  void SerializeOp(OpcodeArgs);
  void UMonitorOrCLRSSBSY(OpcodeArgs);
  void UMWaitOp(OpcodeArgs);
  void CLZeroOp(OpcodeArgs);
  void RDTSCPOp(OpcodeArgs);
  void RDPIDOp(OpcodeArgs);

  void Prefetch(OpcodeArgs, bool ForStore, bool Stream, uint8_t Level);

  void PSADBW(OpcodeArgs);

  void SHA1NEXTEOp(OpcodeArgs);
  void SHA1MSG1Op(OpcodeArgs);
  void SHA1MSG2Op(OpcodeArgs);
  void SHA1RNDS4Op(OpcodeArgs);

  void SHA256MSG1Op(OpcodeArgs);
  void SHA256MSG2Op(OpcodeArgs);
  void SHA256RNDS2Op(OpcodeArgs);

  void AESImcOp(OpcodeArgs, bool IsAVX);
  void AESEncOp(OpcodeArgs);
  void AESEncLastOp(OpcodeArgs);
  void AESDecOp(OpcodeArgs);
  void AESDecLastOp(OpcodeArgs);
  void AESKeyGenAssist(OpcodeArgs, bool IsAVX);

  void VFMAImpl(OpcodeArgs, IROps IROp, bool Scalar, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx);
  void VFMAddSubImpl(OpcodeArgs, bool AddSub, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx);

  struct RefVSIB {
    Ref Low, High;
    Ref BaseAddr;
    int32_t Displacement;
    uint8_t Scale;
  };

  RefVSIB LoadVSIB(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags, OpSize AddrElementSize);
  void AddSegmentToVSIB(const X86Tables::DecodedOp& Op, RefVSIB* A, OpSize AddrElementSize);
  // The size of the addresses that the gather operations calculate from what LoadVSIB returns.
  OpSize GetGatherAddressSize(const X86Tables::DecodedOp& Op) const;
  void VPGATHER(OpcodeArgs, OpSize AddrElementSize);

  void AVXExtendVectorElements(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed);
  void ExtendVectorElements(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed);

  void VectorRound(OpcodeArgs, IR::OpSize ElementSize);

  Ref VectorBlendImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t Selector);
  void VectorBlend(OpcodeArgs, IR::OpSize ElementSize);

  void VectorVariableBlend(OpcodeArgs, IR::OpSize ElementSize);
  void PTestOpImpl(OpSize Size, Ref Dest, Ref Src);
  void PTestOp(OpcodeArgs);

  void AVXPHMINPOSUWOp(OpcodeArgs);
  void PHMINPOSUWOp(OpcodeArgs);

  void DPPOp(OpcodeArgs, IR::OpSize ElementSize);

  void MPSADBWOp(OpcodeArgs);
  void PCLMULQDQOp(OpcodeArgs);
  void VPCLMULQDQOp(OpcodeArgs);

  void CRC32(OpcodeArgs);
  void Extrq_imm(OpcodeArgs);
  void Insertq_imm(OpcodeArgs);
  void Extrq(OpcodeArgs);
  void Insertq(OpcodeArgs);

  void BreakOp(OpcodeArgs, FEXCore::IR::BreakDefinition BreakDefinition, Ref RelocatedPC = nullptr);
  void BreakpointOp(OpcodeArgs, uint32_t BP);
  void UnimplementedOp(OpcodeArgs);
  void PermissionRestrictedOp(OpcodeArgs);

  ///< Helper for PSHUD and VPERMILPS(imm) since they are the same instruction
  Ref Single128Bit4ByteVectorShuffle(Ref Src, uint8_t Shuffle);
  // AVX 128-bit operations
  Ref AVX128_LoadXMMRegister(uint32_t XMM, bool High);
  void AVX128_StoreXMMRegister(uint32_t XMM, const Ref Src, bool High);
  // Whether the register cache has the upper half of this YMM register, and it is known to be the same as the lower one.
  bool HasSameCachedYMMHalves(uint32_t XMM);
  bool HasSameCachedYMMHalves(const X86Tables::DecodedOperand& Operand) {
    return Operand.IsGPR() && HasSameCachedYMMHalves(Operand.Data.GPR.GPR - X86State::REG_XMM_0);
  }

  struct RefPair {
    Ref Low, High;
  };

  RefPair AVX128_Zext(Ref R) {
    RefPair Pair;
    Pair.Low = R;
    Pair.High = LoadZeroVector(OpSize::i128Bit);
    return Pair;
  }

  // The value of an operand of an older instruction, for an instruction that uses it directly. Returns nullptr if the value isn't available
  // anymore.
  Ref ResolveOperand(Ref Operand) {
    if (CanReload(Operand)) {
      return Reload(Operand);
    }
    if (GetGuestVectorLength() == OpSize::i128Bit) {
      const Ref Def = GetLoadedDef(Operand);
      if (Def && GetLoadedXMM(Def) == XMMValue::NoReg && GetOpHeader(WrapNode(Def))->Size == OpSize::i128Bit) {
        return Def;
      }
    }
    return nullptr;
  }

  Ref UnwrapSHADataShuffle(Ref Src) {
    if (!Src) {
      return nullptr;
    }
    const auto* Hdr = GetOpHeader(WrapNode(Src));
    if (Hdr->Op == OP_VTBL1 && Hdr->Size == OpSize::i128Bit) {
      const auto* TblOp = Hdr->C<IR::IROp_VTBL1>();
      const auto* IdxHdr = GetOpHeader(TblOp->VectorIndices);
      if (IdxHdr->Op == OP_LOADNAMEDVECTORINDEXEDCONSTANT) {
        const auto* ConstOp = IdxHdr->C<IR::IROp_LoadNamedVectorIndexedConstant>();
        if (ConstOp->Constant == FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD && ConstOp->Index == (0b00'01'10'11U * 16U)) {
          return ResolveOperand(UnwrapNode(TblOp->VectorTable));
        }
      }
    } else if (Hdr->Op == OP_VEXTR && Hdr->Size == OpSize::i128Bit) {
      const auto* ExtrOp = Hdr->C<IR::IROp_VExtr>();
      if (ExtrOp->VectorLower == ExtrOp->VectorUpper && ExtrOp->Index * IR::OpSizeToSize(Hdr->ElementSize) == 8) {
        const auto* RevHdr = GetOpHeader(ExtrOp->VectorLower);
        if (RevHdr->Op == OP_VREV64 && RevHdr->Size == OpSize::i128Bit && RevHdr->ElementSize == OpSize::i32Bit) {
          return ResolveOperand(UnwrapNode(RevHdr->Args[0]));
        }
      }
    } else if (Hdr->Op == OP_VREV64 && Hdr->Size == OpSize::i128Bit && Hdr->ElementSize == OpSize::i32Bit) {
      const auto* ExtrHdr = GetOpHeader(Hdr->Args[0]);
      if (ExtrHdr->Op == OP_VEXTR && ExtrHdr->Size == OpSize::i128Bit) {
        const auto* ExtrOp = ExtrHdr->C<IR::IROp_VExtr>();
        if (ExtrOp->VectorLower == ExtrOp->VectorUpper && ExtrOp->Index * IR::OpSizeToSize(ExtrHdr->ElementSize) == 8) {
          return ResolveOperand(UnwrapNode(ExtrOp->VectorLower));
        }
      }
    }
    return nullptr;
  }

  Ref SHADataShuffle(Ref Src) {
    if (Ref Inner = UnwrapSHADataShuffle(Src)) {
      return Inner;
    }
    // SHA data shuffle matches PSHUFD shuffle where elements are inverted.
    // Because this shuffle mask gets reused multiple times per instruction, it's always a win to load the mask once and reuse it.
    const uint32_t Shuffle = 0b00'01'10'11;
    auto LookupIndexes =
      LoadAndCacheIndexedNamedVectorConstant(OpSize::i128Bit, FEXCore::IR::IndexNamedVectorConstant::INDEXED_NAMED_VECTOR_PSHUFD, Shuffle * 16);
    return _VTBL1(OpSize::i128Bit, Src, LookupIndexes);
  }

  RefPair AVX128_LoadSource_WithOpSize(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags,
                                       bool NeedsHigh, MemoryAccessType AccessType = MemoryAccessType::DEFAULT);

  RefVSIB AVX128_LoadVSIB(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags, OpSize AddrElementSize,
                          bool NeedsHigh);
  void AVX128_StoreResult_WithOpSize(FEXCore::X86Tables::DecodedOp Op, const FEXCore::X86Tables::DecodedOperand& Operand, const RefPair Src,
                                     MemoryAccessType AccessType = MemoryAccessType::DEFAULT);
  void AVX128_VMOVScalarImpl(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VectorALU(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void AVX128_VectorUnary(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void AVX128_VectorUnaryImpl(OpcodeArgs, IR::OpSize SrcSize, IR::OpSize ElementSize, std::function<Ref(IR::OpSize ElementSize, Ref Src)> Helper);
  void AVX128_VectorBinaryImpl(OpcodeArgs, IR::OpSize SrcSize, IR::OpSize ElementSize,
                               std::function<Ref(IR::OpSize ElementSize, Ref Src1, Ref Src2)> Helper);
  void AVX128_VectorShiftWideImpl(OpcodeArgs, IR::OpSize ElementSize, IROps IROp);
  void AVX128_VectorShiftImmImpl(OpcodeArgs, IR::OpSize ElementSize, IROps IROp);
  // The same with the operands' indices in the register cache for GetVectorPart.
  void AVX128_VectorBinaryPartsImpl(OpcodeArgs, std::function<Ref(Ref Src1, Ref Src2, int32_t Src1Index, int32_t Src2Index)> Helper);
  void AVX128_VectorTrinaryImpl(OpcodeArgs, IR::OpSize SrcSize, IR::OpSize ElementSize, Ref Src3,
                                std::function<Ref(IR::OpSize ElementSize, Ref Src1, Ref Src2, Ref Src3)> Helper);

  enum class ShiftDirection { RIGHT, LEFT };
  void AVX128_ShiftDoubleImm(OpcodeArgs, ShiftDirection Dir);

  void AVX128_VMOVAPS(OpcodeArgs);
  void AVX128_VMOVSD(OpcodeArgs);
  void AVX128_VMOVSS(OpcodeArgs);

  void AVX128_VectorXOR(OpcodeArgs);

  void AVX128_VZERO(OpcodeArgs);
  void AVX128_MOVVectorNT(OpcodeArgs);
  void AVX128_MOVQ(OpcodeArgs);
  void AVX128_VMOVLP(OpcodeArgs);
  void AVX128_VMOVHP(OpcodeArgs);
  void AVX128_VMOVDDUP(OpcodeArgs);
  void AVX128_VMOVSLDUP(OpcodeArgs);
  void AVX128_VMOVSHDUP(OpcodeArgs);
  void AVX128_VBROADCAST(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VPUNPCKL(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VPUNPCKH(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_MOVVectorUnaligned(OpcodeArgs);
  void AVX128_InsertCVTGPR_To_FPR(OpcodeArgs, IR::OpSize DstElementSize);
  void AVX128_CVTFPR_To_GPR(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode);
  void AVX128_VANDN(OpcodeArgs);
  void AVX128_VPACKSS(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VPACKUS(OpcodeArgs, IR::OpSize ElementSize);
  Ref AVX128_PSIGNImpl(IR::OpSize ElementSize, Ref Src1, Ref Src2);
  void AVX128_VPSIGN(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_UCOMISx(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VectorScalarInsertALU(OpcodeArgs, FEXCore::IR::IROps IROp, IR::OpSize ElementSize);
  void AVX128_VFCMP(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_InsertScalarFCMP(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_MOVBetweenGPR_FPR(OpcodeArgs);
  void AVX128_PExtr(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_ExtendVectorElements(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed);
  void AVX128_MOVMSK(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_MOVMSKB(OpcodeArgs);
  void AVX128_PINSRImpl(OpcodeArgs, IR::OpSize ElementSize, const X86Tables::DecodedOperand& Src1Op,
                        const X86Tables::DecodedOperand& Src2Op, const X86Tables::DecodedOperand& Imm);
  void AVX128_VPINSRB(OpcodeArgs);
  void AVX128_VPINSRW(OpcodeArgs);
  void AVX128_VPINSRDQ(OpcodeArgs);

  void AVX128_VariableShiftImpl(OpcodeArgs, IROps IROp);

  void AVX128_VINSERT(OpcodeArgs);
  void AVX128_VINSERTPS(OpcodeArgs);

  void AVX128_VPHSUB(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VPHSUBSW(OpcodeArgs);

  void AVX128_VADDSUBP(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VPMULL(OpcodeArgs, IR::OpSize ElementSize, bool Signed);

  void AVX128_VPMULHRSW(OpcodeArgs);

  void AVX128_VPMULHW(OpcodeArgs, bool Signed);

  void AVX128_InsertScalar_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize);

  void AVX128_Vector_CVT_Float_To_Float(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize);

  void AVX128_Vector_CVT_Float_To_Int(OpcodeArgs, IR::OpSize SrcElementSize, bool HostRoundingMode);

  void AVX128_Vector_CVT_Int_To_Float(OpcodeArgs, IR::OpSize SrcElementSize, bool Widen);

  void AVX128_VEXTRACT128(OpcodeArgs);
  void AVX128_VAESImc(OpcodeArgs);
  void AVX128_VAESEnc(OpcodeArgs);
  void AVX128_VAESEncLast(OpcodeArgs);
  void AVX128_VAESDec(OpcodeArgs);
  void AVX128_VAESDecLast(OpcodeArgs);
  void AVX128_VAESKeyGenAssist(OpcodeArgs);

  void AVX128_VPCMPESTRI(OpcodeArgs);
  void AVX128_VPCMPESTRM(OpcodeArgs);
  void AVX128_VPCMPISTRI(OpcodeArgs);
  void AVX128_VPCMPISTRM(OpcodeArgs);

  void AVX128_PHMINPOSUW(OpcodeArgs);

  void AVX128_VectorRound(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_InsertScalarRound(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VDPP(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_VPERMQ(OpcodeArgs);

  void AVX128_VPSHUFW(OpcodeArgs, bool Low);

  void AVX128_VSHUF(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VPERMILImm(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VHADDP(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);

  void AVX128_VPHADDSW(OpcodeArgs);

  void AVX128_VPMADDUBSW(OpcodeArgs);
  void AVX128_VPMADDWD(OpcodeArgs);
  void AVX128_VPDPImpl(OpcodeArgs, std::function<Ref(Ref Acc, Ref Src1, Ref Src2)> Helper);
  void AVX128_VPDPBUSD(OpcodeArgs, bool Saturating);
  void AVX128_VPDPWSSD(OpcodeArgs, bool Saturating);

  void AVX128_VBLEND(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VHSUBP(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VPSHUFB(OpcodeArgs);
  void AVX128_VPSADBW(OpcodeArgs);

  void AVX128_VMPSADBW(OpcodeArgs);
  void AVX128_VPALIGNR(OpcodeArgs);

  void AVX128_VMASKMOVImpl(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstSize, bool IsStore, const X86Tables::DecodedOperand& MaskOp,
                           const X86Tables::DecodedOperand& DataOp);

  void AVX128_VPMASKMOV(OpcodeArgs, bool IsStore);

  void AVX128_VMASKMOV(OpcodeArgs, IR::OpSize ElementSize, bool IsStore);

  void AVX128_MASKMOV(OpcodeArgs);

  void AVX128_VectorVariableBlend(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_SaveAVXState(Ref MemBase);
  void AVX128_RestoreAVXState(Ref MemBase);
  void AVX128_DefaultAVXState();

  void AVX128_VPERM2(OpcodeArgs);
  void AVX128_VTESTP(OpcodeArgs, IR::OpSize ElementSize);
  void AVX128_PTest(OpcodeArgs);

  void AVX128_VPERMILReg(OpcodeArgs, IR::OpSize ElementSize);

  void AVX128_VPERMD(OpcodeArgs);

  void AVX128_VPCLMULQDQ(OpcodeArgs);

  void AVX128_VFMAImpl(OpcodeArgs, IROps IROp, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx);
  void AVX128_VFMAScalarImpl(OpcodeArgs, IROps IROp, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx);
  void AVX128_VFMAddSubImpl(OpcodeArgs, bool AddSub, uint8_t Src1Idx, uint8_t Src2Idx, uint8_t AddendIdx);

  RefPair AVX128_VPGatherQPSImpl(OpcodeArgs, Ref Dest, Ref Mask, RefVSIB VSIB, bool MaskAllOnes);
  RefPair AVX128_VPGatherImpl(OpcodeArgs, OpSize Size, OpSize ElementLoadSize, OpSize AddrElementSize, RefPair Dest, RefPair Mask,
                              RefVSIB VSIB, bool MaskAllOnesLow = false, bool MaskAllOnesHigh = false);

  void AVX128_VPGATHER(OpcodeArgs, OpSize AddrElementSize);

  void AVX128_VCVTPH2PS(OpcodeArgs);
  void AVX128_VCVTPS2PH(OpcodeArgs);
  void AVX128_VBCSTNEBF162PS(OpcodeArgs);
  void AVX128_VBCSTNESH2PS(OpcodeArgs);
  void AVX128_VCVTNEEBF162PS(OpcodeArgs, bool Even);
  void AVX128_VCVTNEEPH2PS(OpcodeArgs, bool Even);
  void AVX128_VCVTNEPS2BF16(OpcodeArgs);

  // End of AVX 128-bit implementation

  // AVX 256-bit operations
  void StoreResult_WithAVXInsert(VectorOpType Type, RegClass Class, FEXCore::X86Tables::DecodedOp Op, Ref Value,
                                 IR::OpSize Align = IR::OpSize::iInvalid, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR >= X86State::REG_XMM_0 && Op->Dest.Data.GPR.GPR <= X86State::REG_XMM_15 &&
        GetGuestVectorLength() == OpSize::i256Bit && Type == VectorOpType::SSE) {
      const auto gpr = Op->Dest.Data.GPR.GPR;
      const auto gprIndex = gpr - X86State::REG_XMM_0;
      auto DestVector = LoadXMMRegister(gprIndex);
      Value = _VInsElement(GetGuestVectorLength(), OpSize::i128Bit, 0, 0, DestVector, Value);
      StoreXMMRegister(gprIndex, Value);
      return;
    }

    StoreResult(Class, Op, Value, Align, AccessType);
  }

  void StoreXMMRegister_WithAVXInsert(VectorOpType Type, uint32_t XMM, Ref Value) {
    if (GetGuestVectorLength() == OpSize::i256Bit && Type == VectorOpType::SSE) {
      ///< SSE vector stores need to insert in the low 128-bit lane of the 256-bit register.
      auto DestVector = LoadXMMRegister(XMM);
      Value = _VInsElement(GetGuestVectorLength(), OpSize::i128Bit, 0, 0, DestVector, Value);
      StoreXMMRegister(XMM, Value);
      return;
    }
    StoreXMMRegister(XMM, Value);
  }

  void AVXVectorALUOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void AVXVectorUnaryOp(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);
  void AVXVectorVariableBlend(OpcodeArgs, IR::OpSize ElementSize);

  void AVXVBCSTNEBF162PS(OpcodeArgs);
  void AVXVBCSTNESH2PS(OpcodeArgs);
  void AVXVCVTNEEBF162PS(OpcodeArgs, bool Even);
  void AVXVCVTNEEPH2PS(OpcodeArgs, bool Even);
  void AVXVCVTNEPS2BF16(OpcodeArgs);

  // End of AVX 256-bit implementation

  void InvalidOp(OpcodeArgs);
  void NoExecOrPartialOp(OpcodeArgs);

  void SetPackedRFLAG(bool Lower8, Ref Src, bool PreserveUpper16 = false, bool ForceIF = false);
  Ref GetPackedRFLAG(uint32_t FlagsMask = ~0U);

  void SetMultiblock(bool _Multiblock) {
    Multiblock = _Multiblock;
  }

  // Apple APFLG: with the extension on, x86 PF and AF live in host NZCV bits
  // 26 and 27 (as true values) instead of in the deferred raw registers.
  static constexpr unsigned APFLG_PF_BIT = 26;
  static constexpr unsigned APFLG_AF_BIT = 27;

  static inline constexpr unsigned IndexNZCV(unsigned BitOffset) {
    switch (BitOffset) {
    case FEXCore::X86State::RFLAG_OF_RAW_LOC: return 28;
    case FEXCore::X86State::RFLAG_CF_RAW_LOC: return 29;
    case FEXCore::X86State::RFLAG_ZF_RAW_LOC: return 30;
    case FEXCore::X86State::RFLAG_SF_RAW_LOC: return 31;
    default: FEX_UNREACHABLE;
    }
  }

  void StoreContextHelper(IR::OpSize Size, RegClass Class, Ref Value, uint32_t Offset) {
    // For i128Bit, we won't see a normal Constant to inline, but as a special
    // case we can replace with a 2x64-bit store which can use inline zeroes.
    if (Size == OpSize::i128Bit) {
      auto Header = GetOpHeader(WrapNode(Value));
      const auto MAX_STP_OFFSET = (252 * 4);

      if (Offset <= MAX_STP_OFFSET && Header->Op == OP_LOADNAMEDVECTORCONSTANT) {
        auto Const = Header->C<IR::IROp_LoadNamedVectorConstant>();

        if (Const->Constant == IR::NamedVectorConstant::NAMED_VECTOR_ZERO) {
          Ref Zero = _Constant(0);
          Ref STP = _StoreContextPair(IR::OpSize::i64Bit, RegClass::GPR, Zero, Zero, Offset);

          // XXX: This works around InlineConstant not having an associated
          // register class, else we'd just do InlineConstant above.
          Ref InlineZero = _InlineConstant(0);
          ReplaceNodeArgument(STP, 0, InlineZero);
          ReplaceNodeArgument(STP, 1, InlineZero);
          return;
        }
      }
    }

    _StoreContext(Size, Class, Value, Offset);
  }

  // Call this before each guest instruction. Mark is false if the instruction can't fault. LeaveAtOnce: see LeaveBlockAtOnce.
  void StartGuestInstruction(uint64_t Offset, bool Mark, bool LeaveAtOnce = false) {
    GuestInstruction.Offset = Offset;
    GuestInstruction.LiveSMCField = nullptr;
    GuestInstruction.LeaveAtOnce = LeaveAtOnce;
    if (Mark) {
      GuestInstruction.Mark = CarryMark();
      const bool PendingState = !LeaveAtOnce && HasPendingBlockState();
      if (PendingState) [[unlikely]] {
        CurrentHeader->HasPendingState = true;
      }
      GuestInstruction.Op = _GuestOpcode(Offset, CFInverted, PendingState, LeaveAtOnce).first;
    } else {
      GuestInstruction.Op = nullptr;
      GuestInstruction.Mark = InstructionMark::None;
    }
  }

  // If an instruction changes code that can run before the block ends, the block has to be left right there, even if that loses state that
  // isn't in the context yet. The fault handler finds that out from the first address that faults. Use this for instructions where it
  // can't: ones that store more than 32 bytes, or not from the lowest address up.
  void LeaveBlockAtOnce() {
    GuestInstruction.LeaveAtOnce = true;
    if (GuestInstruction.Op) {
      GuestInstruction.Op->LeaveAtOnce = true;
      GuestInstruction.Op->PendingState = false;
    }
  }

  // Specialized fast path for the per-instruction partial register cache flush
  // (equivalent to FlushRegisterCache(true, false, KeepLazyPFAF)).
  [[gnu::always_inline]] void FlushRegisterCachePerInst(bool KeepLazyPFAF) {
    LOGMAN_THROW_A_FMT(!NZCVDirty || CachedNZCV != nullptr, "NZCVDirty without CachedNZCV");
    if (CachedNZCV) [[unlikely]] {
      if (NZCVDirty) {
        _StoreNZCV(CachedNZCV);
      }
      CachedNZCV = nullptr;
      NZCVDirty = false;
    }

    if (!KeepLazyPFAF && (LazyPFDirty || LazyAFDirty)) [[unlikely]] {
      StoreLazyPFAFSlow();
    }

    const uint64_t Mask = StaticRegisterMask();
    const uint64_t WriteMask = Mask | (1ull << DFIndex);
    const uint64_t Bits = RegCache.Written & WriteMask;
    if (Bits != 0) {
      static_assert(GPR0Index == 0 && GPR15Index == 15);
      if ((Bits & ~0xFFFFULL) == 0 && (Bits & (Bits - 1)) == 0) [[likely]] {
        RegCache.Written &= ~Bits;
        const uint32_t Index = std::countr_zero(Bits);
        Ref R = _StoreRegister(RegCache.Value[Index], GetGPROpSize());
        R->Reg = PhysicalRegister(RegClass::GPRFixed, Index).Raw;
      } else {
        WriteRegisterCache(Bits);
      }
    }

    RegCache.Cached &= ~Mask;
  }

  // KeepLazyPFAF: see CalculateDeferredFlags.
  void FlushRegisterCache(bool SRAOnly = false, bool MMXOnly = false, bool KeepLazyPFAF = false) {
    // At block boundaries, fix up the carry flag.
    if (!SRAOnly) {
      RectifyCarryInvert(CFInvertedABI);

      // Also we can't trust the LastDef or PrevDef arrays across block boundaries, so clear them as well.
      ClearLastDefCache();
      RegCache.Index = 0;
      AddrCache.Reset();
    }

    if (!MMXOnly) {
      CalculateDeferredFlags(KeepLazyPFAF);
    }

    if (!SRAOnly && !MMXOnly) {
      FlushX87FlagCache(true);
    }

    uint64_t Bits = RegCache.Written;

    // We have an SRA only mode that exists as a hack to make register caching
    // less aggressive. We should get rid of this once RA can take it.
    uint64_t Mask = ~0ULL;

    if (SRAOnly) {
      Mask &= StaticRegisterMask();
      Bits &= Mask;

      // A signal frame gets DF from the context, and if the handler changes RIP, the code after it runs with DF from the frame. Writes of DF are
      // rare, so store them at once, but keep the cached value.
      Bits |= RegCache.Written & (1ull << DFIndex);
    }

    if (MMXOnly) {
      Mask &= ((1ull << (MM7Index - MM0Index + 1)) - 1) << MM0Index;
      Bits &= Mask;
    }

    // This function runs in front of every instruction, and half of the time there is nothing to write.
    if (Bits != 0) {
      WriteRegisterCache(Bits);
    }

    RegCache.Cached &= ~Mask;
    RegCache.Partial &= ~Mask;
  }

  // Before an instruction that can raise #DE. FEX leaves the block then, so what the signal handler sees, and the program goes on with, has
  // to be in the context. That includes PF and AF, which have to be in NZCV with APFLG. The registers and the x87 stack stay cached.
  void StoreStateForDivideError() {
    CalculateDeferredFlags();
    WriteRegisterCache(RegCache.Written);
    FlushX87FlagCache(false);
    // In MMX state the x87 stack is in the context already.
    if (CurrentHeader->HasX87 && MMXState == MMXState_X87) {
      _SyncStackToSlow();
    }
  }

  void LoadLiveSMCField(X86Tables::DecodedOp Op);

  // Before a check of the guest code. If that fails, it leaves the block, and other code goes on with the guest's state. So everything has
  // to be where the end of a block leaves it.
  void StoreStateForCodeCheck() {
    FlushRegisterCache();
    // In MMX state the x87 stack is in the context already.
    if (CurrentHeader->HasX87 && MMXState == MMXState_X87) {
      _SyncStackToSlow();
    }
  }

  // Stores the cached registers in Bits. They stay cached.
  [[gnu::noinline]] void WriteRegisterCache(uint64_t Bits) {
    RegCache.Written &= ~Bits;

    const auto GPRSize = GetGPROpSize();
    const auto VectorSize = GetGuestVectorLength();

    // Write backwards. This is a heuristic to improve coalescing, since we
    // often copy from (low) fixed GPRs to (high) PF/AF for celebrity
    // instructions like "add rax, 1". This hack will go away with clauses.
    while (Bits != 0) {
      uint32_t Index = 63 - std::countl_zero(Bits);
      Ref Value = RegCache.Value[Index];

      if (Index >= GPR0Index && Index <= GPR15Index) {
        Ref R = _StoreRegister(Value, GPRSize);
        R->Reg = PhysicalRegister(RegClass::GPRFixed, Index - GPR0Index).Raw;
      } else if (Index == PFIndex) {
        _StorePF(Value, GPRSize);
      } else if (Index == AFIndex) {
        _StoreAF(Value, GPRSize);
      } else if (Index >= FPR0Index && Index <= FPR15Index) {
        Ref R = _StoreRegister(Value, VectorSize);
        R->Reg = PhysicalRegister(RegClass::FPRFixed, Index - FPR0Index).Raw;
      } else if (Index == DFIndex) {
        _StoreContextGPR(OpSize::i8Bit, Value, offsetof(Core::CPUState, flags[X86State::RFLAG_DF_RAW_LOC]));
      } else {
        bool Partial = RegCache.Partial & (1ull << Index);
        auto Size = Partial ? OpSize::i64Bit : CacheIndexToOpSize(Index);
        uint64_t NextBit = (1ull << (Index - 1));
        uint32_t Offset = CacheIndexToContextOffset(Index);
        auto Class = CacheIndexClass(Index);
        LOGMAN_THROW_A_FMT(Offset != ~0U, "Invalid offset");

        // Use stp where possible to store multiple values at a time. This accelerates AVX.
        // TODO: this is all really confusing because of backwards iteration,
        // can we peel back that hack?
        const auto SizeInt = IR::OpSizeToSize(Size);
        if ((Bits & NextBit) && !Partial && Size >= OpSize::i32Bit && CacheIndexToContextOffset(Index - 1) == Offset - SizeInt &&
            (Offset - SizeInt) / SizeInt < 64) {
          LOGMAN_THROW_A_FMT(CacheIndexClass(Index - 1) == Class, "construction");
          LOGMAN_THROW_A_FMT((Offset % SizeInt) == 0, "construction");
          Ref ValueNext = RegCache.Value[Index - 1];

          _StoreContextPair(Size, Class, ValueNext, Value, Offset - SizeInt);
          Bits &= ~NextBit;
        } else {
          StoreContextHelper(Size, Class, Value, Offset);
          // If Partial and MMX register, then we need to store all 1s in bits 64-80
          if (Partial && Index >= MM0Index && Index <= MM7Index) {
            _StoreContextGPR(OpSize::i16Bit, Constant(0xFFFF), Offset + 8);
          }
        }
      }

      Bits &= ~(1ull << Index);
    }
  }

  IR::OpSize GetGPROpSize() const {
    return Is64BitMode ? IR::OpSize::i64Bit : IR::OpSize::i32Bit;
  }

protected:
  void RecordX87Use() override {
    CurrentHeader->HasX87 = true;
  }

  void RecordCodeMayChange() override {
    MayHaveChangedCode = true;
  }

  // An instruction can change the form of the carry before an op that can fault. Mark it again in that case.
  void RecordCanFault() override {
    // Optimization passes emit such ops as well.
    if (GuestInstruction.Mark != CarryMark() && GuestInstruction.Mark != InstructionMark::NoInstruction) {
      MarkGuestInstruction();
    }
  }

  void SaveNZCV(IROps Op = OP_DUMMY) override {
    /* Some opcodes are conservatively marked as clobbering flags, but in fact
     * do not clobber flags in certain conditions. Check for that here as an
     * optimization.
     */
    switch (Op) {
    case OP_VFMINSCALARINSERT:
    case OP_VFMAXSCALARINSERT:
      /* On AFP platforms, becomes fmin/fmax and preserves NZCV. Otherwise
       * becomes fcmp and clobbers.
       */
      if (CTX->HostFeatures.SupportsAFP) {
        return;
      }
      break;

    case OP_VLOADVECTORMASKED:
    case OP_VLOADVECTORGATHERMASKED:
    case OP_VLOADVECTORGATHERMASKEDQPS:
    case OP_VSTOREVECTORMASKED:
      /* On ASIMD platforms, the emulation happens to preserve NZCV, unlike the
       * more optimal SVE implementation that clobbers.
       */
      if (!CTX->HostFeatures.SupportsSVE()) {
        return;
      }

      break;
    case OP_REPSCAS:
    case OP_REPCMPS:
      /* Only emitted on the Counter != 0 path where CalculateFlags_SUB immediately
       * overwrites all flags; before the first memory load, NZCV is preserved.
       */
      return;

    case OP_CAS:
      /* On LSE platforms, casal preserves NZCV; LL/SC fallback uses cmp. */
      if (CTX->HostFeatures.SupportsAtomics) {
        return;
      }
      break;
    default: break;
    }

    // Invariant: When executing instructions that clobber NZCV, the flags must
    // be resident in a GPR, which is equivalent to CachedNZCV != nullptr. Get
    // the NZCV which fills the cache if necessary.
    if (CachedNZCV == nullptr) {
      GetNZCV();
    }

    // Assume we'll need a reload.
    NZCVDirty = true;
  }

private:
  // If Node moves the high half of a vector to the low half, returns that vector.
  Ref GetHighHalfSource(Ref Node);

  struct SHA256State {
    Ref ABCD {};
    Ref EFGH {};
    bool operator==(const SHA256State&) const = default;
  };
  // The state that Node has one half of, in x86's order: ABEF with OP_VZIP, and CDGH with OP_VZIP2. CDGH after four rounds is also ABEF
  // after two. The state is made from the operands of SHA256RNDS2 in the same way, so for a half of it, this returns them: the destination
  // as ABCD and the source as EFGH.
  std::optional<SHA256State> MatchSHA256State(Ref Node, IROps ZipOp);
  struct XMMValue;
  std::optional<SHA256State> FindSHA256FourRounds(const XMMValue& Dest, const XMMValue& Src);
  void RemoveDeadSHA256KeyShift();

  // What the last IROp_GuestOpcode of the instruction in this block says about the carry.
  enum class InstructionMark : uint8_t {
    CarryNotInverted,
    CarryInverted,
    None,
    // No guest instruction is being translated.
    NoInstruction,
  };

  // The guest instruction that is being translated.
  struct {
    uint64_t Offset {};
    InstructionMark Mark {InstructionMark::NoInstruction};
    // See LeaveBlockAtOnce
    bool LeaveAtOnce {};
    // The last IROp_GuestOpcode of the instruction
    IROp_GuestOpcode* Op {};
    Ref LiveSMCField {};
    Ref LiveSMCBase {};
    Ref LiveSMCIndex {};
  } GuestInstruction;

  Ref LiveSMCDisplacement(uint8_t Width) {
    return _Sbfe(GetGPROpSize(), Width * 8, 0, GuestInstruction.LiveSMCField);
  }

  InstructionMark CarryMark() const {
    return CFInverted ? InstructionMark::CarryInverted : InstructionMark::CarryNotInverted;
  }

  // The part of the register cache that is written back before every instruction.
  static constexpr uint64_t StaticRegisterMask() {
    const uint64_t GPRMask = ((1ull << (AFIndex - GPR0Index + 1)) - 1) << GPR0Index;
    const uint64_t FPRMask = ((1ull << (FPR15Index - FPR0Index + 1)) - 1) << FPR0Index;
    return GPRMask | FPRMask;
  }

  [[nodiscard]] bool HasPendingBlockState() const {
    return (RegCache.Written & ~StaticRegisterMask()) != 0 || X87FlagCache.DirtyMask != 0;
  }

  [[gnu::noinline]] void MarkGuestInstruction() {
    GuestInstruction.Mark = CarryMark();
    // Upper halves of YMM registers, MMX registers, FS/GS bases, and cached x87 C0-C3 flags stay in the cache until the end of the
    // block. X87StackOptimization does the same with the x87 stack, and adds that to the mark.
    const bool PendingState = !GuestInstruction.LeaveAtOnce && HasPendingBlockState();
    if (PendingState) [[unlikely]] {
      CurrentHeader->HasPendingState = true;
    }
    GuestInstruction.Op = _GuestOpcode(GuestInstruction.Offset, CFInverted, PendingState, GuestInstruction.LeaveAtOnce).first;
  }

  FEX_CONFIG_OPT(ReducedPrecisionMode, X87REDUCEDPRECISION);
  FEX_CONFIG_OPT(UndefinedFlagAcidTest, UNDEFINEDFLAGACIDTEST);

  struct JumpTargetInfo {
    Ref BlockEntry;
    bool HaveEmitted;
    bool IsEntryPoint;
  };

  class FlatJumpTargetMap final {
  public:
    using value_type = std::pair<uint64_t, JumpTargetInfo>;
    using iterator = fextl::vector<value_type>::iterator;
    using const_iterator = fextl::vector<value_type>::const_iterator;

    void clear() {
      Entries.clear();
    }
    void reserve(size_t Capacity) {
      Entries.reserve(Capacity);
    }
    bool empty() const {
      return Entries.empty();
    }
    size_t size() const {
      return Entries.size();
    }

    iterator begin() {
      return Entries.begin();
    }
    iterator end() {
      return Entries.end();
    }
    const_iterator begin() const {
      return Entries.begin();
    }
    const_iterator end() const {
      return Entries.end();
    }

    void emplace_back(uint64_t Key, JumpTargetInfo Value) {
      Entries.emplace_back(Key, Value);
    }

    void SortAndDeduplicate() {
      std::stable_sort(Entries.begin(), Entries.end(),
                       [](const value_type& a, const value_type& b) { return a.first < b.first; });
      auto UniqueEnd = std::unique(Entries.begin(), Entries.end(),
                                   [](const value_type& a, const value_type& b) { return a.first == b.first; });
      Entries.erase(UniqueEnd, Entries.end());
    }

    iterator find(uint64_t Key) {
      if (Entries.empty() || Key < Entries.front().first || Key > Entries.back().first) {
        return Entries.end();
      }
      auto It = std::lower_bound(Entries.begin(), Entries.end(), Key,
                                 [](const value_type& Entry, uint64_t Target) { return Entry.first < Target; });
      if (It != Entries.end() && It->first == Key) {
        return It;
      }
      return Entries.end();
    }

    const_iterator find(uint64_t Key) const {
      if (Entries.empty() || Key < Entries.front().first || Key > Entries.back().first) {
        return Entries.end();
      }
      auto It = std::lower_bound(Entries.begin(), Entries.end(), Key,
                                 [](const value_type& Entry, uint64_t Target) { return Entry.first < Target; });
      if (It != Entries.end() && It->first == Key) {
        return It;
      }
      return Entries.end();
    }

  private:
    fextl::vector<value_type> Entries;
  };

  FEXCore::Context::ContextImpl* CTX {};
  FEXCore::Core::InternalThreadState* Thread;

  constexpr static unsigned FullNZCVMask = (1U << FEXCore::X86State::RFLAG_CF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_ZF_RAW_LOC) |
                                           (1U << FEXCore::X86State::RFLAG_SF_RAW_LOC) | (1U << FEXCore::X86State::RFLAG_OF_RAW_LOC);

  static bool ContainsNZCV(unsigned BitMask) {
    return (BitMask & FullNZCVMask) != 0;
  }

  static bool IsNZCV(unsigned BitOffset) {
    return BitOffset < 32 && ContainsNZCV(1U << BitOffset);
  }

  Ref CachedNZCV {};
  bool NZCVDirty {};

  // Set if the host carry is inverted from the guest carry. This is set after
  // subtraction, because arm64 and x86 have inverted borrow flags, but clear
  // after addition.
  //
  // All CF access needs to maintain this flag. cfinv may be inserted at the end
  // of a block to rectify to the FEX convention (current convention: NOT
  // INVERTED).
  bool CFInverted {};

  // FEX convention for CF at the end of blocks: INVERTED.
  const bool CFInvertedABI {true};

  FlatJumpTargetMap JumpTargets;
  // Every branch leaves the unit, so JumpTargets is empty.
  bool AlwaysLeave {};
  alignas(4) bool HandledLock {false};
  bool MayHaveChangedCode {false};
  bool DecodeFailure {false};
  bool NeedsBlockEnd {false};
  ForceTSOMode ForceTSO {ForceTSOMode::NoOverride};
  // Used during new op bringup
  bool ShouldDump {false};

  using SaveStoreAVXStatePtr = void (OpDispatchBuilder::*)(Ref MemBase);
  using DefaultAVXStatePtr = void (OpDispatchBuilder::*)();
  SaveStoreAVXStatePtr SaveAVXStateFunc {&OpDispatchBuilder::SaveAVXState};
  SaveStoreAVXStatePtr RestoreAVXStateFunc {&OpDispatchBuilder::RestoreAVXState};
  DefaultAVXStatePtr DefaultAVXStateFunc {&OpDispatchBuilder::DefaultAVXState};

  // Opcode helpers for generalizing behavior across VEX and non-VEX variants.

  Ref ADDSUBPOpImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2);

  void AVXVariableShiftImpl(OpcodeArgs, IROps IROp);

  Ref AESKeyGenAssistImpl(OpcodeArgs);

  Ref CVTGPR_To_FPRImpl(OpcodeArgs, IR::OpSize DstElementSize, const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op);

  Ref DPPOpImpl(IR::OpSize DstSize, Ref Src1, Ref Src2, uint8_t Mask, IR::OpSize ElementSize);

  Ref VDPPSOpImpl(OpcodeArgs, const X86Tables::DecodedOperand& Src1, const X86Tables::DecodedOperand& Src2, const X86Tables::DecodedOperand& Imm);

  Ref ExtendVectorElementsImpl(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed);

  Ref HSUBPOpImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2);

  Ref InsertPSOpImpl(OpcodeArgs, const X86Tables::DecodedOperand& Src1, const X86Tables::DecodedOperand& Src2,
                     const X86Tables::DecodedOperand& Imm);

  Ref MPSADBWOpImpl(IR::OpSize SrcSize, Ref Src1, Ref Src2, uint8_t Select);

  Ref PALIGNROpImpl(OpcodeArgs, const X86Tables::DecodedOperand& Src1, const X86Tables::DecodedOperand& Src2,
                    const X86Tables::DecodedOperand& Imm, bool IsAVX);

  void PCMPXSTRXOpImpl(OpcodeArgs, bool IsExplicit, bool IsMask, bool IsAVX);
  Ref PCMPXSTRXPackMask(IR::OpSize ElementSize, Ref VectorMask);
  Ref PCMPXSTRXExpandMask(IR::OpSize ElementSize, Ref PackedMask);
  Ref PCMPXSTRXImplicitInvalidMask(IR::OpSize ElementSize, Ref Src);
  Ref PCMPXSTRXExplicitInvalidMask(IR::OpSize ElementSize, IR::OpSize LengthSize, Ref RawLength);
  Ref PCMPXSTRXImplicitValidVec(IR::OpSize ElementSize, Ref Src, Ref Indices, Ref& OutFlagWord, bool& OutAllInvalid);
  Ref PCMPXSTRXExplicitValidVec(IR::OpSize ElementSize, IR::OpSize LengthSize, Ref RawLength, Ref Indices, Ref& OutFlagWord,
                                bool& OutAllValid, bool& OutAllInvalid);

  Ref PHADDSOpImpl(OpSize Size, Ref Src1, Ref Src2);

  Ref PHMINPOSUWOpImpl(OpcodeArgs);

  Ref PHSUBOpImpl(OpSize Size, Ref Src1, Ref Src2, IR::OpSize ElementSize);

  Ref PHSUBSOpImpl(OpSize Size, Ref Src1, Ref Src2);

  Ref PINSROpImpl(OpcodeArgs, IR::OpSize ElementSize, const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op,
                  const X86Tables::DecodedOperand& Imm);

  Ref PMADDWDOpImpl(IR::OpSize Size, Ref Src1, Ref Src2);

  // PMADDWD of Products and Words, if PMADDUBSW wrote Products and the block does this often enough for a check if both are together a
  // dot product of bytes. Returns false without emitting anything otherwise. Removes the result of PMADDUBSW, so the caller has to
  // write Result to Products.
  bool PMADDWDAsDotProduct(OpcodeArgs, const X86Tables::DecodedOperand& Products, const X86Tables::DecodedOperand& Words, bool Is256Bit,
                           RefPair* Result);

  // True if at least three PMADDWDs from this one on multiply Words by the result of a PMADDUBSW with these Bytes, before something
  // writes to one of the two registers. HasProducts is a bitmask of the XMM registers that have such results now.
  bool HasManyDotProducts(OpcodeArgs, int32_t Bytes, int32_t Words, uint32_t HasProducts) const;

  // For an instruction that writes to an XMM register and can't fault: removes the block's only store of a value to that register, if
  // nothing read the register since and no signal frame could show it. Returns false otherwise.
  bool RemoveOverwrittenStore(Ref Value, int32_t XMM);

  // The value of an XMM register in ARM's order for SHA-1.
  Ref GetSHA1Words(uint32_t XMM);

  // The same for the destination of a SHA-1 instruction that has read its source already and overwrites the destination.
  Ref TakeSHA1Dest(OpcodeArgs);

  // Variable blend helper: elides sign-extension sshr when Mask is already canonical at ElementSize,
  // reuses cached shifted masks per register/width across blends, and folds zero/all-ones/identical blends.
  Ref EmitVariableBlend(IR::OpSize Size, IR::OpSize ElementSize, Ref Mask, int32_t MaskCacheIndex, Ref SrcTrue, Ref SrcFalse);

  // Conservative lookahead: true if XMM is overwritten by a non-faulting register op before any read or
  // faulting op in GuestBlock after Op, so RFCE can delete both AND and ANDN rather than partial-fusing.
  bool IsXMMKilledBeforeReadInGuestBlock(OpcodeArgs, int32_t XMM) const;

  // Fuses 128-bit (M & X) | (~M & Y) / (M & X) ^ (~M & Y) into VBSL when DestXMM overwrites one
  // intermediate register (low half via SRA Load/StoreRegister, high half via direct AVXHigh SSA).
  Ref TryEmitBitwiseSelectLow(OpcodeArgs, int32_t DestXMM, int32_t Src0XMM, int32_t Src1XMM, Ref Src0Load, Ref Src1Load);
  Ref TryEmitBitwiseSelectHigh(int32_t DestXMM, int32_t Src0XMM, int32_t Src1XMM, Ref Src0High, Ref Src1High);

  // Checks once per block if the signed bytes of a register can make PMADDUBSW saturate, if the block uses the register often enough.
  void CheckPMADDUBSWCoefficients(OpcodeArgs, const X86Tables::DecodedOperand& Coefficients, bool Is256Bit);

  // Sets VectorPart::MaySaturate for the halves of an XMM or YMM register that don't have it. CheckHigh is for the upper half.
  void CheckPMADDUBSWSaturation(int32_t LowIndex, bool CheckHigh);

  // Src1Index and Src2Index: see VectorPart.
  Ref PMADDUBSWOpImpl(IR::OpSize Size, Ref Src1, Ref Src2, int32_t Src1Index, int32_t Src2Index);

  Ref VPDPBUSDOpImpl(IR::OpSize Size, Ref Acc, Ref Src1, Ref Src2, bool Saturating);

  Ref VPDPWSSDOpImpl(IR::OpSize Size, Ref Acc, Ref Src1, Ref Src2, bool Saturating);

  Ref PMULHRSWOpImpl(OpSize Size, Ref Src1, Ref Src2);

  Ref PMULHWOpImpl(OpcodeArgs, bool Signed, Ref Src1, Ref Src2);

  Ref PMULLOpImpl(OpSize Size, IR::OpSize ElementSize, bool Signed, Ref Src1, Ref Src2);

  Ref PSADBWOpImpl(IR::OpSize Size, Ref Src1, Ref Src2);

  Ref GeneratePSHUFBMask(IR::OpSize SrcSize);
  Ref PSHUFBOpImpl(IR::OpSize SrcSize, Ref Src1, Ref Src2, Ref MaskVector);

  Ref PSIGNImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src1, Ref Src2);

  Ref PSLLIImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, uint64_t Shift);

  Ref PSLLImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, Ref ShiftVec);

  Ref PSRAOpImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, Ref ShiftVec);

  Ref PSRLDOpImpl(OpcodeArgs, IR::OpSize ElementSize, Ref Src, Ref ShiftVec);

  Ref SHUFOpImpl(IR::OpSize DstSize, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t Shuffle);

  void VMASKMOVOpImpl(OpcodeArgs, IR::OpSize ElementSize, IR::OpSize DataSize, bool IsStore, const X86Tables::DecodedOperand& MaskOp,
                      const X86Tables::DecodedOperand& DataOp);

  void MOVScalarOpImpl(OpcodeArgs, IR::OpSize ElementSize);
  void VMOVScalarOpImpl(OpcodeArgs, IR::OpSize ElementSize);

  Ref VFCMPOpImpl(OpSize Size, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t CompType);

  void VTESTOpImpl(OpSize SrcSize, IR::OpSize ElementSize, Ref Src1, Ref Src2);

  void VectorUnaryDuplicateOpImpl(OpcodeArgs, IROps IROp, IR::OpSize ElementSize);

  // x86 ALU scalar operations operate in three different ways
  // - AVX512: Writemask shenanigans that we don't care about.
  // - AVX/VEX: Two source
  //   - Example 32bit VADDSS Dest, Src1, Src2
  //   - Dest[31:0] = Src1[31:0] + Src2[31:0]
  //   - Dest[127:32] = Src1[127:32]
  // - SSE: Scalar operation inserts in to the low bits, upper bits completely unaffected.
  //   - Example 32bit ADDSS Dest, Src
  //   - Dest[31:0] = Dest[31:0] + Src[31:0]
  //   - Dest[{256,128}:32] = (Unmodified)
  Ref VectorScalarInsertALUOpImpl(OpcodeArgs, IROps IROp, IR::OpSize DstSize, IR::OpSize ElementSize,
                                  const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op, bool ZeroUpperBits);

  Ref VectorScalarUnaryInsertALUOpImpl(OpcodeArgs, IROps IROp, IR::OpSize DstSize, IR::OpSize ElementSize,
                                       const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op, bool ZeroUpperBits);

  Ref InsertCVTGPR_To_FPRImpl(OpcodeArgs, IR::OpSize DstSize, IR::OpSize DstElementSize, const X86Tables::DecodedOperand& Src1Op,
                              const X86Tables::DecodedOperand& Src2Op, bool ZeroUpperBits);

  Ref InsertScalar_CVT_Float_To_FloatImpl(OpcodeArgs, IR::OpSize DstSize, IR::OpSize DstElementSize, IR::OpSize SrcElementSize,
                                          const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op, bool ZeroUpperBits);
  Ref InsertScalarRoundImpl(OpcodeArgs, IR::OpSize DstSize, IR::OpSize ElementSize, const X86Tables::DecodedOperand& Src1Op,
                            const X86Tables::DecodedOperand& Src2Op, uint64_t Mode, bool ZeroUpperBits);

  Ref InsertScalarFCMPOpImpl(OpSize Size, IR::OpSize OpDstSize, IR::OpSize ElementSize, Ref Src1, Ref Src2, uint8_t CompType, bool ZeroUpperBits);

  Ref VectorRoundImpl(OpSize Size, IR::OpSize ElementSize, Ref Src, uint64_t Mode);

  Ref Scalar_CVT_Float_To_FloatImpl(OpcodeArgs, IR::OpSize DstElementSize, IR::OpSize SrcElementSize,
                                    const X86Tables::DecodedOperand& Src1Op, const X86Tables::DecodedOperand& Src2Op);

  Ref CVTFPR_To_GPRImpl(OpcodeArgs, Ref Src, IR::OpSize SrcElementSize, bool HostRoundingMode);

  Ref Vector_CVT_Float_To_Int32Impl(OpcodeArgs, IR::OpSize DstSize, Ref Src, IR::OpSize SrcSize, IR::OpSize SrcElementSize,
                                    bool HostRoundingMode, bool ZeroUpperHalf);

  Ref Vector_CVT_Int_To_FloatImpl(OpcodeArgs, IR::OpSize SrcElementSize, bool Widen);

  void XSaveOpImpl(OpcodeArgs);
  // Calls fn in a block of its own, which only runs if one of the FieldSize bits from BitIndex on is set in the XSAVE/XRSTOR mask in EAX.
  template<typename F>
  void IfXStateRequested(uint32_t BitIndex, F&& fn, uint32_t FieldSize = 1);
  void SaveX87State(OpcodeArgs, Ref MemBase);
  void SaveSSEState(Ref MemBase);
  void SaveMXCSRState(Ref MemBase);
  void SaveAVXState(Ref MemBase);

  void XRstorOpImpl(OpcodeArgs);
  void RestoreX87State(OpcodeArgs, Ref MemBase);
  void RestoreSSEState(Ref MemBase);
  void RestoreMXCSRState(Ref MXCSR);
  void RestoreAVXState(Ref MemBase);
  void DefaultX87State(OpcodeArgs);
  void DefaultSSEState();
  void DefaultAVXState();

  Ref GetMXCSR();

#undef OpcodeArgs

  Ref AppendSegmentOffset(Ref Value, uint32_t Flags, uint32_t DefaultPrefix = 0, bool Override = false);
  // Writes back RCX, RSI or RDI after a repeated string instruction. Counter is the value before the instruction.
  void StoreRepeatedStringRegister(uint32_t GPR, Ref Value, Ref Counter, IR::OpSize AddrSize);
  // Writes back RCX in the loop of a repeated string instruction.
  void StoreStringCounter(Ref Counter, IR::OpSize AddrSize);
  Ref GetSegment(uint32_t Flags, uint32_t DefaultPrefix = FEXCore::X86Tables::DecodeFlags::FLAG_NO_PREFIX, bool Override = false);

  void UpdatePrefixFromSegment(Ref Segment, uint32_t SegmentReg);

  [[gnu::noinline]] Ref ExtractGPRSubreg(Ref Reg, IR::OpSize Size, uint8_t Offset, bool AllowUpperGarbage);
  [[gnu::noinline]] void StoreGPRRegisterPartial(uint32_t GPR, const Ref Src, IR::OpSize Size, uint8_t Offset);
  [[gnu::noinline]] Ref ZExt32To64(Ref Src);

  Ref LoadGPRRegister(uint32_t GPR, IR::OpSize Size = OpSize::iInvalid, uint8_t Offset = 0, bool AllowUpperGarbage = false) {
    const auto GPRSize = GetGPROpSize();
    if (Size == OpSize::iInvalid) {
      Size = GPRSize;
    }
    Ref Reg = LoadGPR(GPR);
    if ((!AllowUpperGarbage && (Size != GPRSize)) || Offset != 0) [[unlikely]] {
      if (Offset == 0 && GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit && IsValueUpper32Zero(Reg)) {
        return Reg;
      }
      return ExtractGPRSubreg(Reg, Size, Offset, AllowUpperGarbage);
    }
    return Reg;
  }

  void StoreGPRRegister(uint32_t GPR, const Ref Src, IR::OpSize Size = OpSize::iInvalid, uint8_t Offset = 0) {
    const auto GPRSize = GetGPROpSize();
    if (Size == OpSize::iInvalid) {
      Size = GPRSize;
    }
    if (Size != GPRSize || Offset != 0) [[unlikely]] {
      StoreGPRRegisterPartial(GPR, Src, Size, Offset);
      return;
    }
    StoreGPRDirect(GPR, Src);
  }

  void StoreXMMRegister(uint32_t XMM, const Ref Src) {
    StoreRegister(XMM, true, Src);
  }

  // Matches semantics around GPR storing that matches `StoreResult_WithOpSize` behaviour.
  void StoreGPRResultWithZExtSemantics(uint32_t GPR, Ref Src, IR::OpSize OpSize) {
    const auto GPRSize = GetGPROpSize();

    if (GPRSize == OpSize::i64Bit && OpSize == OpSize::i32Bit) {
      // If the Source IR op is 64 bits, we need to zext the upper bits unless already known zero.
      // For all other sizes, the upper bits are guaranteed to already be zero.
      if (GetOpSize(Src) == OpSize::i64Bit && !IsValueUpper32Zero(Src)) {
        Src = ARef(Src).Bfe(0, 32).Ref();
      }
      StoreGPRRegister(GPR, Src, GPRSize);
    } else {
      StoreGPRRegister(GPR, Src, std::min(GPRSize, OpSize));
    }
  }

  Ref _GetRelocatedPC(const FEXCore::X86Tables::DecodedOp& Op, int64_t Offset, bool Inline) {
    const auto GPRSize = GetGPROpSize();
    const auto Offs = Op->PC + Op->InstSize + Offset - Entry;
    return Inline ? _InlineEntrypointOffset(GPRSize, Offs) : _EntrypointOffset(GPRSize, Offs);
  }

  Ref GetRelocatedPC(const FEXCore::X86Tables::DecodedOp& Op, int64_t Offset = 0) {
    return _GetRelocatedPC(Op, Offset, false);
  }

  void ExitRelocatedPC(const FEXCore::X86Tables::DecodedOp& Op, int64_t Offset, BranchHint Hint, Ref CallReturnAddress, Ref CallReturnBlock) {
    uint64_t PatchOffset = 0;
    uint64_t PatchSize = 0;
    if (Op->Src[0].IsLiteralPatchable() && Offset && Offset == (int64_t)Op->Src[0].Literal()) {
      PatchOffset = Op->PC + Op->Src[0].Data.LiteralPatchable.FieldOffset;
      PatchSize = Op->Src[0].Data.LiteralPatchable.Width;
    }
    ExitFunction(_GetRelocatedPC(Op, Offset, true /* Inline */), Hint, CallReturnAddress, CallReturnBlock, PatchOffset, PatchSize);
  }

  void ExitRelocatedPC(const FEXCore::X86Tables::DecodedOp& Op, int64_t Offset = 0) {
    ExitRelocatedPC(Op, Offset, BranchHint::None, InvalidNode, InvalidNode);
  }

  // Emit an exit-only stub block immediately after a block terminator that already flushed state.
  void EmitExitStubBlock(IRPair<IROp_CodeBlock> StubBlock, const FEXCore::X86Tables::DecodedOp& Op, int64_t Offset = 0) {
    SetCurrentCodeBlock(StubBlock);
    uint64_t PatchOffset = 0;
    uint64_t PatchSize = 0;
    if (Op->Src[0].IsLiteralPatchable() && Offset && Offset == (int64_t)Op->Src[0].Literal()) {
      PatchOffset = Op->PC + Op->Src[0].Data.LiteralPatchable.FieldOffset;
      PatchSize = Op->Src[0].Data.LiteralPatchable.Width;
    }
    auto NewRIP = _GetRelocatedPC(Op, Offset, true /* Inline */);
    _ExitFunction(GetGPROpSize(), NewRIP, BranchHint::None, InvalidNode, InvalidNode, PatchOffset, PatchSize);
  }

  [[nodiscard]]
  static bool IsOperandMem(const X86Tables::DecodedOperand& Operand, bool Load) {
    // Literals are immediates as sources but memory addresses as destinations.
    return !(Load && (Operand.IsLiteral() || Operand.IsLiteralRelocation() || Operand.IsLiteralPatchable() || Operand.IsLiteralLiveSMC())) &&
           !Operand.IsGPR();
  }

  [[nodiscard]]
  static bool IsNonTSOReg(MemoryAccessType Access, uint8_t Reg) {
    return Access == MemoryAccessType::DEFAULT && Reg == X86State::REG_RSP;
  }

  AddressMode DecodeAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, MemoryAccessType AccessType, bool IsLoad);
  uint64_t CalcAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, bool IsLoad);

  Ref LoadSource(RegClass Class, const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags,
                 const LoadSourceOptions& Options = {}) {
    return LoadSource_WithOpSize(Class, Op, Operand, OpSizeFromSrc(Op), Flags, Options);
  }
  Ref LoadSourceGPR(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags,
                    const LoadSourceOptions& Options = {}) {
    return LoadSource(RegClass::GPR, Op, Operand, Flags, Options);
  }
  Ref LoadSourceFPR(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, uint32_t Flags,
                    const LoadSourceOptions& Options = {}) {
    return LoadSource(RegClass::FPR, Op, Operand, Flags, Options);
  }

  [[gnu::noinline]] Ref LoadSource_WithOpSize_Slow(RegClass Class, const X86Tables::DecodedOp& Op,
                                                   const X86Tables::DecodedOperand& Operand, IR::OpSize OpSize, uint32_t Flags,
                                                   const LoadSourceOptions& Options);
  Ref LoadSource_WithOpSize(RegClass Class, const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize OpSize,
                            uint32_t Flags, const LoadSourceOptions& Options = {}) {
    if (!Options.ForceLoad && !(Op->Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE))) [[likely]] {
      if (Operand.IsGPR()) {
        const auto gpr = Operand.Data.GPR.GPR;
        if (Class == RegClass::GPR) {
          if (gpr < FEXCore::X86State::REG_XMM_0) [[likely]] {
            return LoadGPRRegister(gpr, OpSize, Operand.Data.GPR.HighBits ? 8 : 0, Options.AllowUpperGarbage);
          }
        } else {
          if (gpr >= FEXCore::X86State::REG_XMM_0 && gpr < FEXCore::X86State::REG_MM_0) [[likely]] {
            Ref Reg = LoadXMMRegister(gpr - X86State::REG_XMM_0);
            if (!Options.AllowUpperGarbage && OpSize < OpSize::i128Bit) {
              Reg = _VMov(OpSize, Reg);
            }
            return Reg;
          }
        }
      } else if (Class == RegClass::GPR && Operand.IsLiteral()) {
        const uint64_t Width = Operand.Data.Literal.Size * 8;
        return Constant(Width == 64 ? Operand.Literal() : Operand.Literal() & ((1ULL << Width) - 1));
      }
    }
    return LoadSource_WithOpSize_Slow(Class, Op, Operand, OpSize, Flags, Options);
  }
  Ref LoadSourceGPR_WithOpSize(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize OpSize, uint32_t Flags,
                               const LoadSourceOptions& Options = {}) {
    return LoadSource_WithOpSize(RegClass::GPR, Op, Operand, OpSize, Flags, Options);
  }
  Ref LoadSourceFPR_WithOpSize(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize OpSize, uint32_t Flags,
                               const LoadSourceOptions& Options = {}) {
    return LoadSource_WithOpSize(RegClass::FPR, Op, Operand, OpSize, Flags, Options);
  }

  [[gnu::noinline]] void StoreResult_WithOpSize_Slow(RegClass Class, X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand,
                                                     Ref Src, IR::OpSize OpSize, IR::OpSize Align, MemoryAccessType AccessType);
  void StoreResult_WithOpSize(RegClass Class, X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand, Ref Src, IR::OpSize OpSize,
                              IR::OpSize Align, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    if (Operand.IsGPR()) [[likely]] {
      const auto gpr = Operand.Data.GPR.GPR;
      if (Class == RegClass::GPR) {
        if (gpr < FEXCore::X86State::REG_XMM_0) [[likely]] {
          const auto GPRSize = GetGPROpSize();
          if (GPRSize == OpSize) {
            StoreGPRDirect(gpr, Src);
          } else if (GPRSize == OpSize::i64Bit && OpSize == OpSize::i32Bit) {
            LOGMAN_THROW_A_FMT(!Operand.Data.GPR.HighBits, "Can't handle 32bit store to high 8bit register");
            if (GetOpSize(Src) == OpSize::i64Bit && !IsValueUpper32Zero(Src)) {
              Src = ZExt32To64(Src);
            }
            StoreGPRDirect(gpr, Src);
          } else {
            LOGMAN_THROW_A_FMT(!(GPRSize == OpSize::i32Bit && OpSize > OpSize::i32Bit), "Oops had a {} GPR load", OpSize);
            StoreGPRRegisterPartial(gpr, Src, OpSize, Operand.Data.GPR.HighBits * 8);
          }
          return;
        }
      } else {
        if (gpr >= FEXCore::X86State::REG_XMM_0 && gpr < FEXCore::X86State::REG_MM_0) [[likely]] {
          const auto VectorSize = GetGuestVectorLength();
          if (OpSize == VectorSize || (VectorSize == OpSize::i256Bit && OpSize == OpSize::i128Bit)) [[likely]] {
            StoreXMMRegister(gpr - X86State::REG_XMM_0, Src);
            return;
          }
        }
      }
    }
    StoreResult_WithOpSize_Slow(Class, Op, Operand, Src, OpSize, Align, AccessType);
  }
  void StoreResultGPR_WithOpSize(X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand, Ref Src, IR::OpSize OpSize,
                                 IR::OpSize Align = IR::OpSize::iInvalid, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult_WithOpSize(RegClass::GPR, Op, Operand, Src, OpSize, Align, AccessType);
  }
  void StoreResultFPR_WithOpSize(X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand, Ref Src, IR::OpSize OpSize,
                                 IR::OpSize Align = IR::OpSize::iInvalid, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult_WithOpSize(RegClass::FPR, Op, Operand, Src, OpSize, Align, AccessType);
  }

  void StoreResult(RegClass Class, X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand, Ref Src, OpSize Align,
                   MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult_WithOpSize(Class, Op, Operand, Src, OpSizeFromDst(Op), Align, AccessType);
  }
  void StoreResultGPR(X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand, Ref Src, OpSize Align = OpSize::iInvalid,
                      MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult(RegClass::GPR, Op, Operand, Src, Align, AccessType);
  }
  void StoreResultFPR(X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand, Ref Src, OpSize Align = OpSize::iInvalid,
                      MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult(RegClass::FPR, Op, Operand, Src, Align, AccessType);
  }

  void StoreResult(RegClass Class, X86Tables::DecodedOp Op, Ref Src, OpSize Align, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult(Class, Op, Op->Dest, Src, Align, AccessType);
  }
  void StoreResultGPR(X86Tables::DecodedOp Op, Ref Src, OpSize Align = OpSize::iInvalid, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult(RegClass::GPR, Op, Src, Align, AccessType);
  }
  void StoreResultFPR(X86Tables::DecodedOp Op, Ref Src, OpSize Align = OpSize::iInvalid, MemoryAccessType AccessType = MemoryAccessType::DEFAULT) {
    StoreResult(RegClass::FPR, Op, Src, Align, AccessType);
  }

  // Size of the address calculation of an instruction, before the segment base is added.
  [[nodiscard]]
  IR::OpSize GetAddressSize(uint32_t Flags) const {
    const auto GPRSize = GetGPROpSize();
    return (Flags & X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE) != 0 ? (GPRSize >> 1) : GPRSize;
  }

  // In several instances, it's desirable to get a base address with the segment offset
  // applied to it. This pulls all the common-case appending into a single set of functions.
  [[nodiscard]]
  Ref MakeSegmentAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize OpSize) {
    Ref Mem = LoadSourceGPR_WithOpSize(Op, Operand, OpSize, Op->Flags, {.LoadData = false});
    return AppendSegmentOffset(Mem, Op->Flags);
  }
  [[nodiscard]]
  Ref MakeSegmentAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand) {
    return MakeSegmentAddress(Op, Operand, OpSizeFromSrc(Op));
  }
  [[nodiscard]]
  Ref MakeSegmentAddress(X86State::X86Reg Reg, uint32_t Flags, uint32_t DefaultPrefix = 0, bool Override = false) {
    // Only the lower half of the register is the address with the address size prefix.
    Ref Address = LoadGPRRegister(Reg, GetAddressSize(Flags));
    return AppendSegmentOffset(Address, Flags, DefaultPrefix, Override);
  }

  constexpr OpSize GetGuestVectorLength() const {
    return (CTX->HostFeatures.SupportsSVE256() && CTX->HostFeatures.SupportsAVX()) ? OpSize::i256Bit : OpSize::i128Bit;
  }

  [[nodiscard]]
  static uint32_t GPROffset(X86State::X86Reg reg) {
    LOGMAN_THROW_A_FMT(reg <= X86State::X86Reg::REG_R15, "Invalid reg used");
    return static_cast<uint32_t>(ARRAY_OFFSETOF(Core::CPUState, gregs, reg));
  }

  [[nodiscard]]
  static uint32_t MMBaseOffset() {
    return static_cast<uint32_t>(offsetof(Core::CPUState, mm[0][0]));
  }

  [[nodiscard]]
  uint8_t GetDstSize(X86Tables::DecodedOp Op) const {
    const uint32_t DstSizeFlag = X86Tables::DecodeFlags::GetSizeDstFlags(Op->Flags);
    LOGMAN_THROW_A_FMT(DstSizeFlag != 0 && DstSizeFlag != X86Tables::DecodeFlags::SIZE_MASK, "Invalid destination size for op");
    return 1u << (DstSizeFlag - 1);
  }
  [[nodiscard]]
  uint8_t GetSrcSize(X86Tables::DecodedOp Op) const {
    const uint32_t SrcSizeFlag = X86Tables::DecodeFlags::GetSizeSrcFlags(Op->Flags);
    LOGMAN_THROW_A_FMT(SrcSizeFlag != 0 && SrcSizeFlag != X86Tables::DecodeFlags::SIZE_MASK, "Invalid destination size for op");
    return 1u << (SrcSizeFlag - 1);
  }
  [[nodiscard]]
  uint32_t GetDstBitSize(X86Tables::DecodedOp Op) const {
    return GetDstSize(Op) * 8;
  }
  [[nodiscard]]
  uint32_t GetSrcBitSize(X86Tables::DecodedOp Op) const {
    return GetSrcSize(Op) * 8;
  }
  [[nodiscard]]
  IR::OpSize OpSizeFromDst(X86Tables::DecodedOp Op) const {
    return IR::SizeToOpSize(GetDstSize(Op));
  }
  [[nodiscard]]
  IR::OpSize OpSizeFromSrc(X86Tables::DecodedOp Op) const {
    return IR::SizeToOpSize(GetSrcSize(Op));
  }

  // Set flag tracking to prepare for an operation that directly writes NZCV.
  void HandleNZCVWrite() {
    DropLazyPFAF();
    CachedNZCV = nullptr;
    NZCVDirty = false;
  }

  // Set flag tracking to prepare for a read-modify-write operation on NZCV.
  void HandleNZCV_RMW() {
    CalculateDeferredFlags();

    if (NZCVDirty && CachedNZCV) {
      _StoreNZCV(CachedNZCV);
    }

    HandleNZCVWrite();
  }

  // Special case of the above where we are known to zero C/V
  void HandleNZ00Write() {
    HandleNZCVWrite();

    // Host carry will be implicitly zeroed, and we want guest carry zeroed as
    // well. So do not invert.
    CFInverted = false;
  }

  Ref GetNZCV() {
    if (!CachedNZCV) {
      CachedNZCV = _LoadNZCV();
    }

    if (LazyPFDirty || LazyAFDirty) {
      // Whole NZCV wanted: put the pending PF/AF in the cached copy, which is
      // stored as usual. They stay known for later readers.
      Ref NZCV = CachedNZCV;
      if (LazyPFDirty) {
        NZCV = _Bfi(OpSize::i32Bit, 1, APFLG_PF_BIT, NZCV, LazyPF);
      }
      if (LazyAFDirty) {
        NZCV = _Bfi(OpSize::i32Bit, 1, APFLG_AF_BIT, NZCV, LazyAF);
      }
      LazyPFDirty = false;
      LazyAFDirty = false;
      CachedNZCV = NZCV;
      NZCVDirty = true;
    }

    return CachedNZCV;
  }

  void SetNZCV(Ref Value) {
    DropLazyPFAF();
    CachedNZCV = Value;
    NZCVDirty = true;
  }

  void ZeroNZCV() {
    DropLazyPFAF();
    CachedNZCV = Constant(0);
    NZCVDirty = true;
    CFInverted = false;
  }

  bool APFLG() const {
    return CTX->HostFeatures.SupportsAPFLG;
  }

  // APFLG: operands of the pending AF, consumed by the next CalculatePF.
  struct {
    Ref Src1, Src2;
  } PendingAF {};

  // APFLG: known 0/1 values of PF/AF, used by readers instead of NZCV. A
  // dirty one is not in NZCV yet: flushes store it with StoreAPFLG, which the
  // dead-flag pass drops when a later flag write overwrites it.
  Ref LazyPF {};
  Ref LazyAF {};
  // !LazyPF when the producer has it for free, else nullptr.
  Ref LazyPFInv {};
  bool LazyPFDirty {};
  bool LazyAFDirty {};

  // COMISS and similar clear SF, OF and AF, and set PF = ZF & CF. True behind them until any flag is written.
  bool FloatCompareFlags {};
  // LAHF behind such a compare: the new RAX, and a value with AH in bits 0 to 7 that has the PF of `test ah, 0x44` in bit 9.
  Ref FloatCompareRAX {};
  Ref FloatCompareAH {};
  // The same value behind that TEST, until any flag is written.
  Ref FloatComparePF {};

  void DropFloatCompareFlags() {
    FloatCompareFlags = false;
    FloatComparePF = nullptr;
  }

  void DropLazyPFAF() {
    DropFloatCompareFlags();
    LazyPF = nullptr;
    LazyAF = nullptr;
    LazyPFInv = nullptr;
    LazyPFDirty = false;
    LazyAFDirty = false;
  }

  // APFLG: set 0/1 values of PF and/or AF (nullptr keeps the flag).
  void SetAPFLGBits(Ref PF, Ref AF, Ref PFInv = nullptr) {
    DropFloatCompareFlags();
    if (PF) {
      LazyPF = PF;
      LazyPFInv = PFInv;
      LazyPFDirty = true;
    }
    if (AF) {
      LazyAF = AF;
      LazyAFDirty = true;
    }
  }

  // Put dirty PF/AF into host NZCV; the host copy of NZCV is current.
  [[gnu::noinline]] void StoreLazyPFAFSlow() {
    uint64_t AF {};
    if (LazyPFDirty && LazyAFDirty && IsValueConstant(WrapNode(LazyAF), &AF) && AF == 0) {
      // COMISS and friends: with AF = 0 the host needs !PF, which the producer often has.
      uint64_t PF {};
      if (!LazyPFInv && IsValueConstant(WrapNode(LazyPF), &PF)) {
        _StoreAPFLG(_InlineConstant(PF ? 1 : 0), _InlineConstant(0), 3);
      } else {
        _StoreAPFLG(LazyPFInv ? LazyPFInv : LazyPF, _InlineConstant(0), LazyPFInv ? 7 : 3);
      }
    } else {
      _StoreAPFLG(LazyPFDirty ? LazyPF : Invalid(), LazyAFDirty ? LazyAF : Invalid(), (LazyPFDirty ? 1 : 0) | (LazyAFDirty ? 2 : 0));
    }
    LazyPFDirty = false;
    LazyAFDirty = false;
  }

  void StoreLazyPFAF() {
    if (LazyPFDirty || LazyAFDirty) [[unlikely]] {
      StoreLazyPFAFSlow();
    }
  }

  Ref GetAPFLGBit(unsigned Bit) {
    if (Bit == APFLG_PF_BIT && LazyPF) {
      return LazyPF;
    }
    if (Bit == APFLG_AF_BIT && LazyAF) {
      return LazyAF;
    }
    return _Bfe(OpSize::i32Bit, 1, Bit, GetNZCV());
  }

  void SetNZ_ZeroCV(IR::OpSize SrcSize, Ref Res, bool SetPF = false) {
    HandleNZ00Write();

    // x - 0 = x. NZ set according to Res. C always set. V always unset. This
    // matches what we want since we want carry inverted.
    //
    // This is currently worse for 8/16-bit, but that should be optimized. TODO
    if (SrcSize >= OpSize::i32Bit) {
      if (SetPF) {
        CalculatePFAFFromHost(SubWithFlags(SrcSize, Res, (uint64_t)0));
      } else {
        _SubNZCV(SrcSize, Res, Constant(0));
      }

      CFInverted = true;
    } else {
      _TestNZ(SrcSize, Res, Res);
      CFInverted = false;

      if (SetPF) {
        CalculatePFAFFromHost(Res);
      }
    }
  }

  void SetNZP_ZeroCV(IR::OpSize SrcSize, Ref Res) {
    SetNZ_ZeroCV(SrcSize, Res, true);
  }

  void InsertNZCV(unsigned BitOffset, Ref Value, signed FlagOffset, bool MustMask) {
    signed Bit = IndexNZCV(BitOffset);

    // Heuristic to choose rmif vs msr.
    bool PreferRmif = !NZCVDirty || FlagOffset || MustMask;

    if (CTX->HostFeatures.SupportsFlagM && PreferRmif) {
      // Update NZCV
      if (NZCVDirty && CachedNZCV) {
        _StoreNZCV(CachedNZCV);
      }

      CachedNZCV = nullptr;
      NZCVDirty = false;

      // Insert as NZCV.
      signed RmifBit = Bit - 28;
      _RmifNZCV(Value, (64 + FlagOffset - RmifBit) % 64, 1u << RmifBit);
      CachedNZCV = nullptr;
    } else {
      // Insert as GPR
      if (FlagOffset || MustMask) {
        Value = _Bfe(OpSize::i64Bit, 1, FlagOffset, Value);
      }

      SetNZCV(_Bfi(OpSize::i32Bit, 1, Bit, GetNZCV(), Value));
    }
  }

  // If we don't care about N/C/V and just need Z, we can test with a simple
  // mask without any shifting.
  void SetZ_InvalidateNCV(IR::OpSize Size, Ref Src) {
    HandleNZCVWrite();
    CFInverted = true;

    if (Size < OpSize::i32Bit) {
      _TestNZ(OpSize::i32Bit, Src, _InlineConstant((1u << (IR::OpSizeAsBits(Size))) - 1));
    } else {
      _TestNZ(Size, Src, Src);
    }
  }

  // Ensure the carry invert flag matches the desired form. Used before an
  // operation reading carry or at the end of a block.
  void RectifyCarryInvert(bool RequiredInvert) {
    if (CFInverted != RequiredInvert) {
      if (CTX->HostFeatures.SupportsFlagM && !NZCVDirty) {
        // Invert as NZCV.
        _CarryInvert();
        CachedNZCV = nullptr;
      } else {
        // Invert as a GPR
        unsigned Bit = IndexNZCV(FEXCore::X86State::RFLAG_CF_RAW_LOC);
        SetNZCV(_Xor(OpSize::i32Bit, GetNZCV(), Constant(1u << Bit)));
        CalculateDeferredFlags();
      }

      CFInverted ^= true;
    }

    LOGMAN_THROW_A_FMT(CFInverted == RequiredInvert, "post condition");
  }

  void CarryInvert() {
    DropFloatCompareFlags();
    CFInverted ^= true;
  }

  template<unsigned BitOffset>
  void SetRFLAG(Ref Value, unsigned ValueOffset = 0, bool MustMask = false) {
    SetRFLAG(Value, BitOffset, ValueOffset, MustMask);
  }

  void SetCFDirect(Ref Value, unsigned ValueOffset = 0, bool MustMask = false) {
    Value = _Xor(OpSize::i64Bit, Value, _InlineConstant(1ull << ValueOffset));
    SetRFLAG(Value, X86State::RFLAG_CF_RAW_LOC, ValueOffset, MustMask);
    CFInverted = true;
  }

  // Set CF directly to the given 0/1 value. This needs to respect the
  // invert. We use a subtraction:
  //
  //     0 - x = 0 + (~x) + 1.
  //
  // If x = 0, then 0 + (~0) + 1 = 0x100000000 so hardware C is set.
  // If x = 1, then 0 + (~1) + 1 = 0x0ffffffff so hardware C is not set.
  void SetCFDirect_InvalidateNZV(Ref Value, unsigned ValueOffset = 0, bool MustMask = false) {
    if (ValueOffset || MustMask) {
      Value = _Bfe(OpSize::i64Bit, 1, ValueOffset, Value);
    }

    HandleNZCVWrite();
    _SubNZCV(OpSize::i32Bit, Constant(0), Value);
    CFInverted = true;
  }

  void SetCFInverted(Ref Value, unsigned ValueOffset = 0, bool MustMask = false) {
    SetRFLAG(Value, X86State::RFLAG_CF_RAW_LOC, ValueOffset, MustMask);
    CFInverted = true;
  }

  void SetRFLAG(Ref Value, unsigned BitOffset, unsigned ValueOffset = 0, bool MustMask = false) {
    DropFloatCompareFlags();

    if (IsNZCV(BitOffset)) {
      InsertNZCV(BitOffset, Value, ValueOffset, MustMask);
      return;
    }

    if (BitOffset == FEXCore::X86State::RFLAG_DF_RAW_LOC) {
      // For DF, we need to transform 0/1 into 1/-1.
      // Sign-extending the DF bit yields 0 (for 0) or -1 (for 1); ORing 1 yields +1 or -1.
      if (ValueOffset || MustMask) {
        StoreDF(_Or(OpSize::i64Bit, _Sbfe(OpSize::i64Bit, 1, ValueOffset, Value), _InlineConstant(1)));
      } else {
        StoreDF(_SubShift(OpSize::i64Bit, Constant(1), Value, ShiftType::LSL, 1));
      }
      return;
    }

    if (BitOffset == FEXCore::X86State::RFLAG_TF_RAW_LOC) {
      auto PackedTF = _LoadContextGPR(OpSize::i8Bit, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, BitOffset));
      // Preserve bit 1 (the unblocked/active bit) when updating bit 0 (architectural TF):
      // - Unsetting TF while active leaves bit 1 set so the pending trap still fires after this instruction.
      // - Setting TF while already active keeps bit 1 set so the trap is not suppressed (e.g. popfq/iretq TF=1 -> TF=1).
      auto NewPackedTF = _Bfxil(OpSize::i32Bit, 1, ValueOffset, PackedTF, Value);
      _StoreContextGPR(OpSize::i8Bit, NewPackedTF, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, BitOffset));
      return;
    }

    if (ValueOffset || MustMask) {
      Value = _Bfe(OpSize::i32Bit, 1, ValueOffset, Value);
    }

    if (BitOffset == FEXCore::X86State::RFLAG_PF_RAW_LOC) {
      LOGMAN_THROW_A_FMT(!APFLG(), "raw PF write with APFLG");
      StoreRegister(Core::CPUState::PF_AS_GREG, false, Value);
    } else if (BitOffset == FEXCore::X86State::RFLAG_AF_RAW_LOC) {
      LOGMAN_THROW_A_FMT(!APFLG(), "raw AF write with APFLG");
      StoreRegister(Core::CPUState::AF_AS_GREG, false, Value);
    } else if (BitOffset < 32 && ((1U << BitOffset) & FEXCore::X86State::RFLAG_MISC_MASK)) {
      Ref Misc = _LoadContextGPR(OpSize::i32Bit, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_MISC_LOC));
      Misc = _Bfi(OpSize::i32Bit, 1, BitOffset, Misc, Value);
      _StoreContextGPR(OpSize::i32Bit, Misc, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_MISC_LOC));
    } else if (const int X87Idx = X87FlagCacheIndex(BitOffset); X87Idx >= 0) {
      const uint8_t Bit = static_cast<uint8_t>(1U << X87Idx);
      X87FlagCache.Value[X87Idx] = Value;
      X87FlagCache.CachedMask |= Bit;
      X87FlagCache.DirtyMask |= Bit;
      uint64_t ConstVal {};
      if (IsValueConstant(WrapNode(Value), &ConstVal) && ConstVal == 0) {
        X87FlagCache.ConstZeroMask |= Bit;
      } else {
        X87FlagCache.ConstZeroMask &= ~Bit;
      }
    } else {
      _StoreContextGPR(OpSize::i8Bit, Value, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, BitOffset));
    }
  }

  void SetAF(unsigned K) {
    if (APFLG()) {
      SetAPFLGBits(nullptr, Constant(K));
      return;
    }

    // AF is stored in bit 4 of the AF flag byte, with garbage in the other
    // bits. This allows us to defer the extract in the usual case. When it is
    // read, bit 4 is extracted.  In order to write a constant value of AF, that
    // means we need to left-shift here to compensate.
    SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Constant(K << 4));
  }

  void ZeroPF_AF();

  void InvalidateAF() {
    LazyAF = nullptr;
    LazyAFDirty = false;
    _InvalidateFlags((1u << X86State::RFLAG_AF_RAW_LOC));
    InvalidateReg(Core::CPUState::AF_AS_GREG);
  }

  void InvalidatePF_AF() {
    DropLazyPFAF();
    _InvalidateFlags((1u << X86State::RFLAG_PF_RAW_LOC) | (1u << X86State::RFLAG_AF_RAW_LOC));
    InvalidateReg(Core::CPUState::PF_AS_GREG);
    InvalidateReg(Core::CPUState::AF_AS_GREG);
  }

  // Sets the desired flags to zero when acid test is enabled.
  // Not meant to be fast, just meant to produce consistent results.
  void AcidTestFlags(unsigned BitOffset = 0, unsigned BitOffset2 = 0, unsigned BitOffset3 = 0, unsigned BitOffset4 = 0,
                     unsigned BitOffset5 = 0, unsigned BitOffset6 = 0) {
    if (!UndefinedFlagAcidTest) [[likely]] {
      return;
    }

    unsigned BitFlags {};
    if (BitOffset) {
      BitFlags |= 1U << BitOffset;
    }
    if (BitOffset2) {
      BitFlags |= 1U << BitOffset2;
    }
    if (BitOffset3) {
      BitFlags |= 1U << BitOffset3;
    }
    if (BitOffset4) {
      BitFlags |= 1U << BitOffset4;
    }
    if (BitOffset5) {
      BitFlags |= 1U << BitOffset5;
    }
    if (BitOffset6) {
      BitFlags |= 1U << BitOffset6;
    }

    auto Flag = Constant(0);
    if (APFLG() && (BitFlags & (1U << X86State::RFLAG_AF_RAW_LOC))) {
      // APFLG keeps AF in NZCV.
      SetAPFLGBits(nullptr, Flag);
      BitFlags &= ~(1U << X86State::RFLAG_AF_RAW_LOC);
    }
    if (BitFlags & (1U << X86State::RFLAG_SF_RAW_LOC)) {
      SetRFLAG(Flag, FEXCore::X86State::RFLAG_SF_RAW_LOC);
    }
    if (BitFlags & (1U << X86State::RFLAG_ZF_RAW_LOC)) {
      SetRFLAG(Flag, FEXCore::X86State::RFLAG_ZF_RAW_LOC);
    }
    if (BitFlags & (1U << X86State::RFLAG_CF_RAW_LOC)) {
      SetRFLAG(Flag, FEXCore::X86State::RFLAG_CF_RAW_LOC);
    }
    if (BitFlags & (1U << X86State::RFLAG_OF_RAW_LOC)) {
      SetRFLAG(Flag, FEXCore::X86State::RFLAG_OF_RAW_LOC);
    }
    if (BitFlags & (1U << X86State::RFLAG_AF_RAW_LOC)) {
      SetRFLAG(Flag, FEXCore::X86State::RFLAG_AF_RAW_LOC);
    }
    if (BitFlags & (1U << X86State::RFLAG_AF_RAW_LOC)) {
      SetRFLAG(Flag, FEXCore::X86State::RFLAG_AF_RAW_LOC);
    }
  }

  [[nodiscard]]
  static CondClass CondForNZCVBit(unsigned BitOffset, bool Invert) {
    switch (BitOffset) {
    case X86State::RFLAG_SF_RAW_LOC: return Invert ? CondClass::PL : CondClass::MI;
    case X86State::RFLAG_ZF_RAW_LOC: return Invert ? CondClass::NEQ : CondClass::EQ;
    case X86State::RFLAG_CF_RAW_LOC: return Invert ? CondClass::ULT : CondClass::UGE;
    case X86State::RFLAG_OF_RAW_LOC: return Invert ? CondClass::FNU : CondClass::FU;
    default: FEX_UNREACHABLE;
    }
  }

  /* Layout of cache indices. We use a single 64-bit bitmask for the cache */
  static const int GPR0Index = 0;
  static const int GPR15Index = 15;
  static const int PFIndex = 16;
  static const int AFIndex = 17;
  /* Gap 18..19 */
  /* Note this range is only valid if MMXState = MMXState_MMX */
  static const int MM0Index = 20;
  static const int MM7Index = 27;
  static const int FSBaseIndex = 28;
  static const int GSBaseIndex = 29;
  /* Gap 30 */
  static const int DFIndex = 31;
  static const int FPR0Index = 32;
  static const int FPR15Index = 47;
  static const int AVXHigh0Index = 48;
  static const int AVXHigh15Index = 63;

  [[nodiscard]]
  static uint32_t CacheIndexToContextOffset(int Index) {
    switch (Index) {
    case MM0Index ... MM7Index: return ARRAY_OFFSETOF(FEXCore::Core::CPUState, mm, Index - MM0Index);
    case FSBaseIndex: return offsetof(FEXCore::Core::CPUState, fs_cached);
    case GSBaseIndex: return offsetof(FEXCore::Core::CPUState, gs_cached);
    case AVXHigh0Index ... AVXHigh15Index: return ARRAY_OFFSETOF(FEXCore::Core::CPUState, avx_high, Index - AVXHigh0Index);
    default: return ~0U;
    }
  }

  [[nodiscard]]
  static RegClass CacheIndexClass(int Index) {
    if ((Index >= MM0Index && Index <= MM7Index) || Index >= FPR0Index) {
      return RegClass::FPR;
    } else {
      return RegClass::GPR;
    }
  }

  [[nodiscard]]
  static IR::OpSize CacheIndexToOpSize(int Index) {
    // MMX registers are rounded up to 128-bit since they are shared with 80-bit
    // x87 registers, even though MMX is logically only 64-bit.
    if (Index >= AVXHigh0Index || ((Index >= MM0Index && Index <= MM7Index))) {
      return OpSize::i128Bit;
    } else {
      return OpSize::i8Bit;
    }
  }

  struct {
    uint64_t Cached;
    uint64_t Written;

    // Indicates that Value contains only the lower 64-bit of the full 80-bit
    // register. Used for MMX/x87 optimization.
    uint64_t Partial;

    // Bitmask of register indices whose LastDef/PrevDef/LastDefIndex/PrevDefIndex/XMMWrites
    // entries were written in the current block and must be cleared on flush.
    uint64_t LastDefValid;

    Ref Value[64];

    // Keep track of where each register was last written to within the current block,
    // for use in peephole optimizations.
    Ref LastDef[64];
    // Only for the GPRs, as the XMM registers have XMMWrites: the index of each Op in LastDef,
    // and the write before LastDef.
    uint32_t LastDefIndex[16];
    Ref PrevDef[16];
    uint32_t PrevDefIndex[16];

    // The last writes of each XMM register, the newest first. Since is the ID that the next IR node had at that time, so a LoadRegister
    // with a lower ID gets an older value. 0 if there was no such write. LLVM's SHA-256 code needs the fourth one: it writes up to
    // three times to the register that it copied the key from, before the second SHA256RNDS2.
    struct XMMWrite {
      Ref Def;
      uint32_t Since;
    };
    std::array<XMMWrite, 4> XMMWrites[16];

    // The index of the current instruction in the current block.
    uint32_t Index;

    // The ID of the first IR node after XMMWrites was cleared. Older loads can't be traced.
    uint32_t FirstNode;

    // Vector registers (slots 0..15: XMM0..15 / FPR0..15, slots 16..31: AVXHigh0..15)
    // whose lanes are known canonical masks (all-0 or all-1 at width CanonMaskWidth[slot]),
    // known all-zero, or known all-ones. XMMWrites tells whether a LoadRegister node gets that value.
    uint32_t CanonMaskValid;
    IR::OpSize CanonMaskWidth[32];
    uint32_t VectorZeroValid;
    uint32_t VectorAllOnesValid;

    // GPRs (0..15) whose upper 32 bits [63:32] are known to be zero in the current block,
    // and the ID of the first IR node after the write so older LoadRegister nodes are never misclassified.
    uint16_t Upper32Zero;
    uint32_t Upper32ZeroSince[16];
  } RegCache {};

  // The ID that the next IR node gets
  uint32_t NextNodeID() const {
    return DualListData.ListSize() / sizeof(OrderedNode);
  }

  bool IsValueUpper32Zero(Ref Node, uint32_t Depth = 0) {
    if (!Is64BitMode || !Node || Node == InvalidNode) {
      return false;
    }
    const auto Wrapped = WrapNode(Node);
    const auto* Header = GetOpHeader(Wrapped);
    switch (Header->Op) {
    case OP_CONSTANT: {
      const auto* ConstOp = Header->C<IR::IROp_Constant>();
      return ConstOp->Pad == ConstPad::NoPad && (ConstOp->Constant >> 32) == 0;
    }
    case OP_INLINECONSTANT: return (Header->C<IR::IROp_InlineConstant>()->Constant >> 32) == 0;
    case OP_LOADREGISTER: {
      const auto* Load = Header->C<IR::IROp_LoadRegister>();
      return Load->Class == RegClass::GPR && Load->Reg < 16 && ((RegCache.Upper32Zero >> Load->Reg) & 1U) != 0 &&
             Wrapped.ID().Value >= RegCache.Upper32ZeroSince[Load->Reg];
    }
    case OP_COPY: return Depth < 4 && IsValueUpper32Zero(UnwrapNode(Header->Args[0]), Depth + 1);
    case OP_BFE: return Header->C<IR::IROp_Bfe>()->Width <= 32;
    case OP_BFI: {
      if (Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit) {
        return true;
      }
      const auto* Bfi = Header->C<IR::IROp_Bfi>();
      return Depth < 4 && (Bfi->lsb + Bfi->Width) <= 32 && IsValueUpper32Zero(UnwrapNode(Bfi->Dest), Depth + 1);
    }
    case OP_BFXIL: {
      if (Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit) {
        return true;
      }
      const auto* Bfxil = Header->C<IR::IROp_Bfxil>();
      return Depth < 4 && Bfxil->Width <= 32 && IsValueUpper32Zero(UnwrapNode(Bfxil->Dest), Depth + 1);
    }
    case OP_AND:
      if (Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit) {
        return true;
      }
      if (Header->Size == OpSize::i64Bit && Depth < 4) {
        return IsValueUpper32Zero(UnwrapNode(Header->Args[0]), Depth + 1) || IsValueUpper32Zero(UnwrapNode(Header->Args[1]), Depth + 1);
      }
      return false;
    case OP_LSHR:
      if (Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit) {
        return true;
      }
      if (Header->Size == OpSize::i64Bit) {
        const auto* ShiftH = GetOpHeader(Header->Args[1]);
        if (ShiftH->Op == OP_CONSTANT) {
          const auto* ConstOp = ShiftH->C<IR::IROp_Constant>();
          return ConstOp->Pad == ConstPad::NoPad && (ConstOp->Constant & 63U) >= 32U;
        }
        if (ShiftH->Op == OP_INLINECONSTANT) {
          return (ShiftH->C<IR::IROp_InlineConstant>()->Constant & 63U) >= 32U;
        }
      }
      return false;
    case OP_NZCVSELECT: {
      if (Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit) {
        return true;
      }
      const auto* Sel = Header->C<IR::IROp_NZCVSelect>();
      return Depth < 4 && IsValueUpper32Zero(UnwrapNode(Sel->TrueVal), Depth + 1) && IsValueUpper32Zero(UnwrapNode(Sel->FalseVal), Depth + 1);
    }
    case OP_SELECT: {
      if (Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit) {
        return true;
      }
      const auto* Sel = Header->C<IR::IROp_Select>();
      return Depth < 4 && IsValueUpper32Zero(UnwrapNode(Sel->TrueVal), Depth + 1) && IsValueUpper32Zero(UnwrapNode(Sel->FalseVal), Depth + 1);
    }
    case OP_CRC32:
    case OP_POPCOUNT:
    case OP_FINDLSB:
    case OP_FINDMSB:
    case OP_FINDTRAILINGZEROES:
    case OP_COUNTLEADINGZEROES: return true;
    case OP_LOADMEM:
      return Header->C<IR::IROp_LoadMem>()->Class == RegClass::GPR && Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit;
    case OP_LOADMEMTSO:
      return Header->C<IR::IROp_LoadMemTSO>()->Class == RegClass::GPR && Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit;
    case OP_LOADCONTEXT:
      return Header->C<IR::IROp_LoadContext>()->Class == RegClass::GPR && Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit;
    case OP_LOADCONTEXTINDEXED:
      return Header->C<IR::IROp_LoadContextIndexed>()->Class == RegClass::GPR && Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit;
    case OP_ADD:
    case OP_SUB:
    case OP_ADDWITHFLAGS:
    case OP_SUBWITHFLAGS:
    case OP_ADDSHIFT:
    case OP_SUBSHIFT:
    case OP_ADC:
    case OP_ADCWITHFLAGS:
    case OP_ADCZERO:
    case OP_ADCZEROWITHFLAGS:
    case OP_SBB:
    case OP_SBBWITHFLAGS:
    case OP_NEG:
    case OP_OR:
    case OP_XOR:
    case OP_ANDN:
    case OP_NOT:
    case OP_ORLSHL:
    case OP_ORLSHR:
    case OP_ORNROR:
    case OP_ANDWITHFLAGS:
    case OP_ANDSHIFT:
    case OP_XORSHIFT:
    case OP_XORNSHIFT:
    case OP_LSHL:
    case OP_ASHR:
    case OP_ROR:
    case OP_EXTR:
    case OP_MUL:
    case OP_UMUL:
    case OP_MULADD:
    case OP_MULSUB:
    case OP_MULH:
    case OP_UMULH:
    case OP_SBFE:
    case OP_REV:
    case OP_RBIT:
    case OP_SMIN:
    case OP_SMAX:
    case OP_UMIN:
    case OP_UMAX:
    case OP_ABS:
    case OP_NZCVSELECTINCREMENT:
    case OP_LOADMEMSIGNED:
    case OP_VEXTRACTTOGPR:
    case OP_FLOAT_TOGPR_ZS:
    case OP_CAS:
    case OP_ATOMICSWAP:
    case OP_ATOMICFETCHADD:
    case OP_ATOMICFETCHSUB:
    case OP_ATOMICFETCHAND:
    case OP_ATOMICFETCHCLR:
    case OP_ATOMICFETCHOR:
    case OP_ATOMICFETCHXOR:
    case OP_ATOMICFETCHNEG:
    case OP_PARITY: return Header->Size >= OpSize::i8Bit && Header->Size <= OpSize::i32Bit;
    default: return false;
    }
  }

  // Returns the widest lane size (i8Bit..i128Bit) for which every lane of Node is known to be
  // strictly all-0 or all-1 (canonical blend/compare mask), or OpSize::iUnsized if unknown.
  // Because iUnsized(0) < i8Bit(1) < i16Bit(2) < i32Bit(4) < i64Bit(8) < i128Bit(16),
  // a canonical mask of width W is valid for any blend with ElementSize <= W.
  IR::OpSize GetCanonicalMaskWidth(Ref Node, uint32_t Depth = 0) {
    if (!Node || Node == InvalidNode || Depth > 4) {
      return OpSize::iUnsized;
    }
    const auto* Header = GetOpHeader(WrapNode(Node));
    switch (Header->Op) {
    case OP_LOADNAMEDVECTORCONSTANT: {
      const auto* Const = Header->C<IR::IROp_LoadNamedVectorConstant>();
      return Const->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO ? OpSize::i128Bit : OpSize::iUnsized;
    }
    case OP_VECTORIMM: {
      const auto* Imm = Header->C<IR::IROp_VectorImm>();
      if (Imm->Immediate == 0) {
        return OpSize::i128Bit;
      }
      if ((Header->ElementSize == OpSize::i8Bit && Imm->Immediate == 0xFF && Imm->ShiftAmount == 0 && !Imm->Do64BitExpansion) ||
          (Imm->Do64BitExpansion && Imm->Immediate == 0xFF)) {
        return OpSize::i128Bit;
      }
      if (Imm->Do64BitExpansion) {
        const uint8_t Lo = Imm->Immediate & 0x0F;
        const uint8_t Hi = (Imm->Immediate >> 4) & 0x0F;
        if ((Lo == 0x0 || Lo == 0xF) && (Hi == 0x0 || Hi == 0xF)) {
          return OpSize::i32Bit;
        }
        return OpSize::i8Bit;
      }
      return OpSize::iUnsized;
    }
    case OP_LOADREGISTER: {
      const uint32_t XMM = GetLoadedXMM(Node);
      const bool Valid = XMM != XMMValue::NoReg && ((RegCache.CanonMaskValid >> XMM) & 1U) != 0 && CanReload(Node);
      return Valid ? RegCache.CanonMaskWidth[XMM] : OpSize::iUnsized;
    }
    case OP_VCMPEQ:
      if (Header->Args[0].ID() == Header->Args[1].ID() && Header->Size >= OpSize::i64Bit) {
        return std::min(OpSize::i128Bit, Header->Size);
      }
      [[fallthrough]];
    case OP_VCMPGT:
    case OP_VUCMPGT:
    case OP_VCMPEQZ:
    case OP_VCMPGTZ:
    case OP_VCMPLTZ:
    case OP_VCMPTST:
      if (Header->Size >= OpSize::i64Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i64Bit) {
        return Header->ElementSize;
      }
      return OpSize::iUnsized;
    case OP_VFCMPEQ:
    case OP_VFCMPNEQ:
    case OP_VFCMPLT:
    case OP_VFCMPGT:
    case OP_VFCMPLE:
    case OP_VFCMPORD:
    case OP_VFCMPUNO:
      if ((Header->Size == OpSize::i128Bit || Header->Size == OpSize::i256Bit) &&
          (Header->ElementSize == OpSize::i32Bit || Header->ElementSize == OpSize::i64Bit)) {
        return Header->ElementSize;
      }
      return OpSize::iUnsized;
    case OP_VSSHRI: {
      const auto* Shr = Header->C<IR::IROp_VSShrI>();
      if ((Header->Size == OpSize::i128Bit || Header->Size == OpSize::i256Bit) && Header->ElementSize >= OpSize::i8Bit &&
          Header->ElementSize <= OpSize::i64Bit && Shr->BitShift >= IR::OpSizeAsBits(Header->ElementSize) - 1) {
        return Header->ElementSize;
      }
      return OpSize::iUnsized;
    }
    case OP_VNOT:
      if (Header->Size >= OpSize::i64Bit) {
        return std::min(GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1), std::min(OpSize::i128Bit, Header->Size));
      }
      return OpSize::iUnsized;
    case OP_VXOR:
      if (Header->Args[0].ID() == Header->Args[1].ID()) {
        return OpSize::i128Bit;
      }
      [[fallthrough]];
    case OP_VAND:
    case OP_VANDN:
    case OP_VOR:
    case OP_VORN:
      if (Header->Size >= OpSize::i64Bit) {
        const auto W0 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W0 == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto W1 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[1]), Depth + 1);
        return std::min({W0, W1, std::min(OpSize::i128Bit, Header->Size)});
      }
      return OpSize::iUnsized;
    case OP_VBSL:
      if (Header->Size >= OpSize::i64Bit) {
        const auto W0 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W0 == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto W1 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[1]), Depth + 1);
        if (W1 == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto W2 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[2]), Depth + 1);
        return std::min({W0, W1, W2, std::min(OpSize::i128Bit, Header->Size)});
      }
      return OpSize::iUnsized;
    case OP_VUMIN:
    case OP_VUMAX:
    case OP_VSMIN:
    case OP_VSMAX:
      if (Header->Size >= OpSize::i64Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i64Bit) {
        const auto W0 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        const auto W1 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[1]), Depth + 1);
        if (W0 >= Header->ElementSize && W1 >= Header->ElementSize) {
          return std::min({W0, W1, std::min(OpSize::i128Bit, Header->Size)});
        }
      }
      return OpSize::iUnsized;
    case OP_VMOV:
      if (Header->Size >= OpSize::i32Bit) {
        return std::min(GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1), std::min(OpSize::i128Bit, Header->Size));
      }
      return OpSize::iUnsized;
    case OP_VDUPELEMENT:
      if (Header->Size >= OpSize::i64Bit) {
        const auto W = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto Cap = std::min(OpSize::i128Bit, Header->Size);
        if (Header->ElementSize == OpSize::i128Bit) {
          return std::min(W, OpSize::i128Bit);
        }
        if (W >= Header->ElementSize) {
          return Cap;
        }
        return std::min(W, Cap);
      }
      return OpSize::iUnsized;
    case OP_VZIP:
    case OP_VZIP2:
    case OP_VUNZIP:
    case OP_VUNZIP2:
    case OP_VTRN:
    case OP_VTRN2:
      if (Header->Size >= OpSize::i64Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i64Bit) {
        const auto W0 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W0 == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto W1 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[1]), Depth + 1);
        return std::min({W0, W1, Header->ElementSize, std::min(OpSize::i128Bit, Header->Size)});
      }
      return OpSize::iUnsized;
    case OP_VREV64:
      if (Header->Size >= OpSize::i64Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i64Bit) {
        const auto W = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto Cap = std::min(OpSize::i128Bit, Header->Size);
        return W >= OpSize::i64Bit ? std::min(W, Cap) : std::min({W, Header->ElementSize, Cap});
      }
      return OpSize::iUnsized;
    case OP_VREV32:
      if (Header->Size >= OpSize::i64Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i32Bit) {
        const auto W = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto Cap = std::min(OpSize::i128Bit, Header->Size);
        return W >= OpSize::i32Bit ? std::min(W, Cap) : std::min({W, Header->ElementSize, Cap});
      }
      return OpSize::iUnsized;
    case OP_VEXTR:
      if (Header->Size == OpSize::i128Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i64Bit) {
        const auto* Extr = Header->C<IR::IROp_VExtr>();
        const uint32_t ByteShift = Extr->Index * IR::OpSizeToSize(Header->ElementSize);
        if (ByteShift >= 16) {
          return OpSize::iUnsized;
        }
        const auto W0 = GetCanonicalMaskWidth(UnwrapNode(Extr->VectorUpper), Depth + 1);
        if (W0 == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto W1 = GetCanonicalMaskWidth(UnwrapNode(Extr->VectorLower), Depth + 1);
        const uint32_t AlignBytes = ByteShift == 0 ? 16U : (ByteShift & (~ByteShift + 1U));
        const IR::OpSize AlignSize = AlignBytes >= 16 ? OpSize::i128Bit :
                                     AlignBytes >= 8  ? OpSize::i64Bit :
                                     AlignBytes >= 4  ? OpSize::i32Bit :
                                     AlignBytes >= 2  ? OpSize::i16Bit :
                                                        OpSize::i8Bit;
        return std::min({W0, W1, AlignSize});
      }
      return OpSize::iUnsized;
    case OP_VINSELEMENT:
      if (Header->Size >= OpSize::i64Bit && Header->ElementSize >= OpSize::i8Bit && Header->ElementSize <= OpSize::i128Bit) {
        const auto W0 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[0]), Depth + 1);
        if (W0 == OpSize::iUnsized) {
          return OpSize::iUnsized;
        }
        const auto W1 = GetCanonicalMaskWidth(UnwrapNode(Header->Args[1]), Depth + 1);
        return std::min({W0, W1, Header->ElementSize, std::min(OpSize::i128Bit, Header->Size)});
      }
      return OpSize::iUnsized;
    default: return OpSize::iUnsized;
    }
  }

  bool IsVectorKnownZero(Ref Node, uint32_t Depth = 0) {
    if (!Node || Node == InvalidNode || Depth > 3) {
      return false;
    }
    const auto* Header = GetOpHeader(WrapNode(Node));
    switch (Header->Op) {
    case OP_LOADNAMEDVECTORCONSTANT:
      return Header->C<IR::IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO;
    case OP_VECTORIMM: return Header->C<IR::IROp_VectorImm>()->Immediate == 0;
    case OP_VXOR: return Header->Args[0].ID() == Header->Args[1].ID();
    case OP_VMOV: return IsVectorKnownZero(UnwrapNode(Header->Args[0]), Depth + 1);
    case OP_LOADREGISTER: {
      const uint32_t XMM = GetLoadedXMM(Node);
      return XMM != XMMValue::NoReg && ((RegCache.VectorZeroValid >> XMM) & 1U) != 0 && CanReload(Node);
    }
    default: return false;
    }
  }

  bool IsVectorKnownAllOnes(Ref Node, uint32_t Depth = 0) {
    if (!Node || Node == InvalidNode || Depth > 3) {
      return false;
    }
    const auto Wrapped = WrapNode(Node);
    const auto* Header = GetOpHeader(Wrapped);
    if (Header->Size >= OpSize::i128Bit && IsValueVectorAllOnes(Wrapped)) {
      return true;
    }
    switch (Header->Op) {
    case OP_VMOV: return Header->Size >= OpSize::i128Bit && IsVectorKnownAllOnes(UnwrapNode(Header->Args[0]), Depth + 1);
    case OP_LOADREGISTER: {
      const uint32_t XMM = GetLoadedXMM(Node);
      return XMM != XMMValue::NoReg && ((RegCache.VectorAllOnesValid >> XMM) & 1U) != 0 && CanReload(Node);
    }
    default: return false;
    }
  }

  // True if every byte of the vector is known to be 0 or 0xff: compare results and logic on them.
  bool IsByteMask(Ref Node) {
    return GetCanonicalMaskWidth(Node) >= OpSize::i8Bit;
  }

  // Copies the sign bit of every byte to the whole byte.
  Ref SignToByteMask(IR::OpSize Size, Ref Src) {
    return IsByteMask(Src) ? Src : _VCMPLTZ(Size, OpSize::i8Bit, Src);
  }

  // A value in an XMM register, no matter which copies between registers it went through since RegCache.FirstNode: the node that computed
  // it, or the register that had it at that point. Node is a load if its value can't be traced further, and with neither, nothing is known.
  struct XMMValue {
    static constexpr uint32_t NoReg = ~0U;
    Ref Node {};
    uint32_t FirstReg {NoReg};

    // False only means that it isn't known.
    bool IsKnownToEqual(const XMMValue& Other) const {
      return (Node || FirstReg != NoReg) && Node == Other.Node && FirstReg == Other.FirstReg;
    }
  };

  // The register that Node loads, or XMMValue::NoReg if it isn't a load of an XMM register.
  uint32_t GetLoadedXMM(Ref Node) {
    const auto* Header = GetOpHeader(WrapNode(Node));
    const auto* Load = Header->Op == OP_LOADREGISTER ? Header->C<IR::IROp_LoadRegister>() : nullptr;
    return Load && Load->Class == RegClass::FPR && Load->Reg < 16 ? Load->Reg : XMMValue::NoReg;
  }

  // The last write of Reg before the node At, or nullptr if that isn't known or Reg is XMMValue::NoReg. Its Since is 0 if there was none
  // since RegCache.FirstNode.
  const decltype(RegCache)::XMMWrite* FindXMMWrite(uint32_t Reg, Ref At) {
    const uint32_t ID = WrapNode(At).ID().Value;
    // It isn't known which registers were written between At and FirstNode.
    if (Reg == XMMValue::NoReg || ID < RegCache.FirstNode) {
      return nullptr;
    }
    const auto& Writes = RegCache.XMMWrites[Reg];
    const auto Write = std::ranges::find_if(Writes, [ID](const auto& Entry) { return ID >= Entry.Since; });
    return Write == Writes.end() ? nullptr : &*Write;
  }

  // The value that a write in this block put into the XMM register that Load reads, or nullptr if that isn't known or Load isn't such a
  // load. Load can be older than the instruction that uses it, as the register cache keeps the upper halves of YMM registers.
  Ref GetLoadedDef(Ref Load) {
    const auto* Write = FindXMMWrite(GetLoadedXMM(Load), Load);
    return Write ? Write->Def : nullptr;
  }

  // Whether a load of the same register at the node At, or now, gets the same value as Node. True if Node isn't a load of an XMM register.
  bool CanReload(Ref Node, Ref At = nullptr) {
    const uint32_t Reg = GetLoadedXMM(Node);
    if (Reg == XMMValue::NoReg) {
      return true;
    }
    const auto* Write = FindXMMWrite(Reg, Node);
    return Write && Write == (At ? FindXMMWrite(Reg, At) : &RegCache.XMMWrites[Reg][0]);
  }

  // Whether the XMM register that Node loads, if any, wasn't written between the nodes From and To. If it was, then moving a use of Node
  // from From to To costs a copy of the register. Also true if neither write is known, so this only tells the cost.
  bool IsLoadedXMMUnchanged(Ref Node, Ref From, Ref To) {
    const uint32_t XMM = GetLoadedXMM(Node);
    return FindXMMWrite(XMM, From) == FindXMMWrite(XMM, To);
  }

  // The value of Node for the current instruction, if CanReload(Node). A load can only be used again from where it is now.
  Ref Reload(Ref Node) {
    const uint32_t XMM = GetLoadedXMM(Node);
    return XMM == XMMValue::NoReg ? Node : LoadXMMRegister(XMM);
  }

  XMMValue TraceXMMValue(Ref Node) {
    while (true) {
      const uint32_t Reg = GetLoadedXMM(Node);
      const auto* Write = FindXMMWrite(Reg, Node);
      if (!Write) {
        return {.Node = Node};
      }
      if (!Write->Since) {
        return {.FirstReg = Reg};
      }
      // InvalidateReg was called, or a peephole removed the instruction, see ClearRegCacheDefReferences.
      if (!Write->Def) {
        return {.Node = Node};
      }
      Node = Write->Def;
    }
  }

  // The value that Reg has now
  XMMValue GetXMMValue(uint32_t Reg) {
    const auto& [Def, Since] = RegCache.XMMWrites[Reg][0];
    if (!Since) {
      return {.FirstReg = Reg};
    }
    return Def ? TraceXMMValue(Def) : XMMValue {};
  }

  void ClearLastDefCache() {
    uint64_t Mask = RegCache.LastDefValid;
    while (Mask != 0) {
      const uint32_t Index = std::countr_zero(Mask);
      RegCache.LastDef[Index] = nullptr;
      if (Index <= GPR15Index) {
        RegCache.LastDefIndex[Index] = 0;
        RegCache.PrevDef[Index] = nullptr;
        RegCache.PrevDefIndex[Index] = 0;
      } else if (Index >= FPR0Index && Index <= FPR15Index) {
        RegCache.XMMWrites[Index - FPR0Index] = {};
      }
      Mask &= Mask - 1;
    }
    RegCache.LastDefValid = 0;
    RegCache.FirstNode = NextNodeID();
    RegCache.CanonMaskValid = 0;
    RegCache.VectorZeroValid = 0;
    RegCache.VectorAllOnesValid = 0;
    RegCache.Upper32Zero = 0;
    ClearVectorParts();
  }

  // Values that instructions compute from one whole vector register, and that code often needs again: a filter uses the same
  // coefficients many times in a block. They are ordinary IR values of the current block, so nothing depends on them but the
  // instructions that use them, and the register allocator spills them if it needs the registers.
  enum class VectorPart : uint8_t {
    OddU8,  // The odd bytes, zero-extended to 16 bits.
    OddS8,  // The odd bytes, sign-extended to 16 bits.
    EvenU8, // The even bytes, zero-extended to 16 bits, << 7.
    EvenS8, // The even bytes << 8.
    // For VMAddUBS:
    EvenS8Extended, // The even bytes, sign-extended to 16 bits.
    OddMinusEvenS8, // OddS8 - EvenS8
    MaySaturate,    // A GPR. Zero if PMADDUBSW can't saturate with these signed bytes.
    // For PMADDUBSW and then PMADDWD:
    ProductSum, // The value of the register, if it is the result of PMADDUBSWOpImpl.
    NotOnes,    // A GPR. Zero if all 16-bit elements are one.
    // Sign-extended variable blend masks reused across multiple blends from the same register.
    BlendMask8,
    BlendMask32,
    BlendMask64,
    // Swapped 64-bit halves (ext #8) reused across PCLMULQDQ/VPCLMULQDQ 0x01/0x10 selectors.
    Swap64,
    // Reversed 32-bit lanes (SHADataShuffle / pshufd 0x1b) reused across SHA-1 message schedule ops.
    SHADataShuffle,
    // SHA256MSG2 reads only the upper two words of its source.
    SHA256Msg2High,
    Count,
  };

  struct {
    // Bitmask of entries in Valid that are non-zero (32 bits covering XMM0-15 and YMM0-15 high halves).
    uint32_t AnyValid;
    // Bitmasks of VectorPart for XMM0-15 and then for the upper halves of YMM0-15.
    uint16_t Valid[32];
    Ref Value[32][static_cast<size_t>(VectorPart::Count)];
  } VectorParts {};
  static_assert(static_cast<size_t>(VectorPart::Count) <= 16);

  void ClearVectorParts() {
    if (VectorParts.AnyValid != 0) [[unlikely]] {
      uint32_t Mask = VectorParts.AnyValid;
      while (Mask != 0) {
        const uint32_t Idx = std::countr_zero(Mask);
        VectorParts.Valid[Idx] = 0;
        Mask &= Mask - 1;
      }
      VectorParts.AnyValid = 0;
      DotProductCheck = {};
    } else if (DotProductCheck.Either != nullptr) [[unlikely]] {
      DotProductCheck = {};
    }
  }

  void InvalidateVectorParts(uint8_t Index) {
    static_assert(FPR15Index + 1 == AVXHigh0Index && AVXHigh15Index - FPR0Index + 1 == std::size(decltype(VectorParts) {}.Valid));
    const uint32_t Slot = Index - FPR0Index;
    const uint32_t Bit = 1U << Slot;
    if (VectorParts.AnyValid & Bit) [[unlikely]] {
      VectorParts.Valid[Slot] = 0;
      VectorParts.AnyValid &= ~Bit;
    }
  }

  // The index in the register cache of a vector operand, or -1 if it is in memory or an MMX register.
  static int32_t VectorOperandIndex(const X86Tables::DecodedOperand& Operand, bool High = false) {
    if (!Operand.IsGPR() || Operand.Data.GPR.GPR < X86State::REG_XMM_0 || Operand.Data.GPR.GPR > X86State::REG_XMM_15) {
      return -1;
    }
    return (High ? AVXHigh0Index : FPR0Index) + Operand.Data.GPR.GPR - X86State::REG_XMM_0;
  }

  // Returns a part if the block has it and nothing wrote to the register since, or null.
  Ref FindVectorPart(int32_t Index, VectorPart Part) const {
    if (Index < 0 || ((VectorParts.Valid[Index - FPR0Index] >> static_cast<uint8_t>(Part)) & 1) == 0) {
      return nullptr;
    }
    return VectorParts.Value[Index - FPR0Index][static_cast<size_t>(Part)];
  }

  void SetVectorPart(int32_t Index, VectorPart Part, Ref Value) {
    const uint32_t Slot = Index - FPR0Index;
    VectorParts.Value[Slot][static_cast<size_t>(Part)] = Value;
    VectorParts.Valid[Slot] |= 1U << static_cast<uint8_t>(Part);
    VectorParts.AnyValid |= 1U << Slot;
  }

  // For PMADDUBSW after it wrote its result
  void SetProductSum(const X86Tables::DecodedOperand& Dest, bool High) {
    const int32_t Index = VectorOperandIndex(Dest, High);
    if (Index >= 0) {
      SetVectorPart(Index, VectorPart::ProductSum, RegCache.LastDef[Index]);
    }
  }

  // The operands of PMADDUBSW, from the result of PMADDUBSWOpImpl. Bytes is one of the parts of the register with the signed bytes.
  struct ProductOperands {
    Ref Vector;
    Ref Bytes;
    VectorPart Part;
  };
  ProductOperands GetProductOperands(Ref ProductSum);

  // Returns a part of the vector register with this index in the register cache, and computes it if the block hasn't needed it since
  // the last write to the register. An index of -1 always computes it.
  template<typename F>
  Ref GetVectorPart(int32_t Index, VectorPart Part, F&& Compute) {
    if (Index < 0) {
      return Compute();
    }
    const uint32_t Slot = Index - FPR0Index;
    auto& Valid = VectorParts.Valid[Slot];
    auto& Value = VectorParts.Value[Slot][static_cast<size_t>(Part)];
    const uint16_t Bit = 1U << static_cast<uint8_t>(Part);
    if ((Valid & Bit) == 0) {
      Value = Compute();
      Valid |= Bit;
      VectorParts.AnyValid |= 1U << Slot;
    }
    return Value;
  }

  // The last combination of two checks for PMADDUBSW and then PMADDWD
  struct {
    Ref MaySaturate;
    Ref NotOnes;
    Ref Either;
  } DotProductCheck {};

  std::span<const X86Tables::DecodedInst> GuestBlock {};
  const FEXCore::Frontend::Decoder::SwitchJumpTable* CurrentBlockSwitchTable {};
  Ref CapturedSwitchIndex {};
  Ref CapturedSwitchBase {};
  Ref CapturedSwitchBlock {};
  bool HasBlockDevirtualizedBranch {};
  uint64_t BlockDevirtualizedPC {};
  uint64_t BlockDevirtualizedTarget {};

  AddrBaseCache AddrCache {};

  static Ref MaterializeGPRForAddress(void* Ctx, uint8_t GPR, IR::OpSize GPRSize) {
    return static_cast<OpDispatchBuilder*>(Ctx)->LoadGPRRegister(GPR, GPRSize);
  }

  AddrCacheContext MakeAddrCacheContext() {
    return {
      .Cache = &AddrCache,
      .InstIndex = RegCache.Index,
      .LoadGPR = &OpDispatchBuilder::MaterializeGPRForAddress,
      .Ctx = this,
    };
  }

  Ref LoadEffectiveAddressCached(const AddressMode& A, IR::OpSize GPRSize, bool AddSegmentBase, bool AllowUpperGarbage = false) {
    const auto CacheCtx = MakeAddrCacheContext();
    return LoadEffectiveAddress(this, A, GPRSize, AddSegmentBase, AllowUpperGarbage, &CacheCtx);
  }

  AddressMode SelectAddressModeCached(const AddressMode& A, IR::OpSize GPRSize, bool HostSupportsTSOImm9, bool AtomicTSO, bool Vector,
                                      IR::OpSize AccessSize, bool AllowInlineOffset = false) {
    const auto CacheCtx = MakeAddrCacheContext();
    return SelectAddressMode(this, A, GPRSize, HostSupportsTSOImm9, AtomicTSO, Vector, AccessSize, &CacheCtx, AllowInlineOffset);
  }

  // Def is nullptr if the new value isn't known.
  void RecordXMMWrite(uint32_t XMM, Ref Def) {
    auto& Writes = RegCache.XMMWrites[XMM];
    std::ranges::move_backward(Writes.begin(), Writes.end() - 1, Writes.end());
    Writes[0] = {.Def = Def, .Since = NextNodeID()};
    RegCache.LastDefValid |= 1ull << (FPR0Index + XMM);
  }

  // Drops what is known about the value of a vector register.
  void ForgetVectorValue(uint8_t Index) {
    const uint32_t SlotBit = 1U << (Index - FPR0Index);
    RegCache.CanonMaskValid &= ~SlotBit;
    RegCache.VectorZeroValid &= ~SlotBit;
    RegCache.VectorAllOnesValid &= ~SlotBit;
    InvalidateVectorParts(Index);
  }

  // For a merge that removed the store of the last write, so that the register has the value from before it again. The oldest entry stays
  // twice, but FindXMMWrite takes the first one.
  void TakeBackXMMWrite(uint32_t XMM) {
    auto& Writes = RegCache.XMMWrites[XMM];
    std::ranges::move(Writes.begin() + 1, Writes.end(), Writes.begin());
    RegCache.LastDef[FPR0Index + XMM] = Writes[0].Def;
    ForgetVectorValue(FPR0Index + XMM);
  }

  void InvalidateReg(uint8_t Index) {
    uint64_t Bit = (1ull << (uint64_t)Index);
    RegCache.Cached &= ~Bit;
    RegCache.Written &= ~Bit;
    RegCache.LastDef[Index] = nullptr;
    if (Index >= GPR0Index && Index <= GPR15Index) {
      AddrCache.InvalidateGPR(Index - GPR0Index);
      RegCache.Upper32Zero &= ~(1U << (Index - GPR0Index));
    } else if (Index >= FPR0Index) {
      ForgetVectorValue(Index);
      if (Index <= FPR15Index) {
        RecordXMMWrite(Index - FPR0Index, nullptr);
      }
    }
  }

  [[gnu::noinline]] Ref LoadRegCache(uint64_t Offset, uint8_t Index, RegClass Class, IR::OpSize Size) {
    LOGMAN_THROW_A_FMT(Index < 64, "valid index");
    uint64_t Bit = (1ull << (uint64_t)Index);

    if (Size == OpSize::i128Bit && (RegCache.Partial & Bit)) {
      // We need to load the full register extend if we previously did a partial access.
      Ref Value = RegCache.Value[Index];
      Ref Full = _LoadContext(Size, Class, Offset);

      // If we did a partial store, we're inserting into the full register
      if (RegCache.Written & Bit) {
        Full = _VInsElement(OpSize::i128Bit, OpSize::i64Bit, 0, 0, Full, Value);
      }

      RegCache.Value[Index] = Full;
    }

    if (!(RegCache.Cached & Bit)) {
      if (Index == DFIndex) {
        RegCache.Value[Index] = _LoadDF();
      } else if (Index == FSBaseIndex || Index == GSBaseIndex) {
        RegCache.Value[Index] = _LoadContext(Size, Class, Offset);
      } else if ((Index >= MM0Index && Index <= MM7Index) || Index >= AVXHigh0Index) {
        RegCache.Value[Index] = _LoadContext(Size, Class, Offset);

        // We may have done a partial load, this requires special handling.
        if (Size == OpSize::i64Bit) {
          RegCache.Partial |= Bit;
        }
      } else if (Index == PFIndex) {
        RegCache.Value[Index] = _LoadPF(Size);
      } else if (Index == AFIndex) {
        RegCache.Value[Index] = _LoadAF(Size);
      } else {
        RegCache.Value[Index] = _LoadRegister(Offset, Class, Size);
      }

      RegCache.Cached |= Bit;
    }

    return RegCache.Value[Index];
  }

  RefPair AllocatePair(RegClass Class, IR::OpSize Size) {
    if (Class == RegClass::FPR) {
      return {_AllocateFPR(Size, Size), _AllocateFPR(Size, Size)};
    } else {
      return {_AllocateGPR(false), _AllocateGPR(false)};
    }
  }

  RefPair LoadContextPair_Uncached(RegClass Class, IR::OpSize Size, unsigned Offset) {
    RefPair Values = AllocatePair(Class, Size);
    _LoadContextPair(Size, Class, Offset, Values.Low, Values.High);
    return Values;
  }

  RefPair LoadRegCachePair(uint64_t Offset, uint8_t Index, RegClass Class, IR::OpSize Size) {
    LOGMAN_THROW_A_FMT(Index != DFIndex && Index != FSBaseIndex && Index != GSBaseIndex, "must be pairable");
    LOGMAN_THROW_A_FMT(Size != IR::OpSize::iUnsized, "Invalid size!");

    // Try to load a pair into the cache
    uint64_t Bits = (3ull << (uint64_t)Index);
    const auto SizeInt = IR::OpSizeToSize(Size);
    if (((RegCache.Partial | RegCache.Cached) & Bits) == 0 && ((Offset / SizeInt) < 64)) {
      auto Values = LoadContextPair_Uncached(Class, Size, Offset);
      RegCache.Value[Index] = Values.Low;
      RegCache.Value[Index + 1] = Values.High;
      RegCache.Cached |= Bits;
      if (Size == OpSize::i64Bit) {
        RegCache.Partial |= Bits;
      }
      return Values;
    }

    // Fallback on a pair of loads
    return {
      .Low = LoadRegCache(Offset, Index, Class, Size),
      .High = LoadRegCache(Offset + SizeInt, Index + 1, Class, Size),
    };
  }

  Ref LoadGPR(uint8_t Reg) {
    if (Reg < 16) [[likely]] {
      const uint64_t Bit = 1ull << Reg;
      if (!(RegCache.Cached & Bit)) {
        RegCache.Value[Reg] = _LoadRegister(Reg, RegClass::GPR, GetGPROpSize());
        RegCache.Cached |= Bit;
      }
      return RegCache.Value[Reg];
    }
    return LoadRegCache(Reg, GPR0Index + Reg, RegClass::GPR, GetGPROpSize());
  }

  // Lets AVXHighPromotion skip the multiblocks that it can't do anything for.
  void RecordAVXHighUse(uint8_t Index) {
    if (Index >= AVXHigh0Index) {
      CurrentHeader->HasAVXHigh = true;
    }
  }

  Ref LoadContext(IR::OpSize Size, uint8_t Index) {
    RecordAVXHighUse(Index);
    return LoadRegCache(CacheIndexToContextOffset(Index), Index, CacheIndexClass(Index), Size);
  }

  RefPair LoadContextPair(IR::OpSize Size, uint8_t Index) {
    RecordAVXHighUse(Index);
    return LoadRegCachePair(CacheIndexToContextOffset(Index), Index, CacheIndexClass(Index), Size);
  }

  Ref LoadContext(uint8_t Index) {
    return LoadContext(CacheIndexToOpSize(Index), Index);
  }

  Ref LoadXMMRegister(uint8_t Reg) {
    LOGMAN_THROW_A_FMT(Reg < 16, "valid xmm");
    const uint8_t Index = FPR0Index + Reg;
    const uint64_t Bit = 1ull << Index;
    if (!(RegCache.Cached & Bit)) {
      RegCache.Value[Index] = _LoadRegister(Reg, RegClass::FPR, GetGuestVectorLength());
      RegCache.Cached |= Bit;
    }
    return RegCache.Value[Index];
  }

  Ref LoadDF() {
    return LoadGPR(DFIndex);
  }

  void StoreGPRDirect(uint8_t GPR, Ref Value) {
    LOGMAN_THROW_A_FMT(GPR < 16, "valid gpr");
    LOGMAN_THROW_A_FMT(Value != InvalidNode, "storing valid");

    const uint64_t Bit = 1ull << GPR;
    RegCache.Value[GPR] = Value;
    RegCache.Cached |= Bit;
    RegCache.Written |= Bit;
    RegCache.LastDefValid |= Bit;
    RegCache.PrevDef[GPR] = RegCache.LastDef[GPR];
    RegCache.PrevDefIndex[GPR] = RegCache.LastDefIndex[GPR];
    RegCache.LastDef[GPR] = Value;
    RegCache.LastDefIndex[GPR] = RegCache.Index;
    const bool UpperZero = IsValueUpper32Zero(Value);
    RegCache.Upper32Zero = static_cast<uint16_t>((RegCache.Upper32Zero & ~(1U << GPR)) | (static_cast<uint32_t>(UpperZero) << GPR));
    RegCache.Upper32ZeroSince[GPR] = NextNodeID();
    ++AddrCache.GPRVersion[GPR];
  }

  void StoreContext(uint8_t Index, Ref Value) {
    RecordAVXHighUse(Index);
    LOGMAN_THROW_A_FMT(Index < 64, "valid index");
    LOGMAN_THROW_A_FMT(Value != InvalidNode, "storing valid");

    uint64_t Bit = (1ull << (uint64_t)Index);

    RegCache.Value[Index] = Value;
    RegCache.Cached |= Bit;
    RegCache.Written |= Bit;
    RegCache.LastDefValid |= Bit;
    const Ref PrevDef = std::exchange(RegCache.LastDef[Index], Value);
    if (Index >= GPR0Index && Index <= GPR15Index) {
      const uint32_t GPR = Index - GPR0Index;
      RegCache.PrevDef[GPR] = PrevDef;
      RegCache.PrevDefIndex[GPR] = RegCache.LastDefIndex[GPR];
      RegCache.LastDefIndex[GPR] = RegCache.Index;
      AddrCache.InvalidateGPR(GPR);
      const bool UpperZero = IsValueUpper32Zero(Value);
      RegCache.Upper32Zero = static_cast<uint16_t>((RegCache.Upper32Zero & ~(1U << GPR)) | (static_cast<uint32_t>(UpperZero) << GPR));
      RegCache.Upper32ZeroSince[GPR] = NextNodeID();
    } else if (Index >= FPR0Index) {
      InvalidateVectorParts(Index);
      const uint32_t Slot = Index - FPR0Index;
      const uint32_t SlotBit = 1U << Slot;
      const IR::OpSize MaskWidth = GetCanonicalMaskWidth(Value);
      if (MaskWidth != OpSize::iUnsized) {
        RegCache.CanonMaskValid |= SlotBit;
        RegCache.CanonMaskWidth[Slot] = MaskWidth;
      } else {
        RegCache.CanonMaskValid &= ~SlotBit;
      }
      if (IsVectorKnownZero(Value)) {
        RegCache.VectorZeroValid |= SlotBit;
      } else {
        RegCache.VectorZeroValid &= ~SlotBit;
      }
      if (IsVectorKnownAllOnes(Value)) {
        RegCache.VectorAllOnesValid |= SlotBit;
      } else {
        RegCache.VectorAllOnesValid &= ~SlotBit;
      }
      // Last, as the checks above still need the previous write for loads of the old value.
      if (Slot < std::size(RegCache.XMMWrites)) {
        RecordXMMWrite(Slot, Value);
      }
    }
  }

  void InvalidateHighAVXRegisters() {
    for (size_t i = 0; i < 16; ++i) {
      InvalidateReg(AVXHigh0Index + i);
    }
  }

  void StoreRegister(uint8_t Reg, bool FPR, Ref Value) {
    StoreContext(Reg + (FPR ? FPR0Index : GPR0Index), Value);
  }

  void StoreDF(Ref Value) {
    StoreContext(DFIndex, Value);
  }

  Ref GetRFLAG(unsigned BitOffset, bool Invert = false) {
    if (IsNZCV(BitOffset)) {
      // Handle the CFInverted state internally so GetRFLAG is safe regardless
      // of the invert state. This simplifies the call sites.
      if (BitOffset == X86State::RFLAG_CF_RAW_LOC) {
        Invert ^= CFInverted;
      }

      if (NZCVDirty) {
        auto Value = _Bfe(OpSize::i32Bit, 1, IndexNZCV(BitOffset), GetNZCV());

        if (Invert) {
          return _Xor(OpSize::i32Bit, Value, Constant(1));
        } else {
          return Value;
        }
      } else {
        // Because we explicitly inverted for CF above, we use the unsafe
        // _NZCVSelect rather than the safe CF-aware version.
        return _NZCVSelect01(CondForNZCVBit(BitOffset, Invert));
      }
    } else if (BitOffset == FEXCore::X86State::RFLAG_PF_RAW_LOC) {
      LOGMAN_THROW_A_FMT(!APFLG(), "raw PF read with APFLG");
      return LoadGPR(Core::CPUState::PF_AS_GREG);
    } else if (BitOffset == FEXCore::X86State::RFLAG_AF_RAW_LOC) {
      LOGMAN_THROW_A_FMT(!APFLG(), "raw AF read with APFLG");
      return LoadGPR(Core::CPUState::AF_AS_GREG);
    } else if (BitOffset == FEXCore::X86State::RFLAG_DF_RAW_LOC) {
      // Recover the sign bit, it is the logical DF value
      return _Lshr(OpSize::i64Bit, LoadDF(), Constant(63));
    } else if (BitOffset < 32 && ((1U << BitOffset) & FEXCore::X86State::RFLAG_MISC_MASK)) {
      auto Misc = _LoadContextGPR(OpSize::i32Bit, ARRAY_OFFSETOF(Core::CPUState, flags, X86State::RFLAG_MISC_LOC));
      return _Bfe(OpSize::i32Bit, 1, BitOffset, Misc);
    } else if (const int X87Idx = X87FlagCacheIndex(BitOffset); X87Idx >= 0) {
      const uint8_t Bit = static_cast<uint8_t>(1U << X87Idx);
      if (X87FlagCache.CachedMask & Bit) {
        return X87FlagCache.Value[X87Idx];
      }
      Ref Loaded = _LoadContextGPR(OpSize::i8Bit, ARRAY_OFFSETOF(Core::CPUState, flags, BitOffset));
      X87FlagCache.Value[X87Idx] = Loaded;
      X87FlagCache.CachedMask |= Bit;
      X87FlagCache.ConstZeroMask &= ~Bit;
      return Loaded;
    } else {
      return _LoadContextGPR(OpSize::i8Bit, ARRAY_OFFSETOF(Core::CPUState, flags, BitOffset));
    }
  }

  // Returns (DF ? -Size : Size)
  Ref LoadDir(const unsigned Size) {
    return ARef(LoadDF()).Lshl(FEXCore::ilog2(Size)).Ref();
  }

  // Returns DF ? (X - Size) : (X + Size)
  Ref OffsetByDir(Ref X, const unsigned Size) {
    auto Shift = FEXCore::ilog2(Size);

    return _AddShift(OpSize::i64Bit, X, LoadDF(), ShiftType::LSL, Shift);
  }

  // Safe version of NZCVSelect that handles inverted carries automatically.
  Ref NZCVSelect(OpSize OpSize, CondClass Cond, Ref TrueV, Ref FalseV, bool CarryIsInverted = false) {
    switch (Cond) {
    case CondClass::UGE: /* cs */
    case CondClass::ULT: /* cc */
      // Invert the condition to match our expectations.
      if (CarryIsInverted != CFInverted) {
        Cond = (Cond == CondClass::UGE) ? CondClass::ULT : CondClass::UGE;
      }
      break;

    case CondClass::UGT: /* hi */
    case CondClass::ULE: /* ls */
      // No clever optimization we can do here, rectify carry itself.
      RectifyCarryInvert(CarryIsInverted);
      break;

    default:
      // No other condition codes read carry so no need to rectify.
      break;
    }

    return _NZCVSelect(OpSize, Cond, TrueV, FalseV);
  }

  // Compares two floats and sets flags for a COMISS instruction
  void Comiss(IR::OpSize ElementSize, Ref Src1, Ref Src2) {
    // First, set flags according to Arm FCMP.
    HandleNZCVWrite();
    const auto* Src2Op = GetOpHeader(WrapNode(Src2));
    if ((Src2Op->Op == OP_LOADNAMEDVECTORCONSTANT && Src2Op->C<IROp_LoadNamedVectorConstant>()->Constant == NamedVectorConstant::NAMED_VECTOR_ZERO) ||
        (Src2Op->Op == OP_VECTORIMM && Src2Op->C<IROp_VectorImm>()->Immediate == 0)) {
      Src2 = _InlineConstant(0);
    }
    _FCmp(ElementSize, Src1, Src2);
    CFInverted = false;
    ComissFlags();
  }

  // Sets flags for a COMISS instruction
  void ComissFlags() {
    LOGMAN_THROW_A_FMT(!NZCVDirty, "only expected after fcmp");

    // We need to set PF according to the unordered flag. We'd rather do this
    // after axflag, since some impls fuse fcmp+axflag, so we want to do this
    // after. We can recover "unordered" after axflag as (Z && !C), but
    // there's no condition code for this so it would take 2 instructions
    // instead of one, which seems worse than doing 1 op before and breaking
    // the fusion.
    //
    // We set PF to unordered (V), but our PF representation is inverted so we
    // actually set to !V. This is one instruction with the VC cond code.
    Ref V_inv = GetRFLAG(FEXCore::X86State::RFLAG_OF_RAW_LOC, true);
    if (APFLG()) {
      // PF = unordered (V) and AF = 0 go into NZCV after AXFLAG below, which
      // clobbers them.
      Ref Unordered = GetRFLAG(FEXCore::X86State::RFLAG_OF_RAW_LOC);
      _AXFlag(CTX->HostFeatures.SupportsFlagM2 ? Invalid() : V_inv);
      CFInverted = true;
      SetAPFLGBits(Unordered, Constant(0), V_inv);
      FloatCompareFlags = true;
      return;
    }
    SetRFLAG<FEXCore::X86State::RFLAG_PF_RAW_LOC>(V_inv);

    // Both Intel and AMD manual state that OF, SF, and AF are set to zero.
    //
    // Zero AF. Note that the comparison sets the raw PF to 0/1 above, so
    // PF[4] is 0 so the XOR with PF will have no effect, so setting the AF
    // byte to zero will indeed zero AF as intended.
    // OF and SF are zeroed:
    // _AXFLAG always produces N=0 (SF), V=0 (OF)
    SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Constant(0));

    // Convert NZCV from the Arm representation to an eXternal representation
    // that's totally not a euphemism for x86, nuh-uh. But maps to exactly we
    // need, what a coincidence!
    //
    // Our AXFlag emulation on FlagM2-less systems needs V_inv passed.
    _AXFlag(CTX->HostFeatures.SupportsFlagM2 ? Invalid() : V_inv);
    CFInverted = true;
    FloatCompareFlags = true;
  }

  // Set x87 comparison flags based on the result set by Arm FCMP:
  //   == : N=0, Z=1, C=1, V=0 -> C0=0, C1=0, C2=0, C3=1
  //   <  : N=1, Z=0, C=0, V=0 -> C0=1, C1=0, C2=0, C3=0
  //   >  : N=0, Z=0, C=1, V=0 -> C0=0, C1=0, C2=0, C3=0
  //   NaN: N=0, Z=0, C=1, V=1 -> C0=1, C1=0, C2=1, C3=1
  void ConvertNZCVToX87() {
    LOGMAN_THROW_A_FMT(NZCVDirty && CachedNZCV, "NZCV must be saved");

    // C2 = unordered (V == 1)
    Ref C2 = _NZCVSelect01(CondClass::VS);
    // C0 = less-than or unordered (N != V, i.e. LT / FLU)
    Ref C0 = _NZCVSelect01(CondClass::FLU);
    // C3 = equal or unordered: if EQ then 0 + 1 = 1 (EQ implies V == 0), else C2 (V)
    Ref C3 = _NZCVSelectIncrement(OpSize::i32Bit, CondClass::NEQ, C2, _InlineConstant(0));

    SetRFLAG<FEXCore::X86State::X87FLAG_C0_LOC>(C0);
    SetRFLAG<FEXCore::X86State::X87FLAG_C1_LOC>(Constant(0));
    SetRFLAG<FEXCore::X86State::X87FLAG_C2_LOC>(C2);
    SetRFLAG<FEXCore::X86State::X87FLAG_C3_LOC>(C3);
  }

  // Helper to store a variable shift and calculate its flags for a variable
  // shift, with correct PF handling.
  void HandleShift(X86Tables::DecodedOp Op, Ref Result, Ref Dest, ShiftType Shift, Ref Src) {
    if (APFLG()) {
      // The lowering leaves PF (and AF = 0) in NZCV, or keeps both for a zero
      // shift. Its GPR result is unused; pass Result as PFInput to avoid
      // materializing a dummy constant.
      HandleNZCV_RMW();
      _ShiftFlags(OpSizeFromSrc(Op), Result, Dest, Shift, Src, Result, CFInverted);
      StoreResultGPR(Op, Result);
      return;
    }

    auto OldPF = GetRFLAG(X86State::RFLAG_PF_RAW_LOC);

    HandleNZCV_RMW();
    CalculatePF(_ShiftFlags(OpSizeFromSrc(Op), Result, Dest, Shift, Src, OldPF, CFInverted));
    StoreResultGPR(Op, Result);
  }

  // Helper to derive Dest by a given builder-using Expression with the opcode
  // replaced with NewOp. Useful for generic building code. Not safe in general.
  // but does the right handling of ImplicitFlagClobber at least and must be
  // used instead of raw Op mutation.
#define DeriveOp(Dest, NewOp, Expr)                \
  if (ImplicitFlagClobber(NewOp)) SaveNZCV(NewOp); \
  auto Dest = (Expr);                              \
  Dest.first->Header.Op = (NewOp)

  // Named constant cache for the current block.
  // Different arrays for sizes 1,2,4,8,16,32.
  static constexpr size_t NamedVectorConstantSizeSlots = 6;
  static constexpr size_t MaxTrackedDirtyNamedVectorSlots = 32;
  Ref CachedNamedVectorConstants[FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_MAX][NamedVectorConstantSizeSlots] {};
  uint16_t DirtyNamedVectorSlots[MaxTrackedDirtyNamedVectorSlots] {};
  uint8_t NumDirtyNamedVectorSlots {0};

  static constexpr uint64_t PackIndexedNamedVectorKey(FEXCore::IR::IndexNamedVectorConstant NamedIndexedConstant, uint32_t Index,
                                                      uint8_t log2_size_in_bytes) {
    static_assert(sizeof(FEXCore::IR::IndexNamedVectorConstant) == sizeof(uint8_t));
    return (static_cast<uint64_t>(Index) << 16) | (static_cast<uint64_t>(NamedIndexedConstant) << 8) | log2_size_in_bytes;
  }

  fextl::vector<std::pair<uint64_t, Ref>> CachedIndexedNamedVectorConstants;

  // The index mask of PSHUFB for the current block, by log2 of the vector size.
  Ref CachedPSHUFBMask[NamedVectorConstantSizeSlots] {};
  bool HasCachedPSHUFBMask {false};

  // Load and cache a named vector constant.
  Ref LoadAndCacheNamedVectorConstant(IR::OpSize Size, FEXCore::IR::NamedVectorConstant NamedConstant) {
    const auto log2_size_bytes = FEXCore::ilog2(IR::OpSizeToSize(Size));
    LOGMAN_THROW_A_FMT(log2_size_bytes < NamedVectorConstantSizeSlots, "Invalid named vector constant size");
    if (CachedNamedVectorConstants[NamedConstant][log2_size_bytes]) {
      return CachedNamedVectorConstants[NamedConstant][log2_size_bytes];
    }

    auto K = _LoadNamedVectorConstant(Size, NamedConstant);
    CachedNamedVectorConstants[NamedConstant][log2_size_bytes] = K;
    if (NumDirtyNamedVectorSlots < MaxTrackedDirtyNamedVectorSlots) {
      static_assert(NamedVectorConstantSizeSlots <= 8);
      static_assert(FEXCore::IR::NamedVectorConstant::NAMED_VECTOR_MAX <= (UINT16_MAX >> 3));
      DirtyNamedVectorSlots[NumDirtyNamedVectorSlots++] =
        static_cast<uint16_t>((static_cast<uint16_t>(NamedConstant) << 3) | log2_size_bytes);
    } else {
      NumDirtyNamedVectorSlots = MaxTrackedDirtyNamedVectorSlots + 1;
    }
    return K;
  }
  Ref LoadAndCacheIndexedNamedVectorConstant(IR::OpSize Size, FEXCore::IR::IndexNamedVectorConstant NamedIndexedConstant, uint32_t Index) {
    const uint64_t Key = PackIndexedNamedVectorKey(NamedIndexedConstant, Index, FEXCore::ilog2(IR::OpSizeToSize(Size)));
    for (const auto& [EntryKey, EntryRef] : CachedIndexedNamedVectorConstants) {
      if (EntryKey == Key) {
        return EntryRef;
      }
    }

    auto K = _LoadNamedVectorIndexedConstant(Size, NamedIndexedConstant, Index);
    CachedIndexedNamedVectorConstants.emplace_back(Key, K);
    return K;
  }

  Ref LoadUncachedZeroVector(IR::OpSize Size) {
    return _LoadNamedVectorConstant(Size, IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  }

  Ref LoadZeroVector(IR::OpSize Size) {
    return LoadAndCacheNamedVectorConstant(Size, IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  }

  // Reset the named vector constants cache array.
  // These are only cached per block.
  void ClearCachedNamedConstants() {
    if (NumDirtyNamedVectorSlots > MaxTrackedDirtyNamedVectorSlots) [[unlikely]] {
      memset(CachedNamedVectorConstants, 0, sizeof(CachedNamedVectorConstants));
    } else {
      for (uint8_t i = 0; i < NumDirtyNamedVectorSlots; ++i) {
        const uint16_t Slot = DirtyNamedVectorSlots[i];
        CachedNamedVectorConstants[Slot >> 3][Slot & 7] = nullptr;
      }
    }
    NumDirtyNamedVectorSlots = 0;
    CachedIndexedNamedVectorConstants.clear();
    if (HasCachedPSHUFBMask) [[unlikely]] {
      std::fill(std::begin(CachedPSHUFBMask), std::end(CachedPSHUFBMask), nullptr);
      HasCachedPSHUFBMask = false;
    }
    ClearVectorParts();
  }

  std::optional<CondClass> DecodeNZCVCondition(uint8_t OP);
  Ref SelectCC0All1(uint8_t OP);

  /**
   * @brief Flushes NZCV. Mostly vestigial.
   */
  // KeepLazyPFAF: the caller only needs host N/Z/C/V, so pending APFLG PF/AF
  // may stay out of NZCV.
  void CalculateDeferredFlags(bool KeepLazyPFAF = false) {
    LOGMAN_THROW_A_FMT(!NZCVDirty || CachedNZCV != nullptr, "NZCVDirty without CachedNZCV");
    if (CachedNZCV) [[unlikely]] {
      if (NZCVDirty) {
        _StoreNZCV(CachedNZCV);
      }

      CachedNZCV = nullptr;
      NZCVDirty = false;
    }

    if (!KeepLazyPFAF) {
      StoreLazyPFAF();
    }
  }

  void ZeroShiftResult(FEXCore::X86Tables::DecodedOp Op) {
    // In the case of zero-rotate, we need to store the destination still to deal with 32-bit semantics.
    const auto Size = OpSizeFromSrc(Op);
    if (Size != OpSize::i32Bit) {
      return;
    }
    auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags);
    StoreResultGPR(Op, Dest);
  }

  using ZeroShiftFunctionPtr = void (OpDispatchBuilder::*)(FEXCore::X86Tables::DecodedOp Op);

  template<typename F>
  void Calculate_ShiftVariable(FEXCore::X86Tables::DecodedOp Op, Ref Shift, F&& Calculate,
                               std::optional<ZeroShiftFunctionPtr> ZeroShiftResult = std::nullopt) {
    // RCR can call this with constants, so handle that without branching.
    uint64_t Const;
    if (IsValueConstant(WrapNode(Shift), &Const)) {
      if (Const) {
        Calculate();
      } else if (ZeroShiftResult) {
        (this->*(*ZeroShiftResult))(Op);
      }

      return;
    }

    // Otherwise, prepare to branch.
    auto Zero = Constant(0);

    // If the shift is zero, do not touch the flags.
    auto SetBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    IRPair<IROp_CodeBlock> NextBlock = SetBlock;
    IRPair<IROp_CodeBlock> ZeroShiftBlock;
    if (ZeroShiftResult) {
      ZeroShiftBlock = CreateNewCodeBlockAfter(NextBlock);
      NextBlock = ZeroShiftBlock;
    }
    auto EndBlock = CreateNewCodeBlockAfter(NextBlock);

    ///< Jump to zeroshift block or end block depending on if it was provided.
    IRPair<IROp_CodeBlock> TailHandling = ZeroShiftResult ? ZeroShiftBlock : EndBlock;
    CondJump(Shift, Zero, TailHandling, SetBlock, CondClass::EQ);

    SetCurrentCodeBlock(SetBlock);
    StartNewBlock();
    {
      Calculate();
      Jump(EndBlock);
    }

    if (ZeroShiftResult) {
      SetCurrentCodeBlock(ZeroShiftBlock);
      StartNewBlock();
      {
        (this->*(*ZeroShiftResult))(Op);
        Jump(EndBlock);
      }
    }

    SetCurrentCodeBlock(EndBlock);
    StartNewBlock();
  }

  /**
   * @name These functions are used by the deferred flag handling while it is calculating and storing flags in to RFLAGs.
   * @{ */
  Ref LoadPFRaw(bool Mask, bool Invert);
  Ref LoadAF();
  void FixupAF();
  void SetAFAndFixup(Ref AF);
  Ref CalculateAFForDecimal(Ref A);
  void CalculatePF(Ref Res);
  // PF/AF of Res were just computed by the host flag operation that produced
  // it (APFLG); otherwise the same as CalculatePF.
  void CalculatePFAFFromHost(Ref Res);
  void CalculateAF(Ref Src1, Ref Src2);

  Ref IncrementByCarry(OpSize OpSize, Ref Src);

  void CalculateOF(IR::OpSize SrcSize, Ref Res, Ref Src1, Ref Src2, bool Sub);
  Ref CalculateFlags_ADC(IR::OpSize SrcSize, Ref Src1, Ref Src2);
  Ref CalculateFlags_SBB(IR::OpSize SrcSize, Ref Src1, Ref Src2);
  Ref CalculateFlags_SUB(IR::OpSize SrcSize, Ref Src1, Ref Src2, bool UpdateCF = true);
  Ref CalculateFlags_ADD(IR::OpSize SrcSize, Ref Src1, Ref Src2, bool UpdateCF = true);
  void CalculateFlags_MUL(IR::OpSize SrcSize, Ref Res, Ref High = nullptr);
  void CalculateFlags_UMUL(Ref High, uint32_t HighMask = 0);
  void CalculateFlags_Logical(IR::OpSize SrcSize, Ref Res);
  void CalculateFlags_ShiftLeftImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, bool DoubleWide = false);
  // Src with the last bit an immediate right shift moves out inverted, or nullptr if there is
  // no use for it. Emitted ahead of the shift, it is the last use of Src besides the shift, so
  // the result can go straight to the destination register.
  Ref InvertedCFForShiftRight(IR::OpSize SrcSize, Ref Src, uint64_t Shift);
  void SetCFForShiftRight(Ref Src1, uint64_t Shift, Ref InvertedCF);
  void CalculateFlags_ShiftRightImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, Ref InvertedCF = nullptr);
  void CalculateFlags_ShiftRightDoubleImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift);
  void CalculateFlags_ShiftRightImmediateCommon(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, Ref InvertedCF = nullptr);
  void CalculateFlags_SignShiftRightImmediate(IR::OpSize SrcSize, Ref Res, Ref Src1, uint64_t Shift, Ref InvertedCF = nullptr);
  void CalculateFlags_ZCNT(IR::OpSize SrcSize, Ref Result);
  /**  @} */

  Ref GetX87Top();
  void SetX87ControlWord(Ref NewFCW);
  void SetX87FTW(Ref FTW);
  Ref GetX87FTW_Helper();
  void SetX87Top(Ref Value);
  void StoreX87FIP(FEXCore::X86Tables::DecodedOp Op) {
    if (CTX->Config.JITFeatures & FEXCore::Config::JITFeatures::ENABLEX87FIP) {
      // Only store FIP if the feature is enabled.
      _StoreContextGPR(OpSize::i64Bit, GetRelocatedPC(Op, -Op->InstSize), offsetof(FEXCore::Core::CPUState, FIP));
    }
  }

  void ChgStateX87_MMX() override {
    LOGMAN_THROW_A_FMT(MMXState == MMXState_X87, "Expected state to be x87");
    _StackForceSlow();
    SetX87Top(Constant(0)); // top reset to zero
    _StoreContextGPR(OpSize::i8Bit, Constant(0xFFFFUL), offsetof(FEXCore::Core::CPUState, AbridgedFTW));
    MMXState = MMXState_MMX;
  }

  void ChgStateMMX_X87() override {
    LOGMAN_THROW_A_FMT(MMXState == MMXState_MMX, "Expected state to be MMX");
    // The opcode dispatcher register cache is used for MMX, but the x87 pass register cache is used for x87, spill to
    // context to ensure coherence.
    FlushRegisterCache(false, true);
    // We explicitly initialize to x87 state in StartNewBlock.
    // So if we ever change this to do something else, we need to
    // make sure that we consider if we need to explicitly set it there.
    MMXState = MMXState_X87;
  }

  bool DestIsLockedMem(FEXCore::X86Tables::DecodedOp Op) const {
    return DestIsMem(Op) && (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK) != 0;
  }

  bool DestIsMem(FEXCore::X86Tables::DecodedOp Op) const {
    return !Op->Dest.IsGPR();
  }

  void CreateJumpBlocks(const fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks>* Blocks);
  bool BlockSetRIP {false};

  bool Multiblock {};
  bool Is64BitMode {};
  uint64_t Entry {};

  // Set if mono hacks are enabled and the current block is the mono callsite backpatcher, in which case the
  // XCHG ops that would patch code are replaced with a hook that performs the write and manually invalidates
  // the target address.
  bool IsMonoBackpatcherBlock {false};
  IROp_IRHeader* CurrentHeader {};

  [[nodiscard]]
  bool IsTSOEnabled(RegClass Class) const {
    if (CTX->IsHardwareTSOSupported()) {
      return false;
    } else if (ForceTSO == ForceTSOMode::ForceEnabled) {
      return true;
    } else if (ForceTSO == ForceTSOMode::ForceDisabled) {
      return false;
    } else if (Class == RegClass::FPR) {
      return CTX->IsVectorAtomicTSOEnabled();
    } else {
      return CTX->IsAtomicTSOEnabled();
    }
  }

  Ref _StoreMemAutoTSO(RegClass Class, OpSize Size, Ref Addr, Ref Value, OpSize Align = OpSize::i8Bit) {
    if (IsTSOEnabled(Class)) {
      return _StoreMemTSO(Class, Size, Value, Addr, Invalid(), Align, MemOffsetType::SXTX, 1);
    } else {
      return _StoreMem(Class, Size, Value, Addr, Invalid(), Align, MemOffsetType::SXTX, 1);
    }
  }
  Ref _StoreMemGPRAutoTSO(OpSize Size, Ref Addr, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMemAutoTSO(RegClass::GPR, Size, Addr, Value, Align);
  }
  Ref _StoreMemFPRAutoTSO(OpSize Size, Ref Addr, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMemAutoTSO(RegClass::FPR, Size, Addr, Value, Align);
  }

  Ref _LoadMemAutoTSO(RegClass Class, OpSize Size, Ref ssa0, OpSize Align = OpSize::i8Bit) {
    if (IsTSOEnabled(Class)) {
      return _LoadMemTSO(Class, Size, ssa0, Invalid(), Align, MemOffsetType::SXTX, 1);
    } else {
      return _LoadMem(Class, Size, ssa0, Invalid(), Align, MemOffsetType::SXTX, 1);
    }
  }
  Ref _LoadMemGPRAutoTSO(OpSize Size, Ref ssa0, OpSize Align = OpSize::i8Bit) {
    return _LoadMemAutoTSO(RegClass::GPR, Size, ssa0, Align);
  }
  Ref _LoadMemFPRAutoTSO(OpSize Size, Ref ssa0, OpSize Align = OpSize::i8Bit) {
    return _LoadMemAutoTSO(RegClass::FPR, Size, ssa0, Align);
  }

  Ref _LoadMemAutoTSO(RegClass Class, OpSize Size, const AddressMode& A, OpSize Align = OpSize::i8Bit) {
    const bool AtomicTSO = IsTSOEnabled(Class) && !A.NonTSO;
    const auto B =
      SelectAddressModeCached(A, GetGPROpSize(), CTX->HostFeatures.SupportsTSOImm9, AtomicTSO, Class != RegClass::GPR, Size, true);

    if (AtomicTSO) {
      return _LoadMemTSO(Class, Size, B.Base, B.Index, Align, B.IndexType, B.IndexScale);
    } else {
      return _LoadMem(Class, Size, B.Base, B.Index, Align, B.IndexType, B.IndexScale);
    }
  }
  Ref _LoadMemGPRAutoTSO(OpSize Size, const AddressMode& A, OpSize Align = OpSize::i8Bit) {
    return _LoadMemAutoTSO(RegClass::GPR, Size, A, Align);
  }
  Ref _LoadMemFPRAutoTSO(OpSize Size, const AddressMode& A, OpSize Align = OpSize::i8Bit) {
    return _LoadMemAutoTSO(RegClass::FPR, Size, A, Align);
  }

  AddressMode SelectPairAddressMode(const AddressMode& A, IR::OpSize Size) {
    const auto CacheCtx = MakeAddrCacheContext();
    return FEXCore::IR::SelectPairAddressMode(this, A, GetGPROpSize(), Size, &CacheCtx);
  }


  RefPair LoadMemPair(RegClass Class, OpSize Size, Ref Base, uint32_t Offset) {
    RefPair Values = AllocatePair(Class, Size);
    _LoadMemPair(Class, Size, Base, Offset, Values.Low, Values.High);
    return Values;
  }
  RefPair LoadMemPairFPR(OpSize Size, Ref Base, uint32_t Offset) {
    return LoadMemPair(RegClass::FPR, Size, Base, Offset);
  }

  RefPair _LoadMemPairAutoTSO(RegClass Class, OpSize Size, const AddressMode& A, OpSize Align = OpSize::i8Bit) {
    const bool AtomicTSO = IsTSOEnabled(Class) && !A.NonTSO;

    // Use ldp if possible (including vector TSO with a single trailing dmb ishld), otherwise fallback on two loads.
    if ((!AtomicTSO || Class == RegClass::FPR) && !A.Segment && Size >= OpSize::i32Bit && Size <= OpSize::i128Bit) {
      const auto B = SelectPairAddressMode(A, Size);
      auto Result = LoadMemPair(Class, Size, B.Base, B.Offset);
      if (AtomicTSO) {
        _Fence(IR::FenceType::Load);
      }
      return Result;
    }

    AddressMode HighA = A;
    HighA.Offset += IR::OpSizeToSize(Size);

    return {
      .Low = _LoadMemAutoTSO(Class, Size, A, Align),
      .High = _LoadMemAutoTSO(Class, Size, HighA, Align),
    };
  }
  RefPair _LoadMemPairFPRAutoTSO(OpSize Size, const AddressMode& A, OpSize Align = OpSize::i8Bit) {
    return _LoadMemPairAutoTSO(RegClass::FPR, Size, A, Align);
  }

  Ref _StoreMemAutoTSO(RegClass Class, OpSize Size, const AddressMode& A, Ref Value, OpSize Align = OpSize::i8Bit) {
    const bool AtomicTSO = IsTSOEnabled(Class) && !A.NonTSO;
    const auto B =
      SelectAddressModeCached(A, GetGPROpSize(), CTX->HostFeatures.SupportsTSOImm9, AtomicTSO, Class != RegClass::GPR, Size, true);

    if (AtomicTSO) {
      return _StoreMemTSO(Class, Size, Value, B.Base, B.Index, Align, B.IndexType, B.IndexScale);
    } else {
      return _StoreMem(Class, Size, Value, B.Base, B.Index, Align, B.IndexType, B.IndexScale);
    }
  }
  Ref _StoreMemGPRAutoTSO(OpSize Size, const AddressMode& A, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMemAutoTSO(RegClass::GPR, Size, A, Value, Align);
  }
  Ref _StoreMemFPRAutoTSO(OpSize Size, const AddressMode& A, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMemAutoTSO(RegClass::FPR, Size, A, Value, Align);
  }

  void _StoreMemPairAutoTSO(RegClass Class, OpSize Size, const AddressMode& A, Ref Value1, Ref Value2, OpSize Align = OpSize::i8Bit) {
    const auto SizeInt = IR::OpSizeToSize(Size);
    const bool AtomicTSO = IsTSOEnabled(Class) && !A.NonTSO;

    // Use stp if possible (including vector TSO with a single leading dmb ish), otherwise fallback on two stores.
    if ((!AtomicTSO || Class == RegClass::FPR) && !A.Segment && Size >= OpSize::i32Bit && Size <= OpSize::i128Bit) {
      const auto B = SelectPairAddressMode(A, Size);
      if (AtomicTSO) {
        _Fence(IR::FenceType::LoadStore);
      }
      _StoreMemPair(Class, Size, Value1, Value2, B.Base, B.Offset);
    } else {
      auto B = A;

      _StoreMemAutoTSO(Class, Size, B, Value1, OpSize::i8Bit);
      B.Offset += SizeInt;
      _StoreMemAutoTSO(Class, Size, B, Value2, OpSize::i8Bit);
    }
  }
  void _StoreMemPairFPRAutoTSO(OpSize Size, const AddressMode& A, Ref Value1, Ref Value2, OpSize Align = OpSize::i8Bit) {
    return _StoreMemPairAutoTSO(RegClass::FPR, Size, A, Value1, Value2, Align);
  }

  Ref Pop(IR::OpSize Size, Ref SP_RMW) {
    Ref Value = _AllocateGPR(false);
    _Pop(Size, SP_RMW, Value);
    return Value;
  }

  Ref Pop(IR::OpSize Size) {
    Ref SP = _RMWHandle(LoadGPRRegister(X86State::REG_RSP));
    Ref Value = _AllocateGPR(false);

    _Pop(Size, SP, Value);

    // Store the new stack pointer
    StoreGPRRegister(X86State::REG_RSP, SP);
    return Value;
  }

  Ref VZeroExtendOperand(OpSize Size, X86Tables::DecodedOperand Op, Ref Value) {
    bool IsMMX = Op.IsGPR() && Op.Data.GPR.GPR >= X86State::REG_MM_0;
    // Every load to a vector register clears the bits above the loaded size, whatever the addressing mode.
    bool AlreadyExtended = !Op.IsGPR() || IsMMX;

    return AlreadyExtended ? Value : _VMov(Size, Value);
  }

  void Push(IR::OpSize Size, Ref Value) {
    auto OldSP = LoadGPRRegister(X86State::REG_RSP);
    auto NewSP = _Push(GetGPROpSize(), Size, Value, OldSP);
    StoreGPRRegister(X86State::REG_RSP, NewSP);
    // Flush only REG_RSP (preserving FS/GS base, AddrCache, CFInverted, lazy PF/AF, MMX/AVXHigh,
    // and x87 C0..C3 cache across pushes such as Win32 SEH prologues and cdecl argument pushes).
    const uint64_t RspBit = 1ULL << (GPR0Index + X86State::REG_RSP);
    if (RegCache.Written & RspBit) {
      WriteRegisterCache(RspBit);
    }
    RegCache.Cached &= ~RspBit;
    RegCache.Partial &= ~RspBit;
  }

  static constexpr int X87FlagCacheIndex(unsigned BitOffset) {
    switch (BitOffset) {
    case FEXCore::X86State::X87FLAG_C0_LOC: return 0;
    case FEXCore::X86State::X87FLAG_C1_LOC: return 1;
    case FEXCore::X86State::X87FLAG_C2_LOC: return 2;
    case FEXCore::X86State::X87FLAG_C3_LOC: return 3;
    default: return -1;
    }
  }

  static constexpr unsigned X87FlagLocFromCacheIndex(unsigned Idx) {
    constexpr unsigned Locs[4] = {
      FEXCore::X86State::X87FLAG_C0_LOC,
      FEXCore::X86State::X87FLAG_C1_LOC,
      FEXCore::X86State::X87FLAG_C2_LOC,
      FEXCore::X86State::X87FLAG_C3_LOC,
    };
    return Locs[Idx];
  }

  struct {
    std::array<Ref, 4> Value {};
    uint8_t CachedMask {};
    uint8_t DirtyMask {};
    uint8_t ConstZeroMask {};
  } X87FlagCache {};

  void FlushX87FlagCache(bool Invalidate) {
    uint8_t Dirty = X87FlagCache.DirtyMask;
    X87FlagCache.DirtyMask = 0;
    static_assert(FEXCore::X86State::X87FLAG_C1_LOC == FEXCore::X86State::X87FLAG_C0_LOC + 1);
    static_assert((ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC) % 2) == 0);
    if ((Dirty & 0b0011) == 0b0011 && (X87FlagCache.ConstZeroMask & 0b0010) != 0) {
      // C0 is strictly 0/1 (upper byte 0) and C1 is known zero, so one 16-bit
      // little-endian store writes C0 (low byte) and C1 = 0 (high byte).
      _StoreContextGPR(OpSize::i16Bit, X87FlagCache.Value[0], ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::X87FLAG_C0_LOC));
      Dirty &= static_cast<uint8_t>(~0b0011);
    }
    while (Dirty != 0) {
      const unsigned Idx = std::countr_zero(Dirty);
      Dirty &= static_cast<uint8_t>(Dirty - 1);
      _StoreContextGPR(OpSize::i8Bit, X87FlagCache.Value[Idx], ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, X87FlagLocFromCacheIndex(Idx)));
    }
    if (Invalidate) {
      X87FlagCache.CachedMask = 0;
      X87FlagCache.ConstZeroMask = 0;
      X87FlagCache.Value.fill(nullptr);
    }
  }

  void ResetX87FlagCache() {
    X87FlagCache.CachedMask = 0;
    X87FlagCache.DirtyMask = 0;
    X87FlagCache.ConstZeroMask = 0;
    X87FlagCache.Value.fill(nullptr);
  }

  [[nodiscard]]
  bool IsX87FlagKnownZero(unsigned BitOffset) const {
    const int Idx = X87FlagCacheIndex(BitOffset);
    return Idx >= 0 && ((X87FlagCache.CachedMask & X87FlagCache.ConstZeroMask) & (1U << Idx)) != 0;
  }

  struct ArithRef {
    IREmitter* E {};
    bool IsConstant {};
    union {
      Ref R {};
      uint64_t C;
    };

    ArithRef() {}

    ArithRef(IREmitter* IREmit, Ref Reference)
      : E(IREmit)
      , IsConstant(false)
      , R(Reference) {}

    ArithRef(IREmitter* IREmit, uint64_t K)
      : E(IREmit)
      , IsConstant(true)
      , C(K) {}

    ArithRef Neg() {
      return IsConstant ? ArithRef(E, -C) : ArithRef(E, E->_Neg(OpSize::i64Bit, R));
    }

    ArithRef And(uint64_t K) {
      return IsConstant ? ArithRef(E, C & K) : ArithRef(E, E->_And(OpSize::i64Bit, R, E->Constant(K)));
    }

    ArithRef Presub(uint64_t K) {
      return IsConstant ? ArithRef(E, K - C) : ArithRef(E, E->Sub(OpSize::i64Bit, E->Constant(K), R));
    }

    ArithRef Lshl(uint64_t Shift) {
      if (Shift == 0) {
        return *this;
      } else if (IsConstant) {
        return ArithRef(E, C << Shift);
      } else {
        return ArithRef(E, E->_Lshl(OpSize::i64Bit, R, E->Constant(Shift)));
      }
    }

    ArithRef Bfe(unsigned Start, unsigned Size) {
      if (IsConstant) {
        return ArithRef(E, (C >> Start) & ((1ull << Size) - 1));
      } else {
        return ArithRef(E, E->_Bfe(OpSize::i64Bit, Size, Start, R));
      }
    }

    ArithRef Sbfe(unsigned Start, unsigned Size) {
      if (IsConstant) {
        uint64_t SourceMask = Size == 64 ? ~0ULL : ((1ULL << Size) - 1);
        SourceMask <<= Start;

        int64_t NewConstant = (C & SourceMask) >> Start;
        NewConstant <<= 64 - Size;
        NewConstant >>= 64 - Size;

        return ArithRef(E, NewConstant);
      } else {
        return ArithRef(E, E->_Sbfe(OpSize::i64Bit, Size, Start, R));
      }
    }

    Ref BfiInto(Ref Bitfield, unsigned Start, unsigned Size) {
      if (IsConstant && (Size > 0 && Size < 64)) {
        uint64_t SourceMask = (1ULL << Size) - 1;
        uint64_t SourceMaskShifted = SourceMask << Start;

        if (C == 0) {
          return E->_And(OpSize::i64Bit, Bitfield, E->_InlineConstant(~SourceMaskShifted));
        } else if (C == SourceMask) {
          return E->_Or(OpSize::i64Bit, Bitfield, E->_InlineConstant(SourceMaskShifted));
        }
      }

      if (IsConstant) {
        return E->_Bfi(OpSize::i64Bit, Size, Start, Bitfield, E->Constant(C));
      } else {
        return E->_Bfi(OpSize::i64Bit, Size, Start, Bitfield, R);
      }
    }

    ArithRef MaskBit(OpSize Size) {
      if (IsConstant) {
        uint64_t ShiftMask = Size == OpSize::i64Bit ? 63 : 31;
        uint64_t Result = 1ull << (C & ShiftMask);
        if (ShiftMask == 31) {
          Result &= ((1ull << 32) - 1);
        }

        return ArithRef(E, Result);
      } else {
        return ArithRef(E, E->_Lshl(Size, E->Constant(1), R));
      }
    }

    Ref Ref() {
      return IsConstant ? E->Constant(C) : R;
    }

    bool IsDefinitelyZero() const {
      return IsConstant && C == 0;
    }
  };

  ArithRef ARef(Ref R) {
    uint64_t C;

    if (IsValueConstant(WrapNode(R), &C)) {
      return ARef(C);
    } else {
      return ArithRef(this, R);
    }
  }

  ArithRef ARef(uint64_t K) {
    return ArithRef(this, K);
  }

  [[nodiscard]]
  bool IsZeroOffsetBaseOnlyMem(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand) const;
  [[nodiscard]]
  bool IsSVEBroadcastOffsetFoldable(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize DstSize,
                                    IR::OpSize ElementSize) const;
  Ref EmitBroadcastFromMem(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize DstSize, IR::OpSize ElementSize);
  std::pair<Ref, int16_t>
  SelectSVENonTemporalAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize AccessSize, bool IsLoad);
  Ref TryEmitExtendVectorMemLoad(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, IR::OpSize DstSize,
                                 IR::OpSize ElementSize, IR::OpSize DstElementSize, bool Signed);

  ///< Segment telemetry tracking
  uint32_t SegmentsNeedReadCheck {~0U};
  void CheckLegacySegmentWrite(Ref NewNode, uint32_t SegmentReg);
  void CheckLegacySegmentRead(Ref NewNode, uint32_t SegmentReg);
};

constexpr inline void InstallToTable(auto& FinalTable, const auto& LocalTable) {
  for (const auto& Op : LocalTable) {
    auto OpNum = Op.Op;
    auto Dispatcher = Op.Ptr;
    for (uint8_t i = 0; i < Op.Count; ++i) {
      auto& TableOp = FinalTable[OpNum + i];
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
      if (TableOp.OpcodeDispatcher.OpDispatch) {
        ERROR_AND_DIE_FMT("Duplicate Entry {}", TableOp.Name);
      }
#endif

      TableOp.OpcodeDispatcher.OpDispatch = Dispatcher;
    }
  }
}

} // namespace FEXCore::IR
