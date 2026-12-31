// SPDX-License-Identifier: MIT
/*
$info$
tags: backend|arm64
$end_info$
*/

#pragma once

#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/JIT/BlockLayout.h"
#include "Interface/Core/JIT/DebugData.h"
#include "Interface/Core/JIT/Relocations.h"
#include "Interface/Core/JIT/LazyAFPAnalysis.h"
#include "Interface/Core/JIT/SuspendAnalysis.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IntrusiveIRList.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/map.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/string.h>
#include <FEXCore/fextl/vector.h>
#include <FEXCore/Utils/LongJump.h>

#include <CodeEmitter/Emitter.h>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <variant>

namespace FEXCore {
struct GuestToHostMap;
}
namespace FEXCore::Core {
struct InternalThreadState;
}
namespace FEXCore::Context {
struct ExitFunctionLinkData;
using BlockDelinkerFunc = void* (*)(ExitFunctionLinkData* Record);
} // namespace FEXCore::Context
namespace FEXCore::IR {
class RegisterAllocationPass;
}

namespace FEXCore::CPU {
class Arm64JITCore final : public CPUBackend, public Arm64Emitter {
public:
  explicit Arm64JITCore(FEXCore::Context::ContextImpl* ctx, FEXCore::Core::InternalThreadState* Thread);
  ~Arm64JITCore() override;

  [[nodiscard]]
  CPUBackend::CompiledCode EmitJITCode(uint64_t Entry, uint64_t Size, bool SingleInst, const FEXCore::IR::IRListView* IR,
                                       FEXCore::Core::DebugData* DebugData, bool CheckTF, uint32_t HotCount) override;

  [[nodiscard]]
  FEXCore::Core::DebugData& GetDebugData() override {
    return UnitDebugData;
  }

  void Recycle(CompiledCode&& Code) override {
    CodeData = std::move(Code);
  }

  [[nodiscard]]
  CPUBackend::CompiledCode LoadCachedCode(std::span<const uint8_t> HostBytes) override;
  static bool IsIndirectBranchPicDelinker(FEXCore::Context::BlockDelinkerFunc Delinker);
  static uint64_t GetCarriedExitGuestRIP(FEXCore::Context::ExitFunctionLinkData* Record, FEXCore::Context::BlockDelinkerFunc Delinker);
  // Links an exit in the copy of a block to HostCode, the code of its target, after Delinker has undone its link. Returns false if it stays
  // as it is: a thread that has run the copy already has linked it, or it's an indirect branch that isn't bound to a target or can't reach
  // HostCode. Requires BlockLinksLock to be held.
  static bool LinkCarriedExit(GuestToHostMap& Map, FEXCore::Context::ExitFunctionLinkData* Record,
                              FEXCore::Context::BlockDelinkerFunc Delinker, uintptr_t HostCode);

  void ClearCache() override;

  void ClearRelocations() override {
    Relocations.clear();
  }

  enum class FallbackVTMP1Kind : uint8_t {
    None,
    F32,
    F64,
    F80,
  };

private:
  const bool HostSupportsSVE128 {};
  const bool HostSupportsSVE256 {};
  const bool HostSupportsAVX256 {};
  const bool HostSupportsRPRES {};
  const bool HostSupportsAFP {};
  const bool HostLazyAFP {};
  // Apple APFLG: guest PF/AF live in NZCV bits 26/27, so 8/16-bit flag
  // operations must leave the x86 values of the narrow result there.
  const bool HostSupportsAPFLG {};
  const bool HostSupportsSHA3 {};

  // APFLG: after a shifted 8/16-bit compare set NZCV, recompute PF/AF with the
  // unshifted 32-bit form (they only depend on the low bits) and put NZCV back
  // with RMIF, which leaves bits 26/27 alone.
  void APFLGFixNarrowCompare(bool IsAdd, ARMEmitter::Register Src1, ARMEmitter::Register Src2);
  // APFLG: NZ of an 8/16-bit value with C=V=0 and x86 PF/AF (AF=0).
  void APFLGTestNarrow(IR::OpSize OpSize, ARMEmitter::Register Src);

  struct RestartOptions {
    enum class Control : uint64_t {
      Incoming = 0,
      EnableFarARM64Jumps = 1,
      NeedsLargerJITSpace = 2,
    };
  };

  // FEXCore makes assumptions in the JIT about certain conditions being true.
  // In the rare case when those assumptions are broken, FEX needs to safely restart the JIT.
  RestartOptions RestartControl {};
  bool RequiresFarARM64Jumps {};
  // Default to 6 instructions per SSA node.
  uint32_t SSANodeMultiplier {24};

  ARMEmitter::BiDirectionalLabel* PendingTargetLabel {};
  ARMEmitter::BiDirectionalLabel* PendingCallReturnTargetLabel {};

  // Constant 0 whose register the SubNZCV right before it already wrote.
  IR::Ref ZeroWrittenBySub {};
  // Dynamic physical register encoding for x30 (LR), if present in GeneralRegisters.
  IR::PhysicalRegister LRPhysReg {IR::PhysicalRegister::Invalid()};

  struct FallbackVTMP1State {
    IR::PhysicalRegister Reg {IR::PhysicalRegister::Invalid()};
    FallbackVTMP1Kind Kind {FallbackVTMP1Kind::None};
    bool Deferred {false};
  };
  FallbackVTMP1State FallbackVTMP1 {};

  bool IsPhysRegLiveAfter(const IR::IROp_Header* CurOp, IR::Ref Node, IR::PhysicalRegister TargetReg) const;
  bool CanDeferFallbackVTMP1(IR::Ref Node, IR::PhysicalRegister DstReg, FallbackVTMP1Kind Kind) const;

  FEXCore::Context::ContextImpl* CTX {};
  const FEXCore::IR::IRListView* IR {};
  uint64_t Entry {};
  CPUBackend::CompiledCode CodeData {};

  fextl::vector<ARMEmitter::BiDirectionalLabel> JumpTargets;
  BlockLayoutState BlockLayout;
  uint32_t CurrentEmittedBlockID {};
  fextl::vector<uint32_t> BlockOrder;
  fextl::vector<uint8_t> IsBackEdgeTarget;

  // Blocks the decoder made for a guest address start a guest instruction: they carry its offset, or are the entry block.
  // StartsInstruction marks a loop that starts at the entry block, but is entered through a separate block.
  // Emit the pending interrupt check at every entry point (covering inter-multiblock edges and call returns) and at every
  // intra-multiblock back-edge target (covering all loops, including self-loops and irreducible loops), while skipping
  // forward-only internal blocks where execution reaches an exit or back-edge in bounded instructions. Blocks inside an
  // instruction, like a REP loop, have neither, so that loop finishes first.
  bool StartsWithInterruptCheck(const IR::IROp_CodeBlock* Block) const {
    return Block->EntryPoint || ((Block->GuestEntryOffset != 0 || Block->StartsInstruction) && IsBackEdgeTarget[Block->ID]);
  }

  // Used by ClearPendingStateBeforeStores
  fextl::vector<uint8_t> StoresBeforeCheck;
  void ClearPendingStateBeforeStores();

  ARMEmitter::BiDirectionalLabel* JumpTarget(IR::OrderedNodeWrapper Node) {
    auto Block = IR->GetOp<IR::IROp_CodeBlock>(Node);
    return &JumpTargets[Block->ID];
  }

  ARMEmitter::BiDirectionalLabel* CallReturnTarget(IR::OrderedNodeWrapper Node) {
    if (!HasMultipleBlocks) {
      return &OnlyBlockReturnTarget;
    }
    auto Block = IR->GetOp<IR::IROp_CodeBlock>(Node);
    return &CallReturnTargets[Block->ID];
  }

  fextl::vector<ARMEmitter::BiDirectionalLabel> CallReturnTargets;
  bool HasMultipleBlocks {};
  // For a unit of one block, which no call inside of it can return to. Needs no memory.
  ARMEmitter::BiDirectionalLabel OnlyBlockReturnTarget {};

  struct PendingJumpThunk {
    uint64_t CallerAddress;
    uint64_t GuestRIP;
    ARMEmitter::ForwardLabel Label;
    uint64_t PatchSiteAddress = 0;
    uint8_t PatchSiteSize = 0;
  };
  fextl::vector<PendingJumpThunk> PendingJumpThunks;

  // Lazy FEAT_AFP state within the current IR CodeBlock (used when HostLazyAFP is true).
  // True once EnsureAFPActive() has been emitted in the current basic block and no mid-block
  // SpillStaticRegs/FillStaticRegs or PopRoundingMode has intervened.
  bool BlockAFPEnsured {};
  ARMEmitter::Register RoundingSkipStubReg {ARMEmitter::Reg::zr};
  bool RoundingSkipStubUsesBit63 {};
  LazyAFPAnalysis LazyAFP;
  // Set if any exit in the current multiblock targets an ARM64EC fast leaf; prevents DiskCache persistence.
  bool BlockHasArm64ECFastLeaf {};
  bool BlockSkipDiskCache {};

  // Tracks whether the immediately preceding IR op in the current basic block was a
  // non-sequential VTBL2 that staged {VTBL2CachedTable1, VTBL2CachedTable2} in {VTMP1, VTMP2}.
  bool VTBL2TableCached {};
  IR::OpSize VTBL2CachedOpSize {};
  ARMEmitter::VRegister VTBL2CachedTable1 {ARMEmitter::VReg::v0};
  ARMEmitter::VRegister VTBL2CachedTable2 {ARMEmitter::VReg::v0};
  ARMEmitter::VRegister VTBL2CachedDst {ARMEmitter::VReg::v0};

  struct PendingAFPColdStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::BackwardLabel ResumeLabel;
    uint64_t PinnedFPRSlots {};
  };
  fextl::vector<PendingAFPColdStub> PendingAFPColdStubs;

  struct PendingAvxHighClearStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::BackwardLabel ResumeLabel;
    uint16_t Mask {};
    uint64_t PinnedFPRSlots {};
  };
  fextl::vector<PendingAvxHighClearStub> PendingAvxHighClearStubs;
  uint16_t BlockAvxHighDirtyMask {};
  uint16_t BlockAvxHighCleanMask {};

#ifdef ARCHITECTURE_arm64ec
  struct PendingQPCFallbackStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::ForwardLabel RetMissLabel;
    ARMEmitter::BackwardLabel CallReturnLabel;
    uint64_t NewRIP {};
    bool PushCallRet {};
  };
  fextl::vector<PendingQPCFallbackStub> PendingQPCFallbackStubs;

  struct PendingInlineFastLeafFallbackStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::ForwardLabel RetMissLabel;
    ARMEmitter::BackwardLabel CallReturnLabel;
    uint64_t NewRIP {};
    bool PushCallRet {};
  };
  fextl::vector<PendingInlineFastLeafFallbackStub> PendingInlineFastLeafFallbackStubs;
#endif
  struct PendingRetMissStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::Register RipReg;
  };
  fextl::vector<PendingRetMissStub> PendingRetMissStubs;

  struct PendingL1ColdStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::BackwardLabel ResumeLabel;
    ARMEmitter::Register RipReg;
    bool IsCall {};
  };
  fextl::vector<PendingL1ColdStub> PendingL1ColdStubs;

  struct PendingIndirectPicStub {
    ARMEmitter::ForwardLabel LinkLabel;
    ARMEmitter::ForwardLabel MissLabel;
    ARMEmitter::ForwardLabel RelinkLabel;
    ARMEmitter::ForwardLabel PicRecordLabel;
    ARMEmitter::BackwardLabel InlineL1Label;
    uint64_t GateAddress {};
    uint64_t BranchAddress {};
    uint64_t InlineL1Address {};
    ARMEmitter::Register RipReg;
    ARMEmitter::XRegister CallReturnAddressReg {ARMEmitter::XReg::zr};
    ARMEmitter::BiDirectionalLabel* CallReturnTarget {};
    bool IsCall {};
  };
  fextl::vector<PendingIndirectPicStub> PendingIndirectPicStubs;

  using OpType = void (Arm64JITCore::*)(const IR::IROp_Header* IROp, IR::Ref Node);

  // The rare case of an operation that checks for it with a branch, behind the code of the block.
  struct PendingOpStub {
    ARMEmitter::ForwardLabel ColdLabel;
    ARMEmitter::BackwardLabel ResumeLabel;
    OpType Emit;
    const IR::IROp_Header* IROp;
    IR::Ref Node;
    // The guest instruction that the stub belongs to, for signals.
    FEXCore::Core::DebugDataGuestOpcode GuestOpcode;
    uint64_t PinnedFPRSlots {};
    bool CustomResume {};
  };
  fextl::vector<PendingOpStub> PendingOpStubs;
  PendingOpStub* CurrentOpStub {};
  // The reference is valid until the next stub is added.
  PendingOpStub& AddOpStub(OpType Emit, const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitDiv128Stub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitUDiv128Stub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVMAddUBSStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVMAddUBSWDStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitSetRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitPushRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitPopRoundingModeStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVLoadVectorMaskedStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVLoadVectorMaskedPairStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVStoreVectorMaskedStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVStoreVectorMaskedPairStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVLoadVectorGatherMaskedStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVLoadVectorGatherMaskedPairStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitVLoadVectorGatherMaskedQPSStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitMemSetBody(const IR::IROp_Header* IROp, IR::Ref Node, int32_t Direction);
  void EmitMemSetBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitMemCpyBody(const IR::IROp_Header* IROp, IR::Ref Node, int32_t Direction, bool OutlineOverlap);
  void EmitMemCpyOverlapBody(const IR::IROp_Header* IROp, int32_t Direction);
  void EmitMemCpyBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitMemCpyForwardOverlapStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitMemCpyBackwardOverlapStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitRepScasVectorStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitRepScasBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitRepCmpsVectorStub(const IR::IROp_Header* IROp, IR::Ref Node);
  void EmitRepCmpsBackwardStub(const IR::IROp_Header* IROp, IR::Ref Node);

  // Raises #DE for one division.
  struct PendingDivideErrorStub {
    ARMEmitter::ForwardLabel Label;
    uint64_t GuestEntryOffset;
    bool CarryInverted;
    uint64_t PinnedFPRSlots {};
  };
  fextl::vector<PendingDivideErrorStub> PendingDivideErrorStubs;
  struct PendingCodeChangedStub {
    ARMEmitter::ForwardLabel ColdLabel;
    // The guest instruction that has to be translated again
    uint64_t GuestEntryOffset;
  };
  fextl::vector<PendingCodeChangedStub> PendingCodeChangedStubs;

  // Sets the x86 flags of a COMISS after the branch on it was taken.
  struct PendingFloatFlagsStub {
    ARMEmitter::ForwardLabel Label;
    ARMEmitter::BiDirectionalLabel* Target;
    IR::CondClass Cond;
    uint8_t Flags;
    uint64_t PinnedFPRSlots {};
  };
  fextl::vector<PendingFloatFlagsStub> PendingFloatFlagsStubs;

  uint64_t CurrentPinnedSlots {};
  fextl::vector<JITPinnedVectorRange> PinnedVectorRanges;
  void UpdatePinnedVectorRange(uint64_t PinnedSlots);

#ifdef _WIN32
  struct PendingExternalEntryStub {
    uint64_t GuestRIP;
    uint32_t GuestEntryOffset;
    ARMEmitter::BiDirectionalLabel* InternalTarget;
  };
  fextl::vector<PendingExternalEntryStub> PendingExternalEntryStubs;
  MultiblockSuspendAnalysis SuspendAnalysis;
#endif

  Utils::PoolBufferWithTimedRetirement<uint8_t*, 5000, 500> TempCodeBufferAllocator;

  static uint64_t ExitFunctionLink(FEXCore::Core::CpuStateFrame* Frame, FEXCore::Context::ExitFunctionLinkData* Record);
  static uint64_t IndirectBranchLink(FEXCore::Core::CpuStateFrame* Frame, uintptr_t RecordWithFlags, uint64_t GuestRip);

  [[nodiscard]]
  ARMEmitter::Register GetReg(IR::PhysicalRegister Reg) const {
    const auto RegClass = Reg.AsRegClass();

    LOGMAN_THROW_A_FMT(RegClass == IR::RegClass::GPRFixed || RegClass == IR::RegClass::GPR, "Unexpected Class: {}", Reg.Class);

    if (RegClass == IR::RegClass::GPRFixed) {
      // PF/AF static slots are reclaimed as dynamic registers when PF/AF live in NZCV (APFLG).
      LOGMAN_THROW_A_FMT(PFAFInRegisters || (StaticRegisters[Reg.Reg] != REG_PF && StaticRegisters[Reg.Reg] != REG_AF), "PF/AF static "
                                                                                                                        "register used "
                                                                                                                        "without PF/AF "
                                                                                                                        "registers");
      return StaticRegisters[Reg.Reg];
    } else if (RegClass == IR::RegClass::GPR) {
      return GeneralRegisters[Reg.Reg];
    }

    FEX_UNREACHABLE;
  }

  [[nodiscard]]
  ARMEmitter::Register GetReg(IR::Ref Node) const {
    return GetReg(IR::PhysicalRegister(Node));
  }

  [[nodiscard]]
  ARMEmitter::Register GetReg(IR::OrderedNodeWrapper Wrap) const {
    return GetReg(IR::PhysicalRegister(Wrap));
  }

  [[nodiscard]]
  ARMEmitter::VRegister GetVReg(IR::PhysicalRegister Reg) const {
    const auto RegClass = Reg.AsRegClass();

    LOGMAN_THROW_A_FMT(RegClass == IR::RegClass::FPRFixed || RegClass == IR::RegClass::FPR, "Unexpected Class: {}", Reg.Class);

    if (RegClass == IR::RegClass::FPRFixed) {
      if (Reg.Reg >= StaticFPRegisters.size()) {
        return GeneralFPRegisters[GeneralFPRegisters.size() - 1 - (Reg.Reg - StaticFPRegisters.size())];
      }
      return StaticFPRegisters[Reg.Reg];
    } else if (RegClass == IR::RegClass::FPR) {
      return GeneralFPRegisters[Reg.Reg];
    }

    FEX_UNREACHABLE;
  }

  [[nodiscard]]
  ARMEmitter::VRegister GetVReg(IR::Ref Node) const {
    return GetVReg(IR::PhysicalRegister(Node));
  }

  [[nodiscard]]
  ARMEmitter::VRegister GetVReg(IR::OrderedNodeWrapper Wrap) const {
    return GetVReg(IR::PhysicalRegister(Wrap));
  }

  [[nodiscard]]
  static IR::RegClass GetRegClass(IR::Ref Node) {
    return IR::PhysicalRegister(Node).AsRegClass();
  }

  [[nodiscard]]
  ARMEmitter::Register GetZeroableReg(IR::OrderedNodeWrapper Src) const {
    uint64_t Const;
    if (IsInlineConstant(Src, &Const)) {
      LOGMAN_THROW_A_FMT(Const == 0, "Only valid constant");
      return ARMEmitter::Reg::zr;
    } else {
      return GetReg(Src);
    }
  }

  // Converts IR-base shift type to ARMEmitter shift type.
  // Will be a no-op, only a type conversion since the two definitions match.
  [[nodiscard]]
  static ARMEmitter::ShiftType ConvertIRShiftType(IR::ShiftType Shift) {
    return Shift == IR::ShiftType::LSL ? ARMEmitter::ShiftType::LSL :
           Shift == IR::ShiftType::LSR ? ARMEmitter::ShiftType::LSR :
           Shift == IR::ShiftType::ASR ? ARMEmitter::ShiftType::ASR :
                                         ARMEmitter::ShiftType::ROR;
  }

  [[nodiscard]]
  static ARMEmitter::Size ConvertSize(const IR::IROp_Header* Op) {
    return Op->Size == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  }

  [[nodiscard]]
  static ARMEmitter::Size ConvertSize48(const IR::IROp_Header* Op) {
    LOGMAN_THROW_A_FMT(Op->Size == IR::OpSize::i32Bit || Op->Size == IR::OpSize::i64Bit, "Invalid size");
    return ConvertSize(Op);
  }

  [[nodiscard]]
  static ARMEmitter::Size ConvertSize(IR::OpSize Size) {
    return Size == IR::OpSize::i64Bit ? ARMEmitter::Size::i64Bit : ARMEmitter::Size::i32Bit;
  }

  [[nodiscard]]
  static ARMEmitter::SubRegSize ConvertSubRegSize16(IR::OpSize ElementSize) {
    LOGMAN_THROW_A_FMT(ElementSize == IR::OpSize::i8Bit || ElementSize == IR::OpSize::i16Bit || ElementSize == IR::OpSize::i32Bit ||
                         ElementSize == IR::OpSize::i64Bit || ElementSize == IR::OpSize::i128Bit,
                       "Invalid size");
    return ElementSize == IR::OpSize::i8Bit  ? ARMEmitter::SubRegSize::i8Bit :
           ElementSize == IR::OpSize::i16Bit ? ARMEmitter::SubRegSize::i16Bit :
           ElementSize == IR::OpSize::i32Bit ? ARMEmitter::SubRegSize::i32Bit :
           ElementSize == IR::OpSize::i64Bit ? ARMEmitter::SubRegSize::i64Bit :
                                               ARMEmitter::SubRegSize::i128Bit;
  }

  [[nodiscard]]
  static ARMEmitter::SubRegSize ConvertSubRegSize16(const IR::IROp_Header* Op) {
    return ConvertSubRegSize16(Op->ElementSize);
  }

  [[nodiscard]]
  static ARMEmitter::SubRegSize ConvertSubRegSize8(IR::OpSize ElementSize) {
    LOGMAN_THROW_A_FMT(ElementSize != IR::OpSize::i128Bit, "Invalid size");
    return ConvertSubRegSize16(ElementSize);
  }

  [[nodiscard]]
  static ARMEmitter::SubRegSize ConvertSubRegSize8(const IR::IROp_Header* Op) {
    return ConvertSubRegSize8(Op->ElementSize);
  }

  [[nodiscard]]
  static ARMEmitter::SubRegSize ConvertSubRegSize4(const IR::IROp_Header* Op) {
    LOGMAN_THROW_A_FMT(Op->ElementSize != IR::OpSize::i64Bit, "Invalid size");
    return ConvertSubRegSize8(Op);
  }

  [[nodiscard]]
  static ARMEmitter::SubRegSize ConvertSubRegSize248(const IR::IROp_Header* Op) {
    LOGMAN_THROW_A_FMT(Op->ElementSize != IR::OpSize::i8Bit, "Invalid size");
    return ConvertSubRegSize8(Op);
  }

  [[nodiscard]]
  static ARMEmitter::VectorRegSizePair ConvertSubRegSizePair16(const IR::IROp_Header* Op) {
    return ARMEmitter::ToVectorSizePair(ConvertSubRegSize16(Op));
  }

  [[nodiscard]]
  static ARMEmitter::VectorRegSizePair ConvertSubRegSizePair8(const IR::IROp_Header* Op) {
    LOGMAN_THROW_A_FMT(Op->ElementSize != IR::OpSize::i128Bit, "Invalid size");
    return ConvertSubRegSizePair16(Op);
  }

  [[nodiscard]]
  static ARMEmitter::VectorRegSizePair ConvertSubRegSizePair248(const IR::IROp_Header* Op) {
    LOGMAN_THROW_A_FMT(Op->ElementSize != IR::OpSize::i8Bit, "Invalid size");
    return ConvertSubRegSizePair8(Op);
  }

  [[nodiscard]]
  static ARMEmitter::Condition MapCC(IR::CondClass Cond) {
    switch (Cond) {
    case IR::CondClass::EQ: return ARMEmitter::Condition::CC_EQ;
    case IR::CondClass::NEQ: return ARMEmitter::Condition::CC_NE;
    case IR::CondClass::SGE: return ARMEmitter::Condition::CC_GE;
    case IR::CondClass::SLT: return ARMEmitter::Condition::CC_LT;
    case IR::CondClass::SGT: return ARMEmitter::Condition::CC_GT;
    case IR::CondClass::SLE: return ARMEmitter::Condition::CC_LE;
    case IR::CondClass::UGE: return ARMEmitter::Condition::CC_CS;
    case IR::CondClass::ULT: return ARMEmitter::Condition::CC_CC;
    case IR::CondClass::UGT: return ARMEmitter::Condition::CC_HI;
    case IR::CondClass::ULE: return ARMEmitter::Condition::CC_LS;
    case IR::CondClass::FLU: return ARMEmitter::Condition::CC_LT;
    case IR::CondClass::FGE: return ARMEmitter::Condition::CC_GE;
    case IR::CondClass::FLEU: return ARMEmitter::Condition::CC_LE;
    case IR::CondClass::FGT: return ARMEmitter::Condition::CC_GT;
    case IR::CondClass::FU:
    case IR::CondClass::VS: return ARMEmitter::Condition::CC_VS;
    case IR::CondClass::FNU:
    case IR::CondClass::VC: return ARMEmitter::Condition::CC_VC;
    case IR::CondClass::MI: return ARMEmitter::Condition::CC_MI;
    case IR::CondClass::PL: return ARMEmitter::Condition::CC_PL;
    default: LOGMAN_MSG_A_FMT("Unsupported compare type"); return ARMEmitter::Condition::CC_NV;
    }
  }

  [[nodiscard]]
  static bool IsFPR(IR::RegClass Class) {
    return Class == IR::RegClass::FPR || Class == IR::RegClass::FPRFixed;
  }

  [[nodiscard]]
  static bool IsGPR(IR::RegClass Class) {
    return Class == IR::RegClass::GPR || Class == IR::RegClass::GPRFixed;
  }

  [[nodiscard]]
  static bool IsGPR(IR::Ref Node) {
    return IsGPR(GetRegClass(Node));
  }

  [[nodiscard]]
  static bool IsFPR(IR::Ref Node) {
    return IsFPR(GetRegClass(Node));
  }

  [[nodiscard]]
  static bool IsGPR(IR::OrderedNodeWrapper Wrap) {
    return IsGPR(IR::PhysicalRegister(Wrap).AsRegClass());
  }

  [[nodiscard]]
  static bool IsFPR(IR::OrderedNodeWrapper Wrap) {
    return IsFPR(IR::PhysicalRegister(Wrap).AsRegClass());
  }

  [[nodiscard]]
  ARMEmitter::ExtendedMemOperand GenerateMemOperand(IR::OpSize AccessSize, ARMEmitter::Register Base, IR::OrderedNodeWrapper Offset,
                                                    IR::MemOffsetType OffsetType, uint8_t OffsetScale);

  [[nodiscard]]
  ARMEmitter::Register ApplyMemOperand(IR::OpSize AccessSize, ARMEmitter::Register Base, ARMEmitter::Register Tmp,
                                       IR::OrderedNodeWrapper Offset, IR::MemOffsetType OffsetType, uint8_t OffsetScale);

  // NOTE: Will use TMP1 as a way to encode immediates that happen to fall outside
  //       the limits of the scalar plus immediate variant of SVE load/stores.
  //
  //       TMP1 is safe to use again once this memory operand is used with its
  //       equivalent loads or stores that this was called for.
  [[nodiscard]]
  ARMEmitter::SVEMemOperand GenerateSVEMemOperand(IR::OpSize ElementSize, ARMEmitter::Register Base, IR::OrderedNodeWrapper Offset,
                                                  IR::MemOffsetType OffsetType, uint8_t OffsetScale);

  [[nodiscard]]
  bool IsInlineConstant(const IR::OrderedNodeWrapper& WNode, uint64_t* Value = nullptr) const {
    if (WNode.IsImmediate()) {
      return false;
    }

    auto OpHeader = IR->GetOp<IR::IROp_Header>(WNode);
    if (OpHeader->Op == IR::IROps::OP_INLINECONSTANT) {
      if (Value) {
        *Value = OpHeader->C<IR::IROp_InlineConstant>()->Constant;
      }
      return true;
    }
    return false;
  }
  [[nodiscard]]
  bool IsInlineEntrypointOffset(const IR::OrderedNodeWrapper& WNode, uint64_t* Value) const {
    if (WNode.IsImmediate()) {
      return false;
    }

    auto OpHeader = IR->GetOp<IR::IROp_Header>(WNode);
    if (OpHeader->Op == IR::IROps::OP_INLINEENTRYPOINTOFFSET) {
      if (Value) {
        uint64_t Mask = ~0ULL;
        if (OpHeader->Size == IR::OpSize::i32Bit) {
          Mask = 0xFFFF'FFFFULL;
        }
        *Value = (Entry + OpHeader->C<IR::IROp_InlineEntrypointOffset>()->Offset) & Mask;
      }
      return true;
    }
    return false;
  }

  [[nodiscard]]
  bool IsRegDeadAfter(IR::Ref ProducerNode, IR::Ref AfterNode, IR::PhysicalRegister Reg, uint32_t ExpectedUses = 1) const;
  [[nodiscard]]
  bool IsConstantFusedWithNext(IR::Ref ConstNode);
  [[nodiscard]]
  bool TryFuseSelectTwoConst(IR::Ref Const1Node, IR::Ref Const2Node, IR::Ref ConsumerNode, bool Emit);
  [[nodiscard]]
  bool TryFuseDeadConstantALUOp(IR::Ref ConstNode, IR::Ref ConsumerNode, bool Emit);
  [[nodiscard]]
  bool TryFuseDeadConstantConversionOp(IR::Ref ConstNode, IR::Ref ConsumerNode, bool Emit);
  [[nodiscard]]
  bool TryEmitSelectConstPair(ARMEmitter::Size EmitSize, ARMEmitter::Register Dst, ARMEmitter::Condition Cond, uint64_t TrueVal,
                              uint64_t FalseVal, bool Emit);
  [[nodiscard]]
  bool TryEmitCSSCSelectImm(ARMEmitter::Size EmitSize, ARMEmitter::Register Dst, ARMEmitter::Register Cmp1, IR::CondClass Cond,
                            uint64_t Val, bool Direct, bool Emit);
  void EmitSelectCompare(const IR::IROp_Select* Op);
  void EmitSelectFromNZCV(ARMEmitter::Size EmitSize, ARMEmitter::Register Dst, ARMEmitter::Condition Cond, IR::OrderedNodeWrapper TrueVal,
                          IR::OrderedNodeWrapper FalseVal);
  void EmitVInsGPR(const IR::IROp_Header* IROp, IR::Ref Node, ARMEmitter::Register Src);

  struct LiveRange {
    uint32_t Begin;
    uint32_t End;
  };

  // Leaves a unit that counts to the guest address in TMP1. It won't run often enough to make up for linking its exits, or for the
  // time that it takes to emit a lookup.
  void EmitUnlinkedExit(bool Call) {
    str(TMP1, STATE, offsetof(FEXCore::Core::CpuStateFrame, State.rip));
    ldr(TMP2, STATE, offsetof(FEXCore::Core::CpuStateFrame, UnlinkedExit));
    if (Call) {
      blr(TMP2);
    } else {
      br(TMP2);
    }
  }

  void EmitLinkedBranch(uint64_t GuestRIP, bool Call, uint64_t PatchSiteAddress = 0, uint8_t PatchSiteSize = 0) {
    if (HotCount) {
      InsertGuestRIPMove(TMP1, GuestRIP);
      EmitUnlinkedExit(Call);
      return;
    }
    PendingJumpThunks.push_back({GetCursorAddress<uint64_t>(), GuestRIP, {}, PatchSiteAddress, PatchSiteSize});
    auto& Thunk = PendingJumpThunks.back();
    BindOrRestart(&Thunk.Label);
    if (Call) {
      bl_OrRestart(&Thunk.Label);
    } else {
      b_OrRestart(&Thunk.Label);
    }
  }

  // Restart helpers
  template<ARMEmitter::IsLabel T>
  void bl_OrRestart(T* Label) {
    if (bl(Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    // We can support this but currently unnecessary.
    ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void b_OrRestart(T* Label) {
    if (b(Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    // We can support this but currently unnecessary.
    ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void b_OrRestart(ARMEmitter::Condition Cond, T* Label) {
    if (RequiresFarARM64Jumps) {
      ARMEmitter::ForwardLabel Skip {};
      // Wrap a manual Cond check around an unconditional branch; this can encode larger offsets
      (void)b(InvertCondition(Cond), &Skip);
      if (b(Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
      }

      (void)Bind(&Skip);
      return;
    }

    if (b(Cond, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void cbz_OrRestart(ARMEmitter::Size s, ARMEmitter::Register rt, T* Label) {
    if (RequiresFarARM64Jumps) {
      ARMEmitter::ForwardLabel Skip {};
      // Wrap a manual Cond check around an unconditional branch; this can encode larger offsets
      (void)cbnz(s, rt, &Skip);
      if (b(Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
      }

      (void)Bind(&Skip);
      return;
    }

    if (cbz(s, rt, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void cbnz_OrRestart(ARMEmitter::Size s, ARMEmitter::Register rt, T* Label) {
    if (RequiresFarARM64Jumps) {
      ARMEmitter::ForwardLabel Skip {};
      // Wrap a manual Cond check around an unconditional branch; this can encode larger offsets
      (void)cbz(s, rt, &Skip);
      if (b(Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
      }

      (void)Bind(&Skip);
      return;
    }

    if (cbnz(s, rt, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void tbz_OrRestart(ARMEmitter::Register rt, uint32_t Bit, T* Label) {
    if (RequiresFarARM64Jumps) {
      ARMEmitter::ForwardLabel Skip {};
      // Wrap a manual Cond check around an unconditional branch; this can encode larger offsets
      (void)tbnz(rt, Bit, &Skip);
      if (b(Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
      }

      (void)Bind(&Skip);
      return;
    }

    if (tbz(rt, Bit, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void tbnz_OrRestart(ARMEmitter::Register rt, uint32_t Bit, T* Label) {
    if (RequiresFarARM64Jumps) {
      ARMEmitter::ForwardLabel Skip {};
      // Wrap a manual Cond check around an unconditional branch; this can encode larger offsets
      (void)tbz(rt, Bit, &Skip);
      if (b(Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Tried to branch larger than 128MB away!");
      }

      (void)Bind(&Skip);
      return;
    }

    if (tbnz(rt, Bit, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void adr_OrRestart(ARMEmitter::Register rd, T* Label) {
    if (RequiresFarARM64Jumps) {
      if (LongAddressGen(rd, Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Unable to encode long ADR.");
      }
      return;
    }
    if (adr(rd, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void adrp_OrRestart(ARMEmitter::Register rd, T* Label) {
    if (RequiresFarARM64Jumps) {
      if (LongAddressGen(rd, Label) == ARMEmitter::BranchEncodeSucceeded::Failure) {
        ERROR_AND_DIE_FMT("Unable to encode long ADRP.");
      }
      return;
    }
    if (adrp(rd, Label) == ARMEmitter::BranchEncodeSucceeded::Success) {
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  template<ARMEmitter::IsLabel T>
  void BindOrRestart(T* Label) {
    if (Bind(Label)) {
      return;
    }

    if (RequiresFarARM64Jumps) {
      // This should have been caught before this point.
      ERROR_AND_DIE_FMT("Unhandled long bind");
      return;
    }

    FEXCore::UncheckedLongJump::LongJump(ThreadState->RestartJump, FEXCore::ToUnderlying(RestartOptions::Control::EnableFarARM64Jumps));
  }

  IR::RegisterAllocationPass* RAPass {};
  FEXCore::Core::DebugData UnitDebugData {};
  FEXCore::Core::DebugData* DebugData {};

  void ResetStack();
  /**
   * @name Relocations
   * @{ */

  /**
   * @brief A literal pair relocation object for named symbol literals
   */
  struct NamedSymbolLiteralPair {
    ARMEmitter::ForwardLabel Loc;
    uint64_t Lit;
    Relocation MoveABI {};
  };

  /**
   * @brief Inserts a thunk relocation
   *
   * @param Reg - The GPR to move the thunk handler in to
   * @param Sum - The hash of the thunk
   */
  void InsertNamedThunkRelocation(ARMEmitter::Register Reg, const IR::SHA256Sum& Sum);

  /**
   * @brief Inserts a guest GPR move relocation
   *
   * @param Reg - The GPR to move the guest RIP in to
   * @param Constant - The guest RIP that will be relocated
   */
  void InsertGuestRIPMove(ARMEmitter::Register Reg, uint64_t Constant);

  void InsertGuestPatchableMove(FEXCore::CPU::RelocationTypes Type, ARMEmitter::Register Reg, uint64_t Value, uint64_t SiteAddress,
                                uint8_t ValueSize);

  /**
   * @brief Inserts a named symbol as a literal in memory
   *
   * Need to use `PlaceNamedSymbolLiteral` with the return value to place the literal in the desired location
   *
   * @param Op The named symbol to place
   *
   * @return A temporary `NamedSymbolLiteralPair`
   */
  NamedSymbolLiteralPair InsertNamedSymbolLiteral(FEXCore::CPU::RelocNamedSymbolLiteral::NamedSymbol Op);

  /**
   * @brief Inserts a relocation for a constant value relative to the guest entrypoint
   *
   * @param Reg - The GPR to move the guest RIP in to
   * @param Constant - The guest RIP that will be relocated
   */
  NamedSymbolLiteralPair InsertGuestRIPLiteral(uint64_t GuestRIP);

  /**
   * @brief Like InsertGuestRIPLiteral, but with patch information to recompute value from live guest bytes at cache load time
   */
  NamedSymbolLiteralPair InsertGuestPatchableRIPLiteral(uint64_t GuestRIP, uint64_t SiteAddress, uint8_t ValueSize);

  /**
   * @brief Place the named symbol literal relocation in memory
   *
   * @param Lit - Which literal to place
   */
  void PlaceNamedSymbolLiteral(NamedSymbolLiteralPair Lit);

  fextl::vector<FEXCore::CPU::Relocation> Relocations;

  /**
   * Returns any relocations generated since the last call to TakeRelocations.
   *
   * GuestBaseAddress must match the base virtual address to which the
   * input x86 binary is mapped.
   */
  fextl::vector<FEXCore::CPU::Relocation> TakeRelocations(uint64_t GuestBaseAddress) override;

  /**  @} */

  uint32_t SpillSlots {};

  [[nodiscard]]
  uint32_t GetSpillSlotSize() const {
    // 16-byte slots cover all GPR and 128-bit ASIMD/NEON spills on non-SVE256 hosts,
    // halving spill-stack L1D footprint while preserving 16-byte SP alignment.
    return HostSupportsSVE256 ? 32U : 16U;
  }

  using ScalarFMAOpCaller =
    std::function<void(ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2, ARMEmitter::VRegister Src3)>;
  void VFScalarFMAOperation(IR::OpSize OpSize, IR::OpSize ElementSize, ScalarFMAOpCaller ScalarEmit, ARMEmitter::VRegister Dst,
                            ARMEmitter::VRegister Upper, ARMEmitter::VRegister Vector1, ARMEmitter::VRegister Vector2,
                            ARMEmitter::VRegister Addend);
  using ScalarBinaryOpCaller = std::function<void(ARMEmitter::VRegister Dst, ARMEmitter::VRegister Src1, ARMEmitter::VRegister Src2)>;
  void VFScalarOperation(IR::OpSize OpSize, IR::OpSize ElementSize, bool ZeroUpperBits, ScalarBinaryOpCaller ScalarEmit, ARMEmitter::VRegister Dst,
                         ARMEmitter::VRegister Vector1, ARMEmitter::VRegister Vector2, bool HardwareMergesUpper = true);
  using ScalarUnaryOpCaller = std::function<void(ARMEmitter::VRegister Dst, std::variant<ARMEmitter::VRegister, ARMEmitter::Register> SrcVar)>;
  void VFScalarUnaryOperation(IR::OpSize OpSize, IR::OpSize ElementSize, bool ZeroUpperBits, ScalarUnaryOpCaller ScalarEmit,
                              ARMEmitter::VRegister Dst, ARMEmitter::VRegister Vector1,
                              std::variant<ARMEmitter::VRegister, ARMEmitter::Register> Vector2);

  void EmitMaskedLoad128Cold(IR::OpSize ElementSize, ARMEmitter::VRegister TempDst, ARMEmitter::VRegister MaskReg,
                             ARMEmitter::Register BaseAddr, uint64_t BaseOffset, bool MaskPrepackedInTMP3, bool CheckHalfAllOnes);
  void EmitMaskedStore128Cold(IR::OpSize ElementSize, ARMEmitter::VRegister DataReg, ARMEmitter::VRegister MaskReg,
                              ARMEmitter::Register BaseAddr, uint64_t BaseOffset, bool MaskPrepackedInTMP3, bool CheckHalfAllOnes);
  void EmitGatherLoadScalar(IR::OpSize ElementSize, ARMEmitter::Register DestReg, std::optional<ARMEmitter::Register> BaseAddr,
                            ARMEmitter::Register IdxReg, IR::OpSize VectorIndexSize, uint8_t OffsetScale, IR::OpSize AddrSize);
  void EmitGather128Fast(IR::OpSize ElementSize, ARMEmitter::VRegister Dst, std::optional<ARMEmitter::Register> BaseAddr,
                         ARMEmitter::VRegister VectorIndexLow, std::optional<ARMEmitter::VRegister> VectorIndexHigh, IR::OpSize VectorIndexSize,
                         size_t IndexElementOffsetStart, uint8_t OffsetScale, IR::OpSize AddrSize, size_t NumDataElements);
  void EmitGather128Cold(IR::OpSize ElementSize, ARMEmitter::VRegister Dst, bool DstIsFixed, ARMEmitter::VRegister IncomingDst,
                         std::optional<ARMEmitter::Register> BaseAddr, ARMEmitter::VRegister VectorIndexLow,
                         std::optional<ARMEmitter::VRegister> VectorIndexHigh, ARMEmitter::VRegister MaskReg, IR::OpSize VectorIndexSize,
                         size_t IndexElementOffsetStart, uint8_t OffsetScale, IR::OpSize AddrSize, size_t NumDataElements,
                         bool MaskPrepackedInTMP3, bool CheckHalfAllOnes, bool ZeroUpper64, bool Use3VRegAllOnes = false);

  void Emulate128BitGather(IR::OpSize Size, IR::OpSize ElementSize, ARMEmitter::VRegister Dst,
                           std::optional<ARMEmitter::VRegister> IncomingDst, std::optional<ARMEmitter::Register> BaseAddr,
                           ARMEmitter::VRegister VectorIndexLow, std::optional<ARMEmitter::VRegister> VectorIndexHigh,
                           std::optional<ARMEmitter::VRegister> MaskReg, IR::OpSize VectorIndexSize, size_t DataElementOffsetStart,
                           size_t IndexElementOffsetStart, uint8_t OffsetScale, IR::OpSize AddrSize, bool MaskAllOnes);

  void EmitTFCheck();
  bool CompilingCheckTF {};

  // Saves the host flags to State.flags. Clobbers TMP1.
  void SpillNZCV();
  // Restores them from there. Clobbers TMP1.
  void FillNZCV();
  // Unsigned 128-bit by 64-bit division. Goes to DoesNotFit before it writes Quotient and Remainder, if the quotient has more than 64 bits
  // or the divisor is zero. Clobbers NZCV and the temporary registers.
  void EmitDivllu(ARMEmitter::Register Quotient, ARMEmitter::Register Remainder, ARMEmitter::Register Upper, ARMEmitter::Register Lower,
                  ARMEmitter::Register Divisor, ARMEmitter::ForwardLabel* DoesNotFit);
  // Divides Upper:Lower by Divisor, each of Size, which is 8 to 32 bits. An 8-bit division has no Upper, its dividend is the low 16 bits of
  // Lower. Goes to DivideError before it writes Quotient and Remainder. Clobbers the temporary registers, keeps NZCV.
  void EmitNarrowingDivide(IR::OpSize Size, bool Signed, ARMEmitter::Register Quotient, ARMEmitter::Register Remainder, ARMEmitter::Register Lower,
                           IR::OrderedNodeWrapper Upper, ARMEmitter::Register Divisor, ARMEmitter::ForwardLabel* DivideError);
  // Adds code that raises #DE for the guest instruction that is being compiled, and returns the label to branch to. The next call can
  // invalidate the pointer.
  ARMEmitter::ForwardLabel* AddDivideErrorStub();
  void EmitCodeChangedStubs();
  // Turns the raw flags of an FCMP into those of a COMISS. Cond is a condition that is known to hold for the raw flags.
  void EmitFloatFlags(IR::CondClass Cond, uint8_t Flags);

  void EmitPendingInterruptFaultCheck();
  void EmitSuspendInterruptCheck();

  // Not 0 while a unit is compiled that counts its entries. The count is in front of its code.
  uint32_t HotCount {};
  ARMEmitter::BackwardLabel EntryCount {};
  // Guest address of the entry, for the addresses in a unit that counts. See InsertGuestRIPMove.
  ARMEmitter::BackwardLabel EntryRIP {};
  ARMEmitter::ForwardLabel CountUsedUp {};

  // ARM64EC lazy FEAT_AFP: emit a 2-instruction (3 under far jumps) fast-path guard (ldrb + cbz to cold stub)
  // before the first AFP-dependent op in a basic block so FPCR.NEP|AH are only enabled on demand.
  void EnsureAFPActive();
  void InvalidateBlockAFPEnsured() {
    BlockAFPEnsured = false;
    BlockAvxHighDirtyMask = 0;
    BlockAvxHighCleanMask = 0;
  }
  void MarkAvxHighDirty(uint16_t Mask);
  void EmitAvxHighZeroStores(uint16_t Mask);
  void EmitClearAvxHighDirtyMaskBits(uint16_t Mask);
  void EmitClearAvxHigh(uint16_t Mask);
  void EmitContextClearStores(uint32_t Offset, uint32_t Size);
  bool IsAFPEnsuredAtEntry(uint32_t BlockID) const {
    return !LazyAFP.EnsuredAtEntry.empty() && LazyAFP.EnsuredAtEntry[BlockID] != 0;
  }
  // Must come before a jump to TargetBlock: enables AFP if that block relies on it. Preserves NZCV and allocated registers.
  void EnsureAFPForTarget(IR::OrderedNodeWrapper TargetBlock);

  [[nodiscard]] bool BlockHasEntryPointPrologue(const IR::IROp_CodeBlock* Block) const;
  [[nodiscard]] bool ShouldInvertCondJump(uint32_t BlockID, const IR::IROp_CondJump* Op) const;

  [[nodiscard]] bool HasLiveCallerSavedDynamicRegsAfter(IR::Ref Node) const;

  void EmitEntryPoint(bool CheckTF, bool EmitSuspendCheck = true);

  [[nodiscard]] CodeBuffer::CodeBufferAllocation AllocateCodeBufferInSharedCache(size_t Size);

#define DEF_OP(x) void Op_##x(IR::IROp_Header const* IROp, IR::Ref Node)

  ///< Unhandled handler
  DEF_OP(Unhandled);

  ///< No-op Handler
  DEF_OP(NoOp);

#define IROP_DISPATCH_DEFS
#include <FEXCore/IR/IRDefines_Dispatch.inc>
#undef DEF_OP
};

#define DEF_OP(x) void Arm64JITCore::Op_##x(IR::IROp_Header const* IROp, IR::Ref Node)

[[nodiscard]]
fextl::unique_ptr<CPUBackend> CreateArm64JITCore(FEXCore::Context::ContextImpl* ctx, FEXCore::Core::InternalThreadState* Thread);

} // namespace FEXCore::CPU
