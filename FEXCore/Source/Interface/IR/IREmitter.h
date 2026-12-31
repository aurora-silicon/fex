// SPDX-License-Identifier: MIT
#pragma once

#include "CodeEmitter/Emitter.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IntrusiveIRList.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>

#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <span>
#include <stdint.h>
#include <string.h>

namespace FEXCore::IR {

class IREmitterBase {
public:
  IREmitterBase(FEXCore::Utils::IntrusivePooledAllocator& ThreadAllocator, bool SupportsTSOImm9)
    : DualListData {ThreadAllocator, 8 * 1024 * 1024}
    , SupportsTSOImm9(SupportsTSOImm9) { }

  virtual ~IREmitterBase() = default;

  void ReownOrClaimBuffer() {
    DualListData.ReownOrClaimBuffer();

    // Reset the working list on new buffer.
    ResetWorkingList();
  }

  void DelayedDisownBuffer() {
    DualListData.DelayedDisownBuffer();
  }

  void ValidateDisownedOrFree() const {
    DualListData.ValidateDisownedOrFree();
  }

  IRListView ViewIR() {
    return IRListView(&DualListData);
  }

  /**
   * @name IR allocation routines
   *
   * @{ */

  RegClass WalkFindRegClass(Ref Node) const;

  // These inlining helpers are used by IRDefines.inc so define first.
  Ref InlineMem(OpSize Size, Ref Offset, MemOffsetType OffsetType, uint8_t& OffsetScale, bool TSO = false) {
    uint64_t Imm {};
    if (Offset == InvalidNode || OffsetType != MemOffsetType::SXTX || !IsValueConstant(WrapNode(Offset), &Imm)) {
      return Offset;
    }

    // The immediate may be scaled in the IR, we need to correct for that.
    Imm *= OffsetScale;

    // Signed immediate unscaled 9-bit range for both regular and LRCPC2 ops.
    bool IsSIMM9 = ((int64_t)Imm >= -256) && ((int64_t)Imm <= 255);
    IsSIMM9 &= (SupportsTSOImm9 || !TSO);

    // Extended offsets for regular loadstore only.
    LOGMAN_THROW_A_FMT(Size >= IR::OpSize::i8Bit && Size <= IR::OpSize::i256Bit, "Must be sized");

    bool IsExtended = (Imm & (IR::OpSizeToSize(Size) - 1)) == 0 && Imm / IR::OpSizeToSize(Size) <= 4095;
    IsExtended &= !TSO;

    if (IsSIMM9 || IsExtended) {
      OffsetScale = 1;
      return _InlineConstant(Imm);
    } else {
      return Offset;
    }
  }

#define DEF_INLINE(Type, Variable, Filter)                          \
  Ref Inline##Type(OpSize Size, Ref Source) {                       \
    uint64_t Variable;                                              \
    if (IsValueConstant(WrapNode(Source), &Variable) && (Filter)) { \
      return _InlineConstant(Variable);                             \
    } else {                                                        \
      return Source;                                                \
    }                                                               \
  }

  DEF_INLINE(Any, _, true)
  DEF_INLINE(Zero, X, X == 0)
  DEF_INLINE(AddSub, X, ARMEmitter::IsImmAddSub(X))
  DEF_INLINE(LargeAddSub, X, ARMEmitter::IsImmAddSub(X) && Size >= OpSize::i32Bit);
  DEF_INLINE(Logical, X, ARMEmitter::Emitter::IsImmLogical(X, std::max((int)IR::OpSizeAsBits(Size), 32)));
  DEF_INLINE(SignedMinMax, X,
             static_cast<int64_t>(Size == OpSize::i32Bit ? static_cast<int32_t>(X) : X) >= -128 &&
               static_cast<int64_t>(Size == OpSize::i32Bit ? static_cast<int32_t>(X) : X) <= 127);
  DEF_INLINE(UnsignedMinMax, X, (Size == OpSize::i32Bit ? static_cast<uint32_t>(X) : X) <= 255);

  Ref InlineSubtractZero(OpSize Size, Ref Src1, Ref Src2) {
    // Only inline a zero if the other source is neither a foldable constant nor already an inline constant.
    return (IsValueConstant(WrapNode(Src2)) || IsValueInlineConstant(WrapNode(Src2))) ? Src1 : InlineZero(Size, Src1);
  }
#undef DEF_INLINE

// These handlers add cost to the constructor and destructor
// If it becomes an issue then blow them away
// GCC also generates some pretty atrocious code around these
// Use Clang!
#define IROP_ALLOCATE_HELPERS
#define IROP_DISPATCH_HELPERS
#include <FEXCore/IR/IRDefines.inc>
  IRPair<IROp_Jump> _Jump() {
    return _Jump(InvalidNode);
  }
  IRPair<IROp_CondJump> _CondJump(Ref ssa0, CondClass cond = CondClass::NEQ) {
    return _CondJump(ssa0, _InlineConstant(0), InvalidNode, InvalidNode, cond, GetOpSize(ssa0));
  }
  IRPair<IROp_CondJump> _CondJump(Ref ssa0, Ref ssa1, Ref ssa2, CondClass cond = CondClass::NEQ) {
    return _CondJump(ssa0, _InlineConstant(0), ssa1, ssa2, cond, GetOpSize(ssa0));
  }

  uint32_t AllocateSwitchJumpTable(std::span<const OrderedNodeWrapper> Targets) {
    const size_t CurOffset = DualListData.DataSize();
    const size_t AlignMask = alignof(OrderedNodeWrapper) - 1;
    const size_t Pad = (alignof(OrderedNodeWrapper) - (CurOffset & AlignMask)) & AlignMask;
    if (Pad != 0) {
      (void)DualListData.DataAllocate(Pad);
    }
    const size_t TableOffset = DualListData.DataSize();
    const size_t Bytes = Targets.size() * sizeof(OrderedNodeWrapper);
    void* Dst = DualListData.DataAllocate(Bytes);
    if (Bytes != 0) {
      memcpy(Dst, Targets.data(), Bytes);
    }
    LOGMAN_THROW_A_FMT(TableOffset <= UINT32_MAX, "SwitchJump table offset overflow");
    return static_cast<uint32_t>(TableOffset);
  }

  void SetSwitchJumpTarget(IROp_SwitchJump* Op, uint16_t Index, Ref Target) {
    LOGMAN_THROW_A_FMT(Index < Op->Count, "SwitchJump target index out of range");
    auto* Table = reinterpret_cast<OrderedNodeWrapper*>(DualListData.DataBegin() + Op->TableOffset);
    Table[Index] = WrapNode(Target);
  }

  void SetSwitchJumpFallbackTarget(IROp_SwitchJump* Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting SwitchJump fallback target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));
    Op->FallbackBlock.NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }

  IRPair<IROp_LoadContext> _LoadContextGPR(OpSize ByteSize, uint32_t Offset) {
    return _LoadContext(ByteSize, RegClass::GPR, Offset);
  }
  IRPair<IROp_LoadContext> _LoadContextFPR(OpSize ByteSize, uint32_t Offset) {
    return _LoadContext(ByteSize, RegClass::FPR, Offset);
  }
  IRPair<IROp_StoreContext> _StoreContextGPR(OpSize ByteSize, Ref Value, uint32_t Offset) {
    return _StoreContext(ByteSize, RegClass::GPR, Value, Offset);
  }
  IRPair<IROp_StoreContext> _StoreContextFPR(OpSize ByteSize, Ref Value, uint32_t Offset) {
    return _StoreContext(ByteSize, RegClass::FPR, Value, Offset);
  }

  IRPair<IROp_LoadContextIndexed> _LoadContextGPRIndexed(Ref Index, OpSize ByteSize, uint32_t BaseOffset, uint32_t Stride) {
    return _LoadContextIndexed(Index, ByteSize, BaseOffset, Stride, RegClass::GPR);
  }
  IRPair<IROp_LoadContextIndexed> _LoadContextFPRIndexed(Ref Index, OpSize ByteSize, uint32_t BaseOffset, uint32_t Stride) {
    return _LoadContextIndexed(Index, ByteSize, BaseOffset, Stride, RegClass::FPR);
  }
  IRPair<IROp_StoreContextIndexed> _StoreContextGPRIndexed(Ref Value, Ref Index, OpSize ByteSize, uint32_t BaseOffset, uint32_t Stride) {
    return _StoreContextIndexed(Value, Index, ByteSize, BaseOffset, Stride, RegClass::GPR);
  }
  IRPair<IROp_StoreContextIndexed> _StoreContextFPRIndexed(Ref Value, Ref Index, OpSize ByteSize, uint32_t BaseOffset, uint32_t Stride) {
    return _StoreContextIndexed(Value, Index, ByteSize, BaseOffset, Stride, RegClass::FPR);
  }

  IRPair<IROp_LoadMem> _LoadMem(RegClass Class, OpSize Size, Ref ssa0, OpSize Align = OpSize::i8Bit) {
    return _LoadMem(Class, Size, ssa0, Invalid(), Align, MemOffsetType::SXTX, 1);
  }
  IRPair<IROp_LoadMem> _LoadMemGPR(OpSize Size, Ref ssa0, OpSize Align = OpSize::i8Bit) {
    return _LoadMem(RegClass::GPR, Size, ssa0, Invalid(), Align, MemOffsetType::SXTX, 1);
  }
  IRPair<IROp_LoadMem> _LoadMemGPR(OpSize Size, Ref Addr, Ref Offset, OpSize Align, MemOffsetType OffsetType, uint8_t OffsetScale) {
    return _LoadMem(RegClass::GPR, Size, Addr, Offset, Align, OffsetType, OffsetScale);
  }
  IRPair<IROp_LoadMem> _LoadMemFPR(OpSize Size, Ref ssa0, OpSize Align = OpSize::i8Bit) {
    return _LoadMem(RegClass::FPR, Size, ssa0, Invalid(), Align, MemOffsetType::SXTX, 1);
  }
  IRPair<IROp_LoadMem> _LoadMemFPR(OpSize Size, Ref Addr, Ref Offset, OpSize Align, MemOffsetType OffsetType, uint8_t OffsetScale) {
    return _LoadMem(RegClass::FPR, Size, Addr, Offset, Align, OffsetType, OffsetScale);
  }
  IRPair<IROp_StoreMem> _StoreMem(RegClass Class, OpSize Size, Ref Addr, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMem(Class, Size, Value, Addr, Invalid(), Align, MemOffsetType::SXTX, 1);
  }
  IRPair<IROp_StoreMem> _StoreMemGPR(OpSize Size, Ref Addr, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMem(RegClass::GPR, Size, Value, Addr, Invalid(), Align, MemOffsetType::SXTX, 1);
  }
  IRPair<IROp_StoreMem> _StoreMemGPR(OpSize Size, Ref Value, Ref Addr, Ref Offset, OpSize Align, MemOffsetType OffsetType, uint8_t OffsetScale) {
    return _StoreMem(RegClass::GPR, Size, Value, Addr, Offset, Align, OffsetType, OffsetScale);
  }
  IRPair<IROp_StoreMem> _StoreMemFPR(OpSize Size, Ref Addr, Ref Value, OpSize Align = OpSize::i8Bit) {
    return _StoreMem(RegClass::FPR, Size, Value, Addr, Invalid(), Align, MemOffsetType::SXTX, 1);
  }
  IRPair<IROp_StoreMem> _StoreMemFPR(OpSize Size, Ref Value, Ref Addr, Ref Offset, OpSize Align, MemOffsetType OffsetType, uint8_t OffsetScale) {
    return _StoreMem(RegClass::FPR, Size, Value, Addr, Offset, Align, OffsetType, OffsetScale);
  }

  IRPair<IROp_StoreMemPair> _StoreMemPairGPR(OpSize Size, Ref Value1, Ref Value2, Ref Addr, uint32_t Offset) {
    return _StoreMemPair(RegClass::GPR, Size, Value1, Value2, Addr, Offset);
  }
  IRPair<IROp_StoreMemPair> _StoreMemPairFPR(OpSize Size, Ref Value1, Ref Value2, Ref Addr, uint32_t Offset) {
    return _StoreMemPair(RegClass::FPR, Size, Value1, Value2, Addr, Offset);
  }

  struct ConstantMeta {
    int32_t MaxBytes;
    ConstPad Pad;
    [[nodiscard]] bool operator==(const ConstantMeta&) const noexcept = default;
  };
  int64_t ConstantValues[32];
  ConstantMeta ConstantMetas[32];
  Ref ConstantRefs[32];
  uint32_t NrConstants {};
  uint32_t LastConstantHit {};

  [[nodiscard]]
  bool IsAppendingInCurrentBlock() const {
    return CurrentCodeBlock != nullptr && CurrentWriteCursor != nullptr && CurrentWriteCursor->Header.Next.NodeOffset == CurrentBlockEndOffset;
  }

  Ref Constant(int64_t Value, ConstPad Pad = IR::ConstPad::NoPad, int32_t MaxBytes = 0) {
    if (!IsAppendingInCurrentBlock()) [[unlikely]] {
      return _Constant(Value, Pad, MaxBytes);
    }

    // Search for the constant in the block-local pool, checking the last hit first.
    const unsigned Limit = std::min(NrConstants, 32u);
    if (Limit > 0) [[likely]] {
      const unsigned Hint = LastConstantHit;
      if (Hint < Limit && ConstantValues[Hint] == Value && ConstantMetas[Hint].Pad == Pad && ConstantMetas[Hint].MaxBytes == MaxBytes) {
        return ConstantRefs[Hint];
      }
      for (unsigned i = 0; i < Limit; ++i) {
        if (ConstantValues[i] == Value && ConstantMetas[i].Pad == Pad && ConstantMetas[i].MaxBytes == MaxBytes) {
          // When the ring has filled, promote hit constants into the newest slot so hot values
          // (0, 1, 8, -1, masks) are not evicted by one-off constants in large blocks.
          if (NrConstants >= 32u) {
            const unsigned Newest = (NrConstants - 1u) & 31u;
            if (i != Newest) {
              std::swap(ConstantValues[i], ConstantValues[Newest]);
              std::swap(ConstantMetas[i], ConstantMetas[Newest]);
              std::swap(ConstantRefs[i], ConstantRefs[Newest]);
              i = Newest;
            }
          }
          LastConstantHit = i;
          return ConstantRefs[i];
        }
      }
    }

    // Otherwise, materialize a fresh constant and pool it.
    Ref R = _Constant(Value, Pad, MaxBytes);
    const unsigned i = (NrConstants++) & 31u;
    ConstantValues[i] = Value;
    ConstantMetas[i] = {
      .MaxBytes = MaxBytes,
      .Pad = Pad,
    };
    ConstantRefs[i] = R;
    LastConstantHit = i;
    return R;
  }

  Ref Invalid() {
    return InvalidNode;
  }

  void SetJumpTarget(IR::IROp_Jump* Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting Jump target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));

    Op->Header.Args[0].NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }
  void SetTrueJumpTarget(IR::IROp_CondJump* Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting CondJump target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));

    Op->TrueBlock.NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }
  void SetFalseJumpTarget(IR::IROp_CondJump* Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting CondJump target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));

    Op->FalseBlock.NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }

  void SetJumpTarget(IRPair<IROp_Jump> Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting Jump target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));

    Op.first->Header.Args[0].NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }
  void SetTrueJumpTarget(IRPair<IROp_CondJump> Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting CondJump target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));
    Op.first->TrueBlock.NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }
  void SetFalseJumpTarget(IRPair<IROp_CondJump> Op, Ref Target) {
    LOGMAN_THROW_A_FMT(Target->Op(DualListData.DataBegin())->Op == OP_CODEBLOCK, "Tried setting CondJump target to %{} {}",
                       Target->Wrapped(DualListData.ListBegin()).ID(), IR::GetName(Target->Op(DualListData.DataBegin())->Op));
    Op.first->FalseBlock.NodeOffset = Target->Wrapped(DualListData.ListBegin()).NodeOffset;
  }

  /**  @} */
  RegClass WalkFindRegClass(OrderedNodeWrapper ssa) const {
    auto RealNode = ssa.GetNode(DualListData.ListBegin());
    return WalkFindRegClass(RealNode);
  }

  bool IsValueConstant(OrderedNodeWrapper ssa, uint64_t* Constant = nullptr) const {
    auto RealNode = ssa.GetNode(DualListData.ListBegin());
    const auto* IROp = RealNode->Op(DualListData.DataBegin());
    if (IROp->Op == OP_CONSTANT) {
      auto Op = IROp->C<IR::IROp_Constant>();
      if (Constant) {
        *Constant = Op->Constant;
      }
      return true;
    }
    return false;
  }

  bool IsValueInlineConstant(OrderedNodeWrapper ssa) const {
    auto RealNode = ssa.GetNode(DualListData.ListBegin());
    const auto* IROp = RealNode->Op(DualListData.DataBegin());
    if (IROp->Op == OP_INLINECONSTANT) {
      return true;
    }
    return false;
  }

  // Returns true if every bit of the vector value is set.
  bool IsValueVectorAllOnes(OrderedNodeWrapper ssa) const {
    auto RealNode = ssa.GetNode(DualListData.ListBegin());
    const auto* IROp = RealNode->Op(DualListData.DataBegin());
    if (IROp->Op == OP_VCMPEQ && IROp->Args[0].ID() == IROp->Args[1].ID()) {
      return true;
    }
    if (IROp->Op == OP_VECTORIMM) {
      const auto* Imm = IROp->C<IROp_VectorImm>();
      return (IROp->ElementSize == OpSize::i8Bit && Imm->Immediate == 0xFF && Imm->ShiftAmount == 0 && !Imm->Do64BitExpansion) ||
             (Imm->Do64BitExpansion && Imm->Immediate == 0xFF);
    }
    return false;
  }

  // Returns true if the value is a load of register Reg of class Class.
  bool IsValueLoadRegister(OrderedNodeWrapper ssa, RegClass Class, uint32_t Reg) const {
    auto RealNode = ssa.GetNode(DualListData.ListBegin());
    const auto* IROp = RealNode->Op(DualListData.DataBegin());
    if (IROp->Op != OP_LOADREGISTER) {
      return false;
    }

    auto Op = IROp->C<IR::IROp_LoadRegister>();
    return Op->Class == Class && Op->Reg == Reg;
  }

  FEXCore::IR::IROp_Header* GetOpHeader(OrderedNodeWrapper ssa) {
    Ref RealNode = ssa.GetNode(DualListData.ListBegin());
    return RealNode->Op(DualListData.DataBegin());
  }

  Ref UnwrapNode(OrderedNodeWrapper ssa) {
    return ssa.GetNode(DualListData.ListBegin());
  }

  OrderedNodeWrapper WrapNode(Ref node) {
    return node->Wrapped(DualListData.ListBegin());
  }

  // Returns argument Index of Node if the op of Node is Op. Else returns nullptr.
  Ref GetArgIfOp(Ref Node, IROps Op, unsigned Index) {
    if (!Node || GetOpHeader(WrapNode(Node))->Op != Op) {
      return nullptr;
    }

    return UnwrapNode(GetOpHeader(WrapNode(Node))->Args[Index]);
  }

  NodeIterator GetIterator(OrderedNodeWrapper wrapper) {
    return NodeIterator(DualListData.ListBegin(), DualListData.DataBegin(), wrapper);
  }

  void ReplaceAllUsesWithRange(Ref Node, Ref NewNode, AllNodesIterator Begin, AllNodesIterator End);

  void ReplaceUsesWithAfter(Ref Node, Ref NewNode, AllNodesIterator After) {
    ++After;
    ReplaceAllUsesWithRange(Node, NewNode, After, AllNodesIterator(DualListData.ListBegin(), DualListData.DataBegin()));
  }

  void ReplaceUsesWithAfter(Ref Node, Ref NewNode, Ref After) {
    auto Wrapped = After->Wrapped(DualListData.ListBegin());
    AllNodesIterator It = AllNodesIterator(DualListData.ListBegin(), DualListData.DataBegin(), Wrapped);

    ReplaceUsesWithAfter(Node, NewNode, It);
  }

  void ReplaceNodeArgument(Ref Node, uint8_t Arg, Ref NewArg);

  // Also moves the write cursor to the node before, if it is at Node.
  void Remove(Ref Node);
  void RemovePostRA(Ref Node) {
    Node->Unlink(DualListData.ListBegin());
  }
  // Puts a node back where RemovePostRA took it from. The nodes before and after it must be the same as then.
  void RestorePostRA(Ref Node) {
    const auto Base = DualListData.ListBegin();
    Node->Header.Previous.GetNode(Base)->append(Base, Node);
  }

  void CopyData(const IREmitterBase& rhs) {
    LOGMAN_THROW_A_FMT(rhs.DualListData.DataBackingSize() <= DualListData.DataBackingSize(), "Trying to take ownership of data that is too "
                                                                                             "large");
    LOGMAN_THROW_A_FMT(rhs.DualListData.ListBackingSize() <= DualListData.ListBackingSize(), "Trying to take ownership of data that is too "
                                                                                             "large");
    DualListData.CopyData(rhs.DualListData);
    InvalidNode = rhs.InvalidNode->Wrapped(rhs.DualListData.ListBegin()).GetNode(DualListData.ListBegin());
    CurrentWriteCursor = rhs.CurrentWriteCursor;
    CurrentBlockEndOffset = rhs.CurrentBlockEndOffset;
    NrConstants = 0;
    LastConstantHit = 0;
    CodeBlocks = rhs.CodeBlocks;
    for (auto& CodeBlock : CodeBlocks) {
      CodeBlock = CodeBlock->Wrapped(rhs.DualListData.ListBegin()).GetNode(DualListData.ListBegin());
    }
  }

  void SetWriteCursor(Ref Node) {
    CurrentWriteCursor = Node;
  }

  // Set cursor to write before Node
  void SetWriteCursorBefore(Ref Node) {
    auto IR = ViewIR();
    auto Before = IR.at(Node);
    --Before;

    SetWriteCursor((*Before).Node);
  }

  Ref GetWriteCursor() {
    return CurrentWriteCursor;
  }

  Ref GetCurrentBlock() {
    return CurrentCodeBlock;
  }

  /**
   * @brief This creates an orphaned code node
   * The IROp backing is in the correct list but the OrderedNode lives outside of the list
   *
   * XXX: This is because we don't want code blocks to interleave with current instruction IR ops currently
   * We can change this behaviour once we remove the old BeginBlock/EndBlock types
   *
   * @return OrderedNode
   */
  IRPair<IROp_CodeBlock> CreateCodeNode(bool EntryPoint = false, uint32_t GuestEntryOffset = 0) {
    SetWriteCursor(nullptr); // Orphan from any previous nodes

    auto ID = ViewIR().GetHeader()->BlockCount++;
    auto CodeNode = _CodeBlock(InvalidNode, InvalidNode, ID, EntryPoint, GuestEntryOffset);

    CodeBlocks.emplace_back(CodeNode);

    SetWriteCursor(nullptr); // Orphan from any future nodes

    auto Begin = _BeginBlock(CodeNode);
    CodeNode.first->Begin = Begin.Node->Wrapped(DualListData.ListBegin());

    auto EndBlock = _EndBlock(CodeNode);
    CodeNode.first->Last = EndBlock.Node->Wrapped(DualListData.ListBegin());

    return CodeNode;
  }

  /**
   * @name Links codeblocks together
   * Codeblocks are singly linked so we need to walk the list forward if the linked block isn't isn't the last
   *
   * eq.
   * CodeNode->Next -> Next
   * to
   * CodeNode->Next -> New -> Next
   *
   * @{ */
  /**  @} */
  void LinkCodeBlocks(Ref CodeNode, Ref Next) {
    [[maybe_unused]] auto CurrentIROp = CodeNode->Op(DualListData.DataBegin())->CW<FEXCore::IR::IROp_CodeBlock>();
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
    LOGMAN_THROW_A_FMT(CurrentIROp->Header.Op == IROps::OP_CODEBLOCK, "Invalid");
#endif

    CodeNode->append(DualListData.ListBegin(), Next);
    if (!LastCodeBlock || LastCodeBlock == CodeNode) {
      LastCodeBlock = Next;
    }
  }

  IRPair<IROp_CodeBlock> CreateNewCodeBlockAtEnd() {
    return CreateNewCodeBlockAfter(nullptr);
  }
  IRPair<IROp_CodeBlock> CreateNewCodeBlockAfter(Ref insertAfter);
  void SetCurrentCodeBlock(Ref Node);

  void MarkCurrentBlockHasInlinedCall() {
    if (CurrentCodeBlock) {
      CurrentCodeBlock->Op(DualListData.DataBegin())->CW<IROp_CodeBlock>()->HasInlinedCall = true;
    }
  }

  // Unlinks an unreachable non-entry CodeBlock that has no remaining external references
  // (NumUses == 2 for its own BeginBlock/EndBlock). Caller must invoke CompactCodeBlockIDs()
  // after unlinking one or more blocks so BlockCount and IROp_CodeBlock::ID remain dense.
  void UnlinkDeadCodeBlock(Ref CodeNode) {
    const uintptr_t ListBegin = DualListData.ListBegin();
    const uintptr_t DataBegin = DualListData.DataBegin();
    auto* BlockOp = CodeNode->Op(DataBegin)->CW<IROp_CodeBlock>();
    LOGMAN_THROW_A_FMT(BlockOp->Header.Op == IROps::OP_CODEBLOCK, "Expected OP_CODEBLOCK");
    LOGMAN_THROW_A_FMT(CodeNode->GetUses() == 2, "Dead codeblock still has external uses ({})", CodeNode->GetUses());

    auto View = ViewIR();
    LOGMAN_THROW_A_FMT(View.GetHeader()->Blocks.GetNode(ListBegin) != CodeNode, "Cannot unlink entry block");

    // Remove body ops in reverse order so argument use counts stay exact.
    if (!BlockOp->Begin.IsInvalid() && !BlockOp->Last.IsInvalid() && BlockOp->Begin != BlockOp->Last) {
      const auto BeginIt = View.at(BlockOp->Begin);
      auto It = View.at(BlockOp->Last);
      if (It != BeginIt) {
        --It;
        while (It != BeginIt) {
          auto Prev = It;
          --Prev;
          auto [OpNode, IROp] = It();
          Remove(OpNode);
          It = Prev;
        }
      }
    }

    if (LastCodeBlock == CodeNode) {
      Ref Prev = CodeNode->Header.Previous.GetNode(ListBegin);
      LastCodeBlock = (Prev != InvalidNode) ? Prev : nullptr;
    }
    if (CurrentCodeBlock == CodeNode) {
      CurrentCodeBlock = nullptr;
      CurrentBlockEndOffset = 0;
      NrConstants = 0;
      LastConstantHit = 0;
    }

    CodeNode->Unlink(ListBegin);
    std::erase(CodeBlocks, CodeNode);
  }

  void CompactCodeBlockIDs() {
    auto View = ViewIR();
    uint32_t NewID = 0;
    for (auto [BlockNode, BlockHeader] : View.GetBlocks()) {
      BlockHeader->CW<IROp_CodeBlock>()->ID = NewID++;
    }
    View.GetHeader()->BlockCount = NewID;
  }

protected:
  void RemoveArgUses(Ref Node);

  Ref CreateNodeFromOffset(uint32_t DataOffset) {
    const uint32_t NodeOffset = DualListData.ListAllocateOffset(sizeof(OrderedNode));
    const uintptr_t ListBegin = DualListData.ListBegin();
    Ref Node = reinterpret_cast<Ref>(ListBegin + NodeOffset);
    Node->Header.Value.NodeOffset = DataOffset;
    Node->NumUses = 0;
    Node->Reg = 0;
    Node->PreferredReg = 0;
    Node->CurrentReg = 0;
    Node->FoundLastUse = 0;

    if (Ref Cursor = CurrentWriteCursor) [[likely]] {
      const uint32_t CursorOffset = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Cursor) - ListBegin);
      const uint32_t NextOffset = Cursor->Header.Next.NodeOffset;
      Node->Header.Next.NodeOffset = NextOffset;
      Node->Header.Previous.NodeOffset = CursorOffset;
      Cursor->Header.Next.NodeOffset = NodeOffset;
      reinterpret_cast<Ref>(ListBegin + NextOffset)->Header.Previous.NodeOffset = NodeOffset;
    } else {
      Node->Header.Next.NodeOffset = 0;
      Node->Header.Previous.NodeOffset = 0;
    }
    CurrentWriteCursor = Node;
    return Node;
  }

  Ref CreateNode(IROp_Header* Op) {
    return CreateNodeFromOffset(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(Op) - DualListData.DataBegin()));
  }

  Ref GetNode(uint32_t SSANode) {
    uintptr_t ListBegin = DualListData.ListBegin();
    Ref Node = reinterpret_cast<Ref>(ListBegin + SSANode * sizeof(OrderedNode));
    return Node;
  }

  Ref EmplaceOrphanedNode(Ref OldNode) {
    size_t Size = sizeof(OrderedNode);
    Ref Ptr = reinterpret_cast<Ref>(DualListData.ListAllocate(Size));
    memcpy(Ptr, OldNode, Size);
    return Ptr;
  }

  // MMX State can be either MMX (for 64bit) or x87 FPU (for 80bit)
  enum { MMXState_MMX, MMXState_X87 } MMXState = MMXState_MMX;

  // Overriden by dispatcher, stubbed for IR tests
  virtual void RecordX87Use() {}
  virtual void RecordCodeMayChange() {}
  virtual void RecordCanFault() {}
  virtual void ChgStateX87_MMX() {}
  virtual void ChgStateMMX_X87() {}
  virtual void SaveNZCV(IROps Op) {}

  Ref CurrentWriteCursor = nullptr;

  // These could be combined with a little bit of work to be more efficient with memory usage. Isn't a big deal
  DualIntrusiveAllocatorThreadPool DualListData;

  Ref InvalidNode {};
  Ref CurrentCodeBlock {};
  // The end of the list that LinkCodeBlocks makes. Null as long as nothing is linked.
  Ref LastCodeBlock {};
  fextl::vector<Ref> CodeBlocks;
  uint64_t Entry {};
  uint32_t CurrentBlockEndOffset {};
  bool SupportsTSOImm9 {};

private:
  void ResetWorkingList();
};

class IREmitter : public IREmitterBase {
public:
  using IREmitterBase::IREmitterBase;

  using IREmitterBase::_Abs;
  using IREmitterBase::_Add;
  using IREmitterBase::_AddShift;
  using IREmitterBase::_And;
  using IREmitterBase::_Andn;
  using IREmitterBase::_AndShift;
  using IREmitterBase::_Ashr;
  using IREmitterBase::_Bfe;
  using IREmitterBase::_Bfi;
  using IREmitterBase::_Bfxil;
  using IREmitterBase::_CountLeadingZeroes;
  using IREmitterBase::_Extr;
  using IREmitterBase::_FindLSB;
  using IREmitterBase::_FindMSB;
  using IREmitterBase::_FindTrailingZeroes;
  using IREmitterBase::_Lshl;
  using IREmitterBase::_Lshr;
  using IREmitterBase::_Mul;
  using IREmitterBase::_Neg;
  using IREmitterBase::_Not;
  using IREmitterBase::_NZCVSelect;
  using IREmitterBase::_Or;
  using IREmitterBase::_Orlshl;
  using IREmitterBase::_Orlshr;
  using IREmitterBase::_Popcount;
  using IREmitterBase::_Rbit;
  using IREmitterBase::_Rev;
  using IREmitterBase::_Ror;
  using IREmitterBase::_Sbfe;
  using IREmitterBase::_Select;
  using IREmitterBase::_SMax;
  using IREmitterBase::_SMin;
  using IREmitterBase::_Sub;
  using IREmitterBase::_SubShift;
  using IREmitterBase::_UMax;
  using IREmitterBase::_UMin;
  using IREmitterBase::_UMul;
  using IREmitterBase::_VDupElement;
  using IREmitterBase::_VExtractToGPR;
  using IREmitterBase::_Xor;
  using IREmitterBase::_XornShift;
  using IREmitterBase::_XorShift;

  IRPair<IROp_Select> Select01(FEXCore::IR::OpSize CompareSize, CondClass Cond, OrderedNode* Cmp1, OrderedNode* Cmp2) {
    return _Select(OpSize::i64Bit, CompareSize, Cond, Cmp1, Cmp2, _InlineConstant(1), _InlineConstant(0));
  }

  IRPair<IROp_Select> To01(FEXCore::IR::OpSize CompareSize, OrderedNode* Cmp1) {
    return Select01(CompareSize, CondClass::NEQ, Cmp1, _InlineConstant(0));
  }

  IRPair<IROp_NZCVSelect> _NZCVSelect01(CondClass Cond) {
    return _NZCVSelect(OpSize::i64Bit, Cond, _InlineConstant(1), _InlineConstant(0));
  }

  Ref Addsub(IR::OpSize Size, IROps Op, IROps NegatedOp, Ref Src1, uint64_t Src2) {
    if ((Op == OP_ADD || Op == OP_SUB) && (Size == OpSize::i32Bit || Size == OpSize::i64Bit) && IsAppendingInCurrentBlock()) {
      const uint64_t Mask = ScalarSizeMask(Size);
      uint64_t C1 {};
      if (TryGetConstNoPad(Src1, C1)) {
        const uint64_t Res = (Op == OP_ADD) ? ((C1 + Src2) & Mask) : ((C1 - Src2) & Mask);
        return EmitFoldedConstant(Res);
      }
      if ((Src2 & Mask) == 0 && CanReturnExisting(Size, Src1)) {
        return Src1;
      }
    }

    // Sign-extend the constant
    if (Size == OpSize::i32Bit) {
      Src2 = (int64_t)(int32_t)Src2;
    }

    // Negative constants need to be negated to inline.
    if (Src2 & (1ull << 63) && ARMEmitter::IsImmAddSub(-Src2)) {
      Op = NegatedOp;
      Src2 = -Src2;
    }

    Ref ConstRef = (Size >= OpSize::i32Bit && ARMEmitter::IsImmAddSub(Src2)) ? Ref(_InlineConstant(Src2)) : Constant(Src2);
    auto Dest = IREmitterBase::_Add(Size, Src1, ConstRef);
    Dest.first->Header.Op = Op;
    return Dest;
  }

  Ref Add(IR::OpSize Size, Ref Src1, uint64_t Src2) {
    return Addsub(Size, OP_ADD, OP_SUB, Src1, Src2);
  }

  Ref Sub(IR::OpSize Size, Ref Src1, uint64_t Src2) {
    return Addsub(Size, OP_SUB, OP_ADD, Src1, Src2);
  }

  Ref AddWithFlags(IR::OpSize Size, Ref Src1, uint64_t Src2) {
    return Addsub(Size, OP_ADDWITHFLAGS, OP_SUBWITHFLAGS, Src1, Src2);
  }

  Ref SubWithFlags(IR::OpSize Size, Ref Src1, uint64_t Src2) {
    return Addsub(Size, OP_SUBWITHFLAGS, OP_ADDWITHFLAGS, Src1, Src2);
  }

  Ref Add(IR::OpSize Size, Ref Src1, Ref Src2) {
    uint64_t Val {};
    if (IsValueConstantNoPad(Src2, Val)) {
      return Add(Size, Src1, Val);
    }
    if (IsValueConstantNoPad(Src1, Val)) {
      return Add(Size, Src2, Val);
    }
    return _Add(Size, Src1, Src2);
  }

  Ref Sub(IR::OpSize Size, Ref Src1, Ref Src2) {
    uint64_t Val {};
    if (IsValueConstantNoPad(Src2, Val)) {
      return Sub(Size, Src1, Val);
    }
    return _Sub(Size, Src1, Src2);
  }

  Ref AddWithFlags(IR::OpSize Size, Ref Src1, Ref Src2) {
    uint64_t Val {};
    if (IsValueConstantNoPad(Src2, Val)) {
      return AddWithFlags(Size, Src1, Val);
    }
    if (IsValueConstantNoPad(Src1, Val)) {
      return AddWithFlags(Size, Src2, Val);
    }
    return _AddWithFlags(Size, Src1, Src2);
  }

  Ref SubWithFlags(IR::OpSize Size, Ref Src1, Ref Src2) {
    uint64_t Val {};
    if (IsValueConstantNoPad(Src2, Val)) {
      return SubWithFlags(Size, Src1, Val);
    }
    return _SubWithFlags(Size, Src1, Src2);
  }

  IRPair<IROp_Add> _Add(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Sub> _Sub(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_And> _And(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Or> _Or(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Orlshl> _Orlshl(OpSize Size, Ref Src1, Ref Src2, uint8_t BitShift);
  IRPair<IROp_Orlshr> _Orlshr(OpSize Size, Ref Src1, Ref Src2, uint8_t BitShift);
  IRPair<IROp_AddShift> _AddShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift = ShiftType::LSL, uint8_t ShiftAmount = 0);
  IRPair<IROp_SubShift> _SubShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift = ShiftType::LSL, uint8_t ShiftAmount = 0);
  IRPair<IROp_AndShift> _AndShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift = ShiftType::LSL, uint8_t ShiftAmount = 0);
  IRPair<IROp_XorShift> _XorShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift = ShiftType::LSL, uint8_t ShiftAmount = 0);
  IRPair<IROp_XornShift> _XornShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift = ShiftType::LSL, uint8_t ShiftAmount = 0);
  IRPair<IROp_VDupElement> _VDupElement(OpSize RegisterSize, OpSize ElementSize, Ref Vector, uint8_t Index);
  IRPair<IROp_VExtractToGPR> _VExtractToGPR(OpSize RegisterSize, OpSize ElementSize, Ref Vector, uint8_t Index);
  IRPair<IROp_Xor> _Xor(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Andn> _Andn(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Lshl> _Lshl(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Lshr> _Lshr(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Ashr> _Ashr(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Ror> _Ror(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Mul> _Mul(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_UMul> _UMul(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Neg> _Neg(FEXCore::IR::OpSize Size, OrderedNode* Src, CondClass Cond = CondClass::AL);
  IRPair<IROp_Not> _Not(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_Abs> _Abs(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_Popcount> _Popcount(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_FindLSB> _FindLSB(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_FindMSB> _FindMSB(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_FindTrailingZeroes> _FindTrailingZeroes(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_CountLeadingZeroes> _CountLeadingZeroes(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_Rev> _Rev(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_Rbit> _Rbit(FEXCore::IR::OpSize Size, OrderedNode* Src);
  IRPair<IROp_Bfe> _Bfe(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Src);
  IRPair<IROp_Sbfe> _Sbfe(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Src);
  IRPair<IROp_Bfi> _Bfi(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Dest, OrderedNode* Src);
  IRPair<IROp_Bfxil> _Bfxil(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Dest, OrderedNode* Src);
  IRPair<IROp_Extr> _Extr(FEXCore::IR::OpSize Size, OrderedNode* Upper, OrderedNode* Lower, uint8_t LSB);
  IRPair<IROp_SMin> _SMin(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_SMax> _SMax(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_UMin> _UMin(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_UMax> _UMax(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2);
  IRPair<IROp_Select> _Select(FEXCore::IR::OpSize ResultSize, FEXCore::IR::OpSize CompareSize, CondClass Cond, OrderedNode* Cmp1,
                              OrderedNode* Cmp2, OrderedNode* TrueVal, OrderedNode* FalseVal);
  IRPair<IROp_NZCVSelect> _NZCVSelect(FEXCore::IR::OpSize ResultSize, CondClass Cond, OrderedNode* TrueVal, OrderedNode* FalseVal);

private:
  static constexpr uint64_t ScalarSizeMask(OpSize Size) {
    return Size == OpSize::i32Bit ? 0xFFFF'FFFFULL : ~0ULL;
  }

  static constexpr uint8_t ScalarSizeBits(OpSize Size) {
    return Size == OpSize::i32Bit ? 32U : 64U;
  }

  static constexpr bool IsScalar32Or64(OpSize Size) {
    return Size == OpSize::i32Bit || Size == OpSize::i64Bit;
  }

  template<typename T>
  IRPair<T> WrapFolded(Ref Node) const {
    return IRPair<T> {reinterpret_cast<T*>(Node->Op(DualListData.DataBegin())), Node};
  }

  Ref EmitFoldedConstant(uint64_t Val) {
    return Constant(static_cast<int64_t>(Val));
  }

  bool IsValueConstantNoPad(const OrderedNode* Node, uint64_t& OutVal) const {
    if (!Node || Node == InvalidNode) {
      return false;
    }
    const auto* Op = Node->Op(DualListData.DataBegin());
    if (Op->Op == OP_CONSTANT) {
      const auto* ConstOp = Op->C<IROp_Constant>();
      if (ConstOp->Pad == ConstPad::NoPad) {
        OutVal = static_cast<uint64_t>(ConstOp->Constant);
        return true;
      }
    }
    return false;
  }

  bool TryGetConstNoPad(const OrderedNode* Node, uint64_t& OutVal) const {
    if (!Node || Node == InvalidNode) {
      return false;
    }
    const auto* Op = Node->Op(DualListData.DataBegin());
    if (Op->Op == OP_CONSTANT) {
      const auto* ConstOp = Op->C<IROp_Constant>();
      if (ConstOp->Pad == ConstPad::NoPad) {
        OutVal = static_cast<uint64_t>(ConstOp->Constant);
        return true;
      }
      return false;
    }
    if (Op->Op == OP_INLINECONSTANT) {
      OutVal = static_cast<uint64_t>(Op->C<IROp_InlineConstant>()->Constant);
      return true;
    }
    return false;
  }

  bool IsGuaranteedZeroExtended32(const IROp_Header* Op) const;
  bool CanReturnExisting(OpSize Size, Ref Node) const;
  uint8_t GetKnownBitWidth(Ref Node) const;
};

} // namespace FEXCore::IR
