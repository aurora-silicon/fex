// SPDX-License-Identifier: MIT
/*
$info$
meta: ir|emitter ~ C++ Functions to generate IR. See IR.json for spec.
tags: ir|emitter
$end_info$
*/

#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>

namespace FEXCore::IR {

static bool IsFragmentExit(FEXCore::IR::IROps Op) {
  switch (Op) {
  case OP_SYSCALL:
  case OP_CPUID:
  case OP_EXITFUNCTION:
  case OP_BREAK: return true;
  default: return false;
  }
}

bool IsBlockExit(FEXCore::IR::IROps Op) {
  switch (Op) {
  case OP_JUMP:
  case OP_CONDJUMP:
  case OP_SWITCHJUMP: return true;
  default: return IsFragmentExit(Op);
  }
}

RegClass IREmitterBase::WalkFindRegClass(Ref Node) const {
  auto Class = GetOpRegClass(Node);
  switch (Class) {
  case RegClass::GPR:
  case RegClass::FPR:
  case RegClass::GPRFixed:
  case RegClass::FPRFixed:
  case RegClass::Invalid: return Class;
  default: break;
  }

  // Complex case, needs to be handled on an op by op basis
  const uintptr_t DataBegin = DualListData.DataBegin();
  const auto* IROp = Node->Op(DataBegin);

  switch (IROp->Op) {
  case IROps::OP_LOADREGISTER: {
    auto Op = IROp->C<IROp_LoadRegister>();
    return Op->Class;
  }
  case IROps::OP_LOADCONTEXT: {
    auto Op = IROp->C<IROp_LoadContext>();
    return Op->Class;
  }
  case IROps::OP_LOADCONTEXTINDEXED: {
    auto Op = IROp->C<IROp_LoadContextIndexed>();
    return Op->Class;
  }
  case IROps::OP_FILLREGISTER: {
    auto Op = IROp->C<IROp_FillRegister>();
    return Op->Class;
  }
  case IROps::OP_LOADMEM: {
    auto Op = IROp->C<IROp_LoadMem>();
    return Op->Class;
  }
  case IROps::OP_LOADMEMTSO: {
    auto Op = IROp->C<IROp_LoadMemTSO>();
    return Op->Class;
  }
  default: LOGMAN_MSG_A_FMT("Unhandled op type: {} {} in argument class validation", ToUnderlying(IROp->Op), GetOpName(Node)); break;
  }
  return RegClass::Invalid;
}

void IREmitterBase::ResetWorkingList() {
  DualListData.Reset();
  CodeBlocks.clear();
  CurrentWriteCursor = nullptr;
  // This is necessary since we do "null" pointer checks
  InvalidNode = reinterpret_cast<Ref>(DualListData.ListAllocate(sizeof(OrderedNode)));
  memset(InvalidNode, 0, sizeof(OrderedNode));
  CurrentCodeBlock = nullptr;
  LastCodeBlock = nullptr;
  CurrentBlockEndOffset = 0;
  NrConstants = 0;
  LastConstantHit = 0;
}

void IREmitterBase::ReplaceAllUsesWithRange(Ref Node, Ref NewNode, AllNodesIterator Begin, AllNodesIterator End) {
  // Some operations (e.g. reduced-precision x87 compares) only set flags.
  // Their unused GPR result would otherwise force a scan to the end of the unit.
  if (Node->GetUses() == 0) {
    return;
  }

  const uintptr_t ListBegin = DualListData.ListBegin();
  const uint32_t NodeOffset = Node->Wrapped(ListBegin).NodeOffset;
  const uint32_t NewNodeOffset = NewNode->Wrapped(ListBegin).NodeOffset;

  while (Begin != End) {
    auto [RealNode, IROp] = Begin();

    const uint8_t NumArgs = IR::GetArgs(IROp->Op);
    for (uint8_t i = 0; i < NumArgs; ++i) {
      if (IROp->Args[i].NodeOffset == NodeOffset) {
        Node->RemoveUse();
        NewNode->AddUse();
        IROp->Args[i].NodeOffset = NewNodeOffset;

        // We can stop searching once all uses of the node are gone.
        if (Node->NumUses == 0) {
          return;
        }
      }
    }

    ++Begin;
  }
}

void IREmitterBase::ReplaceNodeArgument(Ref Node, uint8_t Arg, Ref NewArg) {
  uintptr_t ListBegin = DualListData.ListBegin();
  uintptr_t DataBegin = DualListData.DataBegin();

  FEXCore::IR::IROp_Header* IROp = Node->Op(DataBegin);
  OrderedNodeWrapper OldArgWrapper = IROp->Args[Arg];
  Ref OldArg = OldArgWrapper.GetNode(ListBegin);
  OldArg->RemoveUse();
  NewArg->AddUse();
  IROp->Args[Arg].NodeOffset = NewArg->Wrapped(ListBegin).NodeOffset;
}

void IREmitterBase::RemoveArgUses(Ref Node) {
  uintptr_t ListBegin = DualListData.ListBegin();
  uintptr_t DataBegin = DualListData.DataBegin();

  FEXCore::IR::IROp_Header* IROp = Node->Op(DataBegin);

  const uint8_t NumArgs = IR::GetArgs(IROp->Op);
  for (uint8_t i = 0; i < NumArgs; ++i) {
    auto ArgNode = IROp->Args[i].GetNode(ListBegin);
    ArgNode->RemoveUse();
  }
}

void IREmitterBase::Remove(Ref Node) {
  RemoveArgUses(Node);

  if (CurrentWriteCursor == Node) {
    CurrentWriteCursor = Node->Header.Previous.GetNode(DualListData.ListBegin());
  }
  Node->Unlink(DualListData.ListBegin());
}

IREmitterBase::IRPair<IROp_CodeBlock> IREmitterBase::CreateNewCodeBlockAfter(Ref insertAfter) {
  auto OldCursor = GetWriteCursor();

  auto CodeNode = CreateCodeNode();

  if (insertAfter) {
    LinkCodeBlocks(insertAfter, CodeNode);
  } else {
    LOGMAN_THROW_A_FMT(CurrentCodeBlock != nullptr, "CurrentCodeBlock must not be null here");

    // Without any links, the current block is the only one. Units can have thousands of blocks, so don't look for the end of the list.
    auto LastBlock = LastCodeBlock ? LastCodeBlock : CurrentCodeBlock;
    LOGMAN_THROW_A_FMT(LastBlock->Header.Next.GetNode(DualListData.ListBegin()) == InvalidNode, "LastCodeBlock isn't the last one");
    LinkCodeBlocks(LastBlock, CodeNode);
  }

  SetWriteCursor(OldCursor);

  return CodeNode;
}

void IREmitterBase::SetCurrentCodeBlock(Ref Node) {
  CurrentCodeBlock = Node;
  auto* BlockOp = Node->Op(DualListData.DataBegin())->CW<IROp_CodeBlock>();
  LOGMAN_THROW_A_FMT(BlockOp->Header.Op == OP_CODEBLOCK, "Node wasn't codeblock. It was '{}'", IR::GetName(BlockOp->Header.Op));
  CurrentBlockEndOffset = BlockOp->Last.NodeOffset;
  SetWriteCursor(BlockOp->Begin.GetNode(DualListData.ListBegin()));

  // Constants are pooled only within a single block.
  NrConstants = 0;
  LastConstantHit = 0;
}

namespace {

  constexpr uint64_t BitWidthMask(uint8_t Width) {
    return Width >= 64U ? ~0ULL : ((1ULL << Width) - 1ULL);
  }

  constexpr uint64_t ReverseBits64(uint64_t V) {
    V = ((V >> 1) & 0x5555'5555'5555'5555ULL) | ((V & 0x5555'5555'5555'5555ULL) << 1);
    V = ((V >> 2) & 0x3333'3333'3333'3333ULL) | ((V & 0x3333'3333'3333'3333ULL) << 2);
    V = ((V >> 4) & 0x0F0F'0F0F'0F0F'0F0FULL) | ((V & 0x0F0F'0F0F'0F0F'0F0FULL) << 4);
    V = ((V >> 8) & 0x00FF'00FF'00FF'00FFULL) | ((V & 0x00FF'00FF'00FF'00FFULL) << 8);
    V = ((V >> 16) & 0x0000'FFFF'0000'FFFFULL) | ((V & 0x0000'FFFF'0000'FFFFULL) << 16);
    return (V >> 32) | (V << 32);
  }

  constexpr uint32_t ReverseBits32(uint32_t V) {
    V = ((V >> 1) & 0x5555'5555U) | ((V & 0x5555'5555U) << 1);
    V = ((V >> 2) & 0x3333'3333U) | ((V & 0x3333'3333U) << 2);
    V = ((V >> 4) & 0x0F0F'0F0FU) | ((V & 0x0F0F'0F0FU) << 4);
    V = ((V >> 8) & 0x00FF'00FFU) | ((V & 0x00FF'00FFU) << 8);
    return (V >> 16) | (V << 16);
  }

  // High-byte operands arrive as a 32-bit LSR even for a 64-bit partial register write.
  // Only bypass it when the entire field survives the shift and fits the consuming operation.
  unsigned FoldableFieldShift(IREmitter& Emit, const IROp_Header* Op, unsigned ResultBits, unsigned FieldEnd) {
    if (Op->Op != OP_LSHR || Emit.IsValueInlineConstant(Op->Args[0])) {
      return 0;
    }
    const auto* Count = Emit.GetOpHeader(Op->Args[1]);
    if (Count->Op != OP_INLINECONSTANT) {
      return 0;
    }
    const unsigned Bits = OpSizeAsBits(Op->Size);
    const unsigned Shift = Count->C<IROp_InlineConstant>()->Constant & (Bits - 1);
    return Shift + FieldEnd <= std::min(Bits, ResultBits) ? Shift : 0;
  }

  constexpr bool TryEvalIntCond(OpSize CompareSize, CondClass Cond, uint64_t C1, uint64_t C2, bool& OutTaken) {
    const bool Is32 = CompareSize == OpSize::i32Bit;
    const uint64_t U1 = Is32 ? static_cast<uint32_t>(C1) : C1;
    const uint64_t U2 = Is32 ? static_cast<uint32_t>(C2) : C2;
    const int64_t S1 = Is32 ? static_cast<int32_t>(C1) : static_cast<int64_t>(C1);
    const int64_t S2 = Is32 ? static_cast<int32_t>(C2) : static_cast<int64_t>(C2);
    switch (Cond) {
    case CondClass::EQ: OutTaken = U1 == U2; return true;
    case CondClass::NEQ: OutTaken = U1 != U2; return true;
    case CondClass::UGE: OutTaken = U1 >= U2; return true;
    case CondClass::ULT: OutTaken = U1 < U2; return true;
    case CondClass::UGT: OutTaken = U1 > U2; return true;
    case CondClass::ULE: OutTaken = U1 <= U2; return true;
    case CondClass::SGE: OutTaken = S1 >= S2; return true;
    case CondClass::SLT: OutTaken = S1 < S2; return true;
    case CondClass::SGT: OutTaken = S1 > S2; return true;
    case CondClass::SLE: OutTaken = S1 <= S2; return true;
    default: return false;
    }
  }

  constexpr bool TrySwapIntCond(CondClass Cond, CondClass& OutSwapped) {
    switch (Cond) {
    case CondClass::EQ: OutSwapped = CondClass::EQ; return true;
    case CondClass::NEQ: OutSwapped = CondClass::NEQ; return true;
    case CondClass::UGE: OutSwapped = CondClass::ULE; return true;
    case CondClass::ULT: OutSwapped = CondClass::UGT; return true;
    case CondClass::UGT: OutSwapped = CondClass::ULT; return true;
    case CondClass::ULE: OutSwapped = CondClass::UGE; return true;
    case CondClass::SGE: OutSwapped = CondClass::SLE; return true;
    case CondClass::SLT: OutSwapped = CondClass::SGT; return true;
    case CondClass::SGT: OutSwapped = CondClass::SLT; return true;
    case CondClass::SLE: OutSwapped = CondClass::SGE; return true;
    default: return false;
    }
  }

  constexpr bool IsSpecialSelectConst(uint64_t Val, uint64_t Mask) {
    const uint64_t V = Val & Mask;
    return V == 0 || V == 1 || V == Mask;
  }

} // namespace

bool IREmitter::IsGuaranteedZeroExtended32(const IROp_Header* Op) const {
  switch (Op->Op) {
  case OP_CONSTANT: {
    const auto* ConstOp = Op->C<IROp_Constant>();
    return ConstOp->Pad == ConstPad::NoPad && (ConstOp->Constant >> 32) == 0;
  }
  case OP_BFE: return Op->C<IROp_Bfe>()->Width <= 32;
  case OP_LOADMEM:
    return (Op->C<IROp_LoadMem>()->Class == RegClass::GPR || Op->C<IROp_LoadMem>()->Class == RegClass::GPRFixed) &&
           Op->Size >= OpSize::i8Bit && Op->Size <= OpSize::i32Bit;
  case OP_LOADMEMTSO:
    return (Op->C<IROp_LoadMemTSO>()->Class == RegClass::GPR || Op->C<IROp_LoadMemTSO>()->Class == RegClass::GPRFixed) &&
           Op->Size >= OpSize::i8Bit && Op->Size <= OpSize::i32Bit;
  case OP_LOADCONTEXT:
    return (Op->C<IROp_LoadContext>()->Class == RegClass::GPR || Op->C<IROp_LoadContext>()->Class == RegClass::GPRFixed) &&
           Op->Size >= OpSize::i8Bit && Op->Size <= OpSize::i32Bit;
  case OP_LOADCONTEXTINDEXED:
    return (Op->C<IROp_LoadContextIndexed>()->Class == RegClass::GPR || Op->C<IROp_LoadContextIndexed>()->Class == RegClass::GPRFixed) &&
           Op->Size >= OpSize::i8Bit && Op->Size <= OpSize::i32Bit;
  case OP_VEXTRACTTOGPR:
  case OP_CAS:
  case OP_ATOMICSWAP:
  case OP_ATOMICFETCHADD:
  case OP_ATOMICFETCHSUB:
  case OP_ATOMICFETCHAND:
  case OP_ATOMICFETCHCLR:
  case OP_ATOMICFETCHOR:
  case OP_ATOMICFETCHXOR: return Op->Size >= OpSize::i8Bit && Op->Size <= OpSize::i32Bit;
  case OP_PARITY:
  case OP_POPCOUNT:
  case OP_FINDLSB:
  case OP_FINDMSB:
  case OP_FINDTRAILINGZEROES:
  case OP_COUNTLEADINGZEROES: return true;
  case OP_ADD:
  case OP_SUB:
  case OP_ADDSHIFT:
  case OP_SUBSHIFT:
  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS:
  case OP_AND:
  case OP_OR:
  case OP_XOR:
  case OP_ANDN:
  case OP_ANDSHIFT:
  case OP_XORSHIFT:
  case OP_ORLSHL:
  case OP_ORLSHR:
  case OP_ANDWITHFLAGS:
  case OP_LSHL:
  case OP_LSHR:
  case OP_ASHR:
  case OP_ROR:
  case OP_MUL:
  case OP_UMUL:
  case OP_DIV:
  case OP_UDIV:
  case OP_NEG:
  case OP_NOT:
  case OP_ABS:
  case OP_REV:
  case OP_RBIT:
  case OP_SBFE:
  case OP_BFI:
  case OP_BFXIL:
  case OP_EXTR:
  case OP_SMIN:
  case OP_SMAX:
  case OP_UMIN:
  case OP_UMAX:
  case OP_SELECT:
  case OP_NZCVSELECT:
  case OP_NZCVSELECTINCREMENT:
  case OP_ADC:
  case OP_ADCZERO:
  case OP_ADCWITHFLAGS:
  case OP_ADCZEROWITHFLAGS:
  case OP_SBB:
  case OP_SBBWITHFLAGS: return Op->Size == OpSize::i32Bit;
  default: return false;
  }
}

bool IREmitter::CanReturnExisting(OpSize Size, Ref Node) const {
  if (!Node || Node == InvalidNode) {
    return false;
  }
  const auto* Op = Node->Op(DualListData.DataBegin());
  switch (Op->Op) {
  case OP_INLINECONSTANT:
  case OP_INLINEENTRYPOINTOFFSET:
  case OP_PATCHABLEGUESTDATA: return false;
  case OP_CONSTANT: {
    const auto* ConstOp = Op->C<IROp_Constant>();
    if (ConstOp->Pad != ConstPad::NoPad) {
      return false;
    }
    return Size == OpSize::i64Bit || (Size == OpSize::i32Bit && (ConstOp->Constant >> 32) == 0);
  }
  default: break;
  }
  if (Op->Size != Size) {
    if ((Size == OpSize::i32Bit || Size == OpSize::i64Bit) && Op->Size < Size &&
        (Op->Size < OpSize::i32Bit || Op->Op == OP_VEXTRACTTOGPR || Op->Op == OP_PARITY) && IsGuaranteedZeroExtended32(Op)) {
      return true;
    }
    return false;
  }
  if (Size == OpSize::i32Bit) {
    return IsGuaranteedZeroExtended32(Op);
  }
  return Size == OpSize::i64Bit;
}

uint8_t IREmitter::GetKnownBitWidth(Ref Node) const {
  if (!Node || Node == InvalidNode) {
    return 64;
  }
  const uintptr_t DataBegin = DualListData.DataBegin();
  const uintptr_t ListBegin = DualListData.ListBegin();
  const auto* Op = Node->Op(DataBegin);

  switch (Op->Op) {
  case OP_CONSTANT: {
    const auto* ConstOp = Op->C<IROp_Constant>();
    if (ConstOp->Pad != ConstPad::NoPad) {
      return 64;
    }
    return static_cast<uint8_t>(std::bit_width(static_cast<uint64_t>(ConstOp->Constant)));
  }
  case OP_INLINECONSTANT: return static_cast<uint8_t>(std::bit_width(static_cast<uint64_t>(Op->C<IROp_InlineConstant>()->Constant)));
  case OP_BFE: return Op->C<IROp_Bfe>()->Width;
  case OP_LOADMEM:
  case OP_LOADMEMTSO:
  case OP_LOADCONTEXT:
  case OP_LOADCONTEXTINDEXED:
  case OP_VEXTRACTTOGPR:
  case OP_CAS:
  case OP_ATOMICSWAP:
  case OP_ATOMICFETCHADD:
  case OP_ATOMICFETCHSUB:
  case OP_ATOMICFETCHAND:
  case OP_ATOMICFETCHCLR:
  case OP_ATOMICFETCHOR:
  case OP_ATOMICFETCHXOR:
    switch (Op->Size) {
    case OpSize::i8Bit: return 8;
    case OpSize::i16Bit: return 16;
    case OpSize::i32Bit: return 32;
    default: return 64;
    }
  case OP_PARITY: return Op->C<IROp_Parity>()->Mask ? 1 : 32;
  case OP_POPCOUNT:
    switch (Op->Size) {
    case OpSize::i8Bit: return 4;
    case OpSize::i16Bit: return 5;
    case OpSize::i32Bit: return 6;
    default: return 7;
    }
  case OP_FINDTRAILINGZEROES:
  case OP_COUNTLEADINGZEROES:
    switch (Op->Size) {
    case OpSize::i16Bit: return 5;
    case OpSize::i32Bit: return 6;
    default: return 7;
    }
  case OP_FINDLSB:
  case OP_FINDMSB:
    switch (Op->Size) {
    case OpSize::i16Bit: return 4;
    case OpSize::i32Bit: return 5;
    default: return 6;
    }
  case OP_AND:
    if (IsScalar32Or64(Op->Size)) {
      uint8_t Width = ScalarSizeBits(Op->Size);
      const uint64_t Mask = ScalarSizeMask(Op->Size);
      uint64_t C {};
      if (TryGetConstNoPad(Op->Args[1].GetNode(ListBegin), C)) {
        Width = std::min<uint8_t>(Width, static_cast<uint8_t>(std::bit_width(C & Mask)));
      }
      if (TryGetConstNoPad(Op->Args[0].GetNode(ListBegin), C)) {
        Width = std::min<uint8_t>(Width, static_cast<uint8_t>(std::bit_width(C & Mask)));
      }
      return Width;
    }
    return 64;
  case OP_LSHR:
    if (IsScalar32Or64(Op->Size)) {
      const uint8_t Bits = ScalarSizeBits(Op->Size);
      uint64_t Shift {};
      if (TryGetConstNoPad(Op->Args[1].GetNode(ListBegin), Shift)) {
        return static_cast<uint8_t>(Bits - (Shift & (Bits - 1U)));
      }
      return Bits;
    }
    return 64;
  case OP_SELECT:
    if (IsScalar32Or64(Op->Size)) {
      const auto* Sel = Op->C<IROp_Select>();
      const uint64_t Mask = ScalarSizeMask(Op->Size);
      uint64_t CT {}, CF {};
      if (TryGetConstNoPad(Sel->TrueVal.GetNode(ListBegin), CT) && TryGetConstNoPad(Sel->FalseVal.GetNode(ListBegin), CF)) {
        return static_cast<uint8_t>(std::bit_width((CT | CF) & Mask));
      }
      return ScalarSizeBits(Op->Size);
    }
    return 64;
  case OP_NZCVSELECT:
    if (IsScalar32Or64(Op->Size)) {
      const auto* Sel = Op->C<IROp_NZCVSelect>();
      const uint64_t Mask = ScalarSizeMask(Op->Size);
      uint64_t CT {}, CF {};
      if (TryGetConstNoPad(Sel->TrueVal.GetNode(ListBegin), CT) && TryGetConstNoPad(Sel->FalseVal.GetNode(ListBegin), CF)) {
        return static_cast<uint8_t>(std::bit_width((CT | CF) & Mask));
      }
      return ScalarSizeBits(Op->Size);
    }
    return 64;
  default: return IsGuaranteedZeroExtended32(Op) ? 32 : 64;
  }
}

IREmitter::IRPair<IROp_Add> IREmitter::_Add(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Add>(EmitFoldedConstant((C1 + C2) & Mask));
    }

    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      if ((C2 & Mask) == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_Add>(Src1);
      }
      const uint64_t SignExt = (Size == OpSize::i32Bit) ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(C2))) : C2;
      if (!ARMEmitter::IsImmAddSub(SignExt) && (SignExt & (1ULL << 63)) != 0 && ARMEmitter::IsImmAddSub(0ULL - SignExt)) {
        return WrapFolded<IROp_Add>(IREmitterBase::_Sub(Size, Src1, _InlineConstant(0ULL - SignExt)).Node);
      }
    }
  }
  return IREmitterBase::_Add(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Sub> IREmitter::_Sub(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Sub>(EmitFoldedConstant((C1 - C2) & Mask));
    }
    if (Src1 == Src2) {
      return WrapFolded<IROp_Sub>(EmitFoldedConstant(0));
    }
    if (HasC2 && (C2 & Mask) == 0 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Sub>(Src1);
    }
    if (HasC1 && (C1 & Mask) == 0) {
      return WrapFolded<IROp_Sub>(_Neg(Size, Src2).Node);
    }
    if (HasC2) {
      const uint64_t SignExt = (Size == OpSize::i32Bit) ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(C2))) : C2;
      if (!ARMEmitter::IsImmAddSub(SignExt) && (SignExt & (1ULL << 63)) != 0 && ARMEmitter::IsImmAddSub(0ULL - SignExt)) {
        return WrapFolded<IROp_Sub>(IREmitterBase::_Add(Size, Src1, _InlineConstant(0ULL - SignExt)).Node);
      }
    }
  }
  return IREmitterBase::_Sub(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_And> IREmitter::_And(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_And>(EmitFoldedConstant((C1 & C2) & Mask));
    }
    if (Src1 == Src2 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_And>(Src1);
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t C2m = C2 & Mask;
      if (C2m == 0) {
        return WrapFolded<IROp_And>(EmitFoldedConstant(0));
      }
      if (C2m == Mask && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_And>(Src1);
      }
      const uint8_t KnownW = GetKnownBitWidth(Src1);
      if (KnownW <= Bits) {
        const uint64_t KnownMask = KnownW == 0 ? 0ULL : BitWidthMask(KnownW);
        if ((C2m & KnownMask) == 0) {
          return WrapFolded<IROp_And>(EmitFoldedConstant(0));
        }
        if ((C2m & KnownMask) == KnownMask && CanReturnExisting(Size, Src1)) {
          return WrapFolded<IROp_And>(Src1);
        }
      }
    }
  }
  return IREmitterBase::_And(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Or> IREmitter::_Or(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Or>(EmitFoldedConstant((C1 | C2) & Mask));
    }
    if (Src1 == Src2 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Or>(Src1);
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t C2m = C2 & Mask;
      if (C2m == Mask) {
        return WrapFolded<IROp_Or>(EmitFoldedConstant(Mask));
      }
      if (C2m == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_Or>(Src1);
      }
    }
  }
  return IREmitterBase::_Or(Size, Src1, Src2);
}

namespace {
  uint64_t ApplyScalarShift(OpSize Size, uint64_t Val, ShiftType Shift, uint8_t Amount) {
    const uint64_t Mask = Size == OpSize::i32Bit ? 0xFFFF'FFFFULL : ~0ULL;
    const uint8_t Bits = Size == OpSize::i32Bit ? 32U : 64U;
    const uint8_t Amt = Amount & (Bits - 1U);
    switch (Shift) {
    case ShiftType::LSL: return ((Val & Mask) << Amt) & Mask;
    case ShiftType::LSR: return (Val & Mask) >> Amt;
    case ShiftType::ASR:
      return Size == OpSize::i32Bit ? static_cast<uint32_t>(static_cast<int32_t>(Val) >> Amt) :
                                      static_cast<uint64_t>(static_cast<int64_t>(Val) >> Amt);
    case ShiftType::ROR:
      return Size == OpSize::i32Bit ? static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(Val), Amt)) : std::rotr(Val, Amt);
    default: return Val & Mask;
    }
  }
} // namespace

IREmitter::IRPair<IROp_Orlshl> IREmitter::_Orlshl(OpSize Size, Ref Src1, Ref Src2, uint8_t BitShift) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Shift = BitShift & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Orlshl>(EmitFoldedConstant(((C1 & Mask) | (((C2 & Mask) << Shift) & Mask)) & Mask));
    }
    if (HasC1 && (C1 & Mask) == Mask) {
      return WrapFolded<IROp_Orlshl>(EmitFoldedConstant(Mask));
    }
    if (HasC2 && (((C2 & Mask) << Shift) & Mask) == 0 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Orlshl>(Src1);
    }
    if (Shift == 0) {
      return WrapFolded<IROp_Orlshl>(_Or(Size, Src1, Src2).Node);
    }
  }

  // Packing adjacent sign bits (e.g. ZF and SF for PCMPxSTRx without FlagM)
  // normally costs two shifts and two shifted ORs. Extract the top two bits
  // of the high source and replace the low one with the other sign bit.
  const auto* First = Src1->Op(DualListData.DataBegin());
  if (First->Op != OP_ORLSHL || First->Size != Size || !IsScalar32Or64(Size) || BitShift == 0 || BitShift >= ScalarSizeBits(Size) ||
      First->C<IROp_Orlshl>()->BitShift != BitShift - 1 || Src1->GetUses() != 0 || !IsAppendingInCurrentBlock()) {
    return IREmitterBase::_Orlshl(Size, Src1, Src2, BitShift);
  }

  const uint8_t Sign = ScalarSizeBits(Size) - 1;
  const auto SignSource = [&](Ref Node, unsigned ExpectedUses) -> Ref {
    const auto* Shift = Node->Op(DualListData.DataBegin());
    uint64_t Count {};
    if (Shift->Op != OP_LSHR || Shift->Size != Size || Node->GetUses() != ExpectedUses || IsValueInlineConstant(Shift->Args[0]) ||
        !TryGetConstNoPad(UnwrapNode(Shift->Args[1]), Count) || Count != Sign) {
      return nullptr;
    }
    return UnwrapNode(Shift->Args[0]);
  };

  Ref LowSource = SignSource(UnwrapNode(First->Args[1]), 1);
  Ref HighSource = SignSource(Src2, 0);
  if (!LowSource || !HighSource) {
    return IREmitterBase::_Orlshl(Size, Src1, Src2, BitShift);
  }

  Ref TopTwo = _Lshr(Size, HighSource, _InlineConstant(Sign - 1));
  Ref Pair = _Bfxil(Size, 1, Sign, TopTwo, LowSource);
  return IREmitterBase::_Orlshl(Size, UnwrapNode(First->Args[0]), Pair, BitShift - 1);
}

IREmitter::IRPair<IROp_Orlshr> IREmitter::_Orlshr(OpSize Size, Ref Src1, Ref Src2, uint8_t BitShift) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Shift = BitShift & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC2 && Size == OpSize::i32Bit && IsValueInlineConstant(WrapNode(Src2)) && (C2 >> 32) != 0) {
      // ARM64 DEF_OP(Orlshr) right-shifts inline constants at 64-bit width before truncating to 32-bit.
      return IREmitterBase::_Orlshr(Size, Src1, Src2, BitShift);
    }

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Orlshr>(EmitFoldedConstant(((C1 & Mask) | ((C2 & Mask) >> Shift)) & Mask));
    }
    if (HasC1 && (C1 & Mask) == Mask) {
      return WrapFolded<IROp_Orlshr>(EmitFoldedConstant(Mask));
    }
    if (HasC2 && ((C2 & Mask) >> Shift) == 0 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Orlshr>(Src1);
    }
    if (Shift > 0 && GetKnownBitWidth(Src2) <= Shift && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Orlshr>(Src1);
    }
    if (Shift == 0) {
      return WrapFolded<IROp_Orlshr>(_Or(Size, Src1, Src2).Node);
    }
  }
  return IREmitterBase::_Orlshr(Size, Src1, Src2, BitShift);
}

IREmitter::IRPair<IROp_AddShift> IREmitter::_AddShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift, uint8_t ShiftAmount) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Amt = ShiftAmount & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_AddShift>(EmitFoldedConstant(((C1 & Mask) + ApplyScalarShift(Size, C2, Shift, Amt)) & Mask));
    }
    if (HasC2) {
      const uint64_t Shifted = ApplyScalarShift(Size, C2, Shift, Amt);
      if (Shifted == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_AddShift>(Src1);
      }
      if (ARMEmitter::IsImmAddSub(Shifted)) {
        return WrapFolded<IROp_AddShift>(_Add(Size, Src1, _InlineConstant(Shifted)).Node);
      }
    }
    if (Shift == ShiftType::LSR && Amt > 0 && GetKnownBitWidth(Src2) <= Amt && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_AddShift>(Src1);
    }
    if (Amt == 0) {
      return WrapFolded<IROp_AddShift>(_Add(Size, Src1, Src2).Node);
    }
  }
  return IREmitterBase::_AddShift(Size, Src1, Src2, Shift, ShiftAmount);
}

IREmitter::IRPair<IROp_SubShift> IREmitter::_SubShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift, uint8_t ShiftAmount) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Amt = ShiftAmount & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_SubShift>(EmitFoldedConstant(((C1 & Mask) - ApplyScalarShift(Size, C2, Shift, Amt)) & Mask));
    }
    if (HasC2) {
      const uint64_t Shifted = ApplyScalarShift(Size, C2, Shift, Amt);
      if (Shifted == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_SubShift>(Src1);
      }
      if (ARMEmitter::IsImmAddSub(Shifted)) {
        return WrapFolded<IROp_SubShift>(_Sub(Size, Src1, _InlineConstant(Shifted)).Node);
      }
    }
    if (Shift == ShiftType::LSR && Amt > 0 && GetKnownBitWidth(Src2) <= Amt && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_SubShift>(Src1);
    }
    if (Amt == 0) {
      return WrapFolded<IROp_SubShift>(_Sub(Size, Src1, Src2).Node);
    }
  }
  return IREmitterBase::_SubShift(Size, Src1, Src2, Shift, ShiftAmount);
}

IREmitter::IRPair<IROp_AndShift> IREmitter::_AndShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift, uint8_t ShiftAmount) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Amt = ShiftAmount & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_AndShift>(EmitFoldedConstant(((C1 & Mask) & ApplyScalarShift(Size, C2, Shift, Amt)) & Mask));
    }
    if (HasC1 && (C1 & Mask) == 0) {
      return WrapFolded<IROp_AndShift>(EmitFoldedConstant(0));
    }
    if (HasC2) {
      const uint64_t Shifted = ApplyScalarShift(Size, C2, Shift, Amt);
      if (Shifted == 0) {
        return WrapFolded<IROp_AndShift>(EmitFoldedConstant(0));
      }
      if (Shifted == Mask && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_AndShift>(Src1);
      }
    }
    if (Shift == ShiftType::LSR && Amt > 0 && GetKnownBitWidth(Src2) <= Amt) {
      return WrapFolded<IROp_AndShift>(EmitFoldedConstant(0));
    }
    if (Amt == 0) {
      return WrapFolded<IROp_AndShift>(_And(Size, Src1, Src2).Node);
    }
  }
  return IREmitterBase::_AndShift(Size, Src1, Src2, Shift, ShiftAmount);
}

IREmitter::IRPair<IROp_XorShift> IREmitter::_XorShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift, uint8_t ShiftAmount) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Amt = ShiftAmount & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_XorShift>(EmitFoldedConstant(((C1 & Mask) ^ ApplyScalarShift(Size, C2, Shift, Amt)) & Mask));
    }
    if (HasC2 && ApplyScalarShift(Size, C2, Shift, Amt) == 0 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_XorShift>(Src1);
    }
    if (Shift == ShiftType::LSR && Amt > 0 && GetKnownBitWidth(Src2) <= Amt && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_XorShift>(Src1);
    }
    if (Amt == 0) {
      return WrapFolded<IROp_XorShift>(_Xor(Size, Src1, Src2).Node);
    }
  }
  return IREmitterBase::_XorShift(Size, Src1, Src2, Shift, ShiftAmount);
}

IREmitter::IRPair<IROp_XornShift> IREmitter::_XornShift(OpSize Size, Ref Src1, Ref Src2, ShiftType Shift, uint8_t ShiftAmount) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    const uint8_t Amt = ShiftAmount & (Bits - 1U);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_XornShift>(EmitFoldedConstant(((C1 & Mask) ^ ~ApplyScalarShift(Size, C2, Shift, Amt)) & Mask));
    }
    if (HasC2) {
      const uint64_t Shifted = ApplyScalarShift(Size, C2, Shift, Amt);
      if (Shifted == Mask && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_XornShift>(Src1);
      }
      if (Shifted == 0) {
        return WrapFolded<IROp_XornShift>(_Not(Size, Src1).Node);
      }
    }
    if (Shift == ShiftType::LSR && Amt > 0 && GetKnownBitWidth(Src2) <= Amt) {
      return WrapFolded<IROp_XornShift>(_Not(Size, Src1).Node);
    }
    if (Amt == 0 && Src1 == Src2) {
      return WrapFolded<IROp_XornShift>(EmitFoldedConstant(Mask));
    }
  }
  return IREmitterBase::_XornShift(Size, Src1, Src2, Shift, ShiftAmount);
}

IREmitter::IRPair<IROp_Xor> IREmitter::_Xor(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Xor>(EmitFoldedConstant((C1 ^ C2) & Mask));
    }
    if (Src1 == Src2) {
      return WrapFolded<IROp_Xor>(EmitFoldedConstant(0));
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t C2m = C2 & Mask;
      if (C2m == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_Xor>(Src1);
      }
      if (C2m == Mask) {
        return WrapFolded<IROp_Xor>(_Not(Size, Src1).Node);
      }
    }
  }
  return IREmitterBase::_Xor(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Andn> IREmitter::_Andn(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Andn>(EmitFoldedConstant((C1 & ~C2) & Mask));
    }
    if (Src1 == Src2) {
      return WrapFolded<IROp_Andn>(EmitFoldedConstant(0));
    }
    if (HasC1) {
      const uint64_t C1m = C1 & Mask;
      if (C1m == 0) {
        return WrapFolded<IROp_Andn>(EmitFoldedConstant(0));
      }
      if (C1m == Mask) {
        return WrapFolded<IROp_Andn>(_Not(Size, Src2).Node);
      }
    }
    if (HasC2) {
      const uint64_t C2m = C2 & Mask;
      if (C2m == Mask) {
        return WrapFolded<IROp_Andn>(EmitFoldedConstant(0));
      }
      if (C2m == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_Andn>(Src1);
      }
      const uint64_t InvMask = (~C2m) & Mask;
      if (ARMEmitter::Emitter::IsImmLogical(InvMask, ScalarSizeBits(Size))) {
        return WrapFolded<IROp_Andn>(_And(Size, Src1, _InlineConstant(InvMask)).Node);
      }
    }
  }
  return IREmitterBase::_Andn(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Lshl> IREmitter::_Lshl(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      const uint8_t Shift = static_cast<uint8_t>(C2 & (Bits - 1U));
      return WrapFolded<IROp_Lshl>(EmitFoldedConstant(((C1 & Mask) << Shift) & Mask));
    }
    if (HasC1 && (C1 & Mask) == 0) {
      return WrapFolded<IROp_Lshl>(EmitFoldedConstant(0));
    }
    if (HasC2 && (C2 & (Bits - 1U)) == 0 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Lshl>(Src1);
    }
  }
  return IREmitterBase::_Lshl(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Lshr> IREmitter::_Lshr(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      const uint8_t Shift = static_cast<uint8_t>(C2 & (Bits - 1U));
      return WrapFolded<IROp_Lshr>(EmitFoldedConstant((C1 & Mask) >> Shift));
    }
    if (HasC1 && (C1 & Mask) == 0) {
      return WrapFolded<IROp_Lshr>(EmitFoldedConstant(0));
    }
    if (HasC2) {
      const uint8_t Shift = static_cast<uint8_t>(C2 & (Bits - 1U));
      if (Shift == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_Lshr>(Src1);
      }
      if (Shift > 0 && GetKnownBitWidth(Src1) <= Shift) {
        return WrapFolded<IROp_Lshr>(EmitFoldedConstant(0));
      }
    }
  }
  return IREmitterBase::_Lshr(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Ashr> IREmitter::_Ashr(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      const uint8_t Shift = static_cast<uint8_t>(C2 & (Bits - 1U));
      const uint64_t Res = (Size == OpSize::i32Bit) ? static_cast<uint32_t>(static_cast<int32_t>(C1) >> Shift) :
                                                      static_cast<uint64_t>(static_cast<int64_t>(C1) >> Shift);
      return WrapFolded<IROp_Ashr>(EmitFoldedConstant(Res));
    }
    if (HasC1) {
      const uint64_t C1m = C1 & Mask;
      if (C1m == 0 || C1m == Mask) {
        return WrapFolded<IROp_Ashr>(EmitFoldedConstant(C1m));
      }
    }
    if (HasC2) {
      const uint8_t Shift = static_cast<uint8_t>(C2 & (Bits - 1U));
      if (Shift == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_Ashr>(Src1);
      }
      if (Shift > 0 && GetKnownBitWidth(Src1) <= Shift) {
        return WrapFolded<IROp_Ashr>(EmitFoldedConstant(0));
      }
    }
  }
  return IREmitterBase::_Ashr(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Ror> IREmitter::_Ror(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const uint8_t Bits = ScalarSizeBits(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      const uint8_t Shift = static_cast<uint8_t>(C2 & (Bits - 1U));
      const uint64_t Res = (Size == OpSize::i32Bit) ? static_cast<uint64_t>(std::rotr(static_cast<uint32_t>(C1), Shift)) : std::rotr(C1, Shift);
      return WrapFolded<IROp_Ror>(EmitFoldedConstant(Res));
    }
    if (HasC1) {
      const uint64_t C1m = C1 & Mask;
      if (C1m == 0 || C1m == Mask) {
        return WrapFolded<IROp_Ror>(EmitFoldedConstant(C1m));
      }
    }
    if (HasC2 && (C2 & (Bits - 1U)) == 0 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_Ror>(Src1);
    }
  }
  return IREmitterBase::_Ror(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Mul> IREmitter::_Mul(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_Mul>(EmitFoldedConstant(((C1 & Mask) * (C2 & Mask)) & Mask));
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t C2m = C2 & Mask;
      if (C2m == 0) {
        return WrapFolded<IROp_Mul>(EmitFoldedConstant(0));
      }
      if (C2m == 1) {
        if (CanReturnExisting(Size, Src1)) {
          return WrapFolded<IROp_Mul>(Src1);
        }
        if (Size == OpSize::i32Bit) {
          return WrapFolded<IROp_Mul>(_Bfe(OpSize::i32Bit, 32, 0, Src1).Node);
        }
      }
      if (C2m == Mask) {
        return WrapFolded<IROp_Mul>(_Neg(Size, Src1).Node);
      }
      if (std::has_single_bit(C2m)) {
        return WrapFolded<IROp_Mul>(_Lshl(Size, Src1, _InlineConstant(static_cast<uint64_t>(std::countr_zero(C2m)))).Node);
      }
    }
  }
  return IREmitterBase::_Mul(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_UMul> IREmitter::_UMul(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_UMul>(EmitFoldedConstant(((C1 & Mask) * (C2 & Mask)) & Mask));
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t C2m = C2 & Mask;
      if (C2m == 0) {
        return WrapFolded<IROp_UMul>(EmitFoldedConstant(0));
      }
      if (C2m == 1) {
        if (CanReturnExisting(Size, Src1)) {
          return WrapFolded<IROp_UMul>(Src1);
        }
        if (Size == OpSize::i32Bit) {
          return WrapFolded<IROp_UMul>(_Bfe(OpSize::i32Bit, 32, 0, Src1).Node);
        }
      }
      if (C2m == Mask) {
        return WrapFolded<IROp_UMul>(_Neg(Size, Src1).Node);
      }
      if (std::has_single_bit(C2m)) {
        return WrapFolded<IROp_UMul>(_Lshl(Size, Src1, _InlineConstant(static_cast<uint64_t>(std::countr_zero(C2m)))).Node);
      }
    }
  }
  return IREmitterBase::_UMul(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Neg> IREmitter::_Neg(FEXCore::IR::OpSize Size, OrderedNode* Src, CondClass Cond) {
  if (Cond == CondClass::AL && IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      return WrapFolded<IROp_Neg>(EmitFoldedConstant((0ULL - (C & Mask)) & Mask));
    }
    if (Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (SrcOp->Op == OP_NEG && SrcOp->Size == Size && SrcOp->C<IROp_Neg>()->Cond == CondClass::AL) {
        Ref Inner = UnwrapNode(SrcOp->Args[0]);
        if (CanReturnExisting(Size, Inner)) {
          return WrapFolded<IROp_Neg>(Inner);
        }
      }
    }
  }
  return IREmitterBase::_Neg(Size, Src, Cond);
}

IREmitter::IRPair<IROp_Not> IREmitter::_Not(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      return WrapFolded<IROp_Not>(EmitFoldedConstant((~C) & Mask));
    }
    if (Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (SrcOp->Op == OP_NOT && SrcOp->Size == Size) {
        Ref Inner = UnwrapNode(SrcOp->Args[0]);
        if (CanReturnExisting(Size, Inner)) {
          return WrapFolded<IROp_Not>(Inner);
        }
      }
    }
  }
  return IREmitterBase::_Not(Size, Src);
}

IREmitter::IRPair<IROp_Abs> IREmitter::_Abs(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      uint64_t Res {};
      if (Size == OpSize::i32Bit) {
        const uint32_t V = static_cast<uint32_t>(C);
        Res = (V & 0x8000'0000U) ? (0U - V) : V;
      } else {
        Res = (C & (1ULL << 63)) ? (0ULL - C) : C;
      }
      return WrapFolded<IROp_Abs>(EmitFoldedConstant(Res));
    }
    if (Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (SrcOp->Op == OP_ABS && SrcOp->Size == Size && CanReturnExisting(Size, Src)) {
        return WrapFolded<IROp_Abs>(Src);
      }
      if (GetKnownBitWidth(Src) < ScalarSizeBits(Size) && CanReturnExisting(Size, Src)) {
        return WrapFolded<IROp_Abs>(Src);
      }
    }
  }
  return IREmitterBase::_Abs(Size, Src);
}

IREmitter::IRPair<IROp_Popcount> IREmitter::_Popcount(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      switch (Size) {
      case OpSize::i8Bit: return WrapFolded<IROp_Popcount>(EmitFoldedConstant(std::popcount(static_cast<uint8_t>(C))));
      case OpSize::i16Bit: return WrapFolded<IROp_Popcount>(EmitFoldedConstant(std::popcount(static_cast<uint16_t>(C))));
      case OpSize::i32Bit: return WrapFolded<IROp_Popcount>(EmitFoldedConstant(std::popcount(static_cast<uint32_t>(C))));
      case OpSize::i64Bit: return WrapFolded<IROp_Popcount>(EmitFoldedConstant(std::popcount(C)));
      default: break;
      }
    }
  }
  return IREmitterBase::_Popcount(Size, Src);
}

IREmitter::IRPair<IROp_FindLSB> IREmitter::_FindLSB(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      switch (Size) {
      case OpSize::i16Bit:
        if (const uint16_t V = static_cast<uint16_t>(C); V != 0) {
          return WrapFolded<IROp_FindLSB>(EmitFoldedConstant(std::countr_zero(V)));
        }
        break;
      case OpSize::i32Bit:
        if (const uint32_t V = static_cast<uint32_t>(C); V != 0) {
          return WrapFolded<IROp_FindLSB>(EmitFoldedConstant(std::countr_zero(V)));
        }
        break;
      case OpSize::i64Bit:
        if (C != 0) {
          return WrapFolded<IROp_FindLSB>(EmitFoldedConstant(std::countr_zero(C)));
        }
        break;
      default: break;
      }
    }
  }
  return IREmitterBase::_FindLSB(Size, Src);
}

IREmitter::IRPair<IROp_FindMSB> IREmitter::_FindMSB(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      switch (Size) {
      case OpSize::i16Bit:
        if (const uint16_t V = static_cast<uint16_t>(C); V != 0) {
          return WrapFolded<IROp_FindMSB>(EmitFoldedConstant(15U - std::countl_zero(V)));
        }
        break;
      case OpSize::i32Bit:
        if (const uint32_t V = static_cast<uint32_t>(C); V != 0) {
          return WrapFolded<IROp_FindMSB>(EmitFoldedConstant(31U - std::countl_zero(V)));
        }
        break;
      case OpSize::i64Bit:
        if (C != 0) {
          return WrapFolded<IROp_FindMSB>(EmitFoldedConstant(63U - std::countl_zero(C)));
        }
        break;
      default: break;
      }
    }
  }
  return IREmitterBase::_FindMSB(Size, Src);
}

IREmitter::IRPair<IROp_FindTrailingZeroes> IREmitter::_FindTrailingZeroes(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      switch (Size) {
      case OpSize::i16Bit: {
        const uint16_t V = static_cast<uint16_t>(C);
        return WrapFolded<IROp_FindTrailingZeroes>(EmitFoldedConstant(V ? std::countr_zero(V) : 16U));
      }
      case OpSize::i32Bit: {
        const uint32_t V = static_cast<uint32_t>(C);
        return WrapFolded<IROp_FindTrailingZeroes>(EmitFoldedConstant(V ? std::countr_zero(V) : 32U));
      }
      case OpSize::i64Bit: return WrapFolded<IROp_FindTrailingZeroes>(EmitFoldedConstant(C ? std::countr_zero(C) : 64U));
      default: break;
      }
    }
  }
  return IREmitterBase::_FindTrailingZeroes(Size, Src);
}

IREmitter::IRPair<IROp_CountLeadingZeroes> IREmitter::_CountLeadingZeroes(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      switch (Size) {
      case OpSize::i16Bit: {
        const uint16_t V = static_cast<uint16_t>(C);
        return WrapFolded<IROp_CountLeadingZeroes>(EmitFoldedConstant(V ? std::countl_zero(V) : 16U));
      }
      case OpSize::i32Bit: {
        const uint32_t V = static_cast<uint32_t>(C);
        return WrapFolded<IROp_CountLeadingZeroes>(EmitFoldedConstant(V ? std::countl_zero(V) : 32U));
      }
      case OpSize::i64Bit: return WrapFolded<IROp_CountLeadingZeroes>(EmitFoldedConstant(C ? std::countl_zero(C) : 64U));
      default: break;
      }
    }
  }
  return IREmitterBase::_CountLeadingZeroes(Size, Src);
}

IREmitter::IRPair<IROp_Rev> IREmitter::_Rev(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      switch (Size) {
      case OpSize::i16Bit: {
        // Matches ARM64 `rev16 wD, wS` emitted by JIT DEF_OP(Rev) for i16Bit.
        const uint32_t V = static_cast<uint32_t>(C);
        const uint32_t Swapped = ((V & 0x00FF'00FFU) << 8) | ((V & 0xFF00'FF00U) >> 8);
        return WrapFolded<IROp_Rev>(EmitFoldedConstant(Swapped));
      }
      case OpSize::i32Bit: return WrapFolded<IROp_Rev>(EmitFoldedConstant(__builtin_bswap32(static_cast<uint32_t>(C))));
      case OpSize::i64Bit: return WrapFolded<IROp_Rev>(EmitFoldedConstant(__builtin_bswap64(C)));
      default: break;
      }
    }
    if (IsScalar32Or64(Size) && Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (SrcOp->Op == OP_REV && SrcOp->Size == Size) {
        Ref Inner = UnwrapNode(SrcOp->Args[0]);
        if (CanReturnExisting(Size, Inner)) {
          return WrapFolded<IROp_Rev>(Inner);
        }
      }
    }
  }
  return IREmitterBase::_Rev(Size, Src);
}

IREmitter::IRPair<IROp_Rbit> IREmitter::_Rbit(FEXCore::IR::OpSize Size, OrderedNode* Src) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      const uint64_t Res = (Size == OpSize::i32Bit) ? static_cast<uint64_t>(ReverseBits32(static_cast<uint32_t>(C))) : ReverseBits64(C);
      return WrapFolded<IROp_Rbit>(EmitFoldedConstant(Res));
    }
    if (Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (SrcOp->Op == OP_RBIT && SrcOp->Size == Size) {
        Ref Inner = UnwrapNode(SrcOp->Args[0]);
        if (CanReturnExisting(Size, Inner)) {
          return WrapFolded<IROp_Rbit>(Inner);
        }
      }
    }
  }
  return IREmitterBase::_Rbit(Size, Src);
}

namespace {
  // The dispatcher flushes fixed registers between guest instructions.
  // Look through an adjacent store/load of the same vector, leaving both
  // nodes intact for other users and for architectural state at exits.
  Ref LaneProducer(IREmitter& Emit, Ref Vector) {
    const auto* Header = Emit.GetOpHeader(Emit.WrapNode(Vector));
    if (Header->Op != OP_LOADREGISTER || Vector != Emit.GetWriteCursor() || Vector->Header.Previous.IsInvalid()) {
      return Vector;
    }
    const auto* Load = Header->C<IROp_LoadRegister>();
    const auto* Store = Emit.GetOpHeader(Vector->Header.Previous);
    if (Store->Op != OP_STOREREGISTER || Store->Size != Header->Size || Load->Class != RegClass::FPR) {
      return Vector;
    }
    const PhysicalRegister Dest {Emit.UnwrapNode(Vector->Header.Previous)};
    const auto Value = Store->C<IROp_StoreRegister>()->Value;
    // A VEX.128 write may store a 128-bit value in a 256-bit register.
    // The lane checks below use the producer's own size in that case.
    if (Dest.AsRegClass() != RegClass::FPRFixed || Dest.Reg != Load->Reg || Value.IsInvalid() || !Value.IsPointer() ||
        Emit.GetOpHeader(Value)->Size > Header->Size) {
      return Vector;
    }
    return Emit.UnwrapNode(Value);
  }

  bool IsZeroCastLane(const IROp_Header* Op, OpSize ElementSize, uint8_t Index) {
    return Op->Op == OP_VCASTFROMGPR && Index * OpSizeToSize(ElementSize) >= OpSizeToSize(Op->ElementSize) &&
           Index < NumElements(Op->Size, ElementSize);
  }

  // Find a lane whose low bits come directly from a GPR. Never forward a
  // wider read across a cast's zero extension or an insert's lane boundary.
  Ref GetLaneGPR(IREmitter& Emit, const IROp_Header* Op, OpSize ElementSize, uint8_t Index) {
    OrderedNodeWrapper Src {};
    const unsigned Offset = Index * OpSizeToSize(ElementSize);
    switch (Op->Op) {
    case OP_VCASTFROMGPR:
      if (Index == 0) {
        Src = Op->C<IROp_VCastFromGPR>()->Src;
      }
      break;
    case OP_VINSGPR: {
      const auto* Ins = Op->C<IROp_VInsGPR>();
      if (Offset == Ins->DestIdx * OpSizeToSize(Op->ElementSize)) {
        Src = Ins->Src;
      }
      break;
    }
    case OP_VDUPFROMGPR:
      if ((Offset & (OpSizeToSize(Op->ElementSize) - 1)) == 0) {
        Src = Op->C<IROp_VDupFromGPR>()->Src;
      }
      break;
    case OP_VLOADTWOGPRS: {
      const auto* Pair = Op->C<IROp_VLoadTwoGPRs>();
      if (Offset == 0 || Offset == sizeof(uint64_t)) {
        Src = Offset == 0 ? Pair->Lower : Pair->Upper;
      }
      break;
    }
    default: return nullptr;
    }
    if (Src.IsInvalid() || !Src.IsPointer() || ElementSize > Op->ElementSize || Offset + OpSizeToSize(ElementSize) > OpSizeToSize(Op->Size)) {
      return nullptr;
    }
    return Emit.UnwrapNode(Src);
  }
} // namespace

IREmitter::IRPair<IROp_VDupElement> IREmitter::_VDupElement(OpSize RegisterSize, OpSize ElementSize, Ref Vector, uint8_t Index) {
  if ((RegisterSize == OpSize::i128Bit || RegisterSize == OpSize::i256Bit) && ElementSize >= OpSize::i8Bit &&
      ElementSize <= OpSize::i64Bit && IsAppendingInCurrentBlock()) {
    Ref Producer = LaneProducer(*this, Vector);
    const auto* Op = Producer->Op(DualListData.DataBegin());
    if ((Op->Op == OP_VDUPELEMENT || Op->Op == OP_VDUPFROMGPR) && Op->Size == RegisterSize && Op->ElementSize == ElementSize &&
        Index < NumElements(RegisterSize, ElementSize)) {
      return WrapFolded<IROp_VDupElement>(Producer);
    }
    if (IsZeroCastLane(Op, ElementSize, Index)) {
      return WrapFolded<IROp_VDupElement>(_VectorImm(RegisterSize, OpSize::i8Bit, 0).Node);
    }
    // MOVD/Q or PINSR followed by a broadcast can use DUP directly from
    // the integer register, without a dependent FMOV/INS and lane DUP.
    if (Ref Src = GetLaneGPR(*this, Op, ElementSize, Index); Src && !IsValueInlineConstant(WrapNode(Src))) {
      return WrapFolded<IROp_VDupElement>(_VDupFromGPR(RegisterSize, ElementSize, Src).Node);
    }
  }
  return IREmitterBase::_VDupElement(RegisterSize, ElementSize, Vector, Index);
}

IREmitter::IRPair<IROp_VExtractToGPR> IREmitter::_VExtractToGPR(OpSize RegisterSize, OpSize ElementSize, Ref Vector, uint8_t Index) {
  if (ElementSize >= OpSize::i8Bit && ElementSize <= OpSize::i64Bit && IsAppendingInCurrentBlock()) {
    Ref Producer = LaneProducer(*this, Vector);
    const auto* Op = Producer->Op(DualListData.DataBegin());
    if (IsZeroCastLane(Op, ElementSize, Index)) {
      return WrapFolded<IROp_VExtractToGPR>(EmitFoldedConstant(0));
    }
    if (Ref Src = GetLaneGPR(*this, Op, ElementSize, Index)) {
      // UMOV zero-extends even when the source GPR had dirty upper bits.
      if (ElementSize == OpSize::i64Bit && CanReturnExisting(ElementSize, Src)) {
        return WrapFolded<IROp_VExtractToGPR>(Src);
      }
      return WrapFolded<IROp_VExtractToGPR>(_Bfe(std::max(ElementSize, OpSize::i32Bit), OpSizeAsBits(ElementSize), 0, Src).Node);
    }
  }
  return IREmitterBase::_VExtractToGPR(RegisterSize, ElementSize, Vector, Index);
}

IREmitter::IRPair<IROp_Bfe> IREmitter::_Bfe(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Src) {
  const uint8_t Bits = ScalarSizeBits(Size);
  if (IsScalar32Or64(Size) && Width != 0 && static_cast<uint32_t>(Width) + lsb <= Bits && IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      const uint64_t Res = ((C >> lsb) & BitWidthMask(Width)) & ScalarSizeMask(Size);
      return WrapFolded<IROp_Bfe>(EmitFoldedConstant(Res));
    }
    if (lsb == 0 && GetKnownBitWidth(Src) <= Width && CanReturnExisting(Size, Src)) {
      // Preserve explicit full-width Bfe(Bits, 0, LoadRegister) copy barriers (e.g. CMPXCHGOp
      // isolates RAX so RA can allocate the CAS destination directly to RAX without a post-move).
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (Width < Bits || SrcOp->Op != OP_LOADREGISTER) {
        return WrapFolded<IROp_Bfe>(Src);
      }
    }
    if (Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (SrcOp->Op == OP_BFE) {
        const auto* InnerBfe = SrcOp->C<IROp_Bfe>();
        if (lsb >= InnerBfe->Width) {
          return WrapFolded<IROp_Bfe>(EmitFoldedConstant(0));
        }
        const uint8_t EffWidth = std::min<uint8_t>(Width, static_cast<uint8_t>(InnerBfe->Width - lsb));
        const uint32_t NewLsb = static_cast<uint32_t>(InnerBfe->lsb) + lsb;
        if (EffWidth != 0 && NewLsb + EffWidth <= Bits && (SrcOp->Size == OpSize::i64Bit || NewLsb + EffWidth <= 32U)) {
          Ref Inner = UnwrapNode(InnerBfe->Src);
          if (Inner && Inner != InvalidNode && !IsValueInlineConstant(WrapNode(Inner))) {
            return _Bfe(Size, EffWidth, static_cast<uint8_t>(NewLsb), Inner);
          }
        }
      } else if (SrcOp->Op == OP_LSHR && SrcOp->Size == Size) {
        uint64_t ShiftVal {};
        Ref ShiftArg = UnwrapNode(SrcOp->Args[1]);
        if (TryGetConstNoPad(ShiftArg, ShiftVal)) {
          const uint32_t Shift = static_cast<uint32_t>(ShiftVal & (Bits - 1U));
          const uint32_t NewLsb = Shift + lsb;
          if (NewLsb >= Bits) {
            return WrapFolded<IROp_Bfe>(EmitFoldedConstant(0));
          }
          const uint8_t EffWidth = std::min<uint8_t>(Width, static_cast<uint8_t>(Bits - NewLsb));
          Ref Inner = UnwrapNode(SrcOp->Args[0]);
          if (EffWidth != 0 && Inner && Inner != InvalidNode && !IsValueInlineConstant(WrapNode(Inner))) {
            return _Bfe(Size, EffWidth, static_cast<uint8_t>(NewLsb), Inner);
          }
        }
      }
    }
  }
  return IREmitterBase::_Bfe(Size, Width, lsb, Src);
}

IREmitter::IRPair<IROp_Sbfe> IREmitter::_Sbfe(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Src) {
  const uint8_t Bits = ScalarSizeBits(Size);
  if (IsScalar32Or64(Size) && Width != 0 && static_cast<uint32_t>(Width) + lsb <= Bits && IsAppendingInCurrentBlock()) {
    uint64_t C {};
    if (TryGetConstNoPad(Src, C)) {
      const uint64_t WMask = BitWidthMask(Width);
      uint64_t Res = (C >> lsb) & WMask;
      if (Width < 64U && (Res & (1ULL << (Width - 1U))) != 0) {
        Res |= ~WMask;
      }
      return WrapFolded<IROp_Sbfe>(EmitFoldedConstant(Res & ScalarSizeMask(Size)));
    }
    if (lsb == 0 && (Width == Bits || GetKnownBitWidth(Src) < Width) && CanReturnExisting(Size, Src)) {
      return WrapFolded<IROp_Sbfe>(Src);
    }
    if (Src && Src != InvalidNode) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (const auto Shift = FoldableFieldShift(*this, SrcOp, Bits, lsb + Width)) {
        return IREmitterBase::_Sbfe(Size, Width, lsb + Shift, UnwrapNode(SrcOp->Args[0]));
      }
      if (SrcOp->Op == OP_SBFE && SrcOp->Size == Size) {
        const auto* InnerSbfe = SrcOp->C<IROp_Sbfe>();
        if (lsb == 0 && Width >= InnerSbfe->Width && CanReturnExisting(Size, Src)) {
          return WrapFolded<IROp_Sbfe>(Src);
        }
        const uint32_t NewLsb = static_cast<uint32_t>(InnerSbfe->lsb) + lsb;
        if (static_cast<uint32_t>(lsb) + Width <= InnerSbfe->Width && NewLsb + Width <= Bits) {
          Ref Inner = UnwrapNode(InnerSbfe->Src);
          if (Inner && Inner != InvalidNode && !IsValueInlineConstant(WrapNode(Inner))) {
            return _Sbfe(Size, Width, static_cast<uint8_t>(NewLsb), Inner);
          }
        }
      } else if (SrcOp->Op == OP_BFE) {
        const auto* InnerBfe = SrcOp->C<IROp_Bfe>();
        if (lsb >= InnerBfe->Width) {
          return WrapFolded<IROp_Sbfe>(EmitFoldedConstant(0));
        }
        if (static_cast<uint32_t>(lsb) + Width <= InnerBfe->Width) {
          const uint32_t NewLsb = static_cast<uint32_t>(InnerBfe->lsb) + lsb;
          if (NewLsb + Width <= Bits && (SrcOp->Size == OpSize::i64Bit || NewLsb + Width <= 32U)) {
            Ref Inner = UnwrapNode(InnerBfe->Src);
            if (Inner && Inner != InvalidNode && !IsValueInlineConstant(WrapNode(Inner))) {
              return _Sbfe(Size, Width, static_cast<uint8_t>(NewLsb), Inner);
            }
          }
        }
      }
    }
  }
  return IREmitterBase::_Sbfe(Size, Width, lsb, Src);
}

IREmitter::IRPair<IROp_Bfi> IREmitter::_Bfi(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Dest, OrderedNode* Src) {
  const uint8_t Bits = ScalarSizeBits(Size);
  if (IsScalar32Or64(Size) && Width != 0 && static_cast<uint32_t>(Width) + lsb <= Bits && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t CDest {}, CSrc {};
    const bool HasDest = TryGetConstNoPad(Dest, CDest);
    const bool HasSrc = TryGetConstNoPad(Src, CSrc);

    if (HasDest && HasSrc) {
      const uint64_t FieldMask = BitWidthMask(Width) << lsb;
      const uint64_t Res = ((CDest & ~FieldMask) | ((CSrc << lsb) & FieldMask)) & Mask;
      return WrapFolded<IROp_Bfi>(EmitFoldedConstant(Res));
    }
    if (lsb == 0 && Width == Bits) {
      if (HasSrc) {
        return WrapFolded<IROp_Bfi>(EmitFoldedConstant(CSrc & Mask));
      }
      if (CanReturnExisting(Size, Src)) {
        return WrapFolded<IROp_Bfi>(Src);
      }
    }
    if (Dest == Src && lsb == 0 && CanReturnExisting(Size, Dest)) {
      return WrapFolded<IROp_Bfi>(Dest);
    }
    if (HasDest && (CDest & Mask) == 0 && lsb == 0 && !IsValueInlineConstant(WrapNode(Src))) {
      return WrapFolded<IROp_Bfi>(_Bfe(Size, Width, 0, Src).Node);
    }
    if (lsb == 0 && Src->GetUses() == 0) {
      const auto* SrcOp = Src->Op(DualListData.DataBegin());
      if (const auto Shift = FoldableFieldShift(*this, SrcOp, Bits, Width)) {
        // Don't keep the original source live across another write to it (e.g. XCHG AL, BH).
        Ref Original = UnwrapNode(SrcOp->Args[0]);
        if (Original->GetUses() == 1) {
          return WrapFolded<IROp_Bfi>(_Bfxil(Size, Width, Shift, Dest, Original).Node);
        }
      }
    }
  }
  return IREmitterBase::_Bfi(Size, Width, lsb, Dest, Src);
}

IREmitter::IRPair<IROp_Bfxil> IREmitter::_Bfxil(FEXCore::IR::OpSize Size, uint8_t Width, uint8_t lsb, OrderedNode* Dest, OrderedNode* Src) {
  const uint8_t Bits = ScalarSizeBits(Size);
  if (IsScalar32Or64(Size) && Width != 0 && static_cast<uint32_t>(Width) + lsb <= Bits && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t CDest {}, CSrc {};
    const bool HasDest = TryGetConstNoPad(Dest, CDest);
    const bool HasSrc = TryGetConstNoPad(Src, CSrc);

    if (HasDest && HasSrc) {
      const uint64_t LowMask = BitWidthMask(Width);
      const uint64_t Res = ((CDest & ~LowMask) | ((CSrc >> lsb) & LowMask)) & Mask;
      return WrapFolded<IROp_Bfxil>(EmitFoldedConstant(Res));
    }
    if (lsb == 0 && Width == Bits) {
      if (HasSrc) {
        return WrapFolded<IROp_Bfxil>(EmitFoldedConstant(CSrc & Mask));
      }
      if (CanReturnExisting(Size, Src)) {
        return WrapFolded<IROp_Bfxil>(Src);
      }
    }
    if (Dest == Src && lsb == 0 && CanReturnExisting(Size, Dest)) {
      return WrapFolded<IROp_Bfxil>(Dest);
    }
    if (HasDest && (CDest & Mask) == 0 && !IsValueInlineConstant(WrapNode(Src))) {
      return WrapFolded<IROp_Bfxil>(_Bfe(Size, Width, lsb, Src).Node);
    }
  }
  return IREmitterBase::_Bfxil(Size, Width, lsb, Dest, Src);
}

IREmitter::IRPair<IROp_Extr> IREmitter::_Extr(FEXCore::IR::OpSize Size, OrderedNode* Upper, OrderedNode* Lower, uint8_t LSB) {
  const uint8_t Bits = ScalarSizeBits(Size);
  if (IsScalar32Or64(Size) && LSB < Bits && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    if (LSB == 0) {
      uint64_t CLow {};
      if (TryGetConstNoPad(Lower, CLow)) {
        return WrapFolded<IROp_Extr>(EmitFoldedConstant(CLow & Mask));
      }
      if (CanReturnExisting(Size, Lower)) {
        return WrapFolded<IROp_Extr>(Lower);
      }
    } else {
      uint64_t CUp {}, CLow {};
      if (TryGetConstNoPad(Upper, CUp) && TryGetConstNoPad(Lower, CLow)) {
        const uint64_t Res = (((CLow & Mask) >> LSB) | (((CUp & Mask) << (Bits - LSB)) & Mask)) & Mask;
        return WrapFolded<IROp_Extr>(EmitFoldedConstant(Res));
      }
    }
  }
  return IREmitterBase::_Extr(Size, Upper, Lower, LSB);
}

IREmitter::IRPair<IROp_SMin> IREmitter::_SMin(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const int64_t SMinVal = Size == OpSize::i32Bit ? INT32_MIN : INT64_MIN;
    const int64_t SMaxVal = Size == OpSize::i32Bit ? INT32_MAX : INT64_MAX;
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      const int64_t S1 = Size == OpSize::i32Bit ? static_cast<int32_t>(C1) : static_cast<int64_t>(C1);
      const int64_t S2 = Size == OpSize::i32Bit ? static_cast<int32_t>(C2) : static_cast<int64_t>(C2);
      return WrapFolded<IROp_SMin>(EmitFoldedConstant(static_cast<uint64_t>(std::min(S1, S2)) & Mask));
    }
    if (Src1 == Src2 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_SMin>(Src1);
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const int64_t S2 = Size == OpSize::i32Bit ? static_cast<int32_t>(C2) : static_cast<int64_t>(C2);
      if (S2 == SMinVal) {
        return WrapFolded<IROp_SMin>(EmitFoldedConstant(static_cast<uint64_t>(SMinVal) & Mask));
      }
      if (S2 == SMaxVal && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_SMin>(Src1);
      }
    }
  }
  return IREmitterBase::_SMin(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_SMax> IREmitter::_SMax(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    const int64_t SMinVal = Size == OpSize::i32Bit ? INT32_MIN : INT64_MIN;
    const int64_t SMaxVal = Size == OpSize::i32Bit ? INT32_MAX : INT64_MAX;
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      const int64_t S1 = Size == OpSize::i32Bit ? static_cast<int32_t>(C1) : static_cast<int64_t>(C1);
      const int64_t S2 = Size == OpSize::i32Bit ? static_cast<int32_t>(C2) : static_cast<int64_t>(C2);
      return WrapFolded<IROp_SMax>(EmitFoldedConstant(static_cast<uint64_t>(std::max(S1, S2)) & Mask));
    }
    if (Src1 == Src2 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_SMax>(Src1);
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const int64_t S2 = Size == OpSize::i32Bit ? static_cast<int32_t>(C2) : static_cast<int64_t>(C2);
      if (S2 == SMaxVal) {
        return WrapFolded<IROp_SMax>(EmitFoldedConstant(static_cast<uint64_t>(SMaxVal) & Mask));
      }
      if (S2 == SMinVal && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_SMax>(Src1);
      }
    }
  }
  return IREmitterBase::_SMax(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_UMin> IREmitter::_UMin(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_UMin>(EmitFoldedConstant(std::min(C1 & Mask, C2 & Mask)));
    }
    if (Src1 == Src2 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_UMin>(Src1);
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t U2 = C2 & Mask;
      if (U2 == 0) {
        return WrapFolded<IROp_UMin>(EmitFoldedConstant(0));
      }
      if (U2 == Mask && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_UMin>(Src1);
      }
    }
  }
  return IREmitterBase::_UMin(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_UMax> IREmitter::_UMax(FEXCore::IR::OpSize Size, OrderedNode* Src1, OrderedNode* Src2) {
  if (IsScalar32Or64(Size) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(Size);
    uint64_t C1 {}, C2 {};
    const bool HasC1 = TryGetConstNoPad(Src1, C1);
    const bool HasC2 = TryGetConstNoPad(Src2, C2);

    if (HasC1 && HasC2) {
      return WrapFolded<IROp_UMax>(EmitFoldedConstant(std::max(C1 & Mask, C2 & Mask)));
    }
    if (Src1 == Src2 && CanReturnExisting(Size, Src1)) {
      return WrapFolded<IROp_UMax>(Src1);
    }
    bool HasConst = HasC2;
    if (HasC1 && !HasC2 && !IsValueInlineConstant(WrapNode(Src1))) {
      std::swap(Src1, Src2);
      C2 = C1;
      HasConst = true;
    }
    if (HasConst) {
      const uint64_t U2 = C2 & Mask;
      if (U2 == Mask) {
        return WrapFolded<IROp_UMax>(EmitFoldedConstant(Mask));
      }
      if (U2 == 0 && CanReturnExisting(Size, Src1)) {
        return WrapFolded<IROp_UMax>(Src1);
      }
    }
  }
  return IREmitterBase::_UMax(Size, Src1, Src2);
}

IREmitter::IRPair<IROp_Select> IREmitter::_Select(FEXCore::IR::OpSize ResultSize, FEXCore::IR::OpSize CompareSize, CondClass Cond,
                                                  OrderedNode* Cmp1, OrderedNode* Cmp2, OrderedNode* TrueVal, OrderedNode* FalseVal) {
  if (IsScalar32Or64(ResultSize) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(ResultSize);
    auto TryFoldChoice = [&](Ref Chosen) -> Ref {
      uint64_t CV {};
      if (TryGetConstNoPad(Chosen, CV)) {
        return EmitFoldedConstant(CV & Mask);
      }
      if (CanReturnExisting(ResultSize, Chosen)) {
        return Chosen;
      }
      if (ResultSize == OpSize::i32Bit && Chosen && Chosen != InvalidNode) {
        const auto Op = Chosen->Op(DualListData.DataBegin())->Op;
        if (Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET && Op != OP_PATCHABLEGUESTDATA) {
          return _Bfe(OpSize::i32Bit, 32, 0, Chosen).Node;
        }
      }
      return nullptr;
    };

    uint64_t CT {}, CF {};
    const bool HasCT = TryGetConstNoPad(TrueVal, CT);
    const bool HasCF = TryGetConstNoPad(FalseVal, CF);

    if (TrueVal == FalseVal || (HasCT && HasCF && (CT & Mask) == (CF & Mask))) {
      if (Ref Folded = TryFoldChoice(TrueVal)) {
        return WrapFolded<IROp_Select>(Folded);
      }
    }

    if (IsScalar32Or64(CompareSize)) {
      uint64_t C1 {}, C2 {};
      const bool HasC1 = TryGetConstNoPad(Cmp1, C1);
      const bool HasC2 = TryGetConstNoPad(Cmp2, C2);

      if (HasC1 && HasC2) {
        bool Taken = false;
        if (TryEvalIntCond(CompareSize, Cond, C1, C2, Taken)) {
          if (Ref Folded = TryFoldChoice(Taken ? TrueVal : FalseVal)) {
            return WrapFolded<IROp_Select>(Folded);
          }
        }
      } else if (Cmp1 == Cmp2 && Cmp1 && Cmp1 != InvalidNode) {
        const auto RC = WalkFindRegClass(Cmp1);
        if (RC == RegClass::GPR || RC == RegClass::GPRFixed) {
          bool Taken = false;
          if (TryEvalIntCond(CompareSize, Cond, 0, 0, Taken)) {
            if (Ref Folded = TryFoldChoice(Taken ? TrueVal : FalseVal)) {
              return WrapFolded<IROp_Select>(Folded);
            }
          }
        }
      } else if (IsValueConstantNoPad(Cmp1, C1) && !HasC2 && ARMEmitter::IsImmAddSub(C1) && Cmp2 && Cmp2 != InvalidNode) {
        const auto RC = WalkFindRegClass(Cmp2);
        CondClass SwappedCond {};
        if ((RC == RegClass::GPR || RC == RegClass::GPRFixed) && TrySwapIntCond(Cond, SwappedCond)) {
          std::swap(Cmp1, Cmp2);
          Cond = SwappedCond;
        }
      }
    }

    // Inline special {0, 1, AllOnes} select arms so EmitSelectFromNZCV uses csel/csinc/csinv/cset/csetm
    // with xzr instead of materializing a constant register, while keeping arbitrary constants as
    // OP_CONSTANT so LICM can still hoist them out of loops.
    uint64_t ConstT {}, ConstF {};
    const bool TrueIsPoolConst = IsValueConstantNoPad(TrueVal, ConstT);
    const bool FalseIsPoolConst = IsValueConstantNoPad(FalseVal, ConstF);
    const bool TrueSpecial = TrueIsPoolConst && IsSpecialSelectConst(ConstT, Mask);
    const bool FalseSpecial = FalseIsPoolConst && IsSpecialSelectConst(ConstF, Mask);
    if (TrueSpecial && FalseSpecial) {
      if ((ConstT & Mask) == 0 || (ConstF & Mask) == 0) {
        TrueVal = _InlineConstant(ConstT & Mask);
        FalseVal = _InlineConstant(ConstF & Mask);
      } else {
        FalseVal = _InlineConstant(ConstF & Mask);
      }
    } else if (TrueSpecial) {
      TrueVal = _InlineConstant(ConstT & Mask);
    } else if (FalseSpecial) {
      FalseVal = _InlineConstant(ConstF & Mask);
    }
  }
  return IREmitterBase::_Select(ResultSize, CompareSize, Cond, Cmp1, Cmp2, TrueVal, FalseVal);
}

IREmitter::IRPair<IROp_NZCVSelect>
IREmitter::_NZCVSelect(FEXCore::IR::OpSize ResultSize, CondClass Cond, OrderedNode* TrueVal, OrderedNode* FalseVal) {
  if (IsScalar32Or64(ResultSize) && IsAppendingInCurrentBlock()) {
    const uint64_t Mask = ScalarSizeMask(ResultSize);
    uint64_t CT {}, CF {};
    const bool HasCT = TryGetConstNoPad(TrueVal, CT);
    const bool HasCF = TryGetConstNoPad(FalseVal, CF);

    if (TrueVal == FalseVal || (HasCT && HasCF && (CT & Mask) == (CF & Mask))) {
      if (HasCT) {
        return WrapFolded<IROp_NZCVSelect>(EmitFoldedConstant(CT & Mask));
      }
      if (CanReturnExisting(ResultSize, TrueVal)) {
        return WrapFolded<IROp_NZCVSelect>(TrueVal);
      }
      if (ResultSize == OpSize::i32Bit && TrueVal && TrueVal != InvalidNode) {
        const auto Op = TrueVal->Op(DualListData.DataBegin())->Op;
        if (Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET && Op != OP_PATCHABLEGUESTDATA) {
          return WrapFolded<IROp_NZCVSelect>(_Bfe(OpSize::i32Bit, 32, 0, TrueVal).Node);
        }
      }
    }

    uint64_t ConstT {}, ConstF {};
    const bool TrueIsPoolConst = IsValueConstantNoPad(TrueVal, ConstT);
    const bool FalseIsPoolConst = IsValueConstantNoPad(FalseVal, ConstF);
    const bool TrueSpecial = TrueIsPoolConst && IsSpecialSelectConst(ConstT, Mask);
    const bool FalseSpecial = FalseIsPoolConst && IsSpecialSelectConst(ConstF, Mask);
    if (TrueSpecial && FalseSpecial) {
      if ((ConstT & Mask) == 0 || (ConstF & Mask) == 0) {
        TrueVal = _InlineConstant(ConstT & Mask);
        FalseVal = _InlineConstant(ConstF & Mask);
      } else {
        FalseVal = _InlineConstant(ConstF & Mask);
      }
    } else if (TrueSpecial) {
      TrueVal = _InlineConstant(ConstT & Mask);
    } else if (FalseSpecial) {
      FalseVal = _InlineConstant(ConstF & Mask);
    }
  }
  return IREmitterBase::_NZCVSelect(ResultSize, Cond, TrueVal, FalseVal);
}

} // namespace FEXCore::IR
