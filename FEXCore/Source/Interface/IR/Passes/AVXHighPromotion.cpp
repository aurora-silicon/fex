// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
desc: Keeps the upper halves of YMM registers in host registers across loops and removes their redundant context stores
$end_info$
*/

#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/RegisterAllocationData.h"

#include <FEXCore/Core/CoreState.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>

// Without 256-bit SVE a guest YMM register is split: the lower half has a static host register, the upper half lives in
// CPUState::avx_high. The dispatcher only caches the upper half inside a block, so every loop iteration loads the upper halves
// it reads and stores the ones it wrote. An accumulator then goes through memory on every iteration, and scalar VEX code stores
// a zero for each destination register because VEX.128 clears the upper half.
//
// This pass works on whole multiblocks, in three steps:
// 1. Remove stores of zero to upper halves that already are zero on every path.
// 2. Remove stores to upper halves that every path overwrites before anything reads them.
// 3. For each loop, move the remaining accesses to host registers ("pinned" registers) which hold the upper halves for as long
//    as the loop runs. New blocks on the edges into the loop load them, and new blocks on the edges out of it store the ones the
//    loop wrote. Upper halves that a loop only ever clears are cleared once on the way in instead.
//
// The context stays authoritative outside of the loops, at every exit from the multiblock, and at every operation that can look
// at or replace the guest state. While the host is inside a loop, the code block's metadata says which host register holds which
// upper half, so state reconstruction can spill them (see JITPinnedVectorRange).
namespace FEXCore::IR {
namespace {
  constexpr uint32_t HighBegin = offsetof(Core::CPUState, avx_high);
  constexpr uint32_t HighSize = sizeof(Core::CPUState::avx_high[0]);
  constexpr uint32_t NumSlots = sizeof(Core::CPUState::avx_high) / HighSize;
  constexpr uint32_t HighEnd = HighBegin + sizeof(Core::CPUState::avx_high);

  static_assert(HighSize == 16 && NumSlots == 16);

  // One bit per upper half.
  using SlotMask = uint16_t;
  constexpr SlotMask AllSlots = 0xFFFF;

  constexpr uint32_t NoBlock = ~0U;

  constexpr uint32_t SlotOffset(uint32_t Slot) {
    return HighBegin + Slot * HighSize;
  }

  template<typename F>
  void ForEachSlot(SlotMask Mask, F&& Func) {
    for (uint32_t Bits = Mask; Bits != 0; Bits &= Bits - 1) {
      Func(static_cast<uint32_t>(std::countr_zero(Bits)));
    }
  }

  // What a single operation does to the upper halves.
  struct Access {
    SlotMask Read {};
    SlotMask Write {};
    // The part of Write that stores zero.
    SlotMask Zero {};
    // The operation can read or replace all of the guest state, or doesn't preserve the dynamic host registers.
    bool Barrier {};
  };

  // An operation that accesses upper halves or is a barrier.
  struct Record {
    Ref Node {};
    IROp_Header* IROp {};
    Access Acc {};

    // The pass removes operations while it goes.
    bool Exists() const {
      return Node && IROp->Op != OP_DUMMY;
    }
  };

  struct BlockInfo {
    Ref Node {};
    IROp_CodeBlock* Op {};
    Ref Terminator {};

    std::array<uint32_t, 2> Succ {NoBlock, NoBlock};

    // Its part of AVXHighPromotion::Records.
    uint32_t FirstRecord {};
    uint32_t NumRecords {};

    SlotMask Read {};
    SlotMask Write {};
    SlotMask NonZeroWrite {};
    // Accessed by something other than a ContextClear.
    SlotMask Direct {};
    bool Barrier {};

    // Dataflow. ZeroIn: the upper half is zero on every path to this block. DeadIn: every path from the start of this block
    // overwrites the upper half before reading it.
    SlotMask ZeroKeep {AllSlots}, ZeroGen {}, ZeroIn {};
    SlotMask DeadKeep {AllSlots}, DeadGen {}, DeadIn {}, DeadOut {};

    // Loop detection.
    uint32_t Scope {};
    uint32_t Loop {};
    uint32_t Index {};
    uint32_t LowLink {};
    bool OnStack {};
  };
} // namespace

class AVXHighPromotion final : public Pass {
public:
  void Run(IREmitter* IREmit) override;

private:
  IREmitter* IREmit {};
  IRListView* IR {};

  // Indexed by IROp_CodeBlock::ID.
  fextl::vector<BlockInfo> Blocks;
  // Block IDs in layout order.
  fextl::vector<uint32_t> Layout;
  // Few of the operations matter here, so they are only looked for once.
  fextl::vector<Record> Records;
  // Values that may have lost their last use.
  fextl::vector<Ref> MaybeUnused;
  fextl::vector<uint8_t> LiveValues;

  uint32_t LastScope {};
  uint32_t LastLoop {};

  struct Frame {
    uint32_t Block;
    uint32_t NextSucc;
  };
  fextl::vector<Frame> DFSStack;
  fextl::vector<uint32_t> SCCStack;

  static bool IsZero(const IROp_Header* Op) {
    switch (Op->Op) {
    case OP_LOADNAMEDVECTORCONSTANT: return Op->C<IROp_LoadNamedVectorConstant>()->Constant == IR::NamedVectorConstant::NAMED_VECTOR_ZERO;
    case OP_INLINECONSTANT: return Op->C<IROp_InlineConstant>()->Constant == 0;
    case OP_CONSTANT: return Op->C<IROp_Constant>()->Constant == 0;
    default: return false;
    }
  }

  Access Decode(const IROp_Header* IROp) const;
  void AddBlock(Ref Node);
  void Summarize(BlockInfo& Block);
  void SummarizeAll();

  std::span<Record> RecordsOf(const BlockInfo& Block) {
    return {Records.data() + Block.FirstRecord, Block.NumRecords};
  }

  Ref EmitZero() {
    return IREmit->_LoadNamedVectorConstant(OpSize::i128Bit, IR::NamedVectorConstant::NAMED_VECTOR_ZERO);
  }
  Ref EmitStore(uint32_t Slot, Ref Value);
  void EmitZeroStores(SlotMask Slots);
  void EmitStoreToPin(uint32_t Pin, Ref Value);
  void ReplaceLoad(Record& Rec, Ref Value);
  Ref StoredValue(const Record& Rec, uint32_t Slot) const;
  void RemoveStore(Record& Rec);
  void DropWrites(Record& Rec, SlotMask Drop);
  void RemoveUnusedValues();

  void RemoveRedundantZeroes();
  void RemoveDeadStores();

  void FindLoops(const fextl::vector<uint32_t>& Scope, fextl::vector<fextl::vector<uint32_t>>& Loops);
  uint32_t MaxPressure(const fextl::vector<uint32_t>& Loop);

  struct LoopPins {
    uint32_t Count {};
    std::array<uint8_t, MaxPinnedFPRs> Slot {};
    SlotMask Slots {};
  };
  // Returns the blocks to look for inner loops in, if this loop as a whole needs too many registers.
  fextl::vector<uint32_t> PromoteLoop(const fextl::vector<uint32_t>& Loop);
  void AddLoopEntry(uint32_t Header, SlotMask Clear, const LoopPins& Pins);
  void AddLoopExits(const fextl::vector<uint32_t>& Loop, const LoopPins& Pins, SlotMask Dirty);
  uint32_t CreateBlock(const LoopPins& Pins);
  void RetargetEdge(uint32_t From, uint32_t Edge, uint32_t To);

  bool InLoop(uint32_t Block) const {
    return Blocks[Block].Loop == LastLoop;
  }
};

Access AVXHighPromotion::Decode(const IROp_Header* IROp) const {
  // Which upper halves a context access covers. Anything that isn't made of whole upper halves is left alone.
  const auto Slots = [](uint32_t Offset, uint32_t Size, SlotMask* Mask) -> bool {
    if (Offset >= HighEnd || Offset + Size <= HighBegin) {
      *Mask = 0;
      return true;
    }
    if (Offset < HighBegin || Offset + Size > HighEnd || (Offset - HighBegin) % HighSize != 0 || Size % HighSize != 0) {
      return false;
    }
    *Mask = static_cast<SlotMask>(((1U << (Size / HighSize)) - 1) << ((Offset - HighBegin) / HighSize));
    return true;
  };

  Access Acc {};
  switch (IROp->Op) {
  case OP_LOADCONTEXT: Acc.Barrier = !Slots(IROp->C<IROp_LoadContext>()->Offset, OpSizeToSize(IROp->Size), &Acc.Read); break;
  case OP_LOADCONTEXTPAIR: {
    // Only used to save all of the AVX state.
    SlotMask Mask {};
    Acc.Barrier = !Slots(IROp->C<IROp_LoadContextPair>()->Offset, OpSizeToSize(IROp->Size) * 2, &Mask) || Mask != 0;
    break;
  }
  case OP_STORECONTEXT: {
    const auto* Op = IROp->C<IROp_StoreContext>();
    Acc.Barrier = !Slots(Op->Offset, OpSizeToSize(IROp->Size), &Acc.Write);
    if (Acc.Write && IsZero(IR->GetOp<IROp_Header>(Op->Value))) {
      Acc.Zero = Acc.Write;
    }
    break;
  }
  case OP_STORECONTEXTPAIR: {
    const auto* Op = IROp->C<IROp_StoreContextPair>();
    Acc.Barrier = !Slots(Op->Offset, OpSizeToSize(IROp->Size) * 2, &Acc.Write);
    if (Acc.Write) {
      const bool Zero1 = IsZero(IR->GetOp<IROp_Header>(Op->Value1));
      const bool Zero2 = IsZero(IR->GetOp<IROp_Header>(Op->Value2));
      if (IROp->Size == OpSize::i128Bit) {
        const SlotMask Low = Acc.Write & -Acc.Write;
        Acc.Zero = (Zero1 ? Low : 0) | (Zero2 ? (Acc.Write & ~Low) : 0);
      } else if (Zero1 && Zero2) {
        Acc.Zero = Acc.Write;
      } else {
        Acc.Barrier = true;
      }
    }
    break;
  }
  case OP_CONTEXTCLEAR: {
    const auto* Op = IROp->C<IROp_ContextClear>();
    Acc.Barrier = !Slots(Op->Offset, Op->Size, &Acc.Write);
    Acc.Zero = Acc.Write;
    break;
  }
  case OP_LOADCONTEXTINDEXED:
  case OP_STORECONTEXTINDEXED: {
    // Used for the x87 stack, which isn't near the upper halves.
    const uint32_t Offset =
      IROp->Op == OP_LOADCONTEXTINDEXED ? IROp->C<IROp_LoadContextIndexed>()->BaseOffset : IROp->C<IROp_StoreContextIndexed>()->BaseOffset;
    Acc.Barrier = Offset >= HighBegin && Offset < HighEnd;
    break;
  }

  // These leave the JIT, or run code that can look at the guest state.
  case OP_EXITFUNCTION:
  case OP_SYSCALL:
  case OP_THUNK:
  case OP_BREAK:
  case OP_CALLBACKRETURN:
  case OP_THREADREMOVECODEENTRY:
  case OP_CPUID:
  case OP_XGETBV:
  case OP_RDRAND:
  case OP_PROCESSORID:
  case OP_MONOBACKPATCHERWRITE:
  case OP_PRINT:
  case OP_PRINTMSG: Acc.Barrier = true; break;
  default: break;
  }

  if (Acc.Barrier) {
    return {.Barrier = true};
  }
  return Acc;
}

void AVXHighPromotion::AddBlock(Ref Node) {
  auto* Op = IR->GetOp<IROp_CodeBlock>(Node);
  LOGMAN_THROW_A_FMT(Op->ID < Blocks.size(), "Block ID out of range");

  auto& Block = Blocks[Op->ID];
  Block = {.Node = Node, .Op = Op};

  auto Last = IR->at(Op->Last);
  --Last;
  auto [Terminator, TermOp] = Last();
  Block.Terminator = Terminator;

  if (TermOp->Op == OP_JUMP) {
    Block.Succ[0] = IR->GetOp<IROp_CodeBlock>(TermOp->C<IROp_Jump>()->TargetBlock)->ID;
  } else if (TermOp->Op == OP_CONDJUMP) {
    // The JIT falls through to the false block.
    Block.Succ[0] = IR->GetOp<IROp_CodeBlock>(TermOp->C<IROp_CondJump>()->FalseBlock)->ID;
    Block.Succ[1] = IR->GetOp<IROp_CodeBlock>(TermOp->C<IROp_CondJump>()->TrueBlock)->ID;
  }

  Block.FirstRecord = Records.size();
  for (auto It = IR->at(Op->Begin), End = IR->at(Op->Last); It != End; ++It) {
    auto [CodeNode, IROp] = It();
    if (const auto Acc = Decode(IROp); Acc.Barrier || Acc.Read || Acc.Write) {
      Records.push_back({CodeNode, IROp, Acc});
    }
  }
  Block.NumRecords = Records.size() - Block.FirstRecord;
}

void AVXHighPromotion::Summarize(BlockInfo& Block) {
  Block.Read = Block.Write = Block.NonZeroWrite = Block.Direct = 0;
  Block.Barrier = false;
  Block.ZeroKeep = Block.DeadKeep = AllSlots;
  Block.ZeroGen = Block.DeadGen = 0;

  SlotMask Seen {};
  for (const auto& Rec : RecordsOf(Block)) {
    if (!Rec.Exists()) {
      continue;
    }

    const auto& Acc = Rec.Acc;
    if (Acc.Barrier) {
      Block.Barrier = true;
      Block.ZeroKeep = Block.ZeroGen = 0;
      Block.DeadKeep &= Seen;
      Seen = AllSlots;
      continue;
    }

    Block.Read |= Acc.Read;
    Block.Write |= Acc.Write;
    Block.NonZeroWrite |= Acc.Write & ~Acc.Zero;
    if (Rec.IROp->Op != OP_CONTEXTCLEAR) {
      Block.Direct |= Acc.Read | Acc.Write;
    }

    Block.ZeroKeep &= ~Acc.Write;
    Block.ZeroGen = (Block.ZeroGen & ~Acc.Write) | Acc.Zero;

    Block.DeadGen |= Acc.Write & ~Seen;
    Block.DeadKeep &= ~((Acc.Read | Acc.Write) & ~Seen);
    Seen |= Acc.Read | Acc.Write;
  }
}

void AVXHighPromotion::SummarizeAll() {
  for (const uint32_t ID : Layout) {
    if (Blocks[ID].NumRecords) {
      Summarize(Blocks[ID]);
    }
  }
}

Ref AVXHighPromotion::EmitStore(uint32_t Slot, Ref Value) {
  if (!IsZero(IREmit->GetOpHeader(IREmit->WrapNode(Value)))) {
    return IREmit->_StoreContextFPR(OpSize::i128Bit, Value, SlotOffset(Slot));
  }

  // Zero doesn't need a vector register. Inline constants don't have a register class, so the operation is created with a
  // regular constant first.
  Ref Zero = IREmit->_Constant(0);
  Ref Store = IREmit->_StoreContextPair(OpSize::i64Bit, RegClass::GPR, Zero, Zero, SlotOffset(Slot));
  Ref InlineZero = IREmit->_InlineConstant(0);
  IREmit->ReplaceNodeArgument(Store, 0, InlineZero);
  IREmit->ReplaceNodeArgument(Store, 1, InlineZero);
  IREmit->Remove(Zero);
  return Store;
}

void AVXHighPromotion::EmitZeroStores(SlotMask Slots) {
  Ref Zero {};
  while (Slots) {
    const uint32_t Slot = std::countr_zero(Slots);
    if (Slots & (2U << Slot)) {
      if (!Zero) {
        Zero = EmitZero();
      }
      IREmit->_StoreContextPair(OpSize::i128Bit, RegClass::FPR, Zero, Zero, SlotOffset(Slot));
      Slots &= ~(3U << Slot);
    } else {
      Ref Single = EmitZero();
      EmitStore(Slot, Single);
      MaybeUnused.push_back(Single);
      Slots &= ~(1U << Slot);
    }
  }
}

void AVXHighPromotion::EmitStoreToPin(uint32_t Pin, Ref Value) {
  Ref Store = IREmit->_StoreRegister(Value, OpSize::i128Bit);
  Store->Reg = PhysicalRegister(RegClass::FPRFixed, PinnedFPRBase + Pin).Raw;
}

void AVXHighPromotion::ReplaceLoad(Record& Rec, Ref Value) {
  if (Rec.Node->GetUses() != 0) {
    IREmit->ReplaceUsesWithAfter(Rec.Node, Value, Rec.Node);
  }
  IREmit->Remove(Rec.Node);
  Rec = {};
}

// The value a store writes to one of the upper halves it covers.
Ref AVXHighPromotion::StoredValue(const Record& Rec, uint32_t Slot) const {
  if (Rec.IROp->Op == OP_STORECONTEXT) {
    return IR->GetNode(Rec.IROp->C<IROp_StoreContext>()->Value);
  }
  const auto* Op = Rec.IROp->C<IROp_StoreContextPair>();
  return IR->GetNode(static_cast<uint32_t>(std::countr_zero(Rec.Acc.Write)) == Slot ? Op->Value1 : Op->Value2);
}

void AVXHighPromotion::RemoveStore(Record& Rec) {
  const uint8_t NumArgs = IR::GetArgs(Rec.IROp->Op);
  for (uint8_t i = 0; i < NumArgs; ++i) {
    MaybeUnused.push_back(IR->GetNode(Rec.IROp->Args[i]));
  }
  IREmit->Remove(Rec.Node);
  Rec = {};
}

// Removes the given upper halves from what a store writes.
void AVXHighPromotion::DropWrites(Record& Rec, SlotMask Drop) {
  const SlotMask Remaining = Rec.Acc.Write & ~Drop;
  if (Remaining == Rec.Acc.Write) {
    return;
  }

  if (!Remaining) {
    RemoveStore(Rec);
    return;
  }

  if (Rec.IROp->Op == OP_CONTEXTCLEAR) {
    // Clearing all of them is as cheap as clearing some of them.
    return;
  }

  // This is a pair, so one of the two is left.
  const uint32_t Slot = std::countr_zero(Remaining);
  LOGMAN_THROW_A_FMT(std::has_single_bit(Remaining), "Unexpected store");
  IREmit->SetWriteCursorBefore(Rec.Node);
  Ref Store = EmitStore(Slot, StoredValue(Rec, Slot));
  const Access Acc {.Write = Remaining, .Zero = static_cast<SlotMask>(Rec.Acc.Zero & Remaining)};
  RemoveStore(Rec);
  Rec = {Store, IR->GetOp<IROp_Header>(Store), Acc};
}

void AVXHighPromotion::RemoveUnusedValues() {
  while (!MaybeUnused.empty()) {
    Ref Node = MaybeUnused.back();
    MaybeUnused.pop_back();

    const auto* IROp = IR->GetOp<IROp_Header>(Node);
    if (Node->GetUses() != 0 || !GetHasDest(IROp->Op) || IR::HasSideEffects(IROp->Op) || IROp->Op == OP_DUMMY) {
      continue;
    }

    const uint8_t NumArgs = IR::GetArgs(IROp->Op);
    for (uint8_t i = 0; i < NumArgs; ++i) {
      if (!IROp->Args[i].IsInvalid()) {
        MaybeUnused.push_back(IR->GetNode(IROp->Args[i]));
      }
    }
    IREmit->Remove(Node);
    // It can be in the list more than once, and have a record.
    IR->GetOp<IROp_Header>(Node)->Op = OP_DUMMY;
  }
}

void AVXHighPromotion::RemoveRedundantZeroes() {
  for (const uint32_t ID : Layout) {
    Blocks[ID].ZeroIn = Blocks[ID].Op->EntryPoint ? 0 : AllSlots;
  }
  Blocks[Layout.front()].ZeroIn = 0;

  // Greatest fixed point, so a loop doesn't lose what is true before and at the end of it.
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (const uint32_t ID : Layout) {
      const auto& Block = Blocks[ID];
      const SlotMask Out = (Block.ZeroIn & Block.ZeroKeep) | Block.ZeroGen;
      for (const uint32_t Succ : Block.Succ) {
        if (Succ != NoBlock && (Blocks[Succ].ZeroIn & ~Out)) {
          Blocks[Succ].ZeroIn &= Out;
          Changed = true;
        }
      }
    }
  }

  for (const uint32_t ID : Layout) {
    SlotMask Zero = Blocks[ID].ZeroIn;
    for (auto& Rec : RecordsOf(Blocks[ID])) {
      const auto Acc = Rec.Acc;
      if (Acc.Barrier) {
        Zero = 0;
      } else if (Acc.Read & Zero) {
        IREmit->SetWriteCursorBefore(Rec.Node);
        ReplaceLoad(Rec, EmitZero());
      } else if (Acc.Write) {
        DropWrites(Rec, Acc.Zero & Zero);
        Zero = (Zero & ~Acc.Write) | Acc.Zero;
      }
    }
  }
}

void AVXHighPromotion::RemoveDeadStores() {
  for (const uint32_t ID : Layout) {
    Blocks[ID].DeadIn = AllSlots;
  }

  for (bool Changed = true; Changed;) {
    Changed = false;
    for (auto It = Layout.rbegin(); It != Layout.rend(); ++It) {
      auto& Block = Blocks[*It];
      // Everything is live when leaving the multiblock.
      SlotMask Out = Block.Succ[0] == NoBlock ? 0 : AllSlots;
      for (const uint32_t Succ : Block.Succ) {
        if (Succ != NoBlock) {
          Out &= Blocks[Succ].DeadIn;
        }
      }

      const SlotMask In = (Out & Block.DeadKeep) | Block.DeadGen;
      Changed |= In != Block.DeadIn;
      Block.DeadOut = Out;
      Block.DeadIn = In;
    }
  }

  for (const uint32_t ID : Layout) {
    SlotMask Dead = Blocks[ID].DeadOut;
    const auto BlockRecords = RecordsOf(Blocks[ID]);
    for (auto It = BlockRecords.rbegin(); It != BlockRecords.rend(); ++It) {
      if (!It->Exists()) {
        continue;
      }

      const auto Acc = It->Acc;
      if (Acc.Barrier) {
        Dead = 0;
      } else if (Acc.Write) {
        DropWrites(*It, Dead);
        Dead |= Acc.Write;
      } else {
        Dead &= ~Acc.Read;
      }
    }
  }
}

// Finds the outermost loops made only of the given blocks. These are the strongly connected components of their graph, so this
// also handles loops with more than one entry.
void AVXHighPromotion::FindLoops(const fextl::vector<uint32_t>& Scope, fextl::vector<fextl::vector<uint32_t>>& Loops) {
  const uint32_t ScopeID = ++LastScope;
  for (const uint32_t ID : Scope) {
    Blocks[ID].Scope = ScopeID;
    Blocks[ID].Index = 0;
  }

  uint32_t NextIndex = 1;
  const auto Visit = [&](uint32_t ID) {
    Blocks[ID].Index = Blocks[ID].LowLink = NextIndex++;
    Blocks[ID].OnStack = true;
    SCCStack.push_back(ID);
    DFSStack.push_back({ID, 0});
  };

  for (const uint32_t Root : Scope) {
    if (Blocks[Root].Index != 0) {
      continue;
    }

    Visit(Root);
    while (!DFSStack.empty()) {
      const uint32_t ID = DFSStack.back().Block;
      auto& Block = Blocks[ID];

      if (DFSStack.back().NextSucc < Block.Succ.size()) {
        const uint32_t Succ = Block.Succ[DFSStack.back().NextSucc++];
        if (Succ == NoBlock || Blocks[Succ].Scope != ScopeID) {
          continue;
        }
        if (Blocks[Succ].Index == 0) {
          Visit(Succ);
        } else if (Blocks[Succ].OnStack) {
          Block.LowLink = std::min(Block.LowLink, Blocks[Succ].Index);
        }
        continue;
      }

      DFSStack.pop_back();
      if (!DFSStack.empty()) {
        auto& Parent = Blocks[DFSStack.back().Block];
        Parent.LowLink = std::min(Parent.LowLink, Block.LowLink);
      }

      if (Block.LowLink == Block.Index) {
        const auto First = std::find(SCCStack.rbegin(), SCCStack.rend(), ID).base() - 1;
        for (auto It = First; It != SCCStack.end(); ++It) {
          Blocks[*It].OnStack = false;
        }
        if (SCCStack.end() - First > 1 || Block.Succ[0] == ID || Block.Succ[1] == ID) {
          Loops.emplace_back(First, SCCStack.end());
        }
        SCCStack.erase(First, SCCStack.end());
      }
    }
  }
}

// The most dynamic FPRs a loop needs at the same time, not counting values that end up in a static or pinned register.
uint32_t AVXHighPromotion::MaxPressure(const fextl::vector<uint32_t>& Loop) {
  // Every value dies in the block that made it, so this is all zero again after each block.
  LiveValues.resize(std::max<size_t>(LiveValues.size(), IREmit->ViewIR().GetSSACount()), 0);

  const auto NeedsRegister = [&](Ref Node) {
    const auto* IROp = IR->GetOp<IROp_Header>(Node);
    if (!GetHasDest(IROp->Op) || IROp->Op == OP_LOADREGISTER || IROp->Op == OP_INLINECONSTANT || IROp->Op == OP_INLINEENTRYPOINTOFFSET) {
      return false;
    }
    if (IROp->Op == OP_LOADCONTEXT && Decode(IROp).Read) {
      return false;
    }
    return IREmit->WalkFindRegClass(Node) == RegClass::FPR;
  };

  uint32_t Max {};
  for (const uint32_t ID : Loop) {
    const auto& Block = Blocks[ID];
    uint32_t Live {};
    auto It = IR->at(Block.Op->Last);
    const auto Begin = IR->at(Block.Op->Begin);
    while (It != Begin) {
      auto [Node, IROp] = It();
      --It;

      const uint32_t NodeID = IR->GetID(Node).Value;
      if (LiveValues[NodeID]) {
        LiveValues[NodeID] = 0;
        --Live;
      }

      // The register allocator puts a stored value in its destination from the start.
      if (IROp->Op == OP_STOREREGISTER || Decode(IROp).Write) {
        continue;
      }

      const uint8_t NumArgs = IR::GetRAArgs(IROp->Op);
      for (uint8_t i = 0; i < NumArgs; ++i) {
        if (IROp->Args[i].IsInvalid()) {
          continue;
        }
        const uint32_t ArgID = IROp->Args[i].ID().Value;
        if (!LiveValues[ArgID] && NeedsRegister(IR->GetNode(IROp->Args[i]))) {
          LiveValues[ArgID] = 1;
          Max = std::max(Max, ++Live);
        }
      }
    }
  }
  return Max;
}

// Creates a block that isn't linked in to the list of blocks yet. Its predecessors and terminator are up to the caller.
uint32_t AVXHighPromotion::CreateBlock(const LoopPins& Pins) {
  auto Block = IREmit->CreateCodeNode();
  // The register allocator can't use the pinned registers here, but the context is what holds the guest state.
  Block.first->NumPinnedFPRs = Pins.Count;

  const uint32_t ID = Block.first->ID;
  LOGMAN_THROW_A_FMT(ID == Blocks.size(), "Block IDs must be dense");
  Blocks.push_back({.Node = Block, .Op = Block.first});

  IREmit->SetWriteCursor(IR->GetNode(Block.first->Begin));
  return ID;
}

// Edge is an index in to BlockInfo::Succ.
void AVXHighPromotion::RetargetEdge(uint32_t From, uint32_t Edge, uint32_t To) {
  auto* TermOp = IR->GetOp<IROp_Header>(Blocks[From].Terminator);
  if (TermOp->Op == OP_JUMP) {
    IREmit->SetJumpTarget(TermOp->CW<IROp_Jump>(), Blocks[To].Node);
  } else if (Edge == 0) {
    IREmit->SetFalseJumpTarget(TermOp->CW<IROp_CondJump>(), Blocks[To].Node);
  } else {
    IREmit->SetTrueJumpTarget(TermOp->CW<IROp_CondJump>(), Blocks[To].Node);
  }
  Blocks[From].Succ[Edge] = To;
}

// Routes every edge from outside of the loop to Header through a new block that prepares the upper halves.
void AVXHighPromotion::AddLoopEntry(uint32_t Header, SlotMask Clear, const LoopPins& Pins) {
  const uint32_t Entry = CreateBlock(Pins);

  EmitZeroStores(Clear);

  // The loads are next to each other for the register allocator to merge them in pairs.
  std::array<Ref, MaxPinnedFPRs> Values {};
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    Values[Pin] = IREmit->_LoadContextFPR(OpSize::i128Bit, SlotOffset(Pins.Slot[Pin]));
  }
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    EmitStoreToPin(Pin, Values[Pin]);
  }
  auto Jump = IREmit->_Jump();
  IREmit->SetJumpTarget(Jump, Blocks[Header].Node);
  Blocks[Entry].Terminator = Jump;
  Blocks[Entry].Succ[0] = Header;
  Blocks[Entry].DeadIn = Blocks[Entry].DeadOut = Blocks[Header].DeadIn;

  auto* HeaderOp = Blocks[Header].Op;
  auto* EntryOp = Blocks[Entry].Op;
  const bool WasEntryPoint = HeaderOp->EntryPoint;

  // The new block takes the place of the header for everything outside of the loop. It also starts at a guest instruction, so
  // that an outer loop around it still gets its interrupt check.
  EntryOp->EntryPoint = WasEntryPoint;
  EntryOp->GuestEntryOffset = HeaderOp->GuestEntryOffset;
  EntryOp->StartsInstruction = HeaderOp->StartsInstruction || WasEntryPoint;
  HeaderOp->StartsInstruction = EntryOp->StartsInstruction;
  HeaderOp->EntryPoint = false;

  uint32_t JumpPred = NoBlock;
  for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
    auto& Block = Blocks[ID];
    if (!Block.Node || ID == Entry) {
      continue;
    }

    if (WasEntryPoint) {
      const auto* TermOp = IR->GetOp<IROp_Header>(Block.Terminator);
      if (TermOp->Op == OP_EXITFUNCTION && IR->GetNode(TermOp->C<IROp_ExitFunction>()->CallReturnBlock) == Blocks[Header].Node) {
        IREmit->ReplaceNodeArgument(Block.Terminator, IROp_ExitFunction::CallReturnBlock_Index, Blocks[Entry].Node);
      }
    }

    if (InLoop(ID)) {
      continue;
    }
    for (uint32_t Edge = 0; Edge < Block.Succ.size(); ++Edge) {
      if (Block.Succ[Edge] == Header) {
        if (IR->GetOp<IROp_Header>(Block.Terminator)->Op == OP_JUMP) {
          JumpPred = ID;
        }
        RetargetEdge(ID, Edge, Entry);
      }
    }
  }

  // Place the block right before the header, unless that would separate it from the part of the loop that falls through to it.
  const auto ListBegin = IR->GetListData();
  const auto Previous = Blocks[Header].Node->Header.Previous;
  const uint32_t PreviousID = Previous.IsInvalid() ? NoBlock : IR->GetOp<IROp_CodeBlock>(Previous)->ID;
  if (PreviousID == NoBlock || !InLoop(PreviousID) || Blocks[PreviousID].Succ[0] != Header) {
    Blocks[Header].Node->prepend(ListBegin, Blocks[Entry].Node);
    if (PreviousID == NoBlock) {
      IR->GetHeader()->Blocks = IREmit->WrapNode(Blocks[Entry].Node);
    }
  } else if (JumpPred != NoBlock) {
    IREmit->LinkCodeBlocks(Blocks[JumpPred].Node, Blocks[Entry].Node);
  } else {
    Ref Last = Blocks[Header].Node;
    while (!Last->Header.Next.IsInvalid()) {
      Last = IR->GetNode(Last->Header.Next);
    }
    IREmit->LinkCodeBlocks(Last, Blocks[Entry].Node);
  }
}

// Writes the pinned registers in Dirty back to the context on every edge out of the loop where something can still read them.
void AVXHighPromotion::AddLoopExits(const fextl::vector<uint32_t>& Loop, const LoopPins& Pins, SlotMask Dirty) {
  const auto EmitStores = [&](SlotMask Slots) {
    std::array<Ref, MaxPinnedFPRs> Values {};
    for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
      if (Slots & (1U << Pins.Slot[Pin])) {
        Values[Pin] = IREmit->_LoadRegister(PinnedFPRBase + Pin, RegClass::FPR, OpSize::i128Bit);
      }
    }
    for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
      if (Values[Pin]) {
        IREmit->_StoreContextFPR(OpSize::i128Bit, Values[Pin], SlotOffset(Pins.Slot[Pin]));
      }
    }
  };

  // Target and the block that leads to it.
  fextl::vector<std::pair<uint32_t, uint32_t>> Exits;

  // The fallthrough edges go first because a block there doesn't need an extra branch.
  for (uint32_t Edge = 0; Edge < 2; ++Edge) {
    for (const uint32_t ID : Loop) {
      const uint32_t Target = Blocks[ID].Succ[Edge];
      if (Target == NoBlock || InLoop(Target)) {
        continue;
      }

      const SlotMask Live = Dirty & ~Blocks[Target].DeadIn;
      if (!Live) {
        continue;
      }

      auto Exit = std::find_if(Exits.begin(), Exits.end(), [&](const auto& Entry) { return Entry.first == Target; });
      if (Exit == Exits.end()) {
        const uint32_t NewBlock = CreateBlock(Pins);
        EmitStores(Live);
        auto Jump = IREmit->_Jump();
        IREmit->SetJumpTarget(Jump, Blocks[Target].Node);
        Blocks[NewBlock].Terminator = Jump;
        Blocks[NewBlock].Succ[0] = Target;
        Blocks[NewBlock].DeadIn = Blocks[NewBlock].DeadOut = Blocks[Target].DeadIn;

        Ref After = Blocks[ID].Node;
        if (Edge != 0) {
          while (!After->Header.Next.IsInvalid()) {
            After = IR->GetNode(After->Header.Next);
          }
        }
        IREmit->LinkCodeBlocks(After, Blocks[NewBlock].Node);

        Exits.emplace_back(Target, NewBlock);
        Exit = Exits.end() - 1;
      }
      RetargetEdge(ID, Edge, Exit->second);
    }
  }
}

fextl::vector<uint32_t> AVXHighPromotion::PromoteLoop(const fextl::vector<uint32_t>& Loop) {
  SlotMask Write {}, NonZeroWrite {}, Direct {};
  for (const uint32_t ID : Loop) {
    Write |= Blocks[ID].Write;
    NonZeroWrite |= Blocks[ID].NonZeroWrite;
    Direct |= Blocks[ID].Direct;
  }

  if (!Direct) {
    return {};
  }

  ++LastLoop;
  for (const uint32_t ID : Loop) {
    Blocks[ID].Loop = LastLoop;
  }

  // Where the loop can be entered.
  fextl::vector<uint32_t> Headers;
  SlotMask DeadAtEntry = AllSlots;
  {
    fextl::vector<uint8_t> IsHeader(Blocks.size(), 0);
    for (uint32_t ID = 0; ID < Blocks.size(); ++ID) {
      for (const uint32_t Succ : Blocks[ID].Succ) {
        if (Succ != NoBlock && InLoop(Succ) && !InLoop(ID)) {
          IsHeader[Succ] = 1;
        }
      }
    }
    for (const uint32_t ID : Loop) {
      if (IsHeader[ID] || Blocks[ID].Op->EntryPoint || IR->GetHeader()->Blocks == IREmit->WrapNode(Blocks[ID].Node)) {
        Headers.push_back(ID);
        DeadAtEntry &= Blocks[ID].DeadIn;
      }
    }
  }

  // Upper halves which only ever become zero, and whose previous value nothing in or after the loop needs.
  const SlotMask Clear = Direct & Write & ~NonZeroWrite & DeadAtEntry;
  if (Clear) {
    for (const uint32_t ID : Loop) {
      for (auto& Rec : RecordsOf(Blocks[ID])) {
        if (!Rec.Exists()) {
          continue;
        }
        if (Rec.Acc.Read & Clear) {
          IREmit->SetWriteCursorBefore(Rec.Node);
          ReplaceLoad(Rec, EmitZero());
        } else if (Rec.IROp->Op != OP_CONTEXTCLEAR) {
          DropWrites(Rec, Clear);
        }
      }
      Summarize(Blocks[ID]);
    }
    RemoveUnusedValues();
  }

  // Pick what gets a register.
  struct Candidate {
    uint32_t Weight;
    uint8_t Slot;
  };
  std::array<Candidate, NumSlots> Candidates {};
  uint32_t NumCandidates {};
  ForEachSlot(Direct & ~Clear, [&](uint32_t Slot) {
    // A value that goes around the loop matters most, it makes each iteration wait for a store and load of the previous one.
    const SlotMask Bit = 1U << Slot;
    bool Reads {}, Writes {};
    uint32_t Weight {};
    for (const uint32_t ID : Loop) {
      const auto& Block = Blocks[ID];
      Reads |= (Block.Read & Bit) != 0;
      Writes |= (Block.NonZeroWrite & Bit) != 0;
      Weight += ((Block.Read & Bit) ? 2 : 0) + ((Block.NonZeroWrite & Bit) ? 2 : (Block.Write & Bit) ? 1 : 0);
    }
    Candidates[NumCandidates++] = {Weight * (Reads && Writes ? 2 : 1), static_cast<uint8_t>(Slot)};
  });

  // One register of slack, since the pressure doesn't account for the copies the allocator inserts.
  const uint32_t Reserved = std::max(NumCandidates ? MaxPressure(Loop) + 1 : 0, MinUnpinnedFPRs);
  const uint32_t Budget = std::min<uint32_t>(Reserved < MinDynamicFPRs ? MinDynamicFPRs - Reserved : 0, MaxPinnedFPRs);

  fextl::vector<uint32_t> Inner;
  LoopPins Pins {};
  if (NumCandidates > Budget) {
    // Prefer to give the inner loops all of the registers over keeping some values in registers in the whole loop. Without the
    // headers, only the inner loops are left as cycles.
    for (const uint32_t ID : Loop) {
      if (std::find(Headers.begin(), Headers.end(), ID) == Headers.end()) {
        Inner.push_back(ID);
      }
    }
    fextl::vector<fextl::vector<uint32_t>> InnerLoops;
    FindLoops(Inner, InnerLoops);
    if (std::none_of(InnerLoops.begin(), InnerLoops.end(), [&](const auto& InnerLoop) {
          return std::any_of(InnerLoop.begin(), InnerLoop.end(), [&](uint32_t ID) { return Blocks[ID].Direct != 0; });
        })) {
      Inner.clear();
    }
  }

  if (Inner.empty()) {
    std::stable_sort(Candidates.begin(), Candidates.begin() + NumCandidates, [](const auto& A, const auto& B) { return A.Weight > B.Weight; });
    Pins.Count = std::min(NumCandidates, Budget);
    for (uint32_t i = 0; i < Pins.Count; ++i) {
      Pins.Slot[i] = Candidates[i].Slot;
      Pins.Slots |= 1U << Candidates[i].Slot;
    }
    // Neighbours can be loaded and stored as pairs.
    std::sort(Pins.Slot.begin(), Pins.Slot.begin() + Pins.Count);
  }

  if (!Clear && !Pins.Count) {
    return Inner;
  }

  std::array<uint8_t, NumSlots> PinOfSlot {};
  uint64_t PinnedSlots {};
  for (uint32_t Pin = 0; Pin < Pins.Count; ++Pin) {
    PinOfSlot[Pins.Slot[Pin]] = Pin;
    PinnedSlots |= static_cast<uint64_t>(Pins.Slot[Pin] + 1) << (Pin * 8);
  }

  if (Pins.Count) {
    for (const uint32_t ID : Loop) {
      auto& Block = Blocks[ID];
      Block.Op->NumPinnedFPRs = Pins.Count;
      Block.Op->PinnedFPRSlots = PinnedSlots;

      for (auto& Rec : RecordsOf(Block)) {
        if (!Rec.Exists()) {
          continue;
        }
        if (Rec.Acc.Read & Pins.Slots) {
          IREmit->SetWriteCursorBefore(Rec.Node);
          ReplaceLoad(Rec, IREmit->_LoadRegister(PinnedFPRBase + PinOfSlot[std::countr_zero(Rec.Acc.Read)], RegClass::FPR, OpSize::i128Bit));
        } else if (Rec.Acc.Write & Pins.Slots) {
          IREmit->SetWriteCursorBefore(Rec.Node);
          const bool HasVectorValue = Rec.IROp->Op != OP_CONTEXTCLEAR && Rec.IROp->Size == OpSize::i128Bit;
          ForEachSlot(Rec.Acc.Write & Pins.Slots,
                      [&](uint32_t Slot) { EmitStoreToPin(PinOfSlot[Slot], HasVectorValue ? StoredValue(Rec, Slot) : EmitZero()); });
          DropWrites(Rec, Pins.Slots);
        }
      }
    }
  }

  for (const uint32_t Header : Headers) {
    AddLoopEntry(Header, Clear, Pins);
  }
  if (Pins.Count) {
    AddLoopExits(Loop, Pins, Write & Pins.Slots);
  }

  RemoveUnusedValues();
  for (const uint32_t ID : Loop) {
    Summarize(Blocks[ID]);
  }
  return Inner;
}

void AVXHighPromotion::Run(IREmitter* IREmit_) {
  auto View = IREmit_->ViewIR();
  const auto* Header = View.GetHeader();

  // The dispatcher already takes care of everything inside of a block.
  if (!Header->HasAVXHigh || Header->BlockCount == 0) {
    return;
  }

  FEXCORE_PROFILE_SCOPED("PassManager::AVXHighPromotion");

  IREmit = IREmit_;
  IR = &View;

  Blocks.clear();
  Blocks.resize(Header->BlockCount);
  Layout.clear();
  Records.clear();
  LastScope = LastLoop = 0;

  bool AnyEdge = false;
  for (auto [Node, BlockHeader] : IR->GetBlocks()) {
    AddBlock(Node);
    const uint32_t ID = BlockHeader->C<IROp_CodeBlock>()->ID;
    Layout.push_back(ID);
    AnyEdge |= Blocks[ID].Succ[0] != NoBlock;
  }
  if (!AnyEdge) {
    return;
  }

  SummarizeAll();
  RemoveRedundantZeroes();
  SummarizeAll();
  RemoveDeadStores();
  RemoveUnusedValues();
  SummarizeAll();

  // Loops with a barrier in them don't count as loops, only the parts of them that go around without it do.
  fextl::vector<fextl::vector<uint32_t>> Scopes(1);
  for (const uint32_t ID : Layout) {
    if (!Blocks[ID].Barrier) {
      Scopes.back().push_back(ID);
    }
  }

  fextl::vector<fextl::vector<uint32_t>> Loops;
  while (!Scopes.empty()) {
    const auto Scope = std::move(Scopes.back());
    Scopes.pop_back();

    Loops.clear();
    FindLoops(Scope, Loops);
    for (const auto& Loop : Loops) {
      if (auto Inner = PromoteLoop(Loop); !Inner.empty()) {
        Scopes.emplace_back(std::move(Inner));
      }
    }
  }
}

fextl::unique_ptr<Pass> CreateAVXHighPromotionPass() {
  return fextl::make_unique<AVXHighPromotion>();
}
} // namespace FEXCore::IR
