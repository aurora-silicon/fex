// SPDX-License-Identifier: MIT
/*
$info$
tags: ir|opts
$end_info$
*/

#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "Interface/IR/Passes.h"
#include "Interface/Core/CPUID.h"
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/fextl/vector.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

using namespace FEXCore;

namespace FEXCore::IR {
namespace {
  struct RegisterClassData {
    uint32_t Available;
    uint32_t Count;

    // If bit R of Available is 0, then RegToSSA[R] is the node currently
    // allocated to R. Else, RegToSSA[R] is UNDEFINED, no need to clear this
    // when freeing registers.
    Ref RegToSSA[32];
  };

  IR::RegClass GetRegClassFromNode(const IR::IROp_Header* IROp) {
    const auto Class = IR::GetRegClass(IROp->Op);
    if (Class != IR::RegClass::Complex) {
      return Class;
    }

    // Complex register class handling
    switch (IROp->Op) {
    case IR::OP_LOADCONTEXT: return IROp->C<IR::IROp_LoadContext>()->Class;
    case IR::OP_LOADREGISTER: return IROp->C<IR::IROp_LoadRegister>()->Class;
    case IR::OP_LOADCONTEXTINDEXED: return IROp->C<IR::IROp_LoadContextIndexed>()->Class;
    case IR::OP_LOADMEM:
    case IR::OP_LOADMEMTSO: return IROp->C<IR::IROp_LoadMem>()->Class;
    case IR::OP_FILLREGISTER: return IROp->C<IR::IROp_FillRegister>()->Class;
    default: return IR::RegClass::Invalid;
    }
  }

  constexpr size_t NumSpillSizeBuckets = 6; // i8, i16, i32, i64, i128, i256
  constexpr size_t NumSpillPools = 2 * NumSpillSizeBuckets;
  // Keep small spill frames (<= 256 bytes) zero-aliasing; above that, require
  // >= 2 queued slots so back-to-back spills do not immediately reuse a slot,
  // until approaching ARM64 immediate offset limits (64 * 32 = 2048 bytes).
  constexpr uint32_t MinSpillSlotsBeforeReuse = 8;
  constexpr uint32_t AggressiveSpillReuseThreshold = 64;

  int GetSpillPool(IR::RegClass Class, IR::OpSize Size) {
    int ClassIdx = -1;
    if (Class == IR::RegClass::GPR) {
      ClassIdx = 0;
    } else if (Class == IR::RegClass::FPR) {
      ClassIdx = 1;
    } else {
      return -1;
    }

    int SizeIdx = -1;
    switch (Size) {
    case IR::OpSize::i8Bit: SizeIdx = 0; break;
    case IR::OpSize::i16Bit: SizeIdx = 1; break;
    case IR::OpSize::i32Bit: SizeIdx = 2; break;
    case IR::OpSize::i64Bit: SizeIdx = 3; break;
    case IR::OpSize::i128Bit: SizeIdx = 4; break;
    case IR::OpSize::i256Bit: SizeIdx = 5; break;
    default: return -1;
    }
    return ClassIdx * NumSpillSizeBuckets + SizeIdx;
  }

  struct SpillSlotQueue {
    fextl::vector<uint32_t> Slots;
    size_t Head {};

    bool Empty() const {
      return Head >= Slots.size();
    }
    size_t Size() const {
      return Slots.size() - Head;
    }
    uint32_t PopFront() {
      uint32_t Slot = Slots[Head++];
      if (Head == Slots.size()) {
        Slots.clear();
        Head = 0;
      }
      return Slot;
    }
    void PushBack(uint32_t Slot) {
      if (Head >= 32 && Head * 2 >= Slots.size()) {
        Slots.erase(Slots.begin(), Slots.begin() + Head);
        Head = 0;
      }
      Slots.push_back(Slot);
    }
    void Clear() {
      Slots.clear();
      Head = 0;
    }
  };
} // Anonymous namespace

void RegisterAllocationPass::SetNumPairRegs(uint32_t NumRegs) {
  LOGMAN_THROW_A_FMT((NumRegs % 2) == 0, "Number of pair regs must be even. (Given: {})", NumRegs);
  PairRegs = NumRegs;
}

class ConstrainedRAPass final : public RegisterAllocationPass {
public:
  explicit ConstrainedRAPass(const FEXCore::CPUIDEmu* CPUID)
    : CPUID {CPUID} {}
  void Run(IREmitter* IREmit) override;
  void AddRegisters(IR::RegClass Class, uint32_t RegisterCount) override;
  bool TryPostRAMerge(Ref LastNode, Ref CodeNode, IROp_Header* IROp, bool SameGuestOpcode);
  void SetGenerationsForTest(uint8_t SeenGenVal, uint32_t SpillSlotsGenVal) {
    CurrentSeenGen = SeenGenVal;
    CurrentSpillSlotsGenTag = (SpillSlotsGenVal & 0x0FFFu) << SpillGenShift;
  }

private:
  static constexpr uint32_t SpillGenShift = 20;
  static constexpr uint32_t SpillGenStep = 1U << SpillGenShift;
  static constexpr uint32_t SpillSlotMask = SpillGenStep - 1U;

  RegisterClassData Classes[IR::NumClasses];
  // The number of dynamic FPRs without any pinned registers.
  uint32_t NumDynamicFPRs {};

  IREmitter* IREmit {};
  IRListView* IR {};
  const FEXCore::CPUIDEmu* CPUID {};

  // Map of nodes to their preferred register, to coalesce load/store reg.
  fextl::vector<PhysicalRegister> PreferredReg;

  // Map of assigned registers. Does not grow beyond the initial set.
  fextl::vector<PhysicalRegister> SSAToReg;

  // Maps defs to their assigned spill slot + 1, packed as (CurrentSpillSlotsGenTag | (Slot + 1)).
  // Persistent across compiles and lazily allocated on the first non-rematerializable spill.
  fextl::vector<uint32_t> SpillSlotsGen;
  uint32_t CurrentSpillSlotsGenTag {};
  bool HasSpillSlots {};
  // Per-(RegClass, OpSize) FIFO freelists of reusable spill slots.
  std::array<SpillSlotQueue, NumSpillPools> FreeSpillSlots;
  // Immutable pool index per allocated spill slot, or -1 if unpooled.
  fextl::vector<int8_t> SpillSlotPool;
  // Whether each spill slot is currently live in the active block (0/1).
  fextl::vector<uint8_t> SpillSlotInUse;
  // Spill slots acquired during the current block, for end-of-block release.
  fextl::vector<uint32_t> ActiveSpillSlots;

  // Next-use distance relative to the block end of each source, last first.
  fextl::vector<uint32_t> SourcesNextUses;

  // Sources that have been seen in the current compile, stamped by CurrentSeenGen.
  fextl::vector<uint8_t> SeenGen;
  uint8_t CurrentSeenGen {};

  // SourcesNextUses is read backwards, this tracks the index
  int64_t SourceIndex {};

  uint32_t GetSpillSlot(uint32_t ID) const {
    const uint32_t Diff = SpillSlotsGen[ID] ^ CurrentSpillSlotsGenTag;
    return Diff <= SpillSlotMask ? Diff : 0U;
  }

  void SetSpillSlot(uint32_t ID, uint32_t SlotPlusOne) {
    LOGMAN_THROW_A_FMT(SlotPlusOne <= SpillSlotMask, "Spill slot exceeds packed range");
    SpillSlotsGen[ID] = CurrentSpillSlotsGenTag | SlotPlusOne;
  }

  void ClearSpillSlot(uint32_t ID) {
    SpillSlotsGen[ID] = 0;
  }

  static bool Rematerializable(const IROp_Header* IROp) {
    if (IROp->Op == OP_CONSTANT) {
      return true;
    }
    if (IROp->Op == OP_LOADNAMEDVECTORCONSTANT) {
      // Only rematerialize single-instruction immediate constants (movi #0),
      // never memory-loaded literal pool tables.
      return IROp->C<IR::IROp_LoadNamedVectorConstant>()->Constant == IR::NamedVectorConstant::NAMED_VECTOR_ZERO;
    }
    return false;
  }

  Ref InsertFill(Ref Node) {
    const auto* IROp = IR->GetOp<IROp_Header>(Node);

    // Remat if we can
    if (Rematerializable(IROp)) {
      if (IROp->Op == OP_CONSTANT) {
        const auto* Op = IROp->C<IR::IROp_Constant>();
        const uint64_t Const = Op->Constant;
        return IREmit->_Constant(Const, Op->Pad, Op->MaxBytes);
      }
      if (IROp->Op == OP_LOADNAMEDVECTORCONSTANT) {
        const auto* Op = IROp->C<IR::IROp_LoadNamedVectorConstant>();
        auto Remat = IREmit->_LoadNamedVectorConstant(IROp->Size, Op->Constant);
        Remat.first->Header.ElementSize = IROp->ElementSize;
        return Remat;
      }
    }

    // Otherwise fill from stack
    LOGMAN_THROW_A_FMT(HasSpillSlots, "Node must have been spilled");
    const uint32_t SlotPlusOne = GetSpillSlot(IR->GetID(Node).Value);
    LOGMAN_THROW_A_FMT(SlotPlusOne >= 1, "Node must have been spilled");

    const auto RegClass = GetRegClassFromNode(IROp);
    return IREmit->_FillRegister(IROp->Size, IROp->ElementSize, SlotPlusOne - 1, RegClass);
  }

  // IP of next-use of each source. IPs are measured from the end of the block,
  // so we don't need to size the block up-front. Persistent and self-restoring:
  // CalculateNextUses pushes each prior value onto SourcesNextUses in reverse
  // order and the forward pass pops them back in forward order (SourceIndex == 0
  // at block end), restoring every modified entry to 0.
  fextl::vector<uint32_t> NextUses;

  bool AnySpilled {};

  bool IsValidArg(OrderedNodeWrapper Arg) const {
    if (Arg.IsInvalid()) {
      return false;
    }

    auto Op = IR->GetOp<IROp_Header>(Arg)->Op;
    return Op != OP_INLINECONSTANT && Op != OP_INLINEENTRYPOINTOFFSET;
  }

  RegisterClassData* GetClass(PhysicalRegister Reg) {
    return &Classes[Reg.Class];
  }
  const RegisterClassData* GetClass(PhysicalRegister Reg) const {
    return &Classes[Reg.Class];
  }

  static uint32_t GetRegBits(PhysicalRegister Reg) {
    return 1U << Reg.Reg;
  }

  bool IsInRegisterFile(Ref Node) const {
    auto ID = IR->GetID(Node).Value;
    LOGMAN_THROW_A_FMT(ID < SSAToReg.size(), "Only old nodes looked up");

    const PhysicalRegister Reg = SSAToReg[ID];
    const RegisterClassData* Class = GetClass(Reg);

    return (Class->Available & GetRegBits(Reg)) == 0 && Class->RegToSSA[Reg.Reg] == Node;
  }

  void FreeReg(PhysicalRegister Reg) {
    RegisterClassData* Class = GetClass(Reg);
    uint32_t RegBits = GetRegBits(Reg);

    LOGMAN_THROW_A_FMT(!(Class->Available & RegBits), "Register double-free");

    Class->Available |= RegBits;
  }

  bool HasSource(IROp_Header* I, PhysicalRegister Reg) {
    int NumArgs = IR::GetRAArgs(I->Op);
    for (int s = 0; s < NumArgs; ++s) {
      if (I->Args[s].IsImmediate()) {
        // When spilling for a destination, we'll see register sources
        if (PhysicalRegister(I->Args[s]) == Reg) {
          return true;
        }
      } else {
        // When spilling for SRA correctness, we'll see SSA sources. This is
        // pretty obscure.
        auto V = I->Args[s];
        V.ClearKill();

        if (IsValidArg(V) && SSAToReg[V.ID().Value] == Reg) {
          return true;
        }
      }
    }

    return false;
  }

  [[gnu::always_inline]] Ref DecodeSRANode(const IROp_Header* IROp, Ref Node) {
    if (IROp->Op == OP_LOADREGISTER || IROp->Op == OP_LOADPF || IROp->Op == OP_LOADAF) {
      return Node;
    } else if (IROp->Op == OP_STOREREGISTER) {
      auto V = IROp->C<IR::IROp_StoreRegister>()->Value;
      V.ClearKill();
      return IR->GetNode(V);
    } else if (IROp->Op == OP_STOREPF || IROp->Op == OP_STOREAF) {
      auto V = IROp->C<IR::IROp_StorePF>()->Value;
      V.ClearKill();
      return IR->GetNode(V);
    }

    return nullptr;
  }

  PhysicalRegister DecodeSRAReg(const IROp_Header* IROp, Ref Node) const {
    uint8_t FlagOffset = Classes[FEXCore::ToUnderlying(RegClass::GPRFixed)].Count - 2;

    if (IROp->Op == OP_STOREREGISTER) {
      return PhysicalRegister(Node);
    } else if (IROp->Op == OP_LOADPF || IROp->Op == OP_STOREPF) {
      return PhysicalRegister {RegClass::GPRFixed, FlagOffset};
    } else if (IROp->Op == OP_LOADAF || IROp->Op == OP_STOREAF) {
      return PhysicalRegister {RegClass::GPRFixed, uint8_t(FlagOffset + 1)};
    } else {
      const IROp_LoadRegister* Op = IROp->C<IR::IROp_LoadRegister>();

      LOGMAN_THROW_A_FMT(Op->Class == RegClass::GPR || Op->Class == RegClass::FPR, "SRA classes");
      if (Op->Class == RegClass::FPR) {
        return PhysicalRegister {RegClass::FPRFixed, uint8_t(Op->Reg)};
      } else {
        return PhysicalRegister {RegClass::GPRFixed, uint8_t(Op->Reg)};
      }
    }
  }

  [[gnu::always_inline]] bool IsTrivial(Ref Node, const IROp_Header* Header) const {
    switch (Header->Op) {
    case OP_ALLOCATEGPR: return true;
    case OP_ALLOCATEGPRAFTER: return true;
    case OP_ALLOCATEFPR: return true;
    case OP_RMWHANDLE: return PhysicalRegister(Node) == PhysicalRegister(Header->Args[0]);
    case OP_LOADREGISTER:
    case OP_LOADPF:
    case OP_LOADAF: return PhysicalRegister(Node) == DecodeSRAReg(Header, Node);
    case OP_STOREREGISTER:
    case OP_STOREPF:
    case OP_STOREAF: return PhysicalRegister(Header->Args[0]) == DecodeSRAReg(Header, Node);
    default: return false;
    }
  }

  // Helper macro to walk the set bits b in a 32-bit word x, using ffs to get
  // the next set bit and then clearing on each iteration.
#define foreach_bit(b, x) for (uint32_t __x = (x), b; ((b) = __builtin_ffs(__x) - 1, __x); __x &= ~(1 << (b)))

  void CalculateNextUses(IROp_CodeBlock* BlockIROp, IROp_Header* Until) {
    SourcesNextUses.clear();
    if (NextUses.size() < SSAToReg.size()) [[unlikely]] {
      NextUses.resize(SSAToReg.size(), 0U);
    }

    // IP relative to the end of the block.
    uint32_t IP = 1;

    // We grab these nodes this way so we can iterate easily
    auto CodeBegin = IR->at(BlockIROp->Begin);
    auto CodeLast = IR->at(BlockIROp->Last);

    while (1) {
      auto [CodeNode, IROp] = CodeLast();
      if (IROp == Until) {
        break;
      }
      // End of iteration gunk

      const int NumArgs = IR::GetRAArgs(IROp->Op);
      for (int i = NumArgs - 1; i >= 0; --i) {
        auto V = IROp->Args[i];
        V.ClearKill();

        if (IsValidArg(V)) {
          const uint32_t Index = V.ID().Value;

          SourcesNextUses.push_back(NextUses[Index]);
          NextUses[Index] = IP;
        }
      }

      // IP is relative to block end and we iterate backwards, so increment.
      ++IP;

      // Rest is iteration gunk
      if (CodeLast == CodeBegin) {
        break;
      }
      --CodeLast;
    }

    SourceIndex = SourcesNextUses.size();
  }

  void SpillReg(RegisterClassData* Class, IROp_CodeBlock* Block, IROp_Header* Exclude) {
    // We're about to use next-use information, so calculate it.
    if (!AnySpilled) {
      CalculateNextUses(Block, Exclude);
    }

    // Find the best node to spill according to the "furthest-first" heuristic.
    // Since we defined IPs relative to the end of the block, the furthest
    // next-use has the /smallest/ unsigned IP.
    Ref Candidate = nullptr;
    uint32_t BestDistance = UINT32_MAX;
    uint8_t BestReg = ~0;
    uint32_t Allocated = ((1u << Class->Count) - 1) & ~Class->Available;

    foreach_bit(i, Allocated) {
      Ref Node = Class->RegToSSA[i];
      auto Reg = SSAToReg[IR->GetID(Node).Value];

      LOGMAN_THROW_A_FMT(Node != nullptr, "Invariant3");
      LOGMAN_THROW_A_FMT(Reg.Reg == i, "Invariant4");

      // Skip any source used by the current instruction, it is unspillable.
      if (!HasSource(Exclude, Reg)) {
        uint32_t NextUse = NextUses[IR->GetID(Node).Value];

        // Prioritize remat over spilling. It is typically cheaper to remat a
        // constant multiple times than to spill a single value.
        if (!Rematerializable(IR->GetOp<IROp_Header>(Node))) {
          NextUse += 100000;
        }

        if (NextUse < BestDistance) {
          BestDistance = NextUse;
          BestReg = i;
          Candidate = Node;
        }
      }
    }

    LOGMAN_THROW_A_FMT(Candidate != nullptr, "must've found something..");

    PhysicalRegister Reg = SSAToReg[IR->GetID(Candidate).Value];
    LOGMAN_THROW_A_FMT(Reg.Reg == BestReg, "Invariant6");

    IROp_Header* Header = IR->GetOp<IROp_Header>(Candidate);
    uint32_t Value = IR->GetID(Candidate).Value;
    bool Spilled = HasSpillSlots && GetSpillSlot(Value) != 0;

    // If we already spilled the Candidate, we don't need to spill again.
    // Similarly, if we can rematerialize the instruction, we don't spill it.
    if (!Spilled && !Rematerializable(Header)) {
      LOGMAN_THROW_A_FMT(Reg.AsRegClass() == GetRegClassFromNode(Header), "Consistent");

      // SpillSlotsGen allocation and generation advance are deferred until first spill.
      if (!HasSpillSlots) {
        CurrentSpillSlotsGenTag += SpillGenStep;
        if (CurrentSpillSlotsGenTag == 0) [[unlikely]] {
          CurrentSpillSlotsGenTag = SpillGenStep;
          std::fill(SpillSlotsGen.begin(), SpillSlotsGen.end(), 0U);
        }
        if (SpillSlotsGen.size() < SSAToReg.size()) [[unlikely]] {
          SpillSlotsGen.resize(SSAToReg.size(), 0U);
        }
        HasSpillSlots = true;
      }

      const auto RegClass = Reg.AsRegClass();
      const int Pool = GetSpillPool(RegClass, Header->Size);
      const uint32_t TotalSlots = IR->GetHeader()->SpillSlots;
      uint32_t Slot;
      if (Pool >= 0 && ((TotalSlots >= AggressiveSpillReuseThreshold && !FreeSpillSlots[Pool].Empty()) ||
                        (TotalSlots >= MinSpillSlotsBeforeReuse && FreeSpillSlots[Pool].Size() >= 2))) {
        Slot = FreeSpillSlots[Pool].PopFront();
        LOGMAN_THROW_A_FMT(!SpillSlotInUse[Slot], "Reused spill slot still in use");
        SpillSlotInUse[Slot] = 1;
      } else {
        Slot = IR->GetHeader()->SpillSlots++;
        SpillSlotPool.push_back(static_cast<int8_t>(Pool));
        SpillSlotInUse.push_back(1);
      }

      if (Pool >= 0) {
        ActiveSpillSlots.push_back(Slot);
      }

      // We must map here in case we're spilling something we shuffled.
      auto SpillOp = IREmit->_SpillRegister(OrderedNodeWrapper::FromImmediate(Reg.Raw), Slot, RegClass);
      SpillOp.first->Header.Size = Header->Size;
      SpillOp.first->Header.ElementSize = Header->ElementSize;
      SetSpillSlot(Value, Slot + 1);
    }

    // Now that we've spilled the value, take it out of the register file
    FreeReg(Reg);
    AnySpilled = true;
  }

  void RemapReg(Ref Node, PhysicalRegister Reg) {
    RegisterClassData* Class = GetClass(Reg);
    Class->RegToSSA[Reg.Reg] = Node;

    uint32_t Index = IR->GetID(Node).Value;
    if (Index < SSAToReg.size()) {
      SSAToReg[Index] = Reg;
    }
  }

  // Record a given assignment of register Reg to Node.
  void SetReg(Ref Node, PhysicalRegister Reg) {
    RegisterClassData* Class = GetClass(Reg);
    uint32_t RegBits = GetRegBits(Reg);

    LOGMAN_THROW_A_FMT((Class->Available & RegBits) == RegBits, "Precondition");

    Class->Available &= ~RegBits;

    RemapReg(Node, Reg);
    Node->Reg = Reg.Raw;
  }

  static int GetTiedSourceForCoalesce(const IROp_Header* IROp) {
    if (int TiedIdx = IR::TiedSource(IROp->Op); TiedIdx >= 0) {
      return TiedIdx;
    }
    switch (IROp->Op) {
    case OP_VAESENC:
    case OP_VAESENCLAST:
    case OP_VAESDEC:
    case OP_VAESDECLAST:
    case OP_VAESKEYGENASSIST:
    case OP_VSHA256U1: return 0;
    default: return -1;
    }
  }

  // Returns the tied source index for destructive <=128-bit read-modify-write ops
  // where propagating an SRA preference backward within the same guest instruction
  // eliminates a register-to-register move before the destructive ARM64 instruction.
  static int GetPropagatableTiedSource(const IROp_Header* IROp) {
    if (IROp->Size == OpSize::i256Bit || IROp->Op == OP_VBSL) {
      return -1;
    }
    return GetTiedSourceForCoalesce(IROp);
  }

  // Assign a register for a given Node, spilling if necessary.
  // Returns true if a spill instruction was inserted before CodeNode.
  bool AssignReg(IROp_Header* IROp, IROp_CodeBlock* Block, Ref CodeNode, IROp_Header* Pivot) {
    const uint32_t Node = IR->GetID(CodeNode).Value;

    // Prioritize preferred registers.
    if (Node < PreferredReg.size()) {
      if (PhysicalRegister Reg = PreferredReg[Node]; !Reg.IsInvalid()) {
        RegisterClassData* Class = GetClass(Reg);
        uint32_t RegBits = GetRegBits(Reg);

        if ((Class->Available & RegBits) == RegBits) {
          SetReg(CodeNode, Reg);
          return false;
        }
      }
    }

    // Try to handle tied registers. This can fail, the JIT will insert moves.
    if (int TiedIdx = GetTiedSourceForCoalesce(IROp); TiedIdx >= 0) {
      auto Reg = PhysicalRegister(IROp->Args[TiedIdx]);
      RegisterClassData* Class = GetClass(Reg);
      uint32_t RegBits = GetRegBits(Reg);

      if (Reg.AsRegClass() != RegClass::GPRFixed && Reg.AsRegClass() != RegClass::FPRFixed && (Class->Available & RegBits) == RegBits) {
        SetReg(CodeNode, Reg);
        return false;
      }
    }

    // Try to coalesce reserved pairs. Just a heuristic to remove some moves.
    if (IROp->Op == OP_ALLOCATEGPR && IROp->C<IROp_AllocateGPR>()->ForPair) {
      uint32_t Available = Classes[FEXCore::ToUnderlying(RegClass::GPR)].Available;

      // Only choose base register R if R and R + 1 are both free
      Available &= (Available >> 1);

      // Only consider aligned registers in the pair region
      constexpr uint32_t EVEN_BITS = 0x55555555;
      Available &= (EVEN_BITS & ((1u << PairRegs) - 1));

      if (Available) {
        unsigned Reg = std::countr_zero(Available);
        SetReg(CodeNode, PhysicalRegister(RegClass::GPR, Reg));
        return false;
      }
    } else if (IROp->Op == OP_ALLOCATEGPRAFTER) {
      uint32_t Available = Classes[FEXCore::ToUnderlying(RegClass::GPR)].Available;
      auto After = PhysicalRegister(IROp->Args[0]);
      if ((After.Reg & 1) == 0 && Available & (1ull << (After.Reg + 1))) {
        SetReg(CodeNode, PhysicalRegister(RegClass::GPR, After.Reg + 1));
        return false;
      }
    }

    RegClass ClassType = GetRegClassFromNode(IROp);
    RegisterClassData* Class = &Classes[FEXCore::ToUnderlying(ClassType)];

    // Spill to make room in the register file.
    bool Spilled = false;
    if (!Class->Available) {
      IREmit->SetWriteCursorBefore(CodeNode);
      SpillReg(Class, Block, Pivot);
      Spilled = true;
    }

    // Assign a free register in the appropriate class.
    LOGMAN_THROW_A_FMT(Class->Available != 0, "Post-condition of spilling");
    unsigned Reg = std::countr_zero(Class->Available);
    SetReg(CodeNode, PhysicalRegister(ClassType, Reg));
    return Spilled;
  }
};

void ConstrainedRAPass::AddRegisters(IR::RegClass Class, uint32_t RegisterCount) {
  LOGMAN_THROW_A_FMT(RegisterCount <= 31, "Up to 31 regs supported");

  Classes[FEXCore::ToUnderlying(Class)].Count = RegisterCount;
  if (Class == RegClass::FPR) {
    NumDynamicFPRs = RegisterCount;
  }
}

static bool KillMove(const IROp_Header* LastOp, IROp_Header* IROp, Ref LastNode, Ref CodeNode) {
  // 32-bit moves in x86_64 are represented as a Bfe, detect them.
  if (LastOp->Op == OP_BFE && LastOp->C<IR::IROp_Bfe>()->lsb == 0 && LastOp->C<IR::IROp_Bfe>()->Width == 32) {
    auto Op = IROp->Op;

    if (Op == OP_AND) {
      // Rewrite "mov wA, wB; and xA, xA, xC" into "and wA, wB, wC", since
      // ((b & 0xffffffff) & c) == (b & c) & 0xffffffff.
      IROp->Size = OpSize::i32Bit;
      return true;
    } else if (IROp->Size == OpSize::i32Bit) {
      return Op == OP_ADD || Op == OP_ADDWITHFLAGS || Op == OP_SUB || Op == OP_SUBWITHFLAGS || Op == OP_OR || Op == OP_XOR ||
             Op == OP_AND || Op == OP_ANDWITHFLAGS || Op == OP_ANDN || Op == OP_MUL || Op == OP_UMUL || Op == OP_NEG || Op == OP_NOT ||
             Op == OP_ADDSHIFT || Op == OP_SUBSHIFT || Op == OP_ANDSHIFT || Op == OP_XORSHIFT || Op == OP_XORNSHIFT ||
             Op == OP_ORLSHL || Op == OP_ORLSHR || Op == OP_ORNROR || Op == OP_LSHL || Op == OP_LSHR || Op == OP_ASHR || Op == OP_ROR ||
             Op == OP_EXTR || Op == OP_REV || Op == OP_RBIT || Op == OP_COUNTLEADINGZEROES || Op == OP_FINDTRAILINGZEROES ||
             Op == OP_FINDLSB || Op == OP_POPCOUNT || Op == OP_SMIN || Op == OP_SMAX || Op == OP_UMIN || Op == OP_UMAX || Op == OP_ABS ||
             Op == OP_ADC || Op == OP_ADCWITHFLAGS || Op == OP_ADCZERO || Op == OP_ADCZEROWITHFLAGS || Op == OP_SBB ||
             Op == OP_SBBWITHFLAGS || Op == OP_NZCVSELECT || Op == OP_NZCVSELECTINCREMENT;
    }
  }

  return LastOp->Op == OP_STOREREGISTER;
}

static bool IsSignext(const IROp_Header* IROp, OrderedNodeWrapper Src, OpSize Size) {
  if (IROp->Op == OP_SBFE) {
    auto Sbfe = IROp->C<IR::IROp_Sbfe>();
    return Sbfe->Width == 1 && Sbfe->lsb == (IR::OpSizeAsBits(Size) - 1) && Sbfe->Src == Src;
  } else {
    return false;
  }
}

static bool IsZero(const IROp_Header* IROp) {
  return IROp->Op == OP_CONSTANT && IROp->C<IROp_Constant>()->Constant == 0;
}

static bool IsRegInClass(PhysicalRegister Reg, RegClass Class) {
  if (Reg.IsInvalid()) {
    return false;
  }

  const auto Assigned = Reg.AsRegClass();
  if (Class == RegClass::GPR) {
    return Assigned == RegClass::GPR || Assigned == RegClass::GPRFixed;
  }
  if (Class == RegClass::FPR) {
    return Assigned == RegClass::FPR || Assigned == RegClass::FPRFixed;
  }
  return false;
}

static bool IsStackBaseReg(PhysicalRegister Reg) {
  return !Reg.IsInvalid() && Reg.AsRegClass() == RegClass::GPRFixed && Reg.Reg == X86State::REG_RSP;
}

static bool IsSupportedMemPairOp(RegClass Class, OpSize Size) {
  if (Class == RegClass::GPR) {
    return Size == OpSize::i32Bit || Size == OpSize::i64Bit;
  }
  if (Class == RegClass::FPR) {
    return Size == OpSize::i32Bit || Size == OpSize::i64Bit || Size == OpSize::i128Bit;
  }
  return false;
}

static bool ExtractMemConstOffset(const IRListView* IR, OrderedNodeWrapper Offset, MemOffsetType OffsetType, uint8_t OffsetScale,
                                  int64_t& OutOffset) {
  if (Offset.IsInvalid()) {
    OutOffset = 0;
    return true;
  }

  if (Offset.IsImmediate() || OffsetType != MemOffsetType::SXTX || OffsetScale != 1) {
    return false;
  }

  const auto* OffsetOp = IR->GetOp<IROp_Header>(Offset);
  if (OffsetOp->Op != OP_INLINECONSTANT) {
    return false;
  }

  OutOffset = static_cast<int64_t>(OffsetOp->C<IROp_InlineConstant>()->Constant);
  return true;
}

static bool IsAdjacentMemPairOffset(OpSize Size, int64_t Offset1, int64_t Offset2) {
  const int64_t SizeBytes = static_cast<int64_t>(IR::OpSizeToSize(Size));
  const int64_t MinOffset = -64 * SizeBytes;
  const int64_t MaxOffset = 63 * SizeBytes;
  return Offset1 >= MinOffset && Offset1 <= MaxOffset && (Offset1 & (SizeBytes - 1)) == 0 && Offset2 == Offset1 + SizeBytes;
}

static bool IsValidStoreMemPairValue(const IRListView* IR, RegClass Class, OrderedNodeWrapper Value) {
  if (Value.IsImmediate()) {
    return IsRegInClass(PhysicalRegister(Value), Class);
  }

  if (Class != RegClass::GPR || Value.IsInvalid()) {
    return false;
  }

  const auto* ValueOp = IR->GetOp<IROp_Header>(Value);
  return ValueOp->Op == OP_INLINECONSTANT && ValueOp->C<IROp_InlineConstant>()->Constant == 0;
}

bool ConstrainedRAPass::TryPostRAMerge(Ref LastNode, Ref CodeNode, IROp_Header* IROp, bool SameGuestOpcode) {
  auto LastOp = IR->GetOp<IROp_Header>(LastNode);

  if (IROp->Op == OP_PUSH && LastOp->Op == OP_PUSH) {
    auto SP = PhysicalRegister(CodeNode);
    auto Push = IR->GetOp<IROp_Push>(CodeNode);
    auto LastPush = IR->GetOp<IROp_Push>(LastNode);

    if (LastOp->Size == IROp->Size && LastPush->ValueSize == Push->ValueSize && SP == PhysicalRegister(LastNode) &&
        SP == PhysicalRegister(IROp->Args[1]) && SP == PhysicalRegister(LastOp->Args[1]) && SP != PhysicalRegister(IROp->Args[0]) &&
        SP != PhysicalRegister(LastOp->Args[0]) && Push->ValueSize >= OpSize::i32Bit) {

      IREmit->SetWriteCursorBefore(LastNode);
      IREmit->_PushTwo(IROp->Size, Push->ValueSize, IROp->Args[0], LastOp->Args[0], IROp->Args[1]);
      IREmit->RemovePostRA(CodeNode);
      return true;
    }
  } else if (IROp->Op == OP_POP) {
    auto SP = PhysicalRegister(IROp->Args[0]);

    if (LastOp->Op == OP_POP && LastOp->Size == IROp->Size && IROp->Size >= OpSize::i32Bit && SP == PhysicalRegister(LastOp->Args[0])) {
      IREmit->SetWriteCursorBefore(LastNode);
      IREmit->_PopTwo(IROp->Size, IROp->Args[0], LastOp->Args[1], IROp->Args[1]);
      IREmit->RemovePostRA(CodeNode);
      return true;
    }
  } else if (IROp->Op == OP_LOADMEM && LastOp->Op == OP_LOADMEM) {
    // Allow intra-instruction pairing for all supported sizes, and ascending-only
    // cross-instruction pairing (Offset1 then Offset2 = Offset1 + Size) for 32/64/128-bit
    // FPR and 64-bit GPR loads using the RSP stack base (e.g. Windows x64 xmm6-xmm15,
    // scalar float/double spills, and callee-saved GPR epilogues / stack reloads).
    // ARM64 ldp s/d zero-extends upper vector lanes identically to ldr s/d. Keeping
    // pairing strictly ascending guarantees Rt1 always corresponds to the earlier x86
    // access and Rt2 to the later one, preserving x86-TSO / C++11 release-acquire order on
    // Apple Silicon Hardware TSO hosts even for escaped stack synchronization structs.
    // Restricting cross-instruction pairing to RSP (never RBP) also avoids non-stack
    // SEH fault attribution issues. LoadMemTSO is never paired.
    const auto* Load = IROp->C<IROp_LoadMem>();
    const auto* LastLoad = LastOp->C<IROp_LoadMem>();
    const bool IsStackPairable = Load->Class == RegClass::FPR || (Load->Class == RegClass::GPR && IROp->Size == OpSize::i64Bit);

    if (LastOp->Size == IROp->Size && LastLoad->Class == Load->Class && IsSupportedMemPairOp(Load->Class, IROp->Size) &&
        LastLoad->Addr.IsImmediate() && Load->Addr.IsImmediate()) {
      const auto Base = PhysicalRegister(Load->Addr);
      const bool AllowCrossInst = IsStackPairable && IsStackBaseReg(Base);
      if (SameGuestOpcode || AllowCrossInst) {
        const auto Dst1 = PhysicalRegister(LastNode);
        const auto Dst2 = PhysicalRegister(CodeNode);

        int64_t Offset1 {};
        int64_t Offset2 {};
        // Require distinct destinations (ldp with Rt1 == Rt2 is CONSTRAINED UNPREDICTABLE),
        // neither destination aliasing Base (Dst1 == Base breaks RAW; Dst2 == Base risks base
        // corruption on Data Abort restart), and contiguous aligned 7-bit scaled offsets.
        if (PhysicalRegister(LastLoad->Addr) == Base && IsRegInClass(Base, RegClass::GPR) && IsRegInClass(Dst1, Load->Class) &&
            IsRegInClass(Dst2, Load->Class) && Dst1 != Dst2 && Dst1 != Base && Dst2 != Base &&
            ExtractMemConstOffset(IR, LastLoad->Offset, LastLoad->OffsetType, LastLoad->OffsetScale, Offset1) &&
            ExtractMemConstOffset(IR, Load->Offset, Load->OffsetType, Load->OffsetScale, Offset2)) {
          if (IsAdjacentMemPairOffset(IROp->Size, Offset1, Offset2)) {
            IREmit->SetWriteCursorBefore(LastNode);
            IREmit->_LoadMemPair(Load->Class, IROp->Size, Load->Addr, static_cast<uint32_t>(static_cast<int32_t>(Offset1)),
                                 OrderedNodeWrapper::FromImmediate(Dst1.Raw), OrderedNodeWrapper::FromImmediate(Dst2.Raw));
            IREmit->RemovePostRA(CodeNode);
            return true;
          }
        }
      }
    }
  } else if (IROp->Op == OP_STOREMEM && LastOp->Op == OP_STOREMEM) {
    // Allow intra-instruction pairing for all supported sizes, and ascending-only
    // cross-instruction pairing (Offset1 then Offset2 = Offset1 + Size) for 32/64/128-bit
    // FPR and 64-bit GPR stores using the RSP stack base (e.g. Windows x64 xmm6-xmm15,
    // scalar float/double spills, and callee-saved GPR prologues / stack spills). Keeping
    // pairing strictly ascending guarantees Rt1 always corresponds to the earlier x86 access
    // and Rt2 to the later one, preserving x86-TSO / C++11 release-acquire order on
    // Apple Silicon Hardware TSO hosts even for escaped stack synchronization structs.
    // Restricting cross-instruction pairing to RSP (never RBP) also avoids non-stack
    // SEH fault attribution issues. StoreMemTSO is never paired.
    const auto* Store = IROp->C<IROp_StoreMem>();
    const auto* LastStore = LastOp->C<IROp_StoreMem>();
    const bool IsStackPairable = Store->Class == RegClass::FPR || (Store->Class == RegClass::GPR && IROp->Size == OpSize::i64Bit);

    if (LastOp->Size == IROp->Size && LastStore->Class == Store->Class && IsSupportedMemPairOp(Store->Class, IROp->Size) &&
        LastStore->Addr.IsImmediate() && Store->Addr.IsImmediate()) {
      const auto Base = PhysicalRegister(Store->Addr);
      const bool AllowCrossInst = IsStackPairable && IsStackBaseReg(Base);
      if (SameGuestOpcode || AllowCrossInst) {
        int64_t Offset1 {};
        int64_t Offset2 {};
        // Non-writeback stp permits Value1 == Value2 (including xzr/wzr) and Value == Base.
        if (PhysicalRegister(LastStore->Addr) == Base && IsRegInClass(Base, RegClass::GPR) &&
            IsValidStoreMemPairValue(IR, Store->Class, LastStore->Value) && IsValidStoreMemPairValue(IR, Store->Class, Store->Value) &&
            ExtractMemConstOffset(IR, LastStore->Offset, LastStore->OffsetType, LastStore->OffsetScale, Offset1) &&
            ExtractMemConstOffset(IR, Store->Offset, Store->OffsetType, Store->OffsetScale, Offset2)) {
          if (IsAdjacentMemPairOffset(IROp->Size, Offset1, Offset2)) {
            IREmit->SetWriteCursorBefore(LastNode);
            IREmit->_StoreMemPair(Store->Class, IROp->Size, LastStore->Value, Store->Value, Store->Addr,
                                  static_cast<uint32_t>(static_cast<int32_t>(Offset1)));
            IREmit->RemovePostRA(CodeNode);
            return true;
          }
        }
      }
    }
  } else if (IROp->Op == OP_LOADCONTEXT && LastOp->Op == OP_LOADCONTEXT) {
    // Thread-private CpuStateFrame accesses cannot fault; require SameGuestOpcode when either
    // destination is a fixed SRA guest register so GuestOpcode boundaries stay exact.
    const auto* Load = IROp->C<IROp_LoadContext>();
    const auto* LastLoad = LastOp->C<IROp_LoadContext>();

    if (LastOp->Size == IROp->Size && LastLoad->Class == Load->Class && IsSupportedMemPairOp(Load->Class, IROp->Size)) {
      const auto Dst1 = PhysicalRegister(LastNode);
      const auto Dst2 = PhysicalRegister(CodeNode);
      const bool BothNonFixed = Dst1.AsRegClass() == Load->Class && Dst2.AsRegClass() == Load->Class;

      if ((SameGuestOpcode || BothNonFixed) && IsRegInClass(Dst1, Load->Class) && IsRegInClass(Dst2, Load->Class) && Dst1 != Dst2) {
        const int64_t Offset1 = static_cast<int64_t>(LastLoad->Offset);
        const int64_t Offset2 = static_cast<int64_t>(Load->Offset);
        if (IsAdjacentMemPairOffset(IROp->Size, Offset1, Offset2)) {
          IREmit->SetWriteCursorBefore(LastNode);
          IREmit->_LoadContextPair(IROp->Size, Load->Class, LastLoad->Offset, OrderedNodeWrapper::FromImmediate(Dst1.Raw),
                                   OrderedNodeWrapper::FromImmediate(Dst2.Raw));
          IREmit->RemovePostRA(CodeNode);
          return true;
        } else if (IsAdjacentMemPairOffset(IROp->Size, Offset2, Offset1)) {
          IREmit->SetWriteCursorBefore(LastNode);
          IREmit->_LoadContextPair(IROp->Size, Load->Class, Load->Offset, OrderedNodeWrapper::FromImmediate(Dst2.Raw),
                                   OrderedNodeWrapper::FromImmediate(Dst1.Raw));
          IREmit->RemovePostRA(CodeNode);
          return true;
        }
      }
    }
  } else if (IROp->Op == OP_STORECONTEXT && LastOp->Op == OP_STORECONTEXT) {
    // Thread-private CpuStateFrame stores cannot fault and have no destination registers;
    // pair consecutive adjacent stores into StoreContextPair (stp) for both ascending and
    // descending offsets within ARM64's scaled 7-bit signed immediate range.
    const auto* Store = IROp->C<IROp_StoreContext>();
    const auto* LastStore = LastOp->C<IROp_StoreContext>();

    if (LastOp->Size == IROp->Size && LastStore->Class == Store->Class && IsSupportedMemPairOp(Store->Class, IROp->Size) &&
        IsValidStoreMemPairValue(IR, Store->Class, LastStore->Value) && IsValidStoreMemPairValue(IR, Store->Class, Store->Value)) {
      const int64_t Offset1 = static_cast<int64_t>(LastStore->Offset);
      const int64_t Offset2 = static_cast<int64_t>(Store->Offset);
      if (IsAdjacentMemPairOffset(IROp->Size, Offset1, Offset2)) {
        IREmit->SetWriteCursorBefore(LastNode);
        IREmit->_StoreContextPair(IROp->Size, Store->Class, LastStore->Value, Store->Value, LastStore->Offset);
        IREmit->RemovePostRA(CodeNode);
        return true;
      } else if (IsAdjacentMemPairOffset(IROp->Size, Offset2, Offset1)) {
        IREmit->SetWriteCursorBefore(LastNode);
        IREmit->_StoreContextPair(IROp->Size, Store->Class, Store->Value, LastStore->Value, Store->Offset);
        IREmit->RemovePostRA(CodeNode);
        return true;
      }
    }
  } else if ((IROp->Op == OP_DIV || IROp->Op == OP_UDIV) && IROp->Size >= OpSize::i32Bit) {
    // If Upper came from a sign/zero extension, we only need a 64-bit division.
    auto Op = IROp->CW<IR::IROp_Div>();
    if (!Op->Upper.IsInvalid() && PhysicalRegister(Op->Upper) == PhysicalRegister(LastNode)) {
      if (IROp->Op == OP_DIV ? IsSignext(LastOp, Op->Lower, IROp->Size) : IsZero(LastOp)) {
        Op->Upper.SetInvalid();
        return PhysicalRegister(LastNode) == PhysicalRegister(Op->OutRemainder);
      }
    }
  } else if (IROp->Op == OP_XGETBV && PhysicalRegister(IROp->Args[0]) == PhysicalRegister(LastNode) && LastOp->Op == OP_CONSTANT) {
    // Try to constant fold
    uint64_t ConstantFunction = LastOp->C<IROp_Constant>()->Constant;
    auto Op = IROp->CW<IR::IROp_XGetBV>();
    if (CPUID->DoesXCRFunctionReportConstantData(ConstantFunction)) {
      const auto Result = CPUID->RunXCRFunction(ConstantFunction);
      IREmit->SetWriteCursorBefore(CodeNode);
      IREmit->_Constant(Result.eax).Node->Reg = PhysicalRegister(Op->OutEAX).Raw;
      IREmit->_Constant(Result.edx).Node->Reg = PhysicalRegister(Op->OutEDX).Raw;
      IREmit->RemovePostRA(CodeNode);
      return false;
    }
  }

  // Merge moves that are immediately consumed.
  //
  // x86 code inserts such moves to workaround x86's 2-address code. Because
  // arm64 is 3-address code, we can optimize these out.
  //
  // Note we rely on the short-circuiting here.
  if (PhysicalRegister(LastNode) == PhysicalRegister(CodeNode) && KillMove(LastOp, IROp, LastNode, CodeNode)) {
    LOGMAN_THROW_A_FMT(!PhysicalRegister(CodeNode).IsInvalid(), "invariant");

    int NumArgs = IR::GetRAArgs(IROp->Op);
    for (int s = 0; s < NumArgs; ++s) {
      if (IROp->Args[s].IsImmediate() && PhysicalRegister(IROp->Args[s]) == PhysicalRegister(LastNode)) {
        IROp->Args[s].SetImmediate(PhysicalRegister(LastOp->Args[0]).Raw);
      }
    }

    return true;
  }

  return false;
}

void ConstrainedRAPass::Run(IREmitter* IREmit_) {
  FEXCORE_PROFILE_SCOPED("PassManager::RA");

  IREmit = IREmit_;
  auto IR_ = IREmit->ViewIR();
  IR = &IR_;

  const size_t SSACount = IR->GetSSACount();
  PreferredReg.resize(SSACount, PhysicalRegister::Invalid());
  SSAToReg.resize(SSACount, PhysicalRegister::Invalid());
  HasSpillSlots = false;

  if (++CurrentSeenGen == 0) [[unlikely]] {
    CurrentSeenGen = 1;
    std::fill(SeenGen.begin(), SeenGen.end(), uint8_t {0});
  }
  if (SeenGen.size() < SSACount) [[unlikely]] {
    SeenGen.resize(SSACount, uint8_t {0});
  }

  for (auto [BlockNode, BlockHeader] : IR->GetBlocks()) {
    // Spilling is local, so reset this per-block
    AnySpilled = false;

    auto BlockIROp = BlockHeader->CW<IR::IROp_CodeBlock>();

    // Pinned registers are the last dynamic registers.
    LOGMAN_THROW_A_FMT(BlockIROp->NumPinnedFPRs <= NumDynamicFPRs, "Too many pinned registers");
    Classes[FEXCore::ToUnderlying(RegClass::FPR)].Count = NumDynamicFPRs - BlockIROp->NumPinnedFPRs;

    // At the start of each block, all registers are available.
    for (auto& Class : Classes) {
      Class.Available = (1u << Class.Count) - 1;
    }

    // Backwards pass: analyze kill bits and SRA affinities
    {
      // Reverse iteration is not yet working with the iterators
      // We grab these nodes this way so we can iterate easily
      auto CodeBegin = IR->at(BlockIROp->Begin);
      auto CodeLast = IR->at(BlockIROp->Last);

      // Track chained TiedSource-propagated SRA preferences separately so they are
      // never hoisted across GuestOpcode or potentially faulting / side-effecting ops.
      std::array<uint32_t, IR::NumClasses> ChainedPreferredMask {};
      auto ClearChainedPreferences = [&]() {
        for (size_t c = 0; c < ChainedPreferredMask.size(); ++c) {
          uint32_t Mask = ChainedPreferredMask[c];
          if (!Mask) {
            continue;
          }
          foreach_bit(r, Mask) {
            Classes[c].RegToSSA[r] = nullptr;
          }
          ChainedPreferredMask[c] = 0;
        }
      };

      while (1) {
        auto [CodeNode, IROp] = CodeLast();
        // End of iteration gunk

        // Record preferred registers for SRA. We also record the expected SSA Node
        // owning each register, used below. Since we initialized Class->Available,
        // RegToSSA is otherwise undefined so we can stash our temps there.
        const Ref SRANode = DecodeSRANode(IROp, CodeNode);
        if (SRANode != nullptr) {
          auto Reg = DecodeSRAReg(IROp, CodeNode);

          PreferredReg[IR->GetID(SRANode).Value] = Reg;
          GetClass(Reg)->RegToSSA[Reg.Reg] = SRANode;
          ChainedPreferredMask[Reg.Class] &= ~(1u << Reg.Reg);
        } else if (IROp->Op == OP_GUESTOPCODE || IROp->Op == OP_LOADMEM || IROp->Op == OP_LOADMEMTSO || IROp->Op == OP_STOREMEM ||
                   IROp->Op == OP_STOREMEMTSO || IROp->Op == OP_VBROADCASTFROMMEM || IROp->Op == OP_LOADMEMX87SVEOPTPREDICATE ||
                   IR::HasSideEffects(IROp->Op)) {
          ClearChainedPreferences();
        }

        // Coalescing an SRA store is equivalent to hoisting the store,
        // implying write-after-write and read-after-write hazards. We can only
        // coalesce if there is no intervening load/store (and for chained
        // TiedSource preferences, no intervening GuestOpcode or faulting op).
        //
        // Reset PreferredReg if that is not the case, ensuring SRA correctness.
        PhysicalRegister ValidPref = PhysicalRegister::Invalid();
        if (auto Reg = PreferredReg[IR->GetID(CodeNode).Value]; !Reg.IsInvalid()) {
          if (GetClass(Reg)->RegToSSA[Reg.Reg] != CodeNode) {
            PreferredReg[IR->GetID(CodeNode).Value] = PhysicalRegister::Invalid();
          } else {
            ValidPref = Reg;
            ChainedPreferredMask[Reg.Class] &= ~(1u << Reg.Reg);
          }
        }

        const int NumArgs = IR::GetRAArgs(IROp->Op);
        for (int i = NumArgs - 1; i >= 0; --i) {
          const auto& Arg = IROp->Args[i];
          if (!Arg.IsInvalid()) {
            const uint32_t Index = Arg.ID().Value;
            if (SeenGen[Index] != CurrentSeenGen) {
              SeenGen[Index] = CurrentSeenGen;
              IROp->Args[i].SetKill();
            }
          }
        }

        // Propagate a valid SRA preference backward through a killed TiedSource
        // operand within the same guest instruction so destructive ARM64 ops
        // (e.g. VFCVTN2, VBFCVTN2, VInsElement, VAES*, VSha*) execute in place
        // without an extra register-to-register move.
        if (!ValidPref.IsInvalid() && !IR::HasSideEffects(IROp->Op)) {
          if (const int TiedIdx = GetPropagatableTiedSource(IROp); TiedIdx >= 0 && TiedIdx < NumArgs) {
            const auto TiedArg = IROp->Args[TiedIdx];
            if (!TiedArg.IsInvalid() && !TiedArg.IsImmediate() && TiedArg.HasKill()) {
              auto TiedArgUnmarked = TiedArg;
              TiedArgUnmarked.ClearKill();
              if (IsValidArg(TiedArgUnmarked)) {
                const uint32_t TiedID = TiedArgUnmarked.ID().Value;
                bool AliasesOtherArg = false;
                for (int i = 0; i < NumArgs; ++i) {
                  if (i == TiedIdx || IROp->Args[i].IsInvalid() || IROp->Args[i].IsImmediate()) {
                    continue;
                  }
                  if (IROp->Args[i].ID().Value == TiedID) {
                    AliasesOtherArg = true;
                    break;
                  }
                }
                if (!AliasesOtherArg && PreferredReg[TiedID].IsInvalid()) {
                  Ref TiedNode = IR->GetNode(TiedArgUnmarked);
                  const IROp_Header* TiedOp = IR->GetOp<IROp_Header>(TiedNode);
                  const auto TiedClass = GetRegClassFromNode(TiedOp);
                  const bool ClassMatches =
                    (ValidPref.AsRegClass() == RegClass::GPRFixed && TiedClass == RegClass::GPR) ||
                    (ValidPref.AsRegClass() == RegClass::FPRFixed && TiedClass == RegClass::FPR);
                  const bool IsSRAOp = TiedOp->Op == OP_LOADREGISTER || TiedOp->Op == OP_LOADPF || TiedOp->Op == OP_LOADAF ||
                                       TiedOp->Op == OP_ALLOCATEGPR || TiedOp->Op == OP_ALLOCATEGPRAFTER ||
                                       TiedOp->Op == OP_ALLOCATEFPR;
                  if (ClassMatches && !IsSRAOp) {
                    PreferredReg[TiedID] = ValidPref;
                    GetClass(ValidPref)->RegToSSA[ValidPref.Reg] = TiedNode;
                    ChainedPreferredMask[ValidPref.Class] |= (1u << ValidPref.Reg);
                  }
                }
              }
            }
          }
        }

        // Rest is iteration gunk
        if (CodeLast == CodeBegin) {
          break;
        }
        --CodeLast;
      }
    }

    // NextUses currently contains first use distances, the exact initialization
    // assumed by the forward pass. Do not reset it.

    // Last nontrivial instruction, for merging as we go.
    Ref LastNode = nullptr;
    bool LastNodeSameGuestOpcode = false;

    // Forward pass: Assign registers, spilling & optimizing as we go.
    for (auto [CodeNode, IROp] : IR->GetCode(BlockNode)) {
      bool AnySpilledBeforeThisInstruction = AnySpilled;

      // These do not read or write registers, and must be skipped for merging.
      // Since we'd be doing this check anyway for merging, do the check now so
      // we can skip the rest of the logic too.
      // GuestOpcode marks a guest instruction boundary: keep LastNode for
      // cross-instruction merges (e.g. PushTwo/PopTwo/KillMove), but record
      // that LastNode is no longer in the same guest instruction.
      if (IROp->Op == OP_GUESTOPCODE) {
        LastNodeSameGuestOpcode = false;
        continue;
      }

      if (IROp->Op == OP_INLINECONSTANT) {
        continue;
      }

      // Static registers must be consistent at SRA load/store. Evict to ensure.
      if (auto Node = DecodeSRANode(IROp, CodeNode); Node != nullptr) {
        auto Reg = DecodeSRAReg(IROp, CodeNode);
        RegisterClassData* Class = &Classes[Reg.Class];

        if (!(Class->Available & (1u << Reg.Reg))) {
          Ref Old = Class->RegToSSA[Reg.Reg];

          if (Old != Node) {
            // Before inserting instructions, we need to set the cursor and
            // reset LastNode so we don't merge across an inserted copy.
            // Otherwise, we would erroneously miss the copy when determining if
            // we can merge, and end up unsoundly merging a mov+xchg sequence.
            IREmit->SetWriteCursorBefore(CodeNode);
            LastNode = nullptr;
            LastNodeSameGuestOpcode = false;

            Ref Copy;

            if (Reg.AsRegClass() == RegClass::FPRFixed) {
              IROp_Header* Header = IR->GetOp<IROp_Header>(Old);
              Copy = IREmit->_VMov(Header->Size, OrderedNodeWrapper::FromImmediate(Reg.Raw));
            } else {
              Copy = IREmit->_Copy(OrderedNodeWrapper::FromImmediate(Reg.Raw));
            }

            FreeReg(Reg);
            AssignReg(IR->GetOp<IROp_Header>(Copy), BlockIROp, Copy, IROp);
            RemapReg(Old, PhysicalRegister(Copy));
          }
        }
      }

      // Fill all sources that are not already in the register file.
      //
      // This happens before freeing killed sources, since we need all sources in
      // the register file simultaneously.
      //
      // Also update next-use info, again only relevant if we've spilled.
      int NumArgs = IR::GetRAArgs(IROp->Op);

      if (AnySpilledBeforeThisInstruction) {
        for (int s = 0; s < NumArgs; ++s) {
          auto V = IROp->Args[s];
          V.ClearKill();

          if (!IsValidArg(V)) {
            continue;
          }

          Ref Old = IR->GetNode(V);

          SourceIndex--;
          LOGMAN_THROW_A_FMT(SourceIndex >= 0, "Consistent source count");
          NextUses[V.ID().Value] = SourcesNextUses[SourceIndex];

          if (!IsInRegisterFile(Old)) {
            IREmit->SetWriteCursorBefore(CodeNode);
            LastNode = nullptr;
            LastNodeSameGuestOpcode = false;

            Ref Fill = InsertFill(Old);

            AssignReg(IR->GetOp<IROp_Header>(Fill), BlockIROp, Fill, IROp);
            RemapReg(Old, PhysicalRegister(Fill));
          }
        }
      }

      for (int s = 0; s < NumArgs; ++s) {
        if (IROp->Args[s].IsInvalid()) {
          continue;
        }

        bool Kill = IROp->Args[s].HasKill();
        IROp->Args[s].ClearKill();
        const auto ID = IROp->Args[s].ID().Value;
        auto Reg = SSAToReg[ID];

        if (!Reg.IsInvalid()) {
          if (Kill) {
            LOGMAN_THROW_A_FMT(IsInRegisterFile(IR->GetNode(IROp->Args[s])), "sources in file");
            FreeReg(Reg);
            if (HasSpillSlots) {
              if (const uint32_t SlotPlusOne = GetSpillSlot(ID); SlotPlusOne != 0) {
                const uint32_t Slot = SlotPlusOne - 1;
                ClearSpillSlot(ID);
                const int Pool = SpillSlotPool[Slot];
                if (Pool >= 0 && SpillSlotInUse[Slot]) {
                  SpillSlotInUse[Slot] = 0;
                  FreeSpillSlots[Pool].PushBack(Slot);
                }
              }
            }
          }

          IROp->Args[s].SetImmediate(Reg.Raw);
        }
      }

      // Assign destinations.
      if (GetHasDest(IROp->Op) && PhysicalRegister(CodeNode).IsInvalid()) {
        if (AssignReg(IROp, BlockIROp, CodeNode, IROp)) {
          LastNode = nullptr;
          LastNodeSameGuestOpcode = false;
        }
      }

      if (IsTrivial(CodeNode, IROp)) {
        // Delete instructions that only exist for RA
        IREmit->RemovePostRA(CodeNode);
      } else if (LastNode && TryPostRAMerge(LastNode, CodeNode, IROp, LastNodeSameGuestOpcode)) {
        // Merge adjacent instructions
        IREmit->RemovePostRA(LastNode);
        LastNode = nullptr;
        LastNodeSameGuestOpcode = false;
      } else {
        LastNode = CodeNode;
        LastNodeSameGuestOpcode = true;
      }
    }

    if (AnySpilled) {
      LOGMAN_THROW_A_FMT(SourceIndex == 0, "Consistent source count in block");
      for (uint32_t Slot : ActiveSpillSlots) {
        if (SpillSlotInUse[Slot]) {
          SpillSlotInUse[Slot] = 0;
          FreeSpillSlots[SpillSlotPool[Slot]].PushBack(Slot);
        }
      }
      ActiveSpillSlots.clear();
    }
  }

  PreferredReg.clear();
  SSAToReg.clear();
  if (HasSpillSlots) [[unlikely]] {
    SpillSlotPool.clear();
    SpillSlotInUse.clear();
    ActiveSpillSlots.clear();
    for (auto& Queue : FreeSpillSlots) {
      Queue.Clear();
    }
  }

  IR->GetHeader()->PostRA = true;
}

void SetRegisterAllocationPassGenerationsForTest(RegisterAllocationPass* Pass, uint8_t SeenGenVal, uint32_t SpillSlotsGenVal);
void SetRegisterAllocationPassGenerationsForTest(RegisterAllocationPass* Pass, uint8_t SeenGenVal, uint32_t SpillSlotsGenVal) {
  static_cast<ConstrainedRAPass*>(Pass)->SetGenerationsForTest(SeenGenVal, SpillSlotsGenVal);
}

fextl::unique_ptr<IR::Pass> CreateRegisterAllocationPass(const CPUIDEmu* CPUID) {
  return fextl::make_unique<ConstrainedRAPass>(CPUID);
}
} // namespace FEXCore::IR
