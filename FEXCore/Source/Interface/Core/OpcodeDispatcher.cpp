// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-to-ir, opcodes|dispatcher-implementations
desc: Handles x86/64 ops to IR, no-pf opt, local-flags opt
$end_info$
*/

#include "FEXCore/Core/HostFeatures.h"
#include "FEXCore/Utils/Telemetry.h"
#include "Interface/Context/Context.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/IR/IR.h>
#include <FEXCore/Utils/EnumUtils.h>
#include <FEXCore/Utils/LogManager.h>

#include <FEXHeaderUtils/BitUtils.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace FEXCore::IR {

using X86Tables::OpToIndex;

#define OpcodeArgs [[maybe_unused]] FEXCore::X86Tables::DecodedOp Op

void OpDispatchBuilder::SyscallOp(OpcodeArgs, bool IsSyscallInst) {
  // Calculate flags early.
  CalculateDeferredFlags();

  const auto GPRSize = GetGPROpSize();
  auto NewRIP = GetRelocatedPC(Op, -Op->InstSize);
  _StoreContextGPR(GPRSize, NewRIP, offsetof(FEXCore::Core::CPUState, rip));

  if (IsSyscallInst) {
    // If this is the `Syscall` instruction rather than `int 0x80` then we need to do some additional work.
    // RCX = RIP after this instruction
    // R11 = EFlags
    // Calculate flags.
    CalculateDeferredFlags();

    auto RFLAG = GetPackedRFLAG();
    StoreGPRRegister(X86State::REG_R11, RFLAG, OpSize::i64Bit);

    auto RIPAfterInst = GetRelocatedPC(Op);
    StoreGPRRegister(X86State::REG_RCX, RIPAfterInst, OpSize::i64Bit);
  }

  FlushRegisterCache();
  _Syscall();
}

void OpDispatchBuilder::ThunkOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  uint8_t* sha256 = (uint8_t*)(Op->PC + 2);

  if (Is64BitMode) {
    // x86-64 ABI puts the function argument in RDI
    Thunk(LoadGPRRegister(X86State::REG_RDI), *reinterpret_cast<SHA256Sum*>(sha256));
  } else {
    // x86 fastcall ABI puts the function argument in ECX
    Thunk(LoadGPRRegister(X86State::REG_RCX), *reinterpret_cast<SHA256Sum*>(sha256));
  }

  auto NewRIP = Pop(GPRSize);

  // Store the new RIP
  ExitFunction(NewRIP, BranchHint::Return);
  BlockSetRIP = true;
}

void OpDispatchBuilder::LEAOp(OpcodeArgs) {
  // LEA specifically ignores segment prefixes
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto OpAddr = X86Tables::DecodeFlags::GetOpAddr(Op->Flags, 0);
  OpSize DstSize {};

  if (Is64BitMode) {
    DstSize = OpAddr == X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST  ? OpSize::i16Bit :
              OpAddr == X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST ? OpSize::i64Bit :
                                                                          OpSize::i32Bit;
  } else {
    DstSize = OpAddr == X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST ? OpSize::i16Bit : OpSize::i32Bit;
  }

  auto Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags, {.LoadData = false, .AllowUpperGarbage = SrcSize > DstSize});
  StoreResultGPR_WithOpSize(Op, Op->Dest, Src, DstSize);
}

void OpDispatchBuilder::NOPOp(OpcodeArgs) {}

void OpDispatchBuilder::RETOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();

  Ref SP = _RMWHandle(LoadGPRRegister(X86State::REG_RSP));
  Ref NewRIP = Pop(GPRSize, SP);

  if (Op->OP == 0xC2) {
    auto Offset = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
    SP = Add(GPRSize, SP, Offset);
  }

  // Store the new stack pointer
  StoreGPRRegister(X86State::REG_RSP, SP);

  // Store the new RIP
  ExitFunction(NewRIP, BranchHint::Return);
  BlockSetRIP = true;
}

/*
stack contains:
Size of each member is 64-bit, 32-bit, or 16-bit depending on operating size
RIP
CS
EFLAGS
RSP
SS
*/
void OpDispatchBuilder::IRETOp(OpcodeArgs) {
  // Operand Size override unsupported!
  if ((Op->Flags & X86Tables::DecodeFlags::FLAG_OPERAND_SIZE) != 0) {
    LogMan::Msg::EFmt("IRET only implemented for 64bit and 32bit sizes");
    DecodeFailure = true;
    return;
  }

  const auto GPRSize = GetGPROpSize();

  Ref SP = _RMWHandle(LoadGPRRegister(X86State::REG_RSP));

  // RIP (64/32/16 bits)
  auto NewRIP = Pop(GPRSize, SP);
  // CS (lower 16 used)
  auto NewSegmentCS = Pop(GPRSize, SP);
  _StoreContextGPR(OpSize::i16Bit, NewSegmentCS, offsetof(FEXCore::Core::CPUState, cs_idx));
  UpdatePrefixFromSegment(NewSegmentCS, FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX);

  // eflags (lower 16 used)
  SetPackedRFLAG(false, Pop(GPRSize, SP));

  if (Is64BitMode) {
    // RSP and SS only happen in 64-bit mode or if this is a CPL mode jump!
    // FEX doesn't support a CPL mode switch, so don't need to worry about this on 32-bit
    StoreGPRRegister(X86State::REG_RSP, Pop(GPRSize, SP));

    // ss
    auto NewSegmentSS = Pop(GPRSize, SP);
    _StoreContextGPR(OpSize::i16Bit, NewSegmentSS, offsetof(FEXCore::Core::CPUState, ss_idx));
    UpdatePrefixFromSegment(NewSegmentSS, FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX);
  } else {
    // Store the stack in 32-bit mode
    StoreGPRRegister(X86State::REG_RSP, SP);
  }

  // Also checks TF
  ExitFunction(NewRIP, BranchHint::Serialize);
  BlockSetRIP = true;
}

void OpDispatchBuilder::CallbackReturnOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  // Store the new RIP
  _CallbackReturn();
  auto NewRIP = _LoadContextGPR(GPRSize, offsetof(FEXCore::Core::CPUState, rip));
  // This ExitFunction won't actually get hit but needs to exist
  ExitFunction(NewRIP);
  BlockSetRIP = true;
}

void OpDispatchBuilder::SecondaryALUOp(OpcodeArgs) {
  FEXCore::IR::IROps IROp, AtomicIROp;
#define OPD(group, prefix, Reg) (((group - FEXCore::X86Tables::TYPE_GROUP_1) << 6) | (prefix) << 3 | (Reg))
  switch (Op->OP) {
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x80), 0):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x81), 0):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x82), 0):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x83), 0):
    IROp = FEXCore::IR::IROps::OP_ADD;
    AtomicIROp = FEXCore::IR::IROps::OP_ATOMICFETCHADD;
    break;
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x80), 1):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x81), 1):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x82), 1):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x83), 1):
    IROp = FEXCore::IR::IROps::OP_OR;
    AtomicIROp = FEXCore::IR::IROps::OP_ATOMICFETCHOR;
    break;
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x80), 4):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x81), 4):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x82), 4):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x83), 4):
    IROp = FEXCore::IR::IROps::OP_ANDWITHFLAGS;
    AtomicIROp = FEXCore::IR::IROps::OP_ATOMICFETCHAND;
    break;
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x80), 5):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x81), 5):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x82), 5):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x83), 5):
    IROp = FEXCore::IR::IROps::OP_SUB;
    AtomicIROp = FEXCore::IR::IROps::OP_ATOMICFETCHSUB;
    break;
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x80), 6):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x81), 6):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x82), 6):
  case OPD(FEXCore::X86Tables::TYPE_GROUP_1, OpToIndex(0x83), 6):
    IROp = FEXCore::IR::IROps::OP_XOR;
    AtomicIROp = FEXCore::IR::IROps::OP_ATOMICFETCHXOR;
    break;
  default:
    IROp = FEXCore::IR::IROps::OP_LAST;
    AtomicIROp = FEXCore::IR::IROps::OP_LAST;
    LogMan::Msg::EFmt("Unknown ALU Op: 0x{:x}", Op->OP);
    DecodeFailure = true;
    return;
  };
#undef OPD

  ALUOp(Op, IROp, AtomicIROp, 1, false);
}

void OpDispatchBuilder::ADCOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX) {
  // Calculate flags early.
  CalculateDeferredFlags();

  Ref Src = LoadSourceGPR(Op, Op->Src[SrcIndex], Op->Flags, {.AllowUpperGarbage = true});
  const auto Size = OpSizeFromDst(Op);
  const auto OpSize = std::max(OpSize::i32Bit, Size);

  Ref Before {};
  if (DestIsLockedMem(Op)) {
    auto ALUOp = IncrementByCarry(OpSize, Src);
    HandledLock = true;

    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    Before = _AtomicFetchAdd(Size, ALUOp, DestMem);
  } else if (DestRAX) {
    Before = LoadGPRRegister(X86State::REG_RAX, OpSizeFromSrc(Op), 0, true);
  } else if (Op->Dest.IsGPR() && Op->Src[SrcIndex].IsGPR() && Op->Dest.Data.GPR == Op->Src[SrcIndex].Data.GPR) {
    // A second read of AH..BH would emit a distinct shift, hiding the self-add.
    Before = Src;
  } else {
    Before = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  }

  Ref Result;
  uint64_t ConstSrc {};
  const uint64_t SrcMask = Size == OpSize::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;
  if (!DestIsLockedMem(Op) && Size >= OpSize::i32Bit && IsValueConstant(WrapNode(Src), &ConstSrc) && (ConstSrc & SrcMask) == 0) {
    HandleNZCV_RMW();
    RectifyCarryInvert(true);
    Result = _AdcZeroWithFlags(OpSize, Before);
    if (APFLG()) {
      CalculatePFAFFromHost(Result);
    } else {
      SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Before);
      CalculatePF(Result);
    }
    CFInverted = false;
  } else {
    Result = CalculateFlags_ADC(Size, Before, Src);
  }

  if (DestRAX) {
    StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Result, OpSizeFromDst(Op));
  } else if (!DestIsLockedMem(Op)) {
    StoreResultGPR(Op, Result);
  }
}

void OpDispatchBuilder::SBBOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX) {
  // Calculate flags early.
  CalculateDeferredFlags();

  Ref Src = LoadSourceGPR(Op, Op->Src[SrcIndex], Op->Flags, {.AllowUpperGarbage = true});
  const auto Size = OpSizeFromDst(Op);
  const auto OpSize = std::max(OpSize::i32Bit, Size);

  Ref Result {};
  Ref Before {};
  if (DestIsLockedMem(Op)) {
    HandledLock = true;

    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    auto SrcPlusCF = IncrementByCarry(OpSize, Src);
    Before = _AtomicFetchSub(Size, SrcPlusCF, DestMem);
  } else if (DestRAX) {
    Before = LoadGPRRegister(X86State::REG_RAX, OpSizeFromSrc(Op), 0, true);
  } else {
    Before = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  }

  Result = CalculateFlags_SBB(Size, Before, Src);

  if (DestRAX) {
    StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Result, OpSizeFromDst(Op));
  } else if (!DestIsLockedMem(Op)) {
    StoreResultGPR(Op, Result);
  }
}

void OpDispatchBuilder::SALCOp(OpcodeArgs) {
  CalculateDeferredFlags(true);

  auto Result = NZCVSelect(OpSize::i32Bit, CondClass::UGE /* CF = 1 */, _InlineConstant(0xffffffff), _InlineConstant(0));

  // This inserts in to the low 8-bits.
  StoreGPRRegister(X86State::REG_RAX, Result, OpSizeFromDst(Op));
}

void OpDispatchBuilder::PUSHOp(OpcodeArgs) {
  if (Op->OP == 0xE8) {
    // Synthetic nested inlined-leaf call/return boundary emitted by Frontend::TryInlineTinyLeafCall.
    if (Op->OPRaw == 0x68) {
      EmitInlinedLeafPushReturn(Op);
    } else if (Op->OPRaw == 0x6A) {
      EmitInlinedLeafWriteReturn(Op);
    } else if (Op->OPRaw == 0xC3) {
      EmitInlinedLeafPopReturn();
    }
    return;
  }

  const auto Size = OpSizeFromSrc(Op);

  Push(Size, LoadSourceGPR(Op, Op->Src[0], Op->Flags));
}

void OpDispatchBuilder::PUSHREGOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Push(Size, LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true}));
}

void OpDispatchBuilder::PUSHAOp(OpcodeArgs) {
  // 32bit only
  const auto Size = OpSizeFromSrc(Op);
  LeaveBlockAtOnce();

  Ref OldSP = _Copy(LoadGPRRegister(X86State::REG_RSP));

  Push(Size, LoadGPRRegister(X86State::REG_RAX));
  Push(Size, LoadGPRRegister(X86State::REG_RCX));
  Push(Size, LoadGPRRegister(X86State::REG_RDX));
  Push(Size, LoadGPRRegister(X86State::REG_RBX));
  Push(Size, OldSP);
  Push(Size, LoadGPRRegister(X86State::REG_RBP));
  Push(Size, LoadGPRRegister(X86State::REG_RSI));
  Push(Size, LoadGPRRegister(X86State::REG_RDI));
}

void OpDispatchBuilder::PUSHSegmentOp(OpcodeArgs, uint32_t SegmentReg) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);

  Ref Src {};
  if (!Is64BitMode) {
    switch (SegmentReg) {
    case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX: {
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, es_idx));
      break;
    }
    case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX: {
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, cs_idx));
      break;
    }
    case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX: {
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, ss_idx));
      break;
    }
    case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX: {
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, ds_idx));
      break;
    }
    case FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX: {
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, fs_idx));
      break;
    }
    case FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX: {
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, gs_idx));
      break;
    }
    default: FEX_UNREACHABLE;
    }
  } else {
    switch (SegmentReg) {
    case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX:
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, es_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX:
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, cs_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX:
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, ss_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX:
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, ds_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX:
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, fs_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX:
      Src = _LoadContextGPR(SrcSize, offsetof(FEXCore::Core::CPUState, gs_cached));
      break;
    default: FEX_UNREACHABLE;
    }
  }

  // Store our value to the new stack location
  // AMD hardware zexts segment selector to 32bit
  // Intel hardware inserts segment selector
  Push(DstSize, Src);
}

void OpDispatchBuilder::POPOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  if (Op->Dest.IsGPR()) {
    Ref Value = Pop(Size);
    StoreResultGPR(Op, Value);
    return;
  }

  // A memory destination is addressed with the incremented stack pointer when
  // RSP is its base, but a store that faults leaves RSP unchanged: the
  // instruction restarts. Load and store without updating RSP in place, and
  // write the new stack pointer only after the store, so the fault context
  // still holds the old one.
  const auto GPRSize = GetGPROpSize();
  Ref OldSP = LoadGPRRegister(X86State::REG_RSP);
  Ref Value = _LoadMemGPRAutoTSO(Size, OldSP, Size);

  const auto& Dest = Op->Dest;
  AddressMode A = DecodeAddress(Op, Dest, MemoryAccessType::DEFAULT, false /* IsLoad */);
  const bool RSPBase =
    ((Dest.IsGPRIndirect() || Dest.IsGPRIndirectRelocation()) && Dest.Data.GPRIndirect.GPR == X86State::REG_RSP) ||
    ((Dest.IsSIB() || Dest.IsSIBRelocation()) && Dest.Data.SIB.Base == X86State::REG_RSP);
  if (RSPBase) {
    if (!A.Base && A.BaseGPR != AddressMode::InvalidGPR) {
      A.Base = LoadGPRRegister(A.BaseGPR, GPRSize);
      A.BaseGPR = AddressMode::InvalidGPR;
    }
    A.Base = Add(GPRSize, A.Base, IR::OpSizeToSize(Size));
    A.Cacheable = false;
  }
  _StoreMemAutoTSO(RegClass::GPR, Size, A, Value, Size);

  StoreGPRRegister(X86State::REG_RSP, Add(GPRSize, OldSP, IR::OpSizeToSize(Size)));
}

void OpDispatchBuilder::POPAOp(OpcodeArgs) {
  // 32bit only
  const auto Size = OpSizeFromSrc(Op);

  Ref SP = _RMWHandle(LoadGPRRegister(X86State::REG_RSP));

  StoreGPRRegister(X86State::REG_RDI, Pop(Size, SP), Size);
  StoreGPRRegister(X86State::REG_RSI, Pop(Size, SP), Size);
  StoreGPRRegister(X86State::REG_RBP, Pop(Size, SP), Size);

  // Skip loading RSP because it'll be correct at the end
  SP = _RMWHandle(Add(OpSize::i64Bit, SP, IR::OpSizeToSize(Size)));

  StoreGPRRegister(X86State::REG_RBX, Pop(Size, SP), Size);
  StoreGPRRegister(X86State::REG_RDX, Pop(Size, SP), Size);
  StoreGPRRegister(X86State::REG_RCX, Pop(Size, SP), Size);
  StoreGPRRegister(X86State::REG_RAX, Pop(Size, SP), Size);

  // Store the new stack pointer
  StoreGPRRegister(X86State::REG_RSP, SP);
}

void OpDispatchBuilder::POPSegmentOp(OpcodeArgs, uint32_t SegmentReg) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto DstSize = OpSizeFromDst(Op);

  auto NewSegment = Pop(SrcSize);

  switch (SegmentReg) {
  case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX:
    _StoreContextGPR(DstSize, NewSegment, offsetof(FEXCore::Core::CPUState, es_idx));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX:
    _StoreContextGPR(DstSize, NewSegment, offsetof(FEXCore::Core::CPUState, cs_idx));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX: {
    // Unset the 'active' bit in the packed TF, skipping the single step exception after this instruction
    auto PackedTF = _LoadContextGPR(OpSize::i8Bit, ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_TF_RAW_LOC));
    _StoreContextGPR(OpSize::i8Bit, _And(OpSize::i32Bit, PackedTF, Constant(1)),
                     ARRAY_OFFSETOF(FEXCore::Core::CPUState, flags, FEXCore::X86State::RFLAG_TF_RAW_LOC));
    _StoreContextGPR(DstSize, NewSegment, offsetof(FEXCore::Core::CPUState, ss_idx));
    break;
  }
  case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX:
    _StoreContextGPR(DstSize, NewSegment, offsetof(FEXCore::Core::CPUState, ds_idx));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX:
    _StoreContextGPR(DstSize, NewSegment, offsetof(FEXCore::Core::CPUState, fs_idx));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX:
    _StoreContextGPR(DstSize, NewSegment, offsetof(FEXCore::Core::CPUState, gs_idx));
    break;
  default: break; // Do nothing
  }

  UpdatePrefixFromSegment(NewSegment, SegmentReg);
}

void OpDispatchBuilder::LEAVEOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto OperandSize = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_OPERAND_SIZE) ? OpSize::i16Bit : GPRSize;

  // First we move RBP in to RSP and then behave effectively like a pop
  auto SP = _RMWHandle(LoadGPRRegister(X86State::REG_RBP));
  auto NewGPR = Pop(OperandSize, SP);

  // Store the new stack pointer
  StoreGPRRegister(X86State::REG_RSP, SP, GPRSize);

  // Store what we loaded to RBP
  StoreGPRRegister(X86State::REG_RBP, NewGPR, OperandSize);
}

void OpDispatchBuilder::CALLOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();

  BlockSetRIP = true;

  const auto ConstantPC = GetRelocatedPC(Op);

  if (Op->Src[0].IsLiteralLiveSMC()) {
    const uint64_t NextRIP = Op->PC + Op->InstSize;
    Ref RelExt = LiveSMCDisplacement(Op->Src[0].Data.LiteralPatchable.Width);
    Ref Target = Add(GPRSize, Constant(NextRIP), RelExt);

    // Push the return address after reading the guest displacement.
    Push(GPRSize, ConstantPC);

    ExitFunction(Target, BranchHint::Call, ConstantPC, [&]() {
      auto CallReturnJumpTarget = JumpTargets.find(NextRIP);
      if (CallReturnJumpTarget != JumpTargets.end() && CallReturnJumpTarget->second.IsEntryPoint) {
        return CallReturnJumpTarget->second.BlockEntry;
      }
      return InvalidNode;
    }());
    return;
  }

  // Call instruction only uses up to 32-bit signed displacement
  const int64_t TargetOffset = Op->Src[0].Literal();

  // Push the return address.
  Push(GPRSize, ConstantPC);

  if (TargetOffset != 0) {
    // Store the RIP
    const uint64_t NextRIP = Op->PC + Op->InstSize;

    ExitRelocatedPC(Op, TargetOffset, BranchHint::Call, ConstantPC, [&]() {
      auto CallReturnJumpTarget = JumpTargets.find(NextRIP);
      if (CallReturnJumpTarget != JumpTargets.end() && CallReturnJumpTarget->second.IsEntryPoint) {
        return CallReturnJumpTarget->second.BlockEntry;
      }
      return InvalidNode;
    }());
  } else {
    NeedsBlockEnd = true;
  }
}

void OpDispatchBuilder::CALLAbsoluteOp(OpcodeArgs) {
  BlockSetRIP = true;

  const auto Size = OpSizeFromSrc(Op);
  const bool IsDevirtualized = HasBlockDevirtualizedBranch && BlockDevirtualizedPC == Op->PC;
  Ref JMPPCOffset = IsDevirtualized ? _InlineConstant(BlockDevirtualizedTarget) : LoadSourceGPR(Op, Op->Src[0], Op->Flags);

  // Push the return address.
  auto ConstantPC = GetRelocatedPC(Op);
  Push(Size, ConstantPC);

  // Store the RIP
  const uint64_t NextRIP = Op->PC + Op->InstSize;
  ExitFunction(JMPPCOffset, BranchHint::Call, ConstantPC, [&]() {
    auto CallReturnJumpTarget = JumpTargets.find(NextRIP);
    if (CallReturnJumpTarget != JumpTargets.end() && CallReturnJumpTarget->second.IsEntryPoint) {
      return CallReturnJumpTarget->second.BlockEntry;
    }
    return InvalidNode;
  }());
}

std::optional<CondClass> OpDispatchBuilder::DecodeNZCVCondition(uint8_t OP) {
  switch (OP) {
  case 0x0: { // JO - Jump if OF == 1
    return CondClass::FU;
  }
  case 0x1: { // JNO - Jump if OF == 0
    return CondClass::FNU;
  }
  case 0x2: { // JC - Jump if CF == 1
    return CFInverted ? CondClass::ULT : CondClass::UGE;
  }
  case 0x3: { // JNC - Jump if CF == 0
    return CFInverted ? CondClass::UGE : CondClass::ULT;
  }
  case 0x4: { // JE - Jump if ZF == 1
    return CondClass::EQ;
  }
  case 0x5: { // JNE - Jump if ZF == 0
    return CondClass::NEQ;
  }
  case 0x6: { // JNA - Jump if CF == 1 || ZF == 1
    // With CF, we want (C == 0 || Z == 1). By De Morgan's, that's
    // equivalent to !(C == 1 && Z == 0). That's .ls
    RectifyCarryInvert(true);
    return CondClass::ULE;
  }
  case 0x7: { // JA - Jump if CF == 0 && ZF == 0
    // With CF inverted, we want (C == 1 && Z == 0). That's .hi
    RectifyCarryInvert(true);
    return CondClass::UGT;
  }
  case 0x8: { // JS - Jump if SF == 1
    return CondClass::MI;
  }
  case 0x9: { // JNS - Jump if SF == 0
    return CondClass::PL;
  }
  case 0xC: { // SF <> OF
    return CondClass::SLT;
  }
  case 0xD: { // SF = OF
    return CondClass::SGE;
  }
  case 0xE: { // ZF = 1 || SF <> OF
    return CondClass::SLE;
  }
  case 0xF: { // ZF = 0 && SF = OF
    return CondClass::SGT;
  }
  default:
    // Other conditions do not map directly, caller gets to deal with it.
    return std::nullopt;
  }
}

static bool ParityJumpIsJP(uint8_t OP) {
  LOGMAN_THROW_A_FMT(OP == 0xA || OP == 0xB, "JP or JNP");
  return OP == 0xA;
}

Ref OpDispatchBuilder::SelectCC0All1(uint8_t OP) {
  if (auto Cond = DecodeNZCVCondition(OP); Cond) {
    // Use raw select since DecodeNZCVCondition handles the carry invert
    return _NZCVSelect(OpSize::i64Bit, *Cond, _InlineConstant(~0ULL), _InlineConstant(0));
  } else {
    // Raw value contains inverted PF in bottom bit
    return _Sbfe(OpSize::i64Bit, 1, 0, LoadPFRaw(false, ParityJumpIsJP(OP)));
  }
}

void OpDispatchBuilder::SETccOp(OpcodeArgs) {
  CalculateDeferredFlags(true);

  Ref SrcCond;
  if (auto Cond = DecodeNZCVCondition(Op->OP & 0xf); Cond) {
    // Use raw select since DecodeNZCVCondition handles the carry invert
    SrcCond = _NZCVSelect01(*Cond);
  } else {
    SrcCond = LoadPFRaw(true, ParityJumpIsJP(Op->OP & 0xf));
  }

  StoreResultGPR(Op, SrcCond);
}

void OpDispatchBuilder::CMOVOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto OP = Op->OP & 0xF;
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto ResultSize = std::max(OpSize::i32Bit, SrcSize);

  // Self-CMOV (`cmovcc r, r`) with a register source never faults and never changes the low bits.
  // In 64-bit mode, 32-bit `cmovcc r32, r32` still unconditionally zero-extends to 64 bits.
  if (Op->Src[0].IsGPR() && Op->Dest.IsGPR() && Op->Src[0].Data.GPR == Op->Dest.Data.GPR) {
    if (GPRSize == OpSize::i64Bit && SrcSize == OpSize::i32Bit) {
      Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GPRSize, Op->Flags, {.AllowUpperGarbage = true});
      StoreResultGPR(Op, Dest);
    }
    return;
  }

  CalculateDeferredFlags(true);

  const uint64_t SrcMask = SrcSize == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(SrcSize)) - 1);
  const uint64_t AllOnes = ResultSize == OpSize::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;

  // Check whether a GPR operand holds an intra-block constant that folds directly into
  // ARM64 conditional select / increment / invert with xzr/wzr (0, 1, or all-ones).
  auto TryInlineSelectConst = [&](const X86Tables::DecodedOperand& Operand, uint64_t& OutVal) -> bool {
    if (!Operand.IsGPR() || Operand.Data.GPR.GPR >= 16) {
      return false;
    }
    Ref Def = RegCache.LastDef[GPR0Index + Operand.Data.GPR.GPR];
    if (!Def) {
      return false;
    }
    const auto* DefHeader = GetOpHeader(WrapNode(Def));
    if (DefHeader->Op != OP_CONSTANT) {
      return false;
    }
    const auto* ConstOp = DefHeader->C<IR::IROp_Constant>();
    if (ConstOp->Pad != ConstPad::NoPad) {
      return false;
    }
    const uint64_t Masked = ConstOp->Constant & SrcMask;
    if (Masked == 0) {
      OutVal = 0;
      return true;
    }
    if (Masked == 1) {
      OutVal = 1;
      return true;
    }
    if (Masked == SrcMask) {
      OutVal = AllOnes;
      return true;
    }
    return false;
  };

  uint64_t DestConst {}, SrcConst {};
  uint64_t DestRawConst {};
  bool DestIsConst = TryInlineSelectConst(Op->Dest, DestConst);
  bool SrcIsConst = TryInlineSelectConst(Op->Src[0], SrcConst);
  if (DestIsConst) {
    DestRawConst = GetOpHeader(WrapNode(RegCache.LastDef[GPR0Index + Op->Dest.Data.GPR.GPR]))->C<IR::IROp_Constant>()->Constant;
  }

  if (DestIsConst && SrcIsConst) {
    if (DestConst == SrcConst) {
      if (GPRSize == OpSize::i64Bit && SrcSize == OpSize::i32Bit && (DestRawConst >> 32) != 0) {
        StoreResultGPR(Op, Constant(DestConst & SrcMask));
      }
      return;
    }
    // Single-instruction cset/csetm requires one operand to be 0.
    // For (1, -1) or (-1, 1), keep Src in a register and inline Dest so dead Dest setup can be eliminated.
    if (DestConst != 0 && SrcConst != 0) {
      SrcIsConst = false;
    }
  }

  // If Dest was materialized as an inlineable constant (0, 1, or -1) earlier in this block
  // and this 32/64-bit register-source CMOV unconditionally overwrites Dest without reading it,
  // remove the now-dead prior StoreRegister (and unused Constant) when nothing in between can
  // read/write Dest or fault.
  if (DestIsConst && SrcSize >= OpSize::i32Bit && Op->Src[0].IsGPR() && Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR < 16) {
    const uint8_t DestGPR = Op->Dest.Data.GPR.GPR;
    const Ref DeadDestConst = RegCache.LastDef[GPR0Index + DestGPR];
    if (DeadDestConst && ((RegCache.Written | RegCache.Cached) & (1ULL << DestGPR)) == 0) {
      auto IsNonFaultingGPRFlagOp = [](IROps CheckOp) -> bool {
        switch (CheckOp) {
        case OP_GUESTOPCODE:
        case OP_LOADREGISTER:
        case OP_STOREREGISTER:
        case OP_LOADPF:
        case OP_LOADAF:
        case OP_STOREPF:
        case OP_STOREAF:
        case OP_STOREAPFLG:
        case OP_INVALIDATEFLAGS:
        case OP_CONSTANT:
        case OP_INLINECONSTANT:
        case OP_ALLOCATEGPR:
        case OP_ALLOCATEFPR:
        case OP_ALLOCATEGPRAFTER:
        case OP_SUBNZCV:
        case OP_ADDNZCV:
        case OP_ADCNZCV:
        case OP_SBBNZCV:
        case OP_TESTNZ:
        case OP_TESTZ:
        case OP_CMPPAIRZ:
        case OP_CONDADDNZCV:
        case OP_CONDSUBNZCV:
        case OP_RMIFNZCV:
        case OP_CARRYINVERT:
        case OP_SETSMALLNZV:
        case OP_AXFLAG:
        case OP_PARITY:
        case OP_LOADNZCV:
        case OP_LOADNZCVONLY:
        case OP_STORENZCV:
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
        case OP_NOT:
        case OP_AND:
        case OP_ANDWITHFLAGS:
        case OP_ANDN:
        case OP_ANDSHIFT:
        case OP_OR:
        case OP_ORLSHL:
        case OP_ORLSHR:
        case OP_ORNROR:
        case OP_XOR:
        case OP_XORSHIFT:
        case OP_XORNSHIFT:
        case OP_LSHL:
        case OP_LSHR:
        case OP_ASHR:
        case OP_ROR:
        case OP_EXTR:
        case OP_BFE:
        case OP_SBFE:
        case OP_BFI:
        case OP_BFXIL:
        case OP_MUL:
        case OP_UMUL:
        case OP_MULADD:
        case OP_MULSUB:
        case OP_MULH:
        case OP_UMULH:
        case OP_SELECT:
        case OP_NZCVSELECT:
        case OP_NZCVSELECTINCREMENT:
        case OP_COPY: return true;
        default: return false;
        }
      };

      const Ref End = GetWriteCursor();
      const uint8_t DestPhysRaw = PhysicalRegister(RegClass::GPRFixed, DestGPR).Raw;
      Ref StoreNode = nullptr;
      Ref Cursor = End;
      for (uint32_t Steps = 0; Steps < 64 && Cursor; ++Steps) {
        const auto* Hdr = GetOpHeader(WrapNode(Cursor));
        if (Hdr->Op == OP_STOREREGISTER && Cursor->Reg == DestPhysRaw) {
          if (Hdr->C<IR::IROp_StoreRegister>()->Value == WrapNode(DeadDestConst) && Cursor->GetUses() == 0) {
            StoreNode = Cursor;
          }
          break;
        }
        if (!IsNonFaultingGPRFlagOp(Hdr->Op)) {
          break;
        }
        if (Hdr->Op == OP_LOADREGISTER) {
          const auto* LoadOp = Hdr->C<IR::IROp_LoadRegister>();
          if ((LoadOp->Class == RegClass::GPR || LoadOp->Class == RegClass::GPRFixed) && LoadOp->Reg == DestGPR) {
            break;
          }
        }
        if (Cursor == DeadDestConst || Cursor->Header.Previous.IsInvalid()) {
          break;
        }
        Cursor = UnwrapNode(Cursor->Header.Previous);
      }

      if (StoreNode) {
        Remove(StoreNode);
        if (DeadDestConst->GetUses() == 0) {
          bool HeldElsewhere = CachedNZCV == DeadDestConst || PendingAF.Src1 == DeadDestConst || PendingAF.Src2 == DeadDestConst ||
                               LazyPF == DeadDestConst || LazyAF == DeadDestConst || LazyPFInv == DeadDestConst ||
                               FloatCompareRAX == DeadDestConst || FloatCompareAH == DeadDestConst || FloatComparePF == DeadDestConst ||
                               CapturedSwitchIndex == DeadDestConst || CapturedSwitchBase == DeadDestConst;
          if (!HeldElsewhere) {
            uint64_t CachedMask = RegCache.Cached & ~(1ULL << DestGPR);
            while (CachedMask != 0) {
              const uint32_t Idx = std::countr_zero(CachedMask);
              CachedMask &= CachedMask - 1;
              if (RegCache.Value[Idx] == DeadDestConst) {
                HeldElsewhere = true;
                break;
              }
            }
          }
          if (!HeldElsewhere) {
            for (const Ref FlagVal : X87FlagCache.Value) {
              if (FlagVal == DeadDestConst) {
                HeldElsewhere = true;
                break;
              }
            }
          }
          if (!HeldElsewhere) {
            const unsigned Limit = std::min(NrConstants, 32u);
            for (unsigned i = 0; i < Limit; ++i) {
              if (ConstantRefs[i] == DeadDestConst) {
                ConstantMetas[i].MaxBytes = -1;
                ConstantRefs[i] = nullptr;
              }
            }
            ClearRegCacheDefReferences(DeadDestConst);
            Remove(DeadDestConst);
          }
        }
      }
    }
  }

  // Destination is always a GPR.
  Ref Dest = DestIsConst ? Ref(_InlineConstant(DestConst)) : LoadSourceGPR_WithOpSize(Op, Op->Dest, GPRSize, Op->Flags);
  Ref Src {}, SrcCond {};
  if (SrcIsConst) {
    Src = _InlineConstant(SrcConst);
  } else if (Op->Src[0].IsGPR()) {
    Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], GPRSize, Op->Flags);
  } else {
    Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
  }

  if (auto Cond = DecodeNZCVCondition(OP); Cond) {
    // Use raw select since DecodeNZCVCondition handles the carry invert
    SrcCond = _NZCVSelect(ResultSize, *Cond, Src, Dest);
  } else {
    const bool IsJP = ParityJumpIsJP(OP);
    if (FloatComparePF) {
      SaveNZCV();
      _TestNZ(OpSize::i32Bit, FloatComparePF, _InlineConstant(1ULL << 9));
      SrcCond = _NZCVSelect(ResultSize, IsJP ? CondClass::NEQ : CondClass::EQ, Src, Dest);
    } else if (APFLG() && !LazyPF && !LazyPFInv) {
      CurrentHeader->ReadsParity = true;
      Ref NZCV = GetNZCV();
      SaveNZCV();
      _TestNZ(OpSize::i32Bit, NZCV, _InlineConstant(1ULL << APFLG_PF_BIT));
      SrcCond = _NZCVSelect(ResultSize, IsJP ? CondClass::NEQ : CondClass::EQ, Src, Dest);
    } else {
      // Raw value contains inverted PF in bottom bit
      const bool InvertCond = !IsJP && APFLG() && !LazyPFInv;
      Ref Cmp = LoadPFRaw(false, InvertCond ? true : IsJP);
      SaveNZCV();

      // Because we're only clobbering NZCV internally, we ignore all carry flag
      // shenanigans and just use the raw test and raw select.
      _TestNZ(OpSize::i32Bit, Cmp, _InlineConstant(1));
      SrcCond = _NZCVSelect(ResultSize, InvertCond ? CondClass::EQ : CondClass::NEQ, Src, Dest);
    }
  }

  StoreResultGPR(Op, SrcCond);
}

// A branch to the next instruction needs no flag or register flush.
// FinishOp emits the edge if decoding still stopped at a block boundary.
static bool IsFixedFallthrough(X86Tables::DecodedOp Op) {
  return Op->Src[0].IsLiteral() && Op->Src[0].Literal() == 0;
}

void OpDispatchBuilder::CondJUMPOp(OpcodeArgs) {
  if (Multiblock && Is64BitMode && IsFixedFallthrough(Op)) {
    return;
  }

  const Ref FloatPF = FloatComparePF;

  // Calculate flags early.
  CalculateDeferredFlags();

  BlockSetRIP = true;

  if (Op->Src[0].IsLiteralLiveSMC()) {
    const auto GPRSize = GetGPROpSize();
    const uint64_t NextRIP = Op->PC + Op->InstSize;
    Ref RelExt = LiveSMCDisplacement(Op->Src[0].Data.LiteralPatchable.Width);
    Ref NextPC = Constant(NextRIP);
    Ref TakenPC = Add(GPRSize, NextPC, RelExt);
    Ref TargetPC {};
    const uint8_t OP = Op->OP & 0xF;
    if (const auto Cond = DecodeNZCVCondition(OP)) {
      TargetPC = _NZCVSelect(GPRSize, *Cond, TakenPC, NextPC);
    } else {
      const bool IsJP = ParityJumpIsJP(OP);
      if (FloatPF) {
        SaveNZCV();
        _TestNZ(OpSize::i32Bit, FloatPF, _InlineConstant(1ULL << 9));
        TargetPC = _NZCVSelect(GPRSize, IsJP ? CondClass::NEQ : CondClass::EQ, TakenPC, NextPC);
      } else if (APFLG() && !LazyPF) {
        CurrentHeader->ReadsParity = true;
        Ref NZCV = GetNZCV();
        SaveNZCV();
        _TestNZ(OpSize::i32Bit, NZCV, _InlineConstant(1ULL << APFLG_PF_BIT));
        TargetPC = _NZCVSelect(GPRSize, IsJP ? CondClass::NEQ : CondClass::EQ, TakenPC, NextPC);
      } else {
        // Bit 0 is PF when LoadPFRaw(..., true) is used.
        // SaveNZCV preserves guest flags across _TestNZ so ExitFunction restores them intact.
        Ref PFBit = LoadPFRaw(false, true);
        SaveNZCV();
        _TestNZ(OpSize::i32Bit, PFBit, _InlineConstant(1));
        TargetPC = _NZCVSelect(GPRSize, IsJP ? CondClass::NEQ : CondClass::EQ, TakenPC, NextPC);
      }
    }
    ExitFunction(TargetPC);
    return;
  }

  // Jump instruction only uses up to 32-bit signed displacement
  int64_t TargetOffset = Op->Src[0].Literal();
  uint64_t InstRIP = Op->PC + Op->InstSize;
  uint64_t Target = InstRIP + TargetOffset;

  if (GetGPROpSize() == OpSize::i32Bit) {
    // If the GPRSize is 4 then we need to be careful about PC wrapping
    if (TargetOffset < 0 && -TargetOffset > InstRIP) {
      // Invert the signed value if we are underflowing
      TargetOffset = 0x1'0000'0000ULL + TargetOffset;
    } else if (TargetOffset >= 0 && Target >= 0x1'0000'0000ULL) {
      // We are overflowing, wrap around
      TargetOffset = TargetOffset - 0x1'0000'0000ULL;
    }
    Target &= 0xFFFFFFFFU;
  }

  if (AlwaysLeave) {
    // Both ways are exits. Choosing the address needs no blocks for them.
    if (const auto Cond = DecodeNZCVCondition(Op->OP & 0xF)) {
      const auto TakenPC = GetRelocatedPC(Op, TargetOffset);
      const auto NextPC = GetRelocatedPC(Op);
      ExitFunction(_NZCVSelect(GetGPROpSize(), *Cond, TakenPC, NextPC));
      return;
    }
  }

  FlushRegisterCache();
  auto TrueBlock = JumpTargets.find(Target);
  auto FalseBlock = JumpTargets.find(Op->PC + Op->InstSize);

  auto CurrentBlock = GetCurrentBlock();

  {
    IRPair<IR::IROp_CondJump> CondJump_;
    auto OP = Op->OP & 0xF;
    auto Cond = DecodeNZCVCondition(OP);
    if (Cond) {
      // State was already flushed above.
      CondJump_ = _CondJump(InvalidNode, InvalidNode, InvalidNode, InvalidNode, *Cond, OpSize::iInvalid, true);
    } else {
      LOGMAN_THROW_A_FMT(OP == 0xA || OP == 0xB, "only PF left");
      CondJump_ = FloatPF ? CondJumpBit(FloatPF, 9, OP == 0xA) : CondJumpBit(LoadPFRaw(false, false), 0, OP == 0xB);
    }

    // Taking branch block
    if (TrueBlock != JumpTargets.end()) {
      SetTrueJumpTarget(CondJump_, TrueBlock->second.BlockEntry);
    } else {
      auto JumpTarget = CreateNewCodeBlockAtEnd();
      SetTrueJumpTarget(CondJump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op, TargetOffset);
    }

    // Failure to take branch
    if (FalseBlock != JumpTargets.end()) {
      SetFalseJumpTarget(CondJump_, FalseBlock->second.BlockEntry);
    } else {
      // Place it after this block for fallthrough optimization
      auto JumpTarget = CreateNewCodeBlockAfter(CurrentBlock);
      SetFalseJumpTarget(CondJump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op);
    }
  }
}

void OpDispatchBuilder::CondJUMPRCXOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  BlockSetRIP = true;
  auto JcxGPRSize = GetGPROpSize();
  JcxGPRSize = (Op->Flags & X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE) ? (JcxGPRSize >> 1) : JcxGPRSize;

  uint64_t Target = Op->PC + Op->InstSize + Op->Src[0].Literal();

  const bool Is32BitIn64Bit = (JcxGPRSize == OpSize::i32Bit && GetGPROpSize() == OpSize::i64Bit);
  Ref CondReg = Is32BitIn64Bit ? LoadGPRRegister(X86State::REG_RCX, OpSize::i64Bit, 0, true) : LoadGPRRegister(X86State::REG_RCX, JcxGPRSize);

  auto TrueBlock = JumpTargets.find(Target);
  auto FalseBlock = JumpTargets.find(Op->PC + Op->InstSize);

  auto CurrentBlock = GetCurrentBlock();

  {
    auto CondJump_ = Is32BitIn64Bit ? CondJump(CondReg, Constant(0), InvalidNode, InvalidNode, CondClass::EQ, OpSize::i32Bit) :
                                      CondJump(CondReg, CondClass::EQ);

    // Taking branch block
    if (TrueBlock != JumpTargets.end()) {
      SetTrueJumpTarget(CondJump_, TrueBlock->second.BlockEntry);
    } else {
      auto JumpTarget = CreateNewCodeBlockAtEnd();
      SetTrueJumpTarget(CondJump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op, Op->Src[0].Literal());
    }

    // Failure to take branch
    if (FalseBlock != JumpTargets.end()) {
      SetFalseJumpTarget(CondJump_, FalseBlock->second.BlockEntry);
    } else {
      // Place it after the current block for fallthrough behavior
      auto JumpTarget = CreateNewCodeBlockAfter(CurrentBlock);
      SetFalseJumpTarget(CondJump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op);
    }
  }
}

void OpDispatchBuilder::LoopOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  bool CheckZF = Op->OP != 0xE2;
  bool ZFTrue = Op->OP == 0xE1;

  BlockSetRIP = true;
  auto SrcSize = (Op->Flags & X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE) ? OpSize::i32Bit : OpSize::i64Bit;
  auto OpSize = SrcSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit;

  if (!Is64BitMode) {
    // RCX size is 32-bit or 16-bit when executing in 32-bit mode.
    SrcSize = IR::SizeToOpSize(IR::OpSizeToSize(SrcSize) >> 1);
    OpSize = OpSize::i32Bit;
  }

  uint64_t Target = Op->PC + Op->InstSize + Op->Src[0].Literal();

  Ref CondReg = LoadGPRRegister(X86State::REG_RCX, SrcSize, 0, SrcSize == OpSize);
  CondReg = Sub(OpSize, CondReg, 1);
  // With the address size prefix in 64-bit mode, this is a write to ECX, which clears the upper half of RCX.
  StoreGPRResultWithZExtSemantics(X86State::REG_RCX, CondReg, SrcSize);

  // If LOOPE then jumps to target if RCX != 0 && ZF == 1
  // If LOOPNE then jumps to target if RCX != 0 && ZF == 0
  //
  // To handle efficiently, smash RCX to zero if ZF is wrong (1 csel).
  if (CheckZF) {
    const auto cond = ZFTrue ? CondClass::EQ : CondClass::NEQ;
    CondReg = NZCVSelect(OpSize, cond, CondReg, _InlineConstant(0));
  }

  CalculateDeferredFlags();
  auto TrueBlock = JumpTargets.find(Target);
  auto FalseBlock = JumpTargets.find(Op->PC + Op->InstSize);

  {
    auto CondJump_ = CondJump(CondReg);

    // Taking branch block
    if (TrueBlock != JumpTargets.end()) {
      SetTrueJumpTarget(CondJump_, TrueBlock->second.BlockEntry);
    } else {
      auto JumpTarget = CreateNewCodeBlockAtEnd();
      SetTrueJumpTarget(CondJump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op, Op->Src[0].Literal());
    }

    // Failure to take branch
    if (FalseBlock != JumpTargets.end()) {
      SetFalseJumpTarget(CondJump_, FalseBlock->second.BlockEntry);
    } else {
      // Place after this block for fallthrough behavior
      auto JumpTarget = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetFalseJumpTarget(CondJump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op);
    }
  }
}

void OpDispatchBuilder::JUMPOp(OpcodeArgs) {
  if (Multiblock && Is64BitMode && IsFixedFallthrough(Op)) {
    return;
  }

  // Calculate flags early.
  CalculateDeferredFlags();

  BlockSetRIP = true;

  if (Op->Src[0].IsLiteralLiveSMC()) {
    const auto GPRSize = GetGPROpSize();
    const uint64_t NextRIP = Op->PC + Op->InstSize;
    Ref RelExt = LiveSMCDisplacement(Op->Src[0].Data.LiteralPatchable.Width);
    ExitFunction(Add(GPRSize, Constant(NextRIP), RelExt));
    return;
  }

  // Jump instruction only uses up to 32-bit signed displacement
  int64_t TargetOffset = Op->Src[0].Literal();
  uint64_t InstRIP = Op->PC + Op->InstSize;
  uint64_t TargetRIP = InstRIP + TargetOffset;

  if (GetGPROpSize() == OpSize::i32Bit) {
    // If the GPRSize is 4 then we need to be careful about PC wrapping
    if (TargetOffset < 0 && -TargetOffset > InstRIP) {
      // Invert the signed value if we are underflowing
      TargetOffset = 0x1'0000'0000ULL + TargetOffset;
    } else if (TargetOffset >= 0 && TargetRIP >= 0x1'0000'0000ULL) {
      // We are overflowing, wrap around
      TargetOffset = TargetOffset - 0x1'0000'0000ULL;
    }

    TargetRIP &= 0xFFFFFFFFU;
  }

  // This is just an unconditional relative literal jump
  if (Multiblock) {
    auto JumpBlock = JumpTargets.find(TargetRIP);
    if (JumpBlock != JumpTargets.end()) {
      Jump(JumpBlock->second.BlockEntry);
    } else {
      // If the block isn't a jump target then we need to create an exit block
      auto Jump_ = Jump();

      // Place after this block for fallthrough behavior
      auto JumpTarget = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetJumpTarget(Jump_, JumpTarget);
      EmitExitStubBlock(JumpTarget, Op, TargetOffset);
    }
  } else {
    ExitRelocatedPC(Op, TargetOffset);
  }
}

void OpDispatchBuilder::JUMPAbsoluteOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  BlockSetRIP = true;

  if (Multiblock && CurrentBlockSwitchTable && CurrentBlockSwitchTable->JmpPC == Op->PC) {
    const auto& Table = *CurrentBlockSwitchTable;
    std::array<OrderedNodeWrapper, FEXCore::Frontend::Decoder::MAX_SWITCH_JUMP_TABLE_CASES> TargetWrappers;
    bool AllTargetsPresent = Table.Count >= FEXCore::Frontend::Decoder::MIN_SWITCH_JUMP_TABLE_CASES &&
                             Table.Count <= FEXCore::Frontend::Decoder::MAX_SWITCH_JUMP_TABLE_CASES;
    for (uint16_t i = 0; AllTargetsPresent && i < Table.Count; ++i) {
      auto It = JumpTargets.find(Table.CaseTargets[i]);
      if (It == JumpTargets.end()) {
        AllTargetsPresent = false;
      } else {
        TargetWrappers[i] = WrapNode(It->second.BlockEntry);
      }
    }

    const bool NeedCapturedIndex = Table.IndexOverwrittenBeforeJmp;
    const bool NeedCapturedBase = Table.GuardBaseReg != FEXCore::X86State::REG_INVALID && Table.BaseOverwrittenBeforeJmp;
    const bool CaptureValid = (!NeedCapturedIndex || (CapturedSwitchIndex && CapturedSwitchBlock == CurrentCodeBlock)) &&
                              (!NeedCapturedBase || (CapturedSwitchBase && CapturedSwitchBlock == CurrentCodeBlock));

    if (AllTargetsPresent && CaptureValid) {
      const bool IsMemIndirectJmp = Table.IsMemIndirectJmp;
      const uint8_t TargetReg = Table.TargetReg;
      Ref IdxRef = NeedCapturedIndex ? CapturedSwitchIndex : LoadGPRRegister(Table.IndexReg);

      if (Table.GuardBaseReg != FEXCore::X86State::REG_INVALID) {
        Ref BaseRef = NeedCapturedBase ? CapturedSwitchBase : LoadGPRRegister(Table.GuardBaseReg);
        Ref ExpectedBaseRef = Table.BaseIsRIPRelative ? _EntrypointOffset(Table.IndexSize, static_cast<int64_t>(Table.ExpectedBase - Entry)) :
                                                        Constant(Table.ExpectedBase);
        Ref BaseDiff = _Xor(Table.IndexSize, BaseRef, ExpectedBaseRef);
        const uint32_t Shift = std::countr_zero(std::bit_ceil<uint32_t>(Table.Count));
        // Fold any non-zero bit of BaseDiff above bit (Shift - 1) without clobbering flags or splitting the block.
        IdxRef = _Orlshl(Table.IndexSize, IdxRef, BaseDiff, Shift);
        IdxRef = _Orlshr(Table.IndexSize, IdxRef, BaseDiff, Shift);
      }

      auto FallbackBlock = CreateNewCodeBlockAtEnd();
      const uint32_t TableOffset = AllocateSwitchJumpTable(std::span<const OrderedNodeWrapper> {TargetWrappers.data(), Table.Count});
      SwitchJump(Table.IndexSize, IdxRef, FallbackBlock, TableOffset, Table.Count);

      SetCurrentCodeBlock(FallbackBlock);
      StartNewBlock();
      StartGuestInstruction(Op->PC - Entry, true);
      if (IsMemIndirectJmp) {
        ExitFunction(LoadSourceGPR(Op, Op->Src[0], Op->Flags));
      } else {
        ExitFunction(LoadGPRRegister(TargetReg));
      }
      return;
    }
  }

  if (HasBlockDevirtualizedBranch && BlockDevirtualizedPC == Op->PC) {
    ExitFunction(_InlineConstant(BlockDevirtualizedTarget));
    return;
  }

  // This is just an unconditional jump
  // This uses ModRM to determine its location
  // No way to use this effectively in multiblock
  auto RIPOffset = LoadSourceGPR(Op, Op->Src[0], Op->Flags);

  // Store the new RIP
  ExitFunction(RIPOffset);
}

void OpDispatchBuilder::JUMPFARIndirectOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  BlockSetRIP = true;
  // This is just an unconditional jump
  // This uses ModRM to determine its location
  // No way to use this effectively in multiblock
  Ref Src = MakeSegmentAddress(Op, Op->Dest);
  AddressMode SrcCS = {.Base = Src, .Offset = 4, .AddrSize = OpSize::i64Bit};
  auto RIPOffset = _LoadMemGPRAutoTSO(OpSize::i32Bit, Src, OpSize::i8Bit);
  auto NewSegmentCS = _LoadMemGPRAutoTSO(OpSize::i16Bit, SrcCS, OpSize::i8Bit);

  // Set up the new CSSegment.
  _StoreContextGPR(OpSize::i16Bit, NewSegmentCS, offsetof(FEXCore::Core::CPUState, cs_idx));
  UpdatePrefixFromSegment(NewSegmentCS, FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX);

  // Store the new RIP
  ExitFunction(RIPOffset);
}

void OpDispatchBuilder::CALLFARIndirectOp(OpcodeArgs) {
  const auto SrcSize = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REX_WIDENING ? OpSize::i64Bit : OpSize::i32Bit;

  // Calculate flags early.
  CalculateDeferredFlags();

  BlockSetRIP = true;

  Ref Src = MakeSegmentAddress(Op, Op->Dest);
  AddressMode SrcCS = {.Base = Src, .Offset = 4, .AddrSize = OpSize::i64Bit};
  auto RIPOffset = _LoadMemGPRAutoTSO(OpSize::i32Bit, Src, OpSize::i8Bit);
  auto NewSegmentCS = _LoadMemGPRAutoTSO(OpSize::i16Bit, SrcCS, OpSize::i8Bit);
  auto CurrentCS = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, cs_idx));

  auto NewRIP = GetRelocatedPC(Op);

  // Push the current CS
  Push(SrcSize, CurrentCS);

  // Push the return address.
  Push(SrcSize, NewRIP);

  // Set up the new CSSegment.
  _StoreContextGPR(OpSize::i16Bit, NewSegmentCS, offsetof(FEXCore::Core::CPUState, cs_idx));
  UpdatePrefixFromSegment(NewSegmentCS, FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX);

  // Store the new RIP
  ExitFunction(RIPOffset);
}

void OpDispatchBuilder::RETFARIndirectOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto SrcSize = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REX_WIDENING ? OpSize::i64Bit : OpSize::i32Bit;

  Ref SP = _RMWHandle(LoadGPRRegister(X86State::REG_RSP));
  Ref NewRIP = Pop(SrcSize, SP);
  Ref NewSegmentCS = Pop(SrcSize, SP);

  // Optional SP offset.
  if (Op->Src[0].IsLiteral()) {
    SP = Add(GPRSize, SP, Op->Src[0].Literal());
  }

  // Store the new stack pointer
  StoreGPRRegister(X86State::REG_RSP, SP);

  _StoreContextGPR(OpSize::i16Bit, NewSegmentCS, offsetof(FEXCore::Core::CPUState, cs_idx));
  UpdatePrefixFromSegment(NewSegmentCS, FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX);

  // Store the new RIP
  ExitFunction(NewRIP);
  BlockSetRIP = true;
}

void OpDispatchBuilder::TESTOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX) {
  // TEST is an instruction that does an AND between the sources
  // Result isn't stored in result, only writes to flags
  Ref Src = LoadSourceGPR(Op, Op->Src[SrcIndex], Op->Flags, {.AllowUpperGarbage = true});
  const bool SameGPR = !DestRAX && Op->Dest.IsGPR() && Op->Src[SrcIndex].IsGPR() && Op->Dest.Data.GPR.GPR == Op->Src[SrcIndex].Data.GPR.GPR &&
                       Op->Dest.Data.GPR.HighBits == Op->Src[SrcIndex].Data.GPR.HighBits;
  Ref Dest {};
  if (DestRAX) {
    Dest = LoadGPRRegister(X86State::REG_RAX, OpSizeFromSrc(Op), 0, true);
  } else if (SameGPR) {
    Dest = Src;
  } else {
    Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  }

  const auto Size = OpSizeFromDst(Op);
  LOGMAN_THROW_A_FMT(Size >= IR::OpSize::i8Bit && Size <= IR::OpSize::i64Bit, "Invalid size");

  uint64_t Const;
  bool AlwaysNonnegative = false;
  if (IsValueConstant(WrapNode(Src), &Const)) {
    const uint64_t Mask = Size == OpSize::i64Bit ? ~0ULL : ((1ull << IR::OpSizeAsBits(Size)) - 1);
    Const &= Mask;

    if (Const == 0 && (DestRAX || Op->Dest.IsGPR())) {
      // `test r, 0` always yields 0: SF=0, ZF=1, CF=0, OF=0, PF=1, AF=undef.
      HandleNZ00Write();
      InvalidateAF();
      auto Zero = _InlineConstant(0);
      CalculatePFAFFromHost(_SubWithFlags(OpSize::i32Bit, Zero, Zero));
      CFInverted = true;
      AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
      return;
    }

    // Optimize out masking constants
    if (Const == Mask) {
      Src = Dest;
    }

    // Optimize test with non-sign bits
    AlwaysNonnegative = (Const & (1ull << (IR::OpSizeAsBits(Size) - 1))) == 0;
  }

  if (Dest == Src) {
    // Optimize out the AND.
    SetNZP_ZeroCV(Size, Src);
  } else if (Size < OpSize::i32Bit && AlwaysNonnegative) {
    // If we know the result is always nonnegative, we can use a 32-bit test.
    auto Res = _And(OpSize::i32Bit, Dest, Src);
    if (APFLG()) {
      SetNZP_ZeroCV(OpSize::i32Bit, Res);
    } else {
      CalculatePF(Res);
      SetNZ_ZeroCV(OpSize::i32Bit, Res);
    }
  } else {
    HandleNZ00Write();
    CalculatePFAFFromHost(_AndWithFlags(Size, Dest, Src));
  }

  InvalidateAF();
  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);

  if (FloatCompareAH && RegCache.LastDef[GPR0Index + X86State::REG_RAX] == FloatCompareRAX && !DestRAX && Size == OpSize::i8Bit &&
      Op->Dest.IsGPR() && Op->Dest.Data.GPR.HighBits && Op->Dest.Data.GPR.GPR == X86State::REG_RAX &&
      IsValueConstant(WrapNode(Src), &Const) && Const == 0x44) {
    FloatComparePF = FloatCompareAH;
  }
}

void OpDispatchBuilder::ARPLOp(OpcodeArgs) {
  // ARPL r/m16, r16
  // If the RPL field in the destination selector is less privileged than the
  // RPL field in the source selector, then adjust destination RPL to match
  // source RPL and set ZF=1. Otherwise ZF=0 and destination is unchanged.
  //
  // Only ZF is modified by ARPL.
  constexpr auto Size = OpSize::i16Bit;

  Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, Size, Op->Flags, {.AllowUpperGarbage = true});
  Ref Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], Size, Op->Flags, {.AllowUpperGarbage = true});

  // RPL is the low two bits of the selector.
  Ref DestRPL = _Bfe(OpSize::i32Bit, 2, 0, Dest);
  Ref SrcRPL = _Bfe(OpSize::i32Bit, 2, 0, Src);

  // NeedUpdate is 1 when DestRPL < SrcRPL, else 0.
  Ref NeedUpdate = _Select(OpSize::i32Bit, OpSize::i32Bit, CondClass::ULT, DestRPL, SrcRPL, _InlineConstant(1), _InlineConstant(0));
  SetRFLAG<FEXCore::X86State::RFLAG_ZF_RAW_LOC>(NeedUpdate);

  // Compute adjusted destination selector: (Dest & ~3) | SrcRPL.
  auto NewDest = _Bfxil(OpSize::i32Bit, 2, 0, Dest, SrcRPL);

  // Conditionally select updated selector based on NeedUpdate.
  Ref FinalDest = _Select(OpSize::i32Bit, OpSize::i32Bit, CondClass::NEQ, NeedUpdate, Constant(0), NewDest, Dest);
  StoreResultGPR_WithOpSize(Op, Op->Dest, FinalDest, Size);
}

void OpDispatchBuilder::MOVSXDOp(OpcodeArgs) {
  // This instruction is a bit special
  // if SrcSize == 2
  //  Then lower 16 bits of destination is written without changing the upper 48 bits
  // else /* Size == 4 */
  //  if REX_WIDENING:
  //   Sext(32, Src)
  //  else
  //   Zext(32, Src)
  //
  auto Size = std::min<IR::OpSize>(OpSize::i32Bit, OpSizeFromSrc(Op));
  bool Sext = (Size != OpSize::i16Bit) && Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REX_WIDENING;

  Ref Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], Size, Op->Flags, {.AllowUpperGarbage = Size == OpSize::i32Bit});
  if (Size == OpSize::i16Bit) {
    // This'll make sure to insert in to the lower 16bits without modifying upper bits
    StoreResultGPR_WithOpSize(Op, Op->Dest, Src, Size);
  } else if (Sext) {
    // With REX.W then Sext
    Src = _Sbfe(OpSize::i64Bit, IR::OpSizeAsBits(Size), 0, Src);
    StoreResultGPR(Op, Src);
  } else {
    // Without REX.W then Zext (store result implicitly zero extends)
    StoreResultGPR_WithOpSize(Op, Op->Dest, Src, Size);
  }
}

void OpDispatchBuilder::MOVSXOp(OpcodeArgs) {
  // Load garbage in upper bits, since we're sign extending anyway
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  // Sign-extend to DstSize and zero-extend to the register size, using a fast
  // path for 32-bit dests where the native 32-bit Sbfe zero extends the top.
  const auto DstSize = OpSizeFromDst(Op);
  Src = _Sbfe(DstSize == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, IR::OpSizeAsBits(Size), 0, Src);
  StoreResultGPR(Op, Op->Dest, Src);
}

void OpDispatchBuilder::MOVZXOp(OpcodeArgs) {
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
  // Store result implicitly zero extends
  StoreResultGPR(Op, Src);
}

void OpDispatchBuilder::CMPOp(OpcodeArgs, uint32_t SrcIndex, bool DestRAX) {
  // CMP is an instruction that does a SUB between the sources
  // Result isn't stored in result, only writes to flags
  const bool SameGPR =
    Op->Src[SrcIndex].IsGPR() && (DestRAX ? (Op->Src[SrcIndex].Data.GPR.GPR == X86State::REG_RAX && !Op->Src[SrcIndex].Data.GPR.HighBits) :
                                            (Op->Dest.IsGPR() && Op->Dest.Data.GPR == Op->Src[SrcIndex].Data.GPR));
  if (SameGPR) {
    // `cmp r, r` always computes 0: SF=0, ZF=1, CF=0, OF=0, PF=1, AF=0.
    // Avoids reading the register (breaks false deps) and skips narrow shift compares.
    HandleNZ00Write();
    auto Zero = _InlineConstant(0);
    Ref SubZero = _SubWithFlags(OpSize::i32Bit, Zero, Zero);
    CalculatePFAFFromHost(SubZero);
    if (!APFLG()) {
      SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Constant(0));
    }
    CFInverted = true;
    return;
  }

  Ref Src = LoadSourceGPR(Op, Op->Src[SrcIndex], Op->Flags, {.AllowUpperGarbage = true});
  Ref Dest {};
  if (DestRAX) {
    Dest = LoadGPRRegister(X86State::REG_RAX, OpSizeFromSrc(Op), 0, true);
  } else {
    Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  }
  CalculateFlags_SUB(OpSizeFromSrc(Op), Dest, Src);
}

void OpDispatchBuilder::CQOOp(OpcodeArgs) {
  auto Size = OpSizeFromSrc(Op);
  Ref Src = LoadGPRRegister(X86State::REG_RAX, Size, 0, true);
  Ref Upper = _Sbfe(std::max(OpSize::i32Bit, Size), 1, GetSrcBitSize(Op) - 1, Src);
  StoreGPRResultWithZExtSemantics(X86State::REG_RDX, Upper, Size);
}

std::optional<Ref> OpDispatchBuilder::XCHGOpImpl(OpcodeArgs, Ref Src) {
  if (DestIsMem(Op)) {
    HandledLock = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK) != 0;

    Ref Dest = MakeSegmentAddress(Op, Op->Dest);
    if (IsMonoBackpatcherBlock) {
      _MonoBackpatcherWrite(OpSizeFromSrc(Op), Src, Dest);
    } else {
      return _AtomicSwap(OpSizeFromSrc(Op), Src, Dest);
    }
    return std::nullopt;
  } else {
    // AllowUpperGarbage: OK to allow as it will be overwritten by StoreResult.
    Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

    // Swap the contents
    // Order matters here since we don't want to swap context contents for one that effects the other
    StoreResultGPR(Op, Op->Dest, Src);
    return Dest;
  }
}

void OpDispatchBuilder::XCHGOp(OpcodeArgs) {
  // AllowUpperGarbage: OK to allow as it will be overwritten by StoreResult.
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  auto Res = XCHGOpImpl(Op, Src);
  if (Res) {
    StoreResultGPR(Op, Op->Src[0], *Res);
  }
}

void OpDispatchBuilder::XCHGRAXOp(OpcodeArgs) {
  // Load both the source and the destination
  if (Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR == FEXCore::X86State::REG_RAX) {
    // This is one heck of a sucky special case
    // If we are the 0x90 XCHG opcode (Meaning source is GPR RAX)
    // and destination register is ALSO RAX
    // and in this very specific case we are 32bit or above
    // Then this is a no-op
    // This is because 0x90 without a prefix is technically `xchg eax, eax`
    // But this would result in a zext on 64bit, which would ruin the no-op nature of the instruction
    // So x86-64 spec mandates this special case that even though it is a 32bit instruction and
    // is supposed to zext the result, it is a true no-op
    //
    // x86 spec text here:
    //
    //    XCHG (E)AX, (E)AX (encoded instruction byte is 90H) is an alias for
    //    NOP regardless of data size prefixes, including REX.W.
    //
    // Note that also includes 16-bit so we don't gate this on size. The
    // sequence (66 90) is a valid two-byte nop that we also ignore.
    if (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX) {
      // If this instruction has a REP prefix then this is architecturally
      // defined to be a `PAUSE` instruction. On older processors this ends up
      // being a true `REP NOP` which is why they stuck this here.
      _Yield();
    }
    return;
  }

  // AllowUpperGarbage: OK to allow as it will be overwritten by StoreResult.
  Ref Src = LoadGPRRegister(X86State::REG_RAX, OpSize::iInvalid, 0, true);
  auto Res = XCHGOpImpl(Op, Src);
  if (Res) {
    StoreGPRResultWithZExtSemantics(X86State::REG_RAX, *Res, OpSizeFromDst(Op));
  }
}

void OpDispatchBuilder::CDQOp(OpcodeArgs) {
  const auto DstSize = OpSizeFromDst(Op);
  const auto SrcSize = DstSize / 2;
  Ref Src = LoadGPRRegister(X86State::REG_RAX, SrcSize, 0, true);

  Src = _Sbfe(DstSize <= OpSize::i32Bit ? OpSize::i32Bit : OpSize::i64Bit, IR::OpSizeAsBits(SrcSize), 0, Src);

  // This inserts in to the low 16-bits.
  StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Src, DstSize);
}

void OpDispatchBuilder::SAHFOp(OpcodeArgs) {
  // Extract AH
  Ref Src = LoadGPRRegister(X86State::REG_RAX, OpSize::i8Bit, 8);

  // Store the lower 8 bits in to RFLAGS.
  // SetPackedRFLAG(true, ...) only consumes bits 0 (CF), 2 (PF), 4 (AF), 6 (ZF), and 7 (SF);
  // reserved bits 1, 3, and 5 are synthesized on read by GetPackedRFLAG/LAHF.
  SetPackedRFLAG(true, Src);
}
void OpDispatchBuilder::LAHFOp(OpcodeArgs) {
  if (FloatCompareFlags) {
    // How 32-bit code from MSVC starts a float `==`: ucomiss; lahf; test ah, 0x44; jp.
    // AH has one of four values, and ZF and the inverted CF choose it. All of them have bit 1 set, so bit 9 of the shifted table says
    // whether another value follows. Only the one for equal operands is last, so that bit is the PF of the TEST.
    constexpr uint32_t Less = 0x03, Greater = 0x02, Unordered = 0x47, Equal = 0x42;
    constexpr uint32_t Table = Less | (Greater << 8) | (Unordered << 16) | (Equal << 24);

    RectifyCarryInvert(true);
    // Z is bit 30 and C bit 29, so this is the index times eight.
    Ref Shift = _Lshr(OpSize::i32Bit, CachedNZCV ? CachedNZCV : _LoadNZCVOnly(), Constant(26));
    if (APFLG()) {
      // PF and AF are in bits 26 and 27.
      Shift = _And(OpSize::i32Bit, Shift, _InlineConstant(0b11000));
    }
    Ref AH = _Lshr(OpSize::i32Bit, Constant(Table), Shift);
    StoreGPRRegister(X86State::REG_RAX, AH, OpSize::i8Bit, 8);

    FloatCompareRAX = RegCache.LastDef[GPR0Index + X86State::REG_RAX];
    FloatCompareAH = AH;
    return;
  }

  // Load the lower 8 bits of the Rflags register
  auto RFLAG = GetPackedRFLAG(0xFF);

  // Store the lower 8 bits of the rflags register in to AH
  StoreGPRRegister(X86State::REG_RAX, RFLAG, OpSize::i8Bit, 8);
}

void OpDispatchBuilder::FLAGControlOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  switch (Op->OP) {
  case 0xF5: // CMC
    CarryInvert();
    break;
  case 0xF8: // CLC
    SetCFInverted(Constant(1));
    break;
  case 0xF9: // STC
    SetCFInverted(Constant(0));
    break;
  case 0xFC: // CLD
    // Transformed
    StoreDF(Constant(1));
    break;
  case 0xFD: // STD
    StoreDF(Constant(-1));
    break;
  }
}


void OpDispatchBuilder::MOVSegOp(OpcodeArgs, bool ToSeg) {
  // In x86-64 mode the accesses to the segment registers end up being constant zero moves
  // Aside from FS/GS
  // In x86-64 mode the accesses to segment registers can actually still touch the segments
  // These write to the selector portion of the register
  //
  // FS and GS are specially handled here though
  // AMD documentation is /wrong/ in this regard
  // AMD documentation claims that the MOV to SReg and POP SReg registers will load a 32bit
  // value in to the HIDDEN portions of the FS and GS registers /OR/ ignored if a null selector is
  // selected for the registers
  // This statement is actually untrue, the instructions will /actually/ load 16bits in to the selector portion of the register!
  // Tested on a Zen+ CPU, the selector is the portion that is modified!
  // We don't currently support FS/GS selector modifying, so this needs to be asserted out
  // The loads here also load the selector, NOT the base

  if (ToSeg) {
    Ref Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], OpSize::i16Bit, Op->Flags);

    switch (Op->Dest.Data.GPR.GPR) {
    case FEXCore::X86State::REG_RAX: // ES
    case FEXCore::X86State::REG_R8:  // ES
      _StoreContextGPR(OpSize::i16Bit, Src, offsetof(FEXCore::Core::CPUState, es_idx));
      UpdatePrefixFromSegment(Src, FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX);
      break;
    case FEXCore::X86State::REG_RBX: // DS
    case FEXCore::X86State::REG_R11: // DS
      _StoreContextGPR(OpSize::i16Bit, Src, offsetof(FEXCore::Core::CPUState, ds_idx));
      UpdatePrefixFromSegment(Src, FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX);
      break;
    case FEXCore::X86State::REG_RCX: // CS
    case FEXCore::X86State::REG_R9:  // CS
      // CPL3 can't write to this
      InvalidOp(Op);
      break;
    case FEXCore::X86State::REG_RDX: // SS
    case FEXCore::X86State::REG_R10: // SS
      _StoreContextGPR(OpSize::i16Bit, Src, offsetof(FEXCore::Core::CPUState, ss_idx));
      UpdatePrefixFromSegment(Src, FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX);
      break;
    case FEXCore::X86State::REG_RBP: // GS
    case FEXCore::X86State::REG_R13: // GS
      if (!Is64BitMode) {
        _StoreContextGPR(OpSize::i16Bit, Src, offsetof(FEXCore::Core::CPUState, gs_idx));
        UpdatePrefixFromSegment(Src, FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX);
      } else {
        LogMan::Msg::EFmt("We don't support modifying GS selector in 64bit mode!");
        DecodeFailure = true;
      }
      break;
    case FEXCore::X86State::REG_RSP: // FS
    case FEXCore::X86State::REG_R12: // FS
      if (!Is64BitMode) {
        _StoreContextGPR(OpSize::i16Bit, Src, offsetof(FEXCore::Core::CPUState, fs_idx));
        UpdatePrefixFromSegment(Src, FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX);
      } else {
        LogMan::Msg::EFmt("We don't support modifying FS selector in 64bit mode!");
        DecodeFailure = true;
      }
      break;
    default: UnimplementedOp(Op); return;
    }
  } else {
    Ref Segment {};

    switch (Op->Src[0].Data.GPR.GPR) {
    case FEXCore::X86State::REG_RAX: // ES
    case FEXCore::X86State::REG_R8:  // ES
      Segment = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, es_idx));
      break;
    case FEXCore::X86State::REG_RBX: // DS
    case FEXCore::X86State::REG_R11: // DS
      Segment = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, ds_idx));
      break;
    case FEXCore::X86State::REG_RCX: // CS
    case FEXCore::X86State::REG_R9:  // CS
      Segment = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, cs_idx));
      break;
    case FEXCore::X86State::REG_RDX: // SS
    case FEXCore::X86State::REG_R10: // SS
      Segment = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, ss_idx));
      break;
    case FEXCore::X86State::REG_RBP: // GS
    case FEXCore::X86State::REG_R13: // GS
      if (Is64BitMode) {
        Segment = Constant(0);
      } else {
        Segment = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, gs_idx));
      }
      break;
    case FEXCore::X86State::REG_RSP: // FS
    case FEXCore::X86State::REG_R12: // FS
      if (Is64BitMode) {
        Segment = Constant(0);
      } else {
        Segment = _LoadContextGPR(OpSize::i16Bit, offsetof(FEXCore::Core::CPUState, fs_idx));
      }
      break;
    default: UnimplementedOp(Op); return;
    }
    if (DestIsMem(Op)) {
      // If the destination is memory then we always store 16-bits only
      StoreResultGPR_WithOpSize(Op, Op->Dest, Segment, OpSize::i16Bit);
    } else {
      // If the destination is a GPR then we follow register storing rules
      StoreResultGPR(Op, Segment);
    }
  }
}

void OpDispatchBuilder::MOVOffsetOp(OpcodeArgs) {
  switch (Op->OP) {
  case 0xA0:
  case 0xA1: {
    // Source is memory(literal)
    // Dest is GPR
    auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.ForceLoad = true});
    StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Src, OpSizeFromDst(Op));
    break;
  }
  case 0xA2:
  case 0xA3: {
    // Source is GPR
    // Dest is memory(literal)
    Ref Src = LoadGPRRegister(X86State::REG_RAX);

    // This one is a bit special since the destination is a literal
    // So the destination gets stored in Src[1]
    StoreResultGPR(Op, Op->Src[0], Src);
    break;
  }
  }
}

void OpDispatchBuilder::CPUIDOp(OpcodeArgs) {
  BlockSetRIP = true;

  // Calculate flags early.
  CalculateDeferredFlags();

  // Similar to Syscall. Store the RIP to the start of the instruction.
  // CPUID operation will modify the RIP itself.
  const auto GPRSize = GetGPROpSize();
  auto NewRIP = GetRelocatedPC(Op, -Op->InstSize);
  _StoreContextGPR(GPRSize, NewRIP, offsetof(FEXCore::Core::CPUState, rip));

  FlushRegisterCache();
  _CPUID(Op->InstSize);
}

uint32_t OpDispatchBuilder::GetConstantShift(X86Tables::DecodedOp Op, bool Is1Bit) {
  if (Is1Bit) {
    return 1;
  } else {
    // x86 masks the shift by 0x3F or 0x1F depending on size of op
    const auto Size = OpSizeFromSrc(Op);
    uint64_t Mask = Size == OpSize::i64Bit ? 0x3F : 0x1F;

    return Op->Src[1].Literal() & Mask;
  }
}

void OpDispatchBuilder::XGetBVOp(OpcodeArgs) {
  Ref Function = LoadGPRRegister(X86State::REG_RCX);

  auto RAX = _AllocateGPR(false);
  auto RDX = _AllocateGPR(false);
  _XGetBV(Function, RAX, RDX);

  StoreGPRRegister(X86State::REG_RAX, RAX);
  StoreGPRRegister(X86State::REG_RDX, RDX);
}

// Reuse immediate lowering when the last RCX write proves the low byte. MOV CL/CX
// inserts a constant into the old register, so the other bits need not be known.
// Keep memory destinations on the variable path, including zero-count RMWs.
static bool TryImmediateShift(OpDispatchBuilder& Builder, X86Tables::DecodedOp Op, Ref RCX, auto Emit) {
  if (!RCX || !Op->Dest.IsGPR()) {
    return false;
  }

  const auto* Def = Builder.GetOpHeader(Builder.WrapNode(RCX));
  if (Def->Op == OP_BFI) {
    const auto* Insert = Def->C<IROp_Bfi>();
    if (Insert->lsb != 0 || Insert->Width < 8) {
      return false;
    }
    Def = Builder.GetOpHeader(Insert->Src);
  }
  if (Def->Op != OP_CONSTANT || Def->C<IROp_Constant>()->Pad != ConstPad::NoPad) {
    return false;
  }

  // Leave the decoded block intact. GetConstantShift applies the operand-size mask.
  auto Immediate = *Op;
  Immediate.Src[1].Type = X86Tables::DecodedOperand::OpType::Literal;
  Immediate.Src[1].Data.Literal = {static_cast<uint8_t>(Def->C<IROp_Constant>()->Constant), 1};
  Emit(&Immediate);
  return true;
}

void OpDispatchBuilder::SHLOp(OpcodeArgs) {
  if (TryImmediateShift(*this, Op, RegCache.LastDef[GPR0Index + X86State::REG_RCX], [&](auto Imm) { SHLImmediateOp(Imm, false); })) {
    return;
  }

  const auto Size = OpSizeFromSrc(Op);
  auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);

  Ref Result = _Lshl(Size == OpSize::i64Bit ? OpSize::i64Bit : OpSize::i32Bit, Dest, Src);
  HandleShift(Op, Result, Dest, ShiftType::LSL, Src);
  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::SHLImmediateOp(OpcodeArgs, bool SHL1Bit) {
  uint64_t Shift = GetConstantShift(Op, SHL1Bit);
  const auto Size = GetSrcBitSize(Op);

  if (Shift == 0 && Op->Dest.IsGPR()) {
    if (Size == 32 && Is64BitMode) {
      ZeroShiftResult(Op);
    }
    return;
  }

  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

  if (Shift == 1) {
    // SHL r/m, 1 matches ADD r/m, r/m for result, SF, ZF, PF, CF (carry-out = old MSB),
    // and OF (old MSB XOR new MSB); AF is architecturally undefined for SHL.
    const auto SrcSize = OpSizeFromSrc(Op);
    HandleNZCVWrite();

    Ref Result;
    if (SrcSize >= OpSize::i32Bit) {
      Result = _AddWithFlags(SrcSize, Dest, Dest);
      CalculatePFAFFromHost(Result);
    } else {
      _AddNZCV(SrcSize, Dest, Dest);
      if (APFLG()) {
        _APFLGFromCompare(Dest, Dest, true);
      }
      Result = Add(OpSize::i32Bit, Dest, Dest);
      if (APFLG()) {
        CalculatePFAFFromHost(Result);
      } else {
        CalculatePF(Result);
      }
    }

    InvalidateAF();
    CFInverted = false;
    CalculateDeferredFlags();
    StoreResultGPR(Op, Result);
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    return;
  }

  Ref Result = _Lshl(Size == 64 ? OpSize::i64Bit : OpSize::i32Bit, Dest, Constant(Shift));

  CalculateFlags_ShiftLeftImmediate(OpSizeFromSrc(Op), Result, Dest, Shift);
  CalculateDeferredFlags();
  StoreResultGPR(Op, Result);
  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::SHROp(OpcodeArgs) {
  if (TryImmediateShift(*this, Op, RegCache.LastDef[GPR0Index + X86State::REG_RCX], [&](auto Imm) { SHRImmediateOp(Imm, false); })) {
    return;
  }

  const auto Size = OpSizeFromSrc(Op);
  auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= OpSize::i32Bit});
  auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);

  auto ALUOp = _Lshr(std::max(OpSize::i32Bit, Size), Dest, Src);
  HandleShift(Op, ALUOp, Dest, ShiftType::LSR, Src);

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::SHRImmediateOp(OpcodeArgs, bool SHR1Bit) {
  const auto Size = GetSrcBitSize(Op);
  const uint64_t Shift = GetConstantShift(Op, SHR1Bit);

  if (Shift == 0 && Op->Dest.IsGPR()) {
    if (Size == 32 && Is64BitMode) {
      ZeroShiftResult(Op);
    }
    return;
  }

  if (Size < 32 && Shift > 0) {
    // Extract surviving bits directly via UBFX instead of zero-extending then shifting (-1 insn).
    auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
    if (Shift < Size) {
      auto ALUOp = _Bfe(OpSize::i32Bit, static_cast<uint8_t>(Size - Shift), static_cast<uint8_t>(Shift), Dest);
      CalculateFlags_ShiftRightImmediate(OpSizeFromSrc(Op), ALUOp, Dest, Shift, nullptr);
      CalculateDeferredFlags();
      StoreResultGPR(Op, ALUOp);
    } else {
      auto Zero = Constant(0);
      if (Shift == Size) {
        // Result is 0, CF = Dest[Size - 1], OF undefined (0).
        CalculateFlags_ShiftRightImmediate(OpSizeFromSrc(Op), Zero, Dest, Shift, nullptr);
      } else {
        // Shift > Size: result is 0, SF=0, ZF=1, CF=0, OF=0, PF=1, AF=undef.
        HandleNZ00Write();
        InvalidateAF();
        auto InlineZero = _InlineConstant(0);
        CalculatePFAFFromHost(_SubWithFlags(OpSize::i32Bit, InlineZero, InlineZero));
        CFInverted = true;
      }
      CalculateDeferredFlags();
      StoreResultGPR(Op, Zero);
    }
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    return;
  }

  auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= 32});
  Ref InvertedCF = InvertedCFForShiftRight(OpSizeFromSrc(Op), Dest, Shift);
  auto ALUOp = _Lshr(Size == 64 ? OpSize::i64Bit : OpSize::i32Bit, Dest, Constant(Shift));

  CalculateFlags_ShiftRightImmediate(OpSizeFromSrc(Op), ALUOp, Dest, Shift, InvertedCF);
  CalculateDeferredFlags();
  StoreResultGPR(Op, ALUOp);

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::SHLDOp(OpcodeArgs) {
  const auto Size = GetSrcBitSize(Op);
  if (Size >= 32 && TryImmediateShift(*this, Op, RegCache.LastDef[GPR0Index + X86State::REG_RCX], [&](auto Imm) { SHLDImmediateOp(Imm); })) {
    return;
  }

  // Calculate flags early.
  CalculateDeferredFlags();

  // Allow garbage on Src/Dest for 32/64-bit since native shifts mask/truncate to OpSize.
  // For 16-bit, Dest[63:16] shifts into Combined[63:32] and stays strictly above Res[16:0]
  // for all Shift in [0, 31], so Dest may also carry upper garbage.
  const bool SameGPR = Op->Src[0].IsGPR() && Op->Dest.IsGPR() && Op->Src[0].Data.GPR == Op->Dest.Data.GPR;
  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  // The 16-bit path inserts Dest above Src, so Src has to be clean even if it is the same register.
  Ref Src = SameGPR && Size >= 32 ? Dest : LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = Size >= 32});

  // Allow garbage on the shift, native shifts and HandleShift mask it.
  Ref Shift = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);

  Ref Res {};
  if (Size >= 32) {
    const auto OpSize = Size == 64 ? OpSize::i64Bit : OpSize::i32Bit;
    if (SameGPR) {
      // `shld r, r, cl` is a left rotate by (cl & (Size - 1)) = ROR(r, -cl).
      Res = _Ror(OpSize, Dest, _Neg(OpSize, Shift));
    } else {
      // Branchless, NZCV-preserving double-precision left shift for 32/64-bit:
      //   Res = (Dest << s) | ((Src >> 1) >> (~s))
      // When s == 0: Dest << 0 == Dest (zero-extended for 32-bit), (~0) & (Size-1) == Size-1,
      // and (Src >> 1) >> (Size-1) == 0 because the top bit of (Src >> 1) is 0.
      // When 1 <= s < Size: (~s) & (Size-1) == Size-1-s, so (Src >> 1) >> (Size-1-s) == Src >> (Size-s).
      auto Tmp1 = _Lshl(OpSize, Dest, Shift);
      auto InvShift = _Not(OpSize, Shift);
      auto SrcShifted1 = _Lshr(OpSize, Src, _InlineConstant(1));
      auto Tmp2 = _Lshr(OpSize, SrcShifted1, InvShift);
      Res = _Or(OpSize, Tmp1, Tmp2);
    }
  } else {
    Shift = _And(OpSize::i64Bit, Shift, _InlineConstant(0x1F));
    // Combine (Dest[15:0] << 16) | Src[15:0] in 64 bits, shift left by Shift, then right by 16.
    // Branchless and NZCV-preserving:
    //   Shift == 0: produces Dest[15:0].
    //   1 <= Shift <= 16: bits [15:0] hold (Dest << Shift) | (Src >> (16 - Shift)),
    //   and bit 16 holds Dest[16 - Shift] (the last bit shifted out for ShiftFlags CF).
    auto Combined = _Orlshl(OpSize::i64Bit, Src, Dest, 16);
    Res = _Lshr(OpSize::i64Bit, _Lshl(OpSize::i64Bit, Combined, Shift), _InlineConstant(16));
  }

  HandleShift(Op, Res, Dest, ShiftType::LSL, Shift);

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::SHLDImmediateOp(OpcodeArgs) {
  uint64_t Shift = GetConstantShift(Op, false);
  const auto Size = GetSrcBitSize(Op);

  const bool SmallInRange = Size < 32 && Shift >= 1 && Shift <= Size;
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = Size >= 32 || SmallInRange});
  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= 32 || SmallInRange});

  if (Shift != 0) {
    Ref Res {};
    if (Size < 32) {
      if (Shift < Size) {
        auto Tmp2 = _Bfe(OpSize::i32Bit, Shift, Size - Shift, Src);
        Res = _Orlshl(OpSize::i32Bit, Tmp2, Dest, Shift);
      } else if (Shift == Size) {
        Res = Src;
      } else {
        Ref ShiftLeft = Constant(Shift);
        auto ShiftRight = Size - Shift;

        auto Tmp1 = _Lshl(OpSize::i64Bit, Dest, ShiftLeft);
        Ref Tmp2 = _Lshr(OpSize::i32Bit, Src, Constant(ShiftRight));

        Res = _Or(OpSize::i64Bit, Tmp1, Tmp2);
      }
    } else {
      // 32-bit and 64-bit SHLD behaves like an EXTR where the lower bits are filled from the source.
      Res = _Extr(OpSizeFromSrc(Op), Dest, Src, Size - Shift);
    }

    CalculateFlags_ShiftLeftImmediate(OpSizeFromSrc(Op), Res, Dest, Shift, true);
    CalculateDeferredFlags();
    StoreResultGPR(Op, Res);
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
  } else if (Size == 32) {
    // Ensure Zext still occurs
    StoreResultGPR(Op, Dest);
  }
}

void OpDispatchBuilder::SHRDOp(OpcodeArgs) {
  const auto Size = GetDstBitSize(Op);
  if (Size >= 32 && TryImmediateShift(*this, Op, RegCache.LastDef[GPR0Index + X86State::REG_RCX], [&](auto Imm) { SHRDImmediateOp(Imm); })) {
    return;
  }

  // Calculate flags early.
  // This instruction conditionally generates flags so we need to insure sane state going in.
  CalculateDeferredFlags();

  // Allow garbage on Src/Dest for 32/64-bit since native shifts mask/truncate to OpSize.
  // For 16-bit, Orlshl(i32Bit, Dest, Src, 16) discards Src[63:16], so Src may carry upper garbage.
  const bool SameGPR = Op->Src[0].IsGPR() && Op->Dest.IsGPR() && Op->Src[0].Data.GPR == Op->Dest.Data.GPR;
  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= 32});
  Ref Src = SameGPR ? Dest : LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  Ref Shift = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);

  Ref Res {};
  if (Size >= 32) {
    const auto OpSize = Size == 64 ? OpSize::i64Bit : OpSize::i32Bit;
    if (SameGPR) {
      // `shrd r, r, cl` is a right rotate by (cl & (Size - 1)) = ROR(r, cl).
      Res = _Ror(OpSize, Dest, Shift);
    } else {
      // Branchless, NZCV-preserving double-precision right shift for 32/64-bit:
      //   Res = (Dest >> s) | ((Src << 1) << (~s))
      // When s == 0: Dest >> 0 == Dest (zero-extended for 32-bit), (~0) & (Size-1) == Size-1,
      // and (Src << 1) << (Size-1) == 0 because bit 0 of (Src << 1) is 0.
      // When 1 <= s < Size: (~s) & (Size-1) == Size-1-s, so (Src << 1) << (Size-1-s) == Src << (Size-s).
      auto Tmp1 = _Lshr(OpSize, Dest, Shift);
      auto InvShift = _Not(OpSize, Shift);
      auto SrcShifted1 = _Lshl(OpSize, Src, _InlineConstant(1));
      auto Tmp2 = _Lshl(OpSize, SrcShifted1, InvShift);
      Res = _Or(OpSize, Tmp1, Tmp2);
    }
  } else {
    // Combine (Src[15:0] << 16) | Dest[15:0] in 32 bits and shift right by Shift (32-bit lsrv masks mod 32).
    // Branchless and NZCV-preserving:
    //   (Shift & 0x1F) == 0: low 16 bits hold Dest[15:0].
    //   1 <= (Shift & 0x1F) <= 16: low 16 bits hold (Dest >> s) | (Src << (16 - s)).
    auto Combined = _Orlshl(OpSize::i32Bit, Dest, Src, 16);
    Res = _Lshr(OpSize::i32Bit, Combined, Shift);
  }

  HandleShift(Op, Res, Dest, ShiftType::LSR, Shift);

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::SHRDImmediateOp(OpcodeArgs) {
  uint64_t Shift = GetConstantShift(Op, false);
  const auto Size = GetSrcBitSize(Op);

  const bool SmallInRange = Size < 32 && Shift >= 1 && Shift <= Size;
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = Size >= 32 || SmallInRange});
  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= 32 || SmallInRange});

  if (Shift != 0) {
    Ref Res {};
    if (Size < 32) {
      if (Shift < Size) {
        auto Tmp1 = _Bfe(OpSize::i32Bit, Size - Shift, Shift, Dest);
        Res = _Orlshl(OpSize::i32Bit, Tmp1, Src, Size - Shift);
      } else if (Shift == Size) {
        Res = Src;
      } else {
        Ref ShiftRight = Constant(Shift);
        auto Tmp1 = _Lshr(OpSize::i32Bit, Dest, ShiftRight);
        auto ShiftLeft = Constant(Size - Shift);
        auto Tmp2 = _Lshl(OpSize::i64Bit, Src, ShiftLeft);
        Res = _Or(OpSize::i64Bit, Tmp1, Tmp2);
      }
    } else {
      // 32-bit and 64-bit SHRD behaves like an EXTR where the upper bits are filled from the source.
      Res = _Extr(OpSizeFromSrc(Op), Src, Dest, Shift);
    }

    StoreResultGPR(Op, Res);
    CalculateFlags_ShiftRightDoubleImmediate(OpSizeFromSrc(Op), Res, Dest, Shift);
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
  } else if (Size == 32) {
    // Ensure Zext still occurs
    StoreResultGPR(Op, Dest);
  }
}

void OpDispatchBuilder::ASHROp(OpcodeArgs, bool Immediate, bool SHR1Bit) {
  if (!Immediate && TryImmediateShift(*this, Op, RegCache.LastDef[GPR0Index + X86State::REG_RCX], [&](auto Imm) { ASHROp(Imm, true, false); })) {
    return;
  }

  const auto Size = OpSizeFromSrc(Op);
  const auto SizeBits = IR::OpSizeAsBits(Size);
  const auto OpSize = std::max(OpSize::i32Bit, OpSizeFromDst(Op));

  if (Immediate) {
    const uint64_t Shift = GetConstantShift(Op, SHR1Bit);

    if (Shift == 0 && Op->Dest.IsGPR()) {
      if (Size == OpSize::i32Bit && Is64BitMode) {
        ZeroShiftResult(Op);
      }
      return;
    }

    if (Size < OpSize::i32Bit && Shift > 0) {
      // Extract sign-extended shifted bits directly via SBFX instead of SXTB/SXTH + ASR (-1 insn).
      auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
      Ref Result;
      uint64_t CFBitShift;
      if (Shift < SizeBits) {
        Result = _Sbfe(OpSize::i32Bit, static_cast<uint8_t>(SizeBits - Shift), static_cast<uint8_t>(Shift), Dest);
        CFBitShift = Shift;
      } else {
        // Shift >= SizeBits fills all bits with the original sign bit and shifts that sign bit into CF.
        Result = _Sbfe(OpSize::i32Bit, 1, static_cast<uint8_t>(SizeBits - 1), Dest);
        CFBitShift = SizeBits;
      }

      CalculateFlags_SignShiftRightImmediate(Size, Result, Dest, CFBitShift, nullptr);
      CalculateDeferredFlags();
      StoreResultGPR(Op, Result);
      AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
      return;
    }

    auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = (OpSize == Size) || (Size < OpSize::i32Bit)});
    if (Size < OpSize::i32Bit) {
      Dest = _Sbfe(OpSize::i64Bit, SizeBits, 0, Dest);
    }
    Ref InvertedCF = InvertedCFForShiftRight(Size, Dest, Shift);
    Ref Result = _Ashr(OpSize, Dest, Constant(Shift));

    CalculateFlags_SignShiftRightImmediate(Size, Result, Dest, Shift, InvertedCF);
    CalculateDeferredFlags();
    StoreResultGPR(Op, Result);
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    return;
  }

  // If Size < 4, then we Sbfe the Dest so we can have garbage.
  // Otherwise, if Size = Opsize, then both are 4 or 8 and match the a64
  // semantics directly, so again we can have garbage. The only case where we
  // need zero-extension here is when the sizes mismatch.
  auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = (OpSize == Size) || (Size < OpSize::i32Bit)});
  if (Size < OpSize::i32Bit) {
    Dest = _Sbfe(OpSize::i64Bit, SizeBits, 0, Dest);
  }

  auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);
  Ref Result = _Ashr(OpSize, Dest, Src);

  HandleShift(Op, Result, Dest, ShiftType::ASR, Src);

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
}

void OpDispatchBuilder::RotateOp(OpcodeArgs, bool Left, bool IsImmediate, bool Is1Bit) {
  if (!IsImmediate && !Is1Bit &&
      TryImmediateShift(*this, Op, RegCache.LastDef[GPR0Index + X86State::REG_RCX], [&](auto Imm) { RotateOp(Imm, Left, true, false); })) {
    return;
  }

  CalculateDeferredFlags();

  const uint32_t Size = GetSrcBitSize(Op);
  const auto OpSize = Size == 64 ? OpSize::i64Bit : OpSize::i32Bit;

  // x86 masks the shift by 0x3F or 0x1F depending on size of op. But it's
  // equivalent to mask to the actual size of the op, that way we can bound
  // things tighter for 8-bit later in the function.
  uint64_t Mask = Size == 8 ? 7 : (Size == 64 ? 0x3F : 0x1F);

  ArithRef UnmaskedSrc;
  if (Is1Bit || IsImmediate) {
    const uint64_t UnmaskedConst = GetConstantShift(Op, Is1Bit);
    if (UnmaskedConst == 0 && Op->Dest.IsGPR()) {
      if (Size == 32 && Is64BitMode) {
        ZeroShiftResult(Op);
      }
      return;
    }
    UnmaskedSrc = ARef(UnmaskedConst);
  } else {
    UnmaskedSrc = ARef(LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true));
  }
  auto Src = UnmaskedSrc.And(Mask);

  // We fill the upper bits so we allow garbage on load.
  auto Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

  if (Size < 32) {
    // ARM doesn't support 8/16bit rotates. Emulate with an insert
    // StoreResult truncates back to a 8/16 bit value
    Dest = _Bfi(OpSize, Size, Left ? (32 - Size) : Size, Dest, Dest);
  }

  // To rotate 64-bits left, right-rotate by (64 - Shift) = -Shift mod 64.
  auto Res = _Ror(OpSize, Dest, (Left ? Src.Neg() : Src).Ref());
  StoreResultGPR(Op, Res);

  if (Is1Bit || IsImmediate) {
    if (UnmaskedSrc.C) {
      // Extract the last bit shifted in to CF
      SetCFDirect(Res, Left ? 0 : Size - 1, true);

      // For ROR, OF is the XOR of the new CF bit and the most significant bit of the result.
      // For ROL, OF is the LSB and MSB XOR'd together.
      // OF is architecturally only defined for 1-bit rotate.
      if (UnmaskedSrc.C == 1) {
        auto NewOF = _XorShift(OpSize, Res, Res, ShiftType::LSR, Left ? Size - 1 : 1);
        SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Left ? 0 : Size - 2, true);
      }
    }
  } else {
    HandleNZCVWrite();
    RectifyCarryInvert(true);

    // We deferred the masking for 8-bit to the flag section, do it here.
    if (Size == 8) {
      Src = UnmaskedSrc.And(0x1F);
    }

    _RotateFlags(OpSizeFromSrc(Op), Res, Src.Ref(), Left);
  }
}

void OpDispatchBuilder::ANDNBMIOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  auto Src1 = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  auto Src2 = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});

  if (CTX->HostFeatures.SupportsFlagM) {
    // Fuse Src2 & ~Src1 with SF/ZF/OF/CF calculation into a single BICS.
    // BICS sets host C = 0 (un-inverted x86 CF = 0); RFCE drops CFINV whenever CF is dead.
    HandleNZ00Write();
    auto Dest = _AndnWithFlags(Size, Src2, Src1);
    StoreResultGPR(Op, Dest);
    InvalidatePF_AF();
    CFInverted = false;
  } else {
    auto Dest = _Andn(Size, Src2, Src1);
    StoreResultGPR(Op, Dest);
    SetNZ_ZeroCV(Size, Dest);
    InvalidatePF_AF();
  }

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::BEXTRBMIOp(OpcodeArgs) {
  // Essentially (Src1 >> Start) & ((1 << Length) - 1)
  // along with some edge-case handling and flag setting.

  LOGMAN_THROW_A_FMT(Op->InstSize >= 4, "No masking needed");
  auto Src1 = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  const auto Size = OpSizeFromSrc(Op);
  const auto SrcSize = IR::OpSizeAsBits(Size);

  // Forward intra-block constant control words (bits [7:0] = Start, [15:8] = Length)
  // so `mov reg, imm16; bextr dst, src, reg` lowers directly to UBFX/ANDS/LSR.
  uint64_t ConstCtrl {};
  if (Op->Src[1].IsGPR() && !Op->Src[1].Data.GPR.HighBits && Op->Src[1].Data.GPR.GPR < 16) {
    if (const Ref LastDef = RegCache.LastDef[GPR0Index + Op->Src[1].Data.GPR.GPR]; LastDef && IsValueConstant(WrapNode(LastDef), &ConstCtrl)) {
      const uint32_t Start = static_cast<uint32_t>(ConstCtrl & 0xFFU);
      const uint32_t Length = static_cast<uint32_t>((ConstCtrl >> 8) & 0xFFU);

      if (Start >= SrcSize || Length == 0) {
        auto Dest = Constant(0);
        StoreResultGPR(Op, Dest);
        SetNZ_ZeroCV(Size, Dest);
        InvalidatePF_AF();
      } else if (Start == 0 && Length < SrcSize && CTX->HostFeatures.SupportsFlagM) {
        const uint64_t Mask = (1ULL << Length) - 1;
        HandleNZ00Write();
        auto Dest = _AndWithFlags(Size, Src1, _InlineConstant(Mask));
        StoreResultGPR(Op, Dest);
        InvalidatePF_AF();
        CFInverted = false;
      } else {
        Ref Dest;
        if (Start + Length >= SrcSize) {
          Dest = (Start == 0) ? Src1 : _Lshr(Size, Src1, _InlineConstant(Start));
        } else {
          Dest = _Bfe(Size, static_cast<uint8_t>(Length), static_cast<uint8_t>(Start), Src1);
        }
        StoreResultGPR(Op, Dest);
        SetNZ_ZeroCV(Size, Dest);
        InvalidatePF_AF();
      }

      AcidTestFlags(X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
      return;
    }
  }

  auto Src2 = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});
  const uint64_t OutOfRangeMask = 0xFFULL & ~(static_cast<uint64_t>(SrcSize) - 1);

  // We clobber NZCV internally via _TestNZ before setting the final flags below.
  HandleNZCVWrite();

  // ARM64 LSR masks shift counts to log2(SrcSize) bits, so shift directly by Src2
  // and zero out the result when Start (bits [7:0]) >= SrcSize.
  auto Shifted = _Lshr(Size, Src1, Src2);
  _TestNZ(OpSize::i64Bit, Src2, Constant(OutOfRangeMask));
  auto SanitizedShifted = _NZCVSelect(Size, CondClass::EQ, Shifted, _InlineConstant(0));

  if (Size == OpSize::i32Bit && CTX->HostFeatures.SupportsCSSC) {
    // Extract Length (bits [15:8]), clamp to 32 via UMIN, and shift -1 in 64-bit so
    // Length >= 32 yields low 32 bits == 0, avoiding the second tst + csel completely.
    auto Length = _Bfe(Size, 8, 8, Src2);
    auto AllOnes = Constant(~0ull);
    auto ClampedLength = _UMin(OpSize::i32Bit, Length, _InlineConstant(32));
    auto InvertedMask = _Lshl(OpSize::i64Bit, AllOnes, ClampedLength);
    if (CTX->HostFeatures.SupportsFlagM) {
      HandleNZ00Write();
      auto Dest = _AndnWithFlags(Size, SanitizedShifted, InvertedMask);
      StoreResultGPR(Op, Dest);
      InvalidatePF_AF();
      CFInverted = false;
    } else {
      auto Dest = _Andn(Size, SanitizedShifted, InvertedMask);
      StoreResultGPR(Op, Dest);
      SetNZ_ZeroCV(Size, Dest);
      InvalidatePF_AF();
    }
  } else {
    // ARM64 LSL masks shift counts to log2(SrcSize) bits, so shifting Src2 right by 8
    // puts Length[log2(SrcSize)-1:0] in place; `csetm` selects ~0 when Length < SrcSize
    // and 0 otherwise, avoiding a separate `mov #-1` constant.
    auto Length = _Lshr(Size, Src2, _InlineConstant(8));
    _TestNZ(OpSize::i64Bit, Src2, Constant(OutOfRangeMask << 8));
    const uint64_t AllOnes = Size == OpSize::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;
    auto InRangeMask = _NZCVSelect(Size, CondClass::EQ, _InlineConstant(AllOnes), _InlineConstant(0));
    auto EffectiveMask = _Lshl(Size, InRangeMask, Length);

    if (CTX->HostFeatures.SupportsFlagM) {
      HandleNZ00Write();
      auto Dest = _AndnWithFlags(Size, SanitizedShifted, EffectiveMask);
      StoreResultGPR(Op, Dest);
      InvalidatePF_AF();
      CFInverted = false;
    } else {
      auto Dest = _Andn(Size, SanitizedShifted, EffectiveMask);
      StoreResultGPR(Op, Dest);
      SetNZ_ZeroCV(Size, Dest);
      InvalidatePF_AF();
    }
  }

  AcidTestFlags(X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::BLSIBMIOp(OpcodeArgs) {
  // Equivalent to performing: SRC & -SRC
  LOGMAN_THROW_A_FMT(Op->InstSize >= 4, "No masking needed");
  const auto Size = OpSizeFromSrc(Op);

  auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  if (!CTX->HostFeatures.SupportsFlagM) {
    // SUBS(0, Src) computes -Src and sets host Z = (Src == 0) and host C = (Src == 0).
    // When Src != 0 (NEQ), CCMN Result, #0 sets exact SF, ZF=0, C=0 (inverted x86 CF=1), V=0.
    // When Src == 0 (EQ), force NZCV = 0x6 (N=0, Z=1, C=1 -> inverted x86 CF=0, V=0).
    HandleNZCVWrite();
    auto NegatedSrc = _SubWithFlags(Size, _InlineConstant(0), Src);
    auto Result = _And(Size, Src, NegatedSrc);
    _CondAddNZCV(Size, Result, _InlineConstant(0), CondClass::NEQ, 0x6 /* nZCv */);
    StoreResultGPR(Op, Result);
    InvalidatePF_AF();
    CFInverted = true;
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
    return;
  }

  auto NegatedSrc = _Neg(Size, Src);

  // Fuse result and NZ/OF calculation into a single ANDS.
  // CF is cleared if Src is zero, otherwise it's set. Since Src == 0 iff Result == 0,
  // inverted CF is just ZF.
  HandleNZ00Write();
  auto Result = _AndWithFlags(Size, Src, NegatedSrc);

  StoreResultGPR(Op, Result);
  InvalidatePF_AF();
  SetCFInverted(GetRFLAG(X86State::RFLAG_ZF_RAW_LOC));

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::BLSMSKBMIOp(OpcodeArgs) {
  // Equivalent to: (Src - 1) ^ Src
  LOGMAN_THROW_A_FMT(Op->InstSize >= 4, "No masking needed");
  const auto Size = OpSizeFromSrc(Op);

  auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  // SUBS(Src, 1) computes (Src - 1) and sets host C = (Src != 0).
  // When Src != 0 (UGE), CCMP Result, #0 sets exact SF, ZF=0, C=1 (inverted x86 CF=0), V=0.
  // When Src == 0 (ULT), Result is -1, so force NZCV = 0x8 (N=1, Z=0, C=0 -> inverted x86 CF=1, V=0).
  HandleNZCVWrite();
  auto Subbed = _SubWithFlags(Size, Src, _InlineConstant(1));
  auto Result = _Xor(Size, Subbed, Src);
  _CondSubNZCV(Size, Result, _InlineConstant(0), CondClass::UGE, 0x8 /* Nzcv */);

  StoreResultGPR(Op, Result);
  InvalidatePF_AF();
  CFInverted = true;

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::BLSRBMIOp(OpcodeArgs) {
  // Equivalent to: (Src - 1) & Src
  LOGMAN_THROW_A_FMT(Op->InstSize >= 4, "No masking needed");
  const auto Size = OpSizeFromSrc(Op);

  auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  if (!CTX->HostFeatures.SupportsFlagM) {
    // SUBS(Src, 1) computes (Src - 1) and sets host C = (Src != 0).
    // When Src != 0 (UGE), CCMP Result, #0 sets exact SF, ZF, C=1 (inverted x86 CF=0), V=0.
    // When Src == 0 (ULT), Result is 0, so force NZCV = 0x4 (N=0, Z=1, C=0 -> inverted x86 CF=1, V=0).
    HandleNZCVWrite();
    auto Subbed = _SubWithFlags(Size, Src, _InlineConstant(1));
    auto Result = _And(Size, Subbed, Src);
    _CondSubNZCV(Size, Result, _InlineConstant(0), CondClass::UGE, 0x4 /* nZcv */);
    StoreResultGPR(Op, Result);
    InvalidatePF_AF();
    CFInverted = true;
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
    return;
  }

  // SUBS(Src, 1) computes (Src - 1) and sets host C = (Src != 0), which is inverted x86 CF.
  HandleNZCVWrite();
  auto Subbed = _SubWithFlags(Size, Src, _InlineConstant(1));
  auto CFInv = _NZCVSelect01(CondClass::UGE);

  // Fuse (Src - 1) & Src with NZ/OF flag generation via ANDS.
  HandleNZ00Write();
  auto Result = _AndWithFlags(Size, Subbed, Src);

  StoreResultGPR(Op, Result);
  SetCFInverted(CFInv);
  InvalidatePF_AF();

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

// Handles SARX, SHLX, and SHRX
void OpDispatchBuilder::BMI2Shift(OpcodeArgs) {
  // In the event the source is a memory operand, use the
  // exact width instead of the GPR size.
  const auto GPRSize = GetGPROpSize();
  const auto Size = OpSizeFromSrc(Op);
  const auto SrcSize = Op->Src[0].IsGPR() ? GPRSize : Size;

  auto Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags);
  auto Shift = LoadSourceGPR_WithOpSize(Op, Op->Src[1], GPRSize, Op->Flags, {.AllowUpperGarbage = true});

  Ref Result;
  if (Op->OP == 0x6F7) {
    // SARX
    Result = _Ashr(Size, Src, Shift);
  } else if (Op->OP == 0x5F7) {
    // SHLX
    Result = _Lshl(Size, Src, Shift);
  } else {
    // SHRX
    Result = _Lshr(Size, Src, Shift);
  }

  StoreResultGPR(Op, Result);
}

void OpDispatchBuilder::BZHI(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const auto OperandSize = IR::OpSizeAsBits(Size);

  // In 32-bit mode we only look at bottom 32-bit, no 8 or 16-bit BZHI so no
  // need to zero-extend sources
  auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  // Forward intra-block constant index (bits [7:0]) so `mov reg, imm; bzhi dst, src, reg`
  // lowers directly to ANDS/AND/MOV instead of dynamic shift + test + csel + rmif.
  uint64_t ConstIndex {};
  if (Op->Src[1].IsGPR() && !Op->Src[1].Data.GPR.HighBits && Op->Src[1].Data.GPR.GPR < 16) {
    if (const Ref LastDef = RegCache.LastDef[GPR0Index + Op->Src[1].Data.GPR.GPR]; LastDef && IsValueConstant(WrapNode(LastDef), &ConstIndex)) {
      const uint32_t K = static_cast<uint32_t>(ConstIndex & 0xFFU);
      if (K == 0) {
        auto Result = Constant(0);
        StoreResultGPR(Op, Result);
        SetNZ_ZeroCV(Size, Result);
        InvalidatePF_AF();
      } else if (K >= OperandSize) {
        StoreResultGPR(Op, Src);
        SetNZ_ZeroCV(Size, Src);
        // SetNZ_ZeroCV leaves host C = 1 with CFInverted = true (x86 CF = 0);
        // marking CFInverted = false records x86 CF = 1 directly.
        CFInverted = false;
        InvalidatePF_AF();
      } else if (CTX->HostFeatures.SupportsFlagM) {
        const uint64_t Mask = (1ULL << K) - 1;
        HandleNZ00Write();
        auto Result = _AndWithFlags(Size, Src, _InlineConstant(Mask));
        StoreResultGPR(Op, Result);
        InvalidatePF_AF();
        CFInverted = false;
      } else {
        const uint64_t Mask = (1ULL << K) - 1;
        auto Result = _And(Size, Src, _InlineConstant(Mask));
        StoreResultGPR(Op, Result);
        SetNZ_ZeroCV(Size, Result);
        InvalidatePF_AF();
      }

      AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
      return;
    }
  }

  auto Index = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});

  // BZHI only considers the bottom 8 bits of Index. Test whether bits [7:log2(OperandSize)]
  // are zero (in-range): `csetm` produces ~0 when in-range and 0 when out-of-range,
  // eliminating a separate `mov #-1` and reusing bit 0 directly as inverted x86 CF (!CF).
  HandleNZCVWrite();
  _TestNZ(OpSize::i64Bit, Index, Constant(0xFF & ~(OperandSize - 1)));
  const uint64_t AllOnes = Size == OpSize::i64Bit ? ~0ULL : 0xFFFF'FFFFULL;
  auto InRangeMask = _NZCVSelect(Size, CondClass::EQ, _InlineConstant(AllOnes), _InlineConstant(0));
  auto EffectiveMask = _Lshl(Size, InRangeMask, Index);

  // Fuse Src & ~EffectiveMask with SF/ZF/OF flag calculation into a single BICS,
  // then insert inverted CF directly from bit 0 of InRangeMask so CFInverted stays true.
  HandleNZ00Write();
  auto Result = _AndnWithFlags(Size, Src, EffectiveMask);
  StoreResultGPR(Op, Result);

  InvalidatePF_AF();
  SetCFInverted(InRangeMask);

  AcidTestFlags(X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::RORX(OpcodeArgs) {
  const auto SrcSize = OpSizeFromSrc(Op);
  const auto SrcSizeBits = IR::OpSizeAsBits(SrcSize);
  const auto Amount = Op->Src[1].Literal() & (SrcSizeBits - 1);
  const auto GPRSize = GetGPROpSize();

  const auto DoRotation = Amount != 0 && Amount < SrcSizeBits;
  const auto IsSameGPR = Op->Src[0].IsGPR() && Op->Dest.IsGPR() && Op->Src[0].Data.GPR.GPR == Op->Dest.Data.GPR.GPR;
  const auto SrcSizeIsGPRSize = SrcSize == GPRSize;

  // If we don't need to rotate and our source is the same as the destination
  // then we don't need to do anything at all. We still need to be careful,
  // since 32-bit operations on 64-bit mode still need to zero-extend the
  // destination register. So also compare source size and GPR size.
  //
  // Very unlikely, but hey, we can do nothing faster.
  if (!DoRotation && IsSameGPR && SrcSizeIsGPRSize) [[unlikely]] {
    return;
  }

  auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  auto Result = Src;
  if (DoRotation) [[likely]] {
    Result = _Ror(OpSizeFromSrc(Op), Src, _InlineConstant(Amount));
  }

  StoreResultGPR(Op, Result);
}

void OpDispatchBuilder::MULX(OpcodeArgs) {
  // RDX is the implied source operand in the instruction
  const auto OpSize = OpSizeFromSrc(Op);

  // Src1 can be a memory operand, so ensure we constrain to the
  // absolute width of the access in that scenario.
  const auto GPRSize = GetGPROpSize();
  const auto Src1Size = Op->Src[1].IsGPR() ? GPRSize : OpSize;

  Ref Src1 = LoadSourceGPR_WithOpSize(Op, Op->Src[1], Src1Size, Op->Flags);
  Ref Src2 = LoadGPRRegister(X86State::REG_RDX, GPRSize);

  // As per the Intel Software Development Manual, if the destination and
  // first operand correspond to the same register, then the result
  // will be the high half of the multiplication result.
  if (Op->Dest.Data.GPR.GPR == Op->Src[0].Data.GPR.GPR) {
    Ref ResultHi = _UMulH(OpSize, Src1, Src2);
    StoreResultGPR(Op, Op->Dest, ResultHi);
  } else if (OpSize == OpSize::i32Bit) {
    Ref Product = _UMull(Src1, Src2);
    Ref ResultLo = _Bfe(OpSize::i64Bit, 32, 0, Product);
    Ref ResultHi = _Bfe(OpSize::i64Bit, 32, 32, Product);

    StoreGPRRegister(Op->Src[0].Data.GPR.GPR, ResultLo, GPRSize);
    StoreGPRRegister(Op->Dest.Data.GPR.GPR, ResultHi, GPRSize);
  } else {
    Ref ResultLo = _UMul(OpSize, Src1, Src2);
    Ref ResultHi = _UMulH(OpSize, Src1, Src2);

    StoreResultGPR(Op, Op->Src[0], ResultLo);
    StoreResultGPR(Op, Op->Dest, ResultHi);
  }
}

// LastDef survives SRA cache flushes, but is invalidated on a new block or a register write.
Ref OpDispatchBuilder::GetConstantGPR(const X86Tables::DecodedOperand& Operand, uint64_t& Value) {
  if (!Operand.IsGPR() || Operand.Data.GPR.HighBits || Operand.Data.GPR.GPR >= 16) {
    return nullptr;
  }
  const Ref Def = RegCache.LastDef[GPR0Index + Operand.Data.GPR.GPR];
  if (!Def || !IsValueConstant(WrapNode(Def))) {
    return nullptr;
  }
  const auto* Const = GetOpHeader(WrapNode(Def))->C<IR::IROp_Constant>();
  if (Const->Pad != ConstPad::NoPad) {
    return nullptr;
  }
  Value = Const->Constant;
  return Def;
}

void OpDispatchBuilder::PDepExt(OpcodeArgs, bool Deposit) {
  LOGMAN_THROW_A_FMT(Op->InstSize >= 4, "No masking needed");
  const auto Size = OpSizeFromSrc(Op);
  const uint64_t AllOnes = Size == OpSize::i64Bit ? ~0ULL : ~0U;

  // Forward constant masks to the non-SVEBitPerm lowering.
  uint64_t MaskValue {};
  Ref Mask = CTX->HostFeatures.SupportsSVEBitPerm ? nullptr : GetConstantGPR(Op->Src[1], MaskValue);
  if (!Mask) {
    Mask = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});
  }

  uint64_t Bits {};
  if (GetConstantGPR(Op->Src[0], Bits)) {
    Bits &= AllOnes;
    if (Bits == 0 && Op->Src[1].IsGPR()) {
      // Never drop a potentially faulting memory mask.
      StoreResultGPR(Op, Constant(0));
      return;
    }
    if (Bits == 1) {
      // Deposit bit zero at the first set mask bit. Extract it only if selected.
      StoreResultGPR(Op, Deposit ? _And(Size, Mask, _Neg(Size, Mask)) : _And(Size, Mask, _InlineConstant(1)));
      return;
    }
    if (Deposit && Bits == AllOnes) {
      StoreResultGPR(Op, Mask);
      return;
    }
  }

  auto Input = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  // A 3D Morton code interleaves three coordinates, up to 11 or 22 bits each.
  // Split or join groups of 16, 8, 4, 2 and 1 bits in parallel. Each group
  // occupies the low third of its slot. The initial mask clears unused bits
  // in the last slot, so the same intermediate masks work for all lanes.
  MaskValue &= AllOnes;
  if (MaskValue != 0) {
    const uint64_t EveryThird = 0x9249'2492'4924'9249ULL & AllOnes;
    const auto Offset = std::countr_zero(MaskValue);
    const uint64_t Lane = MaskValue >> Offset;
    if (Lane == EveryThird || Lane == (EveryThird >> 3) || Lane == (EveryThird >> 6)) {
      Ref Packed = _InlineConstant((1ULL << std::popcount(Lane)) - 1);
      constexpr std::array<uint64_t, 4> Groups {
        0x30C3'0C30'C30C'30C3ULL,
        0xF00F'00F0'0F00'F00FULL,
        0x00FF'0000'FF00'00FFULL,
        0xFFFF'0000'0000'FFFFULL,
      };
      // The 32-bit form has no group above bit 31, so skip the shift by 32.
      const int Stages = Size == OpSize::i64Bit ? 4 : 3;
      Ref Value;
      if (Deposit) {
        Value = _And(Size, Input, Packed);
        for (int i = Stages - 1; i >= 0; --i) {
          Value = _And(Size, _Orlshl(Size, Value, Value, 4 << i), Constant(Groups[i] & AllOnes));
        }
        Value = _Orlshl(Size, Value, Value, 2);
        if (Offset) {
          Value = _Lshl(Size, Value, _InlineConstant(Offset));
        }
        Value = _And(Size, Value, Mask);
      } else {
        Value = _And(Size, Input, Mask);
        if (Offset) {
          Value = _Lshr(Size, Value, _InlineConstant(Offset));
        }
        for (int i = 0; i < Stages; ++i) {
          Value = _And(Size, _Orlshr(Size, Value, Value, 2 << i), Constant(Groups[i] & AllOnes));
        }
        Value = _And(Size, _Orlshr(Size, Value, Value, 2 << Stages), Packed);
      }
      StoreResultGPR(Op, Value);
      return;
    }
  }

  StoreResultGPR(Op, Deposit ? Ref(_PDep(Size, Input, Mask)) : _PExt(Size, Input, Mask));
}

void OpDispatchBuilder::PDEP(OpcodeArgs) {
  PDepExt(Op, true);
}

void OpDispatchBuilder::PEXT(OpcodeArgs) {
  PDepExt(Op, false);
}

void OpDispatchBuilder::ADXOp(OpcodeArgs) {
  const auto OpSize = OpSizeFromSrc(Op);

  // Only 32/64-bit anyway so allow garbage, we use 32-bit ops.
  auto Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  auto Before = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

  // Handles ADCX and ADOX
  const bool IsADCX = Op->OP == 0x1F6;
  auto Zero = Constant(0);

  // Before we go trashing NZCV, save the current NZCV state. ADCX/ADOX keep
  // PF/AF: under APFLG take them from the known values or from NZCV, without
  // merging pending ones into a copy that would then have to be stored.
  Ref OldPF {}, OldAF {}, OldPFInv {}, OldNZCV {};
  if (APFLG()) {
    OldPF = LazyPF;
    OldAF = LazyAF;
    OldPFInv = LazyPFInv;
    // Only bits 28-31 are needed when PF/AF are known.
    OldNZCV = CachedNZCV ? CachedNZCV : (OldPF && OldAF) ? _LoadNZCVOnly() : _LoadNZCV();
    if (!OldPF) {
      OldPF = _Bfe(OpSize::i32Bit, 1, APFLG_PF_BIT, OldNZCV);
    }
    if (!OldAF) {
      OldAF = _Bfe(OpSize::i32Bit, 1, APFLG_AF_BIT, OldNZCV);
    }
  } else {
    OldNZCV = GetNZCV();
  }

  // We want to use arm64 adc. For ADOX, copy the overflow flag into CF.  For
  // ADCX, we just rectify the carry.
  if (IsADCX) {
    RectifyCarryInvert(false);
  } else {
    // If overflow, 0 - 0 sets carry. Else, forces carry to 0.
    _CondSubNZCV(OpSize::i32Bit, Zero, Zero, CondClass::FU, 0x0 /* nzcv */);
  }

  // Do the actual add.
  HandleNZCV_RMW();
  auto Result = _AdcWithFlags(OpSize, Src, Before);
  StoreResultGPR(Op, Result);

  // Now restore all flags except the one we're updating.
  if (CTX->HostFeatures.SupportsFlagM) {
    // For ADOX, we need to copy the new carry into the overflow flag. If carry is clear (ULT with uninverted
    // carry), 0 - 0 clears overflow. Else, force overflow on.
    if (!IsADCX) {
      _CondSubNZCV(OpSize::i32Bit, Zero, Zero, CondClass::ULT, 0x1 /* nzcV */);
    }

    _RmifNZCV(OldNZCV, 28, IsADCX ? 0xd /* NzcV */ : 0xe /* NZCv */);

    if (APFLG()) {
      // RMIF restores NZCV only; ADCS clobbered PF/AF, which stay pending.
      SetAPFLGBits(OldPF, OldAF, OldPFInv);
    }
  } else {
    // For either operation, insert the new flag into the old NZCV.
    bool SavedCFInvert = CFInverted;
    CFInverted = false;
    Ref OutputCF = GetRFLAG(X86State::RFLAG_CF_RAW_LOC, IsADCX);
    CFInverted = IsADCX ? true : SavedCFInvert;

    Ref NewNZCV = _Bfi(OpSize::i32Bit, 1, IsADCX ? 29 : 28, OldNZCV, OutputCF);
    SetNZCV(NewNZCV);
  }
}

void OpDispatchBuilder::RCROp1Bit(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  // We expliclty mask for <32-bit so allow garbage
  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  const auto Size = GetSrcBitSize(Op);
  auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);
  Ref Res;

  if (CTX->HostFeatures.SupportsFlagM && Size == 64) {
    // Combine NewCF = Dest[0] (bit 0) and NewOF = Dest[63] ^ CF (bit 63) so a single
    // RMIF #63 writes bit 0 -> C (non-inverted) and bit 63 -> V while preserving N/Z/P/A.
    Ref CV = _XorShift(OpSize::i64Bit, Dest, CF, ShiftType::LSL, 63);
    DropFloatCompareFlags();
    if (NZCVDirty && CachedNZCV) {
      _StoreNZCV(CachedNZCV);
    }
    CachedNZCV = nullptr;
    NZCVDirty = false;
    _RmifNZCV(CV, 63, 0b0011 /* nzCV */);
    CFInverted = false;

    Res = _Extr(OpSize::i64Bit, CF, Dest, 1);
    StoreResultGPR(Op, Res);
    return;
  }

  if (!CTX->HostFeatures.SupportsFlagM && (Size == 32 || Size == 64)) {
    // Combine !NewCF = Dest[0] ^ 1 (bit 0) and NewOF = Dest[Size-1] ^ CF (bit Size-1)
    // before rotating right by (Size - 1) so !NewCF lands in bit 1 and NewOF in bit 0,
    // updating both C and V with a single 2-bit BFI into NZCV.
    const auto OpSize = OpSizeFromSrc(Op);
    Ref CFSource = _Xor(OpSize, Dest, _InlineConstant(1));
    Ref CV = _XorShift(OpSize, CFSource, CF, ShiftType::LSL, Size - 1);
    Ref CV2 = _Ror(OpSize, CV, Constant(Size - 1));
    SetNZCV(_Bfi(OpSize::i32Bit, 2, 28, GetNZCV(), CV2));
    CFInverted = true;

    Res = _Extr(OpSize, CF, Dest, 1);
    StoreResultGPR(Op, Res);
    return;
  }

  // Our new CF will be bit 0 of the source. Set upfront to avoid a move.
  SetCFDirect(Dest, 0, true);

  uint32_t Shift = 1;

  if (Size == 32 || Size == 64) {
    // Rotate and insert CF in the upper bit
    Res = _Extr(OpSizeFromSrc(Op), CF, Dest, Shift);
  } else {
    // Res = Src >> Shift
    Res = _Bfe(OpSize::i32Bit, Size - Shift, Shift, Dest);

    // inject the CF
    Res = _Orlshl(OpSize::i32Bit, Res, CF, Size - Shift);
  }

  StoreResultGPR(Op, Res);

  // OF is the top two MSBs XOR'd together
  // Only when Shift == 1, it is undefined otherwise
  SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(_XorShift(OpSize::i64Bit, Res, Res, ShiftType::LSR, 1), Size - 2, true);
}

void OpDispatchBuilder::RCROp8x1Bit(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  const auto SizeBit = GetSrcBitSize(Op);
  auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

  // Our new CF will be bit (Shift - 1) of the source
  SetCFDirect(Dest, 0, true);

  // Rotate and insert CF in the upper bit
  Ref Res = _Bfe(OpSize::i32Bit, 7, 1, Dest);
  Res = _Bfi(OpSize::i32Bit, 1, 7, Res, CF);

  StoreResultGPR(Op, Res);

  // OF is the top two MSBs XOR'd together
  SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(_XorShift(OpSize::i32Bit, Res, Res, ShiftType::LSR, 1), SizeBit - 2, true);
}

void OpDispatchBuilder::RCROp(OpcodeArgs, bool UseRCX) {
  const auto Size = GetSrcBitSize(Op);

  if (Size == 8 || Size == 16) {
    RCRSmallerOp(Op, UseRCX);
    return;
  }

  const auto Mask = (Size == 64) ? 0x3F : 0x1F;

  // Calculate flags early.
  CalculateDeferredFlags();
  const auto OpSize = OpSizeFromSrc(Op);

  if (!UseRCX) {
    Ref Src = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});
    uint64_t Const;
    if (IsValueConstant(WrapNode(Src), &Const)) {
      Const &= Mask;
      if (!Const) {
        ZeroShiftResult(Op);
        return;
      }
      if (Const == 1) {
        RCROp1Bit(Op);
        return;
      }

      Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

      // Res = Src >> Shift
      Ref Res = _Lshr(OpSize, Dest, Src);
      auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

      // Constant folded version of the above, with fused shifts.
      if (Const > 1) {
        Res = _Orlshl(OpSize, Res, Dest, Size + 1 - Const);
      }

      // Our new CF will be bit (Shift - 1) of the source.
      SetCFDirect(Dest, Const - 1, true);

      // Since shift != 0 we can inject the CF
      Res = _Orlshl(OpSize, Res, CF, Size - Const);

      // OF is the top two MSBs XOR'd together
      // Only when Shift == 1, it is undefined otherwise
      if (Const == 1) {
        auto Xor = _XorShift(OpSize, Res, Res, ShiftType::LSR, 1);
        SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(Xor, Size - 2, true);
      }

      StoreResultGPR(Op, Res);
      return;
    }
  }

  // x86 masks the shift by 0x3F or 0x1F depending on size of op
  auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);
  Ref SrcMasked = _And(OpSize, Src, _InlineConstant(Mask));

  Calculate_ShiftVariable(
    Op, SrcMasked,
    [this, Op, Size, OpSize]() {
      // Rematerialize loads to avoid crossblock liveness
      auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);
      Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

      // Res = Src >> Shift
      Ref Res = _Lshr(OpSize, Dest, Src);
      auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

      // Res |= (Dest << (Size - Shift + 1));
      // Expressed as Res | ((Src << (Size - Shift)) << 1) to get correct
      // behaviour for Shift without clobbering NZCV. Then observe that modulo
      // Size, Size - Shift = -Shift so we can use a simple Neg.
      //
      // The masking of Lshl means we don't need mask the source, since:
      //
      //  -(x & Mask) & Mask = (-x) & Mask
      Ref NegSrc = _Neg(OpSize, Src);
      Ref Shifted = _Lshl(OpSize, Dest, NegSrc);
      Res = _Orlshl(OpSize, Res, Shifted, 1);

      // Our new CF is bit (Shift - 1) of Dest, which is bit (Size - 1) of
      // Shifted = Dest << (Size - Shift) for all Shift in [1, Size - 1].
      SetCFDirect(Shifted, Size - 1, true);

      // Since shift != 0 we can inject the CF
      Res = _Or(OpSize, Res, _Lshl(OpSize, CF, NegSrc));

      // OF is the top two MSBs XOR'd together
      // Only when Shift == 1, it is undefined otherwise
      auto Xor = _XorShift(OpSize, Res, Res, ShiftType::LSR, 1);
      SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(Xor, Size - 2, true);

      StoreResultGPR(Op, Res);
    },
    OpSizeFromSrc(Op) == OpSize::i32Bit ? std::make_optional(&OpDispatchBuilder::ZeroShiftResult) : std::nullopt);
}

void OpDispatchBuilder::RCRSmallerOp(OpcodeArgs, bool UseRCX) {
  CalculateDeferredFlags();

  const auto Size = GetSrcBitSize(Op);

  // x86 masks the shift by 0x3F or 0x1F depending on size of op
  auto GetShift = [this, Op, UseRCX]() {
    if (UseRCX) {
      auto Src = ARef(LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true));
      return Src.And(0x1F);
    } else {
      auto Src = ARef(LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true}));
      return Src.And(0x1F);
    }
  };

  auto Src = GetShift();

  if (!UseRCX && Src.IsConstant) {
    const uint64_t EffShift = (Src.C & 0x1F) % (Size + 1);
    if (EffShift == 0 && Op->Dest.IsGPR()) {
      return;
    }
    if (EffShift == 1) {
      if (Size == 8) {
        RCROp8x1Bit(Op);
      } else {
        RCROp1Bit(Op);
      }
      return;
    }
    if (EffShift != 0) {
      // Constant narrow RCR: assemble rotated bits directly with UBFX + ORR (no zero-extend or BFI cascade).
      Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
      auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);
      Ref Res;
      if (EffShift == Size) {
        Res = _Orlshl(OpSize::i32Bit, CF, Dest, 1);
      } else {
        Ref Lo = _Bfe(OpSize::i32Bit, static_cast<uint8_t>(Size - EffShift), static_cast<uint8_t>(EffShift), Dest);
        Lo = _Orlshl(OpSize::i32Bit, Lo, CF, Size - EffShift);
        Res = _Orlshl(OpSize::i32Bit, Lo, Dest, Size + 1 - EffShift);
      }
      SetCFDirect(Dest, EffShift - 1, true);
      StoreResultGPR(Op, Res);
      return;
    }
  }

  // CF only changes if we actually shifted. OF undefined if we didn't shift.
  // The result is unchanged if we didn't shift. So branch over the whole thing.
  Calculate_ShiftVariable(Op, Src.Ref(), [this, Op, Size, GetShift]() {
    // Rematerialized to avoid crossblock liveness
    auto Src = GetShift();

    auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

    // Load zero-extended Dest into a fresh temp register so the BFI cascade modifies it in place.
    Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags);
    Ref Tmp {};

    if (Src.IsConstant) {
      const uint64_t EffShift = (Src.C & 0x1F) % (Size + 1);
      if (EffShift == 0) {
        // Rotating a (Size + 1)-bit ring by a multiple of (Size + 1) preserves both Dest and CF;
        // OF is architecturally undefined for count > 1.
        return;
      }

      // Constant counts modulo (Size + 1) only need 2 copies of [CF, Dest].
      Tmp = _Bfi(OpSize::i64Bit, 1, Size, Dest, CF);
      Tmp = _Bfi(OpSize::i64Bit, Size + 1, Size + 1, Tmp, Tmp);

      Ref Res = _Lshr(OpSize::i64Bit, Tmp, Constant(EffShift));
      StoreResultGPR(Op, Res);
      SetCFDirect(Tmp, EffShift - 1, true);

      if (Src.C == 1) {
        auto NewOF = _XorShift(OpSize::i32Bit, Res, Res, ShiftType::LSR, 1);
        SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Size - 2, true);
      }
      return;
    }

    // Insert the incoming value across the temporary 64bit source
    // Make sure to insert at <BitSize> + 1 offsets
    // We need to cover 32bits plus the amount that could rotate in

    if (Size == 8) {
      // 8-bit optimal cascade
      // Cascade: 0
      //   Data: -> [7:0]
      //   CF:   -> [8:8]
      // Cascade: 1
      //   Data: -> [16:9]
      //   CF:   -> [17:17]
      // Cascade: 2
      //   Data: -> [25:18]
      //   CF:   -> [26:26]
      // Cascade: 3
      //   Data: -> [34:27]
      //   CF:   -> [35:35]
      // Cascade: 4
      //   Data: -> [43:36]
      //   CF:   -> [44:44]

      // Insert CF, Destination already at [7:0]
      Tmp = _Bfi(OpSize::i64Bit, 1, 8, Dest, CF);

      // First Cascade, copies 9 bits from itself.
      Tmp = _Bfi(OpSize::i64Bit, 9, 9, Tmp, Tmp);

      // Second cascade, copies 18 bits from itself.
      Tmp = _Bfi(OpSize::i64Bit, 18, 18, Tmp, Tmp);

      // Final cascade, copies 9 bits again from itself.
      Tmp = _Bfi(OpSize::i64Bit, 9, 36, Tmp, Tmp);
    } else {
      // 16-bit optimal cascade
      // Cascade: 0
      //   Data: -> [15:0]
      //   CF:   -> [16:16]
      // Cascade: 1
      //   Data: -> [32:17]
      //   CF:   -> [33:33]
      // Cascade: 2
      //   Data: -> [49:34]
      //   CF:   -> [50:50]

      // Insert CF, Destination already at [15:0]
      Tmp = _Bfi(OpSize::i64Bit, 1, 16, Dest, CF);

      // First Cascade, copies 17 bits from itself.
      Tmp = _Bfi(OpSize::i64Bit, 17, 17, Tmp, Tmp);

      // Final Cascade, copies 17 bits from itself again.
      Tmp = _Bfi(OpSize::i64Bit, 17, 34, Tmp, Tmp);
    }

    // Entire bitfield has been setup. Just extract the 8 or 16bits we need.
    // 64-bit shift used because we want to rotate in our cascaded upper bits
    // rather than zeroes.
    Ref Res = _Lshr(OpSize::i64Bit, Tmp, Src.Ref());

    StoreResultGPR(Op, Res);

    // NewCF lives directly at bit Size of Res (matching the periodic cascade):
    //   8-bit:  bit (Shift + 8) <= 39 <= 44, (Shift + 8) mod 9 == (Shift - 1) mod 9
    //   16-bit: bit (Shift + 16) <= 47 <= 50, (Shift + 16) mod 17 == (Shift - 1) mod 17
    SetCFDirect(Res, Size, true);

    // OF is the top two MSBs XOR'd together
    // Only when Shift == 1, it is undefined otherwise
    auto NewOF = _XorShift(OpSize::i32Bit, Res, Res, ShiftType::LSR, 1);
    SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Size - 2, true);
  });
}

void OpDispatchBuilder::RCLOp1Bit(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  const auto Size = GetSrcBitSize(Op);
  const auto OpSize = Size == 64 ? OpSize::i64Bit : OpSize::i32Bit;

  if (CTX->HostFeatures.SupportsFlagM) {
    if (Size == 32 || Size == 64) {
      // With LSR 1, CV[Size-1] == Dest[Size-1] == NewCF and
      // CV[Size-2] == Dest[Size-1] ^ Dest[Size-2] == NewOF, so one RMIF updates
      // both C and V. RFCE fuses Adc+RmifNZCV into AdcWithFlags when N/Z (and
      // APFLG P/A) are dead.
      Ref CV = _XorShift(OpSize, Dest, Dest, ShiftType::LSR, 1);
      RectifyCarryInvert(false);
      if (NZCVDirty && CachedNZCV) {
        _StoreNZCV(CachedNZCV);
      }
      CachedNZCV = nullptr;
      NZCVDirty = false;
      Ref Res = _Adc(OpSize, Dest, Dest);
      DropFloatCompareFlags();
      _RmifNZCV(CV, Size - 2, 0b0011 /* nzCV */);
      CFInverted = false;
      StoreResultGPR(Op, Res);
      return;
    }

    // For 8/16-bit, forcing bit Size to 1 before XorShift(LSR, 1) yields:
    //   CV[Size-1] = Dest[Size-1] ^ 1 = !NewCF (canonical CFInverted = true)
    //   CV[Size-2] = Dest[Size-2] ^ Dest[Size-1] = NewOF
    auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);
    Ref Res = _Orlshl(OpSize, CF, Dest, 1);
    Ref Forced = _Or(OpSize::i32Bit, Dest, _InlineConstant(1u << Size));
    Ref CV = _XorShift(OpSize::i32Bit, Forced, Forced, ShiftType::LSR, 1);
    DropFloatCompareFlags();
    if (NZCVDirty && CachedNZCV) {
      _StoreNZCV(CachedNZCV);
    }
    CachedNZCV = nullptr;
    NZCVDirty = false;
    _RmifNZCV(CV, Size - 2, 0b0011 /* nzCV */);
    CFInverted = true;
    StoreResultGPR(Op, Res);
    return;
  }

  auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

  // Update both C and V from Dest in a single 2-bit BFI into NZCV before writing Res,
  // so 32/64-bit Res can overwrite Dest in place.
  Ref CV2;
  if (Size < 32) {
    Ref Forced = _Or(OpSize::i32Bit, Dest, _InlineConstant(1u << Size));
    Ref CV = _XorShift(OpSize::i32Bit, Forced, Forced, ShiftType::LSR, 1);
    CV2 = _Bfe(OpSize::i32Bit, 2, Size - 2, CV);
  } else {
    Ref CV = _XorShift(OpSize, Dest, Dest, ShiftType::LSR, 1);
    CV2 = _Xor(OpSize::i32Bit, _Lshr(OpSize, CV, Constant(Size - 2)), _InlineConstant(2));
  }
  SetNZCV(_Bfi(OpSize::i32Bit, 2, 28, GetNZCV(), CV2));
  CFInverted = true;

  // Rotate left and insert CF in to lowest bit
  Ref Res = _Orlshl(OpSize, CF, Dest, 1);
  StoreResultGPR(Op, Res);
}

void OpDispatchBuilder::RCLOp(OpcodeArgs, bool UseRCX) {
  const auto Size = GetSrcBitSize(Op);

  if (Size == 8 || Size == 16) {
    RCLSmallerOp(Op, UseRCX);
    return;
  }

  const auto Mask = (Size == 64) ? 0x3F : 0x1F;

  // Calculate flags early.
  CalculateDeferredFlags();

  const auto OpSize = OpSizeFromSrc(Op);

  if (!UseRCX) {
    Ref Src = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});
    uint64_t Const;
    if (IsValueConstant(WrapNode(Src), &Const)) {
      Const &= Mask;
      if (!Const) {
        ZeroShiftResult(Op);
        return;
      }
      if (Const == 1) {
        RCLOp1Bit(Op);
        return;
      }

      // Res = Src << Shift
      Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
      Ref Res = _Lshl(OpSize, Dest, Src);
      auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

      // Res |= (Src << (Size - Shift + 1));
      if (Const > 1) {
        Res = _Orlshr(OpSize, Res, Dest, Size + 1 - Const);
      }

      // Our new CF will be bit (Shift - 1) of the source
      SetCFDirect(Dest, Size - Const, true);

      // Since Shift != 0 we can inject the CF
      Res = _Orlshl(OpSize, Res, CF, Const - 1);

      // OF is the top two MSBs XOR'd together
      // Only when Shift == 1, it is undefined otherwise
      if (Const == 1) {
        auto NewOF = _Xor(OpSize, Res, Dest);
        SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Size - 1, true);
      }

      StoreResultGPR(Op, Res);
      return;
    }
  }

  // x86 masks the shift by 0x3F or 0x1F depending on size of op
  auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);
  Ref SrcMasked = _And(OpSize, Src, _InlineConstant(Mask));

  Calculate_ShiftVariable(
    Op, SrcMasked,
    [this, Op, Size, OpSize]() {
      // Rematerialized to avoid crossblock liveness
      auto Src = LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true);

      // Res = Src << Shift
      Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
      Ref Res = _Lshl(OpSize, Dest, Src);
      auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

      // Res |= (Dest >> (Size - Shift + 1)), expressed as
      // Res | ((Dest >> (-Shift)) >> 1), since Size - Shift = -Shift mod
      // Size. The shift aborbs the masking. Reuse (Dest >> (-Shift)) for CF.
      auto NegSrc = _Neg(OpSize, Src);
      auto NewCF = _Lshr(OpSize, Dest, NegSrc);
      Res = _Orlshr(OpSize, Res, NewCF, 1);

      // Our new CF will be bit (Shift - 1) of the source
      SetCFDirect(NewCF, 0, true);

      // Since Shift != 0 we can inject the CF. Shift absorbs the masking.
      Ref CFShl = Sub(OpSize, Src, 1);
      auto TmpCF = _Lshl(OpSize, CF, CFShl);
      Res = _Or(OpSize, Res, TmpCF);

      // OF is the top two MSBs XOR'd together
      // Only when Shift == 1, it is undefined otherwise
      //
      // Note that NewCF has garbage in the upper bits, but we ignore them here
      // and mask as part of the set after.
      auto NewOF = _XorShift(OpSize, Res, NewCF, ShiftType::LSL, Size - 1);
      SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Size - 1, true);

      StoreResultGPR(Op, Res);
    },
    OpSizeFromSrc(Op) == OpSize::i32Bit ? std::make_optional(&OpDispatchBuilder::ZeroShiftResult) : std::nullopt);
}

void OpDispatchBuilder::RCLSmallerOp(OpcodeArgs, bool UseRCX) {
  CalculateDeferredFlags();

  const auto Size = GetSrcBitSize(Op);

  // x86 masks the shift by 0x3F or 0x1F depending on size of op
  auto GetShift = [this, Op, UseRCX]() {
    if (UseRCX) {
      auto Src = ARef(LoadGPRRegister(X86State::REG_RCX, OpSize::iInvalid, 0, true));
      return Src.And(0x1F);
    } else {
      auto Src = ARef(LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true}));
      return Src.And(0x1F);
    }
  };

  auto Src = GetShift();

  if (!UseRCX && Src.IsConstant) {
    const uint64_t EffShift = (Src.C & 0x1F) % (Size + 1);
    if (EffShift == 0 && Op->Dest.IsGPR()) {
      return;
    }
    if (EffShift == 1) {
      RCLOp1Bit(Op);
      return;
    }
    if (EffShift != 0) {
      // Constant narrow RCL: assemble rotated bits directly with UBFX + ORR (no zero-extend or BFI cascade).
      Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
      auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);
      Ref Res;
      if (EffShift == Size) {
        Ref Lo = _Bfe(OpSize::i32Bit, static_cast<uint8_t>(Size - 1), 1, Dest);
        Res = _Orlshl(OpSize::i32Bit, Lo, CF, Size - 1);
      } else {
        Ref Lo = _Bfe(OpSize::i32Bit, static_cast<uint8_t>(EffShift - 1), static_cast<uint8_t>(Size + 1 - EffShift), Dest);
        Lo = _Orlshl(OpSize::i32Bit, Lo, CF, EffShift - 1);
        Res = _Orlshl(OpSize::i32Bit, Lo, Dest, EffShift);
      }
      SetCFDirect(Dest, Size - EffShift, true);
      StoreResultGPR(Op, Res);
      return;
    }
  }

  // CF only changes if we actually shifted. OF undefined if we didn't shift.
  // The result is unchanged if we didn't shift. So branch over the whole thing.
  Calculate_ShiftVariable(Op, Src.Ref(), [this, Op, Size, GetShift]() {
    // Rematerialized to avoid crossblock liveness
    auto Src = GetShift();
    Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags);

    auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);

    if (Src.IsConstant) {
      const uint64_t EffShift = (Src.C & 0x1F) % (Size + 1);
      if (EffShift == 0) {
        // Rotating a (Size + 1)-bit ring by a multiple of (Size + 1) preserves both Dest and CF;
        // OF is architecturally undefined for count > 1.
        return;
      }

      // Build 2 bottom-up copies of [CF, Dest] in [2*Size+1 : 0].
      // Shifting right by (Size + 1 - EffShift) places the rotated result in [Size-1 : 0]
      // and the new CF at bit Size (equivalent to Tmp[2*Size + 1 - EffShift]).
      Ref Tmp = _Bfi(OpSize::i64Bit, 1, Size, Dest, CF);
      Tmp = _Bfi(OpSize::i64Bit, Size + 1, Size + 1, Tmp, Tmp);

      const uint64_t ShiftRight = (Size + 1) - EffShift;
      Ref Res = _Lshr(OpSize::i64Bit, Tmp, Constant(ShiftRight));
      StoreResultGPR(Op, Res);
      SetCFDirect(Tmp, ShiftRight + Size, true);

      // OF is the XOR of the NewCF and the MSB of the result. Only defined for 1-bit rotates.
      if (Src.C == 1) {
        auto NewOF = _XorShift(OpSize::i32Bit, Res, Res, ShiftType::LSR, 1);
        SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Size - 1, true);
      }
      return;
    }

    // Build bottom-up doubling cascade of [CF, Dest] copies:
    //   8-bit:  5 copies in [44:0], shift right by (36 - count) for count in [1..31]
    //   16-bit: 3 copies in [50:0], shift right by (34 - count) for count in [1..31]
    // After shifting right, [Size-1:0] is the rotated result and bit Size is the new CF.
    Ref Tmp {};
    uint64_t BaseOffset {};
    if (Size == 8) {
      Tmp = _Bfi(OpSize::i64Bit, 1, 8, Dest, CF);
      Tmp = _Bfi(OpSize::i64Bit, 9, 9, Tmp, Tmp);
      Tmp = _Bfi(OpSize::i64Bit, 18, 18, Tmp, Tmp);
      Tmp = _Bfi(OpSize::i64Bit, 9, 36, Tmp, Tmp);
      BaseOffset = 36;
    } else {
      Tmp = _Bfi(OpSize::i64Bit, 1, 16, Dest, CF);
      Tmp = _Bfi(OpSize::i64Bit, 17, 17, Tmp, Tmp);
      Tmp = _Bfi(OpSize::i64Bit, 17, 34, Tmp, Tmp);
      BaseOffset = 34;
    }

    Ref Res = _Lshr(OpSize::i64Bit, Tmp, Src.Presub(BaseOffset).Ref());
    StoreResultGPR(Op, Res);

    // NewCF lives directly at bit Size of Res.
    SetCFDirect(Res, Size, true);

    // OF is NewCF (Res[Size]) XOR MSB(Res) (Res[Size-1]), only defined for 1-bit rotates.
    auto NewOF = _XorShift(OpSize::i32Bit, Res, Res, ShiftType::LSR, 1);
    SetRFLAG<FEXCore::X86State::RFLAG_OF_RAW_LOC>(NewOF, Size - 1, true);
  });
}

void OpDispatchBuilder::BTOp(OpcodeArgs, uint32_t SrcIndex, BTAction Action) {
  Ref Value;
  ArithRef Src;
  bool IsNonconstant = Op->Src[SrcIndex].IsGPR();

  const uint32_t Size = GetDstBitSize(Op);
  const uint32_t Mask = Size - 1;

  if (IsNonconstant) {
    // Because we mask explicitly with And/Bfe/Sbfe after, we can allow garbage here.
    Src = ARef(LoadSourceGPR(Op, Op->Src[SrcIndex], Op->Flags, {.AllowUpperGarbage = true}));
  } else {
    // Can only be an immediate
    // Masked by operand size
    Src = ARef(Op->Src[SrcIndex].Literal() & Mask);
  }

  if (Op->Dest.IsGPR()) {
    // When the destination is a GPR, we don't care about garbage in the upper bits.
    // Load the full register.
    const auto GPRSize = GetGPROpSize();
    auto Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GPRSize, Op->Flags);
    Value = Dest;

    // Get the bit selection from the src. We need to mask for 8/16-bit, but
    // rely on the implicit masking of Lshr for native sizes.
    unsigned LshrSize = std::max<uint8_t>(IR::OpSizeToSize(OpSize::i32Bit), Size / 8);
    auto BitSelect = (Size == (LshrSize * 8)) ? Src : Src.And(Mask);
    auto LshrOpSize = IR::SizeToOpSize(LshrSize);
    // For 16-bit register BT*, BitSelect is masked to [0, 15], so operating in place
    // at GPRSize preserves bits above 15 without a trailing BFXIL. 32-bit ops must
    // stay at i32Bit so 64-bit destinations are zero-extended.
    auto ModifyOpSize = (Size == 16) ? GPRSize : LshrOpSize;

    // AMD: OF/SF/ZF/AF/PF undefined.
    // Intel: OF/SF/AF/PF undefined. ZF must be preserved.
    // We choose to preserve ZF/OF/SF since we just use an rmif
    // to insert into CF directly. We could optimize perhaps.
    //
    // Set CF before the action to save a move, except for complements where we
    // can reuse the invert.
    if (Action != BTAction::BTComplement) {
      if (IsNonconstant) {
        Value = _Lshr(LshrOpSize, Value, BitSelect.Ref());
      }

      SetRFLAG(Value, X86State::RFLAG_CF_RAW_LOC, Src.IsConstant ? Src.C : 0, true);
      CFInverted = false;
    }

    switch (Action) {
    case BTAction::BTNone: {
      /* Nothing to do */
      break;
    }

    case BTAction::BTClear: {
      Dest = _Andn(ModifyOpSize, Dest, BitSelect.MaskBit(ModifyOpSize).Ref());
      StoreResultGPR_WithOpSize(Op, Op->Dest, Dest, ModifyOpSize);
      break;
    }

    case BTAction::BTSet: {
      Dest = _Or(ModifyOpSize, Dest, BitSelect.MaskBit(ModifyOpSize).Ref());
      StoreResultGPR_WithOpSize(Op, Op->Dest, Dest, ModifyOpSize);
      break;
    }

    case BTAction::BTComplement: {
      Dest = _Xor(ModifyOpSize, Dest, BitSelect.MaskBit(ModifyOpSize).Ref());

      if (IsNonconstant) {
        Value = _Lshr(LshrOpSize, Dest, BitSelect.Ref());
      } else {
        Value = Dest;
      }

      SetRFLAG(Value, X86State::RFLAG_CF_RAW_LOC, Src.IsConstant ? Src.C : 0, true);
      CFInverted = true;

      StoreResultGPR_WithOpSize(Op, Op->Dest, Dest, ModifyOpSize);
      break;
    }
    }
  } else {
    // For 32/64-bit unlocked non-TSO variable bit indices, load/store the architectural
    // 32/64-bit word directly so ARM64 shift instructions mask the bit index implicitly
    // without a UBFX. Keep 8-bit accesses for constants, 16-bit, TSO, and LOCK atomics.
    const bool UseWordAccess = IsNonconstant && !DestIsLockedMem(Op) && Size >= 32 && !IsTSOEnabled(RegClass::GPR);
    const OpSize AccessOpSize = UseWordAccess ? IR::SizeToOpSize(Size / 8) : OpSize::i8Bit;
    const uint32_t OffsetShift = UseWordAccess ? (Size == 64 ? 6U : 5U) : 3U;
    const uint8_t AccessScale = static_cast<uint8_t>(IR::OpSizeToSize(AccessOpSize));
    const OpSize BitOpSize = UseWordAccess ? AccessOpSize : OpSize::i64Bit;

    // Get the bit selection from the src
    auto BitSelect = UseWordAccess ? Src : Src.Bfe(0, 3);

    // Extract signed word/byte offset. For 64-bit variable indices emit ASHR directly
    // so FoldShiftedALU folds `add addr, base, idx, asr #3` on 64-bit LOCK BT*.
    if (!Src.IsConstant && Size == 64) {
      Src = ARef(_Ashr(OpSize::i64Bit, Src.Ref(), _InlineConstant(OffsetShift)));
    } else {
      Src = Src.Sbfe(OffsetShift, Size - OffsetShift);
    }

    // Get the address offset by shifting out the size of the op (To shift out the bit selection)
    // Then use that to index in to the memory location by size of op
    // With the address size prefix, the sum is truncated before the segment base is added.
    const bool HasAddressSize = (Op->Flags & X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE) != 0;
    AddressMode Address = {
      .Segment = GetSegment(Op->Flags),
      .Base = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.LoadData = false}),
      .Index = Src.IsConstant ? nullptr : Src.Ref(),
      .Offset = Src.IsConstant ? static_cast<int64_t>(Src.C) : 0,
      .IndexScale = Src.IsConstant ? uint8_t {1} : AccessScale,
      .AddrSize = HasAddressSize ? GetAddressSize(Op->Flags) : OpSize::i64Bit,
    };

    switch (Action) {
    case BTAction::BTNone: {
      Value = _LoadMemGPRAutoTSO(AccessOpSize, Address, OpSize::i8Bit);
      break;
    }

    case BTAction::BTClear: {
      Ref BitMask = BitSelect.MaskBit(BitOpSize).Ref();

      if (DestIsLockedMem(Op)) {
        HandledLock = true;
        Value = _AtomicFetchCLR(OpSize::i8Bit, BitMask, LoadEffectiveAddress(this, Address, GetGPROpSize(), true));
      } else {
        Value = _LoadMemGPRAutoTSO(AccessOpSize, Address, OpSize::i8Bit);

        auto Modified = _Andn(BitOpSize, Value, BitMask);
        _StoreMemGPRAutoTSO(AccessOpSize, Address, Modified, OpSize::i8Bit);
      }
      break;
    }

    case BTAction::BTSet: {
      Ref BitMask = BitSelect.MaskBit(BitOpSize).Ref();

      if (DestIsLockedMem(Op)) {
        HandledLock = true;
        Value = _AtomicFetchOr(OpSize::i8Bit, BitMask, LoadEffectiveAddress(this, Address, GetGPROpSize(), true));
      } else {
        Value = _LoadMemGPRAutoTSO(AccessOpSize, Address, OpSize::i8Bit);

        auto Modified = _Or(BitOpSize, Value, BitMask);
        _StoreMemGPRAutoTSO(AccessOpSize, Address, Modified, OpSize::i8Bit);
      }
      break;
    }

    case BTAction::BTComplement: {
      Ref BitMask = BitSelect.MaskBit(BitOpSize).Ref();

      if (DestIsLockedMem(Op)) {
        HandledLock = true;
        Value = _AtomicFetchXor(OpSize::i8Bit, BitMask, LoadEffectiveAddress(this, Address, GetGPROpSize(), true));
      } else {
        Value = _LoadMemGPRAutoTSO(AccessOpSize, Address, OpSize::i8Bit);

        auto Modified = _Xor(BitOpSize, Value, BitMask);
        _StoreMemGPRAutoTSO(AccessOpSize, Address, Modified, OpSize::i8Bit);
        Value = Modified;
      }
      break;
    }
    }

    const bool UseConstantBitOffset = BitSelect.IsConstant && CTX->HostFeatures.SupportsFlagM;
    const unsigned CFBitOffset = UseConstantBitOffset ? static_cast<unsigned>(BitSelect.C) : 0;

    // Now shift in to the correct bit location unless RMIF can extract the constant bit directly.
    if (!UseConstantBitOffset && !BitSelect.IsDefinitelyZero()) {
      Value = _Lshr(std::max(OpSize::i32Bit, GetOpSize(Value)), Value, BitSelect.Ref());
    }

    // AMD: OF/SF/ZF/AF/PF undefined.
    // Intel: OF/SF/AF/PF undefined. ZF must be preserved.
    // We choose to preserve ZF/OF/SF since we just use an rmif
    // to insert into CF directly. We could optimize perhaps.
    if (Action == BTAction::BTComplement && !DestIsLockedMem(Op)) {
      // Unlocked memory BTC already complemented the selected bit in Value,
      // matching FEX's inverted CF convention without an extra XOR.
      SetCFInverted(Value, CFBitOffset, true);
    } else {
      if (!IsNonconstant) {
        // Keep SetCFDirect for constant-index memory BT*: avoids emitting trailing CFINV
        // and prevents loop-body unroll/STLF regressions on `bt [mem], imm; setc` loops,
        // while `bt [mem], imm; jc/jnc` still folds to tbnz/tbz via OP_XOR peeling.
        SetCFDirect(Value, CFBitOffset, true);
      } else {
        // Defer carry inversion for variable-index memory BT* so in-block setc/jc/jnc
        // avoid a serialized XOR before RMIF/BFI.
        SetRFLAG(Value, X86State::RFLAG_CF_RAW_LOC, CFBitOffset, true);
        CFInverted = false;
      }
    }
  }

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC,
                X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::IMUL1SrcOp(OpcodeArgs) {
  /* We're just going to sign-extend the non-garbage anyway.. */
  Ref Src1 = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  Ref Src2 = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  const auto Size = OpSizeFromSrc(Op);
  const auto SizeBits = IR::OpSizeAsBits(Size);

  Ref Dest {};
  Ref FlagRes {};
  Ref ResultHigh {};
  switch (Size) {
  case OpSize::i8Bit:
  case OpSize::i16Bit: {
    Src1 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src1);
    Src2 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src2);
    Dest = _Mul(OpSize::i32Bit, Src1, Src2);
    FlagRes = Dest;
    break;
  }
  case OpSize::i32Bit: {
    // Emit the 64-bit widening signed product for overflow flags and a parallel
    // 32-bit `mul` for Dest so `wD` stays at 3-cycle latency (avoiding a 1-cycle
    // 32-bit `mov wD, wN` truncation on the data path). Flipped order (`smull`
    // before `mul`) avoids an extra copy when Dest aliases Src1; when OF/CF are
    // dead, RFCE strips the flag check and RA drops the unused `_SMull`.
    FlagRes = _SMull(Src1, Src2);
    Dest = _Mul(OpSize::i32Bit, Src1, Src2);
    break;
  }
  case OpSize::i64Bit: {
    ResultHigh = _MulH(OpSize::i64Bit, Src1, Src2);
    // Flipped order to save a move
    Dest = _Mul(OpSize::i64Bit, Src1, Src2);
    FlagRes = Dest;
    break;
  }
  default: FEX_UNREACHABLE;
  }

  StoreResultGPR(Op, Dest);
  CalculateFlags_MUL(Size, FlagRes, ResultHigh);

  AcidTestFlags(X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::IMUL2SrcOp(OpcodeArgs) {
  Ref Src1 = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  Ref Src2 = LoadSourceGPR(Op, Op->Src[1], Op->Flags, {.AllowUpperGarbage = true});

  const auto Size = OpSizeFromSrc(Op);
  const auto SizeBits = IR::OpSizeAsBits(Size);

  uint64_t Multiplier {};
  if (Size >= OpSize::i32Bit && Op->Src[1].IsLiteral() && IsValueConstant(WrapNode(Src2), &Multiplier)) {
    const uint64_t AllOnes = Size == OpSize::i64Bit ? ~0ULL : ~0U;
    Multiplier &= AllOnes;
    // Only fold zero for register sources. A memory source must still be accessed.
    if ((Multiplier == 0 && Op->Src[0].IsGPR()) || Multiplier == AllOnes || (std::has_single_bit(Multiplier) && Multiplier <= (AllOnes >> 1))) {
      HandleNZCVWrite();
      InvalidatePF_AF();
      auto Zero = _InlineConstant(0);
      Ref Product;
      if (Multiplier <= 1) {
        Product = Multiplier == 0 ? Constant(0) : Src1;
        _SubNZCV(OpSize::i32Bit, Zero, Zero);
      } else if (Multiplier == AllOnes || Multiplier == 2) {
        // Negation and doubling already compute signed overflow in V.
        Product = Multiplier == AllOnes ? Ref(_SubWithFlags(Size, Zero, Src1)) : _AddWithFlags(Size, Src1, Src1);
        _CondSubNZCV(Size, Zero, Zero, CondClass::VC, 0x1);
      } else {
        // The product fits iff shifting it back arithmetically recovers the input.
        const auto Shift = std::countr_zero(Multiplier);
        Product = _Lshl(Size, Src1, _InlineConstant(Shift));
        _SubShiftNZCV(Size, Src1, Product, ShiftType::ASR, Shift);
        _CondSubNZCV(Size, Zero, Zero, CondClass::EQ, 0x1);
      }
      CFInverted = true;
      StoreResultGPR(Op, Product);
      AcidTestFlags(X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
      return;
    }
  }

  Ref Dest {};
  Ref FlagRes {};
  Ref ResultHigh {};

  switch (Size) {
  case OpSize::i8Bit:
  case OpSize::i16Bit: {
    Src1 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src1);
    Src2 = ARef(Src2).Sbfe(0, SizeBits).Ref();
    Dest = _Mul(OpSize::i32Bit, Src1, Src2);
    FlagRes = Dest;
    break;
  }
  case OpSize::i32Bit: {
    // Parallel `_SMull` for overflow flags and 32-bit `_Mul` for Dest so `wD`
    // keeps 3-cycle latency with no `mov wD, wN` truncation on the data path.
    FlagRes = _SMull(Src1, Src2);
    Dest = _Mul(OpSize::i32Bit, Src1, Src2);
    break;
  }
  case OpSize::i64Bit: {
    ResultHigh = _MulH(OpSize::i64Bit, Src1, Src2);
    // Flipped order to save a move
    Dest = _Mul(OpSize::i64Bit, Src1, Src2);
    FlagRes = Dest;
    break;
  }
  default: FEX_UNREACHABLE;
  }

  StoreResultGPR(Op, Dest);
  CalculateFlags_MUL(Size, FlagRes, ResultHigh);

  AcidTestFlags(X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::IMULOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const auto SizeBits = IR::OpSizeAsBits(Size);

  Ref Src1 = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  Ref Src2 = LoadGPRRegister(X86State::REG_RAX);

  Ref Result {};
  Ref ResultHigh {};
  if (Size == OpSize::i8Bit) {
    Src1 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src1);
    Src2 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src2);
    Result = _Mul(OpSize::i32Bit, Src1, Src2);
    // Result is stored in AX
    StoreGPRRegister(X86State::REG_RAX, Result, OpSize::i16Bit);
  } else if (Size == OpSize::i16Bit) {
    Src1 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src1);
    Src2 = _Sbfe(OpSize::i32Bit, SizeBits, 0, Src2);
    Result = _Mul(OpSize::i32Bit, Src1, Src2);
    // 16bits stored in AX, 16bits stored in DX directly via Bfxil[31:16]
    StoreGPRRegister(X86State::REG_RAX, Result, Size);
    StoreGPRDirect(X86State::REG_RDX, _Bfxil(GetGPROpSize(), 16, 16, LoadGPR(X86State::REG_RDX), Result));
  } else if (Size == OpSize::i32Bit) {
    // 32x32->64 signed widening multiply (`smull`)
    // 32bits stored in EAX, 32bits stored in EDX (both Zext to 64-bit)
    Result = _SMull(Src1, Src2);
    auto LocalResult = _Bfe(OpSize::i64Bit, 32, 0, Result);
    auto LocalResultHigh = _Bfe(OpSize::i64Bit, 32, 32, Result);
    StoreGPRRegister(X86State::REG_RAX, LocalResult);
    StoreGPRRegister(X86State::REG_RDX, LocalResultHigh);
  } else if (Size == OpSize::i64Bit) {
    if (!Is64BitMode) {
      LogMan::Msg::EFmt("Doesn't exist in 32bit mode");
      DecodeFailure = true;
      return;
    }
    // 64bits stored in RAX
    // 64bits stored in RDX
    ResultHigh = _MulH(OpSize::i64Bit, Src1, Src2);
    Result = _Mul(OpSize::i64Bit, Src1, Src2);
    StoreGPRRegister(X86State::REG_RAX, Result);
    StoreGPRRegister(X86State::REG_RDX, ResultHigh);
  } else {
    FEX_UNREACHABLE;
  }

  CalculateFlags_MUL(Size, Result, ResultHigh);

  AcidTestFlags(X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::MULOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const auto SizeBits = IR::OpSizeAsBits(Size);

  Ref Src1 = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  Ref Src2 = LoadGPRRegister(X86State::REG_RAX);

  Ref Result {};
  Ref ResultHigh {};
  uint32_t HighMask = 0;

  if (Size == OpSize::i8Bit) {
    Src1 = _Bfe(OpSize::i32Bit, SizeBits, 0, Src1);
    Src2 = _Bfe(OpSize::i32Bit, SizeBits, 0, Src2);
    Result = _UMul(OpSize::i32Bit, Src1, Src2);
    // Result is stored in AX
    StoreGPRRegister(X86State::REG_RAX, Result, OpSize::i16Bit);
    ResultHigh = Result;
    HighMask = 0xFF00U;
  } else if (Size == OpSize::i16Bit) {
    Src1 = _Bfe(OpSize::i32Bit, SizeBits, 0, Src1);
    Src2 = _Bfe(OpSize::i32Bit, SizeBits, 0, Src2);
    Result = _UMul(OpSize::i32Bit, Src1, Src2);
    // 16bits stored in AX, 16bits stored in DX directly via Bfxil[31:16]
    StoreGPRRegister(X86State::REG_RAX, Result, Size);
    StoreGPRDirect(X86State::REG_RDX, _Bfxil(GetGPROpSize(), 16, 16, LoadGPR(X86State::REG_RDX), Result));
    ResultHigh = Result;
    HighMask = 0xFFFF'0000U;
  } else if (Size == OpSize::i32Bit) {
    // 32x32->64 unsigned widening multiply (`umull`)
    // 32bits stored in EAX, 32bits stored in EDX (both Zext to 64-bit)
    Result = _UMull(Src1, Src2);
    Ref ResultLow = _Bfe(OpSize::i64Bit, 32, 0, Result);
    ResultHigh = _Bfe(OpSize::i64Bit, 32, 32, Result);
    StoreGPRRegister(X86State::REG_RAX, ResultLow);
    StoreGPRRegister(X86State::REG_RDX, ResultHigh);
  } else if (Size == OpSize::i64Bit) {
    if (!Is64BitMode) {
      LogMan::Msg::EFmt("Doesn't exist in 32bit mode");
      DecodeFailure = true;
      return;
    }
    // 64bits stored in RAX
    // 64bits stored in RDX
    //
    // Calculate high first to allow better RA.
    ResultHigh = _UMulH(OpSize::i64Bit, Src1, Src2);
    Result = _UMul(OpSize::i64Bit, Src1, Src2);
    StoreGPRRegister(X86State::REG_RAX, Result);
    StoreGPRRegister(X86State::REG_RDX, ResultHigh);
  } else {
    FEX_UNREACHABLE;
  }

  CalculateFlags_UMUL(ResultHigh, HighMask);
}

void OpDispatchBuilder::NOTOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const auto SizeBits = IR::OpSizeAsBits(Size);
  LOGMAN_THROW_A_FMT(Size >= IR::OpSize::i8Bit && Size <= IR::OpSize::i64Bit, "Invalid size");

  Ref MaskConst {};
  if (Size == OpSize::i64Bit) {
    MaskConst = Constant(~0ULL);
  } else {
    MaskConst = Constant((1ULL << SizeBits) - 1);
  }

  if (DestIsLockedMem(Op)) {
    HandledLock = true;
    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    // Result unused
    _AtomicFetchXor(Size, MaskConst, DestMem);
  } else if (!Op->Dest.IsGPR()) {
    // GPR version plays fast and loose with sizes, be safe for memory tho.
    Ref Src = LoadSourceGPR(Op, Op->Dest, Op->Flags);
    Src = _Xor(OpSize::i64Bit, Src, MaskConst);
    StoreResultGPR(Op, Src);
  } else {
    // Specially handle high bits so we can invert in place with the correct
    // mask and a larger type.
    auto Dest = Op->Dest;
    if (Dest.Data.GPR.HighBits) {
      LOGMAN_THROW_A_FMT(Size == OpSize::i8Bit, "Only 8-bit GPRs get high bits");
      MaskConst = Constant(0xFF00);
      Dest.Data.GPR.HighBits = false;
    }

    // Always load full size, we explicitly want the upper bits to get the
    // insert behaviour for free/implicitly.
    const auto GPRSize = GetGPROpSize();
    Ref Src = LoadSourceGPR_WithOpSize(Op, Dest, GPRSize, Op->Flags);

    // For 8/16-bit, use 64-bit invert so we invert in place, while getting
    // insert behaviour. For 32-bit, use 32-bit invert to zero the upper bits.
    const auto EffectiveSize = Size == OpSize::i32Bit ? OpSize::i32Bit : GPRSize;

    // If we're inverting the whole thing, use Not instead of Xor to save a constant.
    if (Size >= OpSize::i32Bit) {
      Src = _Not(EffectiveSize, Src);
    } else {
      Src = _Xor(EffectiveSize, Src, MaskConst);
    }

    // Always store 64-bit, the Not/Xor correctly handle the upper bits and this
    // way we can delete the store.
    StoreResultGPR_WithOpSize(Op, Dest, Src, GPRSize);
  }
}

void OpDispatchBuilder::XADDOp(OpcodeArgs) {
  Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.LoadData = false});
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
  Ref Result;

  if (Op->Dest.IsGPR()) {
    // If this is a GPR then we can just do an Add
    Result = CalculateFlags_ADD(OpSizeFromSrc(Op), Dest, Src);

    // Previous value in dest gets stored in src
    StoreResultGPR(Op, Op->Src[0], Dest);

    // Calculated value gets stored in dst (order is important if dst is same as src)
    StoreResultGPR(Op, Result);
  } else {
    HandledLock = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK;
    Dest = AppendSegmentOffset(Dest, Op->Flags);
    auto Before = _AtomicFetchAdd(OpSizeFromSrc(Op), Src, Dest);
    CalculateFlags_ADD(OpSizeFromSrc(Op), Before, Src);
    StoreResultGPR(Op, Op->Src[0], Before);
  }
}

void OpDispatchBuilder::PopcountOp(OpcodeArgs) {
  // DEF_OP(Popcount) masks <32-bit inputs on CSSC and ignores upper bytes on AdvSIMD (addp over low 2 bytes).
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
  Src = _Popcount(OpSizeFromSrc(Op), Src);
  StoreResultGPR(Op, Src);

  // We need to set ZF while clearing the rest of NZCV. The result of a popcount
  // is in the range [0, 63]. In particular, it is always positive. So a
  // combined NZ test will correctly zero SF/CF/OF while setting ZF.
  SetNZ_ZeroCV(OpSize::i32Bit, Src);
  ZeroPF_AF();
}

Ref OpDispatchBuilder::CalculateAFForDecimal(Ref A) {
  auto Nibble = _And(OpSize::i64Bit, A, Constant(0xF));
  auto Greater = Select01(OpSize::i64Bit, CondClass::UGT, Nibble, Constant(9));

  return _Or(OpSize::i64Bit, LoadAF(), Greater);
}

void OpDispatchBuilder::DAAOp(OpcodeArgs) {
  CalculateDeferredFlags();
  auto AL = LoadGPRRegister(X86State::REG_RAX, OpSize::i8Bit);
  auto CFInv = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC, true);
  auto AF = CalculateAFForDecimal(AL);

  // CF |= (AL > 0x99);
  CFInv = _And(OpSize::i64Bit, CFInv, Select01(OpSize::i64Bit, CondClass::ULE, AL, Constant(0x99)));

  // AL = AF ? (AL + 0x6) : AL;
  AL = _Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::NEQ, AF, Constant(0), Add(OpSize::i64Bit, AL, 0x6), AL);

  // AL = CF ? (AL + 0x60) : AL;
  AL = _Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::EQ, CFInv, Constant(0), Add(OpSize::i64Bit, AL, 0x60), AL);

  // SF, ZF, PF set according to result. CF set per above. OF undefined.
  StoreGPRRegister(X86State::REG_RAX, AL, OpSize::i8Bit);
  SetNZ_ZeroCV(OpSize::i8Bit, AL);
  SetCFInverted(CFInv);
  CalculatePFAFFromHost(AL);
  SetAFAndFixup(AF);

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC);
}

void OpDispatchBuilder::DASOp(OpcodeArgs) {
  CalculateDeferredFlags();
  auto AL = LoadGPRRegister(X86State::REG_RAX, OpSize::i8Bit);
  auto CF = GetRFLAG(FEXCore::X86State::RFLAG_CF_RAW_LOC);
  auto AF = CalculateAFForDecimal(AL);

  // CF |= (AL > 0x99);
  CF = _Or(OpSize::i64Bit, CF, Select01(OpSize::i64Bit, CondClass::UGT, AL, Constant(0x99)));

  // NewCF = CF | (AF && (Borrow from AL - 6))
  auto NewCF = _Or(OpSize::i32Bit, CF, _Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::ULT, AL, Constant(6), AF, CF));

  // AL = AF ? (AL - 0x6) : AL;
  AL = _Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::NEQ, AF, Constant(0), Sub(OpSize::i64Bit, AL, 0x6), AL);

  // AL = CF ? (AL - 0x60) : AL;
  AL = _Select(OpSize::i64Bit, OpSize::i64Bit, CondClass::NEQ, CF, Constant(0), Sub(OpSize::i64Bit, AL, 0x60), AL);

  // SF, ZF, PF set according to result. CF set per above. OF undefined.
  StoreGPRRegister(X86State::REG_RAX, AL, OpSize::i8Bit);
  SetNZ_ZeroCV(OpSize::i8Bit, AL);
  SetCFDirect(NewCF);
  CalculatePFAFFromHost(AL);
  SetAFAndFixup(AF);

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC);
}

void OpDispatchBuilder::AAAOp(OpcodeArgs) {
  auto A = LoadGPRRegister(X86State::REG_RAX);
  auto AF = CalculateAFForDecimal(A);

  // CF = AF, OF/SF/ZF/PF undefined
  SetCFDirect_InvalidateNZV(AF);
  SetAFAndFixup(AF);
  CalculateDeferredFlags();

  // AX = CF ? (AX + 0x106) : 0
  A = NZCVSelect(OpSize::i32Bit, CondClass::UGE /* CF = 1 */, Add(OpSize::i32Bit, A, 0x106), A);

  // AL = AL & 0x0F
  A = _And(OpSize::i32Bit, A, Constant(0xFF0F));
  StoreGPRRegister(X86State::REG_RAX, A, OpSize::i16Bit);
  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::AASOp(OpcodeArgs) {
  auto A = LoadGPRRegister(X86State::REG_RAX);
  auto AF = CalculateAFForDecimal(A);

  // CF = AF, OF/SF/ZF/PF undefined
  SetCFDirect_InvalidateNZV(AF);
  SetAFAndFixup(AF);
  CalculateDeferredFlags();

  // AX = CF ? (AX - 0x106) : 0
  A = NZCVSelect(OpSize::i32Bit, CondClass::UGE /* CF = 1 */, Sub(OpSize::i32Bit, A, 0x106), A);

  // AL = AL & 0x0F
  A = _And(OpSize::i32Bit, A, Constant(0xFF0F));
  StoreGPRRegister(X86State::REG_RAX, A, OpSize::i16Bit);

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::AAMOp(OpcodeArgs) {
  StoreStateForDivideError();

  auto AL = LoadGPRRegister(X86State::REG_RAX, OpSize::i8Bit);
  auto Imm8 = Constant(Op->Src[0].Literal() & 0xFF);
  Ref Quotient = _AllocateGPR(true);
  Ref Remainder = _AllocateGPR(true);
  _UDiv(OpSize::i64Bit, AL, Invalid(), Imm8, Quotient, Remainder);
  auto Res = _AddShift(OpSize::i64Bit, Remainder, Quotient, ShiftType::LSL, 8);
  StoreGPRRegister(X86State::REG_RAX, Res, OpSize::i16Bit);

  SetNZ_ZeroCV(OpSize::i8Bit, Res);
  CalculatePFAFFromHost(Res);
  InvalidateAF();

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_CF_RAW_LOC);
}

void OpDispatchBuilder::AADOp(OpcodeArgs) {
  auto A = LoadGPRRegister(X86State::REG_RAX);
  auto AH = _Lshr(OpSize::i32Bit, A, Constant(8));
  auto Imm8 = Constant(Op->Src[0].Literal() & 0xFF);
  auto NewAL = Add(OpSize::i64Bit, A, _Mul(OpSize::i64Bit, AH, Imm8));
  auto Result = _And(OpSize::i64Bit, NewAL, Constant(0xFF));
  StoreGPRRegister(X86State::REG_RAX, Result, OpSize::i16Bit);

  SetNZ_ZeroCV(OpSize::i8Bit, Result);
  CalculatePFAFFromHost(Result);
  InvalidateAF();

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_CF_RAW_LOC);
}

void OpDispatchBuilder::XLATOp(OpcodeArgs) {
  // With the address size prefix, the sum of both registers is truncated before the segment base is added.
  AddressMode A = {
    .Segment = GetSegment(Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX),
    .Base = LoadGPRRegister(X86State::REG_RBX),
    .Index = LoadGPRRegister(X86State::REG_RAX, OpSize::i8Bit),
    .AddrSize = GetAddressSize(Op->Flags),
  };
  auto Res = _LoadMemGPRAutoTSO(OpSize::i8Bit, A, OpSize::i8Bit);

  StoreGPRRegister(X86State::REG_RAX, Res, OpSize::i8Bit);
}

void OpDispatchBuilder::ReadSegmentReg(OpcodeArgs, OpDispatchBuilder::Segment Seg) {
  // 64-bit only
  // Doesn't hit the segment register optimization
  const auto Size = OpSizeFromSrc(Op);
  Ref Src {};
  if (Seg == Segment::FS) {
    Src = _LoadContextGPR(Size, offsetof(FEXCore::Core::CPUState, fs_cached));
  } else {
    Src = _LoadContextGPR(Size, offsetof(FEXCore::Core::CPUState, gs_cached));
  }

  StoreResultGPR(Op, Src);
}

void OpDispatchBuilder::WriteSegmentReg(OpcodeArgs, OpDispatchBuilder::Segment Seg) {
  // Documentation claims that the 32-bit version of this instruction inserts in to the lower 32-bits of the segment
  // This is incorrect and it instead zero extends the 32-bit value to 64-bit
  const auto Size = OpSizeFromDst(Op);
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags);
  if (Seg == Segment::FS) {
    _StoreContextGPR(Size, Src, offsetof(FEXCore::Core::CPUState, fs_cached));
    InvalidateReg(FSBaseIndex);
  } else {
    _StoreContextGPR(Size, Src, offsetof(FEXCore::Core::CPUState, gs_cached));
    InvalidateReg(GSBaseIndex);
  }
  AddrCache.InvalidateSegments();
}

void OpDispatchBuilder::EnterOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto OperandSize = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_OPERAND_SIZE) ? OpSize::i16Bit : GPRSize;
  const uint64_t Value = Op->Src[0].Literal();

  const uint16_t AllocSpace = Value & 0xFFFF;
  const uint8_t Level = (Value >> 16) & 0x1F;

  const auto PushValue = [&](IR::OpSize Size, Ref Src) -> Ref {
    auto OldSP = LoadGPRRegister(X86State::REG_RSP);
    auto NewSP = _Push(GPRSize, Size, Src, OldSP);

    // Store the new stack pointer
    StoreGPRRegister(X86State::REG_RSP, NewSP);
    return NewSP;
  };

  auto OldBP = LoadGPRRegister(X86State::REG_RBP);
  auto NewSP = PushValue(OperandSize, OldBP);
  auto temp_RBP = NewSP;

  if (Level > 0) {
    LeaveBlockAtOnce();
    for (uint8_t i = 1; i < Level; ++i) {
      auto MemLoc = Sub(GPRSize, OldBP, i * IR::OpSizeToSize(OperandSize));
      auto Mem = _LoadMemGPR(OperandSize, MemLoc, OperandSize);
      NewSP = PushValue(OperandSize, Mem);
    }
    NewSP = PushValue(OperandSize, temp_RBP);
  }
  NewSP = Sub(GPRSize, NewSP, AllocSpace);
  StoreGPRRegister(X86State::REG_RSP, NewSP);
  StoreGPRRegister(X86State::REG_RBP, temp_RBP);
}

void OpDispatchBuilder::SGDTOp(OpcodeArgs) {
  auto DestAddress = MakeSegmentAddress(Op, Op->Dest);

  // Store an emulated value in the format of:
  // uint16_t Limit;
  // {uint32_t,uint64_t} Base;
  //
  // Limit is always 0
  // Base is always in kernel space at: 0xFFFFFFFFFFFE0000ULL
  //
  // Operand size prefix is ignored on this instruction, size purely depends on operating mode.
  uint64_t GDTAddress = 0xFFFFFFFFFFFE0000ULL;
  auto GDTStoreSize = OpSize::i64Bit;
  if (!Is64BitMode) {
    // Mask off upper bits if 32-bit result.
    GDTAddress &= ~0U;
    GDTStoreSize = OpSize::i32Bit;
  }

  _StoreMemGPRAutoTSO(OpSize::i16Bit, DestAddress, Constant(0));
  _StoreMemGPRAutoTSO(GDTStoreSize, AddressMode {.Base = DestAddress, .Offset = 2, .AddrSize = OpSize::i64Bit}, Constant(GDTAddress));
}

void OpDispatchBuilder::SIDTOp(OpcodeArgs) {
  auto DestAddress = MakeSegmentAddress(Op, Op->Dest);

  // See SGDTOp, matches Linux in reported values
  uint64_t IDTAddress = 0xFFFFFE0000000000ULL;
  auto IDTStoreSize = OpSize::i64Bit;
  if (!Is64BitMode) {
    // Mask off upper bits if 32-bit result.
    IDTAddress &= ~0U;
    IDTStoreSize = OpSize::i32Bit;
  }

  _StoreMemGPRAutoTSO(OpSize::i16Bit, DestAddress, Constant(0xfff));
  _StoreMemGPRAutoTSO(IDTStoreSize, AddressMode {.Base = DestAddress, .Offset = 2, .AddrSize = OpSize::i64Bit}, Constant(IDTAddress));
}

void OpDispatchBuilder::SMSWOp(OpcodeArgs) {
  const bool IsMemDst = DestIsMem(Op);

  IR::OpSize DstSize {OpSize::iInvalid};
  Ref Const = Constant((1U << 31) | ///< PG - Paging
                       (0U << 30) | ///< CD - Cache Disable
                       (0U << 29) | ///< NW - Not Writethrough (Legacy, now ignored)
                       ///< [28:19] - Reserved
                       (1U << 18) | ///< AM - Alignment Mask
                       ///< 17 - Reserved
                       (1U << 16) | ///< WP - Write Protect
                       ///< [15:6] - Reserved
                       (1U << 5) | ///< NE - Numeric Error
                       (1U << 4) | ///< ET - Extension Type (Legacy, now reserved and 1)
                       (0U << 3) | ///< TS - Task Switched
                       (0U << 2) | ///< EM - Emulation
                       (1U << 1) | ///< MP - Monitor Coprocessor
                       (1U << 0)); ///< PE - Protection Enabled
  const auto OpAddr = X86Tables::DecodeFlags::GetOpAddr(Op->Flags, 0);
  if (Is64BitMode) {
    DstSize = OpAddr == X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST  ? OpSize::i16Bit :
              OpAddr == X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST ? OpSize::i64Bit :
                                                                          OpSize::i32Bit;

    if (!IsMemDst && DstSize == OpSize::i32Bit) {
      // Special-case version of `smsw ebx`. This instruction does an insert in to the lower 32-bits on 64-bit hosts.
      // Override and insert.
      auto Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GetGPROpSize(), Op->Flags);
      Const = _Bfi(OpSize::i64Bit, 32, 0, Dest, Const);
      DstSize = OpSize::i64Bit;
    }
  } else {
    DstSize = OpAddr == X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST ? OpSize::i16Bit : OpSize::i32Bit;
  }

  if (IsMemDst) {
    // Memory destination always writes only 16-bits.
    DstSize = OpSize::i16Bit;
  }

  StoreResultGPR_WithOpSize(Op, Op->Dest, Const, DstSize);
}

void OpDispatchBuilder::SLDTOp(OpcodeArgs) {
  const bool IsMemDst = DestIsMem(Op);

  IR::OpSize DstSize {OpSize::iInvalid};
  Ref Const = _Constant(0);

  const auto OpAddr = X86Tables::DecodeFlags::GetOpAddr(Op->Flags, 0);
  if (Is64BitMode) {
    DstSize = OpAddr == X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST  ? OpSize::i16Bit :
              OpAddr == X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST ? OpSize::i64Bit :
                                                                          OpSize::i32Bit;

    if (!IsMemDst && DstSize == OpSize::i32Bit) {
      // Special-case version of `sldt ebx`. This instruction does an insert in to the lower 32-bits on 64-bit hosts.
      // Override and insert.
      auto Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GetGPROpSize(), Op->Flags);
      Const = _Bfi(OpSize::i64Bit, 32, 0, Dest, Const);
      DstSize = OpSize::i64Bit;
    }
  } else {
    DstSize = OpAddr == X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST ? OpSize::i16Bit : OpSize::i32Bit;
  }

  if (IsMemDst) {
    // Memory destination always writes only 16-bits.
    DstSize = OpSize::i16Bit;
  }

  StoreResultGPR_WithOpSize(Op, Op->Dest, Const, DstSize);
}

OpDispatchBuilder::CycleCounterPair OpDispatchBuilder::CycleCounter(bool SelfSynchronizingLoads) {
  Ref CounterLow {};
  Ref CounterHigh {};
  auto Counter = _CycleCounter(SelfSynchronizingLoads);
  if (CTX->Config.TSCScale) {
    CounterLow = _Lshl(OpSize::i32Bit, Counter, Constant(CTX->Config.TSCScale));
    CounterHigh = _Lshr(OpSize::i64Bit, Counter, Constant(32 - CTX->Config.TSCScale));
  } else {
    CounterLow = _Bfe(OpSize::i64Bit, 32, 0, Counter);
    CounterHigh = _Bfe(OpSize::i64Bit, 32, 32, Counter);
  }

  return {
    .CounterLow = CounterLow,
    .CounterHigh = CounterHigh,
  };
}

void OpDispatchBuilder::RDTSCOp(OpcodeArgs) {
  auto Counter = CycleCounter(false);
  StoreGPRRegister(X86State::REG_RAX, Counter.CounterLow);
  StoreGPRRegister(X86State::REG_RDX, Counter.CounterHigh);
}

void OpDispatchBuilder::INCOp(OpcodeArgs) {
  Ref Dest;
  Ref Result;
  const auto Size = GetSrcBitSize(Op);
  const bool IsLocked = DestIsLockedMem(Op);
  const bool NarrowFlagM = Size < 32 && CTX->HostFeatures.SupportsFlagM;

  if (IsLocked) {
    HandledLock = true;

    Ref DestAddress = MakeSegmentAddress(Op, Op->Dest);
    Dest = _AtomicFetchAdd(OpSizeFromSrc(Op), Constant(1), DestAddress);
    if (NarrowFlagM) {
      Dest = _Sbfe(OpSize::i32Bit, Size, 0, Dest);
    }
  } else if (NarrowFlagM && Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR < X86State::REG_XMM_0) {
    Ref RawDest = LoadGPRRegister(Op->Dest.Data.GPR.GPR);
    Dest = _Sbfe(OpSize::i32Bit, Size, Op->Dest.Data.GPR.HighBits ? 8 : 0, RawDest);
  } else {
    Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= 32});
    if (NarrowFlagM) {
      Dest = _Sbfe(OpSize::i32Bit, Size, 0, Dest);
    }
  }

  CalculateDeferredFlags();

  if (NarrowFlagM) {
    // Sign-extended input ensures Result is in [-127, 128] / [-32767, 32768],
    // so SETF8/SETF16 sets exact N, Z, and V (= Result[Size] ^ Result[Size-1])
    // while preserving C.
    Result = Add(OpSize::i32Bit, Dest, 1);
    if (!APFLG()) {
      CalculatePF(Result);
      CalculateAF(Dest, Constant(1));
    }

    HandleNZCV_RMW();
    _SetSmallNZV(OpSizeFromSrc(Op), Result);

    // SETF8/SETF16 clobber PF/AF under APFLG, so insert PF/AF afterwards.
    if (APFLG()) {
      CalculateAF(Dest, Constant(1));
      CalculatePF(Result);
    }
  } else {
    Result = CalculateFlags_ADD(OpSizeFromSrc(Op), Dest, Constant(1), false);
  }

  if (!IsLocked) {
    StoreResultGPR(Op, Result);
  }
}

void OpDispatchBuilder::DECOp(OpcodeArgs) {
  Ref Dest;
  Ref Result;
  const auto Size = GetSrcBitSize(Op);
  const bool IsLocked = DestIsLockedMem(Op);
  const bool NarrowFlagM = Size < 32 && CTX->HostFeatures.SupportsFlagM;

  if (IsLocked) {
    HandledLock = true;

    Ref DestAddress = MakeSegmentAddress(Op, Op->Dest);

    // Use Add instead of Sub to avoid a NEG
    Dest = _AtomicFetchAdd(OpSizeFromSrc(Op), Constant(Size == 64 ? -1 : ((1ULL << Size) - 1)), DestAddress);
    if (NarrowFlagM) {
      Dest = _Sbfe(OpSize::i32Bit, Size, 0, Dest);
    }
  } else if (NarrowFlagM && Op->Dest.IsGPR() && Op->Dest.Data.GPR.GPR < X86State::REG_XMM_0) {
    Ref RawDest = LoadGPRRegister(Op->Dest.Data.GPR.GPR);
    Dest = _Sbfe(OpSize::i32Bit, Size, Op->Dest.Data.GPR.HighBits ? 8 : 0, RawDest);
  } else {
    Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = Size >= 32});
    if (NarrowFlagM) {
      Dest = _Sbfe(OpSize::i32Bit, Size, 0, Dest);
    }
  }

  CalculateDeferredFlags();

  if (NarrowFlagM) {
    // Sign-extended input ensures Result is in [-129, 126] / [-32769, 32766],
    // so SETF8/SETF16 sets exact N, Z, and V (= Result[Size] ^ Result[Size-1])
    // while preserving C.
    Result = Sub(OpSize::i32Bit, Dest, 1);
    if (!APFLG()) {
      CalculatePF(Result);
      CalculateAF(Dest, Constant(1));
    }

    HandleNZCV_RMW();
    _SetSmallNZV(OpSizeFromSrc(Op), Result);

    // SETF8/SETF16 clobber PF/AF under APFLG, so insert PF/AF afterwards.
    if (APFLG()) {
      CalculateAF(Dest, Constant(1));
      CalculatePF(Result);
    }
  } else {
    Result = CalculateFlags_SUB(OpSizeFromSrc(Op), Dest, Constant(1), false);
  }

  if (!IsLocked) {
    StoreResultGPR(Op, Result);
  }
}

void OpDispatchBuilder::StoreRepeatedStringRegister(uint32_t GPR, Ref Value, Ref Counter, IR::OpSize AddrSize) {
  if (AddrSize < GetGPROpSize()) {
    uint64_t ConstCount {};
    Ref NewValue = _Bfe(OpSize::i64Bit, IR::OpSizeAsBits(AddrSize), 0, Value);
    if (IsValueConstant(WrapNode(Counter), &ConstCount) && ConstCount != 0) {
      Value = NewValue;
    } else {
      // Without a single iteration, the CPU doesn't write the register, and its upper half stays.
      Ref OldValue = LoadGPRRegister(GPR);
      Value = _Select(OpSize::i64Bit, OpSize::i32Bit, CondClass::EQ, Counter, Constant(0), OldValue, NewValue);
    }
  }
  StoreGPRRegister(GPR, Value);
}

void OpDispatchBuilder::StoreStringCounter(Ref Counter, IR::OpSize AddrSize) {
  // A write to ECX in 64-bit code clears the upper half of RCX, which it already is in Counter. A write to CX keeps the rest of ECX.
  StoreGPRRegister(X86State::REG_RCX, Counter, AddrSize == OpSize::i16Bit ? AddrSize : GetGPROpSize());
}

void OpDispatchBuilder::STOSOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  const auto AddrSize = GetAddressSize(Op->Flags);
  const bool Repeat = (Op->Flags & (FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX | FEXCore::X86Tables::DecodeFlags::FLAG_REPNE_PREFIX)) != 0;

  const auto StoreElement = [&]() {
    // Src is used only for a store of the same size so allow garbage
    Ref Src = LoadGPRRegister(X86State::REG_RAX, Size, 0, true);

    // Only ES prefix
    Ref RDI = LoadGPRRegister(X86State::REG_RDI, AddrSize);
    Ref Dest = AppendSegmentOffset(RDI, 0, X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

    // Store to memory where RDI points
    if (CTX->IsMemcpyAtomicTSOEnabled()) {
      _StoreMemGPRAutoTSO(Size, Dest, Src, Size);
    } else {
      _StoreMem(RegClass::GPR, Size, Src, Dest, Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    }

    // Offset the pointer
    StoreGPRResultWithZExtSemantics(X86State::REG_RDI, OffsetByDir(RDI, IR::OpSizeToSize(Size)), AddrSize);
  };

  if (!Repeat) {
    StoreElement();
  } else if (AddrSize == OpSize::i16Bit) {
    // MemSet doesn't wrap the address at 64KB.
    RepeatStringElement(StoreElement);
  } else {
    // Peek known-constant RCX and RAX before emitting MemSet.
    uint64_t ConstCount {};
    bool HasConstCount = false;
    if (const Ref RCXDef = RegCache.LastDef[GPR0Index + X86State::REG_RCX]) {
      if (IsValueConstant(WrapNode(RCXDef), &ConstCount)) {
        const uint64_t CountMask = AddrSize == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(AddrSize)) - 1);
        ConstCount &= CountMask;
        HasConstCount = true;
        if (ConstCount == 0) {
          return;
        }
      }
    }

    // FEX doesn't support partial faulting REP instructions.
    // Converting this to a `MemSet` IR op optimizes this quite significantly in our codegen.
    // If FEX is to gain support for faulting REP instructions, then this implementation needs to change significantly.
    LeaveBlockAtOnce();
    Ref Src {};
    if (const Ref RAXDef = RegCache.LastDef[GPR0Index + X86State::REG_RAX]) {
      uint64_t ConstVal {};
      if (IsValueConstant(WrapNode(RAXDef), &ConstVal)) {
        const uint64_t ValMask = Size == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(Size)) - 1);
        if ((ConstVal & ValMask) == 0) {
          Src = Constant(0);
        }
      }
    }
    if (!Src) {
      // MemSet only reads the low Size bytes of Value, so upper garbage is safe.
      Src = LoadGPRRegister(X86State::REG_RAX, Size, 0, true);
    }
    Ref Dest = LoadGPRRegister(X86State::REG_RDI, AddrSize);

    // Only ES prefix
    auto Segment = GetSegment(0, FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

    Ref Counter = HasConstCount ? Constant(ConstCount) : LoadGPRRegister(X86State::REG_RCX, AddrSize);

    auto Result = _MemSet(CTX->IsAtomicTSOEnabled(), Size, Segment ?: InvalidNode, Dest, Src, Counter, LoadDir(1));
    StoreRepeatedStringRegister(X86State::REG_RCX, Constant(0), Counter, AddrSize);
    StoreRepeatedStringRegister(X86State::REG_RDI, Result, Counter, AddrSize);
  }
}

void OpDispatchBuilder::MOVSOp(OpcodeArgs) {
  // RA now can handle these to be here, to avoid DF accesses
  const auto Size = OpSizeFromSrc(Op);
  const auto AddrSize = GetAddressSize(Op->Flags);
  const bool Repeat = (Op->Flags & (FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX | FEXCore::X86Tables::DecodeFlags::FLAG_REPNE_PREFIX)) != 0;

  const auto MoveElement = [&]() {
    Ref RSI = LoadGPRRegister(X86State::REG_RSI, AddrSize);
    Ref RDI = LoadGPRRegister(X86State::REG_RDI, AddrSize);

    // The segment bases are only a part of the addresses, and not of what gets written back.
    Ref SrcAddr = AppendSegmentOffset(RSI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);
    Ref DstAddr = AppendSegmentOffset(RDI, 0, X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

    if (CTX->IsMemcpyAtomicTSOEnabled()) {
      auto Src = _LoadMemGPRAutoTSO(Size, SrcAddr, Size);

      // Store to memory where RDI points
      _StoreMemGPRAutoTSO(Size, DstAddr, Src, Size);
    } else {
      auto Src = _LoadMem(RegClass::GPR, Size, SrcAddr, Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
      _StoreMem(RegClass::GPR, Size, Src, DstAddr, Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    }

    RSI = OffsetByDir(RSI, IR::OpSizeToSize(Size));
    RDI = OffsetByDir(RDI, IR::OpSizeToSize(Size));

    StoreGPRResultWithZExtSemantics(X86State::REG_RSI, RSI, AddrSize);
    StoreGPRResultWithZExtSemantics(X86State::REG_RDI, RDI, AddrSize);
  };

  if (!Repeat) {
    MoveElement();
  } else if (AddrSize == OpSize::i16Bit) {
    // MemCpy doesn't wrap the addresses at 64KB.
    RepeatStringElement(MoveElement);
  } else {
    uint64_t ConstCount {};
    bool HasConstCount = false;
    if (const Ref RCXDef = RegCache.LastDef[GPR0Index + X86State::REG_RCX]) {
      if (IsValueConstant(WrapNode(RCXDef), &ConstCount)) {
        const uint64_t CountMask = AddrSize == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(AddrSize)) - 1);
        ConstCount &= CountMask;
        HasConstCount = true;
        if (ConstCount == 0) {
          return;
        }
      }
    }

    LeaveBlockAtOnce();
    auto SrcAddr = LoadGPRRegister(X86State::REG_RSI, AddrSize);
    auto DstAddr = LoadGPRRegister(X86State::REG_RDI, AddrSize);
    auto Counter = HasConstCount ? Constant(ConstCount) : LoadGPRRegister(X86State::REG_RCX, AddrSize);

    auto DstSegment = GetSegment(0, FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);
    auto SrcSegment = GetSegment(Op->Flags, FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX);

    if (DstSegment) {
      DstAddr = Add(OpSize::i64Bit, DstAddr, DstSegment);
    }

    if (SrcSegment) {
      SrcAddr = Add(OpSize::i64Bit, SrcAddr, SrcSegment);
    }

    Ref Result_Src = _AllocateGPR(false);
    Ref Result_Dst = _AllocateGPR(false);
    _MemCpy(CTX->IsAtomicTSOEnabled(), Size, DstAddr, SrcAddr, Counter, LoadDir(1), Result_Dst, Result_Src);

    if (DstSegment) {
      Result_Dst = Sub(OpSize::i64Bit, Result_Dst, DstSegment);
    }

    if (SrcSegment) {
      Result_Src = Sub(OpSize::i64Bit, Result_Src, SrcSegment);
    }

    StoreRepeatedStringRegister(X86State::REG_RCX, Constant(0), Counter, AddrSize);
    StoreRepeatedStringRegister(X86State::REG_RDI, Result_Dst, Counter, AddrSize);
    StoreRepeatedStringRegister(X86State::REG_RSI, Result_Src, Counter, AddrSize);
  }
}

void OpDispatchBuilder::CMPSOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  OpSize AddrSize = GetAddressSize(Op->Flags);

  bool Repeat = Op->Flags & (FEXCore::X86Tables::DecodeFlags::FLAG_REPNE_PREFIX | FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX);
  if (!Repeat) {
    Ref Src_RSI = LoadGPRRegister(X86State::REG_RSI, AddrSize);
    Ref Src_RDI = LoadGPRRegister(X86State::REG_RDI, AddrSize);

    Ref Dest_RSI = AppendSegmentOffset(Src_RSI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);
    Ref Dest_RDI = AppendSegmentOffset(Src_RDI, 0, X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

    auto Src1 = _LoadMemGPRAutoTSO(Size, Dest_RDI, Size);
    auto Src2 = _LoadMemGPRAutoTSO(Size, Dest_RSI, Size);

    CalculateFlags_SUB(OpSizeFromSrc(Op), Src2, Src1);

    Dest_RDI = OffsetByDir(Src_RDI, IR::OpSizeToSize(Size));
    if (Is64BitMode && AddrSize == OpSize::i32Bit) {
      Dest_RDI = _Bfe(OpSize::i64Bit, 32, 0, Dest_RDI);
      StoreGPRRegister(X86State::REG_RDI, Dest_RDI);
    } else {
      StoreGPRRegister(X86State::REG_RDI, Dest_RDI, AddrSize);
    }

    Dest_RSI = OffsetByDir(Src_RSI, IR::OpSizeToSize(Size));
    if (Is64BitMode && AddrSize == OpSize::i32Bit) {
      Dest_RSI = _Bfe(OpSize::i64Bit, 32, 0, Dest_RSI);
      StoreGPRRegister(X86State::REG_RSI, Dest_RSI);
    } else {
      StoreGPRRegister(X86State::REG_RSI, Dest_RSI, AddrSize);
    }
  } else {
    // Peek known-constant DF and RCX before CondJump flushes the register cache.
    int32_t KnownConstDF = 0;
    if (RegCache.Cached & (1ull << DFIndex)) {
      uint64_t ConstDF {};
      if (IsValueConstant(WrapNode(RegCache.Value[DFIndex]), &ConstDF)) {
        KnownConstDF = static_cast<int64_t>(ConstDF) < 0 ? -1 : 1;
      }
    }
    bool KnownNonZeroCount = false;
    if (const Ref RCXDef = RegCache.LastDef[GPR0Index + X86State::REG_RCX]) {
      uint64_t ConstRCX {};
      if (IsValueConstant(WrapNode(RCXDef), &ConstRCX)) {
        const uint64_t CountMask = AddrSize == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(AddrSize)) - 1);
        if ((ConstRCX & CountMask) == 0) {
          return;
        }
        KnownNonZeroCount = true;
      }
    }

    // Calculate flags early.
    CalculateDeferredFlags();

    const bool REPE = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX) != 0;

    // If rcx = 0, skip the whole loop.
    // The counter is ECX with the address size prefix.
    IRPair<IROp_CondJump> OuterJump {};
    if (!KnownNonZeroCount) {
      Ref Counter = LoadGPRRegister(X86State::REG_RCX, AddrSize);
      OuterJump = CondJump(Counter, CondClass::EQ);

      auto BeforeLoop = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetFalseJumpTarget(OuterJump, BeforeLoop);
      SetCurrentCodeBlock(BeforeLoop);
      StartNewBlock();
    }

    const uint32_t SegPrefix = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS;
    const bool HasSegOverride =
      SegPrefix == FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX || SegPrefix == FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX;

    if (Is64BitMode && AddrSize == OpSize::i64Bit && !CTX->IsAtomicTSOEnabled() && !HasSegOverride) {
      Ref DstAddr = _RMWHandle(LoadGPRRegister(X86State::REG_RDI));
      Ref SrcAddr = _RMWHandle(LoadGPRRegister(X86State::REG_RSI));
      Ref Len = _RMWHandle(LoadGPRRegister(X86State::REG_RCX));
      Ref Dir = KnownConstDF != 0 ? Ref(_InlineConstant(KnownConstDF)) : LoadDF();
      Ref LastSrc = _AllocateGPR(false);
      Ref LastDst = _AllocateGPR(false);

      _RepCmps(Size, REPE, DstAddr, SrcAddr, Len, Dir, LastSrc, LastDst);

      StoreGPRRegister(X86State::REG_RDI, DstAddr);
      StoreGPRRegister(X86State::REG_RSI, SrcAddr);
      StoreGPRRegister(X86State::REG_RCX, Len);

      CalculateFlags_SUB(Size, LastSrc, LastDst);
    } else {
      const auto EmitCmpsLoop = [this, Op, Size, AddrSize, REPE](int32_t PtrDir) {
        IRPair<IROp_CondJump> InnerJump;
        auto JumpIntoLoop = Jump();

        // Setup for the loop
        auto LoopHeader = CreateNewCodeBlockAfter(GetCurrentBlock());
        SetCurrentCodeBlock(LoopHeader);
        StartNewBlock();
        SetJumpTarget(JumpIntoLoop, LoopHeader);

        // Working loop
        {
          Ref Src_RSI = LoadGPRRegister(X86State::REG_RSI, AddrSize);
          Ref Src_RDI = LoadGPRRegister(X86State::REG_RDI, AddrSize);

          Ref Dest_RSI = AppendSegmentOffset(Src_RSI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);
          Ref Dest_RDI = AppendSegmentOffset(Src_RDI, 0, X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

          auto Src1 = _LoadMemGPRAutoTSO(Size, Dest_RDI, Size);
          auto Src2 = _LoadMemGPR(Size, Dest_RSI, Size);

          if (APFLG()) {
            // PF/AF registers may be reclaimed for dynamic RA under APFLG, so park
            // the loop operands in the dedicated CMPS context slots instead.
            _StoreContextGPR(Size, Src1, offsetof(Core::CPUState, CmpsLoopOperands[0]));
            _StoreContextGPR(Size, Src2, offsetof(Core::CPUState, CmpsLoopOperands[1]));
          } else {
            // We'll calculate PF/AF after the loop, so use them as temporaries here.
            StoreRegister(Core::CPUState::PF_AS_GREG, false, Src1);
            StoreRegister(Core::CPUState::AF_AS_GREG, false, Src2);
          }

          Ref TailCounter = LoadGPRRegister(X86State::REG_RCX, AddrSize);

          // Decrement counter
          TailCounter = SubWithFlags(OpSize::i64Bit, TailCounter, 1);

          // Store the counter since we don't have phis
          StoreStringCounter(TailCounter, AddrSize);

          Dest_RDI = Add(std::max(AddrSize, OpSize::i32Bit), Src_RDI, PtrDir * static_cast<int32_t>(IR::OpSizeToSize(Size)));
          if (Is64BitMode && AddrSize == OpSize::i32Bit) {
            Dest_RDI = _Bfe(OpSize::i64Bit, 32, 0, Dest_RDI);
            StoreGPRRegister(X86State::REG_RDI, Dest_RDI);
          } else {
            StoreGPRRegister(X86State::REG_RDI, Dest_RDI, AddrSize);
          }

          Dest_RSI = Add(std::max(AddrSize, OpSize::i32Bit), Src_RSI, PtrDir * static_cast<int32_t>(IR::OpSizeToSize(Size)));
          if (Is64BitMode && AddrSize == OpSize::i32Bit) {
            Dest_RSI = _Bfe(OpSize::i64Bit, 32, 0, Dest_RSI);
            StoreGPRRegister(X86State::REG_RSI, Dest_RSI);
          } else {
            StoreGPRRegister(X86State::REG_RSI, Dest_RSI, AddrSize);
          }

          // If TailCounter != 0, compare sources.
          // If TailCounter == 0, set ZF iff that would break.
          _CondSubNZCV(OpSize::i64Bit, Src2, Src1, CondClass::NEQ, REPE ? 0 : (1 << 2) /* Z */);
          CachedNZCV = nullptr;
          NZCVDirty = false;
          InnerJump = CondJumpNZCV(REPE ? CondClass::EQ : CondClass::NEQ);

          // Jump back to the start if we have more work to do
          SetTrueJumpTarget(InnerJump, LoopHeader);
        }

        // Make sure to start a new block after ending this one
        auto LoopEnd = CreateNewCodeBlockAfter(GetCurrentBlock());
        SetFalseJumpTarget(InnerJump, LoopEnd);
        SetCurrentCodeBlock(LoopEnd);
        StartNewBlock();
      };

      if (KnownConstDF != 0) {
        EmitCmpsLoop(KnownConstDF);
      } else {
        ForeachDirection(EmitCmpsLoop);
      }

      // Make sure to start a new block after ending this one
      {
        // Grab the sources from the last iteration so we can set flags.
        Ref Src1, Src2;
        if (APFLG()) {
          Src1 = _LoadContextGPR(Size, offsetof(Core::CPUState, CmpsLoopOperands[0]));
          Src2 = _LoadContextGPR(Size, offsetof(Core::CPUState, CmpsLoopOperands[1]));
        } else {
          Src1 = LoadGPR(Core::CPUState::PF_AS_GREG);
          Src2 = LoadGPR(Core::CPUState::AF_AS_GREG);
        }
        CalculateFlags_SUB(Size, Src2, Src1);
      }
    }
    if (!KnownNonZeroCount) {
      auto Jump_ = Jump();

      auto Exit = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetJumpTarget(Jump_, Exit);
      SetTrueJumpTarget(OuterJump, Exit);
      SetCurrentCodeBlock(Exit);
      StartNewBlock();
    }
  }
}

void OpDispatchBuilder::LODSOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  OpSize AddrSize = GetAddressSize(Op->Flags);

  const bool Repeat = (Op->Flags & (FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX | FEXCore::X86Tables::DecodeFlags::FLAG_REPNE_PREFIX)) != 0;

  if (!Repeat) {
    Ref Src_RSI = LoadGPRRegister(X86State::REG_RSI, AddrSize);
    Ref Dest_RSI = AppendSegmentOffset(Src_RSI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);

    auto Src = _LoadMemGPRAutoTSO(Size, Dest_RSI, Size);

    StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Src, Size);

    // Offset the pointer
    Ref TailDest_RSI = OffsetByDir(Src_RSI, IR::OpSizeToSize(Size));
    if (Is64BitMode && AddrSize == OpSize::i32Bit) {
      TailDest_RSI = _Bfe(OpSize::i64Bit, 32, 0, TailDest_RSI);
      StoreGPRRegister(X86State::REG_RSI, TailDest_RSI);
    } else {
      StoreGPRRegister(X86State::REG_RSI, TailDest_RSI, AddrSize);
    }
  } else {
    // Peek known-constant DF and RCX before CondJump flushes the register cache.
    int32_t KnownConstDF = 0;
    if (RegCache.Cached & (1ull << DFIndex)) {
      uint64_t ConstDF {};
      if (IsValueConstant(WrapNode(RegCache.Value[DFIndex]), &ConstDF)) {
        KnownConstDF = static_cast<int64_t>(ConstDF) < 0 ? -1 : 1;
      }
    }
    bool KnownNonZeroCount = false;
    if (const Ref RCXDef = RegCache.LastDef[GPR0Index + X86State::REG_RCX]) {
      uint64_t ConstRCX {};
      if (IsValueConstant(WrapNode(RCXDef), &ConstRCX)) {
        const uint64_t CountMask = AddrSize == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(AddrSize)) - 1);
        if ((ConstRCX & CountMask) == 0) {
          return;
        }
        KnownNonZeroCount = true;
      }
    }

    // Calculate flags early. because end of block
    CalculateDeferredFlags();

    IRPair<IROp_CondJump> OuterJump {};
    if (!KnownNonZeroCount) {
      // The counter is ECX with the address size prefix. Skip the whole loop if 0.
      Ref Counter = LoadGPRRegister(X86State::REG_RCX, AddrSize);
      OuterJump = CondJump(Counter, CondClass::EQ);

      auto BeforeLoop = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetFalseJumpTarget(OuterJump, BeforeLoop);
      SetCurrentCodeBlock(BeforeLoop);
      StartNewBlock();
    }

    const auto EmitLodsLoop = [this, Op, Size, AddrSize](int32_t PtrDir) {
      // XXX: Theoretically LODS could be optimized to
      // RSI += {-}(RCX * Size)
      // RAX = [RSI - Size]
      // But this might violate the case of an application scanning pages for read permission and catching the fault
      // May or may not matter

      auto JumpStart = Jump();
      // Make sure to start a new block after ending this one
      auto LoopStart = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetJumpTarget(JumpStart, LoopStart);
      SetCurrentCodeBlock(LoopStart);
      StartNewBlock();

      // Working do-while loop (Counter != 0 guaranteed by OuterJump above).
      IRPair<IROp_CondJump> InnerJump;
      {
        Ref Src_RSI = LoadGPRRegister(X86State::REG_RSI, AddrSize);
        Ref Dest_RSI = AppendSegmentOffset(Src_RSI, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX);

        auto Src = _LoadMemGPRAutoTSO(Size, Dest_RSI, Size);

        StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Src, Size);

        Ref TailCounter = LoadGPRRegister(X86State::REG_RCX, AddrSize);

        // Decrement counter
        TailCounter = Sub(OpSize::i64Bit, TailCounter, 1);

        // Store the counter since we don't have phis
        StoreStringCounter(TailCounter, AddrSize);

        // Offset the pointer
        Ref TailDest_RSI = Add(std::max(AddrSize, OpSize::i32Bit), Src_RSI, PtrDir * static_cast<int32_t>(IR::OpSizeToSize(Size)));
        if (Is64BitMode && AddrSize == OpSize::i32Bit) {
          TailDest_RSI = _Bfe(OpSize::i64Bit, 32, 0, TailDest_RSI);
          StoreGPRRegister(X86State::REG_RSI, TailDest_RSI);
        } else {
          StoreGPRRegister(X86State::REG_RSI, TailDest_RSI, AddrSize);
        }

        // Single branch per iteration: continue while TailCounter != 0.
        InnerJump = CondJump(TailCounter, CondClass::NEQ);
        SetTrueJumpTarget(InnerJump, LoopStart);
      }

      // Make sure to start a new block after ending this one
      auto LoopEnd = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetFalseJumpTarget(InnerJump, LoopEnd);
      SetCurrentCodeBlock(LoopEnd);
      StartNewBlock();
    };

    if (KnownConstDF != 0) {
      EmitLodsLoop(KnownConstDF);
    } else {
      ForeachDirection(EmitLodsLoop);
    }

    if (!KnownNonZeroCount) {
      auto Jump_ = Jump();
      auto Exit = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetJumpTarget(Jump_, Exit);
      SetTrueJumpTarget(OuterJump, Exit);
      SetCurrentCodeBlock(Exit);
      StartNewBlock();
    }
  }
}

void OpDispatchBuilder::SCASOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  OpSize AddrSize = GetAddressSize(Op->Flags);
  const bool Repeat = (Op->Flags & (FEXCore::X86Tables::DecodeFlags::FLAG_REPNE_PREFIX | FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX)) != 0;

  if (!Repeat) {
    Ref Src_RDI = LoadGPRRegister(X86State::REG_RDI, AddrSize);
    Ref Dest_RDI = AppendSegmentOffset(Src_RDI, 0, X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

    auto Src1 = LoadGPRRegister(X86State::REG_RAX, Size, 0, true);
    auto Src2 = _LoadMemGPRAutoTSO(Size, Dest_RDI, Size);

    CalculateFlags_SUB(OpSizeFromSrc(Op), Src1, Src2);

    Ref TailDest_RDI = OffsetByDir(Src_RDI, IR::OpSizeToSize(Size));
    if (Is64BitMode && AddrSize == OpSize::i32Bit) {
      TailDest_RDI = _Bfe(OpSize::i64Bit, 32, 0, TailDest_RDI);
      StoreGPRRegister(X86State::REG_RDI, TailDest_RDI);
    } else {
      StoreGPRRegister(X86State::REG_RDI, TailDest_RDI, AddrSize);
    }
  } else {
    // Peek known-constant DF, RCX, and zero RAX before CondJump flushes the register cache.
    int32_t KnownConstDF = 0;
    if (RegCache.Cached & (1ull << DFIndex)) {
      uint64_t ConstDF {};
      if (IsValueConstant(WrapNode(RegCache.Value[DFIndex]), &ConstDF)) {
        KnownConstDF = static_cast<int64_t>(ConstDF) < 0 ? -1 : 1;
      }
    }
    bool KnownNonZeroCount = false;
    if (const Ref RCXDef = RegCache.LastDef[GPR0Index + X86State::REG_RCX]) {
      uint64_t ConstRCX {};
      if (IsValueConstant(WrapNode(RCXDef), &ConstRCX)) {
        const uint64_t CountMask = AddrSize == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(AddrSize)) - 1);
        if ((ConstRCX & CountMask) == 0) {
          return;
        }
        KnownNonZeroCount = true;
      }
    }
    bool KnownZeroVal = false;
    if (const Ref RAXDef = RegCache.LastDef[GPR0Index + X86State::REG_RAX]) {
      uint64_t ConstRAX {};
      if (IsValueConstant(WrapNode(RAXDef), &ConstRAX)) {
        const uint64_t ValMask = Size == OpSize::i64Bit ? ~0ULL : ((1ULL << IR::OpSizeAsBits(Size)) - 1);
        KnownZeroVal = (ConstRAX & ValMask) == 0;
      }
    }

    // Calculate flags early.
    CalculateDeferredFlags();

    const bool REPE = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REP_PREFIX) != 0;

    // If rcx = 0, skip the whole loop without modifying registers or flags.
    // The counter is ECX with the address size prefix.
    IRPair<IROp_CondJump> OuterJump {};
    if (!KnownNonZeroCount) {
      Ref Counter = LoadGPRRegister(X86State::REG_RCX, AddrSize);
      OuterJump = CondJump(Counter, CondClass::EQ);

      auto BeforeLoop = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetFalseJumpTarget(OuterJump, BeforeLoop);
      SetCurrentCodeBlock(BeforeLoop);
      StartNewBlock();
    }

    if (Is64BitMode && AddrSize == OpSize::i64Bit && !CTX->IsAtomicTSOEnabled()) {
      Ref Val = KnownZeroVal ? Ref(_InlineConstant(0)) : LoadGPRRegister(X86State::REG_RAX, Size, 0, true);
      Ref Addr = _RMWHandle(LoadGPRRegister(X86State::REG_RDI));
      Ref Len = _RMWHandle(LoadGPRRegister(X86State::REG_RCX));
      Ref Dir = KnownConstDF != 0 ? Ref(_InlineConstant(KnownConstDF)) : LoadDF();
      Ref LastMem = _AllocateGPR(false);

      _RepScas(Size, REPE, Val, Addr, Len, Dir, LastMem);

      StoreGPRRegister(X86State::REG_RDI, Addr);
      StoreGPRRegister(X86State::REG_RCX, Len);

      CalculateFlags_SUB(Size, KnownZeroVal ? Constant(0) : Val, LastMem);
    } else {
      const auto EmitScasLoop = [this, Size, AddrSize, REPE](int32_t Dir) {
        IRPair<IROp_CondJump> InnerJump;
        auto JumpIntoLoop = Jump();

        // Setup for the loop
        auto LoopHeader = CreateNewCodeBlockAfter(GetCurrentBlock());
        SetCurrentCodeBlock(LoopHeader);
        StartNewBlock();
        SetJumpTarget(JumpIntoLoop, LoopHeader);

        // Working loop
        {
          Ref Src_RDI = LoadGPRRegister(X86State::REG_RDI, AddrSize);
          Ref Dest_RDI = AppendSegmentOffset(Src_RDI, 0, X86Tables::DecodeFlags::FLAG_ES_PREFIX, true);

          Ref Src1 = LoadGPRRegister(X86State::REG_RAX, Size);
          Ref Src2 = _LoadMemGPRAutoTSO(Size, Dest_RDI, Size);

          if (APFLG()) {
            _StoreContextGPR(Size, Src2, offsetof(Core::CPUState, CmpsLoopOperands[0]));
          } else {
            StoreRegister(Core::CPUState::PF_AS_GREG, false, Src2);
          }

          Ref TailCounter = LoadGPRRegister(X86State::REG_RCX, AddrSize);

          // Decrement counter
          TailCounter = SubWithFlags(OpSize::i64Bit, TailCounter, 1);

          // Store the counter since we don't have phis
          StoreStringCounter(TailCounter, AddrSize);

          Ref TailDest_RDI = Add(std::max(AddrSize, OpSize::i32Bit), Src_RDI, Dir * static_cast<int32_t>(IR::OpSizeToSize(Size)));
          if (Is64BitMode && AddrSize == OpSize::i32Bit) {
            TailDest_RDI = _Bfe(OpSize::i64Bit, 32, 0, TailDest_RDI);
            StoreGPRRegister(X86State::REG_RDI, TailDest_RDI);
          } else {
            StoreGPRRegister(X86State::REG_RDI, TailDest_RDI, AddrSize);
          }

          // If TailCounter != 0, compare sources.
          // If TailCounter == 0, set ZF iff that would break.
          _CondSubNZCV(OpSize::i64Bit, Src1, Src2, CondClass::NEQ, REPE ? 0 : (1 << 2) /* Z */);
          CachedNZCV = nullptr;
          NZCVDirty = false;
          InnerJump = CondJumpNZCV(REPE ? CondClass::EQ : CondClass::NEQ);

          // Jump back to the start if we have more work to do
          SetTrueJumpTarget(InnerJump, LoopHeader);
        }

        // Make sure to start a new block after ending this one
        auto LoopEnd = CreateNewCodeBlockAfter(GetCurrentBlock());
        SetFalseJumpTarget(InnerJump, LoopEnd);
        SetCurrentCodeBlock(LoopEnd);
        StartNewBlock();
      };

      if (KnownConstDF != 0) {
        EmitScasLoop(KnownConstDF);
      } else {
        ForeachDirection(EmitScasLoop);
      }

      // Set flags once from the last compared element.
      {
        Ref Src1 = KnownZeroVal ? Constant(0) : LoadGPRRegister(X86State::REG_RAX, Size, 0, true);
        Ref Src2 = APFLG() ? _LoadContextGPR(Size, offsetof(Core::CPUState, CmpsLoopOperands[0])) : LoadGPR(Core::CPUState::PF_AS_GREG);
        CalculateFlags_SUB(Size, Src1, Src2);
      }
    }

    if (!KnownNonZeroCount) {
      auto Jump_ = Jump();

      auto Exit = CreateNewCodeBlockAfter(GetCurrentBlock());
      SetJumpTarget(Jump_, Exit);
      SetTrueJumpTarget(OuterJump, Exit);
      SetCurrentCodeBlock(Exit);
      StartNewBlock();
    }
  }
}

void OpDispatchBuilder::BSWAPOp(OpcodeArgs) {
  Ref Dest;
  const auto Size = OpSizeFromSrc(Op);
  if (Size == OpSize::i16Bit) {
    // BSWAP of 16bit is undef. ZEN+ causes the lower 16bits to get zero'd
    Dest = Constant(0);
  } else {
    Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GetGPROpSize(), Op->Flags);
    Dest = _Rev(Size, Dest);
  }
  StoreResultGPR(Op, Dest);
}

void OpDispatchBuilder::PUSHFOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);

  Push(Size, GetPackedRFLAG());
}

void OpDispatchBuilder::POPFOp(OpcodeArgs) {
  const auto Size = OpSizeFromSrc(Op);
  Ref Src = Pop(Size);

  // Bit 1 is synthesized as 1 on read; bit 9 (IF) is forced to 1 because CPL-3 usermode always has interrupts enabled.
  // 16-bit POPF preserves upper bits 16..21 (RF, VM, AC, VIF, VIP, ID).
  SetPackedRFLAG(false, Src, Size == OpSize::i16Bit, /*ForceIF=*/true);

  ExitRelocatedPC(Op, 0, BranchHint::CheckTF, InvalidNode, InvalidNode);
  BlockSetRIP = true;
}

void OpDispatchBuilder::NEGOp(OpcodeArgs) {
  HandledLock = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK) != 0;

  const auto Size = OpSizeFromSrc(Op);
  auto ZeroConst = Constant(0);

  if (DestIsLockedMem(Op)) {
    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    Ref Dest = _AtomicFetchNeg(Size, DestMem);
    CalculateFlags_SUB(Size, ZeroConst, Dest);
  } else {
    Ref Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
    Ref Result = CalculateFlags_SUB(Size, ZeroConst, Dest);

    StoreResultGPR(Op, Result);
  }
}

void OpDispatchBuilder::Divide(OpcodeArgs, Ref Dividend, Ref Divisor, bool NarrowUpper, bool Signed) {
  const auto Size = OpSizeFromSrc(Op);
  uint64_t Value {};
  // Only a proven zero/sign extension makes this a single-width division.
  // Keep the checked divide for zero and for INT_MIN / -1, which can raise #DE.
  if (NarrowUpper && GetConstantGPR(Op->Dest, Value)) {
    const auto Bits = IR::OpSizeAsBits(Size);
    const uint64_t Mask = Size == OpSize::i64Bit ? ~0ULL : ~0U;
    Value &= Mask;
    const bool Negative = Signed && (Value >> (Bits - 1));
    const uint64_t Magnitude = Negative ? (-Value & Mask) : Value;
    if (std::has_single_bit(Magnitude) && !(Negative && Magnitude == 1)) {
      const auto Shift = std::countr_zero(Magnitude);
      Ref Quotient;
      Ref Remainder;
      if (Shift == 0) {
        Quotient = Dividend;
        Remainder = Constant(0);
      } else if (Signed) {
        // Bias negative dividends by |divisor|-1 for truncation toward zero.
        // RDX already contains the sign mask. Compute the remainder before
        // negating the quotient so its sign always follows the dividend.
        auto Sign = LoadGPRRegister(X86State::REG_RDX);
        auto Biased = _AddShift(Size, Dividend, Sign, ShiftType::LSR, Bits - Shift);
        Quotient = _Ashr(Size, Biased, _InlineConstant(Shift));
        Remainder = _SubShift(Size, Dividend, Quotient, ShiftType::LSL, Shift);
        if (Negative) {
          Quotient = _Neg(Size, Quotient);
        }
      } else {
        Remainder = _And(Size, Dividend, _InlineConstant(Magnitude - 1));
        Quotient = _Lshr(Size, Dividend, _InlineConstant(Shift));
      }
      StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Quotient, Size);
      StoreGPRResultWithZExtSemantics(X86State::REG_RDX, Remainder, Size);
      return;
    }
  }

  Ref Quotient = _AllocateGPR(true);
  Ref Remainder = _AllocateGPR(true);
  Ref Upper = NarrowUpper ? Invalid() : LoadGPRRegister(X86State::REG_RDX);
  if (Signed) {
    _Div(Size, Dividend, Upper, Divisor, Quotient, Remainder);
  } else {
    _UDiv(Size, Dividend, Upper, Divisor, Quotient, Remainder);
  }

  // The JIT zero-extends 32-bit results.
  const auto StoreSize = Size == OpSize::i32Bit ? OpSize::iInvalid : Size;
  StoreGPRRegister(X86State::REG_RAX, Quotient, StoreSize);
  StoreGPRRegister(X86State::REG_RDX, Remainder, StoreSize);
}

void OpDispatchBuilder::DIVOp(OpcodeArgs) {
  StoreStateForDivideError();

  const auto GPRSize = GetGPROpSize();
  auto Size = OpSizeFromSrc(Op);

  // This loads the divisor. The JIT extends it.
  Ref Divisor = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

  if (Size == OpSize::i64Bit && !Is64BitMode) {
    LogMan::Msg::EFmt("Doesn't exist in 32bit mode");
    DecodeFailure = true;
    return;
  }

  Ref Src1 = LoadGPRRegister(X86State::REG_RAX);

  if (Size == OpSize::i8Bit) {
    Ref Quotient = _AllocateGPR(true);
    Ref Remainder = _AllocateGPR(true);
    _UDiv(OpSize::i8Bit, Src1, Invalid(), Divisor, Quotient, Remainder);

    // AX[15:0] = concat<URem[7:0]:UDiv[7:0]>
    auto ResultAX = _Bfi(GPRSize, 8, 8, Quotient, Remainder);
    StoreGPRRegister(X86State::REG_RAX, ResultAX, OpSize::i16Bit);
  } else {
    bool NarrowUpper = false;
    if (Size >= OpSize::i32Bit) {
      uint64_t RDXConst {};
      const Ref RDXDef = RegCache.LastDef[GPR0Index + X86State::REG_RDX];
      if (RDXDef) {
        if (IsValueConstant(WrapNode(RDXDef), &RDXConst) && RDXConst == 0) {
          NarrowUpper = true;
        } else {
          const auto* Header = GetOpHeader(WrapNode(RDXDef));
          if ((Header->Op == OP_SUB || Header->Op == OP_SUBWITHFLAGS) && Header->Size >= OpSize::i32Bit &&
              Header->Args[0] == Header->Args[1]) {
            NarrowUpper = true;
          } else if ((Header->Op == OP_AND || Header->Op == OP_ANDWITHFLAGS) && Header->Size >= OpSize::i32Bit) {
            const auto IsZeroConst = [&](IR::OrderedNodeWrapper Value) {
              const auto* H = GetOpHeader(Value);
              if (H->Op == OP_CONSTANT) {
                return H->C<IR::IROp_Constant>()->Constant == 0;
              }
              if (H->Op == OP_INLINECONSTANT) {
                return H->C<IR::IROp_InlineConstant>()->Constant == 0;
              }
              return false;
            };
            if (IsZeroConst(Header->Args[0]) || IsZeroConst(Header->Args[1])) {
              NarrowUpper = true;
            }
          }
        }
      }
    }

    Divide(Op, Src1, Divisor, NarrowUpper, false);
  }

  // All flags are undefined.
  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC,
                X86State::RFLAG_PF_RAW_LOC, X86State::RFLAG_CF_RAW_LOC);
}

void OpDispatchBuilder::IDIVOp(OpcodeArgs) {
  StoreStateForDivideError();

  const auto GPRSize = GetGPROpSize();
  auto Size = OpSizeFromSrc(Op);

  // This loads the divisor. The JIT extends it.
  Ref Divisor = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});

  if (Size == OpSize::i64Bit && !Is64BitMode) {
    LogMan::Msg::EFmt("Doesn't exist in 32bit mode");
    DecodeFailure = true;
    return;
  }

  Ref Src1 = LoadGPRRegister(X86State::REG_RAX);

  if (Size == OpSize::i8Bit) {
    Ref Quotient = _AllocateGPR(true);
    Ref Remainder = _AllocateGPR(true);
    _Div(OpSize::i8Bit, Src1, Invalid(), Divisor, Quotient, Remainder);

    // AX[15:0] = concat<URem[7:0]:UDiv[7:0]>
    auto ResultAX = _Bfi(GPRSize, 8, 8, Quotient, Remainder);
    StoreGPRRegister(X86State::REG_RAX, ResultAX, OpSize::i16Bit);
  } else {
    bool NarrowUpper = false;
    if (Size >= OpSize::i32Bit) {
      constexpr uint8_t RAXIndex = GPR0Index + X86State::REG_RAX;
      constexpr uint8_t RDXIndex = GPR0Index + X86State::REG_RDX;
      const Ref RDXDef = RegCache.LastDef[RDXIndex];
      const bool RAXUnchanged = !RegCache.LastDef[RAXIndex] || RegCache.LastDefIndex[RAXIndex] < RegCache.LastDefIndex[RDXIndex];
      if (RDXDef && RAXUnchanged) {
        const auto ListBegin = DualListData.ListBegin();
        const auto DataBegin = DualListData.DataBegin();
        const auto NoGPRStoreBetween = [&](const IR::OrderedNode* Start, const IR::OrderedNode* End, uint32_t Reg) {
          if (!Start || !End || Start == InvalidNode || End == InvalidNode) {
            return false;
          }
          const uint8_t TargetReg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
          const IR::OrderedNode* Cur = Start;
          for (uint32_t Steps = 0; Steps < 64; ++Steps) {
            if (Cur->Header.Next.IsInvalid()) {
              return false;
            }
            Cur = Cur->Header.Next.GetNode(ListBegin);
            if (Cur == End) {
              return true;
            }
            const auto* CurOp = Cur->Op(DataBegin);
            if (CurOp->Op == OP_CODEBLOCK || (CurOp->Op == OP_STOREREGISTER && Cur->Reg == TargetReg)) {
              return false;
            }
          }
          return false;
        };
        const auto IsLoadOfDef = [&](Ref DefNode, const IR::OrderedNode* LoadNode, uint32_t Reg) {
          if (!DefNode || !LoadNode || DefNode == InvalidNode || LoadNode == InvalidNode) {
            return false;
          }
          const uint8_t TargetReg = PhysicalRegister(RegClass::GPRFixed, Reg).Raw;
          const auto WrappedDef = WrapNode(DefNode);
          bool SawDefStore = false;
          const IR::OrderedNode* Cur = DefNode;
          for (uint32_t Steps = 0; Steps < 64; ++Steps) {
            if (Cur->Header.Next.IsInvalid()) {
              return false;
            }
            Cur = Cur->Header.Next.GetNode(ListBegin);
            if (Cur == LoadNode) {
              return SawDefStore;
            }
            const auto* CurOp = Cur->Op(DataBegin);
            if (CurOp->Op == OP_CODEBLOCK) {
              return false;
            }
            if (CurOp->Op == OP_STOREREGISTER && Cur->Reg == TargetReg) {
              if (CurOp->C<IR::IROp_StoreRegister>()->Value == WrappedDef) {
                SawDefStore = true;
              } else {
                return false;
              }
            }
          }
          return false;
        };
        const auto MatchesRAX = [&](IR::OrderedNodeWrapper Value) {
          if (Value == WrapNode(Src1)) {
            return true;
          }
          if (!IsValueLoadRegister(Value, RegClass::GPR, X86State::REG_RAX)) {
            return false;
          }
          return !RegCache.LastDef[RAXIndex] || NoGPRStoreBetween(Value.GetNode(ListBegin), Src1, X86State::REG_RAX);
        };
        const auto* Header = GetOpHeader(WrapNode(RDXDef));
        if (Header->Op == OP_SBFE && Header->Size == Size) {
          const auto* Sbfe = Header->C<IR::IROp_Sbfe>();
          if (Sbfe->Width == 1 && Sbfe->lsb == IR::OpSizeAsBits(Size) - 1 && MatchesRAX(Sbfe->Src)) {
            NarrowUpper = true;
          }
        } else if (Header->Op == OP_ASHR && Header->Size == Size) {
          const auto* Ashr = Header->C<IR::IROp_Ashr>();
          const auto* ShiftHeader = GetOpHeader(Ashr->Src2);
          uint64_t ShiftConst {};
          bool IsShiftConst = false;
          if (ShiftHeader->Op == OP_CONSTANT) {
            ShiftConst = ShiftHeader->C<IR::IROp_Constant>()->Constant;
            IsShiftConst = true;
          } else if (ShiftHeader->Op == OP_INLINECONSTANT) {
            ShiftConst = ShiftHeader->C<IR::IROp_InlineConstant>()->Constant;
            IsShiftConst = true;
          }
          if (IsShiftConst && ShiftConst == IR::OpSizeAsBits(Size) - 1) {
            const bool AshrSrcMatchesRAX =
              MatchesRAX(Ashr->Src1) ||
              (IsValueLoadRegister(Ashr->Src1, RegClass::GPR, X86State::REG_RDX) && RegCache.PrevDef[RDXIndex] &&
               (!RegCache.LastDef[RAXIndex] || RegCache.LastDefIndex[RAXIndex] < RegCache.PrevDefIndex[RDXIndex]) &&
               IsLoadOfDef(RegCache.PrevDef[RDXIndex], Ashr->Src1.GetNode(ListBegin), X86State::REG_RDX) &&
               MatchesRAX(WrapNode(RegCache.PrevDef[RDXIndex])));
            if (AshrSrcMatchesRAX) {
              NarrowUpper = true;
            }
          }
        }
      }
    }

    Divide(Op, Src1, Divisor, NarrowUpper, true);
  }

  // All flags are undefined.
  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC,
                X86State::RFLAG_PF_RAW_LOC, X86State::RFLAG_CF_RAW_LOC);
}

void OpDispatchBuilder::BSFOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto DstSize = OpSizeFromDst(Op) == OpSize::i16Bit ? OpSize::i16Bit : GPRSize;
  Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, DstSize, Op->Flags, {.AllowUpperGarbage = true});
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  // Find the LSB of this source
  auto Result = _FindLSB(OpSizeFromSrc(Op), Src);

  // OF, SF, AF, PF, CF all undefined
  // ZF is set to 1 if the source was zero
  SetZ_InvalidateNCV(OpSizeFromSrc(Op), Src);

  // If Src was zero then the destination doesn't get modified.
  //
  // Although Intel does not guarantee that semantic, AMD does and Intel
  // hardware satisfies it. We provide the stronger AMD behaviour as
  // applications might rely on that in the wild.
  auto SelectOp = NZCVSelect(GPRSize, CondClass::EQ, Dest, Result);
  StoreResultGPR_WithOpSize(Op, Op->Dest, SelectOp, DstSize);

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC,
                X86State::RFLAG_CF_RAW_LOC);
}

void OpDispatchBuilder::BSROp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto DstSize = OpSizeFromDst(Op) == OpSize::i16Bit ? OpSize::i16Bit : GPRSize;
  Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, DstSize, Op->Flags, {.AllowUpperGarbage = true});
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  // Find the MSB of this source
  auto Result = _FindMSB(OpSizeFromSrc(Op), Src);

  // OF, SF, AF, PF, CF all undefined
  // ZF is set to 1 if the source was zero
  SetZ_InvalidateNCV(OpSizeFromSrc(Op), Src);

  // If Src was zero then the destination doesn't get modified
  auto SelectOp = NZCVSelect(GPRSize, CondClass::EQ, Dest, Result);
  StoreResultGPR_WithOpSize(Op, Op->Dest, SelectOp, DstSize);

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC,
                X86State::RFLAG_CF_RAW_LOC);
}

void OpDispatchBuilder::CMPXCHGOp(OpcodeArgs) {
  // CMPXCHG ModRM, reg, {RAX}
  // MemData = *ModRM.dest
  // if (RAX == MemData)
  //    modRM.dest = reg;
  //    ZF = 1
  // else
  //    ZF = 0
  // RAX = MemData
  //
  // CASL Xs, Xt, Xn
  // MemData = *Xn
  // if (MemData == Xs)
  //    *Xn = Xt
  // Xs = MemData

  const auto GPRSize = GetGPROpSize();
  auto Size = OpSizeFromSrc(Op);

  if (Op->Dest.IsGPR()) {
    // This is our source register
    Ref Src2 = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
    Ref Src3 = LoadGPRRegister(X86State::REG_RAX);

    // If the destination is also the accumulator, we get some algebraic
    // simplifications. Not sure if this is actually hit but it's in
    // InstCountCI.
    bool Trivial = Op->Dest.Data.GPR.GPR == X86State::REG_RAX && !Op->Dest.IsGPRDirect() && !Op->Dest.Data.GPR.HighBits;

    Ref Src1 {};
    Ref Src1Lower {};

    if (GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit) {
      Src1 = LoadSourceGPR_WithOpSize(Op, Op->Dest, GPRSize, Op->Flags, {.AllowUpperGarbage = true});
      Src1Lower = Trivial ? Src1 : _Bfe(GPRSize, IR::OpSizeAsBits(Size), 0, Src1);
    } else {
      Src1 = LoadSourceGPR_WithOpSize(Op, Op->Dest, Size, Op->Flags, {.AllowUpperGarbage = true});
      Src1Lower = Src1;
    }

    // Compare RAX with the destination, setting flags accordingly.
    CalculateFlags_SUB(OpSizeFromSrc(Op), Src3, Src1Lower);
    CalculateDeferredFlags();

    if (!Trivial) {
      if (GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit) {
        // This allows us to only hit the ZEXT case on failure
        Ref RAXResult = NZCVSelect(OpSize::i64Bit, CondClass::EQ, Src3, Src1Lower);

        StoreGPRRegister(X86State::REG_RAX, RAXResult);
      } else {
        StoreGPRRegister(X86State::REG_RAX, Src1Lower, Size);
      }
    }

    // Op1 = RAX == Op1 ? Op2 : Op1
    // If they match then set the rm operand to the input
    // else don't set the rm operand
    Ref Src2Lower = Src2;
    if (GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit) {
      Src2Lower = _Bfe(GPRSize, IR::OpSizeAsBits(Size), 0, Src2);
    }
    Ref DestResult = Trivial ? Src2Lower : NZCVSelect(OpSize::i64Bit, CondClass::EQ, Src2Lower, Src1);

    // Store in to GPR Dest
    if (GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit) {
      StoreResultGPR_WithOpSize(Op, Op->Dest, DestResult, GPRSize);
    } else {
      StoreResultGPR(Op, DestResult);
    }
  } else {
    Ref Src2 = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});
    HandledLock = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK;

    auto Src3 = LoadGPRRegister(X86State::REG_RAX);
    // For 32-bit CMPXCHG on 64-bit guests, Src3 stays live past _CAS for the
    // upper-32-bit-preserving NZCVSelect on RAX, and 32-bit CalculateFlags_SUB
    // ignores upper bits; omit the redundant _Bfe copy. Keep _Bfe for 64-bit
    // and 32-bit-guest 32-bit ops so Src3 dies at _CAS (allowing Dst == RAX),
    // and leave the 8/16-bit path unchanged.
    auto Src3Lower = (GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit) ? Src3 : _Bfe(OpSize::i64Bit, OpSizeAsBits(Size), 0, Src3);

    // If this is a memory location then we want the pointer to it
    Ref Src1 = MakeSegmentAddress(Op, Op->Dest);

    // DataSrc = *Src1
    // if (DataSrc == Src3) { *Src1 == Src2; } Src2 = DataSrc
    // This will write to memory! Careful!
    // Third operand must be a calculated guest memory address
    Ref CASResult = _CAS(Size, Src3, Src2, Src1);
    Ref RAXResult = CASResult;

    CalculateFlags_SUB(OpSizeFromSrc(Op), Src3Lower, CASResult);
    CalculateDeferredFlags();

    if (GPRSize == OpSize::i64Bit && Size == OpSize::i32Bit) {
      // This allows us to only hit the ZEXT case on failure
      RAXResult = _NZCVSelect(OpSize::i64Bit, CondClass::EQ, Src3, CASResult);
      Size = OpSize::i64Bit;
    }

    // RAX gets the result of the CAS op
    StoreGPRRegister(X86State::REG_RAX, RAXResult, Size);
  }
}

void OpDispatchBuilder::CMPXCHGPairOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  // REX.W used to determine if it is 16byte or 8byte
  // Unlike CMPXCHG, the destination can only be a memory location
  const auto Size = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REX_WIDENING ? OpSize::i64Bit : OpSize::i32Bit;

  HandledLock = (Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK) != 0;

  // If this is a memory location then we want the pointer to it
  Ref Src1 = MakeSegmentAddress(Op, Op->Dest);

  // Load the full 64-bit registers, all the users ignore the upper 32-bits for
  // 32-bit only cmpxchg. This saves some zero extension.
  Ref Expected_Lower = LoadGPRRegister(X86State::REG_RAX);
  Ref Expected_Upper = LoadGPRRegister(X86State::REG_RDX);
  Ref Desired_Lower = LoadGPRRegister(X86State::REG_RBX);
  Ref Desired_Upper = LoadGPRRegister(X86State::REG_RCX);

  // ssa0 = Expected
  // ssa1 = Desired
  // ssa2 = MemoryLocation

  // DataSrc = *MemSrc
  // if (DataSrc == Expected) { *MemSrc == Desired; } Expected = DataSrc
  // This will write to memory! Careful!
  // Third operand must be a calculated guest memory address

  Ref Result_Lower = _AllocateGPR(true);
  Ref Result_Upper = _AllocateGPRAfter(Result_Lower);
  _CASPair(Size, Expected_Lower, Expected_Upper, Desired_Lower, Desired_Upper, Src1, Result_Lower, Result_Upper);

  HandleNZCV_RMW();
  _CmpPairZ(Size, Result_Lower, Result_Upper, Expected_Lower, Expected_Upper, 0x3);
  CalculateDeferredFlags();

  if (GetGPROpSize() == OpSize::i64Bit && Size == OpSize::i32Bit) {
    // 64-bit guest executing 32-bit CMPXCHG8B: match must preserve RAX/RDX[63:32],
    // while mismatch zero-extends the loaded 32-bit values into RAX/RDX.
    auto UpdateIfNotZF = [this](auto Reg, auto Value, auto Expected) {
      StoreGPRRegister(Reg, NZCVSelect(OpSize::i64Bit, CondClass::NEQ, Value, Expected));
    };

    UpdateIfNotZF(X86State::REG_RAX, Result_Lower, Expected_Lower);
    UpdateIfNotZF(X86State::REG_RDX, Result_Upper, Expected_Upper);
  } else {
    // 64-bit CMPXCHG16B compares all 64 bits and 32-bit guest CMPXCHG8B uses 32-bit GPRs
    // (already zero-extended by CASPair), so Result_Lower/Result_Upper match the exact
    // post-instruction RAX/RDX on both match and mismatch without reading ZF.
    StoreGPRRegister(X86State::REG_RAX, Result_Lower);
    StoreGPRRegister(X86State::REG_RDX, Result_Upper);
  }
}

void OpDispatchBuilder::CreateJumpBlocks(const fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks>* Blocks) {
  JumpTargets.clear();
  JumpTargets.reserve(Blocks->size());

  Ref PrevCodeBlock {};
  bool StrictlySorted = true;
  uint64_t PrevEntry = 0;

  for (auto& Target : *Blocks) {
    auto CodeNode = CreateCodeNode(Target.IsEntryPoint, Target.Entry - Entry);

    if (!JumpTargets.empty() && Target.Entry <= PrevEntry) {
      StrictlySorted = false;
    }
    PrevEntry = Target.Entry;
    JumpTargets.emplace_back(Target.Entry, JumpTargetInfo {CodeNode, false, Target.IsEntryPoint});

    if (PrevCodeBlock) {
      LinkCodeBlocks(PrevCodeBlock, CodeNode);
    }

    PrevCodeBlock = CodeNode;
  }

  if (!StrictlySorted) [[unlikely]] {
    JumpTargets.SortAndDeduplicate();
  }
}

void OpDispatchBuilder::BeginFunction(uint64_t RIP, const fextl::vector<FEXCore::Frontend::Decoder::DecodedBlocks>* Blocks,
                                      uint32_t NumInstructions, bool _Is64BitMode, bool MonoBackpatcherBlock, bool AlwaysLeave) {
  Entry = RIP;
  Is64BitMode = _Is64BitMode;
  LOGMAN_THROW_A_FMT(Is64BitMode == CTX->Config.Is64BitMode, "Expected operating mode to not change at runtime!");
  IsMonoBackpatcherBlock = MonoBackpatcherBlock;
  auto IRHeader = _IRHeader(InvalidNode, RIP, 0, NumInstructions, 0, 0);
  CreateJumpBlocks(Blocks);

  auto Block = GetNewJumpBlock(RIP);
  SetCurrentCodeBlock(Block);
  IRHeader.first->Blocks = Block->Wrapped(DualListData.ListBegin());
  CurrentHeader = IRHeader.first;
  this->AlwaysLeave = AlwaysLeave;
  if (AlwaysLeave) {
    // A branch to the start is an exit as well.
    LOGMAN_THROW_A_FMT(Blocks->size() == 1, "Only for a single block");
    JumpTargets.clear();
  }
}

void OpDispatchBuilder::Finalize() {
  GuestInstruction.Mark = InstructionMark::NoInstruction;

  // This usually doesn't emit any IR but in the case of hitting the block instruction limit it will
  FlushRegisterCache();
  const auto GPRSize = GetGPROpSize();

  // Node 0 is invalid node
  Ref RealNode = reinterpret_cast<Ref>(GetNode(1));

  const FEXCore::IR::IROp_Header* IROp = RealNode->Op(DualListData.DataBegin());
  LOGMAN_THROW_A_FMT(IROp->Op == OP_IRHEADER, "First op in function must be our header");

  // Let's walk the jump blocks and see if we have handled every block target
  for (auto& Handler : JumpTargets) {
    if (Handler.second.HaveEmitted) {
      continue;
    }

    // We haven't emitted. Dump out to the dispatcher
    SetCurrentCodeBlock(Handler.second.BlockEntry);
    ExitFunction(_InlineEntrypointOffset(GPRSize, Handler.first - Entry));
  }
}

Ref OpDispatchBuilder::GetSegment(uint32_t Flags, uint32_t DefaultPrefix, bool Override) {
  const auto GPRSize = GetGPROpSize();
  uint32_t Prefix = Flags & FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS;

  if (Is64BitMode) {
    if (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX) {
      return LoadContext(GPRSize, FSBaseIndex);
    } else if (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX) {
      return LoadContext(GPRSize, GSBaseIndex);
    }
    // If there was any other segment in 64bit then it is ignored
  } else {
    if (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_NO_PREFIX || Override) {
      // If there was no prefix then use the default one if available
      // Or the argument only uses a specific prefix (with override set)
      Prefix = DefaultPrefix;
    }
    // With the segment register optimization we store the GDT bases directly in the segment register to remove indexed loads
    Ref SegmentResult {};
    switch (Prefix) {
    [[likely]] case FEXCore::X86Tables::DecodeFlags::FLAG_NO_PREFIX:
      return nullptr;
    case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX:
      SegmentResult = _LoadContextGPR(GPRSize, offsetof(FEXCore::Core::CPUState, es_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX:
      SegmentResult = _LoadContextGPR(GPRSize, offsetof(FEXCore::Core::CPUState, cs_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX:
      SegmentResult = _LoadContextGPR(GPRSize, offsetof(FEXCore::Core::CPUState, ss_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX:
      SegmentResult = _LoadContextGPR(GPRSize, offsetof(FEXCore::Core::CPUState, ds_cached));
      break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX: SegmentResult = LoadContext(GPRSize, FSBaseIndex); break;
    case FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX: SegmentResult = LoadContext(GPRSize, GSBaseIndex); break;
    default: FEX_UNREACHABLE;
    }

    CheckLegacySegmentRead(SegmentResult, Prefix);
    return SegmentResult;
  }
  return nullptr;
}

Ref OpDispatchBuilder::AppendSegmentOffset(Ref Value, uint32_t Flags, uint32_t DefaultPrefix, bool Override) {
  auto Segment = GetSegment(Flags, DefaultPrefix, Override);
  if (Segment) {
    Value = Add(std::max(OpSize::i32Bit, std::max(GetOpSize(Value), GetOpSize(Segment))), Value, Segment);
  }

  return Value;
}


void OpDispatchBuilder::CheckLegacySegmentRead(Ref NewNode, uint32_t SegmentReg) {
#ifndef FEX_DISABLE_TELEMETRY
  if (SegmentReg == FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX || SegmentReg == FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX) {
    // FS and GS segments aren't considered legacy.
    return;
  }

  if (!(SegmentsNeedReadCheck & SegmentReg)) {
    // If the block has done multiple reads of a segment register then skip redundant read checks.
    // Segment write will cause another read check.
    return;
  }

  if (CTX->Config.DisableTelemetry()) {
    // Telemetry disabled at runtime.
    return;
  }

  FEXCore::Telemetry::TelemetryType TelemIndex {};
  switch (SegmentReg) {
  case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_USES_32BIT_SEGMENT_ES;
    SegmentsNeedReadCheck &= ~FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX;
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_USES_32BIT_SEGMENT_CS;
    SegmentsNeedReadCheck &= ~FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX;
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_USES_32BIT_SEGMENT_SS;
    SegmentsNeedReadCheck &= ~FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX;
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_USES_32BIT_SEGMENT_DS;
    SegmentsNeedReadCheck &= ~FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX;
    break;
  default: FEX_UNREACHABLE;
  }

  // Will set the telemetry value if NewNode is != 0
  _TelemetrySetValue(NewNode, TelemIndex);
  // Telemetry will dirty flags, and user code does not expect LoadSource to clobber flags, fix that up here as this is an edge case.
  CalculateDeferredFlags();
#endif
}

void OpDispatchBuilder::CheckLegacySegmentWrite(Ref NewNode, uint32_t SegmentReg) {
#ifndef FEX_DISABLE_TELEMETRY
  if (SegmentReg == FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX || SegmentReg == FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX) {
    // FS and GS segments aren't considered legacy.
    return;
  }

  if (CTX->Config.DisableTelemetry()) {
    // Telemetry disabled at runtime.
    return;
  }

  FEXCore::Telemetry::TelemetryType TelemIndex {};
  switch (SegmentReg) {
  case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_WRITES_32BIT_SEGMENT_ES;
    SegmentsNeedReadCheck |= FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX;
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_WRITES_32BIT_SEGMENT_CS;
    SegmentsNeedReadCheck |= FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX;
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_WRITES_32BIT_SEGMENT_SS;
    SegmentsNeedReadCheck |= FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX;
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX:
    TelemIndex = FEXCore::Telemetry::TelemetryType::TYPE_WRITES_32BIT_SEGMENT_DS;
    SegmentsNeedReadCheck |= FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX;
    break;
  default: FEX_UNREACHABLE;
  }

  // Will set the telemetry value if NewNode is != 0
  _TelemetrySetValue(NewNode, TelemIndex);
  // Telemetry will dirty flags, and user code does not expect LoadSource to clobber flags, fix that up here as this is an edge case.
  CalculateDeferredFlags();
#endif
}

void OpDispatchBuilder::UpdatePrefixFromSegment(Ref Segment, uint32_t SegmentReg) {
  // Use BFE to extract the selector index in bits [15,3] of the segment register.
  // In some cases the upper 16-bits of the 32-bit GPR contain garbage to ignore.
  auto GDT = _Bfe(OpSize::i32Bit, 1, 2, Segment);
  // Fun quirk, if we mask the selector then it is premultiplied by 8 which we need to do for accessing anyway.
  auto SegmentOffset = _And(OpSize::i32Bit, Segment, _Constant(0xfff8));
  Ref SegmentBase = _LoadContextGPRIndexed(GDT, OpSize::i64Bit, offsetof(FEXCore::Core::CPUState, segment_arrays[0]), 8);
  Ref NewSegment = _LoadMemGPR(OpSize::i64Bit, SegmentBase, SegmentOffset, OpSize::i8Bit, MemOffsetType::UXTW, 1);
  CheckLegacySegmentWrite(NewSegment, SegmentReg);

  // Extract the 32-bit base from the GDT segment.
  auto Upper32 = _Lshr(OpSize::i64Bit, NewSegment, _Constant(32));
  auto Masked = _And(OpSize::i32Bit, Upper32, _Constant(0xFF00'0000));
  Ref Merged = _Orlshr(OpSize::i32Bit, Masked, NewSegment, 16);
  NewSegment = _Bfi(OpSize::i32Bit, 8, 16, Merged, Upper32);

  switch (SegmentReg) {
  case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX:
    _StoreContextGPR(OpSize::i32Bit, NewSegment, offsetof(FEXCore::Core::CPUState, es_cached));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX:
    _StoreContextGPR(OpSize::i32Bit, NewSegment, offsetof(FEXCore::Core::CPUState, cs_cached));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX:
    _StoreContextGPR(OpSize::i32Bit, NewSegment, offsetof(FEXCore::Core::CPUState, ss_cached));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX:
    _StoreContextGPR(OpSize::i32Bit, NewSegment, offsetof(FEXCore::Core::CPUState, ds_cached));
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX:
    // Only FS and GS can have a base of 64 bits, from arch_prctl or WRFSBASE. So clear its upper half as well.
    _StoreContextGPR(GetGPROpSize(), NewSegment, offsetof(FEXCore::Core::CPUState, fs_cached));
    InvalidateReg(FSBaseIndex);
    break;
  case FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX:
    _StoreContextGPR(GetGPROpSize(), NewSegment, offsetof(FEXCore::Core::CPUState, gs_cached));
    InvalidateReg(GSBaseIndex);
    break;
  default: break; // Do nothing
  }
  AddrCache.InvalidateSegments();
}

uint64_t OpDispatchBuilder::CalcAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand, bool IsLoad) {
  if constexpr (!Context::BLOCK_DEBUGGING) {
    LOGMAN_MSG_A_FMT("Tried to calculate address without block debugging enabled!");
    FEX_UNREACHABLE;
  }

  const auto GPRSize = GetGPROpSize();
  const auto GPRMask = GPRSize == OpSize::i64Bit ? ~0ULL : ~0U;

  // This makes the assumption that InternalThreadState is synchronized at the point of call!
  uint64_t Ptr {};
  if (Operand.IsLiteral()) {
    Ptr = Operand.Literal();

    if (Operand.Data.Literal.Size != 8 && IsLoad) {
      // zero extend
      uint64_t width = Operand.Data.Literal.Size * 8;
      Ptr &= ((1ULL << width) - 1);
    }
  } else if (Operand.IsGPR()) {
    // Not a memory source.
    return ~0ULL;
  } else if (Operand.IsGPRDirect()) {
    Ptr = Thread->CurrentFrame->State.gregs[Operand.Data.GPR.GPR] & GPRMask;
  } else if (Operand.IsGPRIndirect() || Operand.IsGPRIndirectRelocation()) {
    Ptr = Thread->CurrentFrame->State.gregs[Operand.Data.GPR.GPR] & GPRMask;
    Ptr += static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement);
  } else if (Operand.IsRIPRelative() || Operand.IsRIPRelativeRelocation()) {
    // 64-bit is RIP relative, while 32-bit is absolute.
    if (Is64BitMode) {
      Ptr = Op->PC + Op->InstSize + static_cast<int32_t>(Operand.Data.RIPLiteral.Value) - Entry;
    } else {
      Ptr = Operand.Data.RIPLiteral.Value;
    }
  } else if (Operand.IsSIB() || Operand.IsSIBRelocation()) {
    const bool IsVSIB = IsLoad && ((Op->Flags & X86Tables::DecodeFlags::FLAG_VSIB_BYTE) != 0);
    if (IsVSIB) {
      // TODO: Unhandled.
      return ~0ULL;
    }
    if (Operand.Data.SIB.Base != FEXCore::X86State::REG_INVALID) {
      Ptr = Thread->CurrentFrame->State.gregs[Operand.Data.SIB.Base] & GPRMask;
    }

    if (Operand.Data.SIB.Index != FEXCore::X86State::REG_INVALID) {
      Ptr += (Thread->CurrentFrame->State.gregs[Operand.Data.SIB.Index] * Operand.Data.SIB.Scale) & GPRMask;
    }

    Ptr += static_cast<int32_t>(Operand.Data.SIB.Offset);
  }

  auto AppendSegment = [&](uint64_t Ptr, uint32_t Flags, uint32_t DefaultPrefix = FEXCore::X86Tables::DecodeFlags::FLAG_NO_PREFIX,
                           bool Override = false) -> uint64_t {
    uint32_t Prefix = Flags & FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS;

    if (Is64BitMode) {
      if (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX) {
        return Ptr + Thread->CurrentFrame->State.fs_cached;
      } else if (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX) {
        return Ptr + Thread->CurrentFrame->State.gs_cached;
      }
      // If there was any other segment in 64bit then it is ignored
    } else {
      if (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_NO_PREFIX || Override) {
        // If there was no prefix then use the default one if available
        // Or the argument only uses a specific prefix (with override set)
        Prefix = DefaultPrefix;
      }
      // With the segment register optimization we store the GDT bases directly in the segment register to remove indexed loads
      switch (Prefix) {
      [[likely]] case FEXCore::X86Tables::DecodeFlags::FLAG_NO_PREFIX:
        return Ptr;
      case FEXCore::X86Tables::DecodeFlags::FLAG_ES_PREFIX: return Ptr + Thread->CurrentFrame->State.es_cached;
      case FEXCore::X86Tables::DecodeFlags::FLAG_CS_PREFIX: return Ptr + Thread->CurrentFrame->State.cs_cached;
      case FEXCore::X86Tables::DecodeFlags::FLAG_SS_PREFIX: return Ptr + Thread->CurrentFrame->State.ss_cached;
      case FEXCore::X86Tables::DecodeFlags::FLAG_DS_PREFIX: return Ptr + Thread->CurrentFrame->State.ds_cached;
      case FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX: return Ptr + Thread->CurrentFrame->State.fs_cached;
      case FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX: return Ptr + Thread->CurrentFrame->State.gs_cached;
      default: FEX_UNREACHABLE;
      }
    }

    return Ptr;
  };

  return AppendSegment(Ptr, Op->Flags);
};

// An aligned patch can change the opcode and operand together. Acquire the trailing
// field before ValidateCode reads the fixed bytes, regardless of the guest TSO policy.
void OpDispatchBuilder::LoadLiveSMCField(X86Tables::DecodedOp Op) {
  const uint8_t Width = Op->InstSize - Op->ValidateSize;
  const auto Size = SizeToOpSize(Width);
  const uint64_t Address = Op->PC + Op->ValidateSize;
  GuestInstruction.LiveSMCBase = nullptr;
  if (Address % Width == 0) {
    GuestInstruction.LiveSMCField = _LoadMemTSO(RegClass::GPR, Size, Constant(Address), Invalid(), Size, MemOffsetType::SXTX, 1);
  } else {
    // An unaligned acquire can fault and be backpatched to a relaxed load. Keep
    // the load barrier explicit in this case and read only the field's bytes.
    GuestInstruction.LiveSMCField = _LoadMem(RegClass::GPR, Size, Constant(Address), Invalid(), OpSize::i8Bit, MemOffsetType::SXTX, 1);
    _Fence(FenceType::Load);
  }
}

AddressMode OpDispatchBuilder::DecodeAddress(const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand,
                                             MemoryAccessType AccessType, bool IsLoad) {
  const auto GPRSize = GetGPROpSize();
  const uint32_t Prefix = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS;

  AddressMode A {};
  if (Prefix != 0) [[unlikely]] {
    A.Segment = GetSegment(Op->Flags);
    A.SegmentPrefix = A.Segment ? static_cast<uint8_t>(Prefix >> 11) : 0;
  }
  A.AddrSize = (Op->Flags & X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE) != 0 ? (GPRSize >> 1) : GPRSize;
  A.NonTSO = AccessType == MemoryAccessType::NONTSO || AccessType == MemoryAccessType::STREAM;

  const bool SegCacheable = (A.Segment == nullptr) || (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_FS_PREFIX) ||
                            (Prefix == FEXCore::X86Tables::DecodeFlags::FLAG_GS_PREFIX);

  // Live displacements only occur on instructions with one memory operand. Keep
  // its base and index identical across the read and write of an RMW instruction.
  const auto ApplyLiveDisp = [&](uint8_t Width) {
    if (!GuestInstruction.LiveSMCBase) {
      Ref Disp = LiveSMCDisplacement(Width);
      GuestInstruction.LiveSMCBase = A.Base ? Add(GPRSize, A.Base, Disp) : Disp;
      GuestInstruction.LiveSMCIndex = A.Index;
    }
    A.Base = GuestInstruction.LiveSMCBase;
    A.Index = GuestInstruction.LiveSMCIndex;
  };

  switch (Operand.Type) {
  case X86Tables::DecodedOperand::OpType::GPRIndirect:
  case X86Tables::DecodedOperand::OpType::GPRIndirectRelocation: {
    if (Operand.IsGPRIndirect() && !Operand.Data.GPRIndirect.PatchableDisp && !Operand.Data.GPRIndirect.LiveSMCDispWidth &&
        (!A.Segment || SegCacheable)) {
      A.BaseGPR = Operand.Data.GPRIndirect.GPR;
      A.Offset = static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement);
      A.Cacheable = true;
    } else {
      A.Base = LoadGPRRegister(Operand.Data.GPRIndirect.GPR, GPRSize);
      if (Operand.IsGPRIndirectRelocation()) {
        A.Base = Add(GPRSize, _EntrypointOffset(GPRSize, Operand.Data.GPRIndirect.Displacement), A.Base);
      } else if (Operand.Data.GPRIndirect.LiveSMCDispWidth) {
        ApplyLiveDisp(Operand.Data.GPRIndirect.LiveSMCDispWidth);
      } else if (Operand.Data.GPRIndirect.PatchableDisp) {
        A.Base = Add(GPRSize, A.Base,
                     _PatchableGuestData(OpSize::i64Bit, static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement),
                                         Op->PC + Operand.Data.GPRIndirect.DispOffset, 4));
      } else {
        A.Offset = static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement);
      }
    }
    A.NonTSO |= IsNonTSOReg(AccessType, Operand.Data.GPRIndirect.GPR);
    break;
  }
  case X86Tables::DecodedOperand::OpType::SIB:
  case X86Tables::DecodedOperand::OpType::SIBRelocation: {
    const bool IsVSIB = IsLoad && ((Op->Flags & X86Tables::DecodeFlags::FLAG_VSIB_BYTE) != 0);
    const bool CanCacheSIB = Operand.IsSIB() && !Operand.Data.SIB.PatchableDisp && !Operand.Data.SIB.LiveSMCDispWidth && !IsVSIB && SegCacheable;

    if (CanCacheSIB) {
      auto GetConstGPR = [&](uint8_t GPR, uint64_t& Out) -> bool {
        if (GPR >= 16) {
          return false;
        }
        Ref Def = RegCache.LastDef[GPR0Index + GPR];
        if (!Def) {
          return false;
        }
        const auto* DefHeader = GetOpHeader(WrapNode(Def));
        if (DefHeader->Op != OP_CONSTANT) {
          return false;
        }
        const auto* ConstOp = DefHeader->C<IR::IROp_Constant>();
        if (ConstOp->Pad != ConstPad::NoPad) {
          return false;
        }
        Out = ConstOp->Constant;
        return true;
      };

      uint8_t BaseGPR = Operand.Data.SIB.Base;
      uint8_t IndexGPR = Operand.Data.SIB.Index;
      const uint8_t Scale = Operand.Data.SIB.Scale;
      int64_t Offset = static_cast<int32_t>(Operand.Data.SIB.Offset);

      if (IndexGPR != FEXCore::X86State::REG_INVALID) {
        uint64_t IndexConst {};
        if (GetConstGPR(IndexGPR, IndexConst)) {
          const uint64_t MaskedConst = A.AddrSize == OpSize::i64Bit ? IndexConst : static_cast<uint32_t>(IndexConst);
          if (MaskedConst == 0) {
            IndexGPR = FEXCore::X86State::REG_INVALID;
          } else if (A.AddrSize == OpSize::i64Bit) {
            const int64_t NewOffset = static_cast<int64_t>(static_cast<uint64_t>(Offset) + MaskedConst * Scale);
            if (NewOffset >= -4095 && NewOffset <= 4095) {
              Offset = NewOffset;
              IndexGPR = FEXCore::X86State::REG_INVALID;
            }
          }
        }
      }

      if (BaseGPR != FEXCore::X86State::REG_INVALID && IndexGPR != FEXCore::X86State::REG_INVALID && Scale == 1) {
        uint64_t BaseConst {};
        if (GetConstGPR(BaseGPR, BaseConst)) {
          const uint64_t MaskedConst = A.AddrSize == OpSize::i64Bit ? BaseConst : static_cast<uint32_t>(BaseConst);
          if (MaskedConst == 0) {
            BaseGPR = IndexGPR;
            IndexGPR = FEXCore::X86State::REG_INVALID;
          }
        }
      }

      A.BaseGPR = BaseGPR;
      if (IndexGPR != FEXCore::X86State::REG_INVALID) {
        A.IndexGPR = IndexGPR;
        A.IndexScale = Scale;
      }
      A.Offset = Offset;
      A.Cacheable = true;
      A.NonTSO |= IsNonTSOReg(AccessType, BaseGPR) || IsNonTSOReg(AccessType, IndexGPR);
    } else {
      if (Operand.Data.SIB.Base != FEXCore::X86State::REG_INVALID) {
        A.Base = LoadGPRRegister(Operand.Data.SIB.Base, GPRSize);
      }

      if (!IsVSIB && Operand.Data.SIB.Index != FEXCore::X86State::REG_INVALID) {
        A.Index = LoadGPRRegister(Operand.Data.SIB.Index, GPRSize);
        A.IndexScale = Operand.Data.SIB.Scale;
      }

      if (Operand.IsSIBRelocation()) {
        auto EPOffset = _EntrypointOffset(GPRSize, Operand.Data.SIB.Offset);
        A.Base = A.Base ? Add(GPRSize, EPOffset, A.Base) : EPOffset;
      } else if (Operand.Data.SIB.LiveSMCDispWidth) {
        ApplyLiveDisp(Operand.Data.SIB.LiveSMCDispWidth);
      } else if (Operand.Data.SIB.PatchableDisp) {
        Ref PatchedDisp =
          _PatchableGuestData(OpSize::i64Bit, static_cast<int32_t>(Operand.Data.SIB.Offset), Op->PC + Operand.Data.SIB.DispOffset, 4);
        A.Base = A.Base ? Add(OpSize::i64Bit, A.Base, PatchedDisp) : PatchedDisp;
      } else {
        A.Offset = static_cast<int32_t>(Operand.Data.SIB.Offset);
      }

      A.NonTSO |= IsNonTSOReg(AccessType, Operand.Data.SIB.Base) || IsNonTSOReg(AccessType, Operand.Data.SIB.Index);
    }
    break;
  }
  case X86Tables::DecodedOperand::OpType::RIPRelative:
  case X86Tables::DecodedOperand::OpType::RIPRelativeRelocation: {
    if (Is64BitMode) {
      if (Operand.IsRIPRelative() && Operand.Data.RIPLiteral.LiveSMCDispWidth) {
        A.Base = Constant(Op->PC + Op->InstSize);
        ApplyLiveDisp(Operand.Data.RIPLiteral.LiveSMCDispWidth);
      } else if (Operand.IsRIPRelative() && Operand.Data.RIPLiteral.PatchableDisp) {
        A.Base = _PatchableGuestRIP(OpSize::i64Bit, Op->PC + Op->InstSize + static_cast<int32_t>(Operand.Data.RIPLiteral.Value),
                                    Op->PC + Operand.Data.RIPLiteral.DispOffset, 4);
      } else if (!A.Segment) {
        const int64_t TargetOffs =
          static_cast<int64_t>(Op->PC + Op->InstSize - Entry) + static_cast<int32_t>(Operand.Data.RIPLiteral.Value);
        const uint64_t TargetAddr = Entry + static_cast<uint64_t>(TargetOffs);
        const int64_t PageResidual = static_cast<int64_t>(TargetAddr & 0xFFFULL);
        A.BaseGPR = AddressMode::RIPAnchorGPR;
        A.RIPAnchorOffset = TargetOffs - PageResidual;
        A.Offset = PageResidual;
        A.Cacheable = true;
      } else {
        A.Base = GetRelocatedPC(Op, static_cast<int32_t>(Operand.Data.RIPLiteral.Value));
      }
    } else {
      // 32bit this isn't RIP relative but instead absolute
      if (Operand.IsRIPRelativeRelocation()) {
        A.Base = _EntrypointOffset(GPRSize, Operand.Data.RIPLiteral.Value);
      } else {
        A.Offset = A.Segment ? static_cast<int32_t>(Operand.Data.RIPLiteral.Value) :
                               static_cast<int64_t>(static_cast<uint32_t>(Operand.Data.RIPLiteral.Value));
        A.Cacheable = SegCacheable;
      }
    }
    break;
  }
  case X86Tables::DecodedOperand::OpType::GPRDirect: {
    if (A.Segment && SegCacheable) {
      A.BaseGPR = Operand.Data.GPR.GPR;
      A.Cacheable = true;
    } else {
      A.Base = LoadGPRRegister(Operand.Data.GPR.GPR, GPRSize);
    }
    A.NonTSO |= IsNonTSOReg(AccessType, Operand.Data.GPR.GPR);
    break;
  }
  case X86Tables::DecodedOperand::OpType::Literal: {
    A.Offset = Operand.Literal();

    if (Operand.Data.Literal.Size != 8 && IsLoad) {
      // zero extend
      uint64_t width = Operand.Data.Literal.Size * 8;
      A.Offset &= ((1ULL << width) - 1);
    }
    if (!Is64BitMode) {
      A.Cacheable = SegCacheable;
    }
    break;
  }
  case X86Tables::DecodedOperand::OpType::GPR:
    // Not an address, let the caller deal with it
    A.AddrSize = GPRSize;
    break;
  case X86Tables::DecodedOperand::OpType::LiteralRelocation:
    A.Base = _EntrypointOffset(GPRSize, Operand.Data.LiteralRelocation.EntrypointOffset);
    break;
  case X86Tables::DecodedOperand::OpType::LiteralPatchable:
    A.Base = _PatchableGuestData(OpSize::i64Bit, Operand.Data.LiteralPatchable.Value, Op->PC + Operand.Data.LiteralPatchable.FieldOffset,
                                 static_cast<uint64_t>(Operand.Data.LiteralPatchable.Width));
    break;
  default:
    LOGMAN_MSG_A_FMT("Unknown Src Type: {}\n", Operand.Type);
    break;
  }

  return A;
}


Ref OpDispatchBuilder::LoadSource_WithOpSize_Slow(RegClass Class, const X86Tables::DecodedOp& Op, const X86Tables::DecodedOperand& Operand,
                                                  IR::OpSize OpSize, uint32_t Flags, const LoadSourceOptions& Options) {
  auto [Align, LoadData, ForceLoad, AccessType, AllowUpperGarbage] = Options;
  const bool HasPrefix = (Op->Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE)) != 0;

  Ref GPRBase {};
  if (Operand.IsGPR()) {
    const auto gpr = Operand.Data.GPR.GPR;
    if (gpr >= FEXCore::X86State::REG_MM_0) {
      LOGMAN_THROW_A_FMT(OpSize == OpSize::i64Bit, "full");

      if (MMXState != MMXState_MMX) {
        ChgStateX87_MMX();
      }

      GPRBase = LoadContext(OpSize::i64Bit, MM0Index + gpr - FEXCore::X86State::REG_MM_0);
    } else if (gpr >= FEXCore::X86State::REG_XMM_0) {
      const auto gprIndex = gpr - X86State::REG_XMM_0;

      // Load the full register size if it is a XMM register source.
      Ref Reg = LoadXMMRegister(gprIndex);

      // Now extract the subregister if it was a partial load /smaller/ than SSE size
      // TODO: Instead of doing the VMov implicitly on load, hunt down all use cases that require partial loads and do it after load.
      // We don't have information here to know if the operation needs zero upper bits or can contain data.
      if (!AllowUpperGarbage && OpSize < OpSize::i128Bit) {
        Reg = _VMov(OpSize, Reg);
      }
      GPRBase = Reg;
    } else {
      GPRBase = LoadGPRRegister(gpr, OpSize, Operand.Data.GPR.HighBits ? 8 : 0, AllowUpperGarbage);
    }

    if (!ForceLoad && !HasPrefix) {
      return GPRBase;
    }
  } else if (!ForceLoad && Operand.IsLiteralLiveSMC()) {
    const uint8_t Width = Operand.Data.LiteralPatchable.Width;
    Ref Loaded = GuestInstruction.LiveSMCField;
    const uint8_t LogicalSize = Operand.Data.LiteralPatchable.Size;
    if (Width < LogicalSize) {
      const auto ExtSize = LogicalSize == 8 ? OpSize::i64Bit : OpSize::i32Bit;
      Loaded = _Sbfe(ExtSize, Width * 8, 0, Loaded);
    }
    return Loaded;
  } else if (!ForceLoad && !HasPrefix) {
    if (Operand.IsLiteral()) {
      // zero extend
      const uint64_t Width = Operand.Data.Literal.Size * 8;
      return Constant(Width == 64 ? Operand.Literal() : Operand.Literal() & ((1ULL << Width) - 1));
    }

    if constexpr (!Context::BLOCK_DEBUGGING) {
      // Fast path for the most common direct memory loads ([reg], [reg + disp], [rsp + disp])
      // whose displacement folds directly into the ARM64 load instruction.
      if (LoadData && OpSize != OpSize::f80Bit && OpSize != OpSize::iInvalid) [[likely]] {
        uint8_t BaseGPR = X86State::REG_INVALID;
        int64_t Offset = 0;
        if (Operand.IsGPRIndirect() && !Operand.Data.GPRIndirect.PatchableDisp && !Operand.Data.GPRIndirect.LiveSMCDispWidth) {
          BaseGPR = Operand.Data.GPRIndirect.GPR;
          Offset = static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement);
        } else if (Operand.IsGPRDirect()) {
          BaseGPR = Operand.Data.GPR.GPR;
        } else if (Operand.IsSIB() && !Operand.Data.SIB.PatchableDisp && !Operand.Data.SIB.LiveSMCDispWidth &&
                   Operand.Data.SIB.Base != X86State::REG_INVALID && Operand.Data.SIB.Index == X86State::REG_INVALID &&
                   !(Op->Flags & X86Tables::DecodeFlags::FLAG_VSIB_BYTE)) {
          BaseGPR = Operand.Data.SIB.Base;
          Offset = static_cast<int32_t>(Operand.Data.SIB.Offset);
        }

        if (BaseGPR != X86State::REG_INVALID) {
          const bool NonTSO =
            AccessType == MemoryAccessType::NONTSO || AccessType == MemoryAccessType::STREAM || IsNonTSOReg(AccessType, BaseGPR);
          const bool AtomicTSO = IsTSOEnabled(Class) && !NonTSO;
          const bool Is32Bit = !Is64BitMode;
          if (!Is32Bit || (Offset > -16384 && Offset < 16384)) {
            bool CanFold = Offset == 0;
            if (!CanFold) {
              const bool IsSIMM9 = Offset >= -256 && Offset <= 255;
              if (AtomicTSO) {
                CanFold = (Class == RegClass::GPR) && CTX->HostFeatures.SupportsTSOImm9 && IsSIMM9;
              } else {
                const auto AccessSizeAsImm = OpSizeToSize(OpSize);
                const uint64_t MaxUnsignedScaledOffset = static_cast<uint64_t>(AccessSizeAsImm) * 4095ULL;
                const bool IsUnsignedScaled =
                  Offset > 0 && (Offset & (AccessSizeAsImm - 1)) == 0 && static_cast<uint64_t>(Offset) <= MaxUnsignedScaledOffset;
                CanFold = IsSIMM9 || IsUnsignedScaled;
              }
            }
            if (CanFold) [[likely]] {
              Ref Base = LoadGPR(BaseGPR);
              Ref Index = Offset != 0 ? Ref(_InlineConstant(Offset)) : Invalid();
              const IR::OpSize ActualAlign = Align == OpSize::iInvalid ? OpSize : Align;
              return AtomicTSO ? _LoadMemTSO(Class, OpSize, Base, Index, ActualAlign, MemOffsetType::SXTX, 1) :
                                 _LoadMem(Class, OpSize, Base, Index, ActualAlign, MemOffsetType::SXTX, 1);
            }
          }
        }
      }
    }
  }

  AddressMode A = DecodeAddress(Op, Operand, AccessType, true /* IsLoad */);

  Ref Result {};
  if (GPRBase) {
    A.Base = GPRBase;
  }

  const bool ShouldLoad = (IsOperandMem(Operand, true) && LoadData) || ForceLoad;
  if (ShouldLoad) {
    if (OpSize == OpSize::f80Bit) {
      Ref MemSrc = LoadEffectiveAddressCached(A, GetGPROpSize(), true);
      if (CTX->HostFeatures.SupportsSVE()) {
        Result = _LoadMemX87SVEOptPredicate(OpSize::i128Bit, OpSize::i16Bit, MemSrc);
      } else {
        // For X87 extended doubles, Split the load.
        auto Res = _LoadMem(Class, OpSize::i64Bit, MemSrc, Align == OpSize::iInvalid ? OpSize : Align);
        Result = _VLoadVectorElement(OpSize::i128Bit, OpSize::i16Bit, Res, 4, Add(OpSize::i64Bit, MemSrc, 8));
      }
    } else {
      Result = _LoadMemAutoTSO(Class, OpSize, A, Align == OpSize::iInvalid ? OpSize : Align);
    }
  } else {
    Result = LoadEffectiveAddressCached(A, GetGPROpSize(), false, AllowUpperGarbage);
  }

  if constexpr (Context::BLOCK_DEBUGGING) {
    if (ShouldLoad && CTX->BlockDebuggerTracker.IsSingleStepTarget(Entry)) {
      uint64_t Ptr = CalcAddress(Op, Operand, true);
      if (CTX->BlockDebuggerTracker.ContainsReadWatchPoint(Ptr, OpSizeToSize(OpSize))) {
        // It's up to the developer if they want more advanced debugging logic here.
        LogMan::Msg::IFmt("Entrypoint 0x{:x} will hit read watch: [0x{:x}, 0x{:x})", Entry, Ptr, Ptr + OpSizeToSize(OpSize));
      }
    }
  }

  return Result;
}

Ref OpDispatchBuilder::ExtractGPRSubreg(Ref Reg, IR::OpSize Size, uint8_t Offset, bool AllowUpperGarbage) {
  const auto OpSize = std::max(OpSize::i32Bit, Size);
  if (AllowUpperGarbage) {
    return _Lshr(OpSize, Reg, Constant(Offset));
  }
  return _Bfe(OpSize, IR::OpSizeAsBits(Size), Offset, Reg);
}

void OpDispatchBuilder::StoreGPRRegisterPartial(uint32_t GPR, const Ref Src, IR::OpSize Size, uint8_t Offset) {
  const auto GPRSize = GetGPROpSize();
  if (Size == OpSize::iInvalid) {
    Size = GPRSize;
  }

  const bool WasUpper32Zero = Is64BitMode && GPR < 16 && ((RegCache.Upper32Zero >> GPR) & 1U) != 0;
  Ref Reg = Src;
  if (Size != GPRSize || Offset != 0) {
    // Need to do an insert if not automatic size or zero offset.
    Ref OldReg = LoadGPR(GPR);
    // Flush a pending AF copy of OldReg before inserting in place so OldReg is
    // not kept live past Bfi/Bfxil (which would otherwise force a scratch copy).
    if ((RegCache.Written & (1ull << AFIndex)) && RegCache.Value[AFIndex] == OldReg) {
      RegCache.Written &= ~(1ull << AFIndex);
      _StoreAF(OldReg, GPRSize);
    }
    Reg = ARef(Reg).BfiInto(OldReg, Offset, IR::OpSizeAsBits(Size));
  }

  StoreGPRDirect(GPR, Reg);
  if (WasUpper32Zero && (Offset + IR::OpSizeAsBits(Size)) <= 32) {
    RegCache.Upper32Zero |= static_cast<uint16_t>(1U << GPR);
    RegCache.Upper32ZeroSince[GPR] = NextNodeID();
  }
}

Ref OpDispatchBuilder::ZExt32To64(Ref Src) {
  return ARef(Src).Bfe(0, 32).Ref();
}

void OpDispatchBuilder::StoreResult_WithOpSize_Slow(RegClass Class, FEXCore::X86Tables::DecodedOp Op, const X86Tables::DecodedOperand& Operand,
                                                    Ref Src, IR::OpSize OpSize, IR::OpSize Align, MemoryAccessType AccessType) {
  if (Operand.IsGPR()) {
    // 8Bit and 16bit destination types store their result without effecting the upper bits
    // 32bit ops ZEXT the result to 64bit
    const auto GPRSize = GetGPROpSize();

    const auto gpr = Operand.Data.GPR.GPR;
    if (gpr >= FEXCore::X86State::REG_MM_0) {
      LOGMAN_THROW_A_FMT(OpSize == OpSize::i64Bit, "full");
      LOGMAN_THROW_A_FMT(Class == RegClass::FPR, "MMX is floaty");

      if (MMXState != MMXState_MMX) {
        ChgStateX87_MMX();
      }

      uint8_t Index = MM0Index + gpr - FEXCore::X86State::REG_MM_0;
      StoreContext(Index, Src);
      RegCache.Partial |= (1ull << (uint64_t)Index);
    } else if (gpr >= FEXCore::X86State::REG_XMM_0) {
      const auto gprIndex = gpr - X86State::REG_XMM_0;
      const auto VectorSize = GetGuestVectorLength();

      auto Result = Src;
      if (OpSize != VectorSize) {
        // Partial writes can come from FPRs.
        // TODO: Fix the instructions doing partial writes rather than dealing with it here.

        LOGMAN_THROW_A_FMT(Class != RegClass::GPR, "Partial writes from GPR not allowed. Instruction: {}", Op->TableInfo->Name);

        // XMM-size is handled in implementations.
        if (VectorSize != OpSize::i256Bit || OpSize != OpSize::i128Bit) {
          auto SrcVector = LoadXMMRegister(gprIndex);
          Result = _VInsElement(VectorSize, OpSize, 0, 0, SrcVector, Src);
        }
      }

      StoreXMMRegister(gprIndex, Result);
    } else {
      if (GPRSize == OpSize::i64Bit && OpSize == OpSize::i32Bit) {
        // If the Source IR op is 64 bits, we need to zext the upper bits unless already known zero.
        // For all other sizes, the upper bits are guaranteed to already be zero.
        Ref Value = (GetOpSize(Src) == OpSize::i64Bit && !IsValueUpper32Zero(Src)) ? ARef(Src).Bfe(0, 32).Ref() : Src;
        StoreGPRRegister(gpr, Value, GPRSize);

        LOGMAN_THROW_A_FMT(!Operand.Data.GPR.HighBits, "Can't handle 32bit store to high 8bit register");
      } else {
        LOGMAN_THROW_A_FMT(!(GPRSize == OpSize::i32Bit && OpSize > OpSize::i32Bit), "Oops had a {} GPR load", OpSize);

        if (GPRSize != OpSize) {
          // if the GPR isn't the full size then we need to insert.
          // eg:
          // mov al, 2 ; Move in to lower 8-bits.
          // mov ah, 2 ; Move in to upper 8-bits of 16-bit reg.
          // mov ax, 2 ; Move in to lower 16-bits of reg.
          StoreGPRRegister(gpr, Src, OpSize, Operand.Data.GPR.HighBits * 8);
        } else {
          StoreGPRRegister(gpr, Src, std::min(GPRSize, OpSize));
        }
      }
    }
    return;
  }

  if constexpr (!Context::BLOCK_DEBUGGING) {
    // Fast path for direct memory stores ([reg], [reg + disp], [rsp + disp]) whose displacement folds.
    if (!(Op->Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE)) && OpSize != OpSize::f80Bit &&
        OpSize != OpSize::iInvalid) [[likely]] {
      uint8_t BaseGPR = X86State::REG_INVALID;
      int64_t Offset = 0;
      if (Operand.IsGPRIndirect() && !Operand.Data.GPRIndirect.PatchableDisp && !Operand.Data.GPRIndirect.LiveSMCDispWidth) {
        BaseGPR = Operand.Data.GPRIndirect.GPR;
        Offset = static_cast<int32_t>(Operand.Data.GPRIndirect.Displacement);
      } else if (Operand.IsGPRDirect()) {
        BaseGPR = Operand.Data.GPR.GPR;
      } else if (Operand.IsSIB() && !Operand.Data.SIB.PatchableDisp && !Operand.Data.SIB.LiveSMCDispWidth &&
                 Operand.Data.SIB.Base != X86State::REG_INVALID && Operand.Data.SIB.Index == X86State::REG_INVALID) {
        BaseGPR = Operand.Data.SIB.Base;
        Offset = static_cast<int32_t>(Operand.Data.SIB.Offset);
      }

      if (BaseGPR != X86State::REG_INVALID) {
        const bool NonTSO =
          AccessType == MemoryAccessType::NONTSO || AccessType == MemoryAccessType::STREAM || IsNonTSOReg(AccessType, BaseGPR);
        const bool AtomicTSO = IsTSOEnabled(Class) && !NonTSO;
        const bool Is32Bit = !Is64BitMode;
        if (!Is32Bit || (Offset > -16384 && Offset < 16384)) {
          bool CanFold = Offset == 0;
          if (!CanFold) {
            const bool IsSIMM9 = Offset >= -256 && Offset <= 255;
            if (AtomicTSO) {
              CanFold = (Class == RegClass::GPR) && CTX->HostFeatures.SupportsTSOImm9 && IsSIMM9;
            } else {
              const auto AccessSizeAsImm = OpSizeToSize(OpSize);
              const uint64_t MaxUnsignedScaledOffset = static_cast<uint64_t>(AccessSizeAsImm) * 4095ULL;
              const bool IsUnsignedScaled =
                Offset > 0 && (Offset & (AccessSizeAsImm - 1)) == 0 && static_cast<uint64_t>(Offset) <= MaxUnsignedScaledOffset;
              CanFold = IsSIMM9 || IsUnsignedScaled;
            }
          }
          if (CanFold) [[likely]] {
            Ref Base = LoadGPR(BaseGPR);
            Ref Index = Offset != 0 ? Ref(_InlineConstant(Offset)) : Invalid();
            const IR::OpSize ActualAlign = Align == OpSize::iInvalid ? OpSize : Align;
            if (AtomicTSO) {
              _StoreMemTSO(Class, OpSize, Src, Base, Index, ActualAlign, MemOffsetType::SXTX, 1);
            } else {
              _StoreMem(Class, OpSize, Src, Base, Index, ActualAlign, MemOffsetType::SXTX, 1);
            }
            return;
          }
        }
      }
    }
  }

  AddressMode A = DecodeAddress(Op, Operand, AccessType, false /* IsLoad */);

  if (OpSize == OpSize::f80Bit) {
    Ref MemStoreDst = LoadEffectiveAddressCached(A, GetGPROpSize(), true);
    if (CTX->HostFeatures.SupportsSVE()) {
      _StoreMemX87SVEOptPredicate(OpSize::i128Bit, OpSize::i16Bit, Src, MemStoreDst);
    } else {
      // For X87 extended doubles, split before storing
      _StoreMemFPR(OpSize::i64Bit, MemStoreDst, Src, Align);
      auto Upper = _VExtractToGPR(OpSize::i128Bit, OpSize::i64Bit, Src, 1);
      _StoreMemGPR(OpSize::i16Bit, Upper, MemStoreDst, Constant(8), std::min(Align, OpSize::i64Bit), MemOffsetType::SXTX, 1);
    }
  } else {
    _StoreMemAutoTSO(Class, OpSize, A, Src, Align == OpSize::iInvalid ? OpSize : Align);
  }

  if constexpr (Context::BLOCK_DEBUGGING) {
    if (CTX->BlockDebuggerTracker.IsSingleStepTarget(Entry)) {
      uint64_t Ptr = CalcAddress(Op, Operand, false);
      if (CTX->BlockDebuggerTracker.ContainsWriteWatchPoint(Ptr, OpSizeToSize(OpSize))) {
        // It's up to the developer if they want more advanced debugging logic here.
        LogMan::Msg::IFmt("Entrypoint 0x{:x} will hit write watch: [0x{:x}, 0x{:x})", Entry, Ptr, Ptr + OpSizeToSize(OpSize));
      }
    }
  }
}

OpDispatchBuilder::OpDispatchBuilder(FEXCore::Context::ContextImpl* ctx, FEXCore::Core::InternalThreadState* Thread)
  : IREmitter {ctx->OpDispatcherAllocator, ctx->HostFeatures.SupportsTSOImm9 != 0}
  , CTX {ctx}
  , Thread {Thread} {
  if (CTX->HostFeatures.SupportsAVX() && CTX->HostFeatures.SupportsSVE256()) {
    SaveAVXStateFunc = &OpDispatchBuilder::SaveAVXState;
    RestoreAVXStateFunc = &OpDispatchBuilder::RestoreAVXState;
    DefaultAVXStateFunc = &OpDispatchBuilder::DefaultAVXState;
  } else if (CTX->HostFeatures.SupportsAVX()) {
    SaveAVXStateFunc = &OpDispatchBuilder::AVX128_SaveAVXState;
    RestoreAVXStateFunc = &OpDispatchBuilder::AVX128_RestoreAVXState;
    DefaultAVXStateFunc = &OpDispatchBuilder::AVX128_DefaultAVXState;
  }
}

void OpDispatchBuilder::ResetWorkingList() {
  IREmitter::ReownOrClaimBuffer();

  JumpTargets.clear();
  BlockSetRIP = false;
  DecodeFailure = false;
  ShouldDump = false;
  CurrentCodeBlock = nullptr;
  RegCache.Written = 0;
  RegCache.Cached = 0;
  RegCache.Partial = 0;
  ClearLastDefCache();
  RegCache.Index = 0;
  AddrCache.Reset();
  ResetX87FlagCache();
  ClearCachedNamedConstants();
}

void OpDispatchBuilder::UnhandledOp(OpcodeArgs) {
  DecodeFailure = true;
}

void OpDispatchBuilder::MOVGPROp(OpcodeArgs, uint32_t SrcIndex) {
  // StoreResult will store with the same size as the input, so we allow upper
  // garbage on the input. The zero extension would be pointless.
  Ref Src = LoadSourceGPR(Op, Op->Src[SrcIndex], Op->Flags, {.Align = OpSize::i8Bit, .AllowUpperGarbage = true});
  StoreResultGPR(Op, Src, OpSize::i8Bit);
}

void OpDispatchBuilder::MOVGPRNTOp(OpcodeArgs) {
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});
  StoreResultGPR(Op, Src, OpSize::i8Bit, MemoryAccessType::STREAM);
}

void OpDispatchBuilder::ALUOp(OpcodeArgs, FEXCore::IR::IROps ALUIROp, FEXCore::IR::IROps AtomicFetchOp, unsigned SrcIdx, bool DestRAX) {
  const auto Size = OpSizeFromDst(Op);
  const bool DestIsReg = !DestIsLockedMem(Op) && (DestRAX || Op->Dest.IsGPR());
  const bool SameGPR = DestIsReg && Op->Src[SrcIdx].IsGPR() &&
                       (DestRAX ? (Op->Src[SrcIdx].Data.GPR.GPR == X86State::REG_RAX && !Op->Src[SrcIdx].Data.GPR.HighBits) :
                                  (Op->Dest.Data.GPR == Op->Src[SrcIdx].Data.GPR));

  auto StoreDest = [&](Ref Value, IR::OpSize StoreSize) {
    if (DestRAX) {
      StoreGPRResultWithZExtSemantics(X86State::REG_RAX, Value, StoreSize);
    } else if (!DestIsLockedMem(Op)) {
      StoreResultGPR_WithOpSize(Op, Op->Dest, Value, StoreSize, OpSize::iInvalid, MemoryAccessType::DEFAULT);
    }
  };

  auto LoadDestReg = [&]() -> Ref {
    if (DestRAX) {
      return LoadGPRRegister(X86State::REG_RAX, OpSizeFromSrc(Op), 0, true);
    }
    return LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  };

  auto EmitZeroResultAndFlags = [&](bool ExactZeroAF) {
    // Set flags for zero result with inverted carry via `subs Rd, wzr, wzr`
    // (shifted-register encoding; `subs Rd, wzr, #0` is not encodable because
    // Rn=31 selects WSP in the immediate form). Avoids reading the old register
    // value (breaking false dependencies) and avoids flushing the register cache.
    HandleNZ00Write();
    if (!ExactZeroAF) {
      InvalidateAF();
    }
    auto Zero = _InlineConstant(0);
    Ref SubZero = _SubWithFlags(OpSize::i32Bit, Zero, Zero);
    CalculatePFAFFromHost(SubZero);
    if (ExactZeroAF && !APFLG()) {
      SetRFLAG<FEXCore::X86State::RFLAG_AF_RAW_LOC>(Constant(0));
    }
    CFInverted = true;
    if (!ExactZeroAF) {
      AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    }
    StoreDest(Constant(0), Size);
  };

  auto EmitLogicalIdentityReg = [&]() {
    Ref Dest = LoadDestReg();
    if (Size == OpSize::i32Bit && Is64BitMode) {
      // `subs wD, wSrc, #0` simultaneously produces the zero-extended 32-bit result
      // and exact logical flags (SF, ZF, PF, CF=0 inverted, OF=0).
      HandleNZ00Write();
      InvalidateAF();
      Ref Res = SubWithFlags(OpSize::i32Bit, Dest, (uint64_t)0);
      CalculatePFAFFromHost(Res);
      CFInverted = true;
      AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
      StoreDest(Res, Size);
    } else {
      CalculateFlags_Logical(Size, Dest);
      AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    }
  };

  if (SameGPR) {
    if (ALUIROp == FEXCore::IR::IROps::OP_XOR) {
      EmitZeroResultAndFlags(/*ExactZeroAF=*/false);
      return;
    }
    if (ALUIROp == FEXCore::IR::IROps::OP_SUB) {
      EmitZeroResultAndFlags(/*ExactZeroAF=*/true);
      return;
    }
    if (ALUIROp == FEXCore::IR::IROps::OP_ANDWITHFLAGS || ALUIROp == FEXCore::IR::IROps::OP_OR) {
      EmitLogicalIdentityReg();
      return;
    }
  }

  auto ResultSize = Size;

  auto RoundedSize = Size;
  if (ALUIROp != FEXCore::IR::IROps::OP_ANDWITHFLAGS) {
    RoundedSize = std::max(OpSize::i32Bit, RoundedSize);
  }

  // X86 basic ALU ops just do the operation between the destination and a single source
  Ref Src = LoadSourceGPR(Op, Op->Src[SrcIdx], Op->Flags, {.AllowUpperGarbage = true});

  uint64_t Const;
  const bool IsConst = IsValueConstant(WrapNode(Src), &Const);
  const uint64_t Mask = Size == OpSize::i64Bit ? ~0ull : ((1ull << IR::OpSizeAsBits(Size)) - 1);

  if (DestIsReg && IsConst) {
    const uint64_t ConstMasked = Const & Mask;
    if (ConstMasked == 0) {
      if (ALUIROp == FEXCore::IR::IROps::OP_ANDWITHFLAGS) {
        EmitZeroResultAndFlags(/*ExactZeroAF=*/false);
        return;
      }
      if (ALUIROp == FEXCore::IR::IROps::OP_OR || ALUIROp == FEXCore::IR::IROps::OP_XOR) {
        EmitLogicalIdentityReg();
        return;
      }
      if (ALUIROp == FEXCore::IR::IROps::OP_ADD || ALUIROp == FEXCore::IR::IROps::OP_SUB) {
        // `x + 0` and `x - 0` have identical result and all 6 flags (SF, ZF, PF, CF=0, OF=0, AF=0);
        // using SUB leaves CFInverted = true (avoiding a trailing cfinv).
        Ref Dest = LoadDestReg();
        Ref Res = CalculateFlags_SUB(Size, Dest, Constant(0));
        if (Size == OpSize::i32Bit && Is64BitMode) {
          StoreDest(Res, Size);
        }
        return;
      }
    } else if (ConstMasked == Mask) {
      if (ALUIROp == FEXCore::IR::IROps::OP_ANDWITHFLAGS) {
        EmitLogicalIdentityReg();
        return;
      }
      if (ALUIROp == FEXCore::IR::IROps::OP_OR && Size >= OpSize::i32Bit) {
        Ref Res = Constant(Mask);
        CalculateFlags_Logical(Size, Res);
        AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
        StoreDest(Res, Size);
        return;
      }
    }
  }

  // Try to eliminate the masking after 8/16-bit operations with constants, by
  // promoting to a full size operation that preserves the upper bits.
  if (Size < OpSize::i32Bit && !DestIsLockedMem(Op) && ((Op->Dest.IsGPR() && !Op->Dest.Data.GPR.HighBits) || DestRAX) && IsConst &&
      (ALUIROp == IR::IROps::OP_XOR || ALUIROp == IR::IROps::OP_OR || ALUIROp == IR::IROps::OP_ANDWITHFLAGS)) {

    RoundedSize = ResultSize = GetGPROpSize();
    LOGMAN_THROW_A_FMT(Const < (1ull << IR::OpSizeAsBits(Size)), "does not clobber");

    // For AND, we can play the same trick but we instead need the upper bits of
    // the constant to be all-1s instead of all-0s to preserve. We also can't
    // use andwithflags in this case, since we've promoted to 64-bit so the
    // negate flag would be wrong, but using the regular logical operation path
    // instead still ends up a net win for uops.
    //
    // In the common case where the constant is of the form (1 << x) - 1, the
    // adjusted constant here will inline into the arm64 and instruction, so if
    // flags are not needed, we save an instruction overall.
    if (ALUIROp == IR::IROps::OP_ANDWITHFLAGS) {
      Src = Constant(Const | ~((1ull << IR::OpSizeAsBits(Size)) - 1));
      ALUIROp = IR::IROps::OP_AND;
    }
  }

  Ref Result {};
  Ref Dest {};

  if (DestIsLockedMem(Op)) {
    HandledLock = true;
    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    DeriveOp(FetchOp, AtomicFetchOp, _AtomicFetchAdd(Size, Src, DestMem));
    Dest = FetchOp;
  } else if (DestRAX) {
    Dest = LoadGPRRegister(X86State::REG_RAX, OpSizeFromSrc(Op), 0, true);
  } else {
    Dest = LoadSourceGPR(Op, Op->Dest, Op->Flags, {.AllowUpperGarbage = true});
  }

  const auto OpSize = RoundedSize;
  if (IsConst && (Const & Mask) == Mask && !DestIsLockedMem(Op) && ALUIROp == IR::IROps::OP_XOR && Size >= OpSize::i32Bit) {
    Result = _Not(OpSize, Dest);
  } else if (IsConst && (Const & Mask) == Mask && !DestIsLockedMem(Op) && (ALUIROp == IR::IROps::OP_AND || ALUIROp == IR::IROps::OP_ANDWITHFLAGS)) {
    Result = Dest;
    ALUIROp = IR::IROps::OP_AND;
  } else if ((ALUIROp != IR::OP_ADD && ALUIROp != IR::OP_SUB) || CurrentHeader->Blocks != WrapNode(GetCurrentBlock())) {
    // CalculateFlags_ADD/SUB also produce the result. Skip the redundant
    // arithmetic node in the entry block, including counted translations.
    // Non-entry blocks feed LoopUnroll's raw body budget before DCE.
    DeriveOp(ALUOp, ALUIROp, _AndWithFlags(OpSize, Dest, Src));
    Result = ALUOp;
  }

  // Flags set
  switch (ALUIROp) {
  case FEXCore::IR::IROps::OP_ADD: Result = CalculateFlags_ADD(Size, Dest, Src); break;
  case FEXCore::IR::IROps::OP_SUB: Result = CalculateFlags_SUB(Size, Dest, Src); break;
  case FEXCore::IR::IROps::OP_XOR:
  case FEXCore::IR::IROps::OP_AND:
  case FEXCore::IR::IROps::OP_OR: {
    CalculateFlags_Logical(Size, Result);
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    break;
  }
  case FEXCore::IR::IROps::OP_ANDWITHFLAGS: {
    HandleNZ00Write();
    CalculatePFAFFromHost(Result);
    InvalidateAF();
    AcidTestFlags(X86State::RFLAG_AF_RAW_LOC);
    break;
  }
  default: break;
  }

  StoreDest(Result, ResultSize);
}

void OpDispatchBuilder::LSLOp(OpcodeArgs) {
  // Emulate by always returning failure, this deviates from both Linux and Windows but
  // shouldn't be depended on by anything.
  SetRFLAG<FEXCore::X86State::RFLAG_ZF_RAW_LOC>(Constant(0));
}

void OpDispatchBuilder::INTOp(OpcodeArgs) {
  IR::BreakDefinition Reason;
  bool SetRIPToNext = false;

  switch (Op->OP) {
  case 0xCD: { // INT imm8
    uint8_t Literal = Op->Src[0].Literal();

    if (CTX->HostFeatures.ProcessFeatures.HostType == FEXCore::HostFeatures::HostTypeEnum::Linux) {
      constexpr uint8_t SYSCALL_LITERAL = 0x80;
      if (Literal == SYSCALL_LITERAL) {
        if (Is64BitMode) [[unlikely]] {
          LogMan::Msg::EFmt("[Unsupported] Trying to execute 32-bit syscall from a 64-bit process.");
          UnhandledOp(Op);
          return;
        }
        // Syscall on linux
        SyscallOp(Op, false);
        return;
      }
    } else if (CTX->HostFeatures.ProcessFeatures.HostType == FEXCore::HostFeatures::HostTypeEnum::Wow64 ||
               CTX->HostFeatures.ProcessFeatures.HostType == FEXCore::HostFeatures::HostTypeEnum::Arm64ec) {
      constexpr uint8_t SYSCALL_LITERAL = 0x2E;
      if (Literal == SYSCALL_LITERAL) {
        // Can be used for both 64-bit and 32-bit syscalls on windows
        SyscallOp(Op, false);
        return;
      }

      if (CTX->HostFeatures.ProcessFeatures.HostType == FEXCore::HostFeatures::HostTypeEnum::Arm64ec) {
        // This is used when QueryPerformanceCounter is called on recent Windows versions, it causes CNTVCT to be written into RAX.
        constexpr uint8_t GET_CNTVCT_LITERAL = 0x81;
        if (Literal == GET_CNTVCT_LITERAL) {
          StoreGPRRegister(X86State::REG_RAX, _CycleCounter(false));
          return;
        }
      }
    }

    Reason.ErrorRegister = Literal << 3 | (0b010);
    Reason.Signal = Core::FAULT_SIGSEGV;
    // GP is raised when task-gate isn't setup to be valid
    Reason.TrapNumber = X86State::X86_TRAPNO_GP;
    Reason.si_code = 0x80;
    break;
  }
  case 0xCE: // INTO
    Reason.ErrorRegister = 0;
    Reason.Signal = Core::FAULT_SIGSEGV;
    Reason.TrapNumber = X86State::X86_TRAPNO_OF;
    Reason.si_code = 0x80;
    break;
  case 0xF1: // INT1
    Reason.ErrorRegister = 0;
    Reason.Signal = Core::FAULT_SIGTRAP;
    Reason.TrapNumber = X86State::X86_TRAPNO_DB;
    Reason.si_code = 1;
    SetRIPToNext = true;
    break;
  case 0xF4: { // HLT
    Reason.ErrorRegister = 0;
    Reason.Signal = Core::FAULT_SIGSEGV;
    Reason.TrapNumber = X86State::X86_TRAPNO_GP;
    Reason.si_code = 0x80;
    break;
  }
  case 0x0B: // UD2
    Reason.ErrorRegister = 0;
    Reason.Signal = Core::FAULT_SIGILL;
    Reason.TrapNumber = X86State::X86_TRAPNO_UD;
    Reason.si_code = 2;
    break;
  case 0xCC: // INT3
    Reason.ErrorRegister = 0;
    Reason.Signal = Core::FAULT_SIGTRAP;
    Reason.TrapNumber = X86State::X86_TRAPNO_BP;
    Reason.si_code = 0x80;
    SetRIPToNext = true;
    break;
  default: FEX_UNREACHABLE;
  }

  // Calculate flags early.
  FlushRegisterCache();

  const auto GPRSize = GetGPROpSize();

  if (SetRIPToNext) {
    BlockSetRIP = SetRIPToNext;

    // We want to set RIP to the next instruction after INT3/INT1
    auto NewRIP = GetRelocatedPC(Op);
    _StoreContextGPR(GPRSize, NewRIP, offsetof(FEXCore::Core::CPUState, rip));
  } else if (Op->OP != 0xCE) {
    auto NewRIP = GetRelocatedPC(Op, -Op->InstSize);
    _StoreContextGPR(GPRSize, NewRIP, offsetof(FEXCore::Core::CPUState, rip));
  }

  if (Op->OP == 0xCE) { // Conditional to only break if Overflow == 1
    CalculateDeferredFlags();

    // If condition doesn't hold then keep going
    // CondClass::FNU means OF == 0
    auto CondJump_ = CondJumpNZCV(CondClass::FNU);
    auto FalseBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    SetFalseJumpTarget(CondJump_, FalseBlock);
    SetCurrentCodeBlock(FalseBlock);
    StartNewBlock();

    auto NewRIP = GetRelocatedPC(Op);
    _StoreContextGPR(GPRSize, NewRIP, offsetof(FEXCore::Core::CPUState, rip));
    Break(Reason);

    // Make sure to start a new block after ending this one
    auto JumpTarget = CreateNewCodeBlockAfter(FalseBlock);
    SetTrueJumpTarget(CondJump_, JumpTarget);
    SetCurrentCodeBlock(JumpTarget);
    StartNewBlock();
  } else {
    BlockSetRIP = true;
    Break(Reason);
  }
}

void OpDispatchBuilder::TZCNT(OpcodeArgs) {
  // _FindTrailingZeroes ignores upper garbage so we don't need to mask
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  Src = _FindTrailingZeroes(OpSizeFromSrc(Op), Src);
  StoreResultGPR(Op, Src);

  CalculateFlags_ZCNT(OpSizeFromSrc(Op), Src);

  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::LZCNT(OpcodeArgs) {
  // _CountLeadingZeroes clears upper garbage so we don't need to mask
  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.AllowUpperGarbage = true});

  auto Res = _CountLeadingZeroes(OpSizeFromSrc(Op), Src);
  StoreResultGPR(Op, Res);
  CalculateFlags_ZCNT(OpSizeFromSrc(Op), Res);
  AcidTestFlags(X86State::RFLAG_OF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_AF_RAW_LOC, X86State::RFLAG_PF_RAW_LOC);
}

void OpDispatchBuilder::MOVBEOp(OpcodeArgs) {
  const auto GPRSize = GetGPROpSize();
  const auto SrcSize = OpSizeFromSrc(Op);

  Ref Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});

  if (DestIsMem(Op) || SrcSize != OpSize::i16Bit) {
    Src = _Rev(SrcSize, Src);
    StoreResultGPR(Op, Op->Dest, Src);
  } else {
    Src = _Rev(std::max(OpSize::i32Bit, SrcSize), Src);
    // 16-bit does an insert.
    // Rev of 16-bit value as 32-bit replaces the result in the upper 16-bits of the result.
    // bfxil the 16-bit result in to the GPR.
    Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GPRSize, Op->Flags);
    auto Result = _Bfxil(GPRSize, 16, 16, Dest, Src);
    StoreResultGPR_WithOpSize(Op, Op->Dest, Result, GPRSize);
  }
}

void OpDispatchBuilder::CLWBOrTPause(OpcodeArgs) {
  if (DestIsMem(Op)) {
    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    _CacheLineClean(DestMem);
  } else {
    if (!CTX->HostFeatures.SupportsWFXT) {
      UnimplementedOp(Op);
    } else {
      auto RAX = LoadGPRRegister(X86State::REG_RAX);
      auto RDX = LoadGPRRegister(X86State::REG_RDX);

      // Incoming source register is unused.
      auto TimedOut = _WFET(RDX, RAX);

      // OF, SF, ZF, AF, PF are zero. CF is set iff the OS max-time limit was reached.
      if (!CTX->HostFeatures.SupportsFlagM) {
        SetNZCV(_Lshl(OpSize::i32Bit, TimedOut, Constant(29)));
        CFInverted = false;
      } else {
        HandleNZCVWrite();
        _RmifNZCV(TimedOut, (64 - 1) /* rotate bit 0 into bit 1 = C */, 0xf);
        CFInverted = false;
      }
      ZeroPF_AF();
    }
  }
}

void OpDispatchBuilder::CLFLUSHOPT(OpcodeArgs) {
  Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
  _CacheLineClear(DestMem, false);
}

void OpDispatchBuilder::LoadFenceOrXRSTOR(OpcodeArgs) {
  // 0xE8 signifies LFENCE
  if (Op->ModRM == 0xE8) {
    _Fence(FenceType::Load);
  } else {
    XRstorOpImpl(Op);
  }
}

void OpDispatchBuilder::MemFenceOrXSAVEOPT(OpcodeArgs) {
  if (Op->ModRM == 0xF0) {
    // 0xF0 is MFENCE
    _Fence(FenceType::LoadStore);
  } else {
    XSaveOp(Op);
  }
}

void OpDispatchBuilder::StoreFenceOrCLFlush(OpcodeArgs) {
  if (Op->ModRM == 0xF8) {
    // 0xF8 is SFENCE
    _Fence(FenceType::Store);
  } else {
    // This is a CLFlush
    Ref DestMem = MakeSegmentAddress(Op, Op->Dest);
    _CacheLineClear(DestMem, true);
  }
}

void OpDispatchBuilder::SerializeOp(OpcodeArgs) {
  // Calculate flags early.
  CalculateDeferredFlags();

  ExitFunction(GetRelocatedPC(Op), BranchHint::Serialize);
  BlockSetRIP = true;
}

void OpDispatchBuilder::UMonitorOrCLRSSBSY(OpcodeArgs) {
  if (DestIsMem(Op) || !CTX->HostFeatures.SupportsWFXT) {
    // CLRSSBSY
    UnimplementedOp(Op);
  } else {
    // Explicit NOP implementation of umonitor.
  }
}

void OpDispatchBuilder::UMWaitOp(OpcodeArgs) {
  if (DestIsMem(Op) || !CTX->HostFeatures.SupportsWFXT) {
    UnimplementedOp(Op);
  } else {
    // Explicit NOP implementation of umwait.
    // Still zero flags.
    //
    // OF, SF, ZF, AF, PF, CF all zero.
    ZeroPF_AF();
    ZeroNZCV();
  }
}

void OpDispatchBuilder::CLZeroOp(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsCLZERO) {
    UnimplementedOp(Op);
    return;
  }
  LeaveBlockAtOnce();
  _CacheLineZero(MakeSegmentAddress(X86State::REG_RAX, Op->Flags, X86Tables::DecodeFlags::FLAG_DS_PREFIX));
}

void OpDispatchBuilder::Prefetch(OpcodeArgs, bool ForStore, bool Stream, uint8_t Level) {
  if (Op->Src[0].IsGPR()) {
    // NOP instance.
    return;
  }

  Ref DestMem = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.LoadData = false});
  _Prefetch(ForStore, Stream, Level, DestMem, Invalid(), MemOffsetType::SXTX, 1);
}

void OpDispatchBuilder::RDTSCPOp(OpcodeArgs) {
  // RDTSCP is slightly different than RDTSC
  // IA32_TSC_AUX is returned in RCX
  // All previous loads are globally visible
  //  - Explicitly does not wait for stores to be globally visible
  //  - Explicitly use an MFENCE before this instruction if you want this behaviour
  // This instruction is not an execution fence, so subsequent instructions can execute after this
  //  - Explicitly use an LFENCE after RDTSCP if you want to block this behaviour
  if (CTX->HostFeatures.ProcessFeatures.HostType != FEXCore::HostFeatures::HostTypeEnum::Linux && !CTX->HostFeatures.SupportsCPUIndexInTPIDRRO) {
    // RDTSCP is unsupported on Win32 platforms if TPIDRRO isn't supported.
    UnimplementedOp(Op);
    return;
  }
  auto Counter = CycleCounter(true);

  auto ID = _ProcessorID();
  StoreGPRRegister(X86State::REG_RAX, Counter.CounterLow);
  StoreGPRRegister(X86State::REG_RCX, ID);
  StoreGPRRegister(X86State::REG_RDX, Counter.CounterHigh);
}

void OpDispatchBuilder::RDPIDOp(OpcodeArgs) {
  if (CTX->HostFeatures.ProcessFeatures.HostType != FEXCore::HostFeatures::HostTypeEnum::Linux && !CTX->HostFeatures.SupportsCPUIndexInTPIDRRO) {
    // RDTSCP is unsupported on Win32 platforms if TPIDRRO isn't supported.
    UnimplementedOp(Op);
    return;
  }
  StoreResultGPR(Op, _ProcessorID());
}

void OpDispatchBuilder::CRC32(OpcodeArgs) {
  if (!CTX->HostFeatures.SupportsCRC) {
    UnimplementedOp(Op);
    return;
  }
  const auto GPRSize = GetGPROpSize();
  const auto SrcSize = OpSizeFromSrc(Op);

  // Destination GPR size is always 4 or 8 bytes depending on widening
  const auto DstSize = Op->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_REX_WIDENING ? OpSize::i64Bit : OpSize::i32Bit;
  Ref Dest = LoadSourceGPR_WithOpSize(Op, Op->Dest, GPRSize, Op->Flags);

  // Incoming memory is 8, 16, 32, or 64
  Ref Src {};
  if (Op->Src[0].IsGPR()) {
    Src = LoadSourceGPR_WithOpSize(Op, Op->Src[0], SrcSize, Op->Flags, {.AllowUpperGarbage = true});
  } else {
    Src = LoadSourceGPR(Op, Op->Src[0], Op->Flags, {.Align = OpSize::i8Bit});
  }
  auto Result = _CRC32(Dest, Src, SrcSize);
  StoreResultGPR_WithOpSize(Op, Op->Dest, Result, DstSize);
}

void OpDispatchBuilder::RDRANDOp(OpcodeArgs, bool Reseed) {
  if (!CTX->HostFeatures.SupportsRAND && !CTX->SoftwareRNGEnabled()) {
    UnimplementedOp(Op);
    return;
  }

  StoreResultGPR(Op, _RDRAND(Reseed));

  // If the rng number is valid then NZCV is 0b0000, otherwise NZCV is 0b0100
  auto CF_inv = GetRFLAG(X86State::RFLAG_ZF_RAW_LOC);

  // OF, SF, ZF, AF, PF all zero. CF indicates if valid.
  ZeroPF_AF();

  if (!CTX->HostFeatures.SupportsFlagM) {
    ZeroNZCV();
    SetCFInverted(CF_inv);
  } else {
    // Accelerated path. Invalid is 0 or 1, so set NZCV with a single rmif.
    HandleNZCVWrite();
    _RmifNZCV(CF_inv, (64 - 1) /* rotate bit 0 into bit 1 = C */, 0xf);
    CFInverted = true;
  }
}

void OpDispatchBuilder::BreakOp(OpcodeArgs, FEXCore::IR::BreakDefinition BreakDefinition, Ref RelocatedPC) {
  const auto GPRSize = GetGPROpSize();

  // We don't actually support this instruction
  // Multiblock may hit it though
  _StoreContextGPR(GPRSize, GetRelocatedPC(Op, -Op->InstSize), offsetof(FEXCore::Core::CPUState, rip));
  Break(BreakDefinition, RelocatedPC);

  if (Multiblock) {
    auto NextBlock = CreateNewCodeBlockAfter(GetCurrentBlock());
    SetCurrentCodeBlock(NextBlock);
    StartNewBlock();
  } else {
    BlockSetRIP = true;
  }
}

void OpDispatchBuilder::BreakpointOp(OpcodeArgs, uint32_t BP) {
  const auto GPRSize = GetGPROpSize();
  auto NewRIP = GetRelocatedPC(Op, -Op->InstSize);
  _StoreContextGPR(GPRSize, NewRIP, offsetof(FEXCore::Core::CPUState, rip));

  uint32_t DR6Value {1U << BP};
  _StoreContextGPR(GPRSize, _Constant(DR6Value), offsetof(FEXCore::Core::CPUState, Dr6));

  IR::BreakDefinition Reason;
  Reason.ErrorRegister = 0;
  Reason.Signal = Core::FAULT_SIGTRAP;
  Reason.TrapNumber = X86State::X86_TRAPNO_DB;
  Reason.si_code = 0x80;

  Break(Reason);

  BlockSetRIP = true;
}

void OpDispatchBuilder::UnimplementedOp(OpcodeArgs) {
  BreakOp(Op, FEXCore::IR::BreakDefinition {
                .ErrorRegister = 0,
                .Signal = SIGILL,
                .TrapNumber = X86State::X86_TRAPNO_UD,
                .si_code = 2, ///< ILL_ILLOPN
              });
}

void OpDispatchBuilder::PermissionRestrictedOp(OpcodeArgs) {
  BreakOp(Op, FEXCore::IR::BreakDefinition {
                .ErrorRegister = 0,
                .Signal = SIGSEGV,
                .TrapNumber = X86State::X86_TRAPNO_GP,
                .si_code = 0x80,
              });
}

void OpDispatchBuilder::InvalidOp(OpcodeArgs) {
  BreakOp(Op, FEXCore::IR::BreakDefinition {
                .ErrorRegister = 0,
                .Signal = SIGILL,
                .TrapNumber = X86State::X86_TRAPNO_UD,
                .si_code = 2, ///< ILL_ILLOPN
              });
}

void OpDispatchBuilder::NoExecOrPartialOp(OpcodeArgs) {
  // Partial decoded or fully no-exec instruction.
  // Get the RIP inside the instruction where it failed to decode.
  // - Full no-exec will be the first byte.
  // - Partial will be the first byte that failed to decode.
  auto RelocatedPC = GetRelocatedPC(Op, 0);

  BreakOp(Op,
          FEXCore::IR::BreakDefinition {
            .ErrorRegister = X86State::X86_PF_PROT | X86State::X86_PF_USER | X86State::X86_PF_INSTR,
            .Signal = Core::FAULT_SIGSEGV,
            .TrapNumber = X86State::X86_TRAPNO_PF,
            .si_code = 2, // SEGV_ACCERR
          },
          RelocatedPC);
}

uint32_t OpDispatchBuilder::CountDeferredUses(Ref Node) const {
  uint32_t Count = 0;
  for (uint64_t Mask = RegCache.Cached & ~StaticRegisterMask(); Mask != 0; Mask &= Mask - 1) {
    Count += RegCache.Value[std::countr_zero(Mask)] == Node;
  }
  return Count;
}

bool OpDispatchBuilder::IsNonFaultingOp(IROps Op) {
  switch (Op) {
  // These have side effects, but only on registers, flags, the context and FEX's own bookkeeping. A caller that moves or removes register
  // accesses has to look at OP_STOREREGISTER itself.
  case OP_GUESTOPCODE:
  case OP_STOREREGISTER:
  case OP_STORECONTEXT:
  case OP_INLINECONSTANT:
  case OP_INVALIDATEFLAGS:
  case OP_STORENZCV:
  case OP_STOREAPFLG:
  case OP_APFLGFROMCOMPARE:
  case OP_STOREPF:
  case OP_STOREAF:
  case OP_ADDWITHFLAGS:
  case OP_SUBWITHFLAGS:
  case OP_ADCWITHFLAGS:
  case OP_ADCZEROWITHFLAGS:
  case OP_SBBWITHFLAGS:
  case OP_ANDWITHFLAGS:
  case OP_ANDNWITHFLAGS:
  case OP_ADDNZCV:
  case OP_SUBNZCV:
  case OP_SUBSHIFTNZCV:
  case OP_SUBEXTNZCV:
  case OP_ADCNZCV:
  case OP_SBBNZCV:
  case OP_TESTNZ:
  case OP_TESTZ:
  case OP_SHIFTFLAGS:
  case OP_ROTATEFLAGS:
  case OP_CARRYINVERT:
  case OP_AXFLAG:
  case OP_RMIFNZCV:
  case OP_SETSMALLNZV:
  case OP_CMPPAIRZ:
  case OP_CONDADDNZCV:
  case OP_CONDSUBNZCV: return true;
  default: return !IR::HasSideEffects(Op) && !IR::CanFault(Op);
  }
}

bool OpDispatchBuilder::OnlyNonFaultingOpsSince(Ref Start) {
  const Ref End = GetWriteCursor();
  constexpr uint32_t MaxNodes = 256;

  Ref Node = Start;
  for (uint32_t i = 0; Node != End; ++i) {
    if (i == MaxNodes || Node->Header.Next.IsInvalid()) {
      return false;
    }
    Node = UnwrapNode(Node->Header.Next);
    if (!IsNonFaultingOp(GetOpHeader(WrapNode(Node))->Op)) {
      return false;
    }
  }
  return true;
}

bool OpDispatchBuilder::IsXMMUntouchedSince(Ref Start, int XMM, Ref OwnStore, Ref OwnLoad) {
  if (!OnlyNonFaultingOpsSince(Start)) {
    return false;
  }

  const uint8_t PhysRaw = PhysicalRegister(RegClass::FPRFixed, XMM).Raw;
  for (Ref Node = Start; Node != GetWriteCursor();) {
    Node = UnwrapNode(Node->Header.Next);
    if (Node != OwnLoad && IsValueLoadRegister(WrapNode(Node), RegClass::FPR, XMM)) {
      return false;
    }
    if (Node != OwnStore && GetOpHeader(WrapNode(Node))->Op == OP_STOREREGISTER && Node->Reg == PhysRaw) {
      return false;
    }
  }
  return true;
}

void OpDispatchBuilder::RemoveIfUnused(Ref Node) {
  if (!IsUnused(Node)) {
    return;
  }
  if (const uint32_t XMM = GetLoadedXMM(Node); XMM != XMMValue::NoReg && RegCache.Value[FPR0Index + XMM] == Node) {
    DropCachedValue(FPR0Index + XMM);
  }
  ClearRegCacheDefReferences(Node);
  Remove(Node);
}

void OpDispatchBuilder::RemoveLoadIfUnused(Ref Node) {
  if (GetLoadedXMM(Node) != XMMValue::NoReg) {
    RemoveIfUnused(Node);
  }
}

void OpDispatchBuilder::RemoveLoadsIfUnused(Ref Node0, Ref Node1) {
  RemoveLoadIfUnused(Node0);
  if (Node1 != Node0) {
    RemoveLoadIfUnused(Node1);
  }
}

void OpDispatchBuilder::ClearRegCacheDefReferences(Ref Node) {
  uint64_t Mask = RegCache.LastDefValid;
  while (Mask != 0) {
    const uint32_t Idx = std::countr_zero(Mask);
    Mask &= Mask - 1;
    if (RegCache.LastDef[Idx] == Node) {
      RegCache.LastDef[Idx] = nullptr;
    }
    if (Idx <= GPR15Index) {
      if (RegCache.PrevDef[Idx] == Node) {
        RegCache.PrevDef[Idx] = nullptr;
      }
    } else if (Idx >= FPR0Index && Idx <= FPR15Index) {
      for (auto& Write : RegCache.XMMWrites[Idx - FPR0Index]) {
        if (Write.Def == Node) {
          Write.Def = nullptr;
        }
      }
    }
  }
}

#undef OpcodeArgs
} // namespace FEXCore::IR
