// SPDX-License-Identifier: MIT
/*
$info$
tags: frontend|x86-meta-blocks
desc: Extracts instruction & block meta info, frontend multiblock logic
$end_info$
*/

#include "Interface/Context/Context.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include "Interface/Core/LookupCache.h"
#include "Utils/crc32.h"

#include <array>
#include <algorithm>
#include <cstring>
#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/FaultSafeGuestRead.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/Telemetry.h>
#include <FEXCore/Utils/TypeDefines.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/fextl/set.h>

namespace FEXCore::Frontend {
#include "Interface/Core/VSyscall/VSyscall.inc"

using namespace FEXCore::X86Tables;

static uint32_t MapModRMToReg(uint8_t REX, uint8_t bits, bool HighBits, bool HasREX, bool HasXMM, bool HasMM, uint8_t InvalidOffset = 16) {
  using GPRArray = std::array<uint32_t, 16>;

  static constexpr GPRArray GPR8BitHighIndexes = {
    // Classical ordering?
    FEXCore::X86State::REG_RAX, FEXCore::X86State::REG_RCX, FEXCore::X86State::REG_RDX, FEXCore::X86State::REG_RBX,
    FEXCore::X86State::REG_RAX, FEXCore::X86State::REG_RCX, FEXCore::X86State::REG_RDX, FEXCore::X86State::REG_RBX,
    FEXCore::X86State::REG_R8,  FEXCore::X86State::REG_R9,  FEXCore::X86State::REG_R10, FEXCore::X86State::REG_R11,
    FEXCore::X86State::REG_R12, FEXCore::X86State::REG_R13, FEXCore::X86State::REG_R14, FEXCore::X86State::REG_R15,
  };

  uint8_t Offset = (REX << 3) | bits;

  if (Offset == InvalidOffset) {
    return FEXCore::X86State::REG_INVALID;
  }

  if (HasXMM) {
    return FEXCore::X86State::REG_XMM_0 + Offset;
  } else if (HasMM) {
    return FEXCore::X86State::REG_MM_0 + bits; // Ignore REX extension for MMX registers
  } else if (!(HighBits && !HasREX)) {
    return FEXCore::X86State::REG_RAX + Offset;
  }

  return GPR8BitHighIndexes[Offset];
}

static uint32_t MapVEXToReg(uint8_t vvvv, bool HasXMM) {
  if (HasXMM) {
    return FEXCore::X86State::REG_XMM_0 + vvvv;
  } else {
    return FEXCore::X86State::REG_RAX + vvvv;
  }
}

Decoder::Decoder(FEXCore::Core::InternalThreadState* Thread)
  : Thread {Thread}
  , CTX {static_cast<FEXCore::Context::ContextImpl*>(Thread->CTX)}
  , PoolObject {CTX->FrontendAllocator, sizeof(FEXCore::X86Tables::DecodedInst) * DefaultDecodedBufferSize} {

  FEX_CONFIG_OPT(ReducedPrecision, X87REDUCEDPRECISION);
  if (ReducedPrecision) {
    X87Table = &FEXCore::X86Tables::X87F64Ops;
  } else {
    X87Table = &FEXCore::X86Tables::X87F80Ops;
  }

  if (CTX->HostFeatures.SupportsAVX() && CTX->HostFeatures.SupportsSVE256()) {
    VEXTable = &FEXCore::X86Tables::VEXTableOps;
    VEXTableGroup = &FEXCore::X86Tables::VEXTableGroupOps;
  } else if (CTX->HostFeatures.SupportsAVX()) {
    VEXTable = &FEXCore::X86Tables::VEXTableOps_AVX128;
    VEXTableGroup = &FEXCore::X86Tables::VEXTableGroupOps_AVX128;
  }
}

inline int32_t Decoder::CheckRangeExecutable(uint64_t Address, uint64_t Size) {
  // This runs for every byte that gets decoded, and nearly all of them are inside of the range the previous byte was in.
  const bool InKnownRange = Address >= ExecutableRangeBase && Address < ExecutableRangeEnd && Size <= ExecutableRangeEnd - Address;
  if (InKnownRange && !HitNonExecutableRange && !Thread->CurrentFrame->State.Dr7) [[likely]] {
    HitInlineSMCCheckRange |= ExecutableRangeNeedsInlineSMCChecks;
    return Size;
  }

  return CheckRangeExecutableSlow(Address, Size);
}

int32_t Decoder::CheckRangeExecutableSlow(uint64_t Address, uint64_t Size) {
  // The instruction already hit a non-executable byte and is rolled back. Its later bytes stay non-executable even if
  // the frontend has learnt their range since, or the instruction would partially decode past a byte that faulted.
  if (HitNonExecutableRange) {
    return 0;
  }

  // Check for wraparound
  if (Address + Size < Address) {
    // Say that any bytes that wrapped around are unreadable
    return -(Address + Size);
  }

  if (Thread->CurrentFrame->State.Dr7) [[unlikely]] {
    // If Dr7 has anything enabled then check it.
    for (size_t i = 0; i < Core::CPUState::NUM_DEBUG_ADDRESSES; ++i) {
      if (Core::CPUState::IsInstructionBPEnabled(i, Thread->CurrentFrame->State.Dr7)) {
        size_t DrSize = Core::CPUState::BreakpointSize(i, Thread->CurrentFrame->State.Dr7);
        if (Address >= Thread->CurrentFrame->State.Dr[i] && (Address + Size - 1) < (Thread->CurrentFrame->State.Dr[i] + DrSize)) {
          HitBreakpoint = i;
          return false;
        }
      }
    }
  }

  uint64_t RemainingSize = Size;
  while (Address < ExecutableRangeBase || Address + RemainingSize > ExecutableRangeEnd) {
    auto RangeInfo = CTX->SyscallHandler->QueryGuestExecutableRange(Thread, Address);
    ExecutableRangeBase = RangeInfo.Base;
    ExecutableRangeEnd = RangeInfo.Base + RangeInfo.Size;
    ExecutableRangeWritable = RangeInfo.Writable;
    ExecutableRangeNeedsInlineSMCChecks = RangeInfo.NeedsInlineSMCChecks;

    if (RangeInfo.Size == 0) {
      // Return the number of bytes that couldn't be decoded.
      return -(Size - RemainingSize);
    }

    uint64_t RangeRemainingSize = ExecutableRangeEnd - Address;
    if (RemainingSize > RangeRemainingSize) {
      HitInlineSMCCheckRange |= ExecutableRangeNeedsInlineSMCChecks;
      RemainingSize -= RangeRemainingSize;
      Address += RangeRemainingSize;
    }
  }

  HitInlineSMCCheckRange |= ExecutableRangeNeedsInlineSMCChecks;
  // Say all bytes are readable.
  return Size;
}

bool Decoder::FetchInstruction() {
  constexpr uint64_t FetchSize = 16;
  static_assert(FetchSize > MAX_INST_SIZE && FetchSize <= sizeof(Instruction));

  // The checks of CheckRangeExecutable, for all bytes at once. The bytes after the instruction must not have an effect, so all of them
  // need to be in the page of the first byte, which gets read in any case.
  const uint64_t Address = reinterpret_cast<uint64_t>(InstStream.InstStream);
  const bool InKnownRange = Address >= ExecutableRangeBase && Address < ExecutableRangeEnd && FetchSize <= ExecutableRangeEnd - Address;
  const bool InOnePage = (Address & ~FEXCore::Utils::FEX_PAGE_MASK) <= FEXCore::Utils::FEX_PAGE_SIZE - FetchSize;
  return InKnownRange && InOnePage && !Thread->CurrentFrame->State.Dr7 &&
         FEXCore::FaultSafeGuestRead::CopyGuest16Bytes(Instruction.data(), InstStream.AdjustedInstStream);
}

uint8_t Decoder::ReadByte() {
  std::optional<uint8_t> Byte = PeekByte(0);
  if (!Byte || InstructionSize == MAX_INST_SIZE) {
    HitNonExecutableRange = true;
    // Pretend we read 0, the main decode loop will see HitNonExecutableRange and rollback the instruction.
    return 0;
  }

  Instruction[InstructionSize] = *Byte;
  InstructionSize++;
  return *Byte;
}

std::optional<uint8_t> Decoder::PeekByte(uint8_t Offset) {
  uint64_t ByteAddress = reinterpret_cast<uint64_t>(InstStream.InstStream + InstructionSize + Offset);
  if (CheckRangeExecutable(ByteAddress, 1) == 1) {
    const int32_t Byte = FEXCore::FaultSafeGuestRead::ReadGuestByte(&InstStream.AdjustedInstStream[InstructionSize + Offset]);
    if (Byte < 0) [[unlikely]] {
      ExecutableRangeBase = 0;
      ExecutableRangeEnd = 0;
      return std::nullopt;
    }
    return static_cast<uint8_t>(Byte);
  } else {
    return std::nullopt;
  }
}

std::pair<uint64_t, bool> Decoder::ReadData(uint8_t Size) {
  LOGMAN_THROW_A_FMT(Size != 0 && Size <= sizeof(uint64_t), "Unknown data size to read");

  uint64_t Res = 0;
  uint64_t Address = reinterpret_cast<uint64_t>(InstStream.InstStream + InstructionSize);
  LastFieldReadOffset = (uint8_t)InstructionSize;
  LastFieldReadSize = Size;
  auto ReadableSize = CheckRangeExecutable(Address, Size);
  size_t BytesRead = static_cast<size_t>(std::abs(ReadableSize));
  if (ReadableSize == Size) {
    const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(&Res, &InstStream.AdjustedInstStream[InstructionSize], Size);
    if (Copied != Size) [[unlikely]] {
      ExecutableRangeBase = 0;
      ExecutableRangeEnd = 0;
      ReadableSize = -static_cast<int32_t>(Copied);
      BytesRead = Copied;
      if (Copied > 0 && InstructionSize < MAX_INST_SIZE) {
        std::memcpy(&Instruction[InstructionSize], &Res, std::min<size_t>(Copied, MAX_INST_SIZE - InstructionSize));
      }
      Res = 0;
    } else if (InstructionSize < MAX_INST_SIZE) {
      std::memcpy(&Instruction[InstructionSize], &Res, std::min<size_t>(Size, MAX_INST_SIZE - InstructionSize));
    }
  } else if (BytesRead > 0 && Address + Size >= Address && InstructionSize < MAX_INST_SIZE) {
    // Copy the readable prefix into Instruction so InstCRC on PARTIAL_DECODE_INST matches the
    // bytes validated by _ValidateCode, without double-reading live memory.
    const size_t CopySize = std::min<size_t>({BytesRead, static_cast<size_t>(Size), MAX_INST_SIZE - InstructionSize});
    const size_t Copied =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(&Instruction[InstructionSize], &InstStream.AdjustedInstStream[InstructionSize], CopySize);
    if (Copied != CopySize) [[unlikely]] {
      ExecutableRangeBase = 0;
      ExecutableRangeEnd = 0;
      ReadableSize = -static_cast<int32_t>(Copied);
      BytesRead = Copied;
    }
  }

  // Skip the number of decoded bytes regardless to get instruction size.
  // Even partially decoded instruction.
  SkipBytes(BytesRead);

  if (ReadableSize != Size) {
    // Res stays 0: see PeekByte, this specific case may cause some executable memory to read as 0
    // but it doesn't matter as the entire instruction will be rolled back anyway.
    HitNonExecutableRange = true;
  }

  if (Relocations) {
    uint32_t SectionOffset = static_cast<uint32_t>(Address - SectionMinAddress);
    if (auto It = Relocations->find(SectionOffset); It != Relocations->end()) {
      if (It->second == GuestRelocationType::Rel32 && Size == 4) {
        return {static_cast<int64_t>(static_cast<int32_t>(Res) - static_cast<int32_t>(EntryPoint)), true};
      } else if (It->second == GuestRelocationType::Rel64 && Size == 8) {
        return {static_cast<int64_t>(Res) - static_cast<int64_t>(EntryPoint), true};
      } else {
        HitBadRelocation = true;
        Res = 0;
      }
    }
  }

  return {Res, false};
}

void Decoder::DecodeModRM_16(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM) {
  // 16bit modrm behaves similar to SIB but encoded directly in modrm
  // mod != 0b11 case
  // RM    | Result
  // ===============
  // 0b000 | [BX + SI]
  // 0b001 | [BX + DI]
  // 0b010 | [BP + SI]
  // 0b011 | [BP + DI]
  // 0b100 | [SI]
  // 0b101 | [DI]
  // 0b110 | {[BP], disp16}
  // 0b111 | [BX]
  // if mod = 0b00
  //    0b110 = disp16
  // if mod = 0b01
  //    All encodings gain 8bit displacement
  //    0b110 = [BP] + disp8
  // if mod = 0b10
  //    All encodings gain 16bit displacement
  //    0b110 = [BP] + disp16
  uint32_t Literal {};
  uint8_t DisplacementSize {};
  if ((ModRM.mod == 0 && ModRM.rm == 0b110) || ModRM.mod == 0b10) {
    DisplacementSize = 2;
  } else if (ModRM.mod == 0b01) {
    DisplacementSize = 1;
  }
  if (DisplacementSize) {
    bool IsRelocation = false;
    std::tie(Literal, IsRelocation) = ReadData(DisplacementSize);
    LOGMAN_THROW_A_FMT(!IsRelocation, "1/2 byte relocations unsupported");
    if (DisplacementSize == 1) {
      Literal = static_cast<int8_t>(Literal);
    }
  }

  Operand->Type = DecodedOperand::OpType::SIB;
  Operand->Data.SIB.Scale = 1;
  Operand->Data.SIB.Offset = Literal;
  Operand->Data.SIB.PatchableDisp = false;

  // Only called when ModRM.mod != 0b11
  struct Encodings {
    uint8_t Base;
    uint8_t Index;
  };
  constexpr static std::array<Encodings, 24> Lookup = {{
    // Mod = 0b00
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RSI},
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RDI},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_RSI},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_RDI},
    {FEXCore::X86State::REG_RSI, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RDI, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_INVALID, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_INVALID},
    // Mod = 0b01
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RSI},
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RDI},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_RSI},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_RDI},
    {FEXCore::X86State::REG_RSI, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RDI, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_INVALID},
    // Mod = 0b10
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RSI},
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_RDI},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_RSI},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_RDI},
    {FEXCore::X86State::REG_RSI, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RDI, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RBP, FEXCore::X86State::REG_INVALID},
    {FEXCore::X86State::REG_RBX, FEXCore::X86State::REG_INVALID},
  }};

  uint8_t LookupIndex = ModRM.mod << 3 | ModRM.rm;
  auto it = Lookup[LookupIndex];
  Operand->Data.SIB.Base = it.Base;
  Operand->Data.SIB.Index = it.Index;
}

void Decoder::DecodeModRM_64(X86Tables::DecodedOperand* Operand, X86Tables::ModRMDecoded ModRM) {
  uint8_t Displacement {};
  // Do we have an offset?
  if (ModRM.mod == 0b01) {
    Displacement = 1;
  } else if (ModRM.mod == 0b10) {
    Displacement = 4;
  } else if (ModRM.mod == 0 && ModRM.rm == 0b101) {
    Displacement = 4;
  }

  // Calculate SIB
  bool HasSIB = ((ModRM.mod != 0b11) && (ModRM.rm == 0b100));

  if (HasSIB) {
    FEXCore::X86Tables::SIBDecoded SIB;
    if (DecodeInst->Flags & DecodeFlags::FLAG_DECODED_SIB) {
      SIB.Hex = DecodeInst->SIB;
    } else {
      // Haven't yet grabbed SIB, pull it now
      DecodeInst->SIB = ReadByte();
      SIB.Hex = DecodeInst->SIB;
      DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_SIB;
    }

    // If the SIB base is 0b101, aka BP or R13 then we have a 32bit displacement
    if (ModRM.mod == 0b00 && ModRM.rm == 0b100 && SIB.base == 0b101) {
      Displacement = 4;
    }

    // SIB
    Operand->Type = DecodedOperand::OpType::SIB;
    Operand->Data.SIB.Scale = 1 << SIB.scale;
    Operand->Data.SIB.PatchableDisp = false;

    // The invalid encoding types are described at Table 1-12. "promoted nsigned is always non-zero"
    {
      // If we have a VSIB byte (as opposed to SIB), then the index register is a vector.
      // DecodeInst->TableInfo may be null in the case of 3DNow! ModRM decoding.
      const bool IsIndexVector = DecodeInst->TableInfo && (DecodeInst->TableInfo->Flags & InstFlags::FLAGS_VEX_VSIB) != 0;
      uint8_t InvalidSIBIndex = 0b100; ///< SIB Index where there is no register encoding.
      if (IsIndexVector) {
        DecodeInst->Flags |= X86Tables::DecodeFlags::FLAG_VSIB_BYTE;
        InvalidSIBIndex = ~0; ///< No Invalid SIB Index with Index Vectors.
      }

      const uint8_t IndexREX = (DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_X) != 0 ? 1 : 0;
      const uint8_t BaseREX = (DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B) != 0 ? 1 : 0;

      Operand->Data.SIB.Index = MapModRMToReg(IndexREX, SIB.index, false, false, IsIndexVector, false, InvalidSIBIndex);
      // With mod = 0, base = 0b101 means that there is no base register, only an index and a 32-bit displacement.
      // The CPU doesn't decode REX.B or VEX.B for that, so it isn't R13 either. See "Special Cases of REX Encodings" in the SDM.
      Operand->Data.SIB.Base =
        ModRM.mod == 0 && SIB.base == 0b101 ? FEXCore::X86State::REG_INVALID : MapModRMToReg(BaseREX, SIB.base, false, false, false, false);
    }

    LOGMAN_THROW_A_FMT(Displacement <= 4, "Number of bytes should be <= 4 for literal src");

    if (Displacement) {
      auto [Literal, IsRelocation] = ReadData(Displacement);
      if (IsRelocation) {
        Operand->Type = DecodedOperand::OpType::SIBRelocation;
      }
      if (Displacement == 1) {
        Literal = static_cast<int8_t>(Literal);
      }
      Operand->Data.SIB.Offset = Literal;
    }
  } else if (ModRM.mod == 0) {
    // Explained in Table 1-14. "Operand Addressing Using ModRM and SIB Bytes"
    if (ModRM.rm == 0b101) {
      // 32bit Displacement
      auto [Literal, IsRelocation] = ReadData(4);
      Operand->Type = IsRelocation ? DecodedOperand::OpType::RIPRelativeRelocation : DecodedOperand::OpType::RIPRelative;
      Operand->Data.RIPLiteral.Value = Literal;
      Operand->Data.RIPLiteral.PatchableDisp = false;
    } else {
      // Register-direct addressing
      Operand->Type = DecodedOperand::OpType::GPRDirect;
      Operand->Data.GPR.GPR = MapModRMToReg(DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B ? 1 : 0, ModRM.rm, false, false, false, false);
    }
  } else {
    uint8_t DisplacementSize = ModRM.mod == 1 ? 1 : 4;
    auto [Literal, IsRelocation] = ReadData(DisplacementSize);
    if (DisplacementSize == 1) {
      Literal = static_cast<int8_t>(Literal);
    }

    Operand->Type = IsRelocation ? DecodedOperand::OpType::GPRIndirectRelocation : DecodedOperand::OpType::GPRIndirect;
    Operand->Data.GPRIndirect.GPR = MapModRMToReg(DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B ? 1 : 0, ModRM.rm, false, false, false, false);
    Operand->Data.GPRIndirect.Displacement = Literal;
    Operand->Data.GPRIndirect.PatchableDisp = false;
  }
}

Decoder::DecodedBlockStatus Decoder::NormalOp(const FEXCore::X86Tables::X86InstInfo* Info, uint16_t Op, DecodedHeader Options) {
  if (Info->Type == FEXCore::X86Tables::TYPE_ARCH_DISPATCHER) [[unlikely]] {
    // Dispatcher Op.
    // TODO: Move this in to `NormalOpHeader`, Dispatch tables have a bug currently where some subtables don't inherit flags correctly.
    // Can be seen by running FEX asm tests if this is removed.
    return NormalOp(&Info->OpcodeDispatcher.Indirect[BlockInfo.Is64BitMode ? 1 : 0], Op);
  }

  DecodeInst->OP = Op;
  DecodeInst->TableInfo = Info;

  if (Info->Type == FEXCore::X86Tables::TYPE_UNKNOWN) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (Info->Type == FEXCore::X86Tables::TYPE_INVALID) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (Info->Type == FEXCore::X86Tables::TYPE_UNIMPLEMENTED) {
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  if (!(Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SUPPORTS_LOCK) && (DecodeInst->Flags & DecodeFlags::FLAG_LOCK)) {
    // Instruction has lock prefix but doesn't support lock.
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  LOGMAN_THROW_A_FMT(!(Info->Type >= FEXCore::X86Tables::TYPE_GROUP_1 && Info->Type <= FEXCore::X86Tables::TYPE_GROUP_P), "Group Ops "
                                                                                                                          "should have "
                                                                                                                          "been decoded "
                                                                                                                          "before this!");

  uint8_t DestSize {};
  const bool HasWideningDisplacement =
    (FEXCore::X86Tables::DecodeFlags::GetOpAddr(DecodeInst->Flags, 0) & FEXCore::X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST) != 0 ||
    (Options.w && BlockInfo.Is64BitMode);
  const bool HasNarrowingDisplacement =
    (FEXCore::X86Tables::DecodeFlags::GetOpAddr(DecodeInst->Flags, 0) & FEXCore::X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST) != 0;

  const bool HasXMMFlags = (Info->Flags & InstFlags::FLAGS_XMM_FLAGS) != 0;
  bool HasXMMSrc =
    HasXMMFlags && !HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_SRC_GPR) && !HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_MMX_SRC);
  bool HasXMMDst =
    HasXMMFlags && !HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_DST_GPR) && !HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_MMX_DST);
  bool HasMMSrc =
    HasXMMFlags && !HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_SRC_GPR) && HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_MMX_SRC);
  bool HasMMDst =
    HasXMMFlags && !HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_DST_GPR) && HAS_XMM_SUBFLAG(Info->Flags, InstFlags::FLAGS_SF_MMX_DST);

  // Is ModRM present via explicit instruction encoded or REX?
  const bool HasMODRM = !!(Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_MODRM);

  const bool HasREX = !!(DecodeInst->Flags & DecodeFlags::FLAG_REX_PREFIX);
  const bool Has16BitAddressing = !BlockInfo.Is64BitMode && DecodeInst->Flags & DecodeFlags::FLAG_ADDRESS_SIZE;

  if (Options.w && (Info->Flags & InstFlags::FLAGS_REX_W_0)) {
    return DecodedBlockStatus::INVALID_INST;
  } else if (!Options.w && (Info->Flags & InstFlags::FLAGS_REX_W_1)) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (Options.L && (Info->Flags & InstFlags::FLAGS_VEX_L_0)) {
    return DecodedBlockStatus::INVALID_INST;
  } else if (!Options.L && (Info->Flags & InstFlags::FLAGS_VEX_L_1)) {
    return DecodedBlockStatus::INVALID_INST;
  }

  const bool UseVEXL = Options.L && !(Info->Flags & InstFlags::FLAGS_VEX_L_IGNORE);

  // This is used for ModRM register modification
  // For both modrm.reg and modrm.rm(when mod == 0b11) when value is >= 0b100
  // then it changes from expected registers to the high 8bits of the lower registers
  // Bit annoying to support
  // In the case of no modrm (REX in byte situation) then it is unaffected
  bool Is8BitSrc {};
  bool Is8BitDest {};

  // If we require ModRM and haven't decoded it yet, do it now
  // Some instructions have to read modrm upfront, others do it later
  if (HasMODRM && !(DecodeInst->Flags & DecodeFlags::FLAG_DECODED_MODRM)) {
    DecodeInst->ModRM = ReadByte();
    DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_MODRM;
  }

  // New instruction size decoding
  {
    // Decode destinations first
    const auto DstSizeFlag = FEXCore::X86Tables::InstFlags::GetSizeDstFlags(Info->Flags);
    const auto SrcSizeFlag = FEXCore::X86Tables::InstFlags::GetSizeSrcFlags(Info->Flags);

    if (DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_8BIT) {
      DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_8BIT);
      DestSize = 1;
      Is8BitDest = true;
    } else if (DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_16BIT) {
      DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_16BIT);
      DestSize = 2;
    } else if (DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_128BIT) {
      if (UseVEXL) {
        DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_256BIT);
        DestSize = 32;
      } else {
        DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_128BIT);
        DestSize = 16;
      }
    } else if (DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_256BIT) {
      DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_256BIT);
      DestSize = 32;
    } else if (HasNarrowingDisplacement &&
               (DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_DEF || DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_64BITDEF)) {
      // See table 1-2. Operand-Size Overrides for this decoding
      // If the default operating mode is 32bit and we have the operand size flag then the operating size drops to 16bit
      DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_16BIT);
      DestSize = 2;
    } else if ((HasXMMDst || HasMMDst || BlockInfo.Is64BitMode) && (HasWideningDisplacement || DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_64BIT ||
                                                                    DstSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_64BITDEF)) {
      DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_64BIT);
      DestSize = 8;
    } else {
      DecodeInst->Flags |= DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_32BIT);
      DestSize = 4;
    }

    // Decode sources
    if (SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_8BIT) {
      DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_8BIT);
      Is8BitSrc = true;
    } else if (SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_16BIT) {
      DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_16BIT);
    } else if (SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_128BIT) {
      if (UseVEXL) {
        DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_256BIT);
      } else {
        DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_128BIT);
      }
    } else if (SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_256BIT) {
      DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_256BIT);
    } else if (HasNarrowingDisplacement &&
               (SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_DEF || SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_64BITDEF)) {
      // See table 1-2. Operand-Size Overrides for this decoding
      // If the default operating mode is 32bit and we have the operand size flag then the operating size drops to 16bit
      DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_16BIT);
    } else if ((HasXMMSrc || HasMMSrc || BlockInfo.Is64BitMode) && (HasWideningDisplacement || SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_64BIT ||
                                                                    SrcSizeFlag == FEXCore::X86Tables::InstFlags::SIZE_64BITDEF)) {
      DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_64BIT);
    } else {
      DecodeInst->Flags |= DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_32BIT);
    }
  }

  auto* CurrentDest = &DecodeInst->Dest;

  if (HAS_NON_XMM_SUBFLAG(Info->Flags, FEXCore::X86Tables::InstFlags::FLAGS_SF_REX_IN_BYTE)) {
    LOGMAN_THROW_A_FMT(!HasMODRM, "This instruction shouldn't have ModRM!");

    // If the REX is in the byte that means the lower nibble of the OP contains the destination GPR
    // This also means that the destination is always a GPR on these ones
    // ADDITIONALLY:
    // If there is a REX prefix then that allows extended GPR usage
    CurrentDest->Type = DecodedOperand::OpType::GPR;
    DecodeInst->Dest.Data.GPR.HighBits = (Is8BitDest && !HasREX && (Op & 0b111) >= 0b100);
    CurrentDest->Data.GPR.GPR =
      MapModRMToReg(DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B ? 1 : 0, Op & 0b111, Is8BitDest, HasREX, false, false);

    if (CurrentDest->Data.GPR.GPR == FEXCore::X86State::REG_INVALID) {
      return DecodedBlockStatus::INVALID_INST;
    }
  }

  uint8_t Bytes = Info->MoreBytes;

  if ((Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_DISPLACE_SIZE_MUL_2) && HasWideningDisplacement) {
    Bytes <<= 1;
  }
  if ((Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_DISPLACE_SIZE_DIV_2) && HasNarrowingDisplacement) {
    Bytes >>= 1;
  }

  if ((Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_MEM_OFFSET) && (DecodeInst->Flags & DecodeFlags::FLAG_ADDRESS_SIZE)) {
    // If we have a memory offset and have the address size override then divide it just like narrowing displacement
    Bytes >>= 1;
  }

  auto ModRMOperand = [&](FEXCore::X86Tables::DecodedOperand& GPR, FEXCore::X86Tables::DecodedOperand& NonGPR, bool HasXMMGPR,
                          bool HasXMMNonGPR, bool HasMMGPR, bool HasMMNonGPR, bool GPR8Bit, bool NonGPR8Bit) {
    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;

    if (ModRM.reg != 0b000 && (Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SF_MOD_ZERO_REG)) {
      return false;
    }

    if (ModRM.mod == 0b11 && (Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SF_MOD_MEM_ONLY)) {
      return false;
    }

    if (ModRM.mod != 0b11 && (Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SF_MOD_REG_ONLY)) {
      return false;
    }

    // Decode the GPR source first
    GPR.Type = DecodedOperand::OpType::GPR;
    GPR.Data.GPR.HighBits = (GPR8Bit && ModRM.reg >= 0b100 && !HasREX);
    GPR.Data.GPR.GPR = MapModRMToReg(DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_R ? 1 : 0, ModRM.reg, GPR8Bit, HasREX, HasXMMGPR, HasMMGPR);

    if (GPR.Data.GPR.GPR == FEXCore::X86State::REG_INVALID) {
      return false;
    }

    // ModRM.mod == 0b11 == Register
    // ModRM.Mod != 0b11 == Register-direct addressing
    if (ModRM.mod == 0b11) {
      NonGPR.Type = DecodedOperand::OpType::GPR;
      NonGPR.Data.GPR.HighBits = (NonGPR8Bit && ModRM.rm >= 0b100 && !HasREX);
      NonGPR.Data.GPR.GPR =
        MapModRMToReg(DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B ? 1 : 0, ModRM.rm, NonGPR8Bit, HasREX, HasXMMNonGPR, HasMMNonGPR);
      if (NonGPR.Data.GPR.GPR == FEXCore::X86State::REG_INVALID) {
        return false;
      }
    } else {
      // Only decode if we haven't pre-decoded
      if (NonGPR.IsNone()) {
        auto Disp = DecodeModRMs_Disp[Has16BitAddressing];
        (this->*Disp)(&NonGPR, ModRM);
      }
    }

    return true;
  };

  size_t CurrentSrc = 0;

  const auto VEXOperand = Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_VEX_SRC_MASK;
  if (VEXOperand == FEXCore::X86Tables::InstFlags::FLAGS_VEX_NO_OPERAND && Options.vvvv) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (VEXOperand == FEXCore::X86Tables::InstFlags::FLAGS_VEX_1ST_SRC) {
    DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::GPR;
    DecodeInst->Src[CurrentSrc].Data.GPR.HighBits = false;

    // If we have XMM flags at all, then SRC 1 cannot be a GPR. The only case where
    // this is possible is with BMI1 and BMI2 instructions (which are all GPR-based
    // and don't use XMM flags)
    DecodeInst->Src[CurrentSrc].Data.GPR.GPR = MapVEXToReg(Options.vvvv, HasXMMFlags);

    ++CurrentSrc;
  }

  if (Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_MODRM) {
    if (Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SF_MOD_DST) {
      if (!ModRMOperand(DecodeInst->Src[CurrentSrc], DecodeInst->Dest, HasXMMSrc, HasXMMDst, HasMMSrc, HasMMDst, Is8BitSrc, Is8BitDest)) {
        return DecodedBlockStatus::INVALID_INST;
      }
    } else {
      if (!ModRMOperand(DecodeInst->Dest, DecodeInst->Src[CurrentSrc], HasXMMDst, HasXMMSrc, HasMMDst, HasMMSrc, Is8BitDest, Is8BitSrc)) {
        return DecodedBlockStatus::INVALID_INST;
      }
    }
    ++CurrentSrc;
  }

  if (VEXOperand == FEXCore::X86Tables::InstFlags::FLAGS_VEX_2ND_SRC) {
    DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::GPR;
    DecodeInst->Src[CurrentSrc].Data.GPR.HighBits = false;
    DecodeInst->Src[CurrentSrc].Data.GPR.GPR = MapVEXToReg(Options.vvvv, HasXMMSrc);
    ++CurrentSrc;
  }

  if (VEXOperand == FEXCore::X86Tables::InstFlags::FLAGS_VEX_DST) {
    CurrentDest->Type = DecodedOperand::OpType::GPR;
    CurrentDest->Data.GPR.HighBits = false;
    CurrentDest->Data.GPR.GPR = MapVEXToReg(Options.vvvv, HasXMMDst);
  }

  if (Bytes <= 8 && Bytes > 0) {
    auto [Literal, IsRelocation] = ReadData(Bytes);
    if (IsRelocation) {
      DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::LiteralRelocation;
      DecodeInst->Src[CurrentSrc].Data.LiteralRelocation.EntrypointOffset = Literal;
    } else {
      DecodeInst->Src[CurrentSrc].Data.Literal.Size = Bytes;

      if ((Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SRC_SEXT) ||
          (DecodeFlags::GetSizeDstFlags(DecodeInst->Flags) == DecodeFlags::SIZE_64BIT &&
           Info->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SRC_SEXT64BIT)) {
        if (Bytes == 1) {
          Literal = static_cast<int8_t>(Literal);
        } else if (Bytes == 2) {
          Literal = static_cast<int16_t>(Literal);
        } else {
          Literal = static_cast<int32_t>(Literal);
        }
        DecodeInst->Src[CurrentSrc].Data.Literal.Size = DestSize;
      }

      DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::Literal;
      DecodeInst->Src[CurrentSrc].Data.Literal.Value = Literal;
    }

    Bytes = 0;
  } else {
    // All real x86 instructions have byte sizes that are 8-bytes or less.
    // Thunk instruction has an additional 32-byte SHA256 payload that needs to be accounted for.
    InstructionSize += Bytes;
    Bytes = 0;
  }

  if ((DecodeInst->Flags & DecodeFlags::FLAG_LOCK) && DecodeInst->Dest.IsGPR()) {
    // Instruction has lock prefix, but the destination isn't memory, this is invalid.
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  LOGMAN_THROW_A_FMT(Bytes == 0, "Inst at 0x{:x}: 0x{:04x} '{}' Had an instruction of size {} with {} remaining", DecodeInst->PC,
                     DecodeInst->OP, DecodeInst->TableInfo->Name ?: "UND", InstructionSize, Bytes);
  DecodeInst->InstSize = InstructionSize;
  DecodeInst->ValidateSize = InstructionSize;
  if (InstructionSize <= MAX_INST_SIZE) {
    DecodeInst->InstCRC = FEXCore::Utils::crc32(Instruction.data(), InstructionSize);
  } else {
    DecodeInst->InstCRC = 0;
  }
  return DecodedBlockStatus::SUCCESS;
}

Decoder::DecodedBlockStatus Decoder::NormalOpHeader(const FEXCore::X86Tables::X86InstInfo* Info, uint16_t Op) {
  DecodeInst->OPRaw = DecodeInst->OP = Op;
  DecodeInst->TableInfo = Info;

  if (Info->Type == FEXCore::X86Tables::TYPE_UNKNOWN) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (Info->Type == FEXCore::X86Tables::TYPE_INVALID) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (Info->Type == FEXCore::X86Tables::TYPE_UNIMPLEMENTED) {
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  LOGMAN_THROW_A_FMT(Info->Type != FEXCore::X86Tables::TYPE_REX_PREFIX, "REX PREFIX should have been decoded before this!");

  // A normal instruction is the most likely.
  if (Info->Type == FEXCore::X86Tables::TYPE_INST) [[likely]] {
    return NormalOp(Info, Op);
  } else if (Info->Type == FEXCore::X86Tables::TYPE_ARCH_DISPATCHER) [[unlikely]] {
    // Dispatcher Op.
    return NormalOp(&Info->OpcodeDispatcher.Indirect[BlockInfo.Is64BitMode ? 1 : 0], Op);
  } else if (Info->Type >= FEXCore::X86Tables::TYPE_GROUP_1 && Info->Type <= FEXCore::X86Tables::TYPE_GROUP_11) {
    uint8_t ModRMByte = ReadByte();
    DecodeInst->ModRM = ModRMByte;
    DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_MODRM;

    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;

#define OPD(group, prefix, Reg) (((group - FEXCore::X86Tables::TYPE_GROUP_1) << 6) | (prefix) << 3 | (Reg))
    Op = OPD(Info->Type, Info->MoreBytes, ModRM.reg);
    return NormalOp(&PrimaryInstGroupOps[Op], Op);
#undef OPD
  } else if (Info->Type >= FEXCore::X86Tables::TYPE_GROUP_6 && Info->Type <= FEXCore::X86Tables::TYPE_GROUP_P) {
#define OPD(group, prefix, Reg) (((group - FEXCore::X86Tables::TYPE_GROUP_6) << 5) | (prefix) << 3 | (Reg))
    constexpr uint16_t PF_NONE = 0;
    constexpr uint16_t PF_F3 = 1;
    constexpr uint16_t PF_66 = 2;
    constexpr uint16_t PF_F2 = 3;

    uint16_t PrefixType = PF_NONE;
    if (LastEscapePrefix == 0xF3) {
      PrefixType = PF_F3;
    } else if (LastEscapePrefix == 0xF2) {
      PrefixType = PF_F2;
    } else if (LastEscapePrefix == 0x66) {
      PrefixType = PF_66;
    }

    // We have ModRM
    uint8_t ModRMByte = ReadByte();
    DecodeInst->ModRM = ModRMByte;
    DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_MODRM;

    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;

    uint16_t LocalOp = OPD(Info->Type, PrefixType, ModRM.reg);
    const FEXCore::X86Tables::X86InstInfo* LocalInfo = &SecondInstGroupOps[LocalOp];
#undef OPD
    if (LocalInfo->Type == FEXCore::X86Tables::TYPE_SECOND_GROUP_MODRM && ModRM.mod == 0b11) {
      // Everything in this group is privileged instructions aside from XGETBV
      constexpr std::array<uint8_t, 8> RegToField = {
        255, 0, 1, 2, 255, 3, 255, 4,
      };
      uint8_t Field = RegToField[ModRM.reg];
      if (Field == 255) {
        return DecodedBlockStatus::INVALID_INST;
      }

      LocalOp = (Field << 3) | ModRM.rm;
      return NormalOp(&SecondModRMTableOps[LocalOp], LocalOp);
    } else if (LocalInfo->Type == FEXCore::X86Tables::TYPE_SECOND_GROUP_MODRM && ModRM.reg == 5) {
      // Special case 0x0F 0x01 /5 group as they are currently all reserved.
      return DecodedBlockStatus::UNIMPLEMENTED_INST;
    } else {
      return NormalOp(&SecondInstGroupOps[LocalOp], LocalOp);
    }
  } else if (Info->Type == FEXCore::X86Tables::TYPE_X87_TABLE_PREFIX) {
    // We have ModRM
    uint8_t ModRMByte = ReadByte();
    DecodeInst->ModRM = ModRMByte;
    DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_MODRM;

    uint16_t X87Op = ((Op - 0xD8) << 8) | ModRMByte;
    return NormalOp(&(*X87Table)[X87Op], X87Op);
  } else if (Info->Type == FEXCore::X86Tables::TYPE_VEX_TABLE_PREFIX) {
    if (!VEXTable) {
      // AVX not enabled.
      return DecodedBlockStatus::INVALID_INST;
    }

    uint16_t map_select = 1;
    uint16_t pp = 0;
    const uint8_t Byte1 = ReadByte();
    DecodedHeader options {};

    if ((Byte1 & 0b10000000) == 0) {
      if (!BlockInfo.Is64BitMode) {
        return DecodedBlockStatus::INVALID_INST;
      }

      DecodeInst->Flags |= DecodeFlags::FLAG_REX_XGPR_R;
    }

    if (Op == 0xC5) { // Two byte VEX
      pp = Byte1 & 0b11;
      const uint8_t vvvv = ((Byte1 & 0b01111000) >> 3);
      if (!BlockInfo.Is64BitMode && vvvv <= 0b0111) {
        // Invalid on 32-bit, can't use the high registers.
        return DecodedBlockStatus::INVALID_INST;
      }
      options.vvvv = 15 - vvvv;
      options.L = (Byte1 & 0b100) != 0;
    } else { // 0xC4 = Three byte VEX
      const uint8_t Byte2 = ReadByte();
      pp = Byte2 & 0b11;
      map_select = Byte1 & 0b11111;
      const uint8_t vvvv = ((Byte2 & 0b01111000) >> 3);
      if (!BlockInfo.Is64BitMode && vvvv <= 0b0111) {
        // Invalid on 32-bit, can't use the high registers.
        return DecodedBlockStatus::INVALID_INST;
      }
      options.vvvv = 15 - vvvv;
      options.w = (Byte2 & 0b10000000) != 0;
      options.L = (Byte2 & 0b100) != 0;
      if ((Byte1 & 0b01000000) == 0) {
        if (!BlockInfo.Is64BitMode) {
          return DecodedBlockStatus::INVALID_INST;
        }
        DecodeInst->Flags |= DecodeFlags::FLAG_REX_XGPR_X;
      }
      if (BlockInfo.Is64BitMode && (Byte1 & 0b00100000) == 0) {
        DecodeInst->Flags |= DecodeFlags::FLAG_REX_XGPR_B;
      }
      if (options.w) {
        DecodeInst->Flags |= DecodeFlags::FLAG_OPTION_AVX_W;
      }
      if (!(map_select >= 1 && map_select <= 3)) {
        return DecodedBlockStatus::INVALID_INST;
      }
    }

    uint16_t VEXOp = ReadByte();
#define OPD(map_select, pp, opcode) (((map_select - 1) << 10) | (pp << 8) | (opcode))
    Op = OPD(map_select, pp, VEXOp);
#undef OPD

    const FEXCore::X86Tables::X86InstInfo* LocalInfo = &(*VEXTable)[Op];

    if (LocalInfo->Type >= FEXCore::X86Tables::TYPE_VEX_GROUP_12 && LocalInfo->Type <= FEXCore::X86Tables::TYPE_VEX_GROUP_17) {
      // We have ModRM
      uint8_t ModRMByte = ReadByte();
      DecodeInst->ModRM = ModRMByte;
      DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_MODRM;

      FEXCore::X86Tables::ModRMDecoded ModRM;
      ModRM.Hex = DecodeInst->ModRM;

#define OPD(group, pp, opcode) (((group - TYPE_VEX_GROUP_12) << 4) | (pp << 3) | (opcode))
      Op = OPD(LocalInfo->Type, pp, ModRM.reg);
#undef OPD
      return NormalOp(&(*VEXTableGroup)[Op], Op, options);
    } else {
      return NormalOp(LocalInfo, Op, options);
    }
  } else if (Info->Type == FEXCore::X86Tables::TYPE_GROUP_EVEX) {
    FEXCORE_TELEMETRY_SET(TYPE_USES_EVEX_OPS, 1);
    // EVEX unsupported
    return DecodedBlockStatus::INVALID_INST;
  }

  LOGMAN_MSG_A_FMT("Invalid instruction decoding type");
  FEX_UNREACHABLE;
}

FEXCore::X86Tables::DecodedInst* Decoder::ClearNextInstruction() {
  if (DecodedSize >= DecodedBufferWritable) [[unlikely]] {
    constexpr size_t EntrySize = sizeof(FEXCore::X86Tables::DecodedInst);
    DecodedBufferWritable = PoolObject.MakeWritable(0, 0, EntrySize * DefaultDecodedBufferSize, EntrySize * (DecodedSize + 1)) / EntrySize;
  }
  auto* const Inst = &DecodedBuffer[DecodedSize];
  memset(Inst, 0, sizeof(*Inst));
  return Inst;
}

Decoder::DecodedBlockStatus Decoder::DecodeInstructionImpl(uint64_t PC) {
  InstructionSize = 0;
  LastEscapePrefix = 0;
  Instruction.fill(0);

  DecodeInst = ClearNextInstruction();
  DecodeInst->PC = PC;

  for (;;) {
    if (InstructionSize >= MAX_INST_SIZE) {
      return DecodedBlockStatus::INVALID_INST;
    }
    uint8_t Op = ReadByte();
    switch (Op) {
    case 0x0F: { // Escape Op
      uint8_t EscapeOp = ReadByte();
      switch (EscapeOp) {
      case 0x0F:
        [[unlikely]] { // 3DNow!
          DecodeREXIfValid(-2);
          // 3DNow! Instruction Encoding: 0F 0F [ModRM] [SIB] [Displacement] [Opcode]
          // Decode ModRM
          uint8_t ModRMByte = ReadByte();
          DecodeInst->ModRM = ModRMByte;
          DecodeInst->Flags |= DecodeFlags::FLAG_DECODED_MODRM;

          FEXCore::X86Tables::ModRMDecoded ModRM;
          ModRM.Hex = DecodeInst->ModRM;

          const bool Has16BitAddressing = !BlockInfo.Is64BitMode && DecodeInst->Flags & DecodeFlags::FLAG_ADDRESS_SIZE;

          // All 3DNow! instructions have the second argument as the rm handler
          // We need to decode it upfront to get the displacement out of the way
          if (ModRM.mod != 0b11) {
            auto Disp = DecodeModRMs_Disp[Has16BitAddressing];
            (this->*Disp)(&DecodeInst->Src[0], ModRM);
          }

          // Take a peek at the op just past the displacement
          uint8_t LocalOp = ReadByte();
          return NormalOpHeader(&FEXCore::X86Tables::DDDNowOps[LocalOp], LocalOp);
          break;
        }
      case 0x38: { // F38 Table!
        DecodeREXIfValid(-2);
        constexpr uint16_t PF_38_NONE = 0;
        constexpr uint16_t PF_38_66 = (1U << 0);
        constexpr uint16_t PF_38_F2 = (1U << 1);
        constexpr uint16_t PF_38_F3 = (1U << 2);

        uint16_t Prefix = PF_38_NONE;
        if (DecodeInst->Flags & DecodeFlags::FLAG_OPERAND_SIZE) {
          Prefix |= PF_38_66;
        }
        if (DecodeInst->Flags & DecodeFlags::FLAG_REPNE_PREFIX) {
          Prefix |= PF_38_F2;
        }
        if (DecodeInst->Flags & DecodeFlags::FLAG_REP_PREFIX) {
          Prefix |= PF_38_F3;
        }

        uint16_t LocalOp = (Prefix << 8) | ReadByte();

        bool NoOverlay66 = (FEXCore::X86Tables::H0F38TableOps[LocalOp].Flags & InstFlags::FLAGS_NO_OVERLAY66) != 0;
        if (LastEscapePrefix == 0x66 && NoOverlay66) { // Operand Size
          // Remove prefix so it doesn't effect calculations.
          // This is only an escape prefix rather than modifier now
          DecodeInst->Flags &= ~DecodeFlags::FLAG_OPERAND_SIZE;
          DecodeFlags::PopOpAddrIf(&DecodeInst->Flags, DecodeFlags::FLAG_OPERAND_SIZE_LAST);
        }
        return NormalOpHeader(&FEXCore::X86Tables::H0F38TableOps[LocalOp], LocalOp);
        break;
      }
      case 0x3A: { // F3A Table!
        DecodeREXIfValid(-2);
        constexpr uint16_t PF_3A_NONE = 0;
        constexpr uint16_t PF_3A_66 = (1 << 0);
        constexpr uint16_t PF_3A_REX = (1 << 1);

        uint16_t Prefix = PF_3A_NONE;
        if (LastEscapePrefix == 0x66) { // Operand Size
          Prefix = PF_3A_66;
        }

        if (DecodeInst->Flags & DecodeFlags::FLAG_REX_WIDENING) {
          Prefix |= PF_3A_REX;
        }

        uint16_t LocalOp = (Prefix << 8) | ReadByte();
        return NormalOpHeader(&FEXCore::X86Tables::H0F3ATableOps[LocalOp], LocalOp);
        break;
      }
      default:
        [[likely]] { // Two byte table!
          // x86-64 abuses three legacy prefixes to extend the table encodings
          // 0x66 - Operand Size prefix
          // 0xF2 - REPNE prefix
          // 0xF3 - REP prefix
          // If any of these three prefixes are used then it falls down the subtable
          // Additionally: If you hit repeat of differnt prefixes then only the LAST one before this one works for subtable selection

          const bool NoOverlay = (FEXCore::X86Tables::SecondBaseOps[EscapeOp].Flags & InstFlags::FLAGS_NO_OVERLAY) != 0;
          const bool NoOverlay66 = (FEXCore::X86Tables::SecondBaseOps[EscapeOp].Flags & InstFlags::FLAGS_NO_OVERLAY66) != 0;
          const bool NoPrefixOrder = (FEXCore::X86Tables::SecondBaseOps[EscapeOp].Flags & InstFlags::FLAGS_NO_PREFIX_ORDER) != 0;

          DecodeREXIfValid(-2);
          if (NoOverlay) { // This section of the table ignores prefix extention
            return NormalOpHeader(&FEXCore::X86Tables::SecondBaseOps[EscapeOp], EscapeOp);
          } else if (LastEscapePrefix == 0xF3 || (NoPrefixOrder && DecodeInst->Flags & DecodeFlags::FLAG_REP_PREFIX)) { // REP
            // Remove prefix so it doesn't effect calculations.
            // This is only an escape prefix rather tan modifier now
            DecodeInst->Flags &= ~DecodeFlags::FLAG_REP_PREFIX;
            return NormalOpHeader(&FEXCore::X86Tables::RepModOps[EscapeOp], EscapeOp);
          } else if (LastEscapePrefix == 0xF2 || (NoPrefixOrder && DecodeInst->Flags & DecodeFlags::FLAG_REPNE_PREFIX)) { // REPNE
            // Remove prefix so it doesn't effect calculations.
            // This is only an escape prefix rather tan modifier now
            DecodeInst->Flags &= ~DecodeFlags::FLAG_REPNE_PREFIX;
            return NormalOpHeader(&FEXCore::X86Tables::RepNEModOps[EscapeOp], EscapeOp);
          } else if ((LastEscapePrefix == 0x66 || (NoPrefixOrder && DecodeInst->Flags & DecodeFlags::FLAG_OPERAND_SIZE)) && !NoOverlay66) { // Operand Size
            // Remove prefix so it doesn't effect calculations.
            // This is only an escape prefix rather tan modifier now
            DecodeInst->Flags &= ~DecodeFlags::FLAG_OPERAND_SIZE;
            DecodeFlags::PopOpAddrIf(&DecodeInst->Flags, DecodeFlags::FLAG_OPERAND_SIZE_LAST);
            return NormalOpHeader(&FEXCore::X86Tables::OpSizeModOps[EscapeOp], EscapeOp);
          } else {
            return NormalOpHeader(&FEXCore::X86Tables::SecondBaseOps[EscapeOp], EscapeOp);
          }
          break;
        }
      }
      break;
    }
    case 0x66: // Operand Size prefix
      DecodeInst->Flags |= DecodeFlags::FLAG_OPERAND_SIZE;
      LastEscapePrefix = Op;
      DecodeFlags::PushOpAddr(&DecodeInst->Flags, DecodeFlags::FLAG_OPERAND_SIZE_LAST);
      break;
    case 0x67: // Address Size override prefix
      DecodeInst->Flags |= DecodeFlags::FLAG_ADDRESS_SIZE;
      break;
    case 0x26: // ES legacy prefix
      if (!BlockInfo.Is64BitMode) {
        DecodeInst->Flags = (DecodeInst->Flags & ~FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS) | DecodeFlags::FLAG_ES_PREFIX;
      }
      break;
    case 0x2E: // CS legacy prefix
      if (!BlockInfo.Is64BitMode) {
        DecodeInst->Flags = (DecodeInst->Flags & ~FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS) | DecodeFlags::FLAG_CS_PREFIX;
      }
      break;
    case 0x36: // SS legacy prefix
      if (!BlockInfo.Is64BitMode) {
        DecodeInst->Flags = (DecodeInst->Flags & ~FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS) | DecodeFlags::FLAG_SS_PREFIX;
      }
      break;
    case 0x3E: // DS legacy prefix
      if (!BlockInfo.Is64BitMode) {
        DecodeInst->Flags = (DecodeInst->Flags & ~FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS) | DecodeFlags::FLAG_DS_PREFIX;
      }
      break;
    case 0xF0: // LOCK prefix
      DecodeInst->Flags |= DecodeFlags::FLAG_LOCK;
      break;
    case 0xF2: // REPNE prefix
      DecodeInst->Flags |= DecodeFlags::FLAG_REPNE_PREFIX;
      LastEscapePrefix = Op;
      break;
    case 0xF3: // REP prefix
      DecodeInst->Flags |= DecodeFlags::FLAG_REP_PREFIX;
      LastEscapePrefix = Op;
      break;
    case 0x64: // FS prefix
      DecodeInst->Flags = (DecodeInst->Flags & ~FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS) | DecodeFlags::FLAG_FS_PREFIX;
      break;
    case 0x65: // GS prefix
      DecodeInst->Flags = (DecodeInst->Flags & ~FEXCore::X86Tables::DecodeFlags::FLAG_SEGMENTS) | DecodeFlags::FLAG_GS_PREFIX;
      break;
    default:
      [[likely]] { // Default base table
        const X86InstInfo* Info = &FEXCore::X86Tables::BaseOps[Op];
        if (Info->Type == FEXCore::X86Tables::TYPE_ARCH_DISPATCHER) {
          Info = &Info->OpcodeDispatcher.Indirect[BlockInfo.Is64BitMode ? 1 : 0];
        }

        if (Info->Type == FEXCore::X86Tables::TYPE_REX_PREFIX) {
          DecodeInst->REXIndex = InstructionSize;
        } else {
          DecodeREXIfValid();
          return NormalOpHeader(Info, Op);
        }

        break;
      }
    }
  }

  if (DecodeInst->Dest.IsGPR()) {
    return DecodedBlockStatus::INVALID_INST;
  }

  return DecodedBlockStatus::SUCCESS;
}

void Decoder::DecodeREXIfValid(int8_t ExpectedOffset) {
  LOGMAN_THROW_A_FMT(ExpectedOffset < 0, "Expecting an negative offset for the REX offset!");
  const int8_t REXIndex = InstructionSize + ExpectedOffset;

  if (DecodeInst->REXIndex != 0 && DecodeInst->REXIndex == REXIndex) {
    const uint8_t Op = Instruction[REXIndex - 1];
    DecodeInst->Flags |= DecodeFlags::FLAG_REX_PREFIX;

    // Widening displacement
    if (Op & 0b1000) {
      DecodeInst->Flags |= DecodeFlags::FLAG_REX_WIDENING;
      DecodeFlags::PushOpAddr(&DecodeInst->Flags, DecodeFlags::FLAG_WIDENING_SIZE_LAST);
    }

    // XGPR_B bit set
    if (Op & 0b0001) {
      DecodeInst->Flags |= DecodeFlags::FLAG_REX_XGPR_B;
    }

    // XGPR_X bit set
    if (Op & 0b0010) {
      DecodeInst->Flags |= DecodeFlags::FLAG_REX_XGPR_X;
    }

    // XGPR_R bit set
    if (Op & 0b0100) {
      DecodeInst->Flags |= DecodeFlags::FLAG_REX_XGPR_R;
    }
  }
}

// The size of an operand in DecodeFlags, for an instruction without an operand size prefix.
// Index: its size in the opcode table, 8 if there is a REX.W, 16 if it can have 64 bits (in 64-bit code, or in a vector register).
constexpr auto CommonOperandSizes = []() consteval {
  static_assert(uint32_t {InstFlags::SIZE_8BIT} == DecodeFlags::SIZE_8BIT && uint32_t {InstFlags::SIZE_16BIT} == DecodeFlags::SIZE_16BIT &&
                uint32_t {InstFlags::SIZE_128BIT} == DecodeFlags::SIZE_128BIT && uint32_t {InstFlags::SIZE_256BIT} == DecodeFlags::SIZE_256BIT);
  std::array<uint8_t, 32> Table {};
  for (uint32_t i = 0; i < Table.size(); ++i) {
    const auto Size = i & InstFlags::SIZE_MASK;
    const bool Widened = (i & 8) || Size == InstFlags::SIZE_64BIT || Size == InstFlags::SIZE_64BITDEF;
    if (Size == InstFlags::SIZE_8BIT || Size == InstFlags::SIZE_16BIT || Size == InstFlags::SIZE_128BIT || Size == InstFlags::SIZE_256BIT) {
      Table[i] = Size;
    } else {
      Table[i] = Widened && (i & 16) ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
    }
  }
  return Table;
}();

bool Decoder::DecodeCommonInstruction(uint64_t PC) {
  if (Relocations) [[unlikely]] {
    return false;
  }

  const uint8_t* const Code = Instruction.data();
  const bool Is64BitMode = BlockInfo.Is64BitMode;

  // An optional REX prefix. There can't be another prefix: they have types in the opcode table that aren't accepted below.
  const bool HasREX = Is64BitMode && (Code[0] & 0xF0) == 0x40;
  const uint32_t REX = HasREX ? Code[0] : 0;
  const bool REX_W = (REX & 0b1000) != 0;
  const uint32_t REX_R = (REX & 0b0100) << 1;
  const uint32_t REX_X = (REX & 0b0010) << 2;
  const uint32_t REX_B = (REX & 0b0001) << 3;
  uint32_t Size = HasREX ? 1 : 0;

  // The opcode, with its ModRM byte if that is a part of it.
  uint8_t OPRaw = Code[Size++];
  const X86InstInfo* Info = &BaseOps[OPRaw];
  if (OPRaw == 0x0F) {
    OPRaw = Code[Size++];
    Info = &SecondBaseOps[OPRaw];
  }

  const auto SelectMode = [Is64BitMode](const X86InstInfo* Entry) {
    return Entry->Type == TYPE_ARCH_DISPATCHER ? &Entry->OpcodeDispatcher.Indirect[Is64BitMode ? 1 : 0] : Entry;
  };
  Info = SelectMode(Info);

  X86Tables::ModRMDecoded ModRM;
  ModRM.Hex = Code[Size];

  uint16_t OP = OPRaw;
  const bool IsGroup = Info->Type >= TYPE_GROUP_1 && Info->Type <= TYPE_GROUP_11;
  if (IsGroup) {
    OP = ((Info->Type - TYPE_GROUP_1) << 6) | (Info->MoreBytes << 3) | ModRM.reg;
    Info = SelectMode(&PrimaryInstGroupOps[OP]);
  }

  // MMX and VEX. All of the other flags are taken into account below, or only change something for an instruction with a prefix.
  constexpr auto UncommonFlags = InstFlags::FLAGS_SF_MMX | InstFlags::FLAGS_VEX_SRC_MASK | InstFlags::FLAGS_VEX_VSIB |
                                 InstFlags::FLAGS_VEX_L_1 | InstFlags::FLAGS_REX_W_0 | InstFlags::FLAGS_REX_W_1;
  const auto Flags = Info->Flags;
  const bool HasModRM = (Flags & InstFlags::FLAGS_MODRM) != 0;
  if (Info->Type != TYPE_INST || (Flags & UncommonFlags) || (IsGroup && !HasModRM)) {
    return false;
  }

  uint32_t LiteralSize = Info->MoreBytes;
  if ((Flags & InstFlags::FLAGS_DISPLACE_SIZE_MUL_2) && REX_W) {
    LiteralSize *= 2;
  }
  // ENTER has 3 bytes, and the instruction for thunks has 32.
  if (LiteralSize > 8 || (LiteralSize & (LiteralSize - 1))) {
    return false;
  }

  if (HasModRM) {
    const auto NotAllowed = (ModRM.mod == 0b11 ? InstFlags::FLAGS_SF_MOD_MEM_ONLY : InstFlags::FLAGS_SF_MOD_REG_ONLY) |
                            (ModRM.reg ? InstFlags::FLAGS_SF_MOD_ZERO_REG : InstFlags::FLAGS_NONE);
    if (Flags & NotAllowed) {
      return false;
    }
  }

  // From here on, the instruction is one of the common forms.
  auto* const Inst = ClearNextInstruction();
  uint8_t FieldOffset = LastFieldReadOffset;
  uint8_t FieldSize = LastFieldReadSize;

  uint32_t InstDecodeFlags = (HasREX ? DecodeFlags::FLAG_REX_PREFIX : 0) | (REX_R ? DecodeFlags::FLAG_REX_XGPR_R : 0) |
                             (REX_X ? DecodeFlags::FLAG_REX_XGPR_X : 0) | (REX_B ? DecodeFlags::FLAG_REX_XGPR_B : 0);
  if (REX_W) {
    InstDecodeFlags |= DecodeFlags::FLAG_REX_WIDENING;
    DecodeFlags::PushOpAddr(&InstDecodeFlags, DecodeFlags::FLAG_WIDENING_SIZE_LAST);
  }

  const bool HasXMMFlags = (Flags & InstFlags::FLAGS_XMM_FLAGS) != 0;
  const bool HasXMMDst = HasXMMFlags && !(Flags & InstFlags::FLAGS_SF_DST_GPR);
  const bool HasXMMSrc = HasXMMFlags && !(Flags & InstFlags::FLAGS_SF_SRC_GPR);
  const uint32_t DstSize = CommonOperandSizes[InstFlags::GetSizeDstFlags(Flags) | (REX_W ? 8 : 0) | (Is64BitMode || HasXMMDst ? 16 : 0)];
  const uint32_t SrcSize = CommonOperandSizes[InstFlags::GetSizeSrcFlags(Flags) | (REX_W ? 8 : 0) | (Is64BitMode || HasXMMSrc ? 16 : 0)];
  InstDecodeFlags |= DecodeFlags::GenSizeDstSize(DstSize) | DecodeFlags::GenSizeSrcSize(SrcSize);

  const auto SetRegister = [HasREX](DecodedOperand* Operand, uint32_t Index, bool IsXMM, uint32_t OperandSize) {
    // AH, CH, DH and BH. With a REX prefix, these are SPL, BPL, SIL and DIL.
    const bool HighBits = OperandSize == DecodeFlags::SIZE_8BIT && !HasREX && Index >= 0b100;
    Operand->Type = DecodedOperand::OpType::GPR;
    Operand->Data.GPR.HighBits = HighBits;
    Operand->Data.GPR.GPR = IsXMM ? FEXCore::X86State::REG_XMM_0 + Index : FEXCore::X86State::REG_RAX + Index - (HighBits ? 0b100 : 0);
  };

  // Uses the next bytes of the instruction as a number.
  const auto ReadField = [&](uint32_t FieldBytes) {
    uint64_t Value;
    memcpy(&Value, &Code[Size], sizeof(Value));
    FieldOffset = Size;
    FieldSize = FieldBytes;
    Size += FieldBytes;
    return Value & (~0ULL >> (64 - FieldBytes * 8));
  };

  if (HAS_NON_XMM_SUBFLAG(Flags, InstFlags::FLAGS_SF_REX_IN_BYTE)) {
    LOGMAN_THROW_A_FMT(!HasModRM, "This instruction shouldn't have ModRM!");
    SetRegister(&Inst->Dest, REX_B | (OP & 0b111), false, DstSize);
  }

  if (HasModRM) {
    ++Size;
    Inst->ModRM = ModRM.Hex;
    InstDecodeFlags |= DecodeFlags::FLAG_DECODED_MODRM;

    const bool RMIsDest = (Flags & InstFlags::FLAGS_SF_MOD_DST) != 0;
    auto* const Reg = RMIsDest ? &Inst->Src[0] : &Inst->Dest;
    auto* const RM = RMIsDest ? &Inst->Dest : &Inst->Src[0];
    SetRegister(Reg, REX_R | ModRM.reg, RMIsDest ? HasXMMSrc : HasXMMDst, RMIsDest ? SrcSize : DstSize);

    if (ModRM.mod == 0b11) {
      SetRegister(RM, REX_B | ModRM.rm, RMIsDest ? HasXMMDst : HasXMMSrc, RMIsDest ? DstSize : SrcSize);
    } else {
      // See DecodeModRM_64
      const auto ReadDisplacement = [&]() -> int64_t {
        return ModRM.mod == 0b01 ? static_cast<int8_t>(ReadField(1)) : static_cast<int64_t>(ReadField(4));
      };

      if (ModRM.rm == 0b100) {
        X86Tables::SIBDecoded SIB;
        SIB.Hex = Code[Size++];
        Inst->SIB = SIB.Hex;
        InstDecodeFlags |= DecodeFlags::FLAG_DECODED_SIB;

        const uint32_t Index = REX_X | SIB.index;
        const uint32_t Base = REX_B | SIB.base;
        RM->Type = DecodedOperand::OpType::SIB;
        RM->Data.SIB.Scale = 1 << SIB.scale;
        RM->Data.SIB.Index = Index == 0b100 ? FEXCore::X86State::REG_INVALID : FEXCore::X86State::REG_RAX + Index;
        // Without a base register if this is 0b101, whatever REX.B is.
        RM->Data.SIB.Base = ModRM.mod == 0b00 && SIB.base == 0b101 ? FEXCore::X86State::REG_INVALID : FEXCore::X86State::REG_RAX + Base;
        if (ModRM.mod != 0b00 || SIB.base == 0b101) {
          RM->Data.SIB.Offset = ReadDisplacement();
        }
      } else if (ModRM.mod != 0b00) {
        RM->Type = DecodedOperand::OpType::GPRIndirect;
        RM->Data.GPRIndirect.GPR = FEXCore::X86State::REG_RAX + (REX_B | ModRM.rm);
        RM->Data.GPRIndirect.Displacement = ReadDisplacement();
      } else if (ModRM.rm == 0b101) {
        RM->Type = DecodedOperand::OpType::RIPRelative;
        RM->Data.RIPLiteral.Value = ReadDisplacement();
      } else {
        RM->Type = DecodedOperand::OpType::GPRDirect;
        RM->Data.GPR.GPR = FEXCore::X86State::REG_RAX + (REX_B | ModRM.rm);
      }
    }
  }

  if (LiteralSize) {
    auto* const Literal = &Inst->Src[HasModRM ? 1 : 0];
    uint64_t Value = ReadField(LiteralSize);
    const bool SignExtend =
      (Flags & InstFlags::FLAGS_SRC_SEXT) || ((Flags & InstFlags::FLAGS_SRC_SEXT64BIT) && DstSize == DecodeFlags::SIZE_64BIT);
    if (SignExtend) {
      const uint32_t Unused = 64 - std::min(LiteralSize, 4U) * 8;
      Value = static_cast<uint64_t>(static_cast<int64_t>(Value << Unused) >> Unused);
    }

    Literal->Type = DecodedOperand::OpType::Literal;
    Literal->Data.Literal.Value = Value;
    // In bytes. DstSize is the logarithm of that, plus one.
    Literal->Data.Literal.Size = SignExtend ? 1U << (DstSize - 1) : LiteralSize;
  }

  LOGMAN_THROW_A_FMT(Size <= MAX_INST_SIZE, "No instruction with one prefix is that long");
  Inst->PC = PC;
  Inst->TableInfo = Info;
  Inst->Flags = InstDecodeFlags;
  Inst->InstCRC = FEXCore::Utils::crc32_short(Code, Size);
  Inst->OP = OP;
  Inst->OPRaw = OPRaw;
  Inst->InstSize = Size;
  Inst->ValidateSize = Size;
  Inst->REXIndex = HasREX ? 1 : 0;

  DecodeInst = Inst;
  InstructionSize = Size;
  LastFieldReadOffset = FieldOffset;
  LastFieldReadSize = FieldSize;
  return true;
}

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
// With assertions, all instructions get decoded by DecodeInstructionImpl, and this compares the result.
Decoder::DecodedBlockStatus Decoder::CheckCommonInstruction(uint64_t PC) {
  const auto CommonBytes = Instruction;
  const auto CommonSize = InstructionSize;
  const auto CommonFieldOffset = LastFieldReadOffset;
  const auto CommonFieldSize = LastFieldReadSize;
  // Both clear the whole struct first, so this also compares what an operand doesn't use.
  std::array<uint8_t, sizeof(DecodedInst)> CommonInst;
  memcpy(CommonInst.data(), DecodeInst, sizeof(DecodedInst));

  const auto Status = DecodeInstructionImpl(PC);

  // Another thread can change or unmap the code between the two.
  if (!HitNonExecutableRange && memcmp(Instruction.data(), CommonBytes.data(), std::min(InstructionSize, CommonSize)) == 0) {
    LOGMAN_THROW_A_FMT(Status == DecodedBlockStatus::SUCCESS && InstructionSize == CommonSize && LastFieldReadOffset == CommonFieldOffset &&
                         LastFieldReadSize == CommonFieldSize && memcmp(DecodeInst, CommonInst.data(), sizeof(DecodedInst)) == 0,
                       "DecodeCommonInstruction is wrong for the instruction at 0x{:x} with opcode 0x{:x}, ModRM 0x{:x}", PC,
                       DecodeInst->OPRaw, DecodeInst->ModRM);
  }
  return Status;
}
#endif

Decoder::DecodedBlockStatus Decoder::DecodeInstruction(uint64_t PC, bool Fetched) {
  // Will be set if DecodeInstructionImpl tries to read non-executable memory
  HitNonExecutableRange = false;
  HitBadRelocation = false;
  HitBreakpoint = ~0U;
  const bool IsCommon = (Fetched || FetchInstruction()) && DecodeCommonInstruction(PC);
  // DecodeInstructionImpl sets this for each byte that it reads
  HitInlineSMCCheckRange = IsCommon && ExecutableRangeNeedsInlineSMCChecks;
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  const auto ErrorDuringDecoding = IsCommon ? CheckCommonInstruction(PC) : DecodeInstructionImpl(PC);
#else
  const auto ErrorDuringDecoding = IsCommon ? DecodedBlockStatus::SUCCESS : DecodeInstructionImpl(PC);
#endif

  if (ErrorDuringDecoding != DecodedBlockStatus::SUCCESS || HitNonExecutableRange || HitBadRelocation) [[unlikely]] {
    // Put an invalid instruction in the stream so the core can raise SIGILL if hit
    // Error while decoding instruction. We don't know the table or instruction size
    DecodeInst->TableInfo = nullptr;

    if (HitBreakpoint != ~0U) {
      return static_cast<Decoder::DecodedBlockStatus>(FEXCore::ToUnderlying(DecodedBlockStatus::BREAKPOINT_0) + HitBreakpoint);
    }

    // A decode error can be caused by substituting zero for an inaccessible
    // instruction byte, so the instruction fetch fault takes priority.
    if (HitNonExecutableRange) {
      // The fault is at the first byte that couldn't be read. The zeros read in its place can make the decode fail before
      // the instruction's size is recorded, so take the size from the bytes that were read.
      DecodeInst->InstSize = InstructionSize;
      // Populate ValidateSize/InstCRC from the consumed readable prefix bytes so a
      // cached fault block on a promoted inline-SMC page still invalidates if those
      // executable prefix bytes are patched.
      const uint8_t ValidateSize = static_cast<uint8_t>(std::min<size_t>(InstructionSize, MAX_INST_SIZE));
      DecodeInst->ValidateSize = ValidateSize;
      DecodeInst->InstCRC = ValidateSize ? FEXCore::Utils::crc32(Instruction.data(), ValidateSize) : 0;
      return DecodeInst->InstSize ? DecodedBlockStatus::PARTIAL_DECODE_INST : DecodedBlockStatus::NOEXEC_INST;
    }

    // Keep InstSize around for PARTIAL_DECODE_INST so we can get the offset where it partial decoded.
    DecodeInst->InstSize = 0;

    if (HitBadRelocation) {
      DecodeInst->ValidateSize = 0;
      DecodeInst->InstCRC = 0;
      return DecodedBlockStatus::BAD_RELOCATION;
    }

    // Retain the consumed byte count and CRC for inline SMC validation so a guest SIGILL
    // handler patching an invalid/unimplemented instruction on an inline-SMC page invalidates
    // this cached InvalidOp block on resume.
    const uint8_t ValidateSize = static_cast<uint8_t>(std::min<size_t>(InstructionSize, MAX_INST_SIZE));
    DecodeInst->ValidateSize = ValidateSize;
    DecodeInst->InstCRC = ValidateSize ? FEXCore::Utils::crc32(Instruction.data(), ValidateSize) : 0;

    return ErrorDuringDecoding;
  } else if (!DecodeInst->TableInfo || (DecodeInst->TableInfo->Type == TYPE_INST && !DecodeInst->TableInfo->OpcodeDispatcher.OpDispatch)) {
    // If there wasn't an error during decoding but we have no dispatcher for the instruction then claim invalid instruction.
    return DecodedBlockStatus::INVALID_INST;
  }

  if (CTX->AreMonoHacksActive() && !CTX->IsHardwareTSOSupported()) {
    // Unity uses a standard SPSC ringbuffer with cached read/write pointers and thread waiting flags at the following
    // offsets, which are consistent between 32-bit and 64-bit Unity versions from 2015 onwards.
    auto IsKnownAtomicDisplacement = [](uint64_t Displacement) {
      return Displacement == 0x80 || Displacement == 0x84 || Displacement == 0xC0 || Displacement == 0xC4;
    };

    if (DecodeInst->OP == 0x8b && DecodeInst->Src[0].IsGPRIndirect() &&
        IsKnownAtomicDisplacement(DecodeInst->Src[0].Data.GPRIndirect.Displacement)) {
      DecodeInst->Flags |= X86Tables::DecodeFlags::FLAG_FORCE_TSO;
    }
    if (DecodeInst->OP == 0x89 && DecodeInst->Dest.IsGPRIndirect() && IsKnownAtomicDisplacement(DecodeInst->Dest.Data.GPRIndirect.Displacement)) {
      DecodeInst->Flags |= X86Tables::DecodeFlags::FLAG_FORCE_TSO;
    }
  }

  return DecodedBlockStatus::SUCCESS;
}

bool Decoder::TryRewriteRetpoline(const uint8_t* BaseInstStream, uint64_t BranchPC, uint64_t TargetRIP, bool IsCall,
                                  bool WantsDataMasks, bool BlockForceFullSMC, DecodedBlocks& Block) {
  // Lower 64-bit LLVM/GCC retpoline thunks (`[endbr64;] call +disp; ...; mov [rsp], reg64; ret`)
  // to native indirect CALL/JMP (`ff /2` or `ff /4`) so retpolines don't force a CallRetStack
  // mismatch and hardware RAS misprediction on every indirect jump.
  if (!BlockInfo.Is64BitMode || CTX->Config.SingleStepConfig) {
    return false;
  }
  if ((DecodeInst->Flags & (X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_LOCK)) != 0) {
    return false;
  }
  if (CTX->Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || BlockForceFullSMC || ExecutableRangeNeedsInlineSMCChecks) {
    return false;
  }
  if (ExecutableRangeWritable && (WantsDataMasks || CTX->AreMonoHacksActive())) {
    return false;
  }
  if (CTX->GetCodeCache().IsGeneratingCache || Relocations) {
    return false;
  }
#ifdef ARCHITECTURE_arm64ec
  if (TargetRIP < (1ULL << 47) && RtlIsEcCode(TargetRIP)) {
    return false;
  }
#endif

  const bool HasBoundedExecRange = (ExecutableRangeEnd > ExecutableRangeBase) && ((ExecutableRangeEnd - ExecutableRangeBase) < (1ULL << 40));
  const uint64_t BranchPage = BranchPC & FEXCore::Utils::FEX_PAGE_MASK;
  auto CanReadRange = [&](uint64_t Addr, size_t Len) -> bool {
    if (Addr > UINT64_MAX - Len) {
      return false;
    }
    if (Addr < ExecutableRangeBase || Addr + Len > ExecutableRangeEnd || Addr < SectionMinAddress || Addr + Len > SectionMaxAddress) {
      return false;
    }
    if (!HasBoundedExecRange &&
        ((Addr & FEXCore::Utils::FEX_PAGE_MASK) != BranchPage || ((Addr + Len - 1) & FEXCore::Utils::FEX_PAGE_MASK) != BranchPage)) {
      return false;
    }
    return true;
  };

  const uint64_t SavedCurrentCodePage = CurrentCodePage;
  auto ProtectRange = [&](uint64_t Addr, size_t Len) {
    const uint64_t P0 = Addr & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t P1 = (Addr + Len - 1) & FEXCore::Utils::FEX_PAGE_MASK;
    if (P0 != CurrentCodePage) {
      ProtectCodePage(P0);
    }
    if (P1 != CurrentCodePage) {
      ProtectCodePage(P1);
    }
  };
  auto RecordRange = [&](uint64_t Addr, size_t Len) {
    const uint64_t P0 = Addr & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t P1 = (Addr + Len - 1) & FEXCore::Utils::FEX_PAGE_MASK;
    RecordCodePage(P0);
    if (P1 != P0) {
      RecordCodePage(P1);
    }
  };
  auto ReadGuestBytes = [&](uint64_t Addr, uint8_t* Dst, size_t Len) -> bool {
    if (!CanReadRange(Addr, Len)) {
      return false;
    }
    ProtectRange(Addr, Len);
    const uint8_t* Src = AdjustAddrForSpecialRegion(BaseInstStream, EntryPoint, Addr).AdjustedInstStream;
    return FEXCore::FaultSafeGuestRead::CopyGuestBytes(Dst, Src, Len) == Len;
  };

  // Match the 5-byte retpoline tail: `mov [rsp], reg64; ret` (`48/4C 89 xx 24 C3`, reg64 != RSP).
  auto MatchRetpolineTail = [&](uint64_t TailRIP, uint8_t& OutReg) -> bool {
    uint8_t B[5] {};
    if (!ReadGuestBytes(TailRIP, B, sizeof(B))) {
      return false;
    }
    if ((B[0] != 0x48 && B[0] != 0x4C) || B[1] != 0x89 || (B[2] & 0xC7) != 0x04 || B[3] != 0x24 || B[4] != 0xC3) {
      return false;
    }
    const uint8_t Reg = static_cast<uint8_t>(((B[0] & 0x04) << 1) | ((B[2] >> 3) & 7));
    if (Reg == FEXCore::X86State::REG_RSP) {
      return false;
    }
    OutReg = Reg;
    return true;
  };

  uint8_t Reg = 0;
  bool RewrittenAsCall = IsCall;
  bool Matched = false;
  uint64_t MatchedThunkRIP = 0;
  size_t MatchedThunkLen = 0;
  uint64_t MatchedTailRIP = 0;

  // Case 1: `call`/`jmp` to a retpoline thunk (`[endbr64;] call +disp; ...; mov [rsp], reg; ret`).
  uint8_t ThunkBytes[9] {};
  if (ReadGuestBytes(TargetRIP, ThunkBytes, 5)) {
    uint64_t CallRIP = TargetRIP;
    size_t PrefixLen = 0;
    const uint8_t* T = ThunkBytes;
    if (T[0] == 0xF3 && T[1] == 0x0F && T[2] == 0x1E && T[3] == 0xFA && ReadGuestBytes(TargetRIP + 4, ThunkBytes + 4, 5)) {
      CallRIP += 4;
      PrefixLen = 4;
      T = ThunkBytes + 4;
    }
    if (T[0] == 0xE8) {
      int32_t Disp {};
      std::memcpy(&Disp, T + 1, sizeof(Disp));
      if (Disp > 0 && Disp <= 32) {
        const uint64_t TailRIP = CallRIP + 5 + static_cast<uint64_t>(Disp);
        if (MatchRetpolineTail(TailRIP, Reg)) {
          Matched = true;
          MatchedThunkRIP = TargetRIP;
          MatchedThunkLen = PrefixLen + 5;
          MatchedTailRIP = TailRIP;
        }
      }
    }
  }

  // Case 2: Executing a retpoline thunk's own `call +disp` directly.
  if (!Matched && IsCall) {
    const int64_t Rel = static_cast<int64_t>(TargetRIP) - static_cast<int64_t>(BranchPC + DecodeInst->InstSize);
    if (Rel > 0 && Rel <= 32 && MatchRetpolineTail(TargetRIP, Reg)) {
      Matched = true;
      RewrittenAsCall = false;
      MatchedTailRIP = TargetRIP;
    }
  }

  CurrentCodePage = SavedCurrentCodePage;
  if (!Matched) {
    return false;
  }

  if (MatchedThunkRIP) {
    RecordRange(MatchedThunkRIP, MatchedThunkLen);
  }
  RecordRange(MatchedTailRIP, 5);
  BlockInfo.HasNonDiskCacheableInline = true;
  BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, BranchPC);

  // Drop any DataMask recorded for this instruction's original relative displacement.
  while (!Block.DataMasks.empty() && Block.DataMasks.back().FieldAddress >= BranchPC) {
    Block.DataMasks.pop_back();
  }

  constexpr uint16_t CallIndirectIdx =
    ((X86Tables::TYPE_GROUP_5 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xFF) << 3) | 2;
  constexpr uint16_t JmpIndirectIdx =
    ((X86Tables::TYPE_GROUP_5 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xFF) << 3) | 4;

  DecodeInst->TableInfo = &X86Tables::PrimaryInstGroupOps[RewrittenAsCall ? CallIndirectIdx : JmpIndirectIdx];
  DecodeInst->OP = 0xFF;
  DecodeInst->OPRaw = 0xFF;
  DecodeInst->Flags = X86Tables::DecodeFlags::GenSizeDstSize(X86Tables::DecodeFlags::SIZE_64BIT) |
                      X86Tables::DecodeFlags::GenSizeSrcSize(X86Tables::DecodeFlags::SIZE_64BIT);
  DecodeInst->Dest = {};
  DecodeInst->Src[0] = {};
  DecodeInst->Src[0].Type = X86Tables::DecodedOperand::OpType::GPR;
  DecodeInst->Src[0].Data.GPR.GPR = Reg;
  DecodeInst->Src[0].Data.GPR.HighBits = false;
  DecodeInst->Src[1] = {};
  DecodeInst->Src[2] = {};
  return true;
}

bool Decoder::TryInlineTinyLeafCall(const uint8_t* BaseInstStream, uint64_t CallPC, uint64_t NextRIP, uint64_t TargetRIP,
                                    bool WantsDataMasks, bool BlockForceFullSMC) {
  if (!AllowTinyLeafInlining || !CTX->Config.Multiblock || !BlockInfo.Is64BitMode || MaxInst <= 1 || CTX->Config.SingleStepConfig) {
    return false;
  }
  if (CTX->Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || BlockForceFullSMC || ExecutableRangeNeedsInlineSMCChecks) {
    return false;
  }
  if (ExecutableRangeWritable && (WantsDataMasks || CTX->AreMonoHacksActive())) {
    return false;
  }
  if (CTX->GetCodeCache().IsGeneratingCache || Relocations) {
    return false;
  }
  if (TargetRIP == NextRIP || TargetRIP == CallPC) {
    return false;
  }
#ifdef ARCHITECTURE_arm64ec
  if (TargetRIP < (1ULL << 47) && RtlIsEcCode(TargetRIP)) {
    return false;
  }
#endif
  if (TargetRIP < ExecutableRangeBase || TargetRIP >= ExecutableRangeEnd || TargetRIP < SectionMinAddress || TargetRIP >= SectionMaxAddress) {
    return false;
  }
  const bool HasBoundedExecRange = (ExecutableRangeEnd > ExecutableRangeBase) && ((ExecutableRangeEnd - ExecutableRangeBase) < (1ULL << 40));
  const uint64_t CallPage = CallPC & FEXCore::Utils::FEX_PAGE_MASK;
  if (!HasBoundedExecRange && (TargetRIP & FEXCore::Utils::FEX_PAGE_MASK) != CallPage) {
    return false;
  }
  if (TotalInstructions + MAX_INLINED_LEAF_BODY_INSNS > MaxInst || DecodedSize >= DefaultDecodedBufferSize) {
    return false;
  }

  auto IsMemOperand = [](const X86Tables::DecodedOperand& Op) -> bool {
    return Op.IsGPRDirect() || Op.IsGPRIndirect() || Op.IsGPRIndirectRelocation() || Op.IsRIPRelative() || Op.IsRIPRelativeRelocation() ||
           Op.IsSIB() || Op.IsSIBRelocation();
  };

  auto OperandUsesRSP = [](const X86Tables::DecodedOperand& Op) -> bool {
    if (Op.IsGPR() || Op.IsGPRDirect()) {
      return Op.Data.GPR.GPR == FEXCore::X86State::REG_RSP;
    }
    if (Op.IsGPRIndirect() || Op.IsGPRIndirectRelocation()) {
      return Op.Data.GPRIndirect.GPR == FEXCore::X86State::REG_RSP;
    }
    if (Op.IsSIB() || Op.IsSIBRelocation()) {
      return Op.Data.SIB.Base == FEXCore::X86State::REG_RSP || Op.Data.SIB.Index == FEXCore::X86State::REG_RSP;
    }
    return false;
  };

  auto InTable = [](const X86Tables::X86InstInfo* Info, const auto& Table) -> bool {
    return Info >= Table.data() && Info < (Table.data() + Table.size());
  };

  auto IsAllowedLeafBodyOp = [&](const X86Tables::DecodedInst& Inst) -> bool {
    const auto* Info = Inst.TableInfo;
    if (!Info || Info->Type != X86Tables::TYPE_INST || !Info->OpcodeDispatcher.OpDispatch) {
      return false;
    }
    constexpr auto ForbiddenFlags = X86Tables::InstFlags::FLAGS_BLOCK_END | X86Tables::InstFlags::FLAGS_SETS_RIP |
                                    X86Tables::InstFlags::FLAGS_CALL | X86Tables::InstFlags::FLAGS_MEM_OFFSET |
                                    X86Tables::InstFlags::FLAGS_POP;
    if ((Info->Flags & ForbiddenFlags) != 0) {
      return false;
    }
    if ((Info->Flags & X86Tables::InstFlags::FLAGS_DEBUG_MEM_ACCESS) != 0 && Info != &X86Tables::SecondBaseOps[0xA3]) {
      return false;
    }
    constexpr auto ForbiddenDecodeFlags = X86Tables::DecodeFlags::FLAG_LOCK | X86Tables::DecodeFlags::FLAG_REP_PREFIX |
                                          X86Tables::DecodeFlags::FLAG_REPNE_PREFIX;
    if ((Inst.Flags & ForbiddenDecodeFlags) != 0) {
      return false;
    }
    // Disallow all memory writes (guarantees [RSP] cannot be clobbered and no SMC can occur).
    if (IsMemOperand(Inst.Dest)) {
      return false;
    }
    if (OperandUsesRSP(Inst.Dest)) {
      return false;
    }
    const bool InPrimaryGroup = InTable(Info, X86Tables::PrimaryInstGroupOps);
    const bool InSecondGroup = InTable(Info, X86Tables::SecondInstGroupOps);
    // Group instructions encode the opcode extension in ModRM.reg, which NormalOp places in
    // Src[0] even though it is not a GPR operand (e.g. ModRM.reg == 4 for SHL/AND/BT is not REG_RSP).
    const bool Src0IsGroupExt = (InPrimaryGroup || InSecondGroup) && (Info->Flags & X86Tables::InstFlags::FLAGS_SF_MOD_DST) != 0;
    for (size_t s = 0; s < std::size(Inst.Src); ++s) {
      if (s == 0 && Src0IsGroupExt) {
        continue;
      }
      const auto& Src = Inst.Src[s];
      if (OperandUsesRSP(Src) || Src.IsLiteralPatchable() || Src.IsLiteralRelocation() || Src.IsGPRIndirectRelocation() ||
          Src.IsRIPRelativeRelocation() || Src.IsSIBRelocation()) {
        return false;
      }
    }

    // Strict allow-list of pure non-faulting / read-only ALU, LEA, GPR/scalar-FP MOV, bit/shift,
    // CMOVcc/SETcc, non-div IMUL/MUL, and NOP instructions. Rejects segment-reg moves (0x8C/0x8E),
    // CLI/STI (0xFA/0xFB), INS/OUTS (0x6C-0x6F), MASKMOVQ/MASKMOVDQU/VMASKMOVDQU (0F F7 / VEX),
    // DIV/IDIV, string ops, traps, system ops, x87, and any instruction with implicit memory writes.
    if (Info == &X86Tables::BaseOps[0x63].OpcodeDispatcher.Indirect[1]) {
      return true; // 64-bit MOVSXD
    }

    if (InTable(Info, X86Tables::BaseOps)) {
      switch (Inst.OPRaw) {
      case 0x00 ... 0x05: // ADD
      case 0x08 ... 0x0D: // OR
      case 0x10 ... 0x15: // ADC
      case 0x18 ... 0x1D: // SBB
      case 0x20 ... 0x25: // AND
      case 0x28 ... 0x2D: // SUB
      case 0x30 ... 0x35: // XOR
      case 0x38 ... 0x3D: // CMP
      case 0x69:          // IMUL r, r/m, imm32
      case 0x6B:          // IMUL r, r/m, imm8
      case 0x84:          // TEST r/m8, r8
      case 0x85:          // TEST r/m, r
      case 0x88 ... 0x8B: // MOV GPR/mem-load (explicitly excludes 0x8C/0x8E segment moves)
      case 0x8D:          // LEA
      case 0x98:          // CBW/CWDE/CDQE
      case 0x99:          // CWD/CDQ/CQO
      case 0xA8:          // TEST AL, imm8
      case 0xA9:          // TEST EAX/RAX, imm32
      case 0xB0 ... 0xBF: // MOV reg, imm
        return true;
      case 0x90: // NOP (exclude REX.B XCHG r8, rax)
        return (Inst.Flags & X86Tables::DecodeFlags::FLAG_REX_XGPR_B) == 0;
      default:
        return false;
      }
    }

    if (InPrimaryGroup) {
      X86Tables::ModRMDecoded ModRM {};
      ModRM.Hex = Inst.ModRM;
      switch (Inst.OPRaw) {
      case 0x80:
      case 0x81:
      case 0x83: // ADD/OR/ADC/SBB/AND/SUB/XOR/CMP
        return true;
      case 0xC0:
      case 0xC1:
      case 0xD0:
      case 0xD1:
      case 0xD2:
      case 0xD3: // ROL/ROR/SHL/SHR/SAR
        return ModRM.reg == 0 || ModRM.reg == 1 || ModRM.reg >= 4;
      case 0xC6:
      case 0xC7: // MOV r, imm (rejects /7 XABORT/XBEGIN)
        return ModRM.reg == 0;
      case 0xF6:
      case 0xF7: // TEST/NOT/NEG/MUL/IMUL (rejects /6 DIV and /7 IDIV)
        return ModRM.reg <= 5;
      case 0xFE:
      case 0xFF: // INC/DEC (rejects CALL/JMP/PUSH)
        return ModRM.reg <= 1;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::SecondBaseOps)) {
      switch (Inst.OPRaw) {
      case 0x1F:          // Multi-byte NOP
      case 0x40 ... 0x4F: // CMOVcc
      case 0x90 ... 0x9F: // SETcc
      case 0xA3:          // BT reg, reg (memory Dest already rejected above)
      case 0xAF:          // IMUL r, r/m
      case 0xB6:          // MOVZX r, r/m8
      case 0xB7:          // MOVZX r, r/m16
      case 0xBC:          // BSF
      case 0xBD:          // BSR
      case 0xBE:          // MOVSX r, r/m8
      case 0xBF:          // MOVSX r, r/m16
      case 0xC8 ... 0xCF: // BSWAP
        return true;
      default:
        return false;
      }
    }

    if (InSecondGroup) {
      X86Tables::ModRMDecoded ModRM {};
      ModRM.Hex = Inst.ModRM;
      return Inst.OPRaw == 0xBA && ModRM.reg == 4; // BT reg, imm8
    }

    if (InTable(Info, X86Tables::RepModOps)) {
      switch (Inst.OPRaw) {
      case 0x10: // MOVSS xmm, xmm/m32
      case 0x11: // MOVSS xmm, xmm (memory Dest already rejected above)
      case 0x7E: // MOVQ xmm, xmm/m64
      case 0xB8: // POPCNT
      case 0xBC: // TZCNT
      case 0xBD: // LZCNT
        return true;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::RepNEModOps)) {
      switch (Inst.OPRaw) {
      case 0x10: // MOVSD xmm, xmm/m64
      case 0x11: // MOVSD xmm, xmm (memory Dest already rejected above)
      case 0xBC: // BSF
      case 0xBD: // BSR
        return true;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::OpSizeModOps)) {
      switch (Inst.OPRaw) {
      case 0x6E: // MOVD/MOVQ xmm, r/m32|64
      case 0x7E: // MOVD/MOVQ r32|64, xmm (memory Dest already rejected above)
        return true;
      default:
        return false;
      }
    }

    return false;
  };

  // Save full decoder state; DecodeInstruction writes into DecodedBuffer[DecodedSize]
  // without advancing DecodedSize so the caller's contiguous DecodedInstructions array stays intact.
  const auto SavedInstStream = InstStream;
  auto* const SavedDecodeInst = DecodeInst;
  const auto SavedInstructionSize = InstructionSize;
  const auto SavedInstruction = Instruction;
  const auto SavedLastEscapePrefix = LastEscapePrefix;
  const auto SavedLastFieldReadOffset = LastFieldReadOffset;
  const auto SavedLastFieldReadSize = LastFieldReadSize;
  const auto SavedCurrentCodePage = CurrentCodePage;
  const auto SavedHitInlineSMC = HitInlineSMCCheckRange;
  const auto SavedHitNonExec = HitNonExecutableRange;
  const auto SavedHitBadReloc = HitBadRelocation;
  const auto SavedHitBreakpoint = HitBreakpoint;
  const auto SavedExecRangeBase = ExecutableRangeBase;
  const auto SavedExecRangeEnd = ExecutableRangeEnd;
  const auto SavedExecRangeWritable = ExecutableRangeWritable;
  const auto SavedExecRangeInlineSMC = ExecutableRangeNeedsInlineSMCChecks;

  InlinedLeafCall Leaf {};
  Leaf.TargetRIP = TargetRIP;
  std::array<uint64_t, (MAX_INLINED_LEAF_BODY_INSNS + 1) * 2> LeafPages {};
  size_t LeafPageCount = 0;
  auto PushLeafPage = [&](uint64_t Page) {
    for (size_t i = 0; i < LeafPageCount; ++i) {
      if (LeafPages[i] == Page) {
        return;
      }
    }
    if (LeafPageCount < LeafPages.size()) {
      LeafPages[LeafPageCount++] = Page;
    }
  };

  bool Matched = false;
  uint64_t LeafPC = TargetRIP;
  uint8_t BodyCount = 0;

  for (size_t Step = 0; Step <= MAX_INLINED_LEAF_BODY_INSNS; ++Step) {
    if (LeafPC < SavedExecRangeBase || LeafPC >= SavedExecRangeEnd || LeafPC < SectionMinAddress || LeafPC >= SectionMaxAddress) {
      break;
    }

    const uint64_t LeafMinPage = LeafPC & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t LeafMaxPage = (LeafPC + MAX_INST_SIZE - 1) & FEXCore::Utils::FEX_PAGE_MASK;
    if (!HasBoundedExecRange && (LeafMinPage != CallPage || LeafMaxPage != CallPage)) {
      break;
    }
    if (LeafMinPage != CurrentCodePage) {
      ProtectCodePage(LeafMinPage);
    }
    if (LeafMaxPage != CurrentCodePage) {
      ProtectCodePage(LeafMaxPage);
    }

    InstStream = AdjustAddrForSpecialRegion(BaseInstStream, EntryPoint, LeafPC);
    const auto Status = DecodeInstruction(LeafPC);
    if (Status != DecodedBlockStatus::SUCCESS || HitInlineSMCCheckRange || HitNonExecutableRange || HitBadRelocation ||
        HitBreakpoint != ~0U || DecodeInst->InstSize == 0) {
      break;
    }

    const uint64_t LeafEnd = LeafPC + DecodeInst->InstSize;
    if (LeafEnd > SavedExecRangeEnd || LeafEnd > SectionMaxAddress) {
      break;
    }

    PushLeafPage(LeafMinPage);
    if (LeafMaxPage != LeafMinPage && LeafEnd > LeafMaxPage) {
      PushLeafPage(LeafMaxPage);
    }

    const bool IsNearRet = DecodeInst->TableInfo == &X86Tables::BaseOps[0xC3] &&
                           (DecodeInst->Flags &
                            (X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_LOCK |
                             X86Tables::DecodeFlags::FLAG_REP_PREFIX | X86Tables::DecodeFlags::FLAG_REPNE_PREFIX)) == 0;
    if (IsNearRet) {
      if (BodyCount >= 1 && BodyCount <= MAX_INLINED_LEAF_BODY_INSNS) {
        Leaf.Size = LeafEnd - TargetRIP;
        Leaf.NumBodyInstructions = BodyCount;
        Matched = true;
      }
      break;
    }

    if (BodyCount >= MAX_INLINED_LEAF_BODY_INSNS) {
      break;
    }

    if (!IsAllowedLeafBodyOp(*DecodeInst)) {
      break;
    }

    const bool IsLEA = DecodeInst->TableInfo == &X86Tables::BaseOps[0x8D];
    const bool IsMultiByteNOP = DecodeInst->TableInfo == &X86Tables::SecondBaseOps[0x1F];
    if (!IsLEA && !IsMultiByteNOP) {
      for (const auto& Src : DecodeInst->Src) {
        if (IsMemOperand(Src)) {
          Leaf.HasMemoryAccess = true;
          break;
        }
      }
    }

    Leaf.BodyInstructions[BodyCount++] = *DecodeInst;
    LeafPC = LeafEnd;
  }

  // Restore caller decoder state unconditionally.
  InstStream = SavedInstStream;
  DecodeInst = SavedDecodeInst;
  InstructionSize = SavedInstructionSize;
  Instruction = SavedInstruction;
  LastEscapePrefix = SavedLastEscapePrefix;
  LastFieldReadOffset = SavedLastFieldReadOffset;
  LastFieldReadSize = SavedLastFieldReadSize;
  CurrentCodePage = SavedCurrentCodePage;
  HitInlineSMCCheckRange = SavedHitInlineSMC;
  HitNonExecutableRange = SavedHitNonExec;
  HitBadRelocation = SavedHitBadReloc;
  HitBreakpoint = SavedHitBreakpoint;
  ExecutableRangeBase = SavedExecRangeBase;
  ExecutableRangeEnd = SavedExecRangeEnd;
  ExecutableRangeWritable = SavedExecRangeWritable;
  ExecutableRangeNeedsInlineSMCChecks = SavedExecRangeInlineSMC;

  if (!Matched) {
    return false;
  }

  // Commit callee code pages to BlockInfo.CodePages so SMC / mprotect / munmap invalidation
  // on any page of the inlined leaf invalidates this caller multiblock.
  for (size_t i = 0; i < LeafPageCount; ++i) {
    RecordCodePage(LeafPages[i]);
  }

  Leaf.IsDiskCacheWindowed = (TargetRIP >= EntryPoint && TargetRIP + Leaf.Size <= EntryPoint + MAX_FORWARD_BRANCH_DIST);
  if (Leaf.IsDiskCacheWindowed) {
    DecodedMaxAddress = std::max(DecodedMaxAddress, TargetRIP + Leaf.Size);
  } else {
    BlockInfo.HasNonDiskCacheableInline = true;
  }
  if (TargetRIP < CallPC || !Leaf.IsDiskCacheWindowed) {
    BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, CallPC);
  }

  BlockInfo.InlinedLeaves.emplace(CallPC, Leaf);
  TotalInstructions += Leaf.NumBodyInstructions;
  return true;
}

void Decoder::BranchTargetInMultiblockRange() {
  if (!CTX->Config.Multiblock) {
    return;
  }

  // If the RIP setting is conditional AND within our symbol range then it can be considered for multiblock
  uint64_t TargetRIP = 0;
  const auto GPRSize = GetGPROpSize();
  bool Conditional = true;
  const auto InstEnd = DecodeInst->PC + DecodeInst->InstSize;

  if (DecodeInst->TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_CALL) {
    if (ExecutableRangeWritable && CTX->AreMonoHacksActive()) {
      // Mono generated code often contains noreturn calls with garbage following them, and calls are always backpatched
      // after CIL compilation leading to n recompiles for a multiblock with n calls. Choose to minimize stutters over
      // raw performance and disable tracking past calls for mono generated code.
      return;
    }

    if (Kind == UnitKind::Counted) {
      AddBranchTarget(InstEnd);
      return;
    }

    // Compilers pad after a call that doesn't return, because the next function starts there. A third of the functions in optimised
    // C++ end this way (_Unwind_Resume, __assert_fail, __stack_chk_fail). Going on would translate the next function, and from there
    // the one after it, up to MaxInst. Getting this wrong for a call that does return only costs a compile when it returns.
    auto PeekAfterNopPrefixes = [this](uint8_t StartOffset, uint8_t& PrefixCount) {
      PrefixCount = 0;
      auto Byte = PeekByte(StartOffset);
      while ((Byte == 0x66 || Byte == 0x2E) && PrefixCount < MAX_INST_SIZE) {
        Byte = PeekByte(static_cast<uint8_t>(StartOffset + (++PrefixCount)));
      }
      return Byte;
    };

    uint8_t PrefixBytes = 0;
    const auto NextByte = PeekAfterNopPrefixes(0, PrefixBytes);
    if (!NextByte || NextByte == 0xCC || (NextByte == 0x0F && PeekByte(static_cast<uint8_t>(PrefixBytes + 1)) == 0x1F)) {
      return;
    }
    if (NextByte == 0x90) {
      // Only treat a plain 0x90 as inter-function alignment padding when it has NOP prefixes (e.g. 66 90),
      // pads to a 16-byte boundary, or is followed by more padding/unreadable memory. .NET CoreCLR emits a
      // lone unaligned 0x90 after returning calls; stopping there drops CallReturnBlock and breaks CallRetStack.
      if (PrefixBytes > 0 || ((InstEnd + 1) & 15) == 0) {
        return;
      }
      uint8_t AfterPrefixes = 0;
      const auto AfterNop = PeekAfterNopPrefixes(1, AfterPrefixes);
      if (!AfterNop || AfterNop == 0x90 || AfterNop == 0xCC ||
          (AfterNop == 0x0F && PeekByte(static_cast<uint8_t>(1 + AfterPrefixes + 1)) == 0x1F)) {
        return;
      }
    }

    AddBranchTarget(InstEnd);
    BlockInfo.EntryPoints.emplace(InstEnd);
    return;
  }

  // Calls are handled above
  switch (DecodeInst->OP) {
  case 0x70 ... 0x7F:   // Conditional JUMP
  case 0x80 ... 0x8F: { // More conditional
    // Source is a literal
    // auto RIPOffset = LoadSource(Op, Op->Src[0], Op->Flags);
    // auto RIPTargetConst = Constant(Op->PC + Op->InstSize);
    // Target offset is PC + InstSize + Literal
    TargetRIP = InstEnd + DecodeInst->Src[0].Literal();
    break;
  }
  case 0xE0 ... 0xE3: // LOOPNE, LOOPE, LOOP, JrCXZ
    // With APFLG, every unit exit writes PF/AF back into NZCV, so a loop split
    // into units at its LOOP/JrCXZ pays that on each iteration.
    if (!CTX->HostFeatures.SupportsAPFLG) {
      return;
    }
    TargetRIP = InstEnd + DecodeInst->Src[0].Literal();
    break;
  case 0xE9:
  case 0xEB: // Both are unconditional JMP instructions
    TargetRIP = InstEnd + DecodeInst->Src[0].Literal();
    Conditional = false;
    break;
  case 0xC2: // RET imm
  case 0xC3: // RET
  default: return; break;
  }

  if (GPRSize == IR::OpSize::i32Bit) {
    // If we are running a 32bit guest then wrap around addresses that go above 32bit
    TargetRIP &= 0xFFFFFFFFU;
  }

  if (Conditional) {
    // If we are conditional then a target can be the instruction past the conditional instruction
    AddBranchTarget(InstEnd);
  }

  // If the target RIP is x86 code within the symbol ranges then we are golden
  // Forbid distant branches to have the cost code better match the guest code layout, avoiding massive (range-wise) code
  // blocks in highly fragmented guest code. Such branches are often not-taken branches to garbage in obfuscated code.
  bool ValidMultiblockMember = TargetRIP >= EntryPoint && TargetRIP < std::min(InstEnd + MAX_FORWARD_BRANCH_DIST, SectionMaxAddress);

#ifdef ARCHITECTURE_arm64ec
  ValidMultiblockMember = ValidMultiblockMember && !RtlIsEcCode(TargetRIP);
#endif

  // How far a counted unit can go back depends on where its function starts, see ForEachSuccessor.
  if (Kind == UnitKind::Counted || ValidMultiblockMember) {
    // Update our conditional branch ranges before we return
    if (Conditional) {
      MaxCondBranchForward = std::max(MaxCondBranchForward, TargetRIP);
      MaxCondBranchBackwards = std::min(MaxCondBranchBackwards, TargetRIP);
    }

    AddBranchTarget(TargetRIP);
  } else {
    // Code a conditional branch leaves the multiblock for, often a cold path placed far away, usually jumps back to the instruction
    // after the branch. Make that an entry point, so the jump back runs this translation rather than translating from there again.
    if (Conditional) {
      BlockInfo.EntryPoints.emplace(InstEnd);
    }
    if (ExternalBranches) {
      ExternalBranches->insert(TargetRIP);
    }
  }
}

bool Decoder::IsBranchMonoTailcall(uint64_t NumInstructions) const {
  // While the mono call backpatching block can easily be detected due it being the only one to contain SMC-faulting
  // atomics, that can't be said for the tailcall jump backpatcher which has changed several times across versions and
  // can be partially inlined. To work around this, instead detect the tailcall site itself and force full non-signal-based
  // SMC detection for that single block.
  if (!ExecutableRangeWritable) {
    // We only care about jitted code
    return false;
  }

  // See mini-{amd64,x86}.c in the mono codebase, specifically where METHOD_JUMP patches are emitted.
  if (GetGPROpSize() == IR::OpSize::i32Bit) {
    // Matches:
    // LEAVE
    // <none> / NOP / MOV EAX, EAX / LEA EBP, [EBP+0]
    // JMP imm32
    if (DecodeInst->OP != 0xE9 || NumInstructions < 2) {
      return false;
    }

    auto PrevInst = std::prev(DecodeInst);
    if (PrevInst->OP == 0xC9) {
      return true;
    }

    if (NumInstructions < 3 || std::prev(PrevInst)->OP != 0xC9) {
      return false;
    }

    return PrevInst->OP == 0x90 || (PrevInst->OP == 0x8B && PrevInst->ModRM == 0xC0) ||
           (PrevInst->OP == 0x8D && PrevInst->ModRM == 0x6D && PrevInst->Src[1].IsLiteral() && PrevInst->Src[1].Literal() == 0);
  } else {
    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;
    if (DecodeInst->OPRaw == 0xFF && ModRM.reg == 4 && DecodeInst->Src[0].IsGPR()) {
      if (DecodeInst->Src[0].Data.GPR.GPR == FEXCore::X86State::REG_RAX) {
        // Found in versions of mono from 2024 onwards - matches:
        // REX.W JMP rax
        return (DecodeInst->Flags & (DecodeFlags::FLAG_REX_PREFIX | DecodeFlags::FLAG_REX_WIDENING | DecodeFlags::FLAG_REX_XGPR_B |
                                     DecodeFlags::FLAG_REX_XGPR_X | DecodeFlags::FLAG_REX_XGPR_R)) ==
               (DecodeFlags::FLAG_REX_PREFIX | DecodeFlags::FLAG_REX_WIDENING);
      } else if (NumInstructions > 1 && DecodeInst->Src[0].Data.GPR.GPR == FEXCore::X86State::REG_R11) {
        // Found in older versions of mono - match:
        // MOV r11, imm64
        // JMP r11
        auto PrevInst = std::prev(DecodeInst);
        return PrevInst->OP == 0xBB && PrevInst->Dest.IsGPR() && PrevInst->Dest.Data.GPR.GPR == FEXCore::X86State::REG_R11;
      }
    }
  }

  return false;
}

bool Decoder::InstCanContinue() const {
  if (DecodeInst->PC + DecodeInst->InstSize == NextBlockStartAddress) {
    return false;
  }

  if (!(DecodeInst->TableInfo->Flags & (FEXCore::X86Tables::InstFlags::FLAGS_BLOCK_END | FEXCore::X86Tables::InstFlags::FLAGS_SETS_RIP))) {
    return true;
  }

  uint64_t TargetRIP = 0;
  const auto GPRSize = GetGPROpSize();

  if (DecodeInst->OP == 0xE8) { // Call - immediate target
    const uint64_t NextRIP = DecodeInst->PC + DecodeInst->InstSize;
    TargetRIP = DecodeInst->PC + DecodeInst->InstSize + DecodeInst->Src[0].Literal();

    if (GPRSize == IR::OpSize::i32Bit) {
      // If we are running a 32bit guest then wrap around addresses that go above 32bit
      TargetRIP &= 0xFFFFFFFFU;
    }

    if (TargetRIP == NextRIP) {
      // Optimize the case that the instruction is jumping just after itself.
      // This is a GOT calculation which we can optimize out.
      // Optimization occurs inside of the OpDispatcher implementation
      return true;
    }
  }

  return false;
}

fextl::vector<Decoder::DecodedBlocks>::iterator Decoder::FirstBlockFrom(uint64_t Address) {
  auto& Blocks = BlockInfo.Blocks;
  // The lowest address is always decoded next. So there are only blocks after it, or after its targets, if a branch went backwards.
  if (Blocks.empty() || Blocks.back().Entry < Address) {
    return Blocks.end();
  }
  return std::lower_bound(Blocks.begin(), Blocks.end(), Address, [](const auto& Block, uint64_t Entry) { return Block.Entry < Entry; });
}

void Decoder::AddBranchTarget(uint64_t Target) {
  if (Kind == UnitKind::Counted) {
    // Every branch leaves the unit. Only keep where to.
    if (NumSuccessors < Successors.size()) {
      Successors[NumSuccessors++] = Target;
    }
    return;
  }

  if (VisitedBlocks.contains(Target)) {
    return;
  }

  auto BlockSuccIt = FirstBlockFrom(Target);

  LOGMAN_THROW_A_FMT(BlockSuccIt == BlockInfo.Blocks.end() || BlockSuccIt->Entry != Target, "unexpected");

  if (BlockSuccIt != BlockInfo.Blocks.begin()) {
    auto BlockIt = std::prev(BlockSuccIt);
    if (BlockIt->Entry + BlockIt->Size > Target) {
      uint64_t SplitIdx = 0;
      uint64_t SplitAddr = BlockIt->Entry;
      // Find the instruction boundary of the split
      for (; SplitIdx < BlockIt->NumInstructions && SplitAddr < Target; SplitIdx++) {
        SplitAddr += BlockIt->DecodedInstructions[SplitIdx].InstSize;
      }
      uint64_t SplitOffset = SplitAddr - BlockIt->Entry;

      LOGMAN_THROW_A_FMT(SplitIdx != 0, "unexpected");

      if (SplitAddr == Target) {
        // Split at the boundary
        DecodedBlocks SplitBlock {
          .Entry = SplitAddr,
          .Size = BlockIt->Size - SplitOffset,
          .NumInstructions = BlockIt->NumInstructions - SplitIdx,
          .DecodedInstructions = BlockIt->DecodedInstructions + SplitIdx,
          .BlockStatus = BlockIt->BlockStatus,
          .ForceFullSMCDetection = BlockIt->ForceFullSMCDetection,
        };

        if (BlockIt->DataMasks.size()) {
          auto MaskIt = std::lower_bound(BlockIt->DataMasks.begin(), BlockIt->DataMasks.end(), SplitAddr,
                                         [](const DataMask& Mask, uint64_t Addr) { return Mask.FieldAddress < Addr; });
          SplitBlock.DataMasks.assign(MaskIt, BlockIt->DataMasks.end());
          BlockIt->DataMasks.erase(MaskIt, BlockIt->DataMasks.end());
        }

        BlockIt->Size = SplitOffset;
        BlockIt->NumInstructions = SplitIdx;

        BlockInfo.Blocks.insert(BlockSuccIt, SplitBlock);
      } // else misaligned, leave as a branch out of the block

      // If we split a block then the target has already been visited as part of that, if it was
      // misaligned the jump will just leave the multiblock, mark it as visited to avoid running
      // this code path again and just bail out early.
      VisitedBlocks.insert(Target);
      return;
    }
  }

  CurrentBlockTargets.insert(Target);
  if (Target >= DecodeInst->PC + DecodeInst->InstSize && Target < NextBlockStartAddress) {
    NextBlockStartAddress = Target;
  }
}

const Decoder::DecodeStream Decoder::AdjustAddrForSpecialRegion(const uint8_t* _InstStream, uint64_t EntryPoint, uint64_t RIP) {
  constexpr uint64_t VSyscall_Base = 0xFFFF'FFFF'FF60'0000ULL;
  constexpr uint64_t VSyscall_End = VSyscall_Base + 0x1000;

  // Guest addresses may be below the entry point. Rebase in integer space so an
  // identity mapping never forms an intermediate pointer before the stream.
  const auto* Stream = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(_InstStream) - EntryPoint + RIP);

  if (BlockInfo.Is64BitMode && CTX->HostFeatures.ProcessFeatures.HostType == FEXCore::HostFeatures::HostTypeEnum::Linux &&
      RIP >= VSyscall_Base && RIP < VSyscall_End) {
    // VSyscall
    // This doesn't exist on AArch64 and on x86_64 hosts this is emulated with faults to a region mapped with --xp permissions
    // Offset     0: vgettimeofday
    // Offset 0x400: vtime
    // Offset 0x800: vgetcpu
    uint64_t Offset = RIP - VSyscall_Base;
    return DecodeStream {
      .InstStream = Stream,
      .AdjustedInstStream = VSyscallData + Offset,
    };
  }

  return DecodeStream {
    .InstStream = Stream,
    .AdjustedInstStream = Stream,
  };
}

bool Decoder::CheckIfCacheable(FEXCore::Core::InternalThreadState& Thread, const uint8_t* InstStream, uint64_t PC, uint64_t MaxInst) {
  SetupDecodeInstructionsAtEntry(&Thread, PC, MaxInst);
  DecodeLoop(InstStream);
  bool Uncacheable = HitBadRelocation;
  DelayedDisownBuffer();
  return !Uncacheable;
}

void Decoder::DetectDataMasks(uint64_t OpAddress, DecodedBlocks& Block) {
  FEXCore::X86Tables::DecodedOperand* LiteralToPatch = nullptr;

  // cmp *, imm8 - seen varying in mono jitted code (anonymous mappings with MonoHacks active only)
  if (!IsFileBacked && CTX->AreMonoHacksActive()) {
    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;
    if ((DecodeInst->OPRaw == 0x80 || DecodeInst->OPRaw == 0x83) && ModRM.reg == 7 && LastFieldReadSize == 1) {
      for (auto& Src : DecodeInst->Src) {
        if (Src.IsLiteral()) {
          LiteralToPatch = &Src;
          break;
        }
      }
      if (LiteralToPatch && LiteralToPatch->Literal() != 0) {
        Block.DataMasks.push_back({OpAddress + LastFieldReadOffset, DataMaskType::MOV, LastFieldReadSize});

        LiteralToPatch->Type = X86Tables::DecodedOperand::OpType::LiteralPatchable;
        LiteralToPatch->Data.LiteralPatchable.FieldOffset = LastFieldReadOffset;
        LiteralToPatch->Data.LiteralPatchable.Width = LastFieldReadSize;
      }
    }
  }

  if (LastFieldReadSize < 4) {
    return;
  }

  DataMaskType Type = DataMaskType::NONE;

  // In 64-bit code (both file-backed images and anonymous JIT/unpacked mappings),
  // 32-bit immediates and GPR-indirect/SIB disp32 offsets cannot carry 64-bit runtime
  // pointers or DIR64 ASLR relocations. Leaving 64-bit imm32 and GPR/SIB disp32 unmasked
  // avoids 2-insn padded _PatchableGuestData slots (trailing nop), preserves Constant()
  // pooling, AddrCache folding, and RA rematerialization. 64-bit imm64, RIP-relative
  // disp32, and branch offsets remain masked for DiskCache reuse.
  const bool Exempt64Bit32 = BlockInfo.Is64BitMode;

  // imm32 or imm64 at the end type instructions.
  if ((!Exempt64Bit32 || LastFieldReadSize >= 8) && (DecodeInst->TableInfo->Flags & X86Tables::InstFlags::FLAGS_LITERAL_PATCHABLE)) {
    for (auto& Src : DecodeInst->Src) {
      if (Src.IsLiteral()) {
        LiteralToPatch = &Src;
        break;
      }
    }
    if (DecodeInst->Dest.IsLiteral()) {
      LiteralToPatch = &DecodeInst->Dest;
    }

    // Heuristic: small signed immediates (stack adjustments, masks, counts, sentinels like -1)
    // are almost always part of the code logic rather than patchable runtime values.
    if (LiteralToPatch) {
      constexpr int64_t SmallLiteralThreshold = 0x10000;
      const int64_t SignedVal = LastFieldReadSize == 4 ? static_cast<int64_t>(static_cast<int32_t>(LiteralToPatch->Literal())) :
                                                         static_cast<int64_t>(LiteralToPatch->Literal());
      if (SignedVal > -SmallLiteralThreshold && SignedVal < SmallLiteralThreshold) {
        LiteralToPatch = nullptr;
      }
    }
    if (LiteralToPatch) {
      Type = DataMaskType::MOV;
    }
  }

  // anything that has a patchable disp32
  bool TryDisp = DecodeInst->Flags & X86Tables::DecodeFlags::FLAG_DECODED_MODRM;
  if (TryDisp) {
    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;
    {
      // todo we could handle both imm + disp with more load tracking
      bool FoundLiteral = false;
      FEXCore::X86Tables::DecodedOperand* OpToPatch = nullptr;
      for (auto& Src : DecodeInst->Src) {
        if (Src.IsLiteral()) {
          FoundLiteral = true;
          break;
        }
        if (Src.IsRIPRelative() || Src.IsGPRIndirect() || Src.IsSIB()) {
          OpToPatch = &Src;
        }
      }
      if (DecodeInst->Dest.IsLiteral()) {
        FoundLiteral = true;
      }
      if (DecodeInst->Dest.IsRIPRelative() || DecodeInst->Dest.IsGPRIndirect() || DecodeInst->Dest.IsSIB()) {
        OpToPatch = &DecodeInst->Dest;
      }
      if (!FoundLiteral && OpToPatch) {
        constexpr int32_t SmallDispThreshold = 0x10000;
        if (DecodeInst->TableInfo->OpcodeDispatcher.OpDispatch == &IR::OpDispatchBuilder::NOPOp) {
          // if it's a nop disp, only mask data out, no other action required
          Type = DataMaskType::NOP;
        } else if (OpToPatch->IsRIPRelative()) {
          Type = DataMaskType::DISP;
          OpToPatch->Data.RIPLiteral.PatchableDisp = true;
          OpToPatch->Data.RIPLiteral.DispOffset = LastFieldReadOffset;
        } else if (!Exempt64Bit32 && OpToPatch->IsGPRIndirect()) {
          // filter out disp8 and small signed disp32 struct/stack offsets
          if (!(ModRM.mod == 1)) {
            const int32_t Disp = static_cast<int32_t>(OpToPatch->Data.GPRIndirect.Displacement);
            if (Disp <= -SmallDispThreshold || Disp >= SmallDispThreshold) {
              Type = DataMaskType::DISP;
              OpToPatch->Data.GPRIndirect.PatchableDisp = true;
              OpToPatch->Data.GPRIndirect.DispOffset = LastFieldReadOffset;
            }
          }
        } else if (!Exempt64Bit32 && OpToPatch->IsSIB()) {
          FEXCore::X86Tables::SIBDecoded SIB;
          SIB.Hex = DecodeInst->SIB;
          // two disp32 cases here; exempt small signed disp32 struct/stack/TEB offsets
          if (ModRM.mod == 0b10 || (ModRM.mod == 0 && SIB.base == 0b101)) {
            const int32_t Disp = static_cast<int32_t>(OpToPatch->Data.SIB.Offset);
            if (Disp <= -SmallDispThreshold || Disp >= SmallDispThreshold) {
              Type = DataMaskType::DISP;
              OpToPatch->Data.SIB.PatchableDisp = true;
              OpToPatch->Data.SIB.DispOffset = LastFieldReadOffset;
            }
          }
        }
      }
    }
  }
  // jmp/call branches that use a literal rip-relative offset
  // some of those may be inlined by multiblock and will be cleaned up at decode end
  if (DecodeInst->TableInfo->Flags & X86Tables::InstFlags::FLAGS_SETS_RIP && DecodeInst->Src[0].IsLiteral() && DecodeInst->Src[0].Literal() != 0) {
    LiteralToPatch = &DecodeInst->Src[0];
    Type = DataMaskType::BRANCH;
  }

  // todo add a bunch more

  if (Type != DataMaskType::NONE) {
    Block.DataMasks.push_back({OpAddress + LastFieldReadOffset, Type, LastFieldReadSize});

    if (LiteralToPatch) {
      LiteralToPatch->Type = X86Tables::DecodedOperand::OpType::LiteralPatchable;
      LiteralToPatch->Data.LiteralPatchable.FieldOffset = LastFieldReadOffset;
      LiteralToPatch->Data.LiteralPatchable.Width = LastFieldReadSize;
    }
  }
}

void Decoder::PruneInlinedBranchDataMasks() {
  for (auto& Block : BlockInfo.Blocks) {
    if (!Block.DataMasks.size()) {
      continue;
    }
    const auto& LastInst = Block.DecodedInstructions[Block.NumInstructions - 1];
    const auto& LastMask = Block.DataMasks.back();

    if (LastMask.Type != DataMaskType::BRANCH) {
      continue;
    }

    const uint64_t NextInst = LastInst.PC + LastInst.InstSize;
    if (LastMask.FieldAddress < LastInst.PC || LastMask.FieldAddress + LastMask.ValueSize > NextInst) {
      continue;
    }

    if (std::ranges::binary_search(BlockInfo.Blocks, NextInst + LastInst.Src[0].Data.LiteralPatchable.Value, std::less {}, &DecodedBlocks::Entry)) {
      Block.DataMasks.pop_back();
    }
  }
}

void Decoder::DecodeLoop(const uint8_t* _InstStream, uint64_t GuestSizePause) {
  // counter-intuitively, the masks are also needed for lookup on anon prefix decodes, not just stores
  const bool WantsDataMasks = CTX->DiskCache.CanHaveBlock(IsFileBacked);
  const bool CanDedupBlock = !WantsDataMasks && (IsFileBacked ? !CTX->RequiresRelocatableConstants() : !CTX->CodeCache.IsGeneratingCache);

  while (!FinalInstruction && (Paused || !BlocksToDecode.empty())) {
    bool Pausing = false;
    fextl::vector<DecodedBlocks>::iterator BlockIt;
    if (!Paused || BlockResume == -1) {
      uint64_t RIPToDecode = BlocksToDecode.PopMin();
      VisitedBlocks.emplace(RIPToDecode);

      // Leave code that is already translated as an exit, which block linking turns into a branch to that translation. Decoding it
      // again would translate it twice: a branch back into a large multiblock would translate everything after it once more.
      // The code caches need multiblocks that do not depend on what else ran before, so they keep decoding.
      // Code that counts how often it runs doesn't matter here, as it runs only a few times.
      if (!EntryBlock && CanDedupBlock &&
          (CTX->Config.HotCount() > 0 ? Thread->LookupCache->HasFinalBlock(RIPToDecode) : Thread->LookupCache->FindBlock(Thread, RIPToDecode) != 0)) {
        Paused = false;
        continue;
      }

      auto BlockSuccIt = FirstBlockFrom(RIPToDecode);

      LOGMAN_THROW_A_FMT(BlockSuccIt == BlockInfo.Blocks.end() || BlockSuccIt->Entry != RIPToDecode, "unexpected");

      NextBlockStartAddress = ~0ULL;
      if (!BlocksToDecode.empty()) {
        // We just popped the lowest, the back is now the second lowest
        NextBlockStartAddress = BlocksToDecode.Min();
      }
      if (BlockSuccIt != BlockInfo.Blocks.end() && BlockSuccIt->Entry < NextBlockStartAddress) {
        NextBlockStartAddress = BlockSuccIt->Entry;
      }

      LOGMAN_THROW_A_FMT(NextBlockStartAddress == ~0ULL || NextBlockStartAddress > RIPToDecode, "unexpected");

      // Insert the block now so it can be looked up and split if necessary on a backward edge
      BlockIt = BlockInfo.Blocks.emplace(BlockSuccIt);

      BlockIt->Entry = RIPToDecode;
      BlockIt->Size = 0;
      BlockIt->IsEntryPoint = EntryBlock;

      PCOffset = 0;
      BlockStartOffset = DecodedSize;
      EraseBlock = true; // Unset once the block contains an instruction

      BlockIt->DecodedInstructions = &DecodedBuffer[BlockStartOffset];
      BlockIt->NumInstructions = 0;

      // Do a bit of pointer math to figure out where we are in code
      InstStream = AdjustAddrForSpecialRegion(_InstStream, EntryPoint, RIPToDecode);
    } else if (BlockResume != -1) {
      BlockIt = BlockInfo.Blocks.begin() + BlockResume;
      BlockResume = -1;
    }

    Paused = false;

    while (1) {
      InstructionSize = 0;
      // The peeks below run before DecodeInstruction resets this, so the last block's NoExec must not leak into them.
      HitNonExecutableRange = false;

      // MAX_INST_SIZE assumes worst case
      auto OpAddress = BlockIt->Entry + PCOffset;
      auto OpMaxAddress = OpAddress + MAX_INST_SIZE - 1;

      auto OpMinPage = OpAddress & FEXCore::Utils::FEX_PAGE_MASK;
      auto OpMaxPage = OpMaxAddress & FEXCore::Utils::FEX_PAGE_MASK;

      // A page has to be protected before something gets decoded from it. If it is, then this already reads the instruction.
      const bool Fetched = OpMinPage == CurrentCodePage && FetchInstruction();
      const auto StartsWithNullBytes = [&] {
        return Fetched ? (Instruction[0] | Instruction[1]) == 0 : PeekByte(0).value_or(0) == 0 && PeekByte(1).value_or(0) == 0;
      };

      if (!EntryBlock && OpMinPage == OpMaxPage && StartsWithNullBytes()) [[unlikely]] {
        // End the multiblock early if we hit 2 consecutive null bytes (add [rax], al) in the same page with the
        // assumption we are most likely trying to explore garbage code.
        // Nothing is translated from these bytes, so their page doesn't need to be added (and protected) first.
        break;
      }

      // Before any byte of the instruction is read
      if (OpMinPage != CurrentCodePage) {
        ProtectCodePage(OpMinPage);
      }

      if (OpMaxPage != CurrentCodePage) {
        ProtectCodePage(OpMaxPage);
      }

      LastFieldReadSize = 0;
      BlockIt->BlockStatus = DecodeInstruction(OpAddress, Fetched);
      if (HitBadRelocation) {
        BlockInfo.TotalInstructionCount = 0;
        BlockInfo.Blocks = {*BlockIt};
        BlockInfo.EntryPoints.clear();
        BlockInfo.CodePages.clear();
        return;
      }
      uint64_t OpEndAddress = OpAddress + DecodeInst->InstSize;

      DecodedMinAddress = std::min(DecodedMinAddress, OpAddress);
      DecodedMaxAddress = std::max(DecodedMaxAddress, OpEndAddress);

      if (OpEndAddress > NextBlockStartAddress && !(EntryBlock && EraseBlock)) {
        // This instruction would overlap with another so skip adding it to the multiblock. The first one of the unit has to stay, though:
        // the second entry can be inside of it, and nothing can be translated without the entry block.
        break;
      }

      EraseBlock = false; // Block contains at least one valid instruction, so unset erase
      ++TotalInstructions;
      ++DecodedSize;
      ++BlockIt->NumInstructions;
      BlockIt->Size += DecodeInst->InstSize;

      if (HitInlineSMCCheckRange) {
        BlockIt->ForceFullSMCDetection = true;
      }

      // if we weren't provided relocations (guest JIT), try to detect what we can
      if (WantsDataMasks && BlockIt->BlockStatus == DecodedBlockStatus::SUCCESS && BlockInfo.Is64BitMode && !Relocations &&
          !BlockIt->ForceFullSMCDetection) {
        DetectDataMasks(OpAddress, *BlockIt);
      }

      // Can not continue this block at all on invalid instruction
      if (BlockIt->BlockStatus != DecodedBlockStatus::SUCCESS) [[unlikely]] {
        if (!EntryBlock && BlockIt->BlockStatus != DecodedBlockStatus::BAD_RELOCATION) {
          // In multiblock configurations, we can early terminate any non-entrypoint blocks with the expectation that this won't get hit.
          // Improves compile-times.
          // Just need to undo additions that this block decoding has caused.
          for (auto It = BlockInfo.InlinedLeaves.begin(); It != BlockInfo.InlinedLeaves.end();) {
            if (It->first >= BlockIt->Entry && It->first < BlockIt->Entry + BlockIt->Size) {
              TotalInstructions -= It->second.NumBodyInstructions;
              It = BlockInfo.InlinedLeaves.erase(It);
            } else {
              ++It;
            }
          }
          TotalInstructions -= BlockIt->NumInstructions;
          DecodedSize = BlockStartOffset;
          InstStream -= PCOffset;
          if (DecodedMaxAddress == OpEndAddress) {
            DecodedMaxAddress -= PCOffset;
          }
          EraseBlock = true;
        } else {
          RecordCodePage(OpMinPage);
          if (OpMaxPage != OpMinPage &&
              (OpAddress + InstructionSize > OpMaxPage ||
               (HitNonExecutableRange && OpAddress + InstructionSize >= OpMaxPage))) {
            RecordCodePage(OpMaxPage);
          }
          LogMan::Msg::EFmt("{} instruction in entry block: {:X}",
                            BlockIt->BlockStatus == DecodedBlockStatus::BREAKPOINT_0       ? "Breakpoint" :
                            BlockIt->BlockStatus == DecodedBlockStatus::BREAKPOINT_1       ? "Breakpoint" :
                            BlockIt->BlockStatus == DecodedBlockStatus::BREAKPOINT_2       ? "Breakpoint" :
                            BlockIt->BlockStatus == DecodedBlockStatus::BREAKPOINT_3       ? "Breakpoint" :
                            BlockIt->BlockStatus == DecodedBlockStatus::INVALID_INST       ? "Invalid" :
                            BlockIt->BlockStatus == DecodedBlockStatus::NOEXEC_INST        ? "NoExec" :
                            BlockIt->BlockStatus == DecodedBlockStatus::BAD_RELOCATION     ? "BadRelocation" :
                            BlockIt->BlockStatus == DecodedBlockStatus::UNIMPLEMENTED_INST ? "Unimplemented" :
                                                                                             "PartialDecode",
                            OpAddress);
        }
        break;
      }

      RecordCodePage(OpMinPage);
      if (OpMaxPage != OpMinPage && OpAddress + InstructionSize > OpMaxPage) {
        RecordCodePage(OpMaxPage);
      }

      bool RewrittenRetpoline = false;
      if ((DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8] || DecodeInst->TableInfo == &X86Tables::BaseOps[0xE9] ||
           DecodeInst->TableInfo == &X86Tables::BaseOps[0xEB]) &&
          (DecodeInst->Src[0].IsLiteral() || DecodeInst->Src[0].IsLiteralPatchable())) {
        const uint64_t LiteralOff =
          DecodeInst->Src[0].IsLiteral() ? DecodeInst->Src[0].Literal() : DecodeInst->Src[0].Data.LiteralPatchable.Value;
        if (LiteralOff != 0) {
          const bool IsCall = DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8];
          const uint64_t TargetRIP = OpEndAddress + LiteralOff;
          RewrittenRetpoline =
            TryRewriteRetpoline(_InstStream, OpAddress, TargetRIP, IsCall, WantsDataMasks, BlockIt->ForceFullSMCDetection, *BlockIt);
        }
      }

      bool InlinedTinyLeafCall = false;
      if (!RewrittenRetpoline && DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8] && DecodeInst->Src[0].IsLiteral() &&
          DecodeInst->Src[0].Literal() != 0) {
        const uint64_t TargetRIP = OpEndAddress + DecodeInst->Src[0].Literal();
        InlinedTinyLeafCall =
          TryInlineTinyLeafCall(_InstStream, OpAddress, OpEndAddress, TargetRIP, WantsDataMasks, BlockIt->ForceFullSMCDetection);
      }

      if (GuestSizePause) {
        if (GuestSizePause > DecodeInst->InstSize) {
          GuestSizePause -= DecodeInst->InstSize;
        } else {
          GuestSizePause = 0;
          Pausing = true;
        }
      }

      // Check if we need to end the entire multiblock
      FinalInstruction = DecodedSize >= MaxInst || DecodedSize >= DefaultDecodedBufferSize || TotalInstructions >= MaxInst;
      if (FinalInstruction) {
        break;
      }

      if (InlinedTinyLeafCall) {
        if (OpEndAddress == NextBlockStartAddress) {
          break;
        }
      } else if (!InstCanContinue()) {
        if (DecodeInst->TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SETS_RIP) {
          // If we have multiblock enabled
          // If the branch target is within our multiblock range then we can keep going on
          // We don't want to short circuit this since we want to calculate our ranges still
          // NOTE: This will invalidate BlockIt, this is fine as we immediately break from the loop and EraseBlock cannot be true
          if (CTX->AreMonoHacksActive() && IsBranchMonoTailcall(BlockIt->NumInstructions)) {
            BlockIt->ForceFullSMCDetection = true;
          }
          BranchTargetInMultiblockRange();
        }

        break;
      }

      PCOffset += DecodeInst->InstSize;
      InstStream += DecodeInst->InstSize;

      if (Pausing) {
        Pausing = false;
        Paused = true;
        BlockResume = BlockIt - BlockInfo.Blocks.begin();
        break;
      }
    }

    if (Paused) {
      break;
    }

    // NOTE: BlockIt is only valid here in the EraseBlock case
    if (EraseBlock) {
      BlockInfo.Blocks.erase(BlockIt);
    } else {
      BlocksToDecode.MergeFrom(CurrentBlockTargets);
    }

    CurrentBlockTargets.clear();
    EntryBlock = false;

    if (Pausing && !BlocksToDecode.empty() && !FinalInstruction) {
      Paused = true;
      BlockResume = -1;
      break;
    }
  }

  if (Paused) {
    return;
  }

  BlockInfo.TotalInstructionCount = TotalInstructions;

  // Both are sorted.
  auto EntryPointIt = BlockInfo.EntryPoints.cbegin();
  const auto EntryPointEnd = BlockInfo.EntryPoints.cend();
  for (auto& Block : BlockInfo.Blocks) {
    while (EntryPointIt != EntryPointEnd && *EntryPointIt < Block.Entry) {
      ++EntryPointIt;
    }
    Block.IsEntryPoint = EntryPointIt != EntryPointEnd && *EntryPointIt == Block.Entry;
  }

  // now that multiblock has settled down, remove any branch masks we put down that didn't end the block
  if (WantsDataMasks) {
    PruneInlinedBranchDataMasks();
  }
}

void Decoder::ProtectCodePage(uint64_t Page) {
  CurrentCodePage = Page;
  if (ProtectCodePages && ProtectedCodePages.insert(Page).second && !Thread->LookupCache->HasCodePage(Page)) {
    // Protect the page before reading it, not after compiling: a write between the two would not fault, and the block would keep
    // the old code. A write after this faults, and its invalidation waits for the compile to finish (CodeInvalidationMutex).
    // If the decode produces no block, the page stays protected without code: the next compile protects it again, and a write
    // takes one extra fault.
    CTX->SyscallHandler->MarkGuestExecutableRange(Thread, Page, FEXCore::Utils::FEX_PAGE_SIZE);
  }
}

void Decoder::RecordCodePage(uint64_t Page) {
  if (Page != LastRecordedCodePage) {
    BlockInfo.CodePages.insert(Page);
    LastRecordedCodePage = Page;
  }
}

void Decoder::SetupDecodeInstructionsAtEntry(FEXCore::Core::InternalThreadState* Thread, uint64_t PC, uint64_t MaxInst, bool Protect,
                                             bool IsFileBacked, UnitKind Kind, uint64_t SecondEntry) {
  FEXCORE_PROFILE_SCOPED("DecodeInstructions");
  this->IsFileBacked = IsFileBacked;
  this->Kind = Kind;
  this->SecondEntry = SecondEntry;
  NumSuccessors = 0;
  AllowTinyLeafInlining = true;
  BlockInfo.TotalInstructionCount = 0;
  BlockInfo.HasNonDiskCacheableInline = false;
  BlockInfo.Blocks.clear();
  BlockInfo.InlinedLeaves.clear();
  BlockInfo.LastFoldedBranch = 0;
  VisitedBlocks.clear();
  CurrentBlockTargets.clear();
  // Reset internal state management
  Paused = false;
  BlockResume = -1;
  DecodedSize = 0;
  if (MaxInst == 0) {
    MaxInst = CTX->Config.MaxInstPerBlock;
  }
  this->MaxInst = MaxInst;
  MaxCondBranchForward = 0;
  MaxCondBranchBackwards = ~0ULL;
  DecodedBuffer = PoolObject.ReownOrClaimBuffer();
  DecodedBufferWritable = PoolObject.GetWritableSize(0) / sizeof(FEXCore::X86Tables::DecodedInst);
  // Protections may have changed since the last decode, and whether code needs inline SMC checks depends on them
  ExecutableRangeBase = 0;
  ExecutableRangeEnd = 0;

  // Decode operating mode from thread's CS segment.
  const auto CSSegment = Core::CPUState::GetSegmentFromIndex(Thread->CurrentFrame->State, Thread->CurrentFrame->State.cs_idx);
  BlockInfo.Is64BitMode = CSSegment->L == 1;
  LOGMAN_THROW_A_FMT(BlockInfo.Is64BitMode == CTX->Config.Is64BitMode, "Expected operating mode to not change at runtime!");

  EntryPoint = PC;
  BlockInfo.EntryPoints.clear();
  BlockInfo.EntryPoints.insert(PC);

  TotalInstructions = 0;

  SectionMinAddress = 0;
  SectionMaxAddress = ~0ULL;
  Relocations = nullptr;

  if (CTX->GetCodeCache().IsGeneratingCache || EnableCodeCacheValidation) {
    // If generating cache, attempt to load section bounds and relocations
    if (auto SectionInfo = CTX->SyscallHandler->LookupExecutableFileSection(Thread, EntryPoint)) {
      SectionMinAddress = SectionInfo->FileStartVA;
      SectionMaxAddress = SectionInfo->EndVA;
      Relocations = &SectionInfo->FileInfo.Relocations;
    }
  }

  DecodedMinAddress = EntryPoint;
  DecodedMaxAddress = EntryPoint;

  // Entry is a jump target
  BlocksToDecode.Reset(PC);
  if (SecondEntry) {
    LOGMAN_THROW_A_FMT(SecondEntry > PC, "A unit starts at its lowest address");
    BlocksToDecode.insert(SecondEntry);
    BlockInfo.EntryPoints.emplace(SecondEntry);
  }

  ProtectCodePages = Protect;
  BlockInfo.CodePages.clear();
  ProtectedCodePages.clear();
  CurrentCodePage = ~0ULL;
  LastRecordedCodePage = ~0ULL;
  ProtectCodePage(PC & FEXCore::Utils::FEX_PAGE_MASK);

  EntryBlock = true;
  FinalInstruction = false;
}

} // namespace FEXCore::Frontend
