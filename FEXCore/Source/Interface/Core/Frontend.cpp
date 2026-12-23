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
#include <FEXCore/Core/Arm64ECEntryThunk.h>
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

static inline uint32_t MapModRMToReg(uint8_t REX, uint8_t bits, bool HighBits, bool HasREX, bool HasXMM, bool HasMM, uint8_t InvalidOffset = 16) {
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

  BlockInfo.Blocks.reserve(32);
  BlockInfo.EntryPoints.reserve(16);
  BlockInfo.CodePages.reserve(8);
  BlockInfo.InlinedLeafInstructions.reserve(64);
  BlockInfo.InlinedLeafBlocks.reserve(16);
  CurrentBlockTargets.reserve(16);
  BlocksToDecode.reserve(32);
  VisitedBlocks.reserve(32);
  ProtectedCodePages.reserve(8);
  FailedInlineLeafTargets.reserve(16);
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
      FastBufAddr = 0;
      FastBufEnd = 0;
      FastPtr = nullptr;
      FastLimit = 0;
      // Return the number of bytes that couldn't be decoded.
      return -(Size - RemainingSize);
    }

    if (ExecutableRangeNeedsInlineSMCChecks) {
      FastBufAddr = 0;
      FastBufEnd = 0;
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

[[gnu::noinline]] void Decoder::BackfillInstBytes() {
  if (InstructionSize > 0) {
    const size_t Count = std::min<size_t>(InstructionSize, MAX_INST_SIZE);
    if (FastPtr && Count <= FastLimit) {
      std::memcpy(Instruction.data(), FastPtr, Count);
    } else {
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(Instruction.data(), InstStream.AdjustedInstStream, Count);
    }
  }
  RecordInstBytes = true;
  FastPtr = nullptr;
  FastLimit = 0;
}

[[gnu::noinline]] void Decoder::BackfillBlockInstCRCs(const uint8_t* BaseInstStream, DecodedBlocks& Block, uint64_t Count) {
  if (FullSMCChecks) {
    return;
  }
  std::array<uint8_t, MAX_INST_SIZE> Buf;
  for (uint64_t i = 0; i < Count; ++i) {
    auto& Inst = Block.DecodedInstructions[i];
    if (Inst.ValidateSize > 0 && Inst.ValidateSize <= MAX_INST_SIZE) {
      const auto Stream = AdjustAddrForSpecialRegion(BaseInstStream, EntryPoint, Inst.PC);
      const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(Buf.data(), Stream.AdjustedInstStream, Inst.ValidateSize);
      Inst.InstCRC = Copied == Inst.ValidateSize ? FEXCore::Utils::crc32(Buf.data(), Inst.ValidateSize) : 0;
    }
  }
}

[[gnu::noinline]] void Decoder::RefillFastBuf(uint64_t PC) {
  const uint64_t PageEnd = (PC & FEXCore::Utils::FEX_PAGE_MASK) + FEXCore::Utils::FEX_PAGE_SIZE;
  const uint64_t LimitAddr = std::min(PageEnd, ExecutableRangeEnd);
  const size_t Want = std::min<uint64_t>(FastBuf.size(), LimitAddr - PC);
  const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(FastBuf.data(), InstStream.AdjustedInstStream, Want);
  if (Copied > 0) [[likely]] {
    FastBufAddr = PC;
    FastBufEnd = PC + Copied;
    FastPtr = FastBuf.data();
    FastLimit = static_cast<uint8_t>(std::min<size_t>(MAX_INST_SIZE, Copied));
  } else {
    FastBufAddr = 0;
    FastBufEnd = 0;
    ExecutableRangeBase = 0;
    ExecutableRangeEnd = 0;
    FastPtr = nullptr;
    FastLimit = 0;
  }
}

inline uint8_t Decoder::ReadByte() {
  if (InstructionSize < FastLimit) [[likely]] {
    return FastPtr[InstructionSize++];
  }
  return ReadByteSlow();
}

[[gnu::noinline]] uint8_t Decoder::ReadByteSlow() {
  std::optional<uint8_t> Byte = PeekByte(0);
  if (!Byte || InstructionSize == MAX_INST_SIZE) {
    HitNonExecutableRange = true;
    // Pretend we read 0, the main decode loop will see HitNonExecutableRange and rollback the instruction.
    return 0;
  }

  if (RecordInstBytes || HitInlineSMCCheckRange) [[unlikely]] {
    if (!RecordInstBytes) [[unlikely]] {
      BackfillInstBytes();
    }
    Instruction[InstructionSize] = *Byte;
  } else if (InstructionSize == 0 && !HasDebugBreakpoints && !Relocations && !ExecutableRangeNeedsInlineSMCChecks &&
             InstStream.AdjustedInstStream == InstStream.InstStream) {
    const uint64_t PC = reinterpret_cast<uint64_t>(InstStream.InstStream);
    if (PC >= ExecutableRangeBase && PC < ExecutableRangeEnd) {
      RefillFastBuf(PC);
    }
  }
  InstructionSize++;
  return *Byte;
}

std::optional<uint8_t> Decoder::PeekByte(uint8_t Offset) {
  const uint64_t ByteAddress = reinterpret_cast<uint64_t>(InstStream.InstStream + InstructionSize + Offset);
  if (ByteAddress >= FastBufAddr && ByteAddress < FastBufEnd && !HasDebugBreakpoints && !HitNonExecutableRange &&
      InstStream.AdjustedInstStream == InstStream.InstStream && (ByteAddress & FEXCore::Utils::FEX_PAGE_MASK) == CurrentCodePage) [[likely]] {
    return FastBuf[ByteAddress - FastBufAddr];
  }
  if (CheckRangeExecutable(ByteAddress, 1) == 1) {
    const int32_t Byte = FEXCore::FaultSafeGuestRead::ReadGuestByte(&InstStream.AdjustedInstStream[InstructionSize + Offset]);
    if (Byte < 0) [[unlikely]] {
      ExecutableRangeBase = 0;
      ExecutableRangeEnd = 0;
      FastBufAddr = 0;
      FastBufEnd = 0;
      return std::nullopt;
    }
    return static_cast<uint8_t>(Byte);
  } else {
    return std::nullopt;
  }
}

inline std::pair<uint64_t, bool> Decoder::ReadData(uint8_t Size) {
  LOGMAN_THROW_A_FMT(Size != 0 && Size <= sizeof(uint64_t), "Unknown data size to read");

  if (static_cast<size_t>(InstructionSize) + Size <= FastLimit) [[likely]] {
    LastFieldReadOffset = InstructionSize;
    LastFieldReadSize = Size;
    uint64_t Res;
    const uint8_t* Src = FastPtr + InstructionSize;
    if (Size == 4) {
      uint32_t V;
      std::memcpy(&V, Src, 4);
      Res = V;
    } else if (Size == 1) {
      Res = *Src;
    } else if (Size == 2) {
      uint16_t V;
      std::memcpy(&V, Src, 2);
      Res = V;
    } else if (Size == 8) {
      std::memcpy(&Res, Src, 8);
    } else {
      Res = 0;
      std::memcpy(&Res, Src, Size);
    }
    InstructionSize += Size;
    return {Res, false};
  }
  return ReadDataSlow(Size);
}

[[gnu::noinline]] std::pair<uint64_t, bool> Decoder::ReadDataSlow(uint8_t Size) {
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
      FastBufAddr = 0;
      FastBufEnd = 0;
      ReadableSize = -static_cast<int32_t>(Copied);
      BytesRead = Copied;
      if ((RecordInstBytes || HitInlineSMCCheckRange) && Copied > 0 && InstructionSize < MAX_INST_SIZE) {
        if (!RecordInstBytes) {
          BackfillInstBytes();
        }
        std::memcpy(&Instruction[InstructionSize], &Res, std::min<size_t>(Copied, MAX_INST_SIZE - InstructionSize));
      }
      Res = 0;
    } else if ((RecordInstBytes || HitInlineSMCCheckRange) && InstructionSize < MAX_INST_SIZE) [[unlikely]] {
      if (!RecordInstBytes) [[unlikely]] {
        BackfillInstBytes();
      }
      std::memcpy(&Instruction[InstructionSize], &Res, std::min<size_t>(Size, MAX_INST_SIZE - InstructionSize));
    }
  } else if (BytesRead > 0 && Address + Size >= Address && InstructionSize < MAX_INST_SIZE) {
    // Copy the readable prefix into Instruction so InstCRC on PARTIAL_DECODE_INST matches the
    // bytes validated by _ValidateCode, without double-reading live memory.
    if (HitInlineSMCCheckRange && !RecordInstBytes) {
      BackfillInstBytes();
    }
    const size_t CopySize = std::min<size_t>({BytesRead, static_cast<size_t>(Size), MAX_INST_SIZE - InstructionSize});
    const size_t Copied =
      FEXCore::FaultSafeGuestRead::CopyGuestBytes(&Instruction[InstructionSize], &InstStream.AdjustedInstStream[InstructionSize], CopySize);
    if (Copied != CopySize) [[unlikely]] {
      ExecutableRangeBase = 0;
      ExecutableRangeEnd = 0;
      FastBufAddr = 0;
      FastBufEnd = 0;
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
  Operand->Data.SIB.LiveSMCDispWidth = 0;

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
    Operand->Data.SIB.LiveSMCDispWidth = 0;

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
        ModRM.mod == 0 && SIB.base == 0b101 ? FEXCore::X86State::REG_INVALID : static_cast<uint8_t>(FEXCore::X86State::REG_RAX + ((BaseREX << 3) | SIB.base));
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
    } else {
      Operand->Data.SIB.Offset = 0;
    }
  } else if (ModRM.mod == 0) {
    // Explained in Table 1-14. "Operand Addressing Using ModRM and SIB Bytes"
    if (ModRM.rm == 0b101) {
      // 32bit Displacement
      auto [Literal, IsRelocation] = ReadData(4);
      Operand->Type = IsRelocation ? DecodedOperand::OpType::RIPRelativeRelocation : DecodedOperand::OpType::RIPRelative;
      Operand->Data.RIPLiteral.Value = Literal;
      Operand->Data.RIPLiteral.PatchableDisp = false;
      Operand->Data.RIPLiteral.LiveSMCDispWidth = 0;
    } else {
      // Register-direct addressing
      const uint8_t BaseREX = (DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B) != 0 ? 1 : 0;
      Operand->Type = DecodedOperand::OpType::GPRDirect;
      Operand->Data.GPR.HighBits = false;
      Operand->Data.GPR.GPR = static_cast<uint8_t>(FEXCore::X86State::REG_RAX + ((BaseREX << 3) | ModRM.rm));
    }
  } else {
    uint8_t DisplacementSize = ModRM.mod == 1 ? 1 : 4;
    auto [Literal, IsRelocation] = ReadData(DisplacementSize);
    if (DisplacementSize == 1) {
      Literal = static_cast<int8_t>(Literal);
    }

    const uint8_t BaseREX = (DecodeInst->Flags & DecodeFlags::FLAG_REX_XGPR_B) != 0 ? 1 : 0;
    Operand->Type = IsRelocation ? DecodedOperand::OpType::GPRIndirectRelocation : DecodedOperand::OpType::GPRIndirect;
    Operand->Data.GPRIndirect.GPR = static_cast<uint8_t>(FEXCore::X86State::REG_RAX + ((BaseREX << 3) | ModRM.rm));
    Operand->Data.GPRIndirect.Displacement = Literal;
    Operand->Data.GPRIndirect.PatchableDisp = false;
    Operand->Data.GPRIndirect.LiveSMCDispWidth = 0;
  }
}

Decoder::DecodedBlockStatus Decoder::NormalOp(const FEXCore::X86Tables::X86InstInfo* Info, uint16_t Op, DecodedHeader Options) {
  if (Info->Type != FEXCore::X86Tables::TYPE_INST) [[unlikely]] {
    if (Info->Type == FEXCore::X86Tables::TYPE_ARCH_DISPATCHER) {
      // Dispatcher Op.
      // TODO: Move this in to `NormalOpHeader`, Dispatch tables have a bug currently where some subtables don't inherit flags correctly.
      // Can be seen by running FEX asm tests if this is removed.
      return NormalOp(&Info->OpcodeDispatcher.Indirect[BlockInfo.Is64BitMode ? 1 : 0], Op);
    }

    DecodeInst->OP = Op;
    DecodeInst->TableInfo = Info;

    if (Info->Type == FEXCore::X86Tables::TYPE_UNKNOWN || Info->Type == FEXCore::X86Tables::TYPE_INVALID) {
      return DecodedBlockStatus::INVALID_INST;
    }

    if (Info->Type == FEXCore::X86Tables::TYPE_UNIMPLEMENTED) {
      return DecodedBlockStatus::UNIMPLEMENTED_INST;
    }

    LOGMAN_THROW_A_FMT(!(Info->Type >= FEXCore::X86Tables::TYPE_GROUP_1 && Info->Type <= FEXCore::X86Tables::TYPE_GROUP_P),
                       "Group Ops should have been decoded before this!");
  } else {
    DecodeInst->OP = Op;
    DecodeInst->TableInfo = Info;
  }

  const auto InfoFlags = Info->Flags;
  uint32_t InstFlags = DecodeInst->Flags;

  if ((InstFlags & DecodeFlags::FLAG_LOCK) && !(InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_SUPPORTS_LOCK)) [[unlikely]] {
    // Instruction has lock prefix but doesn't support lock.
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  const uint32_t TopOpAddr = FEXCore::X86Tables::DecodeFlags::GetOpAddr(InstFlags, 0);
  const bool HasWideningDisplacement =
    (TopOpAddr & FEXCore::X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST) != 0 || (Options.w && BlockInfo.Is64BitMode);
  const bool HasNarrowingDisplacement = (TopOpAddr & FEXCore::X86Tables::DecodeFlags::FLAG_OPERAND_SIZE_LAST) != 0;

  const bool HasXMMFlags = (InfoFlags & InstFlags::FLAGS_XMM_FLAGS) != 0;
  bool HasXMMSrc = false;
  bool HasXMMDst = false;
  bool HasMMSrc = false;
  bool HasMMDst = false;
  if (HasXMMFlags) [[unlikely]] {
    HasXMMSrc = !(InfoFlags & InstFlags::FLAGS_SF_SRC_GPR) && !(InfoFlags & InstFlags::FLAGS_SF_MMX_SRC);
    HasXMMDst = !(InfoFlags & InstFlags::FLAGS_SF_DST_GPR) && !(InfoFlags & InstFlags::FLAGS_SF_MMX_DST);
    HasMMSrc = !(InfoFlags & InstFlags::FLAGS_SF_SRC_GPR) && (InfoFlags & InstFlags::FLAGS_SF_MMX_SRC);
    HasMMDst = !(InfoFlags & InstFlags::FLAGS_SF_DST_GPR) && (InfoFlags & InstFlags::FLAGS_SF_MMX_DST);
  }

  // Is ModRM present via explicit instruction encoded or REX?
  const bool HasMODRM = (InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_MODRM) != 0;

  const bool HasREX = (InstFlags & DecodeFlags::FLAG_REX_PREFIX) != 0;
  const bool Has16BitAddressing = !BlockInfo.Is64BitMode && (InstFlags & DecodeFlags::FLAG_ADDRESS_SIZE);

  constexpr auto VEXCheckMask = InstFlags::FLAGS_REX_W_0 | InstFlags::FLAGS_REX_W_1 | InstFlags::FLAGS_VEX_L_0 |
                                InstFlags::FLAGS_VEX_L_1 | InstFlags::FLAGS_VEX_SRC_MASK;
  const bool HasVEXMeta = (InfoFlags & VEXCheckMask) != 0 || Options.vvvv != 0;
  if (HasVEXMeta) [[unlikely]] {
    if (Options.w && (InfoFlags & InstFlags::FLAGS_REX_W_0)) {
      return DecodedBlockStatus::INVALID_INST;
    } else if (!Options.w && (InfoFlags & InstFlags::FLAGS_REX_W_1)) {
      return DecodedBlockStatus::INVALID_INST;
    }

    if (Options.L && (InfoFlags & InstFlags::FLAGS_VEX_L_0)) {
      return DecodedBlockStatus::INVALID_INST;
    } else if (!Options.L && (InfoFlags & InstFlags::FLAGS_VEX_L_1)) {
      return DecodedBlockStatus::INVALID_INST;
    }
  }

  const bool UseVEXL = Options.L && !(InfoFlags & InstFlags::FLAGS_VEX_L_IGNORE);

  // If we require ModRM and haven't decoded it yet, do it now
  // Some instructions have to read modrm upfront, others do it later
  if (HasMODRM && !(InstFlags & DecodeFlags::FLAG_DECODED_MODRM)) {
    DecodeInst->ModRM = ReadByte();
    InstFlags |= DecodeFlags::FLAG_DECODED_MODRM;
  }

  // New instruction size decoding
  uint32_t DstDec;
  uint32_t SrcDec;
  {
    const bool CanBe64Dst = BlockInfo.Is64BitMode || HasXMMDst || HasMMDst;
    const bool CanBe64Src = BlockInfo.Is64BitMode || HasXMMSrc || HasMMSrc;

    if ((InfoFlags >> FEXCore::X86Tables::InstFlags::FLAGS_SIZE_DST_OFF) == 0 && CanBe64Dst == CanBe64Src) [[likely]] {
      DstDec = SrcDec = HasNarrowingDisplacement ? DecodeFlags::SIZE_16BIT :
                        (CanBe64Dst && HasWideningDisplacement) ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
    } else {
      const auto DstSizeFlag = FEXCore::X86Tables::InstFlags::GetSizeDstFlags(InfoFlags);
      const auto SrcSizeFlag = FEXCore::X86Tables::InstFlags::GetSizeSrcFlags(InfoFlags);

      auto ResolveSize = [&](uint64_t SizeFlag, bool CanBe64) -> uint32_t {
        switch (SizeFlag) {
        case FEXCore::X86Tables::InstFlags::SIZE_DEF:
          if (HasNarrowingDisplacement) {
            return DecodeFlags::SIZE_16BIT;
          }
          return (CanBe64 && HasWideningDisplacement) ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_8BIT: return DecodeFlags::SIZE_8BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_16BIT: return DecodeFlags::SIZE_16BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_32BIT:
          return (CanBe64 && HasWideningDisplacement) ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_64BIT:
          return CanBe64 ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_128BIT:
          return UseVEXL ? DecodeFlags::SIZE_256BIT : DecodeFlags::SIZE_128BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_256BIT: return DecodeFlags::SIZE_256BIT;
        case FEXCore::X86Tables::InstFlags::SIZE_64BITDEF:
          if (HasNarrowingDisplacement) {
            return DecodeFlags::SIZE_16BIT;
          }
          return CanBe64 ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
        default: FEX_UNREACHABLE;
        }
      };

      DstDec = ResolveSize(DstSizeFlag, CanBe64Dst);
      SrcDec = (SrcSizeFlag == DstSizeFlag && CanBe64Src == CanBe64Dst) ? DstDec : ResolveSize(SrcSizeFlag, CanBe64Src);
    }

    InstFlags |= DecodeFlags::GenSizeDstSize(DstDec) | DecodeFlags::GenSizeSrcSize(SrcDec);
    DecodeInst->Flags = InstFlags;
  }

  const bool Is8BitDest = (DstDec == DecodeFlags::SIZE_8BIT);
  const bool Is8BitSrc = (SrcDec == DecodeFlags::SIZE_8BIT);

  auto* CurrentDest = &DecodeInst->Dest;

  if (HAS_NON_XMM_SUBFLAG(InfoFlags, FEXCore::X86Tables::InstFlags::FLAGS_SF_REX_IN_BYTE)) {
    LOGMAN_THROW_A_FMT(!HasMODRM, "This instruction shouldn't have ModRM!");

    // If the REX is in the byte that means the lower nibble of the OP contains the destination GPR
    // This also means that the destination is always a GPR on these ones
    // ADDITIONALLY:
    // If there is a REX prefix then that allows extended GPR usage
    CurrentDest->Type = DecodedOperand::OpType::GPR;
    DecodeInst->Dest.Data.GPR.HighBits = (Is8BitDest && !HasREX && (Op & 0b111) >= 0b100);
    CurrentDest->Data.GPR.GPR =
      MapModRMToReg((InstFlags & DecodeFlags::FLAG_REX_XGPR_B) ? 1 : 0, Op & 0b111, Is8BitDest, HasREX, false, false);
  }

  uint8_t Bytes = Info->MoreBytes;

  if ((InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_DISPLACE_SIZE_MUL_2) && HasWideningDisplacement) {
    Bytes <<= 1;
  }
  if ((InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_DISPLACE_SIZE_DIV_2) && HasNarrowingDisplacement) {
    Bytes >>= 1;
  }

  if ((InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_MEM_OFFSET) && (InstFlags & DecodeFlags::FLAG_ADDRESS_SIZE)) {
    // If we have a memory offset and have the address size override then divide it just like narrowing displacement
    Bytes >>= 1;
  }

  size_t CurrentSrc = 0;

  const auto VEXOperand = HasVEXMeta ? (InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_VEX_SRC_MASK) : FEXCore::X86Tables::InstFlags::FLAGS_VEX_NO_OPERAND;
  if (HasVEXMeta) [[unlikely]] {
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
  }

  if (HasMODRM) {
    FEXCore::X86Tables::ModRMDecoded ModRM;
    ModRM.Hex = DecodeInst->ModRM;

    if ((InfoFlags & (InstFlags::FLAGS_SF_MOD_ZERO_REG | InstFlags::FLAGS_SF_MOD_MEM_ONLY | InstFlags::FLAGS_SF_MOD_REG_ONLY)) != 0) [[unlikely]] {
      if (ModRM.reg != 0b000 && (InfoFlags & InstFlags::FLAGS_SF_MOD_ZERO_REG)) {
        return DecodedBlockStatus::INVALID_INST;
      }
      if (ModRM.mod == 0b11 && (InfoFlags & InstFlags::FLAGS_SF_MOD_MEM_ONLY)) {
        return DecodedBlockStatus::INVALID_INST;
      }
      if (ModRM.mod != 0b11 && (InfoFlags & InstFlags::FLAGS_SF_MOD_REG_ONLY)) {
        return DecodedBlockStatus::INVALID_INST;
      }
    }

    const bool ModDst = (InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_SF_MOD_DST) != 0;
    auto& GPR = ModDst ? DecodeInst->Src[CurrentSrc] : DecodeInst->Dest;
    auto& NonGPR = ModDst ? DecodeInst->Dest : DecodeInst->Src[CurrentSrc];
    const bool HasXMMGPR = ModDst ? HasXMMSrc : HasXMMDst;
    const bool HasXMMNonGPR = ModDst ? HasXMMDst : HasXMMSrc;
    const bool HasMMGPR = ModDst ? HasMMSrc : HasMMDst;
    const bool HasMMNonGPR = ModDst ? HasMMDst : HasMMSrc;
    const bool GPR8Bit = ModDst ? Is8BitSrc : Is8BitDest;
    const bool NonGPR8Bit = ModDst ? Is8BitDest : Is8BitSrc;

    // Decode the GPR source first
    GPR.Type = DecodedOperand::OpType::GPR;
    GPR.Data.GPR.HighBits = (GPR8Bit && ModRM.reg >= 0b100 && !HasREX);
    GPR.Data.GPR.GPR = MapModRMToReg((InstFlags & DecodeFlags::FLAG_REX_XGPR_R) ? 1 : 0, ModRM.reg, GPR8Bit, HasREX, HasXMMGPR, HasMMGPR);

    // ModRM.mod == 0b11 == Register
    // ModRM.Mod != 0b11 == Register-direct addressing
    if (ModRM.mod == 0b11) {
      NonGPR.Type = DecodedOperand::OpType::GPR;
      NonGPR.Data.GPR.HighBits = (NonGPR8Bit && ModRM.rm >= 0b100 && !HasREX);
      NonGPR.Data.GPR.GPR =
        MapModRMToReg((InstFlags & DecodeFlags::FLAG_REX_XGPR_B) ? 1 : 0, ModRM.rm, NonGPR8Bit, HasREX, HasXMMNonGPR, HasMMNonGPR);
    } else {
      // Only decode if we haven't pre-decoded
      if (NonGPR.IsNone()) [[likely]] {
        if (!Has16BitAddressing) [[likely]] {
          DecodeModRM_64(&NonGPR, ModRM);
        } else {
          DecodeModRM_16(&NonGPR, ModRM);
        }
      }
    }
    ++CurrentSrc;
  }

  if (HasVEXMeta) [[unlikely]] {
    if (VEXOperand == FEXCore::X86Tables::InstFlags::FLAGS_VEX_2ND_SRC) {
      DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::GPR;
      DecodeInst->Src[CurrentSrc].Data.GPR.HighBits = false;
      DecodeInst->Src[CurrentSrc].Data.GPR.GPR = MapVEXToReg(Options.vvvv, HasXMMSrc);
      ++CurrentSrc;

      if (InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_VEX_VSIB) {
        // A gather needs a SIB byte, which registers and 16-bit addresses don't have. Its destination, index and mask have to be three
        // different registers. The CPU raises #UD for everything else.
        const auto Dest = DecodeInst->Dest.Data.GPR.GPR;
        const auto Index = DecodeInst->Src[0].Data.SIB.Index;
        const auto Mask = DecodeInst->Src[1].Data.GPR.GPR;
        if (!(DecodeInst->Flags & DecodeFlags::FLAG_VSIB_BYTE) || Dest == Index || Dest == Mask || Index == Mask) {
          return DecodedBlockStatus::INVALID_INST;
        }
      }
    }

    if (VEXOperand == FEXCore::X86Tables::InstFlags::FLAGS_VEX_DST) {
      CurrentDest->Type = DecodedOperand::OpType::GPR;
      CurrentDest->Data.GPR.HighBits = false;
      CurrentDest->Data.GPR.GPR = MapVEXToReg(Options.vvvv, HasXMMDst);
    }
  }

  if (Bytes <= 8 && Bytes > 0) {
    auto [Literal, IsRelocation] = ReadData(Bytes);
    if (IsRelocation) [[unlikely]] {
      DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::LiteralRelocation;
      DecodeInst->Src[CurrentSrc].Data.LiteralRelocation.EntrypointOffset = Literal;
    } else {
      DecodeInst->Src[CurrentSrc].Data.Literal.Size = Bytes;

      if ((InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_SRC_SEXT) ||
          (DstDec == DecodeFlags::SIZE_64BIT && (InfoFlags & FEXCore::X86Tables::InstFlags::FLAGS_SRC_SEXT64BIT))) {
        if (Bytes == 1) {
          Literal = static_cast<int8_t>(Literal);
        } else if (Bytes == 2) {
          Literal = static_cast<int16_t>(Literal);
        } else {
          Literal = static_cast<int32_t>(Literal);
        }
        DecodeInst->Src[CurrentSrc].Data.Literal.Size = static_cast<uint8_t>(1U << (DstDec - 1));
      }

      DecodeInst->Src[CurrentSrc].Type = DecodedOperand::OpType::Literal;
      DecodeInst->Src[CurrentSrc].Data.Literal.Value = Literal;
    }

    Bytes = 0;
  } else if (Bytes > 8) [[unlikely]] {
    // All real x86 instructions have byte sizes that are 8-bytes or less.
    // Thunk instruction has an additional 32-byte SHA256 payload that needs to be accounted for.
    InstructionSize += Bytes;
    Bytes = 0;
  }

  if ((InstFlags & DecodeFlags::FLAG_LOCK) && DecodeInst->Dest.IsGPR()) [[unlikely]] {
    // Instruction has lock prefix, but the destination isn't memory, this is invalid.
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  LOGMAN_THROW_A_FMT(Bytes == 0, "Inst at 0x{:x}: 0x{:04x} '{}' Had an instruction of size {} with {} remaining", DecodeInst->PC,
                     DecodeInst->OP, DecodeInst->TableInfo->Name ?: "UND", InstructionSize, Bytes);
  DecodeInst->InstSize = InstructionSize;
  DecodeInst->ValidateSize = InstructionSize;
  if (RecordInstBytes && InstructionSize <= MAX_INST_SIZE) [[unlikely]] {
    DecodeInst->InstCRC = FEXCore::Utils::crc32(Instruction.data(), InstructionSize);
  } else {
    DecodeInst->InstCRC = 0;
  }
  return DecodedBlockStatus::SUCCESS;
}

Decoder::DecodedBlockStatus Decoder::NormalOpHeader(const FEXCore::X86Tables::X86InstInfo* Info, uint16_t Op) {
  DecodeInst->OPRaw = DecodeInst->OP = Op;
  DecodeInst->TableInfo = Info;

  // A normal instruction is the most likely.
  if (Info->Type == FEXCore::X86Tables::TYPE_INST) [[likely]] {
    return NormalOp(Info, Op);
  }

  if (Info->Type == FEXCore::X86Tables::TYPE_UNKNOWN || Info->Type == FEXCore::X86Tables::TYPE_INVALID) {
    return DecodedBlockStatus::INVALID_INST;
  }

  if (Info->Type == FEXCore::X86Tables::TYPE_UNIMPLEMENTED) {
    return DecodedBlockStatus::UNIMPLEMENTED_INST;
  }

  LOGMAN_THROW_A_FMT(Info->Type != FEXCore::X86Tables::TYPE_REX_PREFIX, "REX PREFIX should have been decoded before this!");

  if (Info->Type == FEXCore::X86Tables::TYPE_ARCH_DISPATCHER) [[unlikely]] {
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

    // VEX has its own bits for what 66, F2, F3 and REX mean, and none of its instructions support LOCK. The CPU raises #UD with one of them
    // in front of it. Like for other instructions, a REX prefix that isn't the last one is ignored, and doesn't set the flag.
    constexpr auto ForbiddenPrefixes = DecodeFlags::FLAG_LOCK | DecodeFlags::FLAG_OPERAND_SIZE | DecodeFlags::FLAG_REPNE_PREFIX |
                                       DecodeFlags::FLAG_REP_PREFIX | DecodeFlags::FLAG_REX_PREFIX;
    if (DecodeInst->Flags & ForbiddenPrefixes) {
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

inline void Decoder::DecodeREXIfValid(int8_t ExpectedOffset) {
  static_assert((0b001U << 8) == DecodeFlags::FLAG_REX_XGPR_B && (0b010U << 8) == DecodeFlags::FLAG_REX_XGPR_X &&
                (0b100U << 8) == DecodeFlags::FLAG_REX_XGPR_R);
  LOGMAN_THROW_A_FMT(ExpectedOffset < 0, "Expecting an negative offset for the REX offset!");
  const int8_t REXIndex = InstructionSize + ExpectedOffset;

  if (DecodeInst->REXIndex != 0 && DecodeInst->REXIndex == REXIndex) {
    const uint32_t Op = REXByte;
    uint32_t Flags = DecodeInst->Flags | DecodeFlags::FLAG_REX_PREFIX | ((Op & 0b0111U) << 8);
    if (Op & 0b1000U) {
      Flags |= DecodeFlags::FLAG_REX_WIDENING;
      DecodeFlags::PushOpAddr(&Flags, DecodeFlags::FLAG_WIDENING_SIZE_LAST);
    }
    DecodeInst->Flags = Flags;
  }
}

Decoder::DecodedBlockStatus Decoder::DecodeInstructionImpl(uint64_t PC) {
  InstructionSize = 0;
  LastEscapePrefix = 0;
  REXByte = 0;

  if (!RecordInstBytes && !HasDebugBreakpoints && !Relocations && InstStream.AdjustedInstStream == InstStream.InstStream) [[likely]] {
    if (PC >= FastBufAddr && PC < FastBufEnd) [[likely]] {
      const uint64_t Avail = FastBufEnd - PC;
      if (Avail >= MAX_INST_SIZE || (PC & FEXCore::Utils::FEX_PAGE_MASK) != ((PC + Avail) & FEXCore::Utils::FEX_PAGE_MASK) ||
          FastBufEnd == ExecutableRangeEnd) [[likely]] {
        FastPtr = FastBuf.data() + (PC - FastBufAddr);
        FastLimit = static_cast<uint8_t>(std::min<uint64_t>(MAX_INST_SIZE, Avail));
      } else {
        RefillFastBuf(PC);
      }
    } else if (PC >= ExecutableRangeBase && PC < ExecutableRangeEnd && !ExecutableRangeNeedsInlineSMCChecks) {
      RefillFastBuf(PC);
    } else {
      FastPtr = nullptr;
      FastLimit = 0;
    }
  } else {
    FastPtr = nullptr;
    FastLimit = 0;
  }

  if (DecodedSize >= DecodedBufferWritable) [[unlikely]] {
    constexpr size_t EntrySize = sizeof(FEXCore::X86Tables::DecodedInst);
    DecodedBufferWritable = PoolObject.MakeWritable(0, 0, EntrySize * DefaultDecodedBufferSize, EntrySize * (DecodedSize + 1)) / EntrySize;
  }
  DecodeInst = &DecodedBuffer[DecodedSize];
  DecodeInst->PC = PC;
  DecodeInst->Dest.Type = DecodedOperand::OpType::Nothing;
  DecodeInst->Src[0].Type = DecodedOperand::OpType::Nothing;
  DecodeInst->Src[1].Type = DecodedOperand::OpType::Nothing;
  DecodeInst->Src[2].Type = DecodedOperand::OpType::Nothing;
  std::memset(&DecodeInst->Flags, 0, sizeof(DecodedInst) - offsetof(DecodedInst, Flags));

#ifdef ARCHITECTURE_arm64ec
  // Elide unmodified 16-byte-aligned ARM64EC `.hexpthk` fast-forward prologues
  // (`mov rax, rsp; mov [rax+0x20], rbx; push rbp; pop rbp; jmp rel32` -> NativeEC)
  // directly into a single 14-byte relative JMP to NativeEC. Native ARM64EC callers
  // already bypass the FFS completely via RedirectionMetadata; eliding the dead hotpatch
  // shim eliminates 6 instructions + 3 memory ops (including a store-to-load forward stall
  // on push/pop rbp) from every x64 -> native DLL export call while keeping full 14-byte
  // code-page / SMC / DiskCache validation coverage.
  if (PCOffset == 0 && BlockInfo.Is64BitMode && (PC & 0xFULL) == 0 && !CTX->Config.SingleStepConfig && MaxInst != 1 &&
      !Thread->CurrentFrame->State.Dr7 && !CTX->GetCodeCache().IsGeneratingCache && !Relocations && SecondEntry == 0 &&
      CTX->Config.SMCChecks != FEXCore::Config::CONFIG_SMC_FULL) {
    constexpr size_t FFSLength = 14;
    if (EntryBlock || (PC <= ~uint64_t {0} - FFSLength && PC + FFSLength <= NextBlockStartAddress)) {
      const uint64_t StreamAddress = reinterpret_cast<uint64_t>(InstStream.InstStream);
      if (CheckRangeExecutable(StreamAddress, FFSLength) == static_cast<int32_t>(FFSLength) && !ExecutableRangeNeedsInlineSMCChecks &&
          !ExecutableRangeWritable) {
        uint8_t FFSBytes[FFSLength];
        if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(FFSBytes, InstStream.AdjustedInstStream, FFSLength) == FFSLength) {
          uint64_t TargetRIP {};
          if (FEXCore::IsUnmodifiedArm64ECFfs(PC, FFSBytes, TargetRIP) && TargetRIP < (1ULL << 47) && RtlIsEcCode(TargetRIP)) {
            std::memcpy(Instruction.data(), FFSBytes, FFSLength);
            InstructionSize = FFSLength;
            int32_t Rel32 {};
            std::memcpy(&Rel32, FFSBytes + 10, sizeof(Rel32));

            DecodeInst->OPRaw = 0xE9;
            DecodeInst->OP = 0xE9;
            DecodeInst->TableInfo = &FEXCore::X86Tables::BaseOps[0xE9];
            DecodeInst->Flags = DecodeFlags::GenSizeDstSize(DecodeFlags::SIZE_64BIT) | DecodeFlags::GenSizeSrcSize(DecodeFlags::SIZE_64BIT);
            DecodeInst->Src[0].Type = DecodedOperand::OpType::Literal;
            DecodeInst->Src[0].Data.Literal.Size = 8;
            DecodeInst->Src[0].Data.Literal.Value = static_cast<uint64_t>(static_cast<int64_t>(Rel32));
            DecodeInst->InstSize = FFSLength;
            DecodeInst->ValidateSize = FFSLength;
            DecodeInst->InstCRC = FEXCore::Utils::crc32(Instruction.data(), FFSLength);
            LastFieldReadOffset = 10;
            LastFieldReadSize = 4;
            return DecodedBlockStatus::SUCCESS;
          }
        }
      }
    }
  }
#endif

  for (;;) {
    if (InstructionSize >= MAX_INST_SIZE) [[unlikely]] {
      return DecodedBlockStatus::INVALID_INST;
    }
    uint8_t Op = ReadByte();
    switch (Op) {
    case 0x40 ... 0x4F:
      if (BlockInfo.Is64BitMode) [[likely]] {
        DecodeInst->REXIndex = InstructionSize;
        REXByte = Op;
        break;
      }
      [[fallthrough]];
    default:
      [[likely]] { // Default base table
        const X86InstInfo* Info = &FEXCore::X86Tables::BaseOps[Op];
        if (Info->Type == FEXCore::X86Tables::TYPE_ARCH_DISPATCHER) {
          Info = &Info->OpcodeDispatcher.Indirect[BlockInfo.Is64BitMode ? 1 : 0];
        }

        if (Info->Type == FEXCore::X86Tables::TYPE_REX_PREFIX) {
          DecodeInst->REXIndex = InstructionSize;
          REXByte = Op;
        } else {
          DecodeREXIfValid();
          return NormalOpHeader(Info, Op);
        }

        break;
      }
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
            if (!Has16BitAddressing) [[likely]] {
              DecodeModRM_64(&DecodeInst->Src[0], ModRM);
            } else {
              DecodeModRM_16(&DecodeInst->Src[0], ModRM);
            }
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

          const auto EscapeFlags = FEXCore::X86Tables::SecondBaseOps[EscapeOp].Flags;
          const bool NoOverlay = (EscapeFlags & InstFlags::FLAGS_NO_OVERLAY) != 0;
          const bool NoOverlay66 = (EscapeFlags & InstFlags::FLAGS_NO_OVERLAY66) != 0;
          const bool NoPrefixOrder = (EscapeFlags & InstFlags::FLAGS_NO_PREFIX_ORDER) != 0;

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
    }
  }
}

Decoder::DecodedBlockStatus Decoder::DecodeInstruction(uint64_t PC, bool BlockForceFullSMC) {
  // Will be set if DecodeInstructionImpl tries to read non-executable memory
  HitNonExecutableRange = false;
  HitInlineSMCCheckRange = false;
  HitBadRelocation = false;
  HitBreakpoint = ~0U;
  RecordInstBytes = FullSMCChecks || BlockForceFullSMC || ExecutableRangeNeedsInlineSMCChecks;
  auto ErrorDuringDecoding = DecodeInstructionImpl(PC);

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
      if (HitInlineSMCCheckRange && !RecordInstBytes && ValidateSize) {
        BackfillInstBytes();
      }
      DecodeInst->InstCRC = (RecordInstBytes && ValidateSize) ? FEXCore::Utils::crc32(Instruction.data(), ValidateSize) : 0;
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
    if (HitInlineSMCCheckRange && !RecordInstBytes && ValidateSize) {
      BackfillInstBytes();
    }
    DecodeInst->InstCRC = (RecordInstBytes && ValidateSize) ? FEXCore::Utils::crc32(Instruction.data(), ValidateSize) : 0;

    return ErrorDuringDecoding;
  } else if (!DecodeInst->TableInfo || (DecodeInst->TableInfo->Type == TYPE_INST && !DecodeInst->TableInfo->OpcodeDispatcher.OpDispatch)) [[unlikely]] {
    // If there wasn't an error during decoding but we have no dispatcher for the instruction then claim invalid instruction.
    return DecodedBlockStatus::INVALID_INST;
  }

  if (CTX->AreMonoHacksActive() && !CTX->IsHardwareTSOSupported()) [[unlikely]] {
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
                                  bool BlockForceFullSMC, DecodedBlocks& Block) {
  // Lower 64-bit LLVM/GCC retpoline thunks (`[endbr64;] call +disp; ...; mov [rsp], reg64; ret`)
  // to native indirect CALL/JMP (`ff /2` or `ff /4`) so retpolines don't force a CallRetStack
  // mismatch and hardware RAS misprediction on every indirect jump.
  // A guest that single-steps (MaxInst is 1 then) has to get a trap for each instruction of the thunk.
  if (!BlockInfo.Is64BitMode || MaxInst <= 1 || CTX->Config.SingleStepConfig) {
    return false;
  }
  // Nothing here looks for a breakpoint on the thunk. The low byte of DR7 enables them.
  if (Thread->CurrentFrame->State.Dr7 & 0xFF) [[unlikely]] {
    return false;
  }
  if ((DecodeInst->Flags & (X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_LOCK)) != 0) {
    return false;
  }
  if (CTX->Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || BlockForceFullSMC || ExecutableRangeNeedsInlineSMCChecks) {
    return false;
  }
  // The code that calls the thunk goes on after a store to it, unless they are on the same page. It would still use the old register.
  if (ExecutableRangeWritable) {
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
  if (TotalInstructions >= MaxInst || DecodedSize >= DefaultDecodedBufferSize) {
    return false;
  }
  if (FailedInlineLeafTargets.contains(TargetRIP)) {
    return false;
  }

  // Reuse an already-decoded and validated leaf callee from an earlier callsite in this unit
  // without re-decoding its bytes or duplicating InlinedLeafInstructions/InlinedLeafBlocks.
  if (!BlockInfo.InlinedLeaves.empty()) {
    for (const auto& [PrevCallPC, PrevLeaf] : BlockInfo.InlinedLeaves) {
      if (PrevLeaf.TargetRIP != TargetRIP || PrevLeaf.HasLoopOrNestedCall) {
        continue;
      }
      if (TotalInstructions + PrevLeaf.NumTotalInstructions > MaxInst) {
        return false;
      }
      auto OverlapsRange = [](uint64_t Addr, uint64_t Start, uint64_t Size) -> bool {
        return Size != 0 && Addr >= Start && Addr < Start + Size;
      };
      if (OverlapsRange(CallPC, TargetRIP, PrevLeaf.Size) || OverlapsRange(NextRIP, TargetRIP, PrevLeaf.Size) ||
          OverlapsRange(CallPC, PrevLeaf.TailTargetRIP, PrevLeaf.TailSize) || OverlapsRange(NextRIP, PrevLeaf.TailTargetRIP, PrevLeaf.TailSize)) {
        break;
      }
      if (PrevLeaf.HasMemoryWrite || TargetRIP < CallPC || (PrevLeaf.TailSize != 0 && PrevLeaf.TailTargetRIP < CallPC) ||
          !PrevLeaf.IsDiskCacheWindowed) {
        BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, CallPC);
      }
      const auto Leaf = PrevLeaf;
      BlockInfo.InlinedLeaves.emplace(CallPC, Leaf);
      TotalInstructions += Leaf.NumTotalInstructions;
      return true;
    }
  }

  const size_t MaxBodyInsns = std::min<size_t>(MAX_INLINED_LEAF_BODY_INSNS, MaxInst - TotalInstructions);

  auto IsMemOperand = [](const X86Tables::DecodedOperand& Op) -> bool {
    return Op.IsGPRDirect() || Op.IsGPRIndirect() || Op.IsGPRIndirectRelocation() || Op.IsRIPRelative() || Op.IsRIPRelativeRelocation() ||
           Op.IsSIB() || Op.IsSIBRelocation();
  };

  auto HasRelocationOrPatchable = [](const X86Tables::DecodedOperand& Op) -> bool {
    if (Op.IsLiteralPatchable() || Op.IsLiteralRelocation() || Op.IsLiteralLiveSMC() || Op.IsGPRIndirectRelocation() ||
        Op.IsRIPRelativeRelocation() || Op.IsSIBRelocation()) {
      return true;
    }
    if (Op.IsGPRIndirect() && Op.Data.GPRIndirect.PatchableDisp) {
      return true;
    }
    if (Op.IsRIPRelative() && Op.Data.RIPLiteral.PatchableDisp) {
      return true;
    }
    if (Op.IsSIB() && Op.Data.SIB.PatchableDisp) {
      return true;
    }
    return false;
  };

  auto IsRSPRegister = [](const X86Tables::DecodedOperand& Op) -> bool {
    return Op.IsGPR() && !Op.Data.GPR.HighBits && Op.Data.GPR.GPR == FEXCore::X86State::REG_RSP;
  };

  auto IsRBPRegister = [](const X86Tables::DecodedOperand& Op) -> bool {
    return Op.IsGPR() && !Op.Data.GPR.HighBits && Op.Data.GPR.GPR == FEXCore::X86State::REG_RBP;
  };

  auto OperandUsesRSP = [&](const X86Tables::DecodedOperand& Op) -> bool {
    if (IsRSPRegister(Op)) {
      return true;
    }
    if (Op.IsGPRDirect()) {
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

  auto ExtractBaseDisp = [](const X86Tables::DecodedOperand& Op, uint8_t& BaseGPR, int64_t& Disp) -> bool {
    if (Op.IsGPRDirect()) {
      BaseGPR = Op.Data.GPR.GPR;
      Disp = 0;
      return true;
    }
    if (Op.IsGPRIndirect() && !Op.Data.GPRIndirect.PatchableDisp && !Op.Data.GPRIndirect.LiveSMCDispWidth) {
      BaseGPR = Op.Data.GPRIndirect.GPR;
      Disp = static_cast<int32_t>(Op.Data.GPRIndirect.Displacement);
      return true;
    }
    if (Op.IsSIB() && !Op.Data.SIB.PatchableDisp && !Op.Data.SIB.LiveSMCDispWidth && Op.Data.SIB.Base != FEXCore::X86State::REG_INVALID &&
        Op.Data.SIB.Index == FEXCore::X86State::REG_INVALID) {
      BaseGPR = Op.Data.SIB.Base;
      Disp = static_cast<int32_t>(Op.Data.SIB.Offset);
      return true;
    }
    return false;
  };

  auto InTable = [](const X86Tables::X86InstInfo* Info, const auto& Table) -> bool {
    return Info >= Table.data() && Info < (Table.data() + Table.size());
  };

  constexpr auto VexOp = [](uint16_t MapSelect, uint16_t PP, uint16_t Op) constexpr -> uint16_t {
    return static_cast<uint16_t>(((MapSelect - 1) << 10) | (PP << 8) | Op);
  };

  constexpr auto SecGroupOp = [](uint16_t Group, uint16_t Prefix, uint16_t Reg) constexpr -> uint16_t {
    return static_cast<uint16_t>(((Group - X86Tables::TYPE_GROUP_6) << 5) | (Prefix << 3) | Reg);
  };

  auto IsSyntheticNestedCallOp = [](const X86Tables::DecodedInst& Inst) -> bool {
    return Inst.TableInfo == &X86Tables::BaseOps[0x68] && Inst.OP == 0xE8;
  };

  auto IsPrefetchOp = [&](const X86Tables::DecodedInst& Inst) -> bool {
    const auto* Info = Inst.TableInfo;
    if (!InTable(Info, X86Tables::SecondInstGroupOps)) {
      return false;
    }
    constexpr uint16_t PF_NONE = 0;
    return (Inst.OP >= SecGroupOp(X86Tables::TYPE_GROUP_16, PF_NONE, 0) && Inst.OP <= SecGroupOp(X86Tables::TYPE_GROUP_16, PF_NONE, 7)) ||
           (Inst.OP >= SecGroupOp(X86Tables::TYPE_GROUP_P, PF_NONE, 0) && Inst.OP <= SecGroupOp(X86Tables::TYPE_GROUP_P, PF_NONE, 3));
  };

  // True iff Inst.Dest is only read or ignored (never written).
  auto IsPureReadOnlyDest = [&](const X86Tables::DecodedInst& Inst) -> bool {
    if (IsSyntheticNestedCallOp(Inst) || IsPrefetchOp(Inst)) {
      return true;
    }
    const auto* Info = Inst.TableInfo;
    if (InTable(Info, X86Tables::BaseOps)) {
      switch (Inst.OPRaw) {
      case 0x38 ... 0x3D: // CMP
      case 0x50 ... 0x57: // PUSH reg (reads Dest, writes stack/RSP)
      case 0x68:
      case 0x6A: // PUSH imm
      case 0x84:
      case 0x85: // TEST
      case 0xA8:
      case 0xA9: // TEST AL/EAX/RAX, imm
      case 0xF5: // CMC
      case 0xF8: // CLC
      case 0xF9: // STC
        return true;
      case 0x90: // NOP (REX.B 0x90 is XCHG r8, rax)
        return (Inst.Flags & X86Tables::DecodeFlags::FLAG_REX_XGPR_B) == 0;
      default: return false;
      }
    }
    if (InTable(Info, X86Tables::PrimaryInstGroupOps)) {
      X86Tables::ModRMDecoded ModRM {};
      ModRM.Hex = Inst.ModRM;
      if ((Inst.OPRaw == 0x80 || Inst.OPRaw == 0x81 || Inst.OPRaw == 0x83) && ModRM.reg == 7) {
        return true; // CMP r/m, imm
      }
      if ((Inst.OPRaw == 0xF6 || Inst.OPRaw == 0xF7) && (ModRM.reg <= 1 || ModRM.reg == 4 || ModRM.reg == 5)) {
        return true; // TEST r/m, imm and 1-op MUL/IMUL r/m (writes RAX/RDX, reads Dest)
      }
      return false;
    }
    if (InTable(Info, X86Tables::SecondBaseOps)) {
      return (Inst.OPRaw >= 0x19 && Inst.OPRaw <= 0x1F) || Inst.OPRaw == 0x2E || Inst.OPRaw == 0x2F || Inst.OPRaw == 0xA3;
    }
    if (InTable(Info, X86Tables::SecondInstGroupOps)) {
      X86Tables::ModRMDecoded ModRM {};
      ModRM.Hex = Inst.ModRM;
      return Inst.OPRaw == 0xBA && ModRM.reg == 4; // BT
    }
    if (InTable(Info, X86Tables::OpSizeModOps)) {
      return Inst.OPRaw == 0x2E || Inst.OPRaw == 0x2F; // UCOMISD / COMISD
    }
    if (InTable(Info, X86Tables::H0F38TableOps)) {
      return Inst.OP == 0x117; // PTEST
    }
    if (VEXTable && InTable(Info, *VEXTable)) {
      switch (Inst.OP) {
      case VexOp(1, 0b00, 0x2E): // VUCOMISS
      case VexOp(1, 0b01, 0x2E): // VUCOMISD
      case VexOp(1, 0b00, 0x2F): // VCOMISS
      case VexOp(1, 0b01, 0x2F): // VCOMISD
      case VexOp(1, 0b00, 0x77): // VZEROUPPER / VZEROALL
      case VexOp(2, 0b01, 0x0E): // VTESTPS
      case VexOp(2, 0b01, 0x0F): // VTESTPD
      case VexOp(2, 0b01, 0x17): // VPTEST
        return true;
      default:
        return false;
      }
    }
    return false;
  };

  auto InstModifiesGPR = [&](const X86Tables::DecodedInst& Inst, uint8_t Reg) -> bool {
    const auto* Info = Inst.TableInfo;
    if (IsSyntheticNestedCallOp(Inst)) {
      return Reg == FEXCore::X86State::REG_RSP && (Inst.OPRaw == 0x68 || Inst.OPRaw == 0xC3);
    }
    if (InTable(Info, X86Tables::BaseOps)) {
      if ((Inst.OPRaw >= 0x50 && Inst.OPRaw <= 0x57) || Inst.OPRaw == 0x68 || Inst.OPRaw == 0x6A) {
        return Reg == FEXCore::X86State::REG_RSP;
      }
      if (Inst.OPRaw >= 0x58 && Inst.OPRaw <= 0x5F) {
        return Reg == FEXCore::X86State::REG_RSP || (Inst.Dest.IsGPR() && !Inst.Dest.Data.GPR.HighBits && Inst.Dest.Data.GPR.GPR == Reg);
      }
      if (Inst.OPRaw == 0xC9) {
        return Reg == FEXCore::X86State::REG_RSP || Reg == FEXCore::X86State::REG_RBP;
      }
      if (Inst.OPRaw == 0x86 || Inst.OPRaw == 0x87) {
        // XCHG r, r writes both Dest and Src[0].
        return (Inst.Dest.IsGPR() && !Inst.Dest.Data.GPR.HighBits && Inst.Dest.Data.GPR.GPR == Reg) ||
               (Inst.Src[0].IsGPR() && !Inst.Src[0].Data.GPR.HighBits && Inst.Src[0].Data.GPR.GPR == Reg);
      }
      if ((Inst.OPRaw >= 0x91 && Inst.OPRaw <= 0x97) || (Inst.OPRaw == 0x90 && (Inst.Flags & X86Tables::DecodeFlags::FLAG_REX_XGPR_B) != 0)) {
        // XCHG rAX, reg writes both RAX and Dest.
        return Reg == FEXCore::X86State::REG_RAX || (Inst.Dest.IsGPR() && !Inst.Dest.Data.GPR.HighBits && Inst.Dest.Data.GPR.GPR == Reg);
      }
    }
    if (VEXTable && InTable(Info, *VEXTable) && Inst.OP == VexOp(2, 0b11, 0xF6)) {
      // MULX writes both Dest and Src[0].
      return (Inst.Dest.IsGPR() && !Inst.Dest.Data.GPR.HighBits && Inst.Dest.Data.GPR.GPR == Reg) ||
             (Inst.Src[0].IsGPR() && !Inst.Src[0].Data.GPR.HighBits && Inst.Src[0].Data.GPR.GPR == Reg);
    }
    if (IsPureReadOnlyDest(Inst)) {
      return false;
    }
    return Inst.Dest.IsGPR() && !Inst.Dest.Data.GPR.HighBits && Inst.Dest.Data.GPR.GPR == Reg;
  };

  auto InstModifiesRSP = [&](const X86Tables::DecodedInst& Inst) -> bool {
    return InstModifiesGPR(Inst, FEXCore::X86State::REG_RSP);
  };

  constexpr auto ForbiddenStackPrefixes = X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE |
                                          X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_LOCK |
                                          X86Tables::DecodeFlags::FLAG_REP_PREFIX | X86Tables::DecodeFlags::FLAG_REPNE_PREFIX;

  // True iff Inst is a statically trackable 64-bit RSP mutation (balanced prologue/epilogue op).
  auto IsTrackedRSPMutation = [&](const X86Tables::DecodedInst& Inst) -> bool {
    if ((Inst.Flags & ForbiddenStackPrefixes) != 0) {
      return false;
    }
    const auto* Info = Inst.TableInfo;
    if (InTable(Info, X86Tables::BaseOps)) {
      if (Inst.OPRaw >= 0x50 && Inst.OPRaw <= 0x57) {
        // PUSH reg (reject PUSH rsp; PUSH r12 has REG_R12 and is allowed)
        return Inst.Dest.IsGPR() && !IsRSPRegister(Inst.Dest);
      }
      if (Inst.OPRaw >= 0x58 && Inst.OPRaw <= 0x5F) {
        // POP reg (reject POP rsp; POP r12 has REG_R12 and is allowed)
        return Inst.Dest.IsGPR() && !IsRSPRegister(Inst.Dest);
      }
      if (Inst.OPRaw == 0x68 || Inst.OPRaw == 0x6A) {
        // PUSH imm8 / imm32
        return Inst.Src[0].IsLiteral();
      }
      if (Inst.OPRaw == 0xC9) {
        // LEAVE
        return true;
      }
      if ((Inst.OPRaw == 0x89 || Inst.OPRaw == 0x8B) && IsRSPRegister(Inst.Dest)) {
        // MOV rsp, rbp (64-bit only)
        return X86Tables::DecodeFlags::GetSizeDstFlags(Inst.Flags) == X86Tables::DecodeFlags::SIZE_64BIT && IsRBPRegister(Inst.Src[0]);
      }
      if (Inst.OPRaw == 0x8D && IsRSPRegister(Inst.Dest)) {
        // LEA rsp, [rsp/rbp + disp] (64-bit widening LEA only)
        if (X86Tables::DecodeFlags::GetOpAddr(Inst.Flags, 0) != X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST) {
          return false;
        }
        uint8_t BaseGPR = FEXCore::X86State::REG_INVALID;
        int64_t Disp = 0;
        return ExtractBaseDisp(Inst.Src[0], BaseGPR, Disp) && (BaseGPR == FEXCore::X86State::REG_RSP || BaseGPR == FEXCore::X86State::REG_RBP);
      }
      return false;
    }
    if (InTable(Info, X86Tables::PrimaryInstGroupOps) && (Inst.OPRaw == 0x81 || Inst.OPRaw == 0x83) && IsRSPRegister(Inst.Dest)) {
      X86Tables::ModRMDecoded ModRM {};
      ModRM.Hex = Inst.ModRM;
      // 64-bit ADD rsp, imm (/0) or SUB rsp, imm (/5)
      return (ModRM.reg == 0 || ModRM.reg == 5) &&
             X86Tables::DecodeFlags::GetSizeDstFlags(Inst.Flags) == X86Tables::DecodeFlags::SIZE_64BIT && Inst.Src[1].IsLiteral();
    }
    return false;
  };

  // Conservative upper bound on the byte width written to a memory destination operand.
  auto GetConservativeStoreBytes = [&](const X86Tables::DecodedInst& Inst) -> int64_t {
    const auto* Info = Inst.TableInfo;
    if (InTable(Info, X86Tables::RepModOps) && Inst.OPRaw == 0x11) {
      return 4; // MOVSS
    }
    if (InTable(Info, X86Tables::RepNEModOps) && Inst.OPRaw == 0x11) {
      return 8; // MOVSD
    }
    if (InTable(Info, X86Tables::SecondBaseOps) && (Inst.OPRaw == 0x13 || Inst.OPRaw == 0x17)) {
      return 8; // MOVLPS / MOVHPS
    }
    if (InTable(Info, X86Tables::OpSizeModOps)) {
      if (Inst.OPRaw == 0x13 || Inst.OPRaw == 0x17 || Inst.OPRaw == 0xD6) {
        return 8; // MOVLPD / MOVHPD / MOVQ
      }
      if (Inst.OPRaw == 0x7E) {
        return (Inst.Flags & X86Tables::DecodeFlags::FLAG_REX_WIDENING) ? 8 : 4; // MOVD / MOVQ
      }
    }
    if (Info == &X86Tables::H0F3ATableOps[0x316].OpcodeDispatcher.Indirect[1]) {
      return 8; // PEXTRQ
    }
    if (InTable(Info, X86Tables::H0F3ATableOps)) {
      switch (Inst.OP & 0x1FFU) {
      case 0x114: return 1; // PEXTRB
      case 0x115: return 2; // PEXTRW
      case 0x116:
      case 0x117: return 4; // PEXTRD / EXTRACTPS
      default: break;
      }
    }
    if (VEXTable && InTable(Info, *VEXTable)) {
      switch (Inst.OP) {
      case VexOp(1, 0b10, 0x11): return 4; // VMOVSS
      case VexOp(1, 0b11, 0x11):
      case VexOp(1, 0b00, 0x13):
      case VexOp(1, 0b01, 0x13):
      case VexOp(1, 0b00, 0x17):
      case VexOp(1, 0b01, 0x17):
      case VexOp(1, 0b01, 0xD6): return 8; // VMOVSD / VMOVLPS / VMOVLPD / VMOVHPS / VMOVHPD / VMOVQ
      case VexOp(1, 0b01, 0x7E):
        return X86Tables::DecodeFlags::GetSizeDstFlags(Inst.Flags) == X86Tables::DecodeFlags::SIZE_64BIT ? 8 : 4; // VMOVD / VMOVQ
      case VexOp(3, 0b01, 0x14): return 1;                                                                        // VPEXTRB
      case VexOp(3, 0b01, 0x15): return 2;                                                                        // VPEXTRW
      case VexOp(3, 0b01, 0x16):
        return X86Tables::DecodeFlags::GetSizeDstFlags(Inst.Flags) == X86Tables::DecodeFlags::SIZE_64BIT ? 8 : 4; // VPEXTRD / VPEXTRQ
      case VexOp(3, 0b01, 0x17): return 4;                                                                        // VEXTRACTPS
      case VexOp(3, 0b01, 0x19):
      case VexOp(3, 0b01, 0x39): return 16; // VEXTRACTF128 / VEXTRACTI128
      case VexOp(3, 0b01, 0x1D):
        return X86Tables::DecodeFlags::GetSizeSrcFlags(Inst.Flags) == X86Tables::DecodeFlags::SIZE_256BIT ? 16 : 8; // VCVTPS2PH
      default: break;
      }
    }
    switch (X86Tables::DecodeFlags::GetSizeDstFlags(Inst.Flags)) {
    case X86Tables::DecodeFlags::SIZE_8BIT: return 1;
    case X86Tables::DecodeFlags::SIZE_16BIT: return 2;
    case X86Tables::DecodeFlags::SIZE_32BIT: return 4;
    case X86Tables::DecodeFlags::SIZE_64BIT: return 8;
    case X86Tables::DecodeFlags::SIZE_128BIT: return 16;
    case X86Tables::DecodeFlags::SIZE_256BIT: return 32;
    default: return 32;
    }
  };

  auto IsAllowedLeafBodyOp = [&](const X86Tables::DecodedInst& Inst) -> bool {
    const auto* Info = Inst.TableInfo;
    if (!Info || Info->Type != X86Tables::TYPE_INST || !Info->OpcodeDispatcher.OpDispatch) {
      return false;
    }
    constexpr auto ForbiddenFlags = X86Tables::InstFlags::FLAGS_BLOCK_END | X86Tables::InstFlags::FLAGS_SETS_RIP |
                                    X86Tables::InstFlags::FLAGS_CALL | X86Tables::InstFlags::FLAGS_MEM_OFFSET |
                                    X86Tables::InstFlags::FLAGS_POP | X86Tables::InstFlags::FLAGS_VEX_VSIB;
    if ((Info->Flags & ForbiddenFlags) != 0) {
      return false;
    }
    // Reject all MMX instructions so x87/MMX mode state is never touched.
    if (HAS_XMM_SUBFLAG(Info->Flags, X86Tables::InstFlags::FLAGS_SF_MMX_DST) ||
        HAS_XMM_SUBFLAG(Info->Flags, X86Tables::InstFlags::FLAGS_SF_MMX_SRC)) {
      return false;
    }
    const bool IsStackFrameBaseOp = InTable(Info, X86Tables::BaseOps) && ((Inst.OPRaw >= 0x50 && Inst.OPRaw <= 0x5F) ||
                                                                          Inst.OPRaw == 0x68 || Inst.OPRaw == 0x6A || Inst.OPRaw == 0xC9);
    const bool IsRegBitTestOp = InTable(Info, X86Tables::SecondBaseOps) &&
                                (Inst.OPRaw == 0xA3 || Inst.OPRaw == 0xAB || Inst.OPRaw == 0xB3 || Inst.OPRaw == 0xBB) &&
                                !IsMemOperand(Inst.Dest);
    if ((Info->Flags & X86Tables::InstFlags::FLAGS_DEBUG_MEM_ACCESS) != 0 && !IsRegBitTestOp && !IsStackFrameBaseOp) {
      return false;
    }
    constexpr auto AlwaysForbiddenDecodeFlags = X86Tables::DecodeFlags::FLAG_LOCK | X86Tables::DecodeFlags::FLAG_VSIB_BYTE;
    if ((Inst.Flags & AlwaysForbiddenDecodeFlags) != 0) {
      return false;
    }
    const bool IsH0F38ADOX = InTable(Info, X86Tables::H0F38TableOps) && Inst.OP == 0x4F6;
    const bool IsEndbr = InTable(Info, X86Tables::SecondBaseOps) && Inst.OPRaw == 0x1E && (Inst.ModRM == 0xFA || Inst.ModRM == 0xFB);
    const bool IsH0F38CRC32 = CTX->HostFeatures.SupportsCRC && InTable(Info, X86Tables::H0F38TableOps) &&
                              (Inst.OP == 0x2F0 || Inst.OP == 0x2F1 || Inst.OP == 0x3F0 || Inst.OP == 0x3F1);
    if ((Inst.Flags & X86Tables::DecodeFlags::FLAG_REP_PREFIX) != 0 && !IsH0F38ADOX && !IsEndbr) {
      return false;
    }
    if ((Inst.Flags & X86Tables::DecodeFlags::FLAG_REPNE_PREFIX) != 0 && !IsH0F38CRC32) {
      return false;
    }
    if (!Inst.Dest.IsNone() && !Inst.Dest.IsGPR() && !IsMemOperand(Inst.Dest)) {
      return false;
    }
    if (HasRelocationOrPatchable(Inst.Dest)) {
      return false;
    }
    // Only statically trackable 64-bit stack-frame mutations may modify RSP.
    if (InstModifiesRSP(Inst) && !IsTrackedRSPMutation(Inst)) {
      return false;
    }
    if (IsStackFrameBaseOp && !IsTrackedRSPMutation(Inst)) {
      return false;
    }
    const bool InPrimaryGroup = InTable(Info, X86Tables::PrimaryInstGroupOps);
    const bool InSecondGroup = InTable(Info, X86Tables::SecondInstGroupOps);
    // Legacy group instructions encode the opcode extension in ModRM.reg, which NormalOp places in
    // Src[0] even though it is not a GPR operand (e.g. ModRM.reg == 4 for SHL/AND/BT/PSRAW is not REG_RSP).
    // VEX group instructions place VEX.vvvv in Dest and ModRM.rm in Src[0], so Src[0] must be checked.
    const bool Src0IsGroupExt = (InPrimaryGroup || InSecondGroup) && (Info->Flags & X86Tables::InstFlags::FLAGS_SF_MOD_DST) != 0;
    for (size_t s = 0; s < std::size(Inst.Src); ++s) {
      if (s == 0 && Src0IsGroupExt) {
        continue;
      }
      if (HasRelocationOrPatchable(Inst.Src[s])) {
        return false;
      }
    }

    // Strict allow-list of non-system GPR ALU, balanced stack-frame ops, LEA, MOV, bit/shift,
    // CMOVcc/SETcc, non-div IMUL/MUL, NOP, PREFETCH*, SSE/SSE2/SSE3/SSSE3/SSE4.1/CRC32(HW),
    // AVX/AVX2/FMA3/F16C, and BMI1/BMI2 instructions.
    // Explicitly rejects segment-reg moves (0x8C/0x8E), XCHG, CLI/STI, INS/OUTS, MOVNT*,
    // MASKMOV*/VMASKMOV*/VPMASKMOV*, VPGATHER*/VGATHER*, LDMXCSR/STMXCSR/VLDMXCSR/VSTMXCSR,
    // crypto ops (AES/SHA/PCLMUL), MMX/x87, DIV/IDIV, string ops, traps, system ops, and any
    // untracked implicit memory writes.
    if (Info == &X86Tables::BaseOps[0x63].OpcodeDispatcher.Indirect[1]) {
      return true; // 64-bit MOVSXD
    }
    if (Info == &X86Tables::H0F3ATableOps[0x316].OpcodeDispatcher.Indirect[1] ||
        Info == &X86Tables::H0F3ATableOps[0x322].OpcodeDispatcher.Indirect[1]) {
      return true; // 64-bit PEXTRQ / PINSRQ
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
      case 0x50 ... 0x5F: // PUSH / POP reg (validated by IsTrackedRSPMutation + StackDelta dataflow)
      case 0x68:          // PUSH imm32 (validated by IsTrackedRSPMutation + StackDelta dataflow)
      case 0x69:          // IMUL r, r/m, imm32
      case 0x6A:          // PUSH imm8 (validated by IsTrackedRSPMutation + StackDelta dataflow)
      case 0x6B:          // IMUL r, r/m, imm8
      case 0x84:          // TEST r/m8, r8
      case 0x85:          // TEST r/m, r
      case 0x88 ... 0x8B: // MOV GPR/mem-load/mem-store (explicitly excludes 0x8C/0x8E segment moves)
      case 0x8D:          // LEA
      case 0x90 ... 0x97: // NOP (0x90) / XCHG rAX, reg (InstModifiesRSP rejects xchg rsp, rax)
      case 0x98:          // CBW/CWDE/CDQE
      case 0x99:          // CWD/CDQ/CQO
      case 0xA8:          // TEST AL, imm8
      case 0xA9:          // TEST EAX/RAX, imm32
      case 0xB0 ... 0xBF: // MOV reg, imm
      case 0xC9:          // LEAVE (validated by RBPDelta + StackDelta dataflow)
      case 0xF5:          // CMC
      case 0xF8:          // CLC
      case 0xF9:          // STC
        return true;
      case 0x86: // XCHG r8, r8 (reg-reg only; memory XCHG has implicit LOCK)
      case 0x87: // XCHG r, r (reg-reg only; memory XCHG has implicit LOCK)
        return Inst.Dest.IsGPR() && Inst.Src[0].IsGPR();
      default: return false;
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
      case 0xC7: // MOV r/m, imm (rejects /7 XABORT/XBEGIN)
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
      case 0x10:          // MOVUPS xmm, xmm/m128
      case 0x11:          // MOVUPS xmm/m128, xmm
      case 0x12:          // MOVLPS xmm, m64 / MOVHLPS xmm, xmm
      case 0x14:          // UNPCKLPS
      case 0x15:          // UNPCKHPS
      case 0x16:          // MOVHPS xmm, m64 / MOVLHPS xmm, xmm
      case 0x19 ... 0x1F: // Multi-byte NOP / ENDBR64 / ENDBR32
      case 0x28:          // MOVAPS xmm, xmm/m128
      case 0x29:          // MOVAPS xmm/m128, xmm
      case 0x2E:          // UCOMISS
      case 0x2F:          // COMISS
      case 0x40 ... 0x4F: // CMOVcc
      case 0x50 ... 0x5F: // MOVMSKPS/SQRTPS/RSQRTPS/RCPPS/ANDPS/ANDNPS/ORPS/XORPS/ADDPS/MULPS/CVTPS2PD/CVTDQ2PS/SUBPS/MINPS/DIVPS/MAXPS
      case 0x90 ... 0x9F: // SETcc
      case 0xA4:          // SHLD imm8
      case 0xA5:          // SHLD cl
      case 0xAC:          // SHRD imm8
      case 0xAD:          // SHRD cl
      case 0xAF:          // IMUL r, r/m
      case 0xB6:          // MOVZX r, r/m8
      case 0xB7:          // MOVZX r, r/m16
      case 0xBC:          // BSF
      case 0xBD:          // BSR
      case 0xBE:          // MOVSX r, r/m8
      case 0xBF:          // MOVSX r, r/m16
      case 0xC2:          // CMPPS
      case 0xC6:          // SHUFPS
      case 0xC8 ... 0xCF: // BSWAP
        return true;
      case 0x13: // MOVLPS m64, xmm
      case 0x17: // MOVHPS m64, xmm
        return IsMemOperand(Inst.Dest);
      case 0xA3: // BT reg, reg
      case 0xAB: // BTS reg, reg
      case 0xB3: // BTR reg, reg
      case 0xBB: // BTC reg, reg (exclude memory bit-offset addressing)
        return !IsMemOperand(Inst.Dest);
      default:
        return false;
      }
    }

    if (InSecondGroup) {
      if (IsPrefetchOp(Inst)) {
        return true;
      }
      X86Tables::ModRMDecoded ModRM {};
      ModRM.Hex = Inst.ModRM;
      if (Inst.OPRaw == 0xBA && ModRM.reg >= 4) {
        return !IsMemOperand(Inst.Dest); // BT/BTS/BTR/BTC reg, imm8
      }
      constexpr uint16_t PF_66 = 2;
      switch (Inst.OP) {
      case SecGroupOp(X86Tables::TYPE_GROUP_12, PF_66, 2): // PSRLW imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_12, PF_66, 4): // PSRAW imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_12, PF_66, 6): // PSLLW imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_13, PF_66, 2): // PSRLD imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_13, PF_66, 4): // PSRAD imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_13, PF_66, 6): // PSLLD imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_14, PF_66, 2): // PSRLQ imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_14, PF_66, 3): // PSRLDQ imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_14, PF_66, 6): // PSLLQ imm8
      case SecGroupOp(X86Tables::TYPE_GROUP_14, PF_66, 7): // PSLLDQ imm8
        return true;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::RepModOps)) {
      switch (Inst.OPRaw) {
      case 0x10:          // MOVSS xmm, xmm/m32
      case 0x11:          // MOVSS xmm/m32, xmm
      case 0x12:          // MOVSLDUP
      case 0x16:          // MOVSHDUP
      case 0x2A:          // CVTSI2SS
      case 0x2C:          // CVTTSS2SI
      case 0x2D:          // CVTSS2SI
      case 0x51 ... 0x53: // SQRTSS/RSQRTSS/RCPSS
      case 0x58 ... 0x5F: // ADDSS/MULSS/CVTSS2SD/CVTTPS2DQ/SUBSS/MINSS/DIVSS/MAXSS
      case 0x6F:          // MOVDQU xmm, xmm/m128
      case 0x70:          // PSHUFHW
      case 0x7E:          // MOVQ xmm, xmm/m64
      case 0x7F:          // MOVDQU xmm/m128, xmm
      case 0xB8:          // POPCNT
      case 0xBC:          // TZCNT
      case 0xBD:          // LZCNT
      case 0xC2:          // CMPSS
      case 0xE6:          // CVTDQ2PD
        return true;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::RepNEModOps)) {
      switch (Inst.OPRaw) {
      case 0x10:          // MOVSD xmm, xmm/m64
      case 0x11:          // MOVSD xmm/m64, xmm
      case 0x12:          // MOVDDUP
      case 0x2A:          // CVTSI2SD
      case 0x2C:          // CVTTSD2SI
      case 0x2D:          // CVTSD2SI
      case 0x51:          // SQRTSD
      case 0x58 ... 0x5A: // ADDSD/MULSD/CVTSD2SS
      case 0x5C ... 0x5F: // SUBSD/MINSD/DIVSD/MAXSD
      case 0x70:          // PSHUFLW
      case 0x7C:          // HADDPS
      case 0x7D:          // HSUBPS
      case 0xBC:          // BSF
      case 0xBD:          // BSR
      case 0xC2:          // CMPSD
      case 0xD0:          // ADDSUBPS
      case 0xE6:          // CVTPD2DQ
      case 0xF0:          // LDDQU
        return true;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::OpSizeModOps)) {
      switch (Inst.OPRaw) {
      case 0x10:          // MOVUPD xmm, xmm/m128
      case 0x11:          // MOVUPD xmm/m128, xmm
      case 0x12:          // MOVLPD xmm, m64
      case 0x14:          // UNPCKLPD
      case 0x15:          // UNPCKHPD
      case 0x16:          // MOVHPD xmm, m64
      case 0x28:          // MOVAPD xmm, xmm/m128
      case 0x29:          // MOVAPD xmm/m128, xmm
      case 0x2E:          // UCOMISD
      case 0x2F:          // COMISD
      case 0x50:          // MOVMSKPD
      case 0x51:          // SQRTPD
      case 0x54 ... 0x5F: // ANDPD/ANDNPD/ORPD/XORPD/ADDPD/MULPD/CVTPD2PS/CVTPS2DQ/SUBPD/MINPD/DIVPD/MAXPD
      case 0x60 ... 0x70: // PUNPCK*/PACK*/PCMPGT*/MOVD/MOVQ/MOVDQA/PSHUFD
      case 0x74 ... 0x76: // PCMPEQB/W/D
      case 0x7C:          // HADDPD
      case 0x7D:          // HSUBPD
      case 0x7E:          // MOVD/MOVQ r/m32|64, xmm
      case 0x7F:          // MOVDQA xmm/m128, xmm
      case 0xC2:          // CMPPD
      case 0xC4:          // PINSRW
      case 0xC5:          // PEXTRW
      case 0xC6:          // SHUFPD
      case 0xD0 ... 0xE6: // ADDSUBPD/PSRL*/PADDQ/PMULLW/MOVQ/PMOVMSKB/PSUBUS*/PMINUB/PAND/PADDUS*/PMAXUB/PANDN/PAVG*/PSRA*/PMULH*/CVTTPD2DQ
      case 0xE8 ... 0xEF: // PSUBS*/PMINSW/POR/PADDS*/PMAXSW/PXOR (excludes 0xE7 MOVNTDQ)
      case 0xF1 ... 0xF6: // PSLL*/PMULUDQ/PMADDWD/PSADBW (excludes 0xF7 MASKMOVDQU)
      case 0xF8 ... 0xFE: // PSUBB/W/D/Q/PADDB/W/D
        return true;
      case 0x13: // MOVLPD m64, xmm
      case 0x17: // MOVHPD m64, xmm
        return IsMemOperand(Inst.Dest);
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::H0F38TableOps)) {
      // Inst.OP encodes (Prefix << 8) | opcode where PF_38_66 = 1, PF_38_F2 = 2, PF_38_F3 = 4
      // (excludes PF_38_NONE MMX, SHA, and AES).
      if (IsH0F38CRC32) {
        return true;
      }
      switch (Inst.OP) {
      case 0x100 ... 0x10B: // PSHUFB/PHADD*/PMADDUBSW/PHSUB*/PSIGN*/PMULHRSW
      case 0x110:           // PBLENDVB
      case 0x114:           // BLENDVPS
      case 0x115:           // BLENDVPD
      case 0x117:           // PTEST
      case 0x11C ... 0x11E: // PABSB/W/D
      case 0x120 ... 0x125: // PMOVSX*
      case 0x128:           // PMULDQ
      case 0x129:           // PCMPEQQ
      case 0x12A:           // MOVNTDQA (load)
      case 0x12B:           // PACKUSDW
      case 0x130 ... 0x135: // PMOVZX*
      case 0x137 ... 0x13F: // PCMPGTQ/PMIN*/PMAX*
      case 0x140:           // PMULLD
      case 0x141:           // PHMINPOSUW
      case 0x0F0:           // MOVBE load (no 66)
      case 0x0F1:           // MOVBE store (no 66)
      case 0x1F0:           // MOVBE load (66)
      case 0x1F1:           // MOVBE store (66)
      case 0x1F6:           // ADCX
      case 0x4F6:           // ADOX
        return true;
      default:
        return false;
      }
    }

    if (InTable(Info, X86Tables::H0F3ATableOps)) {
      // Mask out REX.W bit (bit 9) while requiring PF_3A_66 (bit 8) to exclude MMX PALIGNR,
      // PCLMULQDQ (0x144), PCMP*STR* (0x160-0x163), SHA1RNDS4, and AESKEYGENASSIST.
      switch (Inst.OP & 0x1FFU) {
      case 0x108 ... 0x10F: // ROUNDPS/PD/SS/SD, BLENDPS/PD, PBLENDW, PALIGNR (XMM)
      case 0x114 ... 0x117: // PEXTRB/W/D, EXTRACTPS
      case 0x120 ... 0x122: // PINSRB, INSERTPS, PINSRD
      case 0x140 ... 0x142: // DPPS, DPPD, MPSADBW
        return true;
      default:
        return false;
      }
    }

    if (VEXTable && InTable(Info, *VEXTable)) {
      switch (Inst.OP) {
      // VEX Map 1: AVX/AVX2 FP & integer vector ops + VZEROUPPER/VZEROALL
      // Excludes non-temporal stores (0x2B/0xE7) and VMASKMOVDQU (0xF7).
      case VexOp(1, 0b00, 0x10): // VMOVUPS
      case VexOp(1, 0b01, 0x10): // VMOVUPD
      case VexOp(1, 0b10, 0x10): // VMOVSS
      case VexOp(1, 0b11, 0x10): // VMOVSD
      case VexOp(1, 0b00, 0x11): // VMOVUPS store/reg
      case VexOp(1, 0b01, 0x11): // VMOVUPD store/reg
      case VexOp(1, 0b10, 0x11): // VMOVSS store/reg
      case VexOp(1, 0b11, 0x11): // VMOVSD store/reg
      case VexOp(1, 0b00, 0x12): // VMOVLPS/VMOVHLPS
      case VexOp(1, 0b01, 0x12): // VMOVLPD
      case VexOp(1, 0b10, 0x12): // VMOVSLDUP
      case VexOp(1, 0b11, 0x12): // VMOVDDUP
      case VexOp(1, 0b00, 0x14): // VUNPCKLPS
      case VexOp(1, 0b01, 0x14): // VUNPCKLPD
      case VexOp(1, 0b00, 0x15): // VUNPCKHPS
      case VexOp(1, 0b01, 0x15): // VUNPCKHPD
      case VexOp(1, 0b00, 0x16): // VMOVHPS/VMOVLHPS
      case VexOp(1, 0b01, 0x16): // VMOVHPD
      case VexOp(1, 0b10, 0x16): // VMOVSHDUP
      case VexOp(1, 0b00, 0x28): // VMOVAPS
      case VexOp(1, 0b01, 0x28): // VMOVAPD
      case VexOp(1, 0b00, 0x29): // VMOVAPS store/reg
      case VexOp(1, 0b01, 0x29): // VMOVAPD store/reg
      case VexOp(1, 0b10, 0x2A): // VCVTSI2SS
      case VexOp(1, 0b11, 0x2A): // VCVTSI2SD
      case VexOp(1, 0b10, 0x2C): // VCVTTSS2SI
      case VexOp(1, 0b11, 0x2C): // VCVTTSD2SI
      case VexOp(1, 0b10, 0x2D): // VCVTSS2SI
      case VexOp(1, 0b11, 0x2D): // VCVTSD2SI
      case VexOp(1, 0b00, 0x2E): // VUCOMISS
      case VexOp(1, 0b01, 0x2E): // VUCOMISD
      case VexOp(1, 0b00, 0x2F): // VCOMISS
      case VexOp(1, 0b01, 0x2F): // VCOMISD
      case VexOp(1, 0b00, 0x50) ... VexOp(1, 0b00, 0x5F): // VMOVMSKPS..VMAXPS
      case VexOp(1, 0b01, 0x50):                          // VMOVMSKPD
      case VexOp(1, 0b01, 0x51):                          // VSQRTPD
      case VexOp(1, 0b01, 0x54) ... VexOp(1, 0b01, 0x5F): // VANDPD..VMAXPD
      case VexOp(1, 0b10, 0x51) ... VexOp(1, 0b10, 0x53): // VSQRTSS/VRSQRTSS/VRCPSS
      case VexOp(1, 0b10, 0x58) ... VexOp(1, 0b10, 0x5F): // VADDSS..VMAXSS
      case VexOp(1, 0b11, 0x51):                          // VSQRTSD
      case VexOp(1, 0b11, 0x58) ... VexOp(1, 0b11, 0x5A): // VADDSD/VMULSD/VCVTSD2SS
      case VexOp(1, 0b11, 0x5C) ... VexOp(1, 0b11, 0x5F): // VSUBSD..VMAXSD
      case VexOp(1, 0b01, 0x60) ... VexOp(1, 0b01, 0x70): // VPUNPCK*..VPSHUFD
      case VexOp(1, 0b10, 0x6F):                          // VMOVDQU
      case VexOp(1, 0b10, 0x70):                          // VPSHUFHW
      case VexOp(1, 0b11, 0x70):                          // VPSHUFLW
      case VexOp(1, 0b01, 0x74) ... VexOp(1, 0b01, 0x76): // VPCMPEQB/W/D
      case VexOp(1, 0b00, 0x77):                          // VZEROUPPER/VZEROALL
      case VexOp(1, 0b01, 0x7C):                          // VHADDPD
      case VexOp(1, 0b11, 0x7C):                          // VHADDPS
      case VexOp(1, 0b01, 0x7D):                          // VHSUBPD
      case VexOp(1, 0b11, 0x7D):                          // VHSUBPS
      case VexOp(1, 0b01, 0x7E):                          // VMOVD/VMOVQ r/m, xmm
      case VexOp(1, 0b10, 0x7E):                          // VMOVQ xmm, xmm/m64
      case VexOp(1, 0b01, 0x7F):                          // VMOVDQA store/reg
      case VexOp(1, 0b10, 0x7F):                          // VMOVDQU store/reg
      case VexOp(1, 0b00, 0xC2):                          // VCMPPS
      case VexOp(1, 0b01, 0xC2):                          // VCMPPD
      case VexOp(1, 0b10, 0xC2):                          // VCMPSS
      case VexOp(1, 0b11, 0xC2):                          // VCMPSD
      case VexOp(1, 0b01, 0xC4):                          // VPINSRW
      case VexOp(1, 0b01, 0xC5):                          // VPEXTRW
      case VexOp(1, 0b00, 0xC6):                          // VSHUFPS
      case VexOp(1, 0b01, 0xC6):                          // VSHUFPD
      case VexOp(1, 0b01, 0xD0):                          // VADDSUBPD
      case VexOp(1, 0b11, 0xD0):                          // VADDSUBPS
      case VexOp(1, 0b01, 0xD1) ... VexOp(1, 0b01, 0xE6): // VPSRL*..VCVTTPD2DQ (includes 0xD6 VMOVQ store)
      case VexOp(1, 0b10, 0xE6):                          // VCVTDQ2PD
      case VexOp(1, 0b11, 0xE6):                          // VCVTPD2DQ
      case VexOp(1, 0b01, 0xE8) ... VexOp(1, 0b01, 0xEF): // VPSUBS*..VPXOR
      case VexOp(1, 0b11, 0xF0):                          // VLDDQU
      case VexOp(1, 0b01, 0xF1) ... VexOp(1, 0b01, 0xF6): // VPSLL*..VPSADBW
      case VexOp(1, 0b01, 0xF8) ... VexOp(1, 0b01, 0xFE): // VPSUBB..VPADDD
      // VEX Map 2: AVX/AVX2/FMA3/F16C + BMI1/BMI2
      // Excludes VMASKMOV* (0x2C..0x2F), VPMASKMOV* (0x8C/0x8E), VPGATHER*/VGATHER* (0x90..0x93), VAES* (0xDB..0xDF).
      case VexOp(2, 0b01, 0x00) ... VexOp(2, 0b01, 0x0F): // VPSHUFB..VTESTPD
      case VexOp(2, 0b01, 0x13):                          // VCVTPH2PS
      case VexOp(2, 0b01, 0x16):                          // VPERMPS
      case VexOp(2, 0b01, 0x17):                          // VPTEST
      case VexOp(2, 0b01, 0x18) ... VexOp(2, 0b01, 0x1A): // VBROADCASTSS/SD/F128
      case VexOp(2, 0b01, 0x1C) ... VexOp(2, 0b01, 0x1E): // VPABSB/W/D
      case VexOp(2, 0b01, 0x20) ... VexOp(2, 0b01, 0x25): // VPMOVSX*
      case VexOp(2, 0b01, 0x28) ... VexOp(2, 0b01, 0x2B): // VPMULDQ/VPCMPEQQ/VMOVNTDQA/VPACKUSDW
      case VexOp(2, 0b01, 0x30) ... VexOp(2, 0b01, 0x3F): // VPMOVZX*/VPERMD/VPCMPGTQ/VPMIN*/VPMAX*
      case VexOp(2, 0b01, 0x40):                          // VPMULLD
      case VexOp(2, 0b01, 0x41):                          // VPHMINPOSUW
      case VexOp(2, 0b01, 0x45) ... VexOp(2, 0b01, 0x47): // VPSRLV/VPSRAVD/VPSLLV
      case VexOp(2, 0b01, 0x58) ... VexOp(2, 0b01, 0x5A): // VPBROADCASTD/Q/VBROADCASTI128
      case VexOp(2, 0b01, 0x78):                          // VPBROADCASTB
      case VexOp(2, 0b01, 0x79):                          // VPBROADCASTW
      case VexOp(2, 0b01, 0x96) ... VexOp(2, 0b01, 0x9F): // FMA3 132
      case VexOp(2, 0b01, 0xA6) ... VexOp(2, 0b01, 0xAF): // FMA3 213
      case VexOp(2, 0b01, 0xB6) ... VexOp(2, 0b01, 0xBF): // FMA3 231
      case VexOp(2, 0b00, 0xF2):                          // ANDN (BMI1)
      case VexOp(2, 0b00, 0xF5):                          // BZHI (BMI2)
      case VexOp(2, 0b10, 0xF5):                          // PEXT (BMI2)
      case VexOp(2, 0b11, 0xF5):                          // PDEP (BMI2)
      case VexOp(2, 0b11, 0xF6):                          // MULX (BMI2)
      case VexOp(2, 0b00, 0xF7):                          // BEXTR (BMI1)
      case VexOp(2, 0b01, 0xF7):                          // SHLX (BMI2)
      case VexOp(2, 0b10, 0xF7):                          // SARX (BMI2)
      case VexOp(2, 0b11, 0xF7):                          // SHRX (BMI2)
      // VEX Map 3: AVX/AVX2/F16C + BMI2 RORX
      // Excludes VPCLMULQDQ (0x44), VPCMP*STR* (0x60..0x63), VAESKEYGENASSIST (0xDF), and FMA4.
      case VexOp(3, 0b01, 0x00) ... VexOp(3, 0b01, 0x02): // VPERMQ/VPERMPD/VPBLENDD
      case VexOp(3, 0b01, 0x04) ... VexOp(3, 0b01, 0x06): // VPERMILPS/PD/VPERM2F128
      case VexOp(3, 0b01, 0x08) ... VexOp(3, 0b01, 0x0F): // VROUND*/VBLEND*/VPBLENDW/VPALIGNR
      case VexOp(3, 0b01, 0x14) ... VexOp(3, 0b01, 0x19): // VPEXTR*/VEXTRACTPS/VINSERTF128/VEXTRACTF128
      case VexOp(3, 0b01, 0x1D):                          // VCVTPS2PH
      case VexOp(3, 0b01, 0x20) ... VexOp(3, 0b01, 0x22): // VPINSRB/VINSERTPS/VPINSRD/Q
      case VexOp(3, 0b01, 0x38):                          // VINSERTI128
      case VexOp(3, 0b01, 0x39):                          // VEXTRACTI128
      case VexOp(3, 0b01, 0x40) ... VexOp(3, 0b01, 0x42): // VDPPS/VDPPD/VMPSADBW
      case VexOp(3, 0b01, 0x46):                          // VPERM2I128
      case VexOp(3, 0b01, 0x4A) ... VexOp(3, 0b01, 0x4C): // VBLENDVPS/VBLENDVPD/VPBLENDVB
      case VexOp(3, 0b11, 0xF0):                          // RORX (BMI2)
        return true;
      case VexOp(1, 0b00, 0x13): // VMOVLPS m64, xmm
      case VexOp(1, 0b01, 0x13): // VMOVLPD m64, xmm
      case VexOp(1, 0b00, 0x17): // VMOVHPS m64, xmm
      case VexOp(1, 0b01, 0x17): // VMOVHPD m64, xmm
        return IsMemOperand(Inst.Dest);
      default:
        return false;
      }
    }

    if (VEXTableGroup && InTable(Info, *VEXTableGroup)) {
      constexpr auto VexGroupOp = [](uint16_t Group, uint16_t PP, uint16_t Ext) constexpr -> uint16_t {
        return static_cast<uint16_t>(((Group - X86Tables::TYPE_VEX_GROUP_12) << 4) | (PP << 3) | Ext);
      };
      // Excludes VEX_GROUP_15 (VLDMXCSR / VSTMXCSR).
      switch (Inst.OP) {
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_12, 1, 0b010): // VPSRLW imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_12, 1, 0b100): // VPSRAW imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_12, 1, 0b110): // VPSLLW imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_13, 1, 0b010): // VPSRLD imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_13, 1, 0b100): // VPSRAD imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_13, 1, 0b110): // VPSLLD imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_14, 1, 0b010): // VPSRLQ imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_14, 1, 0b011): // VPSRLDQ imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_14, 1, 0b110): // VPSLLQ imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_14, 1, 0b111): // VPSLLDQ imm8
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_17, 0, 0b001): // BLSR (BMI1)
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_17, 0, 0b010): // BLSMSK (BMI1)
      case VexGroupOp(X86Tables::TYPE_VEX_GROUP_17, 0, 0b011): // BLSI (BMI1)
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
  const auto SavedLastEscapePrefix = LastEscapePrefix;
  const auto SavedREXByte = REXByte;
  const auto SavedRecordInstBytes = RecordInstBytes;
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
  std::array<uint64_t, (MAX_INLINED_LEAF_BODY_INSNS + MAX_INLINED_LEAF_BLOCKS + 4) * 2> LeafPages {};
  size_t LeafPageCount = 0;
  auto PushLeafPage = [&](uint64_t Page) -> bool {
    for (size_t i = 0; i < LeafPageCount; ++i) {
      if (LeafPages[i] == Page) {
        return true;
      }
    }
    if (LeafPageCount >= LeafPages.size()) {
      return false;
    }
    LeafPages[LeafPageCount++] = Page;
    return true;
  };

  bool HitCallSiteSpecificReject = false;
  auto IsValidLeafTarget = [&](uint64_t Addr) -> bool {
    if (Addr == CallPC || Addr == NextRIP) {
      HitCallSiteSpecificReject = true;
      return false;
    }
#ifdef ARCHITECTURE_arm64ec
    if (Addr < (1ULL << 47) && RtlIsEcCode(Addr)) {
      return false;
    }
#endif
    if (Addr < SavedExecRangeBase || Addr >= SavedExecRangeEnd || Addr < SectionMinAddress || Addr >= SectionMaxAddress) {
      return false;
    }
    if (!HasBoundedExecRange && (Addr & FEXCore::Utils::FEX_PAGE_MASK) != CallPage) {
      return false;
    }
    return true;
  };

  // Internal backward edges (loops) require interruptibility support: when PendingInterruptFaultCheck
  // is active (Linux FEXInterpreter / GdbServer), JIT::StartsWithInterruptCheck requires a non-zero
  // GuestEntryOffset / StartsInstruction on back-edge targets, which synthetic inlined-leaf IR blocks
  // do not carry. Windows (ARM64EC/WOW64) uses SuspendDoorbell + SuspendAnalysis where HasAnyBackEdge
  // automatically marks IsPureLeafRetDAG = false.
  const bool AllowLoops = !CTX->Config.NeedsPendingInterruptFaultCheck;

  struct StackState final {
    int64_t StackDelta {0};
    std::optional<int64_t> RBPDelta {};
  };

  struct LocalLeafBlock final {
    InlinedLeafBlock Block {};
    uint64_t PendingTruePC {};
    uint64_t PendingFalsePC {};
    int8_t ResolvedTrueIdx {-1};
    int8_t ResolvedFalseIdx {-1};
    bool IsNestedCalleeBlock {false};
    bool TermFromNestedCall {false};
  };

  struct CalleeDecodeResult final {
    // Each append writes both entries before advancing InstCount. Avoid clearing
    // the entire instruction buffer even for a failed one-instruction probe.
    std::array<X86Tables::DecodedInst, MAX_INLINED_LEAF_BODY_INSNS> Insts;
    std::array<bool, MAX_INLINED_LEAF_BODY_INSNS> IsNestedInst;
    std::array<LocalLeafBlock, MAX_INLINED_LEAF_BLOCKS> Blocks {};
    size_t InstCount {0};
    size_t BlockCount {0};
    uint8_t TotalInstCount {0};
    uint8_t NumRetBlocks {0};
    bool FollowedTailJump {false};
    bool HasLoop {false};
    bool HasOwnLoop {false};
    bool HasNestedCall {false};
    uint64_t PrimarySize {0};
    uint64_t TailTargetRIP {0};
    uint64_t TailSize {0};
    bool UsesRSP {false};
    bool HasMemoryAccess {false};
    bool HasMemoryWrite {false};
    bool NeedsReturnAddrCheck {false};

    void AppendBodyInst(LocalLeafBlock& LeafBlock, const X86Tables::DecodedInst& Inst, bool IsNested) {
      Insts[InstCount] = Inst;
      IsNestedInst[InstCount] = IsNested;
      ++InstCount;
      ++LeafBlock.Block.NumBodyInstructions;
      ++TotalInstCount;
    }
  };

  struct AddrRange final {
    uint64_t Start {};
    uint64_t End {};
  };

  auto MakeSynthNestedCallOp = [](uint8_t OpRaw, uint64_t OpPC, uint8_t OpSizeBytes) -> X86Tables::DecodedInst {
    X86Tables::DecodedInst Synth {};
    Synth.PC = OpPC;
    Synth.InstSize = OpSizeBytes;
    Synth.TableInfo = &X86Tables::BaseOps[0x68];
    Synth.OP = 0xE8;
    Synth.OPRaw = OpRaw;
    Synth.Flags = X86Tables::DecodeFlags::GenSizeDstSize(X86Tables::DecodeFlags::SIZE_64BIT) |
                  X86Tables::DecodeFlags::GenSizeSrcSize(X86Tables::DecodeFlags::SIZE_64BIT);
    return Synth;
  };

  // Validate exact (StackDelta, RBPDelta) invariants and return-address disjointness over a decoded CFG.
  auto ValidateCalleeStackAndMemory = [&](CalleeDecodeResult& Res, uint8_t Depth) -> bool {
    if (Res.BlockCount == 0 || Res.BlockCount > MAX_INLINED_LEAF_BLOCKS) {
      return false;
    }

    std::array<bool, MAX_INLINED_LEAF_BLOCKS> Visited {};
    std::array<StackState, MAX_INLINED_LEAF_BLOCKS> InState {};
    std::array<uint8_t, MAX_INLINED_LEAF_BLOCKS * 4> Queue {};
    size_t QHead = 0;
    size_t QTail = 0;

    Visited[0] = true;
    InState[0] = StackState {.StackDelta = 0, .RBPDelta = std::nullopt};
    Queue[QTail++] = 0;

    Res.UsesRSP = false;
    Res.HasMemoryAccess = false;
    Res.HasMemoryWrite = false;
    Res.NeedsReturnAddrCheck = false;

    auto CheckDisjointSlot = [](int64_t Offset, int64_t Size) -> bool {
      return Offset >= 8 || (Offset + Size) <= 0;
    };

    while (QHead < QTail) {
      const uint8_t BIdx = Queue[QHead++];
      const auto& LBlk = Res.Blocks[BIdx];
      StackState Cur = InState[BIdx];

      for (uint8_t k = 0; k < LBlk.Block.NumBodyInstructions; ++k) {
        const auto& Inst = Res.Insts[LBlk.Block.BodyStartIndex + k];
        const auto* Info = Inst.TableInfo;

        if (IsSyntheticNestedCallOp(Inst)) {
          Res.UsesRSP = true;
          if (Inst.OPRaw == 0x68) {
            if (Cur.StackDelta - 8 < -MAX_INLINED_STACK_FRAME) {
              return false;
            }
            Cur.StackDelta -= 8;
            Res.HasMemoryAccess = true;
            Res.HasMemoryWrite = true;
          } else if (Inst.OPRaw == 0x6A) {
            if (Cur.StackDelta - 8 < -MAX_INLINED_STACK_FRAME || !CheckDisjointSlot(Cur.StackDelta - 8, 8)) {
              return false;
            }
            Res.HasMemoryAccess = true;
            Res.HasMemoryWrite = true;
          } else if (Inst.OPRaw == 0xC3) {
            if (Cur.StackDelta > -8) {
              return false;
            }
            Cur.StackDelta += 8;
          } else {
            return false;
          }
          continue;
        }

        const bool IsLEA = Info == &X86Tables::BaseOps[0x8D];
        const bool IsMultiByteNOP = InTable(Info, X86Tables::SecondBaseOps) && Inst.OPRaw >= 0x19 && Inst.OPRaw <= 0x1F;
        const bool IsPrefetch = IsPrefetchOp(Inst);
        const bool InPrimaryGroup = InTable(Info, X86Tables::PrimaryInstGroupOps);
        const bool InSecondGroup = InTable(Info, X86Tables::SecondInstGroupOps);
        const bool Src0IsGroupExt = (InPrimaryGroup || InSecondGroup) && (Info->Flags & X86Tables::InstFlags::FLAGS_SF_MOD_DST) != 0;

        if (!IsMultiByteNOP && !IsPrefetch && OperandUsesRSP(Inst.Dest)) {
          Res.UsesRSP = true;
        }
        for (size_t s = 0; s < std::size(Inst.Src); ++s) {
          if (s == 0 && Src0IsGroupExt) {
            continue;
          }
          if (OperandUsesRSP(Inst.Src[s])) {
            Res.UsesRSP = true;
          }
        }

        // Step RSP / RBP abstract state.
        if (InstModifiesRSP(Inst)) {
          Res.UsesRSP = true;
          if (InTable(Info, X86Tables::BaseOps)) {
            if (Inst.OPRaw >= 0x50 && Inst.OPRaw <= 0x57) {
              // PUSH reg
              if (Cur.StackDelta - 8 < -MAX_INLINED_STACK_FRAME) {
                return false;
              }
              Cur.StackDelta -= 8;
              Res.HasMemoryAccess = true;
              Res.HasMemoryWrite = true;
              continue;
            }
            if (Inst.OPRaw == 0x68 || Inst.OPRaw == 0x6A) {
              // PUSH imm
              if (Cur.StackDelta - 8 < -MAX_INLINED_STACK_FRAME) {
                return false;
              }
              Cur.StackDelta -= 8;
              Res.HasMemoryAccess = true;
              Res.HasMemoryWrite = true;
              continue;
            }
            if (Inst.OPRaw >= 0x58 && Inst.OPRaw <= 0x5F) {
              // POP reg
              if (Cur.StackDelta > -8) {
                return false;
              }
              Cur.StackDelta += 8;
              if (IsRBPRegister(Inst.Dest)) {
                Cur.RBPDelta = std::nullopt;
              }
              Res.HasMemoryAccess = true;
              continue;
            }
            if (Inst.OPRaw == 0xC9) {
              // LEAVE: RSP = RBP; RBP = pop()
              if (!Cur.RBPDelta.has_value() || *Cur.RBPDelta < -MAX_INLINED_STACK_FRAME || *Cur.RBPDelta > -8) {
                return false;
              }
              Cur.StackDelta = *Cur.RBPDelta + 8;
              Cur.RBPDelta = std::nullopt;
              Res.HasMemoryAccess = true;
              continue;
            }
            if ((Inst.OPRaw == 0x89 || Inst.OPRaw == 0x8B) && IsRSPRegister(Inst.Dest)) {
              // MOV rsp, rbp
              if (!Cur.RBPDelta.has_value() || *Cur.RBPDelta < -MAX_INLINED_STACK_FRAME || *Cur.RBPDelta > 0) {
                return false;
              }
              Cur.StackDelta = *Cur.RBPDelta;
              continue;
            }
            if (IsLEA && IsRSPRegister(Inst.Dest)) {
              uint8_t BaseGPR = FEXCore::X86State::REG_INVALID;
              int64_t Disp = 0;
              if (!ExtractBaseDisp(Inst.Src[0], BaseGPR, Disp) || Disp < -MAX_INLINED_STACK_FRAME || Disp > MAX_INLINED_STACK_FRAME) {
                return false;
              }
              int64_t NewDelta = 0;
              if (BaseGPR == FEXCore::X86State::REG_RSP) {
                NewDelta = Cur.StackDelta + Disp;
              } else if (BaseGPR == FEXCore::X86State::REG_RBP && Cur.RBPDelta.has_value()) {
                NewDelta = *Cur.RBPDelta + Disp;
              } else {
                return false;
              }
              if (NewDelta < -MAX_INLINED_STACK_FRAME || NewDelta > 0) {
                return false;
              }
              Cur.StackDelta = NewDelta;
              continue;
            }
          } else if (InPrimaryGroup && (Inst.OPRaw == 0x81 || Inst.OPRaw == 0x83) && IsRSPRegister(Inst.Dest)) {
            X86Tables::ModRMDecoded ModRM {};
            ModRM.Hex = Inst.ModRM;
            const int64_t Imm = static_cast<int64_t>(Inst.Src[1].Literal());
            if (Imm < -MAX_INLINED_STACK_FRAME || Imm > MAX_INLINED_STACK_FRAME) {
              return false;
            }
            const int64_t Delta = (ModRM.reg == 0) ? Imm : -Imm;
            const int64_t NewDelta = Cur.StackDelta + Delta;
            if (NewDelta < -MAX_INLINED_STACK_FRAME || NewDelta > 0) {
              return false;
            }
            Cur.StackDelta = NewDelta;
            continue;
          }
          return false;
        }

        // Update RBPDelta when non-RSP instruction writes RBP.
        if (InstModifiesGPR(Inst, FEXCore::X86State::REG_RBP)) {
          if ((Inst.Flags & ForbiddenStackPrefixes) == 0 && InTable(Info, X86Tables::BaseOps) && (Inst.OPRaw == 0x89 || Inst.OPRaw == 0x8B) &&
              X86Tables::DecodeFlags::GetSizeDstFlags(Inst.Flags) == X86Tables::DecodeFlags::SIZE_64BIT && IsRSPRegister(Inst.Src[0])) {
            Cur.RBPDelta = Cur.StackDelta;
          } else if ((Inst.Flags & ForbiddenStackPrefixes) == 0 && IsLEA &&
                     X86Tables::DecodeFlags::GetOpAddr(Inst.Flags, 0) == X86Tables::DecodeFlags::FLAG_WIDENING_SIZE_LAST) {
            uint8_t BaseGPR = FEXCore::X86State::REG_INVALID;
            int64_t Disp = 0;
            if (ExtractBaseDisp(Inst.Src[0], BaseGPR, Disp) && Disp >= -MAX_INLINED_STACK_FRAME && Disp <= MAX_INLINED_STACK_FRAME) {
              if (BaseGPR == FEXCore::X86State::REG_RSP) {
                Cur.RBPDelta = Cur.StackDelta + Disp;
              } else if (BaseGPR == FEXCore::X86State::REG_RBP && Cur.RBPDelta.has_value()) {
                Cur.RBPDelta = *Cur.RBPDelta + Disp;
              } else {
                Cur.RBPDelta = std::nullopt;
              }
            } else {
              Cur.RBPDelta = std::nullopt;
            }
          } else {
            Cur.RBPDelta = std::nullopt;
          }
        }

        // Track memory accesses and prove return-address disjointness for explicit stores.
        if (!IsLEA && !IsMultiByteNOP && !IsPrefetch) {
          if (IsMemOperand(Inst.Dest)) {
            Res.HasMemoryAccess = true;
            if (!IsPureReadOnlyDest(Inst)) {
              Res.HasMemoryWrite = true;
              bool Disjoint = false;
              constexpr int64_t MaxBoundedDisp = 0x40000000LL;
              uint8_t BaseGPR = FEXCore::X86State::REG_INVALID;
              int64_t Disp = 0;
              const bool CleanAddr = (Inst.Flags & (X86Tables::DecodeFlags::FLAG_SEGMENTS | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE)) == 0;
              if (CleanAddr && ExtractBaseDisp(Inst.Dest, BaseGPR, Disp) && Disp >= -MaxBoundedDisp && Disp <= MaxBoundedDisp) {
                std::optional<int64_t> EffDisp;
                if (BaseGPR == FEXCore::X86State::REG_RSP) {
                  EffDisp = Cur.StackDelta + Disp;
                } else if (BaseGPR == FEXCore::X86State::REG_RBP && Cur.RBPDelta.has_value()) {
                  EffDisp = *Cur.RBPDelta + Disp;
                }
                if (EffDisp.has_value()) {
                  const int64_t StoreBytes = GetConservativeStoreBytes(Inst);
                  if (CheckDisjointSlot(*EffDisp, StoreBytes)) {
                    Disjoint = true;
                  } else if (Depth > 0 || Cur.StackDelta != 0 || BaseGPR == FEXCore::X86State::REG_RBP) {
                    // Reject static overwrites of [entry_rsp] inside stack-frame or nested callees.
                    return false;
                  }
                }
              }
              if (!Disjoint) {
                if (Depth > 0) {
                  // Nested depth-2 callees cannot emit an internal VerifiedPopReturn check, so
                  // reject unprovably-disjoint memory writes inside nested callees.
                  return false;
                }
                Res.NeedsReturnAddrCheck = true;
              }
            }
          }
          for (size_t s = 0; s < std::size(Inst.Src); ++s) {
            if (s == 0 && Src0IsGroupExt) {
              continue;
            }
            if (IsMemOperand(Inst.Src[s])) {
              Res.HasMemoryAccess = true;
              break;
            }
          }
        }
      }

      auto PropagateEdge = [&](uint8_t Succ) -> bool {
        if (Succ >= Res.BlockCount) {
          return false;
        }
        if (!Visited[Succ]) {
          Visited[Succ] = true;
          InState[Succ] = Cur;
          if (QTail >= Queue.size()) {
            return false;
          }
          Queue[QTail++] = Succ;
          return true;
        }
        if (InState[Succ].StackDelta != Cur.StackDelta) {
          return false;
        }
        if (InState[Succ].RBPDelta.has_value() && InState[Succ].RBPDelta != Cur.RBPDelta) {
          InState[Succ].RBPDelta = std::nullopt;
          if (QTail >= Queue.size()) {
            return false;
          }
          Queue[QTail++] = Succ;
        }
        return true;
      };

      switch (LBlk.Block.Term) {
      case InlinedLeafTerm::Ret:
        if (Cur.StackDelta != 0) {
          return false;
        }
        break;
      case InlinedLeafTerm::CondJump:
        if (!PropagateEdge(LBlk.Block.TrueBlockIndex) || !PropagateEdge(LBlk.Block.FalseBlockIndex)) {
          return false;
        }
        break;
      case InlinedLeafTerm::Jump:
      case InlinedLeafTerm::Fallthrough:
        if (!PropagateEdge(LBlk.Block.TrueBlockIndex)) {
          return false;
        }
        break;
      }
    }

    for (size_t b = 0; b < Res.BlockCount; ++b) {
      if (!Visited[b]) {
        return false;
      }
    }
    return true;
  };

  // Recursive (bounded depth <= 2) CFG decoder for small callees:
  // Supports straight-line leaves, 1-hop tail-jump thunks, balanced stack frames (push/pop/sub/add/lea/rbp/leave),
  // memory-writing leaves, forward diamond/early-return CFGs, small internal loops (when AllowLoops), and
  // depth-2 nested direct CALLs.
  auto DecodeCalleeCFG = [&](auto& Self, uint8_t Depth, uint64_t CalleeEntryRIP, size_t MaxInsts, size_t MaxBlocks,
                             const AddrRange* ForbiddenRanges, size_t NumForbiddenRanges, CalleeDecodeResult& Out) -> bool {
    if (MaxInsts == 0 || MaxBlocks == 0 || MaxBlocks > MAX_INLINED_LEAF_BLOCKS) {
      return false;
    }

    auto IsForbiddenAddr = [&](uint64_t Addr) -> bool {
      for (size_t i = 0; i < NumForbiddenRanges; ++i) {
        if (Addr >= ForbiddenRanges[i].Start && Addr < ForbiddenRanges[i].End) {
          return true;
        }
      }
      return false;
    };

    if (!IsValidLeafTarget(CalleeEntryRIP) || IsForbiddenAddr(CalleeEntryRIP)) {
      return false;
    }

    std::array<uint64_t, MAX_INLINED_LEAF_BLOCKS * 2> Worklist {};
    size_t WorklistHead = 0;
    size_t WorklistTail = 0;

    auto AddWorklistPC = [&](uint64_t Addr) -> bool {
      for (size_t i = WorklistHead; i < WorklistTail; ++i) {
        if (Worklist[i] == Addr) {
          return true;
        }
      }
      if (Out.BlockCount + (WorklistTail - WorklistHead) >= MaxBlocks || WorklistTail >= Worklist.size()) {
        return false;
      }
      size_t Pos = WorklistTail;
      while (Pos > WorklistHead && Worklist[Pos - 1] > Addr) {
        Worklist[Pos] = Worklist[Pos - 1];
        --Pos;
      }
      Worklist[Pos] = Addr;
      ++WorklistTail;
      return true;
    };

    // Ensure TargetPC starts a block in Out.Blocks (splitting an already-decoded block at an exact
    // non-nested instruction boundary if needed) or is queued in Worklist. Rejects mid-instruction overlaps.
    auto EnsureTargetBlock = [&](uint64_t TargetPC) -> bool {
      for (size_t b = 0; b < Out.BlockCount; ++b) {
        if (Out.Blocks[b].IsNestedCalleeBlock) {
          continue;
        }
        if (Out.Blocks[b].Block.EntryPC == TargetPC) {
          return true;
        }
      }
      // Check if TargetPC falls inside an already-decoded block of this callee.
      for (size_t b = 0; b < Out.BlockCount; ++b) {
        if (Out.Blocks[b].IsNestedCalleeBlock) {
          continue;
        }
        auto& LBlk = Out.Blocks[b];
        const uint32_t Start = LBlk.Block.BodyStartIndex;
        const uint8_t Count = LBlk.Block.NumBodyInstructions;
        int SplitOff = -1;
        for (uint8_t i = 0; i < Count; ++i) {
          if (Out.IsNestedInst[Start + i]) {
            continue;
          }
          const auto& Inst = Out.Insts[Start + i];
          if (TargetPC == Inst.PC) {
            if (i == 0) {
              // Matches first instruction (only reachable when EntryPC differed due to thunk preamble).
              return false;
            }
            SplitOff = i;
            break;
          }
          if (TargetPC > Inst.PC && TargetPC < Inst.PC + Inst.InstSize) {
            return false; // Mid-instruction overlapping jump
          }
        }
        if (SplitOff < 0 && !LBlk.TermFromNestedCall &&
            (LBlk.Block.Term == InlinedLeafTerm::Ret || LBlk.Block.Term == InlinedLeafTerm::CondJump || LBlk.Block.Term == InlinedLeafTerm::Jump)) {
          const auto& TInst = LBlk.Block.TermInst;
          if (TargetPC == TInst.PC) {
            SplitOff = Count;
          } else if (TargetPC > TInst.PC && TargetPC < TInst.PC + TInst.InstSize) {
            return false; // Mid-instruction overlapping jump into terminator
          }
        }
        if (SplitOff >= 0) {
          if (Out.BlockCount + (WorklistTail - WorklistHead) >= MaxBlocks) {
            return false;
          }
          const size_t NewIdx = Out.BlockCount++;
          Out.Blocks[NewIdx] = LBlk;
          Out.Blocks[NewIdx].Block.EntryPC = TargetPC;
          Out.Blocks[NewIdx].Block.BodyStartIndex = Start + static_cast<uint32_t>(SplitOff);
          Out.Blocks[NewIdx].Block.NumBodyInstructions = static_cast<uint8_t>(Count - SplitOff);

          LBlk.Block.EndPC = TargetPC;
          LBlk.Block.NumBodyInstructions = static_cast<uint8_t>(SplitOff);
          LBlk.Block.Term = InlinedLeafTerm::Fallthrough;
          LBlk.Block.TermInst = {};
          LBlk.PendingTruePC = TargetPC;
          LBlk.PendingFalsePC = 0;
          LBlk.ResolvedTrueIdx = static_cast<int8_t>(NewIdx);
          LBlk.ResolvedFalseIdx = -1;
          LBlk.TermFromNestedCall = false;
          return true;
        }
      }
      return AddWorklistPC(TargetPC);
    };

    uint64_t RegionStart = CalleeEntryRIP;
    uint64_t MaxRegionEnd = CalleeEntryRIP;
    bool Failed = false;

    auto IsInRegionSpan = [&](uint64_t Addr) -> bool {
      if (Addr < RegionStart || (Addr - RegionStart) >= MAX_INLINED_LEAF_SPAN) {
        return false;
      }
      if (Out.FollowedTailJump && Addr >= CalleeEntryRIP && Addr < CalleeEntryRIP + Out.PrimarySize) {
        return false;
      }
      return IsValidLeafTarget(Addr) && !IsForbiddenAddr(Addr);
    };

    AddWorklistPC(CalleeEntryRIP);

    while (WorklistHead < WorklistTail && !Failed) {
      const uint64_t BlockEntryPC = Worklist[WorklistHead++];
      // Skip if BlockEntryPC was already created by an earlier split.
      bool AlreadyDecoded = false;
      for (size_t b = 0; b < Out.BlockCount; ++b) {
        if (!Out.Blocks[b].IsNestedCalleeBlock && Out.Blocks[b].Block.EntryPC == BlockEntryPC) {
          AlreadyDecoded = true;
          break;
        }
      }
      if (AlreadyDecoded) {
        continue;
      }
      if (Out.BlockCount >= MaxBlocks) {
        Failed = true;
        break;
      }

      uint64_t NextStopPC = std::numeric_limits<uint64_t>::max();
      for (size_t i = WorklistHead; i < WorklistTail; ++i) {
        if (Worklist[i] > BlockEntryPC && Worklist[i] < NextStopPC) {
          NextStopPC = Worklist[i];
        }
      }
      for (size_t b = 0; b < Out.BlockCount; ++b) {
        if (!Out.Blocks[b].IsNestedCalleeBlock && Out.Blocks[b].Block.EntryPC > BlockEntryPC && Out.Blocks[b].Block.EntryPC < NextStopPC) {
          NextStopPC = Out.Blocks[b].Block.EntryPC;
        }
      }

      LocalLeafBlock CurBlock {};
      CurBlock.Block.EntryPC = BlockEntryPC;
      CurBlock.Block.BodyStartIndex = static_cast<uint32_t>(Out.InstCount);
      uint64_t LeafPC = BlockEntryPC;
      bool BlockFinished = false;

      for (size_t Step = 0; Step < MaxInsts + 4; ++Step) {
        if (LeafPC == NextStopPC) {
          CurBlock.Block.EndPC = LeafPC;
          CurBlock.Block.Term = InlinedLeafTerm::Fallthrough;
          CurBlock.PendingTruePC = NextStopPC;
          MaxRegionEnd = std::max(MaxRegionEnd, LeafPC);
          Out.Blocks[Out.BlockCount++] = CurBlock;
          BlockFinished = true;
          break;
        }
        if (LeafPC > NextStopPC || IsForbiddenAddr(LeafPC)) {
          Failed = true;
          break;
        }
        if (LeafPC < SavedExecRangeBase || LeafPC >= SavedExecRangeEnd || LeafPC < SectionMinAddress || LeafPC >= SectionMaxAddress) {
          Failed = true;
          break;
        }

        const uint64_t LeafMinPage = LeafPC & FEXCore::Utils::FEX_PAGE_MASK;
        const uint64_t LeafMaxPage = (LeafPC + MAX_INST_SIZE - 1) & FEXCore::Utils::FEX_PAGE_MASK;
        if (!HasBoundedExecRange && (LeafMinPage != CallPage || LeafMaxPage != CallPage)) {
          Failed = true;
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
          Failed = true;
          break;
        }

        const uint64_t LeafEnd = LeafPC + DecodeInst->InstSize;
        if (LeafEnd > SavedExecRangeEnd || LeafEnd > SectionMaxAddress || LeafEnd > NextStopPC) {
          Failed = true;
          break;
        }

        if (!PushLeafPage(LeafMinPage)) {
          Failed = true;
          break;
        }
        if (LeafMaxPage != LeafMinPage && LeafEnd > LeafMaxPage && !PushLeafPage(LeafMaxPage)) {
          Failed = true;
          break;
        }

        constexpr auto BranchForbiddenPrefixes = X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_LOCK |
                                                 X86Tables::DecodeFlags::FLAG_REP_PREFIX | X86Tables::DecodeFlags::FLAG_REPNE_PREFIX;
        const bool CleanBranchPrefixes = (DecodeInst->Flags & BranchForbiddenPrefixes) == 0;
        constexpr auto RetForbiddenPrefixes =
          X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_LOCK | X86Tables::DecodeFlags::FLAG_REPNE_PREFIX;

        // Near RET (0xC3) including AMD/GCC repz ret (F3 C3).
        const bool IsNearRet = DecodeInst->TableInfo == &X86Tables::BaseOps[0xC3] && (DecodeInst->Flags & RetForbiddenPrefixes) == 0;
        if (IsNearRet) {
          CurBlock.Block.EndPC = LeafEnd;
          CurBlock.Block.Term = InlinedLeafTerm::Ret;
          CurBlock.Block.TermInst = *DecodeInst;
          MaxRegionEnd = std::max(MaxRegionEnd, LeafEnd);
          Out.Blocks[Out.BlockCount++] = CurBlock;
          ++Out.NumRetBlocks;
          BlockFinished = true;
          break;
        }

        // Direct unconditional JMP (rel8/rel32):
        // 1) From initial straight-line entry (before any internal branch), follow at most 1 hop for thunks.
        // 2) Inside a multi-block callee, allow forward merges within [RegionStart, RegionStart + MAX_INLINED_LEAF_SPAN).
        // 3) When AllowLoops, allow backward internal loop back-edges within the bounded span.
        const bool IsDirectJump = (DecodeInst->TableInfo == &X86Tables::BaseOps[0xE9] || DecodeInst->TableInfo == &X86Tables::BaseOps[0xEB]) &&
                                  DecodeInst->Src[0].IsLiteral() && CleanBranchPrefixes;
        if (IsDirectJump) {
          const int64_t SignedDisp = static_cast<int64_t>(DecodeInst->Src[0].Literal());
          const uint64_t JmpTarget = LeafEnd + DecodeInst->Src[0].Literal();
          if (JmpTarget == LeafPC || !IsValidLeafTarget(JmpTarget) || IsForbiddenAddr(JmpTarget)) {
            Failed = true;
            break;
          }
          if (Out.BlockCount == 0 && WorklistHead == WorklistTail && !Out.FollowedTailJump) {
            if (JmpTarget >= CalleeEntryRIP && JmpTarget < LeafEnd) {
              // Tight backward jump inside the very first block (e.g. loop with no prior branch)
              if (!AllowLoops || Out.TotalInstCount >= MaxInsts) {
                Failed = true;
                break;
              }
              CurBlock.Block.EndPC = LeafEnd;
              CurBlock.Block.Term = InlinedLeafTerm::Jump;
              CurBlock.Block.TermInst = *DecodeInst;
              CurBlock.PendingTruePC = JmpTarget;
              MaxRegionEnd = std::max(MaxRegionEnd, LeafEnd);
              Out.Blocks[Out.BlockCount++] = CurBlock;
              Out.HasLoop = true;
              Out.HasOwnLoop = true;
              ++Out.TotalInstCount;
              if (!EnsureTargetBlock(JmpTarget)) {
                Failed = true;
                break;
              }
              BlockFinished = true;
              break;
            }
            Out.PrimarySize = LeafEnd - CalleeEntryRIP;
            Out.TailTargetRIP = JmpTarget;
            Out.FollowedTailJump = true;
            RegionStart = JmpTarget;
            MaxRegionEnd = JmpTarget;
            if (CurBlock.Block.NumBodyInstructions == 0) {
              CurBlock.Block.EntryPC = JmpTarget;
            }
            LeafPC = JmpTarget;
            continue;
          }
          const bool IsForward = SignedDisp >= 0;
          const bool IsInternalJump = Out.TotalInstCount < MaxInsts && IsInRegionSpan(JmpTarget) &&
                                      (IsForward ? (Out.BlockCount > 0 || WorklistHead < WorklistTail) : AllowLoops);
          if (IsInternalJump) {
            CurBlock.Block.EndPC = LeafEnd;
            CurBlock.Block.Term = InlinedLeafTerm::Jump;
            CurBlock.Block.TermInst = *DecodeInst;
            CurBlock.PendingTruePC = JmpTarget;
            MaxRegionEnd = std::max(MaxRegionEnd, LeafEnd);
            Out.Blocks[Out.BlockCount++] = CurBlock;
            if (!IsForward) {
              Out.HasLoop = true;
              Out.HasOwnLoop = true;
            }
            ++Out.TotalInstCount;
            if (!EnsureTargetBlock(JmpTarget)) {
              Failed = true;
              break;
            }
            BlockFinished = true;
            break;
          }
          Failed = true;
          break;
        }

        // Direct Jcc (rel8 0x70..0x7F or rel32 0x0F 0x80..0x8F) inside the bounded callee span.
        // Forward edges are always allowed; backward edges are allowed when AllowLoops is true.
        const bool IsDirectCondJump =
          CleanBranchPrefixes && DecodeInst->Src[0].IsLiteral() &&
          ((InTable(DecodeInst->TableInfo, X86Tables::BaseOps) && DecodeInst->OPRaw >= 0x70 && DecodeInst->OPRaw <= 0x7F) ||
           (InTable(DecodeInst->TableInfo, X86Tables::SecondBaseOps) && DecodeInst->OPRaw >= 0x80 && DecodeInst->OPRaw <= 0x8F));
        if (IsDirectCondJump) {
          if (Out.TotalInstCount >= MaxInsts) {
            Failed = true;
            break;
          }
          const int64_t SignedDisp = static_cast<int64_t>(DecodeInst->Src[0].Literal());
          const uint64_t FallthroughPC = LeafEnd;
          const uint64_t TakenPC = LeafEnd + DecodeInst->Src[0].Literal();
          if (SignedDisp < 0 && !AllowLoops) {
            Failed = true;
            break;
          }
          if (!IsInRegionSpan(FallthroughPC) || !IsInRegionSpan(TakenPC)) {
            Failed = true;
            break;
          }
          if (TakenPC == FallthroughPC) {
            CurBlock.Block.EndPC = LeafEnd;
            CurBlock.Block.Term = InlinedLeafTerm::Fallthrough;
            CurBlock.Block.TermInst = *DecodeInst;
            CurBlock.PendingTruePC = FallthroughPC;
            MaxRegionEnd = std::max(MaxRegionEnd, LeafEnd);
            Out.Blocks[Out.BlockCount++] = CurBlock;
            ++Out.TotalInstCount;
            if (!EnsureTargetBlock(FallthroughPC)) {
              Failed = true;
              break;
            }
            BlockFinished = true;
            break;
          }
          CurBlock.Block.EndPC = LeafEnd;
          CurBlock.Block.Term = InlinedLeafTerm::CondJump;
          CurBlock.Block.TermInst = *DecodeInst;
          CurBlock.PendingTruePC = TakenPC;
          CurBlock.PendingFalsePC = FallthroughPC;
          MaxRegionEnd = std::max(MaxRegionEnd, LeafEnd);
          Out.Blocks[Out.BlockCount++] = CurBlock;
          if (SignedDisp < 0) {
            Out.HasLoop = true;
            Out.HasOwnLoop = true;
          }
          ++Out.TotalInstCount;
          if (!EnsureTargetBlock(FallthroughPC) || !EnsureTargetBlock(TakenPC)) {
            Failed = true;
            break;
          }
          BlockFinished = true;
          break;
        }

        // Bounded depth-2 nested direct CALL rel32 (0xE8) inside outer callee B (Depth == 0 only).
        const bool IsDirectCall =
          Depth == 0 && DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8] && CleanBranchPrefixes && DecodeInst->Src[0].IsLiteral();
        if (IsDirectCall) {
          const uint64_t NestedCallPC = LeafPC;
          const uint8_t NestedCallSize = DecodeInst->InstSize;
          const uint64_t NestedNextRIP = LeafEnd;
          const uint64_t NestedTargetRIP = LeafEnd + DecodeInst->Src[0].Literal();
          if (Out.TotalInstCount + 2 > MaxInsts || !IsValidLeafTarget(NestedTargetRIP) || !IsValidLeafTarget(NestedNextRIP)) {
            Failed = true;
            break;
          }

          // Forbid C from recursing into A, B's entry/thunk, CurBlock, or any already-decoded B block.
          std::array<AddrRange, MAX_INLINED_LEAF_BLOCKS + 6> NestedForbidden {};
          size_t NestedForbiddenCount = 0;
          auto AddForbidden = [&](uint64_t S, uint64_t E) {
            if (NestedForbiddenCount < NestedForbidden.size() && E > S) {
              NestedForbidden[NestedForbiddenCount++] = {S, E};
            }
          };
          AddForbidden(CallPC, CallPC + 1);
          AddForbidden(NextRIP, NextRIP + 1);
          AddForbidden(CalleeEntryRIP, CalleeEntryRIP + (Out.FollowedTailJump ? Out.PrimarySize : 1));
          if (Out.FollowedTailJump) {
            AddForbidden(Out.TailTargetRIP, Out.TailTargetRIP + 1);
          }
          AddForbidden(CurBlock.Block.EntryPC, std::max(CurBlock.Block.EntryPC + 1, NestedNextRIP));
          AddForbidden(NestedCallPC, NestedNextRIP + 1);
          for (size_t b = 0; b < Out.BlockCount; ++b) {
            if (!Out.Blocks[b].IsNestedCalleeBlock) {
              AddForbidden(Out.Blocks[b].Block.EntryPC, std::max(Out.Blocks[b].Block.EntryPC + 1, Out.Blocks[b].Block.EndPC));
            }
          }

          const size_t RemInstsForC = MaxInsts - Out.TotalInstCount - 1;
          CalleeDecodeResult CRes;
          if (!Self(Self, /*Depth=*/1, NestedTargetRIP, RemInstsForC, MaxBlocks, NestedForbidden.data(), NestedForbiddenCount, CRes)) {
            Failed = true;
            break;
          }
          if (CRes.NeedsReturnAddrCheck || CRes.NumRetBlocks == 0) {
            Failed = true;
            break;
          }

          const bool CNeedsPushPop = CRes.HasMemoryAccess || CRes.HasMemoryWrite || CRes.UsesRSP;
          const size_t SynthInsns = 1 + (CNeedsPushPop ? CRes.NumRetBlocks : 0);
          if (Out.TotalInstCount + CRes.TotalInstCount + SynthInsns > MaxInsts ||
              Out.InstCount + CRes.InstCount + SynthInsns > MAX_INLINED_LEAF_BODY_INSNS) {
            Failed = true;
            break;
          }

          bool CBlock0Targeted = false;
          for (size_t i = 0; i < CRes.BlockCount; ++i) {
            const auto& CB = CRes.Blocks[i].Block;
            if ((CB.Term != InlinedLeafTerm::Ret && CB.TrueBlockIndex == 0) || (CB.Term == InlinedLeafTerm::CondJump && CB.FalseBlockIndex == 0)) {
              CBlock0Targeted = true;
              break;
            }
          }

          // Case 1: Single-block straight-line C splices directly into CurBlock (0 extra blocks).
          if (CRes.BlockCount == 1 && CRes.Blocks[0].Block.Term == InlinedLeafTerm::Ret && !CBlock0Targeted) {
            // Represents B's CALL PC for mid-block splitting
            Out.AppendBodyInst(CurBlock, MakeSynthNestedCallOp(CNeedsPushPop ? 0x68 : 0x6A, NestedCallPC, NestedCallSize), /*IsNested=*/false);

            for (size_t i = 0; i < CRes.InstCount; ++i) {
              Out.AppendBodyInst(CurBlock, CRes.Insts[i], /*IsNested=*/true);
            }

            if (CNeedsPushPop) {
              const auto& CRet = CRes.Blocks[0].Block.TermInst;
              Out.AppendBodyInst(CurBlock, MakeSynthNestedCallOp(0xC3, CRet.PC, CRet.InstSize), /*IsNested=*/true);
            }

            if (CRes.HasLoop) {
              Out.HasLoop = true;
            }
            Out.HasNestedCall = true;
            MaxRegionEnd = std::max(MaxRegionEnd, NestedNextRIP);
            LeafPC = NestedNextRIP;
            continue;
          }

          // Case 2: Multi-block (or looping) C splices into Out.Blocks with C's Ret blocks
          // falling through to NestedNextRIP.
          const bool MergeC0 = !CBlock0Targeted;
          const size_t AddedBlocks = MergeC0 ? CRes.BlockCount : (CRes.BlockCount + 1);
          if (Out.BlockCount + AddedBlocks + (WorklistTail - WorklistHead) > MaxBlocks) {
            Failed = true;
            break;
          }

          // Emit nested CALL boundary op at end of CurBlock's B-instructions.
          Out.AppendBodyInst(CurBlock, MakeSynthNestedCallOp(CNeedsPushPop ? 0x68 : 0x6A, NestedCallPC, NestedCallSize), /*IsNested=*/false);

          std::array<uint8_t, MAX_INLINED_LEAF_BLOCKS> CBlockMap {};
          if (MergeC0) {
            for (size_t i = 0; i < CRes.BlockCount; ++i) {
              CBlockMap[i] = static_cast<uint8_t>(Out.BlockCount + i);
            }
          } else {
            CurBlock.Block.EndPC = NestedNextRIP;
            CurBlock.Block.Term = InlinedLeafTerm::Fallthrough;
            CurBlock.ResolvedTrueIdx = static_cast<int8_t>(Out.BlockCount + 1);
            Out.Blocks[Out.BlockCount++] = CurBlock;
            for (size_t i = 0; i < CRes.BlockCount; ++i) {
              CBlockMap[i] = static_cast<uint8_t>(Out.BlockCount + i);
            }
          }

          for (size_t i = 0; i < CRes.BlockCount; ++i) {
            const auto& CSrc = CRes.Blocks[i].Block;
            LocalLeafBlock Dst {};
            if (i == 0 && MergeC0) {
              Dst = CurBlock;
              Dst.Block.EndPC = NestedNextRIP;
              Dst.IsNestedCalleeBlock = false;
              Dst.TermFromNestedCall = true;
            } else {
              Dst.Block.EntryPC = CSrc.EntryPC;
              Dst.Block.EndPC = CSrc.EndPC;
              Dst.Block.BodyStartIndex = static_cast<uint32_t>(Out.InstCount);
              Dst.Block.NumBodyInstructions = 0;
              Dst.IsNestedCalleeBlock = true;
              Dst.TermFromNestedCall = true;
            }

            for (uint8_t k = 0; k < CSrc.NumBodyInstructions; ++k) {
              Out.AppendBodyInst(Dst, CRes.Insts[CSrc.BodyStartIndex + k], /*IsNested=*/true);
            }

            if (CSrc.Term == InlinedLeafTerm::Ret) {
              if (CNeedsPushPop) {
                Out.AppendBodyInst(Dst, MakeSynthNestedCallOp(0xC3, CSrc.TermInst.PC, CSrc.TermInst.InstSize), /*IsNested=*/true);
              }
              Dst.Block.Term = InlinedLeafTerm::Fallthrough;
              Dst.PendingTruePC = NestedNextRIP;
              Dst.ResolvedTrueIdx = -1;
            } else {
              Dst.Block.Term = CSrc.Term;
              Dst.Block.TermInst = CSrc.TermInst;
              Dst.ResolvedTrueIdx = static_cast<int8_t>(CBlockMap[CSrc.TrueBlockIndex]);
              if (CSrc.Term == InlinedLeafTerm::CondJump) {
                Dst.ResolvedFalseIdx = static_cast<int8_t>(CBlockMap[CSrc.FalseBlockIndex]);
                ++Out.TotalInstCount;
              } else if (CSrc.Term == InlinedLeafTerm::Jump) {
                ++Out.TotalInstCount;
              }
            }

            Out.Blocks[Out.BlockCount++] = Dst;
          }

          if (CRes.HasLoop) {
            Out.HasLoop = true;
          }
          Out.HasNestedCall = true;
          MaxRegionEnd = std::max(MaxRegionEnd, NestedNextRIP);
          if (!EnsureTargetBlock(NestedNextRIP)) {
            Failed = true;
            break;
          }
          BlockFinished = true;
          break;
        }

        if (Out.TotalInstCount >= MaxInsts || Out.InstCount >= MAX_INLINED_LEAF_BODY_INSNS) {
          Failed = true;
          break;
        }

        if (!IsAllowedLeafBodyOp(*DecodeInst)) {
          Failed = true;
          break;
        }

        Out.AppendBodyInst(CurBlock, *DecodeInst, /*IsNested=*/false);
        LeafPC = LeafEnd;
      }

      if (!BlockFinished) {
        Failed = true;
      }
    }

    if (Failed || Out.BlockCount == 0 || Out.NumRetBlocks == 0 || Out.TotalInstCount == 0 || Out.TotalInstCount > MaxInsts) {
      return false;
    }

    // Do not inline an outer callee that has BOTH its own internal loop AND a depth-2 nested call:
    // synthetic inlined-leaf IR blocks lack a real GuestEntryOffset, so SuspendAnalysis cannot
    // safely attach a per-iteration suspend check to a callee-internal call-loop header.
    if (Out.HasOwnLoop && Out.HasNestedCall) {
      return false;
    }

    auto FindBlockIdx = [&](uint64_t EntryAddr) -> int {
      for (size_t idx = 0; idx < Out.BlockCount; ++idx) {
        if (!Out.Blocks[idx].IsNestedCalleeBlock && Out.Blocks[idx].Block.EntryPC == EntryAddr) {
          return static_cast<int>(idx);
        }
      }
      return -1;
    };

    for (size_t b = 0; b < Out.BlockCount; ++b) {
      auto& LBlk = Out.Blocks[b];
      if (LBlk.Block.Term == InlinedLeafTerm::CondJump) {
        const int T = (LBlk.ResolvedTrueIdx >= 0) ? LBlk.ResolvedTrueIdx : FindBlockIdx(LBlk.PendingTruePC);
        const int F = (LBlk.ResolvedFalseIdx >= 0) ? LBlk.ResolvedFalseIdx : FindBlockIdx(LBlk.PendingFalsePC);
        if (T < 0 || F < 0) {
          return false;
        }
        LBlk.ResolvedTrueIdx = static_cast<int8_t>(T);
        LBlk.ResolvedFalseIdx = static_cast<int8_t>(F);
        LBlk.Block.TrueBlockIndex = static_cast<uint8_t>(T);
        LBlk.Block.FalseBlockIndex = static_cast<uint8_t>(F);
      } else if (LBlk.Block.Term == InlinedLeafTerm::Jump || LBlk.Block.Term == InlinedLeafTerm::Fallthrough) {
        const int T = (LBlk.ResolvedTrueIdx >= 0) ? LBlk.ResolvedTrueIdx : FindBlockIdx(LBlk.PendingTruePC);
        if (T < 0) {
          return false;
        }
        LBlk.ResolvedTrueIdx = static_cast<int8_t>(T);
        LBlk.Block.TrueBlockIndex = static_cast<uint8_t>(T);
      }
    }

    // Core.cpp binds LeafIRBlocks[0] to the caller's current IR block (which contains pre-call
    // caller instructions and EmitInlinedLeafPushReturn/WriteReturn). If any internal branch inside
    // the outer callee targets block 0, prepend an empty Fallthrough bridge block at index 0 so
    // back-edges land cleanly on LeafIRBlocks[1] without re-executing pre-call instructions.
    if (Depth == 0) {
      bool Block0Targeted = false;
      for (size_t b = 0; b < Out.BlockCount; ++b) {
        const auto& Blk = Out.Blocks[b].Block;
        if ((Blk.Term != InlinedLeafTerm::Ret && Blk.TrueBlockIndex == 0) || (Blk.Term == InlinedLeafTerm::CondJump && Blk.FalseBlockIndex == 0)) {
          Block0Targeted = true;
          break;
        }
      }
      if (Block0Targeted) {
        if (Out.BlockCount >= MaxBlocks) {
          return false;
        }
        for (size_t b = Out.BlockCount; b > 0; --b) {
          Out.Blocks[b] = Out.Blocks[b - 1];
          auto& Blk = Out.Blocks[b].Block;
          if (Blk.Term != InlinedLeafTerm::Ret) {
            ++Blk.TrueBlockIndex;
            if (Out.Blocks[b].ResolvedTrueIdx >= 0) {
              ++Out.Blocks[b].ResolvedTrueIdx;
            }
          }
          if (Blk.Term == InlinedLeafTerm::CondJump) {
            ++Blk.FalseBlockIndex;
            if (Out.Blocks[b].ResolvedFalseIdx >= 0) {
              ++Out.Blocks[b].ResolvedFalseIdx;
            }
          }
        }
        LocalLeafBlock Bridge {};
        Bridge.Block.EntryPC = Out.Blocks[1].Block.EntryPC;
        Bridge.Block.EndPC = Out.Blocks[1].Block.EntryPC;
        Bridge.Block.BodyStartIndex = Out.Blocks[1].Block.BodyStartIndex;
        Bridge.Block.NumBodyInstructions = 0;
        Bridge.Block.Term = InlinedLeafTerm::Fallthrough;
        Bridge.Block.TrueBlockIndex = 1;
        Bridge.ResolvedTrueIdx = 1;
        Out.Blocks[0] = Bridge;
        ++Out.BlockCount;
      }
    }

    if (!ValidateCalleeStackAndMemory(Out, Depth)) {
      return false;
    }

    if (Out.FollowedTailJump) {
      Out.TailSize = MaxRegionEnd - Out.TailTargetRIP;
    } else {
      Out.PrimarySize = MaxRegionEnd - CalleeEntryRIP;
    }
    return true;
  };

  CalleeDecodeResult OuterResult;
  const bool Matched = DecodeCalleeCFG(DecodeCalleeCFG, /*Depth=*/0, TargetRIP, MaxBodyInsns, MAX_INLINED_LEAF_BLOCKS, nullptr, 0, OuterResult);

  // Restore caller decoder state unconditionally.
  InstStream = SavedInstStream;
  DecodeInst = SavedDecodeInst;
  InstructionSize = SavedInstructionSize;
  LastEscapePrefix = SavedLastEscapePrefix;
  REXByte = SavedREXByte;
  RecordInstBytes = SavedRecordInstBytes;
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
  FastPtr = nullptr;
  FastLimit = 0;

  if (!Matched) {
    if (!HitCallSiteSpecificReject && MaxBodyInsns == MAX_INLINED_LEAF_BODY_INSNS && HasBoundedExecRange) {
      FailedInlineLeafTargets.insert(TargetRIP);
    }
    return false;
  }

  bool HasLargeImm64 = false;
  const size_t SavedLeafInstSize = BlockInfo.InlinedLeafInstructions.size();
  const size_t SavedLeafBlockSize = BlockInfo.InlinedLeafBlocks.size();
  for (size_t i = 0; i < OuterResult.InstCount; ++i) {
    const auto& Inst = OuterResult.Insts[i];
    if (WantsDataMasks && !HasLargeImm64) {
      auto CheckLargeImm64 = [&](const X86Tables::DecodedOperand& Op) {
        if (Op.IsLiteral() && Op.Data.Literal.Size >= 8) {
          const int64_t SignedVal = static_cast<int64_t>(Op.Literal());
          if (SignedVal <= -0x10000 || SignedVal >= 0x10000) {
            HasLargeImm64 = true;
          }
        }
      };
      CheckLargeImm64(Inst.Dest);
      for (const auto& Src : Inst.Src) {
        CheckLargeImm64(Src);
      }
    }
    BlockInfo.InlinedLeafInstructions.push_back(Inst);
  }
  for (size_t b = 0; b < OuterResult.BlockCount; ++b) {
    auto Blk = OuterResult.Blocks[b].Block;
    Blk.BodyStartIndex += static_cast<uint32_t>(SavedLeafInstSize);
    BlockInfo.InlinedLeafBlocks.push_back(Blk);
  }

  Leaf.Size = OuterResult.PrimarySize;
  Leaf.TailTargetRIP = OuterResult.TailTargetRIP;
  Leaf.TailSize = OuterResult.TailSize;
  Leaf.BodyStartIndex = static_cast<uint32_t>(SavedLeafInstSize);
  Leaf.NumBodyInstructions = static_cast<uint8_t>(OuterResult.InstCount);
  Leaf.NumTotalInstructions = OuterResult.TotalInstCount;
  Leaf.BlockStartIndex = static_cast<uint32_t>(SavedLeafBlockSize);
  Leaf.NumBlocks = static_cast<uint8_t>(OuterResult.BlockCount);
  Leaf.UsesRSP = OuterResult.UsesRSP;
  Leaf.HasMemoryAccess = OuterResult.HasMemoryAccess;
  Leaf.HasMemoryWrite = OuterResult.HasMemoryWrite;
  Leaf.NeedsReturnAddrCheck = OuterResult.NeedsReturnAddrCheck;
  Leaf.HasLoopOrNestedCall = OuterResult.HasLoop || OuterResult.HasNestedCall;

  // Commit callee code pages (including any tail-jump and depth-2 nested callee pages) to
  // BlockInfo.CodePages so SMC / mprotect / munmap invalidation on any page invalidates this caller.
  for (size_t i = 0; i < LeafPageCount; ++i) {
    RecordCodePage(LeafPages[i]);
  }

  const bool PrimaryWindowed = TargetRIP >= EntryPoint && TargetRIP + Leaf.Size <= EntryPoint + MAX_FORWARD_BRANCH_DIST;
  const bool TailWindowed =
    Leaf.TailSize == 0 || (Leaf.TailTargetRIP >= EntryPoint && Leaf.TailTargetRIP + Leaf.TailSize <= EntryPoint + MAX_FORWARD_BRANCH_DIST);
  Leaf.IsDiskCacheWindowed = !OuterResult.HasNestedCall && !HasLargeImm64 && PrimaryWindowed && TailWindowed;
  if (Leaf.IsDiskCacheWindowed) {
    DecodedMaxAddress = std::max(DecodedMaxAddress, TargetRIP + Leaf.Size);
    if (Leaf.TailSize != 0) {
      DecodedMaxAddress = std::max(DecodedMaxAddress, Leaf.TailTargetRIP + Leaf.TailSize);
    }
  } else {
    BlockInfo.HasNonDiskCacheableInline = true;
  }
  if (Leaf.HasMemoryWrite || OuterResult.HasLoop || OuterResult.HasNestedCall || TargetRIP < CallPC ||
      (Leaf.TailSize != 0 && Leaf.TailTargetRIP < CallPC) || !Leaf.IsDiskCacheWindowed) {
    BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, CallPC);
  }

  BlockInfo.InlinedLeaves.emplace(CallPC, Leaf);
  TotalInstructions += Leaf.NumTotalInstructions;
  return true;
}

bool Decoder::TryDiscoverSwitchJumpTable(const uint8_t* BaseInstStream) {
  if (!CTX->Config.Multiblock || Kind == UnitKind::Counted || HitBadRelocation || HotMutatedSMCRIP) {
    return false;
  }

  // Only inspect live guest memory mappings (skip offline buffer-relocated checks like CheckIfCacheable).
  if (reinterpret_cast<uintptr_t>(BaseInstStream) != EntryPoint) {
    return false;
  }

  // Must have enough instruction budget remaining for at least the minimum switch cases.
  if (DecodedSize + MIN_SWITCH_JUMP_TABLE_CASES >= MaxInst || DecodedSize <= BlockStartOffset) {
    return false;
  }

  const auto& JmpInst = *DecodeInst;
  if (!JmpInst.TableInfo || JmpInst.TableInfo->OpcodeDispatcher.OpDispatch != &IR::OpDispatchBuilder::JUMPAbsoluteOp) {
    return false;
  }

  // Reject 16-bit operand size, lock prefix, or 16-bit/32-bit address-size overrides on the jump.
  if (JmpInst.Flags & (DecodeFlags::FLAG_OPERAND_SIZE | DecodeFlags::FLAG_ADDRESS_SIZE | DecodeFlags::FLAG_LOCK)) {
    return false;
  }

  const bool Is64Bit = BlockInfo.Is64BitMode;
  const uint32_t PtrBytes = Is64Bit ? 8 : 4;
  const IR::OpSize AddrSize = Is64Bit ? IR::OpSize::i64Bit : IR::OpSize::i32Bit;

  const size_t CurCount = DecodedSize - BlockStartOffset;
  const X86Tables::DecodedInst* CurInsts = &DecodedBuffer[BlockStartOffset];
  const uint64_t SwitchBlockEntry = CurInsts[0].PC;
  const uint64_t JmpEnd = JmpInst.PC + JmpInst.InstSize;

  auto IsSimpleGPR = [](const X86Tables::DecodedOperand& Op) -> bool {
    return Op.IsGPR() && !Op.Data.GPR.HighBits && Op.Data.GPR.GPR <= FEXCore::X86State::REG_R15;
  };

  auto GetDstBytes = [](const X86Tables::DecodedInst& Inst) -> uint32_t {
    const uint32_t SizeFlag = DecodeFlags::GetSizeDstFlags(Inst.Flags);
    if (SizeFlag < DecodeFlags::SIZE_8BIT || SizeFlag > DecodeFlags::SIZE_64BIT) {
      return 0;
    }
    return 1U << (SizeFlag - 1);
  };

  auto IsPrimaryGroup1 = [](const X86Tables::DecodedInst& Inst) -> bool {
    return (Inst.OPRaw == 0x80 || Inst.OPRaw == 0x81 || Inst.OPRaw == 0x83) && Inst.TableInfo >= X86Tables::PrimaryInstGroupOps.data() &&
           Inst.TableInfo < X86Tables::PrimaryInstGroupOps.data() + X86Tables::PrimaryInstGroupOps.size();
  };

  auto IsBaseOp = [](const X86Tables::DecodedInst& Inst, uint16_t Op) -> bool {
    return Inst.OP == Op && Inst.TableInfo == &X86Tables::BaseOps[Op];
  };

  auto IsSecondOp = [](const X86Tables::DecodedInst& Inst, uint16_t Op) -> bool {
    return Inst.OP == Op && Inst.TableInfo == &X86Tables::SecondBaseOps[Op];
  };

  auto IsMOVSXD = [Is64Bit](const X86Tables::DecodedInst& Inst) -> bool {
    return Is64Bit && Inst.OPRaw == 0x63 && Inst.TableInfo && Inst.TableInfo->OpcodeDispatcher.OpDispatch == &IR::OpDispatchBuilder::MOVSXDOp;
  };

  auto IsNOP = [](const X86Tables::DecodedInst& Inst) -> bool {
    if (!Inst.TableInfo) {
      return false;
    }
    if (Inst.TableInfo->OpcodeDispatcher.OpDispatch == &IR::OpDispatchBuilder::NOPOp) {
      return true;
    }
    // Plain 0x90 (without REX.B, which encodes XCHG r8, rax).
    return Inst.OP == 0x90 && Inst.TableInfo == &X86Tables::BaseOps[0x90] && (Inst.Flags & DecodeFlags::FLAG_REX_XGPR_B) == 0;
  };

  auto IsNoFlagClobber = [&](const X86Tables::DecodedInst& Inst) -> bool {
    if (!Inst.TableInfo) {
      return false;
    }
    if (IsNOP(Inst) || IsBaseOp(Inst, 0x88) || IsBaseOp(Inst, 0x89) || IsBaseOp(Inst, 0x8A) || IsBaseOp(Inst, 0x8B) ||
        IsBaseOp(Inst, 0x8D) || IsMOVSXD(Inst)) {
      return true;
    }
    if (Inst.OP >= 0xB0 && Inst.OP <= 0xBF && IsBaseOp(Inst, Inst.OP)) {
      return true;
    }
    if ((Inst.OP >= 0x50 && Inst.OP <= 0x57 && IsBaseOp(Inst, Inst.OP)) || IsBaseOp(Inst, 0x68) || IsBaseOp(Inst, 0x6A)) {
      return true;
    }
    if ((Inst.OPRaw == 0xC6 || Inst.OPRaw == 0xC7) && Inst.TableInfo >= X86Tables::PrimaryInstGroupOps.data() &&
        Inst.TableInfo < X86Tables::PrimaryInstGroupOps.data() + X86Tables::PrimaryInstGroupOps.size()) {
      X86Tables::ModRMDecoded ModRM {.Hex = Inst.ModRM};
      return ModRM.reg == 0;
    }
    if (IsSecondOp(Inst, 0xB6) || IsSecondOp(Inst, 0xB7) || IsSecondOp(Inst, 0xBE) || IsSecondOp(Inst, 0xBF) ||
        (Inst.OP >= 0x40 && Inst.OP <= 0x4F && IsSecondOp(Inst, Inst.OP)) || (Inst.OP >= 0x90 && Inst.OP <= 0x9F && IsSecondOp(Inst, Inst.OP))) {
      return true;
    }
    return false;
  };

  auto InTable = [](const X86Tables::X86InstInfo* Info, const auto& Table) -> bool {
    return Info >= Table.data() && Info < (Table.data() + Table.size());
  };

  auto InstMayWriteGPR = [&](const X86Tables::DecodedInst& Inst, uint8_t Reg) -> bool {
    if (!Inst.TableInfo) {
      return true;
    }
    // Read-only / control-flow ops that write no GPRs.
    if (IsNOP(Inst) || (Inst.OP >= 0x38 && Inst.OP <= 0x3D && IsBaseOp(Inst, Inst.OP)) || IsBaseOp(Inst, 0x84) || IsBaseOp(Inst, 0x85) ||
        IsBaseOp(Inst, 0xA8) || IsBaseOp(Inst, 0xA9) || IsSecondOp(Inst, 0xA3) || (Inst.OP >= 0x70 && Inst.OP <= 0x7F && IsBaseOp(Inst, Inst.OP)) ||
        (Inst.OP >= 0x80 && Inst.OP <= 0x8F && IsSecondOp(Inst, Inst.OP)) || IsBaseOp(Inst, 0xE9) || IsBaseOp(Inst, 0xEB)) {
      return false;
    }
    // BT r/m, imm8 (0F BA /4) writes only CF.
    if (Inst.OPRaw == 0xBA && InTable(Inst.TableInfo, X86Tables::SecondInstGroupOps)) {
      X86Tables::ModRMDecoded ModRM {.Hex = Inst.ModRM};
      if (ModRM.reg == 4) {
        return false;
      }
    }
    if (IsPrimaryGroup1(Inst)) {
      X86Tables::ModRMDecoded ModRM {.Hex = Inst.ModRM};
      if (ModRM.reg == 7) {
        return false; // CMP
      }
      return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg;
    }
    if ((Inst.OPRaw == 0xF6 || Inst.OPRaw == 0xF7) && InTable(Inst.TableInfo, X86Tables::PrimaryInstGroupOps)) {
      X86Tables::ModRMDecoded ModRM {.Hex = Inst.ModRM};
      if (ModRM.reg == 0 || ModRM.reg == 1) {
        return false; // TEST
      }
      if (ModRM.reg == 2 || ModRM.reg == 3) {
        return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg; // NOT / NEG
      }
      return true;
    }
    if ((Inst.OP >= 0x50 && Inst.OP <= 0x57 && IsBaseOp(Inst, Inst.OP)) || IsBaseOp(Inst, 0x68) || IsBaseOp(Inst, 0x6A)) {
      return Reg == FEXCore::X86State::REG_RSP;
    }
    if (IsBaseOp(Inst, 0xE8) && (Inst.Src[0].IsLiteral() || Inst.Src[0].IsLiteralPatchable()) && Inst.Src[0].Literal() == 0) {
      return Reg == FEXCore::X86State::REG_RSP;
    }
    if (Inst.OP >= 0x58 && Inst.OP <= 0x5F && IsBaseOp(Inst, Inst.OP)) {
      return Reg == FEXCore::X86State::REG_RSP || (Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg);
    }
    // Basic ALU ops 0x00..0x35 (ADD/OR/ADC/SBB/AND/SUB/XOR).
    if (Inst.OP <= 0x35 && (Inst.OP & 7) <= 5 && IsBaseOp(Inst, Inst.OP)) {
      if ((Inst.OP & 7) >= 4) {
        return Reg == FEXCore::X86State::REG_RAX;
      }
      return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg;
    }
    // 2/3-operand IMUL, CBW/CWDE/CDQE, CWD/CDQ/CQO, BSF/BSR, BSWAP.
    if (IsBaseOp(Inst, 0x69) || IsBaseOp(Inst, 0x6B) || IsSecondOp(Inst, 0xAF) || IsSecondOp(Inst, 0xBC) || IsSecondOp(Inst, 0xBD) ||
        (Inst.OP >= 0xC8 && Inst.OP <= 0xCF && IsSecondOp(Inst, Inst.OP))) {
      return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg;
    }
    if (IsBaseOp(Inst, 0x98)) {
      return Reg == FEXCore::X86State::REG_RAX;
    }
    if (IsBaseOp(Inst, 0x99)) {
      return Reg == FEXCore::X86State::REG_RDX;
    }
    // Common pure XMM-dest / XMM-store SSE ops (e.g. pxor/xorps/movaps/movdqa/movsd/movss in loop preheaders).
    if ((Inst.TableInfo->Flags & X86Tables::InstFlags::FLAGS_XMM_FLAGS) != 0 &&
        !HAS_XMM_SUBFLAG(Inst.TableInfo->Flags, X86Tables::InstFlags::FLAGS_SF_DST_GPR) &&
        (InTable(Inst.TableInfo, X86Tables::SecondBaseOps) || InTable(Inst.TableInfo, X86Tables::OpSizeModOps) ||
         InTable(Inst.TableInfo, X86Tables::RepModOps) || InTable(Inst.TableInfo, X86Tables::RepNEModOps))) {
      switch (Inst.OPRaw) {
      case 0x10:
      case 0x11:
      case 0x28:
      case 0x29:
      case 0x54 ... 0x57:
      case 0x6E:
      case 0x6F:
      case 0x7E:
      case 0x7F:
      case 0xEF: return false;
      default: break;
      }
    }
    // MOV / LEA / MOVSXD / MOVZX / MOVSX / CMOVcc / SETcc / MOV imm.
    if (IsNoFlagClobber(Inst)) {
      return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg;
    }
    // Group 2 shifts (0xC0/0xC1/0xD0..0xD3).
    if ((Inst.OPRaw == 0xC0 || Inst.OPRaw == 0xC1 || (Inst.OPRaw >= 0xD0 && Inst.OPRaw <= 0xD3)) &&
        InTable(Inst.TableInfo, X86Tables::PrimaryInstGroupOps)) {
      return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg;
    }
    // Group 5 INC/DEC (0xFE/0xFF /0, /1).
    if ((Inst.OPRaw == 0xFE || Inst.OPRaw == 0xFF) && InTable(Inst.TableInfo, X86Tables::PrimaryInstGroupOps)) {
      X86Tables::ModRMDecoded ModRM {.Hex = Inst.ModRM};
      if (ModRM.reg == 0 || ModRM.reg == 1) {
        return Inst.Dest.IsGPR() && Inst.Dest.Data.GPR.GPR == Reg;
      }
    }
    // Conservatively treat any other instruction as potentially writing any GPR.
    return true;
  };

  auto MatchGPRMove = [&](const X86Tables::DecodedInst& Inst, uint8_t DstReg, uint8_t& OutSrcReg, bool AllowExtend) -> bool {
    if (!IsSimpleGPR(Inst.Dest) || Inst.Dest.Data.GPR.GPR != DstReg || !IsSimpleGPR(Inst.Src[0])) {
      return false;
    }
    const uint32_t DstBytes = GetDstBytes(Inst);
    if ((IsBaseOp(Inst, 0x89) || IsBaseOp(Inst, 0x8B)) && (DstBytes == PtrBytes || (AllowExtend && DstBytes == 4))) {
      OutSrcReg = Inst.Src[0].Data.GPR.GPR;
      return true;
    }
    if (AllowExtend && (IsSecondOp(Inst, 0xB6) || IsSecondOp(Inst, 0xB7) || IsMOVSXD(Inst))) {
      OutSrcReg = Inst.Src[0].Data.GPR.GPR;
      return true;
    }
    return false;
  };

  // Step 1: Identify the table load (and optional base addition) feeding JmpInst.
  size_t LoadIdx = CurCount;
  size_t AddIdx = CurCount;
  bool IsMemIndirectJmp = false;
  bool IsDirectPointer = false;
  bool IsSignedOffset = false;
  uint32_t EntrySize = 0;
  uint8_t IndexReg = FEXCore::X86State::REG_INVALID;
  uint8_t TableBaseReg = FEXCore::X86State::REG_INVALID;
  uint8_t AddBaseReg = FEXCore::X86State::REG_INVALID;
  uint8_t TargetReg = FEXCore::X86State::REG_INVALID;
  int64_t TableDisp = 0;
  int64_t AddDisp = 0;

  auto MatchTableLoadSIB = [&](const X86Tables::DecodedInst& Inst, uint32_t RequiredScale, uint8_t& OutBase, uint8_t& OutIndex,
                               int64_t& OutDisp) -> bool {
    if (Inst.Flags & (DecodeFlags::FLAG_SEGMENTS | DecodeFlags::FLAG_ADDRESS_SIZE | DecodeFlags::FLAG_LOCK)) {
      return false;
    }
    if (Inst.Src[0].IsSIB()) {
      const auto& SIB = Inst.Src[0].Data.SIB;
      if (SIB.Index == FEXCore::X86State::REG_INVALID || SIB.Index > FEXCore::X86State::REG_R15 || SIB.Scale != RequiredScale) {
        return false;
      }
      if (SIB.Base != FEXCore::X86State::REG_INVALID && SIB.Base > FEXCore::X86State::REG_R15) {
        return false;
      }
      OutBase = SIB.Base;
      OutIndex = SIB.Index;
      OutDisp = SIB.Offset;
      return true;
    }
    if (RequiredScale == 1 && Inst.Src[0].IsGPRIndirect() && !Inst.Src[0].Data.GPRIndirect.PatchableDisp &&
        !Inst.Src[0].Data.GPRIndirect.LiveSMCDispWidth && Inst.Src[0].Data.GPRIndirect.GPR <= FEXCore::X86State::REG_R15 &&
        Inst.Src[0].Data.GPRIndirect.Displacement != 0) {
      OutBase = FEXCore::X86State::REG_INVALID;
      OutIndex = Inst.Src[0].Data.GPRIndirect.GPR;
      OutDisp = static_cast<int32_t>(Inst.Src[0].Data.GPRIndirect.Displacement);
      return true;
    }
    return false;
  };

  if (JmpInst.Src[0].IsSIB()) {
    // Idiom 2a: direct memory-indirect `jmp [table + idx*PtrBytes (+ disp)]`.
    if (!MatchTableLoadSIB(JmpInst, PtrBytes, TableBaseReg, IndexReg, TableDisp)) {
      return false;
    }
    LoadIdx = CurCount - 1;
    IsMemIndirectJmp = true;
    IsDirectPointer = true;
    EntrySize = PtrBytes;
  } else if (IsSimpleGPR(JmpInst.Src[0])) {
    TargetReg = JmpInst.Src[0].Data.GPR.GPR;
    uint8_t CurReg = TargetReg;

    // Walk backward from JmpInst to find the instruction defining TargetReg.
    size_t DefIdx = CurCount;
    for (size_t i = CurCount - 1; i-- > 0;) {
      const auto& Inst = CurInsts[i];
      if (!InstMayWriteGPR(Inst, CurReg)) {
        continue;
      }
      uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
      if (MatchGPRMove(Inst, CurReg, CopySrc, /*AllowExtend=*/false)) {
        CurReg = CopySrc;
        continue;
      }
      DefIdx = i;
      break;
    }

    if (DefIdx >= CurCount) {
      return false;
    }

    const auto& DefInst = CurInsts[DefIdx];
    if (IsBaseOp(DefInst, 0x8B) && GetDstBytes(DefInst) == PtrBytes && IsSimpleGPR(DefInst.Dest) && DefInst.Dest.Data.GPR.GPR == CurReg &&
        MatchTableLoadSIB(DefInst, PtrBytes, TableBaseReg, IndexReg, TableDisp)) {
      // Idiom 2b: `mov target, [table + idx*PtrBytes (+ disp)]; jmp target`.
      LoadIdx = DefIdx;
      IsDirectPointer = true;
      EntrySize = PtrBytes;
    } else {
      // Idiom 1 / Idiom 3: `add target, base` or `lea target, [off + base (+ disp)]`.
      uint8_t OpA = FEXCore::X86State::REG_INVALID;
      uint8_t OpB = FEXCore::X86State::REG_INVALID;
      if ((IsBaseOp(DefInst, 0x01) || IsBaseOp(DefInst, 0x03)) && !(DefInst.Flags & DecodeFlags::FLAG_LOCK) &&
          GetDstBytes(DefInst) == PtrBytes && IsSimpleGPR(DefInst.Dest) && DefInst.Dest.Data.GPR.GPR == CurReg && IsSimpleGPR(DefInst.Src[0])) {
        OpA = DefInst.Dest.Data.GPR.GPR;
        OpB = DefInst.Src[0].Data.GPR.GPR;
        AddIdx = DefIdx;
      } else if (IsBaseOp(DefInst, 0x8D) && GetDstBytes(DefInst) == PtrBytes && IsSimpleGPR(DefInst.Dest) &&
                 DefInst.Dest.Data.GPR.GPR == CurReg && DefInst.Src[0].IsSIB() && !(DefInst.Flags & DecodeFlags::FLAG_ADDRESS_SIZE)) {
        const auto& SIB = DefInst.Src[0].Data.SIB;
        if (SIB.Scale == 1 && SIB.Base != FEXCore::X86State::REG_INVALID && SIB.Index != FEXCore::X86State::REG_INVALID &&
            SIB.Base <= FEXCore::X86State::REG_R15 && SIB.Index <= FEXCore::X86State::REG_R15) {
          OpA = SIB.Base;
          OpB = SIB.Index;
          AddDisp = static_cast<int32_t>(SIB.Offset);
          AddIdx = DefIdx;
        }
      }

      if (AddIdx >= CurCount || OpA == OpB) {
        return false;
      }

      // Trace backward from AddIdx to locate the 32-bit offset table load feeding OpA or OpB.
      uint8_t TrackA = OpA;
      uint8_t TrackB = OpB;
      bool AClobbered = false;
      bool BClobbered = false;
      for (size_t i = AddIdx; i-- > 0;) {
        const auto& Inst = CurInsts[i];
        const bool WritesA = !AClobbered && InstMayWriteGPR(Inst, TrackA);
        const bool WritesB = !BClobbered && InstMayWriteGPR(Inst, TrackB);
        if (!WritesA && !WritesB) {
          continue;
        }

        auto TryMatchOffsetTableLoad = [&](uint8_t ExpectedDst, uint8_t OtherReg, bool OtherClobbered) -> bool {
          if (OtherClobbered || !IsSimpleGPR(Inst.Dest) || Inst.Dest.Data.GPR.GPR != ExpectedDst) {
            return false;
          }
          const uint32_t DstBytes = GetDstBytes(Inst);
          bool Signed = false;
          uint32_t ElemSize = 0;
          if (IsMOVSXD(Inst) && DstBytes == 8) {
            Signed = true;
            ElemSize = 4;
          } else if (IsBaseOp(Inst, 0x8B) && DstBytes == 4) {
            Signed = false;
            ElemSize = 4;
          } else if (IsSecondOp(Inst, 0xBF) && DstBytes == PtrBytes) {
            // MOVSX r32/r64, m16 (signed offset must sign-extend to full pointer width)
            Signed = true;
            ElemSize = 2;
          } else if (IsSecondOp(Inst, 0xB7) && DstBytes >= 4) {
            // MOVZX r32/r64, m16
            Signed = false;
            ElemSize = 2;
          } else if (IsSecondOp(Inst, 0xBE) && DstBytes == PtrBytes) {
            // MOVSX r32/r64, m8 (signed offset must sign-extend to full pointer width)
            Signed = true;
            ElemSize = 1;
          } else if (IsSecondOp(Inst, 0xB6) && DstBytes >= 4) {
            // MOVZX r32/r64, m8
            Signed = false;
            ElemSize = 1;
          } else {
            return false;
          }
          if (!MatchTableLoadSIB(Inst, ElemSize, TableBaseReg, IndexReg, TableDisp)) {
            return false;
          }
          LoadIdx = i;
          AddBaseReg = OtherReg;
          IsSignedOffset = Signed;
          EntrySize = ElemSize;
          return true;
        };

        if (WritesA && TryMatchOffsetTableLoad(TrackA, TrackB, BClobbered)) {
          break;
        }
        if (WritesB && TryMatchOffsetTableLoad(TrackB, TrackA, AClobbered)) {
          break;
        }

        // Allow following simple register moves before marking a candidate clobbered.
        if (WritesA) {
          uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
          if (MatchGPRMove(Inst, TrackA, CopySrc, /*AllowExtend=*/false)) {
            TrackA = CopySrc;
          } else {
            AClobbered = true;
          }
        }
        if (WritesB) {
          uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
          if (MatchGPRMove(Inst, TrackB, CopySrc, /*AllowExtend=*/false)) {
            TrackB = CopySrc;
          } else {
            BClobbered = true;
          }
        }
        if (AClobbered && BClobbered) {
          break;
        }
      }
    }
  } else {
    return false;
  }

  if (LoadIdx >= CurCount || IndexReg == FEXCore::X86State::REG_INVALID) {
    return false;
  }

  // Helper to find the nearest earlier decoded predecessor of BlockEntry in BlockInfo.Blocks.
  auto FindForwardPredecessor = [&](uint64_t TargetEntry, const DecodedBlocks*& OutPred, bool& OutFallthrough) -> bool {
    OutPred = nullptr;
    OutFallthrough = false;
    // Prefer a direct fallthrough predecessor (highest entry < TargetEntry whose end == TargetEntry).
    for (auto It = BlockInfo.Blocks.rbegin(); It != BlockInfo.Blocks.rend(); ++It) {
      const auto& B = *It;
      if (B.Entry >= TargetEntry || B.NumInstructions == 0 || B.BlockStatus != DecodedBlockStatus::SUCCESS) {
        continue;
      }
      const auto& Last = B.DecodedInstructions[B.NumInstructions - 1];
      const uint64_t EndPC = B.Entry + B.Size;
      const bool IsUncondEnd = (Last.TableInfo->Flags & X86Tables::InstFlags::FLAGS_BLOCK_END) != 0;
      if (EndPC == TargetEntry && !IsUncondEnd) {
        OutPred = &B;
        OutFallthrough = true;
        return true;
      }
      if ((IsBaseOp(Last, 0xE9) || IsBaseOp(Last, 0xEB) || (Last.OP >= 0x70 && Last.OP <= 0x7F && IsBaseOp(Last, Last.OP)) ||
           (Last.OP >= 0x80 && Last.OP <= 0x8F && IsSecondOp(Last, Last.OP))) &&
          (Last.Src[0].IsLiteral() || Last.Src[0].IsLiteralPatchable())) {
        uint64_t TakenTarget = EndPC + Last.Src[0].Literal();
        if (!Is64Bit) {
          TakenTarget &= 0xFFFFFFFFULL;
        }
        if (TakenTarget == TargetEntry) {
          OutPred = &B;
          OutFallthrough = false;
          return true;
        }
      }
    }
    return false;
  };

  // Step 2: Resolve constant base register(s) (in current block or hoisted in a predecessor chain).
  auto TryResolveBaseInSlice = [&](const X86Tables::DecodedInst* Insts, size_t Count, uint8_t& Reg, uint64_t& OutVal, bool& OutIsRIPRel,
                                   uint64_t* OutDefPC = nullptr) -> int {
    // Returns: 1 = resolved, 0 = untouched through slice, -1 = clobbered by non-constant op.
    for (size_t i = Count; i-- > 0;) {
      const auto& Inst = Insts[i];
      if (!InstMayWriteGPR(Inst, Reg)) {
        continue;
      }
      if (IsBaseOp(Inst, 0x8D) && IsSimpleGPR(Inst.Dest) && Inst.Dest.Data.GPR.GPR == Reg && GetDstBytes(Inst) == PtrBytes) {
        if (Is64Bit && Inst.Src[0].IsRIPRelative()) {
          OutVal = Inst.PC + Inst.InstSize + static_cast<int32_t>(Inst.Src[0].Data.RIPLiteral.Value);
          OutIsRIPRel = true;
          if (OutDefPC) {
            *OutDefPC = Inst.PC;
          }
          return 1;
        }
        if (Is64Bit && Inst.Src[0].IsRIPRelativeRelocation()) {
          OutVal = EntryPoint + Inst.Src[0].Data.RIPLiteral.Value;
          OutIsRIPRel = true;
          if (OutDefPC) {
            *OutDefPC = Inst.PC;
          }
          return 1;
        }
        if (!Is64Bit && Inst.Src[0].IsRIPRelative()) {
          OutVal = static_cast<uint32_t>(Inst.Src[0].Data.RIPLiteral.Value);
          OutIsRIPRel = false;
          if (OutDefPC) {
            *OutDefPC = Inst.PC;
          }
          return 1;
        }
      }
      if (((Inst.OP >= 0xB8 && Inst.OP <= 0xBF && IsBaseOp(Inst, Inst.OP)) ||
           (Inst.OPRaw == 0xC7 && InTable(Inst.TableInfo, X86Tables::PrimaryInstGroupOps) && X86Tables::ModRMDecoded {.Hex = Inst.ModRM}.reg == 0)) &&
          IsSimpleGPR(Inst.Dest) && Inst.Dest.Data.GPR.GPR == Reg && GetDstBytes(Inst) >= 4 &&
          (Inst.Src[0].IsLiteral() || Inst.Src[0].IsLiteralPatchable())) {
        OutVal = Inst.Src[0].Literal();
        if (!Is64Bit || GetDstBytes(Inst) == 4) {
          OutVal &= 0xFFFFFFFFULL;
        }
        OutIsRIPRel = false;
        if (OutDefPC) {
          *OutDefPC = Inst.PC;
        }
        return 1;
      }
      // 32-bit PIC GOT calculation: `call +0; pop reg; add reg, imm32`.
      if (!Is64Bit && i >= 2) {
        const bool IsGrp1Add = IsPrimaryGroup1(Inst) && X86Tables::ModRMDecoded {.Hex = Inst.ModRM}.reg == 0 && IsSimpleGPR(Inst.Dest) &&
                               Inst.Dest.Data.GPR.GPR == Reg && GetDstBytes(Inst) == 4 &&
                               (Inst.Src[1].IsLiteral() || Inst.Src[1].IsLiteralPatchable());
        const bool IsEaxAdd = IsBaseOp(Inst, 0x05) && Reg == FEXCore::X86State::REG_RAX && GetDstBytes(Inst) == 4 &&
                              (Inst.Src[0].IsLiteral() || Inst.Src[0].IsLiteralPatchable());
        if (IsGrp1Add || IsEaxAdd) {
          const auto& PopInst = Insts[i - 1];
          const auto& CallInst = Insts[i - 2];
          if (PopInst.OP >= 0x58 && PopInst.OP <= 0x5F && IsBaseOp(PopInst, PopInst.OP) && IsSimpleGPR(PopInst.Dest) &&
              PopInst.Dest.Data.GPR.GPR == Reg && IsBaseOp(CallInst, 0xE8) &&
              (CallInst.Src[0].IsLiteral() || CallInst.Src[0].IsLiteralPatchable()) && CallInst.Src[0].Literal() == 0) {
            const uint64_t AddImm = IsGrp1Add ? Inst.Src[1].Literal() : Inst.Src[0].Literal();
            OutVal = (PopInst.PC + static_cast<int32_t>(AddImm)) & 0xFFFFFFFFULL;
            OutIsRIPRel = true;
            if (OutDefPC) {
              *OutDefPC = CallInst.PC;
            }
            return 1;
          }
        }
      }
      uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
      if (MatchGPRMove(Inst, Reg, CopySrc, /*AllowExtend=*/false)) {
        Reg = CopySrc;
        continue;
      }
      return -1;
    }
    return 0;
  };

  auto ResolveConstantBase = [&](uint8_t BaseReg, size_t BeforeIdx, uint64_t& OutVal, bool& OutDefinedInBlock, bool& OutIsRIPRel,
                                 uint64_t& OutDefPC) -> bool {
    uint8_t TrackReg = BaseReg;
    OutDefPC = 0;
    const int LocalRes = TryResolveBaseInSlice(CurInsts, BeforeIdx, TrackReg, OutVal, OutIsRIPRel, &OutDefPC);
    if (LocalRes == 1) {
      OutDefinedInBlock = true;
      return true;
    }
    if (LocalRes < 0) {
      return false;
    }

    // Not defined in current block; walk up to 4 forward predecessors for a hoisted base load.
    uint64_t WalkEntry = SwitchBlockEntry;
    for (int Hop = 0; Hop < 4; ++Hop) {
      const DecodedBlocks* Pred = nullptr;
      bool Fallthrough = false;
      if (!FindForwardPredecessor(WalkEntry, Pred, Fallthrough)) {
        return false;
      }
      const int PredRes = TryResolveBaseInSlice(Pred->DecodedInstructions, Pred->NumInstructions, TrackReg, OutVal, OutIsRIPRel);
      if (PredRes == 1) {
        OutDefinedInBlock = false;
        OutDefPC = 0;
        return true;
      }
      if (PredRes < 0) {
        return false;
      }
      WalkEntry = Pred->Entry;
    }
    return false;
  };

  uint64_t TableBaseVal = 0;
  uint64_t TableBaseDefPC = 0;
  bool TableBaseDefinedInBlock = true;
  bool TableBaseIsRIPRel = false;
  if (TableBaseReg != FEXCore::X86State::REG_INVALID) {
    if (!ResolveConstantBase(TableBaseReg, LoadIdx, TableBaseVal, TableBaseDefinedInBlock, TableBaseIsRIPRel, TableBaseDefPC)) {
      if (EntrySize == 1 && IndexReg != FEXCore::X86State::REG_INVALID &&
          ResolveConstantBase(IndexReg, LoadIdx, TableBaseVal, TableBaseDefinedInBlock, TableBaseIsRIPRel, TableBaseDefPC)) {
        // Scale-1 `[idx + base]` SIB has symmetric Base and Index; swap when Index holds the constant base.
        std::swap(TableBaseReg, IndexReg);
      } else {
        return false;
      }
    }
  }

  uint64_t AddBaseVal = 0;
  uint64_t AddBaseDefPC = 0;
  bool AddBaseDefinedInBlock = true;
  bool AddBaseIsRIPRel = false;
  if (AddBaseReg != FEXCore::X86State::REG_INVALID) {
    if (AddBaseReg == TableBaseReg) {
      AddBaseVal = TableBaseVal;
      AddBaseDefPC = TableBaseDefPC;
      AddBaseDefinedInBlock = TableBaseDefinedInBlock;
      AddBaseIsRIPRel = TableBaseIsRIPRel;
    } else if (!ResolveConstantBase(AddBaseReg, AddIdx, AddBaseVal, AddBaseDefinedInBlock, AddBaseIsRIPRel, AddBaseDefPC)) {
      return false;
    }
  }

  // At most one hoisted base register may require a runtime guard.
  uint8_t GuardBaseReg = FEXCore::X86State::REG_INVALID;
  uint64_t ExpectedBase = 0;
  bool BaseIsRIPRelative = false;
  if (TableBaseReg != FEXCore::X86State::REG_INVALID && !TableBaseDefinedInBlock) {
    if (AddBaseReg != FEXCore::X86State::REG_INVALID && AddBaseReg != TableBaseReg && !AddBaseDefinedInBlock) {
      return false;
    }
    GuardBaseReg = TableBaseReg;
    ExpectedBase = TableBaseVal;
    BaseIsRIPRelative = TableBaseIsRIPRel;
  } else if (AddBaseReg != FEXCore::X86State::REG_INVALID && !AddBaseDefinedInBlock) {
    // Ensure AddBaseReg is not overwritten between LoadIdx and AddIdx so capturing at LoadIdx is exact.
    for (size_t k = LoadIdx; k < AddIdx; ++k) {
      if (InstMayWriteGPR(CurInsts[k], AddBaseReg)) {
        return false;
      }
    }
    GuardBaseReg = AddBaseReg;
    ExpectedBase = AddBaseVal;
    BaseIsRIPRelative = AddBaseIsRIPRel;
  }

  uint64_t TableAddr = 0;
  if (TableBaseReg != FEXCore::X86State::REG_INVALID) {
    TableAddr = TableBaseVal + static_cast<int64_t>(static_cast<int32_t>(TableDisp));
  } else {
    TableAddr = Is64Bit ? static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(TableDisp))) :
                          static_cast<uint64_t>(static_cast<uint32_t>(TableDisp));
  }
  if (!Is64Bit) {
    TableAddr &= 0xFFFFFFFFULL;
  }

  // Step 3: Discover the switch case count [MIN_SWITCH_JUMP_TABLE_CASES..MAX_SWITCH_JUMP_TABLE_CASES]
  // from a dominating `and idx, (Pow2-1)` or `cmp idx, N; ja/jae/jbe/jb`.
  uint16_t Count = 0;
  uint8_t TrackedIdx = IndexReg;

  auto TryMatchAndMask = [&](const X86Tables::DecodedInst& Inst, uint8_t Reg) -> uint16_t {
    uint64_t Mask = 0;
    if (IsPrimaryGroup1(Inst) && X86Tables::ModRMDecoded {.Hex = Inst.ModRM}.reg == 4 && IsSimpleGPR(Inst.Dest) &&
        Inst.Dest.Data.GPR.GPR == Reg && GetDstBytes(Inst) >= 4 && (Inst.Src[1].IsLiteral() || Inst.Src[1].IsLiteralPatchable())) {
      Mask = Inst.Src[1].Literal();
    } else if (IsBaseOp(Inst, 0x25) && Reg == FEXCore::X86State::REG_RAX && GetDstBytes(Inst) >= 4 &&
               (Inst.Src[0].IsLiteral() || Inst.Src[0].IsLiteralPatchable())) {
      Mask = Inst.Src[0].Literal();
    } else {
      return 0;
    }
    if (Mask >= MIN_SWITCH_JUMP_TABLE_CASES - 1 && Mask <= MAX_SWITCH_JUMP_TABLE_CASES - 1 && (((Mask + 1) & Mask) == 0)) {
      return static_cast<uint16_t>(Mask + 1);
    }
    return 0;
  };

  auto TryMatchCmpImm = [&](const X86Tables::DecodedInst& Inst, uint8_t Reg, uint64_t& OutImm) -> bool {
    if (IsPrimaryGroup1(Inst) && X86Tables::ModRMDecoded {.Hex = Inst.ModRM}.reg == 7 && IsSimpleGPR(Inst.Dest) &&
        Inst.Dest.Data.GPR.GPR == Reg && (Inst.Src[1].IsLiteral() || Inst.Src[1].IsLiteralPatchable())) {
      OutImm = Inst.Src[1].Literal();
      return true;
    }
    if ((IsBaseOp(Inst, 0x3C) || IsBaseOp(Inst, 0x3D)) && Reg == FEXCore::X86State::REG_RAX &&
        (Inst.Src[0].IsLiteral() || Inst.Src[0].IsLiteralPatchable())) {
      OutImm = Inst.Src[0].Literal();
      return true;
    }
    return false;
  };

  auto TryMatchTestPowerOf2Bound = [&](const X86Tables::DecodedInst& Inst, uint8_t Reg) -> uint16_t {
    uint64_t TestImm = 0;
    uint32_t DstBytes = 0;
    if ((Inst.OPRaw == 0xF6 || Inst.OPRaw == 0xF7) && InTable(Inst.TableInfo, X86Tables::PrimaryInstGroupOps) &&
        X86Tables::ModRMDecoded {.Hex = Inst.ModRM}.reg <= 1 && IsSimpleGPR(Inst.Dest) && Inst.Dest.Data.GPR.GPR == Reg &&
        (Inst.Src[1].IsLiteral() || Inst.Src[1].IsLiteralPatchable())) {
      TestImm = Inst.Src[1].Literal();
      DstBytes = GetDstBytes(Inst);
    } else if ((IsBaseOp(Inst, 0xA8) || IsBaseOp(Inst, 0xA9)) && Reg == FEXCore::X86State::REG_RAX &&
               (Inst.Src[0].IsLiteral() || Inst.Src[0].IsLiteralPatchable())) {
      TestImm = Inst.Src[0].Literal();
      DstBytes = GetDstBytes(Inst);
    } else {
      return 0;
    }
    if (DstBytes == 0) {
      return 0;
    }
    const uint64_t WidthMask = DstBytes == 8 ? ~0ULL : ((1ULL << (DstBytes * 8U)) - 1ULL);
    const uint64_t LowMask = (~TestImm) & WidthMask;
    if (LowMask >= MIN_SWITCH_JUMP_TABLE_CASES - 1 && LowMask <= MAX_SWITCH_JUMP_TABLE_CASES - 1 && (((LowMask + 1) & LowMask) == 0)) {
      return static_cast<uint16_t>(LowMask + 1);
    }
    return 0;
  };

  // Scan current block backward from LoadIdx for `and` mask or index register aliases.
  bool IdxClobbered = false;
  for (size_t i = LoadIdx; i-- > 0;) {
    const auto& Inst = CurInsts[i];
    if (!InstMayWriteGPR(Inst, TrackedIdx)) {
      continue;
    }
    if (const uint16_t MaskCount = TryMatchAndMask(Inst, TrackedIdx)) {
      Count = MaskCount;
      break;
    }
    uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
    if (MatchGPRMove(Inst, TrackedIdx, CopySrc, /*AllowExtend=*/true)) {
      TrackedIdx = CopySrc;
      continue;
    }
    IdxClobbered = true;
    break;
  }

  if (Count == 0 && !IdxClobbered) {
    uint64_t WalkEntry = SwitchBlockEntry;
    for (int Hop = 0; Hop < 2 && Count == 0; ++Hop) {
      const DecodedBlocks* Pred = nullptr;
      bool Fallthrough = false;
      if (!FindForwardPredecessor(WalkEntry, Pred, Fallthrough)) {
        break;
      }

      const auto& BranchInst = Pred->DecodedInstructions[Pred->NumInstructions - 1];
      bool HasUnsignedBoundsBranch = false;
      bool IsInclusive = false;
      bool HasTestZeroBoundsBranch = false;
      if (Fallthrough) {
        if (IsBaseOp(BranchInst, 0x77) || IsSecondOp(BranchInst, 0x87)) {
          // JA / JNBE default -> in-range is idx <= N (Count = N + 1).
          HasUnsignedBoundsBranch = true;
          IsInclusive = true;
        } else if (IsBaseOp(BranchInst, 0x73) || IsSecondOp(BranchInst, 0x83)) {
          // JAE / JNB default -> in-range is idx < N (Count = N).
          HasUnsignedBoundsBranch = true;
          IsInclusive = false;
        } else if (IsBaseOp(BranchInst, 0x75) || IsSecondOp(BranchInst, 0x85)) {
          // JNZ default after `test idx, ~(Pow2 - 1)` -> in-range is idx < Pow2.
          HasTestZeroBoundsBranch = true;
        }
      } else {
        if (IsBaseOp(BranchInst, 0x76) || IsSecondOp(BranchInst, 0x86)) {
          // JBE switch_block -> in-range is idx <= N (Count = N + 1).
          HasUnsignedBoundsBranch = true;
          IsInclusive = true;
        } else if (IsBaseOp(BranchInst, 0x72) || IsSecondOp(BranchInst, 0x82)) {
          // JB switch_block -> in-range is idx < N (Count = N).
          HasUnsignedBoundsBranch = true;
          IsInclusive = false;
        } else if (IsBaseOp(BranchInst, 0x74) || IsSecondOp(BranchInst, 0x84)) {
          // JZ switch_block after `test idx, ~(Pow2 - 1)` -> in-range is idx < Pow2.
          HasTestZeroBoundsBranch = true;
        }
      }

      if (HasUnsignedBoundsBranch || HasTestZeroBoundsBranch) {
        uint8_t PredIdx = TrackedIdx;
        for (size_t i = Pred->NumInstructions - 1; i-- > 0;) {
          const auto& Inst = Pred->DecodedInstructions[i];
          if (HasUnsignedBoundsBranch) {
            uint64_t CmpImm = 0;
            if (TryMatchCmpImm(Inst, PredIdx, CmpImm)) {
              if (CmpImm <= MAX_SWITCH_JUMP_TABLE_CASES) {
                const uint64_t Candidate = IsInclusive ? (CmpImm + 1) : CmpImm;
                if (Candidate >= MIN_SWITCH_JUMP_TABLE_CASES && Candidate <= MAX_SWITCH_JUMP_TABLE_CASES) {
                  Count = static_cast<uint16_t>(Candidate);
                }
              }
              break;
            }
          } else {
            if (const uint16_t TestCount = TryMatchTestPowerOf2Bound(Inst, PredIdx)) {
              Count = TestCount;
              break;
            }
          }
          if (!IsNoFlagClobber(Inst)) {
            break;
          }
          if (InstMayWriteGPR(Inst, PredIdx)) {
            uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
            if (MatchGPRMove(Inst, PredIdx, CopySrc, /*AllowExtend=*/true)) {
              PredIdx = CopySrc;
            } else {
              break;
            }
          }
        }
      }

      if (Count != 0) {
        break;
      }

      // Check for an `and` mask or pass through an unmodifying intermediate block.
      bool PredClobbered = false;
      for (size_t i = Pred->NumInstructions; i-- > 0;) {
        const auto& Inst = Pred->DecodedInstructions[i];
        if (!InstMayWriteGPR(Inst, TrackedIdx)) {
          continue;
        }
        if (const uint16_t MaskCount = TryMatchAndMask(Inst, TrackedIdx)) {
          Count = MaskCount;
          break;
        }
        uint8_t CopySrc = FEXCore::X86State::REG_INVALID;
        if (MatchGPRMove(Inst, TrackedIdx, CopySrc, /*AllowExtend=*/true)) {
          TrackedIdx = CopySrc;
          continue;
        }
        PredClobbered = true;
        break;
      }
      if (PredClobbered) {
        break;
      }
      WalkEntry = Pred->Entry;
    }
  }

  if (Count < MIN_SWITCH_JUMP_TABLE_CASES || Count > MAX_SWITCH_JUMP_TABLE_CASES) {
    return false;
  }

  // Step 4: Verify the entire jump table lies in immutable read-only memory.
  const uint64_t TableBytes = static_cast<uint64_t>(Count) * EntrySize;
  if (TableBytes == 0 || TableAddr + TableBytes < TableAddr) {
    return false;
  }

  bool SameImageSection = false;
  bool TableReadOnly = CTX->SyscallHandler->IsGuestRangeReadOnly(Thread, TableAddr, TableBytes, JmpInst.PC, &SameImageSection);
  if (!TableReadOnly) {
    // Also permit tables embedded inside a verified non-writable, non-inline-SMC executable range
    // (e.g., .text constant pools, ARM64EC, or test harnesses implementing QueryGuestExecutableRange).
    bool AllInROExec = true;
    uint64_t Cur = TableAddr;
    const uint64_t End = TableAddr + TableBytes;
    while (Cur < End) {
      const auto Info = CTX->SyscallHandler->QueryGuestExecutableRange(Thread, Cur);
      if (Info.Size == 0 || Info.Writable || Info.NeedsInlineSMCChecks) {
        AllInROExec = false;
        break;
      }
      const uint64_t RangeEnd = Info.Base + Info.Size;
      if (RangeEnd <= Cur) {
        AllInROExec = false;
        break;
      }
      Cur = std::min(RangeEnd, End);
    }
    if (AllInROExec) {
      TableReadOnly = true;
      if (auto CodeSec = CTX->SyscallHandler->LookupExecutableFileSection(Thread, JmpInst.PC)) {
        if (TableAddr >= CodeSec->FileStartVA && End <= CodeSec->EndVA) {
          SameImageSection = true;
        }
      }
    }
  }
  if (!TableReadOnly) {
    return false;
  }

  // Step 5: Fault-safely read all Count table entries and validate every case target.
  std::array<uint8_t, MAX_SWITCH_JUMP_TABLE_CASES * 8> RawTable {};
  const size_t Copied = FEXCore::FaultSafeGuestRead::CopyGuestBytes(RawTable.data(), reinterpret_cast<const void*>(TableAddr), TableBytes);
  if (Copied != TableBytes) {
    return false;
  }

  SwitchJumpTable Table {};
  Table.JmpPC = JmpInst.PC;
  Table.LoadPC = CurInsts[LoadIdx].PC;
  Table.TableAddr = TableAddr;
  Table.ExpectedBase = ExpectedBase;
  Table.IndexSize = AddrSize;
  Table.IndexReg = IndexReg;
  Table.TargetReg = TargetReg;
  Table.GuardBaseReg = GuardBaseReg;
  Table.Count = Count;
  Table.IsMemIndirectJmp = IsMemIndirectJmp;
  Table.BaseIsRIPRelative = BaseIsRIPRelative;

  // Check if IndexReg or GuardBaseReg is overwritten between LoadIdx (inclusive) and JmpInst (exclusive).
  if (!IsMemIndirectJmp) {
    for (size_t k = LoadIdx; k + 1 < CurCount; ++k) {
      if (InstMayWriteGPR(CurInsts[k], IndexReg)) {
        Table.IndexOverwrittenBeforeJmp = true;
      }
      if (GuardBaseReg != FEXCore::X86State::REG_INVALID && InstMayWriteGPR(CurInsts[k], GuardBaseReg)) {
        Table.BaseOverwrittenBeforeJmp = true;
      }
    }
  }

  // Save/restore executable range cache & hit flags around checking case target executability.
  const uint64_t SavedExecBase = ExecutableRangeBase;
  const uint64_t SavedExecEnd = ExecutableRangeEnd;
  const bool SavedExecWritable = ExecutableRangeWritable;
  const bool SavedExecInlineSMC = ExecutableRangeNeedsInlineSMCChecks;
  const bool SavedHitInlineSMC = HitInlineSMCCheckRange;
  const bool SavedHitNonExec = HitNonExecutableRange;
  const uint32_t SavedHitBreakpoint = HitBreakpoint;

  HitNonExecutableRange = false;
  HitBreakpoint = ~0U;

  bool AllTargetsValid = true;
  std::array<uint64_t, MAX_SWITCH_JUMP_TABLE_CASES> UniqueTargets {};
  size_t UniqueTargetCount = 0;

  const uint64_t MaxTargetAddr = std::min(JmpEnd + MAX_FORWARD_BRANCH_DIST, SectionMaxAddress);
  for (uint16_t i = 0; i < Count; ++i) {
    uint64_t TargetRIP = 0;
    if (IsDirectPointer) {
      if (Is64Bit) {
        std::memcpy(&TargetRIP, &RawTable[i * 8], 8);
      } else {
        uint32_t Addr32 = 0;
        std::memcpy(&Addr32, &RawTable[i * 4], 4);
        TargetRIP = Addr32;
      }
    } else {
      int64_t Delta = 0;
      if (EntrySize == 4) {
        uint32_t RawOff = 0;
        std::memcpy(&RawOff, &RawTable[i * 4], 4);
        Delta = IsSignedOffset ? static_cast<int64_t>(static_cast<int32_t>(RawOff)) : static_cast<int64_t>(RawOff);
      } else if (EntrySize == 2) {
        uint16_t RawOff = 0;
        std::memcpy(&RawOff, &RawTable[i * 2], 2);
        Delta = IsSignedOffset ? static_cast<int64_t>(static_cast<int16_t>(RawOff)) : static_cast<int64_t>(RawOff);
      } else {
        const uint8_t RawOff = RawTable[i];
        Delta = IsSignedOffset ? static_cast<int64_t>(static_cast<int8_t>(RawOff)) : static_cast<int64_t>(RawOff);
      }
      TargetRIP = AddBaseVal + AddDisp + Delta;
      if (!Is64Bit) {
        TargetRIP &= 0xFFFFFFFFULL;
      }
    }

    bool Valid = TargetRIP >= EntryPoint && TargetRIP < MaxTargetAddr;
#ifdef ARCHITECTURE_arm64ec
    Valid = Valid && !RtlIsEcCode(TargetRIP);
#endif
    if (!Valid || CheckRangeExecutable(TargetRIP, 1) != 1 || HitBreakpoint != ~0U) {
      AllTargetsValid = false;
      break;
    }

    Table.CaseTargets[i] = TargetRIP;

    bool Seen = false;
    for (size_t u = 0; u < UniqueTargetCount; ++u) {
      if (UniqueTargets[u] == TargetRIP) {
        Seen = true;
        break;
      }
    }
    if (!Seen) {
      UniqueTargets[UniqueTargetCount++] = TargetRIP;
    }
  }

  ExecutableRangeBase = SavedExecBase;
  ExecutableRangeEnd = SavedExecEnd;
  ExecutableRangeWritable = SavedExecWritable;
  ExecutableRangeNeedsInlineSMCChecks = SavedExecInlineSMC;
  HitInlineSMCCheckRange = SavedHitInlineSMC;
  HitNonExecutableRange = SavedHitNonExec;
  HitBreakpoint = SavedHitBreakpoint;

  if (!AllTargetsValid || DecodedSize + UniqueTargetCount >= MaxInst) {
    return false;
  }

  // Step 6: Commit table pages to BlockInfo.CodePages (without write-protecting non-exec .rodata)
  // and enqueue all unique case targets into the current multiblock.
  const uint64_t FirstTablePage = TableAddr & FEXCore::Utils::FEX_PAGE_MASK;
  const uint64_t LastTablePage = (TableAddr + TableBytes - 1) & FEXCore::Utils::FEX_PAGE_MASK;
  for (uint64_t Page = FirstTablePage;; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
    RecordCodePage(Page);
    if (Page == LastTablePage) {
      break;
    }
  }

  const bool IsTableDiskCacheWindowed = SameImageSection && IsFileBacked && !IsDirectPointer &&
                                        (GuardBaseReg == FEXCore::X86State::REG_INVALID || BaseIsRIPRelative) && TableAddr >= EntryPoint &&
                                        TableAddr + TableBytes <= EntryPoint + MAX_FORWARD_BRANCH_DIST;
  if (IsTableDiskCacheWindowed) {
    DecodedMaxAddress = std::max(DecodedMaxAddress, TableAddr + TableBytes);
  } else {
    BlockInfo.HasNonDiskCacheableInline = true;
  }
  if (TableAddr < JmpInst.PC || !IsTableDiskCacheWindowed) {
    BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, JmpInst.PC);
  }

  for (size_t u = 0; u < UniqueTargetCount; ++u) {
    const uint64_t TargetRIP = UniqueTargets[u];
    SwitchCaseTargets.insert(TargetRIP);
    AddBranchTarget(TargetRIP);
    if (TargetRIP < JmpInst.PC) {
      BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, JmpInst.PC);
    }
  }

  // Record any locally-defined constant base registers so a later backedge splitting this block
  // between the base load and LoadPC can promote them to a runtime GuardBaseReg check.
  SwitchLocalBase LocalBase {};
  if (TableBaseReg != FEXCore::X86State::REG_INVALID && TableBaseDefinedInBlock) {
    LocalBase.TableBaseReg = TableBaseReg;
    LocalBase.TableBaseDefPC = TableBaseDefPC;
    LocalBase.TableBaseVal = TableBaseVal;
    LocalBase.TableBaseIsRIPRel = TableBaseIsRIPRel;
    if (!IsMemIndirectJmp) {
      for (size_t k = LoadIdx; k + 1 < CurCount; ++k) {
        if (InstMayWriteGPR(CurInsts[k], TableBaseReg)) {
          LocalBase.TableBaseOverwrittenBeforeJmp = true;
          break;
        }
      }
    }
  }
  if (AddBaseReg != FEXCore::X86State::REG_INVALID && AddBaseReg != TableBaseReg && AddBaseDefinedInBlock) {
    LocalBase.AddBaseReg = AddBaseReg;
    LocalBase.AddBaseDefPC = AddBaseDefPC;
    LocalBase.AddBaseVal = AddBaseVal;
    LocalBase.AddBaseIsRIPRel = AddBaseIsRIPRel;
    for (size_t k = LoadIdx; k < AddIdx; ++k) {
      if (InstMayWriteGPR(CurInsts[k], AddBaseReg)) {
        LocalBase.AddBaseOverwrittenBeforeAdd = true;
        break;
      }
    }
    if (!IsMemIndirectJmp) {
      for (size_t k = LoadIdx; k + 1 < CurCount; ++k) {
        if (InstMayWriteGPR(CurInsts[k], AddBaseReg)) {
          LocalBase.AddBaseOverwrittenBeforeJmp = true;
          break;
        }
      }
    }
  }

  BlockInfo.SwitchTables.emplace(JmpInst.PC, Table);
  if (LocalBase.TableBaseReg != FEXCore::X86State::REG_INVALID || LocalBase.AddBaseReg != FEXCore::X86State::REG_INVALID) {
    SwitchLocalBases.emplace(JmpInst.PC, LocalBase);
  }
  return true;
}

bool Decoder::TryDevirtualizeIndirectBranch(const uint8_t* BaseInstStream) {
  if (!CTX->SyscallHandler || CTX->Config.SingleStepConfig || MaxInst == 1 || Thread->CurrentFrame->State.Dr7 ||
      CTX->GetCodeCache().IsGeneratingCache || Relocations || HitBadRelocation || CTX->Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL) {
    return false;
  }

  // Only handle identity-mapped guest streams (matches TryDiscoverSwitchJumpTable).
  if (reinterpret_cast<uintptr_t>(BaseInstStream) != EntryPoint) {
    return false;
  }

  const auto* TableInfo = DecodeInst->TableInfo;
  if (!TableInfo) {
    return false;
  }
  const auto OpDisp = TableInfo->OpcodeDispatcher.OpDispatch;
  if (OpDisp != &IR::OpDispatchBuilder::CALLAbsoluteOp && OpDisp != &IR::OpDispatchBuilder::JUMPAbsoluteOp) {
    return false;
  }

  // Reject segment overrides, operand-size overrides (16-bit), address-size overrides, and LOCK.
  if ((DecodeInst->Flags &
       (DecodeFlags::FLAG_SEGMENTS | DecodeFlags::FLAG_OPERAND_SIZE | DecodeFlags::FLAG_ADDRESS_SIZE | DecodeFlags::FLAG_LOCK)) != 0) {
    return false;
  }

  const bool Is64Bit = BlockInfo.Is64BitMode;
  const uint8_t ExpectedSize = Is64Bit ? DecodeFlags::SIZE_64BIT : DecodeFlags::SIZE_32BIT;
  if (DecodeFlags::GetSizeSrcFlags(DecodeInst->Flags) != ExpectedSize) {
    return false;
  }

  if (HotMutatedSMCRIP) {
    return false;
  }
  const auto& Src = DecodeInst->Src[0];
  uint64_t SlotAddr = 0;
  if (Src.IsRIPRelative()) {
    if (Src.IsRIPRelativeRelocation() || Src.Data.RIPLiteral.PatchableDisp || Src.Data.RIPLiteral.LiveSMCDispWidth) {
      return false;
    }
    if (Is64Bit) {
      SlotAddr = DecodeInst->PC + DecodeInst->InstSize + static_cast<int64_t>(static_cast<int32_t>(Src.Data.RIPLiteral.Value));
    } else {
      SlotAddr = static_cast<uint32_t>(Src.Data.RIPLiteral.Value);
    }
  } else if (Src.IsSIB()) {
    if (Src.Data.SIB.PatchableDisp || Src.Data.SIB.LiveSMCDispWidth || Src.Data.SIB.Base != X86State::REG_INVALID ||
        Src.Data.SIB.Index != X86State::REG_INVALID) {
      return false;
    }
    if (Is64Bit) {
      SlotAddr = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(Src.Data.SIB.Offset)));
    } else {
      SlotAddr = static_cast<uint32_t>(Src.Data.SIB.Offset);
    }
  } else {
    return false;
  }

  const size_t PtrSize = Is64Bit ? sizeof(uint64_t) : sizeof(uint32_t);
  if (SlotAddr == 0 || SlotAddr + PtrSize < SlotAddr) {
    return false;
  }
  if (Is64Bit) {
    constexpr uint64_t MaxUserAddr = 1ULL << 47;
    if (SlotAddr >= MaxUserAddr || (MaxUserAddr - SlotAddr) < PtrSize) {
      return false;
    }
  } else if (SlotAddr > 0xFFFF'FFFFULL - PtrSize + 1ULL) {
    return false;
  }

  // Prove the IAT/GOT slot is read-only and tracked for invalidation on protection/unmap changes.
  if (!CTX->SyscallHandler->IsGuestRangeReadOnly(Thread, SlotAddr, PtrSize, DecodeInst->PC)) {
    return false;
  }

  uint64_t TargetRIP = 0;
  if (Is64Bit) {
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&TargetRIP, reinterpret_cast<const void*>(SlotAddr), sizeof(uint64_t)) != sizeof(uint64_t)) {
      return false;
    }
    if (TargetRIP == 0 || TargetRIP >= (1ULL << 47)) {
      return false;
    }
  } else {
    uint32_t Target32 = 0;
    if (FEXCore::FaultSafeGuestRead::CopyGuestBytes(&Target32, reinterpret_cast<const void*>(SlotAddr), sizeof(uint32_t)) != sizeof(uint32_t)) {
      return false;
    }
    if (Target32 == 0) {
      return false;
    }
    TargetRIP = Target32;
  }

  const auto RecordRangePages = [this](uint64_t Addr, size_t Size) {
    const uint64_t StartPage = Addr & FEXCore::Utils::FEX_PAGE_MASK;
    const uint64_t EndPage = (Addr + Size - 1ULL) & FEXCore::Utils::FEX_PAGE_MASK;
    for (uint64_t Page = StartPage;; Page += FEXCore::Utils::FEX_PAGE_SIZE) {
      RecordCodePage(Page);
      if (Page == EndPage) {
        break;
      }
    }
  };
  RecordRangePages(SlotAddr, PtrSize);

#ifdef ARCHITECTURE_arm64ec
  // 1-hop ARM64EC `.hexpthk` FFS collapse (or 2-hop x64 `ff 25 <rel32>` -> RO IAT -> `.hexpthk` FFS):
  // if the read-only IAT slot targets an unmodified 16B-aligned 14-byte `.hexpthk` fast-forward
  // sequence (directly or via a 6-byte x64 import thunk on a read-only executable page), collapse
  // directly to NativeEC so the callsite becomes a direct-CALL exit (`PushCallRet == true`).
  if (Is64Bit) {
    FEXCore::Arm64ECFfsCollapseResult Collapse {};
    const auto IsEcCode = [](uint64_t Addr) -> bool {
      return Addr < (1ULL << 47) && RtlIsEcCode(Addr);
    };
    const auto IsReadOnlyData = [this](uint64_t Addr, size_t Len) -> bool {
      return CTX->SyscallHandler->IsGuestRangeReadOnly(Thread, Addr, Len, DecodeInst->PC);
    };
    const auto IsReadOnlyExec = [this](uint64_t Addr, size_t Len) -> bool {
      if (!CTX->SyscallHandler->IsGuestRangeReadOnly(Thread, Addr, Len, DecodeInst->PC)) {
        return false;
      }
      const auto ExecRange = CTX->SyscallHandler->QueryGuestExecutableRange(Thread, Addr);
      if (ExecRange.Size == 0 || ExecRange.Writable || ExecRange.NeedsInlineSMCChecks) {
        return false;
      }
      const uint64_t ExecEnd = ExecRange.Base + ExecRange.Size;
      return Addr >= ExecRange.Base && ExecEnd > Addr && (ExecEnd - Addr) >= Len;
    };
    const auto ReadBytes = [](uint64_t Addr, uint8_t* Dst, size_t Len) -> bool {
      return FEXCore::FaultSafeGuestRead::CopyGuestBytes(Dst, reinterpret_cast<const void*>(Addr), Len) == Len;
    };
    if (FEXCore::TryCollapseArm64ECFfsOrImportThunkHop(TargetRIP, IsEcCode, IsReadOnlyExec, IsReadOnlyData, ReadBytes, Collapse)) {
      if (Collapse.IatThunkAddr != 0) {
        RecordRangePages(Collapse.IatThunkAddr, 6);
        RecordRangePages(Collapse.IatSlotAddr, sizeof(uint64_t));
      }
      RecordRangePages(Collapse.FfsAddr, 14);
      TargetRIP = Collapse.NativeEC;
    }
  }
#endif

  // Always disable DiskCache: IAT/GOT slots contain ASLR-dependent runtime target addresses.
  BlockInfo.HasNonDiskCacheableInline = true;
  BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, DecodeInst->PC);
  BlockInfo.DevirtualizedBranches.emplace(DecodeInst->PC, TargetRIP);
  return true;
}

void Decoder::BranchTargetInMultiblockRange(const uint8_t* BaseInstStream) {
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
    if (DecodeInst->Src[0].IsLiteralLiveSMC()) {
      return;
    }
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
    if (DecodeInst->Src[0].IsLiteralLiveSMC()) {
      return;
    }
    TargetRIP = InstEnd + DecodeInst->Src[0].Literal();
    Conditional = false;
    break;
  case 0xC2: // RET imm
  case 0xC3: // RET
  default:
    if (DecodeInst->TableInfo && DecodeInst->TableInfo->OpcodeDispatcher.OpDispatch == &IR::OpDispatchBuilder::JUMPAbsoluteOp) {
      TryDiscoverSwitchJumpTable(BaseInstStream);
    }
    return;
    break;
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

  // A fixed zero displacement makes both paths fall through. Keep
  // counted-unit boundaries and never look through a live displacement.
  if (BlockInfo.Is64BitMode && Kind != UnitKind::Counted && CTX->Config.Multiblock && DecodeInst->Src[0].IsLiteral() &&
      DecodeInst->Src[0].Literal() == 0) {
    const auto Dispatch = DecodeInst->TableInfo->OpcodeDispatcher.OpDispatch;
    if (Dispatch == &IR::OpDispatchBuilder::CondJUMPOp || Dispatch == &IR::OpDispatchBuilder::JUMPOp) {
#ifdef ARCHITECTURE_arm64ec
      // A jump to the next byte can still cross from x86 to native code.
      const uint64_t NextRIP = DecodeInst->PC + DecodeInst->InstSize;
      if (NextRIP < (1ULL << 47) && RtlIsEcCode(NextRIP)) {
        return false;
      }
#endif
      return true;
    }
  }

  if (DecodeInst->OP == 0xE8) { // Call - immediate target
    if (DecodeInst->Src[0].IsLiteralLiveSMC()) {
      return false;
    }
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

// Forward targets and the next block from the ordered worklist usually follow the last
// decoded block. Back edges can still split that last block, so return its successor.
static auto FindBlockAtOrAfter(fextl::vector<Decoder::DecodedBlocks>& Blocks, uint64_t Target) {
  if (Blocks.empty() || Target > Blocks.back().Entry) {
    return Blocks.end();
  }
  return std::lower_bound(Blocks.begin(), Blocks.end(), Target, [](const auto& Block, uint64_t Address) { return Block.Entry < Address; });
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

  auto BlockSuccIt = FindBlockAtOrAfter(BlockInfo.Blocks, Target);

  LOGMAN_THROW_A_FMT(BlockSuccIt == BlockInfo.Blocks.end() || BlockSuccIt->Entry != Target, "unexpected");

  if (BlockSuccIt != BlockInfo.Blocks.begin()) {
    auto BlockIt = std::prev(BlockSuccIt);
    if (BlockIt->Entry + BlockIt->Size > Target) {
      // Binary search the sorted instruction PCs to locate the split boundary in O(log N).
      const auto* const Insts = BlockIt->DecodedInstructions;
      const auto* const InstEndPtr = Insts + BlockIt->NumInstructions;
      const auto* const SplitPtr =
        std::lower_bound(Insts, InstEndPtr, Target, [](const X86Tables::DecodedInst& Inst, uint64_t Addr) { return Inst.PC < Addr; });
      const uint64_t SplitIdx = static_cast<uint64_t>(SplitPtr - Insts);
      const uint64_t SplitAddr = (SplitPtr < InstEndPtr) ? SplitPtr->PC : (BlockIt->Entry + BlockIt->Size);
      const uint64_t SplitOffset = SplitAddr - BlockIt->Entry;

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

        if (!BlockInfo.SwitchTables.empty() && SplitBlock.NumInstructions > 0) {
          const uint64_t LastPC = SplitBlock.DecodedInstructions[SplitBlock.NumInstructions - 1].PC;
          if (auto SwitchIt = BlockInfo.SwitchTables.find(LastPC); SwitchIt != BlockInfo.SwitchTables.end()) {
            auto& Table = SwitchIt->second;
            if (SplitAddr > Table.LoadPC) {
              // A branch lands between the table load and the indirect jump; drop the switch optimization.
              BlockInfo.SwitchTables.erase(SwitchIt);
              SwitchLocalBases.erase(LastPC);
            } else if (auto LocalIt = SwitchLocalBases.find(LastPC); LocalIt != SwitchLocalBases.end()) {
              auto& Local = LocalIt->second;
              bool Invalidated = false;
              auto PromoteBase = [&](uint8_t Reg, uint64_t DefPC, uint64_t Val, bool IsRIPRel, bool OverwrittenBeforeAdd, bool OverwrittenBeforeJmp) {
                if (Reg == FEXCore::X86State::REG_INVALID || SplitAddr <= DefPC) {
                  return;
                }
                if (OverwrittenBeforeAdd || (Table.GuardBaseReg != FEXCore::X86State::REG_INVALID && Table.GuardBaseReg != Reg)) {
                  Invalidated = true;
                  return;
                }
                Table.GuardBaseReg = Reg;
                Table.ExpectedBase = Val;
                Table.BaseIsRIPRelative = IsRIPRel;
                Table.BaseOverwrittenBeforeJmp = OverwrittenBeforeJmp;
                if (!IsRIPRel) {
                  BlockInfo.HasNonDiskCacheableInline = true;
                  BlockInfo.LastFoldedBranch = std::max(BlockInfo.LastFoldedBranch, Table.JmpPC);
                }
              };
              PromoteBase(Local.TableBaseReg, Local.TableBaseDefPC, Local.TableBaseVal, Local.TableBaseIsRIPRel, false,
                          Local.TableBaseOverwrittenBeforeJmp);
              if (SplitAddr > Local.TableBaseDefPC) {
                Local.TableBaseReg = FEXCore::X86State::REG_INVALID;
              }
              PromoteBase(Local.AddBaseReg, Local.AddBaseDefPC, Local.AddBaseVal, Local.AddBaseIsRIPRel, Local.AddBaseOverwrittenBeforeAdd,
                          Local.AddBaseOverwrittenBeforeJmp);
              if (SplitAddr > Local.AddBaseDefPC) {
                Local.AddBaseReg = FEXCore::X86State::REG_INVALID;
              }
              if (Invalidated) {
                BlockInfo.SwitchTables.erase(SwitchIt);
                SwitchLocalBases.erase(LocalIt);
              } else if (Local.TableBaseReg == FEXCore::X86State::REG_INVALID && Local.AddBaseReg == FEXCore::X86State::REG_INVALID) {
                SwitchLocalBases.erase(LocalIt);
              }
            }
          }
        }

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
    bool SkipNativeECBranchMask = false;
#ifdef ARCHITECTURE_arm64ec
    // Intra-DLL relative jumps/calls to native ARM64EC targets (e.g. `.hexpthk` FFS `e9 <rel32>`)
    // are ASLR-invariant within the PE image. Leaving them unmasked keeps DiskCache lookups valid
    // on hotpatches while unlocking InlineQPC, ExitFunctionECFused_*, and ExitFunctionECDirect
    // (which require !Op->PatchSiteAddress) even when DiskCache is active.
    const uint64_t TargetRIP = OpAddress + DecodeInst->InstSize + DecodeInst->Src[0].Literal();
    if (TargetRIP < (1ULL << 47) && RtlIsEcCode(TargetRIP)) {
      SkipNativeECBranchMask = true;
    }
#endif
    if (!SkipNativeECBranchMask) {
      LiteralToPatch = &DecodeInst->Src[0];
      Type = DataMaskType::BRANCH;
    }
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
  const bool CanDedupInlineSMC = !CTX->CodeCache.IsGeneratingCache && (!IsFileBacked || !CTX->RequiresRelocatableConstants());
  FullSMCChecks = CTX->Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL;
  HasDebugBreakpoints = Thread->CurrentFrame->State.Dr7 != 0;
  FastBufAddr = 0;
  FastBufEnd = 0;
  FastPtr = nullptr;
  FastLimit = 0;

  while (!FinalInstruction && (Paused || !BlocksToDecode.empty())) {
    bool Pausing = false;
    fextl::vector<DecodedBlocks>::iterator BlockIt;
    if (!Paused || BlockResume == -1) {
      uint64_t RIPToDecode = BlocksToDecode.PopMin();
      VisitedBlocks.emplace(RIPToDecode);

      // Leave code that is already translated as an exit, which block linking turns into a branch to that translation. Decoding it
      // again would translate it twice: a branch back into a large multiblock would translate everything after it once more.
      // The code caches need multiblocks that do not depend on what else ran before, so they keep decoding.
      // Inline-SMC units are never stored in the disk cache (see DiskCache.cpp), so deduplicating their non-entry blocks is always safe.
      // Code that counts how often it runs doesn't matter here, as it runs only a few times.
      const bool AllowInlineSMCDedup = CanDedupInlineSMC && HasInlineSMCBlock;
      if (!EntryBlock && (CanDedupBlock || AllowInlineSMCDedup) && !SwitchCaseTargets.contains(RIPToDecode) &&
          (CTX->Config.HotCount() > 0 ? Thread->LookupCache->HasFinalBlock(RIPToDecode) : Thread->LookupCache->FindBlock(Thread, RIPToDecode) != 0)) {
        Paused = false;
        continue;
      }

      auto BlockSuccIt = FindBlockAtOrAfter(BlockInfo.Blocks, RIPToDecode);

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

      if (!EntryBlock && OpMinPage == OpMaxPage) {
        bool TwoZeros;
        if (OpAddress >= FastBufAddr && OpAddress + 2 <= FastBufEnd && OpMinPage == CurrentCodePage && !HasDebugBreakpoints) [[likely]] {
          const size_t Off = OpAddress - FastBufAddr;
          TwoZeros = (FastBuf[Off] == 0 && FastBuf[Off + 1] == 0);
        } else {
          TwoZeros = (PeekByte(0).value_or(0) == 0 && PeekByte(1).value_or(0) == 0);
        }
        if (TwoZeros) [[unlikely]] {
          // End the multiblock early if we hit 2 consecutive null bytes (add [rax], al) in the same page with the
          // assumption we are most likely trying to explore garbage code.
          // Nothing is translated from these bytes, so their page doesn't need to be added (and protected) first.
          break;
        }
      }

      // Before any byte of the instruction is read
      if (OpMinPage != CurrentCodePage) [[unlikely]] {
        ProtectCodePage(OpMinPage);
      }

      if (OpMaxPage != OpMinPage && OpMaxPage != CurrentCodePage) [[unlikely]] {
        ProtectCodePage(OpMaxPage);
      }

      LastFieldReadSize = 0;
      BlockIt->BlockStatus = DecodeInstruction(OpAddress, BlockIt->ForceFullSMCDetection);
      if (HitBadRelocation) [[unlikely]] {
        BlockInfo.TotalInstructionCount = 0;
        BlockInfo.Blocks = {*BlockIt};
        BlockInfo.EntryPoints.clear();
        BlockInfo.CodePages.clear();
        return;
      }
      uint64_t OpEndAddress = OpAddress + DecodeInst->InstSize;

      DecodedMinAddress = std::min(DecodedMinAddress, OpAddress);
      DecodedMaxAddress = std::max(DecodedMaxAddress, OpEndAddress);

      if (OpEndAddress > NextBlockStartAddress && !(EntryBlock && EraseBlock)) [[unlikely]] {
        // This instruction would overlap with another so skip adding it to the multiblock. The first one of the unit has to stay, though:
        // the second entry can be inside of it, and nothing can be translated without the entry block.
        break;
      }

      EraseBlock = false; // Block contains at least one valid instruction, so unset erase
      ++TotalInstructions;
      ++DecodedSize;
      ++BlockIt->NumInstructions;
      BlockIt->Size += DecodeInst->InstSize;

      if (HitInlineSMCCheckRange) [[unlikely]] {
        HasInlineSMCBlock = true;
        if (!BlockIt->ForceFullSMCDetection) {
          BlockIt->ForceFullSMCDetection = true;
          BackfillBlockInstCRCs(_InstStream, *BlockIt, BlockIt->NumInstructions - 1);
        }
      }

      // if we weren't provided relocations (guest JIT), try to detect what we can
      if (WantsDataMasks && BlockIt->BlockStatus == DecodedBlockStatus::SUCCESS && BlockInfo.Is64BitMode && !Relocations &&
          !BlockIt->ForceFullSMCDetection) {
        DetectDataMasks(OpAddress, *BlockIt);
      }

      // Hot-mutated inline-SMC stubs: when an inline-SMC unit repeatedly mutates immediates,
      // relative branch/call displacements, or trailing ModRM/SIB/RIP memory displacements in
      // place, validate only the immutable prefix/opcode (+ ModRM/SIB) bytes and live-load the
      // mutable field from guest memory at runtime.
      if (BlockIt->BlockStatus == DecodedBlockStatus::SUCCESS && BlockInfo.Is64BitMode && !Relocations &&
          !CTX->CodeCache.IsGeneratingCache && !CTX->Config.SingleStepConfig &&
          (BlockIt->ForceFullSMCDetection || CTX->Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL)) {
        constexpr uint32_t DisallowedLiveSMCFlags =
          X86Tables::DecodeFlags::FLAG_OPERAND_SIZE | X86Tables::DecodeFlags::FLAG_ADDRESS_SIZE | X86Tables::DecodeFlags::FLAG_LOCK |
          X86Tables::DecodeFlags::FLAG_REP_PREFIX | X86Tables::DecodeFlags::FLAG_REPNE_PREFIX | X86Tables::DecodeFlags::FLAG_SEGMENTS;
        if ((DecodeInst->Flags & DisallowedLiveSMCFlags) == 0 && LastFieldReadSize != 0 && LastFieldReadOffset > 0 &&
            LastFieldReadOffset + LastFieldReadSize == DecodeInst->InstSize && DecodeInst->InstSize <= MAX_INST_SIZE) {
          constexpr uint16_t Group11C6MovIdx =
            ((X86Tables::TYPE_GROUP_11 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xC6) << 3) | 0;
          constexpr uint16_t Group11C7MovIdx =
            ((X86Tables::TYPE_GROUP_11 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xC7) << 3) | 0;
          constexpr uint16_t Group180AluFirstIdx =
            ((X86Tables::TYPE_GROUP_1 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0x80) << 3) | 0;
          constexpr uint16_t Group180AluLastIdx = Group180AluFirstIdx + 7;
          constexpr uint16_t Group181AluFirstIdx =
            ((X86Tables::TYPE_GROUP_1 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0x81) << 3) | 0;
          constexpr uint16_t Group181AluLastIdx = Group181AluFirstIdx + 7;
          constexpr uint16_t Group183AluFirstIdx =
            ((X86Tables::TYPE_GROUP_1 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0x83) << 3) | 0;
          constexpr uint16_t Group183AluLastIdx = Group183AluFirstIdx + 7;
          constexpr uint16_t Group3F6Test0Idx =
            ((X86Tables::TYPE_GROUP_3 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xF6) << 3) | 0;
          constexpr uint16_t Group3F6Test1Idx = Group3F6Test0Idx + 1;
          constexpr uint16_t Group3F7Test0Idx =
            ((X86Tables::TYPE_GROUP_3 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xF7) << 3) | 0;
          constexpr uint16_t Group3F7Test1Idx = Group3F7Test0Idx + 1;

          const auto IsLiveSMCLiteral = [](const X86Tables::DecodedOperand& Operand) {
            return Operand.IsLiteral() || Operand.IsLiteralPatchable();
          };
          X86Tables::DecodedOperand* LiveOp = nullptr;
          const auto* Info = DecodeInst->TableInfo;
          const bool IsBaseAccImm8 = Info >= &X86Tables::BaseOps[0x04] && Info <= &X86Tables::BaseOps[0x3C] &&
                                     (((Info - X86Tables::BaseOps.data()) & 0x7) == 4);
          const bool IsBaseAccImm32 = Info >= &X86Tables::BaseOps[0x05] && Info <= &X86Tables::BaseOps[0x3D] &&
                                      (((Info - X86Tables::BaseOps.data()) & 0x7) == 5);
          if ((Info == &X86Tables::BaseOps[0xE9] || Info == &X86Tables::BaseOps[0xE8] || Info == &X86Tables::BaseOps[0x68] ||
               Info == &X86Tables::BaseOps[0xA9] || IsBaseAccImm32) &&
              IsLiveSMCLiteral(DecodeInst->Src[0]) && LastFieldReadSize == 4 && DecodeInst->InstSize >= 5) {
            LiveOp = &DecodeInst->Src[0];
          } else if ((Info == &X86Tables::BaseOps[0xEB] || Info == &X86Tables::BaseOps[0x6A] || Info == &X86Tables::BaseOps[0xA8] ||
                      IsBaseAccImm8 || (Info >= &X86Tables::BaseOps[0x70] && Info <= &X86Tables::BaseOps[0x7F]) ||
                      (Info >= &X86Tables::BaseOps[0xB0] && Info <= &X86Tables::BaseOps[0xB7])) &&
                     IsLiveSMCLiteral(DecodeInst->Src[0]) && LastFieldReadSize == 1 && DecodeInst->InstSize >= 2) {
            LiveOp = &DecodeInst->Src[0];
          } else if (Info >= &X86Tables::SecondBaseOps[0x80] && Info <= &X86Tables::SecondBaseOps[0x8F] &&
                     IsLiveSMCLiteral(DecodeInst->Src[0]) && LastFieldReadSize == 4 && DecodeInst->InstSize >= 6) {
            LiveOp = &DecodeInst->Src[0];
          } else if (Info >= &X86Tables::BaseOps[0xB8] && Info <= &X86Tables::BaseOps[0xBF] && IsLiveSMCLiteral(DecodeInst->Src[0]) &&
                     (LastFieldReadSize == 4 || LastFieldReadSize == 8) && DecodeInst->InstSize >= LastFieldReadSize + 1) {
            LiveOp = &DecodeInst->Src[0];
          } else if ((Info == &X86Tables::PrimaryInstGroupOps[Group11C7MovIdx] ||
                      (Info >= &X86Tables::PrimaryInstGroupOps[Group181AluFirstIdx] &&
                       Info <= &X86Tables::PrimaryInstGroupOps[Group181AluLastIdx]) ||
                      Info == &X86Tables::PrimaryInstGroupOps[Group3F7Test0Idx] ||
                      Info == &X86Tables::PrimaryInstGroupOps[Group3F7Test1Idx] || Info == &X86Tables::BaseOps[0x69]) &&
                     IsLiveSMCLiteral(DecodeInst->Src[1]) && LastFieldReadSize == 4 && DecodeInst->InstSize >= 6) {
            LiveOp = &DecodeInst->Src[1];
          } else if ((Info == &X86Tables::PrimaryInstGroupOps[Group11C6MovIdx] ||
                      (Info >= &X86Tables::PrimaryInstGroupOps[Group180AluFirstIdx] &&
                       Info <= &X86Tables::PrimaryInstGroupOps[Group180AluLastIdx]) ||
                      (Info >= &X86Tables::PrimaryInstGroupOps[Group183AluFirstIdx] &&
                       Info <= &X86Tables::PrimaryInstGroupOps[Group183AluLastIdx]) ||
                      Info == &X86Tables::PrimaryInstGroupOps[Group3F6Test0Idx] ||
                      Info == &X86Tables::PrimaryInstGroupOps[Group3F6Test1Idx] || Info == &X86Tables::BaseOps[0x6B]) &&
                     IsLiveSMCLiteral(DecodeInst->Src[1]) && LastFieldReadSize == 1 && DecodeInst->InstSize >= 3) {
            LiveOp = &DecodeInst->Src[1];
          }

          const auto MarkLiveField = [&]() {
            DecodeInst->Flags |= X86Tables::DecodeFlags::FLAG_LIVE_SMC;
            DecodeInst->ValidateSize = LastFieldReadOffset;
            DecodeInst->InstCRC = FEXCore::Utils::crc32(Instruction.data(), DecodeInst->ValidateSize);
            BlockInfo.UsedLiveSMC = true;
          };
          if (LiveOp) {
            if (HotMutatedSMCRIP) {
              LiveOp->Type = X86Tables::DecodedOperand::OpType::LiteralLiveSMC;
              LiveOp->Data.LiteralPatchable.FieldOffset = LastFieldReadOffset;
              LiveOp->Data.LiteralPatchable.Width = LastFieldReadSize;
              MarkLiveField();
            } else {
              BlockInfo.HasLiveSMCCandidate = true;
            }
          } else if (Info->MoreBytes == 0 && (DecodeInst->Flags & X86Tables::DecodeFlags::FLAG_DECODED_MODRM) != 0 &&
                     (DecodeInst->Flags & X86Tables::DecodeFlags::FLAG_VSIB_BYTE) == 0 &&
                     (LastFieldReadSize == 1 || LastFieldReadSize == 4) &&
                     Info->OpcodeDispatcher.OpDispatch != &IR::OpDispatchBuilder::NOPOp) {
            constexpr uint16_t Group2D2RCLIdx =
              ((X86Tables::TYPE_GROUP_2 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xD2) << 3) | 2;
            constexpr uint16_t Group2D2RCRIdx = Group2D2RCLIdx + 1;
            constexpr uint16_t Group2D3RCLIdx =
              ((X86Tables::TYPE_GROUP_2 - X86Tables::TYPE_GROUP_1) << 6) | (X86Tables::OpToIndex(0xD3) << 3) | 2;
            constexpr uint16_t Group2D3RCRIdx = Group2D3RCLIdx + 1;
            // RCL/RCR by CL emit their rotate body in a new IR block via Calculate_ShiftVariable(),
            // so a live displacement loaded before ValidateCode cannot stay live across blocks.
            const bool IsSplitBlockShift =
              Info == &X86Tables::PrimaryInstGroupOps[Group2D2RCLIdx] || Info == &X86Tables::PrimaryInstGroupOps[Group2D2RCRIdx] ||
              Info == &X86Tables::PrimaryInstGroupOps[Group2D3RCLIdx] || Info == &X86Tables::PrimaryInstGroupOps[Group2D3RCRIdx];
            const bool InLegacyDispTable =
              (Info >= X86Tables::BaseOps.data() && Info < X86Tables::BaseOps.data() + X86Tables::BaseOps.size()) ||
              (Info >= X86Tables::PrimaryInstGroupOps.data() &&
               Info < X86Tables::PrimaryInstGroupOps.data() + X86Tables::PrimaryInstGroupOps.size() && !IsSplitBlockShift) ||
              (Info >= X86Tables::SecondBaseOps.data() && Info < X86Tables::SecondBaseOps.data() + X86Tables::SecondBaseOps.size());
            if (InLegacyDispTable) {
              bool HasAnyLiteral = IsLiveSMCLiteral(DecodeInst->Dest);
              size_t MemOpCount = 0;
              X86Tables::DecodedOperand* MemOp = nullptr;
              auto InspectOperand = [&](X86Tables::DecodedOperand& Operand) {
                if (IsLiveSMCLiteral(Operand)) {
                  HasAnyLiteral = true;
                }
                if (Operand.IsRIPRelative() || Operand.IsGPRIndirect() || Operand.IsSIB()) {
                  MemOp = &Operand;
                  ++MemOpCount;
                }
              };
              InspectOperand(DecodeInst->Dest);
              for (auto& Src : DecodeInst->Src) {
                InspectOperand(Src);
              }
              if (!HasAnyLiteral && MemOpCount == 1 && MemOp) {
                const X86Tables::ModRMDecoded ModRM {.Hex = DecodeInst->ModRM};
                uint8_t ExpectedDispWidth = 0;
                if (MemOp->IsRIPRelative()) {
                  if (ModRM.mod == 0 && ModRM.rm == 0b101) {
                    ExpectedDispWidth = 4;
                  }
                } else if (MemOp->IsGPRIndirect()) {
                  if (ModRM.mod == 0b01) {
                    ExpectedDispWidth = 1;
                  } else if (ModRM.mod == 0b10) {
                    ExpectedDispWidth = 4;
                  }
                } else if (MemOp->IsSIB() && (DecodeInst->Flags & X86Tables::DecodeFlags::FLAG_DECODED_SIB) != 0) {
                  const X86Tables::SIBDecoded SIB {.Hex = DecodeInst->SIB};
                  if (ModRM.mod == 0b01) {
                    ExpectedDispWidth = 1;
                  } else if (ModRM.mod == 0b10 || (ModRM.mod == 0 && SIB.base == 0b101)) {
                    ExpectedDispWidth = 4;
                  }
                }
                if (ExpectedDispWidth != 0 && ExpectedDispWidth == LastFieldReadSize) {
                  if (HotMutatedSMCRIP) {
                    if (MemOp->IsRIPRelative()) {
                      MemOp->Data.RIPLiteral.DispOffset = LastFieldReadOffset;
                      MemOp->Data.RIPLiteral.LiveSMCDispWidth = ExpectedDispWidth;
                    } else if (MemOp->IsGPRIndirect()) {
                      MemOp->Data.GPRIndirect.DispOffset = LastFieldReadOffset;
                      MemOp->Data.GPRIndirect.LiveSMCDispWidth = ExpectedDispWidth;
                    } else {
                      MemOp->Data.SIB.DispOffset = LastFieldReadOffset;
                      MemOp->Data.SIB.LiveSMCDispWidth = ExpectedDispWidth;
                    }
                    MarkLiveField();
                  } else {
                    BlockInfo.HasLiveSMCCandidate = true;
                  }
                }
              }
            }
          }
        }
      }

      // Can not continue this block at all on invalid instruction
      if (BlockIt->BlockStatus != DecodedBlockStatus::SUCCESS) [[unlikely]] {
        if (!EntryBlock && BlockIt->BlockStatus != DecodedBlockStatus::BAD_RELOCATION) {
          // In multiblock configurations, we can early terminate any non-entrypoint blocks with the expectation that this won't get hit.
          // Improves compile-times.
          // Just need to undo additions that this block decoding has caused.
          for (auto It = BlockInfo.InlinedLeaves.begin(); It != BlockInfo.InlinedLeaves.end();) {
            if (It->first >= BlockIt->Entry && It->first < BlockIt->Entry + BlockIt->Size) {
              TotalInstructions -= It->second.NumTotalInstructions;
              It = BlockInfo.InlinedLeaves.erase(It);
            } else {
              ++It;
            }
          }
          for (auto It = BlockInfo.SwitchTables.begin(); It != BlockInfo.SwitchTables.end();) {
            if (It->first >= BlockIt->Entry && It->first < BlockIt->Entry + BlockIt->Size) {
              SwitchLocalBases.erase(It->first);
              It = BlockInfo.SwitchTables.erase(It);
            } else {
              ++It;
            }
          }
          for (auto It = BlockInfo.DevirtualizedBranches.begin(); It != BlockInfo.DevirtualizedBranches.end();) {
            if (It->first >= BlockIt->Entry && It->first < BlockIt->Entry + BlockIt->Size) {
              It = BlockInfo.DevirtualizedBranches.erase(It);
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

      if (OpMinPage != LastRecordedCodePage) [[unlikely]] {
        RecordCodePage(OpMinPage);
      }
      if (OpMaxPage != OpMinPage && OpAddress + InstructionSize > OpMaxPage) [[unlikely]] {
        RecordCodePage(OpMaxPage);
      }

      bool RewrittenRetpoline = false;
      bool InlinedTinyLeafCall = false;
      const auto InstTableFlags = DecodeInst->TableInfo->Flags;
      if ((InstTableFlags & FEXCore::X86Tables::InstFlags::FLAGS_SETS_RIP) != 0) [[unlikely]] {
        if ((DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8] || DecodeInst->TableInfo == &X86Tables::BaseOps[0xE9] ||
             DecodeInst->TableInfo == &X86Tables::BaseOps[0xEB]) &&
            (DecodeInst->Src[0].IsLiteral() || DecodeInst->Src[0].IsLiteralPatchable())) {
          const uint64_t LiteralOff =
            DecodeInst->Src[0].IsLiteral() ? DecodeInst->Src[0].Literal() : DecodeInst->Src[0].Data.LiteralPatchable.Value;
          if (LiteralOff != 0) {
            const bool IsCall = DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8];
            const uint64_t TargetRIP = OpEndAddress + LiteralOff;
            RewrittenRetpoline = TryRewriteRetpoline(_InstStream, OpAddress, TargetRIP, IsCall, BlockIt->ForceFullSMCDetection, *BlockIt);
          }
        }

        if (!RewrittenRetpoline && DecodeInst->TableInfo == &X86Tables::BaseOps[0xE8] &&
            (DecodeInst->Src[0].IsLiteral() || DecodeInst->Src[0].IsLiteralPatchable())) {
          const uint64_t LiteralOff =
            DecodeInst->Src[0].IsLiteral() ? DecodeInst->Src[0].Literal() : DecodeInst->Src[0].Data.LiteralPatchable.Value;
          if (LiteralOff != 0) {
            const uint64_t TargetRIP = OpEndAddress + LiteralOff;
            InlinedTinyLeafCall =
              TryInlineTinyLeafCall(_InstStream, OpAddress, OpEndAddress, TargetRIP, WantsDataMasks, BlockIt->ForceFullSMCDetection);
            if (InlinedTinyLeafCall && WantsDataMasks) {
              while (!BlockIt->DataMasks.empty() && BlockIt->DataMasks.back().FieldAddress >= OpAddress) {
                BlockIt->DataMasks.pop_back();
              }
              if (DecodeInst->Src[0].IsLiteralPatchable()) {
                DecodeInst->Src[0].Type = X86Tables::DecodedOperand::OpType::Literal;
                DecodeInst->Src[0].Data.Literal.Value = LiteralOff;
                DecodeInst->Src[0].Data.Literal.Size = 4;
              }
            }
          }
        }

        if (!RewrittenRetpoline && !InlinedTinyLeafCall) {
          TryDevirtualizeIndirectBranch(_InstStream);
        }
      }

      if (GuestSizePause) [[unlikely]] {
        if (GuestSizePause > DecodeInst->InstSize) {
          GuestSizePause -= DecodeInst->InstSize;
        } else {
          GuestSizePause = 0;
          Pausing = true;
        }
      }

      // Check if we need to end the entire multiblock
      FinalInstruction = DecodedSize >= MaxInst || DecodedSize >= DefaultDecodedBufferSize || TotalInstructions >= MaxInst;
      if (FinalInstruction) [[unlikely]] {
        break;
      }

      if (InlinedTinyLeafCall) [[unlikely]] {
        if (OpEndAddress == NextBlockStartAddress) {
          break;
        }
      } else if ((OpEndAddress == NextBlockStartAddress ||
                  (InstTableFlags & (FEXCore::X86Tables::InstFlags::FLAGS_BLOCK_END | FEXCore::X86Tables::InstFlags::FLAGS_SETS_RIP)) != 0) &&
                 !InstCanContinue()) {
        if (DecodeInst->TableInfo->Flags & FEXCore::X86Tables::InstFlags::FLAGS_SETS_RIP) {
          // If we have multiblock enabled
          // If the branch target is within our multiblock range then we can keep going on
          // We don't want to short circuit this since we want to calculate our ranges still
          // NOTE: This will invalidate BlockIt, this is fine as we immediately break from the loop and EraseBlock cannot be true
          if (CTX->AreMonoHacksActive() && IsBranchMonoTailcall(BlockIt->NumInstructions)) {
            if (!BlockIt->ForceFullSMCDetection) {
              BlockIt->ForceFullSMCDetection = true;
              BackfillBlockInstCRCs(_InstStream, *BlockIt, BlockIt->NumInstructions);
            }
          }
          BranchTargetInMultiblockRange(_InstStream);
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

  // Both lists are ordered. Some entry points (e.g. deduplicated call
  // returns) may have no decoded block, so advance past those as well.
  auto Entry = BlockInfo.EntryPoints.begin();
  const auto End = BlockInfo.EntryPoints.end();
  for (auto& Block : BlockInfo.Blocks) {
    while (Entry != End && *Entry < Block.Entry) {
      ++Entry;
    }
    Block.IsEntryPoint = Entry != End && *Entry == Block.Entry;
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
  HasInlineSMCBlock = false;
  HotMutatedSMCRIP = Thread && Thread->LookupCache && Thread->LookupCache->Shared &&
                     Thread->LookupCache->Shared->IsHotMutatedSMCRIP(PC);
  BlockInfo.TotalInstructionCount = 0;
  BlockInfo.HasNonDiskCacheableInline = false;
  BlockInfo.HasLiveSMCCandidate = false;
  BlockInfo.UsedLiveSMC = false;
  BlockInfo.Blocks.clear();
  BlockInfo.InlinedLeaves.clear();
  BlockInfo.InlinedLeafInstructions.clear();
  BlockInfo.InlinedLeafBlocks.clear();
  BlockInfo.SwitchTables.clear();
  BlockInfo.DevirtualizedBranches.clear();
  BlockInfo.LastFoldedBranch = 0;
  VisitedBlocks.clear();
  SwitchCaseTargets.clear();
  SwitchLocalBases.clear();
  CurrentBlockTargets.clear();
  FailedInlineLeafTargets.clear();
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
  FastBufAddr = 0;
  FastBufEnd = 0;
  FastPtr = nullptr;
  FastLimit = 0;

  // Decode operating mode from thread's CS segment.
  const auto CSSegment = Core::CPUState::GetSegmentFromIndex(Thread->CurrentFrame->State, Thread->CurrentFrame->State.cs_idx);
  BlockInfo.Is64BitMode = CSSegment->L == 1;
  LOGMAN_THROW_A_FMT(BlockInfo.Is64BitMode == CTX->Config.Is64BitMode, "Expected operating mode to not change at runtime!");

  EntryPoint = PC;
  BlockInfo.EntryPoints.clear();
  BlockInfo.EntryPoints.emplace(PC);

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
