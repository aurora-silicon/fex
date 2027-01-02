// SPDX-License-Identifier: MIT
/*
$info$
category: glue ~ Logic that binds various parts together
meta: glue|driver ~ Emulation mainloop related glue logic
tags: glue|driver
desc: Glues Frontend, OpDispatcher and IR Opts & Compilation, LookupCache, Dispatcher and provides the Execution loop entrypoint
$end_info$
*/

#include <cstdint>
#ifdef ZYDIS_DISASSEMBLER
#include <Zydis/Zydis.h>
#endif
#include "Interface/Core/ArchHelpers/Arm64Emitter.h"
#include "Interface/Core/LookupCache.h"
#include "Interface/Core/CPUBackend.h"
#include "Interface/Core/CPUID.h"
#include "Interface/Core/Frontend.h"
#include "Interface/Core/OpcodeDispatcher.h"
#include "Interface/Core/JIT/JITClass.h"
#include "Interface/Core/Dispatcher/Arm64ECFastLeaves.h"
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include <Interface/GDBJIT/GDBJIT.h>
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
#include "Interface/IR/Passes/LoopInvariantHoist.h"
#include "Interface/IR/Passes/RegisterAllocationPass.h"
#include "Interface/IR/Passes.h"
#include "Interface/IR/PassManager.h"
#include "Interface/IR/RegisterAllocationData.h"
#include "Utils/Allocator.h"
#include "Utils/Allocator/HostAllocator.h"
#include "Utils/crc32.h"
#include <FEXCore/Utils/SpinWaitLock.h>
#include "Utils/variable_length_integer.h"

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/Thunks.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/HLE/SourcecodeResolver.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/CallRetStackLayout.h>
#include <FEXCore/Utils/Event.h>
#include <FEXCore/Utils/File.h>
#include <FEXCore/Utils/FPState.h>
#include <FEXCore/Utils/LogManager.h>
#include "FEXCore/Utils/SignalScopeGuards.h"
#include <FEXCore/Utils/Threads.h>
#include <FEXCore/Utils/Profiler.h>
#include <FEXCore/Utils/SHMStats.h>
#include <FEXCore/fextl/fmt.h>
#include <FEXCore/fextl/memory.h>
#include <FEXCore/fextl/set.h>
#include <FEXCore/fextl/sstream.h>
#include <FEXCore/fextl/vector.h>
#include <FEXHeaderUtils/Syscalls.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <fcntl.h>
#include <functional>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <signal.h>
#include <stdio.h>
#include <string_view>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <xxhash.h>

namespace FEXCore::Context {
ContextImpl::ContextImpl(const FEXCore::HostFeatures& Features)
  : HostFeatures {Features}
  , CPUID {this}
  , CodeCache {*this} {
  if (!Config.Is64BitMode()) {
    // When operating in 32-bit mode, the virtual memory we care about is only the lower 32-bits.
    Config.VirtualMemSize = 1ULL << 32;
  }

  if (Config.BlockJITNaming() || Config.GlobalJITNaming() || Config.LibraryJITNaming()) {
    // Only initialize symbols file if enabled. Ensures we don't pollute /tmp with empty files.
    Symbols.InitFile(Features.ProcessPID);
  }

  uint64_t FrequencyCounter = FEXCore::GetCycleCounterFrequency();
  if (FrequencyCounter && FrequencyCounter < FEXCore::Context::TSC_SCALE_MAXIMUM && Config.SmallTSCScale()) {
    // Scale TSC until it is at the minimum required.
    while (FrequencyCounter < FEXCore::Context::TSC_SCALE_MAXIMUM) {
      FrequencyCounter <<= 1;
      ++Config.TSCScale;
    }
  }

  // Track atomic TSO emulation configuration.
  SupportsHardwareTSO = HostFeatures.SupportsHardwareTSO;
  UpdateAtomicTSOEmulationConfig();

#ifndef _WIN32
  // Check if the kernel supports getrandom().
  uint64_t Probe {};
  HostRNGAvailable = FHU::Syscalls::getrandom(&Probe, sizeof(Probe), 0) == sizeof(Probe);
#else
  HostRNGAvailable = true;
#endif

#ifdef ARCHITECTURE_arm64ec
  HostFeatures.ProcessFeatures.LazyAFP = HostFeatures.SupportsAFP;
#else
  if (!HostFeatures.SupportsAFP) {
    HostFeatures.ProcessFeatures.LazyAFP = false;
  }
#endif
}

ContextImpl::JITBlockInfo ContextImpl::GetBlockInfoFromHostPC(const FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) const {
  uintptr_t BlockBegin = 0;
  if (Thread && Thread->CPUBackend) {
    BlockBegin = Thread->CPUBackend->FindBlockHeader(HostPC);
  }
  if (!BlockBegin) {
    BlockBegin = CodeCache.FindBlockHeaderInMappedCodeBuffer(HostPC);
  }
  if (!BlockBegin) {
    return {};
  }

  auto* InlineHeader = reinterpret_cast<CPU::CPUBackend::JITCodeHeader*>(BlockBegin);
  auto* InlineTail = reinterpret_cast<CPU::CPUBackend::JITCodeTail*>(BlockBegin + InlineHeader->OffsetToBlockTail);
  if (HostPC < BlockBegin || HostPC >= BlockBegin + InlineTail->Size) {
    return {};
  }

  return {InlineHeader, InlineTail};
}

bool ContextImpl::IsAddressInCurrentBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint64_t Address, uint64_t Size) {
  auto [_, InlineTail] = GetBlockInfoFromHostPC(Thread, HostPC);
  return InlineTail && (Address + Size > InlineTail->RIP && Address < InlineTail->RIP + InlineTail->GuestSize);
}

bool ContextImpl::IsCurrentBlockSingleInst(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  auto [_, InlineTail] = GetBlockInfoFromHostPC(Thread, HostPC);
  return InlineTail && InlineTail->SingleInst;
}

uint64_t ContextImpl::GetGuestBlockEntry(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  auto [_, InlineTail] = GetBlockInfoFromHostPC(Thread, HostPC);
  return InlineTail ? InlineTail->RIP : 0;
}

uint32_t ContextImpl::GetBlockStackSize(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  auto [_, InlineTail] = GetBlockInfoFromHostPC(Thread, HostPC);
  return InlineTail ? InlineTail->StackSize : 0;
}

ContextImpl::GuestInstructionInfo ContextImpl::GetGuestInstructionFromBlockInfo(const JITBlockInfo& BlockInfo, uint64_t HostPC) const {
  const auto* InlineHeader = BlockInfo.InlineHeader;
  const auto* InlineTail = BlockInfo.InlineTail;
  if (!InlineTail) {
    return {};
  }

  const uint64_t BlockBegin = reinterpret_cast<uint64_t>(InlineHeader);
  const uint64_t Tail = BlockBegin + InlineHeader->OffsetToBlockTail;
  // Reconstruct RIP from JIT entries for this block.
  auto RIPEntry = reinterpret_cast<const uint8_t*>(Tail + InlineTail->OffsetToRIPEntries);

  uint64_t StartingHostPC = BlockBegin;
  GuestInstructionInfo Info {.InlineTail = InlineTail, .BlockBegin = BlockBegin, .RIP = InlineTail->RIP};

  uint32_t i = 0;
  for (; i < InlineTail->NumberOfRIPEntries; ++i) {
    auto Offset = FEXCore::Utils::vl64pair::Decode(RIPEntry);
    RIPEntry += Offset.Size;
    if (HostPC >= (StartingHostPC + Offset.IntegerARMPC)) {
      // We are beyond this entry, keep going forward.
      StartingHostPC += Offset.IntegerARMPC;
      Info.RIP += Offset.IntegerX86RIP;
    } else {
      // Passed where the Host PC is at. Break now.
      break;
    }
  }

  auto GetBit = [&](uint32_t OffsetToBits) {
    if (i == 0 || OffsetToBits == 0) {
      return false;
    }
    const uint32_t Entry = i - 1;
    const auto Bits = reinterpret_cast<const uint8_t*>(Tail + OffsetToBits);
    return ((Bits[Entry / 8] >> (Entry % 8)) & 1) != 0;
  };
  Info.CarryInverted = !GetBit(InlineTail->OffsetToCarryNotInverted);
  Info.PendingState = GetBit(InlineTail->OffsetToPendingState);
  Info.RoundingInFCW = GetBit(InlineTail->OffsetToRoundingInFCW);
  return Info;
}

ContextImpl::GuestInstructionInfo ContextImpl::GetGuestInstructionFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) const {
  return GetGuestInstructionFromBlockInfo(GetBlockInfoFromHostPC(Thread, HostPC), HostPC);
}

bool ContextImpl::HasPendingState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  const auto BlockInfo = GetBlockInfoFromHostPC(Thread, HostPC);
  if (!BlockInfo.InlineTail || BlockInfo.InlineTail->OffsetToPendingState == 0) {
    return false;
  }
  return GetGuestInstructionFromBlockInfo(BlockInfo, HostPC).PendingState;
}

uint64_t ContextImpl::RestoreRIPFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  const auto Info = GetGuestInstructionFromHostPC(Thread, HostPC);

  // Fallback to what is stored in the RIP currently.
  return Info.InlineTail ? Info.RIP : Thread->CurrentFrame->State.rip;
}

uint32_t ContextImpl::RestoreFPCRFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint32_t FPCR) {
  const auto BlockInfo = GetBlockInfoFromHostPC(Thread, HostPC);
  if (!BlockInfo.InlineTail || BlockInfo.InlineTail->OffsetToRoundingInFCW == 0) {
    return FPCR;
  }
  if (!GetGuestInstructionFromBlockInfo(BlockInfo, HostPC).RoundingInFCW) {
    return FPCR;
  }

  return FEXCore::FPState::SetFPCRRounding(FPCR, Thread->CurrentFrame->State.FCW >> 10);
}

static const CPU::CPUBackend::JITPinnedVectorRange* FindPinnedVectorRange(const ContextImpl::JITBlockInfo& Info, uint64_t HostPC) {
  if (!Info.InlineTail || Info.InlineTail->NumberOfPinnedVectorRanges == 0) {
    return nullptr;
  }

  const uint64_t Offset = HostPC - reinterpret_cast<uint64_t>(Info.InlineHeader);
  const auto* Ranges = reinterpret_cast<const CPU::CPUBackend::JITPinnedVectorRange*>(
    reinterpret_cast<uintptr_t>(Info.InlineTail) + Info.InlineTail->OffsetToPinnedVectorRanges);
  for (uint32_t i = 0; i < Info.InlineTail->NumberOfPinnedVectorRanges; ++i) {
    if (Offset >= Ranges[i].HostBegin && Offset < Ranges[i].HostEnd) {
      return &Ranges[i];
    }
  }
  return nullptr;
}

void ContextImpl::SpillPinnedVectorState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const __uint128_t* HostFPRs) {
  if (const auto* Range = FindPinnedVectorRange(GetBlockInfoFromHostPC(Thread, HostPC), HostPC)) {
    for (uint32_t i = 0; i < Range->Count; ++i) {
      memcpy(&Thread->CurrentFrame->State.avx_high[Range->Slot[i]][0], &HostFPRs[Range->VReg[i]], sizeof(__uint128_t));
      Thread->CurrentFrame->AvxHighDirtyMask |= static_cast<uint16_t>(1U << Range->Slot[i]);
    }
  }
}

void ContextImpl::FillPinnedVectorState(const FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, __uint128_t* HostFPRs) {
  if (const auto* Range = FindPinnedVectorRange(GetBlockInfoFromHostPC(Thread, HostPC), HostPC)) {
    for (uint32_t i = 0; i < Range->Count; ++i) {
      memcpy(&HostFPRs[Range->VReg[i]], &Thread->CurrentFrame->State.avx_high[Range->Slot[i]][0], sizeof(__uint128_t));
    }
  }
}

uint32_t ContextImpl::ReconstructCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const uint64_t* HostGPRs,
                                                 uint64_t PSTATE) {
  const auto Frame = Thread->CurrentFrame;
  const bool WasInJIT = HostGPRs != nullptr;

  // Packed infrequent EFLAGS bits (IF, IOPL, NT, RF, VM, AC, VIF, VIP, ID) plus always-1 reserved bit 1.
  uint32_t EFLAGS = (Frame->State.GetPackedMiscFlags() & X86State::RFLAG_MISC_MASK) | (1U << X86State::RFLAG_RESERVED_LOC);

  uint32_t Packed_NZCV {};
  if (WasInJIT) {
    // If we were in the JIT then NZCV is in the CPU's PSTATE object.
    // Packed in to the same bit locations as RFLAG_NZCV_LOC.
    Packed_NZCV = PSTATE;

    if (!HostFeatures.SupportsAPFLG) {
      // If we were in the JIT then PF and AF are in registers.
      // Move them to the CPUState frame now.
      Frame->State.pf_raw = HostGPRs[CPU::REG_PF.Idx()];
      Frame->State.af_raw = HostGPRs[CPU::REG_AF.Idx()];
    }
  } else {
    // If we were not in the JIT then the NZCV state is stored in the CPUState RFLAG_NZCV_LOC.
    // SF/ZF/CF/OF are packed in a 32-bit value in RFLAG_NZCV_LOC.
    memcpy(&Packed_NZCV, &Frame->State.flags[X86State::RFLAG_NZCV_LOC], sizeof(Packed_NZCV));
  }

  uint32_t OF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_OF_RAW_LOC)) & 1;
  uint32_t CF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_CF_RAW_LOC)) & 1;
  uint32_t ZF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_ZF_RAW_LOC)) & 1;
  uint32_t SF = (Packed_NZCV >> IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_SF_RAW_LOC)) & 1;

  // CF is inverted in our representation, undo the invert here. Inside of a block that depends on the instruction that set it.
  bool CarryInverted = true;
  if (WasInJIT) {
    const auto BlockInfo = GetBlockInfoFromHostPC(Thread, HostPC);
    if (BlockInfo.InlineTail && BlockInfo.InlineTail->OffsetToCarryNotInverted != 0) {
      CarryInverted = GetGuestInstructionFromBlockInfo(BlockInfo, HostPC).CarryInverted;
    }
  }
  if (CarryInverted) {
    CF ^= 1;
  }

  // Pack in to EFLAGS
  EFLAGS |= OF << X86State::RFLAG_OF_RAW_LOC;
  EFLAGS |= CF << X86State::RFLAG_CF_RAW_LOC;
  EFLAGS |= ZF << X86State::RFLAG_ZF_RAW_LOC;
  EFLAGS |= SF << X86State::RFLAG_SF_RAW_LOC;

  uint32_t PF, AF;
  if (HostFeatures.SupportsAPFLG) {
    // Apple APFLG: PF and AF are in NZCV bits 26 and 27, which the kernel also
    // reports in PSTATE.
    PF = (Packed_NZCV >> IR::OpDispatchBuilder::APFLG_PF_BIT) & 1;
    AF = (Packed_NZCV >> IR::OpDispatchBuilder::APFLG_AF_BIT) & 1;
  } else {
    // PF calculation is deferred, calculate it now.
    // Popcount the 8-bit flag and then extract the lower bit.
    uint32_t PFByte = Frame->State.pf_raw & 0xff;
    PF = std::popcount(PFByte ^ 1) & 1;

    // AF calculation is deferred, calculate it now.
    // XOR with PF byte and extract bit 4.
    AF = ((Frame->State.af_raw ^ PFByte) & (1 << 4)) ? 1 : 0;
  }
  EFLAGS |= PF << X86State::RFLAG_PF_RAW_LOC;
  EFLAGS |= AF << X86State::RFLAG_AF_RAW_LOC;

  uint8_t TFByte = Frame->State.flags[X86State::RFLAG_TF_RAW_LOC];
  EFLAGS |= (TFByte & 1) << X86State::RFLAG_TF_RAW_LOC;

  // DF is pretransformed, undo the transform from 1/-1 back to 0/1
  uint8_t DFByte = Frame->State.flags[X86State::RFLAG_DF_RAW_LOC];
  if (DFByte & 0x80) {
    EFLAGS |= 1 << X86State::RFLAG_DF_RAW_LOC;
  }

  return EFLAGS;
}

void ContextImpl::ReconstructXMMRegisters(const FEXCore::Core::InternalThreadState* Thread, __uint128_t* XMM_Low, __uint128_t* YMM_High) {
  const size_t MaximumRegisters = Config.Is64BitMode ? FEXCore::Core::CPUState::NUM_XMMS : 8;

  if (YMM_High != nullptr && HostFeatures.SupportsAVX()) {
    const bool SupportsConvergedRegisters = HostFeatures.SupportsSVE256();

    if (SupportsConvergedRegisters) {
      ///< Output wants to de-interleave
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&XMM_Low[i], &Thread->CurrentFrame->State.xmm.avx.data[i][0], sizeof(__uint128_t));
        memcpy(&YMM_High[i], &Thread->CurrentFrame->State.xmm.avx.data[i][2], sizeof(__uint128_t));
      }
    } else {
      ///< Matches what FEX wants with non-converged registers
      memcpy(XMM_Low, Thread->CurrentFrame->State.xmm.sse.data, MaximumRegisters * sizeof(__uint128_t));
      memcpy(YMM_High, Thread->CurrentFrame->State.avx_high, MaximumRegisters * sizeof(__uint128_t));
    }
  } else {
    // Only support SSE, no AVX here, even if requested.
    memcpy(XMM_Low, Thread->CurrentFrame->State.xmm.sse.data, MaximumRegisters * sizeof(__uint128_t));
  }
}

void ContextImpl::SetXMMRegistersFromState(FEXCore::Core::InternalThreadState* Thread, const __uint128_t* XMM_Low, const __uint128_t* YMM_High) {
  const size_t MaximumRegisters = Config.Is64BitMode ? FEXCore::Core::CPUState::NUM_XMMS : 8;
  if (YMM_High != nullptr && HostFeatures.SupportsAVX()) {
    const bool SupportsConvergedRegisters = HostFeatures.SupportsSVE256();

    if (SupportsConvergedRegisters) {
      ///< Output wants to de-interleave
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&Thread->CurrentFrame->State.xmm.avx.data[i][0], &XMM_Low[i], sizeof(__uint128_t));
        memcpy(&Thread->CurrentFrame->State.xmm.avx.data[i][2], &YMM_High[i], sizeof(__uint128_t));
      }
    } else {
      ///< Matches what FEX wants with non-converged registers
      memcpy(Thread->CurrentFrame->State.xmm.sse.data, XMM_Low, MaximumRegisters * sizeof(__uint128_t));
      memcpy(Thread->CurrentFrame->State.avx_high, YMM_High, MaximumRegisters * sizeof(__uint128_t));
      Thread->CurrentFrame->AvxHighDirtyMask = 0xFFFF;
    }
  } else {
    // Only support SSE, no AVX here, even if requested.
    memcpy(Thread->CurrentFrame->State.xmm.sse.data, XMM_Low, MaximumRegisters * sizeof(__uint128_t));
  }
}

void ContextImpl::SetFlagsFromCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint32_t EFLAGS) {
  const auto Frame = Thread->CurrentFrame;

  // AF stored in bit 4 in our internal representation. It is also
  // XORed with bit 4 of the PF byte, but we write that as zero here so
  // we don't need any special handling for that.
  Frame->State.af_raw = (EFLAGS & (1U << X86State::RFLAG_AF_RAW_LOC)) ? (1 << 4) : 0;
  // PF is inverted in our internal representation.
  Frame->State.pf_raw = (EFLAGS & (1U << X86State::RFLAG_PF_RAW_LOC)) ? 0 : 1;
  // TF uses its own raw slot (bit 0 = architectural TF, bit 1 = active/unblocked TF).
  Frame->State.flags[X86State::RFLAG_TF_RAW_LOC] = (EFLAGS & (1U << X86State::RFLAG_TF_RAW_LOC)) ? 1 : 0;
  // DF is encoded as 1/-1.
  Frame->State.flags[X86State::RFLAG_DF_RAW_LOC] = (EFLAGS & (1U << X86State::RFLAG_DF_RAW_LOC)) ? 0xff : 1;

  // Pack infrequent EFLAGS bits (IF, IOPL, NT, RF, VM, AC, VIF, VIP, ID).
  // Interrupt Flag can't be written by CPL-3 userland; reserved bit 1 is synthesized on read.
  Frame->State.SetPackedMiscFlags((EFLAGS & X86State::RFLAG_MISC_MASK) | (1U << X86State::RFLAG_IF_LOC));

  // Calculate packed NZCV. Note CF is inverted.
  uint32_t Packed_NZCV {};
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_OF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_OF_RAW_LOC) : 0;
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_CF_RAW_LOC)) ? 0 : 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_CF_RAW_LOC);
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_ZF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_ZF_RAW_LOC) : 0;
  Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_SF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::IndexNZCV(X86State::RFLAG_SF_RAW_LOC) : 0;
  if (HostFeatures.SupportsAPFLG) {
    // Apple APFLG: PF and AF live in NZCV bits 26 and 27.
    Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_PF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::APFLG_PF_BIT : 0;
    Packed_NZCV |= (EFLAGS & (1U << X86State::RFLAG_AF_RAW_LOC)) ? 1U << IR::OpDispatchBuilder::APFLG_AF_BIT : 0;
  }
  memcpy(&Frame->State.flags[X86State::RFLAG_NZCV_LOC], &Packed_NZCV, sizeof(Packed_NZCV));
}

uint64_t ContextImpl::FlipHostEFLAGS(uint32_t ChangedEFLAGS, uint64_t* HostGPRs, uint64_t PSTATE) {
  const auto Changed = [ChangedEFLAGS](unsigned Flag) -> uint64_t {
    return (ChangedEFLAGS >> Flag) & 1;
  };

  for (unsigned Flag : {X86State::RFLAG_CF_RAW_LOC, X86State::RFLAG_ZF_RAW_LOC, X86State::RFLAG_SF_RAW_LOC, X86State::RFLAG_OF_RAW_LOC}) {
    PSTATE ^= Changed(Flag) << IR::OpDispatchBuilder::IndexNZCV(Flag);
  }

  if (HostFeatures.SupportsAPFLG) {
    PSTATE ^= Changed(X86State::RFLAG_PF_RAW_LOC) << IR::OpDispatchBuilder::APFLG_PF_BIT;
    PSTATE ^= Changed(X86State::RFLAG_AF_RAW_LOC) << IR::OpDispatchBuilder::APFLG_AF_BIT;
  } else {
    // PF is the inverted parity of the low byte of REG_PF, AF is bit 4 of REG_AF ^ REG_PF.
    HostGPRs[CPU::REG_PF.Idx()] ^= Changed(X86State::RFLAG_PF_RAW_LOC);
    HostGPRs[CPU::REG_AF.Idx()] ^= Changed(X86State::RFLAG_AF_RAW_LOC) << 4;
  }

  return PSTATE;
}

bool ContextImpl::InitCore() {
  DiskCache.Init(this);

  if (CodeCache.IsGeneratingCache || FEXCore::Config::Get_ENABLECODECACHINGWIP()) {
    // Start with a larger code buffer to avoid resizes that would discard code
    StartMaximalCodeBuffer();
  }

  if (Config.GdbServer || SignalDelegation->NeedsPendingInterruptFaultCheck()) {
    // gdbserver pauses threads at these checks, and the frontend may take signals there.
    Config.NeedsPendingInterruptFaultCheck = true;
  }

  // Initialize the CPU core signal handlers & DispatcherConfig
  Dispatcher = FEXCore::CPU::Dispatcher::Create(this);

  // Set up the SignalDelegator config since core is initialized.
  SignalDelegation->SetConfig(Dispatcher->MakeSignalDelegatorConfig());

  if constexpr (BLOCK_DEBUGGING) {
    // If the developer wants to do any single-stepping points or watch points.
    // Add them here.
    //
    // eg:
    // BlockDebuggerTracker.AllTargetSingleStep();
    // BlockDebuggerTracker.AddSingleStepTarget(0x14000'0000ULL);
    // BlockDebuggerTracker.AddWriteWatchPoint(0x420BA5ED);
  }

  return true;
}

void ContextImpl::HandleCallback(FEXCore::Core::InternalThreadState* Thread, uint64_t RIP) {
  static_cast<ContextImpl*>(Thread->CTX)->Dispatcher->ExecuteJITCallback(Thread->CurrentFrame, RIP);
}

void ContextImpl::ExecuteThread(FEXCore::Core::InternalThreadState* Thread) {
  // Update the thread pointer for Thunk return to the latest.
  Thread->CurrentFrame->Pointers.ThunkCallbackRet = SignalDelegation->GetThunkCallbackRET();

  Dispatcher->ExecuteDispatch(Thread->CurrentFrame);

  // If it is the parent thread that died then just leave
  // TODO: This doesn't make sense when the parent thread doesn't outlive its children
}

void ContextImpl::InitializeCompiler(FEXCore::Core::InternalThreadState* Thread) {
  Thread->OpDispatcher = fextl::make_unique<FEXCore::IR::OpDispatchBuilder>(this, Thread);
  Thread->OpDispatcher->SetMultiblock(Config.Multiblock);
  Thread->LookupCache = fextl::make_unique<FEXCore::LookupCache>(this);
  Thread->FrontendDecoder = fextl::make_unique<FEXCore::Frontend::Decoder>(Thread);
  Thread->PassManager = fextl::make_unique<FEXCore::IR::PassManager>(this);

  Thread->CurrentFrame->Pointers.L2Pointer = Thread->LookupCache->GetPagePointer();

  Dispatcher->InitThreadPointers(Thread);

  // Create CPU backend
  Thread->CPUBackend = FEXCore::CPU::CreateArm64JITCore(this, Thread);

  // We finalize *after* the CPU backend is initialized, as the CPU backend will
  // provide necessary register information to the register allocation pass.
  Thread->PassManager->Finalize();
}

// What the state of a new thread doesn't have from its creator
static void InitializeThreadState(FEXCore::Core::InternalThreadState* Thread) {
  auto& State = Thread->CurrentFrame->State;
  State.L1Pointer = Thread->LookupCache->GetL1Pointer();
  State.L1Mask = Thread->LookupCache->GetScaledL1PointerMask();
  State.DeferredSignalRefCount.Store(0);
  // That the stack of the creator is empty says nothing about this one, which can be from a parked thread.
  State.callret_use = FEXCore::Core::CPUState::CALLRET_LEFT;
}

FEXCore::Core::InternalThreadState* ContextImpl::CreateThread(const FEXCore::Core::CPUState* NewThreadState) {
  FEXCore::Core::InternalThreadState* Thread = new FEXCore::Core::InternalThreadState {
    .CTX = this,
  };
  FEXCore::Allocator::VirtualName("FEXMem_ThreadState", Thread, sizeof(*Thread));

  // Copy over the new thread state to the new object
  if (NewThreadState) {
    memcpy(&Thread->CurrentFrame->State, NewThreadState, sizeof(FEXCore::Core::CPUState));
  }

  // Set up the thread manager state
  Thread->CurrentFrame->Thread = Thread;

  InitializeCompiler(Thread);
  InitializeThreadState(Thread);

  {
    std::lock_guard lk(ThreadListLock);
    ThreadList.emplace_back(Thread);
  }

  if (Config.BlockJITNaming() || Config.GlobalJITNaming() || Config.LibraryJITNaming()) {
    // Allocate a JIT symbol buffer only if enabled.
    Thread->SymbolBuffer = JITSymbols::AllocateBuffer();
  }

  return Thread;
}

void ContextImpl::DestroyThread(FEXCore::Core::InternalThreadState* Thread) {
  {
    std::lock_guard lk(ThreadListLock);
    auto It = std::find(ThreadList.begin(), ThreadList.end(), Thread);
    if (It != ThreadList.end()) {
      ThreadList.erase(It);
    }
  }
  FEXCore::Allocator::VirtualProtect(&Thread->InterruptFaultPage, sizeof(Thread->InterruptFaultPage),
                                     Allocator::ProtectOptions::Read | Allocator::ProtectOptions::Write);
  delete Thread;
}

// SeenCodeDrops of a parked thread whose caches lead to code that is gone. CodeDrops never gets there, so UnparkThread empties them.
static constexpr uint64_t STALE_CACHES = ~0ULL;

// Frees the memory of a call-return stack that has been deep. It is up to 1 MB, and a new thread rarely needs it.
// The stack grows down without gaps, so its entries at one depth tell whether it got there, and other threads don't pay for a system call.
// Calls without a known return address push zeros, so this looks at a few entries.
static void TrimCallRetStack(FEXCore::Core::InternalThreadState* Thread) {
  constexpr size_t MaxKept = 64 * 1024;
  constexpr size_t EntriesToCheck = 4;

  const auto Layout =
    FEXCore::Utils::ComputeCallRetStackLayoutFromBase(reinterpret_cast<uint64_t>(Thread->CallRetStackBase), Allocator::GetHostPageSize());
  const auto Entries = reinterpret_cast<const uint64_t*>(Layout.DefaultLocation - MaxKept);
  if (std::any_of(Entries, Entries + EntriesToCheck * 2, [](uint64_t Value) { return Value != 0; })) {
    Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  }
}

bool ContextImpl::ParkThread(FEXCore::Core::InternalThreadState* Thread) {
  // If the thread ended in a signal handler, it can still hold code buffers for the code that the signal interrupted.
  if (Thread->CurrentFrame->SignalHandlerRefCounter != 0 || !Thread->LookupCache->IsSmall()) {
    return false;
  }

  TrimCallRetStack(Thread);

  LookupCache::DeferredCacheCleanup CacheCleanup;
  {
    std::shared_lock lk(CodeInvalidationMutex);
    LookupCache::DeferredCleanupGuard CleanupGuard(*Thread->LookupCache, CacheCleanup);
    if (!Thread->LookupCache->GiveBackGrownL1(Thread)) {
      return false;
    }
    if (Thread->CPUBackend->ReleaseOldCodeBuffers(&CacheCleanup)) {
      Thread->CurrentFrame->SeenCodeDrops = STALE_CACHES;
    }

    // From here on RetireOldCodeBuffers moves it to the newest code buffer.
    std::lock_guard lk2(ThreadListLock);
    Thread->Parked = true;
  }

  // A signal that was deferred just before the thread ended may have left this protected.
  FEXCore::Allocator::VirtualProtect(&Thread->InterruptFaultPage, sizeof(Thread->InterruptFaultPage),
                                     Allocator::ProtectOptions::Read | Allocator::ProtectOptions::Write);
  return true;
}

void ContextImpl::ResetParkedThread(FEXCore::Core::InternalThreadState* Thread, const FEXCore::Core::CPUState& NewThreadState) {
  LOGMAN_THROW_A_FMT(Thread->Parked, "Only a parked thread can be reset");
  auto Frame = Thread->CurrentFrame;
  memcpy(&Frame->State, &NewThreadState, sizeof(FEXCore::Core::CPUState));
  InitializeThreadState(Thread);

  // The rest of what changes while a thread runs. Frame->Pointers is the same for all threads, except for the L2 cache, which stays.
  // UnparkThread needs SeenCodeDrops.
  Frame->ReturningStackLocation = 0;
  Frame->InSyscallInfo = 0;
  Frame->SynchronousFaultData = {};
  Frame->SignalHandlerRefCounter = 0;
  Frame->HasSeccompFilter = 0;
  Frame->AFPActive = 0;
  Frame->AvxHighDirtyMask = 0xFFFF;
#ifdef _WIN32
  Frame->SuspendDoorbell = 0;
#else
  Frame->SUDMode = 0;
  Frame->SUDOffset = 0;
  Frame->SUDLength = 0;
#endif
  Frame->L1VictimOffset = 0;
  Thread->ExclusiveStore = {};
}

void ContextImpl::UnparkThread(FEXCore::Core::InternalThreadState* Thread) {
  {
    std::lock_guard lk(ThreadListLock);
    Thread->Parked = false;
  }

  // The old thread can have been in dropped code when it ended, so its caches can lead there again. The caches of a new thread never do.
  SerializeThread(Thread, Thread->CurrentFrame->SeenCodeDrops);
}

#ifndef _WIN32
void ContextImpl::UnlockAfterFork(FEXCore::Core::InternalThreadState* LiveThread, bool Child) {
  Allocator::UnlockAfterFork(LiveThread, Child);

  // The child needs these to free the other threads
  CPUBackendAllocator.UnlockAfterFork(Child);
  FrontendAllocator.UnlockAfterFork(Child);
  OpDispatcherAllocator.UnlockAfterFork(Child);
  SharedCodeBufferManager::UnlockAfterFork(Child);

  Profiler::PostForkAction(Child);
  if (Child) {
    // A child is a process of its own, and mostly a short one.
    NumCountedUnits.store(0, std::memory_order_relaxed);
    if (CodeMapWriter) {
      CodeMapWriter->ResetAfterFork();
    }

    CodeInvalidationMutex.StealAndDropActiveLocks();
    if (Config.StrictInProcessSplitLocks) {
      StrictSplitLockMutex = 0;
    }
    // Only the forking thread survives in the child: not the thread of CodeBufferRetirer either, so it can't be joined.
    CodeBufferRetirerLock.StealAndDropActiveLocks();
    RetireLock.StealAndDropActiveLocks();
    if (!UnseveredBuffers.empty()) {
      // The child has to go on where that thread was.
      RetirePending.store(true, std::memory_order_relaxed);
    }
    (void)CodeBufferRetirer.release();
    CustomIRMutex.StealAndDropActiveLocks();
    ThreadListLock.StealAndDropActiveLocks();
    for (auto* Thread : ThreadList) {
      Thread->CPUBackend->FreePatchedBlockAfterFork();
    }
    std::erase_if(ThreadList, [LiveThread](const auto* Thread) { return Thread != LiveThread && !Thread->Parked; });
  } else {
    CustomIRMutex.unlock();
    ThreadListLock.unlock();
    CodeInvalidationMutex.unlock();
    if (Config.StrictInProcessSplitLocks) {
      FEXCore::Utils::SpinWaitLock::unlock(&StrictSplitLockMutex);
    }
  }
}

void ContextImpl::PauseBeforeFork() {
  DiskCache.PauseBeforeFork();
}

void ContextImpl::ResumeAfterFork(bool Child) {
  DiskCache.ResumeAfterFork(Child);
}

bool ContextImpl::PrepareForRightsChange() {
  FEXCore::ScopedSignalMasker Masker {~0ULL};
  fextl::unique_ptr<WorkQueueThread> Retirer;
  {
    std::scoped_lock lk {CodeBufferRetirerLock};
    Retirer = std::move(CodeBufferRetirer);
  }
  const bool RetirerEnded = Retirer != nullptr;
  // Not under the lock: its work needs CodeInvalidationMutex, and a thread that holds this can be waiting for the lock.
  Retirer.reset();
  return RetirerEnded;
}

void ContextImpl::LockBeforeFork(FEXCore::Core::InternalThreadState* Thread) {
  CodeInvalidationMutex.lock();
  ThreadListLock.lock();
  // A thunk that links a guest function holds this without CodeInvalidationMutex.
  CustomIRMutex.lock();
  // Threads that start or end hold these without CodeInvalidationMutex. They may allocate meanwhile, so lock the allocator last.
  SharedCodeBufferManager::LockBeforeFork();
  OpDispatcherAllocator.LockBeforeFork();
  FrontendAllocator.LockBeforeFork();
  CPUBackendAllocator.LockBeforeFork();
  Allocator::LockBeforeFork(Thread);
  if (Config.StrictInProcessSplitLocks) {
    FEXCore::Utils::SpinWaitLock::lock(&StrictSplitLockMutex);
  }
}
#endif

void ContextImpl::UpdateSingleCodeBufferCacheLocked() {
  GuestToHostMap* OnlyCache = nullptr;
  if (CodeBufferList.size() == 1) {
    if (auto Only = CodeBufferList[0].lock()) {
      OnlyCache = Only->LookupCache.get();
    }
  }
  SingleCodeBufferLookupCache.store(OnlyCache, std::memory_order_release);
}

void ContextImpl::OnCodeBufferAllocated(const fextl::shared_ptr<CPU::CodeBuffer>& Buffer) {
  if (Config.GlobalJITNaming()) {
    Symbols.RegisterJITSpace(Buffer->GetBufferBase(), Buffer->UsableSize());
  }

  {
    std::scoped_lock lk {CodeBufferListLock};
    CodeBufferList.emplace_back(Buffer);
    SingleCodeBufferLookupCache.store(CodeBufferList.size() == 1 ? Buffer->LookupCache.get() : nullptr, std::memory_order_release);
  }
}

void ContextImpl::ClearCodeCache(FEXCore::Core::InternalThreadState* Thread, bool NewCodeBuffer) {
  FEXCORE_PROFILE_INSTANT("ClearCodeCache");

  if (NewCodeBuffer) {
    // A full buffer rotates to a new generation with the same hot SMC tracker.
    Thread->CPUBackend->ClearCache();
  } else {
    // An explicit reset clears the shared hot SMC tracker in GuestToHostMap::ClearCache.
    auto lk = Thread->LookupCache->AcquireWriteLock();
    Thread->LookupCache->ClearCache(lk);
  }
  Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
}

static void IRDumper(FEXCore::Core::InternalThreadState* Thread, IR::IREmitter* IREmitter, uint64_t GuestRIP) {
  FEXCore::File::File FD = FEXCore::File::File::GetStdERR();
  fextl::ostringstream out;
  auto NewIR = IREmitter->ViewIR();
  FEXCore::IR::Dump(&out, &NewIR);
  fextl::fmt::print(FD, "IR-ShouldDump-{} 0x{:x}:\n{}\n@@@@@\n", NewIR.PostRA() ? "post" : "pre", GuestRIP, out.str());
}

bool ContextImpl::CheckIfBlockIsCacheable(FEXCore::Core::InternalThreadState& Thread, uint64_t GuestRIP, uint64_t MaxInst) {
  return Thread.FrontendDecoder->CheckIfCacheable(Thread, reinterpret_cast<const uint8_t*>(GuestRIP), GuestRIP, MaxInst);
}

ContextImpl::GenerateIRResult ContextImpl::GenerateIR(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, bool ExtendedDebugInfo,
                                                      uint64_t MaxInst, bool* OutHasInlineSMC) {
  FEXCORE_PROFILE_SCOPED("GenerateIR");
  if (OutHasInlineSMC) {
    *OutHasInlineSMC = false;
  }

  Thread->OpDispatcher->ResetWorkingList();

  uint64_t TotalInstructions {0};
  uint64_t TotalInstructionsLength {0};

  bool HasCustomIR {};

  const auto Kind = Thread->FrontendDecoder->GetUnitKind();
  const bool Counted = Kind == Frontend::Decoder::UnitKind::Counted;
  Thread->OpDispatcher->SetMultiblock(Config.Multiblock && !Counted);

  const bool WantsDiskCachePatching = !Counted && DiskCache.CanHaveBlock(Thread->FrontendDecoder->IsCurrentBlockFileBacked());

  if (HasCustomIRHandlers.load(std::memory_order_relaxed)) {
    std::shared_lock lk(CustomIRMutex);
    auto Handler = CustomIRHandlers.find(GuestRIP);
    if (Handler != CustomIRHandlers.end()) {
      TotalInstructions = 1;
      TotalInstructionsLength = 1;
      Handler->second.Handler(GuestRIP, Thread->OpDispatcher.get());
      HasCustomIR = true;
    }
  }

  fextl::vector<ValidateSpan> ValidateSpans;
  bool HasLiveSMCCandidate = false;
  bool UsedLiveSMC = false;
  bool HasInlineSMC = Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL;
  if (!HasCustomIR) {
    const auto* GuestCode = reinterpret_cast<const uint8_t*>(GuestRIP);

    for (int Attempt = 0; Attempt < 2; ++Attempt) {
      bool RetryWithoutTinyLeafInline {false};

      Thread->FrontendDecoder->DecodeLoop(GuestCode);

      const auto* BlockInfo = Thread->FrontendDecoder->GetDecodedBlockInfo();
      const auto& CodeBlocks = BlockInfo->Blocks;

      // Everything from here on relies on the unit starting with the block at GuestRIP. If that is missing, there must be no code instead
      // of code made from something that isn't there.
      if (CodeBlocks.empty() || CodeBlocks.front().Entry != GuestRIP) [[unlikely]] {
        LogMan::Msg::EFmt("The unit for {:#x} has no block at its start", GuestRIP);
        Thread->FrontendDecoder->DelayedDisownBuffer();
        Thread->OpDispatcher->DelayedDisownBuffer();
        return {std::nullopt, 0, 0, 0, 0, false, {}, false, false, false};
      }

      // Track inline ValidateCode spans only for single-entry, single-page inline-SMC units.
      bool CanTrackValidateSpans = !Counted && CodeBlocks.size() == 1 && BlockInfo->EntryPoints.size() == 1 &&
                                   *BlockInfo->EntryPoints.begin() == GuestRIP && BlockInfo->CodePages.size() == 1 &&
                                   (Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || CodeBlocks.front().ForceFullSMCDetection);
      std::array<const IR::IROp_ValidateCode*, GuestToHostMap::MAX_SMC_VARIANT_SPANS> ValidateCheckOps {};
      size_t ValidateCheckOpCount {};

      auto* OpDisp = Thread->OpDispatcher.get();
      OpDisp->BeginFunction(GuestRIP, &CodeBlocks, BlockInfo->TotalInstructionCount, BlockInfo->Is64BitMode,
                            AreMonoHacksActive() && MonoBackpatcherBlock.load(std::memory_order_relaxed) == GuestRIP, Counted);

      const auto GPRSize = OpDisp->GetGPROpSize();
      const bool FullSMCChecks = Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL;
      HasInlineSMC = FullSMCChecks;
      const bool HasInlinedLeaves = !BlockInfo->InlinedLeaves.empty();
      const uint64_t LastFoldedBranch = BlockInfo->LastFoldedBranch;
      const bool HardwareTSO = SupportsHardwareTSO;
      const bool HasForceTSOValidRanges = !HardwareTSO && !ForceTSOValidRanges.Empty();
      IR::ForceTSOMode CurrentForceTSO = IR::ForceTSOMode::NoOverride;
      OpDisp->SetForceTSO(IR::ForceTSOMode::NoOverride);

#ifdef ZYDIS_DISASSEMBLER
      const bool X86Disassemble = FEXCore::Config::Get_X86DISASSEMBLE();
      const auto ZydisMachineMode = Config.Is64BitMode ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
      if (X86Disassemble) {
        const uint64_t DecodedMin = Thread->FrontendDecoder->DecodedMinAddress;
        const uint64_t DecodedMax = Thread->FrontendDecoder->DecodedMaxAddress;
        LogMan::Msg::IFmt("Guest x86 Begin (RIP={:#x}, {:#x}-{:#x})", GuestRIP, DecodedMin, DecodedMax);
      }
#endif

      for (size_t j = 0; j < CodeBlocks.size() && !RetryWithoutTinyLeafInline; ++j) {
        const auto& Block = CodeBlocks[j];

        // Dispatch failures and invalid instructions terminate only the decoded
        // block that contains them. Other block targets in the same multiblock
        // compilation unit are independent entry paths.
        bool HadDispatchError {false};
        bool HadInvalidInst {false};

#ifdef ZYDIS_DISASSEMBLER
        if (X86Disassemble && CodeBlocks.size() > 1) {
          LogMan::Msg::IFmt("  Block {} Entry={:#x} NumInsts={}", j, Block.Entry, Block.NumInstructions);
        }
#endif

        bool BlockInForceTSOValidRange = false;
        auto InstForceTSOIt = ForceTSOInstructions.end();
        if (HasForceTSOValidRanges && ForceTSOValidRanges.Contains({Block.Entry, Block.Entry + Block.Size})) [[unlikely]] {
          BlockInForceTSOValidRange = true;
          if (auto It = ForceTSOInstructions.lower_bound(Block.Entry); It != ForceTSOInstructions.end() && *It < Block.Entry + Block.Size) {
            InstForceTSOIt = It;
          }
        }

        // Set the block entry point
        OpDisp->SetNewBlockIfChanged(Block.Entry);

        // Reset any block-specific state
        OpDisp->StartNewBlock();
        OpDisp->SetGuestBlock({Block.DecodedInstructions, Block.NumInstructions});

        const FEXCore::Frontend::Decoder::SwitchJumpTable* BlockSwitchTable = nullptr;
        if (Block.NumInstructions != 0 && !BlockInfo->SwitchTables.empty()) [[unlikely]] {
          if (auto SwitchIt = BlockInfo->SwitchTables.find(Block.DecodedInstructions[Block.NumInstructions - 1].PC);
              SwitchIt != BlockInfo->SwitchTables.end()) {
            BlockSwitchTable = &SwitchIt->second;
          }
        }
        OpDisp->SetBlockSwitchTable(BlockSwitchTable);

        uint64_t BlockDevirtPC = 0;
        uint64_t BlockDevirtTarget = 0;
        if (Block.NumInstructions != 0 && !BlockInfo->DevirtualizedBranches.empty()) [[unlikely]] {
          const uint64_t LastPC = Block.DecodedInstructions[Block.NumInstructions - 1].PC;
          if (auto DevirtIt = BlockInfo->DevirtualizedBranches.find(LastPC); DevirtIt != BlockInfo->DevirtualizedBranches.end()) {
            BlockDevirtPC = LastPC;
            BlockDevirtTarget = DevirtIt->second;
            OpDisp->SetBlockDevirtualizedBranch(BlockDevirtPC, BlockDevirtTarget);
          } else {
            OpDisp->ClearBlockDevirtualizedBranch();
          }
        } else {
          OpDisp->ClearBlockDevirtualizedBranch();
        }

        const uint64_t InstsInBlock = Block.NumInstructions;
        if (InstsInBlock == 0) [[unlikely]] {
          // Special case for an empty instruction block.
          OpDisp->ExitFunction(OpDisp->_InlineEntrypointOffset(GPRSize, Block.Entry - GuestRIP));
          continue;
        }

        // Inline SMC checks: a page that keeps faulting on writes to its code stays writable and its code checks itself instead.
        // Checking every instruction before it runs costs a CRC and an exit path per instruction, which made such code about 30
        // times its normal size. Here one check covers a range of instructions: from the start of the block or the instruction
        // after one that can change code, up to and including the next one that can. That is an instruction that can write guest
        // memory, or a fence. So this thread's own changes are seen before the next instruction runs, as before, and other threads'
        // changes at the next range. Serializing instructions end the block, so there is always a new range behind them.
        // The range grows as instructions are dispatched, so its check is patched with the size and CRC as it goes.
        IR::IROp_ValidateCode* InlineCheck {};
        const bool CheckInstruction = FullSMCChecks || Block.ForceFullSMCDetection;
        HasInlineSMC |= Block.ForceFullSMCDetection;
        const auto* DecodedInsts = Block.DecodedInstructions;
        const uint64_t BlockEntry = Block.Entry;
        const size_t LastInstIdx = InstsInBlock - 1;

        uint64_t BlockInstructionsLength {};
        for (size_t i = 0; i < InstsInBlock; ++i) {
          const uint64_t InstAddress = BlockEntry + BlockInstructionsLength;
          const FEXCore::X86Tables::DecodedInst* DecodedInfo = &DecodedInsts[i];
          const FEXCore::X86Tables::X86InstInfo* TableInfo = DecodedInfo->TableInfo;

#ifdef ZYDIS_DISASSEMBLER
          if (X86Disassemble) [[unlikely]] {
            const uint8_t* InstBytes = reinterpret_cast<const uint8_t*>(InstAddress);
            ZydisDisassembledInstruction ZydisInst;
            if (ZYAN_SUCCESS(ZydisDisassembleIntel(ZydisMachineMode, InstAddress, InstBytes, DecodedInfo->InstSize, &ZydisInst))) {
              LogMan::Msg::IFmt("    {:#x}: {}", InstAddress, ZydisInst.text);
            } else {
              LogMan::Msg::IFmt("    {:#x}: (decode failed, {} bytes)", InstAddress, DecodedInfo->InstSize);
            }
          }
#endif

          // Do a partial register cache flush before every instruction. This
          // prevents cross-instruction static register caching, while allowing
          // context load/stores to be optimized within a block. Theoretically,
          // this flush is not required for correctness, all mandatory flushes are
          // included in instruction-specific handlers. Instead, this is a blunt
          // heuristic to make the register cache less aggressive, as the current
          // RA generates bad code in common cases with tied registers otherwise.
          //
          // However, it makes our exception handling behaviour more predictable.
          // It is potentially correctness bearing in that sense, but that is a
          // side effect here and (if that behaviour is required) we should handle
          // that more explicitly later.
          // Pending APFLG PF/AF may stay out of NZCV across an instruction that
          // cannot fault or leave the block; anything else sees them in NZCV.
          const bool SideEffects = OpDisp->CanHaveSideEffects(TableInfo, DecodedInfo);
          if (!CheckInstruction) [[likely]] {
            OpDisp->FlushRegisterCachePerInst(!SideEffects);
            OpDisp->StartGuestInstruction(InstAddress - GuestRIP, ExtendedDebugInfo || SideEffects, InstAddress <= LastFoldedBranch);
          } else {
            const uint8_t ValidateSize = DecodedInfo->ValidateSize;
            const bool LiveField = DecodedInfo->Flags & X86Tables::DecodeFlags::FLAG_LIVE_SMC;
            if (LiveField) {
              // A check emitted for an earlier instruction would precede this field's acquire.
              InlineCheck = nullptr;
            }
            const bool NewCheck = ValidateSize != 0 && !InlineCheck;
            if (NewCheck) {
              OpDisp->StoreStateForCodeCheck();
            } else {
              OpDisp->FlushRegisterCachePerInst(!SideEffects);
            }

            OpDisp->StartGuestInstruction(InstAddress - GuestRIP, ExtendedDebugInfo || SideEffects || NewCheck,
                                          InstAddress <= LastFoldedBranch);

            auto ExistingCodePtr = reinterpret_cast<uint8_t*>(InstAddress);
            if (ValidateSize != 0 && InlineCheck) {
              // Covered by the open range
              InlineCheck->CRC = FEXCore::Utils::crc32_append(
                InlineCheck->CRC, FEXCore::Frontend::Decoder::InstructionCRC(*DecodedInfo, ExistingCodePtr), ValidateSize);
              InlineCheck->CodeLength += ValidateSize;
            } else if (NewCheck) {
              if (LiveField) {
                OpDisp->LoadLiveSMCField(DecodedInfo);
              }
              const uint32_t CRC = FEXCore::Frontend::Decoder::InstructionCRC(*DecodedInfo, ExistingCodePtr);
              IR::Ref PatchableCRC = OpDisp->Invalid();
              if (!Block.ForceFullSMCDetection && WantsDiskCachePatching) {
                PatchableCRC = OpDisp->_PatchableGuestCRC(IR::OpSize::i64Bit, CRC, (int64_t)ExistingCodePtr, ValidateSize);
              }
              auto Check = OpDisp->_ValidateCode(InstAddress - GuestRIP, ValidateSize, CRC, PatchableCRC);
              if (Block.ForceFullSMCDetection) {
                InlineCheck = Check.first;
                if (CanTrackValidateSpans) {
                  if (ValidateCheckOpCount < ValidateCheckOps.size()) {
                    ValidateCheckOps[ValidateCheckOpCount++] = Check.first;
                  } else {
                    CanTrackValidateSpans = false;
                    ValidateCheckOpCount = 0;
                  }
                }
              }
            }
          }

          if (TableInfo && TableInfo->OpcodeDispatcher.OpDispatch) [[likely]] {
            bool HandledInlinedLeaf = false;
            if (HasInlinedLeaves && DecodedInfo->OP == 0xE8 && (TableInfo->Flags & X86Tables::InstFlags::FLAGS_CALL)) [[unlikely]] {
              if (auto LeafIt = BlockInfo->InlinedLeaves.find(InstAddress); LeafIt != BlockInfo->InlinedLeaves.end()) {
                HandledInlinedLeaf = true;
                OpDisp->MarkCurrentBlockHasInlinedCall();
                const auto& Leaf = LeafIt->second;
                const bool NeedsPushPop = Leaf.HasMemoryAccess || Leaf.HasMemoryWrite || Leaf.UsesRSP;
                const bool NeedsMultiBlockIR = Leaf.NumBlocks > 1 || Leaf.NeedsReturnAddrCheck;

                if (NeedsPushPop) {
                  // Preserve exact architectural guest RSP and [RSP] = NextRIP before executing any
                  // memory access or RSP-reading instruction so SEH/VEH/SIGSEGV unwinding and stack
                  // accesses observe exact callee state.
                  OpDisp->EmitInlinedLeafPushReturn(DecodedInfo);
                } else {
                  // Preserve architectural x86 CALL return-address write to [RSP - 8] without
                  // adjusting RSP twice; a fault on [RSP - 8] attributes to the CALL RIP.
                  OpDisp->EmitInlinedLeafWriteReturn(DecodedInfo);
                }
                OpDisp->FinishNonLastOp();

                auto EmitLeafBodyInstructions = [&](uint32_t StartIdx, uint8_t Count) -> bool {
                  for (uint8_t k = 0; k < Count; ++k) {
                    const auto* LeafInst = &BlockInfo->InlinedLeafInstructions[StartIdx + k];
                    const auto* LeafTableInfo = LeafInst->TableInfo;
                    const bool LeafSideEffects = NeedsPushPop || OpDisp->CanHaveSideEffects(LeafTableInfo, LeafInst);
                    const bool LeafLeaveAtOnce = Leaf.HasMemoryWrite || LeafInst->PC <= LastFoldedBranch;
                    OpDisp->FlushRegisterCachePerInst(!LeafSideEffects);
                    OpDisp->StartGuestInstruction(LeafInst->PC - GuestRIP, ExtendedDebugInfo || LeafSideEffects, LeafLeaveAtOnce);

                    OpDisp->ResetPerInstructionFlags();

                    if (!HardwareTSO) {
                      IR::ForceTSOMode LeafForceTSO = IR::ForceTSOMode::NoOverride;
                      if (HasForceTSOValidRanges && ForceTSOValidRanges.Contains({LeafInst->PC, LeafInst->PC + LeafInst->InstSize})) {
                        LeafForceTSO =
                          ForceTSOInstructions.contains(LeafInst->PC) ? IR::ForceTSOMode::ForceEnabled : IR::ForceTSOMode::ForceDisabled;
                      } else if (LeafInst->Flags & X86Tables::DecodeFlags::FLAG_FORCE_TSO) {
                        LeafForceTSO = IR::ForceTSOMode::ForceEnabled;
                      }
                      if (LeafForceTSO != CurrentForceTSO) [[unlikely]] {
                        CurrentForceTSO = LeafForceTSO;
                        OpDisp->SetForceTSO(LeafForceTSO);
                      }
                    }

                    std::invoke(LeafTableInfo->OpcodeDispatcher.OpDispatch, OpDisp, LeafInst);
                    if (OpDisp->HadDecodeFailure()) {
                      RetryWithoutTinyLeafInline = true;
                      return false;
                    }
                    ++TotalInstructions;
                    OpDisp->FinishNonLastOp();
                  }
                  return true;
                };

                if (!NeedsMultiBlockIR) {
                  if (!EmitLeafBodyInstructions(Leaf.BodyStartIndex, Leaf.NumBodyInstructions)) {
                    // Abort this compile pass without committing partial leaf IR or Push(NextRIP)
                    // and re-compile cleanly with tiny-leaf inlining disabled.
                    break;
                  }

                  if (NeedsPushPop) {
                    // No memory write could alias [RSP], so [RSP] still holds NextRIP.
                    OpDisp->EmitInlinedLeafPopReturn();
                  }
                } else {
                  std::array<IR::Ref, FEXCore::Frontend::Decoder::MAX_INLINED_LEAF_BLOCKS> LeafIRBlocks {};
                  LeafIRBlocks[0] = OpDisp->GetCurrentBlock();
                  IR::Ref PrevIRBlock = LeafIRBlocks[0];
                  for (uint8_t b = 1; b < Leaf.NumBlocks; ++b) {
                    LeafIRBlocks[b] = OpDisp->CreateNewCodeBlockAfter(PrevIRBlock);
                    PrevIRBlock = LeafIRBlocks[b];
                  }
                  IR::Ref ContinueBlock = OpDisp->CreateNewCodeBlockAfter(PrevIRBlock);

                  for (uint8_t b = 0; b < Leaf.NumBlocks; ++b) {
                    const auto& LeafBlock = BlockInfo->InlinedLeafBlocks[Leaf.BlockStartIndex + b];
                    if (b > 0) {
                      OpDisp->SetCurrentCodeBlock(LeafIRBlocks[b]);
                      OpDisp->StartNewBlock();
                    }

                    if (!EmitLeafBodyInstructions(LeafBlock.BodyStartIndex, LeafBlock.NumBodyInstructions)) {
                      break;
                    }

                    switch (LeafBlock.Term) {
                    case FEXCore::Frontend::Decoder::InlinedLeafTerm::Ret:
                      if (Leaf.NeedsReturnAddrCheck) {
                        OpDisp->EmitInlinedLeafVerifiedPopReturn(
                          DecodedInfo, static_cast<int64_t>(LeafBlock.TermInst.PC - GuestRIP), ContinueBlock);
                      } else {
                        OpDisp->EmitInlinedLeafJump(ContinueBlock);
                      }
                      break;
                    case FEXCore::Frontend::Decoder::InlinedLeafTerm::CondJump: {
                      const auto* TermInst = &LeafBlock.TermInst;
                      const bool TermLeaveAtOnce = Leaf.HasMemoryWrite || TermInst->PC <= LastFoldedBranch;
                      OpDisp->FlushRegisterCachePerInst(false);
                      OpDisp->StartGuestInstruction(TermInst->PC - GuestRIP, true, TermLeaveAtOnce);
                      OpDisp->ResetPerInstructionFlags();
                      OpDisp->EmitInlinedLeafCondJump(TermInst, LeafIRBlocks[LeafBlock.TrueBlockIndex],
                                                      LeafIRBlocks[LeafBlock.FalseBlockIndex]);
                      ++TotalInstructions;
                      break;
                    }
                    case FEXCore::Frontend::Decoder::InlinedLeafTerm::Jump:
                      ++TotalInstructions;
                      [[fallthrough]];
                    case FEXCore::Frontend::Decoder::InlinedLeafTerm::Fallthrough:
                      OpDisp->EmitInlinedLeafJump(LeafIRBlocks[LeafBlock.TrueBlockIndex]);
                      break;
                    }
                  }

                  if (RetryWithoutTinyLeafInline) {
                    break;
                  }

                  OpDisp->SetCurrentCodeBlock(ContinueBlock);
                  OpDisp->StartNewBlock();
                  if (BlockSwitchTable && BlockSwitchTable->LoadPC > InstAddress) {
                    OpDisp->SetBlockSwitchTable(BlockSwitchTable);
                  }
                  if (BlockDevirtTarget != 0) {
                    OpDisp->SetBlockDevirtualizedBranch(BlockDevirtPC, BlockDevirtTarget);
                  }
                  if (NeedsPushPop) {
                    OpDisp->EmitInlinedLeafPopReturn();
                  }
                }

                BlockInstructionsLength += DecodedInfo->InstSize;
                TotalInstructionsLength += DecodedInfo->InstSize;
                ++TotalInstructions;

                // Every inlined leaf writes at least [RSP - 8] and multi-block leaves advance to a
                // new IR block, so close any open inline SMC validation range before continuing.
                InlineCheck = nullptr;

                if (BlockInForceTSOValidRange) {
                  InstForceTSOIt = std::find_if(InstForceTSOIt, ForceTSOInstructions.end(),
                                                [&](auto Val) { return Val >= BlockEntry + BlockInstructionsLength; });
                }
              }
            }

            if (!HandledInlinedLeaf) [[likely]] {
              auto Fn = TableInfo->OpcodeDispatcher.OpDispatch;
              OpDisp->ResetPerInstructionFlags();
              if (!HardwareTSO) {
                IR::ForceTSOMode ForceTSO = IR::ForceTSOMode::NoOverride;
                if (BlockInForceTSOValidRange) [[unlikely]] {
                  if (InstForceTSOIt != ForceTSOInstructions.end() && *InstForceTSOIt == InstAddress) {
                    ForceTSO = IR::ForceTSOMode::ForceEnabled;
                  } else {
                    ForceTSO = IR::ForceTSOMode::ForceDisabled;
                  }
                } else if (DecodedInfo->Flags & X86Tables::DecodeFlags::FLAG_FORCE_TSO) [[unlikely]] {
                  ForceTSO = IR::ForceTSOMode::ForceEnabled;
                }
                if (ForceTSO != CurrentForceTSO) [[unlikely]] {
                  CurrentForceTSO = ForceTSO;
                  OpDisp->SetForceTSO(ForceTSO);
                }
              }

              if (BlockSwitchTable && InstAddress == BlockSwitchTable->LoadPC) [[unlikely]] {
                OpDisp->CaptureSwitchOperands();
              }

              std::invoke(Fn, OpDisp, DecodedInfo);
              const bool IsLocked = (DecodedInfo->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK) != 0;
              if (!OpDisp->HadDecodeFailure() && OpDisp->HasHandledLock() == IsLocked) [[likely]] {
                const uint8_t InstSize = DecodedInfo->InstSize;
                BlockInstructionsLength += InstSize;
                TotalInstructionsLength += InstSize;
                ++TotalInstructions;

                // The instructions after one that can change code need a check of their own, as do the ones after bytes that were not
                // all checked.
                if (InlineCheck && (OpDisp->CodeMayHaveChanged() || DecodedInfo->ValidateSize != InstSize)) [[unlikely]] {
                  InlineCheck = nullptr;
                }

                if (BlockInForceTSOValidRange) [[unlikely]] {
                  // Walk InstForceTSOIt forward past the handled instruction
                  InstForceTSOIt = std::find_if(InstForceTSOIt, ForceTSOInstructions.end(),
                                                [&](auto Val) { return Val >= BlockEntry + BlockInstructionsLength; });
                }

                if (i != LastInstIdx) [[likely]] {
                  OpDisp->FinishNonLastOp();
                  continue;
                }
              } else {
                if (!OpDisp->HadDecodeFailure()) {
                  LogMan::Msg::EFmt("Missing LOCK HANDLER at 0x{:x}{{'{}'}}", InstAddress, TableInfo->Name ?: "UND");
                  const uint8_t InstSize = DecodedInfo->InstSize;
                  BlockInstructionsLength += InstSize;
                  TotalInstructionsLength += InstSize;
                  ++TotalInstructions;
                }
                HadDispatchError = true;
              }
            }
          } else {
            // Invalid instruction
            if (!BlockInstructionsLength) {
              // SMC can modify block contents and patch invalid instructions to valid ones inline.
              // End blocks upon encountering them and only emit an invalid opcode exception if there are no prior instructions in the block (that could have modified it to be valid).

              if (TableInfo) {
                LogMan::Msg::EFmt("Invalid or Unknown instruction: {} 0x{:x}", TableInfo->Name ?: "UND", BlockEntry - GuestRIP);
              }

              if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_0 ||
                  Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_1 ||
                  Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_2 ||
                  Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_3) {
                OpDisp->BreakpointOp(DecodedInfo, FEXCore::ToUnderlying(Block.BlockStatus) -
                                                    FEXCore::ToUnderlying(Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_0));
              } else if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::INVALID_INST ||
                         Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BAD_RELOCATION) {
                OpDisp->InvalidOp(DecodedInfo);
              } else if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::UNIMPLEMENTED_INST) {
                OpDisp->UnimplementedOp(DecodedInfo);
              } else {
                OpDisp->NoExecOrPartialOp(DecodedInfo);
              }
            }

            HadInvalidInst = true;
          }

          const bool NeedsBlockEnd = (HadDispatchError && TotalInstructions > 0) ||
                                     (OpDisp->NeedsBlockEnder() && i == LastInstIdx) || HadInvalidInst;

          // If we had a dispatch error then leave early
          if (HadDispatchError && TotalInstructions == 0) {
            // Couldn't handle any instruction in op dispatcher
            Thread->FrontendDecoder->DelayedDisownBuffer();
            OpDisp->DelayedDisownBuffer();
            return {std::nullopt, 0, 0, 0, 0, false, {}, false, false, false};
          }

          if (NeedsBlockEnd) {
            // We had some instructions. Early exit
            OpDisp->ExitFunction(OpDisp->_InlineEntrypointOffset(GPRSize, BlockEntry + BlockInstructionsLength - GuestRIP));
            break;
          }

          if (OpDisp->FinishOp(DecodedInfo->PC + DecodedInfo->InstSize, i == LastInstIdx)) {
            break;
          }
        }
      }

      if (RetryWithoutTinyLeafInline) {
        const bool Protect = Thread->FrontendDecoder->IsProtectingCodePages();
        const bool FileBacked = Thread->FrontendDecoder->IsCurrentBlockFileBacked();
        const auto SecondEntry = Thread->FrontendDecoder->GetSecondEntry();
        Thread->FrontendDecoder->DelayedDisownBuffer();
        Thread->OpDispatcher->DelayedDisownBuffer();
        Thread->OpDispatcher->ResetWorkingList();
        TotalInstructions = 0;
        TotalInstructionsLength = 0;
        Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, MaxInst, Protect, FileBacked, Kind, SecondEntry);
        Thread->FrontendDecoder->SetAllowTinyLeafInlining(false);
        continue;
      }

#ifdef ZYDIS_DISASSEMBLER
      if (X86Disassemble) {
        LogMan::Msg::IFmt("Guest x86 End");
      }
#endif

      Thread->OpDispatcher->Finalize();
      if (CanTrackValidateSpans && ValidateCheckOpCount != 0) {
        ValidateSpans.reserve(ValidateCheckOpCount);
        for (size_t Idx = 0; Idx < ValidateCheckOpCount; ++Idx) {
          const auto* CheckOp = ValidateCheckOps[Idx];
          ValidateSpans.push_back({static_cast<uint64_t>(CheckOp->GuestEntryOffset), CheckOp->CodeLength, CheckOp->CRC});
        }
      }
      HasLiveSMCCandidate = BlockInfo->HasLiveSMCCandidate;
      UsedLiveSMC = BlockInfo->UsedLiveSMC;
      break;
    }
  }

  Thread->FrontendDecoder->DelayedDisownBuffer();

  IR::IREmitter* IREmitter = Thread->OpDispatcher.get();

  auto ShouldDump = Thread->OpDispatcher->ShouldDumpIR();
  // Debug
  if (ShouldDump) {
    IRDumper(Thread, IREmitter, GuestRIP);
  }

  // Run the passmanager over the IR from the dispatcher
  bool HasCrossImageROPage = false;
  if (!HasCustomIR && !Counted && SyscallHandler != nullptr) {
    struct ROQueryCtx {
      HLE::SyscallHandler* Handler;
      FEXCore::Core::InternalThreadState* Thread;
    } ROCtx {SyscallHandler, Thread};
    fextl::vector<uint64_t> ROCodePages;
    const IR::LoopInvariantReadOnlyQuery ROQuery {
      .IsRangeReadOnly = [](void* UserData, uint64_t Address, uint64_t Size, uint64_t GuestEntry, bool* SameImageSection) -> bool {
        auto* Ctx = static_cast<ROQueryCtx*>(UserData);
        return Ctx->Handler->IsGuestRangeReadOnly(Ctx->Thread, Address, Size, GuestEntry, SameImageSection);
      },
      .UserData = &ROCtx,
      .GuestEntry = GuestRIP,
      .OutROCodePages = &ROCodePages,
      .OutHasCrossImageROPage = &HasCrossImageROPage,
    };
    Thread->PassManager->Run(IREmitter, Counted, &ROQuery);
    if (!ROCodePages.empty()) {
      for (const uint64_t Page : ROCodePages) {
        Thread->FrontendDecoder->RecordReadOnlyDataPage(Page);
      }
      if (HasCrossImageROPage) {
        Thread->FrontendDecoder->MarkNonDiskCacheable();
      }
    }
  } else {
    Thread->PassManager->Run(IREmitter, Counted);
  }

  // Debug
  if (ShouldDump) {
    IRDumper(Thread, IREmitter, GuestRIP);
  }

  if (OutHasInlineSMC) {
    *OutHasInlineSMC = HasInlineSMC;
  }
  return {
    .IRView = IREmitter->ViewIR(),
    .TotalInstructions = TotalInstructions,
    .TotalInstructionsLength = TotalInstructionsLength,
    .StartAddr = Thread->FrontendDecoder->DecodedMinAddress,
    .Length = Thread->FrontendDecoder->DecodedMaxAddress - Thread->FrontendDecoder->DecodedMinAddress,
    .NeedsAddGuestCodeRanges = !HasCustomIR,
    .ValidateSpans = std::move(ValidateSpans),
    .HasLiveSMCCandidate = HasLiveSMCCandidate,
    .UsedLiveSMC = UsedLiveSMC,
    .HasCrossImageROPage = HasCrossImageROPage,
  };
}

ContextImpl::CompileCodeResult
ContextImpl::CompileCode(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst, bool* OutHasInlineSMC) {
  if (OutHasInlineSMC) {
    *OutHasInlineSMC = false;
  }
  if (SourcecodeResolver && Config.GDBSymbols()) {
    auto MappedSection = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
    if (MappedSection) {
      MappedSection->FileInfo.SourcecodeMap =
        SourcecodeResolver->GenerateMap(MappedSection->FileInfo.Filename, CodeMap::GetBaseFilename(MappedSection->FileInfo, false));
    }
  }

  // Generate IR + Meta Info
  bool HasInlineSMC = false;
  auto [IRView, TotalInstructions, TotalInstructionsLength, StartAddr, Length, NeedsAddGuestCodeRanges, ValidateSpans, HasLiveSMCCandidate,
        UsedLiveSMC, HasCrossImageROPage] = GenerateIR(Thread, GuestRIP, Config.GDBSymbols(), MaxInst, &HasInlineSMC);
  if (!IRView) {
    Thread->FrontendDecoder->ValidateDisownedOrFree();
    Thread->OpDispatcher->ValidateDisownedOrFree();
    // OpDispatcher IR already released in this case.
    return {{}, nullptr, 0, 0, false, {}, false, false};
  }

  // Attempt to get the CPU backend to compile this code
  // Re-check if another thread raced us in compiling this block.
  // We could lock CodeBufferWriteMutex earlier to prevent this from happening,
  // but this would increase lock contention. Redundant frontend runs aren't
  // as expensive and are easily reverted.
  // The two steps hardly need this, as EntryCompileLocks lets one thread at a time translate a block or a function. Which function that is
  // can change while a thread waits, and then two of them may translate the same one. Either unit is right.
  const auto Kind = Thread->FrontendDecoder->GetUnitKind();
  if (MaxInst != 1 && Kind == Frontend::Decoder::UnitKind::Whole) {
    if (auto Block = Thread->LookupCache->FindBlock(Thread, GuestRIP)) {
      // Raced to compile, release the OpDispatcher IR.
      Thread->OpDispatcher->DelayedDisownBuffer();
      Thread->FrontendDecoder->ValidateDisownedOrFree();
      Thread->OpDispatcher->ValidateDisownedOrFree();
      return {.CompiledCode = {.BlockBegin = reinterpret_cast<uint8_t*>(Block), .EntryPoints = {{GuestRIP, reinterpret_cast<uint8_t*>(Block)}}},
              .DebugData = nullptr,
              .StartAddr = 0,
              .Length = 0,
              .NeedsAddGuestCodeRanges = false,
              .ValidateSpans = {},
              .HasLiveSMCCandidate = false,
              .UsedLiveSMC = false};
    }
  }

  auto& DebugData = Thread->CPUBackend->GetDebugData();

  // If the trap flag is set we generate single instruction blocks that each check to generate a single step exception.
  bool TFSet = Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC];

  auto CompiledCode = Thread->CPUBackend->EmitJITCode(GuestRIP, Length, TotalInstructions == 1, &*IRView, &DebugData, TFSet,
                                                      Kind == Frontend::Decoder::UnitKind::Counted ? Config.HotCount() : 0);
  if (HasCrossImageROPage || Kind == Frontend::Decoder::UnitKind::Counted) {
    CompiledCode.SkipDiskCache = true;
  }

  // Release the IR
  Thread->OpDispatcher->DelayedDisownBuffer();

  Thread->FrontendDecoder->ValidateDisownedOrFree();
  Thread->OpDispatcher->ValidateDisownedOrFree();
  if (OutHasInlineSMC) {
    *OutHasInlineSMC = HasInlineSMC;
  }
  return {
    .CompiledCode = std::move(CompiledCode),
    .DebugData = &DebugData,
    .StartAddr = StartAddr,
    .Length = Length,
    .NeedsAddGuestCodeRanges = NeedsAddGuestCodeRanges,
    .ValidateSpans = std::move(ValidateSpans),
    .HasLiveSMCCandidate = HasLiveSMCCandidate,
    .UsedLiveSMC = UsedLiveSMC,
  };
}

#if defined(ARCHITECTURE_arm64ec) && !defined(VIXL_SIMULATOR) && defined(ARCHITECTURE_arm64)
uintptr_t ContextImpl::CompleteNoFPDeferredWakes(FEXCore::Core::CpuStateFrame* Frame, uintptr_t TaggedResult) {
  if (TaggedResult & NOFP_WAKE_SHARED_LOCK) {
    if (auto* Shared = Frame->Thread->LookupCache->Shared) {
      Shared->Lock.WakeWriterAfterNoFP();
    }
  }
  if (TaggedResult & NOFP_WAKE_CODE_MUTEX) {
    CodeInvalidationMutex.WakeWriterAfterNoFP();
  }
  return TaggedResult & ~NOFP_WAKE_MASK;
}
#endif

uintptr_t ContextImpl::CompileHotBlock(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP) {
  return CompileUnit(Frame, GuestRIP, 0, CompileReason::Hot);
}

uintptr_t ContextImpl::CompileBlock(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst) {
  return CompileUnit(Frame, GuestRIP, MaxInst, CompileReason::Miss);
}

uintptr_t ContextImpl::CompileUnit(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst, CompileReason Reason) {
  auto HostCode = CompileBlockLocked(Frame, GuestRIP, MaxInst, Reason, false);
  if (!HostCode && Reason != CompileReason::Request) {
    // The unit of the function got too long before it came to this code.
    HostCode = CompileBlockLocked(Frame, GuestRIP, MaxInst, Reason, true);
  }

  // If a compile (in this or any other thread) started a new CodeBuffer generation, have the older ones retired, so that their
  // memory can be released as soon as every thread has left them. Only one thread needs to ask per generation switch.
  if (RetirePending.load(std::memory_order_acquire) && RetirePending.exchange(false, std::memory_order_acq_rel)) {
    QueueRetireOldCodeBuffers();
  }

  return HostCode;
}

uintptr_t
ContextImpl::CompileBlockLocked(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP, uint64_t MaxInst, CompileReason Reason, bool Alone) {
  if constexpr (BLOCK_DEBUGGING) {
    // Block debugging logic is hand-written and needs to be handled with care.
    // Force MaxInst to only be one in this case.
    MaxInst = 1;

    // If the entrypoint is part of the single step targets then single step it.
    if (BlockDebuggerTracker.IsSingleStepTarget(GuestRIP)) {
      return CompileSingleStep(Frame, GuestRIP);
    }
  }

  auto Thread = Frame->Thread;
  FEXCORE_PROFILE_SCOPED("CompileBlock");
  FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedJITTime);

  static_cast<ContextImpl*>(Thread->CTX)->SyscallHandler->PreCompile();

  // Invalidate might take a unique lock on this, to guarantee that during invalidation no code gets compiled.
  // Declare CacheCleanup before lk so displaced CachedCodePages hash tables are freed outside the lock.
  LookupCache::DeferredCacheCleanup CacheCleanup;
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);
  LookupCache::DeferredCleanupGuard CleanupGuard(*Thread->LookupCache, CacheCleanup);
  Thread->CPUBackend->LeaveRetiredCodeBuffer(&CacheCleanup);
  Thread->LookupCache->RetargetCarriedCode(&CacheCleanup);

  const auto Find = [&]() -> uintptr_t {
    if (Reason == CompileReason::Hot) {
      const auto Block = Thread->LookupCache->FindSharedBlock(GuestRIP);
      if (Block.Counted) {
        return 0;
      }
      // Either another thread was faster, or the code has been invalidated. In that case it starts with the first step again.
      Reason = CompileReason::Miss;
      if (Block.HostCode) {
        return Block.HostCode;
      }
    }
    return Thread->LookupCache->FindBlock(Thread, GuestRIP);
  };

  // Fast-path L3 lookup before touching FindFunctionStart or taking EntryCompileLocks.
  // Backends only check L1/L2, so shared-code L3 hits skip both an extra GuestToHostMap
  // read lock and two exclusive atomic RMWs on EntryCompileLocks. Capture the stripe epoch
  // beforehand so uncontended cold compiles can skip a duplicate L3 read lock when no
  // publisher completed on this stripe in the narrow window before acquiring the lock.
  const size_t GuestStripeIdx = (GuestRIP ^ (GuestRIP >> 10) ^ (GuestRIP >> 20)) % EntryCompileLocks.size();
  const uint64_t GuestEpochBefore = EntryCompileLocks[GuestStripeIdx].CompletedEpoch.load(std::memory_order_acquire);
  if (auto HostCode = Find()) {
    return HostCode;
  }

  // Threads running the same code miss on the same entry at the same time. If they each compile it, the copies fill the code
  // buffer and the clear that follows makes all of them miss together again. So take turns, and look again when it's our turn.
  // Mostly nobody else is at it, and then one look is enough.
  // No fork can see this held: forking takes CodeInvalidationMutex exclusively.
  // The second step translates the function, so there the threads that come from different blocks of it take turns.
  // With enough counted units, code that is missing gets a whole unit, and that has to start with the function as well. If the start is
  // counted, a unit from here would cut the function in two, and a loop could then go from one to the other in each iteration.
  // The hook for Mono's back-patcher is in the unit that starts at MonoBackpatcherBlock, and has to see all of its writes. A counted unit
  // has only one block of it, so there are no new ones once Mono is loaded.
  const bool Counting = NumCountedUnits.load(std::memory_order_relaxed) < MaxCountedUnits && !AreMonoHacksActive();
  const bool HasTwoStepMode = Config.HotCount() > 0 && Config.Multiblock;
  const auto FindStart = [&]() {
    const bool FromStart =
      HasTwoStepMode && !Alone && (Reason == CompileReason::Hot || (Reason == CompileReason::Miss && MaxInst == 0 && !Counting));
    return FromStart ? Thread->LookupCache->FindFunctionStart(GuestRIP) : GuestRIP;
  };
  const auto InitialReason = Reason;
  const auto LockRIP = FindStart();
  auto& Stripe = EntryCompileLocks[(LockRIP ^ (LockRIP >> 10) ^ (LockRIP >> 20)) % EntryCompileLocks.size()];
  std::unique_lock EntryCompileLock(Stripe.Lock, std::try_to_lock);
  const bool WasContended = !EntryCompileLock.owns_lock();

  if (WasContended) {
    EntryCompileLock.lock();
  }
  const auto BumpStripeEpoch = [&]() {
    Stripe.CompletedEpoch.store(Stripe.CompletedEpoch.load(std::memory_order_relaxed) + 1, std::memory_order_release);
  };
  // Re-check L3 under EntryCompileLock only when contended, when locking a different
  // function-start stripe, or when another thread published on this stripe after our initial Find().
  if (WasContended || LockRIP != GuestRIP || Stripe.CompletedEpoch.load(std::memory_order_relaxed) != GuestEpochBefore) {
    if (auto HostCode = Find()) {
      return HostCode;
    }
  }

  // Blocks are carried over for every thread at once (see CarrySurvivingBlocks), so whichever thread compiles next counts them.
  if (CarriedBlocksToCount.load(std::memory_order_relaxed)) [[unlikely]] {
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, CarriedBlocksToCount.exchange(0, std::memory_order_relaxed));
  }

  // Code that ran before the code buffer filled up is copied over instead of compiled again. Not while JIT symbols are registered:
  // copies would have none.
  if (MaxInst == 0 && !Config.BlockJITNaming() && !Config.LibraryJITNaming() && !Config.GDBSymbols()) {
    if (!Config.SingleStepConfig && !Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC]) {
      if (auto HostCode = TryActivateSMCVariantForCompile(Thread, GuestRIP)) {
        BumpStripeEpoch();
        return HostCode;
      }
    }
    if (auto HostCode = ReuseRetiredBlock(Thread, GuestRIP)) {
      BumpStripeEpoch();
      return HostCode;
    }
  }

  // The address that is about to run. GuestRIP is where the unit starts.
  const uint64_t WantedRIP = GuestRIP;
  if (WasContended || Reason != InitialReason) {
    GuestRIP = FindStart();
  } else {
    GuestRIP = LockRIP;
  }

  std::optional<ExecutableFileSectionInfo> Region = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
  const bool IsFileBacked = Region && Region->FileStartVA != 0;
  // QueryGuestExecutableRange result for GuestRIP is invariant while CodeInvalidationMutex is held shared;
  // cache lazily across TwoSteps, DiskCache::Lookup, and DiskCache::Store to avoid redundant VMA/SMC lock queries.
  std::optional<HLE::ExecutableRangeInfo> CachedExecRange;
  const auto GetExecRange = [&]() -> const HLE::ExecutableRangeInfo& {
    if (!CachedExecRange) {
      CachedExecRange = SyscallHandler->QueryGuestExecutableRange(Thread, GuestRIP);
    }
    return *CachedExecRange;
  };
  // Debug symbols, offline code maps, and DiskCache validation describe whole units.
  // Inline-SMC units skip TwoSteps so BlockRecord / ValidateSpans / SMCVariants / LiteralLiveSMC work from the first compile.
  // DiskCache misses may take the fast Tier-0 TwoSteps path (skipping DiskCache store for the unoptimized
  // counted block); once hot, Tier-1 compiles the full multiblock unit and stores it into DiskCache.
  const bool TwoSteps = Reason == CompileReason::Miss && Counting && HasTwoStepMode && MaxInst == 0 && !Config.GDBSymbols() &&
                        !CodeMapWriter && !DiskCache.IsValidating() && Config.SMCChecks != FEXCore::Config::CONFIG_SMC_FULL &&
                        !GetExecRange().NeedsInlineSMCChecks;
  const auto Kind = Reason == CompileReason::Hot || WantedRIP != GuestRIP ? Frontend::Decoder::UnitKind::Hot :
                    TwoSteps                                              ? Frontend::Decoder::UnitKind::Counted :
                                                                            Frontend::Decoder::UnitKind::Whole;
  // Anonymous DiskCache lookup decodes an AnonPrefixGuestBytes prefix to compute GuestCodeKey;
  // decode that prefix as Whole so keys match Tier-1 stored units, then switch to Counted on miss.
  const bool NeedsAnonPrefixDecode = Kind == Frontend::Decoder::UnitKind::Counted && !IsFileBacked && DiskCache.CanHaveBlock(false);
  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, MaxInst, true, IsFileBacked,
                                                          NeedsAnonPrefixDecode ? Frontend::Decoder::UnitKind::Whole : Kind,
                                                          WantedRIP != GuestRIP ? WantedRIP : 0);
  std::optional<DiskCache::CodeHitData> Hit;
  std::optional<uint64_t> DiskCacheGuestCodeKey;
  {
    FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedDiskCacheLookupTime);
    Hit = DiskCache.Lookup(Thread, Region, GuestRIP, DiskCacheGuestCodeKey, &CachedExecRange);
    if (Hit && !DiskCache.IsValidating()) {
      auto LoadedCode = Thread->CPUBackend->LoadCachedCode(Hit->HostCode);
      if (LoadedCode.BlockBegin) {
        LOGMAN_THROW_A_FMT(Hit->EntryPointRIPs.size() == Hit->EntryPointHostOffsets.size(), "Mismatched Disk Cache entrypoint pairs!");

        fextl::vector<uint64_t> RecordEntries(Hit->EntryPointRIPs.begin(), Hit->EntryPointRIPs.end());
        uintptr_t CachedHostCode = 0;
        {
          auto WriteLock = Thread->LookupCache->AcquireWriteLock(Thread);
          for (auto& CodePage : Hit->GuestPages) {
            Thread->LookupCache->AddBlockExecutableRange(Hit->EntryPointRIPs, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock);
          }
          // Recorded like a compiled block, so that it can be copied into the next generation as well
          const auto BlockBegin = reinterpret_cast<uint64_t>(LoadedCode.BlockBegin);
          for (size_t i = 0; i < Hit->EntryPointRIPs.size(); i++) {
            void* HostAddr = LoadedCode.BlockBegin + Hit->EntryPointHostOffsets[i];
            Thread->LookupCache->Shared->AddBlockMapping(Hit->EntryPointRIPs[i], Hit->GuestPages, HostAddr, WriteLock, BlockBegin);
            if (Hit->EntryPointRIPs[i] == WantedRIP) {
              CachedHostCode = reinterpret_cast<uintptr_t>(HostAddr);
            }
          }
          Thread->LookupCache->AddBlockRecord(BlockBegin, LoadedCode.Size, std::move(RecordEntries), WriteLock);
        }
        // Populate thread-local CachedCodePages and L1 outside the global GuestToHostMap write lock.
        for (size_t i = 0; i < Hit->EntryPointRIPs.size(); i++) {
          const auto HostAddr = reinterpret_cast<uintptr_t>(LoadedCode.BlockBegin + Hit->EntryPointHostOffsets[i]);
          Thread->LookupCache->CacheBlockMappingNoLock(Hit->EntryPointRIPs[i], Hit->GuestPages, HostAddr, true);
        }

        // Only a counted unit that isn't from a file, but starts its function in one, can miss here. It gets a unit of its own.
        LOGMAN_THROW_A_FMT(CachedHostCode != 0 || WantedRIP != GuestRIP, "Couldn't find GuestRIP in Disk Cache entrypoints!");

        FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedDiskCacheHitCount, 1);
        Thread->FrontendDecoder->DelayedDisownBuffer();

        Thread->FrontendDecoder->ValidateDisownedOrFree();
        Thread->OpDispatcher->ValidateDisownedOrFree();
        BumpStripeEpoch();
        return CachedHostCode;
      }
    }
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedDiskCacheMissCount, 1);
    if (NeedsAnonPrefixDecode) {
      Thread->FrontendDecoder->DelayedDisownBuffer();
      Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, MaxInst, true, IsFileBacked, Kind, 0);
    }
  }

  // Accumulate a JIT count now, as even if another thread raced us, it should count as a compile.
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITCount, 1);

  bool HasInlineSMC = false;
  auto [CompiledCode, DebugData, StartAddr, Length, NeedsAddGuestCodeRanges, ValidateSpans, HasLiveSMCCandidate, UsedLiveSMC] =
    CompileCode(Thread, GuestRIP, MaxInst, &HasInlineSMC);
  auto CodePtr = CompiledCode.EntryPoints.at(GuestRIP);
  if (CodePtr == nullptr) {
    return 0;
  } else if (!DebugData) {
    // DebugData wasn't populated, indicating another thread raced us for compiling this block
    return reinterpret_cast<uintptr_t>(CodePtr);
  }
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITBytes, CompiledCode.Size);

  if (DiskCacheGuestCodeKey && Hit && DiskCache.IsValidating()) {
    DiskCache.Validate(*DiskCacheGuestCodeKey, *Hit, CompiledCode, Region);
  }

  // if this ever fires, we need to serialize the offset into disk cache
  LOGMAN_THROW_A_FMT(StartAddr == GuestRIP, "StartAddr offset from GuestRIP");

  // The core managed to compile the code.
  if (Config.BlockJITNaming()) {
    auto FragmentBasePtr = CompiledCode.BlockBegin;

    if (DebugData->Subblocks.size()) {
      for (auto& Subblock : DebugData->Subblocks) {
        auto BlockBasePtr = FragmentBasePtr + Subblock.HostCodeOffset;
        if (Region) {
          Symbols.Register(Thread->SymbolBuffer.get(), BlockBasePtr, CompiledCode.Size, Region->FileInfo.Filename, GuestRIP - Region->FileStartVA);
        } else {
          Symbols.Register(Thread->SymbolBuffer.get(), BlockBasePtr, GuestRIP, Subblock.HostCodeSize);
        }
      }
    } else {
      if (Region) {
        Symbols.Register(Thread->SymbolBuffer.get(), FragmentBasePtr, CompiledCode.Size, Region->FileInfo.Filename, GuestRIP - Region->FileStartVA);
      } else {
        Symbols.Register(Thread->SymbolBuffer.get(), FragmentBasePtr, GuestRIP, CompiledCode.Size);
      }
    }
  }

  if (Config.LibraryJITNaming() || Config.GDBSymbols()) {
    if (Region) {
      if (Config.LibraryJITNaming()) {
        Symbols.RegisterNamedRegion(Thread->SymbolBuffer.get(), CodePtr, DebugData->HostCodeSize, Region->FileInfo.Filename);
      }

      if (Config.GDBSymbols()) {
        GDBJITRegister(Region->FileInfo, Region->FileStartVA, GuestRIP, (uintptr_t)CodePtr, *DebugData);
      }
    }
  }

  const Frontend::Decoder::DecodedBlockInformation* BlockInfo =
    NeedsAddGuestCodeRanges ? Thread->FrontendDecoder->GetDecodedBlockInfo() : nullptr;

  if (BlockInfo && BlockInfo->HasNonDiskCacheableInline) {
    CompiledCode.SkipDiskCache = true;
  }

  // Disk Cache
  if (!CodeCache.IsGeneratingCache) {
    if (DiskCacheGuestCodeKey && !CompiledCode.SkipDiskCache) {
      std::span<const FEXCore::CPU::Relocation> Relocations;
      if (DebugData && DebugData->Relocations) {
        Relocations = *DebugData->Relocations;
      }
      std::span<const uint8_t> GuestCode = {reinterpret_cast<const uint8_t*>(StartAddr), Length};
      DiskCache.Store(Thread, Region, GuestRIP, *DiskCacheGuestCodeKey, GuestCode, CompiledCode, Relocations, BlockInfo,
                      CachedExecRange ? &*CachedExecRange : nullptr);
    }

    if (CodeMapWriter && Region && Region->FileStartVA != 0) {
      CodeMapWriter->AppendBlock(*Region, GuestRIP);
    }
  }

  std::span<const uint64_t> CodePages;
  fextl::vector<uint64_t> MergedCodePages;
  if (BlockInfo) {
    if (CompiledCode.ExtraCodePages.empty()) {
      // The decoder owns this contiguous list through publication. Each mapping keeps its own copy.
      CodePages = BlockInfo->CodePages;
    } else {
      MergedCodePages.reserve(BlockInfo->CodePages.size() + CompiledCode.ExtraCodePages.size());
      MergedCodePages.insert(MergedCodePages.end(), BlockInfo->CodePages.begin(), BlockInfo->CodePages.end());
      MergedCodePages.insert(MergedCodePages.end(), CompiledCode.ExtraCodePages.begin(), CompiledCode.ExtraCodePages.end());
      std::sort(MergedCodePages.begin(), MergedCodePages.end());
      MergedCodePages.erase(std::unique(MergedCodePages.begin(), MergedCodePages.end()), MergedCodePages.end());
      CodePages = MergedCodePages;
    }
  }

  const bool Counted = Kind == Frontend::Decoder::UnitKind::Counted;

  // Insert to lookup cache under a single exclusive GuestToHostMap::Lock acquisition to minimize
  // writer transitions and concurrent reader stalls.
  fextl::vector<uint64_t> EntryRIPs;
  std::array<uint64_t, 4> InlineCountedPages {};
  size_t InlineCountedPageCount = 0;
  fextl::vector<uint64_t> OverflowCountedPages;
  if (!Counted) {
    EntryRIPs.reserve(CompiledCode.EntryPoints.size());
    for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
      EntryRIPs.push_back(GuestAddr);
    }
  }
  {
    auto WriteLock = Thread->LookupCache->AcquireWriteLock(Thread);
    if (BlockInfo) {
      // Track in the guest to host map all entrypoints for all pages the compiled block touches. The decoder already set up SMC
      // detection for the pages that had no code.
      for (auto CodePage : CodePages) {
        Thread->LookupCache->AddBlockExecutableRange(BlockInfo->EntryPoints, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock);
      }
    }
    auto* Shared = Thread->LookupCache->Shared;
    const auto BlockBegin = reinterpret_cast<uint64_t>(CompiledCode.BlockBegin);
    if (Counted) {
      // Threads can only get here at the same time while the code buffer changes. A lost count doesn't matter then.
      NumCountedUnits.store(NumCountedUnits.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
      // Copy Entry.CodePages() before releasing WriteLock because it can belong to another thread's unit spanning more pages.
      const auto& Entry = Shared->AddBlockMapping(GuestRIP, CodePages, CodePtr, WriteLock, BlockBegin, true);
      CodePtr = reinterpret_cast<uint8_t*>(Entry.HostCode);
      const auto EntryPages = Entry.CodePages();
      if (EntryPages.size() <= InlineCountedPages.size()) {
        InlineCountedPageCount = EntryPages.size();
        std::copy(EntryPages.begin(), EntryPages.end(), InlineCountedPages.begin());
      } else {
        OverflowCountedPages.assign(EntryPages.begin(), EntryPages.end());
      }
      const auto Start = Shared->FunctionStartOf(GuestRIP);
      Thread->FrontendDecoder->ForEachSuccessor(Start, [&](uint64_t Next) { Shared->RecordFunctionStart(Next, Start, WriteLock); });
    } else {
      const auto Origin = HasInlineSMC ? GuestToHostMap::BlockOrigin::InlineSMC : GuestToHostMap::BlockOrigin::New;
      const bool CanParkSMCVariant = HasInlineSMC && MaxInst == 0 && !Config.BlockJITNaming() && !Config.LibraryJITNaming() &&
                                     !Config.GDBSymbols() && !Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC] &&
                                     EntryRIPs.size() == 1 && EntryRIPs[0] == GuestRIP && CodePages.size() == 1 &&
                                     !ValidateSpans.empty();
      for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
        const auto& Entry = Shared->AddBlockMapping(GuestAddr, CodePages, HostAddr, WriteLock, BlockBegin);
        if (Reason == CompileReason::Hot && !HasInlineSMC) {
          // It has run often, so it's worth carrying into the next code buffer.
          Entry.MarkUsed();
        }
      }
      Thread->LookupCache->AddBlockRecord(BlockBegin, CompiledCode.Size, std::move(EntryRIPs), WriteLock, Origin,
                                          HasInlineSMC ? GuestRIP : 0,
                                          CanParkSMCVariant ? std::move(ValidateSpans) : fextl::vector<ValidateSpan> {},
                                          HasInlineSMC && HasLiveSMCCandidate);
      if (UsedLiveSMC) {
        // Once graduated to LiveSMC, any older parked static variants for GuestRIP are obsolete.
        Shared->EraseSMCVariantsForRIPLocked(GuestRIP, WriteLock);
      }
    }
  }
  BumpStripeEpoch();
  uint8_t* WantedCodePtr = (WantedRIP == GuestRIP) ? CodePtr : nullptr;
  // Populate thread-local CachedCodePages and L1 outside the global GuestToHostMap write lock.
  if (Counted) {
    const std::span<const uint64_t> CountedPages = OverflowCountedPages.empty() ?
      std::span<const uint64_t>(InlineCountedPages.data(), InlineCountedPageCount) :
      std::span<const uint64_t>(OverflowCountedPages);
    Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, CountedPages, reinterpret_cast<uintptr_t>(CodePtr), true);
  } else {
    for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
      if (GuestAddr == WantedRIP) {
        WantedCodePtr = HostAddr;
      }
      Thread->LookupCache->CacheBlockMappingNoLock(GuestAddr, CodePages, reinterpret_cast<uintptr_t>(HostAddr), true);
    }
  }

  // Clear any relocations that might have been generated
  if (!CodeCache.IsGeneratingCache) {
    Thread->CPUBackend->ClearRelocations();
  }
  if (WantedRIP != GuestRIP) {
    CodePtr = WantedCodePtr ? WantedCodePtr : CompiledCode.EntryPoints.at(WantedRIP);
  }
  Thread->CPUBackend->Recycle(std::move(CompiledCode));

  Thread->FrontendDecoder->ValidateDisownedOrFree();
  Thread->OpDispatcher->ValidateDisownedOrFree();

  return (uintptr_t)CodePtr;
}

uintptr_t ContextImpl::ReuseRetiredBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) {
  // The caller holds CodeInvalidationMutex shared, so ReuseSource and its blocks can't change or go away here, even if the copy
  // below starts a new generation. Invalidation removes non-inline-SMC blocks whose guest code changed; inline-SMC pages are not
  // write-trapped, so retired InlineSMC blocks with recorded ValidateSpans are validated against live guest bytes strictly outside
  // LookupCache locks before copying (span-less InlineSMC units such as multi-block functions or SMCChecks=full are copied and
  // rely on their own inline ValidateCode). What matches can run from anywhere once it isn't linked, as cached code from disk does.
  if (!ReuseSource) {
    return 0;
  }
  GuestToHostMap::ReusableBlockPeek Peek;
  {
    auto lk = ReuseSource->LookupCache->AcquireReadLock();
    Peek = ReuseSource->LookupCache->PeekReusableBlock(GuestRIP, lk);
  }
  if (Peek.Kind == GuestToHostMap::ReusableBlockPeekKind::Absent) {
    return 0;
  }
  if (Peek.Kind == GuestToHostMap::ReusableBlockPeekKind::ValidateInlineSMC) {
    if (Peek.HasLiveSMCCandidate && Thread->LookupCache->Shared && Thread->LookupCache->Shared->IsHotMutatedSMCRIP(GuestRIP)) {
      return 0;
    }
    if (!GuestToHostMap::MatchesLiveGuestBytes(Peek.UnitEntryRIP, Peek.View(), Config.Is64BitMode)) {
      return 0;
    }
  }

  std::optional<GuestToHostMap::ReusableBlock> Block;
  {
    auto lk = ReuseSource->LookupCache->AcquireWriteLock();
    Block = ReuseSource->LookupCache->TakeReusableBlock(GuestRIP, lk, Peek.BlockBegin);
  }
  if (!Block) {
    return 0;
  }

  // If another thread is patching the block right now, translate it again.
  if (!CPU::CPUBackend::TryLockBlock(Block->Begin)) {
    return 0;
  }
  // Allocations are 16-byte aligned, so the padding up to that is part of the block's allocation.
  auto LoadedCode = Thread->CPUBackend->LoadCachedCode({reinterpret_cast<const uint8_t*>(Block->Begin), AlignUp(Block->Size, 16)});
  const auto Begin = reinterpret_cast<uint64_t>(LoadedCode.BlockBegin);
  CPU::CPUBackend::UnlockBlock(Block->Begin);
  CPU::CPUBackend::UnlockBlock(Begin);

  // Right after a turnover, the links of the old blocks aren't all severed yet. A thread that is in a loop asks for its blocks just then.
  // If it had to compile them again, the loop could end up cut into units that are slower for good, so undo the links in the copy.
  if (!Block->Links.empty()) {
    for (const auto& Exit : Block->Links) {
      Exit.Delinker(reinterpret_cast<ExitFunctionLinkData*>(Begin + (Exit.Address - Block->Begin)));
    }
    ARMEmitter::Emitter::ClearICache(LoadedCode.BlockBegin, LoadedCode.Size);
  }

  fextl::vector<uint64_t> EntryRIPs;
  EntryRIPs.reserve(Block->Entries.size());
  for (auto [Entry, OldHost] : Block->Entries) {
    EntryRIPs.push_back(Entry);
  }
  // The guest pages of reused blocks need no re-protecting: they were protected when compiled, and any write/mprotect/munmap
  // invalidated the range and dropped them from ReuseSource.
  uintptr_t HostCode = 0;
  {
    auto WriteLock = Thread->LookupCache->AcquireWriteLock(Thread);
    for (auto CodePage : Block->CodePages) {
      Thread->LookupCache->AddBlockExecutableRange(EntryRIPs, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock);
    }
    for (auto [Entry, OldHost] : Block->Entries) {
      auto NewHost = reinterpret_cast<void*>(Begin + (OldHost - Block->Begin));
      Thread->LookupCache->Shared->AddBlockMapping(Entry, Block->CodePages, NewHost, WriteLock, Begin);
      if (Entry == GuestRIP) {
        HostCode = reinterpret_cast<uintptr_t>(NewHost);
      }
    }
    const auto ReusedOrigin = Block->Origin == GuestToHostMap::BlockOrigin::InlineSMC ? GuestToHostMap::BlockOrigin::InlineSMC :
                                                                                        GuestToHostMap::BlockOrigin::Reused;
    Thread->LookupCache->AddBlockRecord(Begin, Block->Size, std::move(EntryRIPs), WriteLock, ReusedOrigin, Block->UnitEntryRIP,
                                        std::move(Block->ValidateSpans), Block->HasLiveSMCCandidate);
  }
  for (auto [Entry, OldHost] : Block->Entries) {
    const auto NewHost = Begin + (OldHost - Block->Begin);
    Thread->LookupCache->CacheBlockMappingNoLock(Entry, Block->CodePages, NewHost, true);
  }
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
  return HostCode;
}

uintptr_t ContextImpl::CacheArm64ECNativeTrampolineWithOffsets(FEXCore::Core::CpuStateFrame* Frame, uint64_t NativeECAddr,
                                                               const CPU::Arm64ECIndirectTrampolineOffsets& Offsets,
                                                               uint64_t* LastUncacheableOut) {
  auto* Thread = Frame->Thread;
  if (!SyscallHandler || !Thread || !Thread->CPUBackend || !Thread->LookupCache || NativeECAddr < 4) {
    return 0;
  }

  SyscallHandler->PreCompile();

  uintptr_t CachedHostCode = 0;
  {
    LookupCache::DeferredCacheCleanup CacheCleanup;
    auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);
    LookupCache::DeferredCleanupGuard CleanupGuard(*Thread->LookupCache, CacheCleanup);
    Thread->CPUBackend->LeaveRetiredCodeBuffer(&CacheCleanup);
    Thread->LookupCache->RetargetCarriedCode(&CacheCleanup);

    auto& Stripe = EntryCompileLocks[(NativeECAddr ^ (NativeECAddr >> 10) ^ (NativeECAddr >> 20)) % EntryCompileLocks.size()];
    const uint64_t EpochBefore = Stripe.CompletedEpoch.load(std::memory_order_acquire);
    if (auto Existing = Thread->LookupCache->FindBlock(Thread, NativeECAddr)) {
      return Existing;
    }

    std::unique_lock EntryCompileLock(Stripe.Lock, std::try_to_lock);
    const bool WasContended = !EntryCompileLock.owns_lock();
    if (WasContended) {
      EntryCompileLock.lock();
    }

    if (WasContended || Stripe.CompletedEpoch.load(std::memory_order_relaxed) != EpochBefore) {
      if (auto Existing = Thread->LookupCache->FindBlock(Thread, NativeECAddr)) {
        return Existing;
      }
    }

    const auto Target = SyscallHandler->ResolveArm64ECIndirectTarget(Thread, NativeECAddr);
    if (Target.Kind == HLE::Arm64ECIndirectTargetKind::Uncacheable) {
      if (LastUncacheableOut) {
        *LastUncacheableOut = NativeECAddr;
      }
      return 0;
    }
    if (Target.Kind == HLE::Arm64ECIndirectTargetKind::Deferred) {
      return 0;
    }

    alignas(16) std::array<uint8_t, CPU::Arm64ECIndirectTrampolineBlock::MaxBufferSize> TrampBuf {};
    const auto Built = CPU::BuildArm64ECIndirectTrampolineBlock(TrampBuf, Offsets, NativeECAddr, Target);
    if (Built.TotalAlignedSize == 0) {
      if (LastUncacheableOut) {
        *LastUncacheableOut = NativeECAddr;
      }
      return 0;
    }

    // Trampolines are process-specific (ASLR native DLL bases) and never written to DiskCache.
    auto LoadedCode = Thread->CPUBackend->LoadCachedCode({TrampBuf.data(), Built.TotalAlignedSize});
    if (!LoadedCode.BlockBegin) {
      return 0;
    }

    // Collect every deduplicated 4 KiB native code/GOT/NoFP-body page referenced by this trampoline so
    // NtUnmapViewOfSection / NtProtectVirtualMemory / FlushInstructionCache on any of them
    // immediately purges the trampoline from L3, L2, and every thread's L1 cache.
    std::array<uint64_t, 20> UniquePages {};
    size_t UniquePageCount = 0;
    bool PagesOverflow = false;
    const auto AddUniquePage = [&](uint64_t Addr) {
      const uint64_t Page = Addr & FEXCore::Utils::FEX_PAGE_MASK;
      for (size_t i = 0; i < UniquePageCount; ++i) {
        if (UniquePages[i] == Page) {
          return;
        }
      }
      if (UniquePageCount < UniquePages.size()) {
        UniquePages[UniquePageCount++] = Page;
      } else {
        PagesOverflow = true;
      }
    };

    AddUniquePage(NativeECAddr);
    if (Target.Kind == HLE::Arm64ECIndirectTargetKind::DirectEntryThunk || Target.Kind == HLE::Arm64ECIndirectTargetKind::ExitThunkReturn) {
      AddUniquePage(NativeECAddr - 4);
      if (Target.Kind == HLE::Arm64ECIndirectTargetKind::DirectEntryThunk) {
        if (Target.EntryThunk != 0) {
          AddUniquePage(Target.EntryThunk);
          if (Target.EntryThunkVerifiedBytes > 1) {
            AddUniquePage(Target.EntryThunk + (Target.EntryThunkVerifiedBytes - 1));
          }
        }
        if (Target.GotSlotAddress != 0) {
          AddUniquePage(Target.GotSlotAddress);
        }
        const size_t ExtraCount =
          std::min<size_t>(Target.ExtraTrackedPageCount, HLE::Arm64ECIndirectTarget::MAX_EXTRA_TRACKED_PAGES);
        for (size_t i = 0; i < ExtraCount; ++i) {
          if (Target.ExtraTrackedPages[i] != 0) {
            AddUniquePage(Target.ExtraTrackedPages[i]);
          }
        }
      }
    } else if (Target.Kind == HLE::Arm64ECIndirectTargetKind::FastLeaf && Target.NativeBodySize > 1) {
      AddUniquePage(NativeECAddr + (Target.NativeBodySize - 1));
    }

    if (PagesOverflow) {
      return 0;
    }

    const std::span<const uint64_t> PagesSpan {UniquePages.data(), UniquePageCount};
    const std::array<uint64_t, 1> EntryRIPs {NativeECAddr};
    void* HostEntry = LoadedCode.BlockBegin + Built.CodeStartOffset;

    {
      auto WriteLock = Thread->LookupCache->AcquireWriteLock(Thread);
      for (uint64_t Page : PagesSpan) {
        Thread->LookupCache->AddBlockExecutableRange(EntryRIPs, Page, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock);
      }
      // BlockBegin == 0 keeps trampolines out of CodeBuffer carry/reuse tables: on CodeBuffer
      // turnover they are cleanly dropped and re-validated on the next miss.
      Thread->LookupCache->Shared->AddBlockMapping(NativeECAddr, PagesSpan, HostEntry, WriteLock, /*BlockBegin=*/0, /*Counted=*/false);
    }
    Stripe.CompletedEpoch.store(Stripe.CompletedEpoch.load(std::memory_order_relaxed) + 1, std::memory_order_release);

    CachedHostCode = reinterpret_cast<uintptr_t>(HostEntry);
    Thread->LookupCache->CacheBlockMappingNoLock(NativeECAddr, PagesSpan, CachedHostCode, /*L1Only=*/false);
  }

  if (RetirePending.load(std::memory_order_acquire) && RetirePending.exchange(false, std::memory_order_acq_rel)) {
    QueueRetireOldCodeBuffers();
  }

  return CachedHostCode;
}

#ifdef ARCHITECTURE_arm64ec
uintptr_t ContextImpl::CacheArm64ECNativeTrampoline(FEXCore::Core::CpuStateFrame* Frame, uint64_t NativeECAddr) {
  static_assert(
    offsetof(FEXCore::Core::CpuStateFrame, State.callret_use) == offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp) + sizeof(uint64_t),
    "callret_use must follow callret_sp for stp");
  constexpr size_t ExitECReturnOffset =
    offsetof(FEXCore::Core::InternalThreadState, ExitFunctionECReturn) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafTlsSetValueOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafTlsSetValue) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafTlsGetValueOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafTlsGetValue) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafGetCurrentThreadIdOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentThreadId) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafGetCurrentProcessIdOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentProcessId) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafGetLastErrorOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafGetLastError) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafSetLastErrorOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafSetLastError) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafGetCurrentThreadOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentThread) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafGetCurrentProcessOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafGetCurrentProcess) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafGetProcessHeapOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafGetProcessHeap) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafMemMoveOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafMemMove) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafMemSetOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafMemSet) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafFmodFOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafFmodF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafExp2FOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafExp2F) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafExpFOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafExpF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafSinFOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafSinF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafCosFOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafCosF) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafLog2FOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafLog2F) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t FastLeafAtan2FOffset =
    offsetof(FEXCore::Core::InternalThreadState, FastLeafAtan2F) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(ExitECReturnOffset % 8 == 0 && ExitECReturnOffset <= 32760, "ExitFunctionECReturn offset must fit scaled ldr immediate");
  static_assert(FastLeafTlsSetValueOffset % 8 == 0 && FastLeafTlsSetValueOffset <= 32760 && FastLeafTlsGetValueOffset % 8 == 0 &&
                  FastLeafTlsGetValueOffset <= 32760 && FastLeafGetCurrentThreadIdOffset % 8 == 0 &&
                  FastLeafGetCurrentThreadIdOffset <= 32760 && FastLeafGetCurrentProcessIdOffset % 8 == 0 &&
                  FastLeafGetCurrentProcessIdOffset <= 32760 && FastLeafGetLastErrorOffset % 8 == 0 && FastLeafGetLastErrorOffset <= 32760 &&
                  FastLeafSetLastErrorOffset % 8 == 0 && FastLeafSetLastErrorOffset <= 32760 && FastLeafGetCurrentThreadOffset % 8 == 0 &&
                  FastLeafGetCurrentThreadOffset <= 32760 && FastLeafGetCurrentProcessOffset % 8 == 0 &&
                  FastLeafGetCurrentProcessOffset <= 32760 && FastLeafGetProcessHeapOffset % 8 == 0 && FastLeafGetProcessHeapOffset <= 32760,
                "FastLeaf TEB/TLS offsets must fit scaled ldr immediate");
  static_assert(FastLeafMemMoveOffset % 8 == 0 && FastLeafMemMoveOffset <= 32760 && FastLeafMemSetOffset % 8 == 0 &&
                  FastLeafMemSetOffset <= 32760 && FastLeafAtan2FOffset % 8 == 0 && FastLeafAtan2FOffset <= 32760,
                "FastLeaf CRT offsets must fit scaled ldr immediate");
  constexpr size_t ExitECFusedBaseOffset =
    offsetof(FEXCore::Core::InternalThreadState, ExitFunctionECFused) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(ExitECFusedBaseOffset % 8 == 0 && (ExitECFusedBaseOffset + (FEXCore::ARM64EC_FUSED_ENTRY_COUNT - 1) * sizeof(uint64_t)) <= 32760,
                "ExitFunctionECFused offsets must fit scaled ldr immediate");
  constexpr size_t DirectSafeOffset =
    offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafSafe) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t DirectWriteX0Offset =
    offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX0) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  constexpr size_t DirectWriteX1Offset =
    offsetof(FEXCore::Core::InternalThreadState, DirectCallECLeafWriteX1) - offsetof(FEXCore::Core::InternalThreadState, BaseFrameState);
  static_assert(DirectSafeOffset % 8 == 0 && DirectSafeOffset <= 32760 && DirectWriteX0Offset % 8 == 0 && DirectWriteX0Offset <= 32760 &&
                  DirectWriteX1Offset % 8 == 0 && DirectWriteX1Offset <= 32760,
                "DirectCallECLeafSafe/WriteX0/WriteX1 offsets must fit scaled ldr immediate");
  constexpr CPU::Arm64ECIndirectTrampolineOffsets Offsets {
    .CallRetSP = offsetof(FEXCore::Core::CpuStateFrame, State.callret_sp),
    .ExitFunctionECDirect = offsetof(FEXCore::Core::CpuStateFrame, Pointers.ExitFunctionECDirect),
    .ExitFunctionECReturn = ExitECReturnOffset,
    .ExitFunctionECFusedBase = ExitECFusedBaseOffset,
    .DirectCallECLeaf0Arg = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DirectCallECLeaf0Arg),
    .DirectCallECLeaf1Arg = offsetof(FEXCore::Core::CpuStateFrame, Pointers.DirectCallECLeaf1Arg),
    .DirectCallECLeafSafe = DirectSafeOffset,
    .DirectCallECLeafWriteX0 = DirectWriteX0Offset,
    .DirectCallECLeafWriteX1 = DirectWriteX1Offset,
    .FastLeafQPC = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafQPC),
    .FastLeafEnterCS = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafEnterCS),
    .FastLeafLeaveCS = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafLeaveCS),
    .FastLeafAcquireSRWEx = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafAcquireSRWEx),
    .FastLeafAcquireSRWSh = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafAcquireSRWSh),
    .FastLeafReleaseSRWSh = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafReleaseSRWSh),
    .FastLeafReleaseSRWEx = offsetof(FEXCore::Core::CpuStateFrame, Pointers.FastLeafReleaseSRWEx),
    .FastLeafTlsSetValue = FastLeafTlsSetValueOffset,
    .FastLeafTlsGetValue = FastLeafTlsGetValueOffset,
    .FastLeafGetCurrentThreadId = FastLeafGetCurrentThreadIdOffset,
    .FastLeafGetCurrentProcessId = FastLeafGetCurrentProcessIdOffset,
    .FastLeafGetLastError = FastLeafGetLastErrorOffset,
    .FastLeafSetLastError = FastLeafSetLastErrorOffset,
    .FastLeafGetCurrentThread = FastLeafGetCurrentThreadOffset,
    .FastLeafGetCurrentProcess = FastLeafGetCurrentProcessOffset,
    .FastLeafGetProcessHeap = FastLeafGetProcessHeapOffset,
    .FastLeafMemMove = FastLeafMemMoveOffset,
    .FastLeafMemSet = FastLeafMemSetOffset,
    .FastLeafFmodF = FastLeafFmodFOffset,
    .FastLeafExp2F = FastLeafExp2FOffset,
    .FastLeafExpF = FastLeafExpFOffset,
    .FastLeafSinF = FastLeafSinFOffset,
    .FastLeafCosF = FastLeafCosFOffset,
    .FastLeafLog2F = FastLeafLog2FOffset,
    .FastLeafAtan2F = FastLeafAtan2FOffset,
  };
  return CacheArm64ECNativeTrampolineWithOffsets(Frame, NativeECAddr, Offsets, &Frame->Thread->LastUncacheableNativeEC);
}
#endif

uintptr_t ContextImpl::CompileSingleStep(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP) {
  FEXCORE_PROFILE_SCOPED("CompileSingleStep");
  auto Thread = Frame->Thread;

  static_cast<ContextImpl*>(Thread->CTX)->SyscallHandler->PreCompile();

  // Invalidate might take a unique lock on this, to guarantee that during invalidation no code gets compiled
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);

  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 1);
  auto [CompiledCode, DebugData, StartAddr, Length, _, _2, _3, _4] = CompileCode(Thread, GuestRIP, 1);
  auto CodePtr = CompiledCode.EntryPoints.at(GuestRIP);
  if (CodePtr == nullptr) {
    return 0;
  }

  // Clear any relocations that might have been generated
  Thread->CPUBackend->ClearRelocations();

  return (uintptr_t)CodePtr;
}

void ContextImpl::PrepareForProcessEnd() {
  // Usually this takes a few milliseconds. But the disk can be slow, and some versions of Wine stop a thread at any point, so it can hold a
  // lock that the threads of FEXCore wait for. The process must end in any case.
  const auto Deadline = std::chrono::steady_clock::now() + std::chrono::seconds {2};
  DiskCache.StopStoring(Deadline);

  {
    const auto lk = TryLockUntil(CodeBufferRetirerLock, Deadline);
    if (!lk) {
      return;
    }
    ProcessEnds = true;
  }
  // Not under the lock, see PrepareForRightsChange. Nothing starts or replaces the thread any more.
  if (CodeBufferRetirer) {
    CodeBufferRetirer->Finish(Deadline);
  }
}

void ContextImpl::QueueRetireOldCodeBuffers() {
  if (CodeCache.IsGeneratingCache) {
    // Offline AOT cache generation (FEXOfflineCompiler) is single-threaded and does not
    // install a frontend thread factory; retire replaced generations synchronously.
    RetireOldCodeBuffers();
    return;
  }

  struct RetireWork final : WorkQueueThread::WorkItem {
    explicit RetireWork(ContextImpl* CTX)
      : CTX {CTX} {}
    void Run() override {
      CTX->RetireOldCodeBuffers();
    }
    ContextImpl* CTX;
  };

  std::scoped_lock lk {CodeBufferRetirerLock};
  if (ProcessEnds) {
    // The old code buffers just stay.
    return;
  }
  if (!CodeBufferRetirer) {
    CodeBufferRetirer = fextl::make_unique<WorkQueueThread>(FEXCore::Threads::Flags {.Internal = true}, "FEX:CodeBuffers");
  }
  CodeBufferRetirer->QueueWork(fextl::make_unique<RetireWork>(this));
}

void ContextImpl::RetireOldCodeBuffers() {
  FEXCORE_PROFILE_SCOPED("RetireOldCodeBuffers");

  // A thread that PrepareForRightsChange is ending can still be in here when the next one starts.
  std::scoped_lock RetireLk {RetireLock};

  // A fork can have left these to the child.
  SeverRetiredLinks();

  // Collect every live generation other than the latest one. Strong references keep them alive for the
  // duration of this function only; the memory itself is released once the last thread leaves a generation.
  fextl::vector<fextl::shared_ptr<CPU::CodeBuffer>> Retired;
  // Replaced generations that no thread runs anymore would otherwise be gone already, with the blocks to reuse.
  decltype(TakeReplaced()) KeepAlive;
  // The previous ReuseSource and its blocks. Like the above, freed only after the exclusive section: unmapping code buffers and
  // freeing lookup tables takes a while, and no thread needs to wait for it.
  fextl::shared_ptr<CPU::CodeBuffer> PrevReuseSource;
  GuestToHostMap::ReuseTables PrevReuseTables;
  fextl::vector<GuestToHostMap::RetiredTables> RetiredTables;

  // 1. Copy the blocks that keep running across generations from the one about to be retired into the newest one now,
  //    instead of having every thread come back for them one cache miss at a time. Threads keep running and compiling
  //    meanwhile.
  fextl::shared_ptr<CPU::CodeBuffer> Latest, Source;
  RunRetireStep([&] {
    // Another thread can replace it at any time, also while this one waits for the lock.
    Latest = GetLatest();
    if (!CanCarryBlocks()) {
      return false;
    }
    {
      std::scoped_lock lk {CodeBufferListLock};
      for (auto& Weak : CodeBufferList) {
        auto Strong = Weak.lock();
        if (Strong == Latest) {
          // What comes after it is newer, and has nothing to carry into this one.
          break;
        }
        if (Strong && !Strong->Retired) {
          Source = std::move(Strong);
        }
      }
    }
    if (!Source && Latest->NearlyFull.load(std::memory_order_relaxed)) {
      // Threads still have some space there, and go on in it until the next one has their blocks.
      Source = std::move(Latest);
      Latest = PrepareNextCodeBuffer(Source);
    }
    return false;
  });
  if (Source) {
    CarrySurvivingBlocks(*Source, *Latest);
  }
  // Also when nothing was carried. A generation that replaced Latest meanwhile waits for its own turn.
  Latest->LookupCache->CarryPending.store(false, std::memory_order_release);
  Latest.reset();

  {
    // Exclusive section: no thread is compiling, linking blocks or invalidating code while this runs.
    // Threads executing JIT code are not stopped; everything below only ever makes them fall back to the
    // dispatcher (the same guarantees cross-thread SMC invalidation relies on).
    auto lk = GuardSignalDeferringSectionWithFallback(CodeInvalidationMutex, nullptr);

    SwitchToNextCodeBuffer();
    KeepAlive = TakeReplaced();
    {
      std::scoped_lock lk2 {CodeBufferListLock};
      const auto* Latest = GetLatestIfAllocated();
      auto it = CodeBufferList.begin();
      while (it != CodeBufferList.end()) {
        auto Strong = it->lock();
        if (!Strong) {
          it = CodeBufferList.erase(it);
          continue;
        }
        if (Strong.get() != Latest && !Strong->Retired) {
          Strong->Retired = true;
          Retired.emplace_back(std::move(Strong));
        }
        ++it;
      }
      UpdateSingleCodeBufferCacheLocked();
    }

    if (Retired.empty()) {
      return;
    }

    // 2. Drop the L3 lookup data of the retired generations: no lookup can find their blocks anymore. Their links are severed in
    //    step 4. The newest one keeps its blocks for ReuseRetiredBlock, in place of the one kept before.
    for (auto& Buffer : Retired) {
      RetiredTables.emplace_back(Buffer->LookupCache->Retire(Buffer->LookupCache->AcquireWriteLock()));
      UnseveredBuffers.push_back(Buffer);
    }
    if (ReuseSource) {
      auto WriteLock = ReuseSource->LookupCache->AcquireWriteLock();
      PrevReuseTables = ReuseSource->LookupCache->TakeReuseTables(WriteLock);
    }
    PrevReuseSource = std::exchange(ReuseSource, Retired.back());

    // 3. Clear the L1/L2 caches and call-ret stacks of every thread still executing from a retired generation.
    //    Their next block exit misses everything, enters CompileBlock, and CheckCodeBufferUpdate migrates them.
    //    A thread's Shared map only changes inside the compile path (excluded by the exclusive lock above).
    std::lock_guard lk3(ThreadListLock);
    for (auto* T : ThreadList) {
      const auto* Shared = T->LookupCache->Shared;
      const bool InRetired = std::any_of(Retired.begin(), Retired.end(),
                                         [Shared](const auto& Buffer) { return Buffer->LookupCache.get() == Shared; });
      if (!InRetired) {
        continue;
      }
      if (T->Parked) {
        // Nothing runs with this one, so release the retired generation right away without
        // repopulating its thread-local caches under the exclusive lock. RetargetCarriedCode()
        // repopulates them on the unparked thread's shared lock.
        T->CPUBackend->DeferCodeBufferUpdate();
        continue;
      }
      T->LookupCache->InvalidateAllCachedCode();
      EmptyCallRetStack(T);
    }
  }

  // 4. Sever every link of the retired generations, so that no block of theirs can reach another one without a cache lookup.
  //    Threads still running their linked code then leave at their next block exit. This needs no exclusive section: no link of a
  //    retired generation is recorded anymore, and ReuseRetiredBlock undoes the links in its copies.
  SeverRetiredLinks();

  // 5. Nothing can look these generations up anymore. Any thread still inside one leaves at its next block exit
  //    (or when it returns from a blocking syscall / signal handler). Tell the kernel to reclaim these pages first
  //    under memory pressure (MADV_COLD on Linux and via FEXUnixLib::Madvise on Win32/ARM64EC).
  for (auto& Buffer : Retired) {
    // Except the one whose blocks are copied out next.
    if (Buffer != ReuseSource) {
      Allocator::VirtualAdviseCold(Buffer->GetBufferBase(), Buffer->UsableSize());
    }
  }
}

bool ContextImpl::RunRetireStep(auto&& Step) {
  auto lk = GuardSignalDeferringSectionWithFallback<std::shared_lock>(CodeInvalidationMutex, nullptr);
  return Step();
}

void ContextImpl::SeverRetiredLinks() {
  while (!UnseveredBuffers.empty()) {
    const auto Buffer = UnseveredBuffers.back();
    auto& Map = *Buffer->LookupCache;
    const auto Base = reinterpret_cast<uintptr_t>(Buffer->GetBufferBase());
    const auto End = Base + Buffer->AllocatedSpaceUsed();

    fextl::vector<void*> PatchedAddrs;
    uintptr_t MinAddr = UINTPTR_MAX;
    uintptr_t MaxAddr = 0;
    const auto Patched = [&](void* Address) {
      const auto Addr = reinterpret_cast<uintptr_t>(Address);
      if (Addr >= Base && Addr + 4 <= End) {
        PatchedAddrs.push_back(Address);
        MinAddr = std::min(MinAddr, Addr);
        MaxAddr = std::max(MaxAddr, Addr);
      } else {
        // Callsite lives outside this CodeBuffer's VMA (e.g. a mapped AOT CodeCache).
        ARMEmitter::Emitter::ClearICache(Address, 4);
      }
    };
    size_t Position = 0;
    while (RunRetireStep([&] { return Map.SeverLinks(Position, Patched); })) {}

    // Threads only have to leave this code at some point, and what gets invalidated meanwhile clears the cache for its own links. So
    // nothing has to wait for this.
    if (!PatchedAddrs.empty()) {
      // Flushing the full [MinAddr, MaxAddr] bounding span across a large CodeBuffer issues millions
      // of `ic ivau` instructions on DIC=0 CPUs even when only sparse branch links were patched.
      // Only collapse to a single range flush when patched links are denser than one per 64B line.
      if (MinAddr <= MaxAddr && (MaxAddr - MinAddr) < PatchedAddrs.size() * 64) {
        ARMEmitter::Emitter::ClearICache(reinterpret_cast<void*>(MinAddr), (MaxAddr - MinAddr) + 4);
      } else {
        GuestToHostMap::FlushDeferredICache(PatchedAddrs);
      }
    }

    // Freed without holding any lock
    GuestToHostMap::LinkStorage Links;
    GuestToHostMap::ReuseTables Tables;
    RunRetireStep([&] {
      auto WriteLock = Map.AcquireWriteLock();
      Links = Map.LinksSevered(WriteLock);
      if (Buffer != ReuseSource) {
        Tables = Map.TakeReuseTables(WriteLock);
      }
      UnseveredBuffers.pop_back();
      return false;
    });
  }
}

void ContextImpl::CarrySurvivingBlocks(CPU::CodeBuffer& Source, CPU::CodeBuffer& Latest) {
  auto& SourceMap = *Source.LookupCache;
  auto& Map = *Latest.LookupCache;

  const bool Started = RunRetireStep([&] {
    // A thread that links an exit has this lock while it waits for BlockLinksLock. From here on, none does. Otherwise it could wait there
    // for as long as the search lists the links, as that takes BlockLinksLock again right after each step.
    auto WriteLock = SourceMap.AcquireWriteLock();
    // If it is set, a parent process has started this before it forked.
    return !SourceMap.LinksFrozen.exchange(true, std::memory_order_relaxed);
  });
  if (!Started) {
    return;
  }

  // At most half of the generation, so that it can't fill up with carried code alone
  const size_t Half = Latest.UsableSize() / 2;
  const size_t Budget = Half > Latest.AllocatedSpaceUsed() ? Half - Latest.AllocatedSpaceUsed() : 0;
  GuestToHostMap::SurvivorSearch Search {SourceMap, Budget};
  Search.Run([this](auto&& Step) { return RunRetireStep(Step); });
  if (!Search.FoundBytes()) {
    return;
  }

  // The kernel clears new memory at the first access, and large tables take a while to grow. Do that now rather than while threads wait
  // for a step.
  Latest.TouchNext(Search.FoundBytes());
  Map.PrepareForCarry(SourceMap, Search.NumFound(), [this](auto&& Step) { return RunRetireStep(Step); });

  // Copy the blocks. The copies of linked exits branch relative to where their source was. With the links frozen, every one of them is
  // known, so undo these links in the copies. After each step, the new blocks are like any others: threads can find and run them, and
  // invalidation drops them.
  //
  // The guest pages of these blocks need no protecting: they were protected when the blocks were compiled, and anything that
  // could have changed that since (a guest write, mprotect, munmap) invalidated the range, which drops its blocks.
  //
  // CarriedStorage lets threads that move into Latest repopulate L1/L2 without touching Map.Lock.
  constexpr size_t BlocksPerStep = 64;
  constexpr size_t BytesPerStep = 256 * 1024;
  struct CarriedExit {
    ExitFunctionLinkData* Record;
    BlockDelinkerFunc Delinker;
  };
  struct CopiedBlocks {
    uint8_t* Begin;
    size_t Size;
    fextl::vector<CarriedExit> Exits;
  };
  fextl::vector<CopiedBlocks> Copies;
  fextl::vector<GuestToHostMap::CarriedPageBuildItem> PendingPageEntries;
  PendingPageEntries.reserve(Search.NumFound() + Search.NumFound() / 4);
  fextl::vector<uint64_t> NewBegins;
  NewBegins.reserve(BlocksPerStep);
  size_t NumCopied = 0;
  const auto CopyNext = [&] {
    const auto Survivors = Search.Take(BlocksPerStep, BytesPerStep);
    size_t Size = 0;
    for (const auto& Block : Survivors.Blocks) {
      Size += AlignUp(Block.Size, 16);
    }
    if (!Size) {
      return Search.HasMore();
    }
    const auto Allocation = Latest.AtomicAllocateBuffer(Size);
    if (!Allocation.BufferAllocationOffset) {
      return false;
    }

    auto& Copy = Copies.emplace_back(CopiedBlocks {Allocation.BufferAllocationOffset, Size, {}});
    // A block that another thread is patching right now is left out, with 0 for its copy. If it runs again, ReuseRetiredBlock can still
    // copy it.
    auto Dest = Copy.Begin;
    NewBegins.clear();
    for (const auto& Block : Survivors.Blocks) {
      if (!CPU::CPUBackend::TryLockBlock(Block.Begin)) {
        NewBegins.push_back(0);
        continue;
      }
      memcpy(Dest, reinterpret_cast<const void*>(Block.Begin), AlignUp(Block.Size, 16));
      CPU::CPUBackend::UnlockBlock(Block.Begin);
      CPU::CPUBackend::UnlockBlock(reinterpret_cast<uint64_t>(Dest));
      ++NumCopied;
      NewBegins.push_back(reinterpret_cast<uint64_t>(Dest));
      Dest += AlignUp(Block.Size, 16);
    }
    Copy.Exits.reserve(Survivors.Links.size());
    for (const auto& [OldRecord, Block, Delinker] : Survivors.Links) {
      if (!NewBegins[Block]) {
        continue;
      }
      auto Record =
        reinterpret_cast<ExitFunctionLinkData*>(NewBegins[Block] + (reinterpret_cast<uint64_t>(OldRecord) - Survivors.Blocks[Block].Begin));
      // Flushed once for the whole step below.
      Delinker(Record);
      Copy.Exits.push_back({Record, Delinker});
    }
    ARMEmitter::Emitter::ClearICache(Copy.Begin, Copy.Size);
    // Before anything can run them: signal handling finds the block of a host PC through these
    for (auto Begin : NewBegins) {
      if (Begin) {
        Latest.MarkBlockStart(reinterpret_cast<const void*>(Begin));
      }
    }

    auto WriteLock = Map.AcquireWriteLock();
    for (size_t i = 0; i < Survivors.Blocks.size(); ++i) {
      if (NewBegins[i]) {
        Map.AddCarriedBlock(Survivors.Blocks[i], NewBegins[i], WriteLock, Map.CarriedStorage.get(), &PendingPageEntries);
      }
    }
    return Search.HasMore();
  };
  while (RunRetireStep(CopyNext)) { }

  // Link the copies again where the target is in the newest generation, so that threads don't come back to link them one exit at a time.
  for (const auto& Copy : Copies) {
    if (Copy.Exits.empty()) {
      continue;
    }
    RunRetireStep([&] {
      bool AnyLinked = false;
      {
        auto ReadLock = Map.AcquireReadLock();
        std::lock_guard LinksLk(Map.BlockLinksLock);
        for (const auto& [Record, Delinker] : Copy.Exits) {
          const auto Entry = Map.FindBlock(CPU::Arm64JITCore::GetCarriedExitGuestRIP(Record, Delinker), ReadLock);
          if (Entry && !Entry->Counted) {
            AnyLinked |= CPU::Arm64JITCore::LinkCarriedExit(Map, Record, Delinker, Entry->HostCode);
          }
        }
      }
      if (AnyLinked) {
        ARMEmitter::Emitter::ClearICache(Copy.Begin, Copy.Size);
      }
      return false;
    });
  }

  // Build the page-contiguous CSR index completely outside all locks before publishing.
  std::optional<GuestToHostMap::BuiltPageIndex> BuiltIndex =
    GuestToHostMap::CarriedSnapshot::BuildPageIndexFromItems(std::move(PendingPageEntries));
  RunRetireStep([&] {
    Map.PublishCarriedSnapshot(Map.AcquireWriteLock(), std::move(BuiltIndex));
    return false;
  });
  CarriedBlocksToCount.fetch_add(NumCopied, std::memory_order_relaxed);
}

bool ContextImpl::InvalidateCodeBuffersCodeRange(uint64_t Start, uint64_t Length) {
  FEXCORE_PROFILE_SCOPED("InvalidateCodeBuffersCodeRange");

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif
  bool Invalidated = false;
  {
    std::scoped_lock lk {CodeBufferListLock};
    auto it = CodeBufferList.begin();
    while (it != CodeBufferList.end()) {
      if (auto Strong = it->lock()) {
        Invalidated |= Strong->LookupCache->InvalidateRange(Start, Length);
        it++;
      } else {
        it = CodeBufferList.erase(it);
      }
    }
    UpdateSingleCodeBufferCacheLocked();
  }
  if (auto* Tracker = GetHotSMCTracker()) {
    Tracker->InvalidateRange(Start, Length);
  }
  return Invalidated;
}

bool ContextImpl::InvalidateCodeBuffersBlock(uint64_t EntryRIP, uint64_t FailingRIP, fextl::vector<uint64_t>& DroppedEntries,
                                             fextl::vector<uint64_t>& DroppedPages, uint64_t HostBlockBegin) {
  FEXCORE_PROFILE_SCOPED("InvalidateCodeBuffersBlock");

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif
  bool Invalidated = false;
  fextl::vector<fextl::shared_ptr<CPU::CodeBuffer>> Unsevered;
  {
    std::scoped_lock lk {CodeBufferListLock};
    auto it = CodeBufferList.begin();
    while (it != CodeBufferList.end()) {
      if (auto Strong = it->lock()) {
        Invalidated |= Strong->LookupCache->InvalidateBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
        if (Strong->LookupCache->ReuseBlocksLinked) {
          Unsevered.push_back(std::move(Strong));
        }
        it++;
      } else {
        it = CodeBufferList.erase(it);
      }
    }
    UpdateSingleCodeBufferCacheLocked();
  }

  auto Dedupe = [](fextl::vector<uint64_t>& Vec) {
    if (Vec.size() > 1) {
      std::ranges::sort(Vec);
      const auto Unique = std::ranges::unique(Vec);
      Vec.erase(Unique.begin(), Unique.end());
    }
  };
  Dedupe(DroppedEntries);
  Dedupe(DroppedPages);

  if (!DroppedEntries.empty()) {
    for (const auto& Strong : Unsevered) {
      Strong->LookupCache->SeverUnseveredLinksTo(DroppedEntries);
    }
  }
  return Invalidated;
}

bool ContextImpl::TryInvalidateObsoleteBlockLocked(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                                   uint64_t HostBlockBegin, bool SkipThreadSharedCheck) {
  auto* ThreadShared = Thread->LookupCache->Shared;
  uintptr_t LiveEntryHostCode = 0;
  uintptr_t LiveFailingHostCode = 0;
  if (ThreadShared) {
    auto ReadLk = ThreadShared->AcquireReadLock();
    if (!SkipThreadSharedCheck && ThreadShared->IsBlockPresent(EntryRIP, FailingRIP, HostBlockBegin, ReadLk)) {
      return false;
    }
    if (const auto* Entry = ThreadShared->FindBlock(EntryRIP, ReadLk)) {
      LiveEntryHostCode = Entry->HostCode;
    }
    if (FailingRIP != EntryRIP) {
      if (const auto* Entry = ThreadShared->FindBlock(FailingRIP, ReadLk)) {
        LiveFailingHostCode = Entry->HostCode;
      }
    }
  }

  // Fast path: when ThreadShared is the only live CodeBuffer, skip CodeBufferListLock and
  // weak_ptr locking completely.
  if (!ThreadShared || SingleCodeBufferLookupCache.load(std::memory_order_acquire) != ThreadShared) {
    std::scoped_lock ListLk {CodeBufferListLock};
    for (const auto& Weak : CodeBufferList) {
      if (auto Strong = Weak.lock()) {
        if (Strong->LookupCache.get() == ThreadShared) {
          continue;
        }
        auto ReadLk = Strong->LookupCache->AcquireReadLock();
        if (Strong->LookupCache->IsBlockPresent(EntryRIP, FailingRIP, HostBlockBegin, ReadLk)) {
          return false;
        }
      }
    }
  }

  // HostBlockBegin is already absent from all code buffers. With CodeInvalidationMutex held shared,
  // no cross-thread invalidation can mutate Thread's local lookup cache concurrently.
  Thread->LookupCache->DropStaleCacheEntry(EntryRIP, LiveEntryHostCode);
  if (FailingRIP != EntryRIP) {
    Thread->LookupCache->DropStaleCacheEntry(FailingRIP, LiveFailingHostCode);
  }
  return true;
}

bool ContextImpl::TryInvalidateObsoleteBlockLocal(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                                  uint64_t HostBlockBegin) {
  if (!Thread || HostBlockBegin == 0) {
    return false;
  }

  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);
  return TryInvalidateObsoleteBlockLocked(Thread, EntryRIP, FailingRIP, HostBlockBegin, false);
}

bool ContextImpl::TryInvalidateInlineSMCBlockLocal(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                                   uint64_t HostBlockBegin) {
  if (!Thread || HostBlockBegin == 0) {
    return false;
  }

  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);
  auto* Shared = Thread->LookupCache->Shared;
  if (!Shared) {
    return false;
  }

  uintptr_t LiveFailingHostCode = 0;
  fextl::vector<void*> DeferredICacheFlushes;
  GuestToHostMap::SingleInlineSMCInvalidateResult Result;
  {
    auto WriteLk = Thread->LookupCache->AcquireWriteLock(Thread);
    Result = Shared->TryInvalidateSingleInlineSMCLocked(EntryRIP, FailingRIP, HostBlockBegin, WriteLk, LiveFailingHostCode, DeferredICacheFlushes);
  }

  if (!DeferredICacheFlushes.empty()) {
    GuestToHostMap::FlushDeferredICache(DeferredICacheFlushes);
  }

  if (Result == GuestToHostMap::SingleInlineSMCInvalidateResult::Invalidated) {
    // With CodeInvalidationMutex held shared, no cross-thread invalidation can mutate Thread's
    // local lookup cache concurrently. Other threads holding stale L1/L2 or CallRetStack entries
    // execute ValidateCode on entry and recover via TryReuseLiveOrVariantSMC / TryInvalidateObsoleteBlockLocal.
    Thread->LookupCache->DropStaleCacheEntry(EntryRIP, 0);
    if (FailingRIP != EntryRIP) {
      Thread->LookupCache->DropStaleCacheEntry(FailingRIP, LiveFailingHostCode);
    }
    return true;
  }

  if (Result == GuestToHostMap::SingleInlineSMCInvalidateResult::AlreadyGone) {
    return TryInvalidateObsoleteBlockLocked(Thread, EntryRIP, FailingRIP, HostBlockBegin, true);
  }

  return false;
}

// Empties the call-return stack of any thread after code was dropped. A process can have a hundred threads that all wait for something, and
// a JIT that drops code thousands of times, so this leaves out the system call for a stack that is still empty.
//
// CPUState::callret_use tells that. If it is CALLRET_EMPTY, this function has emptied the stack while the thread was outside of translated
// code, and the thread hasn't entered it since:
// - Only translated code pushes to the stack, and entering it always replaces the mark before. All happens to one variable, so whatever
//   order other writes become visible in, CALLRET_EMPTY is never seen together with an entry from before it.
// - The mark only replaces CALLRET_LEFT, which the thread writes after its last push. The push itself can still be on its way then. But
//   the system call waits for writes to the old pages before it returns, so none gets to the new ones.
// - The mark comes before the system call. If the thread enters translated code meanwhile, the mark is gone, and the next drop doesn't
//   trust the stack.
//
// That leaves a thread that is just entering, whose write isn't visible here yet. All it can have pushed is from after that. The fence
// makes sure that its caches were clear before this looks at the mark. So if it still found the dropped code, it was in there during the
// drop. SerializeThread is for these threads. Emptying the stack here mostly doesn't help them either, as they can push the next entry
// right after it.
//
// One case isn't covered: such a thread makes a call, does a guest store that isn't ordered, and waits. With TSOEnabled=0 that can be any
// store. If TSO is emulated in software, it takes a vector store, REP STOS or REP MOVS. Hardware TSO orders all normal stores. If another
// thread sees that store before the mark is gone, and drops code because of it, this skips a stack that would have been worth emptying. The
// thread can then run the dropped code once more.
void ContextImpl::EmptyCallRetStack(FEXCore::Core::InternalThreadState* Thread) {
  if (!Thread->CallRetStackBase) {
    return;
  }
  using FEXCore::Core::CPUState;
  std::atomic_ref<uint64_t> Use(Thread->CurrentFrame->State.callret_use);

  std::atomic_thread_fence(std::memory_order_seq_cst);
  // Read shared before attempting LSE CASAL so sleeping threads (CALLRET_EMPTY) and actively
  // running JIT threads avoid exclusive cache-line RFO storms on every code drop.
  const uint64_t Observed = Use.load(std::memory_order_acquire);
  if (Observed == CPUState::CALLRET_EMPTY) {
    return;
  }
  if (Observed == CPUState::CALLRET_LEFT) {
    uint64_t Previous = CPUState::CALLRET_LEFT;
    if (!Use.compare_exchange_strong(Previous, CPUState::CALLRET_EMPTY, std::memory_order_acquire) && Previous == CPUState::CALLRET_EMPTY) {
      return;
    }
  }

  FEXCORE_PROFILE_SCOPED("InvalidateCallRet");

  // This may cause access violations in the thread on Windows as zeroing is not atomic, this is handled by the frontend
  Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
}

void ContextImpl::InvalidateThreadCachedCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length, bool CodeDropped) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif

  // Ensures now-modified mappings aren't cached as being in their previous non-executable state.
  // Accessing FrontendDecoder is safe as the thread's code invalidation mutex must be locked here.
  Thread->FrontendDecoder->ResetExecutableRangeCache();
#ifdef ARCHITECTURE_arm64ec
  // Re-evaluate previously uncacheable native ARM64EC targets after protection/remap changes.
  Thread->LastUncacheableNativeEC = 0;
#endif

  // The thread can have return addresses into a dropped block that it never looked up: direct branches between blocks are linked for
  // all threads as soon as one takes them. So what this thread has cached doesn't tell whether its call-return stack is affected.
  if (Thread->LookupCache->InvalidateCacheRange(Start, Length) || CodeDropped) {
    if (Thread->Parked) {
      // Empty the stack once if a new thread uses it, rather than each time.
      Thread->CurrentFrame->SeenCodeDrops = STALE_CACHES;
      return;
    }

    EmptyCallRetStack(Thread);
  }
}

void ContextImpl::InvalidateThreadCachedBlock(FEXCore::Core::InternalThreadState* Thread, std::span<const uint64_t> DroppedEntries,
                                              std::span<const uint64_t> DroppedPages, bool ForceDropL1L2) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif

  // Every basic block on an inline-SMC page (and under CONFIG_SMC_FULL) starts with ValidateCode,
  // and CALL always terminates its basic block (with tiny-leaf inlining and retpoline rewriting disabled
  // on inline-SMC ranges). Returning via CallRetStack into a modified block on the inline-checked page
  // therefore always executes ValidateCode first and exits cleanly without needing a per-thread
  // VirtualDontNeed(CallRetStackBase). If a dropped unit spanned multiple pages, InvalidateBlock records
  // all of its pages in DroppedCodePages so any later write to a write-trapped page still clears
  // CallRetStackBase via InvalidateThreadCachedCodeRange.
  Thread->LookupCache->InvalidateCacheEntries(DroppedEntries, DroppedPages, ForceDropL1L2);
}

void ContextImpl::CountCodeDrop() {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif

  CodeDrops.fetch_add(1, std::memory_order_release);
}

// On x86, a thread can go on with old code after another thread changed it, but only up to its next serializing instruction.
//
// Dropping code removes the links and lookup entries that lead to it, and empties all call-return stacks. But a thread can bring back two
// things afterwards:
// - If it is in that code, it goes on there. If it then makes a call, it has a return address into the dropped code on its stack again.
// - If it was about to copy the entry from its L2 to its L1 cache, the entry is in L1 again. See LookupCache::DropUnlockedL1Entries.
//
// So blocks end at serializing instructions, and the thread compares the number of drops with that of the last time there. If they
// differ, it empties its own stack and, if it has an L2 cache, L1. It has left its block at that point, so nothing leads to the dropped
// code anymore.
//
// A drop is counted when the caches of all threads are clear, and before the guest code can change. Earlier, a thread could take the new
// number and then still enter the dropped code through its own cache. Later, it could know of the change and not see the new number.
bool ContextImpl::SerializeThread(FEXCore::Core::InternalThreadState* Thread, uint64_t SeenCodeDrops) {
  // Read before anything is emptied: if there is another drop meanwhile, the next time finds it.
  const auto Current = CodeDrops.load(std::memory_order_acquire);
  if (Current == SeenCodeDrops) {
    return false;
  }

  Thread->CurrentFrame->SeenCodeDrops = Current;
  Thread->LookupCache->DropUnlockedL1Entries();
  Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
  return true;
}

void ContextImpl::SerializeThreadFromJit(FEXCore::Core::CpuStateFrame* Frame) {
  auto CTX = static_cast<ContextImpl*>(Frame->Thread->CTX);
#ifdef _WIN32
  // Without FEXUnixLib, VirtualDontNeed decommits the stack and commits it again with the protection that it had. A thread that drops code
  // does the same to all stacks, with this mutex held. If both did it at once, one could find the stack decommitted, without a
  // protection. Its commit would fail, and the stack would stay decommitted.
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CTX->CodeInvalidationMutex, Frame->Thread);
#endif
  CTX->SerializeThread(Frame->Thread, Frame->SeenCodeDrops);
}

ContextImpl::SMCReuseResult ContextImpl::TryReuseLiveOrVariantSMC(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP,
                                                                  uint64_t FailingRIP, uint64_t FailedBlockBegin) {
  if (!Thread || FailedBlockBegin == 0 || FailingRIP != EntryRIP) {
    return SMCReuseResult::NotReused;
  }

  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);
  auto* Shared = Thread->LookupCache->Shared;
  if (!Shared) {
    return SMCReuseResult::NotReused;
  }

  struct SpanSnapshot {
    uint64_t BlockBegin {};
    uint64_t HostCode {};
    uint64_t CodePage {};
    uint64_t UnitEntryRIP {};
    std::array<ValidateSpan, GuestToHostMap::MAX_SMC_VARIANT_SPANS> Spans {};
    uint8_t SpanCount {};
    bool HasLiveSMCCandidate {};

    std::span<const ValidateSpan> View() const {
      return {Spans.data(), SpanCount};
    }
  };

  SpanSnapshot LiveSnap {};
  std::array<SpanSnapshot, GuestToHostMap::MAX_SMC_VARIANTS_PER_RIP> VarSnaps {};
  size_t VarSnapCount = 0;
  uint16_t MutationCount = 0;
  bool FailedBlockStillActive = false;

  // Step 1 (brief shared ReadLock, ZERO guest-memory reads / CRC32 under lock, NEVER MarkUsed):
  const bool CheckVariants = Shared->MayHaveSMCVariant(EntryRIP);
  {
    auto ReadLk = Shared->AcquireReadLock();
    if (auto ActiveIt = Shared->BlockList.find(EntryRIP); ActiveIt != Shared->BlockList.end()) {
      const uint64_t ActiveBlockBegin = ActiveIt->second.BlockBegin;
      if (ActiveBlockBegin == FailedBlockBegin) {
        FailedBlockStillActive = true;
      } else if (ActiveBlockBegin != 0 && !ActiveIt->second.Counted) {
        if (auto RecIt = Shared->Blocks.find(ActiveBlockBegin);
            RecIt != Shared->Blocks.end() && RecIt->second.Origin == GuestToHostMap::BlockOrigin::InlineSMC &&
            RecIt->second.Entries.size() == 1 && RecIt->second.Entries[0] == EntryRIP &&
            !RecIt->second.ValidateSpans.empty() && RecIt->second.ValidateSpans.size() <= GuestToHostMap::MAX_SMC_VARIANT_SPANS) {
          const auto Pages = ActiveIt->second.CodePages();
          if (Pages.size() == 1) {
            LiveSnap.BlockBegin = ActiveBlockBegin;
            LiveSnap.HostCode = ActiveIt->second.HostCode;
            LiveSnap.CodePage = Pages[0];
            LiveSnap.UnitEntryRIP = RecIt->second.UnitEntryRIP;
            LiveSnap.SpanCount = static_cast<uint8_t>(RecIt->second.ValidateSpans.size());
            std::copy(RecIt->second.ValidateSpans.begin(), RecIt->second.ValidateSpans.end(), LiveSnap.Spans.begin());
          }
        }
      }
    }

    if (CheckVariants) {
      if (auto VarIt = Shared->SMCVariants.find(EntryRIP); VarIt != Shared->SMCVariants.end()) {
        for (const auto& Candidate : VarIt->second) {
          if (Candidate.BlockBegin == FailedBlockBegin || Candidate.ValidateSpans.empty() ||
              Candidate.ValidateSpans.size() > GuestToHostMap::MAX_SMC_VARIANT_SPANS) {
            continue;
          }
          if (VarSnapCount < VarSnaps.size()) {
            auto& Dst = VarSnaps[VarSnapCount++];
            Dst.BlockBegin = Candidate.BlockBegin;
            Dst.HostCode = Candidate.HostCode;
            Dst.CodePage = Candidate.CodePage;
            Dst.UnitEntryRIP = Candidate.UnitEntryRIP;
            Dst.SpanCount = static_cast<uint8_t>(Candidate.ValidateSpans.size());
            Dst.HasLiveSMCCandidate = Candidate.HasLiveSMCCandidate;
            std::copy(Candidate.ValidateSpans.begin(), Candidate.ValidateSpans.end(), Dst.Spans.begin());
          }
        }
      }
    }
  }

  // Step 2 (outside GuestToHostMap::Lock, still under shared CodeInvalidationMutex):
  // Fault-safe guest byte validation happens strictly outside LookupCache locks.
  if (LiveSnap.SpanCount != 0 &&
      GuestToHostMap::MatchesLiveGuestBytes(LiveSnap.UnitEntryRIP, LiveSnap.View(), Config.Is64BitMode)) {
    Thread->LookupCache->CacheBlockMappingNoLock(EntryRIP, std::span {&LiveSnap.CodePage, 1}, LiveSnap.HostCode, true);
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
    return SMCReuseResult::Reused;
  }

  if (VarSnapCount != 0) {
    MutationCount = Shared->GetSMCMutationCount(EntryRIP);
  }

  uint64_t MatchedBlockBegin = 0;
  for (size_t i = 0; i < VarSnapCount; ++i) {
    const auto& Cand = VarSnaps[i];
    if (GuestToHostMap::MatchesLiveGuestBytes(Cand.UnitEntryRIP, Cand.View(), Config.Is64BitMode)) {
      // Graduate 2-state toggling LiveSMC-eligible stubs into permanent LiteralLiveSMC mode instead
      // of ping-ponging WriteLock + delink forever between parked variants.
      if (Cand.HasLiveSMCCandidate && (MutationCount + 1 >= GuestToHostMap::HOT_MUTATED_SMC_THRESHOLD)) {
        return FailedBlockStillActive ? SMCReuseResult::StillActive : SMCReuseResult::NotReused;
      }
      MatchedBlockBegin = Cand.BlockBegin;
      break;
    }
  }

  if (MatchedBlockBegin == 0) {
    return FailedBlockStillActive ? SMCReuseResult::StillActive : SMCReuseResult::NotReused;
  }

  // Step 3 (GuestToHostMap WriteLock, only for an already-verified matching parked variant):
  uint64_t ActivatedHostCode = 0;
  uint64_t ActivatedCodePage = 0;
  fextl::vector<void*> DeferredICacheFlushes;
  bool Activated = false;
  {
    auto WriteLk = Thread->LookupCache->AcquireWriteLock(Thread);
    if (auto ActiveIt = Shared->BlockList.find(EntryRIP);
        ActiveIt != Shared->BlockList.end() && ActiveIt->second.BlockBegin == MatchedBlockBegin) {
      ActivatedHostCode = ActiveIt->second.HostCode;
      const auto Pages = ActiveIt->second.CodePages();
      ActivatedCodePage = Pages.empty() ? (EntryRIP & FEXCore::Utils::FEX_PAGE_MASK) : Pages.front();
      Activated = true;
    } else {
      Activated = Shared->TryActivateSpecificSMCVariantLocked(EntryRIP, MatchedBlockBegin, WriteLk, ActivatedHostCode, ActivatedCodePage,
                                                              DeferredICacheFlushes);
    }
  }

  if (!DeferredICacheFlushes.empty()) {
    GuestToHostMap::FlushDeferredICache(DeferredICacheFlushes);
  }
  if (Activated) {
    Thread->LookupCache->CacheBlockMappingNoLock(EntryRIP, std::span {&ActivatedCodePage, 1}, ActivatedHostCode, true);
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
    return SMCReuseResult::Reused;
  }
  return SMCReuseResult::NotReused;
}

uintptr_t ContextImpl::TryActivateSMCVariantForCompile(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) {
  auto* Shared = Thread->LookupCache->Shared;
  // Lock-free Bloom pre-filter: zero ReadLock / WriteLock on non-SMC compiles.
  if (!Shared || !Shared->MayHaveSMCVariant(GuestRIP)) {
    return 0;
  }

  struct SpanSnapshot {
    uint64_t BlockBegin {};
    uint64_t UnitEntryRIP {};
    std::array<ValidateSpan, GuestToHostMap::MAX_SMC_VARIANT_SPANS> Spans {};
    uint8_t SpanCount {};
    bool HasLiveSMCCandidate {};

    std::span<const ValidateSpan> View() const {
      return {Spans.data(), SpanCount};
    }
  };

  std::array<SpanSnapshot, GuestToHostMap::MAX_SMC_VARIANTS_PER_RIP> VarSnaps {};
  size_t VarSnapCount = 0;
  uint16_t MutationCount = 0;
  uintptr_t ExistingHostCode = 0;
  fextl::vector<uint64_t> ExistingPages;
  {
    auto ReadLk = Shared->AcquireReadLock();
    if (auto ActiveIt = Shared->BlockList.find(GuestRIP); ActiveIt != Shared->BlockList.end() && ActiveIt->second.HostCode != 0) {
      ExistingHostCode = ActiveIt->second.HostCode;
      const auto Pages = ActiveIt->second.CodePages();
      ExistingPages.assign(Pages.begin(), Pages.end());
    } else if (auto VarIt = Shared->SMCVariants.find(GuestRIP); VarIt != Shared->SMCVariants.end()) {
      for (const auto& Candidate : VarIt->second) {
        if (Candidate.ValidateSpans.empty() || Candidate.ValidateSpans.size() > GuestToHostMap::MAX_SMC_VARIANT_SPANS) {
          continue;
        }
        if (VarSnapCount < VarSnaps.size()) {
          auto& Dst = VarSnaps[VarSnapCount++];
          Dst.BlockBegin = Candidate.BlockBegin;
          Dst.UnitEntryRIP = Candidate.UnitEntryRIP;
          Dst.SpanCount = static_cast<uint8_t>(Candidate.ValidateSpans.size());
          Dst.HasLiveSMCCandidate = Candidate.HasLiveSMCCandidate;
          std::copy(Candidate.ValidateSpans.begin(), Candidate.ValidateSpans.end(), Dst.Spans.begin());
        }
      }
    }
  }

  if (ExistingHostCode != 0) {
    Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, ExistingPages, ExistingHostCode, true);
    return ExistingHostCode;
  }
  if (VarSnapCount == 0) {
    return 0;
  }

  MutationCount = Shared->GetSMCMutationCount(GuestRIP);

  // Validate parked variants strictly outside GuestToHostMap::Lock; skip WriteLock on mismatch.
  uint64_t MatchedBlockBegin = 0;
  for (size_t i = 0; i < VarSnapCount; ++i) {
    const auto& Cand = VarSnaps[i];
    if (GuestToHostMap::MatchesLiveGuestBytes(Cand.UnitEntryRIP, Cand.View(), Config.Is64BitMode)) {
      if (Cand.HasLiveSMCCandidate && MutationCount >= GuestToHostMap::HOT_MUTATED_SMC_THRESHOLD) {
        return 0;
      }
      MatchedBlockBegin = Cand.BlockBegin;
      break;
    }
  }
  if (MatchedBlockBegin == 0) {
    return 0;
  }

  uint64_t ActivatedHostCode = 0;
  uint64_t ActivatedCodePage = 0;
  fextl::vector<void*> DeferredICacheFlushes;
  bool Activated = false;
  {
    auto WriteLk = Thread->LookupCache->AcquireWriteLock(Thread);
    if (auto ActiveIt = Shared->BlockList.find(GuestRIP); ActiveIt != Shared->BlockList.end() && ActiveIt->second.HostCode != 0) {
      ExistingHostCode = ActiveIt->second.HostCode;
      const auto Pages = ActiveIt->second.CodePages();
      ExistingPages.assign(Pages.begin(), Pages.end());
    } else {
      Activated = Shared->TryActivateSpecificSMCVariantLocked(GuestRIP, MatchedBlockBegin, WriteLk, ActivatedHostCode, ActivatedCodePage,
                                                              DeferredICacheFlushes);
    }
  }

  if (!DeferredICacheFlushes.empty()) {
    GuestToHostMap::FlushDeferredICache(DeferredICacheFlushes);
  }
  if (ExistingHostCode != 0) {
    Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, ExistingPages, ExistingHostCode, true);
    return ExistingHostCode;
  }
  if (!Activated) {
    return 0;
  }

  Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, std::span {&ActivatedCodePage, 1}, ActivatedHostCode, true);
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
  return ActivatedHostCode;
}

void ContextImpl::ThreadRemoveCodeEntryFromJit(FEXCore::Core::CpuStateFrame* Frame, uint64_t ReturnAddress) {
  auto CTX = static_cast<ContextImpl*>(Frame->Thread->CTX);
  const uint64_t HostPC = ReturnAddress - 4;
  const auto Info = CTX->GetGuestInstructionFromHostPC(Frame->Thread, HostPC);
  // The thread still has the code buffer that it came from, so this can only be a bug, and there is no address to go on with.
  if (!Info.InlineTail) [[unlikely]] {
    ERROR_AND_DIE_FMT("Changed code left from an unknown block at {:#x}", HostPC);
  }
  Frame->State.rip = Info.RIP;
  if (Info.BlockBegin != 0) {
    SMCReuseResult Reuse = SMCReuseResult::NotReused;
    if (!CTX->Config.SingleStepConfig && !CTX->Config.BlockJITNaming() && !CTX->Config.LibraryJITNaming() && !CTX->Config.GDBSymbols() &&
        !Frame->State.flags[X86State::RFLAG_TF_RAW_LOC]) {
      Reuse = CTX->TryReuseLiveOrVariantSMC(Frame->Thread, Info.InlineTail->RIP, Info.RIP, Info.BlockBegin);
      if (Reuse == SMCReuseResult::Reused) {
        return;
      }
    }
    if (Reuse != SMCReuseResult::StillActive &&
        CTX->TryInvalidateObsoleteBlockLocal(Frame->Thread, Info.InlineTail->RIP, Info.RIP, Info.BlockBegin)) {
      return;
    }
  }
  CTX->SyscallHandler->InvalidateGuestCodeBlock(Frame->Thread, Info.InlineTail->RIP, Info.RIP, Info.BlockBegin);
}

std::optional<CustomIRResult>
ContextImpl::AddCustomIREntrypoint(uintptr_t Entrypoint, CustomIREntrypointHandler Handler, void* Creator, void* Data) {
  LOGMAN_THROW_A_FMT(Config.Is64BitMode || !(Entrypoint >> 32), "64-bit Entrypoint in 32-bit mode {:x}", Entrypoint);

  std::unique_lock lk(CustomIRMutex);

  auto InsertedIterator = CustomIRHandlers.emplace(Entrypoint, CustomIRHandlerEntry {Handler, Creator, Data});
  HasCustomIRHandlers = true;

  if (!InsertedIterator.second) {
    const auto& [fn, Creator, Data] = InsertedIterator.first->second;
    return CustomIRResult(Creator, Data);
  }

  return std::nullopt;
}

void ContextImpl::AddThunkTrampolineIRHandler(uintptr_t Entrypoint, uintptr_t GuestThunkEntrypoint) {
  LOGMAN_THROW_A_FMT(Entrypoint, "Tried to link null pointer address to guest function");
  LOGMAN_THROW_A_FMT(GuestThunkEntrypoint, "Tried to link address to null pointer guest function");
  if (!Config.Is64BitMode) {
    LOGMAN_THROW_A_FMT((Entrypoint >> 32) == 0, "Tried to link 64-bit address in 32-bit mode");
    LOGMAN_THROW_A_FMT((GuestThunkEntrypoint >> 32) == 0, "Tried to link 64-bit address in 32-bit mode");
  }

  LogMan::Msg::DFmt("Thunks: Adding guest trampoline from address {:#x} to guest function {:#x}", Entrypoint, GuestThunkEntrypoint);

  auto Result = AddCustomIREntrypoint(
    Entrypoint,
    [this, GuestThunkEntrypoint](uintptr_t Entrypoint, FEXCore::IR::IREmitter* emit) {
      auto IRHeader = emit->_IRHeader(emit->Invalid(), Entrypoint, 0, 0, 0, 0);
      auto Block = emit->CreateCodeNode(true, 0);
      IRHeader.first->Blocks = emit->WrapNode(Block);
      emit->SetCurrentCodeBlock(Block);

      const auto GPRSize = this->Config.Is64BitMode ? IR::OpSize::i64Bit : IR::OpSize::i32Bit;

      // Thunk entry-points don't get cached, don't need to be padded.
      if (GPRSize == IR::OpSize::i64Bit) {
        IR::Ref R = emit->_StoreRegister(emit->Constant(Entrypoint), GPRSize);
        R->Reg = IR::PhysicalRegister(IR::RegClass::GPRFixed, X86State::REG_R11).Raw;
      } else {
        emit->_StoreContextFPR(GPRSize, emit->_VCastFromGPR(IR::OpSize::i64Bit, IR::OpSize::i64Bit, emit->Constant(Entrypoint)),
                               offsetof(Core::CPUState, mm[0][0]));
      }
      emit->_ExitFunction(IR::OpSize::i64Bit, emit->Constant(GuestThunkEntrypoint), IR::BranchHint::None, emit->Invalid(), emit->Invalid());
    },
    ThunkHandler, (void*)GuestThunkEntrypoint);

  if (Result.has_value()) {
    if (Result->Creator != ThunkHandler) {
      ERROR_AND_DIE_FMT("Input address for AddThunkTrampoline is already linked by another module");
    }
    if (Result->Data != (void*)GuestThunkEntrypoint) {
      // NOTE: This may happen in Vulkan thunks if the Vulkan driver resolves two different symbols
      //       to the same function (e.g. vkGetPhysicalDeviceFeatures2/vkGetPhysicalDeviceFeatures2KHR)
      LogMan::Msg::EFmt("Input address for AddThunkTrampoline is already linked elsewhere");
    }
  }
}

void ContextImpl::AddForceTSOInformation(const IntervalList<uint64_t>& ValidRanges, fextl::set<uint64_t>&& Instructions) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LogMan::Throw::AFmt(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif
  ForceTSOValidRanges.Insert(ValidRanges);
  ForceTSOInstructions.merge(std::move(Instructions));
}

void ContextImpl::RemoveForceTSOInformation(uint64_t Address, uint64_t Size) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LogMan::Throw::AFmt(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif

  ForceTSOValidRanges.Remove({Address, Address + Size});
  ForceTSOInstructions.erase(ForceTSOInstructions.lower_bound(Address), ForceTSOInstructions.upper_bound(Address + Size));
}

void ContextImpl::MarkMonoBackpatcherBlock(uint64_t BlockEntry) {
  MonoBackpatcherBlock.store(BlockEntry, std::memory_order_relaxed);
}

void ContextImpl::RemoveCustomIREntrypoint(FEXCore::Core::InternalThreadState* Thread, uintptr_t Entrypoint) {
  LOGMAN_THROW_A_FMT(Config.Is64BitMode || !(Entrypoint >> 32), "64-bit Entrypoint in 32-bit mode {:x}", Entrypoint);

  {
    std::scoped_lock lk(CustomIRMutex);

    CustomIRHandlers.erase(Entrypoint);
    HasCustomIRHandlers = !CustomIRHandlers.empty();
  }

  // This takes CodeInvalidationMutex, which a fork locks before CustomIRMutex.
  SyscallHandler->InvalidateGuestCodeRange(Thread, Entrypoint, 1);
}

void ContextImpl::MonoBackpatcherWrite(FEXCore::Core::CpuStateFrame* Frame, uint8_t Size, uint64_t Address, uint64_t Value) {
  auto Thread = Frame->Thread;
  auto CTX = static_cast<ContextImpl*>(Thread->CTX);
  {
    auto lk = GuardSignalDeferringSection(CTX->CodeInvalidationMutex, Thread);

    if (Size == 8) {
      *reinterpret_cast<uint64_t*>(Address) = Value;
    } else if (Size == 4) {
      *reinterpret_cast<uint32_t*>(Address) = Value;
    } else {
      ERROR_AND_DIE_FMT("Unexpected write size for backpatcher: {}", Size);
    }
  }

  CTX->SyscallHandler->InvalidateGuestCodeRange(Thread, Address, Size);
}

void ContextImpl::ConfigureAOTGen(FEXCore::Core::InternalThreadState* Thread, fextl::set<uint64_t>* ExternalBranches, uint64_t SectionMaxAddress) {
  Thread->FrontendDecoder->SetExternalBranches(ExternalBranches);
}
} // namespace FEXCore::Context
