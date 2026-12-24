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
#include "Interface/Core/Dispatcher/Dispatcher.h"
#include "Interface/Core/X86Tables/X86Tables.h"
#include <Interface/GDBJIT/GDBJIT.h>
#include "Interface/IR/IR.h"
#include "Interface/IR/IREmitter.h"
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

ContextImpl::JITBlockInfo ContextImpl::GetBlockInfoFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) const {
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

ContextImpl::GuestInstructionInfo ContextImpl::GetGuestInstructionFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) const {
  auto [InlineHeader, InlineTail] = GetBlockInfoFromHostPC(Thread, HostPC);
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

bool ContextImpl::HasPendingState(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  return GetGuestInstructionFromHostPC(Thread, HostPC).PendingState;
}

uint64_t ContextImpl::RestoreRIPFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC) {
  const auto Info = GetGuestInstructionFromHostPC(Thread, HostPC);

  // Fallback to what is stored in the RIP currently.
  return Info.InlineTail ? Info.RIP : Thread->CurrentFrame->State.rip;
}

uint32_t ContextImpl::RestoreFPCRFromHostPC(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, uint32_t FPCR) {
  if (!GetGuestInstructionFromHostPC(Thread, HostPC).RoundingInFCW) {
    return FPCR;
  }

  return FEXCore::FPState::SetFPCRRounding(FPCR, Thread->CurrentFrame->State.FCW >> 10);
}

uint32_t ContextImpl::ReconstructCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint64_t HostPC, const uint64_t* HostGPRs,
                                                 uint64_t PSTATE) {
  const auto Frame = Thread->CurrentFrame;
  const bool WasInJIT = HostGPRs != nullptr;
  uint32_t EFLAGS {};

  // Currently these flags just map 1:1 inside of the resulting value.
  // Only bits 0..RFLAG_ID_LOC (21) are valid x86 EFLAGS bits; indices 24..27 store packed ARM64 NZCV.
  for (size_t i = 0; i <= X86State::RFLAG_ID_LOC; ++i) {
    switch (i) {
    case X86State::RFLAG_CF_RAW_LOC:
    case X86State::RFLAG_PF_RAW_LOC:
    case X86State::RFLAG_AF_RAW_LOC:
    case X86State::RFLAG_TF_RAW_LOC:
    case X86State::RFLAG_ZF_RAW_LOC:
    case X86State::RFLAG_SF_RAW_LOC:
    case X86State::RFLAG_OF_RAW_LOC:
    case X86State::RFLAG_DF_RAW_LOC:
      // Intentionally do nothing.
      // These contain multiple bits which can corrupt other members when compacted.
      break;
    default: EFLAGS |= uint32_t {Frame->State.flags[i] & 1U} << i; break;
    }
  }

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
  if (!WasInJIT || GetGuestInstructionFromHostPC(Thread, HostPC).CarryInverted) {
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
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&XMM_Low[i], &Thread->CurrentFrame->State.xmm.sse.data[i][0], sizeof(__uint128_t));
        memcpy(&YMM_High[i], &Thread->CurrentFrame->State.avx_high[i][0], sizeof(__uint128_t));
      }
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
      for (size_t i = 0; i < MaximumRegisters; ++i) {
        memcpy(&Thread->CurrentFrame->State.xmm.sse.data[i][0], &XMM_Low[i], sizeof(__uint128_t));
        memcpy(&Thread->CurrentFrame->State.avx_high[i][0], &YMM_High[i], sizeof(__uint128_t));
      }
    }
  } else {
    // Only support SSE, no AVX here, even if requested.
    memcpy(Thread->CurrentFrame->State.xmm.sse.data, XMM_Low, MaximumRegisters * sizeof(__uint128_t));
  }
}

void ContextImpl::SetFlagsFromCompactedEFLAGS(FEXCore::Core::InternalThreadState* Thread, uint32_t EFLAGS) {
  const auto Frame = Thread->CurrentFrame;
  for (size_t i = 0; i <= X86State::RFLAG_ID_LOC; ++i) {
    switch (i) {
    case X86State::RFLAG_OF_RAW_LOC:
    case X86State::RFLAG_CF_RAW_LOC:
    case X86State::RFLAG_ZF_RAW_LOC:
    case X86State::RFLAG_SF_RAW_LOC:
      // Intentionally do nothing.
      break;
    case X86State::RFLAG_AF_RAW_LOC:
      // AF stored in bit 4 in our internal representation. It is also
      // XORed with byte 4 of the PF byte, but we write that as zero here so
      // we don't need any special handling for that.
      Frame->State.af_raw = (EFLAGS & (1U << i)) ? (1 << 4) : 0;
      break;
    case X86State::RFLAG_PF_RAW_LOC:
      // PF is inverted in our internal representation.
      Frame->State.pf_raw = (EFLAGS & (1U << i)) ? 0 : 1;
      break;
    case X86State::RFLAG_DF_RAW_LOC:
      // DF is encoded as 1/-1
      Frame->State.flags[i] = (EFLAGS & (1U << i)) ? 0xff : 1;
      break;
    default: Frame->State.flags[i] = (EFLAGS & (1U << i)) ? 1 : 0; break;
    }
  }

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

  // Reserved, Read-As-1, Write-as-1
  Frame->State.flags[X86State::RFLAG_RESERVED_LOC] = 1;
  // Interrupt Flag. Can't be written by CPL-3 userland.
  Frame->State.flags[X86State::RFLAG_IF_LOC] = 1;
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

  {
    std::shared_lock lk(CodeInvalidationMutex);
    if (!Thread->LookupCache->GiveBackGrownL1(Thread)) {
      return false;
    }
    if (Thread->CPUBackend->ReleaseOldCodeBuffers()) {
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
    ProcessEnds.store(false, std::memory_order_relaxed);
    (void)CodeBufferRetirer.release();
    CustomIRMutex.StealAndDropActiveLocks();
    ThreadListLock.StealAndDropActiveLocks();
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

void ContextImpl::OnCodeBufferAllocated(const fextl::shared_ptr<CPU::CodeBuffer>& Buffer) {
  if (Config.GlobalJITNaming()) {
    Symbols.RegisterJITSpace(Buffer->GetBufferBase(), Buffer->TotalAllocationSize());
  }

  {
    std::scoped_lock lk {CodeBufferListLock};
    CodeBufferList.emplace_back(Buffer);
  }
}

void ContextImpl::ClearCodeCache(FEXCore::Core::InternalThreadState* Thread, bool NewCodeBuffer) {
  FEXCORE_PROFILE_INSTANT("ClearCodeCache");

  if (NewCodeBuffer) {
    // Allocate new CodeBuffer + L3 LookupCache and clear L1+L2 caches
    Thread->CPUBackend->ClearCache();
  } else {
    // Clear L1+L2 cache of this thread, and clear L3 cache across any threads using it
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

ContextImpl::GenerateIRResult
ContextImpl::GenerateIR(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, bool ExtendedDebugInfo, uint64_t MaxInst) {
  FEXCORE_PROFILE_SCOPED("GenerateIR");

  Thread->OpDispatcher->ResetWorkingList();

  uint64_t TotalInstructions {0};
  uint64_t TotalInstructionsLength {0};

  bool HasCustomIR {};

  const auto Kind = Thread->FrontendDecoder->GetUnitKind();
  const bool Counted = Kind == Frontend::Decoder::UnitKind::Counted;
  Thread->OpDispatcher->SetMultiblock(Config.Multiblock && !Counted);

  const bool WantsDiskCachePatching = DiskCache.CanHaveBlock(Thread->FrontendDecoder->IsCurrentBlockFileBacked());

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
  if (!HasCustomIR) {
    const auto* GuestCode = reinterpret_cast<const uint8_t*>(GuestRIP);

    for (int Attempt = 0; Attempt < 2; ++Attempt) {
      bool RetryWithoutTinyLeafInline {false};
      bool AllBlocksInlineValidated {!Counted && MaxInst == 0 && !Config.SingleStepConfig()};
      fextl::vector<IR::IROp_ValidateCode*> ValidateCheckOps;

      Thread->FrontendDecoder->DecodeLoop(GuestCode);

      const auto* BlockInfo = Thread->FrontendDecoder->GetDecodedBlockInfo();
      const auto& CodeBlocks = BlockInfo->Blocks;

      // Everything from here on relies on the unit starting with the block at GuestRIP. If that is missing, there must be no code instead
      // of code made from something that isn't there.
      if (CodeBlocks.empty() || CodeBlocks.front().Entry != GuestRIP) [[unlikely]] {
        LogMan::Msg::EFmt("The unit for {:#x} has no block at its start", GuestRIP);
        Thread->FrontendDecoder->DelayedDisownBuffer();
        Thread->OpDispatcher->DelayedDisownBuffer();
        return {std::nullopt, 0, 0, 0, 0, false, {}, false};
      }

      if (CodeBlocks.size() > GuestToHostMap::MAX_SMC_VARIANT_ENTRIES) {
        AllBlocksInlineValidated = false;
      }

      Thread->OpDispatcher->BeginFunction(GuestRIP, &CodeBlocks, BlockInfo->TotalInstructionCount, BlockInfo->Is64BitMode,
                                          AreMonoHacksActive() && MonoBackpatcherBlock.load(std::memory_order_relaxed) == GuestRIP, Counted);

      const auto GPRSize = Thread->OpDispatcher->GetGPROpSize();

#ifdef ZYDIS_DISASSEMBLER
      const auto ZydisMachineMode = Config.Is64BitMode ? ZYDIS_MACHINE_MODE_LONG_64 : ZYDIS_MACHINE_MODE_LEGACY_32;
      if (FEXCore::Config::Get_X86DISASSEMBLE()) {
        const uint64_t DecodedMin = Thread->FrontendDecoder->DecodedMinAddress;
        const uint64_t DecodedMax = Thread->FrontendDecoder->DecodedMaxAddress;
        LogMan::Msg::IFmt("Guest x86 Begin (RIP={:#x}, {:#x}-{:#x})", GuestRIP, DecodedMin, DecodedMax);
      }
#endif

      for (size_t j = 0; j < CodeBlocks.size() && !RetryWithoutTinyLeafInline; ++j) {
        const auto& Block = CodeBlocks[j];

        if (!(Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || Block.ForceFullSMCDetection) ||
            Block.BlockStatus != Frontend::Decoder::DecodedBlockStatus::SUCCESS || Block.NumInstructions == 0) {
          AllBlocksInlineValidated = false;
        }

      // Dispatch failures and invalid instructions terminate only the decoded
      // block that contains them. Other block targets in the same multiblock
      // compilation unit are independent entry paths.
      bool HadDispatchError {false};
      bool HadInvalidInst {false};

#ifdef ZYDIS_DISASSEMBLER
      if (FEXCore::Config::Get_X86DISASSEMBLE() && CodeBlocks.size() > 1) {
        LogMan::Msg::IFmt("  Block {} Entry={:#x} NumInsts={}", j, Block.Entry, Block.NumInstructions);
      }
#endif

      bool BlockInForceTSOValidRange = false;
      auto InstForceTSOIt = ForceTSOInstructions.end();
      if (!SupportsHardwareTSO && ForceTSOValidRanges.Contains({Block.Entry, Block.Entry + Block.Size})) {
        if (auto It = ForceTSOInstructions.lower_bound(Block.Entry); It != ForceTSOInstructions.end() && *It < Block.Entry + Block.Size) {
          InstForceTSOIt = It;
          BlockInForceTSOValidRange = true;
        }
      }

      // Set the block entry point
      Thread->OpDispatcher->SetNewBlockIfChanged(Block.Entry);

      // Reset any block-specific state
      Thread->OpDispatcher->StartNewBlock();
      Thread->OpDispatcher->SetGuestBlock({Block.DecodedInstructions, Block.NumInstructions});

      const uint64_t InstsInBlock = Block.NumInstructions;
      if (InstsInBlock == 0) {
        // Special case for an empty instruction block.
        Thread->OpDispatcher->ExitFunction(Thread->OpDispatcher->_InlineEntrypointOffset(GPRSize, Block.Entry - GuestRIP));
      }

      // Inline SMC checks: a page that keeps faulting on writes to its code stays writable and its code checks itself instead.
      // Checking every instruction before it runs costs a CRC and an exit path per instruction, which made such code about 30
      // times its normal size. Here one check covers a range of instructions: from the start of the block or the instruction
      // after one that can change code, up to and including the next one that can. That is an instruction that can write guest
      // memory, or a fence. So this thread's own changes are seen before the next instruction runs, as before, and other threads'
      // changes at the next range. Serializing instructions end the block, so there is always a new range behind them.
      // The range grows as instructions are dispatched, so its check is patched with the size and CRC as it goes.
      IR::IROp_ValidateCode* InlineCheck {};

      uint64_t BlockInstructionsLength {};
      for (size_t i = 0; i < InstsInBlock; ++i) {
        uint64_t InstAddress = Block.Entry + BlockInstructionsLength;
        const FEXCore::X86Tables::X86InstInfo* TableInfo {nullptr};
        const FEXCore::X86Tables::DecodedInst* DecodedInfo {nullptr};

        TableInfo = Block.DecodedInstructions[i].TableInfo;
        DecodedInfo = &Block.DecodedInstructions[i];

#ifdef ZYDIS_DISASSEMBLER
        if (FEXCore::Config::Get_X86DISASSEMBLE()) {
          const uint8_t* InstBytes = reinterpret_cast<const uint8_t*>(InstAddress);
          ZydisDisassembledInstruction ZydisInst;
          if (ZYAN_SUCCESS(ZydisDisassembleIntel(ZydisMachineMode, InstAddress, InstBytes, DecodedInfo->InstSize, &ZydisInst))) {
            LogMan::Msg::IFmt("    {:#x}: {}", InstAddress, ZydisInst.text);
          } else {
            LogMan::Msg::IFmt("    {:#x}: (decode failed, {} bytes)", InstAddress, DecodedInfo->InstSize);
          }
        }
#endif

        bool IsLocked = DecodedInfo->Flags & FEXCore::X86Tables::DecodeFlags::FLAG_LOCK;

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
        const bool SideEffects = Thread->OpDispatcher->CanHaveSideEffects(TableInfo, DecodedInfo);
        const uint8_t ValidateSize = DecodedInfo->ValidateSize;
        const bool CheckInstruction = Config.SMCChecks == FEXCore::Config::CONFIG_SMC_FULL || Block.ForceFullSMCDetection;
        const bool NewCheck = CheckInstruction && ValidateSize != 0 && !InlineCheck;
        if (NewCheck) {
          Thread->OpDispatcher->StoreStateForCodeCheck();
        } else {
          Thread->OpDispatcher->FlushRegisterCache(true, false, !SideEffects);
        }

        Thread->OpDispatcher->StartGuestInstruction(InstAddress - GuestRIP, ExtendedDebugInfo || SideEffects || NewCheck,
                                                    InstAddress <= BlockInfo->LastFoldedBranch);

        auto ExistingCodePtr = reinterpret_cast<uint8_t*>(Block.Entry + BlockInstructionsLength);
        if (ValidateSize == 0) {
          AllBlocksInlineValidated = false;
        }
        if (CheckInstruction && ValidateSize != 0 && InlineCheck) {
          // Covered by the open range
          InlineCheck->CRC = FEXCore::Utils::crc32_append(
            InlineCheck->CRC, FEXCore::Frontend::Decoder::InstructionCRC(*DecodedInfo, ExistingCodePtr), ValidateSize);
          InlineCheck->CodeLength += ValidateSize;
        } else if (NewCheck) {
          const uint32_t CRC = FEXCore::Frontend::Decoder::InstructionCRC(*DecodedInfo, ExistingCodePtr);
          IR::Ref PatchableCRC = Thread->OpDispatcher->Invalid();
          if (!Block.ForceFullSMCDetection && WantsDiskCachePatching) {
            PatchableCRC = Thread->OpDispatcher->_PatchableGuestCRC(IR::OpSize::i64Bit, CRC, (int64_t)ExistingCodePtr, ValidateSize);
          }
          auto Check = Thread->OpDispatcher->_ValidateCode(InstAddress - GuestRIP, ValidateSize, CRC, PatchableCRC);
          if (AllBlocksInlineValidated) {
            ValidateCheckOps.push_back(Check.first);
          }
          if (Block.ForceFullSMCDetection) {
            InlineCheck = Check.first;
          }
        }

        if (TableInfo && TableInfo->OpcodeDispatcher.OpDispatch) {
          auto LeafIt = (DecodedInfo->OP == 0xE8 && (TableInfo->Flags & X86Tables::InstFlags::FLAGS_CALL) && !BlockInfo->InlinedLeaves.empty()) ?
                          BlockInfo->InlinedLeaves.find(InstAddress) :
                          BlockInfo->InlinedLeaves.end();
          if (LeafIt != BlockInfo->InlinedLeaves.end()) {
            const auto& Leaf = LeafIt->second;
            if (Leaf.HasMemoryAccess) {
              // Preserve exact architectural guest RSP and [RSP] = NextRIP before executing any
              // potentially-faulting memory load so SEH/VEH/SIGSEGV unwinding sees exact callee state.
              Thread->OpDispatcher->EmitInlinedLeafPushReturn(DecodedInfo);
            } else {
              // Preserve architectural x86 CALL return-address write to [RSP - 8] without
              // adjusting RSP twice; a fault on [RSP - 8] attributes to the CALL RIP.
              Thread->OpDispatcher->EmitInlinedLeafWriteReturn(DecodedInfo);
            }

            for (uint8_t k = 0; k < Leaf.NumBodyInstructions; ++k) {
              const auto* LeafInst = &Leaf.BodyInstructions[k];
              const auto* LeafTableInfo = LeafInst->TableInfo;
              const bool LeafSideEffects = Leaf.HasMemoryAccess || Thread->OpDispatcher->CanHaveSideEffects(LeafTableInfo, LeafInst);
              Thread->OpDispatcher->FlushRegisterCache(true, false, !LeafSideEffects);
              Thread->OpDispatcher->StartGuestInstruction(LeafInst->PC - GuestRIP, ExtendedDebugInfo || LeafSideEffects);

              Thread->OpDispatcher->ResetHandledLock();
              Thread->OpDispatcher->ResetDecodeFailure();
              Thread->OpDispatcher->ResetCodeMayChange();

              IR::ForceTSOMode LeafForceTSO = IR::ForceTSOMode::NoOverride;
              if (!SupportsHardwareTSO) {
                if (ForceTSOValidRanges.Contains({LeafInst->PC, LeafInst->PC + LeafInst->InstSize})) {
                  LeafForceTSO = ForceTSOInstructions.contains(LeafInst->PC) ? IR::ForceTSOMode::ForceEnabled : IR::ForceTSOMode::ForceDisabled;
                } else if (LeafInst->Flags & X86Tables::DecodeFlags::FLAG_FORCE_TSO) {
                  LeafForceTSO = IR::ForceTSOMode::ForceEnabled;
                }
              }

              Thread->OpDispatcher->SetForceTSO(LeafForceTSO);
              std::invoke(LeafTableInfo->OpcodeDispatcher.OpDispatch, Thread->OpDispatcher, LeafInst);
              if (Thread->OpDispatcher->HadDecodeFailure()) {
                RetryWithoutTinyLeafInline = true;
                break;
              }
              ++TotalInstructions;
            }

            if (RetryWithoutTinyLeafInline) {
              // Abort this compile pass without committing partial leaf IR or Push(NextRIP)
              // and re-compile cleanly with tiny-leaf inlining disabled.
              break;
            }

            if (Leaf.HasMemoryAccess) {
              // Leaf is verified read-only (no memory writes), so [RSP] cannot have been modified.
              Thread->OpDispatcher->EmitInlinedLeafPopReturn();
            }
            BlockInstructionsLength += DecodedInfo->InstSize;
            TotalInstructionsLength += DecodedInfo->InstSize;
            ++TotalInstructions;

            if (BlockInForceTSOValidRange) {
              InstForceTSOIt =
                std::find_if(InstForceTSOIt, ForceTSOInstructions.end(), [&](auto Val) { return Val >= Block.Entry + BlockInstructionsLength; });
            }
          } else {
            auto Fn = TableInfo->OpcodeDispatcher.OpDispatch;
            Thread->OpDispatcher->ResetHandledLock();
            Thread->OpDispatcher->ResetDecodeFailure();
            Thread->OpDispatcher->ResetCodeMayChange();
            IR::ForceTSOMode ForceTSO = IR::ForceTSOMode::NoOverride;
            if (!SupportsHardwareTSO) {
              if (BlockInForceTSOValidRange) {
                if (InstForceTSOIt != ForceTSOInstructions.end() && *InstForceTSOIt == InstAddress) {
                  ForceTSO = IR::ForceTSOMode::ForceEnabled;
                } else {
                  ForceTSO = IR::ForceTSOMode::ForceDisabled;
                }
              } else if (DecodedInfo->Flags & X86Tables::DecodeFlags::FLAG_FORCE_TSO) {
                ForceTSO = IR::ForceTSOMode::ForceEnabled;
              }
            }

            Thread->OpDispatcher->SetForceTSO(ForceTSO);
            std::invoke(Fn, Thread->OpDispatcher, DecodedInfo);
            if (Thread->OpDispatcher->HadDecodeFailure()) {
              HadDispatchError = true;
            } else {
              if (Thread->OpDispatcher->HasHandledLock() != IsLocked) {
                HadDispatchError = true;
                LogMan::Msg::EFmt("Missing LOCK HANDLER at 0x{:x}{{'{}'}}", InstAddress, TableInfo->Name ?: "UND");
              }
              BlockInstructionsLength += DecodedInfo->InstSize;
              TotalInstructionsLength += DecodedInfo->InstSize;
              ++TotalInstructions;

              // The instructions after one that can change code need a check of their own, as do the ones after bytes that were not
              // all checked.
              if (Thread->OpDispatcher->CodeMayHaveChanged() || ValidateSize != DecodedInfo->InstSize) {
                InlineCheck = nullptr;
              }

              if (BlockInForceTSOValidRange) {
                // Walk InstForceTSOIt forward past the handled instruction
                InstForceTSOIt =
                  std::find_if(InstForceTSOIt, ForceTSOInstructions.end(), [&](auto Val) { return Val >= Block.Entry + BlockInstructionsLength; });
              }
            }
          }
        } else {
          // Invalid instruction
          if (!BlockInstructionsLength) {
            // SMC can modify block contents and patch invalid instructions to valid ones inline.
            // End blocks upon encountering them and only emit an invalid opcode exception if there are no prior instructions in the block (that could have modified it to be valid).

            if (TableInfo) {
              LogMan::Msg::EFmt("Invalid or Unknown instruction: {} 0x{:x}", TableInfo->Name ?: "UND", Block.Entry - GuestRIP);
            }

            if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_0 ||
                Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_1 ||
                Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_2 ||
                Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_3) {
              Thread->OpDispatcher->BreakpointOp(DecodedInfo, FEXCore::ToUnderlying(Block.BlockStatus) -
                                                                FEXCore::ToUnderlying(Frontend::Decoder::DecodedBlockStatus::BREAKPOINT_0));
            } else if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::INVALID_INST ||
                       Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::BAD_RELOCATION) {
              Thread->OpDispatcher->InvalidOp(DecodedInfo);
            } else if (Block.BlockStatus == Frontend::Decoder::DecodedBlockStatus::UNIMPLEMENTED_INST) {
              Thread->OpDispatcher->UnimplementedOp(DecodedInfo);
            } else {
              Thread->OpDispatcher->NoExecOrPartialOp(DecodedInfo);
            }
          }

          HadInvalidInst = true;
        }

        if (HadDispatchError || HadInvalidInst) {
          AllBlocksInlineValidated = false;
        }

        const bool NeedsBlockEnd = (HadDispatchError && TotalInstructions > 0) ||
                                   (Thread->OpDispatcher->NeedsBlockEnder() && i + 1 == InstsInBlock) || HadInvalidInst;

        // If we had a dispatch error then leave early
        if (HadDispatchError && TotalInstructions == 0) {
          // Couldn't handle any instruction in op dispatcher
          Thread->OpDispatcher->DelayedDisownBuffer();
          return {std::nullopt, 0, 0, 0, 0, false, {}, false};
        }

        if (NeedsBlockEnd) {
          // We had some instructions. Early exit
          Thread->OpDispatcher->ExitFunction(
            Thread->OpDispatcher->_InlineEntrypointOffset(GPRSize, Block.Entry + BlockInstructionsLength - GuestRIP));
          break;
        }


        if (Thread->OpDispatcher->FinishOp(DecodedInfo->PC + DecodedInfo->InstSize, i + 1 == InstsInBlock)) {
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
      if (FEXCore::Config::Get_X86DISASSEMBLE()) {
        LogMan::Msg::IFmt("Guest x86 End");
      }
#endif

      Thread->OpDispatcher->Finalize();
      if (AllBlocksInlineValidated && !ValidateCheckOps.empty() && ValidateCheckOps.size() <= GuestToHostMap::MAX_SMC_VARIANT_SPANS) {
        ValidateSpans.reserve(ValidateCheckOps.size());
        for (const auto* CheckOp : ValidateCheckOps) {
          ValidateSpans.push_back({static_cast<uint64_t>(CheckOp->GuestEntryOffset), CheckOp->CodeLength, CheckOp->CRC});
        }
        HasLiveSMCCandidate = BlockInfo->HasLiveSMCCandidate;
      }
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
  Thread->PassManager->Run(IREmitter, Counted);

  // Debug
  if (ShouldDump) {
    IRDumper(Thread, IREmitter, GuestRIP);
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
  };
}

ContextImpl::CompileCodeResult ContextImpl::CompileCode(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP, uint64_t MaxInst) {
  if (SourcecodeResolver && Config.GDBSymbols()) {
    auto MappedSection = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
    if (MappedSection) {
      MappedSection->FileInfo.SourcecodeMap =
        SourcecodeResolver->GenerateMap(MappedSection->FileInfo.Filename, CodeMap::GetBaseFilename(MappedSection->FileInfo, false));
    }
  }

  // Generate IR + Meta Info
  auto [IRView, TotalInstructions, TotalInstructionsLength, StartAddr, Length, NeedsAddGuestCodeRanges, ValidateSpans, HasLiveSMCCandidate] =
    GenerateIR(Thread, GuestRIP, Config.GDBSymbols(), MaxInst);
  if (!IRView) {
    Thread->FrontendDecoder->ValidateDisownedOrFree();
    Thread->OpDispatcher->ValidateDisownedOrFree();
    // OpDispatcher IR already released in this case.
    return {{}, nullptr, 0, 0, false, {}, false};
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
              .HasLiveSMCCandidate = false};
    }
  }

  auto& DebugData = Thread->CPUBackend->GetDebugData();

  // If the trap flag is set we generate single instruction blocks that each check to generate a single step exception.
  bool TFSet = Thread->CurrentFrame->State.flags[X86State::RFLAG_TF_RAW_LOC];

  auto CompiledCode = Thread->CPUBackend->EmitJITCode(GuestRIP, Length, TotalInstructions == 1, &*IRView, &DebugData, TFSet,
                                                      Kind == Frontend::Decoder::UnitKind::Counted ? Config.HotCount() : 0);

  // Release the IR
  Thread->OpDispatcher->DelayedDisownBuffer();

  Thread->FrontendDecoder->ValidateDisownedOrFree();
  Thread->OpDispatcher->ValidateDisownedOrFree();
  return {
    .CompiledCode = std::move(CompiledCode),
    .DebugData = &DebugData,
    .StartAddr = StartAddr,
    .Length = Length,
    .NeedsAddGuestCodeRanges = NeedsAddGuestCodeRanges,
    .ValidateSpans = std::move(ValidateSpans),
    .HasLiveSMCCandidate = HasLiveSMCCandidate,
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

  // Kick off background CodeBuffer retirement promptly without ever blocking game threads
  // on WaitForCarryDone (blocking here stalls simulation/render threads for the entire
  // CarrySurvivingBlocks duration and causes a post-carry wake stampede into WriteLock).
  if (RetirePending.load(std::memory_order_acquire) && RetirePending.exchange(false, std::memory_order_acq_rel)) [[unlikely]] {
    QueueRetireOldCodeBuffers();
  }

  // Invalidate might take a unique lock on this, to guarantee that during invalidation no code gets compiled
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);
  Thread->CPUBackend->LeaveRetiredCodeBuffer();
  Thread->LookupCache->RetargetCarriedCode();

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
  const auto FindStart = [&]() {
    const bool FromStart = !Alone && (Reason == CompileReason::Hot || (Reason == CompileReason::Miss && MaxInst == 0 && !Counting));
    return FromStart ? Thread->LookupCache->FindFunctionStart(GuestRIP) : GuestRIP;
  };
  const auto LockRIP = FindStart();
  std::unique_lock EntryCompileLock(EntryCompileLocks[(LockRIP ^ (LockRIP >> 10) ^ (LockRIP >> 20)) % EntryCompileLocks.size()], std::try_to_lock);

  // Is the code in the cache?
  // The backends only check L1 and L2, not L3
  if (auto HostCode = Find()) {
    return HostCode;
  }

  if (!EntryCompileLock.owns_lock()) {
    EntryCompileLock.lock();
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
  const bool CanReuseSMCVariant = MaxInst == 0 && !Config.SingleStepConfig() && !Config.BlockJITNaming() && !Config.LibraryJITNaming() &&
                                  !Config.GDBSymbols() && !(Frame->State.flags[X86State::RFLAG_TF_RAW_LOC] & 1);
  if (CanReuseSMCVariant) {
    if (auto HostCode = TryActivateSMCVariantForCompile(Thread, GuestRIP)) {
      return HostCode;
    }
  }
  if (MaxInst == 0 && !Config.BlockJITNaming() && !Config.LibraryJITNaming() && !Config.GDBSymbols()) {
    if (auto HostCode = ReuseRetiredBlock(Thread, GuestRIP)) {
      return HostCode;
    }
  }

  // The address that is about to run. GuestRIP is where the unit starts.
  const uint64_t WantedRIP = GuestRIP;
  GuestRIP = FindStart();

  std::optional<ExecutableFileSectionInfo> Region = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
  const bool IsFileBacked = Region && Region->FileStartVA != 0;
  // Debug symbols and the code map for the offline compiler describe whole units. The disk cache stores whole units as well: the code that
  // runs only a few times is most of what a short program runs, and the next start would have to translate it again.
  bool TwoSteps = Reason == CompileReason::Miss && Counting && Config.HotCount() > 0 && Config.Multiblock && MaxInst == 0 &&
                  !Config.GDBSymbols() && !CodeMapWriter && !DiskCache.CanHaveBlock(IsFileBacked);
  if (TwoSteps && SyscallHandler->QueryGuestExecutableRange(Thread, GuestRIP).NeedsInlineSMCChecks) {
    // Promoted inline-SMC pages need full BlockRecord + ValidateSpans tracking immediately so
    // SMCVariants, concurrent live-block adoption, and live-operand graduation work from the
    // very first mutation instead of double-compiling through Counted -> Hot.
    TwoSteps = false;
  }
  const auto Kind = Reason == CompileReason::Hot || WantedRIP != GuestRIP ? Frontend::Decoder::UnitKind::Hot :
                    TwoSteps                                              ? Frontend::Decoder::UnitKind::Counted :
                                                                            Frontend::Decoder::UnitKind::Whole;
  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, MaxInst, true, IsFileBacked, Kind,
                                                          WantedRIP != GuestRIP ? WantedRIP : 0);
  std::optional<DiskCache::CodeHitData> Hit;
  std::optional<uint64_t> DiskCacheGuestCodeKey;
  {
    FEXCORE_PROFILE_ACCUMULATION(Thread, AccumulatedDiskCacheLookupTime);
    Hit = DiskCache.Lookup(Thread, Region, GuestRIP, DiskCacheGuestCodeKey);
    if (Hit && !DiskCache.IsValidating()) {
      auto LoadedCode = Thread->CPUBackend->LoadCachedCode(Hit->HostCode);
      if (LoadedCode.BlockBegin) {
        LOGMAN_THROW_A_FMT(Hit->EntryPointRIPs.size() == Hit->EntryPointHostOffsets.size(), "Mismatched Disk Cache entrypoint pairs!");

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
          Thread->LookupCache->AddBlockRecord(BlockBegin, LoadedCode.Size, Hit->EntryPointRIPs, WriteLock);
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
        return CachedHostCode;
      }
    }
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedDiskCacheMissCount, 1);
  }

  // Accumulate a JIT count now, as even if another thread raced us, it should count as a compile.
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITCount, 1);

  auto [CompiledCode, DebugData, StartAddr, Length, NeedsAddGuestCodeRanges, ValidateSpans, HasLiveSMCCandidate] =
    CompileCode(Thread, GuestRIP, MaxInst);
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

    auto GuestRIPLookup = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);

    if (DebugData->Subblocks.size()) {
      for (auto& Subblock : DebugData->Subblocks) {
        auto BlockBasePtr = FragmentBasePtr + Subblock.HostCodeOffset;
        if (GuestRIPLookup) {
          Symbols.Register(Thread->SymbolBuffer.get(), BlockBasePtr, CompiledCode.Size, GuestRIPLookup->FileInfo.Filename,
                           GuestRIP - GuestRIPLookup->FileStartVA);
        } else {
          Symbols.Register(Thread->SymbolBuffer.get(), BlockBasePtr, GuestRIP, Subblock.HostCodeSize);
        }
      }
    } else {
      if (GuestRIPLookup) {
        Symbols.Register(Thread->SymbolBuffer.get(), FragmentBasePtr, CompiledCode.Size, GuestRIPLookup->FileInfo.Filename,
                         GuestRIP - GuestRIPLookup->FileStartVA);
      } else {
        Symbols.Register(Thread->SymbolBuffer.get(), FragmentBasePtr, GuestRIP, CompiledCode.Size);
      }
    }
  }

  if (Config.LibraryJITNaming() || Config.GDBSymbols()) {
    auto MappedSection = SyscallHandler->LookupExecutableFileSection(Thread, GuestRIP);
    if (MappedSection) {
      if (Config.LibraryJITNaming()) {
        Symbols.RegisterNamedRegion(Thread->SymbolBuffer.get(), CodePtr, DebugData->HostCodeSize, MappedSection->FileInfo.Filename);
      }

      if (Config.GDBSymbols()) {
        GDBJITRegister(MappedSection->FileInfo, MappedSection->FileStartVA, GuestRIP, (uintptr_t)CodePtr, *DebugData);
      }
    }
  }

  const Frontend::Decoder::DecodedBlockInformation* BlockInfo =
    NeedsAddGuestCodeRanges ? Thread->FrontendDecoder->GetDecodedBlockInfo() : nullptr;

  // Disk Cache
  if (!CodeCache.IsGeneratingCache) {
    if (DiskCacheGuestCodeKey && !CompiledCode.SkipDiskCache) {
      std::span<const FEXCore::CPU::Relocation> Relocations;
      if (DebugData && DebugData->Relocations) {
        Relocations = *DebugData->Relocations;
      }
      std::span<const uint8_t> GuestCode = {reinterpret_cast<const uint8_t*>(StartAddr), Length};
      DiskCache.Store(Thread, Region, GuestRIP, *DiskCacheGuestCodeKey, GuestCode, CompiledCode, Relocations, BlockInfo);
    }

    if (CodeMapWriter && Region && Region->FileStartVA != 0) {
      CodeMapWriter->AppendBlock(*Region, GuestRIP);
    }
  }

  std::span<const uint64_t> CodePages;
  if (BlockInfo) {
    // The decoder owns this contiguous list through publication. Each mapping keeps its own copy.
    CodePages = BlockInfo->CodePages;
  }

  const bool Counted = Kind == Frontend::Decoder::UnitKind::Counted;

  // Insert to lookup cache under a single exclusive GuestToHostMap::Lock acquisition to minimize
  // writer transitions and concurrent reader stalls. Materialize contiguous entry lists before
  // acquiring the write lock so we never walk RB-trees or allocate thread-local lookup maps under it.
  std::array<uint64_t, 8> InlineCodePageEntries {};
  size_t InlineCodePageEntryCount = 0;
  fextl::vector<uint64_t> OverflowCodePageEntries;
  if (BlockInfo && !BlockInfo->EntryPoints.empty()) {
    if (BlockInfo->EntryPoints.size() <= InlineCodePageEntries.size()) {
      for (const auto Entry : BlockInfo->EntryPoints) {
        InlineCodePageEntries[InlineCodePageEntryCount++] = Entry;
      }
    } else {
      OverflowCodePageEntries.assign(BlockInfo->EntryPoints.begin(), BlockInfo->EntryPoints.end());
    }
  }
  const std::span<const uint64_t> CodePageEntries =
    OverflowCodePageEntries.empty() ? std::span<const uint64_t> {InlineCodePageEntries.data(), InlineCodePageEntryCount}
                                    : std::span<const uint64_t> {OverflowCodePageEntries};

  fextl::vector<uint64_t> EntryRIPs;
  if (!Counted) {
    EntryRIPs.reserve(CompiledCode.EntryPoints.size());
    for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
      EntryRIPs.push_back(GuestAddr);
    }
  }

  std::array<uint64_t, 8> CountedInlinePages {};
  size_t CountedPageCount = 0;
  fextl::vector<uint64_t> CountedOverflowPages;
  {
    auto WriteLock = Thread->LookupCache->AcquireWriteLock(Thread);
    if (BlockInfo && !CodePageEntries.empty()) {
      // Track in the guest to host map all entrypoints for all pages the compiled block touches. The decoder already set up SMC
      // detection for the pages that had no code.
      for (auto CodePage : BlockInfo->CodePages) {
        Thread->LookupCache->AddBlockExecutableRange(CodePageEntries, CodePage, FEXCore::Utils::FEX_PAGE_SIZE, WriteLock);
      }
    }
    auto* Shared = Thread->LookupCache->Shared;
    if (Counted) {
      // Threads can only get here at the same time while the code buffer changes. A lost count doesn't matter then.
      NumCountedUnits.store(NumCountedUnits.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
      // Snapshot the winning entry's CodePages so thread-local L1/CachedCodePages insertion happens
      // outside the global GuestToHostMap write lock (another thread may have won with a multi-page unit).
      const auto BlockBegin = reinterpret_cast<uint64_t>(CompiledCode.BlockBegin);
      const auto& Entry = Shared->AddBlockMapping(GuestRIP, CodePages, CodePtr, WriteLock, BlockBegin, true);
      CodePtr = reinterpret_cast<uint8_t*>(Entry.HostCode);
      const auto EntryPages = Entry.CodePages();
      if (EntryPages.size() <= CountedInlinePages.size()) {
        CountedPageCount = EntryPages.size();
        std::copy(EntryPages.begin(), EntryPages.end(), CountedInlinePages.begin());
      } else {
        CountedOverflowPages.assign(EntryPages.begin(), EntryPages.end());
      }
      const auto Start = Shared->FunctionStartOf(GuestRIP);
      Thread->FrontendDecoder->ForEachSuccessor(Start, [&](uint64_t Next) { Shared->FunctionStarts.try_emplace(Next, Start); });
    } else {
      const auto BlockBegin = reinterpret_cast<uint64_t>(CompiledCode.BlockBegin);
      for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
        const auto& Entry = Shared->AddBlockMapping(GuestAddr, CodePages, HostAddr, WriteLock, BlockBegin);
        if (Reason == CompileReason::Hot) {
          // It has run often, so it's worth carrying into the next code buffer.
          Entry.MarkUsed();
        }
      }
      Thread->LookupCache->AddBlockRecord(BlockBegin, CompiledCode.Size, std::move(EntryRIPs), WriteLock, GuestToHostMap::BlockOrigin::New,
                                          CanReuseSMCVariant && !ValidateSpans.empty() ? GuestRIP : 0,
                                          CanReuseSMCVariant ? std::move(ValidateSpans) : fextl::vector<ValidateSpan> {},
                                          CanReuseSMCVariant && HasLiveSMCCandidate);
    }
  }
  if (Counted) {
    const std::span<const uint64_t> CachedPages =
      CountedOverflowPages.empty() ? std::span<const uint64_t> {CountedInlinePages.data(), CountedPageCount}
                                   : std::span<const uint64_t> {CountedOverflowPages};
    Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, CachedPages, reinterpret_cast<uintptr_t>(CodePtr), true);
  } else {
    for (auto [GuestAddr, HostAddr] : CompiledCode.EntryPoints) {
      Thread->LookupCache->CacheBlockMappingNoLock(GuestAddr, CodePages, reinterpret_cast<uintptr_t>(HostAddr), true);
    }
  }

  // Clear any relocations that might have been generated
  if (!CodeCache.IsGeneratingCache) {
    Thread->CPUBackend->ClearRelocations();
  }
  if (WantedRIP != GuestRIP) {
    CodePtr = CompiledCode.EntryPoints.at(WantedRIP);
  }
  Thread->CPUBackend->Recycle(std::move(CompiledCode));

  Thread->FrontendDecoder->ValidateDisownedOrFree();
  Thread->OpDispatcher->ValidateDisownedOrFree();

  return (uintptr_t)CodePtr;
}

uintptr_t ContextImpl::ReuseRetiredBlock(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) {
  // The caller holds CodeInvalidationMutex shared, so ReuseSource and its blocks can't change or go away here, even if the copy
  // below starts a new generation. Once a retired generation's blocks are delinked (TakeReusableBlock returns
  // none before), and as invalidation removes the ones whose guest code changed, what is left can run from anywhere, as cached code
  // from disk does.
  if (!ReuseSource) {
    return 0;
  }
  std::optional<GuestToHostMap::ReusableBlock> Block;
  {
    auto lk = ReuseSource->LookupCache->AcquireWriteLock();
    Block = ReuseSource->LookupCache->TakeReusableBlock(GuestRIP, lk);
  }
  if (!Block) {
    return 0;
  }

  // Allocations are 16-byte aligned, so the padding up to that is part of the block's allocation.
  auto LoadedCode = Thread->CPUBackend->LoadCachedCode({reinterpret_cast<const uint8_t*>(Block->Begin), AlignUp(Block->Size, 16)});
  const auto Begin = reinterpret_cast<uint64_t>(LoadedCode.BlockBegin);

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
    Thread->LookupCache->AddBlockRecord(Begin, Block->Size, std::move(EntryRIPs), WriteLock, GuestToHostMap::BlockOrigin::Reused,
                                        Block->UnitEntryRIP, std::move(Block->ValidateSpans), Block->HasLiveSMCCandidate);
  }
  for (auto [Entry, OldHost] : Block->Entries) {
    const auto NewHost = Begin + (OldHost - Block->Begin);
    Thread->LookupCache->CacheBlockMappingNoLock(Entry, Block->CodePages, NewHost, true);
  }
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
  return HostCode;
}

uintptr_t ContextImpl::CompileSingleStep(FEXCore::Core::CpuStateFrame* Frame, uint64_t GuestRIP) {
  FEXCORE_PROFILE_SCOPED("CompileSingleStep");
  auto Thread = Frame->Thread;

  static_cast<ContextImpl*>(Thread->CTX)->SyscallHandler->PreCompile();

  // Invalidate might take a unique lock on this, to guarantee that during invalidation no code gets compiled
  auto lk = GuardSignalDeferringSection<std::shared_lock>(CodeInvalidationMutex, Thread);

  Thread->FrontendDecoder->SetupDecodeInstructionsAtEntry(Thread, GuestRIP, 1);
  auto [CompiledCode, DebugData, StartAddr, Length, _, _2, _3] = CompileCode(Thread, GuestRIP, 1);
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
    ProcessEnds.store(true, std::memory_order_release);
  }
  if (auto Latest = GetLatestSharedIfAllocated()) {
    Latest->LookupCache->ClearCarryPending();
  }
  // Not under the lock, see PrepareForRightsChange. Nothing starts or replaces the thread any more.
  if (CodeBufferRetirer) {
    CodeBufferRetirer->Finish(Deadline);
  }
}

void ContextImpl::QueueRetireOldCodeBuffers() {
  struct RetireWork final : WorkQueueThread::WorkItem {
    explicit RetireWork(ContextImpl* CTX)
      : CTX {CTX} {}
    void Run() override {
      CTX->RetireOldCodeBuffers();
    }
    ContextImpl* CTX;
  };

  std::scoped_lock lk {CodeBufferRetirerLock};
  if (ProcessEnds.load(std::memory_order_acquire)) {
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

  // Collect every live generation other than the latest one. Strong references keep them alive for the
  // duration of this function only; the memory itself is released once the last thread leaves a generation.
  fextl::vector<fextl::shared_ptr<CPU::CodeBuffer>> Retired;
  // Replaced generations that no thread runs anymore would otherwise be gone already, with the blocks to reuse.
  decltype(TakeReplaced()) KeepAlive;
  // The previous ReuseSource and its blocks. Like the above, freed only after the exclusive section: unmapping code buffers and
  // freeing lookup tables takes a while, and no thread needs to wait for it.
  fextl::shared_ptr<CPU::CodeBuffer> PrevReuseSource;
  GuestToHostMap::ReuseTables PrevReuseTables;

  // 1. Copy the blocks that keep running across generations from the one about to be retired into the newest one now, in one go,
  //    instead of having every thread come back for them one cache miss at a time. Shared: threads keep running and compiling
  //    meanwhile. Not while JIT symbols are registered: copies would have none.
  auto Latest = GetLatest();
  if (!Config.BlockJITNaming() && !Config.LibraryJITNaming() && !Config.GDBSymbols()) {
    auto lk = GuardSignalDeferringSectionWithFallback<std::shared_lock>(CodeInvalidationMutex, nullptr);
    fextl::shared_ptr<CPU::CodeBuffer> Source;
    {
      std::scoped_lock lk2 {CodeBufferListLock};
      for (auto& Weak : CodeBufferList) {
        if (auto Strong = Weak.lock(); Strong && Strong != Latest && !Strong->Retired) {
          Source = std::move(Strong);
        }
      }
    }
    if (Source) {
      CarrySurvivingBlocks(*Source, *Latest);
    }
  }
  // Also when nothing was carried. A generation that replaced Latest meanwhile waits for its own turn.
  Latest->LookupCache->ClearCarryPending();
  Latest.reset();

  {
    // Exclusive section: no thread is compiling, linking blocks or invalidating code while this runs.
    // Threads executing JIT code are not stopped; everything below only ever makes them fall back to the
    // dispatcher (the same guarantees cross-thread SMC invalidation relies on).
    auto lk = GuardSignalDeferringSectionWithFallback(CodeInvalidationMutex, nullptr);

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
    }

    if (Retired.empty()) {
      return;
    }

    // 2. Drop the L3 lookup data of the retired generations: no lookup can find their blocks anymore. Their links are severed in
    //    step 4. The newest one keeps its blocks for ReuseRetiredBlock, in place of the one kept before.
    for (auto& Buffer : Retired) {
      Buffer->LookupCache->ClearCarryPending();
      auto Links = Buffer->LookupCache->Retire(Buffer->LookupCache->AcquireWriteLock(), Buffer == Retired.back());
      if (!Links.empty()) {
        const auto Base = reinterpret_cast<uintptr_t>(Buffer->GetBufferBase());
        const auto End = Base + Buffer->AllocatedSpaceUsed();
        std::scoped_lock UnseveredLk {UnseveredLinksLock};
        UnseveredLinks.push_back({Base, End, std::move(Links)});
      }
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
        // Nothing runs with this one, so it can move right away. It has to, as it would keep the retired generation's memory.
        T->CPUBackend->UpdateCodeBuffer();
        continue;
      }
      T->LookupCache->InvalidateAllCachedCode();
      if (T->CallRetStackBase) {
        // This may cause access violations in the thread on Windows as zeroing is not atomic, this is handled by the frontend
        Allocator::VirtualDontNeed(T->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
      }
    }
  }

  // 4. Sever every link of the retired generations, so that no block of theirs can reach another one without a cache lookup.
  //    Threads still running their linked code then leave at their next block exit. This needs no exclusive section: no link of a
  //    retired generation is recorded anymore, and nothing copies their blocks before this is done. Shared, it keeps invalidation
  //    from running meanwhile, but not the threads that leave, as they wait for nothing else.
  {
    auto lk = GuardSignalDeferringSectionWithFallback<std::shared_lock>(CodeInvalidationMutex, nullptr);
    SeverRetiredLinks();
  }

  // 5. Nothing can look these generations up anymore. Any thread still inside one leaves at its next block exit
  //    (or when it returns from a blocking syscall / signal handler). Tell the kernel to reclaim these pages first
  //    under memory pressure (MADV_COLD on Linux and via FEXUnixLib::Madvise on Win32/ARM64EC).
  for (auto& Buffer : Retired) {
    // Except the one whose blocks are copied out next.
    if (Buffer != ReuseSource) {
      Allocator::VirtualAdviseCold(Buffer->GetBufferBase(), Buffer->TotalAllocationSize());
    }
  }
}

void ContextImpl::SeverRetiredLinks() {
  std::scoped_lock lk {UnseveredLinksLock};
  if (UnseveredLinks.empty()) {
    return;
  }
  for (auto& Batch : UnseveredLinks) {
    uintptr_t MinAddr = UINTPTR_MAX;
    uintptr_t MaxAddr = 0;
    for (auto [Record, Delinker] : Batch.Links) {
      if (void* Patched = Delinker(Record, false)) {
        const auto Addr = reinterpret_cast<uintptr_t>(Patched);
        if (Addr >= Batch.BufferBase && Addr + 4 <= Batch.BufferEnd) {
          MinAddr = std::min(MinAddr, Addr);
          MaxAddr = std::max(MaxAddr, Addr);
        } else {
          // Callsite lives outside this CodeBuffer's VMA (e.g. a mapped AOT CodeCache).
          ARMEmitter::Emitter::ClearICache(Patched, 4);
        }
      }
    }
    if (MinAddr <= MaxAddr) {
      ARMEmitter::Emitter::ClearICache(reinterpret_cast<void*>(MinAddr), (MaxAddr - MinAddr) + 4);
    }
  }
  UnseveredLinks = {};
  // Every retired generation is delinked now, including the one with the blocks to reuse.
  if (ReuseSource) {
    auto WriteLock = ReuseSource->LookupCache->AcquireWriteLock();
    ReuseSource->LookupCache->LinksSevered(WriteLock);
  }
}

void ContextImpl::CarrySurvivingBlocks(CPU::CodeBuffer& Source, CPU::CodeBuffer& Latest) {
  auto& SourceMap = *Source.LookupCache;
  {
    std::lock_guard LinksLk(SourceMap.BlockLinksLock);
    if (SourceMap.LinksFrozen) {
      // Carried already
      return;
    }
    SourceMap.LinksFrozen = true;
  }

  // At most half of the generation, so that it can't fill up with carried code alone
  const size_t Half = Latest.UsableSize() / 2;
  const size_t Budget = Half > Latest.AllocatedSpaceUsed() ? Half - Latest.AllocatedSpaceUsed() : 0;
  GuestToHostMap::SurvivingBlocks Survivors;
  {
    auto lk = SourceMap.AcquireReadLock();
    std::lock_guard LinksLk(SourceMap.BlockLinksLock);
    Survivors = SourceMap.FindSurvivingBlocks(Budget, lk, LinksLk);
  }
  size_t Size = 0;
  for (const auto& Block : Survivors.Blocks) {
    Size += AlignUp(Block.Size, 16);
  }
  if (!Size) {
    return;
  }
  auto Allocation = Latest.AtomicAllocateBuffer(Size);
  if (!Allocation.BufferAllocationOffset) {
    return;
  }

  // The copies, and the host code of their entry points
  auto Dest = Allocation.BufferAllocationOffset;
  fextl::vector<uint64_t> NewBegins;
  NewBegins.reserve(Survivors.Blocks.size());
  fextl::robin_map<uint64_t, uint64_t> NewHostCode;
  NewHostCode.reserve(Survivors.Blocks.size());
  for (const auto& Block : Survivors.Blocks) {
    memcpy(Dest, reinterpret_cast<const void*>(Block.Begin), AlignUp(Block.Size, 16));
    NewBegins.push_back(reinterpret_cast<uint64_t>(Dest));
    for (auto [Entry, OldHost] : Block.Entries) {
      NewHostCode.emplace(Entry, reinterpret_cast<uint64_t>(Dest) + (OldHost - Block.Begin));
    }
    Dest += AlignUp(Block.Size, 16);
  }

  // The copies of linked exits branch relative to where their source was, and may have been copied while they were being linked.
  // With the links frozen, every one of them is known: link them again where the target is in the newest generation, so that threads
  // don't come back to link them one exit at a time, and undo the link where it isn't.
  auto& Map = *Latest.LookupCache;
  fextl::vector<std::pair<FEXCore::Context::ExitFunctionLinkData*, FEXCore::Context::BlockDelinkerFunc>> NewLinks;
  NewLinks.reserve(Survivors.Links.size());
  {
    auto lk = Map.AcquireReadLock();
    for (const auto& [OldRecord, Block, Delinker] : Survivors.Links) {
      auto Record = reinterpret_cast<FEXCore::Context::ExitFunctionLinkData*>(
        NewBegins[Block] + (reinterpret_cast<uint64_t>(OldRecord) - Survivors.Blocks[Block].Begin));
      uint64_t Target {};
      if (auto It = NewHostCode.find(Record->GuestRIP); It != NewHostCode.end()) {
        Target = It->second;
      } else if (auto Entry = Map.FindBlock(Record->GuestRIP, lk); Entry && !Entry->Counted) {
        Target = Entry->HostCode;
      }
      if (Target) {
        NewLinks.emplace_back(Record, CPU::Arm64JITCore::LinkBlockExit(Record, Target));
      } else {
        // Flushed once for the whole carried allocation below.
        Delinker(Record, false);
      }
    }
  }
  ARMEmitter::Emitter::ClearICache(Allocation.BufferAllocationOffset, Size);
  // Before anything can run them: signal handling finds the block of a host PC through these
  for (auto Begin : NewBegins) {
    Latest.MarkBlockStart(reinterpret_cast<const void*>(Begin));
  }

  // Record the links before anything can find the copies: once found, they could be carried on themselves.
  bool Frozen;
  {
    std::lock_guard LinksLk(Map.BlockLinksLock);
    Frozen = Map.LinksFrozen;
    if (!Frozen) {
      for (auto [Record, Delinker] : NewLinks) {
        Map.AddBlockLinkLocked(Record->GuestRIP, Record, Delinker);
      }
    }
  }
  if (Frozen) {
    // The newest generation is being carried into a newer one already. Leave the copies unused.
    for (auto [Record, Delinker] : NewLinks) {
      Delinker(Record, false);
    }
    return;
  }

  // The guest pages of these blocks need no protecting: they were protected when the blocks were compiled, and anything that
  // could have changed that since (a guest write, mprotect, munmap) invalidated the range, which drops its blocks.
  // Publish in short WriteLock batches while constructing the thread-private CarriedSnapshot outside the lock.
  Map.PublishCarriedBlocks(Survivors.Blocks, NewBegins, NewHostCode.size());
  CarriedBlocksToCount.fetch_add(Survivors.Blocks.size(), std::memory_order_relaxed);
}

bool ContextImpl::InvalidateCodeBuffersCodeRange(uint64_t Start, uint64_t Length) {
  FEXCORE_PROFILE_SCOPED("InvalidateCodeBuffersCodeRange");

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif
  // A retired generation's links to the blocks being invalidated must go as well, and retired lookup data no longer knows them.
  SeverRetiredLinks();

  bool Invalidated = false;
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
  return Invalidated;
}

bool ContextImpl::InvalidateCodeBuffersBlock(uint64_t EntryRIP, uint64_t FailingRIP, fextl::vector<uint64_t>& DroppedEntries,
                                             fextl::vector<uint64_t>& DroppedPages, uint64_t HostBlockBegin) {
  FEXCORE_PROFILE_SCOPED("InvalidateCodeBuffersBlock");

#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif
  SeverRetiredLinks();

  bool Invalidated = false;
  {
    std::scoped_lock lk {CodeBufferListLock};
    auto it = CodeBufferList.begin();
    while (it != CodeBufferList.end()) {
      if (auto Strong = it->lock()) {
        Invalidated |= Strong->LookupCache->InvalidateBlock(EntryRIP, FailingRIP, DroppedEntries, DroppedPages, HostBlockBegin);
        it++;
      } else {
        it = CodeBufferList.erase(it);
      }
    }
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
  return Invalidated;
}

void ContextImpl::InvalidateThreadCachedCodeRange(FEXCore::Core::InternalThreadState* Thread, uint64_t Start, uint64_t Length, bool CodeDropped) {
#if defined(ASSERTIONS_ENABLED) && ASSERTIONS_ENABLED
  LOGMAN_THROW_A_FMT(CodeInvalidationMutex.try_lock() == false, "CodeInvalidationMutex needs to be unique_locked here");
#endif

  // Ensures now-modified mappings aren't cached as being in their previous non-executable state.
  // Accessing FrontendDecoder is safe as the thread's code invalidation mutex must be locked here.
  Thread->FrontendDecoder->ResetExecutableRangeCache();

  // The thread can have return addresses into a dropped block that it never looked up: direct branches between blocks are linked for
  // all threads as soon as one takes them. So what this thread has cached doesn't tell whether its call-return stack is affected.
  if (Thread->LookupCache->InvalidateCacheRange(Start, Length) || CodeDropped) {
    if (Thread->Parked) {
      // Empty the stack once if a new thread uses it, rather than each time.
      Thread->CurrentFrame->SeenCodeDrops = STALE_CACHES;
      return;
    }

    FEXCORE_PROFILE_SCOPED("InvalidateCallRet");

    // This may cause access violations in the thread on Windows as zeroing is not atomic, this is handled by the frontend
    Allocator::VirtualDontNeed(Thread->CallRetStackBase, FEXCore::Core::InternalThreadState::CALLRET_STACK_SIZE);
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
  // all of its pages in RetiredCodePages so any later write to a write-trapped page still clears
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

bool ContextImpl::TryReuseLiveOrVariantSMC(FEXCore::Core::InternalThreadState* Thread, uint64_t EntryRIP, uint64_t FailingRIP,
                                           uint64_t FailedBlockBegin) {
  Thread->CPUBackend->LeaveRetiredCodeBuffer();
  Thread->LookupCache->RetargetCarriedCode();
  auto* Shared = Thread->LookupCache->Shared;
  if (!Shared) {
    return false;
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

  SpanSnapshot LiveSnap {};
  fextl::vector<std::pair<uint64_t, uint64_t>> AdoptedEntries;
  fextl::vector<uint64_t> AdoptedPages;
  std::array<SpanSnapshot, GuestToHostMap::MAX_SMC_VARIANTS_PER_RIP> VarSnaps {};
  size_t VarSnapCount = 0;
  uint16_t MutationCount = 0;

  auto ApplyAdoptedToThread = [&]() {
    bool UpdatedEntryRIP = (EntryRIP == FailingRIP);
    for (const auto& [GuestAddr, HostAddr] : AdoptedEntries) {
      Thread->LookupCache->CacheBlockMappingNoLock(GuestAddr, AdoptedPages, HostAddr, true);
      if (GuestAddr == EntryRIP) {
        UpdatedEntryRIP = true;
      }
    }
    if (!UpdatedEntryRIP) {
      Thread->LookupCache->DropLocalCacheEntry(EntryRIP);
    }
    FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
  };

  // Step 1 (single brief shared ReadLock, ZERO CRC32 / guest-memory reads under lock):
  // Snapshot any replacement live block AND any parked SMCVariant spans onto the stack, then release ReadLock.
  const bool CheckVariants = Shared->MayHaveSMCVariant(EntryRIP);
  {
    auto ReadLk = Shared->AcquireReadLock();
    if (auto ActiveIt = Shared->BlockList.find(FailingRIP); ActiveIt != Shared->BlockList.end()) {
      const uint64_t ActiveBlockBegin = ActiveIt->second.BlockBegin;
      if (ActiveBlockBegin != 0 && ActiveBlockBegin != FailedBlockBegin) {
        if (auto RecIt = Shared->Blocks.find(ActiveBlockBegin);
            RecIt != Shared->Blocks.end() && !RecIt->second.ValidateSpans.empty() &&
            RecIt->second.ValidateSpans.size() <= GuestToHostMap::MAX_SMC_VARIANT_SPANS) {
          LiveSnap.BlockBegin = ActiveBlockBegin;
          LiveSnap.UnitEntryRIP = RecIt->second.UnitEntryRIP;
          LiveSnap.SpanCount = static_cast<uint8_t>(RecIt->second.ValidateSpans.size());
          std::copy(RecIt->second.ValidateSpans.begin(), RecIt->second.ValidateSpans.end(), LiveSnap.Spans.begin());
          ActiveIt->second.MarkUsed();
          const auto Pages = ActiveIt->second.CodePages();
          AdoptedPages.assign(Pages.begin(), Pages.end());
          AdoptedEntries.reserve(RecIt->second.Entries.size());
          for (const auto Entry : RecIt->second.Entries) {
            if (auto EIt = Shared->BlockList.find(Entry); EIt != Shared->BlockList.end() && EIt->second.BlockBegin == ActiveBlockBegin) {
              AdoptedEntries.emplace_back(Entry, EIt->second.HostCode);
            }
          }
          if (AdoptedEntries.empty()) {
            AdoptedEntries.emplace_back(FailingRIP, ActiveIt->second.HostCode);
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
          const bool HasRequired =
            std::ranges::any_of(Candidate.Entries, [FailingRIP](const auto& Pair) { return Pair.first == FailingRIP; });
          if (!HasRequired) {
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
        if (VarSnapCount != 0) {
          if (auto MutIt = Shared->SMCMutationCounts.find(EntryRIP); MutIt != Shared->SMCMutationCounts.end()) {
            MutationCount = MutIt->second;
          }
        }
      }
    }
  }

  // Step 2 (outside GuestToHostMap::Lock, still under shared CodeInvalidationMutex):
  // Validate live block / parked variants against live guest bytes without holding any LookupCache lock.
  if (LiveSnap.SpanCount != 0 && GuestToHostMap::MatchesLiveGuestBytes(LiveSnap.UnitEntryRIP, LiveSnap.View(), Config.Is64BitMode)) {
    ApplyAdoptedToThread();
    return true;
  }

  uint64_t MatchedBlockBegin = 0;
  for (size_t i = 0; i < VarSnapCount; ++i) {
    const auto& Cand = VarSnaps[i];
    if (GuestToHostMap::MatchesLiveGuestBytes(Cand.UnitEntryRIP, Cand.View(), Config.Is64BitMode)) {
      // Graduate 2-state toggling E9/E8/mov-imm stubs once into permanent LiteralLiveSMC mode
      // instead of ping-ponging WriteLock + delink forever between two parked variants.
      if (Cand.HasLiveSMCCandidate && (MutationCount + 1 >= GuestToHostMap::HOT_MUTATED_SMC_THRESHOLD)) {
        return false;
      }
      MatchedBlockBegin = Cand.BlockBegin;
      break;
    }
  }

  // Zero WriteLock acquisition when no parked variant matches live guest bytes!
  if (MatchedBlockBegin == 0) {
    return false;
  }

  // Step 3 (GuestToHostMap WriteLock, only for an already-verified matching variant):
  // Activate MatchedBlockBegin with zero CRC32 and deferred ICache flushes outside the lock.
  AdoptedEntries.clear();
  AdoptedPages.clear();
  fextl::vector<void*> DeferredICacheFlushes;
  bool Activated = false;
  {
    auto WriteLk = Thread->LookupCache->AcquireWriteLock(Thread);
    if (auto ActiveIt = Shared->BlockList.find(FailingRIP);
        ActiveIt != Shared->BlockList.end() && ActiveIt->second.BlockBegin == MatchedBlockBegin) {
      // Another thread raced and already activated MatchedBlockBegin.
      ActiveIt->second.MarkUsed();
      const auto Pages = ActiveIt->second.CodePages();
      AdoptedPages.assign(Pages.begin(), Pages.end());
      if (auto RecIt = Shared->Blocks.find(MatchedBlockBegin); RecIt != Shared->Blocks.end()) {
        AdoptedEntries.reserve(RecIt->second.Entries.size());
        for (const auto Entry : RecIt->second.Entries) {
          if (auto EIt = Shared->BlockList.find(Entry); EIt != Shared->BlockList.end() && EIt->second.BlockBegin == MatchedBlockBegin) {
            AdoptedEntries.emplace_back(Entry, EIt->second.HostCode);
          }
        }
      }
      if (AdoptedEntries.empty()) {
        AdoptedEntries.emplace_back(FailingRIP, ActiveIt->second.HostCode);
      }
      Activated = true;
    } else {
      Activated = Shared->TryActivateSpecificSMCVariantLocked(EntryRIP, FailingRIP, MatchedBlockBegin, WriteLk, AdoptedEntries,
                                                              AdoptedPages, &DeferredICacheFlushes);
    }
  }
  if (!DeferredICacheFlushes.empty()) {
    GuestToHostMap::FlushDeferredICache(DeferredICacheFlushes);
  }
  if (Activated) {
    ApplyAdoptedToThread();
    return true;
  }
  return false;
}

uintptr_t ContextImpl::TryActivateSMCVariantForCompile(FEXCore::Core::InternalThreadState* Thread, uint64_t GuestRIP) {
  auto* Shared = Thread->LookupCache->Shared;
  // Lock-free Bloom pre-filter: zero ReadLock / WriteLock on >99.9% of compiles.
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
  fextl::vector<uint64_t> ActivatedPages;
  {
    auto ReadLk = Shared->AcquireReadLock();
    if (auto ActiveIt = Shared->BlockList.find(GuestRIP); ActiveIt != Shared->BlockList.end() && ActiveIt->second.HostCode != 0) {
      ActiveIt->second.MarkUsed();
      ExistingHostCode = ActiveIt->second.HostCode;
      const auto Pages = ActiveIt->second.CodePages();
      ActivatedPages.assign(Pages.begin(), Pages.end());
    } else if (auto VarIt = Shared->SMCVariants.find(GuestRIP); VarIt != Shared->SMCVariants.end()) {
      for (const auto& Candidate : VarIt->second) {
        if (Candidate.ValidateSpans.empty() || Candidate.ValidateSpans.size() > GuestToHostMap::MAX_SMC_VARIANT_SPANS) {
          continue;
        }
        const bool HasRequired =
          std::ranges::any_of(Candidate.Entries, [GuestRIP](const auto& Pair) { return Pair.first == GuestRIP; });
        if (!HasRequired) {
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
      if (VarSnapCount != 0) {
        if (auto MutIt = Shared->SMCMutationCounts.find(GuestRIP); MutIt != Shared->SMCMutationCounts.end()) {
          MutationCount = MutIt->second;
        }
      }
    }
  }

  if (ExistingHostCode != 0) {
    Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, ActivatedPages, ExistingHostCode, true);
    return ExistingHostCode;
  }
  if (VarSnapCount == 0) {
    return 0;
  }

  // Validate parked variants outside GuestToHostMap::Lock; skip WriteLock completely on mismatch.
  uint64_t MatchedBlockBegin = 0;
  for (size_t i = 0; i < VarSnapCount; ++i) {
    const auto& Cand = VarSnaps[i];
    if (GuestToHostMap::MatchesLiveGuestBytes(Cand.UnitEntryRIP, Cand.View(), Config.Is64BitMode)) {
      // Once a LiveSMC-eligible RIP reaches hot threshold, let CompileBlockLocked emit the permanent
      // LiteralLiveSMC version instead of reactivating an old fixed-operand variant.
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

  fextl::vector<std::pair<uint64_t, uint64_t>> ActivatedEntries;
  fextl::vector<void*> DeferredICacheFlushes;
  bool Activated = false;
  {
    auto WriteLk = Thread->LookupCache->AcquireWriteLock(Thread);
    if (auto ActiveIt = Shared->BlockList.find(GuestRIP); ActiveIt != Shared->BlockList.end() && ActiveIt->second.HostCode != 0) {
      ActiveIt->second.MarkUsed();
      ExistingHostCode = ActiveIt->second.HostCode;
      const auto Pages = ActiveIt->second.CodePages();
      ActivatedPages.assign(Pages.begin(), Pages.end());
    } else {
      Activated = Shared->TryActivateSpecificSMCVariantLocked(GuestRIP, GuestRIP, MatchedBlockBegin, WriteLk, ActivatedEntries,
                                                              ActivatedPages, &DeferredICacheFlushes);
    }
  }
  if (!DeferredICacheFlushes.empty()) {
    GuestToHostMap::FlushDeferredICache(DeferredICacheFlushes);
  }

  if (ExistingHostCode != 0) {
    Thread->LookupCache->CacheBlockMappingNoLock(GuestRIP, ActivatedPages, ExistingHostCode, true);
    return ExistingHostCode;
  }
  if (!Activated) {
    return 0;
  }

  uintptr_t ResultHostCode = 0;
  for (const auto& [GuestAddr, HostAddr] : ActivatedEntries) {
    Thread->LookupCache->CacheBlockMappingNoLock(GuestAddr, ActivatedPages, HostAddr, true);
    if (GuestAddr == GuestRIP) {
      ResultHostCode = HostAddr;
    }
  }
  FEXCORE_PROFILE_INSTANT_INCREMENT(Thread, AccumulatedJITReuseCount, 1);
  return ResultHostCode;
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

  if (!CTX->Config.SingleStepConfig() && !CTX->Config.BlockJITNaming() && !CTX->Config.LibraryJITNaming() && !CTX->Config.GDBSymbols() &&
      !(Frame->State.flags[X86State::RFLAG_TF_RAW_LOC] & 1)) {
    auto lk = GuardSignalDeferringSection<std::shared_lock>(CTX->CodeInvalidationMutex, Frame->Thread);
    if (CTX->TryReuseLiveOrVariantSMC(Frame->Thread, Info.InlineTail->RIP, Info.RIP, Info.BlockBegin)) {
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
